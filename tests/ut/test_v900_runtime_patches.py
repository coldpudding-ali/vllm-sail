# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the (9, 0) runtime patches added for PPU 1.7.

V900 shares the CUDA identity and reports capability (9, 0), so upstream
probes that gate NVIDIA-only kernels on "SM90+" resolve True on PPU 1.7. The
patch wrappers under ``vllm_sail/patch/enhancement`` must invert that answer
for exactly the (9, 0) + PPU combination and delegate verbatim everywhere
else. These cases keep that contract on CPU: the wrapper bodies are executed
against explicit stubs, and no test imports torch, vllm or the real platform.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable

import pytest

from tests.support.source import function

CUTE_DSL = "vllm_sail/patch/enhancement/cute_dsl_router.py"
SAMPLER = "vllm_sail/patch/enhancement/flashinfer_sampler.py"
ALLREDUCE = "vllm_sail/patch/enhancement/flashinfer_allreduce.py"
KDA = "vllm_sail/patch/enhancement/attention/glm5next_kda.py"
INDEXER = "vllm_sail/patch/enhancement/attention/indexer_topk.py"
FLASHMLA = "vllm_sail/patch/enhancement/attention/flashmla_sparse_backend.py"

# Each case names itself after the platform the wrapper must distinguish.
PLATFORMS = {
    "ppu-v900": (True, (9, 0)),
    "ppu-v95": (True, (8, 9)),
    "ppu-810e": (True, (8, 0)),
    "cuda-sm90": (False, (9, 0)),
}


class _Platform:
    def __init__(self, *, ppu: bool, capability: tuple[int, int] | None) -> None:
        self.ppu = ppu
        self.capability = capability

    def is_ppu(self) -> bool:
        return self.ppu

    def is_device_capability(self, capability: object) -> bool:
        return self.capability == tuple(capability)


def _platform(name: str) -> _Platform:
    ppu, capability = PLATFORMS[name]
    return _Platform(ppu=ppu, capability=capability)


def _logger() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        info_once=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )


# ---------------------------------------------------------------------------
# cute_dsl_router: CuTe DSL router GEMMs + GateLinear BF16x3 (4 patch targets)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("platform", "delegates"), list(PLATFORMS.items()))
def test_cute_dsl_availability_wrapper(platform: str, delegates: bool) -> None:
    calls: list[str] = []
    namespace = {
        "current_platform": _platform(platform),
        "logger": _logger(),
    }
    make_wrapper = function(CUTE_DSL, "_make_wrapper", namespace)
    wrapper = make_wrapper(
        "some.module", "ll_bf16_gemm", lambda: calls.append("up") or "upstream"
    )
    if platform == "ppu-v900":
        assert wrapper() is False
        assert calls == []
    else:
        assert wrapper() == "upstream"
        assert calls == ["up"]


def _gate_linear_namespace(platform: str) -> dict[str, object]:
    """Stub globals for the GateLinear wrappers, including the real shared
    predicate they close over (extracted from the same file, so the gate is
    the shipped one, not a re-implementation)."""
    namespace: dict[str, object] = {
        "current_platform": _platform(platform),
        "logger": _logger(),
    }
    namespace["_bf16x3_disabled_on_this_platform"] = function(
        CUTE_DSL, "_bf16x3_disabled_on_this_platform", namespace
    )
    return namespace


def test_gate_linear_warmup_registration_skipped_only_on_v900() -> None:
    for platform in PLATFORMS:
        calls: list[object] = []
        namespace = _gate_linear_namespace(platform)
        make_wrapper = function(CUTE_DSL, "_make_warmup_wrapper", namespace)
        wrapper = make_wrapper(
            lambda self, *args, _calls=calls, **kwargs: (
                _calls.append((self, args, kwargs)) or "registered"
            )
        )
        if platform == "ppu-v900":
            assert wrapper("self", 1, key=2) is None
            assert calls == []
        else:
            assert wrapper("self", 1, key=2) == "registered"
            assert calls == [("self", (1,), {"key": 2})]


def test_gate_linear_init_clears_bf16x3_flag_only_on_v900() -> None:
    def upstream_init(self: object) -> None:
        self.allow_bf16x3_router_gemm = True

    for platform in PLATFORMS:
        namespace = _gate_linear_namespace(platform)
        make_wrapper = function(CUTE_DSL, "_make_init_wrapper", namespace)
        wrapper = make_wrapper(upstream_init)
        obj = types.SimpleNamespace()
        wrapper(obj)
        if platform == "ppu-v900":
            assert obj.allow_bf16x3_router_gemm is False
        else:
            assert obj.allow_bf16x3_router_gemm is True


def test_gate_linear_init_leaves_unset_flag_unset() -> None:
    namespace = _gate_linear_namespace("ppu-v900")
    make_wrapper = function(CUTE_DSL, "_make_init_wrapper", namespace)
    wrapper = make_wrapper(lambda self: None)
    obj = types.SimpleNamespace()
    wrapper(obj)
    assert not hasattr(obj, "allow_bf16x3_router_gemm")


# ---------------------------------------------------------------------------
# flashinfer_sampler / flashinfer_allreduce: availability and backend gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("platform", "delegates"), list(PLATFORMS.items()))
def test_flashinfer_sampler_gate(platform: str, delegates: bool) -> None:
    calls: list[str] = []
    namespace = {
        "current_platform": _platform(platform),
        "logger": _logger(),
        "_upstream_supported": lambda: calls.append("up") or True,
    }
    probe = function(SAMPLER, "flashinfer_sampler_supported", namespace)
    if platform == "ppu-v900":
        assert probe() is False
        assert calls == []
    else:
        assert probe() is True
        assert calls == ["up"]


@pytest.mark.parametrize(("platform", "delegates"), list(PLATFORMS.items()))
def test_flashinfer_allreduce_gate(platform: str, delegates: bool) -> None:
    calls: list[object] = []

    def upstream_resolve(group: object) -> tuple[str, bool]:
        calls.append(group)
        return ("mnnvl", True)

    namespace = {
        "current_platform": _platform(platform),
        "logger": _logger(),
        "_upstream_resolve": upstream_resolve,
    }
    resolve = function(ALLREDUCE, "_resolve_fi_ar_backend", namespace)
    group = object()
    if platform == "ppu-v900":
        assert resolve(group) == (None, False)
        assert calls == []
    else:
        assert resolve(group) == ("mnnvl", True)
        assert calls == [group]


# ---------------------------------------------------------------------------
# glm5next_kda: FlashKDA prefill resolution
# ---------------------------------------------------------------------------


def _kda_namespace(platform: str) -> tuple[dict[str, object], list[tuple[object, ...]]]:
    calls: list[tuple[object, ...]] = []

    def upstream_resolve(
        backend: object,
        head_dim: object,
        dtype: object,
        lower_bound: object,
        state_dtype: object,
    ) -> str:
        calls.append((backend, head_dim, dtype, lower_bound, state_dtype))
        return f"upstream:{backend}"

    namespace = {
        "torch": types.SimpleNamespace(dtype=object(), float32=object()),
        "current_platform": _platform(platform),
        "logger": _logger(),
        "_upstream_resolve": upstream_resolve,
    }
    return namespace, calls


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("auto", "triton"), ("triton", "triton")],
)
def test_kda_v900_routes_to_triton(backend: str, expected: str) -> None:
    namespace, calls = _kda_namespace("ppu-v900")
    resolve = function(KDA, "_resolve_kda_prefill_backend", namespace)
    assert resolve(backend, 128, "bf16", -5.0) == expected
    assert calls == []


def test_kda_v900_rejects_flashkda_with_actionable_error() -> None:
    namespace, calls = _kda_namespace("ppu-v900")
    resolve = function(KDA, "_resolve_kda_prefill_backend", namespace)
    with pytest.raises(RuntimeError, match="_flashkda_C"):
        resolve("flashkda", 128, "bf16", -5.0)
    assert calls == []


@pytest.mark.parametrize("platform", ["ppu-v95", "ppu-810e", "cuda-sm90"])
@pytest.mark.parametrize(
    "backend", ["auto", "triton", "flashkda", "flashinfer", "bogus"]
)
def test_kda_other_platforms_delegate_verbatim(platform: str, backend: str) -> None:
    namespace, calls = _kda_namespace(platform)
    resolve = function(KDA, "_resolve_kda_prefill_backend", namespace)
    assert resolve(backend, 128, "bf16", -5.0, "state") == f"upstream:{backend}"
    assert calls == [(backend, 128, "bf16", -5.0, "state")]


def test_kda_v900_keeps_upstream_for_backends_outside_the_gate() -> None:
    namespace, calls = _kda_namespace("ppu-v900")
    resolve = function(KDA, "_resolve_kda_prefill_backend", namespace)
    assert resolve("flashinfer", 128, "bf16", -5.0) == "upstream:flashinfer"
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# indexer_topk: cooperative_topk exclusion on V900
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("platform", "delegates"), list(PLATFORMS.items()))
def test_cooperative_constraints_extend_only_on_v900(
    platform: str, delegates: bool
) -> None:
    namespace = {
        "current_platform": _platform(platform),
        "_original_cooperative_constraints": lambda self, logits, topk, rows: [
            "upstream-failure"
        ],
    }
    method = function(INDEXER, "_cooperative_constraints", namespace)
    failures = method(None, None, 2048, 4)
    if platform == "ppu-v900":
        assert failures[:1] == ["upstream-failure"]
        assert any("persistent_topk" in text for text in failures[1:])
    else:
        assert failures == ["upstream-failure"]


def test_cooperative_constraints_without_upstream_hook_still_gates() -> None:
    namespace = {
        "current_platform": _platform("ppu-v900"),
        "_original_cooperative_constraints": None,
    }
    method = function(INDEXER, "_cooperative_constraints", namespace)
    assert len(method(None, None, 2048, 4)) == 1

    namespace["current_platform"] = _platform("cuda-sm90")
    method = function(INDEXER, "_cooperative_constraints", namespace)
    assert method(None, None, 2048, 4) == []


# ---------------------------------------------------------------------------
# flashmla_sparse_backend: capability, NoPE-512 combination, small-head path
# ---------------------------------------------------------------------------


def _cap(major: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(major=major, minor=0)


def test_supports_compute_capability_ppu_majors() -> None:
    for ppu, majors, majors_ok in (
        (True, [8, 9, 10], True),
        (True, [12], False),
        (False, [8], False),
        (False, [9], True),
    ):
        namespace = {
            "current_platform": _Platform(ppu=ppu, capability=(8, 0)),
            "_upstream_supports_compute_capability": (
                lambda capability: capability.major == 9
            ),
        }
        probe = function(FLASHMLA, "supports_compute_capability", namespace)
        for major in majors:
            assert probe(None, _cap(major)) is majors_ok, (ppu, major)


def _combination(
    platform: str, upstream: Callable[[object], str] = lambda *a: "upstream"
):
    namespace = {
        "torch": types.SimpleNamespace(dtype=object()),
        "current_platform": _platform(platform),
        "_upstream_supports_combination": upstream,
    }
    method = function(FLASHMLA, "supports_combination", namespace)
    return method


def test_supports_combination_non_512_delegates() -> None:
    for platform in PLATFORMS:
        method = _combination(platform)
        assert (
            method(None, 256, "bf16", None, None, True, False, True, False, _cap(8))
            == "upstream"
        )


def test_supports_combination_512_off_v900_major_delegates() -> None:
    method = _combination("ppu-v900")
    assert (
        method(None, 512, "bf16", None, None, True, False, True, False, _cap(9))
        == "upstream"
    )


def test_supports_combination_512_quantized_cache_rejected() -> None:
    method = _combination("ppu-810e")
    reason = method(None, 512, "bf16", "fp8", None, True, False, True, False, _cap(8))
    assert reason is not None and "bf16 kv-cache" in reason


def test_supports_combination_512_rope_free_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    method = _combination("ppu-810e")

    def _config(rope_dim: int | None) -> types.ModuleType:
        hf = (
            types.SimpleNamespace(qk_rope_head_dim=rope_dim)
            if rope_dim is not None
            else object()
        )
        model_config = types.SimpleNamespace(hf_text_config=hf)
        module = types.ModuleType("vllm.config")
        module.get_current_vllm_config = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            model_config=model_config
        )
        return module

    vllm_stub = types.ModuleType("vllm")
    # Attribute-absent keeps the upstream default 64 (roped model) and is
    # rejected: only an explicit qk_rope_head_dim == 0 marks a rope-free model.
    for rope_dim, expect_none in ((0, True), (64, False), (None, False)):
        module = _config(rope_dim)
        monkeypatch.setitem(sys.modules, "vllm", vllm_stub)
        monkeypatch.setitem(sys.modules, "vllm.config", module)
        reason = method(
            None, 512, "bf16", None, None, True, False, True, False, _cap(8)
        )
        assert (reason is None) is expect_none, rope_dim


def test_small_head_fast_path_off_on_ppu_everywhere() -> None:
    upstream = lambda *args: True  # noqa: E731
    for platform in PLATFORMS:
        namespace = {
            "current_platform": _platform(platform),
            "_upstream_should_use_bf16_small_head_kernel": upstream,
        }
        method = function(FLASHMLA, "should_use_bf16_small_head_kernel", namespace)
        if PLATFORMS[platform][0]:
            assert method(None, 1024, 8) is False
        else:
            assert method(None, 1024, 8) is True


def test_small_head_fast_path_none_upstream_stays_conservative() -> None:
    namespace = {
        "current_platform": _platform("cuda-sm90"),
        "_upstream_should_use_bf16_small_head_kernel": None,
    }
    method = function(FLASHMLA, "should_use_bf16_small_head_kernel", namespace)
    assert method(None, 1024, 8) is False
