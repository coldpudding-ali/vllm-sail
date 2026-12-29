# SPDX-License-Identifier: Apache-2.0
"""Offline UT for the PR#229 fused norm-rope gate wiring.

CPU-only tier: no torch, no vLLM, no device. Covers the three pieces of
PR#229 that are decidable without a kernel:

* Lazy parsing and legacy aliases for the main, NVFP4 and output-scale switches; INT8 weights always use integer KV,
  while non-INT8 weights retain floating-point selection; DIRECT_INT_KV environment overrides are no longer recognized;
* ``fused_gate`` in ``vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py``:
  every gate branch (env, kv-record, platform, capability, the opt-in NVFP4
  capability/top-k checks, the PR#59 per-token-scale capability check, wheel
  probe, topology) and the fully-open report;
* the PR#59 output scale arms: ``VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE`` parsing
  and alias precedence, ``_output_scale_args`` for both arms (read live, so an
  A/B run flips only the environment), the ``_call_fused`` wheel-requirement
  error, and static wiring of ``_alloc_attn_out`` / ``_o_proj`` / both kernel
  call sites;
* the ``dsv41_kv_record`` patch module: non-PPU delegation, once-per-process
  env caching, the forensic log line, and the patch metadata (target, reason,
  and remove_when);
* the ``_select_dsv4_attn_cls`` selector patch: which attention class is
  returned for each (platform, selected, gate) combination.

Torch-dependent bodies (``_o_proj``, ``_dequant_fused_output``,
``_forward_{decode,prefill}_mega``) are intentionally out of scope here;
they are covered by the FlashMLA kernel UTs (PR#54, plus PR#59's
``--output-scale {block32,per-token}`` cases) and on-device smoke.

The one exception is the optional numerical tier at the bottom of this file:
``_wo_a_scale_mode`` and ``_dequant_fp8_per_channel`` are pure tensor helpers
with no kernel and no vLLM dependency, so they are executed against real torch
when it is installed and skipped explicitly when it is not. The CPU-only merge
gate therefore still passes without torch, vLLM or a device.
"""

from __future__ import annotations

import importlib.util
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from vllm_sail import envs

_REAL_FIND_SPEC = importlib.util.find_spec

_SWITCH_NAMES = (
    "VLLM_SAIL_FUSED_NORM_ROPE_ATTN",
    "VLLM_PPU_FUSED_NORM_ROPE_ATTN",
    "VLLM_SAIL_PPU_KV_MXFP8",
    "VLLM_PPU_PPU_KV_MXFP8",
    "VLLM_SAIL_PPU_KV_NVFP4",
    "VLLM_PPU_PPU_KV_NVFP4",
    "VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE",
    "VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE",
    "VLLM_SAIL_FUSED_ATTN_FP4_DIRECT",
    "VLLM_PPU_FUSED_ATTN_FP4_DIRECT",
)


@pytest.fixture(autouse=True)
def _clean_switch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SWITCH_NAMES:
        monkeypatch.delenv(name, raising=False)


def _config(
    heads: int = 64,
    groups: int = 8,
    tp: int = 8,
    *,
    nested: bool = False,
    sliding_window: int | None = None,
):
    hf = SimpleNamespace(num_attention_heads=heads, o_groups=groups)
    if sliding_window is not None:
        hf.sliding_window = sliding_window
    if nested:
        hf = SimpleNamespace(text_config=hf, num_attention_heads=None, o_groups=None)
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        lora_config=None,
    )


# ---------------------------------------------------------------------------
# env switch parsing
# ---------------------------------------------------------------------------


def test_new_switches_default_off() -> None:
    """Opt-in contract: unconfigured processes keep the baseline path."""
    assert envs.VLLM_SAIL_FUSED_NORM_ROPE_ATTN is False
    assert envs.VLLM_SAIL_PPU_KV_MXFP8 is False
    snapshot = envs.snapshot()
    assert snapshot["VLLM_SAIL_FUSED_NORM_ROPE_ATTN"] is False
    assert snapshot["VLLM_SAIL_PPU_KV_MXFP8"] is False
    assert snapshot["VLLM_SAIL_PPU_KV_NVFP4"] is False
    assert "VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV" not in snapshot


@pytest.mark.parametrize(
    ("sail", "ppu"),
    [
        ("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "VLLM_PPU_FUSED_NORM_ROPE_ATTN"),
        ("VLLM_SAIL_PPU_KV_MXFP8", "VLLM_PPU_PPU_KV_MXFP8"),
        ("VLLM_SAIL_PPU_KV_NVFP4", "VLLM_PPU_PPU_KV_NVFP4"),
        (
            "VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE",
            "VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE",
        ),
    ],
)
def test_switches_turn_on_via_either_name(
    monkeypatch: pytest.MonkeyPatch, sail: str, ppu: str
) -> None:
    for name in (sail, ppu):
        monkeypatch.setenv(name, "1")
        assert getattr(envs, sail) is True
        assert getattr(envs, ppu) is True
        monkeypatch.delenv(name)
        assert getattr(envs, sail) is False


@pytest.mark.parametrize(
    ("sail", "ppu"),
    [
        ("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "VLLM_PPU_FUSED_NORM_ROPE_ATTN"),
        ("VLLM_SAIL_PPU_KV_MXFP8", "VLLM_PPU_PPU_KV_MXFP8"),
        ("VLLM_SAIL_PPU_KV_NVFP4", "VLLM_PPU_PPU_KV_NVFP4"),
        (
            "VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE",
            "VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE",
        ),
    ],
)
def test_sail_name_takes_precedence_over_ppu_alias(
    monkeypatch: pytest.MonkeyPatch, sail: str, ppu: str
) -> None:
    monkeypatch.setenv(ppu, "0")
    monkeypatch.setenv(sail, "1")
    assert getattr(envs, sail) is True
    monkeypatch.setenv(sail, "0")
    monkeypatch.setenv(ppu, "1")
    assert getattr(envs, ppu) is False


# ---------------------------------------------------------------------------
# fused_gate
# ---------------------------------------------------------------------------


@pytest.fixture
def gate(modules, monkeypatch):
    logs = []
    warnings = []
    logger = SimpleNamespace(
        info_once=lambda msg, *a: logs.append((msg, a)),
        warning_once=lambda msg, *a: warnings.append((msg, a)),
    )
    probe_calls = []
    allocations = []
    synchronizations = []

    class Tensor:
        def __init__(self, shape, dtype, device):
            self.shape, self.dtype, self.device = shape, dtype, device

        def __setitem__(self, key, value):
            pass

    def allocate(shape, *, dtype, device):
        shape = (shape,) if isinstance(shape, int) else shape
        allocations.append((shape, dtype, device))
        return Tensor(shape, dtype, device)

    modules(
        "torch",
        int8="int8",
        int32="int32",
        float32="float32",
        bfloat16="bfloat16",
        device=lambda name, index: (name, index),
        no_grad=nullcontext,
        ones=allocate,
        zeros=allocate,
        cuda=SimpleNamespace(
            current_device=lambda: 0,
            device=lambda index: nullcontext(),
            synchronize=lambda index: synchronizations.append(index),
        ),
    )
    modules("vllm.logger", init_logger=lambda name: logger)
    modules(
        "vllm.model_executor.layers.fusion.quant_activation",
        QuantizedActivation=type("QuantizedActivation", (), {}),
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils",
        dequant_mxfp8_to_bf16=lambda weight, scale: weight,
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        kFp8DynamicTokenSym="kFp8DynamicTokenSym",
        kInt8DynamicTokenSym="kInt8DynamicTokenSym",
    )
    modules(
        "vllm.models.deepseek_v41.common.ops",
        combine_topk_swa_indices=lambda *a, **k: None,
        dequantize_and_gather_k_cache=lambda *a, **k: None,
    )
    modules("vllm.models.deepseek_v41.common.ops.fused_layout", WV_GROUP_SIZE=8)
    modules(
        "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn",
        _HEAD_DIM_V=512,
        _QUANT_GROUP=32,
        _ROPE_DIM=64,
        _token_slice=lambda out, start, end: out,
        alloc_mega_attn_output=lambda num_tokens, n_wv_group, device: SimpleNamespace(
            num_tokens=num_tokens, n_wv_group=n_wv_group, device=device
        ),
        DeepseekV4MegaAttnAttention=type("DeepseekV4MegaAttnAttention", (), {}),
        permute_on_load=lambda *args: None,
    )
    modules(
        "vllm.models.deepseek_v41.sparse_mla",
        DeepseekV4FlashMLABackend=type("DeepseekV4FlashMLABackend", (), {}),
    )
    modules("vllm.utils.math_utils", round_up=lambda x, y: -(-x // y) * y)
    modules("vllm.v1.worker.workspace", current_workspace_manager=lambda: None)
    platform = SimpleNamespace(
        is_ppu=lambda: True,
        get_device_capability=lambda device_id=0: SimpleNamespace(major=8, minor=9),
    )
    modules("vllm.platforms", current_platform=platform)
    module = load_patch("vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py")
    # Opt-in contract: gate tests explicitly enable both switches; the
    # default-off behaviour is asserted separately below.
    monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    from vllm_sail.models.deepseek_v41 import kv_mode

    def set_weights(int8):
        # Stub only the quantization predicate; test_v41_kv_mode covers the actual W8A8 export contract.
        monkeypatch.setattr(kv_mode, "uses_int8_w8a8", lambda cfg: int8)

    set_weights(False)

    def init_parent(self, *args, **kwargs):
        # Simulate the real parent reading the packed dtype during construction before allocating its cache.
        self.kv_cache_dtype = self.packed_kv_cache_dtype
        self.kv_mxfp8 = True
        self.compress_ratio = 2
        self.compressed_bytes_per_token = 288 if self._nvfp4_kv else 528
        self.swa_cache_layer = SimpleNamespace()

    monkeypatch.setattr(
        module.PPUDeepseekV4MegaAttnAttention.__bases__[0],
        "__init__",
        init_parent,
    )

    def set_capability(value):
        monkeypatch.setattr(
            platform, "get_device_capability", lambda device_id=0: value
        )

    def set_wheel(state: str) -> None:
        """state: missing | api | no-api | no-decode | import-error"""
        if state == "missing":
            monkeypatch.setattr(
                importlib.util,
                "find_spec",
                lambda name, *a, **k: (
                    None if name == "flash_mla" else _REAL_FIND_SPEC(name, *a, **k)
                ),
            )
            return
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **k: (
                SimpleNamespace(name=name)
                if name == "flash_mla"
                else _REAL_FIND_SPEC(name, *a, **k)
            ),
        )
        if state in (
            "api",
            "no-int8-prefill",
            "no-int8-decode",
            "no-packed-int8",
            "wrong-int8-output",
            "wrong-int8-shape",
            "wrong-scale-shape",
            "wrong-scale-dtype",
            "wrong-output-device",
        ):

            def entry(name, **kwargs):
                granularity = kwargs["num_per_channels"]
                probe_calls.append((name, granularity, kwargs))
                if (
                    state == f"no-int8-{name}"
                    or state == "no-packed-int8"
                    and granularity == -32
                ):
                    raise RuntimeError("unsupported num_per_channels")
                data = Tensor((1, 8, 4096), "int8", kwargs["q"].device)
                if state == "wrong-int8-output":
                    data.dtype = "bfloat16"
                elif state == "wrong-int8-shape":
                    data.shape = (1, 8, 512)
                elif state == "wrong-output-device":
                    data.device = ("cuda", 99)
                packed = granularity == -32
                scale = Tensor(
                    (1, 8, 32 if packed else 1),
                    "int32" if packed else "float32",
                    kwargs["q"].device,
                )
                if state == "wrong-scale-shape":
                    scale.shape = (1, 8, 2)
                elif state == "wrong-scale-dtype":
                    scale.dtype = "bfloat16"
                return data, scale, None

            modules(
                "flash_mla",
                fused_norm_rope_attn_rope_cast=SimpleNamespace(
                    prefill=lambda **kwargs: entry("prefill", **kwargs),
                    decode=lambda **kwargs: entry("decode", **kwargs),
                ),
            )
        elif state == "no-api":
            modules("flash_mla")
        elif state == "no-decode":
            modules(
                "flash_mla",
                fused_norm_rope_attn_rope_cast=SimpleNamespace(prefill=object()),
            )
        elif state == "import-error":
            monkeypatch.setitem(
                __import__("sys").modules, "flash_mla", None
            )  # import of flash_mla halts -> ImportError
        else:  # pragma: no cover - guard against typos in tests
            raise AssertionError(f"unknown wheel state {state!r}")

    return SimpleNamespace(
        module=module,
        platform=platform,
        logs=logs,
        warnings=warnings,
        set_capability=set_capability,
        set_wheel=set_wheel,
        set_weights=set_weights,
        probe_calls=probe_calls,
        allocations=allocations,
        synchronizations=synchronizations,
        monkeypatch=monkeypatch,
    )


def test_gate_closed_by_default_without_env_opt_in(gate) -> None:
    """Requirement: the fused path never runs on an unconfigured process."""
    gate.monkeypatch.delenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN")
    gate.monkeypatch.delenv("VLLM_SAIL_PPU_KV_MXFP8")
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-env:")
    assert (
        gate.module.PPUDeepseekV4MegaAttnAttention.is_available_for(_config()) is False
    )


def test_integer_weights_reject_per_token_without_switching_kv(gate):
    gate.set_weights(True)
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    config = _config(tp=1)
    assert gate.module._direct_int_kv(config) is True
    ok, report = gate.module.fused_gate(config)
    assert not ok and report.startswith("gate-direct-int-conflict:")


@pytest.mark.parametrize(
    "dimension",
    [
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ],
)
def test_direct_integer_gate_allows_parallelism(gate, dimension):
    """This gate allows TP/PP/PCP/DCP; admission does not establish device verification of those topologies."""
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel("api")
    config = _config(tp=1)
    setattr(config.parallel_config, dimension, 2)
    ok, report = gate.module.fused_gate(config)
    assert ok, report
    assert report.startswith("all gates open:")
    assert "direct_int_kv=" in report


@pytest.mark.parametrize("unsupported", ["capability", "connector", "lora"])
def test_direct_integer_gate_rejects_unsupported_configuration(gate, unsupported):
    gate.set_weights(True)
    gate.set_wheel("api")
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    config = _config(tp=1)
    if unsupported == "capability":
        gate.set_capability(SimpleNamespace(major=8, minor=9))
    else:
        setattr(
            config,
            "kv_transfer_config" if unsupported == "connector" else "lora_config",
            object(),
        )
    ok, report = gate.module.fused_gate(config)
    assert not ok and "gate-" in report


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("direct", [False, True])
def test_direct_integer_cache_spec_and_binding(
    gate, modules, monkeypatch, ratio, direct
):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Spec:
        state_content_bytes: int = 528
        page_size_padded: int | None = 65536
        block_size: int = 128
        tokens_per_state: int = ratio
        alignment: int = 512

    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    parent = cls.__bases__[0]
    source = object()
    typed = object()
    calls = []
    monkeypatch.setattr(
        parent, "get_compressed_kv_cache_spec", lambda *a: Spec(), raising=False
    )
    monkeypatch.setattr(
        parent,
        "bind_kv_cache",
        lambda obj, cache: setattr(obj, "kv_cache", cache),
        raising=False,
    )
    modules(
        "vllm_sail.models.deepseek_v41.ops.latent_store",
        int_kv_cache_view=lambda cache, width: calls.append((cache, width)) or typed,
    )
    layer = cls.__new__(cls)
    layer._direct_int_kv = direct
    layer.compressed_bytes_per_token = 288 if ratio == 2 else 528
    spec = layer.get_compressed_kv_cache_spec(object())
    assert spec.state_content_bytes == (
        layer.compressed_bytes_per_token if direct else 528
    )
    assert spec.page_size_padded == (None if direct else 65536)
    assert (spec.block_size, spec.tokens_per_state, spec.alignment) == (128, ratio, 512)
    layer.bind_kv_cache(source)
    assert layer.kv_cache is (typed if direct else source)
    assert calls == ([(source, layer.compressed_bytes_per_token)] if direct else [])


def test_int8_weight_bf16_mirror_and_cache_are_removed(gate):
    """Remove the INT8 BF16 comparison path; non-INT8 projections retain independent dequantization."""
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    assert not hasattr(cls, "_dequant_int8_wo_a")
    for method in ("__init__", "_o_proj"):
        body = _method_source(method)
        assert "_dequant_int8_wo_a" not in body
        assert "_wo_a_bf16_cache" not in body and "_wo_a_bf16_key" not in body


def test_direct_integer_decode_never_uses_staging_or_fp_view():
    body = _method_source("_forward_decode_direct_int")
    assert "stage_int_kv_packed" not in body and "_mxfp8_kv_view" not in body
    assert "mask_int_kv_indices" in body and "mask_int_kv_packed_indices" in body
    assert "k_cache=main.unsqueeze(-2)" in body and "extra_k_cache=extra" in body
    assert "int_kv_packed=packed_output" in body
    decode = _method_source("_forward_decode_mega")
    assert "_try_forward_decode_int_packed" not in decode
    assert decode.index("_forward_decode_direct_int(") < decode.index("_mxfp8_kv_view(")


def test_direct_integer_gate_open(gate):
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(tp=1))
    assert ok and "direct_int_kv=int8_swa_int4_ratio2" in report


@pytest.mark.parametrize(
    "state,stage",
    [
        ("no-int8-prefill", "prefill"),
        ("no-int8-decode", "decode"),
        ("no-packed-int8", "packed decode"),
        ("wrong-int8-output", "prefill"),
        ("wrong-int8-shape", "prefill"),
        ("wrong-scale-shape", "prefill"),
        ("wrong-scale-dtype", "prefill"),
        ("wrong-output-device", "prefill"),
    ],
)
def test_integer_startup_rejects_wheels_with_api_but_no_int8(gate, state, stage):
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel(state)
    config = _config(tp=1)
    ok, report = gate.module.fused_gate(config)
    assert not ok and report.startswith("gate-wheel-int8:")
    assert f"INT8 {stage} probe failed" in report
    with pytest.raises(
        ValueError, match="DIRECT_INT_KV startup rejected: gate-wheel-int8"
    ):
        gate.module.PPUDeepseekV4MegaAttnAttention(config)


def test_integer_startup_probe_cached_by_entry_device_and_process(gate, monkeypatch):
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel("api")
    config = _config(tp=1)
    for _ in range(2):
        assert gate.module.fused_gate(config)[0]
    assert [(name, granularity) for name, granularity, _ in gate.probe_calls] == [
        ("prefill", -4096),
        ("decode", -4096),
        ("decode", -32),
    ]
    assert gate.synchronizations == [0, 0, 0]
    monkeypatch.setattr(gate.module.torch.cuda, "current_device", lambda: 1)
    assert gate.module.fused_gate(config)[0]
    assert gate.synchronizations[-3:] == [1, 1, 1]
    pid = gate.module.os.getpid()
    monkeypatch.setattr(gate.module.os, "getpid", lambda: pid + 1)
    assert gate.module.fused_gate(config)[0]
    gate.set_wheel("api")
    assert gate.module.fused_gate(config)[0]
    assert len(gate.probe_calls) == 12


@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
def test_float_default_keeps_mxfp8_without_device_probe(gate, cap):
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.set_wheel("no-int8-prefill")
    config = _config(tp=1, sliding_window=130)
    ok, report = gate.module.fused_gate(config)
    assert ok and "compressed_kv=mxfp8_528B" in report
    layer = gate.module.PPUDeepseekV4MegaAttnAttention(config)
    assert layer._nvfp4_kv is False and layer.compressed_bytes_per_token == 528
    assert not gate.probe_calls and not gate.allocations


def test_invalid_integer_topology_does_not_launch_probe(gate):
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel("api")
    assert not gate.module.fused_gate(_config(heads=60))[0]
    assert not gate.probe_calls and not gate.allocations


def test_gate_env_switch_closes_first(gate) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "0")
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-env:")


def test_gate_kv_record_switch_closes(gate) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "0")
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-kvrecord:")


def test_gate_non_ppu_platform_closes(gate) -> None:
    gate.platform.is_ppu = lambda: False
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-platform:")


@pytest.mark.parametrize("cap", [None, (9, 0), (8, 6), (10, 0)])
def test_gate_capability_outside_ppu_sm80_sm89_closes(gate, cap) -> None:
    value = None if cap is None else SimpleNamespace(major=cap[0], minor=cap[1])
    gate.set_capability(value)
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-cap:")


@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
def test_gate_accepts_weight_mode_on_each_supported_capability(gate, cap) -> None:
    gate.set_weights(cap == (8, 0))
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config())
    assert ok
    assert report.startswith(f"all gates open: cap={cap[0]}.{cap[1]} ")


def test_lora_closes_fused_gate_before_the_wheel_probe(gate, monkeypatch) -> None:
    config = _config()
    config.lora_config = object()

    def forbidden(*args, **kwargs):
        raise AssertionError("LoRA config must not probe the fused wheel")

    monkeypatch.setattr(importlib.util, "find_spec", forbidden)
    ok, report = gate.module.fused_gate(config)
    assert not ok and report.startswith("gate-lora:")
    assert gate.module.PPUDeepseekV4MegaAttnAttention.is_available_for(config) is False


def test_gate_missing_wheel_closes(gate) -> None:
    gate.set_wheel("missing")
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report == "gate-wheel: flash_mla not installed"


@pytest.mark.parametrize("state", ["no-api", "no-decode"])
def test_gate_baseline_wheel_without_fused_api_closes(gate, state) -> None:
    gate.set_wheel(state)
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith(
        "gate-wheel: flash_mla lacks fused_norm_rope_attn_rope_cast"
    )


def test_gate_wheel_import_error_closes_with_repr(gate) -> None:
    gate.set_wheel("import-error")
    ok, report = gate.module.fused_gate(_config())
    assert not ok
    assert report.startswith("gate-wheel: flash_mla import failed:")


@pytest.mark.parametrize(
    ("heads", "groups", "tp"),
    [
        (60, 8, 8),  # heads not divisible by tp
        (64, 4, 8),  # o_groups not divisible by tp
        (64, 8, 16),  # local_heads=4 < WV_GROUP_SIZE
        (64, 16, 8),  # 4 local heads per local group, need exactly 8
        (64, 0, 8),  # no o_groups at all
    ],
)
def test_gate_topology_mismatch_closes(gate, heads, groups, tp) -> None:
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(heads, groups, tp))
    assert not ok
    assert report.startswith("gate-topology:")


def test_gate_fully_open_tp8_reports_padded_heads(gate) -> None:
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config())
    assert ok
    assert "tp=8 local_heads=8 padded_heads=64" in report


def test_gate_reads_nested_text_config(gate) -> None:
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(nested=True))
    assert ok
    assert "local_heads=8" in report


# ---------------------------------------------------------------------------
# Non-INT8 W8A8 weights retain the NVFP4/MXFP8 compressed-record choice
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("raw", ["0", "1"])
def test_gate_preserves_nvfp4_switch_but_integer_weights_take_priority(
    gate, int8, raw
) -> None:
    for switch in (
        "VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV",
        "VLLM_PPU_MEGA_ATTN_DIRECT_INT_KV",
        "VLLM_SAIL_PPU_KV_NVFP4",
        "VLLM_PPU_PPU_KV_NVFP4",
    ):
        gate.monkeypatch.setenv(switch, raw)
    gate.set_weights(int8)
    gate.set_capability(SimpleNamespace(major=8, minor=0 if int8 else 9))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=128))
    assert ok, report
    expected = (
        "int8_528B_or_int4_288B"
        if int8
        else ("nvfp4_288B" if raw == "1" else "mxfp8_528B")
    )
    assert f"compressed_kv={expected}" in report
    layer = gate.module.PPUDeepseekV4MegaAttnAttention(_config(tp=1))
    assert layer._direct_int_kv is int8
    assert layer._nvfp4_kv is (not int8 and raw == "1")
    assert layer.packed_kv_cache_dtype == (
        "nvfp4_ds_mla" if not int8 and raw == "1" else "fp8_ds_mla"
    )
    assert layer.compressed_bytes_per_token == (288 if int8 or raw == "1" else 528)


@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
@pytest.mark.parametrize("switch", ["VLLM_SAIL_PPU_KV_NVFP4", "VLLM_PPU_PPU_KV_NVFP4"])
@pytest.mark.parametrize("per_token", [False, True])
def test_float_mxfp8_override_preserves_capability_and_output_scale_gates(
    gate, cap, switch, per_token
):
    gate.monkeypatch.setenv(switch, "0")
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", str(int(per_token)))
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=130))
    if per_token and cap == (8, 0):
        assert not ok and report.startswith("gate-per-token-cap:")
    else:
        assert ok, report
        assert "compressed_kv=mxfp8_528B" in report
        assert (
            "output_scale=per_token_fp32" if per_token else "output_scale=auto"
        ) in report


@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
def test_gate_nvfp4_requires_capability_89(gate, cap) -> None:
    """The 288B record is written with the e2m1 PTX conversion (8.9 only)."""
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=128))
    if cap == (8, 9):
        assert ok
        assert "compressed_kv=nvfp4_288B" in report
    else:
        assert not ok
        assert report.startswith("gate-nvfp4-cap:")
        assert "8.9" in report


def test_gate_nvfp4_still_requires_the_mxfp8_swa_record(gate) -> None:
    """gate-kvrecord closes first: the main cache must stay 528B."""
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "0")
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=128))
    assert not ok
    assert report.startswith("gate-kvrecord:")


@pytest.mark.parametrize("window", [8, 64, 128, 2048])
def test_gate_nvfp4_accepts_topk_multiple_of_8(gate, window) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=window))
    assert ok
    assert "compressed_kv=nvfp4_288B" in report


@pytest.mark.parametrize("window", [1, 12, 130, 2050])
def test_gate_nvfp4_rejects_topk_not_multiple_of_8(gate, window) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=window))
    assert not ok
    assert report.startswith("gate-nvfp4-topk:")
    assert f"sliding_window={window}" in report


def test_gate_nvfp4_topk_check_reads_nested_text_config(gate) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(nested=True, sliding_window=130))
    assert not ok
    assert report.startswith("gate-nvfp4-topk:")


def test_gate_nvfp4_absent_window_does_not_close(gate) -> None:
    """Configs without sliding_window keep the pre-existing gate behaviour."""
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    gate.set_wheel("api")
    ok, _ = gate.module.fused_gate(_config())
    assert ok


def test_integer_weights_do_not_use_nvfp4_topk_alignment(gate) -> None:
    """Integer KV does not inherit floating-point FP4 topk alignment requirements."""
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config(sliding_window=130))
    assert ok
    assert "compressed_kv=int8_528B_or_int4_288B" in report


def test_packed_kv_cache_dtype_is_fixed_at_construction(gate) -> None:
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    gate.set_wheel("api")
    gate.set_weights(True)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    integer = cls(_config(tp=1))
    assert integer.packed_kv_cache_dtype == integer.kv_cache_dtype == "fp8_ds_mla"
    gate.set_weights(False)
    gate.set_capability(SimpleNamespace(major=8, minor=9))
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    fp4 = cls(vllm_config=_config())
    assert fp4.packed_kv_cache_dtype == fp4.kv_cache_dtype == "nvfp4_ds_mla"
    # The switch affects only newly constructed non-INT8 layers; existing caches must not be reinterpreted.
    gate.monkeypatch.setenv("VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV", "1")
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "0")
    fp8 = cls(_config())
    assert fp8.packed_kv_cache_dtype == fp8.kv_cache_dtype == "fp8_ds_mla"
    assert fp8.compressed_bytes_per_token == 528
    assert integer.packed_kv_cache_dtype == "fp8_ds_mla"
    assert fp4.packed_kv_cache_dtype == "nvfp4_ds_mla"
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    assert fp8.packed_kv_cache_dtype == "fp8_ds_mla"


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
def test_weight_default_drives_gate_and_parent_cache_allocation(gate, int8, cap):
    from vllm_sail.models.deepseek_v41 import kv_mode

    config = _config(tp=1, sliding_window=128)
    # test_v41_kv_mode verifies the actual quantization contract; check that every entry receives the same config here.
    gate.monkeypatch.setattr(
        kv_mode, "uses_int8_w8a8", lambda cfg: cfg is config and int8
    )
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(config)
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    supported = not int8 or cap == (8, 0)
    if not supported:
        assert not ok
        reason = "gate-direct-int-cap:" if int8 else "gate-nvfp4-cap:"
        assert report.startswith(reason)
        with pytest.raises(ValueError, match=reason):
            cls(vllm_config=config)
        return
    assert ok, report
    layer = cls(vllm_config=config)
    assert layer._direct_int_kv is int8
    assert layer._nvfp4_kv is False
    assert layer.compressed_bytes_per_token == (288 if int8 else 528)
    assert layer.packed_kv_cache_dtype == "fp8_ds_mla"
    assert getattr(layer.swa_cache_layer, "_direct_int_kv", False) is int8
    assert (
        "direct_int_kv=int8_swa_int4_ratio2" if int8 else "compressed_kv=mxfp8_528B"
    ) in report


def test_nvfp4_constructor_rejects_inconsistent_allocator(gate, monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    gate.set_wheel("api")

    def wrong_allocator(layer, *args, **kwargs):
        layer.kv_cache_dtype = "fp8_ds_mla"
        layer.kv_mxfp8 = True

    monkeypatch.setattr(cls.__bases__[0], "__init__", wrong_allocator)
    with pytest.raises(ValueError, match="NVFP4 KV requires nvfp4_ds_mla"):
        cls(_config())


def test_weight_selected_nvfp4_warns_about_accuracy_and_block_stride(gate) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    gate.set_wheel("api")
    cls(_config())
    assert len(gate.warnings) == 1
    msg = gate.warnings[0][0]
    assert "288B" in msg and "528B" in msg
    assert "lcm(528,288)=3168" in msg
    assert "Mixed-width page padding is supported" in msg
    assert "H64 generic direct kernel" in msg
    assert "accuracy" in msg


@pytest.mark.parametrize("int8", [False, True])
def test_weight_routing_keeps_backend_metadata_geometry(gate, int8) -> None:
    """Both KV encodings retain the same backend metadata contract."""
    gate.set_weights(int8)
    gate.set_capability(SimpleNamespace(major=8, minor=0 if int8 else 9))
    gate.set_wheel("api")
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    layer = cls(_config(tp=1))
    assert layer.backend_cls is gate.module.DeepseekV4FlashMLABackend


def test_decode_forensics_and_record_guard_are_wired() -> None:
    """Source-level regression: the ledger must show the live extra record.

    The decode body needs torch, so assert the wiring statically instead of
    executing it (same pattern as the int32 cast regression below).
    """
    import ast

    from tests.support.source import ROOT

    source = (ROOT / "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py").read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "PPUDeepseekV4MegaAttnAttention"
    )
    decode = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_forward_decode_mega"
    )
    body = ast.get_source_segment(source, decode) or ""
    assert "extra_kv_bytes=%d" in body, (
        "decode lost the extra_kv_bytes forensic field; the run ledger can no "
        "longer prove whether the 288B NVFP4 or the 528B MXFP8 record was live"
    )
    assert "self.compressed_bytes_per_token" in body, (
        "decode must check the compressed-record width pinned during construction"
    )
    assert "VLLM_SAIL_PPU_KV_NVFP4" not in body
    prop = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "packed_kv_cache_dtype"
    )
    prop_body = ast.get_source_segment(source, prop) or ""
    assert '"nvfp4_ds_mla"' in prop_body and '"fp8_ds_mla"' in prop_body
    assert "self._nvfp4_kv" in prop_body
    assert "VLLM_SAIL_PPU_KV_NVFP4" not in prop_body


def test_ppu_class_contract(gate) -> None:
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    # Non-INT8 weights default to MXFP8; backend metadata stays unchanged.
    assert cls.backend_cls is gate.module.DeepseekV4FlashMLABackend
    gate.set_wheel("api")
    instance = cls(_config())
    assert instance.packed_kv_cache_dtype == "fp8_ds_mla"
    # v1.1 pins: per-32 packed UE8M0 recipe, no TMA-aligned scales.
    assert instance._einsum_recipe == (1, 1, 32)
    assert instance._tma_aligned_scales is False
    assert gate.module._PPU_EINSUM_RECIPE == (1, 1, 32)
    # is_available_for mirrors fused_gate.
    gate.set_wheel("api")
    assert cls.is_available_for(_config()) is True
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "0")
    assert cls.is_available_for(_config()) is False


# ---------------------------------------------------------------------------
# dsv41_kv_record patch module
# ---------------------------------------------------------------------------


@pytest.fixture
def kv_record(modules, patch_utils_module, monkeypatch):
    logs = []
    logger = SimpleNamespace(info=lambda msg, *a: logs.append((msg, a)))
    modules("vllm.logger", init_logger=lambda name: logger)
    upstream_calls = []

    def upstream():
        upstream_calls.append(1)
        return "upstream-record"

    class SWACache:
        def bind_kv_cache(self, cache):
            self.kv_cache = cache

    attention_stub = modules(
        "vllm.models.deepseek_v41.attention",
        _use_v41_mxfp8_kv_record=upstream,
        DeepseekV4SWACache=SWACache,
    )
    platform = SimpleNamespace(is_ppu=lambda: True)
    modules("vllm.platforms", current_platform=platform)
    module = load_patch("vllm_sail/patch/enhancement/attention/dsv41_kv_record.py")
    return SimpleNamespace(
        module=module,
        patched=module._use_v41_mxfp8_kv_record,
        attention_stub=attention_stub,
        platform=platform,
        logs=logs,
        upstream_calls=upstream_calls,
        registry=patch_utils_module.PATCH_REGISTRY,
        marker=patch_utils_module.PATCH_MARKER,
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("direct", [False, True])
def test_swa_direct_binding_is_explicit_and_keeps_source(kv_record, modules, direct):
    source = object()
    int_view = object()
    calls = []

    def view(cache, width):
        calls.append((cache, width))
        return int_view

    modules("vllm_sail.models.deepseek_v41.ops.latent_store", int_kv_cache_view=view)
    cache = kv_record.attention_stub.DeepseekV4SWACache()
    cache._direct_int_kv = direct
    cache.bind_kv_cache(source)
    assert cache.kv_cache is (int_view if direct else source)
    assert calls == ([(source, 528)] if direct else [])
    if direct:
        assert cache._kv_encoding == "int8_ue8m0_per32"


def test_kv_record_non_ppu_delegates_upstream(kv_record) -> None:
    kv_record.platform.is_ppu = lambda: False
    assert kv_record.patched() == "upstream-record"
    assert kv_record.upstream_calls == [1]
    assert kv_record.logs == []


def test_kv_record_ppu_default_false_with_forensic_log(kv_record) -> None:
    assert kv_record.patched() is False
    assert kv_record.upstream_calls == []
    assert kv_record.logs == [
        ("[VLLM_SAIL] kv_mxfp8=%s kv_bytes_per_token=%d", (False, 584))
    ]
    # Cached: a second call neither re-reads nor re-logs.
    assert kv_record.patched() is False
    assert len(kv_record.logs) == 1


def test_kv_record_opt_in_selects_528(kv_record) -> None:
    kv_record.monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    assert kv_record.patched() is True
    assert kv_record.logs == [
        ("[VLLM_SAIL] kv_mxfp8=%s kv_bytes_per_token=%d", (True, 528))
    ]


def test_kv_record_env_read_once_per_process(kv_record) -> None:
    assert kv_record.patched() is False
    kv_record.monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    assert kv_record.patched() is False


def test_kv_record_patch_metadata(kv_record) -> None:
    target = "vllm.models.deepseek_v41.attention._use_v41_mxfp8_kv_record"
    # The module attribute was replaced on the (stubbed) upstream module.
    assert kv_record.attention_stub._use_v41_mxfp8_kv_record is kv_record.patched
    # The replacement remembers the original for drift tooling.
    originals = getattr(kv_record.patched, kv_record.marker, None)
    assert originals is not None and target in originals
    assert callable(originals[target])
    records = [r for r in kv_record.registry if r.target == target]
    assert records, "dsv41_kv_record did not register a PatchRecord"
    record = records[-1]
    assert record.kind == "module"
    assert record.remove_when.strip()
    assert record.reason.strip()


# ---------------------------------------------------------------------------
# _select_dsv4_attn_cls selector patch
# ---------------------------------------------------------------------------


@pytest.fixture
def selector(modules, patch_utils_module):
    logs = []
    logger = SimpleNamespace(info_once=lambda msg, *a: logs.append((msg, a)))
    modules("vllm.logger", init_logger=lambda name: logger)
    upstream_flashmla = type("UpstreamFlashMLAAttention", (), {})
    modules(
        "vllm.models.deepseek_v41.nvidia.flashmla",
        DeepseekV4FlashMLAAttention=upstream_flashmla,
    )
    state = {"selected": upstream_flashmla, "calls": []}

    def original(vllm_config):
        state["calls"].append(vllm_config)
        return state["selected"]

    def original_scale_name(vllm_config, expert_dtype):
        return "upstream-scale-name"

    model_stub = modules(
        "vllm.models.deepseek_v41.nvidia.model",
        _select_dsv4_attn_cls=original,
        _linear_scale_param_name=original_scale_name,
    )
    platform = SimpleNamespace(is_ppu=lambda: True)
    modules("vllm.platforms", current_platform=platform)
    baseline = type("DeepseekV41FlashMLAAttention", (), {})
    modules(
        "vllm_sail.models.deepseek_v41.flashmla",
        DeepseekV41FlashMLAAttention=baseline,
    )
    upstream_mega = type("DeepseekV4MegaAttnAttention", (), {})
    modules(
        "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn",
        DeepseekV4MegaAttnAttention=upstream_mega,
    )
    ppu_fused = type("PPUDeepseekV4MegaAttnAttention", (), {})
    gate_state = {"result": (True, "all gates open: test"), "calls": []}

    def fake_gate(vllm_config):
        gate_state["calls"].append(vllm_config)
        return gate_state["result"]

    modules(
        "vllm_sail.models.deepseek_v41.flash_mla_mega_attn",
        PPUDeepseekV4MegaAttnAttention=ppu_fused,
        fused_gate=fake_gate,
    )
    modules(
        "vllm.models.deepseek_v41.common.engram",
        Engram=type("Engram", (), {"forward": lambda self, *args: None}),
    )
    module = load_patch("vllm_sail/patch/enhancement/models/deepseek_v41.py")
    return SimpleNamespace(
        select=module._select_dsv4_attn_cls,
        model_stub=model_stub,
        platform=platform,
        logs=logs,
        state=state,
        gate_state=gate_state,
        registry=patch_utils_module.PATCH_REGISTRY,
        marker=patch_utils_module.PATCH_MARKER,
        classes=SimpleNamespace(
            upstream_flashmla=upstream_flashmla,
            upstream_mega=upstream_mega,
            baseline=baseline,
            ppu_fused=ppu_fused,
        ),
    )


def test_selector_non_ppu_passthrough(selector) -> None:
    selector.platform.is_ppu = lambda: False
    other = type("Other", (), {})
    selector.state["selected"] = other
    config = object()
    assert selector.select(config) is other
    assert selector.state["calls"] == [config]
    assert selector.gate_state["calls"] == []


def test_selector_ppu_gate_open_returns_fused_class(selector) -> None:
    config = object()
    assert selector.select(config) is selector.classes.ppu_fused
    assert selector.gate_state["calls"] == [config]
    assert any("PPUDeepseekV4MegaAttnAttention" in msg for msg, _ in selector.logs)


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("failure", ["gate", "foreign", "lora"])
def test_selector_weight_routing_never_silently_falls_back(
    selector, monkeypatch, int8, failure
):
    from vllm_sail.models.deepseek_v41 import kv_mode

    config = _config()
    monkeypatch.setattr(kv_mode, "uses_int8_w8a8", lambda cfg: cfg is config and int8)
    monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    if not int8:
        monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    assert selector.select(config) is selector.classes.ppu_fused
    if failure == "gate":
        selector.gate_state["result"] = (False, "gate-cap: unsupported")
    elif failure == "foreign":
        selector.state["selected"] = type("ForeignAttention", (), {})
    else:
        config.lora_config = object()
    mode = "DIRECT_INT_KV" if int8 else "NVFP4_KV"
    with pytest.raises(ValueError, match=f"{mode} startup rejected"):
        selector.select(config)


@pytest.mark.parametrize("int8", [False, True])
def test_selector_weight_routing_does_not_affect_non_ppu(selector, monkeypatch, int8):
    from vllm_sail.models.deepseek_v41 import kv_mode

    monkeypatch.setattr(kv_mode, "uses_int8_w8a8", lambda cfg: int8)
    selector.platform.is_ppu = lambda: False
    monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    monkeypatch.setenv("VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV", "1")
    assert selector.select(_config()) is selector.classes.upstream_flashmla
    assert selector.gate_state["calls"] == []


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("disabled", ["FUSED_NORM_ROPE_ATTN", "PPU_KV_MXFP8"])
def test_selector_master_switches_keep_baseline_with_old_overrides(
    selector, monkeypatch, int8, disabled
):
    from vllm_sail.models.deepseek_v41 import kv_mode

    monkeypatch.setattr(kv_mode, "uses_int8_w8a8", lambda cfg: int8)
    for suffix in ("FUSED_NORM_ROPE_ATTN", "PPU_KV_MXFP8"):
        monkeypatch.setenv("VLLM_SAIL_" + suffix, "0" if suffix == disabled else "1")
    monkeypatch.setenv("VLLM_SAIL_MEGA_ATTN_DIRECT_INT_KV", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    selector.gate_state["result"] = (False, "gate-env: disabled")
    assert selector.select(_config()) is selector.classes.baseline


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("failure", ["gate", "foreign", "lora"])
@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize("raw", [None, "0"])
def test_selector_nvfp4_off_keeps_float_fallback_but_not_integer_fallback(
    selector, monkeypatch, int8, failure, prefix, raw
):
    from vllm_sail.models.deepseek_v41 import kv_mode

    monkeypatch.setattr(kv_mode, "uses_int8_w8a8", lambda cfg: int8)
    monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_MXFP8", "1")
    if raw is not None:
        monkeypatch.setenv(prefix + "_PPU_KV_NVFP4", raw)
    config = _config()
    assert selector.select(config) is selector.classes.ppu_fused
    expected = selector.classes.baseline
    if failure == "gate":
        selector.gate_state["result"] = (False, "gate-wheel: unavailable")
    elif failure == "foreign":
        expected = type("ForeignAttention", (), {})
        selector.state["selected"] = expected
    else:
        config.lora_config = object()
    if int8:
        with pytest.raises(ValueError, match="DIRECT_INT_KV startup rejected"):
            selector.select(config)
    else:
        assert selector.select(config) is expected


def test_selector_ppu_gate_closed_falls_back_to_baseline(selector) -> None:
    selector.gate_state["result"] = (False, "gate-cap: capability (9,0)")
    assert selector.select(object()) is selector.classes.baseline
    assert any("gate closed" in msg for msg, _ in selector.logs)


def test_selector_upstream_mega_selection_also_gated(selector) -> None:
    selector.state["selected"] = selector.classes.upstream_mega
    assert selector.select(object()) is selector.classes.ppu_fused
    selector.gate_state["result"] = (False, "gate-wheel: flash_mla not installed")
    assert selector.select(object()) is selector.classes.baseline


def test_selector_baseline_selection_kept_when_gate_closed(selector) -> None:
    selector.state["selected"] = selector.classes.baseline
    selector.gate_state["result"] = (False, "gate-env: off")
    assert selector.select(object()) is selector.classes.baseline
    assert len(selector.gate_state["calls"]) == 1


def test_selector_foreign_class_never_gated(selector) -> None:
    other = type("FlashInferAttention", (), {})
    selector.state["selected"] = other
    assert selector.select(object()) is other
    assert selector.gate_state["calls"] == []


@pytest.mark.upstream_source
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize(
    "backend", [None, "FLASHMLA_MEGA_ATTN_DSV41", "FLASHMLA_SPARSE"]
)
def test_actual_selector_lora_fallback_is_not_promoted_back_to_fused(
    gate, selector, monkeypatch, upstream_source_root, lora, nvfp4, backend
):
    from tests.support.source import function

    names = (
        "FLASHINFER_MLA_SPARSE",
        "FLASHINFER_MLA_SPARSE_SM120",
        "FLASHINFER_MLA_SPARSE_DSV4",
        "FLASHINFER_MLA_SPARSE_DSV41",
        "FLASHMLA_MEGA_ATTN_DSV41",
        "FLASHMLA_SPARSE",
        "FLASHMLA_SPARSE_DSV4",
        "FLASHMLA_SPARSE_DSV41",
    )
    enum = SimpleNamespace(**{name: object() for name in names})
    monkeypatch.setattr(
        selector.classes.upstream_mega,
        "is_available_for",
        lambda _: True,
        raising=False,
    )
    original = function(
        upstream_source_root / "vllm/models/deepseek_v41/nvidia/model.py",
        "_select_dsv4_attn_cls",
        {
            "AttentionBackendEnum": enum,
            "is_ampere": lambda: False,
            "is_hopper": lambda: False,
            "current_platform": gate.platform,
            "DeepseekV4FlashMLAAttention": selector.classes.upstream_flashmla,
            "DeepseekV4MegaAttnAttention": selector.classes.upstream_mega,
        },
    )
    target = "vllm.models.deepseek_v41.nvidia.model._select_dsv4_attn_cls"
    monkeypatch.setitem(getattr(selector.select, selector.marker), target, original)
    provider = sys.modules["vllm_sail.models.deepseek_v41.flash_mla_mega_attn"]
    monkeypatch.setattr(provider, "fused_gate", gate.module.fused_gate)
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", str(int(nvfp4)))
    gate.set_wheel("api")
    config = _config()
    config.lora_config = object() if lora else None
    config.attention_config = SimpleNamespace(
        backend=getattr(enum, backend) if backend else None
    )
    config.parallel_config.prefill_context_parallel_size = 1
    if lora:
        assert original(config) is selector.classes.upstream_flashmla
        if nvfp4:
            # A fused-only encoding cannot silently switch to the baseline layout.
            with pytest.raises(
                ValueError, match="NVFP4_KV startup rejected: gate-lora:"
            ):
                selector.select(config)
            return
    assert selector.select(config) is (
        selector.classes.baseline if lora else selector.classes.ppu_fused
    )
    if lora:
        assert any("gate-lora:" in args[0] for _, args in selector.logs)


def test_selector_patch_metadata(selector) -> None:
    target = "vllm.models.deepseek_v41.nvidia.model._select_dsv4_attn_cls"
    assert selector.model_stub._select_dsv4_attn_cls is selector.select
    originals = getattr(selector.select, selector.marker, None)
    assert originals is not None and target in originals
    records = [r for r in selector.registry if r.target == target]
    assert records, "selector patch did not register a PatchRecord"


# ---------------------------------------------------------------------------
# int32 positions cast regression (runtime bug found on lingjun-08, 2026-11-12)
# ---------------------------------------------------------------------------


def test_forward_mega_methods_cast_positions_to_int32() -> None:
    """vllm main (8b10bda) forwards the runner's int64 positions unchanged.

    The PPU fused kernel enforces int32 (``KU_CHECK_DTYPE(token_positions,
    torch::kInt32)``), so both PPU forward methods must defensively cast
    before the kernel call; without it the server dies in warmup with
    ``RuntimeError: token_positions must have dtype torch::kInt32``.
    """
    import ast

    from tests.support.source import ROOT

    source = (ROOT / "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py").read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "PPUDeepseekV4MegaAttnAttention"
    )
    for name in ("_forward_decode_mega", "_forward_prefill_mega"):
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        body_source = ast.get_source_segment(source, method) or ""
        assert "positions_int32.to(torch.int32)" in body_source, (
            f"{name} lost the defensive int32 cast for token_positions; the "
            "PPU fused kernel rejects int64 positions (seen on lingjun-08)."
        )


# ---------------------------------------------------------------------------
# PR#59 per-token FP32 output scale arm (FlashMLA-for-sail 7bce34f)
# ---------------------------------------------------------------------------


def _method_source(name: str) -> str:
    """Source of a PPU mega-attention method, for torch-free wiring checks."""
    import ast

    from tests.support.source import ROOT

    source = (ROOT / "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py").read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "PPUDeepseekV4MegaAttnAttention"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return ast.get_source_segment(source, method) or ""


def test_per_token_scale_switch_defaults_off() -> None:
    """Opt-in contract: the default arm stays byte-identical to PR#54."""
    assert envs.VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE is False
    assert envs.snapshot()["VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE"] is False


def test_per_token_scale_group_is_the_wv_row_width(gate) -> None:
    """PR#59 selects the per-token format with num_per_channels == 8 * 512."""
    assert gate.module._PER_TOKEN_SCALE_GROUP == 8 * 512 == 4096


def test_output_scale_args_default_arm_is_the_pr54_contract(gate) -> None:
    assert gate.module._output_scale_args() == {
        "num_per_channels": 32,
        "use_tma_aligned_col_major_sf": True,
        "round_sf": True,
        "use_packed_ue8m0": True,
    }


def test_output_scale_args_per_token_arm_clears_every_flag(gate) -> None:
    """The kernel rejects mixed combinations, so all three flags must flip."""
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    assert gate.module._output_scale_args() == {
        "num_per_channels": 4096,
        "use_tma_aligned_col_major_sf": False,
        "round_sf": False,
        "use_packed_ue8m0": False,
    }


def test_output_scale_args_are_read_live_not_cached(gate) -> None:
    """A/B flips only the env var: one code tree, one wheel, both arms."""
    assert gate.module._output_scale_args()["num_per_channels"] == 32
    gate.monkeypatch.setenv("VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    assert gate.module._output_scale_args()["num_per_channels"] == 4096
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    assert gate.module._output_scale_args()["num_per_channels"] == 32


def test_gate_closes_floating_per_token_mode_on_sm80(gate) -> None:
    gate.set_wheel("api")
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    ok, report = gate.module.fused_gate(_config())
    assert ok is False
    # Default MXFP8 supports SM80; explicit float per-token output still needs SM89.
    assert report.startswith("gate-per-token-cap:")
    assert "8.9" in report


def test_gate_keeps_per_token_arm_open_on_sm89(gate) -> None:
    gate.set_wheel("api")
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    ok, report = gate.module.fused_gate(_config())
    assert ok is True
    assert report.startswith("all gates open: cap=8.9 ")
    assert "output_scale=per_token_fp32" in report


def test_gate_open_report_names_the_default_arm(gate) -> None:
    gate.set_wheel("api")
    ok, report = gate.module.fused_gate(_config())
    assert ok is True
    assert "output_scale=auto" in report


def test_per_token_switch_alone_does_not_enable_the_fused_path(gate) -> None:
    """The master switch still governs; the scale switch only picks the arm."""
    gate.set_wheel("api")
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_NORM_ROPE_ATTN", "0")
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")
    ok, report = gate.module.fused_gate(_config())
    assert ok is False
    assert report.startswith("gate-env:")


def test_alloc_attn_out_is_arm_aware() -> None:
    """The per-token arm needs its own float32 buffer, not upstream's int32."""
    body = _method_source("_alloc_attn_out")
    for needle in (
        "alloc_mega_attn_output",
        "_per_token_scale(self._uses_channelwise_o_proj)",
        "torch.float32",
        "kFp8DynamicTokenSym",
        "replace(",
    ):
        assert needle in body, f"_alloc_attn_out lost {needle!r}"


@pytest.mark.parametrize(
    (
        "weight_dtype",
        "scale_dtype",
        "scale_shape",
        "k_stride",
        "minor",
        "has_einsum",
        "expected",
    ),
    [
        ("float8_e4m3fn", "float32", (1024, 1), 1, 9, True, True),
        ("float8_e4m3fn", "float32", (1024,), 1, 9, True, True),
        ("float8_e4m3fn", "uint8", (1024, 128), 1, 9, True, False),
        ("bfloat16", None, None, 1, 9, True, False),
        ("float8_e4m3fn", "float32", (1024, 1), 1, 9, False, False),
        ("float8_e4m3fn", "float32", (1024, 1), 1, 0, True, False),
        ("float8_e4m3fn", "float32", (1024, 1), 2, 9, True, False),
    ],
)
def test_loaded_wo_a_selects_attention_output_format(
    gate,
    modules,
    weight_dtype,
    scale_dtype,
    scale_shape,
    k_stride,
    minor,
    has_einsum,
    expected,
) -> None:
    from unittest.mock import Mock

    gate.set_capability(SimpleNamespace(major=8, minor=minor))
    torch = gate.module.torch
    torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.uint8 = (
        object(),
        object(),
        object(),
        object(),
    )
    probe = Mock(return_value=has_einsum)
    modules("vllm_sail.utils.deep_gemm", has_fp8_einsum=probe)
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer.n_local_groups, layer.o_lora_rank = 1, 1024
    layer.wo_a = SimpleNamespace(
        weight=SimpleNamespace(
            shape=(1024, 4096),
            dtype=getattr(torch, weight_dtype),
            stride=lambda _dim: k_stride,
        ),
        weight_scale=(
            None
            if scale_dtype is None
            else SimpleNamespace(shape=scale_shape, dtype=getattr(torch, scale_dtype))
        ),
    )
    layer.process_weights_after_loading(torch.bfloat16)
    assert layer._uses_channelwise_o_proj is expected
    args = gate.module._output_scale_args(layer._uses_channelwise_o_proj)
    assert args["num_per_channels"] == (4096 if expected else 32)
    assert args["use_packed_ue8m0"] is not expected
    if scale_dtype != "float32" or minor != 9 or k_stride != 1:
        probe.assert_not_called()


def test_fp8_o_proj_passes_attention_data_and_scale_to_einsum(gate, modules):
    from unittest.mock import MagicMock, Mock

    module = gate.module
    torch = module.torch
    torch.bfloat16, torch.float8_e4m3fn, torch.float32 = object(), object(), object()
    torch.empty = Mock()
    einsum = Mock()
    torch.ops = SimpleNamespace(
        vllm=SimpleNamespace(deepseek_v4_fp8_channel_einsum=einsum)
    )
    gate.set_capability(SimpleNamespace(major=8, minor=9))
    modules("vllm_sail.utils.deep_gemm", has_fp8_einsum=lambda: True)
    gate.monkeypatch.setattr(
        module, "_dequant_fused_output", Mock(side_effect=AssertionError)
    )
    attn_out = module.QuantizedActivation()
    attn_out.data = MagicMock(shape=(3, 8, 4096), ndim=3, dtype=torch.float8_e4m3fn)
    attn_out.scale = MagicMock(shape=(3, 8, 1), dtype=torch.float32)
    layer = module.PPUDeepseekV4MegaAttnAttention.__new__(
        module.PPUDeepseekV4MegaAttnAttention
    )
    layer.n_local_groups, layer.n_wv_group = 1, 8
    layer.o_lora_rank, layer._o_proj_block_size = 1024, 32
    layer._einsum_recipe = (1, 1, 32)
    layer._wo_b_proj = Mock()
    layer.wo_a = SimpleNamespace(
        weight=Mock(shape=(1024, 4096), ndim=2, dtype=torch.float8_e4m3fn),
        weight_scale=Mock(shape=(1024, 1), dtype=torch.float32),
    )
    layer.wo_a.weight.stride.return_value = 1
    layer.wo_a.weight_scale.numel.return_value = 1024
    layer.process_weights_after_loading(torch.bfloat16)

    assert layer._o_proj(attn_out, None) is layer._wo_b_proj.return_value
    einsum.assert_called_once_with(
        attn_out.data.__getitem__.return_value,
        attn_out.scale.__getitem__.return_value,
        layer.wo_a.weight.view.return_value,
        layer.wo_a.weight_scale.reshape.return_value,
        torch.empty.return_value,
        "bhr,hdr->bhd",
        [1, 1, 4096],
    )
    attn_out.data.__getitem__.assert_called_once_with((slice(None), slice(None, 1)))
    attn_out.scale.__getitem__.assert_called_once_with((slice(None), slice(None, 1)))
    layer.wo_a.weight.view.assert_called_once_with(1, 1024, 4096)
    layer.wo_a.weight_scale.reshape.assert_called_once_with(1, 1024, 1)


def test_o_proj_asserts_the_selected_scale_format() -> None:
    body = _method_source("_o_proj")
    for needle in ("_per_token_scale(channelwise)", "torch.float32", "torch.int32"):
        assert needle in body, f"_o_proj lost the arm-aware check {needle!r}"


def test_both_call_sites_share_the_output_scale_args() -> None:
    """No call site may hardcode one arm's flags independently."""
    for name in ("_forward_decode_mega", "_forward_prefill_mega"):
        body = _method_source(name)
        entry = "decode" if name == "_forward_decode_mega" else "prefill"
        assert f'**self._fused_output_args("{entry}")' in body, (
            f"{name} no longer takes the dtype-aware output-format arguments"
        )
        assert "self._store_attn_output(" in body
        assert "num_per_channels=" not in body, (
            f"{name} hardcodes num_per_channels; the two arms must stay "
            "selectable from one place"
        )
        assert "_call_fused(" in body, f"{name} bypasses the wheel-error wrapper"


def test_call_fused_names_the_wheel_requirement_on_format_rejection(gate) -> None:
    def reject(**kwargs):
        raise RuntimeError("num_per_channels == 32")

    gate.monkeypatch.setattr(gate.module, "_API", SimpleNamespace(decode=reject))
    with pytest.raises(RuntimeError, match="PR#59"):
        gate.module._call_fused("decode", **gate.module._output_scale_args(True))


def test_call_fused_does_not_relabel_default_arm_errors(gate) -> None:
    def reject(**kwargs):
        raise RuntimeError("num_per_channels == 32")

    gate.monkeypatch.setattr(gate.module, "_API", SimpleNamespace(decode=reject))
    with pytest.raises(RuntimeError) as exc:
        gate.module._call_fused("decode", num_per_channels=32)
    assert "PR#59" not in str(exc.value)


def test_call_fused_reraises_unrelated_errors_unchanged(gate) -> None:
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")

    def boom(**kwargs):
        raise RuntimeError("token_positions must have dtype torch::kInt32")

    gate.monkeypatch.setattr(gate.module, "_API", SimpleNamespace(decode=boom))
    with pytest.raises(RuntimeError, match="token_positions"):
        gate.module._call_fused("decode")


@pytest.mark.parametrize("entry", ["prefill", "decode"])
def test_prefill_and_integer_kv_keep_original_dispatch(gate, entry):
    gate.monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_FP4_DIRECT", "1")
    api = SimpleNamespace(DECODE_METADATA_ABI=1)
    setattr(api, entry, lambda **kw: kw)
    gate.monkeypatch.setattr(gate.module, "_API", api)
    kwargs = dict(num_per_channels=-4096, extra_k_cache=object())
    assert gate.module._call_fused(entry, **kwargs) == kwargs


# ---------------------------------------------------------------------------
# per-channel wo_a scales: shape-aware load permutation + per-channel dequant
# ---------------------------------------------------------------------------
#
# An FP8 weight-per-channel checkpoint (``fp8_channelwise_layers``) stores one
# scale per output row, so ``wo_a.weight_scale`` has a size-1 K axis while
# upstream unconditionally registers the 128-entry per-32 chunk permutation on
# it; loading aborted with ``output with shape [rows, 1] doesn't match the
# broadcast shape [rows, 128]``. The patch makes ``permute_on_load`` skip the
# permutation for that geometry and keeps every other geometry delegated.
#
# The dequantization recipe itself needs torch, so it is pinned statically
# here (same pattern as the int32-cast regression above) and verified on device.


@pytest.fixture
def permute_patch(modules, patch_utils_module):
    """Load the shape-aware ``permute_on_load`` patch against a stub target."""
    logs = []
    logger = SimpleNamespace(info_once=lambda msg, *a: logs.append((msg, a)))
    modules("vllm.logger", init_logger=lambda name: logger)
    calls = []

    def permute_on_load(param, perm, dim):
        calls.append((param, perm, dim))

    modules(
        "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn",
        permute_on_load=permute_on_load,
    )
    module = load_patch("vllm_sail/patch/enhancement/deepseek_v41_fused_layout.py")
    return SimpleNamespace(
        module=module,
        patched=module.permute_on_load,
        original=permute_on_load,
        calls=calls,
        logs=logs,
        registry=patch_utils_module.PATCH_REGISTRY,
        marker=patch_utils_module.PATCH_MARKER,
    )


@pytest.mark.parametrize(("axis", "perm_length"), [(4096, 4096), (128, 128), (1, 1)])
def test_scale_permute_action_applies_to_one_entry_per_element(
    permute_patch, axis, perm_length
) -> None:
    """Canonical geometry is what the permutation was written for."""
    assert permute_patch.module.scale_permute_action(axis, perm_length) == "apply"


@pytest.mark.parametrize(("axis", "perm_length"), [(1, 128), (1, 4096)])
def test_scale_permute_action_skips_per_channel_scale(
    permute_patch, axis, perm_length
) -> None:
    """A per-row scale is constant along K, so the K-chunk move is identity."""
    assert permute_patch.module.scale_permute_action(axis, perm_length) == "skip"


@pytest.mark.parametrize(("axis", "perm_length"), [(128, 4096), (4096, 128), (0, 128)])
def test_scale_permute_action_rejects_unknown_geometry(
    permute_patch, axis, perm_length
) -> None:
    """Anything else means caller and permutation disagree: never guess."""
    with pytest.raises(AssertionError, match="geometry mismatch"):
        permute_patch.module.scale_permute_action(axis, perm_length)


def test_permute_on_load_skips_per_channel_scale(permute_patch) -> None:
    param = SimpleNamespace(shape=(1024, 1))
    perm = SimpleNamespace(numel=lambda: 128)
    permute_patch.patched(param, perm, 1)
    assert permute_patch.calls == []
    assert permute_patch.logs, "the skip must leave one forensic line"
    assert "skipping the 32-chunk K permutation" in permute_patch.logs[-1][0]


def test_permute_on_load_delegates_canonical_geometry(permute_patch) -> None:
    param = SimpleNamespace(shape=(1024, 4096))
    perm = SimpleNamespace(numel=lambda: 4096)
    permute_patch.patched(param, perm, 1)
    assert permute_patch.calls == [(param, perm, 1)]
    assert permute_patch.logs == []


def test_permute_on_load_rejects_geometry_mismatch(permute_patch) -> None:
    param = SimpleNamespace(shape=(1024, 64))
    perm = SimpleNamespace(numel=lambda: 128)
    with pytest.raises(AssertionError, match="geometry mismatch"):
        permute_patch.patched(param, perm, 1)
    assert permute_patch.calls == []


def test_fused_layout_patch_metadata(permute_patch) -> None:
    import sys

    target = "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn.permute_on_load"
    stub = sys.modules["vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn"]
    # The replacement is installed on the module upstream reads at call time.
    assert stub.permute_on_load is permute_patch.patched
    originals = getattr(permute_patch.patched, permute_patch.marker, None)
    assert originals is not None and target in originals
    assert originals[target] is permute_patch.original
    records = [r for r in permute_patch.registry if r.target == target]
    assert records, "the loader patch did not register a PatchRecord"
    record = records[-1]
    assert record.kind == "module"
    assert record.remove_when.strip() and record.reason.strip()


def test_perchannel_loader_fix_source_is_pinned() -> None:
    """Source-level guards for the pieces the offline tier cannot execute."""
    from tests.support.source import ROOT

    patch_source = (
        ROOT / "vllm_sail/patch/enhancement/deepseek_v41_fused_layout.py"
    ).read_text()
    # Patch the *consumer* module: upstream holds a by-value alias.
    assert "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn" in patch_source
    assert '"permute_on_load"' in patch_source
    assert 'return "skip"' in patch_source
    # The new module is installed with the rest of the enhancement category.
    init_source = (ROOT / "vllm_sail/patch/enhancement/__init__.py").read_text()
    assert "deepseek_v41_fused_layout" in init_source

    model_source = (
        ROOT / "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py"
    ).read_text()
    # Definition + the single call site in the 1-byte branch.
    assert model_source.count("_dequant_fp8_per_channel(") == 2
    assert "_SCALE_PER_CHANNEL" in model_source
    assert "_SCALE_MXFP8_BLOCK" in model_source
    assert "wo_a_scale_mode=%s scale_permute=%s" in model_source
    # The block recipe stays reachable and is still the delegated default.
    assert "dequant_mxfp8_to_bf16(weight, weight_scale)" in model_source


def test_o_proj_selects_the_dequant_recipe_by_scale_layout() -> None:
    """The 1-byte wo_a branch must dispatch on scale_mode, not on dtype alone.

    Broadcasting the MXFP8 block helper over a per-channel ``[rows, 1]`` FP32
    scale produces finite-looking garbage instead of failing, so the dispatch
    and its loud else-branch are pinned statically.
    """
    import ast

    from tests.support.source import ROOT

    source = (ROOT / "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py").read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "PPUDeepseekV4MegaAttnAttention"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_o_proj"
    )
    body = ast.get_source_segment(source, method) or ""
    assert "scale_mode = (" in body, "_o_proj must classify the scale layout"
    assert "_wo_a_scale_mode(weight, weight_scale)" in body
    assert "if scale_mode == _SCALE_PER_CHANNEL:" in body
    assert "elif scale_mode == _SCALE_MXFP8_BLOCK:" in body
    assert "needs a quantized scale layout" in body, (
        "an unrecognised scale layout must raise, not fall through to a "
        "broadcasting helper"
    )
    # The classifier itself must reject unknown layouts rather than guess.
    classifier = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_wo_a_scale_mode"
    )
    classifier_body = ast.get_source_segment(source, classifier) or ""
    assert "unrecognised wo_a weight_scale layout" in classifier_body
    assert "scale.numel() == rows" in classifier_body


# ---------------------------------------------------------------------------
# Optional numerical tier: real torch, still no vLLM and no device.
# ---------------------------------------------------------------------------
#
# Everything above pins wiring statically. The two helpers that actually
# compute numbers are executed here against real torch when it is installed,
# and skipped explicitly when it is not -- same contract as
# tests/ut/test_portable_weight_packing.py, so the CPU-only merge gate keeps
# passing without torch.
#
# Exactness note: e4m3 carries 3 mantissa bits, so the integers 1..16 are
# exact in it, and bf16 carries 8, so those integers times a power of two are
# exact in bf16. Every expected value below is therefore representable and the
# comparisons use torch.equal rather than a tolerance.


@pytest.fixture
def numerics(modules, monkeypatch):
    """Load the real model module with real torch and stubbed vLLM imports."""
    torch = pytest.importorskip("torch", reason="numerical tier requires torch")
    logs: list = []
    logger = SimpleNamespace(
        info_once=lambda msg, *a: logs.append((msg, a)),
        warning_once=lambda msg, *a: logs.append((msg, a)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    modules("vllm.logger", init_logger=lambda name: logger)
    modules(
        "vllm.model_executor.layers.fusion.quant_activation",
        QuantizedActivation=type("QuantizedActivation", (), {}),
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils",
        dequant_mxfp8_to_bf16=lambda weight, scale: weight,
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        kFp8DynamicTokenSym="kFp8DynamicTokenSym",
        kInt8DynamicTokenSym="kInt8DynamicTokenSym",
    )
    modules(
        "vllm.models.deepseek_v41.common.ops",
        combine_topk_swa_indices=lambda *a, **k: None,
        dequantize_and_gather_k_cache=lambda *a, **k: None,
    )
    modules("vllm.models.deepseek_v41.common.ops.fused_layout", WV_GROUP_SIZE=8)
    modules(
        "vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn",
        _HEAD_DIM_V=512,
        _QUANT_GROUP=32,
        _ROPE_DIM=64,
        _token_slice=lambda out, start, end: out,
        alloc_mega_attn_output=lambda num_tokens, n_wv_group, device: SimpleNamespace(
            num_tokens=num_tokens, n_wv_group=n_wv_group, device=device
        ),
        DeepseekV4MegaAttnAttention=type("DeepseekV4MegaAttnAttention", (), {}),
        permute_on_load=lambda *args: None,
    )
    modules(
        "vllm.models.deepseek_v41.sparse_mla",
        DeepseekV4FlashMLABackend=type("DeepseekV4FlashMLABackend", (), {}),
    )
    modules("vllm.utils.math_utils", round_up=lambda x, y: -(-x // y) * y)
    modules("vllm.v1.worker.workspace", current_workspace_manager=lambda: None)
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True,
            get_device_capability=lambda device_id=0: SimpleNamespace(major=8, minor=9),
        ),
    )
    module = load_patch("vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py")
    return SimpleNamespace(module=module, torch=torch, logs=logs)


def _fused_output_reference(torch, data, scale):
    """Retain the original elementwise scale expansion as an independent numerical reference."""
    if scale.dtype == torch.float32:
        expanded = scale
    else:
        sf = (
            scale.contiguous()
            .view(torch.uint8)
            .view(torch.float8_e8m0fnu)
            .to(torch.float32)
        )
        expanded = sf.repeat_interleave(32, dim=-1)
    return (data.to(torch.float32) * expanded).to(torch.bfloat16)


def _fused_output_inputs(torch, tokens, groups, dim, device):
    values = torch.arange(2 * tokens * groups * dim, device=device).reshape(
        2 * tokens, groups, dim
    )
    data = ((values % 449 - 224) / 8).to(torch.float8_e4m3fn)[::2]
    exponents = torch.arange(2 * tokens * groups * (dim // 32), device=device)
    scale_bytes = (
        (exponents % 40 + 100).to(torch.uint8).reshape(2 * tokens, groups, dim // 32)
    )
    return data, scale_bytes.view(torch.int32)[::2]


@pytest.mark.requires_runtime
@pytest.mark.parametrize(
    "tokens,groups,dim", [(0, 1, 128), (1, 8, 4096), (17, 8, 4096), (128, 1, 128)]
)
@pytest.mark.parametrize("scale_format", ["packed", "per_token"])
def test_fused_output_dequant_broadcast_matches_expansion(
    numerics, monkeypatch, tokens, groups, dim, scale_format
):
    torch = numerics.torch
    data, scale = _fused_output_inputs(torch, tokens, groups, dim, "cpu")
    if scale_format == "per_token":
        scale = (torch.arange(tokens * groups, dtype=torch.float32) % 11 + 1).reshape(
            tokens, groups, 1
        ) / 7
    expected = _fused_output_reference(torch, data, scale)

    def reject_expansion(*args, **kwargs):
        raise AssertionError("Elementwise scale tensors must not be materialized")

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", reject_expansion)
    actual = numerics.module._dequant_fused_output(data, scale)
    assert actual.shape == data.shape and actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.requires_runtime
@pytest.mark.ppu
def test_fused_output_dequant_broadcast_device_and_graph(numerics):
    torch = numerics.torch
    if not torch.cuda.is_available():
        pytest.skip(
            "Device verification is required; CPU tests do not establish Graph behavior"
        )
    data, scale = _fused_output_inputs(torch, 17, 8, 4096, "cuda")
    function = numerics.module._dequant_fused_output
    expected = _fused_output_reference(torch, data, scale)
    assert torch.equal(function(data, scale), expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            function(data, scale)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = function(data, scale)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output, expected)
    data.copy_(torch.full(data.shape, -3.5, device="cuda").to(data.dtype))
    scale.copy_(
        torch.full(scale.shape + (4,), 130, dtype=torch.uint8, device="cuda")
        .reshape(17, 8, 128)
        .view(torch.int32)
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output, _fused_output_reference(torch, data, scale))


@pytest.mark.requires_runtime
def test_mxfp8_kv_view_preserves_all_bytes_and_page_strides(numerics):
    torch = numerics.torch
    storage = (torch.arange(4 * 64 * 528) % 256).to(torch.uint8).reshape(4, 64, 528)
    cache = storage[::2]
    out = numerics.module._mxfp8_kv_view(cache)
    assert out.dtype == torch.float8_e4m3fn
    assert out.data_ptr() == cache.data_ptr()
    assert out.stride() == cache.stride()
    assert torch.equal(out.view(torch.uint8), cache)
    assert numerics.module._mxfp8_kv_view(out) is out


@pytest.mark.requires_runtime
@pytest.mark.parametrize("width,dtype", [(288, "uint8"), (584, "uint8"), (528, "int8")])
def test_mxfp8_main_view_rejects_other_encodings(numerics, width, dtype):
    cache = numerics.torch.empty((1, 64, width), dtype=getattr(numerics.torch, dtype))
    with pytest.raises(ValueError, match="528B MXFP8"):
        numerics.module._mxfp8_kv_view(cache)


def test_fused_decode_declares_main_encoding_and_retains_lengths():
    body = _method_source("_forward_decode_mega")
    assert "_mxfp8_kv_view(swa_kv_cache)" in body
    assert "k_cache=float_kv_cache.unsqueeze(-2)" in body
    assert "extra_k_cache=extra_cache" in body
    assert "topk_length=swa_metadata.decode_swa_lens" in body
    assert "extra_topk_length=extra_len" in body


def _fp8_weight(torch, rows: int, cols: int):
    """Integers 1..16 in e4m3: every value is exactly representable."""
    values = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    return (values % 16 + 1).to(torch.float8_e4m3fn)


def _row_scale(torch, rows: int, spell: str):
    """Distinct powers of two per row, as ``[rows]`` or ``[rows, 1]``."""
    scale = torch.tensor(
        [2.0 ** ((i % 5) - 2) for i in range(rows)], dtype=torch.float32
    )
    return scale if spell == "flat" else scale.reshape(rows, 1)


def _row_loop_reference(torch, weight, scale):
    """Independent reference: one Python-level row at a time, no broadcasting."""
    flat = scale.reshape(-1)
    return torch.stack(
        [
            (weight[i].to(torch.float32) * float(flat[i])).to(torch.bfloat16)
            for i in range(weight.shape[0])
        ]
    )


@pytest.mark.requires_runtime
def test_per_channel_dequant_scales_each_row_by_its_own_multiplier(numerics) -> None:
    torch = numerics.torch
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    out = numerics.module._dequant_fp8_per_channel(weight, scale)
    assert out.dtype == torch.bfloat16
    assert out.shape == weight.shape
    expected = torch.tensor([[0.5, 1.0], [6.0, 8.0]], dtype=torch.bfloat16)
    assert torch.equal(out, expected)


@pytest.mark.requires_runtime
@pytest.mark.parametrize("spell", ["flat", "column"])
@pytest.mark.parametrize(("rows", "cols"), [(4, 128), (256, 512), (64, 4096)])
def test_per_channel_dequant_matches_an_independent_row_loop(
    numerics, spell, rows, cols
) -> None:
    """The reshape-and-broadcast recipe must equal a per-row Python loop."""
    torch = numerics.torch
    weight = _fp8_weight(torch, rows, cols)
    scale = _row_scale(torch, rows, spell)
    out = numerics.module._dequant_fp8_per_channel(weight, scale)
    assert out.dtype == torch.bfloat16
    assert out.shape == (rows, cols)
    assert torch.equal(out, _row_loop_reference(torch, weight, scale))


@pytest.mark.requires_runtime
def test_flat_and_column_scale_spellings_dequantize_identically(numerics) -> None:
    torch = numerics.torch
    weight = _fp8_weight(torch, 8, 128)
    flat = numerics.module._dequant_fp8_per_channel(
        weight, _row_scale(torch, 8, "flat")
    )
    column = numerics.module._dequant_fp8_per_channel(
        weight, _row_scale(torch, 8, "column")
    )
    assert torch.equal(flat, column)


@pytest.mark.requires_runtime
def test_per_channel_dequant_does_not_reuse_the_first_row_scale(numerics) -> None:
    """Guards the exact broadcasting bug the block helper would have produced."""
    torch = numerics.torch
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    out = numerics.module._dequant_fp8_per_channel(weight, scale)
    first_row_only = (weight.to(torch.float32) * scale[0]).to(torch.bfloat16)
    assert not torch.equal(out, first_row_only)


@pytest.mark.requires_runtime
def test_per_channel_dequant_handles_zero_and_negative_scales(numerics) -> None:
    torch = numerics.torch
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.0], [-1.0], [2.0]], dtype=torch.float32)
    out = numerics.module._dequant_fp8_per_channel(weight, scale)
    expected = torch.tensor(
        [[0.0, 0.0], [-3.0, -4.0], [10.0, 12.0]], dtype=torch.bfloat16
    )
    assert torch.equal(out, expected)


@pytest.mark.requires_runtime
def test_per_channel_dequant_fails_loudly_on_a_row_count_mismatch(numerics) -> None:
    """A scale that cannot be one-per-row must raise, not silently broadcast."""
    torch = numerics.torch
    weight = _fp8_weight(torch, 4, 128)
    with pytest.raises(RuntimeError):
        numerics.module._dequant_fp8_per_channel(
            weight, torch.ones(8, dtype=torch.float32)
        )


@pytest.mark.requires_runtime
def test_scale_mode_is_none_without_a_scale(numerics) -> None:
    torch = numerics.torch
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    assert numerics.module._wo_a_scale_mode(weight, None) == (
        numerics.module._SCALE_NONE
    )


@pytest.mark.requires_runtime
@pytest.mark.parametrize("spell", ["flat", "column"])
def test_scale_mode_recognises_per_channel_scales(numerics, spell) -> None:
    torch = numerics.torch
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    scale = _row_scale(torch, 4, spell)
    assert numerics.module._wo_a_scale_mode(weight, scale) == (
        numerics.module._SCALE_PER_CHANNEL
    )


@pytest.mark.requires_runtime
def test_scale_mode_recognises_the_mxfp8_block_layout(numerics) -> None:
    torch = numerics.torch
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones((4, 4), dtype=torch.uint8)
    assert numerics.module._wo_a_scale_mode(weight, scale) == (
        numerics.module._SCALE_MXFP8_BLOCK
    )


@pytest.mark.requires_runtime
@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        ("float32", (4, 2)),
        ("float32", (8,)),
        ("float32", (4, 4)),
        ("int32", (4, 1)),
        ("uint8", (4, 5)),
        ("bfloat16", (4, 1)),
    ],
)
def test_scale_mode_rejects_unknown_layouts(numerics, dtype, shape) -> None:
    torch = numerics.torch
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones(shape, dtype=getattr(torch, dtype))
    with pytest.raises(AssertionError, match="unrecognised wo_a weight_scale layout"):
        numerics.module._wo_a_scale_mode(weight, scale)


@pytest.mark.requires_runtime
def test_unknown_layout_error_carries_the_forensic_fields(numerics) -> None:
    """The acceptance runbook asks for these three fields verbatim on failure."""
    torch = numerics.torch
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones((4, 2), dtype=torch.float32)
    with pytest.raises(AssertionError) as excinfo:
        numerics.module._wo_a_scale_mode(weight, scale)
    message = str(excinfo.value)
    assert "shape=(4, 2)" in message
    assert "dtype=torch.float32" in message
    assert "weight.shape=(4, 128)" in message


@pytest.mark.requires_runtime
def test_classifier_and_recipe_compose_on_a_per_channel_shard(numerics) -> None:
    """End to end for the two helpers: classify, then dequantize by row."""
    torch = numerics.torch
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    module = numerics.module
    assert module._wo_a_scale_mode(weight, scale) == module._SCALE_PER_CHANNEL
    out = module._dequant_fp8_per_channel(weight, scale)
    expected = torch.tensor([[0.5, 1.0], [6.0, 8.0]], dtype=torch.bfloat16)
    assert torch.equal(out, expected)


# INT8 output and projection contracts; offline checks do not require torch/vLLM.
@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
@pytest.mark.parametrize("dtype", ["int8", "float8_e4m3fn", "bfloat16"])
def test_projection_selection_ignores_removed_switch(gate, prefix, dtype):
    """Verify offline that legacy switches cannot disable INT8 projection or change non-INT8 weight paths."""
    gate.monkeypatch.setenv(f"{prefix}_MEGA_ATTN_INT8_WO_A", "0")
    gate.monkeypatch.setattr(gate.module.torch, "int8", "int8", raising=False)
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer.wo_a = SimpleNamespace(weight=SimpleNamespace(dtype=dtype))
    assert layer._use_int8_wo_a() is (dtype == "int8")


@pytest.mark.parametrize("cap", [(8, 0), (8, 9)])
@pytest.mark.parametrize("dtype", ["int8", "float8_e4m3fn", "bfloat16"])
@pytest.mark.parametrize("entry", ["prefill", "decode"])
def test_direct_int8_args_are_used_for_sm80_prefill_and_decode(gate, cap, dtype, entry):
    gate.set_capability(SimpleNamespace(major=cap[0], minor=cap[1]))
    gate.monkeypatch.setattr(gate.module.torch, "int8", "int8", raising=False)
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer._uses_channelwise_o_proj = False
    layer.wo_a = SimpleNamespace(weight=SimpleNamespace(dtype=dtype))
    result = layer._fused_output_args(entry)
    direct = dtype == "int8" and cap == (8, 0)
    assert result["num_per_channels"] == (-4096 if direct else 32)
    for flag in ("use_tma_aligned_col_major_sf", "round_sf", "use_packed_ue8m0"):
        assert result[flag] is (not direct)


@pytest.mark.parametrize(
    "entry,requirement", [("decode", "PR#90"), ("prefill", "PR#108/#112")]
)
def test_old_wheel_direct_int8_rejection_names_required_entry(gate, entry, requirement):
    def reject(**kwargs):
        raise RuntimeError("num_per_channels == 32")

    gate.monkeypatch.setattr(gate.module, "_API", SimpleNamespace(**{entry: reject}))
    with pytest.raises(RuntimeError, match=requirement):
        gate.module._call_fused(entry, num_per_channels=-4096)


def test_fused_output_rejects_unknown_entry(gate):
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    with pytest.raises(ValueError, match="Unknown fused attention entry"):
        cls.__new__(cls)._fused_output_args("invalid")


@pytest.mark.requires_runtime
@pytest.mark.parametrize("dtype", ["int8", "float8_e4m3fn", "bfloat16"])
def test_projection_selection_uses_actual_weight_dtype(numerics, dtype):
    cls = numerics.module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer.wo_a = SimpleNamespace(
        weight=numerics.torch.empty((2, 128), dtype=getattr(numerics.torch, dtype))
    )
    assert layer._use_int8_wo_a() is (dtype == "int8")


@pytest.mark.requires_runtime
@pytest.mark.parametrize("prefix", ["VLLM_SAIL", "VLLM_PPU"])
def test_int8_projection_does_not_dequantize_or_requantize(
    numerics, modules, monkeypatch, prefix
):
    torch, module = numerics.torch, numerics.module
    monkeypatch.setenv(f"{prefix}_MEGA_ATTN_INT8_WO_A", "0")
    modules("vllm_sail.models.deepseek_v4.ops.o_proj", deepseek_v4_int8_einsum=None)
    calls = []

    def einsum(a, sa, b, sb, out, equation, recipe):
        calls.append((a, sa, b, sb, equation, recipe))
        out.copy_(
            torch.einsum("tgd,grd->tgr", a.float(), b.float()) * sa * sb.transpose(1, 2)
        )

    monkeypatch.setattr(
        torch.ops.vllm, "deepseek_v4_int8_einsum", einsum, raising=False
    )

    def forbidden(*args, **kwargs):
        pytest.fail("INT8 projection must not dequantize or requantize")

    monkeypatch.setattr(module, "_dequant_fused_output", forbidden)
    cls = module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer.n_local_groups, layer.n_wv_group, layer.o_lora_rank = 1, 2, 2
    layer._einsum_recipe, layer._o_proj_block_size = (1, 1, 32), 32
    layer._uses_channelwise_o_proj = False
    layer._wo_b_proj = lambda z: z
    assert not hasattr(cls, "_dequant_int8_wo_a")
    monkeypatch.setattr(torch, "bmm", forbidden)
    layer.wo_a = SimpleNamespace(
        weight=torch.arange(256).reshape(2, 128).to(torch.int8),
        weight_scale=torch.tensor([[0.01], [0.02]]),
    )
    attn_out = module.QuantizedActivation()
    attn_out.data = torch.ones((3, 2, 128), dtype=torch.int8)
    attn_out.data[:, 1] = 127  # padding groups must not participate in GEMM
    attn_out.scale = torch.full((3, 2, 1), 0.03)
    result = layer._o_proj(attn_out, torch.zeros(3, dtype=torch.int64))
    assert result.shape == (3, 2) and result.dtype == torch.bfloat16
    assert len(calls) == 1
    a, sa, b, sb, equation, recipe = calls[0]
    assert a.shape == (3, 1, 128) and torch.equal(a, torch.ones_like(a))
    assert a.dtype == b.dtype == torch.int8
    assert sa.dtype == sb.dtype == torch.float32
    assert equation == "bhr,hdr->bhd" and recipe == [1, 1, 128]
    expected = (
        torch.einsum("tgd,grd->tgr", a.float(), b.float()) * sa * sb.transpose(1, 2)
    ).to(torch.bfloat16)
    assert torch.equal(result, expected.flatten(1))
    assert not hasattr(layer, "_wo_a_bf16_cache")
    # Even with the legacy switch set to 0, FP8 buffers must not enter a BF16 comparison path.
    attn_out.data = torch.ones((3, 2, 128)).to(torch.float8_e4m3fn)
    attn_out.scale = torch.full((3, 2, 1), 0x7F7F7F7F, dtype=torch.int32)
    with pytest.raises(AssertionError, match="fused attn_out.data dtype"):
        layer._o_proj(attn_out, torch.zeros(3, dtype=torch.int64))
    assert len(calls) == 1


@pytest.mark.requires_runtime
@pytest.mark.parametrize("checkpoint", ["bf16", "fp8_per_channel", "mxfp8"])
@pytest.mark.parametrize("per_token", [False, True])
def test_non_int8_projection_preserves_weight_and_output_scale_paths(
    numerics, monkeypatch, checkpoint, per_token
):
    """Non-INT8 BF16 projection, FP8 scale dispatch and both output formats are unchanged."""
    torch, module = numerics.torch, numerics.module
    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", str(int(per_token)))

    def forbidden(*args):
        pytest.fail("Non-INT8 weights must not execute INT8 GEMM")

    monkeypatch.setattr(module, "_int8_grouped_wo_a", forbidden)
    cls = module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer.n_local_groups, layer.n_wv_group, layer.o_lora_rank = 1, 2, 2
    layer._einsum_recipe, layer._o_proj_block_size = (1, 1, 32), 32
    layer._uses_channelwise_o_proj = False
    layer._wo_b_proj = lambda z: z
    weight = _fp8_weight(torch, 2, 128)
    weight_scale = None
    if checkpoint == "bf16":
        weight = weight.to(torch.bfloat16)
        reference_weight = weight
    elif checkpoint == "fp8_per_channel":
        weight_scale = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
        reference_weight = (weight.float() * weight_scale).to(torch.bfloat16)
    else:
        weight_scale = torch.tensor([[127, 128, 126, 129]] * 2, dtype=torch.uint8)
        expanded = (2.0 ** (weight_scale.float() - 127)).repeat_interleave(32, dim=1)
        reference_weight = (weight.float() * expanded).to(torch.bfloat16)
    layer.wo_a = SimpleNamespace(weight=weight, weight_scale=weight_scale)
    block_calls = []

    def dequant_block(source, scales):
        block_calls.append((source, scales))
        assert source is weight and scales is weight_scale
        return reference_weight

    monkeypatch.setattr(module, "dequant_mxfp8_to_bf16", dequant_block)
    attn_out = module.QuantizedActivation()
    attn_out.data, attn_out.scale = _fused_output_inputs(torch, 3, 2, 128, "cpu")
    if per_token:
        attn_out.scale = torch.full((3, 2, 1), 0.5, dtype=torch.float32)
    reference_output = _fused_output_reference(torch, attn_out.data, attn_out.scale)
    expected = reference_output[:, 0] @ reference_weight.T
    actual = layer._o_proj(attn_out, torch.zeros(3, dtype=torch.int64))
    assert actual.dtype == torch.bfloat16 and torch.equal(actual, expected)
    assert len(block_calls) == int(checkpoint == "mxfp8")
    assert not hasattr(layer, "_wo_a_bf16_cache")


@pytest.mark.requires_runtime
def test_direct_int8_store_preserves_mixed_step_token_slices(numerics, monkeypatch):
    torch, module = numerics.torch, numerics.module
    cls = module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)

    def forbidden(*args):
        pytest.fail("Direct INT8 output must not be dequantized")

    monkeypatch.setattr(module, "_dequant_fused_output", forbidden)
    out = SimpleNamespace(
        data=torch.zeros((5, 2, 128), dtype=torch.int8), scale=torch.zeros((5, 2, 1))
    )
    for start, end, value in [(2, 5, 7), (0, 2, -8)]:
        view = SimpleNamespace(data=out.data[start:end], scale=out.scale[start:end])
        layer._store_attn_output(
            view,
            torch.full_like(view.data, value),
            torch.full_like(view.scale, abs(value) * 0.01),
        )
    assert torch.equal(out.data[:2], torch.full_like(out.data[:2], -8))
    assert torch.equal(out.data[2:], torch.full_like(out.data[2:], 7))


@pytest.mark.requires_runtime
def test_int8_gemm_rejects_packed_per32_scales(numerics):
    torch = numerics.torch
    with pytest.raises(AssertionError, match="INT8 wo_a requires"):
        numerics.module._int8_grouped_wo_a(
            torch.ones((1, 1, 128), dtype=torch.int8),
            torch.ones((1, 1, 1), dtype=torch.int32),
            torch.ones((2, 128), dtype=torch.int8),
            torch.ones((2, 1)),
        )


@pytest.mark.requires_runtime
def test_empty_int8_projection_never_launches_gemm(numerics):
    torch = numerics.torch
    out = numerics.module._int8_grouped_wo_a(
        torch.empty((0, 1, 128), dtype=torch.int8),
        torch.empty((0, 1, 1)),
        torch.ones((2, 128), dtype=torch.int8),
        torch.ones((2, 1)),
    )
    assert out.shape == (0, 1, 2) and out.dtype == torch.bfloat16


# FloatKV=false wiring contract; the tensors below simulate metadata without device computation.
class _PackedTensor:
    def __init__(self, shape, dtype="uint8", *, strides=None, device="cuda:0", ptr=16):
        from math import prod

        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.ndim, self.is_cuda, self.ptr = len(shape), device.startswith("cuda"), ptr
        self.strides = (
            tuple(strides)
            if strides is not None
            else tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
        )
        self.copies = []

    def stride(self, axis=None):
        return self.strides if axis is None else self.strides[axis]

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        from math import prod

        return all(s == prod(self.shape[i + 1 :]) for i, s in enumerate(self.strides))

    def view(self, *args):
        from math import prod

        if len(args) == 1 and isinstance(args[0], str):
            return _PackedTensor(
                self.shape,
                args[0],
                strides=self.strides,
                device=self.device,
                ptr=self.ptr,
            )
        shape = tuple(prod(self.shape) // args[0] if n == -1 else n for n in args)
        assert prod(shape) == prod(self.shape)
        return _PackedTensor(shape, self.dtype, device=self.device, ptr=self.ptr)

    def to(self, dtype):
        return self.view(dtype)

    def unsqueeze(self, axis):
        axis %= self.ndim + 1
        return _PackedTensor(
            self.shape[:axis] + (1,) + self.shape[axis:],
            self.dtype,
            device=self.device,
            ptr=self.ptr,
        )

    def squeeze(self, axis):
        assert self.shape[axis] == 1
        return _PackedTensor(
            self.shape[:axis] + self.shape[axis + 1 :],
            self.dtype,
            strides=self.strides[:axis] + self.strides[axis + 1 :],
            device=self.device,
            ptr=self.ptr,
        )

    def copy_(self, other):
        self.copies.append(other)


class _PackedLaunch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


@pytest.fixture
def packed_case(gate):
    """Simulate direct packed output and floating-point Decode metadata without KV staging."""
    fake_torch = SimpleNamespace(
        uint8="uint8",
        int8="int8",
        int32="int32",
        float32="float32",
        bfloat16="bfloat16",
        float8_e4m3fn="float8_e4m3fn",
        empty=lambda shape, dtype, device: _PackedTensor(shape, dtype, device=device),
    )
    gate.monkeypatch.setattr(gate.module, "torch", fake_torch)
    gate.set_capability(SimpleNamespace(major=8, minor=0))
    cls = gate.module.PPUDeepseekV4MegaAttnAttention
    layer = cls.__new__(cls)
    layer._uses_channelwise_o_proj = False
    layer._direct_int_kv = False
    layer._nvfp4_kv = False
    layer.compressed_bytes_per_token = 528
    layer.n_wv_group, layer.scale, layer.attn_sink = 8, 0.1, None
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=object())
    layer._use_int8_wo_a = lambda: True
    return SimpleNamespace(
        gate=gate,
        module=gate.module,
        torch=fake_torch,
        layer=layer,
        inputs=(
            _PackedTensor((20, 64, 512), "bfloat16"),
            _PackedTensor((4, 64, 528), strides=(40000, 528, 1)),
            _PackedTensor((20, 128), "int32"),
            _PackedTensor((20,), "int32"),
            _PackedTensor((8, 64, 1, 528)),
            _PackedTensor((20, 512), "int32"),
            _PackedTensor((20,), "int32"),
        ),
        path="vllm_sail/models/deepseek_v41/ops/latent_store.py",
    )


@pytest.mark.parametrize(
    "expected,actual", [(288, 288), (528, 528), (288, 528), (528, 288)]
)
def test_float_decode_uses_fixed_record_width_not_env(packed_case, expected, actual):
    case = packed_case
    q, main, ids, lens, _, extra_ids, extra_lens = case.inputs
    extra = _PackedTensor((8, 64, 1, actual))
    case.layer._nvfp4_kv = expected == 288
    case.layer.compressed_bytes_per_token = expected
    case.layer._use_int8_wo_a = lambda: False
    case.layer.swa_cache_layer = SimpleNamespace(kv_cache=main)
    case.layer._decode_compressed_kv_and_topk = lambda *a: (
        extra,
        extra_ids,
        extra_lens,
    )
    case.layer._store_attn_output = lambda *a: None
    # The raw environment deliberately differs from the bound cache; read using the construction-time mode.
    case.gate.monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", str(int(expected != 288)))
    calls = []

    def fused(entry, **kwargs):
        calls.append((entry, kwargs))
        return "data", "scale", "lse"

    case.gate.monkeypatch.setattr(case.module, "_call_fused", fused)
    metadata = SimpleNamespace(decode_swa_indices=ids, decode_swa_lens=lens)
    positions = _PackedTensor((20,), "int32")
    if actual != expected:
        with pytest.raises(ValueError, match="compressed KV encoding mismatch"):
            case.layer._forward_decode_mega(q, positions, None, metadata, object())
        assert calls == []
    else:
        case.layer._forward_decode_mega(q, positions, None, metadata, object())
        assert len(calls) == 1
        assert calls[0][1]["extra_k_cache"] is extra
        assert calls[0][1]["k_cache"].dtype == "float8_e4m3fn"


@pytest.mark.parametrize("path", ["disabled", "legacy", "direct", "cached", "swa"])
def test_only_cached_decode_builds_source_key(packed_case, modules, monkeypatch, path):
    from tests.ut.test_fused_decode_metadata import API, context

    case = packed_case
    layer = case.layer
    api, ctx = API(), context()
    cached = path in ("cached", "swa")
    api.direct = path == "direct"
    if path == "legacy":
        api.DECODE_METADATA_ABI = None
    monkeypatch.setattr(case.module, "_API", api)
    monkeypatch.setattr(case.module, "__package__", "vllm_sail.models.deepseek_v41")
    monkeypatch.setenv(
        "VLLM_SAIL_FUSED_ATTN_METADATA_CACHE", str(int(path != "disabled"))
    )
    monkeypatch.setenv(
        "VLLM_SAIL_FUSED_ATTN_FP4_DIRECT", str(int(path in ("direct", "swa")))
    )
    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "1")

    def unexpected(*args):
        pytest.fail(f"{path} decode must not access schedule inputs")

    if cached:
        modules("vllm.forward_context", get_forward_context=lambda: ctx)
    else:
        modules("vllm.forward_context", get_forward_context=unexpected)
        layer._decode_metadata_source_key = unexpected
        api.metadata_context = unexpected

    q = _PackedTensor((40, 64, 512), "bfloat16")
    positions = _PackedTensor((40,), "int32")
    ids = _PackedTensor((40, 512), "int32")
    layer.swa_cache_layer = SimpleNamespace(kv_cache=case.inputs[1])
    layer._use_int8_wo_a = lambda: False
    layer._nvfp4_kv = True
    layer.compressed_bytes_per_token = 288
    layer.compress_ratio = 2
    layer.index_source_layer_id = layer.kv_source_layer_id = 2
    layer.topk_indices_buffer = ids
    layer._decode_compressed_kv_and_topk = lambda *a: (
        _PackedTensor((8, 64, 1, 288)),
        ids,
        positions,
    )
    layer._store_attn_output = lambda *a: None
    swa = SimpleNamespace(
        decode_swa_indices=_PackedTensor((40, 128), "int32"),
        decode_swa_lens=positions,
        token_to_req_indices=positions,
        is_valid_token=_PackedTensor((40,), "bool"),
        num_decodes=40,
    )
    flash = SimpleNamespace(block_table=ids, block_size=64)
    if path == "swa":
        layer.compress_ratio = 0
        layer._decode_compressed_kv_and_topk = lambda *a: (None, None, None)
        flash = None
    layer._forward_decode_mega(q, positions, flash, swa, object())
    assert len(api.seen) == 1
    assert ("return_metadata" in api.seen[0]) == (cached or api.direct)
    assert ("metadata" in api.seen[0]) == cached
    assert bool(ctx.additional_kwargs) == cached
    if cached:
        cache = ctx.additional_kwargs["sail_fused_decode_metadata"]
        (key,) = cache.entries
        if path == "swa":
            assert key[-1] is None
        else:
            assert key[-1][:2] == (2, 2)
            assert key[-1][-2:] == (32, 40)


@pytest.mark.parametrize("heads", [32, 64])
def test_direct_integer_decode_preserves_packed_and_generic_outputs(
    packed_case, modules, heads
):
    case = packed_case
    q = _PackedTensor((20, heads, 512), "bfloat16")
    main = _PackedTensor((4, 128, 528), "int8")
    extra = _PackedTensor((8, 64, 288), "int8")
    _, _, ids, lens, _, extra_ids, extra_lens = case.inputs
    case.layer._direct_int_kv = True
    case.layer.swa_cache_layer = SimpleNamespace(kv_cache=main)
    case.layer._decode_compressed_kv_and_topk = lambda *a: (
        extra,
        extra_ids,
        extra_lens,
    )
    masks, calls, stores = [], [], []
    modules(
        "vllm_sail.models.deepseek_v41.ops.latent_store",
        mask_int_kv_packed_indices=lambda *a, **kw: masks.append((a, kw)),
        mask_int_kv_indices=lambda *a: pytest.fail(
            "This case must use packed metadata"
        ),
    )

    def fused(entry, **kwargs):
        calls.append((entry, kwargs))
        return "data", "scale", "lse"

    case.gate.monkeypatch.setattr(case.module, "_call_fused", fused)
    case.gate.monkeypatch.setattr(
        case.module,
        "_mxfp8_kv_view",
        lambda *a: pytest.fail("Floating-point KV must not be read"),
    )
    case.layer._store_attn_output = lambda *a: stores.append(a)
    out = object()
    metadata = SimpleNamespace(decode_swa_indices=ids, decode_swa_lens=lens)
    case.layer._forward_decode_mega(
        q, _PackedTensor((20,), "int32"), None, metadata, out
    )
    assert len(masks) == len(calls) == len(stores) == 1
    assert stores[0] == (out, "data", "scale")
    masked_ids, main_lens, masked_extra_ids, masked_extra_lens = masks[0][0]
    assert masked_ids.shape == ids.shape and masked_ids.dtype == ids.dtype
    assert masked_ids.data_ptr() == ids.data_ptr()
    assert main_lens is lens and masked_extra_ids is extra_ids
    assert masked_extra_lens is extra_lens
    entry, kwargs = calls[0]
    assert entry == "decode" and kwargs["k_cache"].dtype == "int8"
    assert kwargs["extra_k_cache"] is extra
    assert kwargs["topk_length"] is kwargs["extra_topk_length"] is None
    assert kwargs["num_per_channels"] == (-32 if heads == 64 else -4096)
    assert kwargs["use_packed_ue8m0"] is (heads == 64)


def test_direct_integer_packed_old_wheel_error_names_actual_selector(gate):
    def reject(**kwargs):
        raise RuntimeError("num_per_channels == 32")

    gate.monkeypatch.setattr(gate.module, "_API", SimpleNamespace(decode=reject))
    with pytest.raises(RuntimeError, match="num_per_channels=-32"):
        gate.module._call_fused("decode", num_per_channels=-32)


def test_direct_integer_packed_output_is_decode_only(packed_case):
    with pytest.raises(ValueError, match="supports SM80 Decode only"):
        packed_case.layer._fused_output_args("prefill", int_kv_packed=True)
    assert packed_case.layer._fused_output_args("prefill")["num_per_channels"] == -4096


def test_packed_int8_store_uses_stride_aware_requantizer(packed_case, modules):
    case = packed_case
    calls = []
    modules(
        "vllm_sail.models.deepseek_v41.ops.latent_store",
        store_packed_int8_output=lambda *a: calls.append(a),
    )
    data, scale = (
        _PackedTensor((20, 8, 4096), "int8"),
        _PackedTensor((20, 8, 32), "int32"),
    )
    out = SimpleNamespace(
        data=_PackedTensor(data.shape, "int8"),
        scale=_PackedTensor((20, 8, 1), "float32"),
    )
    case.layer._store_attn_output(out, data, scale)
    assert calls == [(data, scale, out.data, out.scale)]
    assert not out.data.copies and not out.scale.copies


@pytest.mark.parametrize("tokens", [0, 20])
def test_packed_output_wrapper_passes_noncontiguous_scale_strides(packed_case, tokens):
    from tests.support.source import function

    case, launches = packed_case, _PackedLaunch()
    store = function(
        case.path,
        "store_packed_int8_output",
        {"torch": case.torch, "_packed_int8_to_row_scale_kernel": launches},
    )
    data = _PackedTensor((tokens, 8, 4096), "int8")
    scale = _PackedTensor((tokens, 8, 32), "int32", strides=(1, 768, 24))
    out = _PackedTensor(data.shape, "int8", ptr=10000)
    out_sf = _PackedTensor((tokens, 8, 1), "float32", strides=(8, 1, 1), ptr=20000)
    store(data, scale, out, out_sf)
    assert len(launches.calls) == (1 if tokens else 0)
    if tokens:
        grid, args, kwargs = launches.calls[0]
        assert grid == (20, 8) and args == (data, scale, out, out_sf)
        assert (kwargs["SF_T"], kwargs["SF_G"], kwargs["SF_W"]) == (1, 768, 24)
        assert kwargs["OUT_SF_T"] == 8


def test_direct_integer_packed_output_preserves_encoding_contract():
    import ast

    from tests.support.source import ROOT, definition

    path = ROOT / "vllm_sail/models/deepseek_v41/ops/latent_store.py"
    source = path.read_text()
    output = ast.get_source_segment(
        source, definition(path, "_packed_int8_to_row_scale_kernel")
    )
    # Static guards do not establish Triton compilation or numerical verification.
    assert "_round_int_rne" in output
    assert "(d // 128) * SF_W" in output and "((d // 32) % 4) * 8" in output
    assert "x / scale" in output and "out_data" in output and "out_sf" in output
    assert "cos_sin" not in output and "rotated" not in output
    for removed in (
        "stage_int_kv_packed",
        "_stage_int_kv_packed_kernel",
        "int_kv_packed_shapes",
    ):
        assert f"def {removed}(" not in source


@pytest.mark.parametrize("int4", [False, True])
@pytest.mark.parametrize("tokens", [0, 20])
def test_direct_integer_writer_explicit_encoding_and_empty_input(
    packed_case, int4, tokens
):
    from math import prod

    from tests.support.source import function

    class Tensor(_PackedTensor):
        def numel(self):
            return prod(self.shape)

    case, launch = packed_case, _PackedLaunch()
    fake_torch = SimpleNamespace(**vars(case.torch), int64="int64")
    writer = function(
        case.path,
        "rope_quant_insert_int",
        {"torch": fake_torch, "_rope_quant_insert_int_kernel": launch},
    )
    width, block = (288, 64) if int4 else (528, 128)
    latent = Tensor((tokens, 512), "bfloat16")
    positions, slots = Tensor((tokens,), "int64"), Tensor((tokens,), "int64")
    cos_sin, cache = Tensor((64, 64), "float32"), Tensor((4, block, width), "int8")
    writer(latent, positions, cos_sin, cache, slots, 2, int4=int4)
    assert len(launch.calls) == (1 if tokens else 0)
    if tokens:
        grid, args, kwargs = launch.calls[0]
        assert grid == (tokens,) and args == (latent, positions, cos_sin, cache, slots)
        assert kwargs["CACHE_BLOCK"] == block and kwargs["INT4"] is int4
        assert kwargs["CACHE_STRIDE"] == block * width
        assert kwargs["COMPRESS_RATIO"] == 2 and kwargs["enable_fp_fusion"] is False
    with pytest.raises(ValueError, match="explicit INT8"):
        writer(
            latent,
            positions,
            cos_sin,
            Tensor(cache.shape, "uint8"),
            slots,
            2,
            int4=int4,
        )
    with pytest.raises(ValueError, match="compress_ratio"):
        writer(latent, positions, cos_sin, cache, slots, 3, int4=int4)


@pytest.mark.parametrize("queries", [0, 65536])
def test_direct_integer_metadata_rejects_query_count_before_launch(
    packed_case, queries
):
    from tests.support.source import function

    case, launch = packed_case, _PackedLaunch()
    mask = function(
        case.path,
        "mask_int_kv_packed_indices",
        {"torch": case.torch, "_mask_int_kv_packed_indices_kernel": launch},
    )
    main = _PackedTensor((queries, 128), "int32")
    extra = _PackedTensor((queries, 512), "int32")
    with pytest.raises(ValueError, match="query"):
        mask(main, None, extra, None, main_rows=128, extra_rows=512, out=(main, extra))
    assert not launch.calls


@pytest.mark.parametrize("main_topk,extra_topk", [(128, 512), (64, 256)])
def test_direct_integer_metadata_has_no_kv_workspace(
    packed_case, main_topk, extra_topk
):
    from tests.support.source import function

    case, launch = packed_case, _PackedLaunch()
    mask = function(
        case.path,
        "mask_int_kv_packed_indices",
        {
            "torch": case.torch,
            "_mask_int_kv_packed_indices_kernel": launch,
        },
    )
    main, extra = (
        _PackedTensor((20, main_topk), "int32"),
        _PackedTensor((20, extra_topk), "int32"),
    )
    out = (_PackedTensor((20, 128), "int32"), _PackedTensor((20, 512), "int32"))
    mask(main, None, extra, None, main_rows=384, extra_rows=2048, out=out)
    grid, args, kwargs = launch.calls[0]
    assert grid == (20, 2) and args == (main, None, extra, None, *out)
    assert kwargs["MAIN_TOPK"] == main_topk and kwargs["EXTRA_TOPK"] == extra_topk
    with pytest.raises(ValueError, match="INT32 index range"):
        mask(main, None, extra, None, main_rows=2**31, extra_rows=2048, out=out)
    with pytest.raises(ValueError, match="truncation is forbidden"):
        mask(
            _PackedTensor((20, 129), "int32"),
            None,
            extra,
            None,
            main_rows=384,
            extra_rows=2048,
            out=out,
        )
    assert len(launch.calls) == 1
