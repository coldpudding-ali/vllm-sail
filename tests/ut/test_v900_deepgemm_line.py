# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the V900 dual-line DeepGEMM selection logic.

PPU 1.7 ships two DeepGEMM package lines: the unified line renames the
conflicting generic entries to ``ppu0017_*`` (probed by
``dg_has_renamed_entries``), and the older 2.6 line keeps the generic names.
``vllm_sail/utils/deep_gemm.py._lazy_init`` must bind each line's entries and
fail over to the legacy names on pre-V900 archs. The symbol resolution runs on
first use, so these cases execute the real ``_lazy_init`` body against fake
``deep_gemm`` modules — no torch, no vllm, no device.

The ``deepgemm_moe_permute`` alignment cases exercise real tensor arithmetic
and are therefore marked ``requires_runtime`` (torch only; the Triton scatter
is stubbed to its documented contract).
"""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

from tests.support.source import function

DEEP_GEMM = "vllm_sail/utils/deep_gemm.py"
MOE = "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_moe.py"
BATCHED = "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py"
UTILS = "vllm_sail/model_executor/layers/fused_moe/deep_gemm_utils.py"

ROOT = Path(__file__).resolve().parents[2]

# Symbol names resolved from the package by _lazy_init, grouped by contract.
LEGACY_NAMES = (
    "gemm_fp8_fp8_bf16_nt",
    "fp8_einsum",
    "m_grouped_gemm_fp8_fp8_bf16_nt_nopad",
    "fp8_m_grouped_gemm_nt_masked",
    "gemm_int8_int8_bf16_nt",
    "int8_einsum",
    "gemm_bf16_bf16_bf16_nt",
    "m_grouped_gemm_bf16_bf16_bf16_nt_masked",
    "get_mk_alignment_for_contiguous_layout",
    "moe_align_block_size",
)
MODERN_NAMES = (
    "fp8_gemm_nt",
    "bf16_gemm_nt",
    "m_grouped_fp8_gemm_nt_contiguous",
    "m_grouped_fp8_gemm_nt_nopad",
    "m_grouped_fp8_gemm_nt_fused",
    "m_grouped_fp8_fp4_gemm_nt_contiguous",
    "m_grouped_fp8_fp4_gemm_nt_nopad",
    "m_grouped_fp8_fp4_gemm_nt_masked",
    "m_grouped_fp8_fp4_gemm_nt_fused",
    "m_grouped_bf16_gemm_nt_contiguous",
    "m_grouped_bf16_gemm_nt_fused",
    "m_grouped_bf16_gemm_nt_masked",
)
V900_NAMES = (
    "ppu0017_fp8_gemm_nt",
    "ppu0017_m_grouped_bf16_gemm_nt_masked",
    "ppu0017_fp8_m_grouped_gemm_nt_masked",
    "ppu0017_m_grouped_fp8_gemm_nt_fused",
    "ppu0017_m_grouped_fp8_fp4_gemm_nt_masked",
    "ppu0017_m_grouped_fp8_fp4_gemm_nt_fused",
    "ppu0017_m_grouped_bf16_gemm_nt_fused",
    "ppu0017_moe_align_block_size",
)


def _run_lazy_init(
    *, ppu17: bool, renamed: bool, package_names: tuple[str, ...]
) -> tuple[dict[str, object], dict[str, object]]:
    """Execute the real ``_lazy_init`` body against a fake deep_gemm package.

    Returns the execution namespace (module globals after the run) and the
    per-symbol sentinels so callers can assert on identity, not structure.
    """
    symbols = {name: (lambda: None) for name in package_names}
    for name, sentinel in symbols.items():
        sentinel.__name__ = name  # type: ignore[attr-defined]
    package = types.ModuleType("deep_gemm")
    for name, sentinel in symbols.items():
        setattr(package, name, sentinel)

    namespace: dict[str, object] = {
        "os": types.SimpleNamespace(environ={"DG_JIT_CACHE_DIR": "/tmp/dg-cache"}),
        "envs": types.SimpleNamespace(VLLM_CACHE_ROOT="/tmp/cache"),
        "importlib": types.SimpleNamespace(import_module=lambda name: package),
        "has_deep_gemm": lambda: True,
        "is_ppu_17": lambda: ppu17,
        "dg_has_renamed_entries": lambda: renamed,
        "_deep_gemm_apis": {},
        "DeepGemmQuantScaleFMT": types.SimpleNamespace(init_oracle_cache=lambda: None),
        "_deep_gemm_initialized": False,
    }
    function(DEEP_GEMM, "_lazy_init", namespace)()
    return namespace, symbols


def test_unified_line_binds_ppu0017_entries_and_nulls_legacy_nopad() -> None:
    namespace, symbols = _run_lazy_init(
        ppu17=True, renamed=True, package_names=LEGACY_NAMES + MODERN_NAMES + V900_NAMES
    )
    apis = namespace["_deep_gemm_apis"]
    assert namespace["_fp8_gemm_nt_impl"] is symbols["ppu0017_fp8_gemm_nt"]
    assert namespace["_fp8_gemm_nt_impl"] is not symbols["fp8_gemm_nt"]
    assert (
        namespace["_bf16_grouped_masked_impl"]
        is symbols["ppu0017_m_grouped_bf16_gemm_nt_masked"]
    )
    assert (
        namespace["_grouped_masked_impl"]
        is symbols["ppu0017_fp8_m_grouped_gemm_nt_masked"]
    )
    # The unified line drops both fp8 nopad entries: V900 nopad callers route
    # through the contiguous entry instead of the legacy-arch kernels.
    assert apis["m_grouped_fp8_gemm_nt_nopad"] is None
    assert apis["m_grouped_fp8_fp4_gemm_nt_nopad"] is None
    # The fused/masked families move to the ppu0017_* signatures.
    assert (
        apis["m_grouped_fp8_gemm_nt_fused"]
        is symbols["ppu0017_m_grouped_fp8_gemm_nt_fused"]
    )
    assert (
        apis["m_grouped_fp8_fp4_gemm_nt_fused"]
        is symbols["ppu0017_m_grouped_fp8_fp4_gemm_nt_fused"]
    )
    assert (
        apis["m_grouped_bf16_gemm_nt_fused"]
        is symbols["ppu0017_m_grouped_bf16_gemm_nt_fused"]
    )
    assert (
        apis["ppu0017_moe_align_block_size"] is symbols["ppu0017_moe_align_block_size"]
    )
    assert namespace["_deep_gemm_initialized"] is True


def test_v900_pre_rename_line_keeps_generic_modern_names() -> None:
    namespace, symbols = _run_lazy_init(
        ppu17=True, renamed=False, package_names=LEGACY_NAMES + MODERN_NAMES
    )
    apis = namespace["_deep_gemm_apis"]
    assert namespace["_fp8_gemm_nt_impl"] is symbols["fp8_gemm_nt"]
    assert (
        namespace["_bf16_grouped_masked_impl"]
        is symbols["m_grouped_bf16_gemm_nt_masked"]
    )
    # The 2.6 line keeps raw-count nopad entries and the legacy fused names.
    assert apis["m_grouped_fp8_gemm_nt_nopad"] is symbols["m_grouped_fp8_gemm_nt_nopad"]
    assert apis["m_grouped_fp8_gemm_nt_fused"] is symbols["m_grouped_fp8_gemm_nt_fused"]
    assert "ppu0017_moe_align_block_size" not in apis


def test_pre_v900_keeps_legacy_aliases_without_ppu0017_lookups() -> None:
    namespace, symbols = _run_lazy_init(
        ppu17=False, renamed=True, package_names=LEGACY_NAMES + MODERN_NAMES
    )
    apis = namespace["_deep_gemm_apis"]
    assert namespace["_fp8_gemm_nt_impl"] is symbols["gemm_fp8_fp8_bf16_nt"]
    assert (
        namespace["_bf16_grouped_masked_impl"]
        is symbols["m_grouped_gemm_bf16_bf16_bf16_nt_masked"]
    )
    assert namespace["_grouped_masked_impl"] is symbols["fp8_m_grouped_gemm_nt_masked"]
    # Pre-V900 never enters the modern-name resolution block: those APIs stay
    # completely unresolved, so callers report unavailable and fall back.
    assert "m_grouped_fp8_gemm_nt_fused" not in apis
    assert "m_grouped_fp8_gemm_nt_nopad" not in apis
    assert (
        apis["fp8_m_grouped_gemm_nt_masked"] is symbols["fp8_m_grouped_gemm_nt_masked"]
    )
    assert "ppu0017_moe_align_block_size" not in apis


def test_missing_package_symbols_stay_unavailable() -> None:
    # A unified-line package missing one renamed entry must not crash the
    # resolution; that API simply reports unavailable so callers fall back.
    missing = "ppu0017_m_grouped_bf16_gemm_nt_masked"
    names = tuple(n for n in V900_NAMES if n != missing)
    namespace, _ = _run_lazy_init(
        ppu17=True, renamed=True, package_names=LEGACY_NAMES + MODERN_NAMES + names
    )
    assert namespace["_bf16_grouped_masked_impl"] is None


@pytest.mark.parametrize(
    ("operand", "attribute", "value", "expected"),
    [
        ("x", "is_cuda", True, True),
        ("x", "is_cuda", False, False),
        ("weight", "is_cuda", False, False),
        ("x", "device", "cuda:1", False),
        ("x", "dim", lambda: 0, False),
        ("x", "shape", (4, 32), False),
        ("x", "dtype", "fp32", False),
        ("weight", "dtype", "fp32", False),
        ("weight", "shape", (0, 16), False),
        ("x", "is_contiguous", lambda: False, False),
    ],
)
def test_v900_bf16_dense_preserves_device_and_shape_contract(
    operand, attribute, value, expected
):
    x = types.SimpleNamespace(
        dtype="bf16",
        is_cuda=True,
        device="cuda:0",
        dim=lambda: 2,
        shape=(4, 16),
        is_contiguous=lambda: True,
    )
    weight = types.SimpleNamespace(
        dtype="bf16",
        is_cuda=True,
        device="cuda:0",
        dim=lambda: 2,
        shape=(65, 16),
        is_contiguous=lambda: True,
    )
    setattr(x if operand == "x" else weight, attribute, value)
    gate = function(
        DEEP_GEMM,
        "should_use_deepgemm_for_bf16_linear",
        {
            "torch": types.SimpleNamespace(bfloat16="bf16"),
            "_IS_PPU_17": True,
            "_BF16_DENSE_V900_AVAILABLE": True,
        },
    )
    assert gate(x, weight, bias=object()) is expected


# ---------------------------------------------------------------------------
# Unified _supports_expert_bias(): every DeepGEMM expert rejects bias on unified V900
# ---------------------------------------------------------------------------

# (file, "Class._supports_expert_bias", gated): gated impls depend on the two probes;
# constant impls must reject bias on every platform combination.
BIAS_IMPLS = [
    (MOE, "PPUDeepGemmExperts._supports_expert_bias", False),
    (MOE, "PPUDeepGemmExpertsMXFP4._supports_expert_bias", True),
    (MOE, "PPUDeepGemmExpertsMXFP4W4A8._supports_expert_bias", False),
    (BATCHED, "PPUBatchedDeepGemmExperts._supports_expert_bias", False),
    (BATCHED, "PPUBatchedDeepGemmExpertsMXFP4._supports_expert_bias", True),
    (BATCHED, "PPUBatchedDeepGemmExpertsMXFP4W4A8._supports_expert_bias", False),
]


@pytest.mark.parametrize(("path", "name", "gated"), BIAS_IMPLS)
@pytest.mark.parametrize(
    ("ppu17", "renamed"), [(True, True), (True, False), (False, True)]
)
def test_supports_expert_bias_rejects_unified_v900(
    path: str, name: str, gated: bool, ppu17: bool, renamed: bool
) -> None:
    namespace = {
        "is_ppu_17": lambda: ppu17,
        "dg_has_renamed_entries": lambda: renamed,
    }
    probe = function(path, name, namespace)
    expected = not (ppu17 and renamed) if gated else False
    assert probe() is expected


# ---------------------------------------------------------------------------
# use_fused_path: the MXFP4 fused path never runs on V900
# ---------------------------------------------------------------------------


def test_mxfp4_fused_path_excludes_v900() -> None:
    tree = ast.parse((ROOT / MOE).read_text())
    mxfp4 = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PPUDeepGemmExpertsMXFP4"
    )
    assignments = [
        node
        for node in ast.walk(mxfp4)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "use_fused_path"
            for target in node.targets
        )
    ]
    assert len(assignments) == 1
    operands = list(ast.walk(assignments[0].value))
    negated = [
        node
        for node in operands
        if isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and isinstance(node.operand, ast.Call)
        and isinstance(node.operand.func, ast.Name)
        and node.operand.func.id == "is_ppu_17"
    ]
    assert negated, "MXFP4 use_fused_path must exclude V900 (unified line)"


# ---------------------------------------------------------------------------
# deepgemm_moe_permute: block rounding + -1 padding only on the unified line
# ---------------------------------------------------------------------------


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


@pytest.mark.requires_runtime
@pytest.mark.parametrize(
    ("ppu17", "renamed", "block_m", "aligned"),
    [
        pytest.param(True, True, 4, True, id="v900-unified"),
        pytest.param(True, False, 4, False, id="v900-2.6-line"),
        pytest.param(False, True, 4, False, id="pre-v900"),
        pytest.param(True, True, 1, False, id="v900-block-m-1"),
    ],
)
def test_permute_rounds_counts_and_marks_padding_only_on_unified(
    ppu17: bool, renamed: bool, block_m: int, aligned: bool
) -> None:
    torch = pytest.importorskip("torch")

    counts = torch.tensor([3, 1], dtype=torch.int32)
    scatter_seen: dict[str, object] = {}

    def fake_ep_scatter(**kwargs):
        # Emulates the kernel contract: each region of the count it is handed
        # is labelled with the expert id; untouched rows keep the -1 fill.
        rounded = kwargs["num_recv_tokens_per_expert"].tolist()
        expert_ids = kwargs["m_indices"]
        start = 0
        for expert, length in enumerate(rounded):
            expert_ids[start : start + length] = expert
            start += length
        scatter_seen["counts"] = rounded

    def aligned_m(*, M, num_topk, local_num_experts, alignment, expert_tokens_meta):
        assert expert_tokens_meta is None
        return _round_up(M * num_topk + local_num_experts * (alignment - 1), alignment)

    namespace = {
        "torch": torch,
        "mk": types.SimpleNamespace(ExpertTokensMetadata=object),
        "is_ppu_17": lambda: ppu17,
        "dg_has_renamed_entries": lambda: renamed,
        "get_mk_alignment_for_contiguous_layout": lambda **kwargs: (block_m, 128),
        "compute_aligned_M": aligned_m,
        "count_expert_num_tokens": lambda topk_ids, experts, expert_map: counts,
        "ep_scatter": fake_ep_scatter,
    }
    permute = function(UTILS, "deepgemm_moe_permute", namespace)

    aq = torch.zeros(2, 128, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    _, _, expert_ids, inv_perm, returned_counts = permute(
        aq,
        None,
        topk_ids,
        local_num_experts=2,
        expert_map=None,
        expert_tokens_meta=None,
    )

    expected_counts = [4, 4] if aligned else [3, 1]
    assert scatter_seen["counts"] == expected_counts
    assert returned_counts is counts
    assert inv_perm.shape == topk_ids.shape

    rows = expert_ids.tolist()
    if aligned:
        # Regions are rounded to [4, 4]; rows beyond each expert's real count
        # are back to -1 so the contiguous kernel skips them.
        assert rows[0:2] == [0, 0]
        assert rows[3] == -1
        assert rows[4] == 1
        assert all(row == -1 for row in rows[5:])
    else:
        # Raw counts: the scatter labels exactly the real rows; no rewrite.
        assert rows[0:3] == [0, 0, 0]
        assert rows[3] == 1
