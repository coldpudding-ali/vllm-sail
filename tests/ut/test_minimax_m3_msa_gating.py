# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniMax M3 SAIL-MSA gating policy.

``gating`` needs only a handful of names from ``torch``, ``vllm.logger`` and
``vllm.platforms``, so the CPU-only tier stubs exactly those instead of
skipping — the dtype matrix is pure policy and must be covered everywhere.
"""

from __future__ import annotations

import importlib
import logging
import sys
import types
from collections.abc import Iterator
from unittest.mock import MagicMock, Mock

import pytest

import vllm_sail.models.minimax_m3_msa  # noqa: F401  (marks the parent package)
from tests.support.source import function

_MODULE = "vllm_sail.models.minimax_m3_msa.gating"

#: Shapes of the M3.1 checkpoint at TP8 (one KV head, one index head per rank).
_BASE = dict(
    topk_blocks=16,
    block_size=128,
    score_type="max",
    head_dim=128,
    idx_head_dim=128,
    num_q_heads=8,
    num_kv_heads=1,
    num_idx_heads=1,
    kv_cache_dtype="fp8",
    indexer_kv_dtype="fp8",
    max_model_len=100_000,
)


class _OnceLogger:
    """Stand-in for vLLM's ``init_logger`` result (``*_once`` methods)."""

    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def __getattr__(self, name: str):
        return getattr(self._logger, name)

    def info_once(self, *args, **kwargs) -> None:
        del args, kwargs

    def warning_once(self, *args, **kwargs) -> None:
        del args, kwargs


class _Harness:
    """Loaded gating module with the fakes its decisions depend on."""

    def __init__(self, module: types.ModuleType, capability: tuple[int, int]) -> None:
        self.module = module
        self.capability = capability

    def decide(self, **overrides):
        return self.module.decide(**{**_BASE, **overrides})

    def set_sail_available(self, available: bool) -> None:
        self.module.sail_msa_available = lambda: available


@pytest.fixture(params=[(8, 9), (8, 0)], ids=["890p", "810e"])
def harness(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_Harness]:
    capability = request.param
    if "vllm" not in sys.modules:
        vllm = types.ModuleType("vllm")
        vllm.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm)

    logger_mod = sys.modules.get("vllm.logger")
    if logger_mod is None or not hasattr(logger_mod, "init_logger"):
        logger_mod = types.ModuleType("vllm.logger")
        logger_mod.init_logger = _OnceLogger
        monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)

    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = types.SimpleNamespace(is_ppu=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    torch = types.ModuleType("torch")
    torch.float32 = "torch.float32"
    torch.bfloat16 = "torch.bfloat16"
    torch.dtype = object
    torch.cuda = types.SimpleNamespace(get_device_capability=lambda *a, **k: capability)
    monkeypatch.setitem(sys.modules, "torch", torch)

    monkeypatch.delenv("VLLM_SAIL_MINIMAX_M3_MSA", raising=False)
    monkeypatch.delenv("VLLM_PPU_MINIMAX_M3_MSA", raising=False)

    monkeypatch.delitem(sys.modules, _MODULE, raising=False)
    module = importlib.import_module(_MODULE)
    module.sail_msa_available = lambda: True
    yield _Harness(module, capability)
    sys.modules.pop(_MODULE, None)


@pytest.mark.parametrize(
    ("queries", "expected"),
    [
        pytest.param([40] * 192, True, id="shared-prefix"),
        pytest.param([1] * 191 + [33], False, id="mixed-prefill"),
        pytest.param([32] * 192, None, id="short-queries"),
        pytest.param([1] * 192, None, id="decode"),
    ],
)
def test_sparse_plan_shared_prefix(harness: _Harness, queries, expected) -> None:
    # 1,023 full cached pages plus one partial page per request. The CSR
    # histogram needs 384 KiB even though all requests share the prefix.
    policy = harness.module.sparse_plan_policy(
        types.SimpleNamespace(min=lambda: min(queries)),
        types.SimpleNamespace(tolist=lambda: [130_944 + q for q in queries]),
        max_qo_len=max(queries),
        sparse_prefill_threshold=32,
        smem_limit=256 * 1024,
    )
    assert policy.needs_workspace
    assert policy.qo_len_uniform_override is expected


@pytest.mark.parametrize(
    ("kv_lens", "limit", "expected"),
    [
        pytest.param([100_000], 256 * 1024, None, id="single-long-prefill"),
        pytest.param([131_072] * 128, 256 * 1024, None, id="exact-fit"),
        # Round each request up separately. Rounding the sum would fit.
        pytest.param([130_984] * 128 + [40], 256 * 1024, True, id="one-extra-page"),
        # 8,192 pages fit with one warp, but MSA launches four (64 KiB).
        pytest.param([131_072] * 8, 48 * 1024, True, id="four-warps"),
    ],
)
def test_sparse_plan_shared_memory_limit(
    harness: _Harness, kv_lens, limit, expected
) -> None:
    policy = harness.module.sparse_plan_policy(
        types.SimpleNamespace(min=lambda: 40),
        types.SimpleNamespace(tolist=lambda: kv_lens),
        max_qo_len=40,
        sparse_prefill_threshold=32,
        smem_limit=limit,
    )
    assert policy.needs_workspace is (expected is not None)
    assert policy.qo_len_uniform_override is expected


@pytest.mark.parametrize(
    ("threshold", "queries", "needs_workspace"),
    [
        pytest.param(32, [1], True, id="decode"),
        pytest.param(32, [32], True, id="last-legacy"),
        pytest.param(32, [33], False, id="first-csr"),
        pytest.param(32, [1, 33], False, id="mixed-csr"),
        pytest.param(64, [40], True, id="raised-cutoff"),
        pytest.param(16, [17], False, id="lowered-cutoff"),
        pytest.param(None, [128], True, id="unknown-cutoff"),
    ],
)
def test_sparse_plan_auto_route(
    harness: _Harness, threshold, queries, needs_workspace
) -> None:
    # Auto mode passes the same override for both workspace paths.
    policy = harness.module.sparse_plan_policy(
        types.SimpleNamespace(min=lambda: min(queries)),
        types.SimpleNamespace(tolist=lambda: queries),
        max_qo_len=max(queries),
        sparse_prefill_threshold=threshold,
        smem_limit=256 * 1024,
    )
    assert policy.needs_workspace is needs_workspace
    assert policy.qo_len_uniform_override is None


@pytest.mark.parametrize(
    "helper", [None, lambda: 32, lambda sparse: -1, lambda sparse: True]
)
def test_unavailable_sparse_threshold(harness: _Harness, helper) -> None:
    from vllm_sail.models.minimax_m3_msa import adapter

    api = types.SimpleNamespace(_prefill_qlen_threshold=helper)
    assert adapter._sparse_prefill_threshold(api) is None


@pytest.mark.parametrize("threshold", [32, 64, None])
def test_eager_builder_workspace_dispatch(harness: _Harness, threshold, monkeypatch):
    from vllm_sail.models.minimax_m3_msa import adapter

    class Base:
        def build(self, *args):
            return Mock()

    builder_cls = function(
        "vllm_sail/models/minimax_m3_msa/attention.py",
        "MiniMaxM3SparseSailMSAMetadataBuilder",
        {
            "MiniMaxM3SparseMetadataBuilder": Base,
            "MiniMaxM3SparseSailMSAMetadata": types.SimpleNamespace,
            "AttentionCGSupport": Mock(),
            "torch": Mock(),
            "PAGE_SIZE": 128,
            "plan_device": Mock(return_value=0),
            "flat_page_table": Mock(),
            "sparse_plan_policy": harness.module.sparse_plan_policy,
        },
    )
    msa = Mock()
    msa.api._prefill_qlen_threshold.return_value = threshold
    monkeypatch.setitem(sys.modules, "msa_for_sail", msa)
    builder = builder_cls.__new__(builder_cls)
    builder._ops = adapter.sail_msa_ops.__wrapped__()  # Don't cache fake ops.
    msa.api._prefill_qlen_threshold.assert_called_once_with(True)
    builder._plans = Mock()
    builder._graphs = types.SimpleNamespace(max_query_len=0)  # Eager batches only.
    builder.num_q_heads, builder.num_kv_heads, builder.topk_blocks = 8, 1, 16
    builder.use_fp8_kv = harness.capability == (8, 9)
    workspace = builder._plans.get.return_value

    # Reuse one builder across route switches, including both overflow cases.
    for queries, limit, expected, override in [
        ([1], 65536, workspace, None),
        ([40], 65536, None if threshold == 32 else workspace, None),
        ([1, 65], 65536, None if threshold is not None else workspace, None),
        ([65, 65], 0, workspace, True),
        ([1, 65], 0, workspace, False),
        ([65], 65536, None if threshold is not None else workspace, None),
        ([32], 65536, workspace, None),
    ]:
        builder._smem_limit = limit
        builder._plans.get.reset_mock()
        rows = len(queries)
        md = MagicMock(num_reqs=rows, max_query_len=max(queries))
        qsl = md.query_start_loc_cpu[: rows + 1]
        qo = (qsl[1:] - qsl[:-1]).to.return_value
        qo.max.return_value, qo.min.return_value = max(queries), min(queries)
        qo.sum.return_value = sum(queries)
        md.seq_lens[:rows].cpu().to().tolist.return_value = queries
        msa.fmha_sail_plan.reset_mock()
        msa.fmha_sail_plan.return_value = (False, 0, rows, {}, None)
        builder.build(0, md)
        msa.fmha_sail_plan.assert_called_once()
        kwargs = msa.fmha_sail_plan.call_args.kwargs
        assert kwargs["given_workspace"] is expected
        assert kwargs["qo_len_uniform_override"] is override
        assert kwargs["use_fp8_kvcache"] is builder.use_fp8_kv
        expected_calls = int(expected is not None)
        assert builder._plans.get.call_count == qo.sum.call_count == expected_calls


def test_890p_fp8_defaults_select_fp8_trio(harness: _Harness) -> None:
    if harness.capability != (8, 9):
        pytest.skip("890P-only default")
    selection = harness.decide()
    assert selection.enable
    assert selection.indexer_fp8 and selection.attend_fp8
    assert selection.score_dtype == "torch.bfloat16"


def test_bf16_kv_selects_bf16_trio(harness: _Harness) -> None:
    selection = harness.decide(kv_cache_dtype="bfloat16", indexer_kv_dtype="bf16")
    assert selection.enable
    assert not selection.indexer_fp8
    assert not selection.attend_fp8
    assert selection.score_dtype == "torch.float32"


def test_890p_explicit_bf16_indexer_keeps_fp8_attend(harness: _Harness) -> None:
    if harness.capability != (8, 9):
        pytest.skip("890P-only combination")
    selection = harness.decide(indexer_kv_dtype="bf16")
    assert selection.enable
    assert not selection.indexer_fp8
    assert selection.attend_fp8
    assert selection.score_dtype == "torch.float32"


def test_890p_bf16_kv_with_fp8_indexer_is_served(harness: _Harness) -> None:
    if harness.capability != (8, 9):
        pytest.skip("890P-only combination")
    selection = harness.decide(kv_cache_dtype="bfloat16", indexer_kv_dtype="fp8")
    assert selection.enable
    assert selection.indexer_fp8 and not selection.attend_fp8
    # fp8 OnlyScore only has a bf16 logits variant.
    assert selection.score_dtype == "torch.bfloat16"


def test_810e_rejects_fp8_paths(harness: _Harness) -> None:
    if harness.capability == (8, 9):
        pytest.skip("810E-only policy")
    selection = harness.decide()
    assert not selection.enable
    assert "890P" in selection.reason
    selection = harness.decide(indexer_kv_dtype="bf16")
    assert not selection.enable
    assert "890P" in selection.reason


def test_disable_switch_and_missing_library(harness: _Harness, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SAIL_MINIMAX_M3_MSA", "0")
    assert not harness.decide().enable
    monkeypatch.delenv("VLLM_SAIL_MINIMAX_M3_MSA")
    harness.set_sail_available(False)
    selection = harness.decide()
    assert not selection.enable
    assert "msa_for_sail" in selection.reason


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"topk_blocks": 32}, "sparse_topk_blocks"),
        ({"block_size": 64}, "block_size"),
        ({"score_type": "sum"}, "score_type"),
        ({"head_dim": 64}, "head_dim"),
        ({"idx_head_dim": 64}, "sparse_index_dim"),
        ({"num_idx_heads": 2}, "num_index_heads"),
        ({"max_model_len": 12_288 * 128}, "tile limit"),
        ({"kv_cache_dtype": "nvfp4"}, "kv_cache_dtype"),
        ({"indexer_kv_dtype": "nvfp4"}, "indexer_kv_dtype"),
    ],
)
def test_unsupported_shapes_disable_the_path(
    harness: _Harness, overrides: dict, needle: str
) -> None:
    selection = harness.decide(**overrides)
    assert not selection.enable
    assert needle in selection.reason


def test_default_indexer_dtype_follows_890p_fp8_cache(harness: _Harness) -> None:
    config = _config(cache_dtype="fp8")
    default = harness.module.default_indexer_kv_dtype("bf16", config)
    if harness.capability == (8, 9):
        assert default == "fp8"
    else:
        assert default is None

    assert harness.module.default_indexer_kv_dtype("bf16", _config("bfloat16")) is None
    assert harness.module.default_indexer_kv_dtype("fp8", config) is None


@pytest.mark.parametrize("model_type", ["qwen4_exp", None])
def test_default_indexer_dtype_ignores_other_models(
    harness: _Harness, model_type: str | None
) -> None:
    # Other sparse-indexer models resolve the same AttentionConfig field.
    config = _config(cache_dtype="fp8", model_type=model_type)
    assert harness.module.default_indexer_kv_dtype("bf16", config) is None
    assert not harness.module.is_minimax_m3(None)


def test_multimodal_wrapper_is_recognized_by_its_text_config(
    harness: _Harness,
) -> None:
    config = _config(cache_dtype="fp8")
    text_config = config.model_config.hf_config
    config.model_config.hf_config = types.SimpleNamespace(
        model_type="wrapper", text_config=text_config
    )
    assert harness.module.is_minimax_m3(config)


def test_decide_from_config_resolves_auto_index_dtype(harness: _Harness) -> None:
    selection = harness.module.decide_from_config(_config(cache_dtype="fp8"))
    if harness.capability == (8, 9):
        assert selection.enable
        assert selection.indexer_fp8 and selection.attend_fp8
        assert selection.score_dtype == "torch.bfloat16"
    else:
        assert not selection.enable

    selection = harness.module.decide_from_config(_config(cache_dtype="bfloat16"))
    assert selection.enable
    assert not selection.indexer_fp8 and not selection.attend_fp8
    assert selection.score_dtype == "torch.float32"


def _config(
    cache_dtype: str, model_type: str | None = "minimax_m3_text"
) -> types.SimpleNamespace:
    hf_config = types.SimpleNamespace(
        model_type=model_type,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        index_topk_blocks=16,
        index_head_dim=128,
        index_n_heads=4,
    )
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_config=hf_config, max_model_len=100_000),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=8),
        cache_config=types.SimpleNamespace(block_size=128, cache_dtype=cache_dtype),
        attention_config=types.SimpleNamespace(indexer_kv_dtype="auto"),
    )
