# SPDX-License-Identifier: Apache-2.0
"""BF16 ShardQ gates and builder behavior without a device runtime."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch

PATCH = "vllm_sail/patch/enhancement/attention/glm_shardq.py"


class FlashImpl:
    supports_shardq = True


@pytest.fixture
def case(modules):
    platform = NS(is_ppu=lambda: True, is_device_capability=lambda cc: cc == 89)
    config = NS(
        attention_config=NS(sparse_mla_shard_q=True),
        cache_config=NS(cache_dtype="auto"),
        speculative_config=None,
        parallel_config=NS(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=NS(cudagraph_mode=NS(mixed_mode=lambda: "NONE")),
        model_config=NS(
            dtype="bf16",
            hf_text_config=NS(model_type="glm_moe_dsa", num_hidden_layers=78),
        ),
    )
    config.parallel_config.for_group = lambda kind: NS(
        prefill_context_parallel_size=config.parallel_config.tensor_parallel_size
        if kind == "attention"
        else 1,
        decode_context_parallel_size=1,
    )
    layer = NS(
        impl=FlashImpl(),
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dtype="auto",
        use_sparse=True,
        use_shardq=False,
        hisparse_cache=None,
        layer_name="model.layers.77.self_attn",
        indexer=NS(indexer_op=NS(k_cache=NS(head_dim=128))),
    )
    original = Mock()

    class Attention:
        def __init__(self, *args, **kwargs):
            original(self, *args, **kwargs)

    class Common:
        def build(self, prefix, metadata):
            return "common", prefix, metadata

    class Flash(Common):
        def build(self, prefix, metadata):
            return "upstream", prefix, metadata

    modules(
        "vllm.model_executor.models.utils",
        extract_layer_index=lambda name: int(name.split(".")[2]),
    )
    modules("torch", bfloat16="bf16")
    modules("vllm.platforms", current_platform=platform)
    modules(
        "vllm.config",
        CUDAGraphMode=NS(FULL="FULL"),
        get_current_vllm_config=lambda: config,
    )
    mla = modules(
        "vllm.model_executor.layers.attention.mla_attention",
        MLAAttention=Attention,
        ParallelGroup=NS(ATTENTION="attention", INDEXER="indexer"),
        allocate_shardq_buffers=Mock(),
    )
    modules(
        "vllm.v1.attention.backends.mla.flashmla_sparse",
        FlashMLASparseImpl=FlashImpl,
        FlashMLASparseMetadataBuilder=Flash,
    )
    # Upstream now handles BF16 ShardQ metadata without a builder patch.
    load_patch(PATCH)
    return NS(
        layer=layer,
        config=config,
        current_platform=platform,
        mla=mla,
        _init=original,
        init_mla=Attention.__init__,
        builder=Flash(),
    )


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
@pytest.mark.parametrize("cap", [80, 89])
def test_standard_uses_native_workspace_and_indexer(case, tp, cap):
    case.current_platform.is_device_capability = lambda cc: cc == cap
    case.config.parallel_config.tensor_parallel_size = tp
    layer = case.layer
    layer.num_heads = 64 // tp
    case.init_mla(layer, shardq_eligible=False)
    case._init.assert_called_once_with(layer, shardq_eligible=False)
    case.mla.allocate_shardq_buffers.assert_called_once_with(
        case.config, 64 // tp, 576, 512, "bf16", "bf16"
    )
    assert layer.use_shardq and layer.impl.use_shardq
    cache = layer.indexer.indexer_op.k_cache
    assert cache.use_shardq and cache.shardq_layer_name == layer.layer_name
    assert layer.shardq_index_entry_bytes == 128


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("eligible", [True, False])
def test_flash_respects_public_switch_and_backbone_opt_in(case, eligible, enabled):
    case.config.attention_config.sparse_mla_shard_q = enabled
    case.config.model_config.hf_text_config.model_type = "glm5_next_text"
    case.layer.qk_rope_head_dim = 0
    case.layer.indexer = None
    case.init_mla(case.layer, shardq_eligible=eligible)
    assert case.layer.use_shardq is (enabled and eligible)
    if enabled and eligible:
        case.mla.allocate_shardq_buffers.assert_called_once_with(
            case.config, 8, 512, 512, "bf16", "bf16"
        )
    else:
        case.mla.allocate_shardq_buffers.assert_not_called()


@pytest.mark.parametrize("model_type", ["deepseek_v32", "kimi_k3", "hy_v4", None])
def test_non_glm_does_not_require_glm_layer_attributes(case, model_type):
    case.config.model_config.hf_text_config = NS(model_type=model_type)
    layer = NS(use_sparse=True, use_shardq=False)
    case.init_mla(layer, shardq_eligible=True)
    case._init.assert_called_once_with(layer, shardq_eligible=True)
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert vars(layer) == {"use_sparse": True, "use_shardq": False}


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next_text"])
@pytest.mark.parametrize(
    "cache_dtype,steps,share,override,draft_kv,expected",
    [
        ("fp8_ds_mla", 0, False, None, None, False),  # skipped BF16 layer
        ("bfloat16", 0, False, None, None, True),
        ("auto", 2, True, None, None, False),
        ("auto", 2, False, True, None, False),
        ("auto", 2, True, False, None, True),
        ("auto", 2, False, None, None, True),
        ("auto", 1, True, None, None, True),
        ("auto", 1, False, None, "fp8_ds_mla", False),
    ],
)
def test_shared_indexer_layout(
    case, model_type, cache_dtype, steps, share, override, draft_kv, expected
):
    # A BF16 layer can share its indexer builder with a full-order consumer.
    case.config.cache_config.cache_dtype = cache_dtype
    case.config.model_config.hf_text_config.model_type = model_type
    flash = model_type == "glm5_next_text"
    case.layer.qk_rope_head_dim = 0 if flash else 64
    if steps:
        case.config.speculative_config = NS(
            method="mtp",
            num_speculative_tokens=steps,
            kv_cache_dtype=draft_kv,
            index_share_for_mtp_iteration=override,
            draft_model_config=NS(hf_config=NS(index_share_for_mtp_iteration=share)),
        )
    case.init_mla(case.layer, shardq_eligible=flash)
    cache = case.layer.indexer.indexer_op.k_cache
    assert case.layer.use_shardq is expected
    assert getattr(cache, "use_shardq", False) is expected
    assert case.mla.allocate_shardq_buffers.called is expected

    case.builder.vllm_config = case.config
    case.builder.use_shardq = True
    case.builder.use_fp8_kv_cache = False
    assert case.builder.build(12, metadata=34) == ("upstream", 12, 34)


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "tp,tokens,mixed,share",
    [
        (8, 8192, True, False),
        (2, 2048, False, True),
        (2, 2049, False, True),
        (2, 2049, False, False),
    ],
)
def test_full_order_consumers_keep_source_rows(
    case, upstream_source_root, tp, tokens, mixed, share
):
    """A full-order consumer must still find the row at its original offset."""
    import numpy as np

    from tests.support.source import load_shardq_split

    config = case.config
    config.parallel_config.tensor_parallel_size = tp
    case.layer.num_heads = 64 // tp
    if mixed:
        config.cache_config.cache_dtype = "fp8_ds_mla"
    else:
        config.speculative_config = NS(
            method="mtp",
            num_speculative_tokens=2,
            kv_cache_dtype=None,
            index_share_for_mtp_iteration=share,
        )
    case.init_mla(case.layer)
    cache = case.layer.indexer.indexer_op.k_cache

    # Use the pinned splitter with one prefill and no cached prefix.
    config.model_config.hf_text_config.index_topk = 2048
    config.attention_config.hisparse_config = None
    config.attention_config.sparse_mla_shard_q_min_tokens = 1024
    config.attention_config.sparse_mla_shard_q_min_avg_context = None

    class QueryLengths(np.ndarray):
        def numpy(self):
            return np.asarray(self)

    common = NS(
        num_reqs=1,
        query_start_loc=NS(device="cpu"),
        query_start_loc_cpu=NS(diff=lambda: np.array([tokens]).view(QueryLengths)),
        seq_lens_cpu_upper_bound=np.array([tokens]),
    )
    group = NS(world_size=tp, rank_in_group=0)
    namespace = dict(
        __name__=__name__,
        np=np,
        max_decode_query_len=lambda _: 3 if not mixed else 1,
        split_decodes_and_prefills=lambda *a, **kw: (0, 1, 0, tokens),
    )
    build = load_shardq_split(upstream_source_root, namespace, group)
    split = build(common, config) if getattr(cache, "use_shardq", False) else None
    if not mixed and not share:
        # With no reuse the next step recomputes indices. Keep the fast path.
        assert split.num_tokens_per_rank == [1025, 1024]
        return

    for rank in range(tp):
        group.rank_in_group = rank
        source = (
            build(common, config).local_token_ids_cpu
            if split is not None
            else np.arange(tokens)
        )
        rows = np.full(tokens, -1)
        rows[: len(source)] = source
        if mixed:
            np.testing.assert_array_equal(rows, np.arange(tokens))
        else:
            assert rows[tokens - 1] == tokens - 1


def test_other_speculative_methods_keep_shardq(case):
    case.config.speculative_config = NS(method="ngram")
    case.init_mla(case.layer)
    assert case.layer.use_shardq


def test_native_shardq_keeps_its_workspace_and_indexer(case):
    case.layer.use_shardq = case.layer.impl.use_shardq = True
    case.init_mla(case.layer, shardq_eligible=True)
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert case.layer.use_shardq and case.layer.impl.use_shardq
    assert vars(case.layer.indexer.indexer_op.k_cache) == {"head_dim": 128}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("current_platform.is_ppu", lambda: False),
        ("current_platform.is_device_capability", lambda cc: cc == 90),
        ("config.parallel_config.prefill_context_parallel_size", 2),
        ("config.parallel_config.decode_context_parallel_size", 2),
        ("config.parallel_config.tensor_parallel_size", 1),
        ("config.parallel_config.use_ubatching", True),
        ("config.attention_config.sparse_mla_shard_q", False),
        ("config.compilation_config.cudagraph_mode.mixed_mode", lambda: "FULL"),
        ("config.model_config.hf_text_config.model_type", "other"),
        ("config.model_config.dtype", "fp16"),
        ("layer.layer_name", "model.layers.78.self_attn"),
        ("layer.kv_cache_dtype", "fp8_ds_mla"),
        ("layer.kv_cache_dtype", "nvfp4_ds_mla"),
        ("layer.kv_cache_dtype", "float16"),
        ("layer.impl.supports_shardq", False),
        ("layer.kv_lora_rank", 256),
        ("layer.qk_rope_head_dim", 0),
        ("layer.hisparse_cache", object()),
        ("layer.impl", object()),
        ("layer.use_sparse", False),
        ("layer.num_heads", 16),
    ],
)
def test_unsupported_config_keeps_original_path(case, path, value):
    target = case
    *parts, field = path.split(".")
    for part in parts:
        target = getattr(target, part)
    setattr(target, field, value)
    case.init_mla(case.layer)
    case._init.assert_called_once()
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert not case.layer.use_shardq
    assert not hasattr(case.layer.impl, "use_shardq")
    assert vars(case.layer.indexer.indexer_op.k_cache) == {"head_dim": 128}


@pytest.mark.parametrize("size", [1, 4, 8])
def test_default_shardq_uses_the_attention_group(case, size):
    case.config.attention_config.sparse_mla_shard_q = None
    case.config.parallel_config.for_group = lambda kind: NS(
        prefill_context_parallel_size=size if kind == "attention" else 1,
        decode_context_parallel_size=1,
    )
    case.init_mla(case.layer)
    assert case.layer.use_shardq is (size == 8)


@pytest.mark.upstream_source
@pytest.mark.parametrize("fp8", [False, True])
def test_upstream_shardq_builder_only_creates_fp8_metadata_for_fp8(
    upstream_source_root, fp8
):
    from tests.support.source import function

    class Metadata:
        pass

    metadata, local = Metadata(), Metadata()
    metadata.shardq = NS(attn_metadata=local)
    common = object()
    base = NS(build=Mock(return_value=metadata))
    builder = NS(
        use_fp8_kv_cache=fp8,
        fp8_use_mixed_batch=False,
        _build_fp8_separate_prefill_decode=Mock(return_value="global"),
        _build_fp8_separate_prefill_decode_local=Mock(return_value="local"),
    )
    build = function(
        upstream_source_root / "vllm/v1/attention/backends/mla/flashmla_sparse.py",
        "FlashMLASparseMetadataBuilder.build",
        {"super": lambda: base, "FlashMLASparseMetadata": Metadata},
    )
    assert build(builder, 0, common) is metadata
    base.build.assert_called_once_with(0, common, False)
    if fp8:
        assert metadata.fp8_extra_metadata == "global"
        assert local.fp8_extra_metadata == "local"
    else:
        builder._build_fp8_separate_prefill_decode.assert_not_called()
        builder._build_fp8_separate_prefill_decode_local.assert_not_called()
