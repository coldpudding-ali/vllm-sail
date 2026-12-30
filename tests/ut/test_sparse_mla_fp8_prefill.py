# SPDX-License-Identifier: Apache-2.0
"""Sparse-MQA FP8 prefill patch: routing, kernel call shape and registration.

The patch module imports its vLLM target at import time, so the CPU tests load
it against a fake ``vllm.v1.attention.backends.mla.flashmla_sparse`` module and
a fake ``flash_mla`` wheel that records the quantized kernel call.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.support.source import definition
from vllm_sail import envs

# The patch module imports torch at module scope, so every test needs it.
pytestmark = pytest.mark.requires_runtime
torch = pytest.importorskip("torch")

MODULE = (
    Path(__file__).parents[2] / "vllm_sail/patch/performance/sparse_mla_fp8_prefill.py"
)
UPSTREAM = "vllm/v1/attention/backends/mla/flashmla_sparse.py"
UPSTREAM_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"
INIT_METHOD = "FlashMLASparseImpl.__init__"
INIT_TARGET = f"{UPSTREAM_MODULE}.{INIT_METHOD}"
MIXED_TARGET = f"{UPSTREAM_MODULE}.use_fp8_mixed_batch"
KERNEL_METHOD = "FlashMLASparseImpl._bf16_flash_mla_kernel"
KERNEL_TARGET = f"{UPSTREAM_MODULE}.{KERNEL_METHOD}"
SEPARATE_METHOD = "FlashMLASparseImpl._forward_fp8_kv_separate_prefill_decode"
SEPARATE_TARGET = f"{UPSTREAM_MODULE}.{SEPARATE_METHOD}"
ENV = "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL"

# Kimi K3.1-Pro shapes, shrunk: 7 tokens, ShardQ's 96 gathered heads, topk 2048.
TOKENS, HEADS, KV_ROWS, TOPK = 7, 96, 300, 2048


@pytest.fixture
def fp8_prefill(monkeypatch, modules, patch_utils_module):
    # The shared ``modules`` fixture is the ``add(name, **attrs)`` function itself.
    add = modules
    monkeypatch.setenv(ENV, "1")

    messages = []
    add("vllm.logger", init_logger=lambda name: NS(info_once=messages.append))
    platform = NS(is_ppu=lambda: True, get_device_capability=lambda: (8, 9))
    add("vllm.platforms", current_platform=platform)
    config = NS(
        pcp=1,
        dcp=1,
        cache_dtype="fp8_ds_mla",
        index_topk=TOPK,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        model_dtype=torch.bfloat16,
        hisparse=False,
        unresolvable=False,
    )

    def current_vllm_config():
        if config.unresolvable:
            raise RuntimeError("no vLLM config in this context")
        hf_text_config = NS(
            index_topk=config.index_topk,
            kv_lora_rank=config.kv_lora_rank,
            qk_rope_head_dim=config.qk_rope_head_dim,
        )
        return NS(
            parallel_config=NS(decode_context_parallel_size=config.dcp),
            cache_config=NS(cache_dtype=config.cache_dtype),
            model_config=NS(hf_text_config=hf_text_config, dtype=config.model_dtype),
            attention_config=NS(hisparse_config=NS() if config.hisparse else None),
        )

    add("vllm.config", get_current_vllm_config=current_vllm_config)
    add(
        "vllm.model_executor.layers.attention.mla_attention",
        get_mla_dims=lambda model_config: NS(
            kv_lora_rank=model_config.hf_text_config.kv_lora_rank,
            qk_rope_head_dim=model_config.hf_text_config.qk_rope_head_dim,
        ),
    )

    kernel_calls = []
    # Flipped per test: when False the fake kernel allocates its own output, so
    # the call site's copy must still run.
    kernel_owns_out = [True]

    def quantized_fwd(**kwargs):
        kernel_calls.append(kwargs)
        out = kwargs.get("out")
        if out is not None and kernel_owns_out[0]:
            out.fill_(3.0)
            return out, None, None
        q = kwargs["q"]
        return q.new_zeros(q.shape[0], q.shape[1], 512), None, None

    add("flash_mla", flash_mla_sparse_quantized_fwd=quantized_fwd)

    mixed_calls, upstream_kernel_calls = [], []
    upstream_separate_calls = []

    def use_fp8_mixed_batch(num_heads, use_hisparse, use_dcp):
        mixed_calls.append((num_heads, use_hisparse, use_dcp))
        return num_heads < 32

    def init(self, kv_cache_dtype="fp8_ds_mla", *, dcp_world_size=1, num_heads=12):
        self.kv_cache_dtype = kv_cache_dtype
        self.dcp_world_size = dcp_world_size
        self.num_heads = num_heads
        self.softmax_scale = 0.125
        self.fp8_use_mixed_batch = False
        self.pcp_dcp_kv_gather = False
        # Mirror the pinned constructor, including its short-circuit.
        if kv_cache_dtype in {"fp8_ds_mla", "nvfp4_ds_mla"}:
            self.pcp_dcp_kv_gather = config.pcp > 1 and config.dcp > 1
            self.fp8_use_mixed_batch = (
                not self.pcp_dcp_kv_gather and self._compute_fp8_mixed_batch()
            )

    def compute_mixed(self):
        return upstream.use_fp8_mixed_batch(
            self.num_heads, config.hisparse, self.dcp_world_size > 1
        )

    def _bf16_flash_mla_kernel(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        upstream_kernel_calls.append((self, q, topk_length, actual_num_heads, out))
        if out is None:
            return "upstream", None
        # Upstream's kernel writes into ``out`` and hands back the unpadded head
        # slice; the marker only has to tell the two callers apart.
        heads = q.shape[1] if actual_num_heads is None else actual_num_heads
        return out[:, :heads, :], out

    def _forward_fp8_kv_separate_prefill_decode(
        self, q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
    ):
        upstream_separate_calls.append((self, q, topk_indices, attn_metadata))
        return "upstream-separate", None

    class FP8SeparatePrefillDecode:
        pass

    class FlashMLASparseMetadata:
        pass

    # A class body does not close over the enclosing function, so the nested
    # attribute has to be bound after the class statement.
    FlashMLASparseMetadata.FP8SeparatePrefillDecode = FP8SeparatePrefillDecode

    class HiSparseMLAIndexGroup:
        pass

    gather_calls = []

    workspace = (
        None,
        torch.zeros(KV_ROWS, 576, dtype=torch.bfloat16),
        None,
        torch.zeros(TOKENS * 128 * 512, dtype=torch.bfloat16),
        torch.zeros(TOKENS, HEADS, 512, dtype=torch.bfloat16),
    )

    def convert_indices(req_ids, block_table, indices, **kwargs):
        return indices, torch.full((indices.shape[0],), 10, dtype=torch.int32)

    upstream = add(
        UPSTREAM_MODULE,
        use_fp8_mixed_batch=use_fp8_mixed_batch,
        FlashMLASparseImpl=type(
            "FlashMLASparseImpl",
            (),
            {
                "__init__": init,
                "_compute_fp8_mixed_batch": compute_mixed,
                "_bf16_flash_mla_kernel": _bf16_flash_mla_kernel,
                "_forward_fp8_kv_separate_prefill_decode": (
                    _forward_fp8_kv_separate_prefill_decode
                ),
            },
        ),
        FlashMLASparseMetadata=FlashMLASparseMetadata,
        HiSparseMLAIndexGroup=HiSparseMLAIndexGroup,
        flat_kv_row_view=lambda kv, block_size: (
            kv.reshape(-1, kv.shape[-1]),
            None,
        ),
        current_workspace_manager=lambda: NS(get_simultaneous=lambda *specs: workspace),
        current_stream=lambda: NS(wait_event=lambda event: None),
        round_up=lambda value, multiple: (
            (value + multiple - 1) // multiple * multiple
        ),
        triton_convert_req_index_to_global_index=convert_indices,
        reshape_query_for_spec_decode=lambda q, num_decodes: q,
        reshape_attn_output_for_spec_decode=lambda out: out,
        _fp8_kv_pages=lambda kv, block_size: (kv, None),
        ops=NS(
            cp_gather_and_upconvert_fp8_kv_cache=lambda *args: gather_calls.append(
                args
            ),
            cp_gather_and_upconvert_nvfp4_kv_cache=lambda *args: gather_calls.append(
                args
            ),
        ),
    )
    # The shared fixture only exposes ``patch``/``PATCH_MARKER``; the registry
    # assertions below need the same isolated module's PATCH_REGISTRY.
    add("vllm_sail.patch.utils", PATCH_REGISTRY=patch_utils_module.PATCH_REGISTRY)
    add("vllm_sail", envs=envs)

    spec = importlib.util.spec_from_file_location(
        "_test_sparse_mla_fp8_prefill", MODULE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return NS(
        module=module,
        upstream=upstream,
        platform=platform,
        config=config,
        torch=torch,
        messages=messages,
        mixed_calls=mixed_calls,
        upstream_kernel_calls=upstream_kernel_calls,
        upstream_separate_calls=upstream_separate_calls,
        kernel_calls=kernel_calls,
        kernel_owns_out=kernel_owns_out,
        gather_calls=gather_calls,
        workspace=workspace,
        fp8_metadata_class=FP8SeparatePrefillDecode,
        use_fp8_mixed_batch=use_fp8_mixed_batch,
        init=init,
        kernel=_bf16_flash_mla_kernel,
        separate=_forward_fp8_kv_separate_prefill_decode,
        utils=add("vllm_sail.patch.utils"),
    )


# The layer can use DCP even when the model-wide DCP size is one.
UNSUPPORTED = [
    "kernel_missing",
    "platform",
    "capability",
    "dcp",
    "layer_dcp",
    "bf16_cache",
    "bf16_model",
    "hisparse",
    "nope",
    "topk_too_large",
    "topk_not_multiple",
    "unknown",
]


def _break_one_condition(fp8_prefill, disable):
    """Make one platform or config condition of the route fail."""
    if disable == "kernel_missing":
        fp8_prefill.module._FLASHMLA_QUANTIZED_AVAILABLE = False
    elif disable == "platform":
        fp8_prefill.platform.is_ppu = lambda: False
    elif disable == "capability":
        fp8_prefill.platform.get_device_capability = lambda: (8, 0)
    elif disable == "dcp":
        fp8_prefill.config.dcp = 2
    elif disable == "bf16_cache":
        fp8_prefill.config.cache_dtype = "auto"
    elif disable == "bf16_model":
        fp8_prefill.config.model_dtype = fp8_prefill.torch.float16
    elif disable == "hisparse":
        fp8_prefill.config.hisparse = True
    elif disable == "nope":
        fp8_prefill.config.qk_rope_head_dim = 0
    elif disable == "topk_too_large":
        fp8_prefill.config.index_topk = 2240
    elif disable == "topk_not_multiple":
        fp8_prefill.config.index_topk = 100
    elif disable == "unknown":
        fp8_prefill.config.unresolvable = True


def _inputs(torch, *, heads=HEADS, q_dim=576, dtype=torch.bfloat16, topk=TOPK):
    q = torch.randn(TOKENS, heads, q_dim).to(dtype)
    kv = torch.randn(KV_ROWS, q_dim).to(dtype)
    indices = torch.full((TOKENS, topk), 1, dtype=torch.int32)
    lengths = torch.full((TOKENS,), 10, dtype=torch.int32)
    return q, kv, indices, lengths


def test_install_replaces_targets_and_records_the_originals(fp8_prefill):
    module = fp8_prefill.module
    upstream = fp8_prefill.upstream
    utils = fp8_prefill.utils
    installed_init = upstream.FlashMLASparseImpl.__init__
    assert installed_init is module.init_sparse_mla
    assert installed_init.__vllm_sail_patch__[INIT_TARGET] is fp8_prefill.init
    assert upstream.use_fp8_mixed_batch is module.use_fp8_mixed_batch
    installed = upstream.FlashMLASparseImpl._bf16_flash_mla_kernel
    assert installed is module._bf16_flash_mla_kernel
    installed_separate = (
        upstream.FlashMLASparseImpl._forward_fp8_kv_separate_prefill_decode
    )
    assert installed_separate is module._forward_fp8_kv_separate_prefill_decode
    assert module._upstream_use_fp8_mixed_batch is fp8_prefill.use_fp8_mixed_batch
    assert module._upstream_bf16_flash_mla_kernel is fp8_prefill.kernel

    marker = upstream.use_fp8_mixed_batch.__vllm_sail_patch__
    assert marker[MIXED_TARGET] is fp8_prefill.use_fp8_mixed_batch
    marker = installed.__vllm_sail_patch__
    assert marker[KERNEL_TARGET] is fp8_prefill.kernel
    marker = installed_separate.__vllm_sail_patch__
    assert marker[SEPARATE_TARGET] is fp8_prefill.separate

    records = {r.target: r for r in utils.PATCH_REGISTRY}
    assert records[INIT_TARGET].kind == "class"
    assert records[MIXED_TARGET].kind == "module"
    assert records[KERNEL_TARGET].kind == "class"
    assert records[SEPARATE_TARGET].kind == "class"
    assert not records[MIXED_TARGET].was_missing
    assert not records[KERNEL_TARGET].was_missing
    assert not records[SEPARATE_TARGET].was_missing
    assert "separate prefill/decode path" in records[MIXED_TARGET].reason
    assert "quantized" in records[KERNEL_TARGET].reason
    assert "prefill_padding" in records[SEPARATE_TARGET].reason


@pytest.mark.parametrize(
    "target", [INIT_METHOD, "use_fp8_mixed_batch", KERNEL_METHOD, SEPARATE_METHOD]
)
def test_reapplication_is_rejected(fp8_prefill, target):
    with pytest.raises(RuntimeError, match="already patched"):
        fp8_prefill.utils.patch(
            UPSTREAM_MODULE, target, reason="test", remove_when="test"
        )(lambda *args, **kwargs: None)


def test_mixed_batch_route_is_forced_off_when_enabled(fp8_prefill):
    impl = fp8_prefill.upstream.FlashMLASparseImpl()
    assert not impl.fp8_use_mixed_batch
    assert fp8_prefill.module._quantized_prefill_in_place(impl)
    assert not fp8_prefill.mixed_calls
    assert any("separate prefill/decode path" in m for m in fp8_prefill.messages)


@pytest.mark.parametrize("disable", UNSUPPORTED)
def test_init_rejects_an_unsupported_deployment(fp8_prefill, disable):
    _break_one_condition(fp8_prefill, disable)
    with pytest.raises(RuntimeError, match=f"{ENV}=0"):
        fp8_prefill.upstream.FlashMLASparseImpl(
            dcp_world_size=2 if disable == "layer_dcp" else 1
        )
    assert not fp8_prefill.kernel_calls


@pytest.mark.parametrize(
    "cache_dtype, gather, reason",
    [
        ("fp8_ds_mla", True, r"PCP\+DCP"),
        ("nvfp4_ds_mla", True, r"PCP\+DCP"),
        ("bfloat16", False, "layer kv cache dtype"),
    ],
)
@pytest.mark.parametrize("enabled", [True, False])
def test_init_when_upstream_skips_mixed_batch(
    fp8_prefill, monkeypatch, cache_dtype, gather, reason, enabled
):
    impl_cls = fp8_prefill.upstream.FlashMLASparseImpl
    monkeypatch.setattr(
        impl_cls,
        "_compute_fp8_mixed_batch",
        lambda self: pytest.fail("upstream should skip the mixed-batch decision"),
    )
    if gather:
        fp8_prefill.config.pcp = fp8_prefill.config.dcp = 2
    fp8_prefill.module.sail_envs = NS(**{ENV: enabled})
    if enabled:
        with pytest.raises(RuntimeError, match=reason):
            impl_cls(cache_dtype, dcp_world_size=fp8_prefill.config.dcp)
    else:
        fp8_prefill.platform.is_ppu = lambda: pytest.fail("probed the platform")
        impl = impl_cls(cache_dtype, dcp_world_size=fp8_prefill.config.dcp)
        assert impl.pcp_dcp_kv_gather is gather
        assert not impl.fp8_use_mixed_batch
        assert not fp8_prefill.module._quantized_prefill_in_place(impl)
    assert not fp8_prefill.kernel_calls


def test_mixed_batch_route_keeps_upstream_when_the_flag_is_off(fp8_prefill):
    """The flag off must not probe the platform or the vLLM config at all."""
    fp8_prefill.module.sail_envs = NS(**{ENV: False})
    fp8_prefill.platform.is_ppu = lambda: pytest.fail("probed the platform")
    fp8_prefill.config.unresolvable = True

    assert fp8_prefill.upstream.use_fp8_mixed_batch(12, False, False) is True
    assert fp8_prefill.mixed_calls == [(12, False, False)]


def test_paged_cache_rows_are_flattened_for_the_quantized_kernel(fp8_prefill):
    torch = fp8_prefill.torch
    q, _, indices, lengths = _inputs(torch)
    kv = torch.randn(3, KV_ROWS // 3, 576).to(torch.bfloat16)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    result, lse = fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        fp8_prefill.upstream.FlashMLASparseImpl(), q, kv, indices, lengths, HEADS, out
    )

    assert not fp8_prefill.upstream_kernel_calls
    (call,) = fp8_prefill.kernel_calls
    # ShardQ's 96 gathered heads go in unpadded (upstream pads them to 128).
    assert call["q"].shape == (TOKENS, HEADS, 576)
    assert call["q"].data_ptr() == q.data_ptr()
    assert call["kv"].shape == (KV_ROWS, 1, 576)
    assert call["indices"].shape == (TOKENS, 1, TOPK)
    assert call["indices"].dtype == torch.int32
    assert call["topk_length"] is lengths
    assert call["sm_scale"] == 0.125
    assert call["quantization"] is None and call["attn_sink"] is None
    assert call["d_v"] == 512 and call["compute_aux"] is False
    # Upstream hands over a head-padded buffer (128), which the kernel contract
    # rejects, so the kernel keeps allocating its own output.
    assert call["out"] is None
    assert result.shape == (TOKENS, HEADS, 512) and lse is None
    assert any("flash_mla_sparse_quantized_fwd" in m for m in fp8_prefill.messages)


def test_quantized_kernel_derives_topk_length_when_upstream_has_none(fp8_prefill):
    torch = fp8_prefill.torch
    q, kv, indices, _ = _inputs(torch)
    fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        fp8_prefill.upstream.FlashMLASparseImpl(), q, kv, indices
    )
    (call,) = fp8_prefill.kernel_calls
    assert call["q"].shape == (TOKENS, HEADS, 576)
    assert call["kv"].shape == (KV_ROWS, 1, 576)
    assert call["topk_length"] is None


def test_kernel_delegates_to_upstream_when_the_route_was_not_switched(
    fp8_prefill, monkeypatch
):
    """Flag on but upstream's route intact: no probe, no quantized call.

    Only an impl this patch switched to the separate path may reach the quantized
    kernel; everything else keeps upstream's.
    """
    torch = fp8_prefill.torch
    impl_cls = fp8_prefill.upstream.FlashMLASparseImpl
    monkeypatch.setattr(impl_cls, "_compute_fp8_mixed_batch", lambda self: True)
    fp8_prefill.platform.is_ppu = lambda: pytest.fail("probed the platform")
    fp8_prefill.config.unresolvable = True
    impl = impl_cls()
    assert impl.fp8_use_mixed_batch
    q, kv, indices, lengths = _inputs(torch)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    result = fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        impl, q, kv, indices, lengths, HEADS, out
    )

    returned, lse = result
    assert returned.data_ptr() == out.data_ptr()
    assert tuple(returned.shape) == (TOKENS, HEADS, 512)
    assert lse is out
    assert not fp8_prefill.kernel_calls


def test_unvalidated_separate_layer_cannot_enter_quantized_kernel(fp8_prefill):
    fp8_prefill.module.sail_envs = NS(**{ENV: False})
    impl = fp8_prefill.upstream.FlashMLASparseImpl(num_heads=64)
    assert not impl.fp8_use_mixed_batch
    fp8_prefill.module.sail_envs = NS(**{ENV: True})
    fp8_prefill.config.unresolvable = True
    q, kv, indices, lengths = _inputs(torch)
    assert impl._bf16_flash_mla_kernel(q, kv, indices, lengths) == ("upstream", None)
    assert not fp8_prefill.kernel_calls


def test_kernel_delegates_to_upstream_when_the_flag_is_off(fp8_prefill):
    """Flag off: no platform probe, no config read, upstream's kernel runs."""
    torch = fp8_prefill.torch
    fp8_prefill.module.sail_envs = NS(**{ENV: False})
    impl = fp8_prefill.upstream.FlashMLASparseImpl(num_heads=64)
    fp8_prefill.platform.is_ppu = lambda: pytest.fail("probed the platform")
    fp8_prefill.config.unresolvable = True
    q, kv, indices, lengths = _inputs(torch)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    result = fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        impl, q, kv, indices, lengths, HEADS, out
    )

    returned, lse = result
    assert returned.data_ptr() == out.data_ptr()
    assert tuple(returned.shape) == (TOKENS, HEADS, 512)
    assert lse is out
    ((seen_impl, seen_q, seen_length, seen_heads, seen_out),) = (
        fp8_prefill.upstream_kernel_calls
    )
    assert (
        seen_impl is impl
        and seen_q is q
        and seen_length is lengths
        and seen_heads == HEADS
        and seen_out is out
    )
    assert not fp8_prefill.kernel_calls


@pytest.mark.parametrize(
    "case",
    [
        "q_dim",
        "q_dtype",
        "kv_dim",
        "kv_dtype",
        "topk_too_large",
        "topk_not_multiple",
    ],
)
def test_quantized_kernel_raises_when_a_call_breaks_the_contract(fp8_prefill, case):
    """A call that breaks the pinned layout is a bug, not a fallback.

    Handing the kernel an input it cannot compute on would turn a broken premise
    into wrong numbers.
    """
    torch = fp8_prefill.torch
    impl = fp8_prefill.upstream.FlashMLASparseImpl()
    q, kv, indices, lengths = _inputs(torch)
    if case == "q_dim":
        q = q[..., :512]
    elif case == "q_dtype":
        q = q.to(torch.float16)
    elif case == "kv_dim":
        kv = kv[..., :512]
    elif case == "kv_dtype":
        kv = kv.to(torch.float16)
    elif case == "topk_too_large":
        indices = torch.full((TOKENS, 2240), 1, dtype=torch.int32)
    else:
        indices = torch.full((TOKENS, 100), 1, dtype=torch.int32)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match=f"{ENV}=0"):
        fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
            impl, q, kv, indices, lengths, HEADS, out
        )

    assert not fp8_prefill.kernel_calls
    assert not fp8_prefill.upstream_kernel_calls


def _run_separate(fp8_prefill, *, shardq: bool, kernel_owns_out: bool = True):
    """Drive the patched separate prefill/decode path with one prefill chunk."""
    torch = fp8_prefill.torch
    fp8_prefill.kernel_owns_out[0] = kernel_owns_out

    q = torch.randn(TOKENS, HEADS, 576).to(torch.bfloat16)
    kv = torch.zeros(2, 4, 656)
    topk_indices = torch.full((TOKENS, TOPK), 1, dtype=torch.int32)

    chunk = NS(
        chunk_tot_seqlen=KV_ROWS,
        tokens_slice=slice(0, TOKENS),
        block_table=[0],
        workspace_starts=[0],
        req_start_idx=0,
    )
    fp8_metadata = fp8_prefill.fp8_metadata_class()
    fp8_metadata.num_decodes = 0
    fp8_metadata.num_decode_tokens = 0
    fp8_metadata.num_prefill_tokens = TOKENS
    fp8_metadata.is_shardq_local = shardq
    fp8_metadata.prefill = NS(chunks=[chunk], request_ids=[0], workspace_starts=[0])
    fp8_metadata.decode = None

    attn_metadata = NS(
        fp8_extra_metadata=fp8_metadata,
        block_size=64,
        req_id_per_token=torch.zeros(TOKENS, dtype=torch.int32),
        block_table=torch.zeros(1, 4, dtype=torch.int32),
    )
    impl = fp8_prefill.upstream.FlashMLASparseImpl(num_heads=64)
    impl.prefill_padding = 64
    impl.kv_lora_rank = 512
    impl.index_group = None
    impl.need_to_return_lse_for_decode = False
    impl.workspace_specs = ("q", "prefill", "x", "padded", "compact")
    fp8_prefill.config.unresolvable = True
    attn_out, lse = impl._forward_fp8_kv_separate_prefill_decode(
        q, kv, topk_indices, attn_metadata
    )
    return NS(impl=impl, attn_out=attn_out, lse=lse, q=q)


def test_shardq_prefill_hands_the_kernel_the_workspace_and_skips_the_copy(
    fp8_prefill,
):
    """The head padding is what stopped the kernel from owning ``out``.

    Unpadded, ``padded_out[chunk.tokens_slice]`` is exactly the contiguous
    ``[s_q, h_q, 512]`` buffer flash_mla wants, so the kernel writes into
    ``attn_out`` and the per-chunk copy is skipped on the shared base pointer.
    """
    run = _run_separate(fp8_prefill, shardq=True)

    (call,) = fp8_prefill.kernel_calls
    assert tuple(call["out"].shape) == (TOKENS, HEADS, 512)
    assert call["out"].is_contiguous()
    assert call["out"].data_ptr() == run.attn_out.data_ptr()
    assert tuple(run.attn_out.shape) == (TOKENS, HEADS, 512)
    assert any(
        "writes straight into the output workspace" in m for m in fp8_prefill.messages
    )


def test_shardq_prefill_still_copies_when_the_kernel_allocates(fp8_prefill):
    """A kernel that ignored ``out`` must not lose its result."""
    run = _run_separate(fp8_prefill, shardq=True, kernel_owns_out=False)

    (call,) = fp8_prefill.kernel_calls
    assert call["out"] is not None
    assert run.attn_out.data_ptr() == fp8_prefill.workspace[-2].data_ptr()
    assert not run.attn_out.eq(3.0).all()


def test_plain_prefill_keeps_the_head_padding_and_the_copy(fp8_prefill):
    """``compact_out`` is a different workspace, so nothing may be handed over."""
    run = _run_separate(fp8_prefill, shardq=False, kernel_owns_out=False)

    (call,) = fp8_prefill.kernel_calls
    # round_up(96, 64) = 128 heads: the padded buffer does not match the
    # kernel's [s_q, h_q, 512] contract, so it keeps allocating.
    assert call["out"] is None
    assert run.attn_out.data_ptr() == fp8_prefill.workspace[-1].data_ptr()
    assert tuple(run.attn_out.shape) == (TOKENS, HEADS, 512)


def test_separate_path_keeps_upstream_shapes_when_the_flag_is_off(fp8_prefill):
    """Flag off: upstream's bf16 kernel pads q, so it keeps the padded ``out``."""
    fp8_prefill.module.sail_envs = NS(**{ENV: False})
    run = _run_separate(fp8_prefill, shardq=True)

    assert not fp8_prefill.kernel_calls
    ((_, _, _, _, seen_out),) = fp8_prefill.upstream_kernel_calls
    assert tuple(seen_out.shape) == (TOKENS, 128, 512)
    assert run.attn_out.data_ptr() == fp8_prefill.workspace[-2].data_ptr()


def test_copy_is_skipped_only_when_the_kernel_owns_the_buffer(fp8_prefill):
    """The skip is a layout comparison behind the flag, not a blanket no-op.

    ``Tensor.copy_`` early-returns only on ``is_same()``, so two views of one
    allocation still launch a kernel; the call site compares the layout instead.
    """
    torch = fp8_prefill.torch
    skip = fp8_prefill.module._skip_prefill_copy
    buffer = torch.zeros(TOKENS, HEADS, 512, dtype=torch.bfloat16)
    dst, src = buffer, buffer[:, :]
    assert dst is not src and dst.data_ptr() == src.data_ptr()

    assert skip(True, dst, src)
    # Flag off: upstream's bf16 kernel writes `out` too, and its self-copy has
    # to keep running so the path stays bit-identical to upstream.
    assert not skip(False, dst, src)
    # A kernel that allocated its own output must still be copied in.
    assert not skip(True, dst, buffer.clone())
    # Same base pointer, different extent: not a no-op.
    assert not skip(True, dst[:, :1], src)


def test_platform_is_only_touched_inside_the_bodies():
    """Patch modules must not resolve the platform at import time."""
    tree = ast.parse(MODULE.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        for call in ast.walk(node):
            if isinstance(call, ast.Attribute) and call.attr == "is_ppu":
                raise AssertionError(
                    f"module-scope platform access at line {call.lineno}"
                )


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "name, replacement",
    [
        ("use_fp8_mixed_batch", "use_fp8_mixed_batch"),
        ("FlashMLASparseImpl._bf16_flash_mla_kernel", "_bf16_flash_mla_kernel"),
        (SEPARATE_METHOD, "_forward_fp8_kv_separate_prefill_decode"),
    ],
)
def test_replacements_accept_every_upstream_argument(
    upstream_source_root, name, replacement
):
    def arguments(node):
        return [a.arg for a in node.args.args + node.args.kwonlyargs]

    def defaults(node):
        # ``definition`` returns an ast node, so the defaults live on ``node.args``
        # and a kw-only slot without one is ``None``.
        return [
            ast.dump(d, include_attributes=False) if d is not None else None
            for d in node.args.defaults + node.args.kw_defaults
        ]

    original = definition(upstream_source_root / UPSTREAM, name)
    patched = definition(MODULE, replacement)
    assert arguments(original) == arguments(patched)
    assert defaults(original) == defaults(patched)
