# SPDX-License-Identifier: Apache-2.0
"""SAIL MSA sparse attend (PPU) for MiniMax M3.

``fmha_sail`` consumes the per-token block ids the indexer wrote into the
model-shared ``topk_indices_buffer`` (``[tokens, kv_heads, topk]``, ascending,
``-1`` padded) and attends those pages of the paged K/V cache. One plan covers
both decode and prefill rows: SAIL's sparse plan expands the batch per query
token, so a mixed step needs no decode/prefill split.

BF16 K/V keeps the model-dtype query. FP8 K/V is served by the fp8 sparse
kernel, which takes the E4M3 query the fused norm/RoPE/insert kernel writes --
the same ``use_cutlass_decode`` switch the NVIDIA MSA impl uses to allocate it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseImpl,
    MiniMaxM3SparseMetadata,
    MiniMaxM3SparseMetadataBuilder,
)
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_sail.models.minimax_m3_msa.adapter import require_sail_msa_ops
from vllm_sail.models.minimax_m3_msa.common import (
    PAGE_SIZE,
    DecodeGraphBuffers,
    DecodeGraphState,
    PlanWorkspacePool,
    flat_page_table,
    plan_device,
)
from vllm_sail.models.minimax_m3_msa.gating import (
    SailMSASelection,
    decide_from_config,
    decide_from_current_config,
    sparse_plan_policy,
)

logger = init_logger(__name__)


class MiniMaxM3SparseSailMSABackend(MiniMaxM3SparseBackend):
    """Backend marker selecting the SAIL sparse attend builder + impl."""

    @staticmethod
    def get_name() -> str:
        return "MINIMAX_M3_SPARSE_SAIL_MSA"

    @staticmethod
    def get_impl_cls() -> type[MiniMaxM3SparseSailMSAImpl]:
        return MiniMaxM3SparseSailMSAImpl

    @staticmethod
    def get_builder_cls() -> type[MiniMaxM3SparseSailMSAMetadataBuilder]:
        return MiniMaxM3SparseSailMSAMetadataBuilder


@dataclass
class MiniMaxM3SparseSailMSAMetadata(MiniMaxM3SparseMetadata):
    """SAIL sparse plan for the whole (decode + prefill) batch."""

    sail_plan: tuple | None = None
    # Compacted paged page table ([sum_pages] int32) the plan was built for.
    sail_kv_indices: torch.Tensor | None = None
    sail_graph_state: DecodeGraphState | None = None


class MiniMaxM3SparseSailMSAMetadataBuilder(MiniMaxM3SparseMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update: ClassVar[bool] = False

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.num_q_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = kv_cache_spec.num_kv_heads
        self.topk_blocks = config.index_topk_blocks
        self.selection: SailMSASelection = decide_from_config(vllm_config)
        if not self.selection.enable:
            raise ValueError(
                "MiniMax M3 SAIL MSA attend selected but its policy is off: "
                f"{self.selection.reason}"
            )
        self.use_fp8_kv = self.selection.attend_fp8
        self._ops = require_sail_msa_ops()
        self._plans = PlanWorkspacePool()
        # CSR opts into dynamic shared memory. Older runtimes may only
        # expose the default per-block limit.
        props = torch.cuda.get_device_properties(device)
        self._smem_limit = getattr(
            props, "shared_memory_per_block_optin", 0
        ) or getattr(props, "shared_memory_per_block", 0)
        self._graphs = DecodeGraphBuffers(
            vllm_config,
            device,
            self.num_q_heads,
            self.num_kv_heads,
            self.topk_blocks,
            None,
            self.use_fp8_kv,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        assert common_attn_metadata.max_query_len <= self._graphs.max_query_len
        return self.build(0, common_attn_metadata)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3SparseSailMSAMetadata:
        if common_attn_metadata.max_query_len <= self._graphs.max_query_len:
            state = self._graphs.get(common_attn_metadata)
            return MiniMaxM3SparseSailMSAMetadata(
                seq_lens=common_attn_metadata.seq_lens,
                max_seq_len=common_attn_metadata.max_seq_len,
                slot_mapping=common_attn_metadata.slot_mapping,
                page16_slot_mapping=None,
                num_actual_tokens=state.tokens,
                num_decodes=state.rows,
                num_decode_tokens=state.tokens,
                num_prefills=0,
                num_prefill_tokens=0,
                prefill=None,
                decode=None,
                sail_plan=state.plan,
                sail_kv_indices=state.indices,
                sail_graph_state=state,
            )
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)

        num_reqs = common_attn_metadata.num_reqs
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor

        qsl_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
        qo_lens = (qsl_cpu[1:] - qsl_cpu[:-1]).to(torch.int32)
        kv_lens = seq_lens[:num_reqs].cpu().to(torch.int32)
        max_qo_len = max(int(qo_lens.max()), 1)

        device = plan_device(seq_lens)
        policy = sparse_plan_policy(
            qo_lens, kv_lens, max_qo_len=max_qo_len, smem_limit=self._smem_limit
        )
        # This plan is eager. Graph-safe plans always need preallocated storage.
        workspace = None
        if policy.needs_workspace:
            workspace = self._plans.get(
                num_tokens=int(qo_lens.sum()),
                max_qo_len=max_qo_len,
                num_qo_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                kv_block_num=self.topk_blocks,
                output_maxscore=False,
                use_fp8_kvcache=self.use_fp8_kv,
                device=device,
            )
        plan = self._ops.fmha_sail_plan(
            qo_lens,
            kv_lens,
            self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            page_size=PAGE_SIZE,
            kv_block_num=self.topk_blocks,
            output_maxscore=False,
            causal=True,
            use_fp8_kvcache=self.use_fp8_kv,
            qo_len_uniform_override=policy.qo_len_uniform_override,
            # Sparse rows attend at most topk_blocks pages, so one KV pass per
            # row needs no split; this also keeps the plan workspace minimal.
            num_kv_splits=1,
            device=device,
            given_workspace=workspace,
        )
        _, _, batch_size, _, _ = plan
        if batch_size != num_reqs:
            raise RuntimeError(
                "SAIL sparse attend plan returned an unexpected batch size "
                f"({batch_size}/{num_reqs})"
            )

        kv_indices = flat_page_table(block_table, seq_lens, num_reqs)
        return MiniMaxM3SparseSailMSAMetadata(
            seq_lens=base.seq_lens,
            max_seq_len=base.max_seq_len,
            slot_mapping=base.slot_mapping,
            page16_slot_mapping=base.page16_slot_mapping,
            num_actual_tokens=base.num_actual_tokens,
            num_decodes=base.num_decodes,
            num_decode_tokens=base.num_decode_tokens,
            num_prefills=base.num_prefills,
            num_prefill_tokens=base.num_prefill_tokens,
            prefill=base.prefill,
            decode=base.decode,
            sail_plan=plan,
            sail_kv_indices=kv_indices,
        )


class MiniMaxM3SparseSailMSAImpl(MiniMaxM3SparseImpl):
    """One ``fmha_sail`` call over the indexer-selected pages."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        kv_cache_dtype: str = "auto",
        *,
        topk_blocks: int,
        sparse_block_size: int,
        msa_decode_backend: str = "triton",
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            kv_cache_dtype,
            topk_blocks=topk_blocks,
            sparse_block_size=sparse_block_size,
            msa_decode_backend=msa_decode_backend,
        )
        selection = decide_from_current_config()
        if not selection.enable:
            raise ValueError(
                "MiniMax M3 SAIL MSA attend impl built while the policy is "
                f"off: {selection.reason}"
            )
        # fp8 sparse attend needs the E4M3 query; reuse the switch that makes
        # the layer allocate/emit it (same as the NVIDIA CUTLASS decode path).
        self.use_cutlass_decode = self.use_fp8_kv
        self._ops = require_sail_msa_ops()
        logger.warning_once(
            "MiniMax M3 sparse attention: SAIL sparse fmha "
            "[kv_cache_dtype=%s, topk=%d]",
            kv_cache_dtype,
            self.topk_blocks,
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
        *,
        query_fp8: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        main_md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(main_md, MiniMaxM3SparseSailMSAMetadata)
        assert main_md.sail_kv_indices is not None

        state = main_md.sail_graph_state
        if state is not None and not state.prepared:
            state.prepare()
        plan = main_md.sail_plan if state is None else state.plan
        assert plan is not None
        num_tokens = main_md.num_actual_tokens
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None

        hd = self.head_size
        # The insert kernel emits an E4M3 query when fp8 attend is selected:
        # as ``query`` itself on vLLM main, as ``query_fp8`` on the 0.33
        # release (``query`` is ``None`` there). Either way it is quantised
        # with ``_q_scale_float``.
        src = query if query_fp8 is None else query_fp8
        q = src[:num_tokens].view(-1, self.num_heads, hd)
        q_is_fp8 = q.element_size() == 1
        q_scale = float(getattr(layer, "_q_scale_float", 1.0)) if q_is_fp8 else 1.0
        out = output[:num_tokens].view(-1, self.num_heads, hd)

        kv = kv_cache
        if self.use_fp8_kv:
            # vLLM stores fp8 pages as uint8; K and V share the page's last dim.
            kv = kv.view(self.kv_cache_fp8_dtype)
            if not q_is_fp8:
                # Model-dtype query: K/V are inserted at unit scale, so
                # quantise the query at unit scale too.
                q = q.to(self.kv_cache_fp8_dtype)
        k_cache, v_cache = kv.split(hd, dim=-1)
        # Both CSR prefill and legacy decode accept these strided NHD views.
        # Legacy decode requires NHD to honor the interleaved K/V token stride.
        k_cache = k_cache.permute(0, 2, 1, 3)
        v_cache = v_cache.permute(0, 2, 1, 3)

        # CSR applies only sm_scale. K is inserted at unit scale.
        sm_scale = self.scale * q_scale
        # MSA #21 caches sm_scale with the CSR workspace on its first use.
        # Layers share the workspace but can have different FP8 query scales.
        for subplan in plan[3:]:
            if subplan is not None and (cached := subplan.get("_fwd_plan")) is not None:
                cached.sm_scale = sm_scale

        self._ops.fmha_sail(
            q,
            k_cache,
            v_cache,
            plan,
            kv_indices=main_md.sail_kv_indices,
            kv_block_indexes=topk[:num_tokens],
            out=out,
            sm_scale=sm_scale,
            output_o=True,
            output_maxscore=False,
        )
        return output
