# SPDX-License-Identifier: Apache-2.0
"""Select SAIL MiniMax M3 attention and key V2 FULL graphs by KV capacity."""

from dataclasses import dataclass
from functools import wraps

import torch
from vllm.config import CUDAGraphMode
from vllm.config.attention import AttentionConfig
from vllm.logger import init_logger
from vllm.models.minimax_m3.common import indexer as _indexer_module
from vllm.models.minimax_m3.nvidia import model as _nvidia_model
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)

from vllm_sail import envs
from vllm_sail.models.minimax_m3_msa.attention import (
    MiniMaxM3SparseSailMSABackend,
    MiniMaxM3SparseSailMSAImpl,
)
from vllm_sail.models.minimax_m3_msa.common import (
    GRAPH_CAPACITY,
    PAGE_SIZE,
    graph_capacity,
    select_graph_capacity,
)
from vllm_sail.models.minimax_m3_msa.gating import (
    decide_from_config,
    decide_from_current_config,
    default_indexer_kv_dtype,
    is_minimax_m3,
)
from vllm_sail.models.minimax_m3_msa.indexer import MiniMaxM3IndexerSailMSAImpl
from vllm_sail.patch.utils import PATCH_MARKER, patch

logger = init_logger(__name__)
_original_select_indexer_impl = _indexer_module.select_indexer_impl_cls
_original_select_main_backend_and_impl = _nvidia_model.select_main_backend_and_impl_cls
_original_resolve_indexer_kv_dtype = AttentionConfig.resolve_indexer_kv_dtype


def _select_sail_indexer(indexer_kv_dtype: str, fallback: str) -> bool:
    if not current_platform.is_ppu() or envs.VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON:
        return False
    selection = decide_from_current_config(indexer_kv_dtype=indexer_kv_dtype)
    if not selection.enable:
        logger.info_once(
            "MiniMax M3 indexer: SAIL MSA declined (%s); using the %s.",
            selection.reason,
            fallback,
        )
        return False
    logger.info_once(
        "MiniMax M3 indexer: selected SAIL MSA [indexer_kv_dtype=%s, score_dtype=%s]",
        indexer_kv_dtype,
        selection.score_dtype,
    )
    return True


def _select_sail_attend(topk_blocks: int, kv_cache_dtype: str, fallback: str) -> bool:
    if not current_platform.is_ppu() or envs.VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON:
        return False
    selection = decide_from_current_config()
    if not selection.enable:
        logger.info_once(
            "MiniMax M3 sparse attention: SAIL MSA declined (%s); using the %s.",
            selection.reason,
            fallback,
        )
        return False
    logger.info_once(
        "MiniMax M3 sparse attention: selected SAIL MSA "
        "[topk_blocks=%d, kv_cache_dtype=%s, attend=%s]",
        topk_blocks,
        kv_cache_dtype,
        "fp8" if selection.attend_fp8 else "bf16",
    )
    return True


@patch(
    "vllm.models.minimax_m3.common.indexer",
    "select_indexer_impl_cls",
    reason=(
        "MiniMax M3 indexer scoring/top-k is served by the SAIL MSA kernels on "
        "PPU, whose dtype defaults differ from the NVIDIA/ROCm selectors."
    ),
    remove_when="vLLM MiniMax M3 backend selection exposes a per-platform "
    "selector hook for PPU.",
)
def select_indexer_impl_cls(
    *, topk_blocks: int, indexer_kv_dtype="bf16", use_flashinfer_msa=False
):
    if _select_sail_indexer(indexer_kv_dtype, "upstream indexer selector"):
        return MiniMaxM3IndexerSailMSAImpl
    return _original_select_indexer_impl(
        topk_blocks=topk_blocks,
        indexer_kv_dtype=indexer_kv_dtype,
        use_flashinfer_msa=use_flashinfer_msa,
    )


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "select_main_backend_and_impl_cls",
    reason=(
        "MiniMax M3 block-sparse attention is served by the SAIL fmha_sail "
        "kernels on PPU instead of the Triton sparse attend."
    ),
    remove_when="vLLM MiniMax M3 backend selection exposes a per-platform "
    "selector hook for PPU.",
)
def select_main_backend_and_impl_cls(
    *,
    topk_blocks: int,
    kv_cache_dtype: str,
    num_kv_heads: int,
    emits_sparse_block_table: bool = False,
    use_flashinfer_msa: bool = False,
):
    if _select_sail_attend(topk_blocks, kv_cache_dtype, "upstream selector"):
        return MiniMaxM3SparseSailMSABackend, MiniMaxM3SparseSailMSAImpl
    return _original_select_main_backend_and_impl(
        topk_blocks=topk_blocks,
        kv_cache_dtype=kv_cache_dtype,
        num_kv_heads=num_kv_heads,
        emits_sparse_block_table=emits_sparse_block_table,
        use_flashinfer_msa=use_flashinfer_msa,
    )


@patch(
    "vllm.config.attention",
    "AttentionConfig.resolve_indexer_kv_dtype",
    reason=(
        "On 890P a MiniMax M3 fp8 KV cache should carry an fp8 index cache by "
        "default so the indexer runs its fp8 score path; other models and "
        "other PPUs keep the caller's default."
    ),
    remove_when="vLLM lets a platform default the indexer cache dtype.",
)
def resolve_indexer_kv_dtype(self, default):
    if self.indexer_kv_dtype != "auto":
        return self.indexer_kv_dtype
    platform_default = default_indexer_kv_dtype(default)
    if platform_default is None:
        return default
    return platform_default


@dataclass(frozen=True)
class MSABatchExecutionDescriptor(BatchExecutionDescriptor):
    msa_k_tiles: int = 0


def _with_capacity(desc, tiles):
    return MSABatchExecutionDescriptor(
        cg_mode=desc.cg_mode,
        num_tokens=desc.num_tokens,
        num_reqs=desc.num_reqs,
        uniform_token_count=desc.uniform_token_count,
        max_query_len=desc.max_query_len,
        num_active_loras=desc.num_active_loras,
        num_ubatches=desc.num_ubatches,
        msa_k_tiles=tiles,
    )


def _capacity_limit(owner):
    manager = getattr(owner, "cudagraph_manager", None)
    if manager is not None:
        return manager._sail_msa_capacity_limit
    cached = getattr(owner, "_sail_msa_capacity_limit", None)
    if cached is not None:
        return cached
    config = owner.vllm_config
    enabled = (
        current_platform.is_ppu()
        and is_minimax_m3(config)
        and not envs.VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON
        and not envs.VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON
        and not config.parallel_config.use_ubatching
        and decide_from_config(config).enable
    )
    limit = 0
    if enabled:
        pages = (config.model_config.max_model_len + PAGE_SIZE - 1) // PAGE_SIZE
        limit = (pages + 127) // 128 * 128
    owner._sail_msa_capacity_limit = limit
    return owner._sail_msa_capacity_limit


_RUNNER = "vllm.v1.worker.gpu.model_runner"
_DP = "vllm.v1.worker.gpu.dp_utils"
_GRAPH = "vllm.v1.worker.gpu.cudagraph_utils"
_CAPACITY_REMOVE_WHEN = "vLLM graph capture and replay expose attention context-capacity keys."


@patch(
    _GRAPH,
    "ModelCudaGraphManager.__init__",
    reason="Capture the target FULL decode graphs for both SAIL MSA page bounds.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def model_graph_init(self, *args, **kwargs):
    original = getattr(model_graph_init, PATCH_MARKER)[
        f"{_GRAPH}.ModelCudaGraphManager.__init__"
    ]
    original(self, *args, **kwargs)
    limit = _capacity_limit(self)
    descs = self._capture_descs.get(CUDAGraphMode.FULL)
    if not limit or not descs:
        return
    capacities = (limit, 128) if limit > 128 else (limit,)
    self._capture_descs[CUDAGraphMode.FULL] = [
        _with_capacity(desc, tiles) for desc in descs for tiles in capacities
    ]
    logger.info("SAIL MSA V2 FULL graph capacities: %s", capacities)


@patch(
    _GRAPH,
    "CudaGraphManager.capture",
    allow_wrapping=True,
    reason="Build the SAIL planner and score view with the page bound of this capture.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
@wraps(CudaGraphManager.capture)
def capture_graphs(self, create_forward_fn, *args, **kwargs):
    original = getattr(capture_graphs, PATCH_MARKER)[
        f"{_GRAPH}.CudaGraphManager.capture"
    ]
    if not getattr(self, "_sail_msa_capacity_limit", 0):
        return original(self, create_forward_fn, *args, **kwargs)

    def create_with_capacity(desc):
        tiles = getattr(desc, "msa_k_tiles", None)
        with graph_capacity(tiles):
            forward = create_forward_fn(desc)

        def run(mode):
            with graph_capacity(tiles):
                return forward(mode)

        if tiles:
            logger.info_once("SAIL MSA FULL capture key: %s", desc)
        return run

    return original(self, create_with_capacity, *args, **kwargs)


@patch(
    _GRAPH,
    "CudaGraphManager.dispatch",
    reason="Dispatch to the FULL graph captured for the agreed SAIL MSA page bound.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def dispatch_graph(self, *args, **kwargs):
    original = getattr(dispatch_graph, PATCH_MARKER)[
        f"{_GRAPH}.CudaGraphManager.dispatch"
    ]
    desc = original(self, *args, **kwargs)
    limit = getattr(self, "_sail_msa_capacity_limit", 0)
    if not limit or desc.cg_mode != CUDAGraphMode.FULL:
        return desc
    key = _with_capacity(desc, GRAPH_CAPACITY.get() or limit)
    assert key in self.graphs, f"Missing MSA capacity graph: {key}"
    return key


@patch(
    _GRAPH,
    "CudaGraphManager.run_fullgraph",
    reason="Report the SAIL MSA page bound used by a successful FULL graph replay.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def replay_graph(self, desc):
    original = getattr(replay_graph, PATCH_MARKER)[
        f"{_GRAPH}.CudaGraphManager.run_fullgraph"
    ]
    result = original(self, desc)
    if getattr(desc, "msa_k_tiles", None):
        logger.info_once("SAIL MSA FULL replay key: %s", desc)
    return result


@patch(
    _RUNNER,
    "GPUModelRunner.execute_model",
    reason="Scope the SAIL MSA graph capacity to the current target execution.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def execute_model(
    self,
    scheduler_output,
    intermediate_tensors=None,
    dummy_run=False,
    skip_attn_for_dummy_run=False,
    is_profile=False,
    context_len=0,
    valid_dummy_state_slots=False,
    randomize_inputs=False,
):
    original = getattr(execute_model, PATCH_MARKER)[
        f"{_RUNNER}.GPUModelRunner.execute_model"
    ]
    limit = _capacity_limit(self)
    # An idle DP rank can vote short. With a synthetic prefix, the runner
    # adds the query length *after* DP padding, so the prefix alone is not
    # an upper bound. Use the full bucket for these profiling/warmup runs.
    if limit and dummy_run and not context_len:
        limit = select_graph_capacity(0, limit)
    with graph_capacity(limit or None):
        return original(
            self, scheduler_output, intermediate_tensors, dummy_run,
            skip_attn_for_dummy_run, is_profile, context_len,
            valid_dummy_state_slots, randomize_inputs,
        )


@patch(
    _RUNNER,
    "GPUModelRunner.gather_batch_req_state",
    reason="Include scheduled verification tokens in the CPU bound for SAIL MSA pages.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def gather_batch_req_state(self, scheduler_output, dummy_run):
    original = getattr(gather_batch_req_state, PATCH_MARKER)[
        f"{_RUNNER}.GPUModelRunner.gather_batch_req_state"
    ]
    state, uniform = original(self, scheduler_output, dummy_run)
    limit = _capacity_limit(self)
    if limit and not dummy_run and state is not None:
        # This is the same conservative CPU bound used by prepare_inputs;
        # it includes the scheduled verification drafts, without a device read.
        lengths = (
            self.req_states.num_computed_tokens_np[state.idx_mapping_np]
            + state.num_scheduled_tokens
        )
        bound = int(lengths.max()) if len(lengths) else 0
        GRAPH_CAPACITY.set(select_graph_capacity(bound, limit))
    return state, uniform


@patch(
    _DP,
    "sync_cudagraph_and_dp_padding",
    reason="Agree on the SAIL MSA page bound in the existing DP padding collective.",
    remove_when=_CAPACITY_REMOVE_WHEN,
)
def sync_cudagraph_and_dp_padding(
    cudagraph_manager,
    desired_batch_desc,
    num_tokens,
    num_reqs,
    uniform_token_count,
    dp_size,
    dp_rank,
    max_query_len=None,
    num_active_loras=0,
    parallel_config=None,
    allow_ubatching=False,
    uniform_decode=False,
    allow_skip_drafts=False,
):
    original = getattr(sync_cudagraph_and_dp_padding, PATCH_MARKER)[
        f"{_DP}.sync_cudagraph_and_dp_padding"
    ]
    if GRAPH_CAPACITY.get() is None:
        return original(
            cudagraph_manager,
            desired_batch_desc,
            num_tokens,
            num_reqs,
            uniform_token_count,
            dp_size,
            dp_rank,
            max_query_len,
            num_active_loras,
            parallel_config,
            allow_ubatching,
            uniform_decode,
            allow_skip_drafts,
        )
    from vllm.v1.worker.gpu import dp_utils

    assert dp_size > 1, "DP size must be greater than 1"
    # PPU MODIFICATION: begin
    tensor = torch.zeros(8, dp_size, dtype=torch.int32, device="cpu")
    tensor[7][dp_rank] = GRAPH_CAPACITY.get()
    # PPU MODIFICATION: end
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
    tensor[2][dp_rank] = uniform_token_count or 0
    tensor[3][dp_rank] = max_query_len or -1
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    tensor[6][dp_rank] = int(allow_skip_drafts)
    if dp_utils.should_skip_dp_coordination():
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        dp_utils.get_dp_group().cpu_all_reduce_(tensor)

    num_tokens_across_dp_full = tensor[0]
    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        if dp_utils.ft_tp_barrier_required(parallel_config):
            dp_utils.dist.barrier(group=dp_utils.get_tp_group().cpu_group)
        if dead_dp_ranks := dp_utils.get_dp_group().dead_dp_ranks:
            tensor = tensor[:, [r for r in range(dp_size) if r not in dead_dp_ranks]]

    # PPU MODIFICATION: begin
    GRAPH_CAPACITY.set(int(tensor[7].max()))
    # PPU MODIFICATION: end
    num_tokens_across_dp = tensor[0]
    cg_mode_across_dp = tensor[1]
    uniform_token_counts_across_dp = tensor[2]
    max_query_lens_across_dp = tensor[3]
    allow_ubatching_across_dp = tensor[4]
    num_reqs_across_dp = tensor[5]
    allow_skip_drafts_across_dp = tensor[6]
    skip_drafts = bool(torch.all(allow_skip_drafts_across_dp == 1))
    synced_uniform_token_count = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None
    synced_max_query_len = None
    if bool(torch.all(max_query_lens_across_dp != -1)):
        synced_max_query_len = int(max_query_lens_across_dp.max())
    if torch.all(num_tokens_across_dp == 0).item():
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        ), None
    if torch.all(allow_ubatching_across_dp == 1):
        assert parallel_config is not None
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if dp_utils.check_ubatch_thresholds(
            parallel_config,
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = dp_utils.get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                ubatch_desc = cudagraph_manager.dispatch(
                    num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens:
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_ubatches=num_ubatches,
                )
            ubatch_num_tokens = ubatch_desc.num_tokens
            return ubatch_desc, dp_utils.DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp_full, ubatch_num_tokens
                ),
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
            )
    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))
    if synced_cg_mode == CUDAGraphMode.NONE:
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            ),
            dp_utils.DPSyncState(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=True,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
            ),
        )
    assert cudagraph_manager is not None, (
        "cudagraph_manager should only be None during profile run, "
        "where synced_cg_mode must be NONE across all DP ranks"
    )
    synced_num_tokens = int(num_tokens_across_dp.max())
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
    )
    num_tokens_across_dp_full[:] = synced_desc.num_tokens
    return synced_desc, dp_utils.DPSyncState(
        num_tokens_across_dp=num_tokens_across_dp_full,
        uniform_token_count=synced_uniform_token_count,
        max_query_len=synced_max_query_len,
        eager=False,
        num_reqs=int(num_reqs_across_dp.max()),
        skip_drafts=skip_drafts,
    )
