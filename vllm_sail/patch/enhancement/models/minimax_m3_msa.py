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
    DecodeGraphBuffers,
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


_RUNNER = "vllm.v1.worker.gpu.model_runner"


def _profile_buffers(runner):
    """Mirror the persistent MSA allocations skipped by V2's attention-free profile."""
    config = runner.vllm_config
    if not current_platform.is_ppu() or not is_minimax_m3(config):
        return []
    cache = config.cache_config
    if cache.kv_cache_memory_bytes or cache.enable_extensible_kv_cache:
        return []
    selection = decide_from_config(config)
    if not selection.enable:
        return []

    from vllm.v1.worker.ubatch_utils import get_num_ubatches

    text = config.model_config.hf_text_config
    tp = config.parallel_config.tensor_parallel_size
    buffers = []
    # V2 creates a separate metadata builder per backend and microbatch.
    for _ in range(get_num_ubatches(config.parallel_config)):
        if not envs.VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON:
            buffers.append(DecodeGraphBuffers(
                config, runner.device, max(1, text.index_n_heads // tp), 1, 0,
                selection.score_dtype, selection.indexer_fp8,
            ))
        if not envs.VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON:
            buffers.append(DecodeGraphBuffers(
                config, runner.device, text.num_attention_heads // tp,
                max(1, text.num_key_value_heads // tp), text.index_topk_blocks,
                None, selection.attend_fp8,
            ))
    return buffers


def install_profile_buffers():
    # Wrap the existing DeepGEMM hook so both reservations enter the same peak.
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.profile_run

    @wraps(original)
    def profile_run(self, *args, **kwargs):
        buffers = _profile_buffers(self)
        result = original(self, *args, **kwargs)
        del buffers
        return result

    patch(
        _RUNNER,
        "GPUModelRunner.profile_run",
        allow_wrapping=True,
        reason="Charge persistent SAIL MSA decode buffers to the static KV budget.",
        remove_when="V2 profiles attention metadata builders before sizing the KV cache.",
    )(profile_run)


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
        and decide_from_config(config).enable
    )
    indexer = enabled and not envs.VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON
    attend = enabled and not envs.VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON
    owner._sail_msa_guard_ubatches = (indexer or attend) and config.parallel_config.use_ubatching
    limit = 0
    if indexer and attend and not config.parallel_config.use_ubatching:
        pages = (config.model_config.max_model_len + PAGE_SIZE - 1) // PAGE_SIZE
        limit = (pages + 127) // 128 * 128
    owner._sail_msa_capacity_limit = limit
    return owner._sail_msa_capacity_limit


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
    num_dummy_reqs=None,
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
            skip_attn_for_dummy_run, is_profile, context_len, num_dummy_reqs,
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
    # Adapted from vllm/v1/worker/gpu/dp_utils.py (Apache-2.0).
    # Copyright contributors to the vLLM project.
    # PPU MODIFICATION: begin
    original = getattr(sync_cudagraph_and_dp_padding, PATCH_MARKER)[
        f"{_DP}.sync_cudagraph_and_dp_padding"
    ]
    capacity = GRAPH_CAPACITY.get()
    if capacity is None and not (
        allow_ubatching and getattr(cudagraph_manager, "_sail_msa_guard_ubatches", False)
    ):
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
    from vllm.v1.worker.gpu.dp_utils import (
        DPSyncState,
        check_ubatch_thresholds,
        dist,
        ft_tp_barrier_required,
        get_dp_group,
        get_num_ubatches,
        get_tp_group,
        should_skip_dp_coordination,
    )
    # PPU MODIFICATION: end

    assert dp_size > 1, "DP size must be greater than 1"
    # PPU MODIFICATION: begin
    # DBO uses the original seven rows. Only bucketed runs vote on capacity.
    tensor = torch.zeros(7 if capacity is None else 8, dp_size, dtype=torch.int32, device="cpu")
    if capacity is not None:
        tensor[7][dp_rank] = capacity
    # PPU MODIFICATION: end
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
    tensor[2][dp_rank] = uniform_token_count or 0  # (0 means None)
    tensor[3][dp_rank] = max_query_len or -1  # (-1 means None)
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    tensor[6][dp_rank] = int(allow_skip_drafts)
    if should_skip_dp_coordination():
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        get_dp_group().cpu_all_reduce_(tensor)

    # Full width, dead slots included: returned in DPSyncState, whose
    # consumers index it by original dp_rank.
    num_tokens_across_dp_full = tensor[0]

    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        # Per-step barrier over the TP cpu group: a faulted sibling stops
        # arriving, so survivors fail here on the host instead of leaving
        # an orphaned TP collective running on device.
        if ft_tp_barrier_required(parallel_config):
            dist.barrier(group=get_tp_group().cpu_group)

        if dead_dp_ranks := get_dp_group().dead_dp_ranks:
            # Drop the failed ranks' columns so the min / all(==1) agreements
            # below only see ranks that are still running.
            tensor = tensor[:, [r for r in range(dp_size) if r not in dead_dp_ranks]]

    # With dead DP ranks (FT), the dead ranks' columns were dropped above:
    # dim 1 (per-rank) of these rows covers live ranks only.
    # PPU MODIFICATION: begin
    if capacity is not None:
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

    # If ranks disagree on the uniform token count, or its 0 (means None) set to None
    synced_uniform_token_count: int | None = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    # Varlen decode graphs need the same query-length bound on every rank.
    synced_max_query_len: int | None = None
    if bool(torch.all(max_query_lens_across_dp != -1)):
        synced_max_query_len = int(max_query_lens_across_dp.max())

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    synced_num_reqs = int(num_reqs_across_dp.max())
    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    synced_num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if (
                    ubatch_desc.cg_mode == CUDAGraphMode.NONE
                    or 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens
                ):
                    # If no graph matches or one rank has an empty second
                    # microbatch, run eager with this rank's own requests.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=desired_batch_desc.num_active_loras,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            # PPU MODIFICATION: begin
            # Match create_ubatch_slices, including the request-aligned split
            # for verification. A padding-only slice has max_query_len=0.
            # Fall through together to ordinary dispatch, even for eager DBO.
            width = ubatch_num_tokens // num_ubatches
            query = synced_uniform_token_count or 1
            width = (width // query) * query or width
            if width and (num_ubatches - 1) * width < int(num_tokens_across_dp.min()):
                return ubatch_desc, DPSyncState(
                    num_tokens_across_dp=torch.full_like(
                        num_tokens_across_dp_full, ubatch_num_tokens
                    ),
                    uniform_token_count=synced_uniform_token_count,
                    max_query_len=synced_max_query_len,
                    eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                    num_reqs=synced_num_reqs,
                    skip_drafts=skip_drafts,
                )
            # PPU MODIFICATION: end

    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))
    if synced_cg_mode != CUDAGraphMode.NONE:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where synced_cg_mode must be NONE across all DP ranks"
        )
        # Every rank needs the same token padding for EP.
        # PIECEWISE descriptors still have no request padding.
        # num_active_loras is per-rank and doesn't need cross-rank agreement.
        synced_desc = cudagraph_manager.dispatch(
            synced_num_reqs,
            int(num_tokens_across_dp.max()),
            synced_uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=synced_max_query_len,
        )
        if synced_desc.cg_mode != CUDAGraphMode.NONE:
            num_tokens_across_dp_full[:] = synced_desc.num_tokens
            return synced_desc, DPSyncState(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=False,
                num_reqs=synced_num_reqs,
                skip_drafts=skip_drafts,
            )

    # An eager vote or a missing shared graph leaves each rank's batch unpadded.
    return (
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=desired_batch_desc.num_active_loras,
        ),
        DPSyncState(
            num_tokens_across_dp=num_tokens_across_dp_full,
            uniform_token_count=synced_uniform_token_count,
            max_query_len=synced_max_query_len,
            eager=True,
            num_reqs=synced_num_reqs,
            skip_drafts=skip_drafts,
        ),
    )
