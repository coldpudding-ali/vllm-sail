# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp MegaMoE on PPU through the native block added in vLLM #64315.

The upstream decoder layer constructs ``Qwen4ExpMegaMoeBlock`` from
``vllm/models/qwen4_exp/nvidia/mega_moe.py`` when ``kernel_config.moe_backend`` is in
``NATIVE_MEGA_MOE_BACKENDS``. On CUDA that block is fine; on PPU it is not
usable as-is:

* it hard-rejects TP > 1 (upstream plans ``--data-parallel-size`` scaling
  only), while PPU TP > 1 rides HC sequence parallelism (verified
  DP4xTP2 on HC-SP, 2026-11);
* it has no MoE-SP entry (``use_sequence_parallel = False`` hardcoded);
* its experts (``Qwen4ExpMegaMoEExperts``) negotiate BF16 / block-FP8 /
  MXFP8 / MXFP4 checkpoint formats through ModelOpt/Quark introspection and
  DeepGEMM requantization casts — none of which applies to the qwen4-max m21
  MXFP4 checkpoint (packed uint8 + 1x32 UE8M0, matching the SAIL experts bank
  contract exactly, verified on Zhenwu M890 2026-11-23);
* it routes with the unfused ``fused_topk``; PPU DeepGEMM-for-sail #252
  provides the fused ``bf16_mega_gate`` softmax kernel (2.8x faster than the
  unfused gate GEMM + top-k even at T=1 on M890P).

This patch therefore replaces the upstream block symbol with a PPU subclass
of ``Qwen4ExpSparseMoeBlock``:

* ``__init__`` — builds the (already PPU-redirected)
  ``PPUDeepGemmMegaMoEExperts`` from ``vllm_sail``'s experts bank directly
  (MXFP4 only, without requantization), a ``FusedTopKRouter`` for the
  softmax+renormalize fallback, and the sigmoid-gated shared MLP kept outside
  the megakernel (``disable_tp`` replication under SP). TP > 1 rides HC-SP:
  the block publishes ``experts.moe_config.skip_final_all_reduce=False`` so
  the decoder layer's HC-SP epilogue slices the already-complete EP combine
  output with ``sp_shard``; MoE-SP (non-HC) additionally chunks tokens before
  routing and all-gathers the local-shard outputs after.
* ``forward`` — routes with the fused ``bf16_mega_gate`` softmax kernel when
  PPU DeepGEMM supports it (DeepGEMM-for-sail #252) and the gate weight is
  BF16, else with ``FusedTopKRouter``; then launches the mega experts with
  the shared expert attached (their forward adds it).

Subclassing ``Qwen4ExpSparseMoeBlock`` keeps the decoder layer's
``assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)`` on the HC-SP
epilogue path true, and MTP (``mtp.py`` builds the same decoder layers, so
the draft model sees the patched symbol through ``model.py``'s import)
uses the same block: the MegaMoE kernel treats tokens as opaque rows, so the
verify batch's amplified row count only needs to stay within
``max_num_batched_tokens`` (scheduler-enforced).

Expert checkpoint weights (``mlp.experts.<id>.{gate,up,down}_proj``) reach
the experts module through ``AutoWeightsLoader`` recursion, which delegates
to any submodule with a ``load_weights``; the mega experts only expose the
per-parameter MoE loader, so the block attaches a small ``load_weights``
that maps ``<id>.gate_proj.weight`` onto the ``w13_``/``w2_`` shards —
reinterpreting ``float8_e8m0fnu`` scales as raw exponent bytes and calling
each parameter's loader so vLLM's layerwise loading wrappers still run.

v3 rejections: EPLB (SAIL W4A8 rebalancing changes the kernel's captured
inverse weight scale) and non-linear ``--expert-placement-strategy``.
Speculative decoding is allowed (see MTP note above).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import torch
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.fused_moe import GateLinear, RoutedExperts
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
    kMxfp4Static,
)
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.models.qwen4_exp.common.hyperconnection import (
    is_hc_sequence_parallel_enabled,
)
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch.utils import patch
from vllm_sail.utils.deep_gemm_mega import resolve_expert_dtype

_MEGA_MODULE = "vllm.models.qwen4_exp.nvidia.mega_moe"
_MODEL_MODULE = "vllm.models.qwen4_exp.nvidia.model"

# Checkpoint projection name -> (shard id, parameter stem).
_PROJ_TO_SHARD = {
    "gate_proj": ("w1", "w13"),
    "up_proj": ("w3", "w13"),
    "down_proj": ("w2", "w2"),
}


def _require_mxfp4_experts(vllm_config, prefix: str) -> None:
    """The packed loader cannot convert checkpoint tensors or run BF16 layers."""
    quant = vllm_config.quant_config
    error = f"Qwen4Exp MegaMoE requires MXFP4 storage and execution at {prefix}."
    if resolve_expert_dtype(vllm_config) != "fp4":
        raise NotImplementedError(error)

    if isinstance(quant, Mxfp4Config) and quant.get_name() == "mxfp4":
        # Upstream's checkpoint resolver does not recognize the m21 config.
        # Match the mapped checkpoint and runtime names used by SAIL's MXFP4 patch.
        if quant.ignored_layers and any(
            is_layer_skipped(
                prefix=name,
                ignored_layers=quant.ignored_layers,
                fused_mapping=quant.packed_modules_mapping,
            )
            for name in (prefix, f"{prefix}.routed_experts")
        ):
            raise NotImplementedError(error)
        online = quant.online_quantization_config
        if online is not None:
            target = online.resolve_quant_method_cls(RoutedExperts, prefix)
            if target is not None and target[3].weight != kMxfp4Static:
                raise NotImplementedError(error)
        return

    from vllm.models.qwen4_exp.nvidia.mega_moe import mega_moe_expert_formats

    checkpoint, effective = mega_moe_expert_formats(vllm_config, prefix)
    if checkpoint != "mxfp4" or effective != MEGA_MOE_MXFP4:
        raise NotImplementedError(error)


def _make_expert_load_weights(experts):
    """Map ``<expert_id>.<proj>.<weight|weight_scale>`` onto the mega banks.

    ``AutoWeightsLoader`` recursion reaches the experts module with names
    relative to it (the ``experts.`` prefix already consumed), and delegates
    to this attached ``load_weights`` instead of walking the raw parameters.
    """

    def load_weights(weights):
        for name, loaded_weight in weights:
            parts = name.split(".")
            if len(parts) != 3 or parts[1] not in _PROJ_TO_SHARD:
                raise ValueError(f"Unexpected MXFP4 expert tensor {name!r}")
            expert_id_s, proj, leaf = parts
            if not expert_id_s.isdigit() or leaf not in (
                "weight",
                "weight_scale",
            ):
                raise ValueError(f"Unexpected MXFP4 expert tensor {name!r}")
            expert_id = int(expert_id_s)
            if not experts._map_global_expert_id(expert_id):
                continue
            shard_id, stem = _PROJ_TO_SHARD[proj]
            # E8M0 scales stored as float8_e8m0fnu must be reinterpreted as
            # raw exponent bytes; a numeric copy_ would destroy them.
            if leaf == "weight_scale" and loaded_weight.dtype == torch.float8_e8m0fnu:
                loaded_weight = loaded_weight.view(torch.uint8)
            param_name = f"{stem}_{leaf}"
            param = getattr(experts, param_name)
            param.weight_loader(
                param,
                loaded_weight,
                param_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )
            yield param_name

    return load_weights


class PPUQwen4ExpMegaMoeBlock(Qwen4ExpSparseMoeBlock):
    """Qwen4Exp MoE whose routed experts run as one PPU MegaMoE launch.

    Subclasses the upstream ``Qwen4ExpSparseMoeBlock`` so the HC-SP epilogue's
    isinstance check keeps passing. Skips the parent ``__init__`` entirely:
    the mega path rebuilds only what it consumes.
    """

    def __init__(self, vllm_config, prefix: str = "") -> None:
        if not current_platform.is_ppu():
            # Non-PPU runs keep the upstream block: never constructed here.
            # (The symbol replacement below is PPU-gated at install time,
            # but a direct import on CUDA should still fail loudly.)
            raise RuntimeError(
                "PPUQwen4ExpMegaMoeBlock is the PPU-only replacement for "
                "Qwen4ExpMegaMoeBlock; it must not be constructed on "
                f"{current_platform.device_type}."
            )
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Qwen4Exp MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a "
                "different moe backend."
            )
        if (
            parallel_config.enable_eplb
            or parallel_config.eplb_config.num_redundant_experts
        ):
            raise NotImplementedError(
                "Qwen4Exp MegaMoE does not support EPLB on PPU: SAIL W4A8 "
                "rebalancing can change the inverse weight scale captured "
                "by the kernel."
            )
        placement = getattr(parallel_config, "expert_placement_strategy", "linear")
        if placement != "linear":
            raise NotImplementedError(
                "Qwen4Exp MegaMoE places experts linearly; got "
                f"--expert-placement-strategy {placement}."
            )
        # Speculative decoding is allowed: the MegaMoE kernel treats tokens
        # as opaque rows, so the draft/verify paths work unchanged. The
        # verify batch's amplified row count (batch * (num_spec_tokens + 1))
        # must stay within scheduler max_num_batched_tokens, which the
        # scheduler already enforces before dispatch.

        config = vllm_config.model_config.hf_text_config
        torch.nn.Module.__init__(self)
        self.prefix = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        # HC-SP: the decoder layer feeds this block token-sharded inputs and
        # slices the output with sp_shard (skip_final_all_reduce=False) or
        # hands them in already-sharded via already_sequence_parallel=True.
        # MoE-SP (non-HC) additionally gates the forward with the same flag.
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        # Upstream warmup reads this flag on native MegaMoE blocks.
        self.use_sequence_parallel = self.is_sequence_parallel
        if self.tp_size > 1 and not (
            self.is_sequence_parallel or self.use_hc_sequence_parallel
        ):
            raise NotImplementedError(
                "Qwen4Exp MegaMoE requires sequence parallelism for TP > 1."
            )
        self.ep_group = get_ep_group().device_group
        self.ep_size = self.ep_group.size()
        self.ep_rank = get_ep_group().rank_in_group
        self.n_routed_experts = config.num_experts
        self.is_fused_shared_expert_enabled = False
        # The shared expert is replicated under SP (disable_tp=True), matching
        # upstream's replicate_shared_expert semantics; its output is then
        # complete on every rank so no extra reduce is needed.
        self.replicate_shared_expert = (
            self.is_sequence_parallel or self.use_hc_sequence_parallel
        )
        self.enable_eplb = False

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = 0
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        if self.n_physical_experts % self.ep_size:
            raise NotImplementedError(
                f"n_physical_experts={self.n_physical_experts} must be divisible "
                f"by ep_size={self.ep_size} for Qwen4Exp MegaMoE."
            )
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.experts_start_idx = self.ep_rank * self.n_local_physical_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_physical_experts

        expert_prefix = f"{prefix}.experts"
        _require_mxfp4_experts(vllm_config, expert_prefix)
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            prefix=f"{prefix}.gate",
        )
        self.renormalize = getattr(config, "norm_topk_prob", True)
        self.router = FusedTopKRouter(
            top_k=config.num_experts_per_tok,
            global_num_experts=self.n_routed_experts,
            scoring_func="softmax",
            renormalize=self.renormalize,
        )
        self.top_k = config.num_experts_per_tok

        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        if self.n_shared_experts:
            self.shared_expert_gate = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.shared_expert_gate",
            )
            self.shared_expert = Qwen3MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                is_sequence_parallel=False,
                # Replicated under SP: each rank computes the full shared
                # output for its token shard, so the sum with the routed
                # output stays exact.
                disable_tp=self.replicate_shared_expert,
                prefix=f"{prefix}.shared_expert",
            )
        else:
            self.shared_expert_gate = None
            self.shared_expert = None

        # Deferred import: the PPU redirect (enhancement/mega_moe install)
        # replaces this symbol before any model is built; an eager top-level
        # import would capture the pre-redirect CUDA class.
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            DeepGemmMegaMoEExperts,
        )

        self.experts = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=self.experts_start_idx,
            num_logical_experts=self.n_logical_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("swiglu"),
            weight_format=MEGA_MOE_MXFP4,
            shared_experts=None,
            prefix=expert_prefix,
        )
        # AutoWeightsLoader delegates expert checkpoint tensors here; the
        # mega experts only expose the per-parameter shard-id loader.
        self.experts.load_weights = _make_expert_load_weights(self.experts)
        # The decoder layer's HC-SP path reads this single field to decide
        # how to slice the MoE output. The megakernel's EP combine already
        # returns a complete output per input token on every rank (no TP
        # all-reduce is ever issued by the experts), so the layer must slice
        # rather than sum: skip_final_all_reduce=False routes it to sp_shard.
        self.experts.moe_config = SimpleNamespace(skip_final_all_reduce=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        # PPU MODIFICATION: begin — softmax routing + MegaMoE launch.
        orig_shape = hidden_states.shape
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_dim)

        # MoE-SP entry (non-HC): shard tokens before routing; the kernel's
        # EP combine returns complete outputs for the local shard, which the
        # layer-level all-gather at the end reassembles.
        sp_entry = (
            self.is_sequence_parallel
            and not already_sequence_parallel
            and not self.use_hc_sequence_parallel
        )
        if sp_entry:
            hidden_states = sequence_parallel_chunk(hidden_states)

        topk_weights, topk_ids = _route_mega_gate(self, hidden_states)

        final_hidden_states = self.experts(
            hidden_states,
            topk_weights,
            topk_ids,
            self.shared_expert,
        )

        if sp_entry:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )[:num_tokens]
        return final_hidden_states.view(orig_shape)
        # PPU MODIFICATION: end


# ---------------------------------------------------------------------------
# Fused softmax MegaGate routing (DeepGEMM-for-sail #252), with a
# FusedTopKRouter fallback for builds predating it and non-BF16 weights.
# ---------------------------------------------------------------------------

# bf16_mega_gate (PPU) validates E <= 512; larger expert counts keep the
# FusedTopKRouter path. No small-batch threshold: PPU GateLinear has no
# specialized small-M tier (it is a plain ReplicatedLinear fallback), and
# DeepGEMM-for-sail #252 measured the fused softmax gate 2.8x faster than
# the unfused GEMM + top-k even at T=1 on M890P.
_MEGA_GATE_MAX_EXPERTS = 512


def _probe_softmax_mega_gate(self) -> dict | None:
    """Resolve the softmax MegaGate launch config once, or None.

    The probe runs a one-token launch with the real gate weight on the
    first mega forward. A DeepGEMM build predating DeepGEMM-for-sail
    #252 rejects ``scoring_func="softmax"`` in the host wrapper
    (DG_HOST_ASSERT throws before any device work), which keeps the
    FusedTopKRouter fallback on those builds. Non-BF16 router weights
    also fall back: the fused kernel's BF16 GEMM would change router
    logits versus the FP32 reference path.

    ``VLLM_SAIL_DISABLE_MEGA_GATE=1`` forces the FusedTopKRouter fallback
    (parity baseline for verification runs).
    """
    if not self.renormalize or envs.VLLM_SAIL_DISABLE_MEGA_GATE:
        return None

    from vllm.utils import deep_gemm as _dg

    try:
        _dg._lazy_init()
        impl = _dg._bf16_mega_gate_impl
    except Exception:
        return None
    if impl is None or getattr(_dg, "bf16_mega_gate", None) is None:
        return None

    weight = self.gate.weight
    num_experts = self.n_routed_experts
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or num_experts > _MEGA_GATE_MAX_EXPERTS
    ):
        return None

    # One-token launch with the real weight: verifies the softmax
    # contract and pre-compiles the T=1 JIT config in one step.
    try:
        _dg.bf16_mega_gate(
            torch.zeros(1, weight.shape[1], dtype=torch.bfloat16, device=weight.device),
            weight,
            self.experts.top_k,
            scoring_func="softmax",
            routed_scaling_factor=1.0,
            ep_rank=self.ep_rank,
        )
    except Exception:
        return None
    return {
        "num_experts": num_experts,
        "ep_rank": self.ep_rank,
        "top_k": self.experts.top_k,
    }


def _route_mega_gate(self, hidden_states: torch.Tensor):
    """Route tokens: fused bf16_mega_gate softmax or FusedTopKRouter.

    Returns ``(topk_weights fp32, topk_ids int32)`` shaped
    ``[num_tokens, top_k]`` in both cases. The unbiased softmax MegaGate
    contract (top-K on raw logits, then K-way softmax renormalize)
    matches ``FusedTopKRouter(scoring_func="softmax", renormalize=True)``
    exactly, including the all-zero-selection fallback to zero weights.
    """

    # Even idle EP ranks must enter the expert kernel and any SP gather.
    if hidden_states.shape[0] == 0:
        shape = (0, self.top_k)
        return (
            hidden_states.new_empty(shape, dtype=torch.float32),
            hidden_states.new_empty(shape, dtype=torch.int32),
        )

    state = getattr(self, "_softmax_mega_gate", None)
    if state is None:
        state = _probe_softmax_mega_gate(self)
        self._softmax_mega_gate = state if state is not None else False
        if envs.VLLM_SAIL_MEGA_GATE_VERBOSE:
            try:
                from vllm.logger import init_logger

                init_logger(__name__).info(
                    "Qwen4Exp mega gate %s: %s",
                    "fused bf16_mega_gate softmax"
                    if state
                    else "FusedTopKRouter fallback",
                    (
                        f"E={state['num_experts']} topk={state['top_k']} "
                        if state
                        else "(bf16 weight and DeepGEMM >= #252 required)"
                    ),
                )
            except Exception:
                pass

    # Layerwise reload may replace the parameter after the capability probe.
    weight = self.gate.weight
    if (
        state
        and hidden_states.dtype is torch.bfloat16
        and weight is not None
        and weight.dtype is torch.bfloat16
    ):
        from vllm.utils import deep_gemm as _dg

        topk_weights, topk_ids = _dg.bf16_mega_gate(
            hidden_states.contiguous(),
            weight,
            state["top_k"],
            scoring_func="softmax",
            routed_scaling_factor=1.0,
            ep_rank=state["ep_rank"],
        )
        return topk_weights, topk_ids.to(torch.int32)

    router_logits = self.gate(hidden_states)
    if isinstance(router_logits, tuple):
        router_logits = router_logits[0]
    router_logits = router_logits.to(torch.float32)
    topk_weights, topk_ids = self.router.select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        topk_indices_dtype=torch.int32,
    )
    return topk_weights.to(torch.float32), topk_ids


# ---------------------------------------------------------------------------
# Symbol replacement + consumer rebinding.
# ---------------------------------------------------------------------------


def install() -> None:
    """Replace the upstream block symbol with the PPU subclass on PPU.

    Two targets:

    * the defining module ``vllm.models.qwen4_exp.nvidia.mega_moe`` — anyone
      importing the symbol after installation gets the PPU class;
    * the consumer ``vllm.models.qwen4_exp.nvidia.model`` — its top-level
      ``from .mega_moe import Qwen4ExpMegaMoeBlock`` was resolved when
      ``model.py`` was first imported, so the by-value binding must be
      rebound to the PPU class. ``mtp.py`` builds its decoder layers through
      ``model.Qwen4ExpDecoderLayer`` and never imports the block symbol
      itself, so it needs no rebinding.

    The native block and its decoder and MTP call sites were checked at
    v0.35.0, ``974bded893`` and the v0.36.0 branch point (``86057816a9``).
    vLLM 0.34 has no native block. This hook skips a missing provider.
    """
    if not current_platform.is_ppu():
        return

    try:
        mega_module = importlib.import_module(_MEGA_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name == _MEGA_MODULE:
            return
        raise
    if mega_module.Qwen4ExpMegaMoeBlock is PPUQwen4ExpMegaMoeBlock:
        return

    # The base-class import above already loaded this consumer and its alias.
    model_module = importlib.import_module(_MODEL_MODULE)
    rebind_model = model_module.Qwen4ExpMegaMoeBlock is not PPUQwen4ExpMegaMoeBlock

    patch(
        _MEGA_MODULE,
        "Qwen4ExpMegaMoeBlock",
        reason=(
            "The upstream Qwen4ExpMegaMoeBlock (vLLM #64315) rejects "
            "TP>1, has no MoE-SP entry and negotiates CUDA checkpoint "
            "formats; the PPU subclass rides HC-SP, supports MoE-SP, "
            "builds the SAIL PPU experts bank directly (m21 MXFP4 ckpt) "
            "and routes through the fused bf16_mega_gate softmax kernel."
        ),
        remove_when=(
            "vLLM Qwen4ExpMegaMoeBlock supports PPU: TP>1 through HC "
            "sequence parallelism, MoE-SP, the SAIL experts bank contract "
            "and the fused softmax MegaGate."
        ),
    )(PPUQwen4ExpMegaMoeBlock)

    if rebind_model:
        patch(
            _MODEL_MODULE,
            "Qwen4ExpMegaMoeBlock",
            reason=(
                "model.py resolved `from .mega_moe import "
                "Qwen4ExpMegaMoeBlock` before the PPU replacement was "
                "installed; rebind the by-value import so decoder layers "
                "construct the PPU block."
            ),
            remove_when="The mega_moe symbol replacement covers model.py.",
        )(PPUQwen4ExpMegaMoeBlock)


install()
