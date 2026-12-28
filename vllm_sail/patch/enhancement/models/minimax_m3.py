# SPDX-License-Identifier: Apache-2.0
"""Adapt MiniMax M3 initialization, norm and router selection for PPU."""

from vllm.models.minimax_m3.nvidia import model as _model
from vllm.models.minimax_m3.nvidia.model import MiniMaxM3Model
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.models.minimax_m3_mlp import init_mlp as _mlp_body
from vllm_sail.patch._upstream.minimax_m3_sp import MiniMaxM3DecoderLayer as _SPDecoder
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_original_init = MiniMaxM3Model._init_fused_moe_finalize
_original_gate_linear = _model.GateLinear
_original_mlp_init = _model.MiniMaxM3MLP.__init__
_original_supports_qkv_fused_epilogue = _model._supports_qkv_fused_epilogue
_original_maybe_init_gemm_rs = _model._maybe_init_gemm_rs
_original_bind_gemm_rs = _model._bind_gemm_rs
_original_norm_forward = _model.MiniMAXGemmaRMSNorm.forward
_ppu_mlp_init = bind_body(_mlp_body, _model)
_original_after_norm = _model.MiniMaxM3DecoderLayer.forward_after_input_norm
_ppu_after_norm = bind_body(_SPDecoder.forward_after_input_norm, _model)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "MiniMaxM3DecoderLayer.forward_after_input_norm",
    reason="Gather locally quantized FP8 rows and scales before sequence-parallel QKV on PPU.",
    remove_when="MiniMax supports per-token FP8 sequence-parallel AllGather through a projection hook.",
)
def forward_after_input_norm(self, positions, hidden_states, residual):
    if (
        current_platform.is_ppu()
        and self.use_sequence_parallel
        and sail_envs.VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS
    ):
        return _ppu_after_norm(self, positions, hidden_states, residual)
    return _original_after_norm(self, positions, hidden_states, residual)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "GateLinear",
    reason="MiniMax fixes the gate weight to FP32. BF16 weights let the upstream unquantized router GEMM consume BF16 activations and return FP32 logits on PPU.",
    remove_when="MiniMax exposes a router weight dtype choice independently of the FP32 logits dtype.",
)
def make_gate_linear(*args, **kwargs):
    if (
        current_platform.is_ppu()
        and not _model.envs.VLLM_BATCH_INVARIANT
        and _model.torch.get_default_dtype() == _model.torch.bfloat16
        and len(args) <= 2
        and not kwargs.get("bias", False)
        and kwargs.get("quant_config") is None
        and not kwargs.get("force_fp32_compute", False)
        and kwargs.get("params_dtype") == _model.torch.float32
        and kwargs.get("out_dtype") == _model.torch.float32
    ):
        kwargs["params_dtype"] = _model.torch.bfloat16
    return _original_gate_linear(*args, **kwargs)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "_supports_qkv_fused_epilogue",
    reason="MiniMax imports NVIDIA MXFP8 kernel providers before checking the device. PPU channelwise FP8/INT8 projections use the ordinary GEMM and SAIL attention path.",
    remove_when="MiniMax checks platform capability before importing the NVIDIA-only QKV fused-epilogue providers.",
)
def supports_qkv_fused_epilogue(attn):
    if current_platform.is_ppu():
        return False
    return _original_supports_qkv_fused_epilogue(attn)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "MiniMaxM3MLP.__init__",
    reason="The dense MLP eagerly imports an SM100-only MXFP8 optimization before checking its capability. PPU keeps the original linear and activation path without importing NVIDIA kernels.",
    remove_when="MiniMax dense MLP gates the NVIDIA-only optimization import through a platform capability, or PPU implements that optimization.",
)
def init_mlp(
    self,
    config,
    intermediate_size,
    quant_config=None,
    reduce_results=True,
    disable_tp=False,
    use_sequence_parallel=False,
    run_gemm_rs=False,
    prefix="",
):
    function = _ppu_mlp_init if current_platform.is_ppu() else _original_mlp_init
    return function(
        self,
        config,
        intermediate_size,
        quant_config=quant_config,
        reduce_results=reduce_results,
        disable_tp=disable_tp,
        use_sequence_parallel=use_sequence_parallel,
        run_gemm_rs=run_gemm_rs,
        prefix=prefix,
    )


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "_maybe_init_gemm_rs",
    reason="MiniMax GEMM-RS imports SM100 CuTeDSL before its capability check. PPU retains sequence parallel with ordinary GEMM and reduce-scatter.",
    remove_when="MiniMax resolves GEMM-RS through a platform capability before importing CuTeDSL.",
)
def maybe_init_gemm_rs(vllm_config, use_sequence_parallel):
    if current_platform.is_ppu():
        return False
    return _original_maybe_init_gemm_rs(vllm_config, use_sequence_parallel)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "_bind_gemm_rs",
    reason="Explicit GEMM-RS constructor flags must not import NVIDIA CuTeDSL on PPU; a None binding preserves the real reduce-scatter fallback.",
    remove_when="The GEMM-RS binding is platform-aware before importing NVIDIA dependencies.",
)
def bind_gemm_rs(linear):
    if current_platform.is_ppu():
        return None
    return _original_bind_gemm_rs(linear)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "MiniMAXGemmaRMSNorm.forward",
    reason="The new 2-D norm imports the NVIDIA ops package, whose initializer eagerly imports CuTeDSL. PPU retains the existing unquantized Gemma norm contract.",
    remove_when="The Triton norm can be imported without NVIDIA-only package initialization and is verified on PPU.",
)
def norm_forward(self, x, residual=None, mxfp8=False):
    if not current_platform.is_ppu():
        return _original_norm_forward(self, x, residual=residual, mxfp8=mxfp8)
    if mxfp8:
        raise ValueError("PPU Gemma norm does not emit FlashInfer 128x4 MXFP8 scales")
    from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

    if residual is None:
        return gemma_rmsnorm(x, self.weight, self.variance_epsilon)
    gemma_fused_add_rmsnorm(x, residual, self.weight, self.variance_epsilon)
    return x, residual


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "MiniMaxM3Model._init_fused_moe_finalize",
    reason="PPU inherits CUDA identity but does not implement NVIDIA's collective MoE finalize kernel or its dependencies.",
    remove_when="MiniMax gates fused finalize through a platform implementation capability or PPU implements and verifies that collective kernel.",
)
def init_fused_moe_finalize(self, vllm_config):
    if current_platform.is_ppu():
        return None
    return _original_init(self, vllm_config)


_upstream_use_mega = _model._use_mega_moe
_upstream_init_mega = _model.MiniMaxM3MoE._init_mega_moe_experts


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "_use_mega_moe",
    reason="SAIL also supports compressed-tensors channelwise FP8 MiniMax experts.",
    remove_when="Upstream dispatches PPU FP8 experts.",
)
def use_mega_moe(vllm_config):
    quant_config = vllm_config.quant_config

    if (
        current_platform.is_ppu()
        and vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and quant_config is not None
        and getattr(quant_config, "moe_quant_algo", None) != "NVFP4"
        and quant_config.get_name() == "compressed-tensors"
    ):
        parallel = vllm_config.parallel_config
        if (
            not parallel.enable_expert_parallel
            or parallel.enable_eplb
            or parallel.data_parallel_size != 1
        ):
            raise ValueError(
                "MiniMax channelwise FP8 MegaMoE requires TP+EP without EPLB or DP"
            )
        return True
    return _upstream_use_mega(vllm_config)


@patch(
    "vllm.models.minimax_m3.nvidia.model",
    "MiniMaxM3MoE._init_mega_moe_experts",
    reason="Construct channelwise FP8 banks and keep the shared MLP outside MegaMoE.",
    remove_when="Upstream supports channelwise FP8 MiniMax MegaMoE.",
)
def init_mega_moe_experts(self, config, quant_config, prefix):
    from vllm_sail.utils.deep_gemm_mega import (
        MEGA_MOE_FP8_CHANNELWISE,
        check_channelwise_expert_projections,
    )

    if (
        not current_platform.is_ppu()
        or getattr(quant_config, "moe_quant_algo", None) == "NVFP4"
        or quant_config is None
        or quant_config.get_name() != "compressed-tensors"
    ):
        return _upstream_init_mega(self, config, quant_config, prefix)
    total = config.num_local_experts
    check_channelwise_expert_projections(
        quant_config, f"{prefix}.experts", total, ("w1", "w2", "w3")
    )
    engine = _model.get_current_vllm_config()
    group = _model.get_ep_group()
    if group.world_size != self.tp_size or total % group.world_size:
        raise ValueError(
            "MiniMax FP8 MegaMoE requires evenly partitioned experts and EP=TP"
        )
    local = total // group.world_size
    self.shard_replicated_input = self.tp_size > 1 and not self.use_sequence_parallel
    budget = max(
        engine.scheduler_config.max_num_batched_tokens,
        engine.compilation_config.max_cudagraph_capture_size or 0,
    )
    self.experts = _model.DeepGemmMegaMoEExperts(
        engine,
        num_experts=total,
        num_local_experts=local,
        experts_start_idx=group.rank_in_group * local,
        top_k=self.top_k,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        activation=_model.MegaMoEActivation(
            "swiglu", clamp=config.swiglu_limit, alpha=config.swiglu_alpha, beta=1.0
        ),
        weight_format=MEGA_MOE_FP8_CHANNELWISE,
        max_num_tokens=(budget + self.tp_size - 1) // self.tp_size,
        prefix=f"{prefix}.experts",
    )
    self.shared_experts = _model.MiniMaxM3MLP(
        config=config,
        intermediate_size=config.shared_intermediate_size,
        quant_config=quant_config,
        reduce_results=False,
        disable_tp=True,
        prefix=f"{prefix}.shared_experts",
    )
