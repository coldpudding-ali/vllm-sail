# SPDX-License-Identifier: Apache-2.0
"""Redirect the upstream MegaMoE experts on PPU."""

from __future__ import annotations

import sys

from vllm_sail.patch.utils import patch

_REASON = "SAIL MegaMoE needs PPU-specific expert kernels and scale layouts."
_REMOVE_WHEN = "vLLM supports selecting an out-of-tree MegaMoE expert backend."
_STEP5_MODULE = "vllm.models.step5.nvidia.mega_moe"
_EXPERT_CONSUMERS = (
    "vllm.models.deepseek_v4.nvidia.model",
    "vllm.models.kimi_k3.nvidia.model",
    "vllm.models.minimax_m3.nvidia.model",
)
_installed = False


def install() -> None:
    """Install the expert redirect once on PPU."""
    global _installed
    from vllm.platforms import current_platform

    if _installed or not current_platform.is_ppu():
        return

    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    original = deep_gemm_mega_moe.DeepGemmMegaMoEExperts
    patch(
        deep_gemm_mega_moe.__name__,
        "DeepGemmMegaMoEExperts",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(PPUDeepGemmMegaMoEExperts)

    # Consumers loaded after the provider is patched import the new symbol.
    for module_name in _EXPERT_CONSUMERS:
        consumer = sys.modules.get(module_name)
        if (
            consumer is not None
            and getattr(consumer, "DeepGemmMegaMoEExperts", None) is original
        ):
            patch(
                module_name,
                "DeepGemmMegaMoEExperts",
                reason=_REASON,
                remove_when=_REMOVE_WHEN,
            )(PPUDeepGemmMegaMoEExperts)
    _install_step5()
    _installed = True


def _install_step5() -> None:
    from copy import copy
    from weakref import ref

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
    from vllm.models.step5.nvidia import mega_moe, model
    from vllm.platforms import current_platform

    from vllm_sail import envs as sail_envs
    from vllm_sail.models.step5.expert_layout import sync_static_metadata
    from vllm_sail.models.step5.mega_moe import (
        PPUStep5BF16MoERunner,
        PPUStep5MegaMoEExperts,
    )

    original_experts = mega_moe.Step5MegaMoEExperts
    original_layer = mega_moe.Step5MegaMoE
    original_moe_init = model.Step5MoE.__init__
    original_load_weights = model.Step5Model.load_weights
    optimize_dispatch = current_platform.is_device_capability(89) and (
        sail_envs.VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP
        or sail_envs.VLLM_SAIL_MEGA_MOE_ULTRA_EP
    )
    metadata = dict(
        reason=(
            "Step5 needs SAIL MegaMoE with static replica validation and a "
            "layer-aware dispatch."
        ),
        remove_when=(
            "Step5 exposes out-of-tree MegaMoE experts with static replica "
            "validation and a layer-aware dispatch."
        ),
    )

    @patch(model.__name__, "Step5MoE.__init__", **metadata)
    def _step5_moe_init(self, vllm_config, prefix=""):
        original_moe_init(self, vllm_config, prefix)
        if sail_envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS:
            sync_static_metadata(self)
        if optimize_dispatch:
            # The opaque dispatch resolves the current layer.
            experts = getattr(self.experts, "routed_experts", None)
            if isinstance(experts, PPUStep5MegaMoEExperts):
                experts._sail_shared_expert = ref(self.share_expert)
                experts._sail_sequence_parallel = self.use_sequence_parallel

    @patch(model.__name__, "Step5Model.load_weights", **metadata)
    def _step5_load_weights(self, weights):
        loaded = original_load_weights(self, weights)
        if sail_envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS:
            from vllm_sail.models.step5.static_experts import (
                Step5StaticReplicaRoutedExperts,
            )

            for module in self.modules():
                if isinstance(module, Step5StaticReplicaRoutedExperts):
                    module.validate_loaded_weights()
        return loaded

    @patch(
        _STEP5_MODULE,
        "Step5MegaMoEExperts",
        reason="Step5 MegaMoE needs SAIL MXFP4/channelwise FP8 expert layouts and kernels on PPU.",
        remove_when=_REMOVE_WHEN,
    )
    def _step5_mega_moe_experts(vllm_config, **kwargs):
        quant = kwargs["quant_config"]
        if isinstance(quant, Mxfp4Config) or getattr(quant, "get_name", lambda: None)() == "compressed-tensors":
            return PPUStep5MegaMoEExperts(vllm_config, **kwargs)
        return original_experts(vllm_config, **kwargs)

    @patch(
        _STEP5_MODULE,
        "Step5MegaMoE",
        reason="Step5 MXFP4 checkpoints may retain BF16 expert layers at the tail.",
        remove_when="Step5 MegaMoE supports excluded BF16 layers in MXFP4 checkpoints.",
    )
    def _step5_mega_moe(*args, **kwargs):
        vllm_config = args[0] if args else kwargs.pop("vllm_config")
        quant = kwargs["quant_config"]
        prefix = kwargs["prefix"]
        ignored = isinstance(quant, Mxfp4Config) and any(
            is_layer_skipped(
                prefix=candidate,
                ignored_layers=quant.ignored_layers or [],
                fused_mapping=quant.packed_modules_mapping,
            )
            for candidate in (prefix, f"{prefix}.routed_experts")
        )
        if getattr(quant, "get_name", lambda: None)() == "compressed-tensors":
            from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
                should_ignore_layer,
            )

            routed_prefix = f"{prefix}.routed_experts"
            gate_up_ignored, down_ignored = (
                any(
                    should_ignore_layer(
                        f"{candidate}.{bank}",
                        ignore=quant.ignore,
                        fused_mapping=quant.packed_modules_mapping,
                    )
                    for candidate in (prefix, routed_prefix)
                )
                for bank in ("w13_weight", "w2_weight")
            )
            if gate_up_ignored != down_ignored:
                raise ValueError(f"Step5 requires both expert banks to match: {prefix}")
            ignored = gate_up_ignored or any(
                should_ignore_layer(
                    candidate,
                    ignore=quant.ignore,
                    fused_mapping=quant.packed_modules_mapping,
                )
                for candidate in (prefix, routed_prefix)
            )
        if not ignored:
            return original_layer(vllm_config, **kwargs)
        # BF16 tail layers from the checkpoint are not requantized, and no
        # extra parameter-name hierarchy is added.
        fallback = copy(vllm_config)
        fallback.kernel_config = copy(vllm_config.kernel_config)
        fallback.kernel_config.moe_backend = "auto"
        del kwargs["activation_clamp"]
        sequence_parallel = kwargs.pop("sequence_parallel", False)
        parallel = vllm_config.parallel_config
        kwargs["is_sequence_parallel"] = (
            sequence_parallel
            and parallel.all2all_backend == "deepep_low_latency"
            and parallel.use_sequence_parallel_moe
        )
        kwargs["quant_config"] = None
        static = sail_envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS != 0
        if static:
            from vllm_sail.models.step5.static_experts import (
                bind_static_router,
                static_bf16_kwargs,
            )

            kwargs.update(static_bf16_kwargs(kwargs))
        with set_current_vllm_config(fallback):
            runner = FusedMoEFactory(
                **kwargs,
                reduce_results=True,
                router_logits_dtype=torch.float32,
                runner_cls=PPUStep5BF16MoERunner,
                runner_args={"sequence_parallel": sequence_parallel},
                skip_padding=False,
            )
        return bind_static_router(runner) if static else runner
