# SPDX-License-Identifier: Apache-2.0
"""SAIL MegaMoE expert adaptation for Step5."""

from contextlib import nullcontext
from copy import copy
from inspect import signature
from types import SimpleNamespace

import torch
from vllm import envs as vllm_envs
from vllm.config import CUDAGraphMode
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    override_forward_context,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import replace_parameter
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.models.step5.nvidia.mega_moe import _MegaMoEMethod

from vllm_sail import envs
from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
    PPUDeepGemmMegaMoEExperts,
)
from vllm_sail.models.step5.expert_layout import (
    build_ep64_layout,
    build_replica_table,
    remap_topk_ids,
)
from vllm_sail.utils.deep_gemm_mega import (
    MEGA_MOE_INT8_CHANNELWISE,
    is_int8_w8a8_scheme,
    mega_moe_api,
)

_FP8_CHANNELWISE = "fp8_channelwise"
_INT8_CHANNELWISE = MEGA_MOE_INT8_CHANNELWISE
logger = init_logger(__name__)


def _fp8_channelwise_config(quant_config, prefix, experts):
    from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

    scheme = quant_config.get_scheme_dict(experts, layer_name=prefix)
    if scheme is None:
        scheme = quant_config.target_scheme_map.get("RoutedExperts")
    if scheme is None:
        scheme = quant_config.target_scheme_map.get("Linear", {})
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    return (
        weight is not None
        and activation is not None
        and weight.type == activation.type == QuantizationType.FLOAT
        and weight.num_bits == activation.num_bits == 8
        and weight.symmetric
        and activation.symmetric
        and not weight.dynamic
        and activation.dynamic
        and weight.strategy == QuantizationStrategy.CHANNEL
        and activation.strategy == QuantizationStrategy.TOKEN
    )


def _int8_channelwise_config(quant_config, prefix, experts):
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    if quant_config.quant_format != "int-quantized":
        return False
    parent = prefix.removesuffix(".routed_experts")
    candidates = (prefix, parent)
    if any(
        should_ignore_layer(
            name,
            ignore=quant_config.ignore,
            fused_mapping=quant_config.packed_modules_mapping,
        )
        for name in candidates
    ):
        return False
    checkpoint_prefix = parent.removesuffix(".experts")
    inherited = quant_config.get_scheme_dict(experts, layer_name=prefix)
    if inherited is None:
        inherited = quant_config.target_scheme_map.get("RoutedExperts")
    if inherited is None:
        inherited = quant_config.target_scheme_map.get("Linear")

    def supported(scheme):
        return is_int8_w8a8_scheme(scheme) and (
            (scheme.get("format") or quant_config.quant_format) == "int-quantized"
        )

    for bank, projections in (
        ("w13_weight", ("gate", "up")),
        ("w2_weight", ("down",)),
    ):
        names = tuple(f"{name}.{bank}" for name in candidates)
        if any(
            should_ignore_layer(
                name,
                ignore=quant_config.ignore,
                fused_mapping=quant_config.packed_modules_mapping,
            )
            for name in names
        ):
            return False
        resolved = [
            quant_config.get_scheme_dict(experts, layer_name=name) for name in names
        ]
        scheme = next((item for item in resolved if item is not None), inherited)
        if not supported(scheme) or any(
            not supported(item) for item in resolved if item is not None
        ):
            return False
        for projection in projections:
            name = f"{checkpoint_prefix}.{projection}_proj"
            if should_ignore_layer(
                name,
                ignore=quant_config.ignore,
                fused_mapping=quant_config.packed_modules_mapping,
            ):
                return False
            override = quant_config.get_scheme_dict(experts, layer_name=name)
            if not supported(override if override is not None else scheme):
                return False
    return True


class PPUStep5BF16SimulationRouter(RoutingSimulatorRouter):
    def __init__(self, *args, synchronize_tp=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.synchronize_tp = synchronize_tp

    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        weights, ids = super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
        if self.synchronize_tp:
            # Replicated tokens need one Top8 before expert-partition filtering.
            ids = get_tp_group().broadcast(ids, src=0)
        padding = get_moe_padding_mask(weights.shape[0])
        if padding is not None:
            ids.masked_fill_(padding[:, None], -1)
            weights.masked_fill_(padding[:, None], 0)
        return weights, ids


class PPUStep5BF16MoERunner(MoERunner):
    """Tail layers stay BF16 and accept in-stage SP padding."""

    def __init__(self, *, sequence_parallel=False, **kwargs):
        router = kwargs["router"]
        logical_router = getattr(router, "logical_router", router)
        if isinstance(logical_router, RoutingSimulatorRouter) and (
            vllm_envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
            in {"uniform_random", "fused_uniform_random"}
        ):
            masked_router = PPUStep5BF16SimulationRouter(
                logical_router.top_k,
                logical_router.global_num_experts,
                logical_router.kernel_routing_method_type,
                eplb_state=logical_router.eplb_state,
                synchronize_tp=not kwargs["moe_config"].is_sequence_parallel,
            )
            masked_router.set_capture_fn(logical_router.capture_fn)
            if logical_router is router:
                kwargs["router"] = masked_router
            else:
                router.logical_router = masked_router
        super().__init__(**kwargs)
        self.sequence_parallel = sequence_parallel

    def forward(self, hidden_states, router_logits, padding=None):
        context = nullcontext()
        local_sp = self.sequence_parallel and self.moe_config.is_sequence_parallel
        if local_sp:
            if is_forward_context_available():
                local = copy(get_forward_context())
                local.is_padding = padding
                context = override_forward_context(local)
        elif self.sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)
            router_logits = sp_all_gather(router_logits)
            if is_forward_context_available():
                gathered = copy(get_forward_context())
                if gathered.dp_metadata is not None:
                    tp_size = get_tensor_model_parallel_world_size()
                    metadata = copy(gathered.dp_metadata)
                    # TP gather keeps aligned rows; DP dispatch/combine must
                    # use the same sizes.
                    counts = metadata.num_tokens_across_dp_cpu
                    metadata.num_tokens_across_dp_cpu = (
                        (counts + tp_size - 1) // tp_size
                    ) * tp_size
                    gathered.dp_metadata = metadata
                gathered.is_padding = (
                    sp_all_gather(padding[:, None].to(hidden_states.dtype))
                    .flatten()
                    .bool()
                    if padding is not None
                    else None
                )
                context = override_forward_context(gathered)
        with context:
            output = super().forward(hidden_states, router_logits)
        if self.sequence_parallel and not local_sp:
            output = sp_shard(output)
        if padding is not None:
            output = output.masked_fill(padding[: output.shape[0], None], 0)
        return output


class PPUStep5MegaMoEExperts(PPUDeepGemmMegaMoEExperts):
    """Reuse 035 expert layouts with EP workspaces isolated per PP stage."""

    def __init__(
        self,
        vllm_config,
        *,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        quant_config,
        activation,
        activation_clamp,
        prefix,
        max_num_tokens=None,
    ):
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            MEGA_MOE_MXFP4,
        )
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

        parallel = vllm_config.parallel_config
        if not parallel.enable_expert_parallel:
            raise ValueError("SAIL Step5 MegaMoE requires expert parallelism")
        if parallel.enable_eplb or parallel.eplb_config.num_redundant_experts:
            raise ValueError("SAIL Step5 MegaMoE does not support EPLB")
        if parallel.enable_dbo or getattr(parallel, "ubatch_size", 1) > 1:
            raise ValueError("SAIL Step5 MegaMoE requires serial microbatches")
        if isinstance(quant_config, Mxfp4Config):
            weight_format = MEGA_MOE_MXFP4
        elif isinstance(quant_config, CompressedTensorsConfig) and (
            _int8_channelwise_config(quant_config, prefix, self)
        ):
            if not 1 <= top_k <= 16:
                raise ValueError("Step5 INT8 MegaMoE requires top-k in [1, 16]")
            weight_format = _INT8_CHANNELWISE
        elif isinstance(quant_config, CompressedTensorsConfig) and (
            quant_config.quant_format != "int-quantized"
            and _fp8_channelwise_config(quant_config, prefix, self)
        ):
            if not 1 <= top_k <= 16:
                raise ValueError("Step5 FP8 MegaMoE requires top-k in [1, 16]")
            weight_format = _FP8_CHANNELWISE
        else:
            raise ValueError(
                "SAIL Step5 MegaMoE requires MXFP4, channelwise FP8 or INT8 W8A8 weights"
            )
        if activation not in ("silu", "swiglustep"):
            raise ValueError(f"Unsupported Step5 MegaMoE activation: {activation}")
        if activation == "swiglustep" and activation_clamp != 7.0:
            raise ValueError("Step5 swiglustep requires activation_clamp=7.0")
        group = get_ep_group().device_group
        logical_experts = num_experts
        self.static_expert_ids = None
        if envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS:
            if weight_format == _INT8_CHANNELWISE:
                raise ValueError("Step5 INT8 MegaMoE does not support static replicas")
            if group.size() != 64 or num_experts != 352:
                raise ValueError(
                    "Static Step5 experts require EP64 and 352 logical experts"
                )
            self.static_expert_ids = build_ep64_layout()[
                group.rank() * 6 : group.rank() * 6 + 6
            ]
            num_experts = 384
        if num_experts % group.size():
            raise ValueError("MegaMoE experts must divide evenly across EP ranks")
        local_experts = num_experts // group.size()
        super().__init__(
            vllm_config,
            num_experts=num_experts,
            num_logical_experts=logical_experts,
            num_local_experts=local_experts,
            experts_start_idx=group.rank() * local_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=SimpleNamespace(
                name="swiglu", clamp=activation_clamp, alpha=1.0, beta=0.0
            ),
            weight_format=weight_format,
            max_num_tokens=max_num_tokens,
            prefix=prefix,
        )
        if activation == "swiglustep":
            self._kernel_kwargs["activation"] = "swiglu_step"
        self.quant_method = _MegaMoEMethod()
        self.ready = False
        self.pool = None
        self.register_buffer("_padding_id", None, persistent=False)
        self.register_buffer("_padding_weight", None, persistent=False)
        self.replica_pool = None
        self.ultra_ep = None
        transfer = vllm_config.kv_transfer_config
        self.ultra_ep_requested = (
            envs.VLLM_SAIL_MEGA_MOE_ULTRA_EP
            and self.mma_type == "fp4xfp4"
            and parallel.data_parallel_size == 1
            and vllm_config.speculative_config is None
            and (
                transfer is None
                or transfer.kv_connector is None
                or transfer.kv_role == "kv_producer"
            )
        )
        self.ultra_ep_min_tokens = envs.VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS
        if self.ultra_ep_requested:
            self._ultra_ep_compilation = vllm_config.compilation_config
            self._ultra_ep_sp_size = parallel.tensor_parallel_size
        self.register_buffer("static_replica_table", None, persistent=False)
        if self.static_expert_ids is not None:
            self.static_replica_table = torch.tensor(
                build_replica_table(build_ep64_layout()),
                dtype=torch.int64,
                device=self.w13_weight.device,
            )

    def _map_global_expert_id(self, expert_id):
        if self.static_expert_ids is None:
            return super()._map_global_expert_id(expert_id)
        return [
            local
            for local, logical in enumerate(self.static_expert_ids)
            if logical == expert_id
        ]

    def prepare_weights(self):
        if not self.ready:
            self._transform_weights(mega_moe_api(self.mma_type))
            if self.ultra_ep_requested:
                self._prepare_ultra_ep(
                    mega_moe_api(self.mma_type), (self.l1_weights, self.l2_weights)
                )
            self.ready = True

    def _ultra_ep_compilation_rejection(self):
        compilation = self._ultra_ep_compilation
        mode = compilation.cudagraph_mode
        if mode not in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.PIECEWISE,
            CUDAGraphMode.FULL_AND_PIECEWISE,
        ):
            return "prefill requires eager or piecewise CUDA graphs"
        if mode != CUDAGraphMode.NONE:
            capture = max(
                compilation.max_cudagraph_capture_size or 0,
                max(compilation.cudagraph_capture_sizes or [0]),
            )
            local_capture = (
                capture + self._ultra_ep_sp_size - 1
            ) // self._ultra_ep_sp_size
            if local_capture >= self.ultra_ep_min_tokens:
                return "MIN_TOKENS must exceed the largest local CUDA graph capture"
        return None

    def _prepare_ultra_ep(self, api, weights):
        from vllm_sail.models.step5.ultra_ep import (
            PPUMegaMoEUltraEP,
            all_ranks_supported,
            available,
        )

        group = get_ep_group()
        kernel = getattr(api, self.mma_format.kernel)
        supported = False
        if available():
            try:
                supported = {"l1_weights_replicas", "l2_weights_replicas"} <= signature(
                    kernel
                ).parameters.keys()
            except (TypeError, ValueError):
                pass
        if supported:
            reason = self._ultra_ep_compilation_rejection()
            if reason:
                logger.info_once("Step5 UltraEP disabled: %s", reason, scope="process")
                supported = False
        if not all_ranks_supported(group, supported):
            logger.info_once(
                "Step5 UltraEP unavailable; using regular MegaMoE", scope="process"
            )
            return
        redundant = envs.VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS
        if (
            self.ultra_ep_min_tokens <= 0
            or redundant <= 0
            or self.num_local_experts + redundant > 128
            or (self.num_local_experts + redundant) * group.world_size > 2048
        ):
            raise ValueError("Invalid Step5 UltraEP token threshold or replica count")
        self.ultra_ep = PPUMegaMoEUltraEP(
            group.device_group, extract_layer_index(self.prefix), *weights, redundant
        )
        # These banks keep the original logical layout for ordinary MegaMoE.
        # Replace weights after registration to release the original allocation.
        for bank, (weight, scale) in (
            ("w13", self.ultra_ep.l1_weights),
            ("w2", self.ultra_ep.l2_weights),
        ):
            replace_parameter(self, f"{bank}_weight", weight)
            replace_parameter(self, f"{bank}_weight_scale", scale)
        logger.info_once("Step5 UltraEP replica weights enabled", scope="process")

    def _load_weight(self, dst, src, shard_id, is_scale):
        if self._transformed:
            raise RuntimeError("Cannot reload transformed Step5 MegaMoE weights")
        if self.mma_type != "fp8xfp8":
            return super()._load_weight(dst, src, shard_id, is_scale)
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        if shard_id != "w2":
            dst = dst.chunk(2, dim=0)[0 if shard_id == "w1" else 1]
        if is_scale:
            if src.ndim == 1:
                src = src.unsqueeze(-1)
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise ValueError(
                f"Invalid Step5 {self.mma_type} {shard_id} tensor: expected "
                f"{tuple(dst.shape)} {dst.dtype}, got {tuple(src.shape)} {src.dtype}"
            )
        dst.copy_(src)

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name=None,
        shard_id=None,
        expert_id=None,
        return_success=False,
    ):
        if self.ready:
            raise RuntimeError(
                "Reloading transformed Step5 MegaMoE weights is unsupported"
            )
        if expert_id is not None:
            return super().weight_loader(
                param, loaded_weight, weight_name, shard_id, expert_id, return_success
            )
        # Fused checkpoints keep the original gate/up layout.
        weight_name = next(
            name for name, value in self.named_parameters() if value is param
        )
        bank = "w2" if weight_name.startswith("w2_") else "w13"
        count = loaded_weight.shape[0]
        if self.static_expert_ids is not None:
            if count != self.num_logical_experts:
                raise ValueError("Static Step5 bank must contain all logical experts")
            start = 0
        else:
            if count not in (self.num_experts, self.num_local_experts):
                raise ValueError("Invalid fused Step5 MegaMoE expert count")
            start = 0 if count == self.num_experts else self.experts_start_idx
        for index in range(count):
            expert_id = start + index
            value = loaded_weight[index]
            shards = (
                (("w2", value),)
                if bank == "w2"
                else zip(("w1", "w3"), value.chunk(2, dim=0), strict=True)
            )
            for shard, value in shards:
                super().weight_loader(param, value, weight_name, shard, expert_id)
        return True if return_success else None

    weight_loader.supports_moe_loading = True

    def get_symm_buffer(self, use_replicas=False):
        pool = self.replica_pool if use_replicas else self.pool
        if pool is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up Step5 MegaMoE before capturing a CUDA graph"
                )
            self._synchronize_first_launch()
            group = get_ep_group().device_group
            num_experts = (
                self.ultra_ep.num_physical_experts if use_replicas else self.num_experts
            )
            key = (
                id(group),
                torch.cuda.current_device(),
                num_experts,
                self.max_num_tokens,
                self.top_k,
                self.hidden_size,
                self.intermediate_size,
                self.mma_type,
                self.weight_format,
                self._kernel_kwargs["activation"],
            )
            if key not in self._symm_buffers:
                self._symm_buffers[key] = mega_moe_api(
                    self.mma_type
                ).get_symm_buffer_for_mega_moe(
                    group,
                    num_experts,
                    self.max_num_tokens,
                    self.top_k,
                    self.hidden_size,
                    self.intermediate_size,
                    mma_type=self.mma_type,
                    activation=self._kernel_kwargs["activation"],
                    **(
                        {"quantization": "channelwise"}
                        if self.weight_format == _FP8_CHANNELWISE
                        else {}
                    ),
                )
            self._padding_id = torch.full(
                (), -1, dtype=torch.int64, device=self.w13_weight.device
            )
            self._padding_weight = torch.zeros(
                (), dtype=torch.float32, device=self.w13_weight.device
            )
            pool = self._symm_buffers[key]
            if use_replicas:
                self.replica_pool = pool
            else:
                self.pool = pool
        return pool

    def _use_replicas(self, tokens):
        if (
            self.ultra_ep is None
            or tokens < self.ultra_ep_min_tokens
            or not is_forward_context_available()
        ):
            return False
        context = get_forward_context()
        if (
            context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        key = "sail_step5_ultra_ep_pure_prefill"
        if key not in context.additional_kwargs:
            prefill = False
            if isinstance(context.attn_metadata, dict):
                for metadata in context.attn_metadata.values():
                    if getattr(metadata, "step5_runtime", None) is not None:
                        count = metadata.num_actual_reqs
                        starts = metadata.query_start_loc_cpu[: count + 1].tolist()
                        prefill = all(
                            b - a > 1
                            for a, b in zip(starts[:-1], starts[1:], strict=True)
                        )
                        break
            context.additional_kwargs[key] = prefill
        return context.additional_kwargs[key]

    def forward(self, hidden_states, topk_weights, topk_ids, padding=None):
        if not self.ready:
            raise RuntimeError(
                "Step5 MegaMoE weights must be prepared before inference"
            )
        if self.mma_type == "int8xint8" and (
            self.eplb_state.logical_to_physical_map is not None
        ):
            raise NotImplementedError("Step5 INT8 MegaMoE does not support EPLB")
        tokens = hidden_states.shape[0]
        if tokens > self.max_num_tokens:
            raise ValueError("Step5 MegaMoE input exceeds its allocated token capacity")
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError("Step5 MegaMoE expects BF16 hidden states")
        use_replicas = self._use_replicas(tokens)
        buffer = self.get_symm_buffer(use_replicas)
        if padding is not None:
            if (
                topk_ids.dtype == torch.int64
                and topk_weights.dtype == torch.float32
                and topk_ids.shape == topk_weights.shape == (tokens, self.top_k)
                and not topk_ids.is_neg()
                and not topk_weights.is_neg()
                and topk_ids.is_contiguous()
                and topk_weights.is_contiguous()
                and padding.ndim == 1
                and padding.dtype == torch.bool
                and padding.shape[0] >= tokens
                and padding.device == topk_ids.device == topk_weights.device
                and not (torch.is_grad_enabled() and topk_weights.requires_grad)
            ):
                from vllm_sail.models.step5.ops.route_padding import mask_routes

                topk_ids, topk_weights = mask_routes(topk_ids, topk_weights, padding)
            elif topk_ids.dtype == torch.int64 and topk_weights.dtype == torch.float32:
                topk_ids = torch.where(
                    padding[:tokens, None], self._padding_id, topk_ids
                )
                topk_weights = torch.where(
                    padding[:tokens, None], self._padding_weight, topk_weights
                )
            else:
                topk_ids = torch.where(padding[:tokens, None], -1, topk_ids)
                topk_weights = torch.where(padding[:tokens, None], 0, topk_weights)
        if self.static_replica_table is not None:
            topk_ids = remap_topk_ids(
                topk_ids, self.static_replica_table, get_ep_group().device_group.rank()
            )
        api = mega_moe_api(self.mma_type)
        l1, l2 = self.l1_weights, self.l2_weights
        replica_kwargs = {}
        if use_replicas:
            logger.info_once("Step5 UltraEP prefill dispatch active", scope="process")
            topk_ids = self.ultra_ep.prepare_topk(topk_ids.contiguous())
            replica_kwargs = {
                "l1_weights_replicas": self.ultra_ep.l1_weights_replicas,
                "l2_weights_replicas": self.ultra_ep.l2_weights_replicas,
            }
        x = hidden_states.contiguous()
        api.mega_moe_pre_dispatch(
            x,
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            buf_x=buffer.x,
            buf_x_sf=buffer.x_sf,
            buf_topk_idx=buffer.topk_idx,
            buf_topk_weights=buffer.topk_weights,
            num_tokens=tokens,
            mma_type=self.mma_type,
            **(
                {"group_size": 0}
                if self.weight_format in (_FP8_CHANNELWISE, _INT8_CHANNELWISE)
                else {}
            ),
        )
        output = torch.empty_like(x)
        getattr(api, self.mma_format.kernel)(
            output,
            l1,
            l2,
            buffer,
            **self._kernel_kwargs,
            **replica_kwargs,
        )
        return output
