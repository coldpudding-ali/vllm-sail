# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 MXFP4/FP8 routed experts using SAIL's DeepGEMM kernels."""

from collections.abc import Sequence
from functools import partial

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling2.nvidia.moe import (
    ExpertsLoRA,
    Inkling2Gate,
    Inkling2MoE,
    Inkling2RoutingCapture,
)
from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu
from vllm.models.inkling2.nvidia.ops.seq_parallel import SeqParallel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils import (
    deepgemm_moe_permute,
    deepgemm_unpermute_and_reduce,
    preprocess_mxfp4_w4a16_scales,
)
from vllm_sail.model_executor.layers.quantization.utils.mxfp4_utils import (
    downcast_to_mxfp4,
)
from vllm_sail.models.inkling2.contracts import resolve_moe_backend
from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig
from vllm_sail.utils.deep_gemm import (
    is_deep_gemm_supported,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_fp8_gemm_nt_nopad,
    m_grouped_w4a16_gemm_nt_nopad,
)


@triton.jit
def _scatter_local_gammas(
    LocalIds, InvPerm, Gammas, SortedGammas, num_slots, BLOCK: tl.constexpr
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = slot < num_slots
    local = tl.load(LocalIds + slot, mask=active, other=-1) >= 0
    # DeepGEMM only writes InvPerm for local slots. Never read a skipped
    # index, and mark those slots for consumers of the unreduced output.
    dst = tl.load(InvPerm + slot, mask=local, other=0)
    gamma = tl.load(Gammas + slot, mask=local, other=0.0)
    tl.store(SortedGammas + dst, gamma, mask=local)
    tl.store(InvPerm + slot, -1, mask=active & ~local)


def _load_full(param: nn.Parameter, loaded: torch.Tensor) -> None:
    if loaded.dtype != param.dtype or loaded.shape != param.shape:
        raise ValueError(
            f"Inkling2 weight {loaded.shape}/{loaded.dtype} does not match "
            f"{param.shape}/{param.dtype}"
        )
    default_weight_loader(param, loaded)


class PPUInkling2Experts(nn.Module):
    supports_lora = False
    sm100 = False
    sm120 = False

    def __init__(
        self,
        config,
        prefix: str = "",
        quant_config: PPUInkling2MixedConfig | None = None,
    ) -> None:
        super().__init__()
        self._check_runtime_supported()
        vllm_config = get_current_vllm_config()
        self.backend = resolve_moe_backend(vllm_config.kernel_config.moe_backend)
        self._dummy_weights = vllm_config.load_config.load_format == "dummy"
        self.weight_format = (
            "fp8"
            if quant_config is not None and quant_config.is_fp8_expert(prefix)
            else "mxfp4"
        )
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        total = config.n_routed_experts
        if total <= 0 or total % self.ep_size:
            raise ValueError("Inkling2 routed experts must divide evenly over TP=EP")
        self.num_experts = total // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        if self.topk != 8 or total < self.topk:
            raise ValueError("Inkling2 MXFP4 requires eight routed experts per token")
        if (self.gate_cap, self.up_cap) != (4.0, 25.0):
            raise ValueError("Inkling2 SiTU requires gate/up softcaps of 4 and 25")
        if (
            self.hidden_size <= 0
            or self.hidden_size % 64
            or self.intermediate_size <= 0
            or self.intermediate_size % 128
        ):
            raise ValueError("Inkling2 W4A16 requires H % 64 == 0 and I % 128 == 0")
        self._loaded_parameters: set[str] = set()
        self._runtime_scales_ready = False
        self.shapes = (
            (2 * self.intermediate_size, self.hidden_size),
            (self.hidden_size, self.intermediate_size),
        )
        fp8 = self.weight_format == "fp8"
        for name, (n, k) in zip(("w13", "w2"), self.shapes, strict=True):
            specs = (
                (("weight", k, torch.float8_e4m3fn), ("weight_scale", 1, torch.float32))
                if fp8
                else (
                    ("weight", k // 2, torch.uint8),
                    ("weight_scale", k // 32, torch.uint8),
                )
            )
            for suffix, width, dtype in specs:
                param_name = f"{name}_{suffix}"
                param = nn.Parameter(
                    torch.empty((self.num_experts, n, width), dtype=dtype),
                    requires_grad=False,
                )
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": partial(
                            self._load_expert_shard, name=param_name
                        )
                    },
                )
                if fp8 and suffix == "weight_scale":
                    # DummyModelLoader otherwise samples signed FP32 scales.
                    set_weight_attrs(param, {"dummy_weight_value": 1 / 128})
                self.register_parameter(param_name, param)
            self.register_buffer(f"{name}_runtime_scale", None, persistent=False)
        start = self.ep_rank * self.num_experts
        self.register_buffer(
            "expert_bounds",
            torch.tensor([start, start + self.num_experts], dtype=torch.int32),
            persistent=False,
        )

    @staticmethod
    def _check_runtime_supported() -> None:
        if not (
            current_platform.is_ppu()
            and current_platform.is_device_capability((8, 9))
            and is_deep_gemm_supported()
        ):
            raise RuntimeError("Inkling2 MXFP4 requires Zhenwu M890 and DeepGEMM")

    def _load_expert_shard(
        self, param: nn.Parameter, loaded: torch.Tensor, *, name: str
    ) -> None:
        expected = (self.num_experts * self.ep_size, *param.shape[1:])
        if loaded.dtype != param.dtype or loaded.shape != expected:
            format_name = (
                "FP8 E4M3/F32 channel scale"
                if self.weight_format == "fp8"
                else "packed MXFP4/E8M0 uint8"
            )
            raise ValueError(
                f"Inkling2 {name} requires {format_name} {expected}, "
                f"got {loaded.shape}/{loaded.dtype}"
            )
        start = self.ep_rank * self.num_experts
        _load_full(param, loaded.narrow(0, start, self.num_experts))
        self._dummy_weights = False
        self._loaded_parameters.add(name)
        # A captured graph still holds the addresses of both scale buffers.
        self._runtime_scales_ready = False

    def process_weights_after_loading(self) -> None:
        required = {
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        }
        # DummyModelLoader fills local tensors directly. Still prepare runtime
        # scales, and require every shard as soon as a checkpoint is loaded.
        if not self._dummy_weights and self._loaded_parameters != required:
            raise RuntimeError(
                f"Inkling2 {self.weight_format.upper()} weights are incomplete: "
                f"{sorted(required - self._loaded_parameters)}"
            )
        if self.weight_format == "fp8":
            self.w13_runtime_scale = self.w13_weight_scale.detach().contiguous()
            self.w2_runtime_scale = self.w2_weight_scale.detach().contiguous()
            self._runtime_scales_ready = True
            return
        if self.backend == "w4a4":
            from deep_gemm import preprocess_mxfp4_scales

            preprocess = preprocess_mxfp4_scales
        else:
            preprocess = preprocess_mxfp4_w4a16_scales
        for name in ("w13", "w2"):
            attr = f"{name}_runtime_scale"
            prepared = preprocess(getattr(self, f"{name}_weight_scale"))
            # Keep the registered nonpersistent buffer alive across reloads.
            current = getattr(self, attr)
            if current is None:
                setattr(self, attr, prepared)
            else:
                current.copy_(prepared)
        self._runtime_scales_ready = True

    def _grouped_gemm(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor | None,
        weight: tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        expert_ids: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        if self.weight_format == "fp8":
            m_grouped_fp8_gemm_nt_nopad(
                (activation, activation_scale), weight, out, expert_ids, counts
            )
        elif self.backend == "w4a4":
            m_grouped_fp4_gemm_nt_nopad(
                (activation, activation_scale), weight, None, out, expert_ids, counts
            )
        else:
            m_grouped_w4a16_gemm_nt_nopad(activation, weight, out, expert_ids, counts)

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.weight_format == "fp8":
            return per_token_group_quant_fp8(
                x, x.shape[-1], column_major_scales=True, use_ue8m0=False
            )
        if self.backend == "w4a4":
            return downcast_to_mxfp4(x, axis=1)
        return x, None

    def forward(
        self,
        x: torch.Tensor,
        routing,
        quantized,
        plan,
        reduce: bool = True,
        push: SeqParallel | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        if quantized is not None or plan is not None:
            raise ValueError("Inkling2 MXFP4 expects activations before quantization")
        if push is not None:
            raise NotImplementedError(
                "Inkling2 PPU does not use MNNVL push collectives"
            )
        ids, gammas, src2dst = routing
        if x.shape[0] == 0:
            return x if reduce else (x, src2dst)
        if not self._runtime_scales_ready:
            raise RuntimeError("Inkling2 requires process_weights_after_loading")
        valid = (ids >= 0) & (ids < self.num_experts) & (src2dst.view_as(ids) >= 0)
        local_ids = torch.where(valid, ids, -1)
        fp8 = self.weight_format == "fp8"
        w4a4 = not fp8 and self.backend == "w4a4"
        a1, a1_scale = self._quantize(x)
        a1, a1_scale, expert_ids, inv_perm, counts = deepgemm_moe_permute(
            aq=a1,
            aq_scale=a1_scale,
            topk_ids=local_ids,
            local_num_experts=self.num_experts,
            expert_map=None,
            expert_tokens_meta=None,
            is_block_wise_quant=w4a4,
            is_channel_wise_quant=fp8,
        )
        rows = a1.shape[0]
        sorted_gamma = torch.empty(rows, dtype=torch.float32, device=x.device)
        _scatter_local_gammas[(triton.cdiv(local_ids.numel(), 256),)](
            local_ids, inv_perm, gammas, sorted_gamma, local_ids.numel(), BLOCK=256
        )
        gate_up = x.new_empty((rows, 2 * self.intermediate_size))
        self._grouped_gemm(
            a1,
            a1_scale,
            (self.w13_weight, self.w13_runtime_scale),
            gate_up,
            expert_ids,
            counts,
        )
        del a1, a1_scale
        # swiglu uses the sign of this argument to skip unused sorted rows.
        activated = swiglu(
            gate_up, sorted_gamma, expert_ids, self.gate_cap, self.up_cap
        )
        del gate_up
        a2, a2_scale = self._quantize(activated)
        del activated
        down = x.new_empty((rows, self.hidden_size))
        self._grouped_gemm(
            a2,
            a2_scale,
            (self.w2_weight, self.w2_runtime_scale),
            down,
            expert_ids,
            counts,
        )
        if not reduce:
            return down, inv_perm.reshape(-1)
        out = x.new_empty(x.shape)
        deepgemm_unpermute_and_reduce(
            a=down,
            topk_ids=local_ids,
            topk_weights=torch.ones_like(ids, dtype=torch.float32),
            inv_perm=inv_perm,
            expert_map=None,
            output=out,
        )
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)


class PPUInkling2MoE(Inkling2MoE):
    def __init__(
        self,
        config,
        prefix: str,
        visit_ids: Sequence[int] = (0,),
        quant_config: PPUInkling2MixedConfig | None = None,
    ) -> None:
        nn.Module.__init__(self)
        if config.n_shared_experts != 0:
            raise ValueError("Inkling2 MXFP4 does not support shared experts")
        self.prefix = prefix
        self.experts = PPUInkling2Experts(config, f"{prefix}.experts", quant_config)
        self.gate = Inkling2Gate(config)
        for param in (self.gate.weight, self.gate.bias):
            param.weight_loader = _load_full
        self.routing_captures = nn.ModuleList(
            Inkling2RoutingCapture(visit) for visit in visit_ids
        )
        self.register_buffer(
            "all_experts",
            torch.tensor([0, config.n_routed_experts], dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        reduce: bool = True,
        push: SeqParallel | None = None,
        lora: ExpertsLoRA | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.experts.hidden_size
        ):
            raise ValueError("Inkling2 MoE requires BF16 [tokens, hidden_size]")
        if lora is not None:
            raise NotImplementedError("Inkling2 MXFP4 experts do not support LoRA")
        if x.shape[0] == 0:
            ids = torch.empty((0, self.gate.topk), dtype=torch.int32, device=x.device)
            capture_fn = self.routing_captures[pass_idx].capture_fn
            if capture_fn is not None:
                capture_fn(ids)
            empty = torch.empty(0, dtype=torch.int32, device=x.device)
            routing = (ids, empty.to(torch.float32), empty)
            return self.experts(x, routing, None, None, reduce, push)
        return super().forward(x, reduce, push, lora, pass_idx)
