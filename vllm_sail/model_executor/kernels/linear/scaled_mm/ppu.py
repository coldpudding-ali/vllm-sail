# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache

import torch
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_group_quant_int8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_sail.envs as ppu_envs
from vllm_sail.utils.deep_gemm import (
    fp8_gemm_nt,
    get_deep_gemm_config,
    int8_gemm_nt,
    is_deep_gemm_supported,
    should_use_deepgemm_for_fp8_linear,
)

logger = init_logger(__name__)

# Adjacent vLLM releases still provide the pre-split dense kernel layout.
try:
    from vllm.model_executor.kernels.linear.fp8.base import (
        Fp8LinearKernel,
        Fp8LinearLayerConfig,
    )
except ModuleNotFoundError as exc:
    if exc.name != "vllm.model_executor.kernels.linear.fp8":
        raise
    from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
        Fp8BlockScaledMMLinearKernel as Fp8BlockLinearKernel,
    )
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        FP8ScaledMMLinearKernel as Fp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        FP8ScaledMMLinearLayerConfig as Fp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        Int8ScaledMMLinearKernel as Int8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        Int8ScaledMMLinearLayerConfig as Int8LinearLayerConfig,
    )
else:
    from vllm.model_executor.kernels.linear.fp8.block_base import Fp8BlockLinearKernel
    from vllm.model_executor.kernels.linear.int8.base import (
        Int8LinearKernel,
        Int8LinearLayerConfig,
    )


@cache
def _get_acext_int8_gemm():
    """Load the optional backend only when selecting or executing it.

    Merely registering these kernel classes must not load SDK binaries. Keep
    loader/ABI errors visible when the backend is actually requested.
    """
    try:
        from vllm_sail.utils.acext import load_acext

        load_acext()
        from acext import int8_gemm
    except ModuleNotFoundError as exc:
        if exc.name != "acext":
            raise
        logger.debug("Fail to import acext int8_gemm")
        return None
    return int8_gemm


def w8a8_int8_matmul_acext(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert b.shape[0] % 16 == 0 and b.shape[1] % 16 == 0
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert (bias is None) or (bias.shape[0] == b.shape[0] and bias.dtype == out_dtype)
    kernel = _get_acext_int8_gemm()
    if kernel is None:
        raise RuntimeError(
            "acext int8_gemm is unavailable; install a compatible PPU acext wheel"
        )
    return kernel(a, b, scale_b, scale_a, bias, out_dtype)


def w8a8_int8_matmul_acext_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m = a.shape[0]
    n = b.shape[0]
    return torch.empty((m, n), dtype=out_dtype, device=a.device)


if current_platform.is_ppu():
    direct_register_custom_op(
        op_name="w8a8_int8_matmul_acext",
        op_func=w8a8_int8_matmul_acext,
        mutates_args=[],
        fake_impl=w8a8_int8_matmul_acext_fake,
    )


def w8a8_int8_matmul_deepgemm(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((x_q.shape[0], w_q.shape[0]), dtype=out_dtype, device=x_q.device)
    M, N, K = x_q.shape[0], w_q.shape[0], x_q.shape[1]
    best_config = get_deep_gemm_config(M, N, K, num_groups=1)
    int8_gemm_nt((x_q, scale_x), (w_q, scale_w), out, configs=best_config)
    return out


def w8a8_int8_matmul_deepgemm_fake(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m = x_q.shape[0]
    n = w_q.shape[0]
    return torch.empty((m, n), dtype=out_dtype, device=x_q.device)


if current_platform.is_ppu():
    direct_register_custom_op(
        op_name="w8a8_int8_matmul_deepgemm",
        op_func=w8a8_int8_matmul_deepgemm,
        mutates_args=[],
        fake_impl=w8a8_int8_matmul_deepgemm_fake,
    )


def _fp8_gemm_nt_op(
    q_input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
) -> None:
    fp8_gemm_nt(
        (q_input, input_scale),
        (weight, weight_scale),
        output,
    )


def _fp8_gemm_nt_op_fake(
    q_input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
) -> None:
    return None


if current_platform.is_ppu():
    direct_register_custom_op(
        "w8a8_fp8_matmul_deepgemm",
        _fp8_gemm_nt_op,
        mutates_args=["output"],
        fake_impl=_fp8_gemm_nt_op_fake,
    )


def _int8_scaled_mm_azp_portable(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    azp_adj: torch.Tensor,
    azp: torch.Tensor | None,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """SM90 asymmetric INT8 fallback; B is [K, N] and the correction is
    applied before scaling."""
    acc = torch.mm(a.float(), b.float())
    correction = azp_adj.float().reshape(1, -1)
    if azp is not None:
        correction = azp.float().reshape(-1, 1) * correction
    acc = (acc - correction) * scale_a.float().reshape(-1, 1)
    acc = acc * scale_b.float().reshape(1, -1)
    if bias is not None:
        acc = acc + bias.float()
    return acc.to(out_dtype)


class PPUInt8ScaledMMLinearKernel(Int8LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_ppu():
            return False, "requires PPU."
        return True, None

    @classmethod
    def can_implement(cls, c: Int8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.use_acext_int8_gemm = False
        self.use_deepgemm_int8_gemm = False

        w_q_name = self.layer_param_names[0]
        # Both row-major int8 GEMMs consume the weight as [N, K]; read it
        # before selecting a backend so the shape can veto a kernel that
        # would otherwise assert at the first forward.
        weight = getattr(layer, w_q_name)
        # acext requires N and K to be multiples of 16 (see
        # w8a8_int8_matmul_acext), so route non-aligned weights to Triton.
        weight_16_aligned = weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
        if not weight_16_aligned:
            logger.debug(
                "int8 weight %s has shape %s, not 16-aligned on both dims; "
                "using the Triton dense kernel for this layer",
                w_q_name,
                tuple(weight.shape),
            )

        # check acext
        if (
            weight_16_aligned
            and (
                not ppu_envs.VLLM_SAIL_DENSE_BACKEND
                or ppu_envs.VLLM_SAIL_DENSE_BACKEND == "acext"
            )
            and current_platform.is_device_capability((8, 0))
            and (_get_acext_int8_gemm() is not None)
        ):
            self.use_acext_int8_gemm = True

        # check deepgemm
        # PPU DIVERGENCE FROM FORK: the fork compares against "deep_gemm", but
        # VLLM_SAIL_DENSE_BACKEND only accepts {"deepgemm", "acext", "triton"}
        # (env_with_choices raises ValueError on anything else). So in the fork
        # `VLLM_SAIL_DENSE_BACKEND=deepgemm` *disabled* the DeepGEMM dense kernel
        # instead of selecting it, and the branch below was unreachable whenever
        # the variable was set. Spelling corrected here; see
        # docs/user_guide/configuration.md.
        if (
            weight_16_aligned
            and is_deep_gemm_supported()
            and (
                not ppu_envs.VLLM_SAIL_DENSE_BACKEND
                or ppu_envs.VLLM_SAIL_DENSE_BACKEND == "deepgemm"
            )
        ):
            self.use_deepgemm_int8_gemm = True

        if not (
            current_platform.is_device_capability((8, 0))
            or current_platform.is_device_capability((8, 9))
        ):
            from vllm_sail.utils.deep_gemm import has_deep_gemm_api, is_ppu_17

            # An installed package is not a substitute for the INT8 symbol
            # check; legacy aliases must not select SM90.
            self.use_deepgemm_int8_gemm = (
                self.use_deepgemm_int8_gemm
                and is_ppu_17()
                and has_deep_gemm_api("int8_gemm_nt")
            )
            if not self.config.input_symmetric:
                self.use_acext_int8_gemm = False
                self.use_deepgemm_int8_gemm = False

        w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names[1:]
        config = self.config
        # acext and DeepGEMM use [N, K]; the Triton fallback uses [K, N].
        row_major = self.use_acext_int8_gemm or self.use_deepgemm_int8_gemm
        if not row_major:
            weight = weight.t()
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(weight.data, requires_grad=False),
        )
        self.weight_RowMajor = row_major

        # WEIGHT SCALE
        # Cutlass kernels support only per-tensor and per-channel.
        # If we have a fused module (QKV, MLP) with per tensor scales (thus N
        # scales being passed to the kernel), convert to the per-channel case.
        is_fused_module = len(layer.logical_widths) > 1
        weight_scale = getattr(layer, w_s_name)
        if is_fused_module and not config.is_channelwise:
            weight_scale = convert_to_channelwise(weight_scale, layer.logical_widths)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )

        # INPUT SCALE
        if config.is_static_input_scheme:
            input_scale = getattr(layer, i_s_name)

            if config.input_symmetric:
                replace_parameter(
                    layer,
                    i_s_name,
                    torch.nn.Parameter(input_scale.max(), requires_grad=False),
                )
                setattr(layer, i_zp_name, None)
            else:
                input_zero_point = getattr(layer, i_zp_name)

                # reconstruct the ranges
                int8_traits = torch.iinfo(torch.int8)
                azps = input_zero_point.to(dtype=torch.int32)
                range_max = (input_scale * (int8_traits.max - azps)).max()
                range_min = (input_scale * (int8_traits.min - azps)).min()

                scale = (range_max - range_min) / (int8_traits.max - int8_traits.min)
                replace_parameter(
                    layer, i_s_name, torch.nn.Parameter(scale, requires_grad=False)
                )

                # AZP loaded as int8 but used as int32
                azp = (int8_traits.min - range_min / scale).to(dtype=torch.int32)
                replace_parameter(
                    layer, i_zp_name, torch.nn.Parameter(azp, requires_grad=False)
                )

        # azp_adj is the AZP adjustment term, used to account for weights.
        # It does not depend on scales or azp, so it is the same for
        # static and dynamic quantization.
        # For more details, see csrc/quantization/w8a8/cutlass/Epilogues.md
        # https://github.com/vllm-project/vllm/blob/main/csrc/quantization/w8a8/cutlass/Epilogues.md
        if not config.input_symmetric:
            weight = getattr(layer, w_q_name)
            azp_adj = weight.sum(dim=0, keepdim=True, dtype=torch.int32)
            if config.is_static_input_scheme:
                # cutlass_w8a8 requires azp to be folded into azp_adj
                # in the per-tensor case
                azp_adj = getattr(layer, i_zp_name) * azp_adj
            setattr(
                layer,
                azp_adj_name,
                torch.nn.Parameter(azp_adj, requires_grad=False),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        # Flatten leading dimensions to avoid issues with deepgemm/acext
        # kernels that only accept 2D inputs. The GPU cutlass_scaled_mm
        # wrapper applies the same flatten/reshape pattern internally
        # (see vllm/_custom_ops.py).
        original_shape = x.shape
        x = x.reshape(-1, x.shape[-1])

        # ops.scaled_int8_quant supports both dynamic and static quant:
        # * dynamic, i_s is None and x_s computed from x.
        # * static, i_s is scalar and x_s is i_s.
        symmetric = azp_adj is None
        if symmetric and (i_s is None) and ppu_envs.VLLM_SAIL_USE_TRITON_INT8_QUANT:
            x_q, x_s = per_token_group_quant_int8(
                x.contiguous(),
                x.shape[-1],
                dtype=torch.int8,
                use_triton=True,
                use_rounding=True,
            )
            x_zp = None
        else:
            x_q, x_s, x_zp = ops.scaled_int8_quant(
                x.contiguous(), i_s, i_zp, symmetric=symmetric
            )

        if x_zp is not None:
            # Currently, static is always per-tensor and dynamic is per-token
            static = i_zp is not None
            azp = None if static else x_zp
            if current_platform.is_ppu() and current_platform.is_device_capability(
                (9, 0)
            ):
                out = _int8_scaled_mm_azp_portable(
                    x_q,
                    w_q.t() if self.weight_RowMajor else w_q,
                    scale_a=x_s,
                    scale_b=w_s,
                    out_dtype=x.dtype,
                    azp_adj=azp_adj,
                    azp=azp,
                    bias=bias,
                )
            else:
                out = ops.cutlass_scaled_mm_azp(
                    x_q,
                    w_q,
                    scale_a=x_s,
                    scale_b=w_s,
                    out_dtype=x.dtype,
                    azp_adj=azp_adj,
                    azp=azp,
                    bias=bias,
                )
        elif bias is None and self.use_deepgemm_int8_gemm and x.dtype == torch.bfloat16:
            out = torch.ops.vllm.w8a8_int8_matmul_deepgemm(
                x_q, w_q, scale_x=x_s, scale_w=w_s, out_dtype=x.dtype
            )
        elif self.use_acext_int8_gemm:
            out = torch.ops.vllm.w8a8_int8_matmul_acext(
                x_q, w_q, scale_a=x_s, scale_b=w_s, out_dtype=x.dtype, bias=bias
            )
        else:
            # CUTLASS is excluded from the PPU build. Call Triton directly,
            # including for aligned shapes that upstream sends to CUTLASS.
            from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (  # noqa: E501
                triton_scaled_mm,
            )

            out = triton_scaled_mm(
                x_q,
                w_q.t() if self.weight_RowMajor else w_q,
                scale_a=x_s,
                scale_b=w_s,
                out_dtype=x.dtype,
                bias=bias,
                use_td=False,
            )
        return out.view(*original_shape[:-1], out.shape[-1])


class PPUDeepGemmFP8ScaledMMLinearKernel(Fp8LinearKernel):
    """PPU DeepGEMM for FP8 tensor or channel weights and tensor or token inputs."""

    def __init__(self, c: Fp8LinearLayerConfig, layer_param_names):
        super().__init__(c, layer_param_names)
        # apply_weights queries this capability on every projection. Resolve
        # it once, before compressed-tensors publishes the key on the layer.
        self._sp_input_key = None
        if (
            ppu_envs.VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS
            and c.activation_quant_key == kFp8DynamicTokenSym
            and self.fp8_dtype == torch.float8_e4m3fn
            and self.get_output_padding() is None
            and not getattr(c, "activation_scale_ue8m0", False)
            and current_platform.is_device_capability((8, 9))
        ):
            self._sp_input_key = kFp8DynamicTokenSym

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_ppu():
            return False, "DeepGEMM is only supported on ppu platform"
        if current_platform.is_device_capability((8, 0)):
            return False, "FP8 DeepGEMM is not supported on SM80 devices."
        if not is_deep_gemm_supported():
            return False, "DeepGEMM library is not available."
        if not current_platform.is_device_capability((8, 9)):
            from vllm_sail.utils.deep_gemm import is_ppu_17

            if is_ppu_17():
                # The 2.6 SM90 FP8 path only accepts K-granularity 32 or 128
                # (csrc/apis/layout.hpp:108, csrc/apis/gemm.hpp:136-142), so the
                # channel/tensor scales this kernel serves ([M,1]/[N,1], i.e.
                # one scale per whole K row) are rejected by the library's
                # entry assertion. Route them to the portable kernel instead;
                # blockwise FP8 has its own kernel class and is unaffected.
                # Every other PPU generation keeps the pre-1.7 selection
                # contract verbatim.
                return False, (
                    "PPU 1.7 DeepGEMM FP8 accepts only 32/128 K-granularity "
                    "scales; channel/tensor FP8 uses the portable kernel."
                )
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig):
        if config.out_dtype != torch.bfloat16:
            return False, "Supports only output dtype of bfloat16"
        if config.activation_quant_key not in (
            kFp8DynamicTokenSym,
            kFp8DynamicTensorSym,
            kFp8StaticTensorSym,
        ) or config.weight_quant_key not in (kFp8StaticChannelSym, kFp8StaticTensorSym):
            return False, (
                "Requires tensor/token activation scales and tensor/channel weight scales"
            )
        if not should_use_deepgemm_for_fp8_linear(
            config.out_dtype, config.weight_shape, block_quant=False
        ):
            return False, "The provided metadata is not supported."
        return True, None

    def input_quant_key(self):
        if self._sp_input_key is not None:
            return self._sp_input_key
        if (
            ppu_envs.VLLM_SAIL_FUSE_SHARED_SILU_FP8
            and self.config.activation_quant_key == kFp8DynamicTokenSym
            and self.config.weight_quant_key == kFp8StaticChannelSym
            and self.quant_fp8._forward_method == self.quant_fp8.forward_cuda
            and self.quant_fp8.num_token_padding is None
        ):
            return kFp8DynamicTokenSym
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Base class stores weight as [K, N] (col-major).
        # fp8_gemm_nt channelwise requires row-major [N, K], transpose here.
        w = layer.weight.data.t().contiguous()
        replace_parameter(
            layer,
            "weight",
            torch.nn.Parameter(w, requires_grad=False),
        )

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        # B is [N, K] (row-major after process_weights_after_loading).
        # output_shape[-1] from base class is w.shape[1] which was K before
        # transpose, now correct N = B.shape[0].
        M = A.shape[0]
        N = B.shape[0]
        # The SDK selects channelwise GEMM only for [M, 1] / [N, 1] scales.
        # DSpark's FP8 tensor weights can carry a scalar scale; expand it
        # without changing the quantization values or entering block GEMM.
        As = As.reshape(-1, 1).expand(M, 1).contiguous()
        Bs = Bs.reshape(-1, 1).expand(N, 1).contiguous()
        output = torch.empty((M, N), dtype=out_dtype, device=A.device)
        torch.ops.vllm.w8a8_fp8_matmul_deepgemm(A, As, B, Bs, output)
        if bias is not None:
            output = output + bias
        correct_output_shape = output_shape[:-1] + [N]
        return output.view(*correct_output_shape)


class PPUCutlassFP8ScaledMMLinearKernel(Fp8LinearKernel):
    # No __init__ override: upstream constructs kernels as
    # ``kernel_type(config, layer_param_names=[...])``, so an override that only
    # accepts ``config`` raises TypeError before the layer is built. The PPU 1.7
    # portable decision is made in apply_scaled_mm instead.
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_ppu():
            return False, "requires PPU."
        return True, None

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        if current_platform.is_ppu() and current_platform.is_device_capability((9, 0)):
            from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (  # noqa: E501
                triton_scaled_mm,
            )

            # triton_scaled_mm asserts [M,1]/[N,1] (or scalar) scales and a
            # [K, N] weight. Normalize whatever layout the quant method left
            # behind, exactly as the DeepGEMM channelwise path does; the values
            # are unchanged, only the shape/stride.
            As = As.reshape(-1, 1).expand(A.shape[0], 1).contiguous()
            Bs = Bs.reshape(-1, 1).expand(B.shape[1], 1).contiguous()
            output = triton_scaled_mm(
                A,
                B,
                out_dtype=out_dtype,
                scale_a=As,
                scale_b=Bs,
                bias=bias,
                use_td=False,
            )
        else:
            output = ops.cutlass_scaled_mm(
                A, B, out_dtype=out_dtype, scale_a=As, scale_b=Bs, bias=bias
            )
        return output.view(*output_shape)


class PPUCutlassFp8BlockScaledMMKernel(Fp8BlockLinearKernel):
    def __init__(self, config: Fp8LinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
        self.weight_group_shape = config.weight_quant_key.scale.group_shape
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=False,
            column_major_scales=True,
        )
        self.is_hopper = current_platform.is_device_capability(90)
        self.use_portable = (
            current_platform.is_ppu() and current_platform.is_device_capability((9, 0))
        )

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_ppu():
            return False, "requires PPU."
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                "Supports only dynamic per token group activation "
                "quantization with group_shape=(1,128).",
            )
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = self.config.out_dtype

        if getattr(self, "use_portable", False):
            # Dequantization fallback with public FP32 block scales when
            # DeepGEMM is absent. Packed UE8M0 is not an FP32 value and must
            # not be silently converted here.
            if As.dtype != torch.float32 or Bs.dtype != torch.float32:
                raise RuntimeError("FP8 portable block GEMM requires FP32 scales.")
            group = self.weight_group_shape
            n, k = B.shape
            group_n = n if group.row == -1 else group.row
            group_k = k if group.col == -1 else group.col
            expected = ((n + group_n - 1) // group_n, (k + group_k - 1) // group_k)
            if tuple(Bs.shape) != expected or tuple(As.shape) != (
                A.shape[0],
                (k + 127) // 128,
            ):
                raise RuntimeError("FP8 portable block GEMM scale shape mismatch.")
            a = A.float() * As.repeat_interleave(128, dim=1)[:, :k]
            b_scales = Bs.repeat_interleave(group_n, dim=0).repeat_interleave(
                group_k, dim=1
            )[:n, :k]
            b = B.float() * b_scales
            return torch.mm(a, b.t()).to(out_dtype)

        return ops.cutlass_scaled_mm(
            A,
            B.T,
            out_dtype=out_dtype,
            scale_a=As,
            scale_b=Bs.T,
        )


class PPUDeepGemmFp8BlockScaledMMKernel(Fp8BlockLinearKernel):
    def __init__(self, config: Fp8LinearLayerConfig):
        super().__init__(config)

        act_scale_descriptor = config.activation_quant_key.scale
        self.is_deep_gemm_supported = is_deep_gemm_supported()
        self.quant_fp8 = QuantFP8(
            static=False,
            group_shape=act_scale_descriptor.group_shape,
            use_ue8m0=False,
            tma_aligned_scales=False,
            column_major_scales=True,
        )

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_ppu():
            return False, "DeepGEMM is only supported on ppu platform"
        if current_platform.is_device_capability((8, 0)):
            return False, "FP8 DeepGEMM is not supported on SM80 devices."
        if not is_deep_gemm_supported():
            from vllm_sail.utils.deep_gemm import is_ppu_17

            if is_ppu_17():
                return False, "DeepGEMM library is not available."
            # PPU 1.0/1.5 keep the original rejection message verbatim.
            return False, "Currently, only sm89 PPU are supported."
        if not current_platform.is_device_capability((8, 9)):
            from vllm_sail.utils.deep_gemm import has_deep_gemm_api, is_ppu_17

            if is_ppu_17() and not has_deep_gemm_api("fp8_gemm_nt"):
                # V900 only: an installed package without the FP8 entry must
                # not select this kernel. Every other PPU generation keeps the
                # pre-1.7 selection contract verbatim.
                return False, "Requires a supported PPU and the FP8 DeepGEMM API."
        return True, None

    @classmethod
    def can_implement(cls, config):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason
        if config.out_dtype != torch.bfloat16:
            return (False, "Supports only output dtype of bfloat16")

        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                "Supports only dynamic per token group activation "
                "quantization with group_shape=(1,128).",
            )
        model_config = get_current_vllm_config().model_config

        if model_config is None:
            return False, "Model configuration is required."

        if not should_use_deepgemm_for_fp8_linear(
            config.out_dtype, config.weight_shape
        ):
            return False, "The provided metadata is not supported."
        return True, None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        params = self._get_layer_params(layer)
        assert layer.weight_block_size is not None

        if self.is_deep_gemm_supported:
            weight_scale_invs = params.weight_scale_inv
            scale_attr = (
                params.WEIGHT_SCALE_INV
                if weight_scale_invs is not None
                else params.WEIGHT_SCALE
            )
            dg_weight, dg_weight_scale = deepgemm_post_process_fp8_weight_block(
                wq=params.weight,
                ws=weight_scale_invs
                if weight_scale_invs is not None
                else params.weight_scale,
                quant_block_shape=tuple(layer.weight_block_size),
                use_e8m0=False,
                is_bmm=getattr(layer, "is_bmm", False),
                bmm_batch_size=getattr(layer, "bmm_batch_size", 0),
            )
            replace_parameter(layer, params.WEIGHT, dg_weight)
            replace_parameter(layer, scale_attr, dg_weight_scale)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = self.config.out_dtype
        output = torch.empty(
            (A.shape[0], B.shape[0]),
            dtype=out_dtype,
            device=A.device,
        )
        torch.ops.vllm.w8a8_fp8_matmul_deepgemm(A, As, B, Bs, output)
        return output
