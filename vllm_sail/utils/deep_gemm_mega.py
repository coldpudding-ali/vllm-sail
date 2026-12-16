# SPDX-License-Identifier: Apache-2.0
"""Supported PPU MegaMoE formats and lazy access to DeepGEMM."""

from __future__ import annotations

import functools
import importlib
from typing import NamedTuple


class MegaMoEFormat(NamedTuple):
    kernel: str
    transform: str | None
    activations: tuple[str, ...]
    min_hidden: int
    hidden_multiple: int
    intermediate_multiple: int
    #: Expert weight dtype required by the kernel; MXFP4 stores two values per byte, INT8 one.
    weight_dtype: str = "uint8"
    #: Device capability the kernels behind ``kernel`` are compiled for. MXFP4
    #: modes also run on newer devices; the INT8 kernel is 8.0-only.
    device_capability: tuple[int, int] = (8, 9)

    @property
    def is_int8(self) -> bool:
        return self.weight_dtype == "int8"


def is_int8_w8a8_scheme(scheme) -> bool:
    """Require static symmetric channel weights and dynamic symmetric token inputs."""
    if not scheme:
        return False
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    if weight is None or activation is None:
        return False

    def field(args, name):
        return args.get(name) if isinstance(args, dict) else getattr(args, name, None)

    return (
        field(weight, "type") == field(activation, "type") == "int"
        and field(weight, "num_bits") == field(activation, "num_bits") == 8
        and field(weight, "symmetric") is True
        and field(activation, "symmetric") is True
        and field(weight, "dynamic") is False
        and field(activation, "dynamic") is True
        and field(weight, "strategy") == "channel"
        and field(activation, "strategy") == "token"
        and all(
            field(spec, "block_structure") is None and field(spec, "group_size") is None
            for spec in (weight, activation)
        )
    )


def step5_uses_int8_w8a8(vllm_config) -> bool:
    """Identify Step5 W8A8 for the early gate; each expert validates its own scheme."""
    hf = vllm_config.model_config.hf_text_config
    if getattr(hf, "model_type", None) != "step5":
        return False
    quant = getattr(vllm_config, "quant_config", None)
    if (
        quant is None
        or quant.get_name() != "compressed-tensors"
        or quant.quant_format != "int-quantized"
    ):
        return False
    return any(is_int8_w8a8_scheme(s) for s in quant.target_scheme_map.values())


MEGA_MOE_FORMATS = {
    "fp8xfp8": MegaMoEFormat(
        "fp8_fp8_mega_moe",
        "transform_weights_for_fp8_mega_moe",
        ("swiglu", "swiglu_oai", "situ"),
        256,
        256,
        128,
    ),
    "fp4xfp4": MegaMoEFormat(
        "fp4_fp4_mega_moe", None, ("swiglu", "situ"), 2048, 512, 64
    ),
    "fp8xfp4": MegaMoEFormat(
        "fp8_fp4_mega_moe",
        "transform_weights_for_w4a8_mega_moe",
        ("swiglu", "situ"),
        256,
        256,
        128,
    ),
    "bf16xfp4": MegaMoEFormat(
        "bf16_fp4_mega_moe",
        "transform_weights_for_w4a16_mega_moe",
        ("situ",),
        256,
        256,
        128,
    ),
    "int8xint8": MegaMoEFormat(
        "int8_int8_mega_moe",
        "transform_weights_for_mega_moe",
        ("swiglu", "swiglu_step", "situ", "swiglu_oai"),
        2048,
        512,
        256,
        weight_dtype="int8",
        device_capability=(8, 0),
    ),
}

_DEVICE_NAMES = {
    (8, 0): "Zhenwu-810E (8.0)",
    (8, 9): "Zhenwu-M890 (8.9)",
}


def resolve_expert_dtype(vllm_config) -> str:
    """Routed-expert precision of the checkpoint behind ``vllm_config``.

    W8A8 exports publish ``expert_dtype`` through ``quantization_config``,
    which vLLM promotes onto the HF config; the compressed-tensors contract
    check also accepts exports that spell the alias differently. Everything
    else falls back to the attribute MegaMoE already keys on.
    """
    from vllm_sail.models.deepseek_v41.config import uses_int8_w8a8

    if uses_int8_w8a8(vllm_config):
        return "int8"
    model_config = getattr(vllm_config, "model_config", None)
    for config in (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
    ):
        expert_dtype = getattr(config, "expert_dtype", None)
        if expert_dtype is not None:
            return expert_dtype
    return "fp4"


def mma_type_for_expert_dtype(expert_dtype: str | None) -> str:
    """MMA type that matches a checkpoint's routed-expert precision.

    INT8 experts pin the 8.0 INT8 kernel because no MXFP4 kernel exists on
    Zhenwu-810E and the two weight layouts are not interchangeable. Every other
    checkpoint keeps the configured MXFP4 mode; an explicit ``int8xint8`` there
    is an error rather than a silent fallback.
    """
    from vllm_sail import envs as sail_envs

    if expert_dtype == "int8":
        return "int8xint8"
    selected = sail_envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE
    if MEGA_MOE_FORMATS[selected].is_int8:
        raise ValueError(
            "VLLM_SAIL_MEGA_MOE_MMA_TYPE=int8xint8 requires INT8 experts; "
            f"got expert_dtype={expert_dtype!r}."
        )
    return selected


class _Int8MegaMoEAPI:
    """DeepGEMM module view that pins the INT8 pre-dispatch group size.

    ``mega_moe_pre_dispatch`` asserts ``group_size == 0`` for INT8 and ``32``
    for MXFP4, and the shared forward passes it through a keyword only for
    modes that need it. Wrapping the module keeps the generic forward intact.
    """

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def mega_moe_pre_dispatch(self, *args, **kwargs):
        kwargs.setdefault("group_size", 0)
        return self._module.mega_moe_pre_dispatch(*args, **kwargs)


MEGA_MOE_FP8_CHANNELWISE = "fp8_channelwise"
MEGA_MOE_INT8_CHANNELWISE = "int8_channelwise"


def mega_moe_kernel_kwargs(mma_type, activation, fast_math):
    """Translate vLLM's gated activation into DeepGEMM epilogue arguments."""
    name = activation.name
    kwargs = {"fast_math": fast_math}
    if name == "swiglu":
        # vLLM computes gate * sigmoid(alpha * gate) * (up + beta).
        if activation.beta == 1 and activation.alpha > 0:
            name = "swiglu_oai"
            kwargs["activation_alpha"] = activation.alpha
        elif activation.beta != 0 or activation.alpha != 1:
            raise ValueError(
                f"Unsupported SAIL MegaMoE SwiGLU parameters: "
                f"alpha={activation.alpha}, beta={activation.beta}."
            )
        kwargs["activation_clamp"] = activation.clamp
    elif name == "situ":
        kwargs["situ_beta"] = activation.alpha
        kwargs["situ_linear_beta"] = activation.beta or None
    else:
        raise ValueError(f"Unsupported vLLM MegaMoE activation {name!r}.")

    fmt = MEGA_MOE_FORMATS[mma_type]
    if name not in fmt.activations:
        raise ValueError(
            f"SAIL MegaMoE {mma_type} does not support activation {name!r}."
        )
    kwargs["activation"] = name
    if fmt.transform is None:
        kwargs["recipe"] = (1, 1, 32)
    return kwargs


def check_channelwise_expert_projections(
    quant_config, prefix, num_experts, projections, *, quant_type="float"
):
    """Require matching static channel weights and dynamic token inputs."""
    targets = quant_config.target_scheme_map
    if prefix in quant_config.ignore:
        raise ValueError(f"{prefix}: routed experts are ignored by quantization")

    if any(
        name.startswith(("re:", prefix + "."))
        or name == prefix
        or prefix.startswith(name + ".")
        for name in targets.keys() | set(quant_config.ignore)
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        quant_config._add_fused_moe_to_target_scheme_map()
        layer = object.__new__(RoutedExperts)
        names = (
            f"{prefix}.{expert_id}.{proj}"
            for expert_id in range(num_experts)
            for proj in projections
        )
        schemes = ((name, quant_config.get_scheme_dict(layer, name)) for name in names)
    else:
        # Without overrides all projections inherit the same scheme.
        schemes = ((prefix, targets.get("RoutedExperts", targets.get("Linear"))),)

    for name, scheme in schemes:
        if quant_type is None:
            weight_spec = (scheme or {}).get("weights")
            quant_type = getattr(weight_spec, "type", None)
        if quant_type not in ("float", "int"):
            raise ValueError(f"{name}: expected FP8 or INT8 routed weights.")
        precision = "FP8" if quant_type == "float" else "INT8"
        for key, strategy, dynamic in (
            ("weights", "channel", False),
            ("input_activations", "token", True),
        ):
            spec = (scheme or {}).get(key)
            if not (
                spec is not None
                and spec.type == quant_type
                and spec.num_bits == 8
                and spec.symmetric
                and spec.strategy == strategy
                and spec.dynamic is dynamic
                and spec.block_structure is None
                and spec.group_size is None
            ):
                raise ValueError(
                    f"{name}: expected symmetric {precision} {key} with "
                    f"strategy={strategy} and dynamic={dynamic}."
                )
    return quant_type


@functools.cache
def mega_moe_api(mma_type: str):
    """Resolve only the DeepGEMM API required by the selected mode."""
    fmt = MEGA_MOE_FORMATS[mma_type]
    try:
        module = importlib.import_module("deep_gemm.mega")
    except ImportError as exc:
        raise RuntimeError(
            "PPU MegaMoE requires DeepGEMM-for-sail with deep_gemm.mega support."
        ) from exc
    required = ["get_symm_buffer_for_mega_moe", "mega_moe_pre_dispatch", fmt.kernel]
    if fmt.transform is not None:
        required.append(fmt.transform)
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError(
            f"PPU MegaMoE API is missing for {mma_type}: {', '.join(missing)}"
        )
    return _Int8MegaMoEAPI(module) if fmt.is_int8 else module


def check_mega_moe_supported(
    device, hidden_size: int, intermediate_size: int | None, mma_type: str | None
):
    """Gate one mode on its own kernels' device plus the shared geometry.

    Each entry advertises the capability it was built for: exact match for
    the single-arch INT8 kernel (Zhenwu-810E), at-least for the MXFP4 modes.
    """
    from vllm.platforms import current_platform

    from vllm_sail.utils.deep_gemm import is_deep_gemm_supported

    device_id = device.index or 0
    if mma_type is None:
        # GLM resolves W8A8 per projection. The expert layer checks the
        # actual mode, device and geometry once the format is known.
        if current_platform.is_ppu() and is_deep_gemm_supported():
            if current_platform.has_device_capability(89, device_id=device_id):
                return
            capability = current_platform.get_device_capability(device_id=device_id)
            if capability is not None and (capability.major, capability.minor) == (
                MEGA_MOE_FORMATS["int8xint8"].device_capability
            ):
                return
        raise NotImplementedError(
            "SAIL MegaMoE requires Zhenwu 810E or Zhenwu M890 and DeepGEMM."
        )
    fmt = MEGA_MOE_FORMATS[mma_type]
    if fmt.is_int8:
        capability = (
            current_platform.get_device_capability(device_id=device_id)
            if current_platform.is_ppu() and is_deep_gemm_supported()
            else None
        )
        current = None if capability is None else (capability.major, capability.minor)
        supported = current == fmt.device_capability
    else:
        supported = current_platform.has_device_capability(89, device_id=device_id)
    if not (current_platform.is_ppu() and supported and is_deep_gemm_supported()):
        raise NotImplementedError(
            f"SAIL MegaMoE {mma_type} requires "
            f"{_DEVICE_NAMES.get(fmt.device_capability, fmt.device_capability)} "
            "and DeepGEMM."
        )
    if intermediate_size is not None and (
        hidden_size < fmt.min_hidden
        or hidden_size % fmt.hidden_multiple
        or intermediate_size <= 0
        or intermediate_size % fmt.intermediate_multiple
    ):
        raise ValueError(
            f"SAIL MegaMoE {mma_type} requires H >= {fmt.min_hidden} divisible by "
            f"{fmt.hidden_multiple} and positive I divisible by {fmt.intermediate_multiple}."
        )
    mega_moe_api(mma_type)
