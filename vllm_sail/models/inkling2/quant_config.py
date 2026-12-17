# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.platforms import current_platform

from vllm_sail.models.inkling2.contracts import (
    parse_mixed_quant_config,
    projection_is_quantized,
)


class PPUInkling2MixedConfig(Mxfp4Config):
    def __init__(self, channelwise_layers: tuple[str, ...]) -> None:
        super().__init__(ignored_layers=[])
        self.fp8_channelwise_layers = [
            name for name in channelwise_layers if not name.endswith(".mlp.experts")
        ]
        self.fp8_expert_layers = [
            name for name in channelwise_layers if name.endswith(".mlp.experts")
        ]

    @classmethod
    def get_name(cls) -> str:
        return "inkling2_ppu_mixed"

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "PPUInkling2MixedConfig":
        return cls(parse_mixed_quant_config(config))

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not current_platform.is_ppu() or not isinstance(hf_quant_cfg, Mapping):
            return None
        if (
            getattr(hf_config, "model_type", None) in ("inkling2", "inkling2_loop")
            and hf_quant_cfg.get("quant_method") == "mxfp4"
        ):
            return cls.get_name()
        return None

    def is_fp8_projection(self, prefix: str) -> bool:
        return projection_is_quantized(prefix, self.fp8_channelwise_layers)

    def is_fp8_expert(self, prefix: str) -> bool:
        return prefix in self.fp8_expert_layers or (
            prefix.startswith("model.")
            and prefix.removeprefix("model.") in self.fp8_expert_layers
        )

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            if not self.is_fp8_projection(prefix):
                return UnquantizedLinearMethod()
            layer.scheme = CompressedTensorsW8A8Fp8(
                weight_quant=QuantizationArgs(
                    strategy=QuantizationStrategy.CHANNEL,
                    type=QuantizationType.FLOAT,
                    num_bits=8,
                    symmetric=True,
                ),
                is_static_input_scheme=False,
            )
            return CompressedTensorsLinearMethod(self)
        if isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        return None
