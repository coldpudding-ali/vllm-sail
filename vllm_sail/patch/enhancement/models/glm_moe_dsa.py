# SPDX-License-Identifier: Apache-2.0
"""Select MegaMoE at the GLM DSA main and draft model's local factory."""

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.models import deepseek_v2
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_original = deepseek_v2.FusedMoEFactory


def _glm_dsa_config(vllm_config):
    if (
        vllm_config is None
        or vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe"
    ):
        return None
    config = vllm_config.model_config.hf_text_config
    if config.model_type == "glm_moe_dsa":
        return config
    # vLLM rewrites both GLM DSA and DeepSeek V3.2 to deepseek_mtp.
    # Check the target to avoid changing any DeepSeek draft.
    if config.model_type == "deepseek_mtp":
        target = getattr(vllm_config.speculative_config, "target_model_config", None)
        if target is not None and target.hf_text_config.model_type == "glm_moe_dsa":
            return config
    return None


@patch(
    "vllm.model_executor.models.deepseek_v2",
    "FusedMoEFactory",
    reason="GLM DSA main and MTP layers use the legacy factory with no native MegaMoE branch.",
    remove_when="GLM DSA can select a platform MegaMoE runner in vLLM.",
)
def glm_moe_factory(*args, **kwargs):
    # PPU MODIFICATION: begin
    if current_platform.is_ppu():
        vllm_config = get_current_vllm_config_or_none()
        config = _glm_dsa_config(vllm_config)
        if config is not None:
            from vllm_sail.models.glm_moe_dsa import GlmDsaMegaMoE

            return GlmDsaMegaMoE(vllm_config, config, *args, **kwargs)
    # PPU MODIFICATION: end
    return _original(*args, **kwargs)
