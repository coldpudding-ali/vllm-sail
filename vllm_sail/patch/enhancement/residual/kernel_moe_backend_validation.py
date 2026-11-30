# SPDX-License-Identifier: Apache-2.0
"""Accept names whose PPU experts depend on quantization and activation layout."""

from vllm_sail.patch.utils import patch

_MODULE = "vllm.config.kernel"
PPU_MOE_BACKENDS = ("ppu_deep_gemm", "ppu_acext", "ppu_deep_gemm_w4a16", "ppu_deep_gemm_w4a8")
REASON = "PPU selects different expert classes for the same name across quantization and activation formats; the platform registry maps each name to one class."
REMOVE_WHEN = "The MoE platform registry can select experts per quantization and activation format."
METADATA = (("vllm.config.kernel.validate_moe_backend", REASON, REMOVE_WHEN),)
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return

    import sys

    from vllm.config import kernel
    from vllm.platforms import current_platform

    original = kernel.validate_moe_backend

    @patch(_MODULE, "validate_moe_backend", reason=REASON, remove_when=REMOVE_WHEN)
    def validate_moe_backend(moe_backend: str) -> None:
        if moe_backend in PPU_MOE_BACKENDS and current_platform.is_ppu():
            return
        original(moe_backend)

    draft = sys.modules.get("vllm.config.speculative")
    if getattr(draft, "validate_moe_backend", None) is original:
        patch("vllm.config.speculative", "validate_moe_backend", reason=REASON, remove_when=REMOVE_WHEN)(validate_moe_backend)
    _installed = True
