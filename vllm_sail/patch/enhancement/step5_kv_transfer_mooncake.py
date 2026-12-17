# SPDX-License-Identifier: Apache-2.0
"""Admit MooncakeConnector to the Step5 DSA KV-transfer whitelist on PPU."""

from vllm_sail.patch.utils import patch

_TARGET = "vllm.models.step5.nvidia.model"
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.models.step5.nvidia.model import (
        _verify_step5_dsa_kv_transfer_compatibility as original,
    )
    from vllm.platforms import current_platform

    @patch(
        _TARGET,
        "_verify_step5_dsa_kv_transfer_compatibility",
        reason=(
            "Allow Store+Mooncake MultiConnector PD on PPU; the sparse summary "
            "pages share the DSA KV group and block IDs, so MooncakeConnector "
            "transfers them like any other page."
        ),
        remove_when="Upstream whitelists MooncakeConnector for Step5 DSA.",
    )
    def _verify_step5_dsa_kv_transfer_compatibility(vllm_config):
        if not current_platform.is_ppu():
            return original(vllm_config)
        config = vllm_config.kv_transfer_config
        if config is None or not config.is_kv_transfer_instance:
            return
        configs = [config]
        if config.kv_connector == "MultiConnector":
            children = config.kv_connector_extra_config["connectors"]
            configs = [KVTransferConfig(**child) for child in children]
        if not all(
            c.kv_connector in ("MooncakeStoreConnector", "LMCacheMPConnector")
            # PPU MODIFICATION: begin
            or c.kv_connector == "MooncakeConnector"
            # PPU MODIFICATION: end
            or (c.kv_connector == "NixlConnector" and c.kv_buffer_device == "cuda")
            for c in configs
        ):
            raise ValueError(
                "Step5 DSA sparse summaries are only transferred by "
                # PPU MODIFICATION: begin
                "MooncakeStoreConnector, LMCacheMPConnector, MooncakeConnector, "
                "or NixlConnector "
                # PPU MODIFICATION: end
                "with CUDA buffers, directly or under a MultiConnector."
            )

    _installed = True
