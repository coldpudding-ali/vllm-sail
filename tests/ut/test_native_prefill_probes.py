# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch


@pytest.mark.parametrize("preload", [False, True])
def test_schema_only_prefill_ops_preserve_upstream_fallback(modules, preload):
    platform = SimpleNamespace(ppu=True)
    modules(
        "vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: platform.ppu)
    )
    provider = modules(
        "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv",
        gdn_prefill_conv_supported=lambda x, w, state, k, v: k == v == 128,
    )
    custom = modules(
        "vllm._custom_ops", hy_v4_ihc_boundary_supported=lambda mult, size: mult == 4
    )
    path = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    if preload:
        consumer = modules(
            path, gdn_prefill_conv_supported=provider.gdn_prefill_conv_supported
        )
    load_patch("vllm_sail/patch/enhancement/native_prefill_probes.py")
    if not preload:
        consumer = modules(
            path, gdn_prefill_conv_supported=provider.gdn_prefill_conv_supported
        )

    assert consumer.gdn_prefill_conv_supported is provider.gdn_prefill_conv_supported
    for ppu in (True, False):
        platform.ppu = ppu
        assert provider.gdn_prefill_conv_supported(None, None, None, 128, 128) is (
            not ppu
        )
        assert custom.hy_v4_ihc_boundary_supported(4, 2048) is (not ppu)
        assert not provider.gdn_prefill_conv_supported(None, None, None, 64, 128)
        assert not custom.hy_v4_ihc_boundary_supported(2, 2048)
