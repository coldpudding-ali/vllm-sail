# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("native_ihc", [False, True])
def test_schema_only_prefill_ops_and_native_ihc_dispatch(
    modules, monkeypatch, preload, native_ihc
):
    import vllm_sail

    platform = SimpleNamespace(ppu=True)
    calls: list[tuple[str, tuple]] = []

    modules(
        "vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: platform.ppu)
    )
    provider = modules(
        "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv",
        gdn_prefill_conv_supported=lambda x, w, state, k, v: k == v == 128,
    )

    def _upstream_ihc_boundary(*args):
        calls.append(("upstream", args))
        return ("upstream_res", "upstream_hidden", "upstream_post", None)

    def _ppu_ihc_boundary(*args):
        calls.append(("ppu", args))
        return ("ppu_res", "ppu_hidden", "ppu_post", None)

    custom = modules(
        "vllm._custom_ops",
        hy_v4_ihc_boundary_supported=lambda mult, size: (
            mult == 4 and size % 64 == 0 and size <= 8192
        ),
        hy_v4_ihc_boundary=_upstream_ihc_boundary,
    )
    sail_ops = modules(
        "vllm_sail._custom_ops",
        ensure_hy_v4_ihc_ops_initialized=lambda: native_ihc,
        hy_v4_ihc_boundary_supported=lambda mult, size, *, fp8_out: (
            native_ihc
            and mult == 4
            and 0 < size <= 8192
            and size % (512 if fp8_out else 64) == 0
        ),
        hy_v4_ihc_boundary=_ppu_ihc_boundary,
    )
    monkeypatch.setattr(vllm_sail, "_custom_ops", sail_ops, raising=False)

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

    dummy_args = (
        "res",
        "x",
        "post",
        "w",
        "scale",
        "base",
        "nw",
        2.0,
        1e-6,
        1e-5,
        1e-5,
        False,
        False,
    )

    for ppu in (True, False):
        platform.ppu = ppu
        assert provider.gdn_prefill_conv_supported(None, None, None, 128, 128) is (
            not ppu
        )
        assert not provider.gdn_prefill_conv_supported(None, None, None, 64, 128)

        expected_ihc = native_ihc if ppu else True
        assert custom.hy_v4_ihc_boundary_supported(4, 2048) is expected_ihc
        assert custom.hy_v4_ihc_boundary_supported(4, 2816) is expected_ihc
        assert custom.hy_v4_ihc_boundary_supported(4, 6144) is expected_ihc
        assert not custom.hy_v4_ihc_boundary_supported(4, 2816, fp8_out=True)
        assert (
            custom.hy_v4_ihc_boundary_supported(4, 6144, fp8_out=True) is expected_ihc
        )
        assert not custom.hy_v4_ihc_boundary_supported(2, 2048)
        assert not custom.hy_v4_ihc_boundary_supported(4, 2050)
        assert not custom.hy_v4_ihc_boundary_supported(4, 8256)

        calls.clear()
        out = custom.hy_v4_ihc_boundary(*dummy_args)
        if ppu and native_ihc:
            assert out[0] == "ppu_res"
            assert calls == [("ppu", dummy_args)]
        else:
            assert out[0] == "upstream_res"
            assert calls == [("upstream", dummy_args)]
