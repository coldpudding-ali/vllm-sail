# SPDX-License-Identifier: Apache-2.0
"""Device checks for FlashMLA metadata ABI 1; run on a Zhenwu device."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
flash_mla = pytest.importorskip("flash_mla")
api = flash_mla.fused_norm_rope_attn_rope_cast
pytestmark = [pytest.mark.ppu]

from tests.e2e.kernels._reference import (  # noqa: E402
    assert_fused_decode_outputs_equal as assert_outputs_equal,
)
from vllm_sail.models.deepseek_v41.fused_decode_metadata import (  # noqa: E402
    decode_with_cached_metadata,
)


def require_metadata_api():
    if getattr(api, "DECODE_METADATA_ABI", None) != 1:
        pytest.skip("FlashMLA metadata ABI 1 is required")
    if not torch.cuda.is_available():
        pytest.skip("PPU device is required")


def make_inputs(rows=128, heads=64, extra_bytes=528, per_token=True):
    """Finite cache records with exact scales and nonuniform, clamped lengths."""
    require_metadata_api()
    device = "cuda"

    def cache(width):
        result = torch.empty((16, 128, 1, width), dtype=torch.uint8, device=device)
        if width == 528:
            data = torch.randn((16, 128, 1, 512), device=device).to(torch.float8_e4m3fn)
            result[..., :512] = data.view(torch.uint8)
            result[..., 512:] = 127  # UE8M0 exponent for scale 1.
        else:
            result[..., :256] = torch.randint(
                0, 256, (16, 128, 1, 256), dtype=torch.uint8, device=device
            )
            scale = torch.full((16, 128, 1, 32), 0.25, device=device)
            result[..., 256:] = scale.to(torch.float8_e4m3fn).view(torch.uint8)
        return result

    positions = torch.arange(rows, device=device, dtype=torch.int32)
    rope = torch.zeros((rows + 1, 64), device=device)
    rope[:, :32] = 1
    main_lens = (positions * 17 % 150 - 3).contiguous()
    indices = torch.randint(0, 2048, (rows, 128), device=device, dtype=torch.int32)
    indices[:, -1] = -1
    return dict(
        enable_q_norm=False,
        rms_norm_eps=0.0,
        token_positions=positions,
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=rope,
        n_wv_group=heads // 8,
        num_per_channels=4096 if per_token else 32,
        use_tma_aligned_col_major_sf=not per_token,
        round_sf=not per_token,
        use_packed_ue8m0=not per_token,
        q=torch.randn((rows, heads, 512), device=device, dtype=torch.bfloat16),
        k_cache=cache(528).view(torch.float8_e4m3fn),
        indices_in_kvcache=indices,
        sm_scale=512**-0.5,
        d_v=512,
        attn_sink=torch.randn((heads,), device=device),
        topk_length=main_lens,
        extra_k_cache=None if not extra_bytes else cache(extra_bytes),
        extra_indices_in_kvcache=None
        if not extra_bytes
        else torch.randint(0, 2048, (rows, 512), device=device, dtype=torch.int32),
        extra_topk_length=None if not extra_bytes else (positions * 31 % 540 - 5),
    )


@pytest.mark.parametrize(
    "rows,heads,extra_bytes,per_token",
    [
        (8, 8, 0, False),
        (8, 8, 288, True),
        (40, 64, 528, False),
        (128, 64, 528, True),
        (512, 64, 528, True),
    ],
)
def test_reused_schedule_matches_uncached_with_different_q(
    rows, heads, extra_bytes, per_token
):
    kwargs = make_inputs(rows, heads, extra_bytes, per_token)
    first, metadata = api.decode(**kwargs, return_metadata=True)
    assert metadata is not None
    assert_outputs_equal(first, api.decode(**kwargs))
    kwargs["q"].mul_(0.75)
    reused, _ = api.decode(**kwargs, metadata=metadata, return_metadata=True)
    assert_outputs_equal(reused, api.decode(**kwargs))


def test_fresh_forward_and_graph_replay_rebuild_dynamic_lengths():
    kwargs = make_inputs()
    ctx = SimpleNamespace(additional_kwargs={})

    def forward():
        outputs = []
        for layer in range(3):
            outputs.append(
                decode_with_cached_metadata(api, ctx, layer, (2, 2), **kwargs)
            )
        return outputs

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = forward()
    for length in (0, 17, 128, 300):
        kwargs["topk_length"].fill_(length)
        kwargs["extra_topk_length"].fill_(512 - length)
        kwargs["q"].mul_(0.875)
        expected = api.decode(**kwargs)
        graph.replay()
        torch.cuda.synchronize()
        for output in captured:
            assert_outputs_equal(output, expected)
        for output in forward():
            assert_outputs_equal(output, expected)


def test_direct_kernel_does_not_return_an_unused_schedule():
    kwargs = make_inputs(rows=8, heads=8)
    _, previous = api.decode(**kwargs, return_metadata=True)
    assert previous is not None
    kwargs.update(topk_length=None, extra_topk_length=None)
    outputs, metadata = api.decode(**kwargs, return_metadata=True)
    assert metadata is None
    reused, metadata = api.decode(**kwargs, metadata=previous, return_metadata=True)
    assert metadata is None
    assert_outputs_equal(outputs, reused)
    assert_outputs_equal(outputs, api.decode(**kwargs))
    with pytest.raises(RuntimeError, match="scheduler metadata and num_splits"):
        api.decode(**kwargs, metadata=previous[:1], return_metadata=True)


def test_independent_capture_ids_have_independent_schedules():
    kwargs = make_inputs(rows=40)
    ctx = SimpleNamespace(additional_kwargs={})
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs, results, contexts = [], [], []
    for layer, stream in enumerate(streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            api.decode(**kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            contexts.append(api.metadata_context(kwargs["q"]))
            results.append(
                decode_with_cached_metadata(api, ctx, layer, (2, 2), **kwargs)
            )
        graphs.append(graph)
    assert contexts[0][3] != contexts[1][3]
    kwargs["topk_length"].fill_(1)
    kwargs["extra_topk_length"].fill_(2)
    expected = api.decode(**kwargs)
    # Replay the second graph alone: it must not need the first graph's schedule.
    graphs[1].replay()
    torch.cuda.synchronize()
    assert_outputs_equal(results[1], expected)
