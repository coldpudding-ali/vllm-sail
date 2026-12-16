# SPDX-License-Identifier: Apache-2.0
"""Validate Step5 BF16 paged KV insertion through the installed SAIL patch."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize("rotary_dim", [64, 192])
@pytest.mark.parametrize("weight_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "rows,heads,kv_heads",
    [
        (1, 16, 1),
        (4, 16, 1),
        (33, 16, 1),
        (64, 16, 2),
        (129, 8, 2),
        (513, 8, 2),
        (2048, 16, 1),
        (11264, 8, 2),
    ],
)
def test_qknorm_rope_cache(
    monkeypatch, rotary_dim, weight_dtype, rows, heads, kv_heads
):
    import torch
    from vllm import _custom_ops
    from vllm.platforms import current_platform

    import vllm_sail

    sm80 = current_platform.is_device_capability(80)
    if not current_platform.is_ppu() or not (
        sm80 or current_platform.has_device_capability(89)
    ):
        pytest.skip("Requires Zhenwu 810E or M890 PPU")
    monkeypatch.setenv("VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV", "1")
    vllm_sail.register_out_of_tree()
    from vllm_sail.models.step5.ops import qknorm_rope_cache as kernels
    from vllm_sail.patch.performance.step5_qknorm_rope_cache import _original

    kernels.register_ops()
    launches = []
    kernel = kernels._qknorm_rope_cache_kernel

    class RecordLaunch:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid, kwargs["BLOCK_T"], kwargs["num_warps"]))
                return kernel[grid](*args, **kwargs)

            return launch

    if sm80:
        monkeypatch.setattr(kernels, "_qknorm_rope_cache_kernel", RecordLaunch())
    torch.manual_seed(42)
    dtype, device = torch.bfloat16, "cuda"
    dim, page_size = 192, 64
    width = (heads + 2 * kv_heads) * dim
    qkv = torch.randn(rows, width + 32, device=device, dtype=dtype)[:, 8 : 8 + width]
    qkv[0].zero_()
    weights = (
        torch.randn(2, dim, device=device, dtype=getattr(torch, weight_dtype)) * 0.1
    )
    angles = torch.randn(32, rotary_dim // 2, device=device)
    rope = torch.cat((angles.cos(), angles.sin()), dim=1)
    positions = torch.arange(rows, device=device) % 32
    blocks = (rows + page_size - 1) // page_size
    cache = torch.full(
        (blocks, kv_heads, page_size, 2 * dim), -7, device=device, dtype=dtype
    )
    reference_cache = cache.clone()
    slots = torch.randperm(blocks * page_size, device=device)[: rows - 1]
    slots[::5] = -1

    def run(op, pages):
        key, value = pages.transpose(1, 2).split(dim, dim=-1)
        return op(
            qkv,
            weights[0],
            weights[1],
            rope,
            positions,
            slots,
            key,
            value,
            heads,
            kv_heads,
            dim,
            rotary_dim,
            1e-6,
            1.0,
        )

    expected = run(_original, reference_cache)
    actual = run(_custom_ops.fused_qknorm_rope_cache, cache)
    if sm80:
        tile, warps = kernels._sm80_launch_config(rows, rotary_dim)
        assert launches == [
            ((heads + 2 * kv_heads, (rows + tile - 1) // tile), tile, warps)
        ]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0.008, rtol=0.008)
    torch.testing.assert_close(cache, reference_cache, atol=0.008, rtol=0.008)
    untouched = torch.ones(blocks * page_size, device=device, dtype=torch.bool)
    untouched[slots[slots >= 0]] = False
    assert torch.all(
        cache.transpose(1, 2).reshape(-1, kv_heads, 2 * dim)[untouched] == -7
    )
    assert actual[2].untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()

    if rows not in (64, 513):
        return

    # Capture padded slots, then update their contents between replays.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = run(_custom_ops.fused_qknorm_rope_cache, cache)
    for step in (1, 2):
        qkv.add_(step * 0.125)
        positions.add_(step).remainder_(32)
        slots.copy_(torch.roll(slots, step))
        graph.replay()
        expected = run(_original, reference_cache)
        for got, want in zip(replayed, expected, strict=True):
            torch.testing.assert_close(got, want, atol=0.008, rtol=0.008)
        torch.testing.assert_close(cache, reference_cache, atol=0.008, rtol=0.008)

    monkeypatch.setenv("VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV", "0")
    fallback = run(_custom_ops.fused_qknorm_rope_cache, cache)
    for got, want in zip(fallback, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
