# SPDX-License-Identifier: Apache-2.0
"""Check both V4.1 paged-cache records through the installed PPU dispatch."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.cap80
def test_int8_flashmla_startup_capabilities():
    """Verify INT8 startup probes and caching on real 810E hardware, without skips."""
    import os

    import torch
    from flash_mla import fused_norm_rope_attn_rope_cast as api

    from vllm_sail.models.deepseek_v41 import flash_mla_mega_attn as mega

    mega._probe_int8_flashmla.cache_clear()
    args = (api.prefill, api.decode, torch.cuda.current_device(), os.getpid())
    ok, report = mega._probe_int8_flashmla(*args)
    assert ok, report
    assert mega._probe_int8_flashmla(*args) == (ok, report)
    assert mega._probe_int8_flashmla.cache_info().hits == 1

    # Rebind the early-imported gather; prefill tests verify numerics.
    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.models.deepseek_v41.common import ops

    assert mega.dequantize_and_gather_k_cache is ops.dequantize_and_gather_k_cache


@pytest.mark.parametrize("record_bytes", [528, 584])
@pytest.mark.parametrize("tail_only", [False, True])
@pytest.mark.parametrize("graph_replay", [False, True])
def test_cache_gather_after_preloaded_module(record_bytes, tail_only, graph_replay):
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v41.common.ops import cache_utils

    import vllm_sail

    # Reproduce model-module import before the general plugin patches the probe.
    vllm_sail.register_out_of_tree()
    assert not cache_utils.has_cutedsl()

    blocks, block_size, offset = 4, 64, 3
    mxfp8 = record_bytes == 528
    fp8_dim, group_size = (512, 32) if mxfp8 else (448, 64)
    scale_dim, data_bytes = (16, 512) if mxfp8 else (8, 576)
    values = torch.arange(blocks * block_size * fp8_dim).reshape(
        blocks, block_size, fp8_dim
    )
    quantized = ((values % 31 - 15).float() / 4).to(torch.float8_e4m3fn)
    encoded = (
        torch.arange(blocks * block_size * scale_dim)
        .reshape(blocks, block_size, scale_dim)
        .remainder(7)
        .add(124)
        .to(torch.uint8)
    )
    scales = torch.exp2(encoded[..., : fp8_dim // group_size].float() - 127)
    reference = torch.zeros(blocks, block_size, 512, dtype=torch.bfloat16)
    reference[..., :fp8_dim] = quantized.float() * scales.repeat_interleave(
        group_size, dim=-1
    )
    data = torch.empty(blocks, block_size, data_bytes, dtype=torch.uint8)
    data[..., :fp8_dim] = quantized.view(torch.uint8)
    if not mxfp8:
        rope = (
            torch.arange(blocks * block_size * 64)
            .reshape(blocks, block_size, 64)
            .remainder(113)
            .float()
            .div(32)
            .to(torch.bfloat16)
        )
        data[..., fp8_dim:] = rope.view(torch.uint8)
        reference[..., fp8_dim:] = rope
    # 528B MXFP8 interleaves per token; only 584B V4 stores a full data page followed by a full scale page.
    packed = (
        torch.cat((data, encoded), dim=-1)
        if mxfp8
        else torch.cat((data.flatten(1), encoded.flatten(1)), dim=1)
    )
    cache = packed.reshape(blocks, block_size, record_bytes).cuda()
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32)
    seq_lens = torch.tensor([70, 93], dtype=torch.int32)
    lengths = torch.tensor([11, 68], dtype=torch.int32) if tail_only else seq_lens

    def expected_for(values):
        expected = torch.full((2, 100, 512), -77, dtype=torch.bfloat16)
        for request in range(2):
            count = int(lengths[request])
            positions = torch.arange(
                int(seq_lens[request]) - count, int(seq_lens[request])
            )
            expected[request, offset : offset + count] = values[
                table[request, positions // block_size].long(), positions % block_size
            ]
        return expected

    expected = expected_for(reference)
    # Nontrivial request/token strides, with untouched output sentinels.
    storage = torch.full((2, 200, 512), -77, dtype=torch.bfloat16, device="cuda")
    actual = storage[:, ::2]
    seq_lens_gpu = seq_lens.cuda()
    lengths_gpu = lengths.cuda() if tail_only else None
    table_gpu = table.cuda()

    def gather():
        cache_utils.dequantize_and_gather_k_cache(
            actual,
            cache,
            seq_lens_gpu,
            lengths_gpu,
            table_gpu,
            block_size,
            offset,
        )

    # No INT8 weight config: verify only software decoding of existing FP8/MXFP8 caches.
    with set_current_vllm_config(VllmConfig()):
        if graph_replay:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                gather()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gather()
            graph.replay()
        else:
            gather()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert (storage[:, 1::2] == -77).all()
        if graph_replay:
            # Change cache data at the same device address to detect stale replay inputs.
            cache.copy_(packed.flip(0).reshape_as(cache))
            graph.replay()
            torch.testing.assert_close(
                actual.cpu(), expected_for(reference.flip(0)), rtol=0, atol=0
            )
            assert (storage[:, 1::2] == -77).all()


def _integer_record_reference(torch, values, int4):
    """Independent PyTorch byte reference without calling the writer or stage under test."""
    tiles = values.reshape(-1, 16 if int4 else 32)
    amax = tiles.abs().amax(-1).clamp_min(1e-4)
    if int4:
        wanted = (amax / 7).clamp(1 / 512, 448)
        encoded = wanted.to(torch.float8_e4m3fn).view(torch.uint8)
        below = encoded.view(torch.float8_e4m3fn).float() < wanted
        encoded = (encoded.int() + below.int()).to(torch.uint8)
        scale = encoded.view(torch.float8_e4m3fn).float()
        q = (tiles / scale[:, None]).clamp(-7, 7).round().int().flatten()
        data = ((q[0::2] & 15) | ((q[1::2] & 15) << 4)).to(torch.uint8)
    else:
        exponent = (amax / 127).log2().ceil().clamp(-126, 127)
        q = (tiles * torch.exp2(-exponent[:, None])).clamp(-127, 127).round()
        data = q.flatten().to(torch.int8).view(torch.uint8)
        encoded = (exponent + 127).to(torch.uint8)
    return torch.cat((data, encoded)).view(torch.int8)


@pytest.mark.cap80
@pytest.mark.parametrize("int4", [False, True])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("graph_replay", [False, True])
def test_direct_integer_kv_writer(int4, ratio, graph_replay):
    import torch

    from vllm_sail.models.deepseek_v41.ops.latent_store import rope_quant_insert_int

    torch.manual_seed(2301)
    block, width = (64, 288) if int4 else (128, 528)
    storage = torch.full((4, block * width + 32), -91, dtype=torch.int8, device="cuda")
    cache = torch.as_strided(storage, (4, block, width), (storage.stride(0), width, 1))
    latent = torch.randn(12, 512, dtype=torch.bfloat16, device="cuda")
    latent[0].zero_()
    slots = torch.tensor(
        [
            0,
            block - 1,
            block,
            block + 2,
            2 * block + 9,
            3 * block + 4,
            3 * block + 7,
            2 * block + 1,
            -1,
            4 * block,
            3,
            7,
        ],
        dtype=torch.int64,
        device="cuda",
    )
    positions = torch.arange(12, dtype=torch.int64, device="cuda")
    positions[-1] = -1
    angles = torch.randn(32, 32)
    cos_sin_cpu = torch.cat((angles.cos(), angles.sin()), -1)
    cos_sin = cos_sin_cpu.cuda()
    expected = storage.cpu().clone()

    def write():
        rope_quant_insert_int(
            latent, positions, cos_sin, cache, slots, ratio, int4=int4
        )

    def check():
        x, pos, slot = latent.cpu().float(), positions.cpu(), slots.cpu()
        for row in range(len(slot)):
            p, dst = int(pos[row]), int(slot[row])
            if dst < 0 or dst >= 4 * block or p < 0 or (p + 1) % ratio:
                continue
            values = x[row].clone()
            c, s = cos_sin_cpu[p // ratio * ratio].chunk(2)
            even, odd = values[448::2].clone(), values[449::2].clone()
            values[448::2], values[449::2] = even * c - odd * s, odd * c + even * s
            record = _integer_record_reference(torch, values, int4)
            begin = dst % block * width
            expected[dst // block, begin : begin + width] = record
        torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)

    if graph_replay:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            write()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write()
        graph.replay()
    else:
        write()
    check()
    latent.copy_(torch.randn_like(latent))
    if graph_replay:
        graph.replay()
    else:
        write()
    check()
    with pytest.raises(ValueError, match="explicit INT8"):
        rope_quant_insert_int(
            latent, positions, cos_sin, cache.view(torch.uint8), slots, ratio, int4=int4
        )
    with pytest.raises(ValueError, match="exceed input length"):
        rope_quant_insert_int(
            latent[:1], positions, cos_sin, cache, slots, ratio, int4=int4
        )


@pytest.mark.cap80
@pytest.mark.parametrize("lengths_present", [False, True])
@pytest.mark.parametrize("short_topk", [False, True])
def test_direct_integer_indices_keep_physical_addresses(lengths_present, short_topk):
    import torch

    from vllm_sail.models.deepseek_v41.ops.latent_store import (
        mask_int_kv_packed_indices,
    )

    torch.manual_seed(2302)
    queries, main_rows, extra_rows = 24, 384, 2048
    main_topk, extra_topk = (64, 256) if short_topk else (128, 512)
    main = torch.randint(
        -8, main_rows + 8, (queries * 2, main_topk), device="cuda", dtype=torch.int32
    )[::2]
    extra = torch.randint(
        -8, extra_rows + 8, (queries * 2, extra_topk), device="cuda", dtype=torch.int32
    )[::2]
    lengths = (
        torch.arange(queries, device="cuda", dtype=torch.int32) * 11 - 3
        if lengths_present
        else None
    )
    out = (
        torch.empty(queries, 128, device="cuda", dtype=torch.int32),
        torch.empty(queries, 512, device="cuda", dtype=torch.int32),
    )

    def mask():
        mask_int_kv_packed_indices(
            main,
            lengths,
            extra,
            lengths,
            main_rows=main_rows,
            extra_rows=extra_rows,
            out=out,
        )

    def check():
        for ids, dest, rows in ((main, out[0], main_rows), (extra, out[1], extra_rows)):
            cpu = ids.cpu()
            valid = (cpu >= 0) & (cpu < rows)
            if lengths is not None:
                valid &= torch.arange(cpu.shape[1])[None, :] < lengths.cpu()[:, None]
            expected = torch.full(dest.shape, -1, dtype=torch.int32)
            expected[:, : cpu.shape[1]] = torch.where(valid, cpu, -1)
            torch.testing.assert_close(dest.cpu(), expected, rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mask()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mask()
    graph.replay()
    check()
    main.add_(17)
    extra.sub_(13)
    graph.replay()
    check()
    with pytest.raises(ValueError, match="truncation is forbidden"):
        mask_int_kv_packed_indices(
            torch.zeros(queries, 129, device="cuda", dtype=torch.int32),
            None,
            extra,
            lengths,
            main_rows=main_rows,
            extra_rows=extra_rows,
            out=out,
        )


def _integer_cache_dequant_reference(torch, cache):
    raw = cache.cpu().contiguous().view(torch.uint8)
    if raw.shape[-1] == 288:
        packed = raw[..., :256].int()
        nibbles = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        values = torch.where(nibbles < 8, nibbles, nibbles - 16).float()
        scales = raw[..., 256:].contiguous().view(torch.float8_e4m3fn).float()
        group = 16
    else:
        values = raw[..., :512].contiguous().view(torch.int8).float()
        scales = torch.exp2(raw[..., 512:].float() - 127)
        group = 32
    return (values * scales.repeat_interleave(group, -1)).to(torch.bfloat16)


@pytest.mark.cap80
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("graph_replay", [False, True])
def test_direct_integer_bind_writer_gather_graph(ratio, graph_replay):
    import torch
    from vllm.models.deepseek_v41.common.ops import cache_utils

    import vllm_sail
    from vllm_sail.models.deepseek_v41.ops import latent_store as ops

    vllm_sail.register_out_of_tree()
    width, block, pages = (288 if ratio == 2 else 528), 32, 4
    stride = block * width + 64
    storage = torch.full((pages * stride + 64,), 165, dtype=torch.uint8, device="cuda")
    raw = torch.as_strided(
        storage, (pages, 1, block, width), (stride, block * width, width, 1), 32
    )
    cache = ops.int_kv_cache_view(raw, width)
    shared = ops.int_kv_cache_view(raw, width)
    assert cache.data_ptr() == shared.data_ptr() == raw.data_ptr()
    assert cache.storage_offset() == 32 and cache.stride(0) == stride
    latent = torch.randn(12, 512, dtype=torch.bfloat16, device="cuda")
    # Set UE8M0 above 127 to verify that signed scale bytes still decode as unsigned.
    latent.mul_(1024)
    positions = torch.arange(12, dtype=torch.int64, device="cuda") * max(ratio, 1)
    positions.add_(max(ratio, 1) - 1)
    slots = torch.tensor(
        [0, 31, 32, 35, 64, 67, 96, 99, -1, 128, 1, 4], dtype=torch.int64, device="cuda"
    )
    angles = torch.randn(64, 32, device="cuda")
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1)
    seq = torch.tensor([5, 4], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    table = torch.tensor([[0, 2], [3, 1]], dtype=torch.int32, device="cuda")
    output_storage = torch.full((2, 24, 512), -77, dtype=torch.bfloat16, device="cuda")
    out = output_storage[:, ::2]

    def run():
        ops.rope_quant_insert(latent, positions, cos_sin, cache, slots, max(ratio, 1))
        cache_utils.dequantize_and_gather_k_cache(
            out, shared, seq, lengths, table, block, 2
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    if graph_replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    expected_bytes = storage.cpu().clone()
    for replay in range(3):
        if replay:
            latent.neg_()
            positions.add_(max(ratio, 1))
            slots.copy_(
                torch.tensor(
                    [1, 30, 33, 34, 65, 66, 97, 98, -1, 129, 0, 3],
                    dtype=torch.int64,
                    device="cuda",
                )
            )
            lengths.copy_(torch.tensor([5, 2], dtype=torch.int32, device="cuda"))
            seq.copy_(torch.tensor([5, 3], dtype=torch.int32, device="cuda"))
        if graph_replay:
            graph.replay()
        else:
            run()
        x, pos, destinations = latent.cpu().float(), positions.cpu(), slots.cpu()
        cs = cos_sin.cpu()
        for row, dst in enumerate(destinations.tolist()):
            if dst < 0 or dst >= pages * block:
                continue
            p = int(pos[row]) // max(ratio, 1) * max(ratio, 1)
            values = x[row].clone()
            c, s = cs[p].chunk(2)
            even, odd = values[448::2].clone(), values[449::2].clone()
            values[448::2] = even * c - odd * s
            values[449::2] = odd * c + even * s
            begin = 32 + dst // block * stride + dst % block * width
            expected_bytes[begin : begin + width] = _integer_record_reference(
                torch, values, ratio == 2
            ).view(torch.uint8)
        torch.testing.assert_close(storage.cpu(), expected_bytes, rtol=0, atol=0)
        reference = _integer_cache_dequant_reference(torch, cache)
        expected_out = out.cpu().clone()
        for request in range(2):
            n, count = int(seq[request]), int(lengths[request])
            for i in range(count):
                p = n - count + i
                expected_out[request, 2 + i] = reference[
                    int(table[request, p // block]), p % block
                ]
        torch.testing.assert_close(out.cpu(), expected_out, rtol=0, atol=0)
        assert (output_storage[:, 1::2] == -77).all()
    with pytest.raises(ValueError, match="binding"):
        ops.int_kv_cache_view(raw[..., 1:], width)


@pytest.mark.cap80
@pytest.mark.parametrize("int4", [False, True])
@pytest.mark.parametrize("tail_only", [False, True])
def test_direct_integer_gather_dynamic_layout_reuses_kernel(int4, tail_only):
    import torch

    from vllm_sail.models.deepseek_v41.ops import cache_gather as gather

    torch.manual_seed(2305)
    width, block, pages = (288 if int4 else 528), 32, 4
    stride = block * width + 64
    storage = torch.full((pages * stride + 64,), -91, dtype=torch.int8, device="cuda")
    cache = torch.as_strided(storage, (pages, block, width), (stride, width, 1), 32)
    cache.copy_(torch.randint(-128, 128, cache.shape, dtype=torch.int8, device="cuda"))
    if int4:
        cache[..., 256:] = torch.full_like(cache[..., 256:], 56)
    else:
        cache[..., 512:] = torch.randint(
            125, 130, (pages, block, 16), device="cuda", dtype=torch.int32
        ).to(torch.int8)
    seq = torch.tensor([70, 100, 160], dtype=torch.int32, device="cuda")
    lengths = (
        torch.tensor([55, 90, 100], dtype=torch.int32, device="cuda")
        if tail_only
        else None
    )
    table_storage = torch.tensor(
        [[2, 0, -1, 0, 0], [3, 1, pages, 0, 0], [0, 2, 1, 0, 0]],
        dtype=torch.int32,
        device="cuda",
    )
    table = table_storage[:, :3]
    kernel = gather._gather_int_sm80_kernel
    device = torch.cuda.current_device()
    variants = None
    for rows, step, offset in [
        (97, 1, 0),
        (31, 2, 1),
        (53, 3, 7),
        (37, 1, 16),
        (9, 2, 9),
    ]:
        output = torch.full(
            (3, (rows + 11) * step, 512), -77, dtype=torch.bfloat16, device="cuda"
        )
        out = output[:, : rows * step : step]

        def run(out=out, offset=offset):
            gather._gather_int_sm80_op(out, cache, seq, lengths, table, block, offset)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        # Inspect the actual JIT device cache; warning counts do not measure compiled variants.
        current = len(kernel.device_caches[device][0])
        if variants is None:
            variants = current
        assert current == variants
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for replay in range(2):
            if replay:
                cache[..., : 256 if int4 else 512].bitwise_xor_(1)
                seq.sub_(1)
            # Reset sentinels outside capture; shortening sequences does not automatically clear unwritten regions.
            output.fill_(-77)
            graph.replay()
            reference = _integer_cache_dequant_reference(torch, cache)
            expected = torch.full_like(output.cpu(), -77)
            seq_cpu, table_cpu = seq.cpu(), table.cpu()
            for request in range(3):
                n = int(seq_cpu[request])
                count = int(lengths[request]) if lengths is not None else n
                start = n - count
                for i in range(min(max(count, 0), rows - offset)):
                    pos = start + i
                    value = torch.zeros(512, dtype=torch.bfloat16)
                    if 0 <= pos < table.shape[1] * block:
                        page = int(table_cpu[request, pos // block])
                        if 0 <= page < pages:
                            value = reference[page, pos % block]
                    expected[request, (offset + i) * step] = value
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            assert len(kernel.device_caches[device][0]) == variants


@pytest.mark.cap80
@pytest.mark.parametrize("queries", [1, 16, 19, 20, 36, 42])
def test_direct_integer_generic_metadata_keeps_full_width(queries):
    import torch

    from vllm_sail.models.deepseek_v41.ops.latent_store import mask_int_kv_indices

    ids = torch.randint(-9, 4100, (queries * 2, 777), device="cuda", dtype=torch.int32)[
        ::2
    ]
    lengths = torch.arange(queries, device="cuda", dtype=torch.int32) * 49 - 1
    output = None

    def run():
        nonlocal output
        output = mask_int_kv_indices(ids, lengths, 4096)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        graph.replay()
        cpu = ids.cpu()
        valid = (
            (cpu >= 0)
            & (cpu < 4096)
            & (torch.arange(777)[None] < lengths.cpu()[:, None])
        )
        torch.testing.assert_close(
            output.cpu(), torch.where(valid, cpu, -1), rtol=0, atol=0
        )
        ids.add_(1)
        lengths.add_(17)


@pytest.mark.cap80
@pytest.mark.parametrize("queries", [1, 16, 19, 20, 36, 42])
@pytest.mark.parametrize(
    "layout", ["swa_only", "ratio1_padded", "ratio2_packed", "ratio2_wide"]
)
def test_direct_integer_decode_framework_reference(queries, layout, monkeypatch):
    import types

    import torch

    from vllm_sail.models.deepseek_v41 import flash_mla_mega_attn as mega
    from vllm_sail.models.deepseek_v41.ops import latent_store as ops

    torch.manual_seed(2304)
    packed = layout == "ratio2_packed"
    ratio = 0 if layout == "swa_only" else (1 if layout == "ratio1_padded" else 2)
    main_block, extra_block = (128, 64) if packed else (32, 32)
    main_pages, extra_pages = 4, 16
    extra_width = 288 if ratio == 2 else 528

    def cache(pages, block, width):
        stride = block * width + (0 if packed else 64)
        storage = torch.zeros(pages * stride + 64, dtype=torch.uint8, device="cuda")
        raw = torch.as_strided(
            storage, (pages, 1, block, width), (stride, block * width, width, 1), 32
        )
        return ops.int_kv_cache_view(raw, width), storage

    main, main_storage = cache(main_pages, main_block, 528)
    extra, extra_storage = cache(extra_pages, extra_block, extra_width)
    main_rows, extra_rows = main_pages * main_block, extra_pages * extra_block
    angles = torch.randn(128, 32, device="cuda")
    cs = torch.cat((angles.cos(), angles.sin()), -1)
    for tensor, rows, compress in (
        (main, main_rows, 1),
        (extra, extra_rows, max(ratio, 1)),
    ):
        latent = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda")
        slots = torch.arange(rows, dtype=torch.int64, device="cuda")
        positions = slots.remainder(32) * compress + compress - 1
        ops.rope_quant_insert(latent, positions, cs, tensor, slots, compress)
    main_before, extra_before = main_storage.clone(), extra_storage.clone()
    q_raw = torch.randn(queries, 64, 512, dtype=torch.bfloat16, device="cuda") / 4
    q = (
        q_raw.reshape(queries, 64, 32, 16)
        .transpose(1, 2)
        .contiguous()
        .reshape(queries, 64, 512)
    )
    positions = torch.arange(queries, dtype=torch.int32, device="cuda") + 32
    main_ids = torch.randint(
        -3, main_rows + 3, (queries, 128), dtype=torch.int32, device="cuda"
    )
    topk = 520 if layout == "ratio2_wide" else 512
    extra_ids = torch.randint(
        -3, extra_rows + 3, (queries, topk), dtype=torch.int32, device="cuda"
    )
    lengths = torch.arange(queries, dtype=torch.int32, device="cuda") * 13 % 129
    extra_lengths = (
        torch.arange(queries, dtype=torch.int32, device="cuda") * 43 % (topk + 1)
    )
    sink = torch.randn(64, device="cuda")
    cls = mega.PPUDeepseekV4MegaAttnAttention
    layer = types.SimpleNamespace(
        _direct_int_kv=True,
        n_wv_group=8,
        scale=512**-0.5,
        attn_sink=sink,
        rotary_emb=types.SimpleNamespace(cos_sin_cache=cs),
        swa_cache_layer=types.SimpleNamespace(kv_cache=main),
        _use_int8_wo_a=lambda: True,
        _decode_compressed_kv_and_topk=lambda *a: (
            (extra.unsqueeze(-2), extra_ids, extra_lengths)
            if ratio
            else (None, None, None)
        ),
    )
    for name in (
        "_fused_output_args",
        "_store_attn_output",
        "_forward_decode_direct_int",
    ):
        setattr(layer, name, types.MethodType(getattr(cls, name), layer))
    out = types.SimpleNamespace(
        data=torch.empty(queries, 8, 4096, dtype=torch.int8, device="cuda"),
        scale=torch.empty(queries, 8, 1, dtype=torch.float32, device="cuda"),
    )
    metadata = types.SimpleNamespace(
        decode_swa_indices=main_ids, decode_swa_lens=lengths
    )
    latest = []
    original_call = mega._call_fused

    def call(*args, **kwargs):
        result = original_call(*args, **kwargs)
        latest[:] = [result]
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "direct Decode must not call staging or legacy FP writers/views"
        )

    monkeypatch.setattr(mega, "_call_fused", call)
    monkeypatch.setattr(mega, "_mxfp8_kv_view", forbidden)
    assert not hasattr(ops, "stage_int_kv_packed")
    monkeypatch.setattr(ops, "rope_quant_insert_mxfp8", forbidden)

    def run():
        cls._forward_decode_mega(layer, q, positions, None, metadata, out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    def rotate(x, inverse=False):
        y = x.float().clone()
        c, s = cs.cpu()[positions.cpu().long()].chunk(2, -1)
        c, s = c[:, None], s[:, None]
        if inverse:
            s = -s
        even, odd = y[..., 448::2].clone(), y[..., 449::2].clone()
        y[..., 448::2] = even * c - odd * s
        y[..., 449::2] = odd * c + even * s
        return y

    for replay in range(2):
        if replay:
            lengths.add_(17).remainder_(129)
            extra_lengths.add_(31).remainder_(topk + 1)
            positions.add_(1)
            main_ids.add_(3)
            extra_ids.sub_(2)
        graph.replay()
        kvs, masks = [], []
        caches = [(main, main_ids, lengths)]
        if ratio:
            caches.append((extra, extra_ids, extra_lengths))
        for tensor, ids, lens in caches:
            ids_cpu = ids.cpu()
            values = (
                _integer_cache_dequant_reference(torch, tensor).reshape(-1, 512).float()
            )
            valid = (ids_cpu >= 0) & (ids_cpu < len(values))
            valid &= torch.arange(ids.shape[1])[None] < lens.cpu()[:, None]
            kvs.append(values[ids_cpu.clamp(0, len(values) - 1)])
            masks.append(valid)
        kv, mask = torch.cat(kvs, 1), torch.cat(masks, 1)
        qr = rotate(q_raw.cpu()).to(torch.bfloat16).float()
        scores = torch.bmm(qr, kv.transpose(1, 2)) * layer.scale
        scores.masked_fill_(~mask[:, None], -float("inf"))
        logits = torch.cat(
            (scores, sink.cpu()[None, :, None].expand(queries, -1, -1)), -1
        )
        probs = torch.softmax(logits, -1)[..., :-1].to(torch.bfloat16).float()
        reference = rotate(torch.bmm(probs, kv), inverse=True)
        actual = (out.data.cpu().float() * out.scale.cpu()).reshape(
            queries, 8, 16, 8, 32
        )
        actual = actual.transpose(2, 3).reshape(queries, 64, 512)
        error = (actual - reference).norm() / reference.norm().clamp_min(1e-12)
        assert float(error) < 0.025, (layout, queries, float(error))
        reference_lse = torch.logsumexp(scores, -1)
        reference_lse[~mask.any(-1)] = float("inf")
        torch.testing.assert_close(
            latest[0][2].cpu(), reference_lse, rtol=1e-3, atol=1e-3
        )
        assert torch.equal(main_storage, main_before)
        assert torch.equal(extra_storage, extra_before)
    # Empty queries must not enter metadata processing or FlashMLA.
    latest.clear()
    cls._forward_decode_mega(layer, q[:0], positions[:0], None, metadata, out)
    assert not latest


@pytest.mark.cap80
@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("strided_fp32", [False, True])
@pytest.mark.parametrize(
    "kv_rows,slot_rows,position_rows", [(7, 3, 5), (3, 7, 5), (7, 5, 3), (7, 0, 5)]
)
def test_swa_kv_helper_preparation_and_graph(
    integer, strided_fp32, kv_rows, slot_rows, position_rows
):
    """Verify preparation and writer equivalence on devices; nonempty inputs also exercise Graph replay."""
    import torch

    from vllm_sail.models.deepseek_v41.ops import latent_store as ops

    torch.manual_seed(2302)
    dtype = torch.int8 if integer else torch.uint8
    cache = torch.full((3, 32, 528), 91, dtype=dtype, device="cuda")
    reference = cache.clone()
    if strided_fp32:
        kv = torch.randn(kv_rows, 1024, dtype=torch.float32, device="cuda")[:, ::2]
    else:
        kv = torch.randn(kv_rows, 512, dtype=torch.bfloat16, device="cuda")
    slot_values = torch.tensor(
        [0, 31, -1, 32, 33, 64, 65][:slot_rows], dtype=torch.int64, device="cuda"
    )
    if strided_fp32:
        slots = torch.empty(slot_rows * 2, dtype=torch.int64, device="cuda")[::2]
        slots.copy_(slot_values)
    else:
        slots = slot_values
    positions = torch.arange(position_rows, dtype=torch.int64, device="cuda")
    angles = torch.randn(32, 32, device="cuda")
    cs = torch.cat((angles.cos(), angles.sin()), -1)
    rows = min(kv_rows, slot_rows, position_rows)
    writer = ops.rope_quant_insert_int if integer else ops.rope_quant_insert_mxfp8

    def run():
        assert ops.write_swa_kv(kv, cache, slots, positions, cs) == rows

    def check():
        writer(
            kv.to(torch.bfloat16).contiguous(),
            positions,
            cs,
            reference,
            slots[:rows].contiguous(),
            1,
        )
        torch.testing.assert_close(cache, reference, rtol=0, atol=0)
        assert cache.dtype == dtype
        assert kv.dtype == (torch.float32 if strided_fp32 else torch.bfloat16)
        assert kv.is_contiguous() is not strided_fp32
        if slot_rows > 1:
            assert slots.is_contiguous() is not strided_fp32
        assert slots.numel() == slot_rows and positions.numel() == position_rows

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    check()
    if rows:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for replay in range(3):
            kv.neg_()
            positions.add_(1)
            slots[1] = -1 if replay == 1 else 32
            graph.replay()
            check()
    else:
        # Empty slots preserve cache contents without relying on device behavior for empty Graph capture.
        kv.neg_()
        run()
        check()


@pytest.mark.cap80
@pytest.mark.parametrize("pcp", [False, True])
def test_direct_integer_target_draft_all_swa_writers(monkeypatch, pcp):
    """Verify integer writers and Graphs; stub PCP collectives do not establish multi-rank communication."""
    from types import SimpleNamespace

    import torch
    from vllm.models.deepseek_v41 import attention
    from vllm.models.deepseek_v41.nvidia import dspark

    import vllm_sail
    from vllm_sail.models.deepseek_v41.ops import latent_store as ops
    from vllm_sail.patch.enhancement.attention import dsv41_kv_insert_mxfp8 as writers

    vllm_sail.register_out_of_tree()
    latent = torch.randn(8, 512, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(8, dtype=torch.int64, device="cuda")
    slots = torch.tensor(
        [0, 1, 4, 31, 32, 35, -1, 65], dtype=torch.int64, device="cuda"
    )
    angles = torch.randn(32, 32, device="cuda")
    cs = torch.cat((angles.cos(), angles.sin()), -1)
    q = torch.zeros(8, 64, 512, dtype=torch.bfloat16, device="cuda")
    reference = torch.zeros(2, 32, 528, dtype=torch.int8, device="cuda")
    local_latent = latent[:4] if pcp else latent
    local_positions = positions[:4] if pcp else positions
    local_slots = slots[:4] if pcp else slots
    local_q = q[:4] if pcp else q
    if pcp:
        import vllm.distributed as distributed

        monkeypatch.setattr(
            distributed,
            "get_pcp_group",
            lambda: SimpleNamespace(
                all_gather=lambda tensor, dim: torch.cat((tensor, latent[4:]), dim=dim)
            ),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Explicit integer target/draft paths must not call the legacy MXFP8 writer"
        )

    monkeypatch.setattr(ops, "rope_quant_insert_mxfp8", forbidden)
    outputs = []
    for role in ("target", "draft"):
        cache_layer = attention.DeepseekV4SWACache.__new__(attention.DeepseekV4SWACache)
        torch.nn.Module.__init__(cache_layer)
        cache_layer._direct_int_kv = True
        cache_layer.prefix = role
        raw = torch.zeros(2, 1, 32, 528, dtype=torch.uint8, device="cuda")
        cache_layer.bind_kv_cache(raw)
        assert cache_layer.kv_cache.dtype == torch.int8
        assert cache_layer.kv_cache.data_ptr() == raw.data_ptr()
        layer = SimpleNamespace(
            kv_mxfp8=True,
            use_pcp=pcp,
            swa_cache_layer=cache_layer,
            rotary_emb=SimpleNamespace(cos_sin_cache=cs),
            accepts_unnormed_unroped_query=True,
            n_local_heads=64,
            padded_heads=64,
            compressor=None,
            indexer=None,
            _run_parallel_input_projections=lambda x: (x, None, None),
            _split_qkv_and_norm=lambda x: (None, None, local_latent),
        )
        meta = {
            role: SimpleNamespace(
                block_size=32,
                slot_mapping=local_slots,
                cache_positions=positions if pcp else None,
                cache_slot_mapping=slots if pcp else None,
            )
        }
        monkeypatch.setattr(
            writers,
            "get_forward_context",
            lambda meta=meta: SimpleNamespace(attn_metadata=meta),
        )
        for entry in ("fused", "forward_kv", "dspark"):
            cache_layer.kv_cache.zero_()

            def run(entry=entry, layer=layer, meta=meta):
                if entry == "fused":
                    assert (
                        attention.DeepseekV4Attention._fused_qnorm_rope_kv_insert(
                            layer, local_q, local_latent, local_positions, meta
                        )
                        is local_q
                    )
                elif entry == "forward_kv":
                    attention.DeepseekV4Attention.forward_kv(
                        layer, local_positions, local_latent
                    )
                else:
                    dspark._insert_context_kv(layer, latent, positions, slots)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for replay in range(3):
                # Simulate invalid slots after rejection and subsequent overwrites by valid slots.
                slots[1] = -1 if replay == 1 else 1
                positions.add_(1)
                latent.neg_()
                graph.replay()
                ops.rope_quant_insert_int(latent, positions, cs, reference, slots, 1)
                torch.testing.assert_close(
                    cache_layer.kv_cache, reference, rtol=0, atol=0
                )
            outputs.append(cache_layer._kv_encoding)
            reference.zero_()
    assert outputs == ["int8_ue8m0_per32"] * 6


@pytest.mark.cap80
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("heads,groups", [(64, 1), (64, 8), (128, 16)])
def test_direct_integer_prefill_to_int8_projection(ratio, heads, groups, monkeypatch):
    """Paged integer KV -> BF16 gather -> fused INT8 -> wo_a, including mixed steps and Graphs."""
    from types import MethodType, SimpleNamespace

    import torch
    from flash_mla import fused_norm_rope_attn_rope_cast as api
    from vllm import _custom_ops as custom_ops
    from vllm.config import VllmConfig, set_current_vllm_config

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm_sail.models.deepseek_v41 import flash_mla_mega_attn as mega
    from vllm_sail.models.deepseek_v41.ops import latent_store as ops

    torch.manual_seed(2308)
    tokens, block, rows, rank = 7, 32, 128, 128
    angles = torch.randn(256, 32, device="cuda")
    cs = torch.cat((angles.cos(), angles.sin()), -1)
    caches, latents = [], []
    for count, compress in [(rows, 1), (rows // max(ratio, 1), max(ratio, 1))]:
        width = 288 if compress == 2 else 528
        raw = torch.zeros(
            count // block, block * width + 32, dtype=torch.uint8, device="cuda"
        )
        view = torch.as_strided(
            raw, (count // block, block, width), (raw.stride(0), width, 1)
        )
        cache = ops.int_kv_cache_view(view, width)
        assert cache.dtype == torch.int8 and cache.data_ptr() == raw.data_ptr()
        latent = torch.randn(count, 512, dtype=torch.bfloat16, device="cuda") / 4
        slots = torch.arange(count, dtype=torch.int64, device="cuda")
        pos = slots * compress + compress - 1
        ops.rope_quant_insert_int(
            latent, pos, cs, cache, slots, compress, int4=compress == 2
        )
        caches.append(cache)
        latents.append((latent, pos, slots, compress))
    q_raw = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device="cuda") / 4
    q = (
        q_raw.reshape(tokens, heads, 32, 16)
        .transpose(1, 2)
        .contiguous()
        .reshape_as(q_raw)
    )
    positions = torch.arange(rows - tokens, rows, dtype=torch.int64, device="cuda")
    n = rows // ratio if ratio else 0
    topk = (
        torch.arange(64, dtype=torch.int32, device="cuda")
        .expand(tokens, -1)
        .contiguous()
    )
    weights = torch.randint(
        -31, 32, (groups * rank, 4096), dtype=torch.int8, device="cuda"
    )
    perm = mega._upstream_mega.o_fused_permutation(8, 512).to("cuda")
    layer = SimpleNamespace(
        compress_ratio=ratio,
        PREFILL_CHUNK_SIZE=4096,
        max_num_batched_tokens=tokens,
        topk_indices_buffer=topk,
        window_size=128,
        n_wv_group=heads // 8,
        n_local_groups=groups,
        o_lora_rank=rank,
        _einsum_recipe=(1, 1, 32),
        _o_proj_block_size=32,
        _uses_channelwise_o_proj=False,
        _use_int8_wo_a=lambda: True,
        rotary_emb=SimpleNamespace(cos_sin_cache=cs),
        scale=512**-0.5,
        attn_sink=torch.linspace(-1, 1, heads, device="cuda"),
        swa_cache_layer=SimpleNamespace(kv_cache=caches[0]),
        _compressed_kv_cache=lambda: caches[1],
        _wo_b_proj=lambda z: z,
        wo_a=SimpleNamespace(
            weight=weights[:, perm].contiguous(),
            weight_scale=torch.rand(groups * rank, 1, device="cuda") * 0.01 + 0.001,
        ),
    )
    cls = mega.PPUDeepseekV4MegaAttnAttention
    for name in (
        "_fused_output_args",
        "_store_attn_output",
        "_alloc_attn_out",
        "_o_proj",
    ):
        setattr(layer, name, MethodType(getattr(cls, name), layer))
    metadata = SimpleNamespace(
        num_decodes=0,
        num_decode_tokens=0,
        num_prefill_tokens=tokens,
        prefill_seq_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
        prefill_gather_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
        query_start_loc_cpu=torch.tensor([0, tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
        block_table=torch.arange(rows // block, dtype=torch.int32, device="cuda")[None],
        block_size=block,
        get_prefill_chunk_plan=lambda **kw: [(0, 1, n, n + rows)],
    )
    compressed = SimpleNamespace(
        block_table=torch.arange(caches[1].shape[0], dtype=torch.int32, device="cuda")[
            None
        ],
        block_size=block * max(ratio, 1),
    )
    workspace = SimpleNamespace(
        get_simultaneous=lambda *specs: tuple(
            torch.empty(shape, dtype=dtype, device="cuda") for shape, dtype in specs
        )
    )
    monkeypatch.setattr(mega, "current_workspace_manager", lambda: workspace)
    latest = []
    original_call = mega._call_fused

    def call(entry, **kwargs):
        assert entry == "prefill" and kwargs["num_per_channels"] == -4096
        result = original_call(entry, **kwargs)
        assert result[0].dtype == torch.int8 and result[1].dtype == torch.float32
        latest[:] = [kwargs, result]
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "SM80 INT8 Prefill must not dequantize output, requantize or read FP caches"
        )

    monkeypatch.setattr(mega, "_call_fused", call)
    monkeypatch.setattr(mega, "_dequant_fused_output", forbidden)
    monkeypatch.setattr(mega, "_mxfp8_kv_view", forbidden)
    monkeypatch.setattr(custom_ops, "scaled_int8_quant", forbidden)
    monkeypatch.setattr(ops, "rope_quant_insert_mxfp8", forbidden)
    assert not hasattr(cls, "_dequant_int8_wo_a")
    out = layer._alloc_attn_out(tokens + 2, q)
    out.data.fill_(11)
    out.scale.fill_(0.1)
    view = mega._token_slice(out, 2, tokens + 2)

    def run():
        cls._forward_prefill_mega(layer, q, positions, compressed, metadata, out, 2)
        return layer._o_proj(view, positions)

    with set_current_vllm_config(VllmConfig()):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projected = run()
        captured_kwargs, captured_result = latest
        for replay in range(2):
            if replay:
                q.neg_()
                for cache, (latent, pos, slots, compress) in zip(
                    caches, latents, strict=True
                ):
                    latent.neg_()
                    ops.rope_quant_insert_int(
                        latent, pos, cs, cache, slots, compress, int4=compress == 2
                    )
            graph.replay()
            data, scale, _, _ = captured_result
            torch.testing.assert_close(view.data, data, rtol=0, atol=0)
            torch.testing.assert_close(view.scale, scale, rtol=0, atol=0)
            assert (out.data[:2] == 11).all() and (out.scale[:2] == 0.1).all()
            # The fused BF16 reference uses the same gathered KV; earlier writer/gather cases independently verify byte semantics.
            reference_kwargs = dict(captured_kwargs, num_per_channels=0)
            bf16, _, _, _ = api.prefill(**reference_kwargs)
            reference = (
                torch.einsum(
                    "tgd,grd->tgr",
                    bf16[:, :groups].float(),
                    layer.wo_a.weight.float().reshape(groups, rank, 4096),
                )
                * layer.wo_a.weight_scale.reshape(groups, rank)[None]
            )
            error = (
                projected.float() - reference.flatten(1)
            ).norm() / reference.norm().clamp_min(1e-12)
            assert float(error) < 0.025, (ratio, heads, groups, float(error))
            eager = run()
            torch.testing.assert_close(projected, eager, rtol=0, atol=0)
            assert getattr(layer, "_wo_a_bf16_cache", None) is None
