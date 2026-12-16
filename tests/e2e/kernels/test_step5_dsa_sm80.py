# SPDX-License-Identifier: Apache-2.0
"""Zhenwu 810E (SM80) BF16 paged DSA prefill/decode against an FP32 oracle."""

import pytest

pytestmark = pytest.mark.ppu


def _sm80():
    """Skip unless this is a Zhenwu 810E whose _C carries the SM80 launchers."""
    torch = pytest.importorskip("torch")
    from vllm.platforms import current_platform

    from tests.support.step5_sm80_reference import capture, reference
    from vllm_sail.models.step5.ops import dsa_sm80

    if not current_platform.is_ppu() or not current_platform.is_device_capability(80):
        pytest.skip("Requires Zhenwu 810E (PPU SM80)")
    if dsa_sm80.library() is None:
        pytest.skip("Requires a rebuilt _C extension with the SM80 launchers")
    torch.manual_seed(704)
    torch.backends.cuda.matmul.allow_tf32 = False

    def bf(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    return torch, dsa_sm80.prefill, dsa_sm80.decode, bf, reference, capture


@pytest.mark.parametrize(
    "heads,tile", [(8, 0), (8, 2), (8, 8), (16, 1), (16, 4), (16, 8)]
)
def test_prefill(heads, tile):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 37
    q = bf(rows, heads, 192)
    kv = bf(10, 1, 16, 384)
    # Keep the final three positions of this page invisible to every query.
    kv[4, 0, 13:] = torch.nan
    table = torch.tensor([[1, 4, 7], [5, 2, -1]], dtype=torch.int32, device="cuda")
    pos = torch.tensor([28] * 13 + [43] * 24, device="cuda")
    own = torch.tensor([0] * 13 + [1] * 24, device="cuda")
    tiles = torch.tensor([[0, 13, 25], [13, 25, 37]], dtype=torch.int32, device="cuda")
    ids = torch.tensor([-1, 0, 2, 2, 3, 4, 5], device="cuda").expand(rows, -1).clone()
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, own, pos, tiles, out, 6, 192**-0.5, tile)
    oracle = reference(q, kv, ids, table, pos, 192**-0.5, own, None, None, 1)
    torch.testing.assert_close(out.float(), oracle, atol=0.025, rtol=0.025)
    bad = tiles.clone()
    bad[0, 1] -= 1
    out.fill_(7)
    prefill(q, kv, ids, table, own, pos, bad, out, 6, 192**-0.5, tile)
    assert torch.all(out == 7)


def test_small_prefill_split_merge():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 7
    q = bf(rows, 16, 192)
    cache = bf(64, 1, 16, 384)
    table = torch.randperm(len(cache), device=q.device, dtype=torch.int32)[None, :]
    pos = torch.arange(rows, device=q.device) + 1001
    ids = torch.randint(0, 124, (rows, 65), device=q.device)
    ids[:, -1] = pos // 8
    ids[1] = -1
    owners = torch.zeros_like(pos)
    tiles = torch.tensor([[0], [rows]], dtype=torch.int32, device=q.device)
    out = torch.empty_like(q)
    prefill(q, cache, ids, table, owners, pos, tiles, out, 128, 192**-0.5)
    expected = reference(q, cache, ids, table, pos, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.025)
    tiles[1, 0] -= 1
    out.fill_(7)
    prefill(q, cache, ids, table, owners, pos, tiles, out, 128, 192**-0.5)
    assert torch.all(out == 7)


@pytest.mark.parametrize("splits", [33, 65, 128])
def test_normalized_merge_multiwarp_pivot_on_replay(splits):
    """Reuse shared reduction storage only after all warps finish reading maxima."""
    import ctypes

    torch, _, _, _, _, capture = _sm80()
    from vllm_sail.models.step5.ops.dsa_sm80 import MainArgs, library

    rows, heads = 3, 8
    partial = torch.randn(rows, splits, heads, 192, device="cuda")
    stats = torch.randn(rows, splits, heads, device="cuda")
    stats[:, -1] += 32
    stats[0] = -torch.inf
    active = torch.ones(rows, device="cuda", dtype=torch.bool)
    out = torch.empty((rows, heads, 192), device="cuda", dtype=torch.bfloat16)
    args = MainArgs(
        partial=partial.data_ptr(),
        stats=stats.data_ptr(),
        active=active.data_ptr(),
        out=out.data_ptr(),
        rows=rows,
        heads=heads,
        groups=1,
        splits=splits,
        os=out.stride(0),
        oh=out.stride(1),
    )
    lib = library()

    def launch():
        status = lib.launch_normalized_merge(
            ctypes.byref(args), False, torch.cuda.current_stream().cuda_stream
        )
        assert status == 0

    graph = capture((launch,))
    for iteration in range(8):
        if iteration:
            stats[1:].add_(0.125)
            partial.add_(0.0625)
        out.fill_(torch.nan)
        graph.replay()
        weights = (stats * 0.6931471805599453).softmax(dim=1).nan_to_num()
        expected = (partial * weights[..., None]).sum(dim=1)
        torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize(
    "h,g,qlen,gated,clear",
    [(8, 1, 1, False, False), (16, 2, 4, True, True), (8, 2, 2, False, False)],
)
def test_decode(h, g, qlen, gated, clear):
    torch, _, decode, bf, reference, _ = _sm80()
    rows = g * qlen * (1 if qlen == 1 else 3)
    q = bf(rows, h, 192)
    kv = bf(9, g, 32, 384)
    pos = torch.arange(rows, device="cuda") % 9 + 246
    table = torch.randint(
        0, len(kv), (rows // (g * qlen), 8), dtype=torch.int32, device="cuda"
    )
    ids = torch.randint(-1, 32, (rows, 32), device="cuda")
    act = torch.ones(rows, device="cuda", dtype=torch.bool)
    if rows > 1:
        act[1::5] = False
    gate = bf(rows // g, g * h) if gated else None
    out = torch.full_like(q, 7.0)
    decode(q, kv, ids, table, pos, act, out, 192**-0.5, qlen, clear, gate)
    oracle = reference(q, kv, ids, table, pos, 192**-0.5, None, act, gate, qlen)
    if not (gated or clear):
        oracle[~act] = 7.0
    torch.testing.assert_close(out.float(), oracle, atol=0.025, rtol=0.025)


@pytest.mark.parametrize(
    "rows,groups,heads", [(8, 2, 8), (192, 2, 8), (48, 4, 16), (128, 2, 16)]
)
def test_decode_paged_lookup(rows, groups, heads):
    torch, _, decode, bf, reference, _ = _sm80()
    qlen = 2
    q = bf(rows, heads, 192)
    kv = bf(24, groups, 16, 384)
    ids = torch.randint(-1, 48, (rows, 67), device=q.device)
    ids[:, -4:] = torch.tensor([1, 1, 35, 37], device=q.device)
    pos = torch.full((rows,), 283, device=q.device)
    table = torch.arange(24, dtype=torch.int32, device=q.device).repeat(
        rows // (groups * qlen), 1
    )
    table[::2, 0] = -1
    table[1::2] = table[1::2].flip(-1)
    active = torch.arange(rows, device=q.device) % 5 != 0
    out = torch.full_like(q, 7)
    decode(q, kv, ids, table, pos, active, out, 192**-0.5, qlen, False)
    gold = reference(q, kv, ids, table, pos, 192**-0.5, None, active, None, qlen)
    gold[~active] = 7
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("prefilling", [False, True])
def test_unaligned_paged_view(prefilling):
    torch, prefill, decode, bf, reference, _ = _sm80()
    rows, heads = 8, 8
    q = bf(rows, heads, 193)[..., 1:]
    kv = bf(37, 1, 16, 385)[..., 1:]
    out = torch.empty_like(q)
    pos = torch.arange(rows, device=q.device) + 505
    table = torch.randperm(37, device=q.device, dtype=torch.int32)[None, :]
    ids = torch.randint(-1, 66, (rows, 513), device=q.device)
    owner = torch.zeros_like(pos) if prefilling else None
    active = None if prefilling else torch.ones(rows, device=q.device, dtype=torch.bool)
    if prefilling:
        tiles = torch.tensor([[0], [rows]], device=q.device, dtype=torch.int32)
        prefill(q, kv, ids, table, owner, pos, tiles, out, 66, 192**-0.5, 4)
    else:
        decode(q, kv, ids, table, pos, active, out, 192**-0.5, rows)
    gold = reference(q, kv, ids, table, pos, 192**-0.5, owner, active, None, rows)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("scale", [192**-0.5, 0.0, -0.075])
def test_prefill_strided_region_pairs(scale):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, heads = 41, 8
    q = bf(rows, heads, 192)
    kv = bf(11, 1, 32, 400)[..., :384]
    table = torch.tensor([[9, 1, 5, 3]], dtype=torch.int32, device=q.device)
    pos = 96 + torch.arange(rows, device=q.device) % 27
    owner = torch.zeros_like(pos)
    ids = torch.randint(0, 16, (rows, 11), device=q.device)
    ids[:, -1] = pos // 8
    tiles = torch.tensor(
        [[0, 16, 32], [16, 32, 41]], dtype=torch.int32, device=q.device
    )
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owner, pos, tiles, out, 16, scale, 4)
    gold = reference(q, kv, ids, table, pos, scale, owner, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_prefill_register_workspace(wide, padded):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, width, page = 512, 72, 16
    regions = 8 * rows if wide else 768
    requests = 2 if wide and padded else 1
    per_request = regions // requests
    kv = bf(regions // 2, 1, page, 384)
    q = bf(rows, 16, 192)
    ids = torch.randint(per_request, (rows, width), device=q.device)
    ids[:, -2:] = per_request - 1
    kv[-1, :, -3:] = torch.nan
    pos = torch.full((rows,), per_request * 8 - 4, device=q.device)
    owner = torch.arange(rows, device=q.device) // (rows // requests)
    starts = torch.arange(0, rows, 16, device=q.device, dtype=torch.int32)
    tiles = torch.stack((starts, starts + 16))
    table = torch.arange(len(kv), device=q.device, dtype=torch.int32).reshape(
        requests, -1
    )
    if padded:
        table = torch.nn.functional.pad(table, (0, 2 * len(kv)), value=-1)
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owner, pos, tiles, out, per_request, 192**-0.5, 4)
    gold = reference(q, kv, ids, table, pos, 192**-0.5, owner, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)
    bad = tiles.clone()
    bad[0, 1] -= 1
    out.fill_(7)
    prefill(q, kv, ids, table, owner, pos, bad, out, per_request, 192**-0.5, 4)
    assert torch.all(out == 7)


@pytest.mark.parametrize("offset", [-4.0, 0.0, 4.0])
def test_decode_striped_softmax(offset):
    torch, _, decode, bf, reference, _ = _sm80()
    rows, groups, heads = 64, 2, 8
    kv = bf(100, groups, 16, 384)
    kv[..., :192].add_(offset)
    q = torch.ones((rows, heads, 192), dtype=kv.dtype, device=kv.device)
    ids = torch.randint(-1, 199, (rows, 73), device=q.device)
    pos = torch.arange(rows, device=q.device) + 1250
    active = torch.arange(rows, device=q.device) % 5 != 0
    ids[1].fill_(-1)
    gate = bf(rows // groups, groups * heads)
    table = torch.arange(len(kv), device=q.device, dtype=torch.int32).expand(
        rows // (4 * groups), -1
    )
    out = torch.empty_like(q)
    decode(q, kv, ids, table, pos, active, out, 192**-0.5, 4, True, gate)
    gold = reference(q, kv, ids, table, pos, 192**-0.5, None, active, gate, 4)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("bins", [4103, 131101])
def test_sparse_prefill_paired_heads(bins):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 17
    page = 16
    q = bf(rows, 8, 192)
    kv = bf(83, 1, page, 384)
    table = torch.randint(
        -1, len(kv), (1, (bins + 1) // 2), device=q.device, dtype=torch.int32
    )
    pos = torch.full((rows,), bins * 8 - 3, dtype=torch.int64, device=q.device)
    pos[::3] -= 8
    ids = torch.randint(-1, bins, (rows, 81), device=q.device)
    ids[:, :3] = torch.tensor([bins + 1, -1, bins - 1], device=q.device)
    ids[:, 3:8] = ids[:, 8:9].expand(-1, 5)
    owners = torch.zeros_like(pos)
    tiles = torch.tensor([[0, 8, 16], [8, 16, 17]], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    prefill(q, kv, ids, table, owners, pos, tiles, out, bins, 192**-0.5, 8)
    expected = reference(q, kv, ids, table, pos, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.025)


def test_prefill_extreme_scores_and_partial_region():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, heads, page = 512, 16, 16
    q = torch.zeros((rows, heads, 192), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = torch.tensor([-320.0, 320.0, 1.0, -1.0] * 4, device="cuda")
    kv = bf(64, 1, page, 384)
    kv[..., 0] = 0.5 + torch.rand(kv.shape[:3], device=q.device)
    kv[-1, :, -1] = float("nan")
    pos = torch.full((rows,), 1022, device=q.device, dtype=torch.int64)
    ids = torch.rand(rows, 127, device=q.device).argsort()[:, :65].contiguous()
    ids[:256, :64] = torch.arange(64, device=q.device)
    ids[:, -1] = 127
    ids[::127] = -1
    table = torch.arange(64, dtype=torch.int32, device=q.device)[None, :]
    starts = torch.arange(0, rows, 8, dtype=torch.int32, device=q.device)
    tiles = torch.stack((starts, starts + 8))
    owners = torch.zeros_like(pos)
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owners, pos, tiles, out, 128, 1.0)
    gold = reference(q, kv, ids, table, pos, 1.0, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize(
    "rows,heads,gated", [(96, 8, True), (64, 16, False), (48, 16, True)]
)
def test_short_split_merge(rows, heads, gated):
    torch, _, decode, bf, reference, _ = _sm80()
    groups, page, qlen = 2, 16, 4
    q = bf(rows, heads, 192)
    q[..., 0] = 150
    kv = bf(70, groups, page, 384)
    kv[::2, ..., 0] = -3.0
    ids = torch.randint(0, 128, (rows, 65), device=q.device)
    ids[0].fill_(-1)
    pos = torch.full((rows,), 1022, dtype=torch.int64, device=q.device)
    table = torch.arange(70, dtype=torch.int32, device=q.device).expand(
        rows // (groups * qlen), -1
    )
    active = torch.arange(rows, device=q.device) % 5 != 1
    gate = bf(rows // groups, groups * heads) if gated else None
    out = bf(rows, heads, 196)[..., :192]
    out.fill_(17)
    decode(q, kv, ids, table, pos, active, out, 1.0, qlen, False, gate)
    gold = reference(q, kv, ids, table, pos, 1.0, None, active, gate, qlen)
    if not gated:
        gold[~active] = 17
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


def test_prefill_padded_table_with_short_and_long_rows():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, slots, page = 8, 33, 16
    q = bf(rows, 16, 192)
    kv = bf(32, 1, page, 384)
    table = torch.randint(0, len(kv), (1, 4096), dtype=torch.int32, device=q.device)
    table[0, 512] = -1
    owners = torch.zeros(rows, dtype=torch.int64, device=q.device)
    positions = torch.tensor([18, 21, 27, 30, 8191, 8195, 8200, 8214], device=q.device)
    ids = torch.randint(-1, 1030, (rows, slots), device=q.device)
    ids[:, -5:] = torch.tensor([0, 2, 1023, 1024, 1025], device=q.device)
    tiles = torch.tensor([[0], [rows]], device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    # The capacity hint selects a schedule; actual positions determine visibility.
    prefill(q, kv, ids, table, owners, positions, tiles, out, 4, 192**-0.5, 4)
    gold = reference(q, kv, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("rows,heads", [(96, 8), (64, 16), (48, 8)])
def test_decode_packed_token_stride(rows, heads):
    torch, _, decode, bf, reference, _ = _sm80()
    page, qlen, regions = 32, 4, 129
    q = bf(rows, heads + 1, 192)[:, :heads]
    out = torch.full_like(q, 7.0)
    kv = bf(40, 1, page, 384)
    table = torch.randint(
        0, len(kv), (rows // qlen, 32), device=q.device, dtype=torch.int32
    )
    pos = torch.arange(rows, device=q.device) % qlen + 984
    ids = torch.randint(-1, 126, (rows, regions), device=q.device)
    active = torch.arange(rows, device=q.device) % 5 != 0
    decode(q, kv, ids, table, pos, active, out, 192**-0.5, qlen, False)
    gold = reference(q, kv, ids, table, pos, 192**-0.5, None, active, None, qlen)
    gold[~active] = 7.0
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("small_weights", [False, True])
def test_prefill_equal_selections_and_one_different_row(small_weights):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, width, page = 513, 65, 16
    q = bf(rows, 16, 192)
    kv = bf(256, 1, page, 384)
    table = torch.randperm(len(kv), device=q.device, dtype=torch.int32)[None, :]
    table[0, 3] = -1
    if small_weights:
        table = torch.nn.functional.pad(table, (0, 2 * len(kv)), value=-1)
    owners = torch.zeros(rows, device=q.device, dtype=torch.int64)
    positions = torch.arange(rows, device=q.device) + 2048
    groups = torch.arange(rows, device=q.device) // 8
    base = torch.randint(0, 256, ((rows + 7) // 8, width), device=q.device)
    base[:, :4] = torch.tensor([3, 3, -1, 6], device=q.device)
    ids = base[groups]
    ids[:, -1] = positions // 8
    # The second tile agrees at the sampled column but differs elsewhere.
    ids[18, 5] = 255
    starts = torch.arange(0, rows, 16, device=q.device, dtype=torch.int32)
    tiles = torch.stack([starts, (starts + 16).clamp_max(rows)])
    scale = 192**-0.5
    if small_weights:
        q.fill_(1)
        kv[..., :192].fill_(-1)
        scale = 1.0
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owners, positions, tiles, out, 512, scale)
    gold = reference(q, kv, ids, table, positions, scale, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


def test_register_prefill_unaligned_q_and_partial_grid():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, width, page = 517, 65, 16
    q = bf(rows, 16, 193)[..., 1:]
    kv = bf(96, 1, page, 384)
    table = torch.randperm(len(kv), dtype=torch.int32, device=q.device)[None]
    positions = torch.arange(rows, device=q.device) + 600
    owners = torch.zeros_like(positions)
    ids = torch.randint(0, 170, (rows, width), device=q.device)
    ids[:, -1] = positions // 8
    starts = torch.arange(0, rows, 16, device=q.device, dtype=torch.int32)
    tiles = torch.stack((starts, (starts + 16).clamp(max=rows)))
    out = torch.full_like(q, torch.nan, memory_format=torch.contiguous_format)
    prefill(q, kv, ids, table, owners, positions, tiles, out, 192, 192**-0.5)
    gold = reference(q, kv, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


def test_prefill_partially_overlapping_row_pairs():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, width, bins, page = 771, 257, 2048, 32
    q = bf(rows, 16, 192)
    kv = bf(bins * 8 // page, 1, page, 384)
    table = torch.randperm(len(kv), device=q.device, dtype=torch.int32)[None, :]
    table = torch.nn.functional.pad(table, (0, 2 * len(kv)), value=-1)
    owners = torch.zeros(rows, device=q.device, dtype=torch.int64)
    positions = torch.arange(rows, device=q.device) + 8 * bins - rows
    ids = torch.randint(0, bins - 100, (rows, width), device=q.device)
    ids[1::2, :96] = ids[: rows - 1 : 2, :96]
    ids[:, -3] = ids[:, 0]
    ids[:, -2] = -1
    ids[:, -1] = positions // 8
    starts = torch.arange(0, rows, 8, device=q.device, dtype=torch.int32)
    tiles = torch.stack((starts, (starts + 8).clamp_max(rows)))
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owners, positions, tiles, out, bins, 192**-0.5)
    pick = torch.tensor([0, 1, 382, 383, rows - 1], device=q.device)
    gold = reference(
        q[pick],
        kv,
        ids[pick],
        table,
        positions[pick],
        192**-0.5,
        owners[pick],
        None,
        None,
        1,
    )
    torch.testing.assert_close(out[pick].float(), gold, atol=0.025, rtol=0.025)


def test_prefill_group_view_preserves_other_heads():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, page, bins = 515, 32, 256
    q = bf(rows, 32, 192)[:, 16:]
    backing = torch.full((rows, 48, 192), 11.0, dtype=q.dtype, device=q.device)
    out = backing[:, 16:32]
    kv = bf(bins * 8 // page, 2, page, 384)[:, 1:2]
    table = torch.randperm(len(kv), device=q.device, dtype=torch.int32)[None, :]
    positions = torch.arange(rows, device=q.device) + 400
    owners = torch.zeros_like(positions)
    ids = torch.randint(0, 50, (rows, 129), device=q.device)
    ids[:, -1] = positions // 8
    starts = torch.arange(0, rows, 8, device=q.device, dtype=torch.int32)
    tiles = torch.stack((starts, (starts + 8).clamp_max(rows)))
    prefill(q, kv, ids, table, owners, positions, tiles, out, bins, 192**-0.5)
    gold = reference(q, kv, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)
    assert (backing[:, :16] == 11).all() and (backing[:, 32:] == 11).all()


@pytest.mark.parametrize("width", [9, 28])
def test_warp_prefill_selection_and_partition(width):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 19
    q = bf(rows, 16, 192)
    kv = bf(14, 1, 16, 384)
    table = torch.arange(len(kv), dtype=torch.int32, device=q.device).repeat(2, 1)
    table[:, 4] = -1
    table[0, 7] = table[0, 6]
    ids = torch.randint(-2, 29, (rows, width), device=q.device)
    ids[:, -6:] = torch.tensor([8, 12, 14, 14, 23, 24], device=q.device)
    ids[::7] = -1
    positions = torch.arange(rows, device=q.device) + 190
    owners = (torch.arange(rows, device=q.device) >= 8).long()
    tiles = torch.tensor([[0, 8], [8, rows]], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    prefill(q, kv, ids, table, owners, positions, tiles, out, 28, 192**-0.5)
    oracle = reference(q, kv, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), oracle, atol=0.025, rtol=0.025)
    out.fill_(7)
    owners[5] = 1
    prefill(q, kv, ids, table, owners, positions, tiles, out, 28, 192**-0.5)
    assert torch.all(out == 7)


def test_short_prefill_softmax_merge():
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 12
    q = bf(rows, 16, 192)
    q[..., 0] = torch.tensor([400.0, -400.0] * 8, device=q.device)
    kv = bf(16, 1, 16, 384)
    kv[..., 0] = torch.rand(kv.shape[:3], device=q.device) + 1.0
    kv[-1, :, 13:] = torch.nan
    table = torch.arange(len(kv), dtype=torch.int32, device=q.device)[None, :]
    table[0, 2] = table[0, 1]
    pos = torch.full((rows,), 252, dtype=torch.int64, device=q.device)
    owners = torch.zeros_like(pos)
    ids = torch.arange(32, device=q.device).expand(rows, -1).clone()
    ids[:, :2] = 3
    ids[0] = -1
    tiles = torch.tensor([[0], [rows]], dtype=torch.int32, device=q.device)
    out = torch.empty_like(q)
    prefill(q, kv, ids, table, owners, pos, tiles, out, 32, 1.0)
    expected = reference(q, kv, ids, table, pos, 1.0, owners, None, None, 1)
    torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize(
    "requests,heads,groups,qlen",
    [
        (24, 16, 1, 4),
        (32, 8, 1, 4),
        (34, 16, 2, 4),
        (70, 16, 1, 4),
        (128, 8, 1, 1),
        (128, 16, 1, 1),
    ],
)
def test_decode_mixed_lengths_on_graph_replay(requests, heads, groups, qlen):
    torch, _, decode, bf, reference, _ = _sm80()
    width = 257
    rows = requests * qlen * groups
    q = bf(rows, heads, 192)
    kv = bf(96, groups, 16, 384)
    ids = torch.randint(-1, 192, (rows, width), device=q.device)
    ids[:, -1] = 5
    active = torch.arange(rows, device=q.device) % 11 != 0
    table = torch.randint(
        0,
        len(kv),
        (requests, 256 if qlen == 1 else 96),
        device=q.device,
        dtype=torch.int32,
    )
    pos = torch.full((rows,), 1400, device=q.device, dtype=torch.int64)
    out = torch.full_like(q, 7)
    gate = bf(rows // groups, heads * groups) if groups > 1 else None

    def run():
        decode(q, kv, ids, table, pos, active, out, 192**-0.5, qlen, False, gate)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    owner = torch.arange(rows, device=q.device) // (qlen * groups)
    for mixed in (True, False):
        pos.fill_(1400)
        if mixed:
            pos.masked_fill_(owner % 4 != 0, 113)
        out.fill_(7)
        graph.replay()
        result = out.clone()
        out.fill_(7)
        run()
        assert torch.equal(out, result)
        expected = reference(
            q, kv, ids, table, pos, 192**-0.5, None, active, gate, qlen
        )
        if gate is None:
            expected[~active] = 7
        torch.testing.assert_close(result.float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("heads,pages", [(8, 16), (16, 32)])
def test_short_prefill_region_words(heads, pages):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows = 51
    q = bf(rows, heads, 192)
    cache = bf(pages, 1, 16, 384)
    table = torch.arange(pages, dtype=torch.int32, device=q.device).repeat(2, 1)
    table[1] = table[1].flip(0)
    table[0, 0] = table[0, 1]
    table[1, 3] = -1
    owners = (torch.arange(rows, device=q.device) >= 26).long()
    tiles = torch.tensor(
        [[0, 14, 26, 39], [14, 26, 39, 51]], device=q.device, dtype=torch.int32
    )
    positions = torch.arange(rows, device=q.device) % 8 + 16 * pages - 8
    ids = torch.randint(-1, pages * 2, (rows, 55), device=q.device)
    ids[:, -8:] = torch.tensor([0, 1, 2, 2, 31, 32, 63, 2**40], device=q.device)
    ids[0] = -1
    cache[pages - 1, 0, 15, 192:] = torch.nan
    out = torch.empty_like(q)
    prefill(q, cache, ids, table, owners, positions, tiles, out, pages * 2, 192**-0.5)
    gold = reference(q, cache, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(
        out.float(), gold, atol=0.025, rtol=0.025, equal_nan=True
    )


def test_dense_prefix_and_sparse_neighbor_replay():
    torch, prefill, _, bf, reference, capture = _sm80()
    rows, width, regions, page = 512, 65, 512, 16
    q = bf(rows, 16, 192)
    cache = bf(256, 1, page, 384)
    table = torch.arange(256, device=q.device, dtype=torch.int32).repeat(2, 1)
    table[1, 2] = table[1, 11]
    table = torch.nn.functional.pad(table, (0, 769), value=-1)
    owners = (torch.arange(rows, device=q.device) >= rows // 2).long()
    pos = torch.arange(rows, device=q.device) % 512
    logical = torch.arange(width, device=q.device)[None] - (
        width - 1 - pos[:, None] // 8
    )
    ids = logical.clamp_min(-1)
    starts = torch.arange(0, rows, 16, dtype=torch.int32, device=q.device)
    tiles = torch.stack((starts, starts + 16))
    out = torch.empty_like(q)

    def launch():
        prefill(q, cache, ids, table, owners, pos, tiles, out, regions, 192**-0.5)

    graph = capture((launch,))
    for iteration in range(2):
        if iteration:
            ids[1::3, -5] = ids[1::3, -1]
            table[1, 4] = -1
            ids[5::7].fill_(-1)
        graph.replay()
        expected = reference(
            q, cache, ids, table, pos, 192**-0.5, owners, None, None, 1
        )
        torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize(
    "token_stride,tail", [(384, 2551), (392, 2551), (384, 32767), (384, 32768)]
)
def test_shared_selection_physical_pairs(token_stride, tail):
    torch, prefill, _, bf, reference, _ = _sm80()
    rows, width, page = 512, 73, 16
    q = bf(rows, 16, 192)
    cache = bf(1350, 1, page, token_stride)[..., :384]
    bins = max(2700, tail + 1)
    pages = torch.randperm(1350, device=q.device, dtype=torch.int32)
    table = pages[torch.arange((bins + 1) // 2, device=q.device) % len(pages)][None]
    table[0, 3] = table[0, 1]
    table[0, 5] = -1
    ids = torch.arange(width, device=q.device)[None].expand(rows, -1).clone()
    ids[:, 25] = 3
    ids[:, 42] = 2
    ids[:, -1] = tail
    positions = tail * 8 + torch.arange(rows, device=q.device) % 8
    owners = torch.zeros_like(positions)
    first = torch.arange(0, rows, 16, dtype=torch.int32, device=q.device)
    tiles = torch.stack((first, first + 16))
    out = torch.empty_like(q)
    prefill(q, cache, ids, table, owners, positions, tiles, out, bins, 192**-0.5)
    gold = reference(q, cache, ids, table, positions, 192**-0.5, owners, None, None, 1)
    torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("heads,qlen", [(8, 3), (16, 5)])
def test_decode_request_union_replay(heads, qlen):
    torch, _, decode, bf, reference, capture = _sm80()
    requests = (384 + qlen - 1) // qlen
    rows = requests * qlen
    q = bf(rows, heads, 192)
    cache = bf(65, 1, 64, 384)
    table = torch.arange(65, dtype=torch.int32, device=q.device).repeat(requests, 1)
    table[:, 5] = table[:, 1]
    table[:, 6] = -1
    pos = torch.full((rows,), 2034, device=q.device)
    ids = torch.full((rows, 256), -1, device=q.device)
    ids[:, -7:] = torch.tensor([3, 14, 40, 47, 49, 191, 254], device=q.device)
    ids[::2, -2] = 76
    active = torch.arange(rows, device=q.device) % (2 * qlen) != 0
    gate = bf(rows, heads)
    out = torch.empty_like(q)

    def run():
        decode(q, cache, ids, table, pos, active, out, 192**-0.5, qlen, True, gate)

    run()
    graph = capture((run,))
    for repeat in range(2):
        if repeat:
            ids[qlen : 2 * qlen, -2] = (
                14  # Multiplicity must be preserved for this request.
            )
            pos[2 * qlen : 3 * qlen] = 4131
            table[3, 0] = 7
        graph.replay()
        gold = reference(q, cache, ids, table, pos, 192**-0.5, None, active, gate, qlen)
        torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)


def test_logical_pack_sparse_and_dense_replay():
    torch, prefill, _, bf, reference, capture = _sm80()
    rows, width = 512, 67
    q = bf(rows, 16, 192)
    cache = bf(8, 1, 64, 384)
    cache[7, 0, 60:] = torch.nan
    owners = torch.arange(rows, device=q.device) // 256
    table = torch.tensor(
        [[1, 2, 1, 4, 5, 6, 2, 7], [2, 3, -1, 5, 6, 1, 2, 7]],
        device=q.device,
        dtype=torch.int32,
    )
    pos = torch.full((rows,), 507, device=q.device)
    ids = torch.arange(-3, 64, device=q.device).repeat(rows, 1)
    ids[1::2, -4:] = torch.tensor([19, 19, 61, 62], device=q.device)
    starts = torch.arange(0, rows, 8, device=q.device, dtype=torch.int32)
    tiles = torch.stack((starts, starts + 8))
    out = torch.empty_like(q)

    def run():
        prefill(q, cache, ids, table, owners, pos, tiles, out, width, 192**-0.5)

    run()
    graph = capture((run,))
    for repeat in range(2):
        if repeat:
            table[0, 6] = -1
            pos[::4] = 3
        graph.replay()
        gold = reference(q, cache, ids, table, pos, 192**-0.5, owners, None, None, 1)
        torch.testing.assert_close(out.float(), gold, atol=0.025, rtol=0.025)
