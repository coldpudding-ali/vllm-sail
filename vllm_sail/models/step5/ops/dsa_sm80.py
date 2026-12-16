# SPDX-License-Identifier: Apache-2.0
"""Zhenwu 810E (SM80) BF16 paged Step5 DSA: ppu.tc01 HGGC launchers, no Triton.

The kernels live in ``csrc/plugin/step5/step5_dsa_attention_sm80.hg`` and
``step5_dsa_regions_sm80.hg`` and are linked into ``vllm_sail._C``. Their plain
C launchers are reached through ctypes with
the argument structs below, so this module owns the host-side stage plan
(prepare, main, merge), every heuristic and all workspace allocation.
"""

from __future__ import annotations

import ctypes as C
import math

import torch

_KINDS = {"prefill_sm80": "prefill", "decode_sm80": "decode"}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def fields(names, typ):
    return [(name, typ) for name in names.split()]


# Field order and types must match the structs of step5_dsa_attention_sm80.hg
# and step5_dsa_regions_sm80.hg.
class MainArgs(C.Structure):
    _fields_ = (
        fields(
            "q kv gate out meta pos tiles counts good active partial stats", C.c_void_p
        )
        + fields("rows heads groups slots page splits tile_groups clear", C.c_int)
        + fields("ts0 ts1 qs qh os oh gs gh kp kg kt", C.c_int64)
        + fields("scale", C.c_float)
        + fields("fragment_partials wide_decode row_plan", C.c_int)
        + fields("region_ids block_table", C.c_void_p)
        + fields("ids_stride table_stride", C.c_int64)
        + fields("pages table_width query_length", C.c_int)
        + fields("row_splits", C.c_void_p)
        + fields("split_capacity", C.c_int)
        + fields("request_done request_ids request_table", C.c_void_p)
    )


class RegionArgs(C.Structure):
    _fields_ = (
        fields("ids pos owner table tiles good meta counts", C.c_void_p)
        + fields("width", C.c_int)
        + fields("ids_row ts0 ts1 table_row", C.c_int64)
        + fields(
            "table_width owners pages tokens groups padded pair_tiles row_plan", C.c_int
        )
        + fields("lookup unique size row_ids row_counts", C.c_void_p)
        + fields("capacity", C.c_int)
        + fields("dense_lengths", C.c_void_p)
    )


class ValidateArgs(C.Structure):
    _fields_ = (
        fields("tiles owners good", C.c_void_p)
        + fields("rows groups", C.c_int)
        + fields("s0 s1", C.c_int64)
        + fields("plan", C.c_int)
    )


class SingleRegionArgs(C.Structure):
    _fields_ = (
        fields("ids pos owner table active meta row_splits", C.c_void_p)
        + fields("rows r page pages requests table_width groups qlen", C.c_int)
        + fields("id_row table_row", C.c_int64)
        + fields("prefill block_w order narrow sample_lengths", C.c_int)
    )


class RegisterArgs(C.Structure):
    _fields_ = (
        fields("map unique size ids counts planes common", C.c_void_p)
        + fields("capacity pair_tiles", C.c_int)
        + fields("owners", C.c_void_p)
        + fields("span", C.c_int)
    )


_LIBRARY = []


def library():
    """Loaded ``_C`` with the SM80 launchers, or None when they are absent."""
    if not _LIBRARY:
        _LIBRARY.append(_load())
    return _LIBRARY[0]


def _load():
    from vllm_sail import _custom_ops

    if not _custom_ops._ext_loaded("_C"):
        return None
    import vllm_sail._C

    lib = C.CDLL(vllm_sail._C.__file__)
    try:
        lib.validate_tiles = lib.step5_tc01_validate_tiles
        lib.prepare_single_regions = lib.step5_tc01_prepare_single_regions
        lib.prepare_tc01 = lib.step5_tc01_prepare_tc01
        lib.prepare_register_rows = lib.step5_tc01_prepare_register_rows
        lib.launch_attention = lib.step5_tc01_launch_attention
        lib.launch_fragment_merge = lib.step5_tc01_launch_fragment_merge
        lib.launch_normalized_merge = lib.step5_tc01_launch_normalized_merge
        lib.repack_op = lib.step5_tc01_repack_op
        lib.tiny_prefill = lib.step5_tc01_tiny_prefill
    except AttributeError:
        # An extension built before the SM80 kernels existed.
        return None
    lib.validate_tiles.argtypes = [C.POINTER(ValidateArgs), C.c_void_p]
    lib.prepare_single_regions.argtypes = [C.POINTER(SingleRegionArgs), C.c_void_p]
    lib.prepare_tc01.argtypes = [C.POINTER(RegionArgs), C.c_int, C.c_void_p]
    lib.prepare_register_rows.argtypes = [C.POINTER(RegionArgs), C.c_int, C.c_void_p]
    lib.launch_attention.argtypes = [C.POINTER(MainArgs), C.c_int, C.c_bool, C.c_void_p]
    lib.launch_fragment_merge.argtypes = [C.POINTER(MainArgs), C.c_void_p]
    lib.launch_normalized_merge.argtypes = [C.POINTER(MainArgs), C.c_bool, C.c_void_p]
    lib.repack_op.argtypes = [
        C.POINTER(MainArgs),
        C.POINTER(RegisterArgs),
        C.c_bool,
        C.c_void_p,
    ]
    lib.tiny_prefill.argtypes = [C.POINTER(MainArgs), C.c_void_p, C.c_int, C.c_void_p]
    return lib


def args(kind, tensors, *values):
    params = kind(*[t.data_ptr() if t is not None else None for t in tensors], *values)
    params.tensor_refs = tensors
    return params


def check(error):
    if error:
        raise RuntimeError(f"810E kernel launch returned HGGC error {error}")


def compiled_op(kind):
    """The ``kind`` launcher of ``_KINDS``, or None when the kernels are absent."""
    if library() is None:
        return None
    return globals()[_KINDS[kind]]


def _stages(
    q,
    kv,
    ids,
    table,
    positions,
    out,
    scale,
    *,
    owners=None,
    tiles=None,
    active=None,
    gate=None,
    query_len=1,
    clear=False,
    n=64,
    splits=1,
    warps=4,
    bq=1,
    fused=False,
    order=False,
    logical_regions=0,
):
    pre = owners is not None
    rows, h, _ = q.shape
    groups = kv.size(1)
    r = ids.size(1)
    num_regions = len(kv) * (kv.size(2) // 8)
    lib = library()

    # A fourth work partition keeps more independent KV reads in flight on the 64-CU device.
    wide_decode = (
        not pre
        and splits == 3
        and rows >= 32
        and r >= 64
        and groups == 1
        and h == 16
        and kv.stride(2) == 384
        and q.stride(1) == 192
        and out.stride(1) == 192
        and kv.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in kv.stride()[:3])
    )
    medium_long = (
        not pre
        and groups == 1
        and 96 <= rows <= 192
        and r >= 256
        and kv.size(2) == 16
        and table.size(1) * kv.size(2) >= 4096
    )
    if medium_long and query_len == 1:
        splits = 2
    if medium_long:
        wide_decode = False
    if wide_decode:
        splits = 4

    register_prefill = (
        pre
        and bq == 4
        and h == 16
        and rows >= 512
        and (r >= 64 or (r >= 16 and num_regions <= 4 * rows))
        and 0 < num_regions <= min(1 << 24, 128 * rows)
        and scale >= 1.1754944e-38
        and math.isfinite(scale)
        and scale < 2.35e38
        and kv.data_ptr() % 16 == 0
        and all(x % 8 == 0 for x in kv.stride()[:3])
        and kv.stride(2) <= 2147483647
    )
    pair_tiles = register_prefill and logical_regions >= 2 * r
    padded_table = (
        logical_regions > 0 and table.size(1) * (kv.size(2) // 8) > 2 * logical_regions
    )
    row_plan = (
        pair_tiles
        and r <= 513
        and padded_table
        and logical_regions <= min(num_regions, 4 * rows, 32768)
    )
    direct_decode = (
        not pre
        and (
            rows <= 48
            or (groups > 1 and rows <= 96)
            or (rows >= 192 and kv.size(2) == 16)
        )
        and r >= 32
        and num_regions < (1 << 28)
        and kv.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in kv.stride()[:3])
        and kv.stride(2) <= 2147483647
    )
    small = (
        pre
        and bq == 1
        and 0 < rows <= 32
        and r <= 32
        and num_regions < (1 << 28)
        and kv.data_ptr() % 16 == 0
        and all(x % 8 == 0 for x in kv.stride()[:3])
        and kv.stride(2) <= 2147483647
    )
    short_tile = (
        pre
        and bq == 4
        and 32 < rows < 256
        and r <= 64
        and table.size(1) * (kv.size(2) // 8) <= 64
        and 1.1754944e-38 <= scale < 2.35e38
        and kv.data_ptr() % 16 == 0
        and all(x % 8 == 0 for x in kv.stride()[:3])
        and kv.stride(2) <= 2147483647
    )
    logical_span = table.size(1) * (kv.size(2) // 8)
    logical_pack = (
        register_prefill
        and not row_plan
        and logical_span <= 1024
        and len(table) * logical_span <= min(4 * rows, 32768)
    )
    reads_page_table = direct_decode or small or short_tile or logical_pack
    if small:
        splits = 1
    meta = (
        None
        if reads_page_table
        else torch.empty_like(
            ids, dtype=torch.int64, memory_format=torch.contiguous_format
        )
    )
    good = None
    if pre:
        flag_count = 1 + 2 * tiles.size(1) + int(row_plan) if pair_tiles else 1
        good = torch.empty(flag_count, device=q.device, dtype=torch.int32)

    # For mixed-length MTP batches, choose the number of KV partitions on the device.
    adaptive_decode = (
        not pre
        and (query_len > 1 or medium_long)
        and 64 <= rows <= 1536
        and rows >= 16 * query_len * groups
        and r >= 256
        and splits <= 4
        and kv.size(2) == 16
        and kv.stride(2) == 384
        and kv.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in kv.stride()[:3])
        and ((h == 16 and groups in (1, 2, 4)) or (h == 8 and groups == 1))
        and q.stride(1) == out.stride(1) == 192
        and q.stride(0) % 2 == 0
        and q.data_ptr() % 4 == 0
    )
    split_capacity = (8 if rows <= 256 else 4) if adaptive_decode else splits
    row_splits = (
        torch.empty(rows + 1, device=q.device, dtype=torch.int32)
        if adaptive_decode
        else None
    )
    sample_in_prepare = (
        adaptive_decode and h == 16 and groups == 1 and not direct_decode
    )
    gs, gh = gate.stride() if gate is not None else (0, 0)
    tmp = (
        torch.empty(
            (rows, split_capacity, h, 192), device=q.device, dtype=torch.float32
        )
        if split_capacity > 1
        else out
    )
    fragment_partials = not pre and 2 <= splits <= 16
    stats_shape = (
        (rows, split_capacity, h, 2)
        if (fragment_partials or adaptive_decode)
        else (rows, splits, h)
    )
    stats = (
        torch.empty(stats_shape, device=q.device, dtype=torch.float32)
        if split_capacity > 1
        else out
    )
    counts = (
        torch.empty(rows, device=q.device, dtype=torch.int32)
        if bq > 1 and not (short_tile or logical_pack)
        else None
    )
    s0, s1 = tiles.stride() if pre else (0, 0)

    vargs = (
        args(
            ValidateArgs,
            (tiles, owners, good),
            rows,
            tiles.shape[1],
            s0,
            s1,
            int(row_plan),
        )
        if pre
        else None
    )
    rargs = None
    if bq > 1 and not (short_tile or logical_pack):
        rargs = args(
            RegionArgs,
            (ids, positions, owners, table, tiles, good, meta, counts),
            r,
            ids.stride(0),
            s0,
            s1,
            table.stride(0),
            table.size(1),
            len(table),
            len(kv),
            kv.size(2),
            tiles.shape[1],
            padded_table,
            pair_tiles,
            row_plan,
        )
    sargs = None
    if not (short_tile or logical_pack) and bq == 1 and not reads_page_table:
        sort_width = order
        if order and not pre and groups == 1 and rows >= 32 and 2 <= splits <= 4:
            sort_width = min(sort_width, 128)
        width = _next_power_of_2(r)
        if sort_width:
            width = min(width, sort_width)
        sargs = args(
            SingleRegionArgs,
            (
                ids,
                positions,
                owners,
                table,
                active,
                meta,
                row_splits if sample_in_prepare else None,
            ),
            rows,
            r,
            kv.size(2),
            len(kv),
            len(table),
            table.size(1),
            groups,
            query_len,
            ids.stride(0),
            table.stride(0),
            int(pre),
            width,
            int(bool(order)),
            int(num_regions < (1 << 28)),
            int(sample_in_prepare),
        )

    def prepare():
        stream = torch.cuda.current_stream().cuda_stream
        if pre:
            check(lib.validate_tiles(C.byref(vargs), stream))
        if short_tile or logical_pack:
            return
        if bq > 1:
            check(lib.prepare_tc01(C.byref(rargs), bq, stream))
            return
        if sargs is not None:
            check(lib.prepare_single_regions(C.byref(sargs), stream))

    buffers = (
        q,
        kv,
        gate,
        out,
        meta,
        positions,
        tiles,
        counts,
        good,
        active,
        tmp,
        stats,
    )
    margs = args(
        MainArgs,
        buffers,
        rows,
        h,
        groups,
        r,
        kv.size(2),
        splits,
        tiles.shape[1] if pre else 0,
        clear or gate is not None,
        s0,
        s1,
        *q.stride()[:2],
        *out.stride()[:2],
        gs,
        gh,
        *kv.stride()[:3],
        scale,
        fragment_partials,
        wide_decode,
        row_plan,
        ids.data_ptr() if reads_page_table else None,
        table.data_ptr() if reads_page_table or row_plan else None,
        ids.stride(0),
        table.stride(0),
        len(kv),
        table.size(1),
        query_len,
    )
    if (
        not pre
        and groups == 1
        and rows >= 192
        and 2 <= query_len <= 8
        and splits == 1
        and not adaptive_decode
        and r >= 128
        and kv.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in kv.stride()[:3])
        and kv.stride(2) <= 2147483647
        and 1.1754944e-38 <= scale < 2.35e38
    ):
        request_done = torch.empty(
            rows // query_len, device=q.device, dtype=torch.int32
        )
        margs.request_done = request_done.data_ptr()
        margs.request_ids = ids.data_ptr()
        margs.request_table = table.data_ptr()
        margs.tensor_refs += (request_done, ids, table)
    if (
        pre
        and bq == 8
        and h == 16
        and groups == 1
        and gate is None
        and not register_prefill
        and not (small or short_tile)
    ):
        ws8_retry = torch.empty(2 * tiles.size(1), device=q.device, dtype=torch.int32)
        margs.request_done = ws8_retry.data_ptr()
        margs.tensor_refs += (ws8_retry,)
    if adaptive_decode:
        margs.row_splits = row_splits.data_ptr()
        margs.split_capacity = split_capacity
        margs.tensor_refs += (row_splits,)
    if reads_page_table:
        margs.tensor_refs += (ids, table)

    def main():
        stream = torch.cuda.current_stream().cuda_stream
        if small or short_tile:
            check(
                lib.tiny_prefill(C.byref(margs), owners.data_ptr(), len(table), stream)
            )
            return
        check(lib.launch_attention(C.byref(margs), bq, pre, stream))

    def merge():
        stream = torch.cuda.current_stream().cuda_stream
        if fragment_partials or adaptive_decode:
            check(lib.launch_fragment_merge(C.byref(margs), stream))
            return
        check(lib.launch_normalized_merge(C.byref(margs), pre, stream))

    if register_prefill:
        # Bound the packed KV planes to 192 MiB. Oversized working sets use the paged main.
        addressable = table.numel() * (kv.size(2) // 8)
        capacity = (
            addressable
            if logical_pack
            else min(num_regions, addressable, 4 * rows, 32768)
        )

        def workspace(*shape):
            return torch.empty(shape, device=q.device, dtype=torch.int32)

        lookup = None if logical_pack else workspace(num_regions)
        size = workspace(1)
        register_args = args(
            RegisterArgs,
            (
                lookup,
                None if logical_pack else workspace(capacity),
                size,
                workspace(rows, r),
                workspace(rows),
                workspace(capacity, 1536),
                workspace(max((rows + 1) // 2, 2 * tiles.size(1))),
            ),
            capacity,
            pair_tiles,
        )
        if logical_pack:
            register_args.owners = owners.data_ptr()
            register_args.tensor_refs += (owners,)
            register_args.span = logical_span
        dense_lengths = workspace(len(table)) if row_plan else None
        if row_plan:
            rargs.dense_lengths = dense_lengths.data_ptr()
            margs.tensor_refs += (table,)
            rargs.lookup = register_args.map
            rargs.unique = register_args.unique
            rargs.size = register_args.size
            rargs.row_ids = register_args.ids
            rargs.row_counts = register_args.counts
            rargs.capacity = capacity

        def register_launch(preparing):
            check(
                lib.repack_op(
                    C.byref(margs),
                    C.byref(register_args),
                    preparing,
                    torch.cuda.current_stream().cuda_stream,
                )
            )

        def prepare_registers():
            prepare()
            if not logical_pack:
                lookup.zero_()
                size.zero_()
            if row_plan:
                dense_lengths.zero_()
                check(
                    lib.prepare_register_rows(
                        C.byref(rargs), rows, torch.cuda.current_stream().cuda_stream
                    )
                )
            register_launch(True)

        return prepare_registers, lambda: register_launch(False)

    steps = (main,) if direct_decode or small else (prepare, main)
    return steps + ((merge,) if split_capacity > 1 else ())


def _check(query, cache, regions, table, positions, output):
    rows, heads, dim = query.shape
    if (
        not query.is_cuda
        or "810E" not in torch.cuda.get_device_name(query.device).upper()
    ):
        raise ValueError("Step5 tc01 requires a ZW810E device")
    expected = [
        (query, torch.bfloat16, 3),
        (cache, torch.bfloat16, 4),
        (output, torch.bfloat16, 3),
        (regions, torch.int64, 2),
        (table, torch.int32, 2),
        (positions, torch.int64, 1),
    ]
    if any(
        t.device != query.device
        or t.dtype != dtype
        or t.ndim != ndim
        or t.stride(-1) != 1
        for t, dtype, ndim in expected
    ):
        raise ValueError("unexpected Step5 tensor device, dtype, rank or inner stride")
    if (
        output.shape != query.shape
        or heads not in (8, 16)
        or dim != 192
        or cache.size(3) != 384
        or cache.size(2) not in (16, 32, 64, 128)
        or not cache.size(0)
        or not cache.size(1)
        or not table.numel()
        or regions.size(0) != rows
        or not 0 < regions.size(1) <= 513
        or positions.shape != (rows,)
    ):
        raise ValueError("unexpected Step5 paged attention geometry")


def _prefill_stages(
    query,
    cache,
    regions,
    table,
    owners,
    positions,
    tiles,
    output,
    logical_regions,
    scale,
    query_tile=0,
):
    _check(query, cache, regions, table, positions, output)
    if (
        cache.size(1) != 1
        or owners.shape != (len(query),)
        or owners.dtype != torch.int64
        or owners.device != query.device
        or not owners.is_contiguous()
        or tiles.ndim != 2
        or tiles.size(0) != 2
        or tiles.dtype != torch.int32
        or tiles.device != query.device
        or (len(query) > 0 and not 0 < tiles.size(1) <= len(query))
        or logical_regions <= 0
        or query_tile not in (0, 1, 2, 4, 8)
    ):
        raise ValueError("unexpected Step5 prefill owner, tile or capacity")
    rows = len(query)
    tile = query_tile or (1 if rows <= 32 else 4)
    splits = 1
    if not query_tile and 0 < rows <= 32 and regions.size(1) >= 16:
        # Small batches can issue independent KV partitions in parallel on tc01.
        width = regions.size(1)
        work = _cdiv(width, 8)
        if width < 64 and rows * work > 96:
            work = _cdiv(width, 16)
        splits = min(64, work, _cdiv(192, rows))
    if (
        not query_tile
        and query.size(1) == 8
        and len(query) >= 256
        and cache.data_ptr() % 16 == 0
        and all(stride % 8 == 0 for stride in cache.stride()[:3])
        and cache.stride(2) <= 2147483647
        and 1.1754944e-38 <= scale < 2.35e38
    ):
        tile = 8
    return _stages(
        query,
        cache,
        regions,
        table,
        positions,
        output,
        scale,
        owners=owners,
        tiles=tiles,
        bq=tile,
        splits=splits,
        logical_regions=logical_regions,
    )


def _decode_stages(
    query,
    cache,
    regions,
    table,
    positions,
    active,
    output,
    scale,
    query_len=1,
    clear_inactive=True,
    gate=None,
    paired=True,
):
    _check(query, cache, regions, table, positions, output)
    rows = len(query)
    groups = cache.size(1)
    if (
        query_len < 1
        or rows % (query_len * groups)
        or len(table) < rows // (query_len * groups)
        or active.shape != (rows,)
        or active.dtype != torch.bool
        or active.device != query.device
        or not active.is_contiguous()
    ):
        raise ValueError("unexpected Step5 decode request or active-row layout")
    if gate is not None and (
        gate.device != query.device
        or gate.dtype != query.dtype
        or gate.shape != (rows // groups, groups * query.size(1))
    ):
        raise ValueError("unexpected Step5 decode gate")
    # Enough independent blocks for short batches, fewer merges for large ones.
    if rows == 1 and regions.size(1) >= 256:
        splits = min(128, _cdiv(regions.size(1), 4))
    elif 1 <= rows <= 4 and 32 <= regions.size(1) < 256:
        splits = _cdiv(regions.size(1), 8)
    else:
        splits = min(
            _cdiv(regions.size(1), 16),
            max(1, min(32, _cdiv(192, max(1, rows)))),
        )
    # A third in-flight KV partition helps mid-sized batches on 16-token pages.
    if (
        groups == 1
        and cache.size(2) == 16
        and 144 <= rows < 192
        and regions.size(1) >= 256
    ):
        splits = max(splits, 3)
    # Two regions per page give direct loads little spatial reuse. Allow up to
    # sixteen independent warps per CU on large batches to cover the read latency.
    if rows >= 192 and cache.size(2) == 16 and regions.size(1) >= 64:
        splits = max(splits, min(4, _cdiv(1024, rows)))
    # A bounded page table lets MTP rows share their KV tile in one partition.
    if (
        groups == 1
        and rows >= 384
        and 2 <= query_len <= 8
        and regions.size(1) >= 128
        and table.size(1) * (cache.size(2) // 8) <= 513
        and cache.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in cache.stride()[:3])
        and cache.stride(2) <= 2147483647
        and 1.1754944e-38 <= scale < 2.35e38
    ):
        splits = 1
    return _stages(
        query,
        cache,
        regions,
        table,
        positions,
        output,
        scale,
        active=active,
        gate=gate,
        query_len=query_len,
        clear=clear_inactive,
        splits=splits,
        order=512,
    )


def prefill(
    query,
    cache,
    regions,
    table,
    owners,
    positions,
    tiles,
    output,
    logical_regions,
    scale,
    query_tile=0,
):
    with torch.cuda.device(query.device):
        stages = _prefill_stages(
            query,
            cache,
            regions,
            table,
            owners,
            positions,
            tiles,
            output,
            logical_regions,
            scale,
            query_tile,
        )
        if query.size(0):
            for stage in stages:
                stage()


def decode(
    query,
    cache,
    regions,
    table,
    positions,
    active,
    output,
    scale,
    query_len=1,
    clear_inactive=True,
    gate=None,
    paired=True,
):
    with torch.cuda.device(query.device):
        stages = _decode_stages(
            query,
            cache,
            regions,
            table,
            positions,
            active,
            output,
            scale,
            query_len,
            clear_inactive,
            gate,
            paired,
        )
        if query.size(0):
            for stage in stages:
                stage()
