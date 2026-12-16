# SPDX-License-Identifier: Apache-2.0
"""Compare Step-5 score, SWA and stable Top-K on one Zhenwu M890 device."""

import argparse
import importlib.util
import inspect
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch


def compare(baseline, candidate, *, atol=0):
    torch.testing.assert_close(baseline(), candidate(), rtol=0, atol=atol)
    calls_per_replay = 32
    graphs = []
    for call in (baseline, candidate):
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(calls_per_replay):
                call()
        graphs.append(graph)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = [[], []]
    for repeat in range(9):
        for index in (0, 1) if repeat % 2 == 0 else (1, 0):
            graphs[index].replay()
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) * 1000 / calls_per_replay)
    return tuple(round(median(values), 3) for values in samples)


def swa(rows, window):
    from vllm.models.step5.nvidia.ops.swa_decode import swa_decode_gated

    requests = rows // 4
    history, pages = 65536, 12
    shape = (rows, 16, 192)
    query = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(shape[:2], device="cuda", dtype=torch.bfloat16)
    expected, actual = torch.empty_like(query), torch.empty_like(query)
    key, value = torch.randn(
        requests * pages, 2, 64, 1, 192, device="cuda", dtype=torch.bfloat16
    ).unbind(1)
    table = torch.zeros(requests, history // 64 + 1, device="cuda", dtype=torch.int32)
    table[:, -pages:] = torch.randperm(
        requests * pages, device="cuda", dtype=torch.int32
    ).view(requests, pages)
    lengths = history - torch.randint(
        0, 64, (requests,), device="cuda", dtype=torch.int32
    )
    original = inspect.unwrap(swa_decode_gated)
    assert original is not swa_decode_gated
    args = (query, key, value, table, lengths, gate)
    config = dict(scale=192**-0.5, window=window, query_len=4, splits=1, pack=1)

    def baseline():
        original(*args, expected, **config)
        return expected

    def candidate():
        swa_decode_gated(*args, actual, **config)
        return actual

    atol = 0.00390625 if rows == 64 and window == 512 else 0
    return compare(baseline, candidate, atol=atol)


def topk(rows, regions):
    from vllm_sail.models.step5.ops import selector_v2

    scores = torch.randn(rows, regions, device="cuda")
    scores[::3].mul_(4).round_()
    lengths = torch.tensor([4096, 8192, 9216, 2048, 10000], device="cuda")
    current = lengths.repeat((rows + 4) // 5)[:rows]

    def candidate():
        return selector_v2.select_regions(scores, current, 512, sort=False)

    def baseline():
        with patch.object(selector_v2, "_use_decode_stabilization", return_value=False):
            return candidate()

    return compare(baseline, candidate)


def load_baseline(root, name):
    package = "vllm_sail.models.step5.ops"
    source = root / package.replace(".", "/") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{package}._baseline_{name}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(rows, history, mixed, baseline_launch, candidate_launch):
    requests, pages, capacity = rows // 4, 1024, 8192
    query = (torch.rand(rows, 1, 8, 256, device="cuda") / 4).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 8, device="cuda")
    key = torch.empty_strided(
        (pages, 8, 256), (1179648, 256, 1), device="cuda", dtype=torch.uint8
    )
    key.copy_(
        (torch.rand(key.shape, device="cuda") / 4).to(query.dtype).view(torch.uint8)
    )
    table = torch.randint(
        pages, (requests, capacity // 8), device="cuda", dtype=torch.int32
    )
    slots = torch.arange(rows, device="cuda")
    lengths = torch.full((requests,), history, device="cuda", dtype=torch.int64)
    if mixed:
        slots[::7] = -1
        lengths[1::4] = max(4, history // 32)
        table[::3, ::11] = -1

    workers = (78 + rows - 1) // rows
    grid = (workers, rows)

    def prepare(launch):
        outputs = (
            torch.full((rows, capacity), 12345.0, device="cuda"),
            *(
                torch.empty(rows, device="cuda", dtype=dtype)
                for dtype in (
                    torch.bool,
                    torch.int64,
                    torch.int64,
                    torch.int32,
                    torch.int32,
                )
            ),
        )
        run = launch[grid]

        def call():
            run(
                query,
                weights,
                key,
                table,
                slots,
                lengths,
                *outputs,
                *query.stride()[:2],
                *weights.stride()[:2],
                table.shape[1],
                table.stride(0),
                slots.stride(0),
                lengths.stride(0),
                pages,
                8,
                key.stride(0),
                capacity,
                capacity,
                8,
                128,
                workers,
                1,
                4,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return outputs

        return call

    return compare(prepare(baseline_launch), prepare(candidate_launch))


def compare_score(baseline_root):
    from vllm_sail.models.step5.ops import soft_fp8

    baseline = load_baseline(baseline_root, "soft_fp8")
    baseline_kernel = load_baseline(baseline_root, "sparse_attention_opt")
    original = baseline.DirectScoresLaunch(
        baseline._direct_scores, baseline._direct_scores, (0,)
    )
    original._resident_kernel = lambda: baseline_kernel._direct_scores_resident
    candidate = soft_fp8.DirectScoresLaunch(
        soft_fp8._direct_scores, soft_fp8._direct_scores, (0,)
    )
    for rows, history in ((64, 65536), (96, 65536), (96, 8192), (128, 65536)):
        for mixed in (False, True):
            torch.manual_seed(21)
            timings = score(rows, history, mixed, original, candidate)
            print(
                f"score rows={rows} history={history} mixed={mixed}: {timings}",
                flush=True,
            )


def prefill(rows, regions, requests, original):
    from vllm_sail.models.step5.ops import score_pipeline, sparse_attention_opt

    torch.manual_seed(rows + regions + requests)
    query = (torch.randn(rows, 1, 4, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 4, device="cuda")
    pages = (regions + 31) // 32
    packed = torch.empty(requests * pages, 32 * 260, device="cuda", dtype=torch.uint8)
    packed[:, :8192].copy_(
        (torch.rand(requests * pages, 8192, device="cuda") / 4)
        .to(query.dtype)
        .view(torch.uint8)
    )
    packed[:, 8192:].view(torch.float32).fill_(1)
    packed = packed.view(-1, 32, 1, 260)
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    size = rows // requests
    lengths = ((row // size) * regions // requests + (row % size) // 8).clamp_max(
        regions
    )
    starts = tuple(range(0, rows + 1, size))
    chunks = [(start, min(rows, start + 4096)) for start in range(0, rows, 4096)]

    def run(config):
        kernel, group_rows, warps, grid_cap, unit_scales = config
        spans = torch.tensor(
            [
                (begin + first, count, owner)
                for begin, _, entries in score_pipeline.packed_spans(
                    starts, [end - begin for begin, end in chunks], group_rows
                )
                for first, count, owner in entries
            ],
            device="cuda",
            dtype=torch.int32,
        )

        def call():
            return kernel(
                query,
                weights,
                packed,
                lengths,
                spans,
                regions,
                pages,
                4,
                1,
                group_rows=group_rows,
                warps=warps,
                grid_cap=grid_cap,
                **({"unit_scales_h4": True} if unit_scales else {}),
            )

        return call

    group_rows = 32 if rows >= 8192 and regions >= 4096 else 16
    return compare(
        run((original.grouped_paged_logits, 16, 2, 32, False)),
        run(
            (
                sparse_attention_opt.grouped_paged_logits,
                group_rows,
                4 if group_rows == 32 else 2,
                16,
                True,
            )
        ),
    )


def compare_prefill(baseline_root):
    original = load_baseline(baseline_root, "sparse_attention_opt")
    for rows, regions, requests in (
        (12288, 8192, 4),
        (8192, 4103, 16),
        (4096, 2048, 4),
    ):
        timings = prefill(rows, regions, requests, original)
        print(
            f"prefill rows={rows} regions={regions} requests={requests}: {timings}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kernel",
        choices=("all", "swa", "topk", "score", "prefill"),
        default="all",
        nargs="?",
    )
    parser.add_argument(
        "--baseline-source", type=Path, help="Baseline checkout for score and prefill"
    )
    args = parser.parse_args()
    if args.kernel in ("score", "prefill") and args.baseline_source is None:
        parser.error(f"{args.kernel} requires --baseline-source")

    import triton

    import vllm_sail

    os.environ["VLLM_SAIL_STEP5_FUSED_SWA_DECODE"] = "1"
    os.environ["VLLM_SAIL_STEP5_DSA_SELECTOR_PPU"] = "1"
    os.environ["VLLM_SAIL_STEP5_DSA_SCORE_DECODE"] = "v2"
    assert torch.cuda.get_device_capability() == (8, 9)
    vllm_sail.register_out_of_tree()
    print(
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} triton={triton.__version__}"
    )
    print("median per invocation (baseline, candidate), microseconds")
    if args.kernel in ("all", "swa"):
        for rows, window in ((64, 512), (32, 512), (64, 256)):
            torch.manual_seed(5)
            print(f"swa rows={rows} window={window}: {swa(rows, window)}", flush=True)
    if args.kernel in ("all", "topk"):
        for rows, regions in ((64, 131072), (128, 32768), (64, 16384)):
            torch.manual_seed(165)
            print(
                f"topk rows={rows} regions={regions}: {topk(rows, regions)}", flush=True
            )
    if args.baseline_source is not None and args.kernel in ("all", "score"):
        compare_score(args.baseline_source)
    if args.baseline_source is not None and args.kernel in ("all", "prefill"):
        compare_prefill(args.baseline_source)


if __name__ == "__main__":
    main()
