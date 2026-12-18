# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark the installed SAIL sampler patch against stock vLLM.

Run from the repository root on an idle Zhenwu M890 with vLLM and SAIL installed::

    CUDA_VISIBLE_DEVICES=0 python benchmarks/kernels/benchmark_topk_topp_sparse_histogram.py

Add ``--filter-only`` to exclude the levels kernel and ``--distribution hot-bin``
to test histogram contention. The script never starts or contacts a server.
"""

import argparse
import json
import math
import statistics
import struct
import sys
from pathlib import Path


def _make_logits(torch, args):
    device = "cuda:0"
    ids = torch.arange(args.vocab, dtype=torch.float32, device=device)
    shape = (args.rows, args.vocab)
    if args.distribution == "hot-bin":
        row = -0.5 - ids.remainder(4096) * (2.0**-22)
        row[0] = 0.0
        return row.expand(shape).contiguous()
    if args.distribution == "ties":
        return torch.zeros(shape, dtype=torch.float32, device=device)
    g = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(shape, dtype=torch.float32, device=device, generator=g)
    if args.distribution == "gauss":
        return x.mul_(0.1)
    return x.mul_(0.5).sub_(ids * args.decay)


def _assert_bits(torch, actual, expected):
    torch.testing.assert_close(
        actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


def _run_mode(args, torch, modules, logits, p, mode, expected, capture, prepare):
    if mode == "graph":
        graphs = [
            capture(torch, mod, logits, p, filter_only=args.filter_only)
            for mod in modules
        ]
        inputs = [(x, static_p) for _, x, static_p in graphs]
    else:
        inputs = [(torch.empty_like(logits), p.clone()) for _ in modules]

    def staged_launch(i):
        module = modules[i]
        x, static_p = inputs[i]
        x.copy_(logits)
        static_p.copy_(p)
        if args.filter_only:
            launch = prepare(torch, module, x, static_p)
        if mode == "graph":
            return graphs[i][0].replay
        if args.filter_only:
            return launch
        return lambda: module.apply_top_k_top_p_triton(x, None, static_p)

    # Check both timed code paths against independently loaded stock eager.
    for i in range(len(modules)):
        staged_launch(i)()
        _assert_bits(torch, inputs[i][0], expected)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = [[], []]
    for sample in range(args.warmups + args.iters):
        for i in ((0, 1) if sample % 2 == 0 else (1, 0)):
            launch = staged_launch(i)
            # Input reset, and levels for --filter-only, precede the start event.
            start.record()
            launch()
            end.record()
            end.synchronize()
            if sample >= args.warmups:
                times[i].append(start.elapsed_time(end))

    stock, sail = map(statistics.median, times)
    p95 = [sorted(samples)[math.ceil(0.95 * len(samples)) - 1] for samples in times]
    print(
        json.dumps(
            dict(
                mode=mode,
                scope="filter" if args.filter_only else "operator",
                stock_p50_ms=stock,
                sail_p50_ms=sail,
                stock_p95_ms=p95[0],
                sail_p95_ms=p95[1],
                p50_speedup=stock / sail,
                samples=args.iters,
                bitwise_match=True,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=108)
    parser.add_argument("--vocab", type=int, default=163840)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--filter-only", action="store_true")
    parser.add_argument(
        "--distribution", choices=("exp", "gauss", "hot-bin", "ties"), default="exp"
    )
    args = parser.parse_args()
    if not (1 <= args.rows <= 4096 and 1 < args.vocab < 1 << 20):
        parser.error("require 1 <= rows <= 4096 and 1 < vocab < 1048576")
    if not (0.0 < args.top_p < 1.0 and args.iters > 0 and args.warmups >= 0):
        parser.error("require 0 < top-p < 1, positive iters and nonnegative warmups")
    # Validate the value the sampler will actually see, before any device use.
    top_p_fp32 = struct.unpack("<f", struct.pack("<f", args.top_p))[0]
    if not 0.0 < top_p_fp32 < 1.0:
        parser.error("top-p must remain strictly between 0 and 1 as float32")

    # A script-path invocation otherwise searches benchmarks/kernels, not the
    # checkout containing tests/support/topk_topp.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    import vllm

    from tests.support.topk_topp import (
        capture_sampler,
        load_sampler_pair,
        prepare_filter,
    )

    if not torch.cuda.is_available():
        parser.error("an accessible PPU is required")
    with torch.cuda.device(0), torch.inference_mode():
        modules = load_sampler_pair()
        logits = _make_logits(torch, args)
        p = torch.full(
            (args.rows,), top_p_fp32, dtype=torch.float32, device=logits.device
        )
        expected = modules[0].apply_top_k_top_p_triton(logits.clone(), None, p)
        print(
            json.dumps(
                dict(
                    device=torch.cuda.get_device_name(0),
                    torch_version=torch.__version__,
                    vllm_version=vllm.__version__,
                    rows=args.rows,
                    vocab=args.vocab,
                    top_p=args.top_p,
                    top_p_fp32=top_p_fp32,
                    distribution=args.distribution,
                    decay=args.decay,
                    seed=args.seed,
                )
            ),
            flush=True,
        )
        modes = ("eager", "graph") if args.mode == "both" else (args.mode,)
        for mode in modes:
            _run_mode(
                args,
                torch,
                modules,
                logits,
                p,
                mode,
                expected,
                capture_sampler,
                prepare_filter,
            )


if __name__ == "__main__":
    main()
