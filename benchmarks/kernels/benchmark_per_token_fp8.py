# SPDX-License-Identifier: Apache-2.0
"""Compare the HGGC and vLLM per-token FP8 ops with identical BF16 inputs.

Both operators write preallocated outputs. Event timings exclude allocation,
input generation, graph capture and validation. Both operators are called
directly for every batch size and positive row width.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

WIDTHS = (384, 1024, 1025, 1040, 1536, 2048, 3072, 4096, 5120, 6144, 8192)
ROWS = (1, 128, 511, 512, 1023, 1024, 1025, 2048, 4000, 16000, 32768)


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def offset_pair(value):
    try:
        src, dst = map(int, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected INPUT,OUTPUT offsets") from exc
    if min(src, dst) < 0:
        raise argparse.ArgumentTypeError("offsets must be nonnegative")
    return src, dst


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=positive, default=ROWS)
    parser.add_argument("--widths", nargs="+", type=positive, default=WIDTHS)
    parser.add_argument(
        "--modes", nargs="+", choices=("eager", "graph"), default=("eager", "graph")
    )
    parser.add_argument(
        "--offsets",
        nargs="+",
        type=offset_pair,
        default=((0, 0),),
        metavar="INPUT,OUTPUT",
        help="Start offsets in BF16 input and FP8 output elements (default 0,0)",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=180)
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--iterations", type=positive, default=20)
    parser.add_argument("--rounds", type=positive, default=9)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Write metadata and per-round timings to JSON"
    )
    return parser.parse_args(argv)


def check_bits(torch, label, expected, actual):
    if torch.equal(expected, actual):
        return
    different = torch.ne(expected, actual).flatten()
    # Report one mismatch without allocating all differing coordinates.
    index = different.to(torch.uint8).argmax().item()
    row, col = divmod(index, expected.shape[1])
    raise AssertionError(
        f"{label} mismatch at ({row}, {col}), "
        f"vllm={expected[row, col].item()}, hggc={actual[row, col].item()}, "
        f"mismatches={different.sum().item()}"
    )


def check_outputs(torch, label, outputs):
    (ref_q, ref_s), (q, s) = outputs
    check_bits(
        torch, f"{label} FP32 scale bits", ref_s.view(torch.int32), s.view(torch.int32)
    )
    check_bits(
        torch, f"{label} FP8 bytes", ref_q.view(torch.uint8), q.view(torch.uint8)
    )


def repeat(call, count):
    for _ in range(count):
        call()


def make_batch(torch, call, mode, count):
    if mode == "eager":
        return partial(repeat, call, count)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        repeat(call, count)
    return graph.replay


def measure(torch, call, count):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    call()
    stop.record()
    stop.synchronize()
    us = start.elapsed_time(stop) * 1000 / count
    if not math.isfinite(us) or us <= 0:
        raise RuntimeError(
            "Invalid event time. Increase --iterations and check the device."
        )
    return us


def summarize(samples):
    result = {}
    for backend, times in samples.items():
        result[backend] = {
            "samples_us": times,
            "median_us": statistics.median(times),
            "p90_us": sorted(times)[math.ceil(0.9 * len(times)) - 1],
        }
    result["speedup"] = result["vllm"]["median_us"] / result["hggc"]["median_us"]
    return result


def benchmark_shape(torch, ops, rows, width, args, input_offset=0, output_offset=0):
    def matrix(dtype, offset):
        if not offset:
            return torch.empty((rows, width), dtype=dtype, device="cuda")
        buf = torch.empty(rows * width + offset, dtype=dtype, device="cuda")
        return buf[offset:].view(rows, width)

    shape = f"M={rows} K={width} offsets={input_offset},{output_offset}"
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    x = matrix(torch.bfloat16, input_offset)
    outputs = [
        (
            matrix(torch.float8_e4m3fn, output_offset),
            x.new_empty((rows, 1), dtype=torch.float32),
        )
        for _ in range(2)
    ]
    (ref_q, ref_s), (q, s) = outputs
    calls = {
        "vllm": partial(ops[0], ref_q, x, ref_s, None),
        "hggc": partial(ops[1], x, q, s),
    }
    x.normal_(generator=generator)
    for call in calls.values():
        repeat(call, args.warmup)
    torch.cuda.synchronize()
    check_outputs(torch, f"{shape} warmup", outputs)

    results = []
    for mode in args.modes:
        label = f"{shape} {mode}"
        count = 1 if args.check_only else args.iterations
        batches = {
            name: make_batch(torch, call, mode, count) for name, call in calls.items()
        }
        # Change the input after capture. Poison the two output buffers with
        # distinct values so missing writes cannot pass by reusing warmup data.
        for case in ("special", "normal"):
            x.normal_(generator=generator)
            if case == "special":
                x[0].zero_()
                x[0, 0] = -0.0
                x[1:2].fill_(2**-10)
                x[2:3].fill_(2**-9)
                x[3:4, -1] = float("inf")
                x[4:5, 0] = float("-inf")
                x[5:6, -1] = float("nan")
                x[6:7].fill_(float("nan"))
                x[7:8, -1] = torch.finfo(x.dtype).max
                if rows > 8 and width >= 5:
                    x[8, :5] = x.new_tensor([448, 1.0625, 1.1875, -1.0625, -1.1875])
            for i, (out, scale) in enumerate(outputs):
                out.view(torch.uint8).fill_(0x7F if i else 0xFF)
                scale.fill_(-1 - i)
            for batch in batches.values():
                batch()
            check_outputs(torch, f"{label} {case}", outputs)

        record = {
            "rows": rows,
            "width": width,
            "input_offset": input_offset,
            "output_offset": output_offset,
            "mode": mode,
            "bitwise_equal": True,
        }
        if args.check_only:
            print(f"{label} PASS", flush=True)
        else:
            samples = {name: [] for name in batches}
            for r in range(args.rounds):
                # Alternate the launch order to reduce systematic clock/cache bias.
                for name in reversed(batches) if r % 2 else batches:
                    samples[name].append(measure(torch, batches[name], count))
            check_outputs(torch, f"{label} after timing", outputs)
            record.update(summarize(samples))
            print(
                f"{label} PASS  vLLM {record['vllm']['median_us']:.3f} us  "
                f"HGGC {record['hggc']['median_us']:.3f} us  "
                f"speedup {record['speedup']:.3f}x",
                flush=True,
            )
        results.append(record)
    return results


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    args = parse_args()
    import torch

    from vllm_sail._custom_ops import per_token_fp8_quant_op
    from vllm_sail.native.extensions import import_kernels

    torch.cuda.set_device(args.device)
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This benchmark targets Zhenwu M890 (capability 8.9).")
    import_kernels(strict=True)
    ops = (torch.ops._C.dynamic_per_token_scaled_fp8_quant, per_token_fp8_quant_op())
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": package_version("vllm"),
        "vllm_sail": package_version("vllm-sail"),
        "options": {k: v for k, v in vars(args).items() if k != "output"},
        "results": [],
    }
    print(json.dumps(report), flush=True)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for offsets in args.offsets:
            for width in args.widths:
                for rows in args.rows:
                    report["results"].extend(
                        benchmark_shape(torch, ops, rows, width, args, *offsets)
                    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
