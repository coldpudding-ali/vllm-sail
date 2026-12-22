# Kernel Benchmarks

These tools measure PPU kernels and generate workload-specific tuning data.
Prepare the [SAIL environment](../docs/getting_started/installation.md) before
running them. They require a PPU device and are separate from the CPU unit tests.

| Tool | Purpose |
| --- | --- |
| [`kernels/benchmark_ep_scatters.py`](kernels/benchmark_ep_scatters.py) | Expert-parallel scatter correctness and latency checks |
| [`kernels/benchmark_per_token_fp8.py`](kernels/benchmark_per_token_fp8.py) | Dynamic per-token FP8 quantization on Zhenwu M890, comparing HGGC with the vLLM operator |
| [`kernels/benchmark_kimi_k3_attn_res.py`](kernels/benchmark_kimi_k3_attn_res.py), [`kernels/sweep_kimi_k3_attn_res.sh`](kernels/sweep_kimi_k3_attn_res.sh) | Kimi-K3 AttnRes Triton kernel A/B (upstream vs cb96715 kernel body) and `(BLOCK_L, num_warps, num_stages)` sweep over `num_blocks` × tokens for launch-table tuning |
| [Fused MoE tuning](kernels/fusedmoe_tuning_tools/README.md) | Compile candidate Triton configurations, profile them and select configurations for a workload |
| [`vllm_sail/benchmarks/serve.py`](../vllm_sail/benchmarks/serve.py) | Profiling-aware serving benchmark (`python -m vllm_sail.benchmarks.serve`, supporting `--skip-first-concurrency` with SDK `model_prof`) |

Record the PPU card, SAIL SDK and PyTorch versions, vLLM revision, tensor shapes
and precision with benchmark results. Validate numerical correctness before
using a tuning result in a deployment. Keep machine-specific profiles and raw
measurement data outside version control; review reusable tuning configurations
before adding them to the package.

## Per-token FP8 quantization

Rebuild `vllm_sail._C` with the SAIL SDK and run from the repository root on
Zhenwu M890. The device tests cover all 32,640 nonnegative finite BF16 row
maxima. The benchmark checks FP8 bytes and FP32 scale bits against
`_C.dynamic_per_token_scaled_fp8_quant` before timing each shape.

```bash
python -m pytest tests/e2e/test_per_token_fp8.py -q
python benchmarks/kernels/benchmark_per_token_fp8.py \
    --output /tmp/per_token_fp8.json
```

For a quick correctness check use `--check-only --rows 1 1025 --widths 1 1025 1040 4096`.
`--widths` accepts any positive K. The default sweep covers 11 sample widths
and 11 row counts from 1 to 32,768. Each mode uses preallocated input and
output tensors. Eager timing
queues individual calls. Graph timing replays a captured batch. Both use
device events and alternate backend order across nine rounds of 20 calls.
JSON includes individual samples, median and p90 in microseconds per call.
Speedup is the vLLM median divided by the HGGC median, so values above 1
favor HGGC.

Use `--offsets` to benchmark contiguous views. Each pair specifies the number
of BF16 input elements and FP8 output elements to skip. Both backends use
the same offsets. This sweep covers 45 input-offset cases, 15 output-offset
cases and 30 aligned controls in each mode.

```bash
python benchmarks/kernels/benchmark_per_token_fp8.py \
    --rows 1 1025 4000 --widths 1024 1536 2048 3072 6144 \
    --offsets 1,0 2,0 4,0 0,1 8,0 0,8 --output /tmp/per_token_fp8_views.json
```

The benchmark invokes both operators directly. On Zhenwu M890, vLLM SAIL
automatically uses HGGC for eager dynamic per-token quantization of contiguous
2D BF16 inputs with E4M3FN output. Calls with token padding, explicit scales
or scale bounds and calls traced by torch.compile keep the upstream path.
