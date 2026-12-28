# Performance baselines

This directory holds per-chip performance baselines. Recipe Light Perf uses
one reviewed `<policy>-<preset>-light-perf.json` file per scenario, a 5% latency
gate and a 35% CV limit. A missing baseline fails regular Nightly. Follow the
[Light Perf guide](../../../ppu/LIGHT_PERF.md) for that workflow.

The sections below cover the manual kernel benchmark in `tests/e2e/perf`.

## Layout

```
baselines/<chip>/<suite>.json
```

* `<chip>` — `810e` (ZW-810E, capability `(8, 0)`) or `890p` (ZW-890P,
  capability `(8, 9)`). The two chips take different quantization and tensor
  -parallel paths, so their baselines are archived separately and **never**
  cross-compared (the store raises on a chip mismatch).
* `<suite>` — `kernel` (`test_kernel_perf.py`).

One JSON document holds every metric of that suite for that chip; see
`tests/e2e/perf/_baseline_store.py` for the authoritative schema
(`SCHEMA_VERSION = 1`).

## Generated kernel baselines

Capture baseline numbers on the target PPU chip. The benchmark records
pending entries for metrics missing from its input baseline. The commands
below write their output outside the checkout. The local `.gitignore` also
excludes new JSON files under this directory from normal staging.

## Promotion flow

1. **First run on a chip** — no baseline file exists. The store writes the
   measured medians with `status="pending"` and every metric reports `PENDING`
   (pending metrics do not fail the benchmark).
2. **Human review** — the benchmark writes the candidate baseline and the
   comparison report (`perf_report.json` / `perf_report.md`). A reviewer
   checks the numbers against the hardware spec, then copies the
   JSON into `baselines/<chip>/<suite>.json`, flips `status` to `"confirmed"`
   and commits it with `git add -f` (baselines are **never** auto-committed —
   the `-f` is the deliberate human act).
3. **Steady state** — the benchmark compares against the confirmed baseline
   using the default bands below. The [baseline store](../_baseline_store.py)
   applies a noise floor and adjusts the bands for higher CV measurements.
   * relative regression `> 10%` → `WARN` in the report,
   * relative regression `> 25%` → `FAIL` in pytest,
   * a still-`pending` metric keeps reporting `PENDING`.

## Updating a baseline

Baselines are maintained by hand. When hardware, firmware, or SDK changes
shift the performance envelope, a developer must:

1. From the repository root on the target PPU chip, use an environment with
   working vLLM, an [editable native vLLM SAIL build](../../../../docs/getting_started/installation.md)
   and the development requirements. Pytest adds the checkout to its Python
   import path. Compare the current measurements against the checked-in
   baseline:

   ```bash
   perf_output=$(mktemp -d)
   VLLM_SAIL_PERF_REPORT_DIR="$perf_output/report" \
     python -m pytest tests/e2e/perf/test_kernel_perf.py -m perf -q -rs \
       --baseline-output-root="$perf_output/baselines"
   ```

2. Read `$perf_output/report/kernel/perf_report.md`. The comparison output
   preserves the stored medians for existing metrics. To capture a fresh
   candidate, use an empty input directory and a separate output path:

   ```bash
   mkdir -p "$perf_output/empty"
   VLLM_SAIL_PERF_REPORT_DIR="$perf_output/capture-report" \
     python -m pytest tests/e2e/perf/test_kernel_perf.py -m perf -q -rs \
       --baseline-root="$perf_output/empty" \
       --baseline-output-root="$perf_output/candidates"
   ```

3. Review `$perf_output/candidates/<chip>/kernel.json` against the hardware
   spec and prior baseline.
4. Copy the reviewed JSON into `baselines/<chip>/<suite>.json`, set every
   metric's `status` to `"confirmed"`, and commit via a dedicated PR with
   `git add -f`.

There is no automatic baseline update. Every baseline change goes through
code review.
