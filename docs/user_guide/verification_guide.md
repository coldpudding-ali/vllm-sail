# Verification Guide

Validate the same package installation, SDK and hardware that will run the
workload. Keep the results of each check separate:

| Check | What it establishes |
| --- | --- |
| CPU unit tests | Python behavior, registration contracts and packaging invariants |
| Source regeneration checks | Generated upstream kernels match their declared inputs |
| HGGC build | Selected sources compile and link for the requested targets |
| Extension imports and strict preflight | Libraries load and representative operations are registered |
| Device correctness tests | Tested kernels match their numerical references on that device |
| Model run | The tested checkpoint and configuration complete inference |
| Benchmark | Performance under the recorded workload and environment |

Passing one check does not imply the later checks pass. A skipped test provides
no execution evidence for that feature.

## 1. Record the environment

After following [Installation](../getting_started/installation.md), run:

```bash
git rev-parse HEAD
python -c "from vllm_sail import collect_env; collect_env()"
python -c "import vllm_sail; print(vllm_sail.__file__)"
```

Record the PPU model and count, SDK version, SAIL PyTorch version, vLLM revision
and plugin revision. Confirm the printed package path points to the installation
being tested. A source checkout can shadow a separately installed native wheel.

Run the four-library import and strict preflight commands in
[Check the installation](../getting_started/installation.md#4-check-the-installation).
Resolve shared-library errors before running a model.

## 2. Run unit tests

From the plugin checkout, using its test environment:

```bash
python -m pytest tests/ut -q
```

The Python 3.12 CPU job uses only `requirements/dev.txt` and selects UT
that need no torch, vLLM, upstream checkout or device. The PPU pin-UT lane runs
the remaining source, installed-runtime and device UT with the exact upstream
checkout prepared. Each UT belongs to one runner tier. Investigate failures
and report skips separately from passing tests.

Compatibility UT may intentionally import the plugin checkout beside installed
vLLM and torch. Record those import paths and set `VLLM_SOURCE_ROOT` to the same
exact upstream revision even when source-marked cases are deselected. This UT
mode does not verify the installed plugin wheel: separately compare its full
package contents with the wheel and run native imports, device tests and models
from that verified installation.

### Check upstream source compatibility

Tests live with the feature they cover, independently of the vLLM release that
introduced them. Tests marked `upstream_source` read a selected vLLM checkout
without importing vLLM, torch or the SDK:

```bash
VLLM_SOURCE_ROOT=/path/to/vllm python -m pytest tests/ut -q -rs \
  -m upstream_source --require-upstream-source
```

`VLLM_SOURCE_ROOT` names the checkout root containing `vllm/__init__.py`.
Without it, ordinary CPU runs skip source-dependent checks. The required-source
option makes a missing or invalid checkout an error, so CI cannot silently
skip these checks. The source tests cover selected upstream call sites, keyword
compatibility, quantization behavior and imported consumer inventories. They do
not establish that module imports, patch installation or device inference work.

### CI jobs

The [CPU UT workflow](../../.github/workflows/ut.yaml) runs automatically on
`pull_request` for PRs targeting `main` or `master` and on `push` to either
branch. It also supports `workflow_dispatch`. The `CPU UT` check gates each PR
on the Python 3.12 result for the PR merge ref, independently of `/ci run`.
PR and manual dispatch runs upload coverage to Codecov with the `cpu-ut` flag.
Push runs still collect coverage but skip the upload because protected branches
require authentication.

An authorized [`/ci run`](../../.github/workflows/ppu-pr-ci.yaml) runs the PPU
hardware lanes on the PR head and reports a separate `PPU CI` status. For PRs
targeting `main` or `master`, `/ci run` skips the duplicate `CPU UT` job; PRs
targeting other branches (such as release branches) still run `CPU UT` inside
`/ci run`. It skips the PPU stages when changes do not affect PPU runtime,
builds or recipes.

| Job | Environment and checks | Failure handling |
| --- | --- | --- |
| CPU UT | Python 3.12; only `requirements/dev.txt`; excludes `upstream_source`, `requires_runtime`, `ppu`, `cap80` and `cap89`; branch coverage | Test failure fails the workflow; coverage-upload failure does not |
| PPU pin UT | Installed vLLM, SAIL PyTorch, profiling tooling and PPU runtime; runs the complementary source/runtime/device UT selection | Missing source or test failure fails the PPU gate |

The selections are disjoint and cover all collected UT. Runtime requirements
must be marked on each mixed-file test, not on its fixture; fully runtime-only
modules can carry a module mark. No-vLLM-only contracts and pure Python logic
remain in the CPU lane. Dependency or platform skips are not passing evidence.

Pin-UT reads the full SHA in
[verified main commit](../../.github/vllm-main-verified.commit), verifies the
upstream checkout and mounts it read-only as `VLLM_SOURCE_ROOT`. It requires
that source path, so source contracts and independent packing references cannot
silently fall back to an absent checkout. Update the pin only after qualifying
that exact revision. Repository branch protection determines the merge gate.

### Upstream post-merge compatibility

The [upstream canary](../../.github/workflows/upstream-canary.yaml) tracks
upstream changes separately from PR checks. It supports manual dispatch and
two daily schedules when enabled. The automatic run can prioritize a release
candidate over upstream `main`. Choose `gear=probe` to test a specific commit.

```bash
# Set VLLM_SHA to the full 40-character upstream commit to test.
gh workflow run upstream-canary.yaml -R vllm-project/vllm-sail --ref main \
  -f gear=probe -f upstream_ref="${VLLM_SHA:?set VLLM_SHA}"
```

Here `--ref` selects SAIL code and `upstream_ref` selects vLLM. Probes share
history and can update tracking issues. Leave `last_green_sha` unset to use
verified controls. Use `force=true` only when fresh evidence is needed for an
already tested revision, since it also bypasses the PPU skip rules.

Read `public-summary.json` in the `upstream-post-merge-public-*` artifact.
Check `gear`, `status`, `commits` and `checks` before interpreting a green run.

- After registration, a full CPU probe runs both patch checks. Read
  `checks.patch_contracts` and `checks.patch_drift` for each status and the
  first failing target. Either failure blocks kernel checks and PPU smoke.
  A failed probe never advances the accepted patch fingerprints.
- When both fail, `triage.stage`, the tracking issue and the `bisect` range
  refer to the contract failure. Contract-only bisect probes skip drift.
  Reproduce the contract check at each endpoint with the command below.
- `daily_pin_bump` uses eligible probe history to open or update a pin PR.
  A `noop` supplies no new test evidence.
- Use `rc_qualify` for a release candidate or release branch. Check the
  individual PPU pin UT and recipe sanity jobs for coverage.

```bash
VLLM_SOURCE_ROOT=/path/to/vllm-at-endpoint python -m pytest \
  tests/ut/test_patch_contracts.py -q -m upstream_source --require-upstream-source
```

### Recipe sanity results

The PR recipe job runs every model policy with a `fast_sanity` tier by default.
PRs on pre-Recipe branches run the legacy Qwen smoke, which is also available
through the manual PPU debug workflow.
Nightly runs Recipe `model_sanity` (GSM8K and micro-E2E). Set
`PPU_RECIPE_PUBLIC_ENABLED=true`; there is no fallback when Recipe CI is disabled.
Leave `models` blank or use `recipe:all` for all runnable policies. Full runs
that build wheels also run the eligible M890 Light Perf policies. Use
`recipe:<slug1,slug2>` for a Model Sanity subset or
`light_perf:deepseek-v4.1-flash` for a single performance policy with
same-run wheels. See the [Recipe CI matrix](../../tests/ppu/README.md)
for PR and Nightly policy coverage.

The runner administrator must
set `PPU_CI_PRIVATE_RESULTS_ROOT` in the runner service environment on every
eligible runner to retain private results after the runtime container exits.
Provision a persistent root that does not overlap with the job workspace or
temporary storage. Results are retained under
`<root>/vllm/logs/vllm-sail/<run_id>-<attempt>/<tier>/<model_key>/`.
The root and the `vllm` and `logs` prefix directories may use mode `0700` or
`0755`. The `vllm-sail` directory and all directories beneath it must use mode
`0700`; retained files use mode `0600`. The `vllm-sail` directory must be
writable by the runner service identity. Pre-create any directories the runner
cannot create. If the configured root resolves to a path ending in `/vllm/logs`,
`vllm-sail` is placed directly inside it without duplicating `vllm/logs`.
Set an operator-managed cleanup policy based on the baseline comparison window
and available space; remove expired run attempts and abandoned staging directories
only when no writer is active.

For K8s pin UT failures, mount the same private results storage and set
`PPU_CI_PRIVATE_RESULTS_ROOT` inside the Actions job container. Failed
attempts retain available worker and cluster logs under
`<root>/vllm/logs/vllm-sail/<run_id>-<attempt>/pin_ut/main-verified/` by default.

The console, job summary, and downloadable summary report the recipe outcome,
retention status (`retained`, `not_configured`, or `failed`), and an allowlisted
recipe failure reason. For example, `server_readiness_timeout` means the server
did not become ready; `gsm8k_gate_failed` means evaluation produced a result
that did not satisfy the golden gate. Unclassified failures report `unknown`.
The nightly job summary and downloadable
artifact also report aggregate GSM8K accuracy, sample counts, golden score,
gate bounds and verdict, micro-E2E verdict, and baseline completeness. They
never include raw results, per-question scores, provenance, or logs. Metrics
that were not produced are reported as unavailable. An unset or empty variable
warns in either tier without changing the recipe verdict; no private baseline
is retained for that run. A configured copy failure still fails either job.
Private retention includes the launcher, container and model-server logs that
were produced, even when a failed recipe did not write a result summary.
`retained` confirms a private copy, not a complete or comparable GSM8K baseline.

### Upstream test reuse

[Module inventories and local reproduction](../../tests/upstream_reuse/README.md)
describe how to select and run whole upstream pytest files. The ordinary PR
suite includes Spec Decoding. The main Nightly schedule and bot dispatches
of `recipe:all` on `main` with a wheel build also run KV Cache and Prefix
Caching. To run just the upstream modules, select `models=upstream_reuse`.
Nightly reuse uses the PR runtime image and wheels from the same run.

The CPU reuse job disables platform plugins and verifies that zero accelerators
are visible. M890 jobs enable the SAIL plugin and check every visible device.
Both use the pinned vLLM tests, validated wheels and the SDK and Torch stack
from the CI image. Each file runs in a fresh process. PPU jobs mount the
offline Hugging Face cache and checkpoint root read-only. A config fixture
can supply metadata for a test that needs no model weights.

Check the job summary for file counts, failures, durations and allocations.
The `reuse-plan-*`, `reuse-shard-*` and `reuse-summary-*` artifacts contain the
plan, per-file logs, JUnit XML, runtime identities and verified results.
The gate rejects missing files, shards or ranks, unexpected skips, and files
without passing tests.

The authorized `/ci run` dispatcher loads workflows from the default branch.
Use `ci-preview` to verify workflow changes before merge. On `main` PRs,
a [verified preview](../../CONTRIBUTING.md#when-a-preview-counts-toward-ppu-ci)
can satisfy `PPU CI` without a separate `/ci run`. Older release
branches keep their single-card launcher or skip reuse if they predate it.

## 3. Run device correctness tests

In the PPU environment, install `requirements/dev.txt`. Use an editable native
plugin build in the checkout, or ensure the test process imports the installed
wheel as described above. Start with activation and the affected feature:

```bash
pytest tests/e2e/test_native_activation.py -q -rs
pytest tests/e2e/test_deepseek_v4_native.py -q -rs
pytest tests/e2e/test_mxfp4_prepare.py -q -rs
pytest tests/e2e/tier_b/test_norm_quant.py -q -rs
```

The [`tests/e2e`](../../tests/e2e) directory also contains linear-attention,
indexer, cache and model-specific kernel tests. Select the relevant tests for
the change; run the full suite when qualifying an environment:

```bash
pytest tests/e2e -q -rs
```

These tests require a real PPU and the applicable SDK libraries. Verify that the
intended tests actually ran. Include dtype, shape, tolerance and device in a
correctness report, and test both architecture targets when claiming both.

Capability markers restrict tests to one chip: `cap80` runs only on compute
capability 8.0 (Zhenwu 810E) and `cap89` only on 8.9 (Zhenwu M890); other
devices skip them. `perf` marks performance benchmarks and `model_e2e` marks
offline model end-to-end tests. Select or exclude them with `-m`, for example
`pytest tests/e2e -q -rs -m "not perf"`.

### GDN fused MTP decode

Run the native GDN MTP accuracy matrix with a native plugin build:

```bash
python -m pytest tests/e2e/gdn/test_gdn_fused_mtp.py -q -rs \
  -o junit_family=xunit1 --junitxml=gdn-mtp-accuracy.xml
```

The tests call the native fused op directly and force the unfused reference onto
Triton, bypassing PLA. Selected cases also compare with an independent eager
PyTorch reference. On PPU, a missing native dispatch registration fails the
suite rather than skipping it.

Coverage includes all supported head ratios, BF16/FP32 recurrent state and norm
weights, FP16/BF16/FP32 gate bias, SiLU/sigmoid output gates, MTP lengths 1–16,
strided rows and state slots, padding and NULL slots, and repeated accepted-token
rewind with changing request lengths. Every round checks outputs, candidate
state writes, unused state storage and output-buffer guards. Layer tests cover
Triton fallback at width 17 and with `beta_scale=2.0`.

The native-versus-Triton output keeps upstream's relative-L2 limit of `5e-4`;
pointwise output/state comparisons retain the upstream model-path tolerances
`atol=rtol=3e-2`. Each written slot additionally has a relative-L2 limit of `3e-2`.
Untouched slots and buffer guards must remain bitwise identical. The JUnit file
records relative-L2 and maximum absolute errors per round. These limits are
source-derived, not calibrated from a PPU run; investigate failures before
changing them.

The independent oracle has worked-example CPU tests that run when torch is
available:

```bash
python -m pytest tests/ut/test_gdn_mtp_reference.py -q
```

CPU oracle tests and device-test collection do not establish native accuracy.
Record actual execution counts and skips from the PPU command above.

### Step5 sparse operator replay

`tests/nvtx_based_ut/step5/run_step5_dsa_nvtx_ut.py` checks GPU occupancy at
startup. If other compute processes are present, the runner prints one console
warning and continues correctness checks and timing. Result files and per-case
output do not include additional occupancy markers. Performance measurements
under contention may be inaccurate and must not be used for exclusive-device
performance acceptance. Numerical errors, compilation or execution failures
still fail the UT, and device-query failures at startup are not ignored.

Copy the entire `tests/nvtx_based_ut/step5/` directory to a device environment
with matching vLLM 0.35.x, vLLM SAIL and the selected backend dependencies
installed. Preserve the relative locations of all five Python files and provide
the complete input TXT/caselist files and their referenced tensor dumps. Existing
standalone copies must be synchronized to obtain this behavior. Direct calls to
`benchmark_step5_sparse_nvtx.py compare` still reject occupied devices by
default; pass `--allow-busy-device` explicitly to warn and continue instead.

## 4. Run a model

### Quick serving sanity

The standalone sanity runner launches one installed model, checks readiness
against a unique served-model identity, sends a deterministic arithmetic request,
checks its complete final answer and stops its owned server process group:

```bash
python scripts/eval/ppu_model_sanity.py --list
python scripts/eval/ppu_model_sanity.py \
  --profile deepseek-v4-community-tp8 \
  --checkpoint-root /path/to/datasets \
  --output /absolute/new-sanity-attempt \
  --with-stream
```

Profiles cover community DeepSeek V4 Flash 0731 TP8, its MXFP4/FP8-channel TP8
and DP8/EP8 low-latency variants, GLM 5.2 MXFP4/FP8 TP8, and MiniMax M3
FP8-channel TP8. Checkpoint suffixes and serving arguments are recorded in
[`model_sanity_profiles.json`](../../scripts/eval/model_sanity_profiles.json).
The dataset root defaults to `/ppusw/datasets`; set it to the actual mounted
root. Each attempt requires a new output directory. Run profiles sequentially
on free devices in the selected environment, preserving existing work.

The default sends one ordinary request; `--with-stream` adds a streamed request.
Both must return the final answer `42` and finish naturally. Truncated output,
reasoning without a final answer, a wrong answer, HTTP failure, serving or
shutdown ERROR logs, and failed cleanup fail the attempt. The process exits
nonzero on failure and retains its invocation, installed package metadata,
responses, metrics, serving log and result. Adjust readiness, request and token
budgets explicitly with `--ready-timeout`, `--request-timeout`, and `--max-tokens`.
Each request budget covers connection setup, response headers and the complete
body, including a streamed response that never finishes a line. Expiration
fails the attempt and enters service cleanup; cleanup has its own bounded wait.

This is a short inference check for the selected configuration. It does not
replace the accuracy evaluation below, kernel correctness checks, package-byte
verification or evidence that every configured optimization was active.

### Model verification

Follow the [quickstart](../getting_started/quickstart.md) with a checkpoint
appropriate for the available memory and supported precision. Confirm that:

- The PPU platform and intended compute backend are selected.
- Model loading and warm-up complete.
- The readiness endpoint succeeds and generation returns sensible output.
- Repeated generation and the intended context lengths complete successfully.

For MoE, quantized or multi-device workloads, repeat the check using the intended
expert backend, checkpoint layout and parallelism. A small dense-model smoke
test does not cover those paths.

### Zhenwu 810E serving sanity

The shared [PPU sanity runner](../../scripts/ci/ppu_sanity.py) selects presets
from [ppu_sanity_810e.json](../../scripts/ci/ppu_sanity_810e.json) by default.
Its ten presets cover DeepSeek V4 W4A8/INT8 (TP4, TP8 and DP16/EP16 low latency),
DeepSeek V4.1 Flash INT8 TP8, GLM-5.3 Flash W4A8 TP8, GLM-5.2 INT8 TP16,
Kimi-K2.6 W4A8 TP16,
Qwen3.5 BF16 TP2 and INT8 TP8/EP8, and MiniMax M3 BF16 TP16.
Run it inside a prepared SAIL SDK container with the
installed, compatible vLLM and vLLM SAIL wheels. It does not install packages or
reserve hardware. Select idle cards before running; the full catalog needs 16
visible 810E devices. It changes the HTTP bind address to loopback and assigns a
served model name; model flags remain those in the preset catalog.

```bash
python scripts/ci/ppu_sanity.py --list
python scripts/ci/ppu_sanity.py --dry-run
python scripts/ci/ppu_sanity.py \
  --models qwen3.5-35b_bf16_tp2 \
  --checkpoint-root /ppusw/datasets/checkpoints \
  --results-dir /tmp/810e-sanity-qwen
```

Omit `--models` to run all presets sequentially. To use a checkpoint mounted at a
different path, pass `--checkpoint KEY=/absolute/checkpoint/path`; the resolved
path and config hash are recorded. Missing checkpoints or insufficient devices
fail the selected case. The results directory must be new.
The Qwen 397B INT8 preset uses the checkpoint directory suffix `W8A8-INT8`.
The `glm-5.3-flash_w4a8_tp8` preset uses the GLM-5.3 Flash checkpoint under
`LLM/T-HEAD/v5.3`, with INT4/INT8 MoE and INT8/INT8 dense weights and activations,
TP8 and prefix caching disabled. Its HTTP server binds to loopback, as do the
other sanity presets.
The `deepseek-v4.1-flash_1017_int8_tp8` preset uses
`LLM/T-HEAD/v4.1/DeepSeek-V4.1-Flash-1017-Quant-W-INT8-PerChannel-A-INT8-PerToken-Engram-MXFP8`
under the checkpoint root and serves as `DeepSeek-V4.1-Flash-1017`. It enables
the Rust frontend, Engram CPU offload, a 524288-token context, prefix caching,
chunked prefill and dspark with seven speculative tokens. Other presets retain
the Python frontend. To run this case with the reference command's port:

```bash
python scripts/ci/ppu_sanity.py \
  --models deepseek-v4.1-flash_1017_int8_tp8 \
  --port 8999 \
  --results-dir /tmp/810e-sanity-dsv41
```

Each case checks `/health` and `/v1/models`, sends a chat request and a repeated
request, and requires nonempty content, generated tokens and a normal `stop`
finish reason. Truncation at the output limit fails; the default budget is
4096 output tokens per request (`--max-tokens` overrides it). DP16 uses a
16-request burst after the first request; this does not establish per-rank
routing. Requests use seed 0. Most presets use temperature 0; Qwen3.5-35B uses
temperature 1.0 (matching its checkpoint's sampled-generation default and
[official model guidance](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)) and
Qwen3.5-397B uses temperature 0.6.
Responses with reasoning but empty content fail. The runner records exact commands,
package paths and versions, device capabilities, startup logs, requests,
responses and JSON results. It terminates its own server process group after
each case. Any failed case makes the command exit nonzero. Startup and request
timeouts default to 3600 and 600 seconds and can be overridden.
The startup budget also sets vLLM's engine-ready timeout, so the multi-frontend
DP launch cannot terminate earlier at its shorter internal default.

These presets are test inputs, not a declaration of model support. Passing
establishes inference for the recorded checkpoint and configuration; it does
not establish dataset accuracy, tool-call correctness or benchmark performance.

### Zhenwu M890 serving sanity

Use the same runner with `--device 890` to select
[ppu_sanity_890.json](../../scripts/ci/ppu_sanity_890.json) and require capability 8.9
(`ZW-M890P` identifies Zhenwu M890). The default remains 810E, capability 8.0.
The M890 catalog covers Qwen3.8-Flash-Next MXFP4/FP8 TP4 with MTP,
GLM-5.3-Flash MXFP4/FP8 TP8 with MTP, and DeepSeek V4.1-Flash-1017
MXFP4/FP8 TP8/EP8 with MXFP8 Engram. DeepSeek enables MegaMoE
(`--moe-backend deep_gemm_mega_moe`) and the MXFP4 sparse indexer
(`--attention-config '{"indexer_sparse_logits":true,"indexer_kv_dtype":"mxfp4"}'`).
It uses the Rust frontend, `deepseek_v41` parsers, CPU Engram offload,
and disables prefix caching.

```bash
python scripts/ci/ppu_sanity.py --device 890 --list
python scripts/ci/ppu_sanity.py --device 890 --dry-run
python scripts/ci/ppu_sanity.py --device 890 \
  --results-dir /tmp/890-sanity
```

Use eight visible M890 devices for the complete catalog. The same lifecycle,
generation checks, checkpoint overrides and evidence files described above apply.
These are single-host serving checks; they do not validate multi-host DP16 or
prefill/decode disaggregation.

## 5. Report correctness and performance

Include the exact command, checkpoint identifier and revision, dtype,
quantization, context length, device count and parallelism. For benchmarks, also
include the workload or dataset, input/output lengths, concurrency, warm-up,
throughput and latency measurements.

Useful tools include vLLM's `vllm bench --help` and the repository's
[`benchmarks/kernels`](../../benchmarks/kernels). Compare baseline and candidate
with the same software, hardware and workload. Explain the numerical reference
and tolerance used for kernel comparisons.

Report which checks passed, failed, skipped or were not run. Attach concise
logs and a minimal reproducer through the repository's issue or pull request
template; remove credentials and private model or host details before posting.
