# Upstream test reuse

The [planner](../../scripts/ci/ppu_upstream_reuse.py) reads every JSON file in
[modules](modules) and checks it against [.github/vllm-main-verified.commit](../../.github/vllm-main-verified.commit).
The filename without `.json` is the module name.

## Selection

| Change or trigger | Reuse modules | Other PPU lanes |
| --- | --- | --- |
| Regular PR | All modules with `"important": true` | Normal selection |
| Only module JSON files on the default branch | Changed modules only | Skipped with trusted launchers |
| Module JSON and other code | Important and changed modules | Normal selection |
| Runner, fixture, workflow or pin change | All | Normal selection |
| Unavailable diff or `ready-run-all-tests` | All | Full selection |
| Existing documentation-only exemption | None | Skipped |
| Scheduled main Nightly | All | Scheduled lanes |
| Bot dispatch of `recipe:all` on `main` with a wheel build | All | Both Recipe lanes |
| Manual `models=upstream_reuse` | All | Reuse alone |

Regular PRs currently run `spec_decode`, `moe_routing`, `mla_indexer` and `gdn`.
A trusted change to `kv_transfer.json` alone runs only KV Transfer on CPU.
Changing that inventory alongside runtime code adds KV Transfer to the four
important modules. Each selected file runs once.

The independent CPU UT check still runs on PRs. A labeled `ci-preview` uses
the tested merge against its verified base parent for the same module-only
decision. A renamed module runs under its
new name. A deletion validates all remaining inventories and records the removed
name. A deletion-only change can have zero shards. The inventory must retain at
least one important module. Regular code changes have no path-to-module mapping.

For a `workflow_dispatch` from a GitHub App (an actor ending in `[bot]`),
the workflow and target must both be on `main`. Leave
`target_ref` empty or set it to `main` or `refs/heads/main`. The bot must
request `recipe:all` explicitly. A Recipe image override applies only to the
Recipe jobs. Reuse runs in the PR runtime with wheels from the same build.
Manual Recipe requests and prebuilt runs keep their existing selection.

## Adding a file

1. Choose a module or add `modules/<lowercase_name>.json`. Use the same schema as
   [Spec Decoding](modules/spec_decode.json). Put each upstream path in exactly one
   inventory and device group. Use `tests/.../test_name.py`, without filters.
2. Use `cpu` for tests proven with the CPU platform and zero visible devices.
   Each `ppu` group has `nodes`, `cards_per_node` (1–8 M890 cards) and `files`.
   Choose enough cards to collect the full intended parameter set. A single host
   runs one pytest process per file, even when the file starts its own TP workers.
3. Set `nodes` above one only for files designed to run under `torchrun`. Every
   node must receive `NNODES`, `NPROC_PER_NODE`, `NODE_RANK`, `MASTER_ADDR` and
   `MASTER_PORT` from the cluster. The runner reserves the next port for receipts.
   Every rank must pass. The module total counts each distributed test once.
4. Qualify the **whole file** in the CI runtime. Record measured wall time
   (rounded up) as `metadata[path].seconds` and the validated number of passes
   as `min_passed`. Without metadata the planner uses one second and requires
   at least one pass. Optional `allowed_skips` maps exact JUnit skip reasons to
   positive upper bounds. For an unnamed skip, the
   gate requires the exact upstream file and line reported by pytest. Explain
   that condition alongside the qualification results. Review each reason and
   keep the bound tight.
5. Optional `config_fixtures` lists model IDs with checked-in
   `config_fixtures/<org>/<model>/config.json`. The child process receives
   `VLLM_MODEL_REDIRECT_PATH` for these config-only lookups and a temporary
   directory per model ID for loaders that resolve paths earlier. No fixture
   replaces model weights. Keep Hugging Face offline throughout qualification.

An invalid or empty module, missing file, duplicate assignment, unknown key,
undeclared skip, zero collection, all-skipped file, deselection, crash or
timeout fails the gate. The default 600-second timeout applies separately to
each file. The runner terminates its process group and continues with the next
file while the shard has test time remaining.

## PPU test execution

Each [pytest process](../../scripts/ci/ppu_reuse_pytest.py), including every
distributed rank, loads the SAIL general plugin before collecting PPU tests.
This lets tests that import functions by value see the patched implementations.
Missing patch, registry or model registration fails the file. Each PPU rank
must also report successful registration to the summary. CPU files keep their
existing startup path.

When qualifying a file or updating the pin, check which implementation the
inputs exercise. A loaded plugin can still select an upstream fallback.
The runner adapts the execution environment for three PPU files.

- `tests/v1/spec_decode/test_mtp.py` runs the test body under
  `torch.inference_mode()` to match model execution. Collection, fixture setup
  and teardown keep their normal behavior.
- `tests/kernels/moe/test_grouped_topk.py` runs in a fresh process. The runner
  removes only this file from the upstream MoE per-case cleanup list for that
  process. It preserves workspace resets and full cleanup on file entry and
  distributed initialization. Recheck this exception when upstream changes
  the MoE cleanup hook and remove it when upstream drops the entry.
- On one PPU, `tests/kernels/quantization/test_per_token_group_quant.py` uses
  upstream's `skip_global_cleanup` marker between consecutive shapes of
  `test_per_token_group_quant_fp8` with otherwise identical parameters. The
  last shape keeps full cleanup, including Python garbage collection. Every
  shape still runs its assertions and resets the default torch device.
  Distributed tests and other functions keep their original cleanup.

## Runtime dependencies

CPU and PPU reuse install only the verified local vLLM and SAIL wheels with
`--no-index --no-deps`. The runtime image must already provide
`pytest>=9.1,<10`, `tblib` and a Transformers version satisfying every active
requirement from the SAIL wheel. This accepts both the existing pytest 9.1
image and pytest 9.2. Prefer pytest 9.2 for new images to match upstream.
Missing or incompatible dependencies fail before collection. Update the image
to fix them. Reuse records the Numba version when installed. A test that needs
Numba still has to pass on the selected image.

CI still checks out the pinned sources and transfers build and test artifacts.

## Local verification

Point `UPSTREAM` at a clean checkout of the pinned vLLM commit. Planning and
summarization require only Python. Run pytest in a prepared environment with
the matching installed vLLM and SAIL wheels and upstream test dependencies.
Use a fresh results directory for every run.

```bash
runner=scripts/ci/ppu_upstream_reuse.py
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = "$(cat .github/vllm-main-verified.commit)"
python -I "$runner" plan --upstream "$UPSTREAM" --scope changed \
  --changes '["tests/upstream_reuse/modules/kv_cache.json"]' --output kv.json
python -I "$runner" plan --upstream "$UPSTREAM" --scope pr --output pr.json
python -I "$runner" plan --upstream "$UPSTREAM" --scope all --output all.json
```

For an individual CPU module, the runner writes its local plan alongside the
results. For an individual PPU group set `REUSE_CARDS` to the number of assigned
devices and unset `VLLM_TARGET_DEVICE`. The runner sets `VLLM_PLUGINS=ppu` for
each PPU test process.

```bash
VLLM_PLUGINS='' VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES='' REUSE_CARDS=0 \
  python -I "$runner" run --module spec_decode --upstream "$UPSTREAM" --results local
python -I "$runner" summarize --plan local/local-plan.json --results local
```

For a complete run, use the same plan on every worker. Run `--shard cpu` once
and each PPU shard ID on its assigned group with `run --plan all.json`.
Gather the results in separate subdirectories and run
`summarize --plan all.json --results <root>`. The CI launcher
[ppu_upstream_reuse.sh](../../scripts/ci/ppu_upstream_reuse.sh) also validates
wheel hashes, source revisions, imports, runtime stack and device identities.
A local run without these checks only diagnoses test behavior.

## Scheduling and evidence

The planner balances measured durations independently for each resource shape,
assigning the longest file to the least loaded shard. CPU shards share one
runner and default to two. The reusable workflow accepts `ppu_shards` per shape
and `ppu_parallel` across shapes. Aim for less than 10 minutes on CPU and
20 minutes overall from wheel readiness.

Each PR shard gets 30 minutes from the start of its first test file. Files
share that time and each has a 600-second limit. The runner stops a file at
the earlier limit. Planning, queueing, setup, artifact transfer and summary
do not consume test time. For example, a PPU shard waiting 16 minutes for
a card still has 30 minutes for tests, even when CPU tests have finished.

PR CPU jobs have a 45-minute outer timeout. PR PPU jobs allow 60 minutes for
scheduling and 45 minutes after scheduling, including pod startup and preflight.
The enclosing PPU job has a 120-minute timeout. Nightly keeps its existing
job and file limits without the PR shard budget.

The gate checks each shard, including results inherited on a retry. The
`budget_start` field in `attempt.json` identifies the attempt's time window
for validating receipts and measuring queue time. A summary-only retry
preserves the original test durations. In `reuse-summary.json`,
`budget_elapsed_s` is the longest shard's test duration (zero for an empty
deletion-only plan). `elapsed_s` and `wheel_to_tests_s` still measure from
wheel readiness.

Read `reuse-summary.json` for module totals, failed paths and resource timings.
Match a log or XML filename to its file in `report-<shard>.json`. The primary
node gathers counts, JUnit XML and the last 128 KiB of each remote node's log.
The gate checks every rank against its XML. A missing, duplicate or stale
result fails the gate.

On every upstream pin change, run a full qualification and review both
admissions and exclusions before updating the inventories in a PR. To run
the full suite on a development branch without official notifications use

```bash
gh workflow run ppu-accuracy-nightly.yaml --ref "$BRANCH" \
  -f models=upstream_reuse -f notify=false
```

## KV Transfer qualification at `6404946911`

The CPU inventory covers TP slicing and hybrid Mooncake transfers.
[`test_kv_load_failure_recovery.py`](https://github.com/vllm-project/vllm/blob/640494691105186c785f5d8839e9903379a0d2d1/tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py#L1025-L1065)
is temporarily excluded in full. Its four new recomputation cases start an
OPT engine. The engine requests 160 MiB of shared memory and the CPU runner
provides 64 MiB. The other 38 cases passed, but reuse requires the whole file
to pass.

To restore the file, run all 42 cases offline with sufficient shared memory
and a complete `facebook/opt-125m` snapshot, including weights and tokenizer.
Remove the config-only redirect for this file when using the snapshot.

## Earlier qualification at `974bded893`

At [`974bded893`](https://github.com/vllm-project/vllm/tree/974bded893a932e06b62e25f64b61b079d642c52),
the two qualification rounds covered 72 candidate files with the PR image
and matching wheels. Each test file ran in a fresh process. A failed or fully
skipped file stays outside the inventories until the entire file qualifies.

| Module | Candidates | CPU files | PPU files | Minimum passes | Allowed skips |
| --- | ---: | ---: | ---: | ---: | ---: |
| KV Cache | 15 | 12 | 3 | 1783 | 1173 |
| Prefix Caching | 7 | 6 | 0 | 534 | 0 |
| Spec Decoding | 37 | 14 | 15 | 614 | 0 |
| KV Transfer | 3 | 2 | 0 | 126 | 0 |
| MoE Routing | 3 | 0 | 3 | 2397 | 8 |
| MLA & Sparse Indexer | 3 | 0 | 3 | 34 | 0 |
| GDN | 2 | 0 | 2 | 52 | 0 |
| Quantization | 2 | 0 | 2 | 1138 | 0 |

KV Transfer covered TP shard reconstruction and failed receive recovery
on CPU. MoE Routing checks router outputs and per-expert token counts on a
single M890. Cross-host transport and expert communication require separate
integration tests. The GDN files compare packed decode and gating updates
against reference outputs and recurrent states. Their direct upstream imports
exercise Triton on M890. They do not establish coverage of SAIL's PLA kernels.

The eight MoE skips are the
[`gfx950` AITER cases](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/tests/kernels/moe/test_topk_softplus_sqrt.py#L317-L323)
for four token counts with and without padding. The file must still pass
at least 1,673 tests on M890.

The 1,173 KV Cache skips come from the two-card
[`test_cache.py`](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/tests/kernels/attention/test_cache.py#L812-L813)
matrix. The inventory caps each skip reason separately and requires at least
1,365 passes from this file. Its 144 unnamed skips come from line 813, where
the upstream test excludes FP8 transfers involving a CPU. A skip at another
line fails the check. The remaining skips identify incompatible layouts,
scaling modes, data types or hardware. No test parameters are deselected.

The manifests contain the admitted paths, device allocations and timing
estimates. Files excluded from this snapshot are listed below. A resource
or dependency issue can mask other failures. Recheck the entire file after
resolving the first blocker.

| Upstream file | Reason for exclusion |
| --- | --- |
| `tests/v1/kv_connector/unit/test_mooncake_connector_hybrid_mamba.py` | The PR image lacks a pytest plugin for three asynchronous transfer tests. The other 52 cases pass. |
| `tests/v1/core/prefix_cache/test_hybrid_prefix_cache_hit_rate.py` | The Qwen3.5-0.8B server needs a model snapshot absent from the offline cache. |
| `tests/v1/spec_decode/test_acceptance_length.py` | All 24 TP1/2/4 cases collected on four cards. The offline Llama, Qwen and GPT-OSS checkpoints were unavailable. |
| `tests/v1/spec_decode/test_dfly_adaptive_verification.py` | Both engine starts hit a Flash MLA path that requires Hopper or Blackwell. |
| `tests/v1/spec_decode/test_dsv4_mtp_local_argmax.py` | The upstream file skips at collection on every non-ROCm platform. |
| `tests/v1/spec_decode/test_dynamic_sd.py` | The MoE data-parallel case requires the PowerMoE-3b tokenizer. Its configuration alone was insufficient. |
| `tests/v1/spec_decode/test_max_len.py` | The OPT and Llama inference tests need model snapshots missing from the offline cache. |
| `tests/v1/spec_decode/test_mtp_structured_output.py` | The structured-output tests require an uncached GPT-2 tokenizer. |
| `tests/v1/spec_decode/test_speculators_correctness.py` | The offline cache lacks Qwen3-8B DFlash and EAGLE3 speculator snapshots. |
| `tests/v1/spec_decode/test_speculators_eagle3.py` | The three quantized Llama and Qwen EAGLE3 checkpoints were unavailable. |

### Offline configuration sources

The existing `facebook/opt-125m` fixture contains model dimensions.
The additional JSON snapshots below contain configuration data only.
Links point to the exact upstream revisions. No tokenizer, weights or
remote Python implementations are bundled.

- [`Qwen/Qwen1.5-7B`](https://huggingface.co/Qwen/Qwen1.5-7B/resolve/831096e3a59a0789a541415da25ef195ceb802fe/config.json)
- [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json)
- [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/config.json)
- [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B/resolve/b968826d9c46dd6066d109eabc6255188de91218/config.json)
- [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/config.json)
- [`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/fe8a4ea1ffedaf415f4da2f062534de366a451e6/config.json)
- [`deepseek-ai/dspark_gemma4_12b_block7`](https://huggingface.co/deepseek-ai/dspark_gemma4_12b_block7/resolve/2fa72e765eec2965fc4d86a8663ce6769eba6218/config.json)
- [`deepseek-ai/dspark_qwen3_8b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7/resolve/03326e5043815da1f81b109078b2889737c26017/config.json)
- [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it/resolve/43c9d014b231474fa7212dbb48a762566c2b255d/config.json)
- [`tiiuae/Falcon-H1-Tiny-90M-Instruct`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/resolve/e6389502a0b12cd8da894b395ba5bf7436873b16/config.json)
- [`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/resolve/a2856192dd7c25b842431f39c179a6c2c2f627d1/config.json)
- [`vllm/EAGLE3-LLaMA3.1-Instruct-8B`](https://huggingface.co/vllm/EAGLE3-LLaMA3.1-Instruct-8B/resolve/3a09899e4a71d253a176baa3d537602b4a65b6cc/config.json)
- [`vllm/llama-68m`](https://huggingface.co/vllm/llama-68m/resolve/6a1203fabc51835a77b2328cbb2a72c76a021e38/config.json)
- [`z-lab/Qwen3-4B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/resolve/b74e3a329c4d963783143b1e970d95b002be72bd/config.json)
- [`z-lab/Qwen3-8B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/resolve/9b41424b7109f9c5413454f481b09a82b85333f4/config.json)
- [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air/resolve/a24ceef6ce4f3536971efe9b778bdaa1bab18daa/config.json)
- [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash/resolve/7dd20894a642a0aa287e9827cb1a1f7f91386b67/config.json)
- [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR/resolve/2e85a62840ccac27daa451df36c736c4636b8628/config.json)
