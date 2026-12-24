# Adding a Light Perf model

Light Perf measures the target model's forward latency on a fixed synthetic
batch. Use it to detect changes in model execution and communication. It
does not measure queueing, HTTP streaming or end-to-end generation.

Start with the [DeepSeek-V4.1-Flash recipe](../../recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml),
its [policy](policy/models/deepseek-v4.1-flash.yaml) and the
[Recipe matrix preview instructions](README.md).
The recipe owns the engine configuration and the exact shapes. The policy
selects an ordered list of flat presets in `tiers.light_perf.presets`.
Scheduled runs discover eligible M890 policies when Recipe CI is enabled.
Each preset has its own baseline and verdict. V4.1 enables
`tiers.light_perf.group_by_topology: true` so its 12 presets run in two
jobs, one per topology. The M890 Light Perf matrix permits up to eight
concurrent jobs across models. Each job requests its own device count
and downloads, verifies and installs the wheels once.

## Design the cases

Use `--case NAME=SHAPE` with comma-separated requests. In `[N*]Q[@K][c][:D]`,
`N` is the number of requests on one DP rank, `Q` the query length for this
step, `K` the total KV length **after** the step and `D` the draft count.
Omitting `K` gives a fresh prompt. History is `K - Q`. A 32K history means
32,768 tokens, so one decode token gives `1@32769`.

| Scenario | Example from TP8 | What changes in this step |
| --- | --- | --- |
| `prefill_only` | `4096` | Process a fresh prompt without history. |
| `decode_only` | `8*1@32769` | Eight requests each decode one token after 32K history. |
| `mixed` | `2048,8*1@32769` | Add one fresh 2,048-token prompt to those eight decodes in the same forward pass. The name counts decodes only. |
| `cached` | `1024@33792` | Process a suffix after a synthetic prefix hit. Bounded sliding-window attention (SWA) replays the last window when enabled. |
| `chunked` | `1024@33792c` | Continue an existing prompt with the same suffix and history. The earlier chunks already computed the SWA state. |
| `verify` | `8*6@32774:5` | Run target verification of five draft tokens plus one query token per request. |

For this MXFP4 reference the two topologies share eight M890 devices.
For TP8 the ranks work on the same requests. For DP8+EP (`DEP`), multiply
the per-rank count by eight when naming a case. For example,
`decode_bs128_ctx32k=16*1@32769` means 128 requests across the node.

| Workload | TP8 | DP8+EP |
| --- | --- | --- |
| Fresh prefill | One request of 4K, 16K, 32K, 64K or 100K | 1 × 1,024, 2 × 512 or 4 × 256 per rank, always 8,192 tokens per node |
| Decode, mixed decodes and verify | BS 1, 8, 32 | BS 1, 4, 16 per rank, or 8, 32, 128 per node |
| Extra prompt in mixed | 2,048 tokens | 512 tokens per rank |
| Cached | One 256- or 1,024-token suffix | One 256- or 512-token suffix per rank |
| Chunked | One 1,024-token suffix | One 512-token suffix per rank |

Compare the same 256-token suffix after 32K and 128K histories across
models. For DeepSeek-V4.1-Flash a cache hit also replays 128 SWA tokens,
so the 256-token suffix schedules 384 tokens per rank. Keep the longer
suffixes to compare cached and chunked requests at matching query lengths.

## Configure and check the recipe

1. Choose supported scenarios for the model and prefix each preset name
   with its parallel topology. All three run on a single node.

   | Prefix | Required parallelism | Batch size in the case name |
   | --- | --- | --- |
   | `TP_` | One tensor parallel group of at least two devices, EP disabled | Request count |
   | `TEP_` | One tensor parallel group of at least two devices with `--enable-expert-parallel`, DP=1 | Request count |
   | `DEP_` | One device per DP rank with EP and `deepep_low_latency` | Request count × DP size |

   For example, `TEP_decode_only` with TP8+EP8 and
   `decode_bs8_ctx32k=8*1@32769` processes eight requests across the node.
   For DEP, remove any inherited TP setting and any TP-only MoE backend.
   Check the model's own tokenizer, quantization, expert backend and speculative
   mode. V4.1 uses DSpark only in verify. Disable chat and reasoning parsers.
2. Set `--max-model-len` for the longest total KV length and model-specific
   headroom. V4.1 starts at 132,224 for presets with 128K history.
   Set `--max-num-seqs` for the maximum concurrent requests per rank,
   including the fresh prompt in mixed. Size `--max-num-batched-tokens`
   for scheduled queries plus replay. Reserve headroom for SWA replay on
   prefix hits. Size the historical KV separately from this step's queries.
3. Keep dummy weights, Zipf routing, seed zero, zero KV jitter, 20 iterations
   and five samples. Use `--exclude-sampler`, add `--exclude-drafter` for
   verify and write `--output-json forward.json`. For another model with
   bounded replay, teach the runner's checkpoint check to return its replay
   window and test the reported scheduled token count.
4. Register the presets in one policy. Keep serving tiers and accuracy
   goldens unchanged. Preview commands, regenerate the matrix and inspect
   the diff before requesting hardware time.

```bash
python3 scripts/ci/ppu_recipe.py validate --all
python3 scripts/ci/ppu_recipe.py resolve \
  --recipe recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml \
  --policy tests/ppu/policy/models/deepseek-v4.1-flash.yaml \
  --tier light_perf --preset DEP_mixed
python3 scripts/ci/ppu_e2e_select.py --recipes deepseek-v4.1-flash light_perf
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check
python3 scripts/ci/ppu_recipe.py diff --base-ref origin/main
```

## Share compatible engines

The runner compares the resolved environment and command after removing
only `--case` entries. It launches each compatible group once and passes
all of its cases to `vllm bench forward`. Keep the same model, precision,
device count and topology within a job. Each engine initializes its own
KV cache. Each case still runs its own warmup and timed iterations.

| Job | Cases sharing an engine | Max model length | Step tokens | Sequences per rank |
| --- | --- | ---: | ---: | ---: |
| TP8 | Prefill (5) | 102528 | 102528 | 1 |
| TP8 | Decode, mixed, cached, chunked (18) | 132224 | 4096 | 33 |
| TP8 | Verify (6) | 132224 | 256 | 32 |
| DP8+EP | Prefill, decode, mixed, cached, chunked (21) | 132224 | 1024 | 17 |
| DP8+EP | Verify (6) | 132224 | 256 | 16 |

The TP8 prefill engine preserves the original 0.80 memory utilization.
Verify needs a separate speculative configuration. In each job the runner
starts the engines sequentially. A failure affects all presets sharing
the failed invocation. Other launches retain their own verdicts.

### GLM-5.3-Flash on Zhenwu M890

The [GLM recipe](../../recipes/models/zai-org/GLM-5.3-Flash.yaml) uses the
default MXFP4-FP8 export with BF16 MLA KV and 256-token blocks. Select
`light_perf:glm-5.3-flash`. TP2 uses two devices and three launches
(prefill, other non-speculative cases, MTP2 verification). DP8+EP uses
eight devices and two launches (ordinary forward, MTP2 verification).

* At 128K, TP2 covers batch sizes 1 and 8 for decode, mixed and verify.
  BS32 exceeds the KV block budget. DEP8 keeps all three batch sizes.
  Reserve space for state snapshots by using 0.90 memory utilization for
  DEP verification and 0.95 for the other DEP scenarios.
* Compare 2,048 and 4,096 fresh tokens around the sparse indexer's short
  prefill limit. TP2 continues to 16K, 32K and 64K with a 65,536-token
  step budget and a maximum model length of 65,792. DEP redistributes
  1,024 new tokens per rank over one, two and four requests.
* The [64K sweep](https://github.com/vllm-project/vllm-sail/actions/runs/51277080136/job/158404946184)
  passed. The [100K trial](https://github.com/vllm-project/vllm-sail/actions/runs/51278461579/job/158503778570)
  returned no timings for the TP2 prefill group. Defer 100K until it has a
  verified baseline. The group failure does not establish a memory limit.
* Aligned 32K and 128K histories always start at the same phase of the
  four-token K-pool. `1@32772` fills a pool, and `3@32773:2` verifies
  three tokens across a pool boundary. Run both on each topology.
* Synthetic prefix hits use a 256-token suffix. Continuations use 1,024
  tokens on TP and 512 per rank on DEP. Without bounded replay, changing
  just the `c` suffix would repeat the same forward computation.

### MiniMax-M3.1-Flash on Zhenwu M890

Select `light_perf:minimax-m3.1-flash` for the
[FP8 recipe](../../recipes/models/MiniMaxAI/MiniMax-M3.1-Flash.yaml).
TEP8 uses TP8 with EP across the same group and channelwise FP8 MegaMoE.
Keep EPLB off. DEP8 removes the MegaMoE override and uses DeepEP low
latency. Both use FP8 KV with 128-token pages.

* For decode, mixed and verify at 128K, TEP8 covers batch sizes 1 and 8.
  DEP8 covers global batch sizes 8 and 32. The largest batches exceed
  the KV block budget at 128K and remain in the 32K sweep.
* TEP compares 2K (16 sparse blocks), 4K, 16K, 32K, 64K and 100K fresh
  tokens. Only the prefill engine reserves the larger MegaMoE workspace.
  Set its memory utilization to 0.70 to leave room for the FP32 output
  comparisons in `bench forward`. Other MiniMax presets retain 0.90.
  On DEP, split 1,024 and 2,048 tokens per rank over one, two or four
  requests. This gives two fixed-work sweeps at global BS 8, 16 and 32.
* Use cached suffixes of 32 and 256 tokens after both 32K and 128K.
  The extra 33-token suffix at 32K probes the MSA planner's short-query
  boundary. Check the selected backend during qualification. Use 1,024-token
  chunks on TEP and 512-token chunks per rank on DEP.
* DSpark verification processes eight target tokens per request.
  `8@32900:7` starts four slots before the end of a page. Check both
  topologies for cross-page writes. Sparse selection still requires
  storage for historical KV and index keys.

The two eight-device jobs need three launches on
TEP (prefill, other non-speculative cases, verify) and two on DEP (ordinary
forward, verify). Track queue time separately from device time. Include
environment setup, engine initialization and timed forward passes in the
resource comparison. Compute device-hours from the allocation duration
and the job's device count.

## Measure capacity and promote baselines

Manually dispatch **PPU accuracy nightly** on the same-repository development
branch. Select `models=light_perf:deepseek-v4.1-flash`, leave `target_ref`
blank, keep `skip_wheel_build=false` and set `capture_baseline=true`.
The workflow uses that commit's wheels. There is only one case list.

Forward writes JSON when the invocation completes. For a new model, leave
`group_by_topology` unset while qualifying capacity. Capture then groups
shorter cases by preset and isolates each case with at least 128K history.
For V4.1 this yielded 12 jobs covering 29 base cases and 22 individual
long-context jobs. Once capacity is understood, enable grouping and repeat
capture using the final limits. The V4.1 policy runs the same two jobs in
both modes. Changing engine limits or grouping can change the medians.

A fresh prompt has zero history, even at 100K. The long-context split
therefore keeps all fresh lengths together. When raising the prefill
budget, capture the smaller sweep first, then add the longest prompt
and measure again with the final engine limits.

1. Check that each successful job reports `captured`. In private retention,
   open `<run>-<attempt>/light_perf/<job-key>/`. Match the SHA in `index.json`,
   command, image, checkpoint and devices. For grouped jobs, inspect
   `commands.json` under `groups` for the actual launches. Compare
   `measurement.json` with the raw `forward.json` under the same
   `presets.<preset>` key. Each case needs the requested shape, one finite
   rank result per allocated device, `target_only`, 100 rank-max timing
   samples and CV ≤ 35%.
   Compute CV across all 100 timings as the population standard deviation
   divided by the mean. The log reports the spread of five group medians
   separately.
   Use the exact case `median_us`. The samples in JSON are rounded.
2. Diagnose failures in `forward.log` and `launcher.log`. A device OOM or
   an explicit “needs … KV blocks, but only … exist” error can justify
   dropping that individual 128K case during qualification. Record its
   preset, case, run link and evidence in the PR. Keep smaller passing
   batches. If no long cases survive in a preset, reduce its model length
   and repeat the measurement. Investigate 32K failures, timeouts, bad
   outputs, unstable timings, kernel and communication failures separately.
3. Combine the reviewed medians for exactly the retained cases **within
   each preset**. Use schema version 1 and a `metrics` mapping keyed by case
   name, with one `median_us` field per entry. Follow the
   [TP prefill baseline](../e2e/perf/baselines/890p/deepseek-v4.1-flash-tp-prefill-only-light-perf.json).
   Convert the preset to lowercase with hyphens and use
   `tests/e2e/perf/baselines/890p/<policy>-<preset>-light-perf.json`.
   Stage reviewed files explicitly with `git add -f`. Keep private traces
   and paths out of the repository.
4. Dispatch the same policy with capture disabled. Each complete preset
   must pass with the final engine grouping before promotion. A missing baseline, a
   case mismatch, OOM, timeout, CV over 35% or median more than 5% above
   baseline fails the gate. Ordinary Nightly never drops cases automatically.

## Nightly resources

| M890 model | Jobs | Devices per job | Engine launches |
| --- | ---: | --- | ---: |
| DeepSeek-V4.1-Flash | 2 | TP8, DEP8 | 3 + 2 |
| GLM-5.3-Flash | 2 | TP2, DEP8 | 3 + 2 |
| MiniMax-M3.1-Flash | 2 | TEP8, DEP8 | 3 + 2 |

With these three policies enabled, `recipe:all` selects six jobs with
15 engine launches. Running all six jobs at once requires 42 M890 devices.
Count the current cases in the grouped jobs using Nightly's selector.

```bash
PYTHONPATH=scripts/ci python3 - <<'PY'
import json
from ppu_e2e_select import build_recipe_matrix

for job in build_recipe_matrix("", "light_perf")["include"]:
    if "preset_cases" in job:
        presets = json.loads(job["preset_cases"])
        print(job["key"], sum(map(len, presets.values())))
PY
```
