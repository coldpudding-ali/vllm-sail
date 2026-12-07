# Golden baselines — accuracy model E2E (schema v2)

Per-chip evalscope GSM8K accuracy baselines for the model-precision suite
(`tests/e2e/models`). A baseline normally comes from a run on real PPU
hardware; the seeded records listed under
[Model configurations](#model-configurations) are the exception, and they say
so in their own `baseline_origin`.

## What changed (schema v1 → v2)

Schema v1 stored per-token logprob goldens; schema v2 stores a single accuracy
score from evalscope GSM8K evaluation. A score is judged against its own
checkpoint's golden: the run passes when it lands inside
**`golden ± 0.02`**. The former `score >= 0.9` threshold is no longer a gate —
it only applies to a checkpoint that has no golden yet, so a first run cannot
be reported as "created" while scoring far below anything acceptable.

## File naming

```
accuracy_<model_key>_<chip>.json                   formal baseline
accuracy_<model_key>_<chip>.pending-review.json    unreviewed first-run output
```

`chip` is derived from the detected device capability (`(8,0) → 810e`,
`(8,9) → 890p`).

## Recipe policies and goldens

A `model_sanity` policy selects a serving configuration. The resolved Recipe's
`golden_model_key` identifies the **checkpoint**, not the policy slug: different
parallel layouts can use the same reviewed baseline for the same model and chip.
See the [Recipe CI matrix](../../../ppu/README.md) for enabled policies and
the [authoring guide](../../../ppu/AUTHORING.md) for adding a policy.

## Schema (`schema_version: 2`)

```jsonc
{
  "schema_version": 2,
  "model": "deepseek_v4_int8",        // model key
  "chip": "890p",                      // must equal the running device chip
  "checkpoint": "T-HEAD/DeepSeek-V4-Flash-0731-W8A8-INT8",  // identifier served
  "checkpoint_tail": "T-HEAD/DeepSeek-V4-Flash-0731-W8A8-INT8",  // identity
  "benchmark": "gsm8k",
  "evalscope_version": "1.14.1",
  "dataset": {
    "dataset_id": "/ppusw/datasets/vision/EvalScope/data/gsm8k/v2/gsm8k",
    "few_shot_num": 4,
    "few_shot_random": false,
    "subset_list": ["main"],
    "num_expected": 1319
  },
  "serving": {
    "ppu_count": 8,                  // cards the recorded run asked for
    "tensor_parallel_size": 8,       // read off the argv that ran
    "data_parallel_size": 1,
    "enable_expert_parallel": false,
    "gpu_memory_utilization": 0.9,   // null = the flag was not set
    "max_model_len": 16384,          // null = the checkpoint's own window
    "seed": 0                        // null = the engine's default seed
  },
  "generation": {
    "temperature": 1.0,              // owned by the weights, not by the case
    "top_p": 1.0,
    "max_tokens": 10240              // below the served 16384 window
  },
  "score": 0.9742,                     // evalscope accuracy (0.0–1.0)
  "score_num": 1284,                   // correct answers, = round(score * 1319)
  "tolerance": {
    "mode": "band",                    // symmetric band around score
    "abs": 0.02                        // ±2 points
  },
  "measured_at": "2025-07-15T06:00:00+00:00"
}
```

`serving` records the layout the score was measured under. It is read off the
argv that actually ran (`describe_serving`), not off `MODEL_CONFIGS`: a DP+EP
recipe serves tensor parallel 1 and takes its memory fraction from its own
flag, so copying the config defaults would publish numbers no process ran
with. A field stays `null` when the argv does not pin it, which is why the
committed seeded goldens carry `null` for the three flags their source row
never recorded.

For a seeded baseline it describes the production row named in
`baseline_origin`, not today's CI case, so `ppu_count` and
`tensor_parallel_size` may legitimately differ from the `Cards` column below --
that difference is what `tolerance` is there to absorb. No gate reads this
block; it exists so a human can tell what the number came from.

Two optional fields mark a baseline that was not produced by a run of this
suite. Neither takes part in comparison:

* `measured_at: null` — the score was not measured by the evaluator that will
gate against it, so it carries no timestamp.
* `baseline_origin` — free text naming where the number came from. The
currently committed goldens point at rows of the team's shared
`H20_vllm_evalscope_gsm8k_精度汇总_v2.csv`, using the newest framework version
recorded for that weight.

The first `--update-golden` run against a seeded baseline replaces it with a
measured record (timestamp filled in, `baseline_origin` gone).

## Sampling contract (`generation`)

`generation` is the evalscope sampling contract the score was measured under
and, unlike `serving`, a gate reads it. It belongs to the **weights**: every
case over one checkpoint takes the same `generation_config` from
`MODEL_CONFIGS` and gates against that checkpoint's single golden, so the two
DeepSeek-V4-Flash cases measure one number one way. A case changes its serve
argv, never its sampling parameters.

The values follow `reference_generation_config.json` in `LLM_validator` for the
weight family — `temperature` 1.0 for nearly every weight, `top_p` 1.0 or 0.95,
plus `top_k` / `min_p` / the penalties where the family sets them. `max_tokens`
is ours and uniform at 10240: below the 16384 served window, so a model that
starts repeating still stops inside one sample instead of burning the whole
window.

Changing any of these invalidates the goldens recorded under the old contract.
The nightly then reports `fail_config` naming the drifted knob rather than
`fail_accuracy`, and the fix is to re-record with `--update-golden`, not to
widen the band.

## Comparison rules

1. **Identity gate**: `chip` must match; `checkpoint_tail` (when present) must
   match — prevents cross-chip or cross-checkpoint comparison. The accuracy
   lane serves by Hugging Face id, so the tail is the whole `<org>/<name>`;
   when a case serves a path the helper keeps its last two segments, which
   survives a different mount root.
2. **Golden gates** (when a formal golden exists), in order:
   a. **Completeness**: `num == dataset.num_expected`.
   b. **Generation contract**: `generation` must equal the sampling parameters
      this run used, key by key. A drift, or a golden without the block, is
      reported as `fail_config` — a score from another contract cannot
      arbitrate this run, and blaming the weights for it would be wrong.
   c. **Band**: `golden.score - abs <= score <= golden.score + abs`, i.e.
      `golden ± 0.02` by default. Two points absorbs run-to-run noise on PPU
      and is still narrow enough that a real regression cannot hide; the band
      is symmetric so an abnormally high golden is caught as well.
3. **Threshold fallback** (only when no golden exists): `score >= 0.9`, so a
   first run cannot be reported as acceptable while scoring far below it.
   Configurable via `--threshold`.

Records still carrying the legacy `mode: lower_bound` tolerance keep their
one-sided bound and hard floor, so an older baseline continues to gate exactly
as it did.

## Nightly CI

The Nightly workflow selects Recipe `model_sanity` policies. Leave `models`
blank or pass `recipe:all` for the full set; pass `recipe:<slug1,slug2>` for a
subset. Recipe checks the committed golden's identity, dataset, generation
settings and score band. It does not promote or seed a new baseline.

The `chip` field identifies the device exposed to the Nightly runtime. The
Recipe lanes select Zhenwu M890 and Zhenwu 810E separately and use one golden
per checkpoint and chip. A Zhenwu 810E Recipe case without a golden retains
`gsm8k.pending-review.json` after a full per-question capture above the score
floor; its accuracy gate reports failure until the candidate is reviewed and
committed here as `accuracy_<model>_<chip>.json`.

## Capturing / refreshing

Use the standalone evaluator on the target PPU with the intended checkpoint,
chip and sampling contract. For example:

```bash
python scripts/eval/ppu_gsm8k_eval.py \
    --model-key deepseek_v4_int8 --update-golden
```

## Pending-review → formal promotion

A `.pending-review.json` file never participates in comparison — an unreviewed
first run cannot silently become the baseline. Promote it by either:

1. Review the pending file, then copy it:
   `cp accuracy_<model>_<chip>.pending-review.json accuracy_<model>_<chip>.json`
2. Re-run with `--update-golden`, which writes the formal name directly and
   deletes the pending sibling.

## Model configurations

| Model key | Chip | Cards | Checkpoint | Baseline |
|-----------|------|----|-----------|----------|
| `deepseek_v4_int8` | 890p | 8 | `DeepSeek-V4-Flash-0731-W8A8-INT8` | 0.9689 seeded |
| `deepseek_v4_mxfp4` | 890p | 8 | `DeepSeek-V4-Flash-0731-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9689 seeded |
| `deepseek_v4_pro_mxfp4` | 890p | 8 | `DeepSeek-V4-Pro-0813-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9742 measured |
| `deepseek_v4_1_flash_mxfp4` | 890p | 8 | `DeepSeek-V4.1-Flash-1017-MXFP4-FP8-Engram-MXFP8` | 0.9712 measured |
| `minimax-m3-fp8` | 890p | 8 | `MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9735 seeded |
| `minimax-m3-mxfp4-fp8` | 890p | 8 | `MiniMax-M3-MXFP4-FP8` | 0.9735 measured |
| `minimax-m3.1-flash-fp8` | 890p | 8 | `MiniMax-M3.1-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9735 seeded |
| `glm_5_3_mxfp4` | 890p | 4 | `GLM-5.3-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9689 seeded |
| `glm_5_3_flash_mxfp4` | 890p | 2 | `GLM-5.3-Flash-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9697 measured |
| `kimi_k2_6_mxfp4` | 890p | 8 | `Kimi-K2.6-MXFP4-FP8` | 0.9788 seeded |
| `qwen3.8-flash-next` | 890p | 4 | `Qwen3.8-Flash-Next-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9742 seeded |
| `step-5-preview-fp8` | 890p | 8 | `Step-5-Preview-MoE-Quant-W-FP8-PerChannel-A-FP8-PerToken` | 0.9727 seeded |

`Cards` describes a serving layout, not the golden identity. For example,
the `deepseek_v4_int8` baseline is specific to `890p`, not interchangeable
with the `810e` baseline (`accuracy_deepseek_v4_int8_810e.json`).

The following Zhenwu 810E baselines were promoted from the reviewed full
1,319-question GSM8K captures in [Nightly run 47649088278](https://github.com/vllm-project/vllm-sail/actions/runs/47649088278):

| Golden file | Measured accuracy |
| --- | ---: |
| `accuracy_deepseek_v4_int8_810e.json` | 0.9689 |
| `accuracy_kimi-k2.6-w4a8-int8_810e.json` | 0.9757 |
| `accuracy_minimax-m3-w8a8-int8_810e.json` | 0.9735 |
| `accuracy_minimax-m3.1-flash-w8a8-int8_810e.json` | 0.9704 |
| `accuracy_qwen3.8-27b_810e.json` | 0.9735 |
| `accuracy_qwen3.8-flash-next-bf16-810e_810e.json` | 0.9750 |
| `accuracy_qwen3_5_397b_a17b_w8a8_int8_810e.json` | 0.9689 |
| `accuracy_step-5-preview-w8a8-int8_810e.json` | 0.9712 |

The `glm_5_3_flash_mxfp4` golden comes from the full 1,319-question
[GSM8K capture on Zhenwu M890 TP2](https://github.com/vllm-project/vllm-sail/actions/runs/44549040525).
`qwen3.8-flash-next` is seeded from
the GSM8K number the checkpoint README publishes for this quantized export
(97.42), measured under the same sampling contract this lane runs.

`chip` here is the golden's identity, so a checkpoint evaluated on more than
one board needs one golden per board. Cases that only differ in parallel
layout (`tensor-parallel-size`) still share a golden: the band is the same
±2 points, which is what makes a TP8 baseline a meaningful reference for a
DP8+EP8 run of the same weights — if the two layouts really do diverge by more
than that, the case needs its own `model_key` rather than a wider band.

Sampling parameters per weight (`max_tokens` 10240 for every one of them):

| Model key | temperature | top_p | other | Reference row |
|-----------|-------------|-------|-------|---------------|
| `deepseek_v4_int8` | 1.0 | 1.0 | — | `deepseek_v4_flash` |
| `deepseek_v4_mxfp4` | 1.0 | 1.0 | — | `deepseek_v4_flash` |
| `deepseek_v4_pro_mxfp4` | 1.0 | 1.0 | — | `deepseek_v4_pro` |
| `deepseek_v4_1_flash_mxfp4` | 1.0 | 1.0 | — | `deepseek_v4_1_flash` |
| `minimax-m3-fp8` | 1.0 | 0.95 | — | `minimax_m3` |
| `minimax-m3-mxfp4-fp8` | 1.0 | 0.95 | — | `minimax_m3` |
| `minimax-m3.1-flash-fp8` | 1.0 | 0.95 | — | `minimax_m3` |
| `glm_5_3_mxfp4` | 1.0 | 1.0 | — | `glm_5_3` |
| `glm_5_3_flash_mxfp4` | 1.0 | 1.0 | — | `glm_5_3` |
| `kimi_k2_6_mxfp4` | 1.0 | 0.95 | — | `kimi_k2_6` |
| `qwen3.8-flash-next` | 1.0 | 0.95 | `top_k` 20, `min_p` 0, `presence_penalty` 0, `repetition_penalty` 1.0 | every `qwen3_8` weight |
| `step-5-preview-fp8` | 1.0 | 0.95 | — | `step_5_preview` |
