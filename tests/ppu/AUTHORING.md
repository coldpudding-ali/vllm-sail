# PPU Serving Recipe & Preset Authoring Guide

This guide defines the authoring contract for `recipes/models/` (`ppu-serving/v1`)
and `tests/ppu/policy/` (`ppu-test-policy/v1`) in **vLLM SAIL**. For the live generated
CI matrix and full serving preset catalog, see [README.md](README.md).

## 1. Directory Layout & Single Source of Truth

| Path | Ownership | Contents |
| --- | --- | --- |
| `recipes/models/<org>/<model>.yaml` | Framework serving config | `vllm serve` serving arguments, allowlisted serving env vars, precision variants, hardware overrides, named presets, and optional doc metadata (`meta`, `sources`, `pd_router`) |
| `recipes/manifest.yaml` | Schema manifest | Declares `schema_version`, `serving_schema`, and `bundle_schema` (aligned with `vllm-project/recipes`) |
| `tests/ppu/policy/models/<slug>.yaml` | CI execution policy | Which variant/preset/hardware runs in PR `fast_sanity` or Nightly `model_sanity`, dummy/layer rules, GSM8K & micro-E2E stages |
| `tests/ppu/policy/datasets/<id>.yaml` | Evaluation dataset contract | Dataset version, few-shot count, filters, and expected sample count |
| `tests/ppu/README.md` | Hand-authored entry | Wiki matrix and local rendering instructions |

Every serving parameter belongs in exactly one place: the model's recipe YAML.
Every CI execution and dataset switch belongs in `tests/ppu/policy/`.
Accuracy CI selects Recipe policies with `recipe:<slug1,slug2>` or `recipe:all`;
a blank selection means `recipe:all`. Policies do not declare legacy case replacements.
Recipe accuracy gates continue to use the shared goldens in `tests/e2e/models/_golden/`.
Repository-wide validation rejects any `schema_version: ppu-serving/v1` file
created outside `recipes/models/**/*.yaml`.

## 2. Recipe Boundaries (What Must Never Appear in Recipes)

A serving recipe describes **only** how to launch `vllm serve` for a public model.
`scripts/ci/ppu_recipe.py validate --all` fails closed on the following violations:

- **No policy-owned runtime or auth flags**: Never hardcode `--api-key`,
  `--enable-prefix-caching`, `--no-enable-prefix-caching`, `--disable-radix-cache`,
  `--load-format`, `--model-path`, `--tokenizer-path`, `--served-model-name`, `--host`,
  or `--port`. The executor injects prefix caching according to workload policy (enabled
  for sanity/evaluation, disabled for clean benchmarks) and resolves model/endpoint
  flags at runtime.
- **No invalid historical values**: Clean legacy parameters before onboarding. For
  example, `--gpu-memory-utilization` must be strictly in `(0.0, 1.0]` (never `0`),
  and `--reasoning-parser` / `--tool-call-parser` must match upstream vLLM parsers
  for the model family.
- **No client workload settings**: Do not put input/output sequence lengths (ISL/OSL),
  concurrency lists, prompt counts, or sampling/dataset parameters in recipes.
- **No runtime-mode, auth, or host-specific environment variables**: Variables such as
  `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `CUDA_VISIBLE_DEVICES`,
  `VLLM_API_KEY`, `VLLM_SERVER_DEV_MODE`, or `VLLM_USE_MODELSCOPE` are forbidden in
  recipes. Lower-level runtime/SDK variables (such as `DG_*`, `DEEPEP_*` and `HGGC_*`) are allowed
  only when explicitly declared in `ppu.external_env`.
- **No private infrastructure or unreleased models**: Public recipes must never
  contain local/shared filesystem paths, internal domains or mirrors, IPv4 literals,
  physical hostnames, physical RDMA/IB interface names, credentials, or unreleased /
  non-public model identifiers. Use logical `ppu.assets`, public Hugging Face repo IDs,
  and topology placeholders instead.

## 3. Hardware x Precision Binding Contract

Each target T-Head Zhenwu hardware family supports native `bf16` alongside its
hardware-specific quantized precisions:

| Hardware ID | Device Name | Allowed Variant Precisions |
| --- | --- | --- |
| `zhenwu_m890` | Zhenwu M890 (`ZW-M890P`) | `bf16`, `mxfp4`, `mxfp4_fp8`, `fp4`, `fp8`, `fp8_channel`, `fp8_block`, `w8a8_fp8`, `w4a4_mxfp4` |
| `zhenwu_810e` | Zhenwu 810E (`PPU-ZW810E`) | `bf16`, `int8`, `w8a8_int8`, `w4a8_int8`, `w4a16` (with optional format suffix such as `w4a16_int4`), `mxfp4` or `mxfp4_fp8` with explicit variant hardware |

- `bf16` is supported across all Zhenwu hardware families and is permitted for
  smaller or moderate-sized models that fit cleanly in `bf16` (with or without
  named presets). Omitting `hardware:` on a `bf16` variant keeps it portable across
  both `zhenwu_m890` and `zhenwu_810e` (both compatible hardware targets are
  expanded in `validate --all` and listed in the catalog even without
  `hardware_overrides`); set `hardware:` on the variant or preset when binding to a
  specific chip family.
- For large models (e.g., 100B+ / MoE flagships), prefer the target hardware's
  native quantized precisions (`mxfp4`/`fp8` on `zhenwu_m890`, `int8` on
  `zhenwu_810e`) for serving and performance presets.
- A single model recipe YAML can host `bf16` and multiple quantized variants
  across both hardware families. Non-default variants in a multi-variant recipe
  must explicitly declare distinct `assets`, `hf_model_id`, `golden_model_key`,
  and `served_name` (unless a field is explicitly listed in
  `allow_shared_fields`) so a second precision never silently inherits the
  default checkpoint. Use variant-level `hardware`, `assets`, `hf_model_id`,
  `golden_model_key`, `served_name`, and optional `topology` overrides so each
  checkpoint resolves cleanly without duplicating the recipe file.
- Every preset must match at least one compatible variant by hardware and optional
  `variants:` allowlist. `mxfp4` and `mxfp4_fp8` infer Zhenwu M890. Declare
  `hardware: zhenwu_810e` on the variant for checkpoints served using software
  dequantization there. Plain `fp8` variants target Zhenwu M890.

## 4. Standard Preset Slot Vocabulary & Topology Placeholders

Use the canonical preset slot names below so serving layouts stay uniform across
models and frameworks:

| Slot | Topology `kind` | Purpose | Required Placeholders / Rules |
| --- | --- | --- | --- |
| `prefill` | `single_node` or `multi_node` | Prefill-optimized layout (e.g., smaller TP width or multi-node TP × PP) | Single-node layouts must use local DP equal to global DP. Multi-node layouts use the launch rules below. |
| `decode` | `single_node` (`nodes: 1`) | Decode-optimized single-node layout (e.g., TP8 with MTP / speculative decoding enabled) | None (effective local DP must equal global `--data-parallel-size`) |
| `decode_ep` | `single_node` (`nodes: 1`) | Single-node TP+EP or DP+EP decode (e.g., GLM-5.3-Flash MegaMoE) | Enable `--enable-expert-parallel` and keep all ranks local. |
| `decode_ep` | `multi_node_ep` (`nodes >= 2`) | Multi-node DP+EP decode layout (e.g., 4-node DP32+EP+MTP) | Must enable `--enable-expert-parallel`, wire `{master_addr}` in `--master-addr`, and wire `{node_rank}` in `--node-rank` (`--nnodes` must match `topology.nodes`; `{node_rank}` may additionally template `--data-parallel-rank` / `--data-parallel-start-rank`; for default internal-LB layouts where node 0 hosts the API server, launchers append `--headless` on non-zero node ranks, whereas `--data-parallel-hybrid-lb` runs an API server per node without `--headless` and `--data-parallel-external-lb` runs an API server per DP replica leader without `--headless`) |
| `pd_prefill` + `pd_decode` | `pd_disagg` (paired roles `prefill` + `decode`) | Disaggregated prefill/decode pair using `--kv-transfer-config` | Must be declared as a pair covering identical `(variant, hardware)` targets with compatible `kv_connector` / transfer protocol and matching `kv_role` (`kv_producer` / `kv_consumer`); for `MooncakeConnector`, wire `{kv_ip}` via `VLLM_HOST_IP`, `{ib_devices}` via `kv_connector_extra_config.device_name`, and `{kv_port}` on `pd_prefill` via `VLLM_MOONCAKE_BOOTSTRAP_PORT` (embedded bootstrap) or `kv_connector_extra_config.bootstrap_server_address` (external bootstrap); `pd_decode` receives `remote_bootstrap_addr` per request from the PD proxy |

Formal PPU PR preflight uses the base branch's trusted selector to read PR
recipes. A new preset slot must land in the trusted selector before a recipe
can use it.

Specialized single-node slots already in use by existing recipes (`dp_ep_low_latency`,
`prefill_long`, `eval_longctx`, `decode_nographs`, `tp8`) remain accepted for
compatibility; prefer the canonical four-scenario vocabulary above for new models.
Only declare `prefill_long` or `eval_longctx` when the preset introduces actual
long-context serving overrides distinct from the variant baseline and `prefill`
slot—empty or no-op placeholder declarations are rejected by validation.

### Light Perf

See [Adding a Light Perf model](LIGHT_PERF.md) for the DeepSeek-V4.1-Flash
example, capacity checks and baseline promotion.

Use flat preset names with a `TP_` or `DEP_` prefix and a scenario from
`prefill_only`, `decode_only`, `mixed`, `cached`, `chunked` or `verify`.
Declare the ordered list in `tiers.light_perf.presets` on the model policy.
By default, Nightly expands the list into one job per preset. To resolve a single command,
pass both `--tier light_perf` and `--preset TP_decode_only` (or another listed name).
Existing policies using a single `preset` or legacy `groups` remain valid.

For initial capacity checks, leave `group_by_topology` unset. A manual
`capture_baseline=true` run isolates each case with at least 128K history.
After capacity checks, set `tiers.light_perf.group_by_topology: true`
alongside `presets` to use one job per parallel mode for both capture and
regression. Each job downloads and installs the verified wheels once. Within
that job, presets with matching resolved arguments (apart from `--case`)
and environment share one engine. Other engines start sequentially. An OOM
can invalidate all cases in the same invocation and fails the job. Recheck
the medians with the final grouping before enabling regression.

Use `select.features` and `args` for engine options. Put `vllm bench forward`,
timing options, repeated `--case NAME=SHAPE` arguments and
`--output-json forward.json` in `command`. Set KV length jitter to zero and
exclude the sampler. Verify also excludes the drafter. The runner checks the
request shapes, target-only timing, device count, per-rank samples and CV.
When variants need different shapes, put the full benchmark `command` and its
engine limits in the preset's matching `variant_overrides` entry. The selected
command replaces the base command, including its case list.

Use `tests/e2e/perf/baselines/<chip>/<policy-stem>-tp-decode-only-light-perf.json`
for `TP_decode_only`. Apply the same lowercase and hyphen conversion for each
preset. Each file stores one `median_us` per case. The legacy `prefill_light_perf`
preset keeps `prefill.json` and the original `<policy-stem>-light-perf.json` baseline.

Use `multi_node` for non-PD layouts with two or more nodes, including TP × PP and
DP without expert parallelism. Both `multi_node` and `multi_node_ep` require world
size to equal `nodes × devices_per_node`, `--nnodes` to match `nodes`,
`--master-addr {master_addr}`, and `--node-rank {node_rank}`. Use paired
`pd_disagg` roles for KV transfer.

### Preset and environment overrides

The resolver applies model settings, variant settings, recipe-level hardware
settings, selected features, the preset, the preset's matching
`hardware_overrides` entry, and the preset's matching `variant_overrides` entry,
in that order. Policy runtime switches are applied last.

- Preset overrides are keyed by hardware ID or variant name. Their keys must
  respect the preset's `hardware` and `variants` selectors. Within an override,
  use `topology`, `tp`, `select`, `args`, `env`, `remove_args`, or
  `json_args`. For example, an MXFP4-only PD override can pin `--block-size 256`.
  `json_args` deep-merges recognized JSON options, including `--kernel-config`
  and `--speculative-config`.
- The same preset precedence applies to `select.features` before applying
  the selected feature arguments. `false` disables a feature. `true` enables it
  with its default mode (or first mode if no default is declared). A non-empty
  string selects a named mode, such as `spec_decoding: dspark`.
- List `DEEPEP_*` and other external environment variables in `ppu.external_env`
  before setting them in a recipe.

### Placeholder Validation Contract

Supported topology placeholders are `{master_addr}`, `{master_port}`, `{node_rank}`,
`{kv_ip}`, `{kv_port}`, and `{ib_devices}`. During `validate --all` (both CPU checks
and PPU pin-UT real `vllm serve` argparse verification), `ppu_recipe.py` expands
100% of compatible `variant x preset` combinations, substitutes safe typed dummy
values (`127.0.0.1`, `29500`, `0`, `8998`, `rdma0`), and validates CLI syntax,
JSON objects, environment allowlists, effective world size (`DP x TP x PP x PCP`),
and redaction rules.

For an external speculative draft checkpoint, set
`--speculative-config`'s JSON `model` value to `"{draft_model}"`. Declare
`ppu.assets.draft_model` as a logical key and `ppu.draft_hf_model_id` as a
public Hugging Face repo ID. A variant may override those values. Resolution
uses the provided assets map for offline storage and the public repo ID by
default. This asset placeholder also works in single-node recipes.

## 5. Three-Tier CI Gate Admission Rules

Adding a variant or preset to a recipe does **not** automatically allocate hardware
CI runners. Promotion follows three tiers:

1. **Tier 1 — Static Expansion & Catalog (Mandatory, 100% coverage)**
   Every compatible `variant x preset` must pass `ppu_recipe.py validate --all`,
   pass real `vllm serve` argparse checks in PPU pin-UT, and appear automatically in
   the [generated matrix](README.md) under `## Registered Serving Presets (Benchmark & Disagg Catalog)`.
2. **Tier 2 — PR `fast_sanity` (Selective single-node execution)**
   Create or update a `tests/ppu/policy/models/<slug>.yaml` `fast_sanity` entry only
   when **both** conditions hold:
   - Hardware is `zhenwu_m890` or `zhenwu_810e`, `topology.kind == "single_node"` (`nodes == 1`),
     `frontend_mode == "http"` (at least one TCP OpenAI HTTP API server), and the
     target checkpoint is available in the runner offline HF cache or through
     a matching 810E CI checkpoint mapping; and
   - The preset covers a distinct operator, parallelism, or feature execution path
     (for example, TP4 without MTP `prefill` vs TP8 with MTP `decode`, or single-node
     DP+EP).
   For long-prefill coverage, set `tiers.fast_sanity.probe.long_prefill_tokens`
   to an integer from 1 to 65536 below the model context limit. Fast sanity
   sends one extra token-ID completion on the same server after the short chat
   request. GLM-5.3 and GLM-5.3-Flash use 8192 input tokens and one generated
   token. This checks request length and generation. Verify actual ShardQ
   exchanges and accuracy separately with full weights.

   The single-node CI selector (`scripts/ci/ppu_e2e_select.py`) automatically skips
   `nodes > 1`, `pd_disagg`, and policies exceeding the single-node limits of 8
   devices on Zhenwu M890 or 16 on Zhenwu 810E. Keep variants catalog-only until
   the matching checkpoint is available to CI. Keep `multi_node`,
   `multi_node_ep`, and `pd_disagg` presets static-only until CI supports
   those topologies.
3. **Tier 3 — Nightly `model_sanity` (One GSM8K gate per ready mainline precision)**
   Maintain one full-dataset GSM8K + micro-E2E `model_sanity` policy per ready
   mainline checkpoint (quantized or `bf16`, with a reviewed golden under
   `tests/e2e/models/_golden/`). An 810E trial without a reviewed golden can
   produce a candidate from a successful full-dataset evaluation, but the
   accuracy gate stays failing until a human reviews and promotes it. Do **not**
   duplicate Nightly GSM8K runs for serving-parameter tuning presets.

   Use `tiers.model_sanity.scheduling` only for exceptions. Nightly orders
   each hardware lane by descending `priority` (0–999, default 0) and keeps
   selection order for ties. The default `queue_timeout_minutes` is 210,
   `execution_timeout_minutes` is 120, and `recipe_timeout_minutes` is 110.
   Use positive whole minutes. Keep the Recipe timeout below the execution
   timeout and the combined queue and execution budget at or below 330 minutes
   to leave time for cleanup and artifact upload. See the
   [MiniMax M3 810E policy](policy/models/minimax-m3-810e.yaml) for an example.

## 6. Reference Exemplar & Local Verification

Use [`recipes/models/zai-org/GLM-5.3.yaml`](../../recipes/models/zai-org/GLM-5.3.yaml) together
with [`tests/ppu/policy/models/glm-5.3.yaml`](policy/models/glm-5.3.yaml) and
[`tests/ppu/policy/models/glm-5.3-decode.yaml`](policy/models/glm-5.3-decode.yaml) as
the #0 full-scenario reference exemplar.

Run these commands from the repository root before opening or updating a PR:

```bash
# 1. Validate all recipes, policies, datasets, and 100% variant x preset expansions
python3 scripts/ci/ppu_recipe.py validate --all

# 2. Validate against the real vllm serve parser (inside a vLLM + vllm-sail runtime)
python3 scripts/ci/ppu_recipe.py validate --all --require-vllm-parser

# 3. Render and verify the local matrix preview
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check

# 4. Preview base -> head Resolved Command Diff (posted automatically on PRs)
python3 scripts/ci/ppu_recipe.py diff --base-ref origin/main

# 5. Run CPU unit tests covering recipes, selector, and workflows
python3 -m pytest tests/ut/test_ppu_recipe.py tests/ut/test_ppu_recipe_light_perf.py tests/ut/test_e2e_ppu_pipeline.py -q
```

Before requesting review, complete the 3-item **Model Recipe Sign-off** checklist
in [`.github/pull_request_template.md`](../../.github/pull_request_template.md) and
review the generated matrix and `Resolved Command Diff` in Recipe CI Validate.
Download the `public-docs` artifact for the full outputs.
