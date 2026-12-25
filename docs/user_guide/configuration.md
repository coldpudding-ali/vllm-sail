# Configuration

Set environment variables before starting vLLM so the server and worker processes
inherit the same configuration. Runtime defaults and metadata are defined in
[`vllm_sail/envs.py`](../../vllm_sail/envs.py); see the generated
[Runtime environment variables](environment_variables.md) reference for the full
table of variables, defaults, choices and aliases.

Every `VLLM_SAIL_*` runtime variable accepts the corresponding `VLLM_PPU_*`
name for compatibility. The SAIL name takes precedence whenever it is set,
including `0` or an empty string. An empty boolean is false; an empty backend
selection uses its default. Boolean truthy values are `true`, `1`, `yes` and
`on`, case-insensitively. `is_set()` recognizes either name, and `snapshot()`
reports effective values under SAIL names. `VLLM_DEEPEPLL_RECV_HOOK`,
`VLLM_GDN_DECODE_KERNEL`, and `VLLM_STEP5_INDEXER_FP8_AS_FP16` keep their
shared or upstream names and have no `VLLM_PPU_*` aliases. `VLLM_SAIL_NVTX_PROFILE`
and `VLLM_SAIL_DISABLE_MEGA_MHC` additionally accept `SAIL_NVTX_PROFILE` and
`SAIL_DISABLE_MEGA_MHC` after their `VLLM_PPU_*` aliases.

## Plugin discovery

vLLM discovers the installed plugin through package entry points. If you use
vLLM's plugin allowlist, include `ppu`:

```bash
export VLLM_PLUGINS=ppu
```

The same name enables platform discovery and the general hook that installs
registrations and model integrations. Include any other plugins needed by your
application in the allowlist.

## Backend selection

See [Backend selection](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#backend-selection) for the full
list of runtime backend toggles (`VLLM_SAIL_MOE_BACKEND`,
`VLLM_SAIL_DENSE_BACKEND`, `VLLM_GDN_DECODE_KERNEL`, `VLLM_SAIL_QSA_KERNEL`,
DeepGEMM/PLA/DeepSelect/DeepEP switches and fused quantization flags).

On Zhenwu M890, `VLLM_SAIL_OPT_PER_TOKEN_FP8=1` enables the native dynamic
per-token FP8 quantizer, and `VLLM_SAIL_FUSE_SHARED_SILU_FP8=1` enables fused
clamped SwiGLU and FP8 quantization for supported DeepSeek shared experts.
Both are opt-in. Unsupported inputs retain the existing implementation. See
[Runtime Environment Variables](environment_variables.md) for their settings.

Without a scale upper bound, these kernels follow SGLang's per-token FP8
rounding: the dense path permits zero scales for zero rows, and fused SwiGLU
uses a `1e-10` minimum row maximum. This differs from vLLM's default scale
floor, so enabling these flags is not a bitwise-equivalence guarantee. When
`scale_ub` is supplied, the quantizer preserves vLLM's bounded-scale behavior.

For example, to request the MoE DeepGEMM backend:

```bash
VLLM_SAIL_MOE_BACKEND=deepgemm vllm serve /path/to/model
```

Leave backend variables unset for normal capability-based selection.
An explicit choice still requires the corresponding library, device support and
compatible tensor layout. Avoid setting overlapping backend controls while
diagnosing a selection issue.

INT8 dense `deepgemm` is used for BF16 output without bias. Layers with bias
use ACEXT when selected and available, otherwise Triton fuses bias in its GEMM.
Symmetric INT8 dense layers fall back to Triton when neither DeepGEMM nor ACEXT
is selected; `VLLM_SAIL_DENSE_BACKEND=triton` selects that path directly. Triton
input quantization is controlled separately by `VLLM_SAIL_USE_TRITON_INT8_QUANT`.
Asymmetric INT8 activation quantization still requires the unsupported CUTLASS
zero-point path.

On PPU, GDN decode `auto` prefers PLA when `VLLM_SAIL_USE_PLA` permits it
and the model meets the requirements below. Otherwise it tries the registered
native fused kernel, then Triton.
An explicit `pla`, `cuda` or `triton` choice overrides that legacy switch for
GDN decode only. Prefill and KDA retain their existing selection.

GDN PLA decode requires Q, K and V to share an FP16 or BF16 dtype, an FP32
or BF16 SSM state pool, and K=V=128. The PLA kernels accumulate in FP32 and
round on state write-back. BF16 state was verified with PLA >= 1.1.0 on
Zhenwu M890. KDA PLA decode still requires `--mamba-ssm-cache-dtype float32`.
The resolver preserves the configured cache dtype. Direct GDN decode calls
with FP32 activations fall back to Triton. Explicit backend choices fail at
initialization for missing dependencies or unsupported static configurations,
including `pla` with an FP32 model.

Native `cuda` requires a real CUDA dispatch implementation. A schema or an
unsupported-op stub is insufficient. Its fused MTP kernel applies only to
eligible batches. Other batches use the existing Triton path. The new HGGC
port still requires native build and device correctness verification before
deployment.

On PPU, Qwen4Exp QSA (query-sparse attention) `auto` selects FA3's QSA kernel
when every gate passes and otherwise keeps the upstream Triton kernel, logging
the reason once per distinct decision. The gates are: a BF16 main KV cache
(FA3's QSA path rejects FP8 outright), head dimension 256, at most 32 query
heads per KV head, and a `flash_attn_3` build whose QSA entry point carries the
`qsa_allow_aiu` argument and passes a numerical self-test. `cuda` and `triton`
pin either side for A/B measurement; an explicit `cuda` that fails a gate raises
at layer construction rather than falling back silently. Selection is per layer,
so a model whose layers disagree on KV-cache dtype resolves each independently.

Note that FA3's hand-tuned QSA kernels require one KV head per rank under the
interleaved KV-cache layout this pin allocates. Per-rank KV heads are
`max(1, num_key_value_heads // tp_size)`, so with this model's two KV heads any
even tensor-parallel size of 2 or more replicates them down to one per rank and
reaches a tuned kernel, while tensor-parallel size 1 keeps two and runs FA3's
QSA-aware generic kernel. Correctness is unaffected. Use `triton` to compare
against the Triton kernel on your own shape.

## Simulated MoE routing

Set `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=fused_uniform_random` for PPU
benchmarks: it generates Top8 distinct IDs for 352 experts with FP32 unit
weights, requiring modular experts and native `_ppu_C.step5_uniform_random`.
Other supported shapes use reference routing. Compare against `uniform_random`
with the same modular backend. Disable microbatching (`--enable-dbo` off,
`--ubatch-size 1`); direct graphs in `vllm bench forward` are unsupported.
For distributed Step5 TP/EP runs, use `--moe-backend deep_gemm_mega_moe`
to synchronize replicated BF16 tail routing.
These strategies are only for profiling/benchmarks, not balanced assignments
or valid inference outputs. Validate on hardware before reporting performance.

## Step5 configuration lifetime

All `VLLM_SAIL_STEP5_*` settings and `VLLM_STEP5_INDEXER_FP8_AS_FP16` use the
same lazy access as other model settings: each `envs` attribute read resolves
and parses the current process environment, including aliases. The general
plugin startup hook does not freeze these values. `is_set()` checks the current
environment, and `snapshot()` parses the current values on each call.

Set configuration before starting vLLM to keep workers consistent. Updating
`os.environ` affects subsequent reads in that process, not other processes,
already-created model/cache state or captured CUDA graphs. Restart the server
and workers when changing configuration that affects those objects.

## Step5 MegaMoE INT8

Zhenwu 810E (`PPU-ZW810E`, SM80) can select the Step5 INT8 W8A8 MegaMoE
source implementation:

```bash
vllm serve /path/to/step5-int8 --tensor-parallel-size 4 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe
```

The checkpoint must use the `compressed-tensors` `int-quantized` format:
expert weights use static symmetric 8-bit INT quantization with `channel` scales,
and inputs use dynamic symmetric 8-bit INT quantization with the `token` strategy.
The expert layer validates both the gate/up and down banks; it does not
implicitly convert FP8 or MXFP4 weights to INT8. This configuration automatically
selects `int8xint8`. You may explicitly set
`VLLM_SAIL_MEGA_MOE_MMA_TYPE=int8xint8`, but this value is not valid for FP8
or MXFP4 checkpoints. The existing DeepSeek v4.1 INT8 path remains available. The existing MXFP4 default remains `fp8xfp4`, and the M890 path is
unchanged.

Install a [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) build
exposing `int8_int8_mega_moe`, `transform_weights_for_mega_moe`,
`mega_moe_pre_dispatch` and `get_symm_buffer_for_mega_moe`.
INT8 dispatch uses `group_size=0` and the kernel recipe `(1, 1, 0)`;
`VLLM_SAIL_USE_TRITON_INT8_QUANT` does not control activation quantization inside
MegaMoE. Actual expert dimensions require hidden ≥ 2048 and divisible by 512,
a positive intermediate dimension divisible by 256, top-k of 1–16, and at most
128 experts per EP rank. Step5's SiLU and `swiglustep` (clamp=7.0) are supported,
with BF16 inputs and outputs.

EP is required, and the expert count must be divisible by the number of EP ranks.
The example above uses TP4/EP4; adjust deployment parallelism for the model's
expert count, the limit of 128 experts per rank, and available devices. Disable
EPLB, redundant experts, DBO and concurrent microbatches (`--ubatch-size 1`).
INT8 does not enable UltraEP or static expert replicas. Tail layers explicitly
ignored by the checkpoint remain BF16. Before dispatch, padded routing IDs are
set to `-1` and weights to `0`. Weights are transformed only once after loading;
online reloading is unsupported. Complete warmup for the first workspace
allocation before CUDA graph capture. This source integration does not establish
full-model or multi-device correctness or performance acceptance. Follow the
[verification guide](verification_guide.md) for device and model validation
before deployment.

## Step5 Prefill Attention

`VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND` defaults to `flashinfer`. Selecting
`native` enables the PPU native path for supported inputs. If the backend
variable is unset, the compatibility switch
`VLLM_SAIL_STEP5_DSA_PREFILL_PPU=1` also selects `native`.

`VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION` defaults to `0` (`False`).
Set it to `1` to batch native attention after all chunks have supplied their
selections. It only affects native prefill; the indexer still consumes chunks. It does not select the native backend, affect decode,
or change FlashInfer or non-PPU execution. Unsupported native inputs still
fall back to FlashInfer before launch.

Zhenwu 810E (`PPU-ZW810E`, SM80) provides a separate BF16 native prefill and
decode implementation. Prefill supports the existing batch/chunk lifecycle and
selection transfer across 4096-query chunks; decode reads the selected paged
KV directly instead of the Triton split decode. Both require a rebuilt
extension containing the `step5_dsa_attention_sm80` and `step5_dsa_regions_sm80`
launchers; older extensions fall back before launch instead of invoking the
M890 kernels. Supported inputs require BF16 cache, one KV group for prefill,
8/16 query heads, head dimension 192, BF16 packed K/V dimension 384, block
size 16/32/64/128, and at most 513 selected regions including the current
region. Decode applies the headwise gate and clears inactive rows when
`clear_inactive` or a gate is given, as the Triton path does.

On SM80, `VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE` is the query tile handed to
the native prefill launcher: `0` (default) uses one-query tiles for at most 32
rows, four-query tiles otherwise and eight-query tiles for 8 heads with at
least 256 rows; `1`, `2`, `4` and `8` request that many queries per tile.
Each query keeps its selection order, duplicates and causal boundaries;
selections are neither sorted nor deduplicated. Explicit tiles are experimental
and are not guaranteed to outperform the automatic choice.
FP8 native prefill remains M890-only; SM89 tuning and the default `flashinfer`
backend are unchanged. `VLLM_SAIL_STEP5_DSA_SCORES` selects the scorer independently
and does not select the attention backend. Validation of these kernels and the
real attention entry point does not establish model, serving or multi-device
performance acceptance.

## Step5 joint preparation

`VLLM_SAIL_STEP5_JOINT_PREPARE=1` enables an experimental lane-streaming main
norm kernel and cache-dtype/token-aware launch tuning for joint preparation.
The norm streams each lane's FMA inputs before loading the full norm/RoPE tile,
reducing its live register footprint. Sequential FMA, ascending XOR reduction,
activation rounding and RoPE arithmetic remain unchanged.
It defaults to `1` (enabled); the `VLLM_PPU_STEP5_JOINT_PREPARE` alias remains supported,
with the SAIL name taking precedence. The switch is read lazily when selecting
the launch configuration; set it before startup and CUDA graph capture.
Changing it does not alter an already-captured graph.

Only PPU SM89, 8–1024 tokens, TP4 local main QH16/KH1 with dimension 192 and
RoPE64, indexer H4 padded to H8 with dimension 256 and RoPE32, BF16 activations,
FP32 main norm weights, E4M3 indexer query storage, BF16 or E4M3 main KV cache
storage and no fused CSA update qualify. Both main K/V caches must match the
launch's cache mode; tuning does not cast them or change their scale semantics.
Within that contract, E4M3 main KV caches select eight warps. BF16 main KV caches
select eight warps for 8–13, 23–25 or 63–65 tokens and four warps otherwise.
These small BF16 intervals are measured tuning regions, not a general rule for
nearby unmeasured token counts. In particular, BF16 at 192 or 1024 tokens keeps
four warps. Both cache dtypes remain eligible; choosing four warps for BF16 is
not an unsupported-contract fallback.
Other shapes, dtypes, layouts or launch options retain the original kernel and
configuration. Set the switch to `0` to restore the original four-warps kernel.
This does not change the direct scorer switches, output allocation, cache layout
or indexer helper. The original helper remains separate from the tuned body.

The main KV cache setting defaults to `--kv-cache-dtype auto`, which normally
follows the model's activation dtype: BF16 Step5 models use BF16 main KV caches
unless the user or checkpoint KV quantization configuration selects FP8.
`VLLM_STEP5_INDEXER_FP8_AS_FP16` controls separate indexer query/summary storage,
not the main KV cache dtype. FP16 indexer storage retains the four-warps launch.

The kernel name remains `_joint_prepare` in both configurations. When enabled,
`JointPrepareLaunch` logs each distinct grid/reason/warps/main-cache-dtype selection
once, up to 64 records per wrapper. Check `route=tuned`, `reason=eligible`,
`implementation=lane_streaming`, `main_cache` and matching
`selected_num_warps`/`compiled_num_warps` to confirm selection. Eligible BF16 launches can correctly report four warps.
`route=baseline` includes the first unsupported contract reason. Disabled launches
are silent. Logs describe eager launches or capture, not subsequent graph replays.
The installed worker must include this wrapper and its general-plugin patch;
setting an environment variable alone cannot update an older installation.
An explicit SAIL value of `0` or an empty string overrides a PPU alias of `1`.

The measured benefit is a single-launch warm-cache graph-event diagnostic on
configuration-derived shapes, not captured serving inputs. Correctness is checked
byte-for-byte against the original PPU kernel, including offset views and cache
writes; this is not a model accuracy oracle. ACU counters are separate profiler
evidence and are not inferred from event timing. Cold-cache performance,
whole-model accuracy and HTTP throughput remain unverified. The switch defaults
to enabled within the contract above; set it to `0` to disable tuning.

## Step5 QK Norm, RoPE and KV Cache

Set `VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV=1` to enable the Triton cache-write
fusion on Step5 M890 BF16 inputs with head dimension 192 and rotary dimension
64 or 192. The default is on. The same switch selects the split decode-verification
preparation: at verification sizes (M <= 128, one KV group, 4/8 indexer heads) the
separate PPU QK-norm/RoPE/KV and slot-first indexer kernels run instead of the joint
prepare kernel, with the CSA ring/summary update fused in the indexer kernel. Larger
batches and FP8 KV cache paths keep their existing dispatch. Use separate compilation
cache directories when comparing the setting on and off.

Zhenwu 810E (PPU SM80) reuses `VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV` to select a
separate SM80 token-tiled QK norm/RoPE/KV-write implementation for BF16 inputs,
head dimension 192, rotary dimension 64/192, 1–11264 tokens, and local
`(Q heads, KV heads)` of `(16, 1)`, `(16, 2)` or `(8, 2)`. Other contracts and
switch value `0` retain the original native path.
SM80 decode split preparation selects a separate static-fragment main kernel
and slot-first indexer only for 1–128 tokens, 4 indexer heads, indexer rotary
dimension 32, local main attention `(Q heads, KV heads, rotary)` of
`(16, 1, 64)`, BF16 activations/RoPE, FP32 main norm weights, main epsilon `1e-5`,
zero-centered bias `1`, non-FP8 KV caches and matching K/V cache strides.
It supports CSA and E4M3 byte or quantized FP16 storage. Unsupported contracts
or switch value `0` retain the joint path. The existing M890 implementation,
launch configuration and dispatch are unchanged. Device kernel correctness and
warm-cache microbenchmarks do not establish whole-model accuracy, cold-cache
performance or serving throughput acceptance.

## Step5 Score

`VLLM_SAIL_STEP5_DSA_SCORES` selects the **prefill** scorer:

| Mode | Behavior |
| --- | --- |
| `v0` (default) | Keep the upstream call chain. |
| `v1` | Resident-block scoring; attempt one launch per eligible layer forward. |
| `v2` | Prefer whole-layer compact FP8 scoring, otherwise whole-layer resident; ordinary H4 chunks keep their existing path. |
| `v3` | Force group/chunk scoring with compact FP8 and grouped ordinary H4 enabled; never consolidate whole-layer scores. |

Step5 variables are read lazily and retain their `VLLM_PPU_*` aliases;
SAIL takes precedence. Prefill and decode modes are independent.

One launch covers all actual queries and all local KV groups on one device,
not one launch per group or chunk. Original chunk metadata, selection, causal
lengths, paired-head mapping, and attention prepare/finish remain unchanged.
Summary K is packed once after the original summary update and shared between
all groups within that forward. Q, packed K, and scores are never cached across
forwards or layers; only validated step-local metadata may be reused.

`VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES` is a lazily read nonnegative integer, default
`1073741824` (1 GiB), with `VLLM_PPU_STEP5_DSA_SCORE_MAX_BYTES` as its alias.
The exact FP32 score-output demand is `actual_tokens * local_groups * regions * 4`;
equality with the budget is allowed. This limits scores only, not total temporary
or peak memory. It applies to `v1/v2`; set `0` for same-scorer chunked A/B.
`v3` always uses chunks regardless of this budget, so no extra variable is needed.
Exceeding the budget rejects consolidation before new score metadata/output
allocation or launch; all groups retain the original 128 MiB chunk behavior,
with a deduplicated fallback log.

`v3` replaces the former `v2 + SCORE_MAX_BYTES=0 + SCORE_GROUPED=1`
combination. Ordinary H4 prefill chunks reuse the grouped scorer with up to
16 queries per group. H8, paired H4 and H16 retain their existing chunk
contracts and fallbacks; selector, attention backend and tolerances are unchanged.

For isolated A/B, compare `v2 + SCORE_MAX_BYTES=0` against `v3`. The grouped
candidate still requires SM89, FP8 queries, FP32 weights, dimension 256,
regions > 512, at least 256 chunk queries and a full request-local group.
Unsupported contracts fall back before launch.

On Zhenwu 810E (SM80), `v2/v3` use a separate grouped scorer accepting E4M3
bytes or E4M3-quantized FP16 query/summary storage selected by
`VLLM_STEP5_INDEXER_FP8_AS_FP16=1`, with FP32 weights, dimension 256 and 4/8/16
indexer heads. Query groups form only within a request, never across requests,
and scores from different KV groups are not merged.
`v2` prefers whole-layer compact scoring and uses chunked compact scoring when
the budget is insufficient; `v3` always runs per group/chunk without consolidating
whole-layer scores. `v1` retains whole-layer call consolidation and software
scoring; `v0` retains the original call chain, but the SM80 packed Python launcher
supports both storage formats. The SM80 grouped scorer defaults to 4 query rows
and grid cap 8. E4M3 bytes use tile 32 (4 warps for H4/H8, 8 warps for H16);
quantized FP16 uses tile 64 and 4 warps. Explicit offline configurations take
precedence. Small byte-storage H16 shapes have not been shown to outperform the
software baseline; gains from other shapes must not be generalized to this
contract. SM80 does not use SM89's hardware FP8 resident/grouped kernel.
The SM89 grouped admission and tuning described above remain unchanged.

Whole-layer resident scoring retains the existing PPU hardware E4M3 eligibility
(device capability >= 8.9), with FP8 queries, uint8 shared packed K, FP32 weights,
dimension 256, valid H4/H8/H16 views and complete runtime contracts. Compact is
restricted to SM89 and further requires effective H4/H8, regions > 512 and at least
256 queries containing a full request-local query group. H16 does not enable
compact and uses whole-layer resident when eligible. Tails stay in the selected
whole-layer scorer, with original masking and paired lengths, instead of
silently launching another scorer.

`VLLM_SAIL_STEP5_DSA_SCORE_DECODE` selects only decode/MTP score computation,
with alias `VLLM_PPU_STEP5_DSA_SCORE_DECODE`:

| Mode | Former configuration | Behavior |
| --- | --- | --- |
| `v0` (default) | `SCORE_DIRECT=0` | Original direct call chain. |
| `v1` | `SCORE_DIRECT=1`, `SCORE_DIRECT_MTP=0` | Experimental query/weights-resident scorer. |
| `v2` | `SCORE_DIRECT=1`, `SCORE_DIRECT_MTP=1` | Experimental guarded MTP scorer. |

On SM89, both candidates retain the four FP32 FMA chains and addition order.
Admission requires PPU SM89, H8, FP8 queries, uint8 summaries, FP32 weights, dimension 256
and the original 128-region tile. FP16 indexers and unsupported contracts fall
back before launch. Decode mode does not change prefill, selector, attention,
output allocation or metadata, and is independent of prefill's score budget.

`v1` includes the measured  launch configuration (`workers=3`, `num_warps=4`,
`num_stages=1`, `HOIST=True`, `SPLIT=True`) only for the recorded 64-token,
query_len=4, groups=1 layout and its exact shape/stride/capacity contract.
Other admitted layouts retain the existing resident launch parameters.

`v2` does not apply that launch tuning. It additionally requires query_len=4,
groups=1, a positive multiple of four query tokens and positive score capacity.
There is no request-count whitelist or long-context window restriction. Within
the guarded kernel, K is shared when actual sequence length is at least four
tokens and all four slots of the request are active. Other requests use original
direct score computation, not the `v1` resident candidate. Device-side fallback
still has branch overhead. Sequence length is in tokens; score capacity is in
summary regions. Input 128K plus output 4K spans decode lengths 131072–135168;
query_len=4 is one MTP step, not the total output length. Synthetic device UTs
cover 48 requests in this window, but do not establish full-model accuracy or
HTTP throughput. Fixed FP32 oracle failures remain acceptance failures.

Zhenwu 810E (PPU SM80) uses a separate direct scorer under the same `v1` mode:
H8/D256, FP32 weights, E4M3 byte or quantized FP16 storage, 1–128 tokens,
1–3 row groups, query_len 1–4, and summary capacity 1–131072. Actual shapes,
strides, devices and metadata must match the original call contract.
It uses `workers=16`, `num_warps=4` and internal 64-region staging.
Quantized FP16 storage uses `num_stages=1`; E4M3 byte storage uses `num_stages=2`.
It retains the four FP32 FMA chains, left-associative addition and the original
write boundary rounded up to 128 regions; unspecified tails are not written.
Unsupported contracts, `v0` and SM80's `v2` fall back to the original direct
implementation. SM89 resident/MTP implementations and tuning are unchanged,
and the default remains `v0`. Synthetic device-operator acceptance does not
establish model accuracy or serving throughput.

```bash
export VLLM_SAIL_STEP5_DSA_SCORES=v3       # chunked prefill with grouped H4
export VLLM_SAIL_STEP5_DSA_SCORE_DECODE=v1 # resident decode; v2 selects guarded MTP
```

## MiniMax M3 channelwise FP8 MegaMoE

On Zhenwu M890, select the routed expert backend explicitly:

```bash
vllm serve /path/to/MiniMax-M3.1-Flash-FP8 --tensor-parallel-size 8 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe
```

For compressed-tensors E4M3 per-output-channel expert weights with dynamic
per-token FP8 activations, the checkpoint selects the FP8×FP8 kernel; do not
set the MXFP4 MMA selector. DeepGEMM-for-sail must expose
`fp8_fp8_mega_moe` and `transform_weights_for_fp8_mega_moe`. EP partitions
the routed experts evenly across the TP group; the shared expert runs
separately. Each expert matrix of shape `[out_features, in_features]` must
have an FP32 scale of shape `[out_features, 1]`. Blockwise FP8 checkpoints,
EPLB and data parallelism are not supported by this path.

## Step5 Native DSA Selector

`VLLM_SAIL_STEP5_DSA_SELECTOR_PPU=1` continues to select native `selector_v2`;
the default remains `0`, independently of the external `deep_select` library.
Zhenwu 810E (PPU SM80) uses a separate SM80 implementation for non-packed FP32
scores with width 4096–16384 and TopK 512–1024: contiguous lane accesses,
four-way score prefetching and warp-local register compare-and-swap operations.
Other devices, smaller TopK values, packed page mappings and longer score rows
retain the original launcher. Zhenwu M890 (PPU SM89) kernels and thread-selection
rules are unchanged; no environment variable is added.

`VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT` still defaults to `1`. SM80 native
fused sort automatically selects 256 threads for width at most 8192 and at least
192 total rows. Other native calls retain the original threshold of at least
1000 rows for selecting 256 threads; explicit `threads=256/1024` takes precedence.
Prefill with 3072–4096 rows, TopK 512 and width at most 8192 still uses the existing
Triton stabilization specialization. Switch value `0` retains separate
stabilization. The output contract is unchanged: ascending region IDs, smallest
IDs for cutoff ties, left-side `-1` padding and the current region last.

After modifying native sources, rebuild and install the extension in a SAIL SDK /
SAIL PyTorch environment; setting environment variables alone cannot update an
existing `_C.so`. Synthetic kernel correctness and warm-cache microbenchmarks
for this optimization do not establish real-model accuracy, serving throughput,
cold-cache performance, multi-rank validation or SM89 performance acceptance.

## DeepSeek V4.1

The main integration retains upstream V4.1 target/DSpark execution, shared KV
and index metadata, and adds PPU attention, delayed mHC, channelwise dense/Engram
quantization and checkpoint-name mappings. These source adaptations still need
device, model-load and inference verification; see the
[verification guide](verification_guide.md).

### MegaAttention output projection

On Zhenwu M890, MegaAttention automatically selects the output format from the
loaded `wo_a` weights. `DeepSeek-V4.1-Flash-1017` keeps the BF16 projection with
dequantization. A checkpoint with per-channel FP8 `wo_a`, such as
`DeepSeek-V4.1-Flash-1017-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken`,
uses FlashMLA per-token FP8 output and FP32 scales directly in DeepGEMM's
channelwise FP8 einsum for both prefill and decode.

Enable MegaAttention with `VLLM_SAIL_FUSED_NORM_ROPE_ATTN=1` and
`VLLM_SAIL_PPU_KV_MXFP8=1`. The direct FP8 projection requires FlashMLA-for-sail
PR #59 or later and a DeepGEMM-for-sail build with channelwise FP8 einsum.

### MegaMoE

On Zhenwu-810E, DeepSeek V4 and V4.1 INT8 MegaMoE can use vLLM EPLB.
For a compatible channelwise INT8 checkpoint, an example with eight
redundant experts is

```bash
vllm serve /path/to/deepseek-int8 --tensor-parallel-size 8 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe \
  --enable-eplb --eplb-config '{"num_redundant_experts":8}'
```

The routed expert count plus redundant experts must be divisible by the EP
size, with at most 128 physical experts per rank. Load-time processing
interleaves INT8 gate/up weights and their FP32 scales once. EPLB moves
both projections and both scale tensors together in this layout. Restart
the server to load a new checkpoint. Step5 INT8 still requires EPLB off.

For INT8 MegaMoE with TP=PCP=1 and DBO disabled, set
`VLLM_SAIL_INT8_MEGA_MOE_WORKSPACE_MIB` to a positive per-workspace
memory ceiling. Keep `VLLM_SAIL_INT8_MEGA_MOE_CHUNK_SIZE` at zero.
At warmup each EP group uses the lower of this ceiling and half the least
free device memory. The DeepGEMM layout API determines the aligned row
capacity. Reserve space separately for model activations and the KV cache.
All forwards share the same allocation for a given group and geometry.
Eager execution splits oversized steps into synchronized rounds using the
largest scheduled row count across ranks. Graph capture requires enough
space for a full step. Leaving both variables unset retains the normal
scheduler-sized allocation.

On Zhenwu-M890, use the following command to enable expert parallelism with MegaMoE.

```bash
vllm serve /path/to/deepseek-v41 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe
```

The mode selects the activation precision for MXFP4 routed expert weights.
All three modes return BF16 outputs. Install a
[DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) build exposing
the selected kernel and its weight transform, where applicable.

| Mode | `VLLM_SAIL_MEGA_MOE_MMA_TYPE` | Activation | Expert dimensions |
| --- | --- | --- | --- |
| W4A4 | `fp4xfp4` | SwiGLU, SiTU | Hidden ≥ 2048 and divisible by 512. Intermediate divisible by 64. |
| W4A8 (default) | `fp8xfp4` | SwiGLU, SiTU | Hidden divisible by 256. Intermediate divisible by 128. |
| W4A16 | `bf16xfp4` | SiTU | Hidden divisible by 256. Intermediate divisible by 128. |

DeepSeek V4/V4.1 uses SwiGLU and can select W4A4 or W4A8. Kimi K3's native
latent MoE uses SiTU and requires an eligible MXFP4 checkpoint. The platform
gate checks hardware and DeepGEMM availability without choosing a weight
layout. Each expert layer checks the selected kernel API, geometry and
activation. W4A8 still requires EPLB to be disabled
because rebalancing can change the inverse weight scale captured by the kernel.
W4A16 refreshes its transformed weight banks each step when EPLB is active.
Restart the server to replace checkpoint weights
with W4A8 or W4A16, whose transformed banks are bound by CUDA graphs. Shared
experts run as a separate MLP.

Upstream DeepSeek uses GateLinear with fused top-k for small local batches.
Larger local batches require a DeepGEMM build exposing `bf16_mega_gate`.

`VLLM_SAIL_MOE_BACKEND=deepgemm` continues to select the ordinary PPU DeepGEMM
expert backend. Use the CLI selection above for MegaMoE.

Indexer precision is independent of the expert mode. On M890, DeepSeek V4
and V4.1 default to MXFP4 indexer Q/K with BF16 scoring weights. GLM-5 and
GLM-5-Next retain their FP8 indexers with FP32 scoring weights; GLM-5-Next
uses the legacy FP8 DeepGEMM API and pads its query heads to at least 32.
On Zhenwu 810E, the GLM indexer uses INT8. Selecting MXFP4 indexer cache
explicitly is supported only for DeepSeek V4/V4.1 on M890. These format
rules do not enable MegaMoE for GLM's ordinary FusedMoE path.

The integration retains upstream's `SparseAttnIndexer` for dense
scoring, including candidate masking. V4/V4.1 query producers use the selected
operator's `weights_dtype` contract. The separate candidate-only
`SparseMQAIndexer` path can be enabled for DeepSeek V4.1 on M890 with
`--attention-config '{"indexer_sparse_logits":true,"indexer_kv_dtype":"mxfp4"}'`.
It requires the SAIL DeepGEMM sparse APIs from
`deep_gemm==1.1.0+v1.1.0.ppu2.2.1`, the
`deep_select==1.0.1+v1.0.1.ppu2.2.1` wheel,
`VLLM_SAIL_USE_DEEPSELECT=1` (default), and top-k backend `auto` or
`deep_select`. The candidate-source layer still uses dense scoring; later
indexers score only its candidate blocks and return request-local token indices.

This path requires 32 indexer heads, head dimension 128, candidate blocks of
8/16/32 positions, and a power-of-two candidate count yielding 4–4096 sparse
blocks divisible by four. Top-k must fit the candidate width and be at most
4096; upstream DeepSelect row-alignment constraints still apply. Context
parallelism and non-MXFP4 indexer caches are rejected. Missing or disabled
dependencies fail at startup instead of silently selecting dense scoring.
Keep the option disabled to use the dense indexer. PPU inference correctness
and performance for the candidate-only path still require device validation.

Prefill chunking retains upstream's chunker and BF16 budget conversion for the
sparse backend. The PPU sparse builder includes SAIL's physical row padding in
that budget; the dense path keeps the conservative upstream FP32 budget.

### Mega mHC

On Zhenwu M890 (`ZW-M890P`, capability 8.9), DeepSeek V4.1 automatically uses
the PPU DeepGEMM Mega mHC kernel for `hidden_size=5120`, `hc_mult=4` when a
DeepGEMM build exposing `mega_mhc` is installed. Set
`VLLM_SAIL_DISABLE_MEGA_MHC=1` (also accepts `VLLM_PPU_DISABLE_MEGA_MHC` and
`SAIL_DISABLE_MEGA_MHC`) to disable the PPU Mega mHC gate and fall back to the
upstream TileLang mHC path for A/B bisection.

### Fused norm-rope sparse attention

An opt-in PPU fused norm-rope sparse-attention path is available for DeepSeek
V4.1 when using a compatible `flash_mla` wheel. Enable it with
`VLLM_SAIL_FUSED_NORM_ROPE_ATTN=1` and `VLLM_SAIL_PPU_KV_MXFP8=1` (528-byte
MXFP8 KV record, read once per process); optional Zhenwu M890 extensions are
`VLLM_SAIL_PPU_KV_NVFP4=1` (lossy 288-byte NVFP4 compressed KV record when
`sliding_window % 8 == 0`) and `VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE=1` (exact
per-token FP32 output scales). See
[DeepSeek V4.1 variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#deepseek-v41) for exact
defaults and aliases.

When any capability, wheel, or topology gate is closed, the selector falls back
to the baseline attention class and logs the closing gate.

## Model-specific sparse attention

### GLM-5-Next kpool

On Zhenwu 810E, the INT8 kpool indexer defaults to
`VLLM_SAIL_KPOOL_DECODE_LOGITS=paged`. Set it to `non_paged` to use the
gathered-cache fallback, which is bounded by `VLLM_SAIL_KPOOL_MAX_DENSE_POOLS`. See
[GLM-5-Next kpool variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#glm-5-next-kpool).

### MiniMax M3 SAIL MSA

MiniMax M3 / M3.1-Flash selects SAIL MSA sparse attention (`msa_for_sail`) by
default on PPU (`VLLM_SAIL_MINIMAX_M3_MSA=1`) when the wheel, architecture, and
model-shape gates pass (`block_size=128`, `head_dim=128`,
`sparse_index_dim=128`, `sparse_topk_blocks=16`, `sparse_score_type="max"`,
matching KV/index head counts, and context within the SAIL tile limit). On
Zhenwu M890 with `--kv-cache-dtype fp8`, `auto` indexer KV dtype defaults to
FP8 with BF16 top-k logits; on Zhenwu 810E or with a BF16 KV cache, SAIL MSA
uses BF16 index/attend with FP32 logits. Selecting SAIL MSA downgrades full
CUDA graphs to `PIECEWISE`. Use `VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON=1` or
`VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON=1` to bisect either half against
Triton; see
[MiniMax M3 SAIL MSA variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#minimax-m3-sail-msa).

Use MSA-for-sail
[`0.1.1+v0.1.2`](https://github.com/t-head/MSA-for-sail/blob/371e7032f375fb0baa068d4d8a1307c83a287510/CHANGELOG.md#L3-L10)
or later for CSR prefill to read vLLM's interleaved paged K/V cache directly.
With older versions, set
`VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON=1` to use Triton for sparse attention.

If a batch exceeds the device's per-block shared memory limit for CSR,
vLLM SAIL uses the legacy MSA planner for that step. Shared prefix pages
count once per request toward this limit.

### Step-5 DSA

By default on PPU, Step-5 DSA runs upstream's Triton SM90 indexer scorer
(native E4M3 on Zhenwu M890, software E4M3 on Zhenwu 810E) and FlashInfer
prefill attention, with SAIL DeepSelect used for `auto` / `deep_select` region
selection on Zhenwu M890 when `VLLM_SAIL_USE_DEEPSELECT=1`. Opt-in switches
cover the resident-block Triton scorer (`VLLM_SAIL_STEP5_DSA_SCORES`, prefill
modes `v0`..`v3` bounded by `VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES`, and the
independent decode modes `VLLM_SAIL_STEP5_DSA_SCORE_DECODE`), the tuned
joint-prepare launch (`VLLM_SAIL_STEP5_JOINT_PREPARE`), native
HGGC radix selector (`VLLM_SAIL_STEP5_DSA_SELECTOR_PPU`), native HGGC BF16
paged prefill/decode (`VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND=native`,
`VLLM_SAIL_STEP5_DSA_PREFILL_PPU`,
`VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION`), and FP16 indexer storage
(`VLLM_STEP5_INDEXER_FP8_AS_FP16`, set before startup). See
[Step-5 DSA variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#step-5-dsa).

## Compatibility controls

For FP8/BF16 conversion and recipe selection, see [Online quantization](online_quantization.md).
`VLLM_SAIL_FP8_LOAD_POLICY=native|bf16|int8` applies only when no explicit
quantization argument was supplied. Leaving it unset preserves native behavior;
the guide describes legacy opt-in variable precedence and source-format limits.
Legacy MoE and GDN switches (`VLLM_SAIL_DISABLE_MOE_WNA16_CUDA`,
`VLLM_SAIL_FORCE_MOE_WNA16_CUDA`, `VLLM_SAIL_ENABLE_MOE_MARLIN`,
`VLLM_SAIL_FUSED_GDN_DECODE`) are listed in
[Online quantization and compatibility variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#online-quantization-and-compatibility).

## Profiling

Enable opt-in NVTX instrumentation with `VLLM_SAIL_NVTX_PROFILE=1` (also
accepts `VLLM_PPU_NVTX_PROFILE` and `SAIL_NVTX_PROFILE`), along with optional
label detail flags (`VLLM_SAIL_NVTX_DUMP_DICT`, `VLLM_SAIL_NVTX_DUMP_TOPK`,
`VLLM_SAIL_NVTX_VFA_DUMP_SEQLEN`); see
[Profiling variables](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables#profiling).
The profiling integration requires the optional `nvtx` package; install it with
`python -m pip install --no-build-isolation -e '.[profiling]'` from the repository
root. The SAIL SDK's optional `model_prof` package adds iteration hooks, and
`python -m vllm_sail.benchmarks.serve` provides a profiling-aware serving
benchmark wrapper (`--skip-first-concurrency`).

Separately, `--enable-layerwise-nvtx-tracing` is extended on PPU for the V2
runner's target and draft/MTP models with shared-module deduplication. It does not
require `VLLM_SAIL_NVTX_PROFILE` or the optional `nvtx` package; use
`--enforce-eager` to observe per-layer markers without compilation or CUDA
graph replay bypassing module hooks.

| Variable | Default | Behavior |
| --- | --- | --- |
| `VLLM_SAIL_NVTX_PROFILE` | `0` | Enable optional NVTX instrumentation |
| `VLLM_SAIL_NVTX_DUMP_TOPK` | `0` | Include top-k details in NVTX labels |
| `VLLM_SAIL_NVTX_DUMP_TOPK_DIR` | Empty string | Save complete input CPU snapshots as `.pt` and record their filenames in TopK/Attention NVTX; empty means print only |
| `VLLM_SAIL_NVTX_VFA_DUMP_SEQLEN` | `0` | Include sequence lengths in FlashAttention NVTX labels |

`SAIL_NVTX_PROFILE` is also accepted, after `VLLM_PPU_NVTX_PROFILE` in precedence.
The profiling integration requires the optional `nvtx` package; install it with
`python -m pip install --no-build-isolation -e '.[profiling]'` from the repository
root. The SAIL SDK's optional `model_prof` package adds iteration hooks.


The same opt-in switch adds versioned `[FW_SPARSE] op:score|topk|attention`
ranges in the plugin's common dispatch and actual launch wrappers. Existing
whole-forward labels remain available. No new runtime switch is required.
An `op` range includes the operator's device preparation; a nested `kernel`
range identifies an observed launch. `backend:dispatch` is not execution
proof: use the actual leaf backend, not `requested_backend:auto/native`.
Tensor fields contain shape, dtype, stride and storage offset only; optional
inputs are `None`. With tensor dumping disabled, no tensor values or pointers
are read. `capture:1` records host graph capture, not the number of subsequent
graph replays.

### Selector and Attention input dump

```bash
export VLLM_SAIL_NVTX_PROFILE=1
export VLLM_SAIL_NVTX_DUMP_TOPK=1
export VLLM_SAIL_NVTX_DUMP_TOPK_DIR=/path/to/topk-dumps # Optional; unset means print only
```

Tensor preview and saving require both switches above and a successful import of
`prof_is_in_profiling` from `model_prof`. Its live state is queried before each
dump: only `prof_is_in_profiling()` returning true permits reading input values.
If the import fails, `DUMP_TENSOR` is false. An inactive profiler or a failed
state query skips copying, previews and saving, including print-only mode.
Ordinary NVTX ranges remain enabled with `topk_tensor:` empty; `model_prof` is
not required for these metadata-only ranges.

This switch covers instrumented Step5 selectors (`per_row`, `selector_v2`,
`select_all`) and SAIL's public DeepSelect entry point. `[SAIL_TOPK_DUMP]` logs
include implementation, backend, phase, original shape/dtype/stride/offset,
scalar parameters and the first 32 flattened input values (`truncated` marks
longer tensors). Only inputs are copied, before the selector runs. Outputs and
workspace carry metadata only; their contents are never read or saved. Nested
operator and raw kernel records have different `impl`/`scope` contracts;
`backend:dispatch` is not proof of the actual backend.

The same switches also cover instrumented DSA Attention prefill/decode entries,
including native op/kernel submissions, upstream decode split/combine, paged
prefill and FlashInfer `run`. `[SAIL_ATTENTION_DUMP]` uses the same input preview
format. Attention's final `indices` is an input and is saved, unlike selector
output indices. Decode split's `partial`/`lse` are output buffers (metadata only);
combine reads them as initialized inputs and saves their values. Prepared plan
page indices/indptr and ragged `prefill_chunks` are captured at execution, not
while allocating uninitialized buffers. Structured chunks live in `parameters`,
with independent CPU tensors and their original metadata. Full KV-cache inputs
can be large; budget host memory and disk space accordingly.

With a directory set, each input record is saved to a unique `topk-*.pt` or
`attention-*.pt` before NVTX range push. Both labels reuse `topk_tensor:<filename>`
only after a successful save. Dump disabled, print-only, capture or save failure leaves
`topk_tensor:` empty. The file contains `schema`, `op`, `id`, `impl`, `backend`, `scope`,
`pd_type`, `metadata`, `scalars` and `inputs`; there is no `outputs` field. Tensor
names are normalized like the NVTX metadata (`logits` becomes `scores`, `end`
becomes `topk_lengths`). DeepSelect's optional `indices_dtype` is recorded as
`output_index_dtype`, without reading an output buffer. Full logical values are
independent CPU snapshots;
original device layout lives in `metadata`, not necessarily the CPU strides.
Read only trusted files with `torch.load(path, map_location="cpu", weights_only=True)`.
The directory also accepts `VLLM_PPU_NVTX_DUMP_TOPK_DIR`, with SAIL taking
precedence even for an explicitly empty value.

CUDA graph capture or an unavailable capture-state query skips copying/saving;
graph replay does not execute Python dump again. Selector exceptions propagate
unchanged and may leave their already-saved input record for diagnosis. Dump/save
failures only warn. Dump synchronizes devices and adds host memory and I/O, so it
must be disabled for performance validation. Files/logs may contain sensitive
model data: restrict directory access and turn dumping off after diagnosis.

Export one complete label per TXT line (an arbitrary text prefix is accepted):

```text
[FW_SPARSE] op:topk,v:1,fw:vllm,model:step5,pd_type:decode,scope:op,impl:select_regions,backend:dispatch,capture:0,topk_tensor:,scores:(2, 64),scores_dtype:torch.float32,scores_stride:(64, 1),scores_offset:0,current:(2,),current_dtype:torch.int64,current_stride:(1,),current_offset:0,topk:4,sort:1
```

The standalone UT does not start a model/server and is not part of the default
`tests/ut` performance gate. Extraction and dry-run require only the standard
library; malformed candidate labels report the source file and line. Sources,
SHA256, line numbers and observation counts survive deduplication. Old forward
labels cannot reconstruct these operator contracts.

For replayable TopK and Attention entries, a nonempty `topk_tensor` automatically loads the recorded input rather
than generating scores or applying synthetic workload overrides. Both entry
points accept `--topk-tensor-dir /path/to/topk-dumps`; without it, the file must
exist beside the source TXT. Copy the `.pt` files together with the trace when
moving between hosts. A missing file emits a warning and continues with synthetic
input, using the configured workload or geometry-derived capacity-causal defaults.
This applies to both dry-run and execution, including files removed before loading.
Reports mark this fallback as `synthetic:true` and record `topk_tensor_fallback`
with the original filename and reason; the original case ID is unchanged.
Ambiguous, corrupt or mismatched files still fail explicitly. Empty or absent
`topk_tensor` keeps the previous synthetic behavior. Different dump filenames remain distinct
cases. Reports mark recorded input as `synthetic:false` and include the dump path
and SHA256 in the normalized workload. Dry-run checks filenames and metadata
without importing torch; content validation happens before device execution.
Replay restores input values into recorded device strides/offsets, including
lengths and paged-prefill metadata. Replay a dump at its recorded scope; raw
`selector_v2` requires `--scope kernel --backends selector_v2`, while a direct
DeepSelect dump requires the `deep_select` backend. Unsupported contracts fail
admission without substituting a different backend.

Attention replay restores standard fixed-selection inputs (query, KV cache,
indices, block table, positions, owners/active, gate and quantization scales).
Native prefill also restores recorded tiles, `max_seq_len` and `query_tile`.
Raw split/combine and FlashInfer prepared key/value/page boundaries are saved but
are not supported by this standalone fixed-selection replay. Structured ragged
`prefill_chunks` likewise remain diagnostic snapshots, not replayable plans;
these contracts report unsupported rather than substituting synthetic inputs or
another backend. A missing file alone still uses the warning/synthetic fallback.

```bash
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py extract \
  --nvtx trace-a.txt trace-b.txt --output cases.json
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py compare \
  --nvtx trace-a.txt --op topk --workload-config workload.json \
  --dry-run --output-dir sparse-dry-run
VLLM_SAIL_NVTX_PROFILE=0 VLLM_PPU_NVTX_PROFILE=0 SAIL_NVTX_PROFILE=0 \
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py compare \
  --nvtx trace-a.txt --op topk --backends per_row deep_select selector_v2 \
  --workload-config workload.json --scope prepared-op \
  --timer graph-events --output-dir sparse-comparison
```

For per-case GPU UTs, copy `tests/nvtx_based_ut/step5/` to an environment with
matching vLLM 0.35.x and vLLM SAIL, preserving the relative path used below,
then run its self-contained entry point:

```bash
python tests/nvtx_based_ut/step5/run_step5_dsa_nvtx_ut.py \
  --nvtx trace-a.txt trace-b.txt --op topk --backends deep_select
```

This entry point requires `--op` and `--backends`, discovers installed native
extensions automatically, and checks vLLM's 0.35 series. `--output` defaults to
`./output`; an existing root is preserved and each run uses one start-time
subdirectory with flat per-case files. Only GPU ops are executed and timed;
CPU references only validate correctness outside timing. `--dry-only` performs
metadata preflight. See [Verification](verification_guide.md#step5-sparse-operator-replay)
for portability requirements.

The lower-level `compare` output directory must be new or empty unless a unique
`--output-prefix` is provided. Choose case IDs with repeatable `--case-id`;
choose operators separately or with `--op all`. A minimal explicit choice of
synthetic strategy is:

```json
{"default": {"policy": "capacity-causal", "scale": 0.1}, "cases": {}}
```

Shape does not encode content. `capacity-causal` explicitly chooses capacity-
bounded lengths, page mappings, positions, active rows and fixed selected
regions; these values are saved as synthetic workload data. For `policy:explicit`,
provide the content-dependent fields reported by dry-run in each case mapping:
`current` for topk; `seq_lens`, `slots`, `block_table` for direct score;
`lengths`, `block_table` for packed score; `lengths`, `owners`, `spans` for grouped
score; `seq_lens`, `positions`, `active`, `block_table`, `indices` and prefill
`owners` for attention. Quantized KV also needs explicit positive `k_scale` and
`v_scale`. Packed score uses explicit `summary_scale` (default synthetic 1.0).
For empty `topk_tensor` and other operators, tensor contents are not recovered
from trace metadata. Named comparison arms
and their actual leaf backend are recorded separately: the original paged
baseline on PPU may execute the existing `software_paged` compatibility kernel.
This is reported explicitly, not presented as an upstream CUDA kernel launch.
Unsafe/unsupported layouts are rejected instead of silently made contiguous. Some raw kernel labels
lack the complete public contract and are therefore not replayable on their own.

Defaults are seed 0, 5 warmups, 12 alternating-order samples, 20 graph iterations
and a conservative 2048 MiB budget. CUDA defaults to FlashInfer CUPTI with graph
and cold L2; unavailable timing fails. PPU uses graph replay/device events with
**warm cache**, not CUPTI/cold-cache acceptance. Disable NVTX and other profiling
in a fresh timing process. Host planning, compilation, allocation, oracle, capture
and H2D are outside timing; necessary device staging remains in `prepared-op`.
`--scope kernel` rejects arms without identical raw input/output boundaries.
Score's independent FP32 tolerance is fixed at `atol=rtol=1e-4`; attention uses
`0.025` on the same fixed selections. Topk checks exact complete stable semantics
or the explicitly reported raw cutoff-tie contract. Eager and graph correctness
are checked before timing, with another check afterward. Numerical failures still
report device timing but retain `correctness_failed` and a failed exit code;
`timing.valid_for_comparison` is false and no throughput or speedup is reported.
Execution/timer failures do not fabricate timing. Failed/unsupported arms never
substitute another backend.
Raw JSON samples and CSV are retained; range/median above 5% is unstable and does
not yield a stable speedup. Comparisons describe existing configurations, not
tuned backend optima, online workload frequency or end-to-end serving latency.

## Version metadata

`vllm_sail.compat.check_vllm_compatibility()` checks the installed vLLM build
against the `upstream_ref` recorded in the packaged kernel manifest
(`csrc/upstream/manifest.toml`). By default, a mismatch logs a warning and
continues so developers can validate neighboring upstream commits via API and
functional tests. Set `VLLM_SAIL_STRICT_COMPAT=1` to reject a mismatch with a
`RuntimeError`. CI passes `strict=True`.

Commit-pinned installations match the full 40-character source SHA reported by
the installed vLLM package. Release-tag manifests match the major and minor
version. For those manifests, `VLLM_VERSION` can state the actual release version
when a source build reports an ambiguous SCM prefix.

## Inspect the active environment

```bash
python -c "from vllm_sail import collect_env; collect_env()"
```

The report includes versions, device information, SDK package availability and
the PPU environment-variable snapshot. Package presence is a discovery check;
successful loading and execution require the
[verification steps](verification_guide.md).

`PPU_SDK` is also read at runtime and defaults to `/usr/local/PPU_SDK`.

Build-time settings such as `PPU_SDK`, `HGCC`, `CMAKE_HGCC_DIR` and
`PYTORCH_SAIL_ARCH` are documented in [HGGC kernels](../developer_guide/kernels.md#build-settings).

## Step5 optimization switches

| Variable | Default | Effect |
| --- | --- | --- |
| `VLLM_SAIL_STEP5_FUSED_ROUTER` | `1` | Fuse split-K router reduction and TopK on supported M890 MegaMoE inputs; Zhenwu 810E enables only standalone small-M sigmoid Top8, not MegaMoE/GEMM fusion. |
| `VLLM_SAIL_STEP5_FUSED_SWA_DECODE` | `1` | Run the upstream Triton gated SWA decode kernel on M890 instead of FlashAttention plus a separate gate. Prefill and non-uniform batches still fall back per batch; the fallback gate writes in place so no extra output copy is paid. |
| `VLLM_SAIL_STEP5_INDEXER_PER_TOKEN` | `1` | Use per-token norm/RoPE for supported large-batch indexers. M890 retains its original path. Zhenwu 810E's standalone BF16 indexer uses the SM80 static-fragment path for 1024–11264 tokens, 4/8 heads, rotary dimension 32/64, zero-centered weight offset 1 and no CSA update, supporting E4M3 bytes or E4M3-quantized FP16 storage. The 8-head byte path retains the baseline below 2048 tokens to avoid measured small-batch regressions. Other contracts fall back. |
| `VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP` | `1` | Overlap shared and routed experts for eligible sequence-parallel batches. |
| `VLLM_SAIL_STEP5_DSA_SELECTOR_PPU` | `0` | Opt in to the native PPU DSA region selector. |
| `VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT` | `1` | With the native DSA selector, emit the stable ascending region selection from the fused epilogue instead of a separate Triton stabilization launch on decode-shaped rows; prefill keeps the Triton specialization. |
| `VLLM_SAIL_STEP5_DSA_PREFILL_FP8` | `0` | Opt in to FP8 sparse attention and its KV preparation on supported native prefill inputs. |
| `VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE` | `0` | Use automatic query tiling for native BF16 prefill. Set `1`, `2`, `4`, or `8` to override it. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP` | `0` | Enable optional expert replicas for eligible MXFP4 prefill. Missing UltraEP or incompatible graph settings leave regular MegaMoE active. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS` | `256` | Minimum local tokens for UltraEP. It must exceed the largest local captured CUDA graph size when CUDA graphs are enabled. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS` | `2` | Number of replica experts per EP rank. |

Zhenwu 810E's standalone Top8 is restricted to 1–512 tokens, 352 experts and
contiguous FP32 logits/bias. Outputs are FP32 weights, INT32/INT64 expert IDs and
INT32 source rows; contiguous views with storage offsets are supported.
Switch value `0`, batch-invariant mode and unsupported contracts select the
original native implementation. Padding rows match the native 352-expert path:
expert IDs are `-1`, weights are preserved and source rows remain unchanged.
M890 standalone Top8 installation and tuning remain unchanged, including the
existing behavior of installing it even when the switch is `0`.

For disaggregated Step5 DSA, use a supported connector such as
`MooncakeStoreConnector` or `NixlConnector` with CUDA buffers.
On PPU, `MooncakeConnector` is also admitted, directly or as a direct child
of `MultiConnector`; any other connector is still rejected by Step5's cache
compatibility check.
Use the same indexer summary storage dtype on the prefill and decode workers.
