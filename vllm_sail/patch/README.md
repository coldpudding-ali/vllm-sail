# Runtime patches

A patch replaces a piece of upstream vLLM at runtime. Each patch adds an upstream
implementation dependency that must be reviewed on upgrades. Treat adding one
as a last resort.

## Escalation order — try these first, in order

1. **A registry / registration API.** vLLM already exposes real extension points.
   Prefer them to reduce dependence on upstream implementation details.
   - Dense GEMM kernels → `vllm.model_executor.kernels.linear.register_linear_kernel`
   - Custom ops → `vllm.utils.torch_utils.direct_register_custom_op`
   - Models → `vllm.ModelRegistry.register_model`
2. **A platform hook.** `PPUPlatform.apply_config_platform_defaults`,
   `get_valid_backends`, `use_custom_allreduce`, … are virtual by design. Most
   config-level differences belong here.
3. **An attention backend.** Register a backend class rather than patching the
   selection logic.
4. **Only then, a patch.**

## Writing a patch

Copy a template from `template/`, put it in the right category, add it to that
category's `__init__.py`, and fill in every field.

Patches are applied by `vllm_sail.patch.install()`, called once from
`vllm_sail.register_out_of_tree()`. Importing `vllm_sail.patch` itself does
**nothing** — that keeps `vllm_sail.patch.utils` importable without vLLM (so the
framework is unit-testable on a bare CPU runner) and avoids the circular import
that an install-on-import package would create, since every patch module does
`from vllm_sail.patch.utils import patch`.

```python
from vllm_sail.patch.utils import patch


@patch(
    "vllm.some_module",
    "target_function",
    reason="PPU's foo kernel needs bar; upstream hardcodes baz.",
    remove_when="upstream PR #12345 lands, which makes baz configurable.",
)
def target_function(arg: int) -> int:
    ...
```

`reason` and `remove_when` are **mandatory** and validated at
import. Generate an on-demand report from actual installation results with
`python tools/patch_manifest.py`, or save it using `--output /tmp/patch-report.md`.
Reports are not committed or used as test input. Each report covers only the
current process and environment, including the conditional patches installed
there; it is not an inventory of every possible platform path.
`remove_when` must be a *verifiable condition* — "when upstream fixes it" is not
acceptable; name the PR, the API, or the capability.

### Prefer delegation over copying a body

If you can express the change as "call upstream, then adjust", do that instead of
copying the upstream body:

```python
_upstream = module.target          # captured before patching

@patch("vllm.some_module", "target", reason=..., remove_when=...)
def target(*args, **kwargs):
    result = _upstream(*args, **kwargs)
    return adjust(result) if current_platform.is_ppu() else result
```

A delegating patch survives upstream refactors of the parts it does not care
about. `patch/enhancement/custom_op_dispatch.py` is the worked example: upstream's
`dispatch_forward` is ~35 lines of enable bookkeeping plus a platform ladder, and
we only need one branch of the ladder.

Wrapping an existing patch requires `allow_wrapping=True` and
`@functools.wraps(current_target)` immediately below `@patch`. This is used by
opt-in NVTX instrumentation to delegate through the DP dummy-batch scope wrapper.
The wrapper must name the current implementation in `__wrapped__`; unrelated
replacements and repeated installation still fail. `original_of` records the
immediate inner implementation for each layer.

When you *must* copy a body (Triton kernels, tightly interleaved logic), copy it
**verbatim** — same name, signature, decorators, comments and unchanged lines —
and mark only the changed lines:

```python
    # PPU MODIFICATION: begin
    ...
    # PPU MODIFICATION: end
```

That is what makes the next upstream bump a diff rather than an investigation.

### Borrowed bodies and direct source contracts

Borrowed bodies are not deterministically generated. Their source revision
records reviewed provenance and does not select a runtime version. Bind each
body to its own provider with `bind_body` so globals remain live; keep distinct
upstream namespaces in separate providers.

CPU tests verify framework and feature behavior without importing the complete
patch set. With `VLLM_SOURCE_ROOT` set to the pinned checkout, source tests check
required targets, representative calls, registration APIs and consumer imports
directly. Static discovery handles named constants, module aliases and finite
literal loops; opaque installers require feature-specific source and behavior
checks. Unknown forms fail with their location. An additive target is declared
explicitly with `allow_missing=True`, never inferred from unavailable source.

Binding compatibility and source drift are separate upgrade review signals.
Run the revision comparison below when updating the upstream pin.

### Target forms

| Form | Path | Notes |
|---|---|---|
| Module function / class / Triton kernel | `@patch("vllm.mod")` or `@patch("vllm.mod", "name")` | Installs the object **unchanged**. |
| Class method / property | `@patch("vllm.mod", "Cls.method")` | Resolves `Cls` internally; preserves `staticmethod` / `classmethod` / `property`. |
| Data constant / lookup table | `patch_value("vllm.mod", "NAME", value, ...)` | Imperative, not a decorator. |

**Triton kernels: `@patch` must be the outermost decorator**, so that the fully
decorated Triton object is what gets installed:

```python
@patch("vllm.some_module", "target_kernel", reason=..., remove_when=...)
@triton.heuristics({...})
@triton.autotune(configs=[...], key=[...])
@triton.jit
def target_kernel(...):
    ...
```

Keep `@patch` outside method descriptors too:

```python
@patch("vllm.some_module", "TargetClass.from_config", reason=..., ...)
@classmethod
def from_config(cls, config): ...
```

### `allow_missing`

Use `allow_missing=True` **only** when deliberately adding a new attribute
(`Platform.is_ppu`, `CustomOp.forward_ppu`, the int8 quant constants). Normal
patches require the target to exist, so a renamed upstream symbol fails loudly at
startup instead of silently doing nothing.

## Categories

| Directory | Contents |
| --- | --- |
| `bugfix/` | Upstream defects that affect PPU; remove as the corresponding fixes land. |
| `enhancement/` | PPU integration that requires adapting upstream behavior. |
| `performance/` | Functionally equivalent optimizations for PPU. |

## Rules

- Lazy platform access. A patch module must not call `current_platform` at import
  time; patches are installed before the platform is necessarily resolved. Do it
  inside the function body.
- Use package-qualified or explicit relative imports. Test that patches actually
  replace their targets in the installed plugin environment.
- Every patch needs a test asserting the target was replaced, the marker records
  the original, and re-application raises.
- Never assume idempotency. `vllm.general_plugins` is loaded in every process;
  the guards in `vllm_sail/__init__.py` are what make that safe.

## Maintenance

Install the exact candidate vLLM build and fetch the current SAIL main branch.
From the SAIL checkout, run:

```bash
git fetch origin main
python tools/check_patch_drift.py --vllm-src /path/to/vllm \
  --candidate-commit <full-vllm-sha> --fetch-missing
```

The checker verifies the installed candidate SHA and reads immutable Git
sources for both revisions. It takes the reference pin from SAIL
`refs/remotes/origin/main` by default, including on a branch proposing a pin
bump. Use `--reference-sail-ref` to name a verified SAIL ref in another local
remote, or pass `--verified-commit` from a trusted pin. With `--fetch-missing`,
the checker fetches missing exact commits from the vLLM repository's origin.

The live registry supplies one target set for both revisions, so a new SAIL
registration over unchanged upstream code passes. The comparison includes
the upstream provider and source, and tracks the canonical providers for the
import-order-dependent optional-kernel rebinds. An explicit additive patch
passes when its owner exists and the attribute is absent in both revisions.
Changed source, new upstream definitions and removed definitions require review
with the patch's `reason` and `remove_when`. Missing revisions or unresolved
source fail the check with an infrastructure diagnostic. The coverage is the
registry installed in the current environment and its resolved Python source.

Canary and CPU bisect use the same verified pin and keep opaque source
fingerprints in the routing cursor. A previously observed body change can
remain soft drift when the candidate fingerprint matches an accepted value.
Pass the entire routing cursor to `--previous-baseline` to migrate legacy
hashes. For a direct, unambiguous Python definition, the stored legacy hash
must match the source at a recorded successful CPU revision, and that
revision's Git-source fingerprint must match the candidate. A retained hash
is checked per target against the accepted revision. Reexports, conditional
definitions, and entries with unavailable evidence require normal drift
review. A failed probe preserves the accepted fingerprints. Successful probes
store the new fingerprints, while entries absent from the probe retain their
previous values.

### Accept a reviewed source change

Run the maintenance command above with `--json-output /tmp/drift.json`.
Inspect the changed upstream body, its callers and the SAIL replacement.
For each compatible change, propose one entry in
[`scripts/ci/patch_drift_acceptance.json`](../../scripts/ci/patch_drift_acceptance.json)
through a PR. Include the upstream comparison and compatibility evidence in
the PR. Use the report's `verified_commit`, exact target name and
`fingerprints[target]`. Explain why the replacement still works in `reason`.

```json
[
  {
    "verified_commit": "<40 lowercase hex characters from the verified pin>",
    "target": "vllm.example.run",
    "fingerprint": "<64 lowercase hex characters from the candidate body>",
    "reason": "Only the fallback logging changed. SAIL replaces the whole function and the call signature is unchanged."
  }
]
```

Preview a proposal locally by adding
`--acceptance-file scripts/ci/patch_drift_acceptance.json` to the command.
Without the flag, local comparison stays strict. The canary and bisect read
the file from the same SAIL main commit as the verified pin. Every entry
applies to one target and one body under that pin. A later upstream commit
can reuse the review only while that body fingerprint stays identical.
Added and removed symbols, unresolved sources and contract failures still
block the probe.

The local report lists matches in `reviewed_drifted`. The Actions summary
reports `checks.reviewed_drift_count` separately from known soft drift.
Reviewed body fingerprints stay out of the cursor. For each commit that
used an exception, the cursor records the verified pin and a SHA-256 digest
of the policy file. To revoke a review, remove its entry by PR. Once it
lands on main, the next canary excludes all passes that relied on the old
file from probe reuse, green fallbacks, bisect controls and daily pin
selection. Even a reason-only edit invalidates those passes. Independent
passes and pre-policy cursors remain usable.

The canary retests a stale tip automatically. To reconsider an older
commit, dispatch a new probe with its full SHA as `upstream_ref` against
the updated main branch. Rerunning an old workflow can reuse its original
policy snapshot. Daily pin PRs reset the file to `[]`. Clear it in manual
pin updates too.
