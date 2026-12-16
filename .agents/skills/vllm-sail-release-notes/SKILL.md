---
name: vllm-sail-release-notes
description: Draft, verify, and finalize official vLLM SAIL GitHub Release Notes from release-manifest.json, git diffs, GitHub generate-notes, PR records, and manual internal verification inputs, with a DingTalk-ready sign-off checklist and pre-publication checks.
---

# Draft and Finalize vLLM SAIL Release Notes

Use this skill whenever preparing official GitHub Release Notes for a `vllm-sail` release tag (for example `v0.33.0` or `v0.34.0`) after the `Release wheels` workflow has published a GitHub Pre-release.

Keep all generated drafts, evidence bundles, and sign-off records **outside** the repository (for example in a scratch or `/tmp/sail-release-<tag>/` directory). Do not commit temporary release working files to git.

## Trust Tiers and Red Lines

Every statement in the release notes belongs to one of three tiers:

| Tier | Scope | Authoring rule |
| :--- | :--- | :--- |
| **L0 — Machine Facts** | Release tag, plugin & upstream vLLM commit SHAs, OS/Python/Torch/SDK build matrix (`release-manifest.json`), wheel filenames & SHA256s, `vllm_sail/envs.py` env-var diffs, `requirements/ppu.txt` diffs, and GitHub `generate-notes` PR/contributor index | Extract deterministically via `scripts/collect_release_context.py`. Never hand-copy hashes, wheel filenames, or commit SHAs. |
| **L1 — Synthesized Narrative** | Highlights, multi-PR feature grouping, bug-fix summaries, upstream vLLM range summary, known issues | Synthesize strictly from the collected evidence bundle; cite PR numbers (`#NNN`) for every technical claim. Reviewed by the Release Manager. |
| **L2 — Owner-Gated Claims** | Zhenwu M890 vs. Zhenwu 810E model verification status, performance numbers and their test conditions, breaking/default upgrade actions, install commands & runtime dependency stack, and external sanitization | Never infer or extrapolate. Missing evidence or conflicts **must** be marked with `[NEED SIGN-OFF: @owner - concrete question]`. Unconfirmed items are downgraded or removed before publication. |

### Non-negotiable rules

1. **Follow [Verification Guide](../../../docs/user_guide/verification_guide.md):** Code integration, unit tests, static recipe catalog entries, and dummy-weight `fast_sanity` runs are **not** full-model qualification. Keep **Verified** and **Experimental / Code Integrated** strictly separated.
2. **Separate Zhenwu M890 and Zhenwu 810E:** Zhenwu 810E has no automated GitHub CI runner. Never promote an 810E model row to **Verified** without explicit internal verification results signed off by the 810E owner.
3. **Performance claims require complete test conditions:** Every quantitative benchmark must include hardware + card count, software stack parity (SDK / SAIL PyTorch / library versions vs. baseline), precision/parallelism, key non-default flags (speculative decoding, MegaMoE, prefix caching), and workload/concurrency. If any required condition is missing or unconfirmed, remove the numbers and keep at most a qualitative note.
4. **Terminology:** Use **vLLM SAIL**, **SAIL SDK**, **Zhenwu 810E**, and **Zhenwu M890**.
5. **Sanitization:** Never include private filesystem paths, internal hostnames, internal IP addresses, credentials, or unreleased private model identifiers.

## Workflow

### Stage 1: Confirm Pre-release artifacts

Verify that `.github/workflows/release.yaml` has completed for `<to_tag>` and published a GitHub Pre-release containing:
- `release-manifest.json`
- Both paired wheels (`vllm-*.whl` and `vllm_sail-*.whl`)
- The auto-generated PR index (from `--generate-notes` using `.github/release.yml`)

Do **not** uncheck Pre-release or mark Latest until Stage 4 passes.

### Stage 2: Collect deterministic evidence bundle

Run the collector script from the repository root, writing output outside the repo:

```bash
python3 .agents/skills/vllm-sail-release-notes/scripts/collect_release_context.py \
  --from-tag v0.31.0 \
  --to-tag v0.33.0 \
  --output-dir /tmp/sail-release-v0.33.0 \
  --manual-inputs /path/to/internal-810e-and-perf-notes.md
```

Key behaviors of `collect_release_context.py`:
- Downloads `release-manifest.json` from the GitHub Release (or reads `--manifest <file>`).
- Calls GitHub `releases/generate-notes` for `--from-tag` → `--to-tag`.
- Fetches full PR metadata and bodies via GraphQL, parses `Does this PR introduce any user-facing change?` and `How was this patch tested?`, and classifies PRs by both GitHub labels and title prefixes (`[Feature]`, `[Bugfix]`, `[CI]`, `[Build]`, `[Doc]`, etc.).
- Automatically follows 1-hop references in backport/sync PRs (`#NNN` / `PR#NNN`) to retrieve original main-branch PR context and authors.
- Extracts deterministic git diffs for:
  - `.github/vllm-main-verified.commit` and `.github/vllm-release-tag.commit`
  - `vllm_sail/envs.py` (added, removed, and default-changed runtime variables)
  - `requirements/ppu.txt`
  - `recipes/models/`, `tests/ppu/policy/`, `tests/e2e/models/_golden/`, and legacy sanity/Nightly JSON inputs
  - `docs/user_guide/supported_features.md` and `docs/user_guide/configuration.md`
- Accepts `--offline` to run git-only extraction without GitHub API access.

Read `/tmp/sail-release-<tag>/summary.md` and `/tmp/sail-release-<tag>/context.json` before drafting.

### Stage 3: Draft Release Notes + DingTalk Sign-off Checklist

Using the evidence bundle and any manual internal test inputs, produce two files in `/tmp/sail-release-<tag>/`:

1. **`release-notes-draft.md`** following [references/release-notes-template.md](references/release-notes-template.md):
   - Populate every L0 table and wheel command directly from `release-manifest.json` and `summary.md`.
   - Convert every default change, new default-ON switch, and dependency/build requirement change in `vllm_sail/envs.py` / `requirements/ppu.txt` into an actionable **old → new + action/rollback** row in *Breaking Changes & Upgrade Actions*.
   - Cross-check late backports against earlier PRs and repo docs (for example, if a later PR flips a default or lifts a limitation stated in an earlier PR or doc, follow the final tag code and flag any doc/release conflict in the checklist).
   - Group multi-PR themes into coherent highlights instead of repeating raw PR lists.
   - Insert explicit `[NEED SIGN-OFF: @owner - ...]` markers for every unverified L2 item or detected discrepancy.
   - Include the exact `generate_notes.md` output inside the collapsible `<details>` block under *Full Changelog & Contributors*.

2. **`dingtalk-signoff-checklist.md`** following [references/dingtalk-signoff-template.md](references/dingtalk-signoff-template.md):
   - Group sign-off items by owner role (`@Release/Infra Owner`, `@M890 CI / Model Owner`, `@810E Verification Owner`, `@Perf Owner`, `@Feature Owner`).
   - Surface all automatically detected conflicts upfront (for example, SDK version mismatches between `release-manifest.json` and runtime notes, or limitations superseded by later backports).
   - State the 24-hour cut-off policy: unconfirmed Verified model rows downgrade to `Experimental / Code Integrated`; performance numbers missing conditions are removed.

Run the checker in draft mode to verify L0 consistency and list all open sign-off markers:

```bash
python3 .agents/skills/vllm-sail-release-notes/scripts/check_release_notes.py \
  /tmp/sail-release-v0.33.0/release-notes-draft.md \
  --manifest /tmp/sail-release-v0.33.0/release-manifest.json \
  --mode draft
```

Share `dingtalk-signoff-checklist.md` and the draft link in the DingTalk doc / internal release group.

### Stage 4: Incorporate Sign-offs, Run Final Gate, and Promote

After owners complete sign-off in DingTalk (or the cut-off expires):

1. Fold confirmed 810E/M890 model results, confirmed performance test conditions, dependency versions, and conflict resolutions into `release-notes-final.md`.
2. Downgrade or remove any L2 item that was not signed off.
3. Run the strict final preflight gate:

```bash
python3 .agents/skills/vllm-sail-release-notes/scripts/check_release_notes.py \
  /tmp/sail-release-v0.33.0/release-notes-final.md \
  --manifest /tmp/sail-release-v0.33.0/release-manifest.json \
  --mode final
```

The final check must exit `0` (zero `[NEED SIGN-OFF]` / `[TBD]` markers, zero forbidden terminology, zero sanitization hits, and exact L0 manifest consistency).

4. Update the GitHub Release body and promote out of Pre-release (only after explicit maintainer confirmation):

```bash
gh release edit <to_tag> \
  --repo vllm-project/vllm-sail \
  --notes-file /tmp/sail-release-<tag>/release-notes-final.md \
  --prerelease=false
```

Pass `--latest` only when promoting the active stable release line.
