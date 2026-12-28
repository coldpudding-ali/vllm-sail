# Contributing to vLLM SAIL

Contributions to documentation, tests, PPU kernels and performance are welcome.
Check existing issues and pull requests before starting. Discuss substantial
API, dependency or architecture changes in an issue first.

## Development environment

The CPU test suite runs in CI with Python 3.12 and does not require torch, vLLM,
the SAIL SDK or a device. From a checkout of this repository:

```bash
python3.12 -m venv .venv-test
source .venv-test/bin/activate
python -m pip install -r requirements/dev.txt
python -m pytest tests/ut -q
```

The package is imported directly from the checkout for these tests. The expected
`vllm_sail._version is missing` warning can appear before the package is installed.
Optional integration tests skip when their dependencies are unavailable.

For native compilation or device testing, use the separate
[PPU installation instructions](docs/getting_started/installation.md).

## Coding guidelines

- Keep changes focused and describe the behavior they change.
- Prefer explicit interfaces and shared helpers when they remove real duplication.
- Preserve lazy imports and entry-point idempotency. Core imports and CPU tests
  must remain independent of optional SDK packages.
- Use the existing registration APIs and platform hooks before adding a patch.
  Read the [runtime patch guide](vllm_sail/patch/README.md) for metadata and copied
  source rules.
- Edit plugin-owned HGGC kernels directly in `csrc/plugin/`. For upstream
  kernels, edit generation inputs and regenerate; follow
  [HGGC kernel development](docs/developer_guide/kernels.md).
- Preserve upstream attribution and license headers. New Python files should
  use `# SPDX-License-Identifier: Apache-2.0`.
- Keep user documentation focused on reproducible PPU workflows. Personal
  run logs, implementation phase records and private environment notes belong
  outside the repository.

See [Architecture](docs/developer_guide/architecture.md) for module boundaries.

## Checks before review

Install the pre-commit and commit-msg hooks once with `pre-commit install`.
Every commit requires a `Signed-off-by` trailer; use `git commit -s` to add it
with your configured Git name and email.

Run the CPU tests and formatting checks:

```bash
python -m pytest tests/ut -q
pre-commit run --files path/to/changed_file.py
```

For staged files or a full repository check:

```bash
pre-commit run
pre-commit run --all-files --hook-stage manual
```

Add tests for behavior changes and keep formatting changes focused. For native
or runtime changes, follow [Verification](docs/user_guide/verification_guide.md)
and report any checks that were not run. Verify links and commands in docs.

## Pull request workflow

1. Fork the repository and create a topic branch for the change.
2. Implement the change and update the relevant tests and documentation.
3. Run the applicable checks and inspect the diff.
4. Push the topic branch to your fork and open a pull request.
5. Address review feedback; merge through the platform after review.

Use vLLM-style PR titles: `[Type][Scope] Concise behavior-oriented summary`,
with an optional scope. For example, `[Bugfix][MoE] Honor explicit backend
selection` or `[Doc] Clarify native build prerequisites`.

Complete the [PR template](.github/pull_request_template.md), link related issues
and include test commands and results. Performance changes need baseline and
candidate measurements under the same workload. Avoid force pushes and direct
pushes to shared branches; use follow-up commits for review changes.

## PPU CI commands

On an open PR, repository writers and users in `CI_TRUSTED_USERS` can request
PPU CI. The PR author can also request it once the non-draft PR has `ready` or
`ready-run-all-tests`, or an approved review decision with a trusted approval.
Post one of these exact commands as a new PR comment:

| Command | Behavior |
| --- | --- |
| `/ci run` | Test the current PR head using the CI lanes selected from the PR diff. |
| `/ci run --allow-stale` | Run even when the PR is behind its base branch; no automatic merge is performed. |
| `/ci retry` | Retry failed jobs in the latest run for the current head, falling back to a full rerun if GitHub rejects the partial rerun. |
| `/ci cancel` | Request cancellation of active PPU CI runs for this PR, including older heads. |

Push a new commit and post `/ci run` again to test it, unless a verified
`ci-preview` covers the new head as described below. Once a head has completed
CI, only repository writers can request another full run; others should use
`/ci retry` for failures. Successful builds are reused by partial retries while
their wheel artifacts remain available (14-day retention). If they have expired,
request a new build from a repository writer or push a new commit. Repository
writers may also use GitHub's native Re-run controls. Retry results update the
`PPU CI` status and the bot's original `/ci run` reply, not the `/ci retry`
acknowledgement.

The on-demand workflow is dispatched from the default branch and reports the
`PPU CI` commit status on the tested head, with links and attempt numbers. PR
code runs with read-only permissions, no inherited secrets, disabled cache
access and an explicitly verified checkout SHA. Authorization and reporting use
default-branch code, separate from PR code. The preview reporter resolves the
PR number on `ubuntu-slim` without token permissions. Command handling,
validation and status reporting run in isolated containers on `sail-cluster`.

#### Recheck a PR against one upstream commit

On an open PR targeting the default branch, a repository writer can post
`/ci canary --upstream-sha <40-hex-sha>` with a full lowercase vLLM commit.
Append `--cpu-only` to stop after the wheel build and SDK CPU checks. For
example, start with the first bad commit from bisect, then request a full run
against the original failing candidate. Use a separate comment for each pair.

[PR Canary](.github/workflows/ppu-pr-canary.yaml) checks the exact PR head
against that commit. It compares upstream sources using the default branch's
verified pin and previews the PR's proposed drift acceptance file. Full runs
require a successful single-card Qwen3.8-27B TP1 Fast Sanity after CPU passes.
The result comment records both SHAs and the Contract and Drift outcomes.
If the head changes, post a new request. A green preview leaves formal PPU CI,
Canary history, issue tracking and pin eligibility unchanged. After merging,
run the regular upstream probe on the default branch to establish that evidence.

The [CPU UT workflow](.github/workflows/ut.yaml) runs automatically on PRs
targeting `main` or `master` and pushes to either branch. It also supports
manual dispatch (`workflow_dispatch`). On PRs, it tests the merge ref on
Python 3.12 and gates the PR with a single `CPU UT` check, independently
of `/ci run`.

An authorized [`/ci run`](.github/workflows/ppu-pr-ci.yaml) runs the PPU
hardware lanes and reports `PPU CI`. For PRs targeting `main` or `master`,
`/ci run` skips the duplicate `CPU UT` job; PRs targeting other branches (such as
release branches) still run `CPU UT` inside `/ci run`. `/ci run` skips the PPU
stages when the changes do not affect PPU runtime, builds or recipes. `CPU UT`
selects tests that need no torch, vLLM, upstream checkout or device. `PPU pin UT`
selects the remaining source, runtime and device tests with the exact upstream
checkout prepared. The selections do not overlap and together cover the UT
directory.

[Upstream reuse](tests/upstream_reuse/README.md) runs whole pytest files from the
verified upstream pin. Ordinary PRs run the important modules plus any modules
with changed inventories. A complete default-branch PR diff limited to
`tests/upstream_reuse/modules/*.json` runs only the changed modules and skips
the other PPU lanes. This shortcut requires matching, trusted launchers.
An unverifiable diff, a changed reuse framework, a workflow change or
`ready-run-all-tests` selects every module. The independent `CPU UT` check
remains required. The main Nightly schedule and bot dispatches of `recipe:all`
targeting `main` run every module with wheels from that run. Prebuilt runs
skip reuse.

For PRs targeting the default branch, `/ci run` and `/ci run nightly` use the
workflow's default runtime image unless the PR changes
`scripts/ci/ppu_ci_images.json` or `scripts/ci/ppu_recipe_default_image.lock.json`.
To test a new tag, keep the same image repository and update both files.
Set the lock's `tag`, `reference_sha256` (SHA-256 of the full tagged reference
without a trailing newline) and `digest` (the registry manifest digest).
The trusted workflow checks the tag against the registry manifest and runs
the selected tests by digest. An unreachable registry or mismatched lock
fails validation. To pin a digest directly, change only `runtime_image` to
`<same-repository>@sha256:<64-hex>`. PR CI and Nightly use that digest
without a registry lookup. The existing tag lock can stay unchanged.
Changes to either image file or the PR image selector run all
upstream reuse modules. Other PRs and scheduled Nightly runs keep their
defaults until the change merges.

Dispatch PPU debug (`ppu-debug.yaml`) to rerun pin UT and/or model tests on
existing builds.

The formal command path intentionally loads its executor from the default
branch, so `/ci run` tests PR source but cannot exercise workflow definitions
changed by that PR. For changes under `.github/workflows/**`, `scripts/ci/**`
or `tests/upstream_reuse/modules/*.json`,
a repository maintainer can add the `ci-preview` label to opt the PR into the
`pull_request` route in `ppu-build-and-test.yaml`. This label is separate from
`ready` and `ready-run-all-tests`: those labels only authorize the PR author to
use the trusted default-branch `/ci` executor.

The preview route uses the PR merge commit for workflow definitions and source,
publishes its own wheel artifact, and runs pin UT, Recipe Fast Sanity and upstream reuse.
Formal `/ci run` keeps its full-artifact reuse path when both wheels and the CI
inputs match.

When a PR needs a wheel build, both routes try a matching scheduled
default-branch Nightly artifact first. They can fall back to up to two prior
successful formal builds whose original build ran from a source tree verified
on the default branch and skipped all native donor downloads. Each native
candidate must pass the artifact hashes, upstream vLLM pin, SAIL source commit
and native build fingerprint checks. The build tries the next candidate after
an unavailable or invalid artifact and compiles from source if none pass.
On a match, it reuses the vLLM wheel and SAIL native extensions, then repackages
SAIL from the commit under test.

If the SAIL native inputs changed, a scheduled default-branch Nightly can
still supply the upstream vLLM wheel. The build requires the exact upstream
commit, matching vLLM build fingerprint and a verified wheel containing the
Rust frontend. A match skips the upstream source and Rust build while compiling
the SAIL extensions from the commit under test.
For tag-referenced build images, the build uses the running container's
immutable Docker image ID when available. Otherwise it compiles from source.

The PR Fast Sanity lane runs when `PPU_RECIPE_PUBLIC_ENABLED` is unset or set to
`true`. Setting it to `false` disables the lane. The PPU CI gate still requires
Fast Sanity to pass when selected and the checkout supports Recipe. Pre-Recipe
checkouts use the full-weight model smoke when the model lane is selected.
Manual runs of that smoke are available through `ppu-debug.yaml`.

### When a preview counts toward PPU CI

While `ci-preview` is present, each matching push starts a new preview and
cancels the older preview for the same PR. Removing the label cancels an active
preview. On a non-draft PR targeting `main`, wait for the preview before
requesting another run.

- When the latest preview covers the required tests, a
  [default-branch reporter](.github/workflows/ppu-preview-report.yaml) posts
  `PPU CI` on the tested head with a link to the attempt. A passing status
  needs no `/ci run`. The independent `CPU UT` check still applies.
- If a PR changes a specific lane's workflow or planner, use `/ci run` after
  the preview passes. The executor rechecks coverage, prepares wheels and
  runs the remaining device lanes. For example, a change confined to
  `_ppu-upstream-reuse.yaml` can reuse pin UT and model checks.
- A change to the shared workflow, build or other shared CI controls requires
  the regular `/ci run`. This also applies when the merge source tree differs
  from the head, the base moved during verification, or the reporter cannot
  verify the changed files or gate.
- If you add `ready-run-all-tests` after a narrower preview, post `/ci run`
  to request the full suite. The label alone starts no device jobs. On
  matching PRs the reporter uses the label event's completed workflow run
  to mark narrower preview credit pending. If that event is filtered or
  the PR uses an older workflow, the earlier status can remain green.
  Wait for an all-tests preview or formal CI before merging.

The reporter reads GitHub metadata and verifies the merge parents, source
tree, test selection and gate step. It never executes PR code or downloads
preview artifacts. Status updates from commands, label changes, previews
and formal CI are serialized by PR number, including for forks. Formal CI
takes precedence. A missing fork repository prevents preview reuse.

If a completed preview can no longer be verified, the reporter marks its
own pending status as an error and links the attempt. A newer unverified
completion also revokes an earlier preview success on the same head.
Older events cannot clear a newer attempt or a formal result.

`/ci run` defers to a matching preview as soon as it is requested. A preview
that finishes with `action_required` still allows a formal run. To force
formal CI after a stalled or passing preview, a maintainer can remove
`ci-preview`, post `/ci run` and keep the label off until validation finishes.
Use GitHub's Re-run controls to retry a failed preview. `/ci retry` and
`/ci cancel` manage formal runs only.

The pull-request workflow definition is PR-controlled. Repository and
organization fork-run approval plus runner admission policies are the actual
trust boundary. The `ci-preview` label is an operational resource gate, not an
independent sandbox. Preview reuses the team-controlled runner and device pools
under that resource trust model.


Repository administrators must require the `PPU CI` commit status from GitHub
Actions instead of the individual source, PPU build, pin UT, smoke and gate
job checks. The unified status requires every selected source and PPU stage
to succeed. Coordinate this ruleset change with the switch to on-demand CI,
after verifying the commands on the default branch.

### On-demand PR Nightly accuracy

Repository writers can request real-weight Nightly accuracy coverage on a PR:

- Single case: `/ci run nightly <case>`
- Multiple cases: `/ci run nightly <case1>,<case2>` (comma- or space-separated)
- All runnable Zhenwu M890 cases with `/ci run nightly all`
- Zhenwu 810E by explicit policy slug, for example
  `/ci run nightly qwen3.8-27b-810e` or `/ci run nightly deepseek-v4-flash-810e`
- Both boards in one request with `/ci run nightly glm-5.3,qwen3.8-27b-810e`

Use a Recipe policy slug with a `model_sanity` tier (for example, `glm-5.3`).
Legacy accuracy case IDs are retired from PR Nightly and are rejected. Both
explicit requests and `all` require `PPU_RECIPE_PUBLIC_ENABLED=true`; there is
no legacy fallback when Recipe is disabled or selection fails.
Posting `/ci run nightly` returns usage help and links to the
[Nightly case matrix](tests/ppu/README.md) without dispatching a run. A
different configuration of the same model may have a different case ID.

The Nightly workflow runs from the default branch and pins the PR head, case
selection and the same run's wheels to that commit. The default branch selector
reads the PR's policy and Recipe files and groups cases by hardware. Each board
runs Recipe Model Sanity separately. The workflow reports the case results and
Actions link on the PR, with published accuracy and failure details when
available. It is a separate on-demand run outside the required `PPU CI` status.
Use GitHub Actions to cancel or rerun it.

### Scheduled and DevOps Nightly accuracy

The default-branch cron also dispatches `releases/v0.34.0` so both versions run
in parallel. Each version uses its own Actions concurrency group
(`accuracy-nightly-main` / `accuracy-nightly-v0.34.0`, `cancel-in-progress: false`,
capacity for 100 waiting runs) to serialize re-entrant runs within the same
version. Set `PPU_NIGHTLY_SCHEDULE_DISABLED=true` to turn off cron dispatches.

Only `t-head-pr-security-bot[bot]` can trigger DingTalk notifications on
`main` and `releases/*`. Dispatches require a successful full selection.
Scheduled runs, human dispatches and human reruns never notify. The legacy
`notify` input is accepted and ignored.

Use `gh workflow run ppu-accuracy-nightly.yaml --ref <branch>` to select the
workflow and runtime version. For a prebuilt image, pass `skip_wheel_build=true`
and an `image_tag` or `image_digest` using `-f`. Select an older source revision
from the same version with `target_ref`. On `main`, an empty `models` input
selects `recipe:all` in both wheel modes. Use `recipe:<slug1,slug2>` for a
subset of `model_sanity` policies; unprefixed catalog keys are not accepted.

Runner configuration uses `PPU_CI_RUNTIME_IMAGE` for `main` and
`PPU_CI_RUNTIME_IMAGE_V034` for `v0.34.0`. Overrides target the configured
default image repository unless the runner sets the respective
`PPU_CI_RUNTIME_IMAGE_REPO` or `PPU_CI_RUNTIME_IMAGE_REPO_V034`. Both use
`PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS` for override authorization. Configure the
release image on all eligible runners and merge the release workflow before
enabling the default-branch cron fan-out.

### On-demand lightweight performance regression

In the **PPU accuracy nightly** Action, set `models` to
`light_perf:<policy-slug>` and build wheels from the selected ref. Use
`light_perf:deepseek-v4.1-flash` to run the DeepSeek-V4.1-Flash TP8 and DP8+EP
cases on eight M890 devices. See [Adding a Light Perf model](tests/ppu/LIGHT_PERF.md)
for the scenario matrix and instructions for adding a model.
The Actions summary shows the measured latency, baseline and change for every
shape, along with any differences in the runtime or recipe configuration. The
performance job fails if any case's median latency is more than 5% above its
checked-in baseline. Scheduled runs and full Nightly dispatches (`recipe:all`
or blank) include every eligible M890 Light Perf policy when Recipe CI and
`SCHEDULED_LIGHT_PERF_ENABLED` are enabled and the run builds its own wheels.
This applies to bot dispatches regardless of notification settings. Prebuilt
image runs and `recipe:<slug1,slug2>` selections run Model Sanity only. Each selected
policy runs every `--case` in each selected preset. Record each case median
in the corresponding preset baseline under `tests/e2e/perf/baselines/890p/`.

For initial measurements of scenario presets, manually dispatch the same
Nightly workflow on the development branch with `capture_baseline=true`.
Choose a single `light_perf:<policy-slug>`, leave `target_ref` blank and build
wheels in that run. By default CI groups the shorter cases by preset and runs
each case with at least 128K history separately. Policies opting into
`group_by_topology` use the same grouped jobs and engines for capture and
regression. Their results are indexed by preset under `presets` in each
job's JSON files. A successful capture requires
private retention and reports `captured`. Review `results/measurement.json`
and `results/forward.json` before committing any medians. Rerun the complete
presets with capture disabled to verify the regression gate.

To see the complete M890 benchmark command before running it, resolve the
policy's `TP_prefill_only` preset from the repository root.

```bash
python3 scripts/ci/ppu_recipe.py resolve \
  --recipe recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml \
  --policy tests/ppu/policy/models/deepseek-v4.1-flash.yaml \
  --tier light_perf --preset TP_prefill_only | python3 -c 'import json, shlex, sys; print(shlex.join(json.load(sys.stdin)["argv"]))'
```

The four `--case` arguments come from `presets.TP_prefill_only.command`.
They run in one TP8 invocation using the default variant's MXFP4 checkpoint.
To preview the command with a mounted checkpoint, add `--model-dir /path/to/checkpoint`
to the resolver invocation.

The prefill baseline is `deepseek-v4.1-flash-tp-prefill-only-light-perf.json`.
Only promote reviewed measurements for the corresponding preset.

## Reporting issues

Use the bug or feature request template in the repository's Issues tab. Bug
reports should include a minimal reproducer, expected and actual results, the
full relevant error and `collect_env` output. Remove credentials, private host
addresses and confidential model paths from logs before posting.

Keep discussions respectful and focused on the work. Explain technical
disagreements with examples, measurements or source evidence.

## License

Contributions are made under the project's [Apache License 2.0](LICENSE).
Retain the applicable notices when adapting third-party code.
