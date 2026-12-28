#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the PR smoke matrix from catalog keys (blank selects all smoke models).

``--recipes [SLUGS] [TIER]`` emits all runnable policies for the requested
tier as ``recipe_matrix=<json>``, preserving the default-branch workflow
contract. For Fast Sanity, ``--pr-default`` selects the core PR policies and
``--changed-files-file PATH`` opts into path-based PR selection. Shared DP/EP
implementation changes also select derived policies running DP with EP enabled.
Explicit slugs select those policies; ``--include-all`` disables PR pruning.
"""

import hashlib
import json
import os
import sys
from itertools import groupby
from pathlib import Path

CI_DIR = Path(__file__).resolve().parent
REPO_ROOT = CI_DIR.parents[1]
CATALOG = CI_DIR / "ppu_e2e_models.json"
SINGLE_NODE_MAX_DEVICES_BY_HARDWARE = {
    "zhenwu_m890": 8,
    "zhenwu_810e": 16,
}
NEUTRAL_COMPANION_PREFIXES = (
    "docs/",
    ".github/ISSUE_TEMPLATE/",
    "LICENSES/",
    ".agents/",
    "tests/ut/",
    "tests/ut/fixtures/",
)
NEUTRAL_COMPANION_FILES = frozenset(
    {
        ".github/CODEOWNERS",
        ".github/SECURITY.md",
        ".github/pull_request_template.md",
        ".github/release.yml",
        ".github/workflows/publish-public-wiki.yaml",
        ".github/workflows/recipe-validate.yaml",
        ".github/workflows/ut.yaml",
        ".gitignore",
        ".pre-commit-config.yaml",
        "AGENTS.md",
        "CODEOWNERS",
        "CONTRIBUTING.md",
        "LICENSE",
        "README.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "benchmarks/README.md",
        "benchmarks/kernels/fusedmoe_tuning_tools/README.md",
        "codecov.yml",
        "scripts/ci/ppu_notify_nightly.py",
        "scripts/ci/ppu_notify_summary.py",
        "scripts/ci/public_docs.py",
        "tests/e2e/models/_golden/.gitignore",
        "tests/e2e/models/_golden/.gitkeep",
        "tests/e2e/models/_golden/README.md",
        "tests/e2e/models/_reports/.gitignore",
        "tests/e2e/perf/baselines/.gitignore",
        "tests/e2e/perf/baselines/.gitkeep",
        "tests/e2e/perf/baselines/README.md",
        "tests/ppu/AUTHORING.md",
        "tests/ppu/README.md",
        "tests/upstream_reuse/README.md",
        "tests/ut/test_build_gate.py",
        "tests/ut/test_build_ppu_pipeline.py",
        "tests/ut/test_e2e_ppu_pipeline.py",
        "tests/ut/test_envs.py",
        "tests/ut/test_gsm8k_readiness.py",
        "tests/ut/test_maintenance_tools.py",
        "tests/ut/test_model_checkpoint_resolution.py",
        "tests/ut/test_model_generation_sanity.py",
        "tests/ut/test_model_golden_identity.py",
        "tests/ut/test_model_sanity_runner.py",
        "tests/ut/test_nightly_wheels_workflow.py",
        "tests/ut/test_perf_baseline_cv.py",
        "tests/ut/test_ppu_ci_command.py",
        "tests/ut/test_ppu_ci_workflows.py",
        "tests/ut/test_ppu_notify_summary.py",
        "tests/ut/test_ppu_ops_pipeline.py",
        "tests/ut/test_ppu_ops_runner.py",
        "tests/ut/test_ppu_ops_select.py",
        "tests/ut/test_ppu_pin_operator.py",
        "tests/ut/test_ppu_pr_nightly.py",
        "tests/ut/test_ppu_recipe_provenance.py",
        "tests/ut/test_ppu_runtime_container.py",
        "tests/ut/test_ppu_sanity.py",
        "tests/ut/test_ppu_wheel_manifest.py",
        "tests/ut/test_public_docs.py",
        "tests/ut/test_pytest_collection.py",
        "tests/ut/test_upgrade_sampling.py",
        "tests/ut/test_upstream_post_merge.py",
        "tests/ut/test_ppu_upstream_reuse.py",
        "tools/render_env_docs.py",
        "vllm_sail/patch/README.md",
    }
)
_DP_EP_FILES = frozenset(
    {
        "vllm_sail/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py",
        "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py",
        "vllm_sail/patch/enhancement/deepep.py",
        "vllm_sail/patch/enhancement/residual/all2all_deepep_shrink.py",
        "csrc/plugin/libtorch_stable/moe/ep_scatter_kernels.hg",
    }
)
_MODEL_CODE_PREFIXES = (
    (
        "DeepSeek-V4.1",
        (
            "vllm_sail/models/deepseek_v41/",
            "vllm_sail/patch/enhancement/models/deepseek_v41",
            "vllm_sail/patch/enhancement/deepseek_v41_",
            "vllm_sail/patch/enhancement/attention/dsv41_",
            "vllm_sail/patch/bugfix/deepseek_v41_",
            "tests/e2e/test_deepseek_v41_",
        ),
    ),
    (
        "DeepSeek-V4",
        (
            "vllm_sail/models/deepseek_v4/",
            "vllm_sail/patch/enhancement/models/deepseek_v4.py",
            "vllm_sail/patch/enhancement/models/deepseek_v4_",
            "vllm_sail/patch/bugfix/deepseek_v4_",
            "csrc/upstream/fused_deepseek_v4_",
            "tests/e2e/test_deepseek_v4_",
        ),
    ),
    (
        "GLM-5.3",
        (
            "vllm_sail/models/glm5_next/",
            "vllm_sail/patch/enhancement/models/glm5_next",
            "vllm_sail/patch/bugfix/glm5_next_",
            "vllm_sail/model_executor/layers/quantization/online_conversion/recipes/glm_5.json",
        ),
    ),
    (
        "MiniMax-M3",
        (
            "vllm_sail/models/minimax_m3",
            "vllm_sail/patch/enhancement/models/minimax_m3",
            "vllm_sail/patch/bugfix/minimax_",
            "vllm_sail/patch/enhancement/attention/minimax_",
            "vllm_sail/patch/enhancement/residual/minimax_",
            "vllm_sail/model_executor/layers/quantization/online_conversion/recipes/minimax_",
            "csrc/upstream/fused_minimax_m3_",
            "tests/e2e/tier_b/test_minimax_m3.py",
        ),
    ),
    (
        "Qwen",
        (
            "vllm_sail/models/qwen4_exp/",
            "vllm_sail/patch/enhancement/models/qwen4_exp_",
            "vllm_sail/patch/enhancement/models/qwen3_",
            "vllm_sail/patch/bugfix/qwen4_exp_",
            "vllm_sail/patch/bugfix/qwen3_",
            "vllm_sail/patch/performance/qsa_",
            "vllm_sail/attention/flash_attn/_qsa.py",
            "vllm_sail/renderers/qwen4exp",
            "vllm_sail/model_executor/layers/quantization/online_conversion/recipes/qwen3_",
            "tests/e2e/kernels/test_qsa_fa3_numeric.py",
        ),
    ),
    (
        "Kimi-",
        (
            "vllm_sail/patch/enhancement/models/kimi_",
            "vllm_sail/patch/bugfix/kimi_",
            "vllm_sail/model_executor/layers/quantization/online_conversion/recipes/kimi_",
            "csrc/upstream/fused_kimi_",
            "tests/e2e/tier_b/test_kimi_k3.py",
        ),
    ),
    (
        "Step-5",
        (
            "vllm_sail/models/step5/",
            "vllm_sail/step5_",
            "vllm_sail/profiling/step5_",
            "vllm_sail/patch/enhancement/models/step5_",
            "vllm_sail/patch/bugfix/step5_",
            "vllm_sail/patch/performance/step5_",
            "csrc/plugin/step5/",
        ),
    ),
)


def _category(entry: dict) -> str:
    return entry.get("category", "smoke")


def _select(catalog: list, models: str, category: str) -> list:
    by_key = {entry["key"]: entry for entry in catalog}
    requested = [item.strip() for item in models.split(",") if item.strip()]
    unknown = [key for key in requested if key not in by_key]
    if unknown:
        available = ", ".join(by_key)
        raise ValueError(
            f"unknown model key(s): {', '.join(unknown)}; available: {available}"
        )
    entries = [by_key[key] for key in requested] if requested else list(catalog)
    return [entry for entry in entries if _category(entry) == category]


def build_matrix(catalog: list, models: str) -> dict:
    """Return smoke entries plus the aliases default-branch callers read."""
    include = []
    for entry in _select(catalog, models, "smoke"):
        selected = dict(entry)
        # Default-branch workflow_dispatch callers may still read `checkpoint`.
        # Its value is a model ID, never a runner-specific filesystem path.
        if "model_id" in selected:
            selected.setdefault("checkpoint", selected["model_id"])
        # A PR run takes its workflow files from the default branch and its
        # catalog from the PR head, so the two disagree on the card count's
        # name until the rename reaches the default branch. Answering both
        # keeps a PR from failing on its own catalog; the alias can go once
        # every caller reads `ppu_count`.
        if "ppu_count" in selected:
            selected.setdefault("tp", selected["ppu_count"])
        include.append(selected)
    return {"include": include}


def _resolve_repo_file(
    repo_root: Path, rel_path: Path, *, allow_missing: bool = False
) -> Path:
    if repo_root.is_symlink():
        raise ValueError(f"repo_root must not be a symlink: {repo_root}")
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"repository path must be relative without '..': {rel_path}")
    root_res = repo_root.resolve()
    cur = repo_root
    for part in rel_path.parts:
        if not part or part == ".":
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink not allowed in repository path: {cur}")
    if not allow_missing and not cur.is_file():
        raise ValueError(f"repository file not found: {rel_path}")
    resolved = cur.resolve() if cur.exists() else (cur.parent.resolve() / cur.name)
    try:
        common = os.path.commonpath([str(root_res), str(resolved)])
    except ValueError as exc:
        raise ValueError(f"repository path escapes repo_root: {rel_path}") from exc
    if common != str(root_res) or resolved == root_res:
        raise ValueError(f"repository path escapes repo_root: {rel_path}")
    return cur


def _recipe_entries(
    models: str,
    tier: str,
    *,
    hardware="zhenwu_m890",
    max_devices=None,
    repo_root=None,
):
    if str(CI_DIR) not in sys.path:
        sys.path.insert(0, str(CI_DIR))
    import ppu_recipe

    active_root = repo_root if repo_root is not None else REPO_ROOT
    if active_root.is_symlink() or not active_root.is_dir():
        raise ValueError(f"invalid repository root: {active_root}")

    if tier not in ppu_recipe.POLICY_TIERS:
        raise ValueError(f"unknown recipe tier {tier!r}")
    policy_rel_dir = Path("tests") / "ppu" / "policy" / "models"
    policy_dir = active_root / policy_rel_dir
    if policy_dir.is_symlink():
        raise ValueError(f"symlink not allowed in repository path: {policy_dir}")
    policy_files = sorted(policy_dir.glob("*.yaml"))
    by_slug = {path.stem: path for path in policy_files}
    requested = [item.strip() for item in models.split(",") if item.strip()]
    unknown = [key for key in requested if key not in by_slug]
    if unknown:
        available = ", ".join(by_slug)
        raise ValueError(
            f"unknown recipe policy key(s): {', '.join(unknown)}; available: {available}"
        )
    selected_keys = requested if requested else list(by_slug)
    for slug in selected_keys:
        pol_path = _resolve_repo_file(active_root, policy_rel_dir / by_slug[slug].name)
        pol_doc = ppu_recipe._load_yaml(pol_path)
        if tier == "fast_sanity" and active_root.resolve() != REPO_ROOT.resolve():
            # The trusted selector reads policy data from older PR checkouts.
            # Ignore retired scheduling metadata, not other unknown keys.
            pol_doc.pop("replaces_legacy_cases", None)
        if isinstance(pol_doc, dict) and isinstance(pol_doc.get("recipe"), str):
            _resolve_repo_file(active_root, Path(pol_doc["recipe"]))
        ppu_recipe.validate_policy_structure(
            pol_doc, context=str(pol_path), base_dir=active_root
        )
        if tier not in pol_doc.get("tiers", {}):
            if requested:
                raise ValueError(f"recipe policy {slug!r} has no tier {tier!r}")
            continue
        rec_path = _resolve_repo_file(active_root, Path(pol_doc["recipe"]))
        rec_doc = ppu_recipe._load_yaml(rec_path)
        ppu_recipe.validate_serving_recipe_structure(
            rec_doc, context=str(rec_path), validate_expansions=False
        )
        presets = (
            pol_doc["tiers"][tier].get("presets", [None])
            if tier == "light_perf"
            else [None]
        )
        for preset in presets:
            resolved = ppu_recipe._resolve_recipe_from_doc(
                rec_doc,
                recipe_label=str(rec_path),
                policy=pol_doc,
                policy_label=str(pol_path),
                tier=tier,
                preset=preset,
            )
            eff_max_devices = (
                max_devices
                if max_devices is not None
                else SINGLE_NODE_MAX_DEVICES_BY_HARDWARE.get(resolved["hardware"])
            )
            incompat_reason = ppu_recipe.check_single_node_sanity_compatibility(
                resolved, hardware=hardware, max_devices=eff_max_devices
            )
            if incompat_reason is not None:
                if requested:
                    raise ValueError(f"recipe policy {slug!r} {incompat_reason}")
                continue
            key = slug
            if (
                tier == "light_perf"
                and resolved["preset"] in ppu_recipe.LIGHT_PERF_PRESETS
            ):
                key += "-" + resolved["preset"].lower().replace("_", "-")
            yield (
                {
                    "key": key,
                    "policy_path": pol_path.relative_to(active_root).as_posix(),
                    "recipe_path": rec_path.relative_to(active_root).as_posix(),
                    "variant": resolved["variant"],
                    "hardware": resolved["hardware"],
                    "model_id": resolved["hf_model_id"],
                    "golden_model_key": resolved["golden_model_key"],
                    "ppu_count": int(resolved["ppu_count"]),
                    "config_digest": resolved["config_digest"],
                    **(
                        {"preset": resolved["preset"]}
                        if resolved["preset"] is not None
                        else {}
                    ),
                },
                resolved,
            )


def _normalize_repo_path(raw: str) -> str:
    posix = Path(raw.strip().replace("\\", "/")).as_posix()
    while posix.startswith("./"):
        posix = posix[2:]
    return "" if posix == "." else posix


def _is_neutral_companion(path: str) -> bool:
    return path in NEUTRAL_COMPANION_FILES or path.startswith(
        NEUTRAL_COMPANION_PREFIXES
    )


def _is_model_scoped_test_asset(path: str) -> bool:
    return (
        path.startswith(
            (
                "recipes/models/",
                "tests/ppu/recipes/",
                "tests/ppu/policy/models/",
                "tests/ppu/policy/probes/",
            )
        )
        and path.endswith((".yaml", ".yml"))
    ) or (
        path.startswith("tests/e2e/models/_golden/accuracy_") and path.endswith(".json")
    )


def _model_code_matches_recipe(path: str, recipe_path: str) -> bool:
    for token, prefixes in _MODEL_CODE_PREFIXES:
        if token in recipe_path:
            return path.startswith(prefixes)
    return False


def _uses_dp_ep(resolved: dict) -> bool:
    import ppu_recipe

    return resolved["dp_size"] > 1 and ppu_recipe._effective_bool_flag(
        ppu_recipe._parse_flag_entries(resolved["flags"]),
        "--enable-expert-parallel",
        ("--no-enable-expert-parallel", "--disable-expert-parallel"),
        default=False,
        context=resolved["model_id"],
    )


def _probe_targets_policy(
    probe_path: str, slug: str, pol_doc: dict, recipe_path: str, *, repo_root=None
) -> bool:
    stem = Path(probe_path).stem
    if stem == slug or stem.startswith(slug + "-"):
        return True
    active_root = repo_root if repo_root is not None else REPO_ROOT
    full_probe = _resolve_repo_file(active_root, Path(probe_path), allow_missing=True)
    if full_probe.is_file():
        try:
            import ppu_recipe

            probe_doc = ppu_recipe._load_yaml(full_probe)
        except Exception:
            return False
        if isinstance(probe_doc, dict):
            if probe_doc.get("recipe") == recipe_path:
                return True
            if pol_doc.get("model_id") and probe_doc.get("model_id") == pol_doc.get(
                "model_id"
            ):
                return True
    return False


def _is_asset_touched(
    entry: dict, pol_doc: dict, resolved: dict, substantive: set, *, repo_root=None
) -> bool:
    slug = entry["key"]
    rec_rel = entry["recipe_path"]
    if entry["policy_path"] in substantive or rec_rel in substantive:
        return True
    gkey = resolved.get("golden_model_key")
    if gkey:
        for chip in ("890p", "810e"):
            if f"tests/e2e/models/_golden/accuracy_{gkey}_{chip}.json" in substantive:
                return True
    return any(
        _probe_targets_policy(path, slug, pol_doc, rec_rel, repo_root=repo_root)
        for path in substantive
        if path.startswith("tests/ppu/policy/probes/")
        and path.endswith((".yaml", ".yml"))
    )


def _partition_changed_files(changed_files) -> tuple:
    normalized = set()
    for raw in changed_files or ():
        if isinstance(raw, str):
            norm = _normalize_repo_path(raw)
            if norm:
                normalized.add(norm)
    substantive = {p for p in normalized if not _is_neutral_companion(p)}
    asset_only = bool(substantive) and all(
        _is_model_scoped_test_asset(p) for p in substantive
    )
    return substantive, asset_only


def is_asset_only_changed_files(changed_files) -> bool:
    """Return True when every substantive changed path is a model-scoped test asset."""
    _, asset_only = _partition_changed_files(changed_files)
    return asset_only


def select_capture_cases(resolved: dict, case_names: list) -> dict:
    """Restrict a resolved forward command to an ordered subset of its cases."""
    import ppu_recipe

    cases = ppu_recipe.light_perf_cases(resolved)
    selected = set(case_names)
    if not selected or case_names != [name for name in cases if name in selected]:
        raise ValueError("Expected a nonempty ordered subset of the preset cases")
    if len(case_names) == len(cases):
        return resolved
    values = {cases[name] for name in selected}
    argv = resolved["argv"]
    filtered = [
        entry
        for entry in ppu_recipe._parse_flag_entries(argv[3:])
        if entry[0] != "--case" or entry[1] in values
    ]
    digest = hashlib.sha256(
        json.dumps([resolved["config_digest"], case_names]).encode()
    ).hexdigest()
    return {
        **resolved,
        "argv": argv[:3] + ppu_recipe._render_entries(filtered),
        "config_digest": digest,
    }


def _capture_entries(runnable):
    """Run base shapes first, then isolate long contexts by increasing batch."""
    import ppu_recipe

    jobs = []
    for entry, resolved in runnable:
        if resolved["preset"] not in ppu_recipe.LIGHT_PERF_PRESETS:
            raise ValueError("Baseline capture requires scenario presets")
        base = []
        groups = []
        for name, case in ppu_recipe.light_perf_cases(resolved).items():
            if ppu_recipe.light_perf_max_prefix(case) < 128 * 1024:
                base.append(name)
            else:
                # Each long shape gets its own process. Forward writes JSON only
                # after the final case, so a later OOM would lose earlier samples.
                batch = max(n for n, *_ in ppu_recipe._light_perf_requests(case))
                groups.append((batch, [name], f"long-{len(groups) + 1}"))
        if base:
            groups.append((0, base, "base"))
        for priority, names, suffix in groups:
            job = {
                **entry,
                "key": f"{entry['key']}-{suffix}",
                "capture_cases": ",".join(names),
                "config_digest": select_capture_cases(resolved, names)["config_digest"],
            }
            jobs.append((priority, job))
    return [job for _, job in sorted(jobs, key=lambda item: item[0])]


def _light_perf_jobs(runnable, repo_root, *, capture_baseline):
    """Keep individual commands in the catalog and group only the CI jobs."""
    import ppu_recipe

    jobs = []
    # _recipe_entries emits one policy at a time in its declared preset order.
    for path, entries in groupby(runnable, key=lambda pair: pair[0]["policy_path"]):
        policy = ppu_recipe._load_yaml(_resolve_repo_file(repo_root, Path(path)))
        if not policy["tiers"]["light_perf"].get("group_by_topology", False):
            if capture_baseline:
                jobs.extend(_capture_entries(entries))
            else:
                jobs.extend(entry for entry, _ in entries)
            continue

        groups = {}
        for entry, resolved in entries:
            topology = entry["preset"].partition("_")[0].lower()
            key = (topology, entry["variant"], entry["hardware"], entry["ppu_count"])
            groups.setdefault(key, []).append((entry, resolved))

        for (topology, *_), members in groups.items():
            job = members[0][0].copy()
            del job["preset"]
            cases = {
                entry["preset"]: list(ppu_recipe.light_perf_cases(resolved))
                for entry, resolved in members
            }
            digests = [entry["config_digest"] for entry, _ in members]
            job.update(
                key=f"{Path(path).stem}-{topology}",
                presets=",".join(cases),
                preset_cases=json.dumps(cases, separators=(",", ":")),
                config_digest=hashlib.sha256(json.dumps(digests).encode()).hexdigest(),
            )
            jobs.append(job)
    if len({job["key"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate light_perf job key")
    return jobs


def build_recipe_matrix(
    models: str,
    tier: str = "fast_sanity",
    *,
    hardware="zhenwu_m890",
    max_devices=None,
    changed_files=None,
    include_all: bool = False,
    pr_default: bool = False,
    capture_baseline: bool = False,
    repo_root=None,
) -> dict:
    """Select policies for the tier, applying fast_sanity pr_default and PR path pruning."""
    active_root = repo_root if repo_root is not None else REPO_ROOT
    if active_root.is_symlink() or not active_root.is_dir():
        raise ValueError(f"invalid repository root: {active_root}")
    if models.strip() == "all":
        models = ""
        include_all = True
    runnable = list(
        _recipe_entries(
            models,
            tier,
            hardware=hardware,
            max_devices=max_devices,
            repo_root=active_root,
        )
    )
    if capture_baseline and (
        tier != "light_perf" or not models.strip() or "," in models
    ):
        raise ValueError("Baseline capture requires one light_perf policy")
    if tier == "light_perf":
        if len({e["key"] for e, _ in runnable}) != len(runnable):
            raise ValueError("Duplicate light_perf job key")
        return {
            "include": _light_perf_jobs(
                runnable, active_root, capture_baseline=capture_baseline
            )
        }
    prune_for_pr = pr_default or changed_files is not None
    if models.strip() or tier != "fast_sanity" or include_all or not prune_for_pr:
        return {"include": [entry for entry, _ in runnable]}

    import ppu_recipe

    substantive, asset_only = _partition_changed_files(changed_files)
    dp_ep_changed = not _DP_EP_FILES.isdisjoint(substantive)

    include = []
    for entry, resolved in runnable:
        pol_path = _resolve_repo_file(active_root, Path(entry["policy_path"]))
        pol_doc = ppu_recipe._load_yaml(pol_path)
        is_pr_default = pol_doc["tiers"]["fast_sanity"].get("pr_default", True)
        if not substantive:
            if is_pr_default:
                include.append(entry)
            continue
        asset_hit = _is_asset_touched(
            entry, pol_doc, resolved, substantive, repo_root=active_root
        )
        if asset_only:
            if asset_hit:
                include.append(entry)
            continue
        code_hit = any(
            _model_code_matches_recipe(path, entry["recipe_path"])
            for path in substantive
        )
        if (
            is_pr_default
            or asset_hit
            or code_hit
            or (dp_ep_changed and _uses_dp_ep(resolved))
        ):
            include.append(entry)
    return {"include": include}


def main(argv: list) -> int:
    if argv and argv[0] == "--recipes":
        include_all = False
        pr_default = False
        capture_baseline = False
        hardware = "zhenwu_m890"
        changed_files = None
        repo_root = None
        positionals = []
        idx = 1
        while idx < len(argv):
            token = argv[idx]
            if token == "--include-all":
                include_all = True
                idx += 1
            elif token == "--capture-baseline":
                capture_baseline = True
                idx += 1
            elif token == "--pr-default":
                pr_default = True
                idx += 1
            elif token == "--hardware":
                if idx + 1 >= len(argv):
                    raise ValueError("--hardware requires a hardware target or 'all'")
                target = argv[idx + 1]
                if (
                    target != "all"
                    and target not in SINGLE_NODE_MAX_DEVICES_BY_HARDWARE
                ):
                    raise ValueError(f"unknown hardware target: {target!r}")
                hardware = None if target == "all" else target
                idx += 2
            elif token == "--changed-files-file":
                if idx + 1 >= len(argv):
                    raise ValueError("--changed-files-file requires a file path")
                changed_files = (
                    Path(argv[idx + 1]).read_text(encoding="utf-8").splitlines()
                )
                idx += 2
            elif token == "--repo-root":
                if idx + 1 >= len(argv):
                    raise ValueError("--repo-root requires a directory path")
                repo_root = Path(argv[idx + 1])
                idx += 2
            elif token.startswith("-"):
                raise ValueError(f"unknown --recipes option: {token!r}")
            else:
                positionals.append(token)
                idx += 1
        if len(positionals) > 2:
            raise ValueError("expected at most [SLUGS] [TIER] after --recipes")
        models = positionals[0] if positionals else ""
        tier = positionals[1] if len(positionals) > 1 else "fast_sanity"
        recipe_matrix = build_recipe_matrix(
            models,
            tier=tier,
            hardware=hardware,
            changed_files=changed_files,
            include_all=include_all,
            pr_default=pr_default,
            capture_baseline=capture_baseline,
            repo_root=repo_root,
        )
        print(f"recipe_matrix={json.dumps(recipe_matrix, separators=(',', ':'))}")
        return 0
    models = argv[0] if argv else ""
    catalog = json.loads(CATALOG.read_text())
    matrix = build_matrix(catalog, models)
    print(f"matrix={json.dumps(matrix, separators=(',', ':'))}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
