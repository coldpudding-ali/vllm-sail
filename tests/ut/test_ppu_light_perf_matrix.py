# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of Nightly job expansion and dispatch-only baseline capture."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SLUG = "deepseek-v4.1-flash"
POLICY = Path(f"tests/ppu/policy/models/{SLUG}.yaml")


@pytest.fixture
def selector(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_e2e_select
    import ppu_recipe

    policy = ppu_recipe._load_yaml(ROOT / POLICY)
    policy["tiers"].pop("model_sanity")
    recipe = ppu_recipe._load_yaml(ROOT / policy["recipe"])
    recipe["presets"] = {}
    for name, prefix in (("TP_mixed", "512,"), ("TP_decode_only", "")):
        recipe["presets"][name] = {
            "hardware": "zhenwu_m890",
            "select": {
                "features": {
                    "spec_decoding": False,
                    "tool_calling": False,
                    "reasoning": False,
                }
            },
            "args": [
                "--max-model-len=132224",
                "--max-num-batched-tokens=1024",
                "--max-num-seqs=9",
            ],
            "command": [
                "vllm",
                "bench",
                "forward",
                "--kv-len-jitter=0",
                "--routing=zipf",
                "--exclude-sampler",
                "--case",
                f"small={prefix}1@32769",
                f"--case=medium={prefix}8*1@32769",
                f"--case=low={prefix}1@131073",
                "--case",
                f"high={prefix}8*1@131073",
                "--output-json=forward.json",
            ],
        }
    policy["tiers"]["light_perf"] = {"presets": list(recipe["presets"])}
    for name, doc in [(POLICY, policy), (policy["recipe"], recipe)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(doc))
    return ppu_e2e_select


@pytest.mark.parametrize("group_by_topology", [None, False])
def test_scheduled_and_capture_selection(selector, tmp_path, capsys, group_by_topology):
    import ppu_recipe

    if group_by_topology is not None:
        policy = ppu_recipe._load_yaml(tmp_path / POLICY)
        policy["tiers"]["light_perf"]["group_by_topology"] = group_by_topology
        (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    scheduled = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)
    assert [e["key"] for e in scheduled["include"]] == [
        f"{SLUG}-tp-mixed",
        f"{SLUG}-tp-decode-only",
    ]
    assert all("capture_cases" not in e for e in scheduled["include"])
    assert all(
        "presets" not in e and "preset_cases" not in e for e in scheduled["include"]
    )
    assert len(selector.build_recipe_matrix("", repo_root=tmp_path)["include"]) == 1
    selector.main(
        [
            "--recipes",
            SLUG,
            "light_perf",
            "--repo-root",
            str(tmp_path),
            "--capture-baseline",
        ]
    )
    jobs = json.loads(capsys.readouterr().out.split("=", 1)[1])["include"]
    assert [job["capture_cases"] for job in jobs] == ["small,medium"] * 2 + [
        "low",
        "low",
        "high",
        "high",
    ]
    assert len({job["key"] for job in jobs}) == len(jobs)
    resolved = {
        e["preset"]: r
        for e, r in selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path)
    }
    for job in jobs:
        original = resolved[job["preset"]]
        names = job["capture_cases"].split(",")
        subset = selector.select_capture_cases(original, names)
        assert list(ppu_recipe.light_perf_cases(subset)) == names
        assert (
            subset["config_digest"] == job["config_digest"] != original["config_digest"]
        )
        assert "--output-json=forward.json" in subset["argv"]
        assert len(ppu_recipe.light_perf_cases(original)) == 4


def test_grouped_jobs_keep_policy_and_case_order(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    recipe_path = tmp_path / policy["recipe"]
    recipe = ppu_recipe._load_yaml(recipe_path)
    for scenario in ("mixed", "decode_only"):
        tep = deepcopy(recipe["presets"][f"TP_{scenario}"])
        tep["args"].append("--enable-expert-parallel")
        recipe["presets"][f"TEP_{scenario}"] = tep
        preset = deepcopy(recipe["presets"][f"TP_{scenario}"])
        preset["remove_args"] = ["--tensor-parallel-size"]
        preset["args"] += [
            "--data-parallel-size=8",
            "--enable-expert-parallel",
            "--all2all-backend=deepep_low_latency",
        ]
        recipe["presets"][f"DEP_{scenario}"] = preset
    names = [
        "TP_mixed",
        "DEP_decode_only",
        "TEP_mixed",
        "TP_decode_only",
        "DEP_mixed",
        "TEP_decode_only",
    ]
    policy["tiers"]["light_perf"] = {"presets": names, "group_by_topology": True}
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    recipe_path.write_text(yaml.safe_dump(recipe))
    entries = {
        entry["preset"]: entry
        for entry, _ in selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path)
    }
    assert list(entries) == names
    scheduled = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)
    assert scheduled == selector.build_recipe_matrix(
        SLUG, "light_perf", capture_baseline=True, repo_root=tmp_path
    )
    jobs = scheduled["include"]
    assert [job["key"] for job in jobs] == [f"{SLUG}-tp", f"{SLUG}-dep", f"{SLUG}-tep"]
    for index, job in enumerate(jobs):
        presets = names[index::3]
        assert "preset" not in job and "capture_cases" not in job
        assert job["presets"] == ",".join(presets)
        assert job["preset_cases"] == json.dumps(
            {name: ["small", "medium", "low", "high"] for name in presets},
            separators=(",", ":"),
        )
        digests = [entries[name]["config_digest"] for name in presets]
        expected = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
        assert job["config_digest"] == expected


def test_grouping_keeps_policies_and_hardware_separate(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    policy["tiers"]["light_perf"]["group_by_topology"] = True
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    recipe = ppu_recipe._load_yaml(tmp_path / policy["recipe"])
    for preset in recipe["presets"].values():
        del preset["hardware"]
    policy["model_id"] = recipe["model"]["model_id"] = "example/model"
    policy["recipe"] = "recipes/models/example/model.yaml"
    path = tmp_path / policy["recipe"]
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(recipe))
    policy["tiers"]["light_perf"]["presets"] = ["TP_mixed"]
    (tmp_path / POLICY.with_name("other.yaml")).write_text(yaml.safe_dump(policy))
    policy.update(variant="w8a8_int8", hardware="zhenwu_810e")
    (tmp_path / POLICY.with_name("other-810e.yaml")).write_text(yaml.safe_dump(policy))

    jobs = selector.build_recipe_matrix(
        "", "light_perf", hardware=None, repo_root=tmp_path
    )["include"]
    assert {
        job["key"]: (job["hardware"], job["variant"], job["presets"]) for job in jobs
    } == {
        f"{SLUG}-tp": ("zhenwu_m890", "default", "TP_mixed,TP_decode_only"),
        "other-tp": ("zhenwu_m890", "default", "TP_mixed"),
        "other-810e-tp": ("zhenwu_810e", "w8a8_int8", "TP_mixed"),
    }
    m890 = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)["include"]
    assert {job["key"] for job in m890} == {f"{SLUG}-tp", "other-tp"}


def test_grouping_rejects_mixed_device_counts(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    policy["tiers"]["light_perf"]["group_by_topology"] = True
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    path = tmp_path / policy["recipe"]
    recipe = ppu_recipe._load_yaml(path)
    recipe["presets"]["TP_mixed"]["tp"] = 4
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ppu_recipe.ValidationError, match="same device count"):
        selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)


def test_capture_rejects_invalid_filters(selector, tmp_path):
    _, resolved = next(selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path))
    for names in [[], ["extra"], ["small", "small"], ["medium", "small"]]:
        with pytest.raises(ValueError, match="ordered subset"):
            selector.select_capture_cases(resolved, names)
    for slug, tier in [
        (SLUG, "fast_sanity"),
        ("all", "light_perf"),
        ("", "light_perf"),
    ]:
        with pytest.raises(ValueError, match="one light_perf policy"):
            selector.build_recipe_matrix(
                slug, tier, capture_baseline=True, repo_root=tmp_path
            )


def test_capture_dispatch_inputs():
    wf = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    assert (
        wf[True]["workflow_dispatch"]["inputs"]["capture_baseline"]["default"] is False
    )
    step = next(
        s for s in wf["jobs"]["select"]["steps"] if s.get("id") == "validate_inputs"
    )
    env = dict.fromkeys(step["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_EVENT_NAME="workflow_dispatch",
        MODELS=f"light_perf:{SLUG}",
        SKIP_WHEEL_BUILD="false",
        CAPTURE_BASELINE="true",
    )
    for override in [
        {},
        {"MODELS": "recipe:all"},
        {"MODELS": "light_perf:all"},
        {"MODELS": "light_perf:a,b"},
        {"TARGET_REF": "main"},
        {"GITHUB_EVENT_NAME": "schedule"},
        {"SKIP_WHEEL_BUILD": "true", "IMAGE_TAG": "test"},
    ]:
        proc = subprocess.run(["bash", "-eu", "-c", step["run"]], env=env | override)
        assert (proc.returncode == 0) == (not override)


def test_capture_requires_same_run_wheels(selector, tmp_path):
    wf = yaml.safe_load(
        (ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml").read_text()
    )
    steps = wf["jobs"]["prepare"]["steps"]
    step = next(s for s in steps if s.get("id") == "select")
    output = tmp_path / "output"
    env = dict.fromkeys(step["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_OUTPUT=str(output),
        GITHUB_EVENT_NAME="workflow_dispatch",
        SOURCE_SHA="a" * 40,
        WHEEL_SHA="a" * 40,
        GITHUB_SHA="a" * 40,
        GITHUB_RUN_ID="11",
        BUILD_RUN_ID="11",
        TIER="light_perf",
        MODELS=SLUG,
        PR_MODE="false",
        CAPTURE_BASELINE="true",
    )
    script = tmp_path / "scripts/ci"
    script.mkdir(parents=True)
    for name in ("ppu_e2e_select.py", "ppu_recipe.py"):
        (script / name).write_bytes((ROOT / "scripts/ci" / name).read_bytes())
    for override in [
        {"GITHUB_EVENT_NAME": "schedule"},
        {"SOURCE_SHA": "b" * 40},
        {"WHEEL_SHA": "b" * 40},
        {"BUILD_RUN_ID": "12"},
        {"TIER": "model_sanity"},
        {},
    ]:
        proc = subprocess.run(
            ["bash", "-eu", "-c", step["run"]], env=env | override, cwd=tmp_path
        )
        assert (proc.returncode == 0) == (not override)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    jobs = json.loads(values["recipe_matrix"])["include"]
    assert len(jobs) == 6
    assert all(job["capture_cases"] for job in jobs)


@pytest.mark.parametrize(
    "capture, grouped, count",
    [(False, False, 2), (True, False, 6), (True, True, 1), (False, True, 1)],
)
def test_nightly_passes_exact_matrix_without_second_selector_install(
    selector, tmp_path, capture, grouped, count
):
    workflows = ROOT / ".github/workflows"
    nightly = yaml.safe_load((workflows / "ppu-accuracy-nightly.yaml").read_text())[
        "jobs"
    ]
    prepare = yaml.safe_load((workflows / "_ppu-recipe-model-sanity.yaml").read_text())[
        "jobs"
    ]["prepare"]
    parent = next(s for s in nightly["select"]["steps"] if s.get("id") == "select")
    worker = next(s for s in prepare["steps"] if s.get("id") == "select")
    install = next(
        s
        for s in prepare["steps"]
        if s.get("name") == "Install Recipe selector dependency"
    )
    assert (
        install["if"]
        == "inputs.selected_matrix == '' && inputs.nightly_matrix == '' && inputs.light_perf_matrix == ''"
    )
    assert parent["env"]["CAPTURE_BASELINE"] == "${{ inputs.capture_baseline }}"
    assert (
        nightly["select"]["outputs"]["light_perf_matrix"]
        == "${{ steps.select.outputs.light_perf_matrix }}"
    )
    assert (
        nightly["recipe-light-perf"]["with"]["light_perf_matrix"]
        == "${{ needs.select.outputs.light_perf_matrix }}"
    )
    assert worker["env"]["LIGHT_PERF_MATRIX"] == "${{ inputs.light_perf_matrix }}"
    if grouped:
        policy = yaml.safe_load((tmp_path / POLICY).read_text())
        policy["tiers"]["light_perf"]["group_by_topology"] = True
        (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    ci = tmp_path / "scripts/ci"
    ci.mkdir(parents=True)
    for name in ("ppu_e2e_select.py", "ppu_recipe.py"):
        (ci / name).write_bytes((ROOT / "scripts/ci" / name).read_bytes())
    script = parent["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    out = tmp_path / "parent-output"
    env = {
        **os.environ,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_OUTPUT": str(out),
        "GITHUB_RUN_ID": "11",
        "GITHUB_SHA": "a" * 40,
        "TARGET_SHA": "a" * 40,
        "RECIPE_PUBLIC_ENABLED": "true",
        "MODELS": f"light_perf:{SLUG}",
        "SKIP_WHEEL_BUILD": "false",
        "CAPTURE_BASELINE": str(capture).lower(),
    }
    subprocess.run(
        [sys.executable, "-B", "-c", script], env=env, cwd=tmp_path, check=True
    )
    values = dict(line.split("=", 1) for line in out.read_text().splitlines())
    matrix = json.loads(values["light_perf_matrix"])
    assert len(matrix["include"]) == count
    assert values["light_perf_keys"].split(",") == [e["key"] for e in matrix["include"]]
    assert matrix == selector.build_recipe_matrix(
        SLUG, "light_perf", repo_root=tmp_path, capture_baseline=capture
    )

    # No local recipe code or YAML parser is needed by the receiving step.
    work = tmp_path / "empty"
    work.mkdir()
    env.update(
        GITHUB_OUTPUT=str(work / "output"),
        TIER="light_perf",
        MODELS=values["light_perf_models"],
        SOURCE_SHA=values["target_sha"],
        WHEEL_SHA=values["target_sha"],
        BUILD_RUN_ID="11",
        PR_MODE="false",
        SELECTED_MATRIX="",
        LIGHT_PERF_MATRIX=values["light_perf_matrix"],
    )
    job = matrix["include"][0]
    for override in [
        {"MODELS": "unrelated"},
        {"WHEEL_SHA": "b" * 40},
        {"SELECTED_MATRIX": values["light_perf_matrix"]},
        {"NIGHTLY_MATRIX": values["light_perf_matrix"]},
        {"LIGHT_PERF_MATRIX": json.dumps({"include": [job, job]})},
        {
            "LIGHT_PERF_MATRIX": json.dumps(
                {"include": [{**job, "hardware": "zhenwu_810e"}]}
            )
        },
        {"LIGHT_PERF_MATRIX": json.dumps({"include": [{**job, "ppu_count": 9}]})},
        {},
    ]:
        result = subprocess.run(
            ["bash", "-eu", "-c", worker["run"]], env=env | override, cwd=work
        )
        assert (result.returncode == 0) == (not override)
    received = dict(
        line.split("=", 1) for line in (work / "output").read_text().splitlines()
    )
    assert json.loads(received["recipe_matrix"]) == matrix


@pytest.mark.parametrize("hardware", [{}, {"hardware": None}, {"hardware": ""}])
def test_legacy_light_perf_matrix_defaults_only_missing_hardware(tmp_path, hardware):
    workflow = ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["prepare"]["steps"]
    worker = next(s for s in steps if s.get("id") == "select")
    # Older target refs select a single eight-card job per M890 policy.
    job = {"key": SLUG, "policy_path": str(POLICY), "ppu_count": 8, **hardware}
    matrix = {"include": [job]}
    output = tmp_path / "output"
    env = dict.fromkeys(worker["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_OUTPUT=str(output),
        GITHUB_RUN_ID="11",
        BUILD_RUN_ID="11",
        SOURCE_SHA="a" * 40,
        WHEEL_SHA="a" * 40,
        TIER="light_perf",
        MODELS=SLUG,
        HARDWARE="zhenwu_m890",
        LIGHT_PERF_MATRIX=json.dumps(matrix),
    )
    result = subprocess.run(
        ["bash", "-eu", "-c", worker["run"]], env=env, cwd=tmp_path, capture_output=True
    )
    if "hardware" in job:
        assert result.returncode != 0
        assert b"Invalid Light Perf matrix entry" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert json.loads(values["recipe_matrix"]) == matrix
