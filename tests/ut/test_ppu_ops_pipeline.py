# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for PPU operator scripts, aggregation, and gate truth tables."""

from __future__ import annotations

import copy
import importlib.util
import itertools
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "relative_path",
    [
        "scripts/ci/ppu_ops_environment.json",
        "scripts/ci/ppu_ops_runner.py",
        "scripts/ci/ppu_ops_select.py",
        "scripts/ci/ppu_ops_test.sh",
        "scripts/ci/ppu_ops_tests.json",
        "tests/ut/test_ppu_ops_pipeline.py",
        "tests/ut/test_ppu_ops_runner.py",
        "tests/ut/test_ppu_ops_select.py",
    ],
)
def test_ops_asset_names(relative_path):
    assert (ROOT / relative_path).is_file(), relative_path


@pytest.mark.parametrize(
    "relative_path",
    [
        ".github/workflows/ppu-diagnostics.yaml",
        "scripts/ci/ppu_ops_probe.py",
    ],
)
def test_standalone_diagnostic_assets_are_removed(relative_path):
    assert not (ROOT / relative_path).exists(), relative_path


def test_ops_assets_have_no_legacy_namespace():
    legacy = re.compile(r"ppu[-_]dev" + r"ice[-_]")
    violations = []
    for directory in (".github/workflows", "scripts/ci"):
        for path in sorted((ROOT / directory).iterdir()):
            if path.is_file() and (
                legacy.search(path.name) or legacy.search(path.read_text())
            ):
                violations.append(str(path.relative_to(ROOT)))
    assert not violations, violations


@pytest.fixture
def runner():
    path = ROOT / "scripts/ci/ppu_ops_runner.py"
    spec = importlib.util.spec_from_file_location("ppu_ops_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "selector,mode,device,complete",
    itertools.product(
        ["success", "failure", "cancelled", "skipped"],
        ["none", "subset", "full", "invalid"],
        ["success", "failure", "cancelled", "skipped"],
        [True, False],
    ),
)
def test_gate_truth_table(runner, selector, mode, device, complete):
    expected = selector == "success" and (
        (mode == "none" and device == "skipped")
        or (mode in ("subset", "full") and device == "success" and complete)
    )
    assert (
        runner.gate_passes(
            selector, mode, device, has_tests=mode != "none", reports_complete=complete
        )
        is expected
    )
    assert (
        not runner.gate_passes(
            selector, mode, device, has_tests=False, reports_complete=complete
        )
        or mode == "none"
    )


@pytest.fixture
def evidence(runner, tmp_path):
    config = json.loads((ROOT / "scripts/ci/ppu_ops_tests.json").read_bytes())
    config["test_catalog"] = [
        {
            "id": "sample",
            "test": "tests/e2e/test_sample.py",
            "boards": ["ppu10", "ppu15"],
            "requires": ["torch", "triton", "vllm", "vllm_sail"],
            "board_overrides": {},
        }
    ]
    config_bytes = json.dumps(config).encode()
    env_bytes = (ROOT / "scripts/ci/ppu_ops_environment.json").read_bytes()
    image = "registry/image@sha256:" + "a" * 64
    fingerprint = dict(
        sdk_sha256="a" * 64,
        torch_sha256="b" * 64,
        pytorch_sail_arch=["ppu_10", "ppu_15"],
        build_image=image,
        vllm_commit="c" * 40,
    )
    selection = {
        "schema": 1,
        "mode": "full",
        "reasons": ["forced_full"],
        "matched_rule_ids": [],
        "changed_files": [],
        "unmapped_files": [],
        "test_ids": ["sample"],
        "files": ["tests/e2e/test_sample.py"],
        **runner.select.route_tests(config, ["sample"]),
        "base_sha": None,
        "head_sha": None,
        "tested_sha": "d" * 40,
        "build_run_id": "123",
        "config_sha256": runner.select.checksum(config_bytes),
        "environment_sha256": runner.select.checksum(env_bytes),
        "build_fingerprint": fingerprint,
        "runtime_image": image,
    }
    raw = json.dumps(selection).encode()
    dirs = []
    for group in selection["groups"]:
        directory = tmp_path / group["group_id"]
        directory.mkdir()
        dirs.append(directory)
        identity = dict(
            run_id="123",
            run_attempt="1",
            tested_sha="d" * 40,
            board=group["board"],
            group_id=group["group_id"],
        )
        profile = dict(
            capability=[8, 0],
            sdk_identity="2.2",
            driver_identity="1.2",
            packages=dict(torch="2", triton="3", pla="1"),
            runtime_env={"VLLM_SAIL_USE_PLA": True},
        )
        documents = {
            "selection.json": selection,
            "effective-selection.json": runner.effective_selection(
                config, selection, raw, group["board"], True
            ),
            "environment.json": {
                "schema": 1,
                **identity,
                "profile": profile,
                "expanded": True,
                "expansion_reason": "runtime_environment_changed",
                "runtime_image": image,
            },
            "summary.json": {
                "schema": 1,
                **identity,
                "status": "success",
                "failure_stage": None,
                "reason": None,
            },
            "wheel-manifest.json": {
                "schema": 1,
                "commits": {"vllm": "c" * 40, "vllm-sail": "d" * 40},
            },
            "timings.json": {
                "schema": 1,
                **identity,
                "config_sha256": selection["config_sha256"],
                "build_fingerprint": fingerprint,
                "runtime_image": image,
                "nproc_per_node": 1,
                "phases": {
                    k: 1
                    for k in (
                        "queue_seconds",
                        "install_seconds",
                        "preflight_seconds",
                        "device_occupied_seconds",
                        "total_seconds",
                    )
                },
                "files": [
                    {
                        "test_id": "sample",
                        "file": "tests/e2e/test_sample.py",
                        "duration_seconds": 1,
                        "outcome": "success",
                    }
                ],
            },
        }
        for name, value in documents.items():
            (directory / name).write_text(json.dumps(value))
        diagnostics = {
            **fingerprint,
            "pytorch_sail_arch": "ppu_15;ppu_10",
            "vllm_sail_commit": "d" * 40,
            "status": "succeeded",
        }
        (directory / "build-manifest.txt").write_text(
            "".join(f"{k}={v}\n" for k, v in diagnostics.items())
        )
        for name in ("logs", "nodes", "junit"):
            (directory / name).mkdir()
        node = "tests/e2e/test_sample.py::test_ok"
        report = dict(
            schema=1,
            board=group["board"],
            file="tests/e2e/test_sample.py",
            status="success",
            exitstatus=0,
            errors=[],
            collected=[node],
            applicable=[node],
            hardware_excluded=[],
            nodes={
                node: {
                    phase: dict(outcome="passed", wasxfail=None, duration_seconds=1)
                    for phase in ("setup", "call", "teardown")
                }
            },
            runtime={
                "isolated_root": "/tmp/isolated",
                "checkout_root": "/workspace/source",
                "runtime_env": {"VLLM_SAIL_USE_PLA": True},
                "paths": {
                    **{
                        name: "/site-packages/" + name.replace(".", "/") + ".py"
                        for name in runner.load(
                            ROOT / "tests/support/ppu_ci.py"
                        ).RUNTIME_MODULES
                        | {"triton"}
                    },
                    "plugin": "/tmp/isolated/tests/support/ppu_ci.py",
                    "conftest": "/tmp/isolated/tests/conftest.py",
                },
            },
        )
        (directory / "nodes/sample.json").write_text(json.dumps(report))
        (directory / "junit/sample.xml").write_text(
            '<testsuites><testsuite><testcase classname="tests.e2e.test_sample" name="test_ok"/></testsuite></testsuites>'
        )
        (directory / "logs/sample.log").write_text("pytest output")
    return config, raw, dirs


def test_summary_requires_all_groups(runner, evidence):
    config, raw, dirs = evidence
    runner.validate_results(config, raw, dirs, "123", "1")
    for broken in (dirs[:1], dirs + dirs[:1]):
        with pytest.raises(ValueError):
            runner.validate_results(config, raw, broken, "123", "1")


@pytest.mark.parametrize(
    "name,mutation",
    [
        ("summary.json", lambda s: s.update(run_attempt="2")),
        ("summary.json", lambda s: s.update(status="failure")),
        ("summary.json", lambda s: s.update(board="ppu15")),
        ("effective-selection.json", lambda s: s["groups"][0]["files"].clear()),
        (
            "effective-selection.json",
            lambda s: s["groups"].append(copy.deepcopy(s["groups"][0])),
        ),
        ("timings.json", lambda s: s["files"].clear()),
        ("nodes/sample.json", lambda s: s["nodes"].clear()),
        ("environment.json", lambda s: s.update(runtime_image="wrong")),
        ("wheel-manifest.json", lambda s: s["commits"].update(vllm="e" * 40)),
    ],
)
def test_incomplete_or_stale_group_rejected(runner, evidence, name, mutation):
    config, raw, dirs = evidence
    path = dirs[0] / name
    document = json.loads(path.read_bytes())
    mutation(document)
    path.write_text(json.dumps(document))
    with pytest.raises((ValueError, KeyError)):
        runner.validate_results(config, raw, dirs, "123", "1")


def test_summary_cli_rejects_extra_partial_artifact(
    runner, evidence, tmp_path, monkeypatch
):
    config, raw, _ = evidence
    orphan = tmp_path / "unknown-artifact"
    orphan.mkdir()
    (orphan / "build-manifest.txt").write_text("only diagnostics")
    monkeypatch.setattr(
        runner, "read_inputs", lambda env: (raw, None, config, None, None)
    )
    monkeypatch.setenv("CI_RUN_ID", "123")
    monkeypatch.setenv("CI_RUN_ATTEMPT", "1")
    monkeypatch.setattr(
        runner.sys, "argv", ["runner", "summary", "--results", str(tmp_path)]
    )
    with pytest.raises((ValueError, OSError)):
        runner.main()


@pytest.mark.parametrize(
    "filename", sorted(p.name for p in (ROOT / ".github/workflows").glob("*.y*ml"))
)
def test_device_workflows_have_no_chinese_text(filename):
    text = (ROOT / ".github/workflows" / filename).read_text()
    for line_number, line in enumerate(text.splitlines(), start=1):
        assert not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", line), (
            f"{filename}:{line_number}: translate workflow text to English: {line}"
        )


def test_ops_are_not_part_of_pr_gate():
    pipeline = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-build-and-test.yaml").read_text()
    )["jobs"]
    assert pipeline["gate"]["needs"] == [
        "runtime-image",
        "build",
        "pin-unit-tests",
        "model-tests",
        "recipe-sanity",
        "upstream-reuse",
    ]
    assert not any("ops-" in job_id for job_id in pipeline)
    assert pipeline["build"]["needs"] == "runtime-image"


@pytest.mark.parametrize(
    "owner,run_id,attempt",
    [
        ("t-head", "12345678901", "1"),
        ("t-head", "9" * 19, "9"),
        ("Long_Organization_Name_123", "9" * 13, "9"),
    ],
)
def test_scheduler_names_retain_unique_group_suffix(runner, owner, run_id, attempt):
    groups = [{"group_id": "ppu10-0"}, {"group_id": "ppu15-0"}]
    names = runner.scheduler_names(groups, owner, run_id, attempt)
    normalized_owner = "t-head" if owner == "t-head" else "long-organization-na"
    assert names == [
        f"ppu-{normalized_owner}-{run_id}-{attempt}-ops-{g['group_id']}" for g in groups
    ]
    assert len(set(names)) == 2
    assert all(len(name) <= 52 for name in names)


def test_prepare_rejects_scheduler_name_truncation_before_nas(
    runner, evidence, monkeypatch
):
    config, raw, _ = evidence
    monkeypatch.setattr(
        runner, "read_inputs", lambda env: (raw, None, config, None, None)
    )
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "t-head")
    monkeypatch.setenv("CI_RUN_ID", "9" * 40)
    monkeypatch.setenv("CI_RUN_ATTEMPT", "1")
    monkeypatch.setenv("DEVICE_GROUP_ID", "ppu10-0")
    monkeypatch.setattr(runner.sys, "argv", ["runner", "prepare"])

    def unexpected_nas(_):
        pytest.fail("Invalid job names must not prepare NAS or dispatch devices")

    monkeypatch.setattr(runner, "require_nas", unexpected_nas)
    with pytest.raises(ValueError, match="job name"):
        runner.main()
