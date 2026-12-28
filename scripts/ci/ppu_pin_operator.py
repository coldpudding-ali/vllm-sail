# SPDX-License-Identifier: Apache-2.0
"""Run installed-package PPU operator tests and validate evidence on CPU; load device dependencies only in isolated subprocesses."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.support.ppu_ci import require, validate_node_report


def copy_test_tree(repo, isolated):
    repo, isolated = Path(repo).resolve(), Path(isolated).resolve()
    require(
        not isolated.is_relative_to(repo),
        "Isolated test tree must be outside the checkout",
    )
    for path in (repo / "tests").rglob("*"):
        require(not path.is_symlink(), "Test tree must not contain symbolic links")
    shutil.copytree(
        repo / "tests",
        isolated / "tests",
        ignore=shutil.ignore_patterns("ut", "__pycache__", "*.pyc"),
    )
    shutil.copyfile(repo / "pyproject.toml", isolated / "pyproject.toml")


def clean_environment(environment, repo, isolated):
    env = {
        k: v
        for k, v in environment.items()
        if k
        not in {
            "PYTHONPATH",
            "PYTEST_ADDOPTS",
            "VLLM_VERSION",
            "VLLM_VERSION_OVERRIDE",
            "VLLM_PPU_USE_PLA",
            "VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT",
            "VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT",
            "VLLM_SOURCE_ROOT",
            "VLLM_USE_PRECOMPILED",
            "VLLM_USE_PRECOMPILED_RUST",
            "VLLM_PRECOMPILED_WHEEL_LOCATION",
            "PYTHONSTARTUP",
            "PYTHONHOME",
        }
        and not k.startswith("SETUPTOOLS_SCM_PRETEND_VERSION")
    }
    expected_vllm = str(environment.get("EXPECTED_VLLM_COMMIT", "")).strip()
    verified_file = Path(repo) / ".github" / "vllm-main-verified.commit"
    if (
        len(expected_vllm) == 40
        and all(ch in "0123456789abcdef" for ch in expected_vllm)
        and verified_file.is_file()
        and expected_vllm != verified_file.read_text(encoding="utf-8").strip()
    ):
        env["VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT"] = expected_vllm
    env.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        VLLM_SAIL_USE_PLA="1",
        VLLM_PLUGINS="ppu",
        VLLM_USE_RUST_FRONTEND="0",
        VLLM_USE_RUST_BENCH="0",
        PPU_CI_CHECKOUT=str(Path(repo).resolve()),
        PPU_CI_ISOLATED_ROOT=str(Path(isolated).resolve()),
    )
    return env


def validate_file_evidence(directory, entry, board):
    directory = Path(directory)
    node_path = directory / "nodes" / (entry["id"] + ".json")
    report = json.loads(node_path.read_bytes())
    validate_node_report(report, entry, board)
    log = directory / "logs" / (entry["id"] + ".log")
    require(log.is_file() and log.stat().st_size > 0, "Missing test file log")
    try:
        tree = ET.parse(directory / "junit" / (entry["id"] + ".xml"))
    except (ET.ParseError, LookupError) as error:
        raise ValueError("Malformed JUnit XML") from error
    cases = tree.findall(".//testcase")
    require(
        not any(tree.findall(".//" + tag) for tag in ("failure", "error", "skipped")),
        "JUnit contains failures, errors, or skips",
    )
    actual = [(case.get("classname"), case.get("name")) for case in cases]
    expected = []
    for node in report["applicable"]:
        parts = node.split("::")
        expected.append(
            (".".join([parts[0][:-3].replace("/", "."), *parts[1:-1]]), parts[-1])
        )
    require(sorted(actual) == sorted(expected), "JUnit node coverage mismatch")
    return report


def run_files(
    entries, board, config_path, isolated, output, env, *, clock=time.monotonic
):
    results = []
    for kind in ("logs", "nodes", "junit"):
        (output / kind).mkdir(exist_ok=True)
    for entry in entries:
        started = clock()
        test_id = entry["id"]
        log_path = output / "logs" / (test_id + ".log")
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(isolated / "pyproject.toml"),
            "-p",
            "tests.support.ppu_ci",
            entry["test"],
            "-q",
            "-rs",
            "--ppu-ci-config",
            str(config_path),
            "--ppu-ci-board",
            board,
            "--ppu-ci-report",
            str(output / "nodes" / (test_id + ".json")),
            "--junitxml",
            str(output / "junit" / (test_id + ".xml")),
        ]
        outcome = "failure"
        with log_path.open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(
                    command,
                    cwd=isolated,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                require(result.returncode == 0, f"pytest exit={result.returncode}")
                log.flush()
                validate_file_evidence(output, entry, board)
                outcome = "success"
            except (OSError, ValueError, KeyError, TypeError) as error:
                log.write(f"\nCI evidence validation failed: {error}\n")
        results.append(
            {
                "test_id": test_id,
                "file": entry["test"],
                "duration_seconds": clock() - started,
                "outcome": outcome,
            }
        )
    return results
