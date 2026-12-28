# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for collecting CPU and device tests together."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

from tests.support.runtime_coverage import has_runtime_importorskip

ROOT = Path(__file__).parents[2]
# The default-branch controller also classifies release PRs that still carry these tests.
_LEGACY_OPS_UT_FILES = {
    "tests/ut/test_ppu_ops_pipeline.py",
    "tests/ut/test_ppu_ops_runner.py",
    "tests/ut/test_ppu_ops_select.py",
}


def validate_skip_ppu_ut_partition(
    *,
    root: Path,
    skip_files: set[str],
    skip_prefixes: tuple[str, ...],
    cpu_by_file: dict[str, int],
    pin_by_file: dict[str, int],
) -> None:
    """Enforce that PPU-skip UT entries only cover pure-CPU tests."""
    for rel, pin_count in sorted(pin_by_file.items()):
        if pin_count > 0 and (rel in skip_files or rel.startswith(skip_prefixes)):
            raise AssertionError(
                f"{rel} has {pin_count} pin-UT items and must not skip PPU"
            )
    ut_root = root / "tests" / "ut"
    prefix_py_files = (
        {
            p.relative_to(root).as_posix()
            for p in ut_root.rglob("*.py")
            if p.is_file() and p.relative_to(root).as_posix().startswith(skip_prefixes)
        }
        if ut_root.is_dir()
        else set()
    )
    checked_ut_files = sorted(
        {p for p in skip_files if p.startswith("tests/ut/")} | prefix_py_files
    )
    for rel in checked_ut_files:
        target = root / rel
        if not target.is_file():
            if rel in _LEGACY_OPS_UT_FILES:
                continue
            raise AssertionError(f"SKIP_PPU_FILES entry does not exist: {rel}")
        if cpu_by_file.get(rel, 0) <= 0:
            raise AssertionError(f"SKIP_PPU entry has no CPU UT items: {rel}")
        if pin_by_file.get(rel, 0) != 0:
            raise AssertionError(f"SKIP_PPU entry has pin-UT items: {rel}")
        tree = ast.parse(target.read_text(encoding="utf-8"))
        if has_runtime_importorskip(ast.walk(tree)):
            raise AssertionError(f"SKIP_PPU entry uses runtime importorskip: {rel}")


def test_same_basename_modules_collect_together(tmp_path: Path) -> None:
    files = []
    for tier in ("ut", "e2e"):
        path = tmp_path / tier / "test_shared_name.py"
        path.parent.mkdir()
        path.write_text(
            "from pathlib import Path\n\n"
            f"def test_origin():\n    assert Path(__file__).parent.name == {tier!r}\n",
            encoding="utf-8",
        )
        files.append(str(path))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "-q",
            *files,
        ],
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_ut_partition_is_disjoint_complete_and_source_marked() -> None:
    code = """
import re
import shlex
from pathlib import Path
import pytest
import yaml
from _pytest.mark.expression import Expression
from tests.support.runtime_coverage import PIN_MARKS

workflow = yaml.safe_load(Path(".github/workflows/ut.yaml").read_text())
command = next(
    shlex.split(step["run"])
    for step in workflow["jobs"]["cpu-unit-tests"]["steps"]
    if "pytest" in step.get("run", "")
)
cpu = Expression.compile(command[command.index("-m", 3) + 1])
pin_script = Path("scripts/ci/ppu_pin_ut.sh").read_text()
pin_selector = re.search(r'^\\s+-m "([^"]+)"', pin_script, re.M).group(1)
assert set(pin_selector.split(" or ")) == PIN_MARKS, pin_selector
pin = Expression.compile(pin_selector)

class UTPartition:
    def pytest_collection_modifyitems(self, items):
        missing = [
            item.nodeid for item in items
            if "upstream_source_root" in item.fixturenames
            and not item.get_closest_marker("upstream_source")
        ]
        if missing:
            raise pytest.UsageError("Missing upstream_source markers: " + ", ".join(missing))
        cpu_ids = set()
        pin_ids = set()
        cpu_by_file = {}
        pin_by_file = {}
        for item in items:
            rel = Path(item.fspath).resolve().relative_to(Path.cwd().resolve()).as_posix()
            if cpu.evaluate(lambda mark: mark in item.keywords):
                cpu_ids.add(item.nodeid)
                cpu_by_file[rel] = cpu_by_file.get(rel, 0) + 1
            if pin.evaluate(lambda mark: mark in item.keywords):
                pin_ids.add(item.nodeid)
                pin_by_file[rel] = pin_by_file.get(rel, 0) + 1
        all_ids = {item.nodeid for item in items}
        assert not cpu_ids & pin_ids, sorted(cpu_ids & pin_ids)
        assert cpu_ids | pin_ids == all_ids, sorted(all_ids - cpu_ids - pin_ids)
        from scripts.ci import ppu_ci_command
        from tests.ut.test_pytest_collection import validate_skip_ppu_ut_partition
        validate_skip_ppu_ut_partition(
            root=Path.cwd().resolve(),
            skip_files=ppu_ci_command.SKIP_PPU_FILES,
            skip_prefixes=ppu_ci_command.SKIP_PPU_PREFIXES,
            cpu_by_file=cpu_by_file,
            pin_by_file=pin_by_file,
        )
        print(f"UT partition: CPU={len(cpu_ids)}, pin={len(pin_ids)}, overlap=0")

raise SystemExit(pytest.main(
    ["tests/ut", "--collect-only", "-qq", "-p", "no:cacheprovider", "-s"],
    plugins=[UTPartition()],
))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UT partition:" in result.stdout


def test_skip_ppu_ut_guard_rejects_pin_marked_or_runtime_skipped_files(
    tmp_path: Path,
) -> None:
    import pytest

    ok_file = tmp_path / "tests" / "ut" / "test_ok.py"
    ok_file.parent.mkdir(parents=True)
    ok_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    validate_skip_ppu_ut_partition(
        root=tmp_path,
        skip_files={"tests/ut/test_ok.py"},
        skip_prefixes=("tests/ut/fixtures/",),
        cpu_by_file={"tests/ut/test_ok.py": 1},
        pin_by_file={},
    )

    with pytest.raises(AssertionError, match="pin-UT items"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={"tests/ut/test_ok.py"},
            skip_prefixes=(),
            cpu_by_file={"tests/ut/test_ok.py": 1},
            pin_by_file={"tests/ut/test_ok.py": 1},
        )

    with pytest.raises(AssertionError, match="must not skip PPU"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files=set(),
            skip_prefixes=("tests/ut/fixtures/",),
            cpu_by_file={},
            pin_by_file={"tests/ut/fixtures/test_pin.py": 1},
        )

    with pytest.raises(AssertionError, match="does not exist"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={"tests/ut/test_missing.py"},
            skip_prefixes=(),
            cpu_by_file={},
            pin_by_file={},
        )

    with pytest.raises(AssertionError, match="no CPU UT items"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={"tests/ut/test_ok.py"},
            skip_prefixes=(),
            cpu_by_file={},
            pin_by_file={},
        )

    skip_file = tmp_path / "tests" / "ut" / "test_runtime_skip.py"
    skip_file.write_text(
        'import pytest\n\ndef test_rt():\n    pytest.importorskip("torch")\n',
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="runtime importorskip"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={"tests/ut/test_runtime_skip.py"},
            skip_prefixes=(),
            cpu_by_file={"tests/ut/test_runtime_skip.py": 1},
            pin_by_file={},
        )

    skip_kw_file = tmp_path / "tests" / "ut" / "test_runtime_kw_skip.py"
    skip_kw_file.write_text(
        'import pytest\n\ndef test_rt():\n    pytest.importorskip(modname="torch")\n',
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="runtime importorskip"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={"tests/ut/test_runtime_kw_skip.py"},
            skip_prefixes=(),
            cpu_by_file={"tests/ut/test_runtime_kw_skip.py": 1},
            pin_by_file={},
        )

    prefix_test = tmp_path / "tests" / "ut" / "fixtures" / "test_gdn_mtp_reference.py"
    prefix_test.parent.mkdir(parents=True, exist_ok=True)
    prefix_test.write_text(
        'import pytest\ntorch = pytest.importorskip("torch")\n',
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="no CPU UT items|runtime importorskip"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files=set(),
            skip_prefixes=("tests/ut/fixtures/",),
            cpu_by_file={},
            pin_by_file={},
        )
    with pytest.raises(AssertionError, match="runtime importorskip"):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files=set(),
            skip_prefixes=("tests/ut/fixtures/",),
            cpu_by_file={"tests/ut/fixtures/test_gdn_mtp_reference.py": 1},
            pin_by_file={},
        )
