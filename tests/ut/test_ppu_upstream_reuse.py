# SPDX-License-Identifier: Apache-2.0
"""Exercise the reuse gate without importing torch, vLLM, or a device plugin."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import ppu_upstream_reuse as reuse

K = "tests/upstream_reuse/modules/kv_cache.json"
P = "tests/upstream_reuse/modules/prefix_caching.json"
S = "tests/upstream_reuse/modules/spec_decode.json"
A = "tests/test_one.py"
B = "tests/test_two.py"
C = "tests/test_three.py"


def generate(root, name, cpu, ppu=(), important=True, **extra):
    path = root / reuse.MODULES / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(cpu=cpu, ppu=ppu, important=important, **extra)))
    return path


def ppu(*files, nodes=1, cards=1):
    return {"nodes": nodes, "cards_per_node": cards, "files": files}


@pytest.mark.parametrize(
    ("scope", "paths", "expected", "removed"),
    [
        ("pr", ["vllm_sail/platform.py"], ["spec_decode"], []),
        ("pr", [K, "setup.py"], ["kv_cache", "spec_decode"], []),
        ("pr", [K, "tests/upstream_reuse/README.md"], ["kv_cache", "spec_decode"], []),
        (
            "pr",
            [K, P, "scripts/ci/ppu_reuse_runner.py"],
            ["kv_cache", "prefix_caching", "spec_decode"],
            [],
        ),
        (
            "pr",
            [".github/workflows/_ppu-upstream-reuse.yaml"],
            ["kv_cache", "prefix_caching", "spec_decode"],
            [],
        ),
        (
            "pr",
            ["scripts/ci/ppu_image_stack.py"],
            ["kv_cache", "prefix_caching", "spec_decode"],
            [],
        ),
        (
            "pr",
            [".github/vllm-main-verified.commit"],
            ["kv_cache", "prefix_caching", "spec_decode"],
            [],
        ),
        (
            "pr",
            ["scripts/ci/ppu_reuse_pytest.py"],
            ["kv_cache", "prefix_caching", "spec_decode"],
            [],
        ),
        ("changed", [K], ["kv_cache"], []),
        ("changed", [P], ["prefix_caching"], []),
        ("changed", [S], ["spec_decode"], []),
        ("changed", [K, P], ["kv_cache", "prefix_caching"], []),
        ("changed", [K.replace("kv_cache", "old"), K], ["kv_cache"], ["old"]),
        ("changed", [K.replace("kv_cache", "old")], [], ["old"]),
        ("all", [], ["kv_cache", "prefix_caching", "spec_decode"], []),
    ],
)
def test_selection(scope, paths, expected, removed):
    modules = {
        "spec_decode": (True, []),
        "kv_cache": (False, []),
        "prefix_caching": (False, []),
    }
    assert reuse.selection(modules, scope, paths) == (expected, removed)


@pytest.mark.parametrize("changed", [[], [K, "setup.py"], ["non_module.json"]])
def test_bad_shortcut(changed):
    with pytest.raises(ValueError):
        reuse.selection({}, "changed", changed)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/tests/test_no.py",
        "tests/a/../test_no.py",
        "tests/**/test_*.py",
        "tests/test_a.py::test_case",
        "tests/a.py",
        "tests//test_a.py",
        "tests/test_a.py -k ok",
        2,
    ],
)
def test_whole_file_only(tmp_path, path):
    generate(tmp_path, "a", [path])
    with pytest.raises(ValueError, match="whole pytest"):
        reuse.load_modules(tmp_path, None)


def test_files_must_exist_and_be_unique(tmp_path):
    generate(tmp_path, "a", [A])
    with pytest.raises(ValueError, match="Missing"):
        reuse.load_modules(tmp_path, tmp_path)
    (tmp_path / A).symlink_to(tmp_path / reuse.MODULES / "a.json")
    with pytest.raises(ValueError, match="symlink"):
        reuse.load_modules(tmp_path, tmp_path)
    generate(tmp_path, "b", [], [ppu(A)])
    with pytest.raises(ValueError, match="Duplicate"):
        reuse.load_modules(tmp_path, None)


@pytest.mark.parametrize(
    "cpu,groups,extra",
    [
        ([], [], {}),
        ([A], [ppu(A)], {}),
        ([], [ppu(B, nodes=0)], {}),
        ([], [ppu(B, cards=True)], {}),
        ([], [ppu(B, cards=9)], {}),
        ([], [ppu()], {}),
        ([A], [], {"metadata": {B: {"seconds": 3}}}),
        ([A], [], {"metadata": {A: {"keywords": "only_one"}}}),
        ([A], [], {"metadata": {A: {"allowed_skips": {"": 1}}}}),
        ([A], [], {"metadata": {A: {"allowed_skips": {"Skipped": 1}}}}),
        ([A], [], {"metadata": {A: {"config_fixtures": ["../other"]}}}),
        ([A], [], {"important": False}),
    ],
)
def test_invalid_module(tmp_path, cpu, groups, extra):
    generate(tmp_path, "a", cpu, groups, **extra)
    with pytest.raises(ValueError):
        reuse.load_modules(tmp_path, None)


def test_lpt_and_resources(tmp_path):
    generate(
        tmp_path,
        "a",
        [A, B, C],
        [
            ppu("tests/test_gpu.py"),
            ppu("tests/test_multi.py", cards=4),
            ppu("tests/test_dist.py", nodes=2, cards=2),
        ],
        metadata={B: {"seconds": 5}, C: {"seconds": 3}},
    )
    modules = reuse.load_modules(tmp_path, None)
    plan = reuse.make_plan(modules, ["a"])
    assert plan == reuse.make_plan(modules, ["a"])
    shards = plan["shards"]
    assert [[f["path"] for f in s["files"]] for s in shards[:2]] == [[B], [C, A]]
    assert [(s["nodes"], s["cards_per_node"]) for s in shards[2:]] == [
        (1, 1),
        (1, 4),
        (2, 2),
    ]
    assert len({s["id"] for s in shards}) == 5


@pytest.fixture
def mini(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in (
        "EXPECTED_VLLM_COMMIT",
        "EXPECTED_SAIL_COMMIT",
        "TESTED_SAIL_COMMIT",
        "GITHUB_STEP_SUMMARY",
        "REUSE_CARDS",
    ):
        monkeypatch.delenv(key, raising=False)
    return ["--source", str(tmp_path), "--upstream", str(tmp_path)]


@pytest.fixture
def fake_ppu(mini, monkeypatch):
    """Stand-ins visible to the real child interpreter, never to the UT process."""
    prepare = reuse.runner.prepare_view
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "")

    def prepare_view(upstream, work):
        prepare(upstream, work)
        (work / "torch.py").write_text(
            """from contextlib import contextmanager
active = False
@contextmanager
def inference_mode():
    global active
    active = True
    try:
        yield
    finally:
        active = False
"""
        )
        for package in ("vllm", "vllm_sail"):
            (work / package).mkdir()
            (work / package / "__init__.py").touch()
        (work / "vllm_sail/patch.py").write_text(
            "def installed(): return ready\nready = False\n"
        )
        (work / "vllm/plugins.py").write_text(
            """import os, vllm_sail.patch
def load_general_plugins():
    assert os.environ["VLLM_PLUGINS"] == "ppu"
    missing = os.environ.get("MISSING")
    vllm_sail.patch.ready = missing != "patch"
    vllm_sail._REGISTRIES_APPLIED = missing != "registry"
    vllm_sail._MODELS_REGISTERED = missing != "models"
"""
        )
        (work / "vllm/distributed.py").write_text(
            "events = []\ndef cleanup_dist_env_and_memory(): events.append('clean')\n"
        )
        worker = work / "vllm/v1/worker"
        worker.mkdir(parents=True)
        (worker / "workspace.py").write_text(
            "from vllm.distributed import events\n"
            "def reset_workspace_manager(): events.append('reset')\n"
        )

    monkeypatch.setattr(reuse.runner, "prepare_view", prepare_view)


def test_real_pytest_workers_and_summary(mini):
    generate(Path.cwd(), "a", [A, B, C], metadata={A: {"allowed_skips": {"known": 1}}})
    Path(A).write_text(
        "import pytest, sys\ndef test_a(): sys.x = 1\ndef test_s(): pytest.skip('known')\n"
    )
    Path(B).write_text("import sys\ndef test_b(): assert not hasattr(sys, 'x')\n")
    Path(C).write_text("def test_c(): pass\n")
    reuse.main(["plan", *mini, "--github-output", "outputs"])
    assert "has_cpu=true" in Path("outputs").read_text()
    assert "has_ppu=false" in Path("outputs").read_text()
    reuse.main(["run", *mini, "--shard", "cpu", "--results", "data"])
    reuse.main(["summarize", "--results", "data"])
    module = reuse.read_json(Path("summary.json"))["modules"]["a"]
    assert (module["files"], module["passed"], module["skipped"]) == (3, 3, 1)
    assert len(list(Path("data").glob("*.xml"))) == 3
    assert reuse.read_json(Path("data/cpu-0-0-0.json"))["sail_loaded"] is False
    missing = Path("data/report-cpu-1.json")
    missing.unlink()
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["summarize", "--results", "data"])
    assert "Missing shard" in Path("summary.json").read_text()


@pytest.mark.parametrize(
    "code,expected",
    [
        ("def test_fail(): assert False", "failed"),
        ("def test_skip(): import pytest; pytest.skip('all')", "failed"),
        (
            "def test_fail(): import pytest; pytest.skip('unknown')\ndef test_ok(): pass",
            "failed",
        ),
        ("def test_abort(): import os; os.kill(os.getpid(), 9)", "crash"),
        ("def test_hang(): import time; time.sleep(30)", "timeout"),
        ("def test_collection_error(:", "failed"),
        ("# empty", "failed"),
    ],
)
def test_real_failure_and_continuation(mini, code, expected):
    generate(Path.cwd(), "a", [A, B])
    Path(A).write_text(code + "\n")
    Path(B).write_text("def test_ok(): pass\n")
    reuse.main(["plan", *mini, "--cpu-shards", "1"])
    deadline = "2" if expected == "timeout" else "30"
    with pytest.raises(SystemExit, match="1"):
        reuse.main(
            ["run", *mini, "--timeout", deadline, "--shard", "cpu", "--results", "data"]
        )
    rows = reuse.read_json(Path("data/report-cpu-0.json"))["files"]
    assert [r["status"] for r in rows] == [expected, "passed"]
    if expected == "timeout":
        assert "file timeout" in rows[0]["reason"]
    for row in rows:
        assert (Path("data") / row["log"]).is_file()
        assert (Path("data") / row["junit"][0]).is_file()
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["summarize", "--results", "data"])


def test_distributed_receipts_match_plan(mini):
    generate(Path.cwd(), "a", [], [ppu(A, nodes=2, cards=2)])
    Path(A).write_text("def test_it(): pass\n")
    reuse.main(["plan", *mini])
    plan = reuse.read_json(Path("plan.json"))
    rank = dict(passed=1, failed=0, skips={}, errors=0, collected=1, deselected=0)
    row = dict(
        path=A,
        ranks=[dict(rank, rank=i, sail_loaded=True) for i in range(4)],
        status="passed",
        exit_code=0,
        seconds=5,
    )
    report = dict(
        id="ppu-0",
        plan_id=reuse.fingerprint(plan),
        files=[row],
        dispatched=10,
        runtime_started=13,
        started=15,
        finished=20,
        nodes=2,
        cards_per_node=2,
    )
    path = Path("report-ppu-0.json")

    def check():
        path.write_text(json.dumps(report))
        return reuse.summarize(plan, Path.cwd())

    assert check()["modules"]["a"]["passed"] == 1
    assert check()["resources"]["ppu-0"]["queue_s"] == 3
    remote = row["ranks"][-1]
    remote.pop("sail_loaded")
    assert "SAIL plugin" in check()["errors"][0]
    for value in (False, 1):
        remote["sail_loaded"] = value
        assert "SAIL plugin" in check()["errors"][0]
    remote["sail_loaded"] = True
    report.update(planned=2, runner_started=5)
    Path("cluster-hours.txt").write_text("0.023")
    usage = check()["resources"]["ppu-0"]
    assert usage["queue_s"] == 6
    assert usage["prepare_s"] == 7
    assert usage["occupied_card_hours"] == 0.023
    report["cards_per_node"] = 1
    with pytest.raises(ValueError, match="Resource mismatch"):
        check()
    report["cards_per_node"] = 2
    row["ranks"].pop()
    assert "Missing rank" in check()["errors"][0]
    row["ranks"].append(dict(rank, rank=2))
    assert "duplicate" in check()["errors"][0]
    row["ranks"][-1] = dict(rank, rank=3, passed=0, skipped=1, sail_loaded=True)
    assert check()["errors"]
    report["files"].append(row)
    with pytest.raises(ValueError, match="duplicate file"):
        check()
    report["plan_id"] = "outdated"
    with pytest.raises(ValueError, match="stale shard"):
        check()


def test_only_deletions_are_allowed_to_have_no_jobs(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="No upstream"):
        reuse.make_plan({}, [])
    plan = reuse.make_plan({}, [], ["retired"])
    report = reuse.summarize(plan, tmp_path)
    assert report == {
        "modules": {},
        "removed": ["retired"],
        "errors": [],
        "resources": {},
    }
    monkeypatch.chdir(tmp_path)
    Path("plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(reuse.time, "time", lambda: 3705)
    reuse.main(
        "summarize --results . --ready-epoch 100 --budget 1800 "
        "--run-attempt 2 --attempt-start 3700".split()
    )
    assert reuse.read_json(Path("summary.json"))["budget_elapsed_s"] == 0
    with pytest.raises(SystemExit, match="1"):
        reuse.main("summarize --results . --ready-epoch 3706 --budget 1800".split())
    assert "Wheel readiness in the future" in Path("summary.json").read_text()


def test_local_module_matching_resource_shape_and_junit_evidence(mini, monkeypatch):
    generate(Path.cwd(), "example", [A], [ppu(B, cards=2)])
    Path(A).write_text("def test_works(): pass\n")
    Path(B).write_text("def test_other_device(): assert False\n")
    monkeypatch.setenv("TESTED_SAIL_COMMIT", "a" * 40)
    cli = ["run", *mini, "--module", "example", "--results", "data"]
    monkeypatch.setenv("REUSE_CARDS", "1")
    with pytest.raises(SystemExit, match="2"):
        reuse.main(cli)
    monkeypatch.setenv("REUSE_CARDS", "0")
    reuse.main(cli)
    check = ["summarize", "--plan", "data/local-plan.json", "--results", "data"]
    reuse.main(check)
    assert reuse.read_json(Path("summary.json"))["modules"]["example"]["passed"] == 1
    next(Path("data").glob("*.xml")).unlink()
    with pytest.raises(SystemExit, match="1"):
        reuse.main(check)


def test_wrong_device_or_commit_stops_before_launch(mini, monkeypatch):
    generate(Path.cwd(), "a", [], [ppu(A, cards=2)])
    Path(A).write_text("def test_pass(): pass\n")
    reuse.main(["plan", *mini])
    run = ["run", *mini, "--shard", "ppu-0", "--results", "data"]
    for key, value in [
        ("REUSE_CARDS", "1"),
        ("EXPECTED_VLLM_COMMIT", "1" * 40),
        ("EXPECTED_SAIL_COMMIT", "2" * 40),
        ("TESTED_SAIL_COMMIT", "3" * 40),
    ]:
        with monkeypatch.context() as ctx:
            ctx.setenv(key, value)
            with pytest.raises(SystemExit, match="2"):
                reuse.main(run)
    assert not Path("data").exists()


def test_failed_peer_interrupts_a_blocked_launcher(tmp_path):
    with pytest.raises(ChildProcessError, match="Another node failed"):
        reuse.runner._launch(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            os.environ.copy(),
            tmp_path,
            tmp_path / "worker.log",
            10,
            lambda: True,
        )


def test_two_card_cache_gate_rejects_lost_small_head_and_fp8_cases():
    module = json.loads((Path(__file__).parents[2] / K).read_text())
    file = module["metadata"]["tests/kernels/attention/test_cache.py"]
    # Missing collection changes both counts without causing a skip.
    qualified = 1365 + 32 + 6  # Previous passes, small heads, FP8 codes.
    counters = dict(
        sail_loaded=True,
        passed=qualified,
        collected=qualified,
        failed=0,
        errors=0,
        deselected=0,
        skips={},
    )
    reuse.runner.validate_counts(file, counters, cards=2)
    for missing in (1, 38):
        reduced = dict(
            counters, passed=qualified - missing, collected=qualified - missing
        )
        with pytest.raises(ValueError, match="Insufficient passes"):
            reuse.runner.validate_counts(file, reduced, cards=2)


@pytest.mark.parametrize("count,reason", [(2, "known"), (1, "not reviewed")])
def test_allowed_skips_are_reason_and_count_limited(count, reason):
    file = {"allowed_skips": {"known": 1}}
    counters = dict(
        collected=count + 1,
        passed=1,
        failed=0,
        errors=0,
        deselected=0,
        skips={reason: count},
    )
    with pytest.raises(ValueError, match="Unexpected skip"):
        reuse.runner.validate_counts(file, counters, cards=0)


@pytest.mark.parametrize("cleanup", [0, 1])
def test_shard_budget_starts_after_setup_and_does_not_reset(mini, monkeypatch, cleanup):
    generate(Path.cwd(), "a", [A, B, C])
    for path in (A, B, C):
        Path(path).touch()
    reuse.main(["plan", *mini, "--cpu-shards", "1"])
    elapsed = 0
    limits = []

    def prepare(*args):
        nonlocal elapsed
        elapsed += 2100

    def execute(file, work, dest, source, shard, timeout, *args):
        nonlocal elapsed
        limits.append(timeout)
        elapsed += min(timeout, 500)
        if len(limits) == len(shard["files"]):
            elapsed += cleanup
        return {"status": "passed", "path": file["path"]}

    clock = SimpleNamespace(time=lambda: 100 + elapsed, monotonic=lambda: elapsed)
    monkeypatch.setattr(reuse.runner, "time", clock)
    monkeypatch.setattr(reuse.runner, "prepare_view", prepare)
    monkeypatch.setattr(reuse.runner, "run_file", execute)
    cmd = ["run", *mini, "--shard", "cpu", "--results", "data", "--budget", "1200"]
    if cleanup:
        with pytest.raises(SystemExit, match="1"):
            reuse.main(cmd)
    else:
        reuse.main(cmd)
    report = reuse.read_json(Path("data/report-cpu-0.json"))
    assert report["started"] == 2200
    assert report["finished"] == 3400 + cleanup
    assert report["files"][-1]["status"] == ("timeout" if cleanup else "passed")
    assert limits == [600, 600, 200]


def test_shard_timeout_stops_pytest_and_prevents_next_file(mini):
    generate(Path.cwd(), "a", [A, B])
    Path(A).write_text("def test_hang(): import time; time.sleep(30)\n")
    Path(B).write_text("def test_later(): pass\n")
    reuse.main(["plan", *mini, "--cpu-shards", "1"])
    with pytest.raises(SystemExit, match="2"):
        reuse.main(
            ["run", *mini, "--shard", "cpu", "--results", "data", "--budget", "2"]
        )
    (row,) = reuse.read_json(Path("data/report-cpu-0.json"))["files"]
    assert row["status"] == "timeout"
    assert "shard budget" in row["reason"]
    assert not Path("data/cpu-0-1.log").exists()


def test_pr_budget_excludes_wait_setup_and_summary(mini, monkeypatch):
    generate(Path.cwd(), "a", [A])
    Path(A).write_text("def test_ok(): pass\n")
    reuse.main(["plan", *mini])
    reuse.main(["run", *mini, "--shard", "cpu", "--results", "data"])
    args = ["summarize", "--results", "data", "--ready-epoch", "1", "--budget", "1800"]
    path = Path("data/report-cpu-0.json")
    report = reuse.read_json(path)
    report.update(dispatched=10, runtime_started=2500, started=2600, finished=4400)
    path.write_text(json.dumps(report))
    monkeypatch.setattr(reuse.time, "time", lambda: 4700)
    reuse.main(args)
    summary = reuse.read_json(Path("summary.json"))
    assert summary["budget_elapsed_s"] == 1800
    assert summary["elapsed_s"] == 4699
    assert summary["summary_s"] == 300
    assert summary["resources"]["cpu-0"]["queue_s"] == 2490
    for end, error in (
        (4401, "exceeded"),
        (2599, "invalid test interval"),
        (4701, "future"),
    ):
        path.write_text(json.dumps(dict(report, finished=end)))
        with pytest.raises(SystemExit, match="1"):
            reuse.main(args)
        assert error in Path("summary.json").read_text()


def test_retry_budget_excludes_wait_between_attempts(mini, fake_ppu, monkeypatch):
    generate(Path.cwd(), "a", [A], [ppu(B)])
    for path in (A, B):
        Path(path).write_text("def test_ok(): pass\n")
    reuse.main(["plan", *mini])
    args = [
        "summarize",
        "--results",
        "data",
        "--ready-epoch",
        "100",
        "--budget",
        "1800",
    ]

    def shard(name, attempt, start, finished, *, wait=100):
        folder = Path("data", name)
        if not folder.exists():
            reuse.main(["run", *mini, "--shard", name, "--results", str(folder)])
        report = folder / f"report-{name}.json"
        info = reuse.read_json(report)
        info.update(
            planned=150,
            dispatched=150,
            runtime_started=start + wait,
            started=start + wait + 20,
            finished=finished,
        )
        report.write_text(json.dumps(info))
        (folder / "attempt.json").write_text(
            json.dumps({"attempt": attempt, "budget_start": start})
        )

    def check(attempt, now, ok, *, attempt_start=None):
        monkeypatch.setattr(reuse.time, "time", lambda: now)
        cmd = [*args, "--run-attempt", str(attempt)]
        if attempt_start is not None:
            cmd.extend(["--attempt-start", str(attempt_start)])
        if ok:
            reuse.main(cmd)
        else:
            with pytest.raises(SystemExit, match="1"):
                reuse.main(cmd)
        return reuse.read_json(Path("summary.json"))

    shard("cpu-0", 1, 100, 950)
    # The PPU can start after the entire CPU test window and still get 1800s.
    shard("ppu-1", 1, 100, 3920, wait=2000)
    assert check(1, 4100, True)["budget_elapsed_s"] == 1800
    retry = check(2, 4705, True, attempt_start=4700)
    assert retry["wheel_to_tests_s"] == {"CPU": 850, "PPU": 3820}
    assert retry["elapsed_s"] == 4605
    assert retry["summary_s"] == 5
    assert retry["budget_elapsed_s"] == 1800
    for invalid in (None, 3919, 4706):
        failure = check(2, 4705, False, attempt_start=invalid)
        assert "retry start" in failure["errors"][0]

    # Rerun only the PPU. The inherited CPU shard took the longest (730s).
    shard("ppu-1", 2, 4700, 5000)
    retry = check(2, 5060, True, attempt_start=4700)
    assert retry["elapsed_s"] == 4960
    assert retry["budget_elapsed_s"] == 730
    assert retry["wheel_to_tests_s"] == {"CPU": 850, "PPU": 4900}
    assert retry["resources"]["ppu-1"]["queue_s"] == 100
    retry = check(3, 9050, True, attempt_start=9000)
    assert retry["summary_s"] == 50
    assert retry["budget_elapsed_s"] == 730

    # A newer execution cannot rescue a shard that exceeded its own budget.
    shard("cpu-0", 1, 100, 2021)
    assert "cpu-0" in check(2, 5060, False)["errors"][0]
    assert "cpu-0" in check(3, 9050, False, attempt_start=9000)["errors"][0]
    shard("cpu-0", 1, 100, 950)
    shard("ppu-1", 3, 4900, 5050)
    assert "ppu-1" in check(2, 5060, False)["errors"][0]
    Path("data/ppu-1/attempt.json").unlink()
    assert "ppu-1" in check(2, 5060, False)["errors"][0]


def test_checked_in_inventory_selection_on_bare_cpu():
    modules = reuse.load_modules(reuse.ROOT, None)
    paths = list((reuse.ROOT / reuse.MODULES).glob("*.json"))
    important = {p.stem for p in paths if reuse.read_json(p)["important"]}
    code = "vllm_sail/platform.py"
    assert important
    assert reuse.selection(modules, "pr", [code]) == (sorted(important), [])
    assert reuse.selection(modules, "all", []) == (sorted(p.stem for p in paths), [])
    for launcher in (
        "scripts/ci/ppu_k8s_recipe_collect.py",
        "scripts/ci/ppu_ci_images.py",
        "scripts/ci/ppu_build_image.json",
        "scripts/ci/ppu_ci_images.json",
        "scripts/ci/ppu_recipe_default_image.lock.json",
        "scripts/ci/ppu_pr_image.py",
    ):
        assert reuse.selection(modules, "pr", [launcher]) == (sorted(modules), [])

    for path in paths:
        change = path.relative_to(reuse.ROOT).as_posix()
        assert reuse.selection(modules, "changed", [change]) == ([path.stem], [])
        expected = sorted(important | {path.stem})
        assert reuse.selection(modules, "pr", [code, change]) == (expected, [])


def test_distributed_gather_includes_remote_xml_counts_and_logs(tmp_path):
    class Store(dict):
        set = dict.__setitem__
        delete_key = dict.__delitem__

    worker, primary = tmp_path / "worker", tmp_path / "primary"
    worker.mkdir()
    primary.mkdir()
    store = Store()
    (worker / "ppu-0-0.log").write_text("a" * 150000 + "failure")
    for rank in [2, 3]:
        for ext in ["json", "xml"]:
            (worker / f"ppu-0-0-{rank}.{ext}").write_text(f"rank {rank}")
    gather = reuse.runner._transfer_evidence
    gather(store, worker / "ppu-0-0", 1, 2, send=True)
    name = gather(store, primary / "ppu-0-0", 1, 2, send=False)
    assert not store
    assert (primary / name).read_text().endswith("failure")
    assert (primary / name).stat().st_size == 128 * 1024
    assert (primary / "ppu-0-0-2.json").read_text() == "rank 2"
    assert (primary / "ppu-0-0-3.xml").read_text() == "rank 3"


@pytest.mark.parametrize("cards", [0, 2])
def test_gate_checks_device_and_wheel_identity(tmp_path, cards):
    plan = dict(source_sha="a" * 40, wheel_source_sha="b" * 40, upstream_sha="c" * 40)
    shard = dict(id="example", cards_per_node=cards)
    identity = dict(
        tested_sha=plan["source_sha"],
        wheel_source_sha=plan["wheel_source_sha"],
        upstream_sha=plan["upstream_sha"],
        device_count=cards,
        is_ppu=bool(cards),
        cuda_available=bool(cards),
        devices=[dict(name="ZW-M890P", capability=[8, 9])] * cards,
    )
    path = tmp_path / "runtime-identity.json"
    with pytest.raises(ValueError, match="Missing"):
        reuse.verify_identity(plan, shard, tmp_path)
    path.write_text(json.dumps(identity))
    reuse.verify_identity(plan, shard, tmp_path)
    for changed in [
        dict(tested_sha=plan["wheel_source_sha"]),
        dict(wheel_source_sha=plan["source_sha"]),
        dict(upstream_sha=plan["source_sha"]),
        dict(device_count=1),
        dict(is_ppu=not bool(cards)),
        dict(cuda_available=not bool(cards)),
        dict(devices=[dict(name="other", capability=[8, 9])] * max(cards, 1)),
    ]:
        path.write_text(json.dumps({**identity, **changed}))
        with pytest.raises(ValueError, match="identity mismatch"):
            reuse.verify_identity(plan, shard, tmp_path)


def test_changed_only_plan_rechecks_even_unchanged_manifests(mini):
    generate(Path.cwd(), "spec_decode", [A])
    cache = generate(Path.cwd(), "kv_cache", [B], important=False)
    for path in [A, B]:
        Path(path).touch()

    def plan(changed):
        reuse.main(
            ["plan", *mini, "--scope", "changed", "--changes", json.dumps(changed)]
        )
        return reuse.read_json(Path("plan.json"))

    assert plan([K])["modules"] == ["kv_cache"]
    cache.rename(P)
    renamed = plan([K, P])
    assert renamed["modules"] == ["prefix_caching"]
    assert renamed["removed"] == ["kv_cache"]
    Path(P).unlink()
    deleted = plan([P])
    assert not deleted["modules"] and not deleted["shards"]
    assert deleted["removed"] == ["prefix_caching"]
    Path(A).unlink()
    with pytest.raises(SystemExit, match="2"):
        plan([P])


def test_duplicate_json_keys_do_not_overwrite_the_inventory(tmp_path):
    path = generate(tmp_path, "example", [A])
    path.write_text('{"important":true,"cpu":[],"cpu":["tests/test_a.py"],"ppu":[]}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        reuse.load_modules(tmp_path, None)


def test_timeout_stops_descendants_in_the_same_process_group(tmp_path):
    child = """
import signal, time
from pathlib import Path
def stopped(*args):
    Path('stopped').touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stopped)
Path("ready").touch()
time.sleep(10)
"""
    parent = f"""
import subprocess, sys
subprocess.run([sys.executable,"-c",{child!r}])
"""
    with pytest.raises(subprocess.TimeoutExpired):
        reuse.runner._launch(
            [sys.executable, "-c", parent],
            os.environ.copy(),
            tmp_path,
            tmp_path / "process.log",
            3,
        )
    assert (tmp_path / "ready").is_file()
    assert (tmp_path / "stopped").is_file()


def test_expired_global_budget_does_not_start_a_test(mini):
    generate(Path.cwd(), "example", [A])
    Path(A).write_text("def test_ok(): pass\n")
    reuse.main(["plan", *mini])
    with pytest.raises(SystemExit, match="2"):
        reuse.main(
            ["run", *mini, "--shard", "cpu", "--results", "data", "--deadline", "1"]
        )
    assert not list(Path("data").glob("*.log"))
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["summarize", "--results", "data"])


def test_offline_directory_is_scoped_to_one_file(mini):
    repo = "example/weights-free"
    fixture = Path("tests/upstream_reuse/config_fixtures") / repo
    fixture.mkdir(parents=True)
    (fixture / "config.json").write_text('{"model_type":"fixture"}')
    generate(Path.cwd(), "a", [A, B], metadata={A: {"config_fixtures": [repo]}})
    Path(A).write_text(
        "import json, os, pathlib\ndef test_config():\n"
        "  local = pathlib.Path('example/weights-free/config.json')\n"
        "  assert json.loads(local.read_text())['model_type']=='fixture'\n"
        "  assert 'example/weights-free' in json.loads(pathlib.Path(os.environ['VLLM_MODEL_REDIRECT_PATH']).read_text())\n"
    )
    Path(B).write_text(
        "import os, pathlib\ndef test_no_config():\n"
        "  assert not pathlib.Path('example/weights-free').exists()\n"
        "  assert 'VLLM_MODEL_REDIRECT_PATH' not in os.environ\n"
    )
    reuse.main(["plan", *mini, "--cpu-shards", "1"])
    reuse.main(["run", *mini, "--shard", "cpu", "--results", "data"])
    reuse.main(["summarize", "--results", "data"])
    assert reuse.read_json(Path("summary.json"))["modules"]["a"]["passed"] == 2


def test_unnamed_skips_are_scoped_to_reviewed_source_location(mini):
    Path(A).parent.mkdir()
    Path(A).write_text(
        "import pytest\ndef test_ok(): pass\ndef test_reason(): pytest.skip()\n"
    )
    generate(
        Path.cwd(), "a", [A], metadata={A: {"allowed_skips": {f"{A}:3: Skipped": 1}}}
    )
    reuse.main(["plan", *mini])
    reuse.main(["run", *mini, "--shard", "cpu", "--results", "valid"])
    reuse.main(["summarize", "--results", "valid"])
    Path(A).write_text("\n" + Path(A).read_text())
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["run", *mini, "--shard", "cpu", "--results", "unexpected"])


def test_module_skip_preserves_junit_counts_and_fails_the_gate(mini):
    generate(Path.cwd(), "a", [A])
    Path(A).write_text(
        "import pytest\npytest.skip('unavailable platform', allow_module_level=True)\n"
    )
    reuse.main(["plan", *mini])
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["run", *mini, "--shard", "cpu", "--results", "empty"])
    row = reuse.read_json(Path("empty/report-cpu-0.json"))["files"][0]
    assert row["status"] == "failed"
    assert row["ranks"][0]["collected"] == 0
    assert row["ranks"][0]["skips"] == {"collection skipped": 1}
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["summarize", "--results", "empty"])
