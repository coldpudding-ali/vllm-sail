# SPDX-License-Identifier: Apache-2.0
"""Execute independent pytest processes in a tests-only view of the pinned tree."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager, suppress
from datetime import timedelta
from functools import partial
from pathlib import Path

# Use call-phase passes, never the absence of failures or a JUnit suite total,
# as evidence. Each distributed process writes its own receipt.
BOOTSTRAP = """
import json, os, pathlib, sys
if os.environ.get("EXPECTED_VLLM_COMMIT"):
    import sysconfig, torch, vllm, vllm_sail
    from vllm.platforms import current_platform
    sites = {pathlib.Path(sysconfig.get_path(k)).resolve() for k in ("purelib", "platlib")}
    for package in (vllm, vllm_sail):
        if not sites.intersection(pathlib.Path(package.__file__).resolve().parents):
            raise RuntimeError(f"Expected an installed wheel for {package.__name__}")
    cards = int(os.environ["REUSE_CARDS"])
    platform_ok = current_platform.is_ppu() if cards else current_platform.is_cpu()
    if not platform_ok or torch.cuda.device_count() != cards:
        raise RuntimeError("Unexpected reuse platform or device visibility")
    if cards and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
import pytest
base = sys.argv[1] + "-" + os.environ.get("RANK", "0")
class Receipt:
    def __init__(self):
        self.passed = 0
        self.deselected = 0
    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passed += 1
    def pytest_deselected(self, items):
        self.deselected += len(items)
    def pytest_sessionfinish(self, session):
        pathlib.Path(base + ".json").write_text(json.dumps({
            "passed": self.passed, "collected": session.testscollected,
            "deselected": self.deselected, "rank": int(os.environ.get("RANK", 0)),
        }))
raise SystemExit(pytest.main([sys.argv[2], "-q", "-rs", "--no-header",
    "-p", "no:cacheprovider", "--junitxml=" + base + ".xml"], plugins=[Receipt()]))
"""


def prepare_view(upstream, work):
    shutil.copytree(
        upstream / "tests",
        work / "tests",
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    vectors = Path("rust/src/engine-core-client/src/tests")
    for name in ("kv_event_batch_vector.json", "prompt_block_hash_vectors.json"):
        path = vectors / name
        if (upstream / path).is_file():
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(upstream / path, work / path)


def validate_counts(file, result):
    skips = result["skips"]
    counts = [
        result[k] for k in ("collected", "passed", "failed", "errors", "deselected")
    ]
    if not isinstance(skips, dict) or any(
        type(n) is not int or n < 0 for n in [*counts, *skips.values()]
    ):
        raise ValueError("Invalid test counts")
    if result["failed"] or result["errors"] or result["deselected"]:
        raise ValueError("Failed, erroneous or deselected upstream tests")
    if result["passed"] < file.get("min_passed", 1):
        raise ValueError("Insufficient passes (empty, skipped or reduced coverage)")
    if result["collected"] != result["passed"] + sum(skips.values()):
        raise ValueError("Collection and execution counts differ")
    for reason, count in skips.items():
        if count > file.get("allowed_skips", {}).get(reason, 0):
            raise ValueError(f"Unexpected skip ({count}): {reason}")


def _skip_reason(element):
    reason = element.get("message", "")
    if reason == "Skipped":
        # Bare pytest.skip() has no message. Its XML records the call site
        # including the temporary checkout prefix. Never allow it globally.
        match = re.search(r"(?:^|/)(tests/[^:]+\.py:\d+: Skipped)$", element.text or "")
        if match:
            return match[1]
    return reason


def rank_receipt(base, rank):
    result = json.loads(Path(f"{base}-{rank}.json").read_text())
    cases = ET.parse(f"{base}-{rank}.xml").findall(".//testcase")
    skipped = Counter(
        _skip_reason(c) for case in cases for c in case.findall("skipped")
    )
    result.update(
        skips=dict(skipped),
        failed=sum(c.find("failure") is not None for c in cases),
        errors=sum(c.find("error") is not None for c in cases),
    )
    # A collection-time module skip produces one synthetic JUnit case
    # even though no tests ran. Keep its reason for the failure report.
    collection_skip = result["collected"] == 0 and sum(skipped.values()) == len(cases)
    if not (result["errors"] or collection_skip) and result["collected"] != len(cases):
        raise ValueError("JUnit and collection counts differ")
    return result


@contextmanager
def cancel_on_signal():
    """Defer cancellation until all shard threads have reaped their sessions."""
    received = None

    def request(signum, _frame):
        # Never raise or acquire a lock here, even on a second signal during
        # pool shutdown. Each worker owns its process group through cleanup.
        nonlocal received
        received = received or signum

    def check():
        if received is not None:
            raise SystemExit(128 + received)

    previous = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, request)
        yield check
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        check()  # Also fail if cancellation arrived during the final cleanup.


def _stop_group(process):
    pid = process.pid
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.05)
            process.poll()  # Reap the leader before probing its remaining children.
            os.killpg(pid, 0)
        os.killpg(pid, signal.SIGKILL)


def _launch(command, env, work, log, timeout, peer_failed=None, check_cancelled=None):
    with log.open("wb") as output:
        if check_cancelled:
            check_cancelled()
        process = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            # Poll even for single-node files. A signal may have arrived while
            # Popen was still creating the detached session.
            end = time.monotonic() + timeout
            while True:
                if check_cancelled:
                    check_cancelled()
                try:
                    return process.wait(timeout=min(0.5, end - time.monotonic()))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= end:
                        raise
                    if peer_failed and peer_failed():
                        raise ChildProcessError("Another node failed") from None
        finally:
            _stop_group(process)
            process.wait()


MODEL_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)


@contextmanager
def _file_view(work, source, fixtures):
    if not fixtures:
        yield work
        return
    # In offline mode EngineArgs resolves the model before ModelConfig
    # reads VLLM_MODEL_REDIRECT_PATH. Give it a local directory under the
    # literal model ID without leaking that directory to the next file.
    with tempfile.TemporaryDirectory(prefix="reuse-config-") as tmp:
        view = Path(tmp)
        for model in fixtures:
            if not MODEL_ID.fullmatch(model):
                raise ValueError(f"Invalid model ID: {model}")
            config = (
                source / "tests/upstream_reuse/config_fixtures" / model / "config.json"
            )
            if not config.is_file() or config.resolve() != config.absolute():
                raise ValueError(f"Missing or symlinked configuration: {config}")
            target = view / model
            target.mkdir(parents=True)
            shutil.copyfile(config, target / "config.json")
        for folder in ("tests", "rust"):
            if (work / folder).is_dir():
                (view / folder).symlink_to(work / folder, target_is_directory=True)
        yield view


def run_file(
    file,
    work,
    dest,
    source,
    shard,
    timeout,
    node_rank=0,
    peer_failed=None,
    check_cancelled=None,
):
    path = file["path"]
    base = dest / (shard["id"] + "-" + str(shard["files"].index(file)))
    env = dict(
        os.environ, PYTHONPATH=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "VLLM_MODEL_REDIRECT_PATH"):
        env.pop(key, None)
    if file.get("config_fixtures"):
        redirect = {
            repo: str(source / "tests/upstream_reuse/config_fixtures" / repo)
            for repo in file["config_fixtures"]
        }
        mapping = Path(f"{base}-redirect.json")
        mapping.write_text(json.dumps(redirect))
        env["VLLM_MODEL_REDIRECT_PATH"] = str(mapping)
    nodes, cards = shard["nodes"], shard["cards_per_node"]
    command = [sys.executable, "-c", BOOTSTRAP, str(base), path]
    ranks = cards if nodes > 1 else 1
    own_ranks = range(node_rank * ranks, (node_rank + 1) * ranks)
    if any(Path(f"{base}-{rank}.json").exists() for rank in own_ranks):
        raise ValueError(f"Results directory already contains a receipt for {base}")
    if nodes > 1:
        # Only opt-in distributed files use one process per card. Single-host
        # tests (including those spawning TP workers) receive one pytest process.
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--no-python",
            f"--nnodes={nodes}",
            f"--nproc-per-node={cards}",
            f"--node-rank={node_rank}",
            "--master-addr=" + env["MASTER_ADDR"],
            "--master-port=" + env["MASTER_PORT"],
            *command,
        ]
    else:
        for key in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "NODE_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "NNODES",
            "NPROC_PER_NODE",
        ):
            env.pop(key, None)
    started = time.monotonic()
    result = {
        "path": path,
        "ranks": [],
        "exit_code": None,
        "status": "error",
        "log": f"{base.name}.log",
        "junit": [f"{base.name}-{rank}.xml" for rank in own_ranks],
    }
    try:
        with _file_view(work, source, file.get("config_fixtures")) as cwd:
            code = _launch(
                command,
                env,
                cwd,
                Path(f"{base}.log"),
                timeout,
                peer_failed,
                check_cancelled,
            )
        result["exit_code"] = code
        result["status"] = "crash" if code < 0 else "failed"
    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
    except OSError as exc:
        result["reason"] = str(exc)[:500]
    # Even after a launcher fails, keep any receipts written by other ranks.
    for rank in own_ranks:
        try:
            receipt = rank_receipt(base, rank)
            result["ranks"].append(receipt)
            if receipt["rank"] != rank:
                raise ValueError("Unexpected distributed rank")
            validate_counts(file, receipt)
        except (OSError, ValueError, KeyError, ET.ParseError) as exc:
            result.setdefault("reason", f"Rank {rank}: {exc}"[:500])
    if result["exit_code"] == 0 and "reason" not in result:
        result["status"] = "passed"
    for name in result["junit"]:
        # An abrupt crash or timeout can prevent pytest from closing its XML.
        # Preserve that fact as an infrastructure error, never a passing test.
        if not (dest / name).exists():
            suite = ET.Element("testsuite", name=path, tests="1", errors="1")
            case = ET.SubElement(suite, "testcase", name=path)
            ET.SubElement(case, "error", message=result["status"])
            ET.ElementTree(suite).write(dest / name, encoding="utf-8")
    result["seconds"] = round(time.monotonic() - started, 2)
    print(
        f"{shard['id']} {path}: {result['status']} ({result['seconds']}s)", flush=True
    )
    return result


def _node_store(nodes, cards, timeout):
    import torch.distributed as dist

    rank = int(os.environ["NODE_RANK"])
    port = int(os.environ["MASTER_PORT"])
    if (
        not 0 <= rank < nodes
        or int(os.environ["NNODES"]) != nodes
        or int(os.environ["NPROC_PER_NODE"]) != cards
    ):
        raise ValueError("Unexpected distributed assignment")
    # Reserve a separate channel for per-node receipts. torchrun owns MASTER_PORT.
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        port + 1,
        nodes,
        rank == 0,
        timedelta(seconds=timeout + 120),
    )
    return rank, store


def _transfer_evidence(store, base, peer, cards, *, send):
    """The cluster streams only worker 0. Preserve satellite JUnit, counts and log tails."""
    # Derive every filename here, never from a peer-supplied path.
    ranks = range(peer * cards, (peer + 1) * cards)
    files = [f"{base.name}-{r}.{ext}" for r in ranks for ext in ("xml", "json")]
    log = f"{base.name}-node-{peer}.log"
    for name in [*files, log]:
        key = f"evidence/{name}"
        if send:
            path = base.with_suffix(".log") if name == log else base.parent / name
            if not path.is_file():
                store.set(key, b"")
                continue
            with path.open("rb") as fh:
                if name == log:
                    fh.seek(max(0, path.stat().st_size - 128 * 1024))
                data = fh.read(24 * 1024 * 1024 + 1)
                if len(data) > 24 * 1024 * 1024:
                    raise ValueError(f"Oversized rank evidence: {name}")
                store.set(key, data)
        else:
            data = store.get(key)
            if data:
                with (base.parent / name).open("xb") as fh:
                    fh.write(data)
            store.delete_key(key)
    return log


def run_shard(
    shard, plan_id, source, upstream, dest, timeout, deadline=0, check_cancelled=None
):
    nodes = shard["nodes"]
    node_rank, store = (
        _node_store(nodes, shard["cards_per_node"], timeout) if nodes > 1 else (0, None)
    )
    report = {
        "plan_id": plan_id,
        "id": shard["id"],
        "nodes": nodes,
        "cards_per_node": shard["cards_per_node"],
        "files": [],
        "planned": int(os.environ.get("REUSE_PLANNED_EPOCH", 0)),
        "runner_started": int(os.environ.get("REUSE_RUNNER_EPOCH", 0)),
        "dispatched": int(os.environ.get("REUSE_DISPATCH_EPOCH", 0)),
        "runtime_started": int(os.environ.get("REUSE_RUNTIME_EPOCH", 0)),
        "started": int(time.time()),
    }
    output = dest / f"report-{shard['id']}.json"
    ok = True
    with tempfile.TemporaryDirectory(prefix="reuse-tests-") as tmp:
        work = Path(tmp)
        prepare_view(upstream, work)
        for index, file in enumerate(shard["files"]):
            budget = min(timeout, deadline - time.time()) if deadline else timeout
            if budget <= 0:
                raise TimeoutError("Upstream reuse budget exhausted")
            prefix = f"{plan_id}/{shard['id']}/{index}"
            peer_failed = (
                partial(store.check, [f"{prefix}/failed"])
                if store is not None
                else None
            )
            row = run_file(
                file,
                work,
                dest,
                source,
                shard,
                budget,
                node_rank,
                peer_failed,
                check_cancelled,
            )
            if store is not None:
                base = dest / f"{shard['id']}-{index}"
                cards = shard["cards_per_node"]
                if row["status"] != "passed":
                    store.set(f"{prefix}/failed", str(node_rank))
                if node_rank:
                    _transfer_evidence(store, base, node_rank, cards, send=True)
                    store.set(f"{prefix}/{node_rank}", json.dumps(row))
                    store.get(f"{prefix}/done")
                    store.set(f"{prefix}/ack/{node_rank}", "1")
                    ok &= row["status"] == "passed"
                    continue
                for rank in range(1, nodes):
                    other = json.loads(store.get(f"{prefix}/{rank}"))
                    log = _transfer_evidence(store, base, rank, cards, send=False)
                    row.setdefault("node_logs", []).append(log)
                    row["junit"].extend(other["junit"])
                    if other["path"] != row["path"]:
                        raise ValueError("Inconsistent distributed file order")
                    if (
                        other["status"] != "passed"
                        and other.get("reason") != "Another node failed"
                    ):
                        row["exit_code"] = other["exit_code"]
                        row["status"] = other["status"]
                        row["reason"] = (
                            f"Node {rank}: {other.get('reason', other['status'])}"
                        )
                    row["ranks"].extend(other["ranks"])
                    row["seconds"] = max(row["seconds"], other["seconds"])
                store.set(f"{prefix}/done", "1")
                for rank in range(1, nodes):
                    store.get(f"{prefix}/ack/{rank}")
            ok &= row["status"] == "passed"
            report["files"].append(row)
            report["finished"] = int(time.time())
            output.write_text(json.dumps(report, indent=2) + "\n")
    return ok
