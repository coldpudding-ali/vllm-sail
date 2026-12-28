# SPDX-License-Identifier: Apache-2.0
"""Plan, execute and check whole-file upstream tests. Planning needs no SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import ppu_reuse_runner as runner
else:
    # Isolated mode (-I) drops the script directory from sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ppu_reuse_runner as runner

ROOT = Path(__file__).resolve().parents[2]
REUSE = Path("tests/upstream_reuse")
MODULES = REUSE / "modules"
MODULE = re.compile(r"[a-z][a-z0-9_]*")
TEST = re.compile(r"tests/(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)*test_[A-Za-z0-9_]+\.py")


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON key: {key}")
        data[key] = value
    return data


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def positive(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def regular(path):
    if not path.is_file() or path.absolute() != path.resolve():
        raise ValueError(f"Missing or symlinked file: {path}")
    return path


def load_modules(source, upstream):
    base = source / MODULES
    modules = {}
    owners = {}
    for entry in sorted(base.glob("*.json")):
        name = entry.stem
        doc = read_json(regular(entry))
        if not MODULE.fullmatch(name) or not isinstance(doc, dict):
            raise ValueError(f"Invalid module: {entry}")
        if set(doc) - {"important", "cpu", "ppu", "metadata"} or (
            type(doc.get("important")) is not bool
            or not isinstance(doc.get("cpu"), list)
            or not isinstance(doc.get("ppu"), list)
            or not isinstance(doc.get("metadata", {}), dict)
        ):
            raise ValueError(f"Invalid module schema: {entry}")
        metadata = doc.get("metadata", {}).copy()
        files = []
        for i, group in enumerate([{"files": doc["cpu"]}, *doc["ppu"]]):
            nodes, cards = 1, 0
            if i:
                if not isinstance(group, dict) or set(group) != {
                    "nodes",
                    "cards_per_node",
                    "files",
                }:
                    raise ValueError(f"Invalid PPU group in {entry}")
                nodes = positive(group["nodes"], "nodes")
                cards = positive(group["cards_per_node"], "cards_per_node")
                if (
                    cards > 8
                    or not isinstance(group["files"], list)
                    or not group["files"]
                ):
                    raise ValueError(f"Invalid M890 group in {entry}")
            for path in group["files"]:
                if not isinstance(path, str) or not TEST.fullmatch(path):
                    raise ValueError(f"Expected a whole pytest file in {entry}: {path}")
                if path in owners:
                    raise ValueError(f"Duplicate {path} in {name} and {owners[path]}")
                owners[path] = name
                if upstream is not None:
                    regular(upstream / path)
                meta = metadata.pop(path, {})
                if not isinstance(meta, dict) or set(meta) - {
                    "seconds",
                    "min_passed",
                    "allowed_skips",
                    "config_fixtures",
                }:
                    raise ValueError(f"Invalid metadata: {path}")
                positive(meta.get("seconds", 1), "seconds")
                positive(meta.get("min_passed", 1), "min_passed")
                skips = meta.get("allowed_skips", {})
                if not isinstance(skips, dict) or any(
                    not r.strip() or r.strip() == "Skipped" for r in skips
                ):
                    raise ValueError(f"Invalid skip reason: {path}")
                for limit in skips.values():
                    positive(limit, "skip limit")
                fixtures = meta.get("config_fixtures", [])
                if not isinstance(fixtures, list):
                    raise ValueError(f"Invalid fixtures: {path}")
                for model in fixtures:
                    if not isinstance(model, str) or not runner.MODEL_ID.fullmatch(
                        model
                    ):
                        raise ValueError(f"Invalid model ID: {model}")
                    config = regular(
                        source / REUSE / "config_fixtures" / model / "config.json"
                    )
                    if not isinstance(read_json(config), dict):
                        raise ValueError(f"Invalid model configuration: {config}")
                if len(fixtures) != len(set(fixtures)):
                    raise ValueError(f"Duplicate config fixture: {path}")
                files.append(((nodes, cards), {"module": name, "path": path, **meta}))
        if not files or metadata:
            raise ValueError(f"Empty module or stale metadata: {entry}")
        modules[name] = (doc["important"], files)
    if not modules or not any(important for important, _ in modules.values()):
        raise ValueError("At least one important upstream module is required")
    return modules


def selection(modules, scope, changes, requested=()):
    if requested:
        unknown = set(requested) - modules.keys()
        if unknown:
            raise ValueError(f"Unknown upstream modules: {sorted(unknown)}")
        return sorted(set(requested)), []
    if scope == "all":
        return sorted(modules), []
    if not isinstance(changes, list) or not all(isinstance(p, str) for p in changes):
        raise ValueError("Invalid changed file list")
    touched = set()
    for path in changes:
        p = Path(path)
        if p.parent == MODULES and p.suffix == ".json" and MODULE.fullmatch(p.stem):
            touched.add(p.stem)
        elif scope == "changed":
            raise ValueError(f"Not an upstream module: {path}")
        elif path == "tests/upstream_reuse/README.md":
            continue
        elif path.startswith(
            (
                "tests/upstream_reuse/",
                "scripts/ci/ppu_upstream_reuse",
                "scripts/ci/ppu_reuse_",
                ".github/workflows/",
            )
        ) or path in {
            "scripts/ci/ppu_k8s_pod_entrypoint.sh",
            "scripts/ci/ppu_k8s_recipe_collect.py",
            "scripts/ci/ppu_ci_command.py",
            "scripts/ci/ppu_ci_plan.py",
            "scripts/ci/ppu_ci_deps.sh",
            "scripts/ci/ppu_image_stack.py",
            "scripts/ci/ppu_wheel_manifest.py",
            "scripts/ci/ppu_ci_images.py",
            "scripts/ci/ppu_build_image.json",
            "scripts/ci/ppu_ci_images.json",
            "scripts/ci/ppu_recipe_default_image.lock.json",
            "scripts/ci/ppu_pr_image.py",
            ".github/vllm-main-verified.commit",
        }:
            return sorted(modules), []
    if scope == "changed" and not touched:
        raise ValueError("No changed module names")
    selected = touched & modules.keys()
    if scope == "pr":
        selected.update(name for name, (important, _) in modules.items() if important)
    # The trusted diff includes old filenames for renames and deletions.
    return sorted(selected), sorted(touched - modules.keys())


def make_plan(modules, selected, removed=(), cpu_shards=2, ppu_shards=3):
    groups = defaultdict(list)
    for name in selected:
        for resources, file in modules[name][1]:
            groups[resources].append(file)
    shards = []
    for (nodes, cards), files in sorted(groups.items()):
        target = "ppu" if cards else "cpu"
        count = positive(ppu_shards if cards else cpu_shards, "shards")
        buckets = [[] for _ in range(min(count, len(files)))]
        load = [0] * len(buckets)
        for file in sorted(files, key=lambda f: (-f.get("seconds", 1), f["path"])):
            index = min(range(len(load)), key=load.__getitem__)
            buckets[index].append(file)
            load[index] += file.get("seconds", 1)
        for bucket in buckets:
            shards.append(
                {
                    "id": f"{target}-{len(shards)}",
                    "nodes": nodes,
                    "cards_per_node": cards,
                    "files": bucket,
                }
            )
    if not shards and not removed:
        raise ValueError("No upstream tests selected")
    return {"modules": selected, "removed": list(removed), "shards": shards}


def fingerprint(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def bind_revisions(plan):
    plan["source_sha"] = os.getenv("TESTED_SAIL_COMMIT", "")
    plan["wheel_source_sha"] = os.getenv("EXPECTED_SAIL_COMMIT", "")
    plan["upstream_sha"] = os.getenv("EXPECTED_VLLM_COMMIT", "")


def plan_command(args):
    modules = load_modules(args.source, args.upstream)
    selected, removed = selection(
        modules, args.scope, json.loads(args.changes), args.module
    )
    plan = make_plan(modules, selected, removed, args.cpu_shards, args.ppu_shards)
    bind_revisions(plan)
    if args.github_output:
        ppu = [
            {k: s[k] for k in ("id", "nodes", "cards_per_node")}
            for s in plan["shards"]
            if s["cards_per_node"]
        ]
        with args.github_output.open("a") as out:
            print(f"has_cpu={str(len(plan['shards']) > len(ppu)).lower()}", file=out)
            print(f"has_ppu={str(bool(ppu)).lower()}", file=out)
            print("matrix=" + json.dumps({"include": ppu}), file=out)
    print(f"Selected modules: {selected}, removed: {removed}")
    for shard in plan["shards"]:
        print(
            f"{shard['id']}: {len(shard['files'])} files, "
            f"{shard['nodes']} x {shard['cards_per_node']} cards"
        )
    args.output.write_text(json.dumps(plan, indent=2) + "\n")


def local_plan(args):
    """Select one module for a local machine with a specific resource shape."""
    if args.plan:
        raise ValueError("Use --plan with --shard, or --module on its own")
    modules = load_modules(args.source, args.upstream)
    names, _ = selection(modules, "all", [], [args.module])
    plan = make_plan(modules, names, ppu_shards=1)
    cards = int(os.environ.get("REUSE_CARDS", "0"))
    nodes = int(os.environ.get("NNODES", "1")) if cards else 1
    plan["shards"] = [
        s for s in plan["shards"] if (s["nodes"], s["cards_per_node"]) == (nodes, cards)
    ]
    if not plan["shards"]:
        raise ValueError(f"No {nodes} x {cards} files in {args.module}")
    bind_revisions(plan)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "local-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def run_command(args):
    from concurrent.futures import ThreadPoolExecutor

    if args.budget:
        positive(args.budget, "budget")
    if args.module:
        plan = local_plan(args)
        shards = plan["shards"]
    else:
        plan = read_json(args.plan or Path("plan.json"))
        shards = [
            s
            for s in plan["shards"]
            if (
                s["id"] == args.shard
                or (args.shard == "cpu" and not s["cards_per_node"])
            )
        ]
    if not shards:
        raise ValueError(f"No shard selected: {args.shard}")
    for field, variable in [
        ("source_sha", "TESTED_SAIL_COMMIT"),
        ("wheel_source_sha", "EXPECTED_SAIL_COMMIT"),
        ("upstream_sha", "EXPECTED_VLLM_COMMIT"),
    ]:
        if os.environ.get(variable) and plan.get(field) != os.environ[variable]:
            raise ValueError(f"Plan does not match {variable}")
    for shard in shards:
        for file in shard["files"]:
            if not TEST.fullmatch(file["path"]):
                raise ValueError("Invalid planned path")
            regular(args.upstream / file["path"])
        if (
            "REUSE_CARDS" in os.environ
            and int(os.environ["REUSE_CARDS"]) != shard["cards_per_node"]
        ):
            raise ValueError("Wrong card count for this shard")
    args.results.mkdir(parents=True, exist_ok=True)
    with (
        runner.cancel_on_signal() as check_cancelled,
        ThreadPoolExecutor(max_workers=len(shards)) as pool,
    ):
        futures = [
            pool.submit(
                runner.run_shard,
                s,
                fingerprint(plan),
                args.source,
                args.upstream,
                args.results,
                positive(args.timeout, "timeout"),
                args.deadline,
                check_cancelled=check_cancelled,
                test_budget=args.budget,
            )
            for s in shards
        ]
        results = [future.result() for future in futures]
    if not all(results):
        raise SystemExit(1)


def verify_record(file, row, shard):
    if row["status"] != "passed" or row["exit_code"] != 0:
        raise ValueError(f"{row['status']}: {row.get('reason', '')}")
    ranks = shard["nodes"] * shard["cards_per_node"] if shard["nodes"] > 1 else 1
    if [r["rank"] for r in row["ranks"]] != list(range(ranks)):
        raise ValueError("Missing rank or duplicate/out-of-order receipt")
    for receipt in row["ranks"]:
        runner.validate_counts(file, receipt, cards=shard["cards_per_node"])
    if not 0 <= row["seconds"] < float("inf"):
        raise ValueError("Invalid duration")


def verify_identity(plan, shard, root):
    """Cross-check the runtime preflight against the original plan in CI."""
    if not plan.get("upstream_sha"):
        return
    identity = read_json(regular(root / "runtime-identity.json"))
    cards = shard["cards_per_node"]
    if (
        identity["tested_sha"] != plan["source_sha"]
        or identity["wheel_source_sha"] != plan["wheel_source_sha"]
        or identity["upstream_sha"] != plan["upstream_sha"]
        or identity["device_count"] != cards
        or identity["is_ppu"] is not bool(cards)
        or identity["cuda_available"] is not bool(cards)
        or len(identity["devices"]) != cards
        or any(
            device["capability"] != [8, 9] or "890" not in device["name"]
            for device in identity["devices"]
        )
    ):
        raise ValueError(f"Runtime identity mismatch: {shard['id']}")


def summarize(plan, results, *, run_attempt=0, ready_epoch=0):
    errors = []
    attempt_starts = {1: ready_epoch}
    resources = {}
    reports = {}
    roots = {}
    expected = {s["id"] for s in plan["shards"]}
    for path in sorted(results.rglob("report-*.json")):
        report = read_json(regular(path))
        key = report["id"]
        if (
            key not in expected
            or key in reports
            or report["plan_id"] != fingerprint(plan)
        ):
            raise ValueError(f"Unexpected, duplicate or stale shard: {key}")
        reports[key] = report
        roots[key] = path.parent
    modules = {
        m: {"files": 0, "passed": 0, "skipped": 0, "seconds": 0, "failed_files": []}
        for m in plan["modules"]
    }
    for shard in plan["shards"]:
        key = shard["id"]
        report = reports.get(key)
        files = {}
        if report is None:
            errors.append(f"Missing shard: {key}")
        else:
            if any(shard[k] != report[k] for k in ("nodes", "cards_per_node")):
                raise ValueError(f"Resource mismatch: {key}")
            try:
                verify_identity(plan, shard, roots[key])
            except (KeyError, OSError, ValueError) as exc:
                errors.append(f"{key}: {exc}")
            started = positive(report["started"], "test start")
            finished = positive(report["finished"], "test finish")
            if not ready_epoch <= started <= finished:
                errors.append(f"{key}: invalid test interval")
            runtime = report["runtime_started"] or started
            dispatched = report["dispatched"] or runtime
            timing = {}
            if run_attempt:
                try:
                    stamp = read_json(regular(roots[key] / "attempt.json"))
                    attempt = positive(stamp["attempt"], "attempt")
                    start = positive(stamp["budget_start"], "budget_start")
                    if (
                        attempt > run_attempt
                        or not ready_epoch <= start <= started
                        or attempt_starts.setdefault(attempt, start) != start
                    ):
                        raise ValueError("Inconsistent execution timing")
                    timing = {"attempt": attempt, "budget_start": start}
                    # Inherited plan timestamps predate the retry queue.
                    dispatched = max(dispatched, start)
                except (KeyError, OSError, TypeError, ValueError) as exc:
                    errors.append(f"{key}: invalid execution attempt: {exc}")
            # The PPU path queues an orchestration runner, then a cluster
            # allocation. On CPU the tests run directly on the first runner.
            host = report.get("runner_started") or dispatched
            planned = max(report.get("planned") or host, timing.get("budget_start", 0))
            resources[key] = {
                **timing,
                "nodes": shard["nodes"],
                "cards_per_node": shard["cards_per_node"],
                "queue_s": max(0, host - planned) + max(0, runtime - dispatched),
                "prepare_s": max(0, dispatched - host) + max(0, started - runtime),
                "execute_s": finished - started,
                "finished": finished,
            }
            usage = roots[key] / "cluster-hours.txt"
            if shard["cards_per_node"] and usage.exists():
                hours = float(regular(usage).read_text())
                if not 0 <= hours < float("inf"):
                    raise ValueError(f"Invalid cluster usage for {key}")
                resources[key]["occupied_card_hours"] = hours
            files = {r["path"]: r for r in report["files"]}
            if len(files) != len(report["files"]) or files.keys() - {
                f["path"] for f in shard["files"]
            }:
                raise ValueError(f"Unexpected or duplicate file in {key}")
        for index, file in enumerate(shard["files"]):
            path = file["path"]
            module = modules[file["module"]]
            module["files"] += 1
            try:
                if path not in files:
                    raise ValueError("Missing file result")
                row = files[path]
                module["seconds"] += row["seconds"]
                verify_record(file, row, shard)
                if plan.get("source_sha"):
                    base = roots[key] / f"{key}-{index}"
                    regular(base.with_suffix(".log"))
                    for node in range(1, shard["nodes"]):
                        regular(Path(f"{base}-node-{node}.log"))
                    for rank, receipt in enumerate(row["ranks"]):
                        if runner.rank_receipt(base, rank) != receipt:
                            raise ValueError("JUnit does not match shard receipt")
            except (KeyError, OSError, ValueError, ET.ParseError) as exc:
                errors.append(f"{key}: {path}: {exc}")
                module["failed_files"].append(path)
                continue
            # Distributed ranks are participants in the same tests.
            receipt = row["ranks"][0]
            module["passed"] += receipt["passed"]
            module["skipped"] += sum(receipt["skips"].values())
    if not plan["shards"] and not plan["removed"]:
        errors.append("Empty execution plan")
    return {
        "modules": modules,
        "removed": plan["removed"],
        "errors": errors,
        "resources": resources,
    }


def summary_command(args):
    plan = read_json(args.plan)
    if args.run_attempt is not None:
        positive(args.run_attempt, "run attempt")
    if args.budget:
        positive(args.ready_epoch, "wheel readiness")
        positive(args.budget, "budget")
    result = summarize(
        plan,
        args.results,
        run_attempt=args.run_attempt if args.budget else 0,
        ready_epoch=args.ready_epoch,
    )
    now = int(time.time())
    resources = result["resources"]
    # A deletion-only plan has no shard execution cost.
    finished = max(
        (r["finished"] for r in resources.values()), default=args.ready_epoch
    )
    retry_gap = 0
    # Exclude idle time between attempts from the summary timing metric.
    if (
        args.budget
        and (args.run_attempt or 1) > 1
        and all(0 < r.get("attempt", 0) < args.run_attempt for r in resources.values())
    ):
        if finished <= args.attempt_start <= now:
            retry_gap = args.attempt_start - finished
        else:
            result["errors"].append("Invalid summary retry start")
    if resources:
        result["summary_s"] = max(0, now - finished - retry_gap)
    if args.ready_epoch:
        result["elapsed_s"] = now - args.ready_epoch
        if args.budget and args.ready_epoch > now:
            result["errors"].append("Wheel readiness in the future")
        lanes = {}
        for key, data in resources.items():
            lane = "PPU" if data["cards_per_node"] else "CPU"
            lanes[lane] = max(lanes.get(lane, 0), data["finished"] - args.ready_epoch)
            if args.budget and data["finished"] > now:
                result["errors"].append(f"{key}: test completion in the future")
            if args.budget and data["execute_s"] > args.budget:
                result["errors"].append(
                    f"{key}: exceeded {args.budget}s test budget: {data['execute_s']}s"
                )
        result["wheel_to_tests_s"] = lanes
        if args.budget:
            # Shards may start at different times or belong to earlier attempts.
            result["budget_elapsed_s"] = max(
                (r["execute_s"] for r in resources.values()), default=0
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "### Upstream reuse",
        "",
        "| Module | Files | Passed | Skipped | File seconds | Failures |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, row in result["modules"].items():
        lines.append(
            f"| {name} | {row['files']} | {row['passed']} | {row['skipped']} | "
            f"{row['seconds']:.1f} | {', '.join(row['failed_files']) or '-'} |"
        )
    if result["resources"]:
        lines.extend(
            [
                "",
                "| Shard | Nodes × cards | Queue + startup (s) | Setup (s) | Tests (s) | Occupied PPU hours |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for shard, usage in result["resources"].items():
            lines.append(
                f"| {shard} | {usage['nodes']} × {usage['cards_per_node']} | "
                f"{usage['queue_s']} | {usage['prepare_s']} | {usage['execute_s']} | "
                f"{usage.get('occupied_card_hours', '-')} |"
            )
        lines.append(f"\nResults transfer and summary: {result['summary_s']}s")
    if result["removed"]:
        lines.append("\nRemoved modules: " + ", ".join(result["removed"]))
    if args.ready_epoch:
        lines.append(f"\nWheel ready to summary: {result['elapsed_s']}s")
        if args.budget:
            lines.append(
                f"\nLongest shard test time: {result['budget_elapsed_s']}s "
                f"(limit {args.budget}s)"
            )
        for lane, duration in result["wheel_to_tests_s"].items():
            lines.append(f"\nWheel ready to {lane} test completion: {duration}s")
    print("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("\n".join(lines), file=out)
    if result["errors"]:
        for message in result["errors"]:
            print(f"Reuse error: {message}", file=sys.stderr)
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    plan = commands.add_parser("plan")
    plan.set_defaults(func=plan_command)
    plan.add_argument("--scope", choices=("all", "pr", "changed"), default="all")
    plan.add_argument("--module", action="append", default=[])
    plan.add_argument(
        "--changes", default="[]", help="JSON array of changed repository paths"
    )
    plan.add_argument("--cpu-shards", type=int, default=2)
    plan.add_argument("--ppu-shards", type=int, default=3)
    plan.add_argument("--github-output", type=Path)
    plan.add_argument("--output", type=Path, default=Path("plan.json"))
    run = commands.add_parser("run")
    run.set_defaults(func=run_command)
    choose = run.add_mutually_exclusive_group(required=True)
    choose.add_argument("--shard", help="Shard id, or cpu for all CPU shards")
    choose.add_argument(
        "--module", help="Local module, using REUSE_CARDS (default 0) and NNODES"
    )
    run.add_argument("--plan", type=Path)
    run.add_argument("--timeout", type=int, default=600)
    run.add_argument("--deadline", type=int, default=0)
    summary = commands.add_parser("summarize")
    summary.set_defaults(func=summary_command)
    summary.add_argument("--output", type=Path, default=Path("summary.json"))
    summary.add_argument("--ready-epoch", type=int, default=0)
    summary.add_argument(
        "--attempt-start",
        type=int,
        default=0,
        help="Workflow attempt start epoch for a summary-only PR retry",
    )
    summary.add_argument(
        "--run-attempt",
        type=int,
        help="Require PR execution receipts through this attempt",
    )
    for command in (plan, run):
        command.add_argument("--source", type=Path, default=ROOT)
        command.add_argument("--upstream", type=Path, required=True)
    summary.add_argument("--plan", type=Path, default=Path("plan.json"))
    for command in (run, summary):
        command.add_argument(
            "--budget", type=int, default=0, help="Test seconds per shard (0 disables)"
        )
        command.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    for key in ("source", "upstream", "results"):
        if hasattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    try:
        args.func(args)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
