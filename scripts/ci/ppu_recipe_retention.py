import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

RETENTION_PREFIX = ("vllm", "logs")
RETENTION_LEAF = "vllm-sail"
RESULT_FILES = ("results/summary.json", "provenance.json")
OPTIONAL_FILES = (
    "runtime.log",
    "recipe-phase.txt",
    "runtime-image-id.txt",
    "runtime-image-digest.txt",
    "runtime-fingerprint.json",
    "results/gsm8k_per_question.jsonl",
    "results/gsm8k.pending-review.json",
    "results/vllm_serve_fast_2l.log",
    "results/vllm_serve_fast_full.log",
    "results/vllm_serve_model_sanity.log",
)
LIGHT_PERF_FILES = (
    "image-stack.json",
    "results/commands.json",
    "results/measurement.json",
    "results/forward.json",
    "results/forward.log",
    "results/prefill.json",
    "results/prefill.log",
)
PIN_UT_WORKER_LOGS = ("environment.log", "pin-ut.log")
PIN_UT_CLUSTER_LOGS = ("stage.log", "submit.log", "cleanup.log", "summary.log")
ARTIFACT_FRAME = re.compile(
    rb"^(?:\[worker-0\] |\d{4}-\d\d-\d\dT[\d:.]+Z )?"
    rb"SAIL_K8S_ARTIFACT_BUNDLE_(?:BEGIN|CHUNK|END|ERROR) "
)
ARTIFACT_FRAME_INLINE = re.compile(
    rb"SAIL_K8S_ARTIFACT_BUNDLE_(?:BEGIN|CHUNK|END|ERROR) "
)


def _check_dir_mode(directory: Path, *allowed_modes: int) -> None:
    mode = directory.lstat().st_mode
    if not stat.S_ISDIR(mode) or stat.S_IMODE(mode) not in allowed_modes:
        raise ValueError("unexpected retention directory type or mode")


def _recipe_sources(source_dir: Path, tier: str, partial: bool):
    try:
        if not stat.S_ISDIR((source_dir / "results").lstat().st_mode):
            raise ValueError("expected a recipe results directory")
    except FileNotFoundError:
        if not partial:
            raise
    required = {"launcher.log"}
    if not partial:
        required.update(RESULT_FILES)
    light_perf_files = LIGHT_PERF_FILES if tier == "light_perf" else ()
    for name in ("launcher.log", *RESULT_FILES, *OPTIONAL_FILES, *light_perf_files):
        yield source_dir / name, name in required


def _cluster_logs(log_dir: Path, job_name: str, run_attempt: str, *, monitor: bool):
    _check_dir_mode(log_dir, 0o700)
    setup = log_dir / "_setup"
    if os.path.lexists(setup):
        _check_dir_mode(setup, 0o700)
        yield setup / f"setup-{run_attempt}.log", False
    if job_name:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", job_name):
            raise ValueError("invalid cluster job name")
        job_dir = log_dir / job_name
    else:
        jobs = [
            entry
            for entry in log_dir.iterdir()
            if re.fullmatch(r"[a-z0-9][a-z0-9-]*", entry.name)
        ]
        if len(jobs) != 1:
            job_dir = setup
        else:
            job_dir = jobs[0]
    if os.path.lexists(job_dir):
        _check_dir_mode(job_dir, 0o700)
        for name in PIN_UT_CLUSTER_LOGS:
            yield job_dir / name, False
        # Recovered worker logs omit the artifact transport records in monitor.log.
        if monitor:
            yield job_dir / "monitor.log", False


def retain(environ) -> None:
    index = {
        "checkout_sha": environ["PPU_CI_SOURCE_SHA"],
        "tier": environ["TIER"],
        "model_key": environ["MODEL_KEY"],
        "run_id": environ["GITHUB_RUN_ID"],
        "attempt": environ["GITHUB_RUN_ATTEMPT"],
    }
    if (
        index["tier"] not in {"fast_sanity", "model_sanity", "light_perf", "pin_ut"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", index["model_key"])
        or not re.fullmatch(r"[0-9a-f]{40}", index["checkout_sha"])
        or not all(re.fullmatch(r"[0-9]+", index[key]) for key in ("run_id", "attempt"))
    ):
        raise ValueError("invalid retention metadata")

    root = Path(environ["PPU_CI_PRIVATE_RESULTS_ROOT"])
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("expected an absolute retention root")
    _check_dir_mode(root, 0o700, 0o755)
    # Check a configured legacy parent before resolve() can hide a symlink.
    if root.parts[-len(RETENTION_PREFIX) :] == RETENTION_PREFIX:
        _check_dir_mode(root.parent, 0o700, 0o755)
    root = root.resolve(strict=True)
    if root.parts[-len(RETENTION_PREFIX) :] == RETENTION_PREFIX:
        _check_dir_mode(root.parent, 0o700, 0o755)
        prefix = ()
    else:
        prefix = RETENTION_PREFIX
    archive_base = root.joinpath(*prefix, RETENTION_LEAF)
    for key in ("RUNNER_TEMP", "GITHUB_WORKSPACE"):
        ephemeral = Path(environ[key]).resolve()
        if any(
            ephemeral == target
            or ephemeral in target.parents
            or target in ephemeral.parents
            for target in (root, archive_base)
        ):
            raise ValueError("retention root must not be job-local")

    run_attempt = f"{index['run_id']}-{index['attempt']}"
    parent = root
    for component in prefix:
        parent /= component
        if not os.path.lexists(parent):
            parent.mkdir(mode=0o700, exist_ok=True)
        _check_dir_mode(parent, 0o700, 0o755)
    for component in (RETENTION_LEAF, run_attempt, index["tier"]):
        parent /= component
        if not os.path.lexists(parent):
            parent.mkdir(mode=0o700, exist_ok=True)
        _check_dir_mode(parent, 0o700)

    destination = parent / index["model_key"]
    if os.path.lexists(destination):
        raise FileExistsError("retention destination already exists")

    source_dir = Path(environ["PPU_CI_ARTIFACT_DIR"])
    pin_ut = index["tier"] == "pin_ut"
    if pin_ut:
        _check_dir_mode(source_dir, 0o700)
        worker_logs = [source_dir / name for name in PIN_UT_WORKER_LOGS]
        sources = [(log, False) for log in worker_logs]
        sources.extend(
            _cluster_logs(
                Path(environ["LOG_DIR"]),
                environ.get("JOB_NAME", ""),
                run_attempt,
                monitor=not any(log.exists() for log in worker_logs),
            )
        )
    else:
        partial = environ.get("RECIPE_OUTCOME") in ("failure", "cancelled")
        sources = list(_recipe_sources(source_dir, index["tier"], partial))
        if (
            partial
            and environ.get("LOG_DIR")
            and not (source_dir / "launcher.log").exists()
        ):
            sources = [(path, False) for path, _ in sources]
            sources.extend(
                _cluster_logs(
                    Path(environ["LOG_DIR"]),
                    environ.get("JOB_NAME", ""),
                    run_attempt,
                    monitor=True,
                )
            )
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=parent) as staging_dir:
        staging = Path(staging_dir)
        published = staging / index["model_key"]
        published.mkdir(mode=0o700)
        files = {}
        for source, required in sources:
            name = source.name
            try:
                mode = source.lstat().st_mode
            except FileNotFoundError:
                if not required:
                    continue
                raise
            if not stat.S_ISREG(mode):
                raise ValueError("expected a regular output file")
            copied = published / name
            if name == "monitor.log":
                with source.open("rb") as monitor, copied.open("wb") as output:
                    for line in monitor:
                        if ARTIFACT_FRAME.match(line):
                            continue
                        inline = ARTIFACT_FRAME_INLINE.search(line)
                        if inline is not None:
                            prefix = line[: inline.start()]
                            if prefix.strip():
                                output.write(
                                    prefix + (b"\n" if line.endswith(b"\n") else b"")
                                )
                            continue
                        output.write(line)
            else:
                shutil.copyfile(source, copied)
            copied.chmod(0o600)
            digest = hashlib.sha256()
            with copied.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[name] = digest.hexdigest()
        if (pin_ut or environ.get("LOG_DIR")) and not files:
            raise ValueError("no pin UT failure logs available")
        index_path = published / "index.json"
        index_path.write_text(
            json.dumps({**index, "files": files}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        index_path.chmod(0o600)
        published.rename(destination)


def main() -> int:
    os.umask(0o077)
    status = "not_configured"
    exit_code = 0
    if os.environ.get("PPU_CI_PRIVATE_RESULTS_ROOT"):
        try:
            retain(os.environ)
        except (OSError, ValueError, KeyError, RuntimeError):
            status = "failed"
            exit_code = 1
        else:
            status = "retained"
    else:
        print("::warning::private results retention not configured")

    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as outputs:
        outputs.write(f"retention={status}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
