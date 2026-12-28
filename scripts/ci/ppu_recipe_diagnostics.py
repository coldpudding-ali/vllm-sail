import json
import os
import re
import stat
import sys
from contextlib import ExitStack
from pathlib import Path

LOG_TAIL_LIMIT = 256 * 1024
SUMMARY_LIMIT = 1024 * 1024
PHASES = {
    "wheel_verification": "wheel_verification_failed",
    "runtime_dependencies": "runtime_dependencies_failed",
    "platform_check": "platform_check_failed",
    "model_cache_check": "model_cache_check_failed",
    "recipe_validation": "recipe_validation_failed",
    "light_perf_measurement": "light_perf_measurement_failed",
    "server_startup": "server_startup_failed",
    "server_readiness_timeout": "server_readiness_timeout",
    "chat_probe": "chat_probe_failed",
    "stream_probe": "stream_probe_failed",
    "stream_http_error": "stream_http_error",
    "stream_transport_error": "stream_transport_error",
    "stream_response_too_large": "stream_response_too_large",
    "stream_timeout": "stream_timeout",
    "invalid_stream_chunk": "invalid_stream_chunk",
    "truncated_stream": "truncated_stream",
    "missing_done": "missing_done",
    "empty_stream_content": "empty_stream_content",
    "gsm8k_eval": "gsm8k_eval_failed",
    "micro_e2e": "micro_e2e_failed",
}
# Light Perf publishes its own summary. Retention failures come from the
# trusted retention step, never from runtime diagnostic text.
MODEL_FAILURE_REASONS = frozenset(PHASES.values()).difference(
    {PHASES["light_perf_measurement"]}
) | {
    "gsm8k_gate_failed",
    "mla_metadata_shape_mismatch",
    "runtime_setup_failed",
    "unknown",
}

_MOUNT_MESSAGES = {
    "HF cache or GSM8K directory is unavailable in the mount probe": "mount_probe_cache_unavailable",
    "Mount probe found a missing or empty HF cache ref": "mount_probe_ref_missing",
    "Mount probe found an unsupported revision in the HF cache": "mount_probe_ref_unsupported",
    "Mount probe found an unavailable snapshot in the HF cache": "mount_probe_snapshot_missing",
    "Mount probe refused an aliased model cache": "mount_probe_cache_aliased",
    "Snapshot points outside the selected model cache": "mount_probe_snapshot_out_of_scope",
    "Resolved snapshot is not a permitted checkpoint mount": "mount_probe_target_out_of_scope",
    "Cannot resolve scoped 810E checkpoint in the mount probe": "mount_probe_catalog_unresolved",
    "Invalid mount probe input": "mount_probe_invalid_input",
}
MOUNT_PROBE_FAILURE_REASONS = frozenset(_MOUNT_MESSAGES.values()) | {
    "mount_probe_failed"
}
_JOB_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_LOG_PREFIX = re.compile(
    r"^(?:\[worker-0\] |\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d) )"
)


def mount_probe_failure_reason(log_dir: Path, job_name: str) -> str:
    """Classify only complete, known lines from the private probe log."""
    fallback = "mount_probe_failed"
    if not log_dir.is_absolute() or ".." in log_dir.parts:
        return fallback
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        with ExitStack() as stack:
            root = os.open(log_dir, flags)
            stack.callback(os.close, root)
            if not job_name:
                with os.scandir(root) as entries:
                    for entry in entries:
                        if _JOB_NAME.fullmatch(entry.name) and entry.is_dir(
                            follow_symlinks=False
                        ):
                            if job_name:
                                return fallback
                            job_name = entry.name
            if not _JOB_NAME.fullmatch(job_name):
                return fallback
            job = os.open(job_name, flags, dir_fd=root)
            stack.callback(os.close, job)
            fd = os.open(
                "monitor.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=job
            )
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return fallback
            offset = max(0, info.st_size - LOG_TAIL_LIMIT)
            data = os.pread(fd, LOG_TAIL_LIMIT, offset)
            if offset:
                # The bounded read may have started inside a longer line.
                data = data.partition(b"\n")[2]
    except (OSError, ValueError):
        return fallback
    for line in reversed(data.decode("utf-8", errors="replace").split("\n")):
        message = _LOG_PREFIX.sub("", line.removesuffix("\r"))
        if message in _MOUNT_MESSAGES:
            return _MOUNT_MESSAGES[message]
    return fallback


def _read_file(path: Path, limit: int, *, tail: bool = False) -> str:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or (not tail and info.st_size > limit):
            return ""
        with path.open("rb") as stream:
            if tail:
                stream.seek(max(0, info.st_size - limit))
            return stream.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def failure_reason(source: Path, tier: str) -> str:
    phase = _read_file(source / "recipe-phase.txt", 64).strip()
    results = source / "results"
    try:
        has_results = stat.S_ISDIR(results.lstat().st_mode)
    except OSError:
        has_results = False
    if has_results and tier == "model_sanity":
        try:
            summary = json.loads(_read_file(results / "summary.json", SUMMARY_LIMIT))
            if isinstance(summary, dict):
                accuracy = summary.get("accuracy")
                if isinstance(accuracy, dict) and accuracy.get("within_band") is False:
                    return "gsm8k_gate_failed"
                if summary.get("micro_e2e_passed") is False:
                    return "micro_e2e_failed"
        except (ValueError, RecursionError):
            pass
    if phase == "server_startup":
        if has_results:
            for label in (
                ("model_sanity",)
                if tier == "model_sanity"
                else ("fast_full", "fast_2l")
            ):
                server = _read_file(
                    results / f"vllm_serve_{label}.log", LOG_TAIL_LIMIT, tail=True
                )
                if not server:
                    continue
                if (
                    "mla_indexer.py" in server
                    and re.search(r"schedul(?:e|er)_metadata", server)
                    and re.search(
                        r"(?:tensor a \(2\).*tensor b \(4\)|tensor a \(4\).*tensor b \(2\)"
                        r"|expanded size of the tensor \(2\).*existing size \(4\))"
                        r" at non-singleton dimension 1",
                        server,
                    )
                ):
                    return "mla_metadata_shape_mismatch"
                break
    if phase in PHASES:
        return PHASES[phase]
    runtime = _read_file(source / "runtime.log", 1, tail=True)
    return "unknown" if runtime else "runtime_setup_failed"


if __name__ == "__main__":
    if sys.argv[1:] == ["--mount-probe"]:
        print(
            mount_probe_failure_reason(
                Path(os.environ.get("MOUNT_LOG_DIR", "")),
                os.environ.get("MOUNT_JOB_NAME", ""),
            )
        )
    else:
        print(failure_reason(Path(os.environ["PRIVATE_DIR"]), os.environ["TIER"]))
