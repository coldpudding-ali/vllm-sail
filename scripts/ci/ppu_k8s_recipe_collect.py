# SPDX-License-Identifier: Apache-2.0
"""Recover the allowlisted Recipe files from the private cluster monitor log."""

import base64
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

NONCE = os.environ["ART_NONCE"]
LOG_DIR = os.environ.get("LOG_DIR", "")
JOB_NAME = os.environ.get("JOB_NAME", "")
ARTIFACT_DIR = os.environ["PPU_CI_ARTIFACT_DIR"]
WORKER_OUTCOME = os.environ.get("WORKER_OUTCOME", "")

if not re.fullmatch(r"[0-9a-f]{32}", NONCE):
    raise SystemExit("Invalid artifact nonce")

os.umask(0o077)
art_path = Path(ARTIFACT_DIR)
if art_path.is_symlink():
    raise SystemExit("Artifact directory must not be a symlink")
art_path.mkdir(parents=True, exist_ok=True)
art_path.chmod(0o700)

TIER = os.environ.get("TIER", "fast_sanity")
ALLOW_RE = re.compile(
    r"^(results/summary\.json|provenance\.json|recipe-phase\.txt|"
    r"runtime-image-id\.txt|runtime-image-digest\.txt|runtime-fingerprint\.json|"
    r"results/gsm8k_per_question\.jsonl|results/vllm_serve_fast_2l\.log|"
    r"results/vllm_serve_fast_full\.log|results/vllm_serve_model_sanity\.log)$"
)
REQUIRED = {"results/summary.json", "provenance.json"}
if TIER in {"model_sanity", "light_perf"}:
    REQUIRED.add("runtime-fingerprint.json")
EXTRA = {
    "model_sanity": {"results/gsm8k.pending-review.json"},
    "light_perf": {
        "image-stack.json",
        "results/commands.json",
        "results/measurement.json",
        "results/prefill.json",
        "results/prefill.log",
    },
}.get(TIER, set())

if not LOG_DIR or not os.path.isdir(LOG_DIR) or os.path.islink(LOG_DIR):
    if WORKER_OUTCOME == "success":
        raise SystemExit("Missing K8s log_dir for successful worker")
    raise SystemExit(0)

if JOB_NAME:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", JOB_NAME):
        raise SystemExit("Invalid cluster job name")
    job_log_dir = Path(LOG_DIR) / JOB_NAME
else:
    matches = sorted(
        p
        for p in Path(LOG_DIR).iterdir()
        if p.name != "_setup" and p.is_dir() and not p.is_symlink()
    )
    job_log_dir = matches[0] if len(matches) == 1 else None

if job_log_dir is not None and job_log_dir.is_symlink():
    raise SystemExit("Invalid cluster job directory")

monitor_log = job_log_dir / "monitor.log" if job_log_dir is not None else None
if monitor_log is None or not monitor_log.exists():
    if WORKER_OUTCOME == "success":
        raise SystemExit("Missing worker monitor.log for successful worker")
    raise SystemExit(0)
if monitor_log.is_symlink() or not monitor_log.is_file():
    raise SystemExit("monitor.log must be a regular non-symlink file")

begin_re = re.compile(
    r"^SAIL_K8S_ARTIFACT_BUNDLE_BEGIN ([0-9a-f]{32}) sha256=([0-9a-f]{64}) bytes=([0-9]+)$"
)
chunk_re = re.compile(
    r"^SAIL_K8S_ARTIFACT_BUNDLE_CHUNK ([0-9a-f]{32}) ([0-9]+) ([A-Za-z0-9+/=]+)$"
)
end_re = re.compile(r"^SAIL_K8S_ARTIFACT_BUNDLE_END ([0-9a-f]{32}) chunks=([0-9]+)$")
err_re = re.compile(r"^SAIL_K8S_ARTIFACT_BUNDLE_ERROR ([0-9a-f]{32}) (.+)$")
ts_re = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z ")

raw_lines = [
    ln.rstrip("\r")
    for ln in monitor_log.read_text(encoding="utf-8", errors="replace").split("\n")
]
if raw_lines and raw_lines[-1] == "":
    raw_lines.pop()

worker_stream = [
    ln[len("[worker-0] ") :] for ln in raw_lines if ln.startswith("[worker-0] ")
]
failed_stream = []
in_w0_group = False
target_pod = f"{JOB_NAME}-worker-0" if JOB_NAME else None
for ln in raw_lines:
    if ln.startswith("::group::Failed worker log: "):
        pod_name = ln[len("::group::Failed worker log: ") :].strip()
        in_w0_group = (
            (pod_name == target_pod) if target_pod else pod_name.endswith("-worker-0")
        )
        continue
    if ln == "::endgroup::":
        in_w0_group = False
        continue
    if in_w0_group and ts_re.match(ln):
        failed_stream.append(ts_re.sub("", ln, count=1))

marker_inline_re = re.compile(
    rf"SAIL_K8S_ARTIFACT_BUNDLE_(?:BEGIN|CHUNK|END|ERROR) {NONCE}\b"
)


def _split_embedded_markers(lines):
    out = []
    for ln in lines:
        while ln:
            m = marker_inline_re.search(ln, 1)
            if not m:
                out.append(ln)
                break
            out.append(ln[: m.start()])
            ln = ln[m.start() :]
    return out


def _scan_stream(stream_lines):
    valid = []
    invalid = []
    plain = []
    in_bundle = False
    cur_meta = None
    cur_b64 = []
    expected_seq = 0

    def _reset():
        return False, None, [], 0

    for line in _split_embedded_markers(stream_lines):
        m_err = err_re.match(line)
        if m_err and m_err.group(1) == NONCE:
            raise SystemExit("K8s artifact packer error")
        m_begin = begin_re.match(line)
        if m_begin and m_begin.group(1) == NONCE:
            if in_bundle:
                invalid.append("Interrupted K8s artifact bundle before replay")
            in_bundle = True
            cur_meta = (m_begin.group(2), int(m_begin.group(3)))
            cur_b64 = []
            expected_seq = 0
            continue
        if in_bundle:
            m_chunk = chunk_re.match(line)
            if m_chunk and m_chunk.group(1) == NONCE:
                seq = int(m_chunk.group(2))
                if seq != expected_seq:
                    invalid.append("Out-of-order or missing K8s artifact chunk")
                    in_bundle, cur_meta, cur_b64, expected_seq = _reset()
                    continue
                cur_b64.append(m_chunk.group(3))
                expected_seq += 1
                continue
            m_end = end_re.match(line)
            if m_end and m_end.group(1) == NONCE:
                declared_sha, declared_bytes = cur_meta
                declared_chunks = int(m_end.group(2))
                b64_payload = "".join(cur_b64)
                got_seq = expected_seq
                in_bundle, cur_meta, cur_b64, expected_seq = _reset()
                if got_seq != declared_chunks:
                    invalid.append("K8s artifact bundle chunk count mismatch")
                    continue
                if declared_bytes > 32 * 1024 * 1024:
                    invalid.append("Artifact bundle exceeds 32 MiB size limit")
                    continue
                try:
                    candidate_tar = base64.b64decode(b64_payload, validate=True)
                except Exception:
                    invalid.append("Corrupt base64 in K8s artifact bundle")
                    continue
                if len(candidate_tar) != declared_bytes:
                    invalid.append("Artifact bundle byte length mismatch")
                    continue
                if hashlib.sha256(candidate_tar).hexdigest() != declared_sha:
                    invalid.append("Artifact bundle SHA-256 mismatch")
                    continue
                valid.append((declared_sha, candidate_tar))
                continue
            plain.append(line)
            continue
        plain.append(line)
    if in_bundle:
        invalid.append("Truncated K8s artifact bundle in monitor.log")
    return valid, invalid, plain


w_valid, w_invalid, w_plain = _scan_stream(worker_stream)
f_valid, f_invalid, f_plain = (
    _scan_stream(failed_stream) if failed_stream else ([], [], [])
)
all_valid = w_valid + f_valid
plain_lines = w_plain if (w_valid or (worker_stream and not f_valid)) else f_plain

raw_tar = None
if all_valid:
    if len({sha for sha, _ in all_valid}) > 1:
        raise SystemExit("Conflicting K8s artifact bundles for nonce")
    raw_tar = (w_valid[-1] if w_valid else f_valid[-1])[1]
elif w_invalid or f_invalid:
    raise SystemExit((w_invalid + f_invalid)[-1])
elif WORKER_OUTCOME == "success":
    raise SystemExit("Missing K8s artifact bundle for successful worker")

for child in list(art_path.iterdir()):
    if child.is_symlink() or not child.is_dir():
        child.unlink()
    else:
        shutil.rmtree(child)

stage_path = Path(tempfile.mkdtemp(prefix=".stage-", dir=art_path.parent))
try:

    def _safe_write_bytes(dest: Path, data: bytes) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        cur = dest.parent
        while cur != cur.parent:
            if cur.is_symlink():
                raise SystemExit("Refusing symlink directory in artifact path")
            if cur == stage_path:
                cur.chmod(0o700)
                break
            cur.chmod(0o700)
            cur = cur.parent
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)

    extracted = {}
    if raw_tar is not None:
        total_extracted = 0
        try:
            with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
                for member in tf.getmembers():
                    if (
                        member.issym()
                        or member.islnk()
                        or member.isdev()
                        or member.isfifo()
                        or not (member.isdir() or member.isreg())
                    ):
                        raise SystemExit("Disallowed tar entry type")
                    if member.isdir():
                        continue
                    if "\x00" in member.name or member.name.startswith("/"):
                        raise SystemExit("Unsafe tar entry path")
                    norm = posixpath.normpath(member.name)
                    if (
                        norm in ("", ".")
                        or norm.startswith("../")
                        or norm == ".."
                        or norm.startswith("/")
                    ):
                        raise SystemExit("Path traversal in tar archive")
                    if not ALLOW_RE.fullmatch(norm) and norm not in EXTRA:
                        raise SystemExit("Disallowed file in K8s artifact bundle")
                    if norm in extracted:
                        raise SystemExit("Duplicate file in K8s artifact bundle")
                    if (
                        member.size > 24 * 1024 * 1024
                        or total_extracted + member.size > 32 * 1024 * 1024
                    ):
                        raise SystemExit("Artifact file exceeds extraction budget")
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        raise SystemExit("Unreadable tar member")
                    data = fobj.read()
                    if len(data) != member.size:
                        raise SystemExit("Short read in tar archive")
                    total_extracted += len(data)
                    extracted[norm] = data
        except tarfile.TarError as exc:
            raise SystemExit("Corrupt gzip tar stream in K8s artifact bundle") from exc
    elif WORKER_OUTCOME == "success":
        raise SystemExit("Missing K8s artifact bundle for successful worker")

    if WORKER_OUTCOME == "success":
        missing = sorted(REQUIRED - set(extracted))
        if missing:
            raise SystemExit(f"Missing required K8s artifacts: {', '.join(missing)}")

    for rel_path, data in extracted.items():
        _safe_write_bytes(stage_path / rel_path, data)

    runtime_text = "\n".join(plain_lines) + ("\n" if plain_lines else "")
    _safe_write_bytes(stage_path / "runtime.log", runtime_text.encode("utf-8"))

    launcher_chunks = []
    candidates = sorted(Path(LOG_DIR).glob("_setup/setup-*.log")) + [
        job_log_dir / name
        for name in ("stage.log", "submit.log", "cleanup.log", "summary.log")
    ]
    for path in candidates:
        if path.exists():
            if path.is_symlink() or not path.is_file():
                raise SystemExit("Refusing non-regular phase log")
            launcher_chunks.append(path.read_bytes())
    _safe_write_bytes(stage_path / "launcher.log", b"".join(launcher_chunks))

    pod_status_path = job_log_dir / "pod-status.json"
    if (
        pod_status_path.exists()
        and not pod_status_path.is_symlink()
        and pod_status_path.is_file()
    ):
        try:
            pod_doc = json.loads(pod_status_path.read_text(encoding="utf-8"))
        except Exception:
            pod_doc = None
        if isinstance(pod_doc, dict):
            statuses = pod_doc.get("status", {}).get("containerStatuses", [])
            image_id_raw = next(
                (
                    c.get("imageID", "")
                    for c in statuses
                    if isinstance(c, dict)
                    and c.get("name") == "worker"
                    and c.get("imageID")
                ),
                "",
            )
            image_id_clean = image_id_raw.strip()
            m_dig = re.search(r"@(sha256:[0-9a-f]{64})$", image_id_clean)
            m_id = (
                None
                if m_dig
                else re.fullmatch(
                    r"(?:docker://|containerd://)?(sha256:[0-9a-f]{64})",
                    image_id_clean,
                )
            )
            if m_dig:
                dig_val = f"@{m_dig.group(1)}"
                if "runtime-image-digest.txt" not in extracted:
                    _safe_write_bytes(
                        stage_path / "runtime-image-digest.txt",
                        (dig_val + "\n").encode("utf-8"),
                    )
                for jname in ("runtime-fingerprint.json", "provenance.json"):
                    jpath = stage_path / jname
                    if jpath.is_file():
                        try:
                            jobj = json.loads(jpath.read_text(encoding="utf-8"))
                            if isinstance(jobj, dict) and not jobj.get(
                                "runtime_image_digest"
                            ):
                                jobj["runtime_image_digest"] = dig_val
                                jpath.write_text(
                                    json.dumps(jobj, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8",
                                )
                        except Exception:
                            pass
            elif m_id:
                id_val = m_id.group(1)
                if "runtime-image-id.txt" not in extracted:
                    _safe_write_bytes(
                        stage_path / "runtime-image-id.txt",
                        (id_val + "\n").encode("utf-8"),
                    )
                for jname in ("runtime-fingerprint.json", "provenance.json"):
                    jpath = stage_path / jname
                    if jpath.is_file():
                        try:
                            jobj = json.loads(jpath.read_text(encoding="utf-8"))
                            if isinstance(jobj, dict) and not jobj.get(
                                "runtime_image_id"
                            ):
                                jobj["runtime_image_id"] = id_val
                                jpath.write_text(
                                    json.dumps(jobj, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8",
                                )
                        except Exception:
                            pass

    for item in stage_path.iterdir():
        shutil.move(str(item), str(art_path / item.name))
finally:
    shutil.rmtree(stage_path, ignore_errors=True)
