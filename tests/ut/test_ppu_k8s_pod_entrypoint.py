# SPDX-License-Identifier: Apache-2.0
import base64
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts.ci import ppu_k8s_dgcache as dgcache

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "scripts" / "ci" / "ppu_k8s_pod_entrypoint.sh"
VLLM_SHA = "1" * 40
SAIL_SHA = "2" * 40
CANDIDATE_SHA = "3" * 40
ART_NONCE = "0123456789abcdef0123456789abcdef"


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _clean_host_device_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    }


def _setup_staged_workspace(tmp_path: Path, mode: str) -> tuple[Path, Path, Path]:
    staged = tmp_path / "staged"
    container_root = tmp_path / "container_root"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name in ("python", "python3"):
        py_shim = bin_dir / name
        py_shim.write_text(
            f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n',
            encoding="utf-8",
        )
        py_shim.chmod(0o755)

    src = staged / ".ppu-test-source-100-1"
    (src / ".github").mkdir(parents=True)
    (src / ".github" / "vllm-main-verified.commit").write_text(
        VLLM_SHA + "\n", encoding="utf-8"
    )
    (src / "scripts" / "ci").mkdir(parents=True)

    wheels = staged / ".ppu-test-wheels-100-1"
    wheels.mkdir(parents=True)
    (wheels / "wheel-manifest.json").write_text("{}\n", encoding="utf-8")

    upstream = staged / ".ppu-test-upstream-100-1"
    if mode in ("pin-ut", "upstream-reuse"):
        (upstream / "vllm").mkdir(parents=True)
        (upstream / "vllm" / "__init__.py").write_text("", encoding="utf-8")

    return staged, container_root, bin_dir


def _extract_stdout_bundle(stdout: str, nonce: str = ART_NONCE) -> dict[str, bytes]:
    begin_re = re.compile(
        r"^SAIL_K8S_ARTIFACT_BUNDLE_BEGIN ([0-9a-f]{32}) sha256=([0-9a-f]{64}) bytes=([0-9]+)$"
    )
    chunk_re = re.compile(
        r"^SAIL_K8S_ARTIFACT_BUNDLE_CHUNK ([0-9a-f]{32}) ([0-9]+) ([A-Za-z0-9+/=]+)$"
    )
    end_re = re.compile(
        r"^SAIL_K8S_ARTIFACT_BUNDLE_END ([0-9a-f]{32}) chunks=([0-9]+)$"
    )
    in_bundle = False
    sha = None
    size = None
    chunks = []
    expected_seq = 0
    found = None
    for line in stdout.splitlines():
        m_begin = begin_re.match(line)
        if m_begin and m_begin.group(1) == nonce:
            assert not in_bundle
            in_bundle = True
            sha = m_begin.group(2)
            size = int(m_begin.group(3))
            chunks = []
            expected_seq = 0
            continue
        if in_bundle:
            m_chunk = chunk_re.match(line)
            if m_chunk and m_chunk.group(1) == nonce:
                assert int(m_chunk.group(2)) == expected_seq
                chunks.append(m_chunk.group(3))
                expected_seq += 1
                continue
            m_end = end_re.match(line)
            if m_end and m_end.group(1) == nonce:
                assert expected_seq == int(m_end.group(2))
                found = (sha, size, "".join(chunks))
                in_bundle = False
                continue
            continue
    assert not in_bundle
    assert found is not None, f"Missing bundle in stdout:\n{stdout}"
    declared_sha, declared_size, b64_payload = found
    raw = base64.b64decode(b64_payload, validate=True)
    assert len(raw) == declared_size
    assert hashlib.sha256(raw).hexdigest() == declared_sha
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            assert not member.issym()
            assert not member.islnk()
            if member.isreg():
                members[member.name] = tf.extractfile(member).read()
    return members


def test_k8s_pod_entrypoint_bash_syntax():
    assert ENTRYPOINT.is_file()
    res = subprocess.run(
        ["bash", "-n", str(ENTRYPOINT)], capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
    text = ENTRYPOINT.read_text(encoding="utf-8")
    assert not re.search(r"\$\([^)]*<<['\"]?[A-Za-z0-9_]+['\"]?[^\n]*\|\|", text)


@pytest.mark.parametrize(
    "case", ["no-cursor", "cursor", "missing-git", "two-devices", "symlink-cursor"]
)
def test_k8s_bisect_stages_fetched_objects_and_packs_only_result(tmp_path, case):
    staged, root, bin_dir = _setup_staged_workspace(tmp_path, "ppu-probe-bisect")
    upstream = staged / ".ppu-test-upstream-100-1"
    upstream.mkdir()
    if case != "missing-git":
        (upstream / ".git").mkdir()  # no checked-out vllm/__init__.py
    cursor = staged / ".ppu-test-cursor-100-1"
    if case == "cursor":
        cursor.mkdir()
        (cursor / "cursor.json").write_text("{}")
    elif case == "symlink-cursor":
        cursor.symlink_to(upstream)
    _install_fake_torch(tmp_path, bin_dir, host_device_count=1)
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "SAIL_K8S_UPSTREAM_REL": upstream.name,
        "SAIL_K8S_CURSOR_REL": cursor.name
        if case in ("cursor", "symlink-cursor")
        else "",
        "TARGET_SHA": CANDIDATE_SHA,
        "CONTROL_SHA": VLLM_SHA,
        "FALLBACK_GREEN_SHAS": SAIL_SHA,
        "ACCEPTANCE_DIGEST": "a" * 64,
        "PPU_CI_DEVICE_COUNT": "2" if case == "two-devices" else "1",
        "NVIDIA_VISIBLE_DEVICES": "3",
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_WHEEL_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "PPU_CI_HF_HOME": str(tmp_path),
        "PPU_CI_DG_CACHE_DIR": str(tmp_path),
        "PPU_CI_RECIPE_HARDWARE": "zhenwu_m890",
        "TMPDIR": str(tmp_path),
    }
    # Exercise the actual nested probe command without installing or executing model code.
    (
        staged / env["SAIL_K8S_SOURCE_REL"] / "scripts/ci/ppu_upstream_post_merge.py"
    ).write_text("""
import json, os, subprocess, sys
from pathlib import Path
def arg(name):
    return sys.argv[sys.argv.index(name) + 1]
e = os.environ
work = Path(e["SAIL_BISECT_WORK_DIR"])
out = Path(arg("--output-json"))
assert arg("--vllm-repo") == e["SAIL_UPSTREAM_DIR"]
if sys.argv[1] == "bisect":
    assert out.parent not in work.parents and work != out.parent
    assert arg("--red-sha") == e["TARGET_SHA"] and arg("--last-green-sha") == e["CONTROL_SHA"]
    assert arg("--fallback-green-shas") == e["FALLBACK_GREEN_SHAS"]
    assert arg("--acceptance-digest") == e["ACCEPTANCE_DIGEST"]
    if e["SAIL_K8S_CURSOR_REL"]:
        assert Path(arg("--cursor-file")).read_text() == "{}"
    else:
        assert "--cursor-file" not in sys.argv
    probe = work / "probe.json"
    subprocess.run(["bash", "-c", arg("--probe-cmd")], check=True,
                   env={**e, "PROBE_RESULT_JSON": str(probe), "CANDIDATE_SHA": e["TARGET_SHA"]})
    out.write_bytes(probe.read_bytes())
else:
    assert sys.argv[1:3] == ["ppu-bisect-probe", "--in-container"]
    assert arg("--candidate-sha") == e["TARGET_SHA"] and Path(arg("--bisect-dir")) == work
    assert arg("--sail-root") == e["SAIL_ROOT"] and arg("--sail-wheels-dir") == e["SAIL_WHEELS_DIR"]
    assert e["CUDA_VISIBLE_DEVICES"] == "0" and e["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert e["HF_HOME"] == e["PPU_CI_HF_HOME"] and e["HF_HUB_OFFLINE"] == e["TRANSFORMERS_OFFLINE"] == "1"
    assert e["DG_JIT_CACHE_DIR"] == e["DG_CACHE_DIR"] == e["PPU_CI_DG_CACHE_DIR"]
    out.write_text(json.dumps({"tested": arg("--candidate-sha")}))
""")
    proc = subprocess.run(
        ["bash", str(ENTRYPOINT), "ppu-probe-bisect"],
        env=env,
        capture_output=True,
        text=True,
    )
    errors = {
        "missing-git": "missing .git",
        "two-devices": "requires one device",
        "symlink-cursor": "Invalid staged cursor",
    }
    if case in errors:
        assert proc.returncode == 2 and errors[case] in proc.stderr
    else:
        assert proc.returncode == 0, proc.stderr
        bundle = _extract_stdout_bundle(proc.stdout)
        assert set(bundle) == {"bisect-result.json"}, proc.stderr
        assert json.loads(bundle["bisect-result.json"]) == {"tested": CANDIDATE_SHA}
        assert not list(tmp_path.glob("ppu-probe-bisect.*"))


@pytest.mark.parametrize("bad_case", ["empty-hw-on-810e", "tmpdir-in-artifacts"])
def test_k8s_bisect_enforces_m890_capability_and_isolated_workdir(tmp_path, bad_case):
    staged, root, bin_dir = _setup_staged_workspace(tmp_path, "ppu-probe-bisect")
    upstream = staged / ".ppu-test-upstream-100-1"
    upstream.mkdir()
    (upstream / ".git").mkdir()
    _install_fake_torch(tmp_path, bin_dir, host_device_count=1)
    if bad_case == "empty-hw-on-810e":
        torch_init = tmp_path / "fake_torch_site" / "torch" / "__init__.py"
        torch_init.write_text(
            torch_init.read_text(encoding="utf-8").replace(
                "def get_device_capability(i): return (8, 9)",
                "def get_device_capability(i): return (8, 0)",
            ),
            encoding="utf-8",
        )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "SAIL_K8S_UPSTREAM_REL": upstream.name,
        "TARGET_SHA": CANDIDATE_SHA,
        "CONTROL_SHA": VLLM_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "NVIDIA_VISIBLE_DEVICES": "0",
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_WHEEL_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "PPU_CI_HF_HOME": str(tmp_path),
        "PPU_CI_DG_CACHE_DIR": str(tmp_path),
        "PPU_CI_RECIPE_HARDWARE": ""
        if bad_case == "empty-hw-on-810e"
        else "zhenwu_m890",
        "TMPDIR": str(root / "artifacts")
        if bad_case == "tmpdir-in-artifacts"
        else str(tmp_path),
    }
    (
        staged / env["SAIL_K8S_SOURCE_REL"] / "scripts/ci/ppu_upstream_post_merge.py"
    ).write_text("raise SystemExit(0)\n", encoding="utf-8")
    proc = subprocess.run(
        ["bash", str(ENTRYPOINT), "ppu-probe-bisect"],
        env=env,
        capture_output=True,
        text=True,
    )
    if bad_case == "empty-hw-on-810e":
        assert proc.returncode != 0
        assert "Expected zhenwu_m890 capability" in proc.stderr
    else:
        assert proc.returncode == 2
        assert "outside artifacts_dir" in proc.stderr


def _make_kernel(source, name, mtime):
    kernel = source / name
    (kernel / "nested").mkdir(parents=True)
    (kernel / "kernel.bin").write_bytes(b"a" * 4096)
    (kernel / "nested" / "metadata").write_bytes(b"b" * 4096)
    os.utime(kernel, (mtime, mtime))
    return kernel


def test_dgcache_publishes_whole_kernels_newest_first_within_budget(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    cache = tmp_path / "cache"
    warm = cache / "warm"
    warm.mkdir(parents=True)
    older = _make_kernel(source, "z-old", 100)
    newer = _make_kernel(source, "a-new", 200)
    large = _make_kernel(source, "oversize", 300)
    (large / "kernel.bin").write_bytes(b"x" * 8192)
    _make_kernel(source, ".scratch", 400)
    _make_kernel(source, "tmp-kernel", 500)
    (source / "alias").symlink_to(newer)
    inventory = dgcache._inventory

    def check_budget(path):
        assert path != older, "walk continued after budget exhaustion"
        return inventory(path)

    monkeypatch.setattr(dgcache, "_inventory", check_budget)
    dgcache.seed(source, cache, budget=8192)
    assert list(warm.iterdir()) == [warm / newer.name]
    assert (warm / newer.name / "kernel.bin").read_bytes() == b"a" * 4096
    assert (warm / newer.name / "nested" / "metadata").read_bytes() == b"b" * 4096
    assert not (cache / "pending_dir").exists()


@pytest.mark.parametrize("failure", ["scandir", "lstat", "copyfile", "mutation"])
def test_dgcache_discards_changed_kernel_and_continues(tmp_path, monkeypatch, failure):
    source = tmp_path / "source"
    cache = tmp_path / "cache"
    warm = cache / "warm"
    warm.mkdir(parents=True)
    good = _make_kernel(source, "stable", 100)
    bad = _make_kernel(source, "changing", 200)
    pending = cache / "pending_dir"
    if failure == "scandir":
        scandir = os.scandir

        def scan(path):
            if path == bad:
                raise PermissionError
            return scandir(path)

        monkeypatch.setattr(os, "scandir", scan)
    elif failure == "lstat":
        lstat = Path.lstat

        def inspect(path):
            if path == bad / "kernel.bin":
                raise FileNotFoundError
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", inspect)
    else:
        copyfile = dgcache.shutil.copyfile

        def copy(path, target, **kwargs):
            copyfile(path, target, **kwargs)
            if bad in path.parents:
                assert pending in target.parents
                assert not (warm / bad.name).exists()
                if failure == "copyfile":
                    raise OSError("writer evicted kernel")
                os.utime(path, (1, 1))

        monkeypatch.setattr(dgcache.shutil, "copyfile", copy)

    dgcache.seed(source, cache, budget=8192)
    assert list(warm.iterdir()) == [warm / good.name]
    assert not pending.exists()


@pytest.mark.parametrize(
    "mode,inner_script,extra_env",
    [
        (
            "pin-ut",
            "ppu_pin_ut.sh",
            {
                "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
                "PPU_CI_EXPECTED_VLLM_COMMIT": CANDIDATE_SHA,
                "PPU_CI_CANDIDATE_UPSTREAM_COMMIT": CANDIDATE_SHA,
            },
        ),
        (
            "upstream-reuse",
            "ppu_upstream_reuse.sh",
            {
                "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
            },
        ),
        *(
            (
                "recipe-sanity",
                "ppu_e2e_recipe_sanity.sh",
                {
                    "MODEL_ID": "zai-org/GLM-5",
                    "RECIPE_PATH": "tests/ppu/recipes/glm-5.3.yaml",
                    "POLICY_PATH": "tests/ppu/policy/models/glm-5.3.yaml",
                    "TIER": "fast_sanity",
                    "PPU_CI_QUEUE_S": "12",
                    "TEST_CACHE": cache,
                },
            )
            for cache in ("warm", "cold", "timeout")
        ),
        (
            "model-test",
            "ppu_e2e_smoke.sh",
            {
                "MODEL_ID": "Qwen/Qwen3-30B-A3B",
                "SERVED_NAME": "qwen3",
                "TP_SIZE": "1",
            },
        ),
    ],
)
def test_k8s_pod_entrypoint_dispatches_modes_preserves_cvd_and_packs_artifacts(
    tmp_path, mode, inner_script, extra_env
):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, mode)
    src = staged / ".ppu-test-source-100-1"

    hf_home = tmp_path / "hf_cache"
    (hf_home / "hub").mkdir(parents=True)
    ckpt_root = tmp_path / "checkpoints"
    ckpt_root.mkdir()
    dg_cache = tmp_path / "dg_cache"
    dg_cache.mkdir()
    (dg_cache / "warm").write_text("shared")
    (dg_cache / "alias").symlink_to(dg_cache / "warm")

    _write_exec(
        src / "scripts" / "ci" / inner_script,
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'test "${CUDA_VISIBLE_DEVICES:-}" = "3"\n'
        'test "${REQUIRE_PR_ARTIFACT:-}" = "true"\n'
        'test "${PPU_CI_SKIP_WHEEL_INSTALL:-}" = "false"\n'
        'test "${VLLM_USE_RUST_FRONTEND:-}" = "0"\n'
        'test "${VLLM_USE_RUST_BENCH:-}" = "0"\n'
        'if [[ "${TIER:-}" == fast_sanity ]]; then\n'
        '  test "$DG_CACHE_DIR" = "$DG_JIT_CACHE_DIR"\n'
        '  test "$DG_CACHE_DIR" != "$PPU_CI_DG_CACHE_DIR"\n'
        '  test ! -e "$(dirname "$DG_CACHE_DIR")/pending_dir"\n'
        '  if [[ "$TEST_CACHE" == warm ]]; then\n'
        '    test "$(cat "$DG_CACHE_DIR/warm")" = shared\n'
        "  else\n"
        '    test ! -e "$DG_CACHE_DIR/warm"\n'
        "  fi\n"
        '  test ! -L "$DG_CACHE_DIR/alias"\n'
        '  echo new > "$DG_CACHE_DIR/warm"\n'
        '  touch "$DG_CACHE_DIR/miss"\n'
        "fi\n"
        'out_dir="${UT_RESULTS_DIR:-${REUSE_RESULTS_DIR:-${RESULTS_DIR:-$(dirname "${SERVE_LOG}")}}}"\n'
        'mkdir -p "${out_dir}"\n'
        f'printf "mode={mode} cvd=%s vllm=%s sail=%s\\n" '
        '"$CUDA_VISIBLE_DEVICES" "$EXPECTED_VLLM_COMMIT" "$EXPECTED_SAIL_COMMIT" '
        '> "${out_dir}/probe.txt"\n'
        'ln -s /etc/passwd "${out_dir}/ignored-symlink.log"\n',
    )

    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "true",
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_HOME": str(hf_home),
        "PPU_CI_HF_HOME": str(hf_home),
        "PPU_CI_REUSE_CHECKPOINT_ROOT": str(ckpt_root),
        "PPU_CI_DG_CACHE_DIR": str(dg_cache),
        "TMPDIR": str(tmp_path),
        **extra_env,
    }
    if extra_env.get("TEST_CACHE") == "cold":
        env["PPU_CI_HF_HOME"] = str(tmp_path / "empty-hf")
        env["PPU_CI_DG_CACHE_DIR"] = str(tmp_path / "missing")
    elif extra_env.get("TEST_CACHE") == "timeout":
        _write_exec(
            bin_dir / "timeout",
            '#!/usr/bin/env bash\nmkdir -p "${!#}/pending_dir/kernel"\n'
            'touch "${!#}/pending_dir/kernel/partial" "$TMPDIR/timed-out"\nexit 124\n',
        )
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
    if extra_env.get("TEST_CACHE") == "timeout":
        assert (tmp_path / "timed-out").exists()
    assert (dg_cache / "warm").read_text() == "shared"
    assert not (dg_cache / "miss").exists()
    assert (Path(env["PPU_CI_HF_HOME"]) / "hub").is_dir()

    members = _extract_stdout_bundle(res.stdout)
    expected_key = "reuse/probe.txt" if mode == "upstream-reuse" else "probe.txt"
    assert expected_key in members
    assert "ignored-symlink.log" not in members
    assert "reuse/ignored-symlink.log" not in members
    expected_vllm = extra_env.get("PPU_CI_EXPECTED_VLLM_COMMIT", VLLM_SHA)
    assert (
        members[expected_key].decode("utf-8").strip()
        == f"mode={mode} cvd=3 vllm={expected_vllm} sail={SAIL_SHA}"
    )


@pytest.mark.parametrize(
    "tier,skip,timeout_minutes",
    [
        ("model_sanity", False, ""),
        ("model_sanity", True, ""),
        ("light_perf", False, ""),
        ("light_perf", True, ""),
        ("model_sanity", False, "195"),
        ("model_sanity", False, "001"),
    ],
)
def test_nightly_worker_install_mode_dataset_and_collector(
    tmp_path, tier, skip, timeout_minutes
):
    staged, root, bin_dir = _setup_staged_workspace(tmp_path, "recipe-sanity")
    dataset = tmp_path / "data"
    gsm = dataset / "datasets/vision/EvalScope/data/gsm8k/v2/gsm8k"
    gsm.mkdir(parents=True)
    (dataset / "hf_cache/hub").mkdir(parents=True)
    digest = "@sha256:" + "a" * 64
    _write_exec(
        bin_dir / "timeout",
        "#!/usr/bin/env bash\nset -eu\n"
        'test "$1 $2" = "--kill-after=15s 195m"\n'
        'shift 2\n"$@"\nexit 124\n',
    )
    _write_exec(
        staged / ".ppu-test-source-100-1/scripts/ci/ppu_e2e_recipe_sanity.sh",
        """#!/usr/bin/env bash
set -eu
test "$EXPECTED_VLLM_COMMIT" = "$PPU_CI_CANDIDATE_UPSTREAM_COMMIT"
test "$PRESET" = test-preset
test -d "$HF_HOME/hub"
if [[ "$PPU_CI_SKIP_WHEEL_INSTALL" == true ]]; then test -z "$WHEELS_DIR"; else test -f "$WHEELS_DIR/wheel-manifest.json"; fi
mkdir -p "$RESULTS_DIR/results"
for f in results/summary.json provenance.json runtime-fingerprint.json; do echo '{}' > "$RESULTS_DIR/$f"; done
if [[ "$TIER" == model_sanity ]]; then
  test -d "$GSM8K_DATASET_PATH"
  mkdir "$RESULTS_DIR/results/evalscope"
  echo private > "$RESULTS_DIR/results/evalscope/raw.txt"
  echo '{}' > "$RESULTS_DIR/results/gsm8k.pending-review.json"
else
  echo '{}' > "$RESULTS_DIR/results/measurement.json"
fi
""",
    )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "PPU_CI_CANDIDATE_UPSTREAM_COMMIT": CANDIDATE_SHA,
        "PPU_CI_SKIP_WHEEL_INSTALL": str(skip).lower(),
        "PPU_CI_RUNTIME_IMAGE_DIGEST": digest,
        "TIER": tier,
        "PRESET": "test-preset",
        "MODEL_ID": "org/model",
        "RECIPE_PATH": "recipe",
        "POLICY_PATH": "policy",
        "PPU_CI_DATASET_ROOT": str(dataset),
        "PPU_CI_DG_CACHE_DIR": str(tmp_path),
        "SAIL_K8S_RECIPE_TIMEOUT_MINUTES": timeout_minutes,
    }
    result = subprocess.run(
        ["bash", str(ENTRYPOINT), "recipe-sanity"],
        env=env,
        capture_output=True,
        text=True,
    )
    if skip and tier == "light_perf":
        assert result.returncode != 0 and "Prebuilt Nightly requires" in result.stderr
        return
    if timeout_minutes == "001":
        assert result.returncode == 2 and "must be a positive integer" in result.stderr
        return
    if timeout_minutes == "195":
        assert result.returncode == 124, result.stderr
        assert _extract_stdout_bundle(result.stdout)["results/summary.json"] == b"{}\n"
        return
    assert result.returncode == 0, result.stderr
    logs = tmp_path / "logs/worker"
    logs.mkdir(parents=True)
    (logs / "monitor.log").write_text(
        "\n".join("[worker-0] " + line for line in result.stdout.splitlines())
    )
    output = tmp_path / "collected"
    collect = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts/ci/ppu_k8s_recipe_collect.py")],
        env={
            **os.environ,
            "ART_NONCE": ART_NONCE,
            "LOG_DIR": str(logs.parent),
            "JOB_NAME": "worker",
            "WORKER_OUTCOME": "success",
            "PPU_CI_ARTIFACT_DIR": str(output),
            "TIER": tier,
        },
        capture_output=True,
        text=True,
    )
    assert collect.returncode == 0, collect.stderr
    assert not (output / "results/evalscope").exists()
    name = "gsm8k.pending-review.json" if tier == "model_sanity" else "measurement.json"
    for path in (f"results/{name}", "runtime-fingerprint.json", "results/summary.json"):
        assert json.loads((output / path).read_bytes()) == {}


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(
    "revision",
    ["a" * 40, "local-ci-20261029", "local", "local-20260731", "main", "A.B_" * 32],
)
@pytest.mark.parametrize("fast", [False, True])
def test_pr_mounts_are_scoped_or_refused(tmp_path, external, revision, fast):
    script = tmp_path / "entrypoint.sh"
    # Relocate the fixed infrastructure roots for the offline fixture, without
    # offering a workflow input or runtime env override for physical host paths.
    dataset = tmp_path / "datasets"
    script.write_text(
        re.sub(
            r"(?m)^dataset_root=.+$",
            f"dataset_root='{dataset}'",
            ENTRYPOINT.read_text(),
            count=1,
        )
    )
    out = tmp_path / "outputs"
    env = {
        **os.environ,
        "MODEL_ID": "example/model",
        "TIER": "fast_sanity" if fast else "model_sanity",
        "ART_NONCE": ART_NONCE,
        "GITHUB_OUTPUT": str(out),
    }
    missing = subprocess.run(
        ["bash", str(script), "recipe-mount-probe"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (
        missing.returncode != 0
        and not out.exists()
        and str(tmp_path) not in missing.stderr
    )
    model = dataset / "hf_cache/hub/models--example--model"
    (model / "refs").mkdir(parents=True)
    (model / "snapshots").mkdir()
    snapshot = model / "snapshots" / revision
    if external:
        checkpoint = dataset / "checkpoints/one-model"
        checkpoint.mkdir(parents=True)
        snapshot.symlink_to(checkpoint)
    else:
        snapshot.mkdir()
    if not fast:
        (dataset / "datasets/vision/EvalScope/data/gsm8k/v2/gsm8k").mkdir(parents=True)
    # This would reach the same directory if a revision could contain a path.
    (model / "refs/main").write_text(f"{revision}/.")
    invalid = subprocess.run(
        ["bash", str(script), "recipe-mount-probe"], env=env, capture_output=True
    )
    assert invalid.returncode == 2 and not invalid.stdout
    (model / "refs/main").write_bytes(f" \t{revision} \r\n".encode())
    if external:
        snapshot.unlink()
        snapshot.symlink_to(tmp_path)
        outside = subprocess.run(
            ["bash", str(script), "recipe-mount-probe"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert outside.returncode == 2 and not outside.stdout
        assert (
            outside.stderr.strip()
            == "Resolved snapshot is not a permitted checkpoint mount"
        )
        snapshot.unlink()
        snapshot.symlink_to(checkpoint)
    probe = subprocess.run(
        ["bash", str(script), "recipe-mount-probe"],
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )
    assert not out.exists()
    log_dir = tmp_path / "logs"
    job = log_dir / "mount-probe"
    job.mkdir(parents=True)
    receipt = f"[worker-0] {probe.stdout.rstrip()}"
    (job / "monitor.log").write_bytes(f"{receipt}\r\n{receipt}\n".encode())
    # The CPU orchestration container has the receipt, but no model NAS.
    dataset.rename(tmp_path / "worker-datasets")
    subprocess.run(
        ["bash", str(script), "recipe-fast-mounts" if fast else "recipe-mounts"],
        env={
            **env,
            "PR_CANDIDATE": "true",
            "MOUNT_LOG_DIR": str(log_dir),
            "MOUNT_JOB_NAME": job.name,
        },
        capture_output=True,
        check=True,
    )
    mounts = out.read_text().strip().removeprefix("volumes=").split(",")
    hf = dataset / "hf_cache"
    gsm = dataset / "datasets/vision/EvalScope/data/gsm8k/v2/gsm8k"
    dg = "/nas_aisw/vllmci_dgcache"
    expected = (
        [f"{dg}:{dg}:ro", f"{model}:{model}:ro"]
        if fast
        else [f"{hf}:{hf}:ro", f"{gsm}:{gsm}:ro", f"{dg}:{dg}:rw"]
    )
    if external:
        expected.append(f"{checkpoint}:{checkpoint}:ro")
    assert mounts == expected


@pytest.mark.parametrize("hardware", ["zhenwu_m890", "zhenwu_810e"])
def test_pr_fast_sanity_policy_mounts(tmp_path, hardware):
    from scripts.ci.ppu_e2e_select import build_recipe_matrix
    from scripts.ci.ppu_recipe import resolve_recipe

    models = build_recipe_matrix("", hardware=hardware, include_all=True)["include"]
    defaults = build_recipe_matrix("", hardware=hardware, pr_default=True)["include"]
    assert defaults and all(model in models for model in defaults)
    dataset = tmp_path.resolve() / "datasets"
    hub = dataset / "hf_cache/hub"
    hub.mkdir(parents=True)
    script = tmp_path / "entrypoint.sh"
    script.write_text(
        ENTRYPOINT.read_text().replace("/nas_aisw/datasets", str(dataset))
    )
    catalog = ENTRYPOINT.with_name("ppu_recipe_810e_checkpoints.json")
    script.with_name(catalog.name).write_bytes(catalog.read_bytes())
    entries = json.loads(catalog.read_text())
    job = tmp_path / "probe"
    job.mkdir()
    dg = "/nas_aisw/vllmci_dgcache"
    for model in models:
        model_id = model["model_id"]
        resolved = resolve_recipe(
            ROOT / model["recipe_path"],
            policy_path=ROOT / model["policy_path"],
            tier="fast_sanity",
            variant=model["variant"],
            preset=model.get("preset"),
        )
        assert resolved["dummy_weights"] and resolved["resolved_model"] == model_id
        argv = resolved["argv"]
        if "--tokenizer" in argv:
            assert argv[argv.index("--tokenizer") + 1] == model_id
        if hardware == "zhenwu_810e" and model_id in entries:
            entry = entries[model_id]
            relative = (
                entry.get("path")
                or f"LLM/{model_id.split('/')[0]}/v1/{entry['checkpoint_name']}"
            )
            mount = dataset / "checkpoints" / relative
            mount.mkdir(parents=True, exist_ok=True)
            (mount / "config.json").write_text("{}")
        else:
            mount = hub / ("models--" + model_id.replace("/", "--"))
            (mount / "refs").mkdir(parents=True, exist_ok=True)
            (mount / "refs/main").write_text("a" * 40)
            (mount / "snapshots" / ("a" * 40)).mkdir(parents=True, exist_ok=True)
        output = tmp_path / model["key"]
        env = {
            **os.environ,
            "MODEL_ID": model_id,
            "ART_NONCE": ART_NONCE,
            "TIER": "fast_sanity",
            "PR_CANDIDATE": "true",
            "PPU_CI_RECIPE_HARDWARE": hardware,
            "MOUNT_JOB_NAME": job.name,
            "MOUNT_LOG_DIR": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
        }
        receipt = subprocess.check_output(
            ["bash", script, "recipe-mount-probe"], env=env, text=True
        )
        (job / "monitor.log").write_text(f"[worker-0] {receipt}")
        subprocess.run(["bash", script, "recipe-fast-mounts"], env=env, check=True)
        assert output.read_text() == f"volumes={dg}:{dg}:ro,{mount}:{mount}:ro\n"


def test_fast_sanity_810e_int8_snapshot_diagnostics(tmp_path):
    dataset = tmp_path.resolve() / "datasets"
    script = tmp_path / "entrypoint.sh"
    script.write_text(
        ENTRYPOINT.read_text().replace("/nas_aisw/datasets", str(dataset))
    )
    model = "T-HEAD/DeepSeek-V4-Flash-0731-W8A8-INT8"
    env = {
        **os.environ,
        "MODEL_ID": model,
        "ART_NONCE": ART_NONCE,
        "TIER": "fast_sanity",
        "PPU_CI_RECIPE_HARDWARE": "zhenwu_810e",
    }
    cache = dataset / "hf_cache/hub" / ("models--" + model.replace("/", "--"))
    (cache / "refs").mkdir(parents=True)
    (cache / "snapshots").mkdir()
    ref = cache / "refs/main"
    revision = "local-ci-20261029"
    checkpoint = dataset / "checkpoints/LLM/T-HEAD/v4" / model.split("/")[1]
    (cache / "snapshots" / revision).symlink_to(checkpoint)
    command = ["bash", script, "recipe-mount-probe"]

    def rejected(reason, **overrides):
        result = subprocess.run(
            command, env={**env, **overrides}, capture_output=True, text=True
        )
        assert result.returncode == 2 and not result.stdout
        assert reason in result.stderr and str(tmp_path) not in result.stderr

    rejected("Invalid mount probe input", MODEL_ID="../bad")
    rejected("Invalid mount probe input", ART_NONCE="")
    rejected("missing or empty")
    for value in ("", " \t\r\n"):
        ref.write_text(value)
        rejected("missing or empty")
    for value in ("..", "bad..ref", "invalid/ref", "x" * 129, ".hidden", "two words"):
        ref.write_text(value)
        rejected("unsupported revision")
    ref.write_text(revision)
    rejected("unavailable snapshot")
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    receipt = subprocess.check_output(command, env=env, text=True)
    assert receipt == f"PPU_RECIPE_MOUNT {ART_NONCE} {checkpoint}\n"
    sibling = cache.with_name("models--other--model")
    sibling.mkdir()
    (cache / "snapshots/main").symlink_to(sibling)
    ref.write_text("main")
    rejected("Snapshot points outside the selected model cache")
    ref.write_text(revision)
    alias = cache.rename(cache.with_name("alias"))
    cache.symlink_to(alias)
    rejected("aliased model cache")


def test_fast_sanity_trusted_mounts_and_pr_rejection(tmp_path):
    out = tmp_path / "outputs"
    env = {**os.environ, "MODEL_ID": "org/model", "GITHUB_OUTPUT": str(out)}
    command = ["bash", ENTRYPOINT, "recipe-fast-mounts"]
    subprocess.run(command, env={**env, "PR_CANDIDATE": "false"}, check=True)
    assert out.read_text() == (
        "volumes=/nas_aisw/datasets:/nas_aisw/datasets:ro,"
        "/nas_aisw/vllmci_dgcache:/nas_aisw/vllmci_dgcache:rw\n"
    )
    out.unlink()
    for model in ("org/model", "org/..", "org/name:/host:rw", "org/name\nvolumes=bad"):
        result = subprocess.run(
            command, env={**env, "PR_CANDIDATE": "true", "MODEL_ID": model}
        )
        assert result.returncode != 0 and not out.exists()


@pytest.mark.parametrize(
    "receipt",
    [
        "",
        f"[worker-0] PPU_RECIPE_MOUNT {'0' * 32} -\n",
        f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} /nas_aisw/datasets\n",
        f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} /nas_aisw/datasets/checkpoints/../hf_cache\n",
        f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} -\n"
        f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} /nas_aisw/datasets/checkpoints/another\n",
    ],
)
def test_pr_nightly_rejects_missing_or_invalid_mount_receipt(tmp_path, receipt):
    job = tmp_path / "mount-probe"
    job.mkdir()
    (job / "monitor.log").write_text(receipt)
    out = tmp_path / "outputs"
    result = subprocess.run(
        ["bash", str(ENTRYPOINT), "recipe-mounts"],
        env={
            **os.environ,
            "ART_NONCE": ART_NONCE,
            "PR_CANDIDATE": "true",
            "MOUNT_LOG_DIR": str(tmp_path),
            "MOUNT_JOB_NAME": job.name,
            "GITHUB_OUTPUT": str(out),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert not out.exists()
    assert str(tmp_path) not in result.stderr


@pytest.mark.parametrize(
    "case", ["single", "alias", "ambiguous", "outside", "unsafe", "missing", "m890"]
)
def test_pr_nightly_810e_checkpoint_mount_fails_closed(tmp_path, case):
    dataset = tmp_path.resolve() / "datasets"
    (dataset / "hf_cache/hub").mkdir(parents=True)
    (dataset / "datasets/vision/EvalScope/data/gsm8k/v2/gsm8k").mkdir(parents=True)
    script = tmp_path / "entrypoint.sh"
    script.write_text(
        re.sub(
            r"(?m)^dataset_root=.+$",
            f"dataset_root='{dataset}'",
            ENTRYPOINT.read_text(),
            count=1,
        )
    )
    catalog = ENTRYPOINT.with_name("ppu_recipe_810e_checkpoints.json")
    script.with_name(catalog.name).write_bytes(catalog.read_bytes())
    model = "Qwen/Qwen3.8-Flash-Next"
    checkpoint_name = json.loads(catalog.read_text())[model]["checkpoint_name"]
    namespace = dataset / "checkpoints/LLM/Qwen"
    checkpoint = (
        namespace / ("bad path" if case == "unsafe" else "v1") / checkpoint_name
    )
    checkpoint.parent.mkdir(parents=True)
    if case == "outside":
        target = tmp_path / "outside"
        target.mkdir()
        (target / "config.json").write_text("{}")
        checkpoint.symlink_to(target, target_is_directory=True)
    elif case != "missing":
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
    if case in {"ambiguous", "alias"}:
        second = namespace / "v2" / checkpoint_name
        second.parent.mkdir()
        if case == "alias":
            second.symlink_to(checkpoint, target_is_directory=True)
        else:
            second.mkdir()
            (second / "config.json").write_text("{}")
    out = tmp_path / "outputs"
    result = subprocess.run(
        ["bash", str(script), "recipe-mount-probe"],
        env={
            **os.environ,
            "MODEL_ID": model,
            "ART_NONCE": ART_NONCE,
            "PPU_CI_RECIPE_HARDWARE": "zhenwu_m890"
            if case == "m890"
            else "zhenwu_810e",
            "GITHUB_OUTPUT": str(out),
        },
        capture_output=True,
        text=True,
    )
    if case in {"single", "alias"}:
        assert result.returncode == 0, result.stderr
        assert result.stdout == f"PPU_RECIPE_MOUNT {ART_NONCE} {checkpoint}\n"
    else:
        assert result.returncode == 2 and not out.exists()
        assert str(tmp_path) not in result.stderr


def test_k8s_pod_entrypoint_collects_smoke_serve_log_from_tmp(tmp_path):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "model-test")
    src = staged / ".ppu-test-source-100-1"
    hf_home = tmp_path / "hf_cache"
    (hf_home / "hub").mkdir(parents=True)
    smoke_log = tmp_path / "vllm_serve.log"

    _write_exec(
        src / "scripts" / "ci" / "ppu_e2e_smoke.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "smoke-serve-ok\\n" > "{smoke_log}"\n',
    )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "SAIL_K8S_SMOKE_SERVE_LOG": str(smoke_log),
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "true",
        "NVIDIA_VISIBLE_DEVICES": "0",
        "HF_HOME": str(hf_home),
        "MODEL_ID": "Qwen/Qwen3-30B-A3B",
        "SERVED_NAME": "qwen3",
        "TP_SIZE": "1",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "model-test"], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
    members = _extract_stdout_bundle(res.stdout)
    assert members == {"serve.log": b"smoke-serve-ok\n"}


def test_k8s_pod_entrypoint_packs_partial_artifacts_on_failure(tmp_path):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "pin-ut")
    src = staged / ".ppu-test-source-100-1"
    _write_exec(
        src / "scripts" / "ci" / "ppu_pin_ut.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'echo "partial-log" > "${UT_RESULTS_DIR}/pin-ut.log"\n'
        "exit 17\n",
    )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "NVIDIA_VISIBLE_DEVICES": "0",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "pin-ut"], env=env, capture_output=True, text=True
    )
    assert res.returncode == 17
    members = _extract_stdout_bundle(res.stdout)
    assert members == {"pin-ut.log": b"partial-log\n"}


@pytest.mark.parametrize(
    "mode,overrides,expected_err",
    [
        ("unknown", {}, "Unknown K8s pod runtime mode"),
        ("pin-ut", {"SAIL_K8S_SOURCE_REL": "../escape"}, "Invalid SAIL_K8S_SOURCE_REL"),
        ("pin-ut", {"PPU_CI_DEVICE_COUNT": "0"}, "PPU_CI_DEVICE_COUNT must be between"),
        (
            "upstream-reuse",
            {"PPU_CI_DEVICE_COUNT": "9"},
            "PPU_CI_DEVICE_COUNT must be between",
        ),
        (
            "pin-ut",
            {"SAIL_K8S_ART_NONCE": "not-a-valid-hex-nonce"},
            "SAIL_K8S_ART_NONCE must be a 32-character lowercase hex nonce",
        ),
    ],
)
def test_k8s_pod_entrypoint_rejects_invalid_inputs(
    tmp_path, mode, overrides, expected_err
):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "pin-ut")
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "NVIDIA_VISIBLE_DEVICES": "0",
        **overrides,
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode], env=env, capture_output=True, text=True
    )
    assert res.returncode != 0
    assert expected_err in res.stderr


def test_k8s_pod_entrypoint_packs_large_junit_xml_without_truncation(tmp_path):
    import xml.etree.ElementTree as ET

    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "pin-ut")
    src = staged / ".ppu-test-source-100-1"
    row = '<testcase classname="suite" name="test_case_' + ("x" * 180) + '"/>\n'
    repeat = (4_200_000 // len(row)) + 10
    xml_body = (
        f'<testsuite tests="{repeat}">\n' + (row * repeat) + "</testsuite>\n"
    ).encode("utf-8")
    assert len(xml_body) > 4 * 1024 * 1024
    raw_xml = tmp_path / "large-pin-ut.xml"
    raw_xml.write_bytes(xml_body)

    _write_exec(
        src / "scripts" / "ci" / "ppu_pin_ut.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'cp "{raw_xml}" "${{UT_RESULTS_DIR}}/pin-ut.xml"\n',
    )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "NVIDIA_VISIBLE_DEVICES": "0",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "pin-ut"], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
    members = _extract_stdout_bundle(res.stdout)
    assert members["pin-ut.xml"] == xml_body
    root = ET.fromstring(members["pin-ut.xml"].decode("utf-8"))
    assert root.tag == "testsuite"


def test_k8s_pod_entrypoint_rejects_oversized_structured_artifact(tmp_path):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "pin-ut")
    src = staged / ".ppu-test-source-100-1"
    _write_exec(
        src / "scripts" / "ci" / "ppu_pin_ut.sh",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'truncate -s 25165888 "${UT_RESULTS_DIR}/pin-ut.xml" 2>/dev/null || '
        'dd if=/dev/zero of="${UT_RESULTS_DIR}/pin-ut.xml" bs=1 seek=25165887 count=1 status=none\n',
    )
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "NVIDIA_VISIBLE_DEVICES": "0",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "pin-ut"], env=env, capture_output=True, text=True
    )
    assert res.returncode != 0
    assert (
        f"SAIL_K8S_ARTIFACT_BUNDLE_ERROR {ART_NONCE} oversized_structured_artifact"
        in res.stdout
    )


def _install_fake_torch(
    tmp_path: Path,
    bin_dir: Path,
    *,
    host_device_count: int,
    uuids: list[str] | None = None,
) -> None:
    site_dir = tmp_path / "fake_torch_site"
    pkg_dir = site_dir / "torch"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    uuids_literal = repr(uuids or [])
    (pkg_dir / "__init__.py").write_text(
        "import os\n\n"
        "class _Cuda:\n"
        f"    _host_count = {host_device_count}\n"
        f"    _uuids = {uuids_literal}\n\n"
        "    @staticmethod\n"
        "    def get_device_capability(i): return (8, 9)\n\n"
        "    @classmethod\n"
        "    def device_count(cls) -> int:\n"
        '        raw = os.environ.get("CUDA_VISIBLE_DEVICES")\n'
        "        if raw is None:\n"
        "            return cls._host_count\n"
        "        s = raw.strip()\n"
        '        if s in ("", "-1", "void", "none", "NoDevFiles"):\n'
        "            return 0\n"
        '        tokens = [t.strip() for t in s.split(",") if t.strip()]\n'
        "        if not tokens:\n"
        "            return 0\n"
        "        if all(t.isdigit() for t in tokens):\n"
        "            indices = [int(t) for t in tokens]\n"
        "            if len(set(indices)) != len(indices):\n"
        "                return 0\n"
        "            if all(0 <= idx < cls._host_count for idx in indices):\n"
        "                return len(indices)\n"
        "            return 0\n"
        "        if all(t in cls._uuids for t in tokens) and len(set(tokens)) == len(tokens):\n"
        "            return len(tokens)\n"
        "        return 0\n\n"
        "cuda = _Cuda()\n",
        encoding="utf-8",
    )
    for name in ("python", "python3"):
        py_shim = bin_dir / name
        py_shim.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ "${1:-}" == "-I" && "${2:-}" == "-B" && ( "${3:-}" == "-c" || "${4:-}" == zhenwu_m890 ) ]]; then\n'
            f'  export PYTHONPATH="{site_dir}${{PYTHONPATH:+:${{PYTHONPATH}}}}"\n'
            f'  shift 2; exec "{sys.executable}" -B "$@"\n'
            "fi\n"
            f'exec "{sys.executable}" "$@"\n',
            encoding="utf-8",
        )
        py_shim.chmod(0o755)


@pytest.mark.parametrize(
    "mode,device_count,host_device_count,device_env,expected_cuda",
    [
        # Isolated non-privileged K8s pods: container only exposes the K allocated
        # devices at 0..K-1 even when NVIDIA_VISIBLE_DEVICES carries host indices.
        ("pin-ut", "1", 1, {"NVIDIA_VISIBLE_DEVICES": "3"}, "0"),
        ("upstream-reuse", "1", 1, {"NVIDIA_VISIBLE_DEVICES": "3"}, "0"),
        ("upstream-reuse", "2", 2, {"NVIDIA_VISIBLE_DEVICES": "6,7"}, "0,1"),
        ("recipe-sanity", "1", 1, {"NVIDIA_VISIBLE_DEVICES": "3"}, "0"),
        ("model-test", "1", 1, {"NVIDIA_VISIBLE_DEVICES": "3"}, "0"),
        ("recipe-sanity", "2", 2, {"NVIDIA_VISIBLE_DEVICES": "6,7"}, "0,1"),
        ("model-test", "2", 2, {"NVIDIA_VISIBLE_DEVICES": "6,7"}, "0,1"),
        ("recipe-sanity", "4", 4, {"NVIDIA_VISIBLE_DEVICES": "4,5,6,7"}, "0,1,2,3"),
        (
            "recipe-sanity",
            "2",
            2,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "0,1"},
            "0,1",
        ),
        (
            "model-test",
            "1",
            1,
            {"NVIDIA_VISIBLE_DEVICES": "all", "CUDA_VISIBLE_DEVICES": "PPU-card3"},
            "PPU-card3",
        ),
        # Privileged / unisolated containers: host exposes all 8 cards, so host
        # physical indices must be preserved in CUDA_VISIBLE_DEVICES.
        ("pin-ut", "1", 8, {"NVIDIA_VISIBLE_DEVICES": "3"}, "3"),
        ("recipe-sanity", "2", 8, {"NVIDIA_VISIBLE_DEVICES": "6,7"}, "6,7"),
        (
            "model-test",
            "1",
            8,
            {"NVIDIA_VISIBLE_DEVICES": "all", "CUDA_VISIBLE_DEVICES": "3"},
            "3",
        ),
        (
            "recipe-sanity",
            "2",
            8,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "6, 7"},
            "6,7",
        ),
        # Fallback when torch is unavailable in the runtime probe: allow only
        # identity mappings (host ordinals already equal 0..K-1) or explicit CUDA_VISIBLE_DEVICES.
        ("pin-ut", "1", None, {"NVIDIA_VISIBLE_DEVICES": "0"}, "0"),
        ("pin-ut", "1", None, {"CUDA_VISIBLE_DEVICES": "3"}, "3"),
    ],
)
def test_k8s_pod_entrypoint_resolves_visible_device_assignments(
    tmp_path, mode, device_count, host_device_count, device_env, expected_cuda
):
    script_map = {
        "pin-ut": "ppu_pin_ut.sh",
        "upstream-reuse": "ppu_upstream_reuse.sh",
        "recipe-sanity": "ppu_e2e_recipe_sanity.sh",
        "model-test": "ppu_e2e_smoke.sh",
    }
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, mode)
    if host_device_count is not None:
        _install_fake_torch(
            tmp_path,
            bin_dir,
            host_device_count=host_device_count,
            uuids=["PPU-card3"],
        )
    src = staged / ".ppu-test-source-100-1"
    hf_home = tmp_path / "hf_cache"
    (hf_home / "hub").mkdir(parents=True)
    ckpt_root = tmp_path / "checkpoints"
    ckpt_root.mkdir()
    dg_cache = tmp_path / "dg_cache"
    dg_cache.mkdir()

    _write_exec(
        src / "scripts" / "ci" / script_map[mode],
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'out_dir="${UT_RESULTS_DIR:-${REUSE_RESULTS_DIR:-${RESULTS_DIR:-$(dirname "${SERVE_LOG}")}}}"\n'
        'mkdir -p "${out_dir}"\n'
        'printf "CUDA=%s NVIDIA=%s\\n" "${CUDA_VISIBLE_DEVICES-<unset>}" "${NVIDIA_VISIBLE_DEVICES-<unset>}" > "${out_dir}/devices.txt"\n',
    )

    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": device_count,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "HF_HOME": str(hf_home),
        "PPU_CI_HF_HOME": str(hf_home),
        "PPU_CI_REUSE_CHECKPOINT_ROOT": str(ckpt_root),
        "PPU_CI_DG_CACHE_DIR": str(dg_cache),
        "MODEL_ID": "Qwen/Qwen3-30B-A3B",
        "SERVED_NAME": "qwen3",
        "TP_SIZE": device_count,
        "RECIPE_PATH": "tests/ppu/recipes/glm-5.3.yaml",
        "POLICY_PATH": "tests/ppu/policy/models/glm-5.3.yaml",
        **device_env,
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
    members = _extract_stdout_bundle(res.stdout)
    expected_key = "reuse/devices.txt" if mode == "upstream-reuse" else "devices.txt"
    assert (
        members[expected_key].decode("utf-8").strip()
        == f"CUDA={expected_cuda} NVIDIA=void"
    )


@pytest.mark.parametrize(
    "device_count,host_device_count,device_env,expected_err",
    [
        ("1", None, {}, "No visible PPU devices assigned"),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "all"},
            "No visible PPU devices assigned",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "void"},
            "No visible PPU devices assigned",
        ),
        (
            "1",
            None,
            {"CUDA_VISIBLE_DEVICES": ""},
            "No visible PPU devices assigned",
        ),
        (
            "1",
            None,
            {"CUDA_VISIBLE_DEVICES": "none"},
            "No visible PPU devices assigned",
        ),
        (
            "2",
            8,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "0,1"},
            "Conflicting visible device assignments",
        ),
        (
            "2",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "0,1"},
            "Conflicting visible device assignments",
        ),
        (
            "2",
            8,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "4,5"},
            "Conflicting visible device assignments",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "void", "CUDA_VISIBLE_DEVICES": "3"},
            "Conflicting visible device assignments",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": ""},
            "Conflicting visible device assignments",
        ),
        (
            "2",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "3"},
            "does not match PPU_CI_DEVICE_COUNT",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "6,7", "CUDA_VISIBLE_DEVICES": "0"},
            "does not match PPU_CI_DEVICE_COUNT",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "6,7"},
            "does not match PPU_CI_DEVICE_COUNT",
        ),
        ("2", None, {"NVIDIA_VISIBLE_DEVICES": "3,3"}, "Duplicate device token"),
        (
            "1",
            None,
            {"CUDA_VISIBLE_DEVICES": "all"},
            "Wildcard 'all' is not supported",
        ),
        ("1", None, {"NVIDIA_VISIBLE_DEVICES": "3,bad!"}, "Invalid device token"),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "3,"},
            "Malformed empty device entry",
        ),
        (
            "1",
            0,
            {"NVIDIA_VISIBLE_DEVICES": "3"},
            "Container exposes 0 PPU device(s), expected at least 1",
        ),
        (
            "4",
            2,
            {"NVIDIA_VISIBLE_DEVICES": "4,5,6,7"},
            "Container exposes 2 PPU device(s), expected at least 4",
        ),
        (
            "1",
            1,
            {"NVIDIA_VISIBLE_DEVICES": "all", "CUDA_VISIBLE_DEVICES": "3"},
            "CUDA_VISIBLE_DEVICES=3 exposes 0 PPU device(s), expected 1",
        ),
        (
            "1",
            1,
            {"NVIDIA_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"},
            "CUDA_VISIBLE_DEVICES=3 exposes 0 PPU device(s), expected 1",
        ),
        (
            "1",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "3"},
            "Unable to probe container PPU isolation to safely map NVIDIA_VISIBLE_DEVICES=3",
        ),
        (
            "2",
            None,
            {"NVIDIA_VISIBLE_DEVICES": "6,7"},
            "Unable to probe container PPU isolation to safely map NVIDIA_VISIBLE_DEVICES=6,7",
        ),
    ],
)
def test_k8s_pod_entrypoint_rejects_missing_or_conflicting_devices(
    tmp_path, device_count, host_device_count, device_env, expected_err
):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, "model-test")
    if host_device_count is not None:
        _install_fake_torch(tmp_path, bin_dir, host_device_count=host_device_count)
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": device_count,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        **device_env,
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), "model-test"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert expected_err in res.stderr


@pytest.mark.parametrize(
    "mode", ["pin-ut", "upstream-reuse", "recipe-sanity", "model-test"]
)
def test_k8s_pod_entrypoint_fails_closed_when_probe_unavailable_for_host_remap(
    tmp_path, mode
):
    staged, container_root, bin_dir = _setup_staged_workspace(tmp_path, mode)
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(container_root),
        "SAIL_K8S_SOURCE_REL": ".ppu-test-source-100-1",
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_UPSTREAM_REL": ".ppu-test-upstream-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": "1",
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "NVIDIA_VISIBLE_DEVICES": "3",
    }
    res = subprocess.run(
        ["bash", str(ENTRYPOINT), mode],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "Unable to probe container PPU isolation" in res.stderr
