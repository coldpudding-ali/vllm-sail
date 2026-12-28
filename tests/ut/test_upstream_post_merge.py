# SPDX-License-Identifier: Apache-2.0
"""Behavioral acceptance tests for the vLLM-SAIL Post-Merge Three-Gears CI (§2.6).

Covers all six first-release acceptance gates without requiring GPU/PPU hardware:
  Gate 1: Healthy verified-pin SHA end-to-end compatibility & dual-SHA summary
  Gate 2: Candidate 40-char SHA pass-through & SAIL native .so reuse without
          mutating csrc/upstream/manifest.toml
  Gate 3: Anti-false-green fail-closed UNVERIFIED (non-zero exit) on wheel
          mismatch or 100%-skipped pin-UT
  Gate 4: Breaking SHA red + control-first (last_green..red] bisection +
          plugin_interface_break vs sail_internal_patch_drift routing +
          incremental vs known-soft patch drift + Tier-A kernel checks
  Gate 5: Intentional failure negative test proving zero leaks across Console,
          Artifact JSON, GITHUB_STEP_SUMMARY, and Issue + fail-closed file wipe
  Gate 6: Dual git ls-remote polling (refs/heads/main + refs/tags/v*), PPU
          sliding-window coalescing, PR-CI priority yield, daily pin bump, and
          new vX.Y.0rc* routing
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import types
import zipfile
from functools import partial
from pathlib import Path

import pytest
import yaml

from scripts.ci import ppu_pin_operator
from vllm_sail import envs

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIED_PIN = (REPO_ROOT / ".github" / "vllm-main-verified.commit").read_text().strip()
CANARY_WORKFLOW = REPO_ROOT / ".github/workflows/upstream-canary.yaml"


@pytest.fixture(scope="module")
def canary_jobs():
    return yaml.safe_load(CANARY_WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _write_executable(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cli_call(command: str, *flags: str, **options) -> int:
    """Exercise the real argument parser; None omits an option, unlike an empty string."""
    argv = [command, *flags]
    for name, value in options.items():
        if value is not None:
            argv.extend(["--" + name.replace("_", "-"), str(value)])
    return post_merge.main(argv)


def _git(repo: Path, *args: str, **kwargs) -> str:
    return subprocess.run(
        ["git", "-C", repo, *args],
        text=True,
        capture_output=True,
        check=True,
        **kwargs,
    ).stdout.strip()


def _init_git_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    return repo


def _commit(
    repo: Path,
    message: str,
    *,
    name="Test",
    email="test@example.org",
    allow_empty=False,
) -> str:
    _git(repo, "add", "-A")
    _git(
        repo,
        "-c",
        "commit.gpgsign=false",
        "commit",
        *(["--allow-empty"] if allow_empty else []),
        "-qm",
        message,
        env={
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": name,
            "GIT_COMMITTER_NAME": name,
            "GIT_AUTHOR_EMAIL": email,
            "GIT_COMMITTER_EMAIL": email,
        },
    )
    return _git(repo, "rev-parse", "HEAD")


def _commit_repo_file(repo: Path, path: str, contents: str, message: str) -> str:
    (repo / path).write_text(contents, encoding="utf-8")
    return _commit(repo, message)


def _poll_release(refs, cursor, *, pin=VERIFIED_PIN, **options):
    """Poll for post-v0.34.0 RCs in auto gear, using exactly the advertised refs."""
    return post_merge.route_three_gears(
        ls_remote_data=refs,
        cursor=cursor,
        verified_pin=pin,
        release_baseline_tag="v0.34.0",
        requested_gear="auto",
        **options,
    )


def _record_rc(cursor, sha, ref, *, pin=VERIFIED_PIN, status="pass"):
    """An executed RC qualification (CPU passed, PPU supplied the verdict)."""
    return post_merge.advance_cursor(
        cursor,
        verified_pin=pin,
        selected_gear="rc_qualify",
        target_sha=sha,
        rc_tag=ref,
        status=status,
        cpu_status="pass",
        ppu_status=status,
    )


def _record_probe(cursor, sha, *, pin=VERIFIED_PIN, status="pass", **options):
    """An executed main probe. Skips and non-executions are specified separately."""
    return post_merge.advance_cursor(
        cursor,
        verified_pin=pin,
        selected_gear="probe",
        target_sha=sha,
        status=status,
        cpu_status="pass",
        ppu_status=status,
        **options,
    )


@pytest.fixture(autouse=True)
def isolated_source_environment():
    """Keep synthetic repository checks isolated from outer source-gate paths."""
    with pytest.MonkeyPatch.context() as isolated:
        isolated.delenv("VLLM_SOURCE_ROOT", raising=False)
        yield


@pytest.fixture
def compat_mod(monkeypatch: pytest.MonkeyPatch, caplog):
    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    if "vllm.logger" not in sys.modules:
        logger_mod = types.ModuleType("vllm.logger")
        logger_mod.init_logger = logging.getLogger
        monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)
    monkeypatch.delitem(sys.modules, "vllm_sail.compat", raising=False)
    mod = importlib.import_module("vllm_sail.compat")
    # SAIL delegates to vLLM instead of propagating to the root logger.
    mod.logger.addHandler(caplog.handler)
    try:
        yield mod
    finally:
        mod.logger.removeHandler(caplog.handler)
        sys.modules.pop("vllm_sail.compat", None)


def _shell_test_env(tmp_path):
    # A versioned Python (e.g. Homebrew) need not install a `python` alias.
    bindir = tmp_path / "python-bin"
    bindir.mkdir()
    (bindir / "python").symlink_to(sys.executable)
    return {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


post_merge = _load_script_module(
    "ppu_upstream_post_merge", "scripts/ci/ppu_upstream_post_merge.py"
)
wheel_manifest = _load_script_module(
    "ppu_wheel_manifest_under_test", "scripts/ci/ppu_wheel_manifest.py"
)


def _sha(n: int) -> str:
    return f"{n:040x}"


def _write_donor_wheels(
    wheels_dir: Path,
    *,
    vllm_commit: str,
    sail_source: Path = REPO_ROOT,
    build_image: str = "sha256:" + "a" * 64,
    pytorch_sail_arch: str = "ppu_15;ppu_10",
) -> dict:
    from tests.ut.test_ppu_wheel_manifest import make_wheels

    wheels_dir.mkdir(parents=True, exist_ok=True)
    make_wheels(wheels_dir)

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/ci/ppu_wheel_manifest.py"),
            "create",
            str(wheels_dir),
            "--sail-source",
            str(sail_source),
            "--vllm-commit",
            vllm_commit,
            "--build-image",
            build_image,
            "--pytorch-sail-arch",
            pytorch_sail_arch,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return _read_json(wheels_dir / "wheel-manifest.json")


# ---------------------------------------------------------------------------
# Gate 1: Healthy Verified-Pin SHA End-to-End Baseline
# ---------------------------------------------------------------------------


def test_gate1_healthy_verified_sha_end_to_end(
    tmp_path, monkeypatch, caplog, compat_mod
):
    sail_head = _git(REPO_ROOT, "rev-parse", "HEAD")

    monkeypatch.delenv("VLLM_VERSION", raising=False)
    monkeypatch.delenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", raising=False)
    monkeypatch.delenv("VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT", raising=False)
    monkeypatch.setattr(
        compat_mod,
        "installed_vllm_version",
        lambda: f"0.33.0rc1.dev12+g{VERIFIED_PIN}.empty",
    )
    with caplog.at_level(logging.WARNING):
        compat_mod.check_vllm_compatibility(force=True)
    assert "candidate mode" not in caplog.text.lower()

    wheels_dir = tmp_path / "wheels"
    manifest = _write_donor_wheels(wheels_dir, vllm_commit=VERIFIED_PIN)
    verified = wheel_manifest.verify(
        wheels_dir, vllm_commit=VERIFIED_PIN, sail_commit=sail_head
    )
    assert verified["commits"] == {"vllm": VERIFIED_PIN, "vllm-sail": sail_head}
    assert manifest["commits"]["vllm"] == VERIFIED_PIN

    pub_dir = tmp_path / "public"
    summary_md = tmp_path / "step_summary.md"
    published = post_merge.publish_sanitized_channels(
        gear="probe",
        status="pass",
        sail_sha=sail_head,
        upstream_sha=VERIFIED_PIN,
        verified_pin=VERIFIED_PIN,
        build_image="download.t-head.cn/docker_release/pytorch@sha256:" + "1" * 64,
        runtime_image="download.t-head.cn/docker_release/vllm@sha256:" + "2" * 64,
        cpu_status="pass",
        ppu_status="pass",
        ppu_skip_reason="none",
        public_dir=pub_dir,
        step_summary_path=summary_md,
    )
    assert published["public_summary"]["status"] == "pass"
    assert published["public_summary"]["commits"] == {
        "vllm": VERIFIED_PIN,
        "vllm_sail": sail_head,
        "verified_pin": VERIFIED_PIN,
    }
    assert VERIFIED_PIN in summary_md.read_text(encoding="utf-8")
    assert sail_head in summary_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Gate 2: Candidate SHA Full-Chain Pass-Through & Native .so Reuse
# ---------------------------------------------------------------------------


def test_gate2_candidate_sha_passthrough_and_sail_native_so_reuse_without_mutating_manifest(
    tmp_path, monkeypatch, caplog, compat_mod
):
    manifest_toml = REPO_ROOT / "csrc" / "upstream" / "manifest.toml"
    manifest_sha_before = hashlib.sha256(manifest_toml.read_bytes()).hexdigest()
    candidate_sha = "a" * 40
    assert candidate_sha != VERIFIED_PIN

    # 1. Exact 40-char candidate SHA allowed with warning; manifest.toml untouched.
    monkeypatch.delenv("VLLM_VERSION", raising=False)
    monkeypatch.setenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", candidate_sha)
    assert envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT == candidate_sha
    monkeypatch.setattr(
        compat_mod,
        "installed_vllm_version",
        lambda: f"0.33.1.dev12+g{candidate_sha}.empty",
    )
    with caplog.at_level(logging.WARNING):
        compat_mod.check_vllm_compatibility(force=True)
    assert "candidate" in caplog.text.lower()
    assert hashlib.sha256(manifest_toml.read_bytes()).hexdigest() == manifest_sha_before

    # Exact clean RC tag ("0.34.0rc1" without +g<sha>) also passes when vllm._version.__commit_id__ matches.
    vllm_ver_mod = types.ModuleType("vllm._version")
    vllm_ver_mod.__commit_id__ = f"g{candidate_sha}"
    monkeypatch.setitem(sys.modules, "vllm._version", vllm_ver_mod)
    monkeypatch.setattr(compat_mod, "installed_vllm_version", lambda: "0.34.0rc1+empty")
    compat_mod.check_vllm_compatibility(force=True)
    monkeypatch.delitem(sys.modules, "vllm._version", raising=False)

    # Reject wildcard, short SHA, or mismatched installed vLLM SHA.
    for bad in ("*", candidate_sha[:12], "A" * 40):
        monkeypatch.setenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", bad)
        with pytest.raises(ValueError, match="40-character lowercase hex"):
            _ = envs.VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT

    monkeypatch.setenv("VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT", candidate_sha)
    monkeypatch.setattr(
        compat_mod,
        "installed_vllm_version",
        lambda: f"0.33.1.dev12+g{'b' * 40}.empty",
    )
    with pytest.raises(RuntimeError, match="candidate"):
        compat_mod.check_vllm_compatibility(force=True)

    # 2. Execute build_ppu_wheels.sh's prepare_native_reuse function in real bash:
    #    donor wheel has vllm=VERIFIED_PIN, current build targets VLLM_REF=candidate_sha.
    #    Must set NATIVE_REUSE=0 (rebuild vLLM wheel) AND SAIL_NATIVE_REUSE=1 (reuse .so).
    donor_dir = tmp_path / "donor-wheels"
    build_img = "sha256:" + "3" * 64
    _write_donor_wheels(
        donor_dir,
        vllm_commit=VERIFIED_PIN,
        sail_source=REPO_ROOT,
        build_image=build_img,
        pytorch_sail_arch="ppu_15;ppu_10",
    )

    build_script = (REPO_ROOT / "scripts/ci/build_ppu_wheels.sh").read_text(
        encoding="utf-8"
    )
    start_idx = build_script.index("fingerprint_args=(")
    end_idx = build_script.index('if [[ "${VLLM_REF}" =~ ^[0-9a-f]{40}$ ]]')
    extracted_fn = build_script[start_idx:end_idx]

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    manifest_file = tmp_path / "build-manifest.txt"
    manifest_file.touch()
    vllm_wheel_out = tmp_path / "out-vllm-wheels"
    vllm_wheel_out.mkdir()
    harness = tmp_path / "run_reuse.sh"
    harness.write_text(
        "#!/usr/bin/env bash\n"
        "set -Eeuo pipefail\n"
        f'ROOT_DIR="{REPO_ROOT}"\n'
        f'WORK_DIR="{work_dir}"\n'
        f'MANIFEST="{manifest_file}"\n'
        f'VLLM_WHEEL_DIR="{vllm_wheel_out}"\n'
        f'build_image="{build_img}"\n'
        'vllm_fingerprint=""\n'
        'PYTORCH_SAIL_ARCH="ppu_15;ppu_10"\n'
        f'VLLM_REF="{candidate_sha}"\n'
        f'CANDIDATE_VLLM_COMMIT="{candidate_sha}"\n'
        "NATIVE_REUSE=0\n"
        "SAIL_NATIVE_REUSE=0\n"
        'PREBUILT_EXT_DIR=""\n'
        f"{extracted_fn}\n"
        f'prepare_native_reuse "{donor_dir}"\n'
        'printf "NATIVE_REUSE=%s\\nSAIL_NATIVE_REUSE=%s\\nPREBUILT_EXT_DIR=%s\\n" "$NATIVE_REUSE" "$SAIL_NATIVE_REUSE" "$PREBUILT_EXT_DIR"\n',
        encoding="utf-8",
    )
    reuse_env = _shell_test_env(tmp_path)
    proc = subprocess.run(
        ["bash", str(harness)],
        env=reuse_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "NATIVE_REUSE=0" in proc.stdout
    assert "SAIL_NATIVE_REUSE=1" in proc.stdout
    ext_line = next(
        line.split("=", 1)[1]
        for line in proc.stdout.splitlines()
        if line.startswith("PREBUILT_EXT_DIR=")
    )
    prebuilt_dir = Path(ext_line)
    for mod_name in ("_C", "_moe_C", "_upstream_C", "_upstream_moe_C"):
        assert (prebuilt_dir / f"{mod_name}.abi3.so").is_file()
    assert hashlib.sha256(manifest_toml.read_bytes()).hexdigest() == manifest_sha_before

    # A wheel-based operator test must use the candidate only when it differs
    # from the verified pin.
    isolated = tmp_path / "isolated-ops"
    isolated.mkdir()
    cand_env = ppu_pin_operator.clean_environment(
        {"EXPECTED_VLLM_COMMIT": candidate_sha}, REPO_ROOT, isolated
    )
    assert cand_env["VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT"] == candidate_sha
    pin_env = ppu_pin_operator.clean_environment(
        {"EXPECTED_VLLM_COMMIT": VERIFIED_PIN}, REPO_ROOT, isolated
    )
    assert "VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT" not in pin_env


# ---------------------------------------------------------------------------
# Gate 3: Anti-False-Green (Mismatch & 100%-Skipped Must Exit Non-Zero)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script,gate",
    [("ppu_pin_ut.sh", "PPU PIN UT"), ("ppu_e2e_smoke.sh", "PPU E2E SMOKE")],
)
@pytest.mark.parametrize("require_pr_artifact", ["false", "true"])
def test_gate3_anti_false_green_wheel_mismatch_fails_closed(
    tmp_path, require_pr_artifact, script, gate
):
    sail_head = _git(REPO_ROOT, "rev-parse", "HEAD")
    wheels_dir = tmp_path / "wheels"
    _write_donor_wheels(wheels_dir, vllm_commit=VERIFIED_PIN)
    mismatched_expected = "c" * 40

    base_env = _shell_test_env(tmp_path)
    base_env.update(
        {
            "WHEELS_DIR": str(wheels_dir),
            "UT_RESULTS_DIR": str(tmp_path / f"ut-out-{require_pr_artifact}"),
            "REQUIRE_PR_ARTIFACT": require_pr_artifact,
            "EXPECTED_VLLM_COMMIT": mismatched_expected,
            "EXPECTED_SAIL_COMMIT": sail_head,
            "VLLM_SOURCE_ROOT": str(tmp_path),
            "MODEL_ID": "Qwen/Qwen3.8-27B",
            "HF_HOME": str(tmp_path),
        }
    )

    result = subprocess.run(
        ["bash", REPO_ROOT / "scripts/ci" / script],
        env=base_env,
        capture_output=True,
        text=True,
    )
    log = result.stdout + result.stderr
    assert result.returncode != 0
    assert f"{gate} UNVERIFIED" in log
    assert f"{gate} SKIP" not in log


def test_gate3_pin_ut_all_skipped_junit_fails_closed(tmp_path):
    """Verify the JUnit zero-executed-tests guard in ppu_pin_ut.sh exits non-zero."""
    pin_script = (REPO_ROOT / "scripts/ci/ppu_pin_ut.sh").read_text(encoding="utf-8")
    guard = pin_script[pin_script.index('python - "${UT_RESULTS_DIR}/pin-ut.xml"') :]
    snippet = guard.split("\nPY\n", 1)[0] + "\nPY\n"
    xml_path = tmp_path / "pin-ut.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuites><testsuite name="pytest" tests="5" skipped="5" failures="0" errors="0"/></testsuites>\n',
        encoding="utf-8",
    )
    guard_sh = tmp_path / "check_xml.sh"
    guard_sh.write_text(
        "#!/usr/bin/env bash\nset -Eeuo pipefail\n"
        f'UT_RESULTS_DIR="{tmp_path}"\n'
        f"{snippet}\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        ["bash", str(guard_sh)],
        env=_shell_test_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "PPU PIN UT UNVERIFIED: zero executed tests" in res.stderr


# ---------------------------------------------------------------------------
# Gate 4: Breaking SHA Red + Bisection + Dual-Track Triage + Kernel Check
# ---------------------------------------------------------------------------


def test_gate4_bisection_control_first_and_dual_track_triage(tmp_path):
    # 1. Build a real 30-commit linear upstream history in a temp git repository.
    vllm_repo = _init_git_repo(tmp_path / "vllm-bisect-repo")

    shas: list[str] = []
    for idx in range(31):  # index 0 = last_green_sha, indices 1..30 = 30 window commits
        shas.append(
            _commit_repo_file(vllm_repo, "step.txt", f"step={idx}\n", f"commit {idx}")
        )

    last_green = shas[0]
    window_commits = shas[1:]  # 30 commits
    culprit_idx = 18  # 19th commit in window (shas[19])
    culprit_sha = window_commits[culprit_idx]
    bad_set = set(window_commits[culprit_idx:])

    # Run CLI `ppu_upstream_post_merge.py bisect` end-to-end!
    bad_file = tmp_path / "bad_shas.txt"
    bad_file.write_text("\n".join(sorted(bad_set)) + "\n", encoding="utf-8")
    bisect_out = tmp_path / "bisect-result.json"
    probe_cmd = (
        f'if grep -qx "$CANDIDATE_SHA" "{bad_file}"; then '
        'printf \'{"status":"fail","stage":"plugin_registration","target_signature":"vllm.plugins.load_general_plugins","is_public_plugin_interface":true}\\n\' > "$PROBE_RESULT_JSON"; exit 1; '
        "else "
        'printf \'{"status":"pass","stage":"none","target_signature":"none"}\\n\' > "$PROBE_RESULT_JSON"; exit 0; '
        "fi"
    )
    rc = _cli_call(
        "bisect",
        vllm_repo=vllm_repo,
        last_green_sha=last_green,
        red_sha=window_commits[-1],
        probe_cmd=probe_cmd,
        output_json=bisect_out,
    )
    assert rc == 0
    bisect_data = _read_json(bisect_out)
    assert bisect_data["bisect_status"] == "converged"
    assert bisect_data["first_failing_sha"] == culprit_sha
    assert bisect_data["last_good_sha"] == window_commits[culprit_idx - 1]
    assert bisect_data["history"][0] == {
        "role": "baseline_control",
        "sha": last_green,
        "stage": "none",
        "status": "pass",
    }
    assert bisect_data["probe_steps_on_range"] <= 5

    # 2. Control failure on last_green_sha -> aborts immediately as infra_error!
    ctrl_fail = post_merge.bisect_first_failing_sha(
        last_green_sha=last_green,
        red_sha=window_commits[-1],
        commits=window_commits,
        probe_fn=lambda _sha: post_merge.ProbeOutcome(
            status="fail", stage="ppu_probe_smoke", target_signature="runner_oom"
        ),
        verify_baseline_first=True,
    )
    assert ctrl_fail["bisect_status"] == "baseline_control_failed"
    assert ctrl_fail["steps_executed"] == 1
    assert ctrl_fail["probe_steps_on_range"] == 0

    # 3. Dual-track classification with non-PPU hard gate:
    #    (a) WITHOUT verified non-PPU repro evidence, even a public plugin registration
    #        failure MUST downgrade to sail_internal_patch_drift!
    pub_unverified_dir = tmp_path / "pub-plugin-unverified"
    unverified_pub = post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=_sha(99),
        upstream_sha=window_commits[-1],
        verified_pin=VERIFIED_PIN,
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=culprit_sha,
        last_good_sha=window_commits[culprit_idx - 1],
        bisect_steps=bisect_data["steps_executed"],
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="plugin_registration",
            target_signature="vllm.plugins.load_general_plugins",
            is_public_plugin_interface=True,
        ),
        run_url="https://github.com/vllm-project/vllm-sail/actions/runs/12345",
        public_dir=pub_unverified_dir,
    )
    assert (
        unverified_pub["public_summary"]["triage"]["classification"]
        == "sail_internal_patch_drift"
    )
    assert unverified_pub["public_summary"]["triage"]["non_ppu_repro_verified"] is False
    assert unverified_pub["issue_payload"]["should_file_sail_issue"] is True
    assert unverified_pub["issue_payload"]["should_file_upstream_issue"] is False
    assert unverified_pub["issue_payload"]["upstream_reproducer_markdown"] == ""

    #    (b) WITH verified non-PPU repro evidence (last_good exit 0, first_failing exit != 0),
    #        classifies as plugin_interface_break and renders fenced draft with inline stub plugin.
    verified_repro = post_merge.NonPpuReproEvidence(
        mode="stub_plugin_cpu",
        repro_kind="load_general_plugins",
        last_good_sha=window_commits[culprit_idx - 1],
        first_failing_sha=culprit_sha,
        last_good_exit_code=0,
        first_failing_exit_code=1,
        verified=True,
        last_good_phase="stub_check",
        first_failing_phase="stub_check",
        last_good_check_executed=True,
        first_failing_check_executed=True,
        infra_error=False,
        failure_source="stub_plugin_check",
    )
    pub_plugin_dir = tmp_path / "pub-plugin"
    plugin_pub = post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=_sha(99),
        upstream_sha=window_commits[-1],
        verified_pin=VERIFIED_PIN,
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=culprit_sha,
        last_good_sha=window_commits[culprit_idx - 1],
        bisect_steps=bisect_data["steps_executed"],
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="plugin_registration",
            target_signature="vllm.plugins.load_general_plugins",
            is_public_plugin_interface=True,
            non_ppu_repro=verified_repro,
        ),
        first_failing_author="vllm-maintainer",
        run_url="https://github.com/vllm-project/vllm-sail/actions/runs/12345",
        public_dir=pub_plugin_dir,
    )
    assert (
        plugin_pub["public_summary"]["triage"]["classification"]
        == "plugin_interface_break"
    )
    assert plugin_pub["public_summary"]["triage"]["non_ppu_repro_verified"] is True
    assert (
        plugin_pub["public_summary"]["triage"]["repro_kind"] == "load_general_plugins"
    )
    assert (
        plugin_pub["public_summary"]["bisect"]["first_failing_author"]
        == "vllm-maintainer"
    )
    assert plugin_pub["issue_payload"]["should_file_sail_issue"] is False
    assert plugin_pub["issue_payload"]["should_file_upstream_issue"] is False
    repro = plugin_pub["issue_payload"]["upstream_reproducer_markdown"]
    assert "````markdown\n" in repro
    assert "VLLM_TARGET_DEVICE=empty" in repro
    assert "vllm_stub_plugin" in repro
    assert culprit_sha in repro
    assert window_commits[culprit_idx - 1] in repro
    assert "(cc @vllm-maintainer)" in repro
    outside_fence = repro.split("````markdown\n", 1)[0]
    assert "@vllm-maintainer" not in outside_fence

    pub_drift_dir = tmp_path / "pub-drift"
    drift_pub = post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=_sha(99),
        upstream_sha=window_commits[-1],
        verified_pin=VERIFIED_PIN,
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=culprit_sha,
        last_good_sha=window_commits[culprit_idx - 1],
        bisect_steps=5,
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="patch_drift",
            target_signature="vllm.v1.worker.gpu_model_runner.GPUModelRunner",
            is_public_plugin_interface=False,
        ),
        public_dir=pub_drift_dir,
    )
    assert (
        drift_pub["public_summary"]["triage"]["classification"]
        == "sail_internal_patch_drift"
    )
    assert drift_pub["issue_payload"]["should_file_sail_issue"] is True
    assert (
        "[Post-Merge][sail_internal_patch_drift]["
        in drift_pub["issue_payload"]["title"]
    )
    assert drift_pub["issue_payload"]["upstream_reproducer_markdown"] == ""


def test_gate4_tier_a_kernel_manifest_compatibility_detects_missing_file_and_schema_drift(
    tmp_path,
):
    manifest_data = post_merge._load_toml(REPO_ROOT / "csrc/upstream/manifest.toml")
    fake_vllm = tmp_path / "vllm-src"
    for entry in manifest_data["entry"]:
        if entry.get("tier") == "a":
            target = fake_vllm / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("// stub upstream kernel\n", encoding="utf-8")

    # Copy vendored torch_bindings.cpp so ops.def schemas initially match 100%.
    for up_rel, sail_rel in (
        ("csrc/torch_bindings.cpp", "csrc/upstream/torch_bindings.cpp"),
        ("csrc/moe/torch_bindings.cpp", "csrc/upstream/moe/torch_bindings.cpp"),
    ):
        dst = fake_vllm / up_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / sail_rel, dst)

    assert post_merge.check_kernel_manifest_compatibility(fake_vllm, REPO_ROOT) == []

    # Mutate an ops.def signature in upstream csrc/torch_bindings.cpp -> detected!
    tb = fake_vllm / "csrc/torch_bindings.cpp"
    orig_tb = tb.read_text(encoding="utf-8")
    tb.write_text(
        orig_tb.replace(
            "rms_norm(Tensor! result,", "rms_norm(Tensor! result, int broken_arg,"
        ),
        encoding="utf-8",
    )
    schema_problems = post_merge.check_kernel_manifest_compatibility(
        fake_vllm, REPO_ROOT
    )
    assert "changed_op_schema:rms_norm" in schema_problems

    # Remove a Tier-A .cu source file -> detected!
    tb.write_text(orig_tb, encoding="utf-8")
    first_tier_a = next(
        e["path"] for e in manifest_data["entry"] if e.get("tier") == "a"
    )
    (fake_vllm / first_tier_a).unlink()
    missing_problems = post_merge.check_kernel_manifest_compatibility(
        fake_vllm, REPO_ROOT
    )
    assert f"missing_tier_a_file:{first_tier_a}" in missing_problems


# ---------------------------------------------------------------------------
# Gate 5: Intentional Failure Three-Channel Zero-Leak & Fail-Closed Wipe
# ---------------------------------------------------------------------------


def test_gate5_intentional_failure_three_channel_zero_leak_and_fail_closed_wipe(
    tmp_path,
):
    pub_dir = tmp_path / "public-neg"
    step_summary = tmp_path / "github_step_summary.md"

    build_digest = "sha256:" + "d" * 64
    runtime_digest = "sha256:" + "e" * 64
    tainted_build = f"fixture-registry.eng.t-head.cn/internal/sdk@{build_digest}"
    tainted_runtime = f"fixture-artifact.alibaba-inc.com/ppu/vllm@{runtime_digest}"
    tainted_sig = "/nas_aisw/models/Step-5-Preview from 10.23.45.67. token=ghp_1234567890abcdefghij123456 user=wb-998877"
    tainted_url = "https://fixture-ci.alibaba-inc.com/mnt/wl_nas/devops/run/192.168.1.8"

    res = post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=_sha(42),
        upstream_sha=_sha(43),
        verified_pin=VERIFIED_PIN,
        build_image=tainted_build,
        runtime_image=tainted_runtime,
        cpu_status="pass",
        ppu_status="fail",
        ppu_skip_reason="none",
        first_failing_sha=_sha(43),
        last_good_sha=VERIFIED_PIN,
        bisect_steps=4,
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="ppu_probe_smoke",
            target_signature=tainted_sig,
            is_public_plugin_interface=False,
        ),
        run_url=tainted_url,
        public_dir=pub_dir,
        step_summary_path=step_summary,
    )

    channels = [
        res["console"],
        (pub_dir / "public-summary.json").read_text(encoding="utf-8"),
        (pub_dir / "issue-payload.json").read_text(encoding="utf-8"),
        step_summary.read_text(encoding="utf-8"),
    ]
    forbidden_substrings = (
        "eng.t-head.cn",
        "alibaba-inc.com",
        "/nas_aisw",
        "/mnt/wl_nas",
        "10.23.45.67",
        "192.168.1.8",
        "ghp_",
        "Step-5-Preview",
        "wb-998877",
    )
    for text in channels:
        post_merge.assert_zero_sensitive_leaks(text)
        for bad in forbidden_substrings:
            assert bad.lower() not in text.lower()

    assert res["public_summary"]["images"] == {
        "build_digest": build_digest,
        "runtime_digest": runtime_digest,
    }
    assert res["public_summary"]["run_url"] is None

    # Direct fail-closed wipe test: forced leak raises RedactionViolationError AND deletes staging files!
    for sample in (
        "host=/nas_aisw/models/Qwen",
        "mirror=https://fixture-pypi.eng.t-head.cn/pypi",
        "bare_domain=eng.t-head.cn",
        "bare_corp=alibaba-inc.com",
        "node ip 10.23.45.67.",
        "secret ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
        "model Step-5-Preview",
        "bad\x00nul",
    ):
        staged = tmp_path / "staged-leak.json"
        staged.write_text("stale", encoding="utf-8")
        with pytest.raises(post_merge.RedactionViolationError):
            post_merge.assert_zero_sensitive_leaks(sample, staging_paths=[staged])
        assert not staged.exists()

    # Exact Round-1 CLI counterexample 1: bare internal domain on `publish` CLI
    cli_pub_dir = tmp_path / "cli-bare-domain"
    cli_summary = tmp_path / "cli-summary.md"
    assert (
        _cli_call(
            "publish",
            "--public-plugin-break",
            gear="probe",
            status="fail",
            sail_sha=_sha(42),
            upstream_sha=_sha(43),
            failure_stage="plugin_registration",
            target_signature="eng.t-head.cn",
            public_dir=cli_pub_dir,
            step_summary=cli_summary,
        )
        == 0
    )
    for out_file in (
        cli_pub_dir / "public-summary.json",
        cli_pub_dir / "issue-payload.json",
        cli_summary,
    ):
        txt = out_file.read_text(encoding="utf-8")
        post_merge.assert_zero_sensitive_leaks(txt)
        assert "t-head.cn" not in txt.lower()

    # Exact Round-1 CLI counterexample 2: tainted cursor field in `route` CLI fails closed without leaking
    ls_file = tmp_path / "ls.txt"
    ls_file.write_text(f"{_sha(44)}\trefs/heads/main\n", encoding="utf-8")
    bad_cursor = tmp_path / "bad-cursor.json"
    bad_cursor.write_text(
        json.dumps({"last_ppu_green_sha": "/nas_aisw/review/Step-5-Preview"}),
        encoding="utf-8",
    )
    route_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/ci/ppu_upstream_post_merge.py"),
            "route",
            "--ls-remote-file",
            str(ls_file),
            "--cursor-file",
            str(bad_cursor),
        ],
        capture_output=True,
        text=True,
    )
    assert route_proc.returncode != 0
    assert "/nas_aisw" not in (route_proc.stdout + route_proc.stderr)
    assert "Step-5-Preview" not in (route_proc.stdout + route_proc.stderr)


# ---------------------------------------------------------------------------
# Gate 6: Dual git ls-remote Polling, Sliding Window & RC Qualification Routing
# ---------------------------------------------------------------------------


def test_gate6_ls_remote_dual_polling_sliding_window_and_rc_routing(tmp_path, capsys):
    sha_main_1 = _sha(101)
    sha_main_2 = _sha(102)
    sha_tag_obj = _sha(200)
    sha_v033_commit = _sha(201)
    sha_v033_rc0 = _sha(202)
    sha_v034_rc0 = _sha(300)
    sha_v034_rc1 = _sha(301)

    ls_text = "\n".join(
        [
            f"{sha_main_1}\trefs/heads/main",
            f"{sha_tag_obj}\trefs/tags/v0.33.0",
            f"{sha_v033_commit}\trefs/tags/v0.33.0^{{}}",
            f"{sha_v033_rc0}\trefs/tags/v0.33.0rc0",
        ]
    )
    parsed = post_merge.parse_ls_remote(ls_text)
    assert parsed["main_sha"] == sha_main_1
    # Peeled commit SHA must override annotated tag object SHA!
    assert parsed["tags"]["v0.33.0"] == sha_v033_commit

    # 1. Docs/ROCm-only upstream changes skip PPU smoke WITHOUT advancing last_ppu_tested_sha.
    d1 = post_merge.route_three_gears(
        ls_remote_data=parsed,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        changed_paths_since_ppu=[
            "docs/design.md",
            "csrc/rocm/attention.cu",
            "README.md",
        ],
        active_pr_runs=2,
    )
    assert d1["selected_gear"] == "probe"
    assert d1["run_cpu"] is True
    assert d1["run_ppu"] is False
    assert d1["ppu_skip_reason"] == "allowlisted_non_ppu_changes"

    cursor1 = post_merge.advance_cursor(
        None,
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=sha_main_1,
        cpu_status="pass",
        ppu_status="skipped",
        ppu_skip_reason="allowlisted_non_ppu_changes",
    )
    assert cursor1["last_cpu_checked_sha"] == sha_main_1
    assert cursor1["last_ppu_tested_sha"] == VERIFIED_PIN

    # 2. A runtime change triggers PPU smoke even when PR CI is active.
    parsed2 = {**parsed, "main_sha": sha_main_2}
    d_run = post_merge.route_three_gears(
        ls_remote_data=parsed2,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor1,
        changed_paths_since_ppu=["docs/design.md", "vllm/config/model.py"],
        active_pr_runs=2,
    )
    assert d_run["run_ppu"] is True
    assert d_run["ppu_skip_reason"] == "none"

    # Older callers may still pass the CLI flag without changing the decision.
    refs_file = tmp_path / "ls-remote.txt"
    refs_file.write_text(f"{sha_main_2}\trefs/heads/main\n", encoding="utf-8")
    assert (
        post_merge.main(
            ["route", "--ls-remote-file", str(refs_file), "--active-pr-runs", "2"]
        )
        == 0
    )
    cli_route = json.loads(capsys.readouterr().out)
    assert cli_route["run_ppu"] is True
    assert cli_route["ppu_skip_reason"] == "none"

    cursor2 = post_merge.advance_cursor(
        cursor1,
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=sha_main_2,
        cpu_status="pass",
        ppu_status="pass",
    )
    assert cursor2["last_ppu_tested_sha"] == sha_main_2
    assert cursor2["last_ppu_green_sha"] == sha_main_2

    repoll = post_merge.route_three_gears(
        ls_remote_data=parsed2,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor2,
        active_pr_runs=2,
    )
    assert repoll["run_cpu"] is False and repoll["run_ppu"] is False
    assert repoll["ppu_skip_reason"] == "already_tested"

    # 3. New v0.34.0rc0 & v0.34.0rc1 tags appear -> auto-routes to newest untested v0.34.0rc1!
    parsed_rc = {
        "main_sha": sha_main_2,
        "tags": {
            **parsed["tags"],
            "v0.34.0rc0": sha_v034_rc0,
            "v0.34.0rc1": sha_v034_rc1,
        },
    }
    d_rc = post_merge.route_three_gears(
        ls_remote_data=parsed_rc,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor2,
    )
    assert d_rc["selected_gear"] == "rc_qualify"
    assert d_rc["rc_tag"] == "v0.34.0rc1"
    assert d_rc["target_sha"] == sha_v034_rc1
    assert d_rc["run_cpu"] is True and d_rc["run_ppu"] is True

    cursor3 = post_merge.advance_cursor(
        cursor2,
        verified_pin=VERIFIED_PIN,
        selected_gear="rc_qualify",
        target_sha=sha_v034_rc1,
        rc_tag="v0.34.0rc1",
        cpu_status="pass",
        ppu_status="pass",
    )
    assert "v0.34.0rc1" in cursor3["tested_rc_tags"]
    # Verify last_probe_record survived the interleaved rc_qualify run for daily_pin_bump!
    d_bump = post_merge.route_three_gears(
        ls_remote_data=parsed_rc,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.DAILY_PIN_CRON,
        cursor=cursor3,
    )
    assert d_bump["selected_gear"] == "daily_pin_bump"
    assert d_bump["target_sha"] == sha_main_2

    fake_repo = tmp_path / "sail-pin-bump"
    (fake_repo / ".github").mkdir(parents=True)
    (fake_repo / "csrc" / "upstream").mkdir(parents=True)
    pin_file = fake_repo / ".github" / "vllm-main-verified.commit"
    manifest_copy = fake_repo / "csrc" / "upstream" / "manifest.toml"
    pin_file.write_text(VERIFIED_PIN + "\n", encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "csrc" / "upstream" / "manifest.toml", manifest_copy)
    bump_meta = post_merge.prepare_pin_bump(repo_root=fake_repo, target_sha=sha_main_2)
    assert bump_meta["changed"] == "true"
    assert "Reset `scripts/ci/patch_drift_acceptance.json` to `[]`" in bump_meta["body"]
    assert pin_file.read_text(encoding="utf-8") == sha_main_2 + "\n"
    from vllm_sail.native import manifest as kernel_manifest_mod

    assert kernel_manifest_mod.load(manifest_copy).upstream_ref == sha_main_2


def test_gate6_red_sha_repoll_docs_successor_and_rc_skipped_never_turn_green():
    sha_red = _sha(501)
    sha_docs_after_red = _sha(502)

    # 1. CPU pass + PPU fail on sha_red -> re-polling sha_red must re-run PPU (never pass/noop)!
    cursor_red = _record_probe(None, sha_red, status="fail")
    repoll = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_red, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor_red,
    )
    assert repoll["run_ppu"] is True
    assert repoll["ppu_skip_reason"] == "none"

    # 2. Docs-only successor on top of red PPU SHA must NOT skip PPU and must NOT be promoted!
    after_red = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_docs_after_red, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor_red,
        changed_paths_since_ppu=["docs/design.md"],
    )
    assert after_red["run_ppu"] is True
    assert (
        post_merge.select_pin_bump_candidate(
            [
                {
                    "gear": "probe",
                    "upstream_sha": sha_docs_after_red,
                    "cpu_status": "pass",
                    "ppu_status": "skipped",
                    "ppu_skip_reason": "allowlisted_non_ppu_changes",
                    "last_ppu_tested_sha": sha_red,
                    "last_ppu_green_sha": VERIFIED_PIN,
                }
            ],
            verified_pin=VERIFIED_PIN,
        )
        is None
    )

    # 2.5 Exact Round-2 residual case: SHA A passes PPU first, then force-rerun on A fails PPU.
    #     Neither re-polling A nor docs-only successor B may skip PPU or be promoted!
    sha_a = _sha(503)
    sha_b_docs = _sha(504)
    cursor_a_green = _record_probe(None, sha_a)
    cursor_a_force_red = _record_probe(cursor_a_green, sha_a, status="fail")
    assert cursor_a_force_red["last_ppu_status"] == "fail"
    repoll_a = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_a, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor_a_force_red,
    )
    assert repoll_a["run_ppu"] is True
    assert repoll_a["ppu_skip_reason"] == "none"

    route_b = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_b_docs, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=cursor_a_force_red,
        changed_paths_since_ppu=["docs/design.md"],
    )
    assert route_b["run_ppu"] is True
    assert route_b["ppu_skip_reason"] == "none"

    # Even if a partial cursor dict omits top-level last_ppu_status, last_probe_record.ppu_status=="fail" still blocks skip!
    legacy_shape = {
        k: v
        for k, v in cursor_a_force_red.items()
        if k not in ("last_cpu_status", "last_ppu_status")
    }
    legacy_shape["last_probe_record"] = {
        k: v
        for k, v in cursor_a_force_red["last_probe_record"].items()
        if k != "last_ppu_result_status"
    }
    route_b_legacy = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_b_docs, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        schedule_cron=post_merge.PROBE_CRON,
        cursor=legacy_shape,
        changed_paths_since_ppu=["docs/design.md"],
    )
    assert route_b_legacy["run_ppu"] is True
    assert (
        post_merge.select_pin_bump_candidate(
            [
                {
                    "gear": "probe",
                    "upstream_sha": sha_b_docs,
                    "cpu_status": "pass",
                    "ppu_status": "skipped",
                    "ppu_skip_reason": "allowlisted_non_ppu_changes",
                    "last_ppu_tested_sha": sha_a,
                    "last_ppu_green_sha": sha_a,
                    "last_ppu_result_status": "fail",
                }
            ],
            verified_pin=VERIFIED_PIN,
        )
        is None
    )

    # 3. Workflow outcome reducer: skipped RC gate or failed ops-select fails closed!
    rc_skipped = post_merge.evaluate_workflow_outcome(
        selected_gear="rc_qualify",
        target_sha=sha_red,
        run_cpu=True,
        run_ppu=True,
        ppu_skip_reason="none",
        build_result="success",
        cpu_result="success",
        rc_pin_result="success",
        rc_fast_result="success",
        rc_model_result="skipped",
    )
    assert rc_skipped["status"] == "fail"
    assert rc_skipped["failure_stage"] == "rc_model_sanity"

    rc_ops_fail = post_merge.evaluate_workflow_outcome(
        selected_gear="rc_qualify",
        target_sha=sha_red,
        run_cpu=True,
        run_ppu=True,
        ppu_skip_reason="none",
        ops_image="sha256:" + "f" * 64,
        build_result="success",
        cpu_result="success",
        rc_pin_result="success",
        rc_fast_result="success",
        rc_model_result="success",
        rc_ops_select_result="failure",
        rc_ops_result="skipped",
    )
    assert rc_ops_fail["status"] == "fail"
    assert rc_ops_fail["failure_stage"] == "rc_ops_tests"


def test_gate6_upstream_canary_workflow_three_gears_contract():
    wf_path = CANARY_WORKFLOW
    wf_raw = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    triggers = wf.get(True) or wf.get("on")

    # No workflow_call, no top-level cache-mode, no statuses:write, no legacy 60k raw log paste.
    assert "workflow_call" not in triggers
    assert "cache-mode" not in wf
    assert "slice(0, 60000)" not in wf_raw
    assert "_ppu-upstream-reuse.yaml" not in wf_raw
    assert wf["permissions"] == {"contents": "read", "actions": "read"}
    assert "ppu-pr-ci.yaml" not in wf_raw
    assert "--active-pr-runs" not in wf_raw
    assert "active-pr-runs.txt" not in wf_raw

    crons = [entry["cron"] for entry in triggers["schedule"]]
    assert post_merge.PROBE_CRON in crons
    assert post_merge.DAILY_PIN_CRON in crons

    jobs = wf["jobs"]
    prior = next(step for step in jobs["route"]["steps"] if step.get("id") == "prior")
    assert prior["name"] == "Discover prior cursor"
    for job in jobs.values():
        assert "statuses" not in job.get("permissions", {})

    assert "pytorch@sha256:" in jobs["cpu-fast-check"]["container"]["image"]
    job = jobs["ppu-probe-smoke"]
    assert job["runs-on"] == "sail-cluster"
    assert job["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}
    assert job["timeout-minutes"] == 120
    steps = {step["id"]: step for step in job["steps"] if "id" in step}
    for key, mode, log, nonce in (
        ("smoke", "recipe-sanity", "log_dir", "art_nonce"),
        ("bisect", "ppu-probe-bisect", "bisect_log_dir", "bisect_art_nonce"),
    ):
        step = steps[key]
        assert (
            step["uses"]
            == "t-head/ci-infra/cluster-run@3661b2f715e378431ea06f2124fb0e78b4c1c20b"
        )
        assert (
            step["with"]["command"].strip()
            == f'bash "${{SOURCE_DIR}}/${{SAIL_K8S_TRUSTED_REL}}/scripts/ci/ppu_k8s_pod_entrypoint.sh" {mode}'
        )
        assert step["with"]["node_selector"] == "board-type=ZW-M890P"
        assert step["with"]["nproc_per_node"] == 1
        assert step["with"]["default_nas_mounts"] == "none"
        assert step["with"]["image"] == "${{ steps.runtime-image.outputs.image }}"
        assert step["with"]["log_dir"] == f"${{{{ steps.runtime.outputs.{log} }}}}"
        assert (
            step["env"]["SAIL_K8S_ART_NONCE"]
            == f"${{{{ steps.runtime.outputs.{nonce} }}}}"
        )
    assert (
        "steps.classify_smoke.outputs.allow_bisect == 'true'"
        in steps["prepare-bisect"]["if"]
    )
    assert (
        "steps.upstream.outputs.can_bisect == 'true'" in steps["prepare-bisect"]["if"]
    )
    assert (
        steps["bisect"]["if"] == "always() && steps.prepare-bisect.outcome == 'success'"
    )
    assert all(
        s not in wf_raw
        for s in (
            "rc-ops-select",
            "rc-ops-tests",
            "_ppu-ops-tests.yaml",
            "ops_image",
            "8-ppu-m890p",
        )
    )
    assert "!cancelled()" in jobs["ppu-probe-smoke"]["if"]
    assert jobs["ppu-probe-smoke"]["concurrency"] == {
        "group": "upstream-post-merge-ppu-slot",
        "cancel-in-progress": False,
    }
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert "PPU_UPSTREAM_CANARY_SCHEDULE_DISABLED" in wf["concurrency"]["group"]
    assert "upstream-post-merge-state" in wf["concurrency"]["group"]
    assert "PPU_UPSTREAM_CANARY_SCHEDULE_DISABLED" in jobs["route"]["if"]
    assert "PPU_UPSTREAM_CANARY_SCHEDULE_DISABLED" in jobs["publish-and-triage"]["if"]
    assert jobs["build"]["with"]["diagnostics_mode"] == "public"
    assert jobs["build"]["with"]["resolve_native_donors"] is True
    assert "ppu-build-and-test.yaml" not in wf_raw
    for rc_job in ("rc-pin-ut", "rc-fast-sanity", "rc-model-sanity"):
        assert "rc_qualify" in jobs[rc_job]["if"]
    route_run = next(s["run"] for s in jobs["route"]["steps"] if s.get("id") == "route")
    assert (
        'git ls-remote https://github.com/vllm-project/vllm.git refs/heads/main "refs/heads/releases/v*" "refs/tags/v*"'
        in route_run
    )


# ---------------------------------------------------------------------------
# PR #374 Review Regression Suite (All 12 Counterexamples + Controls)
# ---------------------------------------------------------------------------


def test_review_r1_container_build_candidate_export_works_under_posix_sh_and_bash():
    candidate = "b" * 40
    assert candidate != VERIFIED_PIN
    shells = ["sh", "bash"]
    if shutil.which("dash"):
        shells.append("dash")

    jobs = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/_ppu-build.yaml").read_text()
    )["jobs"]
    job = next(
        j
        for j in jobs.values()
        if any(
            "export VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT" in s.get("run", "")
            for s in j.get("steps", [])
        )
    )
    step = next(
        s
        for s in job["steps"]
        if "export VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT" in s.get("run", "")
    )
    assert step.get("shell") == "bash"
    snippet = step["run"].replace(
        "bash scripts/ci/build_ppu_wheels.sh",
        'printf "%s" "${VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT:-unset}"',
    )
    for sh in shells:
        proc = subprocess.run(
            [sh, "-e", "-c", snippet],
            cwd=REPO_ROOT,
            env={**os.environ, "VLLM_REF": candidate},
            text=True,
            capture_output=True,
            check=True,
        )
        assert proc.stdout == candidate
        pin_proc = subprocess.run(
            [sh, "-e", "-c", snippet],
            cwd=REPO_ROOT,
            env={**os.environ, "VLLM_REF": VERIFIED_PIN},
            text=True,
            capture_output=True,
            check=True,
        )
        assert pin_proc.stdout == "unset"


def test_dynamic_patch_fingerprints_pass_public_redaction_and_cursor_round_trip(
    tmp_path,
):
    from tools import check_patch_drift

    target = "vllm.models.step5.common.ops.indexer_norm_rope._indexer_norm_rope"
    baseline = {target: "a" * 64}
    changed = {target: "b" * 64}
    with pytest.raises(post_merge.RedactionViolationError):
        post_merge.assert_zero_sensitive_leaks(
            json.dumps({"patch_fingerprints": changed})
        )
    report = check_patch_drift.evaluate_drift(changed, baseline)
    opaque = report["opaque_fingerprints"]
    assert report["incremental_drifted"] == [target]
    assert opaque == {post_merge.opaque_target_id(target): "b" * 64}
    cursor = _record_probe(None, _sha(601), patch_fingerprints=opaque)
    post_merge.assert_zero_sensitive_leaks(json.dumps(cursor))
    path = tmp_path / "cursor.json"
    path.write_text(json.dumps(cursor), encoding="utf-8")
    previous = check_patch_drift._read_mapping_file(path, "cursor")
    soft = check_patch_drift.evaluate_drift(changed, baseline, previous)
    assert soft["known_soft_drifted"] == [target]
    assert soft["incremental_drifted"] == []
    assert check_patch_drift.evaluate_drift({target: "c" * 64}, baseline, previous)[
        "incremental_drifted"
    ] == [target]
    safe_sig = post_merge._sanitize_patch_target_signature(target)
    assert safe_sig.startswith("opaque_target:t_")
    post_merge.assert_zero_sensitive_leaks(safe_sig)


def test_review_r3_r4_r9_r10_promotion_eligibility_deferred_merge_and_cursor_discipline(
    tmp_path,
):
    sha_b = _sha(701)
    sha_c = _sha(702)

    def _cycle(state=None, gear="probe", target=sha_b, permute=None, **kw):
        decision = post_merge.route_three_gears(
            ls_remote_data={"main_sha": target, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear=gear,
            cursor=state,
            **kw,
        )
        args = {
            "selected_gear": decision["selected_gear"],
            "target_sha": decision["target_sha"],
            "run_cpu": decision["run_cpu"],
            "run_ppu": decision["run_ppu"],
            "ppu_skip_reason": decision["ppu_skip_reason"],
        }
        jobs = {
            "build_result": "success"
            if args["run_cpu"] or args["run_ppu"]
            else "skipped",
            "cpu_result": "success" if args["run_cpu"] else "skipped",
            "ppu_smoke_result": "success"
            if args["run_ppu"] and args["selected_gear"] == "probe"
            else "skipped",
        }
        outcome = post_merge.evaluate_workflow_outcome(
            **args, **(jobs | (permute or {}))
        )
        next_state = post_merge.advance_cursor(
            state,
            verified_pin=VERIFIED_PIN,
            selected_gear=args["selected_gear"],
            target_sha=args["target_sha"],
            rc_tag=decision["rc_tag"],
            status=outcome["status"],
            cpu_status=outcome["cpu_status"],
            ppu_status=outcome["ppu_status"],
            ppu_skip_reason=outcome["ppu_skip_reason"],
        )
        return decision, outcome, next_state

    # R3: Prior passing probe on B followed by forced wheel-build failure invalidates B!
    _, _, prior = _cycle()
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_b, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=prior,
        )["target_sha"]
        == sha_b
    )
    _, rerun, failed_cursor = _cycle(
        prior,
        force=True,
        permute={
            "build_result": "failure",
            "cpu_result": "skipped",
            "ppu_smoke_result": "skipped",
        },
    )
    assert rerun["status"] == "fail"
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_b, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=failed_cursor,
        )["target_sha"]
        == ""
    )
    next_probe_after_build_fail = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_b, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="probe",
        cursor=failed_cursor,
    )
    assert next_probe_after_build_fail["run_cpu"] is True
    assert next_probe_after_build_fail["ppu_skip_reason"] != "already_tested"

    # R4: Manual daily_pin_bump override rejects unprobed SHAs and accepts verified SHAs.
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_b, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=None,
            upstream_ref_override=sha_c,
        )["target_sha"]
        == ""
    )
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_b, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=prior,
            upstream_ref_override=sha_b,
        )["target_sha"]
        == sha_b
    )

    # R9: Active PR CI no longer splits CPU and PPU into separate probes.
    d1, out1, st1 = _cycle(active_pr_runs=1)
    assert d1["run_cpu"] is True and d1["run_ppu"] is True
    assert out1["status"] == "pass"
    assert out1["cpu_status"] == out1["ppu_status"] == "pass"
    assert st1["last_ppu_green_sha"] == sha_b

    # A historical deferral still preserves CPU success and permits PPU-only promotion.
    historical = post_merge.evaluate_workflow_outcome(
        selected_gear="probe",
        target_sha=sha_b,
        run_cpu=True,
        run_ppu=False,
        ppu_skip_reason="deferred_for_sail_pr_ci",
        build_result="success",
        cpu_result="success",
    )
    assert historical == {
        "status": "deferred",
        "cpu_status": "pass",
        "ppu_status": "skipped",
        "ppu_skip_reason": "deferred_for_sail_pr_ci",
        "failure_stage": "none",
    }
    split_cursor = post_merge.advance_cursor(
        None,
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=sha_b,
        status="deferred",
        cpu_status="pass",
        ppu_status="skipped",
        ppu_skip_reason="deferred_for_sail_pr_ci",
    )
    d2, out2, st2 = _cycle(split_cursor)
    assert d2["run_cpu"] is False and d2["run_ppu"] is True
    assert out2["status"] == "pass"
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_b, "tags": {}},
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=st2,
        )["target_sha"]
        == sha_b
    )

    # R10: Read-only daily_pin_bump and noop runs never write cursor.json in `publish`.
    pub_daily = tmp_path / "pub-daily"
    assert (
        _cli_call(
            "publish",
            gear="daily_pin_bump",
            status="pass",
            sail_sha=_sha(709),
            upstream_sha=sha_b,
            public_dir=pub_daily,
        )
        == 0
    )
    assert not (pub_daily / "cursor.json").exists()


def test_review_r5_rc_red_and_green_never_starve_or_pollute_main_probe():
    sha_rc = _sha(720)
    sha_main = _sha(721)
    tags = {"v0.34.0rc1": sha_rc}

    # 1. Failed RC runs once on auto schedule; next auto poll probes advancing main!
    d_rc = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_main, "tags": tags},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="auto",
    )
    assert d_rc["selected_gear"] == "rc_qualify" and d_rc["target_sha"] == sha_rc
    red_rc_cursor = _record_rc(None, sha_rc, "v0.34.0rc1", status="fail")
    after_red_rc = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_main, "tags": tags},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="auto",
        cursor=red_rc_cursor,
    )
    assert after_red_rc["selected_gear"] == "probe"
    assert after_red_rc["target_sha"] == sha_main
    assert after_red_rc["last_green_sha"] == VERIFIED_PIN

    # 2. Passing RC records RC tag without overwriting main's last_ppu_green_sha!
    green_rc_cursor = _record_rc(None, sha_rc, "v0.34.0rc1")
    assert green_rc_cursor["last_ppu_green_sha"] == VERIFIED_PIN
    assert green_rc_cursor["last_cpu_green_sha"] == VERIFIED_PIN
    after_green_rc = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_main, "tags": tags},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="auto",
        cursor=green_rc_cursor,
    )
    assert after_green_rc["selected_gear"] == "probe"
    assert after_green_rc["last_green_sha"] == VERIFIED_PIN


def test_review_r6_r12_shallow_bisect_completeness_deepening_and_precise_publish_stage(
    tmp_path,
):
    src = tmp_path / "upstream-full"
    shallow_no_origin = tmp_path / "shallow-disconnected"
    shallow_with_origin = tmp_path / "shallow-origin"
    for d in (src, shallow_no_origin, shallow_with_origin):
        _init_git_repo(d)
    commits: list[str] = []
    for i in range(6):
        commits.append(_commit_repo_file(src, "state", f"{i}\n", str(i)))

    url = src.as_uri()
    # Disconnected shallow clone (no `origin` remote): must report unresolved_history with NO false culprit!
    _git(shallow_no_origin, "fetch", "-q", "--depth=2", url, commits[-1])
    _git(shallow_no_origin, "fetch", "-q", "--depth=1", url, commits[0])
    out_disc = tmp_path / "disc.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=shallow_no_origin,
            last_green_sha=commits[0],
            red_sha=commits[-1],
            probe_cmd=f'test "$CANDIDATE_SHA" = {commits[0]}',
            output_json=out_disc,
        )
        == 0
    )
    disc_data = _read_json(out_disc)
    assert disc_data["bisect_status"] == "unresolved_history"
    assert disc_data["first_failing_sha"] == ""

    # Shallow clone WITH `origin` remote: automatically deepens until connected and finds exact commit 1!
    _git(shallow_with_origin, "remote", "add", "origin", url)
    _git(shallow_with_origin, "fetch", "-q", "--depth=2", "origin", commits[-1])
    _git(shallow_with_origin, "fetch", "-q", "--depth=1", "origin", commits[0])
    out_deep = tmp_path / "deep.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=shallow_with_origin,
            last_green_sha=commits[0],
            red_sha=commits[-1],
            probe_cmd=f'test "$CANDIDATE_SHA" = {commits[0]}',
            output_json=out_deep,
        )
        == 0
    )
    deep_data = _read_json(out_deep)
    assert deep_data["bisect_status"] == "converged"
    assert deep_data["first_failing_sha"] == commits[1]

    # R6 + R12 in `publish`: unbisected failures have first_failing_sha=None; measured cpu stage wins!
    no_bisect_dir = tmp_path / "pub-no-bisect"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(730),
            upstream_sha=commits[-1],
            failure_stage="wheel_build",
            public_dir=no_bisect_dir,
        )
        == 0
    )
    no_bisect_sum = _read_json(no_bisect_dir / "public-summary.json")
    assert no_bisect_sum["bisect"]["first_failing_sha"] is None
    assert no_bisect_sum["triage"]["stage"] == "wheel_build"

    cpu_res_file = tmp_path / "cpu-res.json"
    cpu_res_file.write_text(
        json.dumps(
            {
                "stage": "patch_drift",
                "status": "fail",
                "target_signature": "vllm.config.Example",
            }
        ),
        encoding="utf-8",
    )
    detail_dir = tmp_path / "pub-cpu-detail"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(730),
            upstream_sha=commits[-1],
            failure_stage="plugin_registration",
            cpu_result_json=cpu_res_file,
            public_dir=detail_dir,
        )
        == 0
    )
    detail_sum = _read_json(detail_dir / "public-summary.json")
    assert detail_sum["triage"]["stage"] == "patch_drift"
    assert detail_sum["triage"]["classification"] == "sail_internal_patch_drift"


def test_review_r7_r8_moe_sum_schema_parity_and_sanitized_build_diagnostics(tmp_path):
    # R7: Every single compiled Tier-A op is extracted from vendored bindings, including `m.def("moe_sum...")`!
    manifest_data = post_merge._load_toml(REPO_ROOT / "csrc/upstream/manifest.toml")
    fake_vllm = tmp_path / "vllm-tier-a"
    for entry in manifest_data["entry"]:
        if entry.get("tier") == "a":
            target = fake_vllm / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("// stub\n", encoding="utf-8")
    for up_rel, sail_rel in (
        ("csrc/torch_bindings.cpp", "csrc/upstream/torch_bindings.cpp"),
        ("csrc/moe/torch_bindings.cpp", "csrc/upstream/moe/torch_bindings.cpp"),
    ):
        dst = fake_vllm / up_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / sail_rel, dst)

    assert post_merge.check_kernel_manifest_compatibility(fake_vllm, REPO_ROOT) == []
    moe_tb = fake_vllm / "csrc/moe/torch_bindings.cpp"
    orig_moe = moe_tb.read_text(encoding="utf-8")
    assert "moe_sum(Tensor input," in orig_moe
    moe_tb.write_text(
        orig_moe.replace(
            "moe_sum(Tensor input,", "moe_sum(int breaking_arg, Tensor input,"
        ),
        encoding="utf-8",
    )
    moe_problems = post_merge.check_kernel_manifest_compatibility(fake_vllm, REPO_ROOT)
    assert "changed_op_schema:moe_sum" in moe_problems

    # R8: `sanitize-build-manifest` strips internal registry/host paths and passes redaction gate.
    raw_manifest = tmp_path / "build-manifest.txt"
    raw_manifest.write_text(
        "\n".join(
            [
                "status=running",
                f"vllm_ref={VERIFIED_PIN}",
                "pytorch_sail_arch=ppu_15;ppu_10",
                "build_image=download.t-head.cn/docker_release/pytorch@sha256:"
                + "9" * 64,
                "reuse_mode=sail-native",
                "reuse_source=/home/runner/work/vllm-sail/artifacts/native-reuse",
                "hgcc=hgcc (T-Head PPU) /ppusw/sdk",
                "status=succeeded",
                f"vllm_commit={VERIFIED_PIN}",
                f"vllm_sail_commit={_sha(740)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        _cli_call(
            "sanitize-build-manifest",
            manifest=raw_manifest,
        )
        == 0
    )
    cleaned = raw_manifest.read_text(encoding="utf-8")
    post_merge.assert_zero_sensitive_leaks(cleaned)
    assert "t-head.cn" not in cleaned
    assert "/home/runner" not in cleaned
    assert "/ppusw" not in cleaned
    assert f"build_image_digest=sha256:{'9' * 64}" in cleaned
    assert "status=succeeded" in cleaned


def test_review_r2_sub1_no_pin_downgrade_and_fail_closed_manifest(
    tmp_path, monkeypatch
):
    sha_a = VERIFIED_PIN
    sha_b = _sha(801)
    sha_c = _sha(802)

    # 1. Counterexample 1: B then C pass probe -> C merges as current verified_pin ->
    #    daily_pin_bump (both auto and manual override=B) must NOT downgrade C -> B!
    cur1 = _record_probe(None, sha_b, pin=sha_a)
    cur2 = _record_probe(cur1, sha_c, pin=sha_a)
    # Before C merges (pin == A): selects C (and manual override=B selects forward B).
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_c, "tags": {}},
            verified_pin=sha_a,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=cur2,
        )["target_sha"]
        == sha_c
    )
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_c, "tags": {}},
            verified_pin=sha_a,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=cur2,
            upstream_ref_override=sha_b,
        )["target_sha"]
        == sha_b
    )
    # After C merges (verified_pin == C): auto AND manual override=B MUST return ""!
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_c, "tags": {}},
            verified_pin=sha_c,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=cur2,
        )["target_sha"]
        == ""
    )
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_c, "tags": {}},
            verified_pin=sha_c,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=cur2,
            upstream_ref_override=sha_b,
        )["target_sha"]
        == ""
    )

    # Also verify prepare_pin_bump rejects non-descendant target_sha when --vllm-repo is provided.
    vllm_git = _init_git_repo(tmp_path / "vllm-ancestry")
    ancestry_shas: list[str] = []
    for idx in range(2):
        ancestry_shas.append(_commit_repo_file(vllm_git, "f.txt", f"{idx}\n", str(idx)))
    fake_sail = tmp_path / "sail-downgrade"
    (fake_sail / ".github").mkdir(parents=True)
    (fake_sail / "csrc" / "upstream").mkdir(parents=True)
    pin_f = fake_sail / ".github" / "vllm-main-verified.commit"
    man_f = fake_sail / "csrc" / "upstream" / "manifest.toml"
    shutil.copyfile(REPO_ROOT / "csrc/upstream/manifest.toml", man_f)
    # Current pin = newer commit ancestry_shas[1]; attempting to bump to older ancestry_shas[0] fails!
    pin_f.write_text(ancestry_shas[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="first-parent descendant"):
        post_merge.prepare_pin_bump(
            repo_root=fake_sail,
            target_sha=ancestry_shas[0],
            vllm_repo=vllm_git,
        )
    # Forward bump ancestry_shas[0] -> ancestry_shas[1] succeeds!
    pin_f.write_text(ancestry_shas[0] + "\n", encoding="utf-8")
    ok_bump = post_merge.prepare_pin_bump(
        repo_root=fake_sail,
        target_sha=ancestry_shas[1],
        vllm_repo=vllm_git,
    )
    assert ok_bump["changed"] == "true"

    # 2. Counterexample 2: Fault injection before rewrite in sanitize_build_manifest_file
    #    wipes raw manifest (fail-closed), and _ppu-build.yaml gates public upload on sanitize success.
    fault_manifest = tmp_path / "raw-fault-manifest.txt"
    fault_manifest.write_text(
        "status=succeeded\nbuild_image=download.t-head.cn/docker_release/pytorch@sha256:"
        + "a" * 64
        + "\n",
        encoding="utf-8",
    )
    orig_read_text = Path.read_text

    def _boom(self: Path, *a, **kw):
        if self == fault_manifest:
            raise OSError("simulated read failure before rewrite")
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", _boom)
    with pytest.raises(OSError, match="simulated read failure"):
        post_merge.sanitize_build_manifest_file(fault_manifest)
    monkeypatch.setattr(Path, "read_text", orig_read_text)
    assert not fault_manifest.exists()

    build_wf = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/_ppu-build.yaml").read_text(encoding="utf-8")
    )["jobs"]["build"]["steps"]
    sanitize_step = next(
        s for s in build_wf if s.get("name") == "Sanitize public build diagnostics"
    )
    upload_diag = next(
        s for s in build_wf if s.get("name") == "Upload build diagnostics"
    )
    upload_public_diag = next(
        s
        for s in build_wf
        if s.get("name") == "Upload sanitized public build diagnostics"
    )
    assert sanitize_step.get("id") == "sanitize_diagnostics"
    assert "inputs.diagnostics_mode != 'public'" in upload_diag["if"]
    assert r"\n" not in upload_diag["with"]["path"]
    assert "${{" not in upload_diag["with"]["path"]
    assert [
        line.strip()
        for line in upload_diag["with"]["path"].splitlines()
        if line.strip()
    ] == ["artifacts/logs/**", "artifacts/build-manifest.txt"]
    assert "inputs.diagnostics_mode == 'public'" in upload_public_diag["if"]
    assert "steps.sanitize_diagnostics.outcome == 'success'" in upload_public_diag["if"]
    assert upload_public_diag["with"]["path"].strip() == "artifacts/build-manifest.txt"


# ---------------------------------------------------------------------------
# 2026-11-24 Maintainer Refinement: Non-PPU Repro Gate, Stub Plugins & @author
# ---------------------------------------------------------------------------


def _make_mock_vllm_git_repo(repo_dir: Path) -> dict[str, str]:
    """Create a real multi-commit git repo with a minimal stdlib vLLM plugin surface."""
    _init_git_repo(repo_dir)
    files = {
        "vllm/__init__.py": (
            '__version__ = "0.34.0.dev0"\n'
            "from vllm.model_executor.models.registry import ModelRegistry\n"
            '__all__ = ["ModelRegistry", "__version__"]\n'
        ),
        "vllm/plugins/__init__.py": (
            "import importlib.metadata\n"
            "import os\n\n"
            "def load_plugins_by_group(group: str) -> dict:\n"
            '    raw = os.environ.get("VLLM_PLUGINS")\n'
            '    allowed = None if raw is None else {p.strip() for p in raw.split(",") if p.strip()}\n'
            "    out = {}\n"
            "    for ep in importlib.metadata.entry_points(group=group):\n"
            "        if allowed is not None and ep.name not in allowed:\n"
            "            continue\n"
            "        out[ep.name] = ep.load()\n"
            "    return out\n\n"
            "def load_general_plugins() -> None:\n"
            '    for fn in load_plugins_by_group("vllm.general_plugins").values():\n'
            "        fn()\n"
        ),
        "vllm/platforms/__init__.py": (
            "import importlib\n"
            "from vllm.platforms.interface import Platform\n"
            "from vllm.plugins import load_plugins_by_group\n\n"
            "def _resolve_platform() -> Platform:\n"
            '    plugins = load_plugins_by_group("vllm.platform_plugins")\n'
            "    for fn in plugins.values():\n"
            "        qual = fn()\n"
            '        mod_name, attr_name = qual.rsplit(".", 1)\n'
            "        cls = getattr(importlib.import_module(mod_name), attr_name)\n"
            "        return cls()\n"
            "    return Platform()\n\n"
            "current_platform = _resolve_platform()\n"
        ),
        "vllm/platforms/interface.py": (
            "from enum import Enum\n\n"
            "class PlatformEnum(Enum):\n"
            '    CUDA = "cuda"\n'
            '    OOT = "oot"\n\n'
            "class Platform:\n"
            "    _enum = PlatformEnum.OOT\n"
            '    device_name = "unspecified"\n'
            '    device_type = "cpu"\n\n'
            "    def is_out_of_tree(self) -> bool:\n"
            "        return self._enum == PlatformEnum.OOT\n"
        ),
        "vllm/model_executor/__init__.py": "",
        "vllm/model_executor/custom_op.py": (
            "op_registry = {}\n"
            "op_registry_oot = {}\n\n\n"
            "class CustomOp:\n"
            "    def __new__(cls, *args, **kwargs):\n"
            "        op_name = cls.__name__\n"
            "        target = op_registry_oot.get(op_name, cls)\n"
            "        return super().__new__(target)\n\n"
            "    @classmethod\n"
            "    def register(cls, name: str, dynamic_arg_dims=None):\n"
            "        def _dec(sub):\n"
            "            sub.name = name\n"
            "            op_registry[name] = sub\n"
            "            return sub\n"
            "        return _dec\n\n"
            "    @classmethod\n"
            "    def register_oot(cls, _decorated_op_cls=None, name: str | None = None):\n"
            "        def _dec(sub):\n"
            "            reg_name = name if name is not None else cls.__name__\n"
            "            sub.name = reg_name\n"
            "            op_registry_oot[reg_name] = sub\n"
            "            return sub\n"
            "        return _dec if _decorated_op_cls is None else _dec(_decorated_op_cls)\n"
        ),
        "vllm/model_executor/models/__init__.py": "",
        "vllm/model_executor/models/registry.py": (
            "class _Registry:\n"
            "    def __init__(self) -> None:\n"
            "        self.models = {}\n\n"
            "    def register_model(self, arch: str, target: str) -> None:\n"
            "        self.models[arch] = target\n\n"
            "    def get_supported_archs(self) -> set[str]:\n"
            "        return set(self.models)\n\n"
            "ModelRegistry = _Registry()\n"
        ),
    }
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    commit = partial(
        _commit,
        repo_dir,
        name="Upstream Maintainer",
        email="12345+upstream-dev@users.noreply.github.com",
    )
    good_sha = commit("healthy baseline")
    shas = {"good": good_sha}

    # Second healthy commit (negative control: must NOT verify as a regression).
    (repo_dir / "README.md").write_text("docs touch\n", encoding="utf-8")
    shas["good_2"] = commit("docs only change")

    # Create independent regression commits branching off `good_sha` for each of the 5 kinds.
    mutations = {
        "cpu_empty_build": (
            "vllm/__init__.py",
            'raise RuntimeError("VLLM_TARGET_DEVICE=empty build broken")\n',
        ),
        "platform_plugin": (
            "vllm/platforms/interface.py",
            "from enum import Enum\n"
            "class PlatformEnum(Enum):\n"
            '    CUDA = "cuda"\n'
            "class Platform:\n"
            "    pass\n",
        ),
        "register_oot": (
            "vllm/model_executor/custom_op.py",
            "op_registry = {}\n"
            "op_registry_oot = {}\n\n\n"
            "class CustomOp:\n"
            "    def __new__(cls, *args, **kwargs):\n"
            "        return super().__new__(cls)\n\n"
            "    @classmethod\n"
            "    def register(cls, name: str, dynamic_arg_dims=None):\n"
            "        def _dec(sub):\n"
            "            sub.name = name\n"
            "            op_registry[name] = sub\n"
            "            return sub\n"
            "        return _dec\n",
        ),
        "model_registry": (
            "vllm/model_executor/models/registry.py",
            "class _Registry:\n"
            "    def __init__(self) -> None:\n"
            "        self.models = {}\n"
            "    def get_supported_archs(self) -> set[str]:\n"
            "        return set(self.models)\n"
            "ModelRegistry = _Registry()\n",
        ),
        "load_general_plugins": (
            "vllm/plugins/__init__.py",
            "def load_plugins_by_group(group: str) -> dict:\n"
            "    return {}\n"
            "def load_general_plugins() -> None:\n"
            "    return None\n",
        ),
    }
    for kind, (rel_path, broken_body) in mutations.items():
        _git(repo_dir, "checkout", "-q", "--detach", good_sha)
        (repo_dir / rel_path).write_text(broken_body, encoding="utf-8")
        shas[kind] = commit(f"break {kind}")

    return shas


@pytest.fixture(scope="module")
def mock_upstream_template(tmp_path_factory):
    repo = tmp_path_factory.mktemp("mock-upstream")
    return repo, _make_mock_vllm_git_repo(repo)


@pytest.fixture
def mock_upstream(mock_upstream_template, tmp_path):
    source, shas = mock_upstream_template
    return shutil.copytree(source, tmp_path / "upstream"), shas


_WORKTREE_PROLOGUE = (
    "set -euo pipefail\n"
    'wt="$(mktemp -d)"\n'
    'trap \'git -C "$VLLM_REPO" worktree remove --force "$wt" >/dev/null 2>&1 || rm -rf "$wt"\' EXIT\n'
    'git -C "$VLLM_REPO" worktree add --quiet --detach "$wt" "$CANDIDATE_SHA"\n'
)
_STUB_PROBE = _WORKTREE_PROLOGUE + (
    f'PYTHONPATH="$STUB_SITE_DIR:$wt" "{sys.executable}" "$STUB_CHECK_SCRIPT"\n'
)

_SETUP_PROBE = _WORKTREE_PROLOGUE + (
    f'"{sys.executable}" "$wt/setup.py"\n'
    f'PYTHONPATH="$wt" "{sys.executable}" "$STUB_CHECK_SCRIPT"\n'
)


@pytest.mark.parametrize(
    ("stage", "target_signature", "expected_kind", "expected_mode"),
    [
        (
            "wheel_build",
            "VLLM_TARGET_DEVICE=empty",
            "cpu_empty_build",
            "cpu_empty_build",
        ),
        (
            "plugin_registration",
            "vllm.platforms.Platform",
            "platform_plugin",
            "stub_plugin_cpu",
        ),
        (
            "plugin_registration",
            "CustomOp.register_oot",
            "register_oot",
            "stub_plugin_cpu",
        ),
        (
            "plugin_registration",
            "ModelRegistry.register_model",
            "model_registry",
            "stub_plugin_cpu",
        ),
        (
            "plugin_registration",
            "vllm.plugins.load_general_plugins",
            "load_general_plugins",
            "stub_plugin_cpu",
        ),
    ],
)
def test_non_ppu_repro_hard_gate_real_stub_plugins_all_five_kinds(
    tmp_path, mock_upstream, stage, target_signature, expected_kind, expected_mode
):
    """Execute real inline stub plugin / CPU checks on a 2-commit git repo for all 5 kinds."""
    repo, shas = mock_upstream
    repro_out = tmp_path / f"repro-{expected_kind}.json"

    # Real subprocess probe checking out $CANDIDATE_SHA and executing materialized
    # $STUB_SITE_DIR + $STUB_CHECK_SCRIPT with zero vllm-sail and zero PPU hardware.
    rc = _cli_call(
        "verify-non-ppu-repro",
        vllm_repo=repo,
        last_good_sha=shas["good"],
        first_failing_sha=shas[expected_kind],
        stage=stage,
        target_signature=target_signature,
        probe_cmd=_STUB_PROBE,
        output_json=repro_out,
    )
    assert rc == 0
    repro_data = _read_json(repro_out)
    post_merge.assert_zero_sensitive_leaks(repro_out.read_text(encoding="utf-8"))
    expected_phase = (
        "build_import" if expected_mode == "cpu_empty_build" else "stub_check"
    )
    expected_source = (
        "upstream_import_check"
        if expected_mode == "cpu_empty_build"
        else "stub_plugin_check"
    )
    expected_repro = {
        "failure_source": expected_source,
        "first_failing_check_executed": True,
        "first_failing_exit_code": 1,
        "first_failing_phase": expected_phase,
        "first_failing_sha": shas[expected_kind],
        "infra_error": False,
        "last_good_check_executed": True,
        "last_good_exit_code": 0,
        "last_good_phase": expected_phase,
        "last_good_sha": shas["good"],
        "mode": expected_mode,
        "repro_kind": expected_kind,
        "verified": True,
    }
    if expected_mode == "cpu_empty_build":
        expected_repro["observed_signature"] = "VLLM_TARGET_DEVICE=empty"
    assert repro_data == expected_repro

    # Feed verified receipt + commit author metadata into `publish` CLI end-to-end.
    commit_json = tmp_path / f"commit-{expected_kind}.json"
    commit_json.write_text(
        json.dumps(
            {
                "sha": shas[expected_kind],
                "author": {"login": "kevin-luu", "type": "User"},
            }
        ),
        encoding="utf-8",
    )
    pub_dir = tmp_path / f"pub-{expected_kind}"
    summary_path = tmp_path / f"summary-{expected_kind}.md"
    pub_rc = _cli_call(
        "publish",
        "--public-plugin-break",
        gear="probe",
        status="fail",
        sail_sha=_sha(901),
        upstream_sha=shas[expected_kind],
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=shas[expected_kind],
        last_good_sha=shas["good"],
        failure_stage=stage,
        target_signature=target_signature,
        non_ppu_repro_json=repro_out,
        upstream_commit_json=commit_json,
        public_dir=pub_dir,
        step_summary=summary_path,
    )
    assert pub_rc == 0
    summary_json = _read_json(pub_dir / "public-summary.json")
    issue_json = _read_json(pub_dir / "issue-payload.json")
    assert summary_json["triage"]["classification"] == "plugin_interface_break"
    assert summary_json["triage"]["non_ppu_repro_verified"] is True
    assert summary_json["triage"]["non_ppu_repro_mode"] == expected_mode
    assert summary_json["triage"]["repro_kind"] == expected_kind
    assert summary_json["bisect"]["first_failing_author"] == "kevin-luu"
    assert issue_json["should_file_sail_issue"] is False
    assert issue_json["should_file_upstream_issue"] is False
    assert issue_json["first_failing_author"] == "kevin-luu"

    repro_md = issue_json["upstream_reproducer_markdown"]
    assert "````markdown\n" in repro_md
    assert "(cc @kevin-luu)" in repro_md
    assert f"(`{expected_kind}`)" in repro_md
    # Extract the embedded bash script and verify syntax with `bash -n`.
    bash_block = repro_md.split("```bash\n", 1)[1].split("\n```", 1)[0]
    script_file = tmp_path / f"repro-{expected_kind}.sh"
    script_file.write_text(bash_block + "\n", encoding="utf-8")
    syntax = subprocess.run(
        ["bash", "-n", str(script_file)], capture_output=True, text=True
    )
    assert syntax.returncode == 0, syntax.stderr
    post_merge.assert_zero_sensitive_leaks(repro_md)
    post_merge.assert_zero_sensitive_leaks(summary_path.read_text(encoding="utf-8"))


def test_non_ppu_repro_hard_gate_negative_controls_ppu_only_and_tampered_evidence(
    tmp_path,
    mock_upstream,
):
    repo, shas = mock_upstream

    # 1. Real negative control A: both last_good and candidate exit 0 -> verified=False!
    no_repro = post_merge.verify_non_ppu_reproducer(
        vllm_repo=repo,
        last_good_sha=shas["good"],
        first_failing_sha=shas["good_2"],
        stage="plugin_registration",
        target_signature="vllm.plugins.load_general_plugins",
        probe_cmd=_STUB_PROBE,
    )
    assert no_repro.last_good_exit_code == 0
    assert no_repro.first_failing_exit_code == 0
    assert no_repro.verified is False

    # 2. Real negative control B: last_good itself fails (control broken) -> verified=False!
    broken_ctrl = post_merge.verify_non_ppu_reproducer(
        vllm_repo=repo,
        last_good_sha=shas["register_oot"],
        first_failing_sha=shas["model_registry"],
        stage="plugin_registration",
        target_signature="CustomOp.register_oot",
        probe_cmd=_STUB_PROBE,
    )
    assert broken_ctrl.last_good_exit_code != 0
    assert broken_ctrl.verified is False

    # 3. Every PPU hardware stage (ppu_probe_smoke / rc_*) WITHOUT CPU/stub repro MUST
    #    route to vllm-sail internal tracking with zero upstream payload!
    for ppu_stage in sorted(post_merge.PPU_HARDWARE_STAGES):
        out_dir = tmp_path / f"ppu-only-{ppu_stage}"
        res = post_merge.publish_sanitized_channels(
            gear="probe" if ppu_stage == "ppu_probe_smoke" else "rc_qualify",
            status="fail",
            sail_sha=_sha(910),
            upstream_sha=shas["register_oot"],
            verified_pin=VERIFIED_PIN,
            cpu_status="pass",
            ppu_status="fail",
            first_failing_sha=shas["register_oot"],
            last_good_sha=shas["good"],
            outcome=post_merge.ProbeOutcome(
                status="fail",
                stage=ppu_stage,
                target_signature="vllm.plugins.load_general_plugins",
                is_public_plugin_interface=True,
                non_ppu_repro=None,
            ),
            first_failing_author="kevin-luu",
            public_dir=out_dir,
        )
        assert (
            res["public_summary"]["triage"]["classification"]
            == "sail_internal_patch_drift"
        )
        assert res["public_summary"]["triage"]["non_ppu_repro_verified"] is False
        assert res["public_summary"]["bisect"]["first_failing_author"] is None
        assert res["issue_payload"]["should_file_sail_issue"] is True
        assert res["issue_payload"]["should_file_upstream_issue"] is False
        assert res["issue_payload"]["upstream_reproducer_markdown"] == ""
        assert "@kevin-luu" not in res["markdown"]

    # 4. Every SAIL-internal stage blocks plugin_interface_break EVEN WITH valid repro evidence!
    valid_stub = post_merge.NonPpuReproEvidence(
        mode="stub_plugin_cpu",
        repro_kind="load_general_plugins",
        last_good_sha=shas["good"],
        first_failing_sha=shas["load_general_plugins"],
        last_good_exit_code=0,
        first_failing_exit_code=1,
        verified=True,
        last_good_phase="stub_check",
        first_failing_phase="stub_check",
        last_good_check_executed=True,
        first_failing_check_executed=True,
        infra_error=False,
        failure_source="stub_plugin_check",
    )
    for internal_stage in sorted(post_merge.SAIL_INTERNAL_ONLY_STAGES):
        triage = post_merge.classify_failure(
            post_merge.ProbeOutcome(
                status="fail",
                stage=internal_stage,
                target_signature="vllm.plugins.load_general_plugins",
                is_public_plugin_interface=True,
                non_ppu_repro=valid_stub,
            ),
            last_good_sha=shas["good"],
            first_failing_sha=shas["load_general_plugins"],
            require_shas=True,
        )
        assert triage["classification"] == "sail_internal_patch_drift"
        assert triage["non_ppu_repro_verified"] is False

    # 5. Tampered / bool-trapped / stale / mismatched-stage evidence MUST fail closed!
    bad_evidences = [
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["load_general_plugins"],
            1,
            1,
            True,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["load_general_plugins"],
            0,
            0,
            True,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["load_general_plugins"],
            False,  # type: ignore[arg-type]
            True,  # type: ignore[arg-type]
            True,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["good"],
            0,
            1,
            True,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["register_oot"],
            0,
            1,
            True,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),  # mismatched first_failing_sha
        post_merge.NonPpuReproEvidence(
            "cpu_empty_build",
            "cpu_empty_build",
            shas["good"],
            shas["load_general_plugins"],
            0,
            1,
            True,
            "build_import",
            "build_install",
            True,
            False,
            False,
            "upstream_build_source",
        ),  # wrong mode for plugin_registration
        post_merge.NonPpuReproEvidence(
            "stub_plugin_cpu",
            "load_general_plugins",
            shas["good"],
            shas["load_general_plugins"],
            0,
            1,
            False,
            "stub_check",
            "stub_check",
            True,
            True,
            False,
            "stub_plugin_check",
        ),
    ]
    for idx, ev in enumerate(bad_evidences):
        triage = post_merge.classify_failure(
            post_merge.ProbeOutcome(
                status="fail",
                stage="plugin_registration",
                target_signature="vllm.plugins.load_general_plugins",
                is_public_plugin_interface=True,
                non_ppu_repro=ev,
            ),
            last_good_sha=shas["good"],
            first_failing_sha=shas["load_general_plugins"],
            require_shas=True,
        )
        assert triage["classification"] == "sail_internal_patch_drift", (
            f"case {idx} leaked"
        )
        assert triage["non_ppu_repro_verified"] is False

    # 6. Forged JSON (`verified: true` with `first_failing_exit_code: 0`) & corrupted JSON on `publish` CLI
    forged_json = tmp_path / "forged-repro.json"
    forged_json.write_text(
        json.dumps(
            {
                "mode": "stub_plugin_cpu",
                "repro_kind": "load_general_plugins",
                "last_good_sha": shas["good"],
                "first_failing_sha": shas["load_general_plugins"],
                "last_good_exit_code": 0,
                "first_failing_exit_code": 0,
                "last_good_phase": "stub_check",
                "first_failing_phase": "stub_check",
                "last_good_check_executed": True,
                "first_failing_check_executed": True,
                "infra_error": False,
                "failure_source": "stub_plugin_check",
                "verified": True,
            }
        ),
        encoding="utf-8",
    )
    corrupt_json = tmp_path / "corrupt-repro.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    for label, path in (("forged", forged_json), ("corrupt", corrupt_json)):
        pub_dir = tmp_path / f"pub-{label}"
        assert (
            _cli_call(
                "publish",
                "--public-plugin-break",
                gear="probe",
                status="fail",
                sail_sha=_sha(911),
                upstream_sha=shas["load_general_plugins"],
                first_failing_sha=shas["load_general_plugins"],
                last_good_sha=shas["good"],
                failure_stage="plugin_registration",
                target_signature="vllm.plugins.load_general_plugins",
                non_ppu_repro_json=path,
                public_dir=pub_dir,
            )
            == 0
        )
        pub_sum = _read_json(pub_dir / "public-summary.json")
        pub_iss = _read_json(pub_dir / "issue-payload.json")
        assert pub_sum["triage"]["classification"] == "sail_internal_patch_drift"
        assert pub_iss["should_file_sail_issue"] is True
        assert pub_iss["upstream_reproducer_markdown"] == ""


def test_upstream_reproducer_author_resolution_fenced_template_and_zero_bare_ping(
    tmp_path, monkeypatch
):
    bad_sha = _sha(920)
    good_sha = _sha(919)
    sail_sha = _sha(921)

    # 1. Handle sanitization & commit metadata parsing matrix.
    assert post_merge.sanitize_github_login("youkaichao") == "youkaichao"
    assert post_merge.sanitize_github_login("kevin-luu") == "kevin-luu"
    assert post_merge.sanitize_github_login("A1") == "A1"
    for invalid in (
        "",
        None,
        "@alice",
        "-leading",
        "trailing-",
        "double--hyphen",
        "dependabot[bot]",
        "vllm-project/maintainers",
        "alice\ncc @bob",
        "a" * 40,
        "wb-998877",
        "step-5-preview",
    ):
        assert post_merge.sanitize_github_login(invalid) == "", f"accepted {invalid!r}"

    # Valid user commit metadata
    assert (
        post_merge.parse_commit_author_login(
            {"sha": bad_sha, "author": {"login": "youkaichao", "type": "User"}},
            expected_sha=bad_sha,
        )
        == "youkaichao"
    )
    # Bot user (even with noreply email) degrades to ""
    assert (
        post_merge.parse_commit_author_login(
            {
                "sha": bad_sha,
                "author": {"login": "dependabot", "type": "Bot"},
                "commit": {
                    "author": {"email": "49699333+dependabot@users.noreply.github.com"}
                },
            },
            expected_sha=bad_sha,
        )
        == ""
    )
    # Null author + GitHub noreply email resolves login cleanly
    assert (
        post_merge.parse_commit_author_login(
            {
                "sha": bad_sha,
                "author": None,
                "commit": {
                    "author": {"email": "987654+kevin-luu@users.noreply.github.com"}
                },
            },
            expected_sha=bad_sha,
        )
        == "kevin-luu"
    )
    # Null author + corporate/private email degrades to "" (zero email leak)
    assert (
        post_merge.parse_commit_author_login(
            {
                "sha": bad_sha,
                "author": None,
                "commit": {"author": {"email": "dev@alibaba-inc.com"}},
            },
            expected_sha=bad_sha,
        )
        == ""
    )
    # Mismatched commit SHA degrades to ""
    assert (
        post_merge.parse_commit_author_login(
            {"sha": good_sha, "author": {"login": "youkaichao", "type": "User"}},
            expected_sha=bad_sha,
        )
        == ""
    )

    # 2. Remote lookup helper (mocked urlopen): valid 200 vs network failure + repo allowlist.
    monkeypatch.setattr(
        post_merge.urllib.request,
        "urlopen",
        lambda req, timeout=10: io.BytesIO(
            json.dumps(
                {"sha": bad_sha, "author": {"login": "youkaichao", "type": "User"}}
            ).encode("utf-8")
        ),
    )
    assert (
        post_merge.resolve_upstream_commit_author(bad_sha, fetch_remote=True)
        == "youkaichao"
    )
    # Non-allowlisted repo is rejected fail-closed.
    assert (
        post_merge.resolve_upstream_commit_author(
            bad_sha, repo="internal/repo", fetch_remote=True
        )
        == ""
    )

    def _net_fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(post_merge.urllib.request, "urlopen", _net_fail)
    assert post_merge.resolve_upstream_commit_author(bad_sha, fetch_remote=True) == ""

    # 3. Fenced markdown template invariant: `@author` ONLY inside ````markdown fence, ZERO bare pings!
    repro_ev = post_merge.NonPpuReproEvidence(
        mode="stub_plugin_cpu",
        repro_kind="platform_plugin",
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        last_good_exit_code=0,
        first_failing_exit_code=1,
        verified=True,
        last_good_phase="stub_check",
        first_failing_phase="stub_check",
        last_good_check_executed=True,
        first_failing_check_executed=True,
        infra_error=False,
        failure_source="stub_plugin_check",
    )
    with_author = post_merge.render_upstream_reproducer(
        first_failing_sha=bad_sha,
        last_good_sha=good_sha,
        sail_sha=sail_sha,
        stage="plugin_registration",
        target_signature="vllm.platforms.Platform",
        repro_kind="platform_plugin",
        first_failing_author="youkaichao",
        non_ppu_repro=repro_ev,
        run_url="https://github.com/vllm-project/vllm-sail/actions/runs/55555",
    )
    parts = with_author.split("````markdown\n", 1)
    assert len(parts) == 2
    before_fence = parts[0]
    inside_and_after = parts[1].split("\n````", 1)
    assert len(inside_and_after) == 2
    inside_fence, after_fence = inside_and_after
    assert "@" not in before_fence
    assert "@" not in after_fence
    assert f"`{bad_sha}` (cc @youkaichao)" in inside_fence
    assert "vllm.platform_plugins" in inside_fence
    assert "StubPlatform" in inside_fence
    assert f"`{good_sha}` -> `0`; `{bad_sha}` -> `1`" in inside_fence

    # Missing/sensitive author degrades cleanly to SHA-only with zero `@` mentions.
    without_author = post_merge.render_upstream_reproducer(
        first_failing_sha=bad_sha,
        last_good_sha=good_sha,
        sail_sha=sail_sha,
        stage="plugin_registration",
        target_signature="ModelRegistry.register_model",
        repro_kind="model_registry",
        first_failing_author="wb-998877",
        non_ppu_repro=None,
    )
    assert "@" not in without_author
    assert bad_sha in without_author
    assert "StubOOTForCausalLM" in without_author
    post_merge.assert_zero_sensitive_leaks(without_author)

    # Verify full GITHUB_STEP_SUMMARY output also has zero bare pings outside fenced block!
    summary_file = tmp_path / "step_summary.md"
    post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=sail_sha,
        upstream_sha=bad_sha,
        verified_pin=VERIFIED_PIN,
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=bad_sha,
        last_good_sha=good_sha,
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="plugin_registration",
            target_signature="vllm.platforms.Platform",
            is_public_plugin_interface=True,
            non_ppu_repro=repro_ev,
        ),
        first_failing_author="youkaichao",
        public_dir=tmp_path / "pub-fenced",
        step_summary_path=summary_file,
    )
    full_md = summary_file.read_text(encoding="utf-8")
    md_before, md_rest = full_md.split("````markdown\n", 1)
    md_inside, md_after = md_rest.split("\n````", 1)
    assert "@" not in md_before
    assert "@" not in md_after
    assert "@youkaichao" in md_inside


def test_verify_non_ppu_reproducer_builtin_runner_workflow_and_fingerprint_compat(
    tmp_path, monkeypatch
):
    # 1. Built-in runner path (`probe_cmd=""`) uses git worktree, VLLM_TARGET_DEVICE=empty,
    #    VLLM_PLUGINS=stub, cleans up worktrees, and fails closed on TimeoutExpired.
    good_sha = _sha(930)
    bad_sha = _sha(931)
    calls: list[tuple[list[str], dict[str, str]]] = []
    removed_worktrees: list[str] = []

    def _fake_run(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        calls.append((cmd_list, dict(kwargs.get("env") or {})))
        if (
            cmd_list[:4] == ["git", "-C", str(tmp_path), "worktree"]
            and cmd_list[4] == "add"
        ):
            wt_path = Path(cmd_list[7])
            wt_path.mkdir(parents=True, exist_ok=True)
            (wt_path / "tools").mkdir(exist_ok=True)
            (wt_path / "tools" / "use_existing_torch.py").write_text(
                "", encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if (
            cmd_list[:4] == ["git", "-C", str(tmp_path), "worktree"]
            and cmd_list[4] == "remove"
        ):
            removed_worktrees.append(cmd_list[6])
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if "repro_check.py" in " ".join(cmd_list):
            sha = (kwargs.get("env") or {}).get("CANDIDATE_SHA")
            return subprocess.CompletedProcess(
                cmd_list, 0 if sha == good_sha else 1, "", ""
            )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    monkeypatch.setattr(post_merge.subprocess, "run", _fake_run)
    ev = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="plugin_registration",
        target_signature="CustomOp.register_oot",
    )
    assert ev.verified is True
    assert ev.mode == "stub_plugin_cpu"
    assert ev.repro_kind == "register_oot"
    assert ev.last_good_exit_code == 0
    assert ev.first_failing_exit_code == 1
    assert len(removed_worktrees) == 2
    pip_calls = [c for c in calls if "pip" in c[0] and "install" in c[0]]
    assert len(pip_calls) == 2
    for _, env_used in pip_calls:
        assert env_used["VLLM_TARGET_DEVICE"] == "empty"
        assert env_used["CUDA_VISIBLE_DEVICES"] == ""
        assert env_used["VLLM_PLUGINS"] == "stub"

    # Timeout during first_failing_sha -> verified=False (never false-positive regression!)
    def _timeout_on_bad(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        if (
            "repro_check.py" in " ".join(cmd_list)
            and (kwargs.get("env") or {}).get("CANDIDATE_SHA") == bad_sha
        ):
            raise subprocess.TimeoutExpired(cmd_list, 10)
        return _fake_run(cmd, **kwargs)

    monkeypatch.setattr(post_merge.subprocess, "run", _timeout_on_bad)
    ev_to = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="plugin_registration",
        target_signature="CustomOp.register_oot",
    )
    assert ev_to.verified is False
    assert ev_to.first_failing_exit_code == 124

    # 2. Verify upstream-canary.yaml wires verify-non-ppu-repro, --non-ppu-repro-json,
    #    --fetch-upstream-author, and explicitly forbids cross-repo upstream issue creation.
    wf_raw = CANARY_WORKFLOW.read_text(encoding="utf-8")
    assert "verify-non-ppu-repro" in wf_raw
    assert "/tmp/post-merge-cpu/non-ppu-repro.json" in wf_raw
    assert "--non-ppu-repro-json /tmp/post-merge-meta/non-ppu-repro.json" in wf_raw
    assert "--fetch-upstream-author" in wf_raw
    assert "payload.should_file_upstream_issue" in wf_raw

    # 3. Verify ppu_native_fingerprint_compat.json matches current _ppu-build.yaml /
    #    build_ppu_wheels.sh / ppu_wheel_manifest.py after merging main.
    compat = _read_json(REPO_ROOT / "scripts/ci/ppu_native_fingerprint_compat.json")
    assert set(compat) == set(wheel_manifest.FINGERPRINT_COMPAT_PATHS)
    for rel_path, entry in compat.items():
        actual_sha = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        assert entry["current"] == actual_sha, (
            f"ppu_native_fingerprint_compat.json stale for {rel_path}"
        )


def _make_repro_runner(
    repo,
    bad_sha,
    *,
    bad_pip_rc: int = 0,
    bad_pip_stderr: str = "",
    bad_check_rc: int = 1,
    bad_check_stderr: str = "",
):
    counters = {"bad_stub_executions": 0}

    def _fake_run(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        env = kwargs.get("env") or {}
        sha = env.get("CANDIDATE_SHA")
        if (
            cmd_list[:4] == ["git", "-C", str(repo), "worktree"]
            and cmd_list[4] == "add"
        ):
            wt_path = Path(cmd_list[7])
            wt_path.mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if (
            cmd_list[:4] == ["git", "-C", str(repo), "worktree"]
            and cmd_list[4] == "remove"
        ):
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if "pip" in cmd_list and "install" in cmd_list:
            if sha == bad_sha:
                return subprocess.CompletedProcess(
                    cmd_list, bad_pip_rc, "", bad_pip_stderr
                )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        if "repro_check.py" in " ".join(cmd_list):
            if sha == bad_sha:
                counters["bad_stub_executions"] += 1
                return subprocess.CompletedProcess(
                    cmd_list, bad_check_rc, "", bad_check_stderr
                )
            return subprocess.CompletedProcess(cmd_list, 0, "", "")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    return _fake_run, counters


def test_reproducer_install_failing_before_stub_cannot_classify_upstream(
    tmp_path, monkeypatch
):
    good_sha, bad_sha, sail_sha = _sha(940), _sha(941), _sha(942)
    # Counterexample 1 (exact Round-1 P1): stub_plugin_cpu where bad pip hits ENOSPC;
    # stub never executes -> MUST be unverified, infra_error=True, sail_internal_patch_drift, no upstream draft!
    fake_enospc, cnt1 = _make_repro_runner(
        tmp_path,
        bad_sha,
        bad_pip_rc=1,
        bad_pip_stderr="ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device",
    )
    monkeypatch.setattr(post_merge.subprocess, "run", fake_enospc)
    ev_enospc = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="plugin_registration",
        target_signature="vllm.plugins.load_general_plugins",
    )
    assert cnt1["bad_stub_executions"] == 0
    assert ev_enospc.verified is False
    assert ev_enospc.infra_error is True
    assert ev_enospc.first_failing_check_executed is False
    assert ev_enospc.first_failing_phase == "infra_error"
    pub_enospc = post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=sail_sha,
        upstream_sha=bad_sha,
        verified_pin=VERIFIED_PIN,
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        first_failing_sha=bad_sha,
        last_good_sha=good_sha,
        outcome=post_merge.ProbeOutcome(
            status="fail",
            stage="plugin_registration",
            target_signature="vllm.plugins.load_general_plugins",
            is_public_plugin_interface=True,
            non_ppu_repro=ev_enospc,
        ),
        first_failing_author="kevin-luu",
        public_dir=tmp_path / "pub-p1-enospc",
    )
    assert (
        pub_enospc["public_summary"]["triage"]["classification"]
        == "sail_internal_patch_drift"
    )
    assert pub_enospc["issue_payload"]["upstream_reproducer_markdown"] == ""
    assert pub_enospc["issue_payload"]["should_file_sail_issue"] is True

    # Counterexample 2: stub_plugin_cpu where bad pip fails with a non-infra build error
    # (stub check STILL never executed) -> MUST remain verified=False!
    fake_bad_pip, cnt2 = _make_repro_runner(
        tmp_path,
        bad_sha,
        bad_pip_rc=1,
        bad_pip_stderr="SyntaxError: invalid syntax in setup.py",
    )
    monkeypatch.setattr(post_merge.subprocess, "run", fake_bad_pip)
    ev_no_stub = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="plugin_registration",
        target_signature="CustomOp.register_oot",
    )
    assert cnt2["bad_stub_executions"] == 0
    assert ev_no_stub.verified is False
    assert ev_no_stub.first_failing_phase == "install"
    assert ev_no_stub.first_failing_check_executed is False


def _verify_build_install(tmp_path, good_sha, bad_sha, **options):
    return post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="wheel_build",
        target_signature="VLLM_TARGET_DEVICE=empty",
        **options,
    )


def _build_outcome(evidence):
    return post_merge.ProbeOutcome(
        status="fail",
        stage="wheel_build",
        target_signature="VLLM_TARGET_DEVICE=empty",
        is_public_plugin_interface=True,
        non_ppu_repro=evidence,
    )


# Counterexample 3: cpu_empty_build where bad pip fails with ENOSPC / network / SIGKILL /
# Errno 122 (EDQUOT) / Errno 5 (EIO) / Errno 116 (ESTALE) / pip host RuntimeError /
# 0-line metadata wrapper / opaque error -> infra_error, verified=False!
@pytest.mark.parametrize(
    "err_rc,err_msg",
    [
        (1, "OSError: [Errno 28] No space left on device"),
        (1, "OSError: [Errno 122] Disk quota exceeded"),
        (1, "OSError: [Errno 5] Input/output error"),
        (
            1,
            "Building wheel for vllm (pyproject.toml) ... error\n"
            "OSError: [Errno 122] Disk quota exceeded",
        ),
        (1, "OSError: [Errno 116] Stale file handle"),
        (
            1,
            "ERROR: Could not install packages due to an OSError: [Errno 2] host temp missing",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/usr/lib/python3/site-packages/pip/_vendor/rich/live.py", line 113, in start\n'
            '  File "/usr/lib/python3.12/threading.py", line 992, in start\n'
            "RuntimeError: can't start new thread",
        ),
        (
            1,
            "× Preparing metadata (pyproject.toml) did not run successfully.\n"
            "│ exit code: 1\n"
            "╰─> [0 lines of output]\n"
            "note: This error originates from a subprocess, and is likely not a problem with pip.\n"
            "error: metadata-generation-failed",
        ),
        (1, "RuntimeError: runner worker pool exhausted"),
        (
            1,
            "RuntimeError: runner worker pool exhausted\n"
            "ERROR: Could not build wheels for vllm, which is required to install pyproject.toml-based projects",
        ),
        (
            1,
            "RuntimeError: runner crashed (env VLLM_TARGET_DEVICE=empty in setup.py)\n"
            "ERROR: Could not build wheels for vllm, which is required to install pyproject.toml-based projects",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 20, in <module>\n'
            "    t.start()\n"
            '  File "/usr/lib/python3.11/threading.py", line 975, in start\n'
            "    _start_new_thread()\n"
            "RuntimeError: host thread pool exhausted",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 30, in run\n'
            '    subprocess.check_call(["cmake", ".."])\n'
            '  File "/usr/lib/python3.11/subprocess.py", line 1950, in _execute_child\n'
            "    raise child_exception_type(errno_num, err_msg, err_filename)\n"
            "FileNotFoundError: [Errno 2] No such file or directory: 'cmake'",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/usr/lib/python3.11/urllib/request.py", line 100, in urlopen\n'
            '    raise ValueError("bad proxy config")\n'
            "ValueError: bad proxy config\n\n"
            "The above exception was the direct cause of the following exception:\n\n"
            "Traceback (most recent call last):\n"
            '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 50, in <module>\n'
            '    raise RuntimeError("wheel fetch failed")\n'
            "RuntimeError: wheel fetch failed",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 1, in <module>\n'
            "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported\n"
            "Exception: runner worker pool exhausted",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported",
        ),
        (
            1,
            "Traceback (most recent call last):\n"
            '  File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 374, in prepare_metadata_for_build_wheel\n'
            "    self.run_setup()\n"
            "RuntimeError: corrupted setuptools installation",
        ),
        (1, "ConnectionError: Temporary failure in name resolution"),
        (
            1,
            "",
        ),  # opaque pip failure without any upstream build-backend/source error signal
        (137, "Killed"),
    ],
)
def test_install_infra_is_not_an_upstream_build_reproducer(
    tmp_path, monkeypatch, err_rc, err_msg
):
    good_sha, bad_sha = _sha(940), _sha(941)
    fake_build_infra, _ = _make_repro_runner(
        tmp_path, bad_sha, bad_pip_rc=err_rc, bad_pip_stderr=err_msg
    )
    monkeypatch.setattr(post_merge.subprocess, "run", fake_build_infra)
    ev_build_infra = _verify_build_install(
        tmp_path,
        good_sha,
        bad_sha,
    )
    assert ev_build_infra.verified is False, f"leaked infra stderr={err_msg!r}"
    assert ev_build_infra.infra_error is True, f"not infra stderr={err_msg!r}"
    assert ev_build_infra.first_failing_phase == "infra_error"
    assert ev_build_infra.failure_source == "infra_or_unknown"
    assert (
        post_merge.classify_failure(
            _build_outcome(ev_build_infra),
            last_good_sha=good_sha,
            first_failing_sha=bad_sha,
            require_shas=True,
        )["classification"]
        == "sail_internal_patch_drift"
    )


# Normal controls 1–4: cpu_empty_build where bad pip fails with genuine structurally
# attributed upstream build/packaging errors (setup.py RuntimeError, setup.py missing
# requirements/common.txt [Errno 2], PEP 517 _in_process.py + setup.py + pip wheel summary,
# and setup.py -> CMake Error at CMakeLists.txt) -> verified=True!
@pytest.mark.parametrize(
    "build_err_msg",
    [
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 18, in <module>\n'
        '    raise RuntimeError("VLLM_TARGET_DEVICE=empty unsupported in setup.py")\n'
        "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported in setup.py",
        "Preparing metadata (pyproject.toml) ... error\n"
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 42, in get_requirements\n'
        '    with open("requirements/common.txt") as f:\n'
        "FileNotFoundError: [Errno 2] No such file or directory: 'requirements/common.txt'",
        "  error: subprocess-exited-with-error\n"
        "  × Preparing metadata (pyproject.toml) did not run successfully.\n"
        "  │ exit code: 1\n"
        "  ╰─> [10 lines of output]\n"
        "      Traceback (most recent call last):\n"
        '        File "/opt/py/lib/python3.13/site-packages/pip/_vendor/pyproject_hooks/_in_process/_in_process.py", line 389, in <module>\n'
        "          main()\n"
        '        File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 12, in <module>\n'
        '          raise RuntimeError("VLLM_TARGET_DEVICE=empty broken")\n'
        "      RuntimeError: VLLM_TARGET_DEVICE=empty broken\n"
        "      [end of output]\n"
        "  note: This error originates from a subprocess, and is likely not a problem with pip.\n"
        "error: metadata-generation-failed\n"
        "ERROR: Could not build wheels for vllm, which is required to install pyproject.toml-based projects",
        "CMake Error at CMakeLists.txt:42 (message):\n"
        "  Unsupported target device empty\n"
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 210, in build_extensions\n'
        '    subprocess.check_call(["cmake", ".."])\n'
        '  File "/usr/lib/python3.11/subprocess.py", line 413, in check_call\n'
        "    raise CalledProcessError(retcode, cmd)\n"
        "subprocess.CalledProcessError: Command '['cmake', '..']' returned non-zero exit status 1.",
        # Real setuptools 80.9.0 build_meta.run_setup -> exec(code, locals()) `<string>` frames:
        "  error: subprocess-exited-with-error\n"
        "  × Preparing metadata (pyproject.toml) did not run successfully.\n"
        "  │ exit code: 1\n"
        "  ╰─> [15 lines of output]\n"
        "      Traceback (most recent call last):\n"
        '        File "/opt/homebrew/lib/python3.11/site-packages/pip/_vendor/pyproject_hooks/_in_process/_in_process.py", line 389, in <module>\n'
        "          main()\n"
        '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 374, in prepare_metadata_for_build_wheel\n'
        "          self.run_setup()\n"
        '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
        "          exec(code, locals())\n"
        '        File "<string>", line 1, in <module>\n'
        "      RuntimeError: VLLM_TARGET_DEVICE=empty unsupported in setup.py\n"
        "      [end of output]\n"
        "error: metadata-generation-failed",
        "      Traceback (most recent call last):\n"
        '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
        "          exec(code, locals())\n"
        '        File "<string>", line 1, in <module>\n'
        "      FileNotFoundError: [Errno 2] No such file or directory: 'requirements/common.txt'",
        "      Traceback (most recent call last):\n"
        '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
        "          exec(code, locals())\n"
        '        File "<string>", line 1\n'
        "          def broken(:\n"
        "                     ^\n"
        "      SyntaxError: invalid syntax",
    ],
)
def test_attributed_source_failure_verifies_build_reproducer(
    tmp_path, monkeypatch, build_err_msg
):
    good_sha, bad_sha = _sha(940), _sha(941)
    fake_real_build_fail, _ = _make_repro_runner(
        tmp_path,
        bad_sha,
        bad_pip_rc=1,
        bad_pip_stderr=build_err_msg,
    )
    monkeypatch.setattr(post_merge.subprocess, "run", fake_real_build_fail)
    ev_real_build = _verify_build_install(
        tmp_path,
        good_sha,
        bad_sha,
    )
    assert ev_real_build.verified is True, (
        f"rejected genuine build err={build_err_msg!r}"
    )
    assert ev_real_build.infra_error is False
    assert ev_real_build.last_good_phase == "build_import"
    assert ev_real_build.last_good_check_executed is True
    assert ev_real_build.first_failing_phase == "build_install"
    assert ev_real_build.failure_source == "upstream_build_source"
    assert (
        post_merge.classify_failure(
            _build_outcome(ev_real_build),
            last_good_sha=good_sha,
            first_failing_sha=bad_sha,
            require_shas=True,
        )["classification"]
        == "plugin_interface_break"
    )


def test_forged_build_or_stub_evidence_cannot_classify_upstream():
    good_sha, bad_sha = _sha(940), _sha(941)
    # Counterexample 4: forged serialized JSON claiming verified=True with invalid phase,
    # invalid/mismatched failure_source, or missing required fields -> fails closed!
    claimed_regression = {
        "last_good_sha": good_sha,
        "first_failing_sha": bad_sha,
        "last_good_exit_code": 0,
        "first_failing_exit_code": 1,
        "verified": True,
    }
    forged_payloads = [
        {
            **claimed_regression,
            "mode": "stub_plugin_cpu",
            "repro_kind": "load_general_plugins",
            "last_good_phase": "stub_check",
            "first_failing_phase": "install",
            "last_good_check_executed": True,
            "first_failing_check_executed": False,
            "infra_error": False,
            "failure_source": "stub_plugin_check",
        },
        {
            **claimed_regression,
            "mode": "cpu_empty_build",
            "repro_kind": "cpu_empty_build",
            "last_good_phase": "build_import",
            "first_failing_phase": "infra_error",
            "last_good_check_executed": True,
            "first_failing_check_executed": False,
            "infra_error": True,
            "failure_source": "infra_or_unknown",
        },
        # Forged build_install with failure_source="infra_or_unknown" must fail closed!
        {
            **claimed_regression,
            "mode": "cpu_empty_build",
            "repro_kind": "cpu_empty_build",
            "last_good_phase": "build_import",
            "first_failing_phase": "build_install",
            "last_good_check_executed": True,
            "first_failing_check_executed": False,
            "infra_error": False,
            "failure_source": "infra_or_unknown",
        },
        # Legacy JSON missing failure_source must also fail closed!
        {
            **claimed_regression,
            "mode": "cpu_empty_build",
            "repro_kind": "cpu_empty_build",
            "last_good_phase": "build_import",
            "first_failing_phase": "build_install",
            "last_good_check_executed": True,
            "first_failing_check_executed": False,
            "infra_error": False,
        },
        # Legacy JSON missing execution phase / check_executed fields must also fail closed!
        {
            **claimed_regression,
            "mode": "stub_plugin_cpu",
            "repro_kind": "load_general_plugins",
        },
    ]
    for idx, payload in enumerate(forged_payloads):
        parsed = post_merge.parse_non_ppu_repro_evidence(payload)
        assert parsed is None or parsed.verified is False, f"forged case {idx} leaked"
        triage = post_merge.classify_failure(
            post_merge.ProbeOutcome(
                status="fail",
                stage="plugin_registration"
                if payload["mode"] == "stub_plugin_cpu"
                else "wheel_build",
                target_signature="vllm.plugins.load_general_plugins"
                if payload["mode"] == "stub_plugin_cpu"
                else "VLLM_TARGET_DEVICE=empty",
                is_public_plugin_interface=True,
                non_ppu_repro=parsed,
            ),
            last_good_sha=good_sha,
            first_failing_sha=bad_sha,
            require_shas=True,
        )
        assert triage["classification"] == "sail_internal_patch_drift", (
            f"forged case {idx} classified upstream"
        )


def _publish_build_evidence(public_dir, good_sha, bad_sha, sail_sha, evidence):
    return post_merge.publish_sanitized_channels(
        gear="probe",
        status="fail",
        sail_sha=sail_sha,
        upstream_sha=bad_sha,
        verified_pin=good_sha,
        first_failing_sha=bad_sha,
        last_good_sha=good_sha,
        outcome=_build_outcome(evidence),
        public_dir=public_dir,
    )


def _build_error_probe(good_sha, good_vllm_dir, error_file):
    return (
        f'if [ "$CANDIDATE_SHA" = "{good_sha}" ]; then '
        f'PYTHONPATH="{good_vllm_dir}" python3 "$STUB_CHECK_SCRIPT"; '
        f'else cat "{error_file}" >&2; exit 1; fi'
    )


def test_probe_cmd_requires_executed_stub_and_attributed_build_failure(tmp_path):
    good_sha, bad_sha = _sha(940), _sha(941)
    # Counterexample 5: real subprocess `probe_cmd` in stub_plugin_cpu mode that fails
    # before invoking `$STUB_CHECK_SCRIPT` -> mechanical marker proves check did NOT execute!
    ev_probe_no_exec = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=good_sha,
        first_failing_sha=bad_sha,
        stage="plugin_registration",
        target_signature="vllm.plugins.load_general_plugins",
        probe_cmd=(
            f'if [ "$CANDIDATE_SHA" = "{good_sha}" ]; then '
            "python3 -c \"import pathlib, os; pathlib.Path(os.environ['STUB_CHECK_SCRIPT']).exists()\" && exit 0; "
            "else echo 'pip failed before stub' >&2; exit 1; fi"
        ),
    )
    assert ev_probe_no_exec.verified is False
    assert ev_probe_no_exec.last_good_check_executed is False
    assert ev_probe_no_exec.first_failing_check_executed is False

    # Counterexample 6: real subprocess `probe_cmd` in cpu_empty_build mode where
    # last_good executes check_script cleanly, while first_failing fails inside pip/host
    # (rich/live.py thread RuntimeError, zero-line metadata wrapper, or BackendUnavailable)
    # -> producer -> JSON -> gate -> publisher must all fail closed (zero upstream draft)!
    good_vllm_dir = tmp_path / "fake_good_vllm"
    (good_vllm_dir / "vllm").mkdir(parents=True, exist_ok=True)
    (good_vllm_dir / "vllm" / "__init__.py").write_text(
        "__version__ = '0.0.1'\n", encoding="utf-8"
    )
    probe_infra_snippets = [
        (
            "Traceback (most recent call last):\n"
            '  File "/usr/lib/python3.11/site-packages/pip/_vendor/rich/live.py", line 108, in start\n'
            '  File "/usr/lib/python3.11/threading.py", line 975, in start\n'
            "RuntimeError: can't start new thread"
        ),
        (
            "  × Preparing metadata (pyproject.toml) did not run successfully.\n"
            "  │ exit code: 1\n"
            "  ╰─> [0 lines of output]\n"
            "error: metadata-generation-failed"
        ),
        (
            "ERROR: Exception:\n"
            '  File "/opt/py/lib/python3.13/site-packages/pip/_internal/operations/build/metadata.py", line 34\n'
            '  File "/opt/py/lib/python3.13/site-packages/pip/_vendor/pyproject_hooks/_impl.py", line 402\n'
            "pip._vendor.pyproject_hooks._impl.BackendUnavailable: Cannot import 'setuptools.build_meta'"
        ),
        (
            "RuntimeError: runner worker pool exhausted\n"
            "ERROR: Could not build wheels for vllm, which is required to install pyproject.toml-based projects"
        ),
        (
            "Traceback (most recent call last):\n"
            '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 1, in <module>\n'
            "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported\n"
            "Exception: runner worker pool exhausted"
        ),
        (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported"
        ),
    ]
    sail_sha = "c" * 40
    for idx, err_blob in enumerate(probe_infra_snippets):
        err_file = tmp_path / f"probe_err_{idx}.txt"
        err_file.write_text(err_blob + "\n", encoding="utf-8")
        ev_probe_infra = _verify_build_install(
            tmp_path,
            good_sha,
            bad_sha,
            probe_cmd=_build_error_probe(good_sha, good_vllm_dir, err_file),
        )
        assert ev_probe_infra.verified is False, f"probe infra case {idx} verified"
        assert ev_probe_infra.infra_error is True, f"probe infra case {idx} infra"
        assert ev_probe_infra.first_failing_phase == "infra_error"
        assert ev_probe_infra.failure_source == "infra_or_unknown"
        # Round-trip through JSON -> gate -> publisher
        roundtrip = post_merge.parse_non_ppu_repro_evidence(
            ev_probe_infra.to_public_dict()
        )
        assert roundtrip is not None and roundtrip.verified is False
        pub = _publish_build_evidence(
            tmp_path / f"pub_infra_{idx}", good_sha, bad_sha, sail_sha, roundtrip
        )
        assert (
            pub["public_summary"]["triage"]["classification"]
            == "sail_internal_patch_drift"
        )
        assert pub["issue_payload"]["upstream_reproducer_markdown"] == ""

    # Positive PEP 517 and setuptools run_setup controls (real subprocess, serialized evidence, public draft).
    for label, stderr in (
        (
            "pep517",
            "  × Preparing metadata (pyproject.toml) did not run successfully.\n"
            "  │ exit code: 1\n"
            "  ╰─> [8 lines of output]\n"
            "      Traceback (most recent call last):\n"
            '        File "/opt/py/lib/python3.13/site-packages/pip/_vendor/pyproject_hooks/_in_process/_in_process.py", line 389, in <module>\n'
            '        File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 10, in <module>\n'
            "      RuntimeError: VLLM_TARGET_DEVICE=empty unsupported\n"
            "      [end of output]\n"
            "error: metadata-generation-failed\n",
        ),
        (
            "setuptools-runtime",
            "      Traceback (most recent call last):\n"
            '        File "/opt/homebrew/lib/python3.11/site-packages/pip/_vendor/pyproject_hooks/_in_process/_in_process.py", line 389, in <module>\n'
            '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
            "          exec(code, locals())\n"
            '        File "<string>", line 1, in <module>\n'
            "      RuntimeError: VLLM_TARGET_DEVICE=empty unsupported in setup.py\n",
        ),
        (
            "setuptools-missing-file",
            "      Traceback (most recent call last):\n"
            '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
            "          exec(code, locals())\n"
            '        File "<string>", line 1, in <module>\n'
            "      FileNotFoundError: [Errno 2] No such file or directory: 'requirements/common.txt'\n",
        ),
        (
            "setuptools-syntax",
            "      Traceback (most recent call last):\n"
            '        File "/opt/homebrew/lib/python3.11/site-packages/setuptools/build_meta.py", line 317, in run_setup\n'
            "          exec(code, locals())\n"
            '        File "<string>", line 1\n'
            "          def broken(:\n"
            "                     ^\n"
            "      SyntaxError: invalid syntax\n",
        ),
    ):
        err_file = tmp_path / f"{label}.txt"
        err_file.write_text(stderr, encoding="utf-8")
        ev = _verify_build_install(
            tmp_path,
            good_sha,
            bad_sha,
            probe_cmd=_build_error_probe(good_sha, good_vllm_dir, err_file),
        )
        assert ev.verified is True, label
        assert ev.infra_error is False
        assert ev.first_failing_phase == "build_install"
        assert ev.failure_source == "upstream_build_source"
        rt_st = post_merge.parse_non_ppu_repro_evidence(ev.to_public_dict())
        assert rt_st is not None and rt_st.verified is True
        pub = _publish_build_evidence(
            tmp_path / f"pub_{label}", good_sha, bad_sha, sail_sha, rt_st
        )
        assert (
            pub["public_summary"]["triage"]["classification"]
            == "plugin_interface_break"
        )
        assert pub["issue_payload"]["upstream_reproducer_markdown"] != ""


def test_runtime_file_renamed_to_allowlisted_path_still_needs_ppu(tmp_path):
    # --- 1. [P1] Rename from runtime path (`vllm/v1/worker/`) into `examples/` must NOT skip PPU ---
    wf_raw = CANARY_WORKFLOW.read_text(encoding="utf-8")
    assert "diff --no-renames --name-only" in wf_raw

    ren_repo = _init_git_repo(tmp_path / "rename-repo")
    worker_file = ren_repo / "vllm" / "v1" / "worker" / "gpu_probe.py"
    worker_file.parent.mkdir(parents=True, exist_ok=True)
    worker_file.write_text("def run_worker():\n    return 1\n", encoding="utf-8")
    c_base = _commit(ren_repo, "base")

    dst_file = ren_repo / "examples" / "gpu_probe.py"
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    _git(ren_repo, "mv", "vllm/v1/worker/gpu_probe.py", "examples/gpu_probe.py")
    c_moved = _commit(ren_repo, "move worker to examples")

    no_rename_lines = _git(
        ren_repo, "diff", "--no-renames", "--name-only", c_base, c_moved
    ).splitlines()
    assert "vllm/v1/worker/gpu_probe.py" in no_rename_lines
    assert "examples/gpu_probe.py" in no_rename_lines
    assert post_merge.should_skip_ppu_for_paths(no_rename_lines) is False

    # Defense-in-depth: even `--name-status` (`R100\tvllm/v1/worker/...\texamples/...`) requires PPU!
    name_status_lines = _git(
        ren_repo, "diff", "--name-status", c_base, c_moved
    ).splitlines()
    assert post_merge.should_skip_ppu_for_paths(name_status_lines) is False

    dec_moved = post_merge.route_three_gears(
        ls_remote_data={"main_sha": c_moved, "tags": {}},
        verified_pin=c_base,
        release_baseline_tag="v0.33.0",
        requested_gear="probe",
        cursor=None,
        changed_paths_since_ppu=no_rename_lines,
        changed_files_base_sha=c_base,
    )
    assert dec_moved["run_ppu"] is True
    assert dec_moved["ppu_skip_reason"] == "none"

    # CPU-only pass without PPU execution on a renamed runtime file must NOT qualify for daily_pin_bump!
    cur_cpu_only = post_merge.advance_cursor(
        None,
        verified_pin=c_base,
        selected_gear="probe",
        target_sha=c_moved,
        status="deferred",
        cpu_status="pass",
        ppu_status="skipped",
        ppu_skip_reason="deferred_for_sail_pr_ci",
    )
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": c_moved, "tags": {}},
            verified_pin=c_base,
            release_baseline_tag="v0.33.0",
            requested_gear="daily_pin_bump",
            cursor=cur_cpu_only,
        )["target_sha"]
        == ""
    )
    # Normal control: rename strictly between two allowlisted paths still skips PPU.
    assert (
        post_merge.should_skip_ppu_for_paths(["R100\tdocs/old.md\texamples/demo.py"])
        is True
    )

    # --- 2. [P1] Initial wheel-build failure runs source-only control-first triage & bisection ---
    assert "source-build-triage" in wf_raw
    assert "if: needs.build.result == 'success'" in wf_raw

    # 2a. Untriaged/skipped fallback (exact replay from review): must be infra_error, NOT file SAIL issue!
    untriaged_out = post_merge.evaluate_workflow_outcome(
        selected_gear="probe",
        target_sha=c_moved,
        run_cpu=True,
        run_ppu=True,
        ppu_skip_reason="none",
        build_result="failure",
        cpu_result="skipped",
        ppu_smoke_result="skipped",
    )
    untriaged_dir = tmp_path / "pub-untriaged-build"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status=untriaged_out["status"],
            sail_sha=_sha(950),
            upstream_sha=c_moved,
            cpu_status=untriaged_out["cpu_status"],
            ppu_status=untriaged_out["ppu_status"],
            ppu_skip_reason=untriaged_out["ppu_skip_reason"],
            failure_stage=untriaged_out["failure_stage"],
            public_dir=untriaged_dir,
        )
        == 0
    )
    untriaged_sum = _read_json(untriaged_dir / "public-summary.json")
    untriaged_iss = _read_json(untriaged_dir / "issue-payload.json")
    assert untriaged_sum["status"] == "infra_error"
    assert untriaged_sum["triage"]["classification"] == "infra_error"
    assert untriaged_iss["should_file_sail_issue"] is False


def test_wheel_build_failure_runs_control_first_triage(tmp_path):
    # Build a 4-commit upstream repo where commits[2] breaks VLLM_TARGET_DEVICE=empty setup.py
    src_repo = _init_git_repo(tmp_path / "src-bisect-repo")
    (src_repo / "vllm").mkdir()
    (src_repo / "vllm" / "__init__.py").write_text(
        "__version__ = '0.1'\n", encoding="utf-8"
    )
    (src_repo / "setup.py").write_text("# ok\n", encoding="utf-8")
    src_shas: list[str] = []
    for idx in range(5):
        (src_repo / "README.md").write_text(f"step {idx}\n", encoding="utf-8")
        if idx == 3:
            (src_repo / "setup.py").write_text(
                'raise RuntimeError("VLLM_TARGET_DEVICE=empty broken")\n',
                encoding="utf-8",
            )
        src_shas.append(_commit(src_repo, f"c{idx}"))
    pin_file = tmp_path / "verified.commit"
    pin_file.write_text(src_shas[0] + "\n", encoding="utf-8")

    # 2b. Control-first failure -> baseline_control_failed -> infra_error, zero issues!
    ctrl_fail_dir = tmp_path / "sbt-ctrl-fail"
    assert (
        _cli_call(
            "source-build-triage",
            vllm_repo=src_repo,
            sail_root=REPO_ROOT,
            target_sha=src_shas[4],
            last_green_sha=src_shas[0],
            verified_pin_file=pin_file,
            probe_cmd="echo 'Connection reset by peer' >&2; exit 1",
            output_dir=ctrl_fail_dir,
        )
        == 0
    )
    pub_ctrl_fail = tmp_path / "pub-sbt-ctrl-fail"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(951),
            upstream_sha=src_shas[4],
            verified_pin_file=pin_file,
            failure_stage="wheel_build",
            cpu_result_json=ctrl_fail_dir / "cpu-result.json",
            bisect_result_json=ctrl_fail_dir / "bisect-result.json",
            public_dir=pub_ctrl_fail,
        )
        == 0
    )
    cf_sum = _read_json(pub_ctrl_fail / "public-summary.json")
    cf_iss = _read_json(pub_ctrl_fail / "issue-payload.json")
    assert cf_sum["status"] == "infra_error"
    assert cf_sum["triage"]["classification"] == "infra_error"
    assert cf_iss["should_file_sail_issue"] is False

    # 2c. Genuine upstream VLLM_TARGET_DEVICE=empty build break at src_shas[3] -> converges & verifies!
    real_sbt_dir = tmp_path / "sbt-converged"
    assert (
        _cli_call(
            "source-build-triage",
            vllm_repo=src_repo,
            sail_root=REPO_ROOT,
            target_sha=src_shas[4],
            last_green_sha=src_shas[0],
            verified_pin_file=pin_file,
            probe_cmd=_SETUP_PROBE,
            output_dir=real_sbt_dir,
        )
        == 0
    )
    pub_sbt_ok = tmp_path / "pub-sbt-converged"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(952),
            upstream_sha=src_shas[4],
            verified_pin_file=pin_file,
            failure_stage="wheel_build",
            first_failing_author="kevin-luu",
            cpu_result_json=real_sbt_dir / "cpu-result.json",
            bisect_result_json=real_sbt_dir / "bisect-result.json",
            non_ppu_repro_json=real_sbt_dir / "non-ppu-repro.json",
            public_dir=pub_sbt_ok,
        )
        == 0
    )
    ok_sum = _read_json(pub_sbt_ok / "public-summary.json")
    ok_iss = _read_json(pub_sbt_ok / "issue-payload.json")
    assert ok_sum["status"] == "fail"
    assert ok_sum["bisect"]["first_failing_sha"] == src_shas[3]
    assert ok_sum["bisect"]["last_good_sha"] == src_shas[2]
    assert ok_sum["bisect"]["steps"] > 0
    assert ok_sum["triage"]["classification"] == "plugin_interface_break"
    assert ok_sum["triage"]["non_ppu_repro_verified"] is True
    assert ok_iss["should_file_sail_issue"] is False
    assert "(cc @kevin-luu)" in ok_iss["upstream_reproducer_markdown"]


def test_custom_op_probe_and_build_provenance_controls(tmp_path, mock_upstream):
    import traceback

    # --- 3. [P1] CustomOp.register_oot against module-level `op_registry_oot` (no class attr!) ---
    inline_repo, inline_shas = mock_upstream
    custom_op_probe = _WORKTREE_PROLOGUE + (
        f'PYTHONPATH="$STUB_SITE_DIR:$wt" "{sys.executable}" -c '
        "\"from vllm.model_executor.custom_op import CustomOp; assert not hasattr(CustomOp, 'op_registry_oot')\"\n"
        f'PYTHONPATH="$STUB_SITE_DIR:$wt" "{sys.executable}" "$STUB_CHECK_SCRIPT"\n'
    )
    ev_reg_oot = post_merge.verify_non_ppu_reproducer(
        vllm_repo=inline_repo,
        last_good_sha=inline_shas["good"],
        first_failing_sha=inline_shas["register_oot"],
        stage="plugin_registration",
        target_signature="CustomOp.register_oot",
        probe_cmd=custom_op_probe,
    )
    assert ev_reg_oot.verified is True
    assert ev_reg_oot.last_good_exit_code == 0
    assert ev_reg_oot.first_failing_exit_code != 0
    assert ev_reg_oot.failure_source == "stub_plugin_check"

    # --- 4. [P2] Mixed tree-formatted `ExceptionGroup` alongside valid setup.py traceback fails closed ---
    if sys.version_info >= (3, 11):
        try:
            raise ExceptionGroup(  # noqa: F821
                "runner worker pool exhausted", [Exception("runner worker failed")]
            )
        except BaseException as eg:
            eg_text = "".join(traceback.format_exception(eg)).rstrip()
    else:
        eg_text = (
            "  + Exception Group Traceback (most recent call last):\n"
            '  |   File "<stdin>", line 1, in <module>\n'
            "  | ExceptionGroup: runner worker pool exhausted (1 sub-exception)\n"
            "  +-+---------------- 1 ----------------\n"
            "    | Exception: runner worker failed\n"
            "    +------------------------------------"
        )

    mixed_stderr = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm-bbbbbbbbbbbb/setup.py", line 12, in <module>\n'
        '    raise RuntimeError("VLLM_TARGET_DEVICE=empty unsupported")\n'
        "RuntimeError: VLLM_TARGET_DEVICE=empty unsupported\n" + eg_text
    )
    phase_eg, src_eg, infra_eg = post_merge._classify_install_failure(
        1, mixed_stderr, "", mode="cpu_empty_build"
    )
    assert (phase_eg, src_eg, infra_eg) == ("infra_error", "infra_or_unknown", True)

    good_vllm_dir = tmp_path / "good_vllm_eg"
    (good_vllm_dir / "vllm").mkdir(parents=True, exist_ok=True)
    (good_vllm_dir / "vllm" / "__init__.py").write_text(
        "__version__ = '0.1'\n", encoding="utf-8"
    )
    eg_err_file = tmp_path / "mixed_eg.txt"
    eg_err_file.write_text(mixed_stderr + "\n", encoding="utf-8")
    ev_eg = post_merge.verify_non_ppu_reproducer(
        vllm_repo=tmp_path,
        last_good_sha=_sha(960),
        first_failing_sha=_sha(961),
        stage="wheel_build",
        target_signature="VLLM_TARGET_DEVICE=empty",
        probe_cmd=(
            f'if [ "$CANDIDATE_SHA" = "{_sha(960)}" ]; then '
            f'PYTHONPATH="{good_vllm_dir}" "{sys.executable}" "$STUB_CHECK_SCRIPT"; '
            f'else cat "{eg_err_file}" >&2; exit 1; fi'
        ),
    )
    assert ev_eg.verified is False
    assert ev_eg.infra_error is True
    assert ev_eg.failure_source == "infra_or_unknown"


def _write_tier_a_manifest(sail_dir: Path) -> None:
    for rel in (
        "csrc/upstream/torch_bindings.cpp",
        "csrc/upstream/moe/torch_bindings.cpp",
    ):
        p = sail_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("// healthy bindings\n", encoding="utf-8")
    mf = sail_dir / "csrc/upstream/manifest.toml"
    mf.write_text(
        'compiled_tiers = ["a"]\n[[entry]]\ntier = "a"\npath = "csrc/kernel.cu"\nops = []\n',
        encoding="utf-8",
    )


def _init_tier_a_repo(repo_dir):
    _init_git_repo(repo_dir)
    for rel in (
        "csrc/torch_bindings.cpp",
        "csrc/moe/torch_bindings.cpp",
        "csrc/kernel.cu",
    ):
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("// healthy\n", encoding="utf-8")
    (repo_dir / "vllm").mkdir(parents=True, exist_ok=True)
    (repo_dir / "vllm/__init__.py").write_text(
        "__version__ = '1.0'\n", encoding="utf-8"
    )
    return partial(_commit, repo_dir)


@pytest.fixture
def source_triage_tools(tmp_path):
    # Lightweight python wrapper implementing `-m pip install ... --target <site> <src>`
    # without requiring external `setuptools` in bare CI/host Python environments.
    py_shim = tmp_path / "py_pip_shim.py"
    _write_executable(
        py_shim,
        f"#!{sys.executable}\n"
        "import os, shutil, subprocess, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        'if len(argv) >= 3 and argv[0] == "-m" and argv[1] == "pip" and argv[2] == "install":\n'
        '    t_idx = argv.index("--target")\n'
        "    site_dir = Path(argv[t_idx + 1])\n"
        "    src_dir = Path(argv[-1])\n"
        '    setup_py = src_dir / "setup.py"\n'
        "    if setup_py.is_file():\n"
        f'        r = subprocess.run(["{sys.executable}", str(setup_py)], cwd=str(src_dir))\n'
        "        if r.returncode != 0:\n"
        "            raise SystemExit(r.returncode)\n"
        "    site_dir.mkdir(parents=True, exist_ok=True)\n"
        '    dst = site_dir / "vllm"\n'
        "    if dst.exists():\n"
        "        shutil.rmtree(dst)\n"
        '    pkg_src = src_dir / "vllm"\n'
        '    skip_rs = os.environ.get("TEST_OMIT_INSTALLED_VLLM_RS") == "1"\n'
        "    shutil.copytree(\n"
        "        pkg_src,\n"
        "        dst,\n"
        '        ignore=(lambda _d, names: ["vllm-rs"] if skip_rs and "vllm-rs" in names else []),\n'
        "    )\n"
        "    raise SystemExit(0)\n"
        f'os.execv("{sys.executable}", ["{sys.executable}", *argv])\n',
    )

    sail_dir = tmp_path / "sail"
    _write_tier_a_manifest(sail_dir)
    return sail_dir, py_shim


def test_source_build_triage_mandatory_native_build(tmp_path, source_triage_tools):
    sail_dir, py_shim = source_triage_tools
    # --- 1a. [P1 r4677055119] Optional-by-default native/Rust flag (`VLLM_REQUIRE_RUST_FRONTEND=1`) ---
    opt_repo = tmp_path / "opt-repo"
    commit_opt = _init_tier_a_repo(opt_repo)
    (opt_repo / "native.c").write_text("int ok(void) { return 0; }\n", encoding="utf-8")
    (opt_repo / "setup.py").write_text(
        "import os, pathlib, sys\n"
        "req = os.getenv('VLLM_REQUIRE_RUST_FRONTEND', '').strip().lower() in ('1', 'true', 'yes', 'on')\n"
        "src = pathlib.Path('native.c').read_text(encoding='utf-8')\n"
        "if '#error' in src and req:\n"
        "    sys.stderr.write('native.c:1:2: error: native probe compile regression\\n')\n"
        "    raise SystemExit(1)\n",
        encoding="utf-8",
    )
    opt_good = commit_opt("control")
    (opt_repo / "native.c").write_text(
        "#error native probe compile regression\n", encoding="utf-8"
    )
    opt_bad = commit_opt("break mandatory native build")

    opt_out = tmp_path / "opt-out"
    res_opt = post_merge.run_source_only_build_triage(
        vllm_repo=opt_repo,
        sail_root=sail_dir,
        target_sha=opt_bad,
        verified_pin=opt_good,
        last_green_sha=opt_good,
        output_dir=opt_out,
        python_exe=str(py_shim),
    )
    assert res_opt["bisect"]["bisect_status"] == "converged"
    assert res_opt["bisect"]["first_failing_sha"] == opt_bad
    assert res_opt["bisect"]["last_good_sha"] == opt_good
    assert res_opt["non_ppu_repro"]["verified"] is True

    opt_pub = tmp_path / "opt-pub"
    opt_pin = tmp_path / "opt.pin"
    opt_pin.write_text(opt_good + "\n", encoding="utf-8")
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(970),
            upstream_sha=opt_bad,
            verified_pin_file=opt_pin,
            failure_stage="wheel_build",
            cpu_result_json=opt_out / "cpu-result.json",
            bisect_result_json=opt_out / "bisect-result.json",
            non_ppu_repro_json=opt_out / "non-ppu-repro.json",
            public_dir=opt_pub,
        )
        == 0
    )
    opt_sum = _read_json(opt_pub / "public-summary.json")
    opt_iss = _read_json(opt_pub / "issue-payload.json")
    assert opt_sum["triage"]["classification"] == "plugin_interface_break"
    assert opt_iss["should_file_sail_issue"] is False
    assert "VLLM_REQUIRE_RUST_FRONTEND=1" in opt_iss["upstream_reproducer_markdown"]
    assert "tools/build_rust.py --release" in opt_iss["upstream_reproducer_markdown"]


def test_source_build_triage_mandatory_rust_compile_and_missing_binary(
    tmp_path, source_triage_tools
):
    sail_dir, py_shim = source_triage_tools
    # --- 1b & 1c. [P1 r4677055119] `tools/build_rust.py --release` rustc error & missing `vllm-rs` artifact ---
    rust_repo = tmp_path / "rust-repo"
    commit_rust = _init_tier_a_repo(rust_repo)
    (rust_repo / "setup.py").write_text("", encoding="utf-8")
    (rust_repo / "tools").mkdir(parents=True, exist_ok=True)
    (rust_repo / "tools/build_rust.py").write_text(
        "from pathlib import Path\n"
        "def rust_py_extension_module_names():\n"
        "    return ['_rust_tool_parser']\n"
        "if __name__ == '__main__':\n"
        "    vdir = Path(__file__).resolve().parents[1] / 'vllm'\n"
        "    (vdir / 'vllm-rs').write_bytes(b'#!/bin/sh\\necho vllm-rs\\n')\n"
        "    (vdir / '_rust_tool_parser.abi3.so').write_bytes(b'ELF')\n",
        encoding="utf-8",
    )
    rust_good = commit_rust("control with vllm-rs and _rust_tool_parser")

    # 1b: rustc syntax error (without [E0425] code) in `rust/src/cmd/src/main.rs`
    (rust_repo / "tools/build_rust.py").write_text(
        "import sys\n"
        "def rust_py_extension_module_names():\n"
        "    return ['_rust_tool_parser']\n"
        "if __name__ == '__main__':\n"
        "    sys.stderr.write('error: expected `;`, found `}`\\n  --> rust/src/cmd/src/main.rs:19:5\\n')\n"
        "    raise SystemExit(101)\n",
        encoding="utf-8",
    )
    rust_compile_bad = commit_rust("break rust/src/cmd/src/main.rs")
    rc_out = tmp_path / "rust-compile-out"
    res_rc = post_merge.run_source_only_build_triage(
        vllm_repo=rust_repo,
        sail_root=sail_dir,
        target_sha=rust_compile_bad,
        verified_pin=rust_good,
        last_green_sha=rust_good,
        output_dir=rc_out,
        python_exe=str(py_shim),
    )
    assert res_rc["bisect"]["bisect_status"] == "converged"
    assert res_rc["bisect"]["first_failing_sha"] == rust_compile_bad
    assert res_rc["bisect"]["target_signature"] == "rust_frontend_build"
    assert res_rc["non_ppu_repro"]["verified"] is True

    # 1c: `tools/build_rust.py --release` exits 0 without producing `vllm/vllm-rs`
    _git(rust_repo, "checkout", "-q", rust_good)
    (rust_repo / "tools/build_rust.py").write_text(
        "def rust_py_extension_module_names():\n"
        "    return []\n"
        "if __name__ == '__main__':\n"
        "    pass\n",
        encoding="utf-8",
    )
    rust_missing_bin = commit_rust("silently drop vllm-rs artifact")
    rm_out = tmp_path / "rust-missing-out"
    res_rm = post_merge.run_source_only_build_triage(
        vllm_repo=rust_repo,
        sail_root=sail_dir,
        target_sha=rust_missing_bin,
        verified_pin=rust_good,
        last_green_sha=rust_good,
        output_dir=rm_out,
        python_exe=str(py_shim),
    )
    assert res_rm["bisect"]["bisect_status"] == "converged"
    assert res_rm["bisect"]["first_failing_sha"] == rust_missing_bin
    assert res_rm["non_ppu_repro"]["verified"] is True
    assert res_rm["non_ppu_repro"]["first_failing_phase"] == "build_import"
    assert res_rm["non_ppu_repro"]["failure_source"] == "upstream_import_check"

    # 1d: Cargo network / missing toolchain errors classify as `infra_error`, never upstream!
    for infra_err in (
        "error: failed to download from `https://rsproxy.cn/crates.io-index`",
        "error: can't find Rust compiler",
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm/tools/build_rust.py", line 13, in <module>\n'
        "    from setuptools_rust import RustExtension\n"
        "ModuleNotFoundError: No module named 'setuptools_rust'",
    ):
        ph, fsrc, is_inf = post_merge._classify_install_failure(
            1, infra_err, "", mode="cpu_empty_build"
        )
        assert (ph, fsrc, is_inf) == ("infra_error", "infra_or_unknown", True)


def test_source_build_triage_tier_a_drift_and_packaging_break(
    tmp_path, source_triage_tools
):
    sail_dir, py_shim = source_triage_tools
    # --- 2a. [P1 r4677055123] Mixed Tier-A drift (still builds wheel) + later `setup.py` break ---
    mix_repo = tmp_path / "mix-repo"
    commit_mix = _init_tier_a_repo(mix_repo)
    (mix_repo / "setup.py").write_text("", encoding="utf-8")
    mix_good = commit_mix("control")
    (mix_repo / "csrc/kernel.cu").unlink()
    mix_drift = commit_mix("move Tier-A kernel file; Python wheel still builds")
    (mix_repo / "setup.py").write_text(
        'raise RuntimeError("invalid upstream build configuration")\n',
        encoding="utf-8",
    )
    mix_bad = commit_mix("break setup.py packaging")

    mix_out = tmp_path / "mix-out"
    res_mix = post_merge.run_source_only_build_triage(
        vllm_repo=mix_repo,
        sail_root=sail_dir,
        target_sha=mix_bad,
        verified_pin=mix_good,
        last_green_sha=mix_good,
        output_dir=mix_out,
        python_exe=str(py_shim),
    )
    assert res_mix["bisect"]["bisect_status"] == "converged"
    assert res_mix["bisect"]["first_failing_sha"] == mix_bad
    assert res_mix["bisect"]["last_good_sha"] == mix_drift
    assert res_mix["non_ppu_repro"]["verified"] is True

    mix_pub = tmp_path / "mix-pub"
    mix_pin = tmp_path / "mix.pin"
    mix_pin.write_text(mix_good + "\n", encoding="utf-8")
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(971),
            upstream_sha=mix_bad,
            verified_pin_file=mix_pin,
            failure_stage="wheel_build",
            cpu_result_json=mix_out / "cpu-result.json",
            bisect_result_json=mix_out / "bisect-result.json",
            non_ppu_repro_json=mix_out / "non-ppu-repro.json",
            public_dir=mix_pub,
        )
        == 0
    )
    mix_sum = _read_json(mix_pub / "public-summary.json")
    mix_iss = _read_json(mix_pub / "issue-payload.json")
    assert mix_sum["triage"]["classification"] == "plugin_interface_break"
    assert mix_sum["bisect"]["first_failing_sha"] == mix_bad
    assert mix_iss["should_file_sail_issue"] is False
    assert bool(mix_iss["upstream_reproducer_markdown"]) is True

    # --- 2b. [P1 r4677055123] Independent Tier-A `kernel_port_check` triage when wheel builds at target ---
    kern_out = tmp_path / "kern-only-out"
    res_kern = post_merge.run_source_only_build_triage(
        vllm_repo=mix_repo,
        sail_root=sail_dir,
        target_sha=mix_drift,
        verified_pin=mix_good,
        last_green_sha=mix_good,
        output_dir=kern_out,
        python_exe=str(py_shim),
    )
    assert res_kern["bisect"]["bisect_status"] == "converged"
    assert res_kern["bisect"]["stage"] == "kernel_port_check"
    assert res_kern["bisect"]["first_failing_sha"] == mix_drift
    assert not (kern_out / "non-ppu-repro.json").exists()


def test_source_build_triage_import_failure_before_rust_build_failure(
    tmp_path, source_triage_tools
):
    sail_dir, py_shim = source_triage_tools
    # --- 2c. [R1 B1] A(pass) -> B(import fail, wheel builds) -> C(Rust compile fail):
    #         never replace C's target failure with B's earlier import failure! ---
    b1_repo = tmp_path / "b1-repo"
    commit_b1 = _init_tier_a_repo(b1_repo)
    (b1_repo / "setup.py").write_text("", encoding="utf-8")
    (b1_repo / "tools").mkdir(parents=True, exist_ok=True)
    (b1_repo / "tools/build_rust.py").write_text(
        "from pathlib import Path\n"
        "def rust_py_extension_module_names():\n"
        "    return []\n"
        "if __name__ == '__main__':\n"
        "    (Path(__file__).resolve().parents[1] / 'vllm' / 'vllm-rs').write_bytes(b'#!/bin/sh\\n')\n",
        encoding="utf-8",
    )
    sha_a = commit_b1("A: healthy")
    (b1_repo / "vllm/__init__.py").write_text(
        'raise RuntimeError("earlier import regression")\n', encoding="utf-8"
    )
    sha_b = commit_b1("B: wheel builds, import fails")
    (b1_repo / "tools/build_rust.py").write_text(
        "import sys\n"
        "def rust_py_extension_module_names():\n"
        "    return []\n"
        "if __name__ == '__main__':\n"
        "    sys.stderr.write('error: expected `;`\\n  --> rust/src/cmd/src/main.rs:19:5\\n')\n"
        "    raise SystemExit(101)\n",
        encoding="utf-8",
    )
    sha_c = commit_b1("C: Rust compile error on top of B")

    b1_out = tmp_path / "b1-out"
    res_b1 = post_merge.run_source_only_build_triage(
        vllm_repo=b1_repo,
        sail_root=sail_dir,
        target_sha=sha_c,
        verified_pin=sha_a,
        last_green_sha=sha_a,
        output_dir=b1_out,
        python_exe=str(py_shim),
    )
    assert res_b1["bisect"]["bisect_status"] == "unverified_target_boundary"
    assert res_b1["bisect"]["first_failing_sha"] == ""
    assert res_b1["bisect"]["first_failing_sha"] != sha_b
    assert res_b1["bisect"]["stage"] == "wheel_build"
    assert res_b1["bisect"]["target_signature"] == "rust_frontend_build"
    assert res_b1["non_ppu_repro"]["verified"] is False

    b1_pub = tmp_path / "b1-pub"
    b1_pin = tmp_path / "b1.pin"
    b1_pin.write_text(sha_a + "\n", encoding="utf-8")
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(972),
            upstream_sha=sha_c,
            verified_pin_file=b1_pin,
            failure_stage="wheel_build",
            cpu_result_json=b1_out / "cpu-result.json",
            bisect_result_json=b1_out / "bisect-result.json",
            non_ppu_repro_json=b1_out / "non-ppu-repro.json",
            public_dir=b1_pub,
        )
        == 0
    )
    b1_sum = _read_json(b1_pub / "public-summary.json")
    b1_iss = _read_json(b1_pub / "issue-payload.json")
    assert b1_sum["bisect"]["first_failing_sha"] is None
    assert b1_sum["triage"]["target_signature"] == "rust_frontend_build"
    assert b1_sum["triage"]["non_ppu_repro_verified"] is False
    assert b1_iss["should_file_sail_issue"] is False
    assert b1_iss["upstream_reproducer_markdown"] == ""


def test_source_build_triage_reverified_boundary_signature(
    tmp_path, source_triage_tools
):
    sail_dir, py_shim = source_triage_tools
    # --- 2d. [R2 B1-sig] Same phase (`build_install`) with different signature on re-verification
    #         (both primary boundary and `boundary_recheck`, plus `classify_failure` consumer):
    #         must reject as `unverified_target_boundary` (`verified=False`)! ---
    sig_counter = tmp_path / "sig_counter.txt"
    sig_counter.write_text("0\n", encoding="utf-8")
    # 5-commit non-monotonic history: [c1(fail), c2(fail), c3(pass), c4(fail=target)]
    # Binary search on [c1, c2, c3, c4] picks mid=1 (c2 fail) -> mid=0 (c1 fail) -> chosen_bad=c1 != target(c4),
    # exercising BOTH primary verification on (c0, c1) AND `boundary_recheck` on (c3, c4)!
    nm_repo = tmp_path / "nm-sig-repo"
    commit_nm = _init_tier_a_repo(nm_repo)
    (nm_repo / "setup.py").write_text("", encoding="utf-8")
    nm_c0 = commit_nm("c0: control")
    nm_shas = [nm_c0]
    for idx in range(1, 5):
        (nm_repo / "README.md").write_text(f"nm {idx}\n", encoding="utf-8")
        nm_shas.append(commit_nm(f"c{idx}"))

    # During triage probes (`PROBE_RESULT_JSON` without `REPRO_KIND`), c1/c2/c4 fail as `rust_frontend_build`
    # and c0/c3 pass. During `verify_non_ppu_reproducer` (`REPRO_KIND=cpu_empty_build`), c1 and c4 fail in the
    # SAME phase (`build_install`) with `VLLM_TARGET_DEVICE=empty` (setup.py RuntimeError).
    nm_probe_cmd = (
        "set -euo pipefail\n"
        f'if [ "$CANDIDATE_SHA" = "{nm_shas[0]}" ] || [ "$CANDIDATE_SHA" = "{nm_shas[3]}" ]; then\n'
        f'  PYTHONPATH="{nm_repo}" "{sys.executable}" "$STUB_CHECK_SCRIPT"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "${REPRO_KIND:-}" = "cpu_empty_build" ]; then\n'
        "  cat >&2 <<'EOF'\n"
        "Traceback (most recent call last):\n"
        '  File "/tmp/vllm/setup.py", line 4, in <module>\n'
        '    raise RuntimeError("different build_install signature")\n'
        "RuntimeError: different build_install signature\n"
        "EOF\n"
        "  exit 1\n"
        "fi\n"
        "cat >&2 <<'EOF'\n"
        "error[E0425]: cannot find value `x`\n"
        "  --> rust/src/cmd/src/main.rs:9:5\n"
        "EOF\n"
        "exit 101\n"
    )
    nm_out = tmp_path / "nm-sig-out"
    res_nm = post_merge.run_source_only_build_triage(
        vllm_repo=nm_repo,
        sail_root=sail_dir,
        target_sha=nm_shas[4],
        verified_pin=nm_shas[0],
        last_green_sha=nm_shas[0],
        output_dir=nm_out,
        probe_cmd=nm_probe_cmd,
    )
    assert res_nm["bisect"]["bisect_status"] == "unverified_target_boundary"
    assert res_nm["bisect"]["first_failing_sha"] == ""
    assert res_nm["bisect"]["target_signature"] == "rust_frontend_build"
    assert res_nm["non_ppu_repro"]["verified"] is False
    assert res_nm["non_ppu_repro"]["observed_signature"] == "VLLM_TARGET_DEVICE=empty"
    assert any(h["role"] == "boundary_recheck" for h in res_nm["bisect"]["history"])

    # Consumer `classify_failure` also rejects mismatched canonical wheel_build `observed_signature`
    mismatched_ev = post_merge.NonPpuReproEvidence(
        mode="cpu_empty_build",
        repro_kind="cpu_empty_build",
        last_good_sha=nm_shas[3],
        first_failing_sha=nm_shas[4],
        last_good_exit_code=0,
        first_failing_exit_code=1,
        verified=True,
        last_good_phase="build_import",
        first_failing_phase="build_install",
        last_good_check_executed=True,
        first_failing_check_executed=False,
        infra_error=False,
        failure_source="upstream_build_source",
        observed_signature="VLLM_TARGET_DEVICE=empty",
    )
    mismatch_triage = post_merge.classify_failure(
        post_merge.ProbeOutcome(
            status="fail",
            stage="wheel_build",
            target_signature="rust_frontend_build",
            is_public_plugin_interface=True,
            non_ppu_repro=mismatched_ev,
        ),
        last_good_sha=nm_shas[3],
        first_failing_sha=nm_shas[4],
        require_shas=True,
    )
    assert mismatch_triage["classification"] == "sail_internal_patch_drift"
    assert mismatch_triage["non_ppu_repro_verified"] is False

    # Reverse canonical direction (`target=VLLM_TARGET_DEVICE=empty`, `observed=rust_frontend_build`)
    # through JSON serialization, `parse_non_ppu_repro_evidence`, and full `publish` CLI must ALSO reject!
    rev_ev = post_merge.NonPpuReproEvidence(
        mode="cpu_empty_build",
        repro_kind="cpu_empty_build",
        last_good_sha=nm_shas[3],
        first_failing_sha=nm_shas[4],
        last_good_exit_code=0,
        first_failing_exit_code=101,
        verified=True,
        last_good_phase="build_import",
        first_failing_phase="build_install",
        last_good_check_executed=True,
        first_failing_check_executed=False,
        infra_error=False,
        failure_source="upstream_build_source",
        observed_signature="rust_frontend_build",
    )
    rev_json = tmp_path / "rev-repro.json"
    rev_json.write_text(
        json.dumps(rev_ev.to_public_dict(), indent=2) + "\n", encoding="utf-8"
    )
    rev_pub = tmp_path / "rev-pub"
    rev_pin = tmp_path / "rev.pin"
    rev_pin.write_text(nm_shas[0] + "\n", encoding="utf-8")
    assert (
        _cli_call(
            "publish",
            "--public-plugin-break",
            gear="probe",
            status="fail",
            sail_sha=_sha(973),
            upstream_sha=nm_shas[4],
            verified_pin_file=rev_pin,
            first_failing_sha=nm_shas[4],
            last_good_sha=nm_shas[3],
            failure_stage="wheel_build",
            target_signature="VLLM_TARGET_DEVICE=empty",
            non_ppu_repro_json=rev_json,
            public_dir=rev_pub,
        )
        == 0
    )
    rev_sum = _read_json(rev_pub / "public-summary.json")
    rev_iss = _read_json(rev_pub / "issue-payload.json")
    assert rev_sum["triage"]["target_signature"] == "VLLM_TARGET_DEVICE=empty"
    assert rev_sum["triage"]["classification"] == "sail_internal_patch_drift"
    assert rev_sum["triage"]["non_ppu_repro_verified"] is False
    assert rev_iss["upstream_reproducer_markdown"] == ""

    # Malformed/sensitive `observed_signature` must fail closed (`None`), never impersonating `VLLM_TARGET_DEVICE=empty`!
    forged_sig_dict = rev_ev.to_public_dict()
    forged_sig_dict["observed_signature"] = "/Users/leak/secret"
    assert post_merge.parse_non_ppu_repro_evidence(forged_sig_dict) is None


# ---------------------------------------------------------------------------
# Active RC Window `refs/heads/releases/v*` Tracking & Deduplication Suite
# ---------------------------------------------------------------------------


def test_route_cli_rc_baseline_and_file_override(tmp_path, capsys):
    refs = tmp_path / "ls-remote.txt"
    refs.write_text(
        f"{_sha(1)}\trefs/heads/main\n"
        f"{_sha(2)}\trefs/tags/v0.31.0rc1\n"
        f"{_sha(3)}\trefs/heads/releases/v0.32.0\n",
        encoding="utf-8",
    )
    # Tags take priority over branches, but the default excludes the 0.31 line.
    assert _cli_call("route", ls_remote_file=refs) == 0
    assert json.loads(capsys.readouterr().out)["rc_tag"] == "releases/v0.32.0"

    baseline = tmp_path / "baseline"
    baseline.write_text("v0.32.0\n", encoding="utf-8")
    assert _cli_call("route", ls_remote_file=refs, release_tag_file=baseline) == 0
    assert json.loads(capsys.readouterr().out)["selected_gear"] == "probe"


def test_rc_release_branch_ls_remote_filtering_and_real_v034_final_tag_cutoff():
    baseline = "v0.31.0"
    sha_main = _sha(980)
    sha_exp = _sha(981)
    sha_patch_br = _sha(982)
    sha_v034_tag_obj = "0c57b4195da4a6b69a7725908e428053e51e51b8"
    sha_v034_commit = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
    sha_v034_rc3 = "9950ce36a2e1f4307e99bb4972202c1618b4787e"
    sha_v035_br = _sha(985)

    # 1. Strict RELEASE_BRANCH_RE filtering in parse_ls_remote.
    raw_ls = "\n".join(
        [
            f"{sha_main}\trefs/heads/main",
            f"{sha_exp}\trefs/heads/releases/v0.20.1-python-from-source",
            f"{sha_patch_br}\trefs/heads/releases/v0.34.1",
            f"{sha_exp}\trefs/heads/releases/v0.35.0-experimental",
            f"{sha_exp}\trefs/heads/releases/v0.35.0rc0",
            f"{sha_v035_br}\trefs/heads/releases/v0.35.0",
            f"{sha_v034_commit}\trefs/heads/releases/v0.34.0",
            f"{sha_v034_tag_obj}\trefs/tags/v0.34.0",
            f"{sha_v034_commit}\trefs/tags/v0.34.0^{{}}",
            f"{sha_v034_rc3}\trefs/tags/v0.34.0rc3",
            f"{sha_v034_commit}\trefs/tags/v0.34.0rc4",
        ]
    )
    parsed = post_merge.parse_ls_remote(raw_ls)
    assert parsed["main_sha"] == sha_main
    assert parsed["release_branches"] == {
        "releases/v0.34.0": sha_v034_commit,
        "releases/v0.35.0": sha_v035_br,
    }

    # 2. Real upstream v0.34.0 snapshot (final v0.34.0 tag already exists):
    #    neither releases/v0.34.0 nor historical v0.34.0rc* may trigger rc_qualify!
    v034_only = {
        "main_sha": sha_main,
        "tags": parsed["tags"],
        "release_branches": {"releases/v0.34.0": sha_v034_commit},
    }
    d_auto_v034 = post_merge.route_three_gears(
        ls_remote_data=v034_only,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag=baseline,
        requested_gear="auto",
    )
    assert d_auto_v034["selected_gear"] == "probe"
    assert d_auto_v034["target_sha"] == sha_main
    assert d_auto_v034["rc_tag"] == ""

    d_rc_v034 = post_merge.route_three_gears(
        ls_remote_data=v034_only,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag=baseline,
        requested_gear="rc_qualify",
    )
    assert d_rc_v034["selected_gear"] == "rc_qualify"
    assert d_rc_v034["target_sha"] == ""
    assert d_rc_v034["rc_tag"] == ""
    assert d_rc_v034["run_cpu"] is False and d_rc_v034["run_ppu"] is False
    assert (
        post_merge.evaluate_workflow_outcome(
            selected_gear=d_rc_v034["selected_gear"],
            target_sha=d_rc_v034["target_sha"],
            run_cpu=d_rc_v034["run_cpu"],
            run_ppu=d_rc_v034["run_ppu"],
            ppu_skip_reason=d_rc_v034["ppu_skip_reason"],
        )["status"]
        == "noop"
    )

    # Even if post-GA commits land on releases/v0.34.0, presence of v0.34.0 tag keeps RC polling closed.
    v034_post_ga = {
        "main_sha": sha_main,
        "tags": parsed["tags"],
        "release_branches": {"releases/v0.34.0": _sha(986)},
    }
    assert (
        post_merge.select_newest_rc_target(
            v034_post_ga["tags"],
            v034_post_ga["release_branches"],
            release_baseline_tag=baseline,
        )
        is None
    )

    # Meanwhile active-window releases/v0.35.0 (no v0.35.0 final tag yet) IS selected!
    d_active_v035 = post_merge.route_three_gears(
        ls_remote_data=parsed,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag=baseline,
        requested_gear="auto",
    )
    assert d_active_v035["selected_gear"] == "rc_qualify"
    assert d_active_v035["rc_tag"] == "releases/v0.35.0"
    assert d_active_v035["target_sha"] == sha_v035_br

    # Once final tag v0.35.0 is pushed, releases/v0.35.0 window closes immediately.
    closed_v035 = {
        **parsed,
        "tags": {**parsed["tags"], "v0.35.0": _sha(987)},
        "release_branches": {
            **parsed["release_branches"],
            "releases/v0.35.0": _sha(988),
        },
    }
    d_closed_v035 = post_merge.route_three_gears(
        ls_remote_data=closed_v035,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag=baseline,
        requested_gear="auto",
    )
    assert d_closed_v035["selected_gear"] == "probe"
    assert d_closed_v035["target_sha"] == sha_main


def test_rc_release_branch_priority_same_sha_dedup_cherrypick_bisect_and_cursor_isolation(
    tmp_path,
):
    sha_main = _sha(990)
    sha_main_green = _sha(991)
    sha_rc0 = _sha(992)
    sha_cp1 = _sha(993)
    sha_cp2_bad = _sha(994)
    sha_cp3_bad = _sha(995)
    sha_rc1 = _sha(996)
    sha_cp4 = _sha(997)

    # Seed main cursor with healthy probe history and patch fingerprints.
    fp_key = "t_" + "a" * 24
    fp_val = "b" * 64
    base_cursor = _record_probe(
        None, sha_main_green, patch_fingerprints={fp_key: fp_val}
    )

    # 1. Both untested v0.35.0rc0 AND releases/v0.35.0 exist -> named v0.35.0rc0 tag wins priority!
    ls_rc0 = {
        "main_sha": sha_main,
        "tags": {"v0.35.0rc0": sha_rc0},
        "release_branches": {"releases/v0.35.0": sha_rc0},
    }
    d1 = _poll_release(ls_rc0, base_cursor)
    assert d1["selected_gear"] == "rc_qualify"
    assert d1["rc_tag"] == "v0.35.0rc0"
    assert d1["target_sha"] == sha_rc0
    assert d1["last_green_sha"] == sha_main_green

    # If v0.35.0rc0 fails first, non-force poll with releases/v0.35.0 still at sha_rc0 must NOT re-run sha_rc0!
    cur_rc0_fail = _record_rc(base_cursor, sha_rc0, "v0.35.0rc0", status="fail")
    d_after_rc0_fail = _poll_release(ls_rc0, cur_rc0_fail)
    assert d_after_rc0_fail["selected_gear"] == "probe"
    assert d_after_rc0_fail["target_sha"] == sha_main

    # Now v0.35.0rc0 passes: same-SHA releases/v0.35.0 MUST deduplicate (noop on rc_qualify, probe on auto)!
    cur_rc0_pass = _record_rc(base_cursor, sha_rc0, "v0.35.0rc0")
    d_same_sha_auto = _poll_release(ls_rc0, cur_rc0_pass)
    assert d_same_sha_auto["selected_gear"] == "probe"
    assert d_same_sha_auto["target_sha"] == sha_main

    d_same_sha_rc = post_merge.route_three_gears(
        ls_remote_data=ls_rc0,
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.34.0",
        requested_gear="rc_qualify",
        cursor=cur_rc0_pass,
    )
    assert d_same_sha_rc["target_sha"] == ""
    assert d_same_sha_rc["rc_tag"] == ""
    assert d_same_sha_rc["run_cpu"] is False and d_same_sha_rc["run_ppu"] is False

    # 2. Cherry-pick sha_cp1 lands on releases/v0.35.0 -> triggers rc_qualify with last_green_sha == sha_rc0!
    ls_cp1 = {
        "main_sha": sha_main,
        "tags": {"v0.35.0rc0": sha_rc0},
        "release_branches": {"releases/v0.35.0": sha_cp1},
    }
    d_cp1 = _poll_release(ls_cp1, cur_rc0_pass)
    assert d_cp1["selected_gear"] == "rc_qualify"
    assert d_cp1["rc_tag"] == "releases/v0.35.0"
    assert d_cp1["target_sha"] == sha_cp1
    assert d_cp1["last_green_sha"] == sha_rc0
    assert d_cp1["run_cpu"] is True and d_cp1["run_ppu"] is True

    # sha_cp1 passes via full publish CLI -> public-summary.json, Step Summary, and cursor.json record releases/v0.35.0.
    cursor_in = tmp_path / "cursor-in.json"
    cursor_in.write_text(json.dumps(cur_rc0_pass, indent=2) + "\n", encoding="utf-8")
    pub_cp1 = tmp_path / "pub-cp1"
    summary_cp1 = tmp_path / "summary-cp1.md"
    assert (
        _cli_call(
            "publish",
            gear="rc_qualify",
            status="pass",
            sail_sha=_sha(998),
            upstream_sha=sha_cp1,
            rc_tag="releases/v0.35.0",
            cpu_status="pass",
            ppu_status="pass",
            cursor_in=cursor_in,
            public_dir=pub_cp1,
            step_summary=summary_cp1,
        )
        == 0
    )
    pub_sum = _read_json(pub_cp1 / "public-summary.json")
    assert pub_sum["rc_tag"] == "releases/v0.35.0"
    assert "(`releases/v0.35.0`)" in summary_cp1.read_text(encoding="utf-8")
    cur_cp1_pass = _read_json(pub_cp1 / "cursor.json")
    assert cur_cp1_pass["schema"] == 1
    assert cur_cp1_pass["rc_branch_states"]["releases/v0.35.0"] == {
        "sha": sha_cp1,
        "status": "pass",
        "last_green_sha": sha_cp1,
        "green_history": [sha_cp1, sha_rc0],
    }

    # Re-polling sha_cp1 now deduplicates cleanly!
    assert (
        post_merge.route_three_gears(
            ls_remote_data=ls_cp1,
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.34.0",
            requested_gear="rc_qualify",
            cursor=cur_cp1_pass,
        )["target_sha"]
        == ""
    )

    # 3. Two consecutive cherry-pick failures (sha_cp2_bad, sha_cp3_bad) preserve last_green_sha == sha_cp1
    #    and NEVER mutate main-branch cursors, patch_fingerprints, or probe_history!
    ls_cp2 = {**ls_cp1, "release_branches": {"releases/v0.35.0": sha_cp2_bad}}
    d_cp2 = _poll_release(ls_cp2, cur_cp1_pass)
    assert d_cp2["selected_gear"] == "rc_qualify"
    assert d_cp2["last_green_sha"] == sha_cp1

    cur_cp2_fail = _record_rc(
        cur_cp1_pass, sha_cp2_bad, "releases/v0.35.0", status="fail"
    )
    assert cur_cp2_fail["rc_branch_states"]["releases/v0.35.0"] == {
        "sha": sha_cp2_bad,
        "status": "fail",
        "last_green_sha": sha_cp1,
        "green_history": [sha_cp1, sha_rc0],
        "revoked_shas": [sha_cp2_bad],
    }

    ls_cp3 = {**ls_cp1, "release_branches": {"releases/v0.35.0": sha_cp3_bad}}
    d_cp3 = _poll_release(ls_cp3, cur_cp2_fail)
    assert d_cp3["selected_gear"] == "rc_qualify"
    assert d_cp3["last_green_sha"] == sha_cp1

    cur_cp3_fail = post_merge.advance_cursor(
        cur_cp2_fail,
        verified_pin=VERIFIED_PIN,
        selected_gear="rc_qualify",
        target_sha=sha_cp3_bad,
        rc_tag="refs/heads/releases/v0.35.0",
        status="infra_error",
        cpu_status="not_run",
        ppu_status="not_run",
    )
    assert cur_cp3_fail["rc_branch_states"]["releases/v0.35.0"] == {
        "sha": sha_cp3_bad,
        "status": "infra_error",
        "last_green_sha": sha_cp1,
        "green_history": [sha_cp1, sha_rc0],
        "revoked_shas": [sha_cp3_bad, sha_cp2_bad],
    }
    for main_key in (
        "last_cpu_checked_sha",
        "last_cpu_green_sha",
        "last_cpu_status",
        "last_ppu_tested_sha",
        "last_ppu_green_sha",
        "last_ppu_status",
        "patch_fingerprints",
        "probe_history",
        "last_probe_record",
    ):
        assert cur_cp3_fail[main_key] == base_cursor[main_key]

    # 4. Newer v0.35.0rc1 tag passes -> advances branch last_green_sha to sha_rc1;
    #    manual re-run of older v0.35.0rc0 does NOT regress branch last_green_sha!
    cur_rc1_pass = _record_rc(cur_cp3_fail, sha_rc1, "v0.35.0rc1")
    assert (
        cur_rc1_pass["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_rc1
    )
    cur_manual_rc0 = _record_rc(cur_rc1_pass, sha_rc0, "v0.35.0rc0")
    assert (
        cur_manual_rc0["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_rc1
    )
    ls_cp4 = {
        "main_sha": sha_main,
        "tags": {"v0.35.0rc0": sha_rc0, "v0.35.0rc1": sha_rc1},
        "release_branches": {"releases/v0.35.0": sha_cp4},
    }
    d_cp4 = _poll_release(ls_cp4, cur_manual_rc0)
    assert d_cp4["selected_gear"] == "rc_qualify"
    assert d_cp4["rc_tag"] == "releases/v0.35.0"
    assert d_cp4["last_green_sha"] == sha_rc1


def test_rc_legacy_cursor_upgrade_and_manual_override_variants(tmp_path):
    sha_main = _sha(1001)
    sha_rc0 = _sha(1002)
    sha_cp1 = _sha(1003)

    # 1. Legacy schema-1 cursor without `rc_branch_states` (and even without `rc_tag_states` entry) upgrades cleanly.
    legacy_cursor = {
        "schema": 1,
        "last_cpu_checked_sha": VERIFIED_PIN,
        "last_cpu_green_sha": VERIFIED_PIN,
        "last_cpu_status": "pass",
        "last_ppu_tested_sha": VERIFIED_PIN,
        "last_ppu_green_sha": VERIFIED_PIN,
        "last_ppu_status": "pass",
        "tested_rc_tags": ["v0.35.0rc0"],
        "rc_tag_states": {},
        "patch_fingerprints": {},
        "probe_history": [],
    }
    sanitized = post_merge._sanitize_cursor(legacy_cursor, verified_pin=VERIFIED_PIN)
    assert sanitized["schema"] == 1
    assert sanitized["rc_branch_states"] == {}

    # Legacy name-only `tested_rc_tags` without an immutable SHA binding in `rc_tag_states`
    # must re-qualify the RC tag to establish an immutable `(tag -> sha)` receipt, and
    # cannot supply an unverified live tag SHA as `last_green_sha`!
    ls_same = {
        "main_sha": sha_main,
        "tags": {"v0.35.0rc0": sha_rc0},
        "release_branches": {"releases/v0.35.0": sha_rc0},
    }
    d_legacy_dedup = _poll_release(ls_same, legacy_cursor)
    assert d_legacy_dedup["selected_gear"] == "rc_qualify"
    assert d_legacy_dedup["rc_tag"] == "v0.35.0rc0"
    assert d_legacy_dedup["target_sha"] == sha_rc0

    # Once SHA-bound in `rc_tag_states`, deduplication and `last_green_sha` resolution work normally:
    bound_rc0_cursor = _record_rc(legacy_cursor, sha_rc0, "v0.35.0rc0")
    assert _poll_release(ls_same, bound_rc0_cursor)["selected_gear"] == "probe"
    ls_next = {
        "main_sha": sha_main,
        "tags": {"v0.35.0rc0": sha_rc0},
        "release_branches": {"releases/v0.35.0": sha_cp1},
    }
    d_legacy_next = _poll_release(ls_next, bound_rc0_cursor)
    assert d_legacy_next["selected_gear"] == "rc_qualify"
    assert d_legacy_next["rc_tag"] == "releases/v0.35.0"
    assert d_legacy_next["last_green_sha"] == sha_rc0

    # 2. Manual overrides via `route` CLI: `releases/v0.35.0`, `refs/heads/releases/v0.35.0`, `v0.35.0rc0`, 40-char SHA,
    #    plus `--last-green-sha` override.
    ls_file = tmp_path / "ls-remote.txt"
    ls_file.write_text(
        f"{sha_main}\trefs/heads/main\n"
        f"{sha_cp1}\trefs/heads/releases/v0.35.0\n"
        f"{sha_rc0}\trefs/tags/v0.35.0rc0\n",
        encoding="utf-8",
    )
    cur_file = tmp_path / "cursor.json"
    cur_file.write_text(json.dumps(bound_rc0_cursor), encoding="utf-8")
    rel_file = tmp_path / "release-tag.txt"
    rel_file.write_text("v0.34.0\n", encoding="utf-8")

    for ref_arg, override, expected_control in (
        ("releases/v0.35.0", VERIFIED_PIN, VERIFIED_PIN),
        ("refs/heads/releases/v0.35.0", _sha(1004), sha_rc0),
    ):
        gh_out = tmp_path / f"gh-{ref_arg.replace('/', '_')}.env"
        assert (
            _cli_call(
                "route",
                ls_remote_file=ls_file,
                release_tag_file=rel_file,
                gear="auto",
                upstream_ref=ref_arg,
                last_green_sha=override,
                cursor_file=cur_file,
                github_output=gh_out,
            )
            == 0
        )
        kv = dict(
            line.split("=", 1)
            for line in gh_out.read_text(encoding="utf-8").strip().splitlines()
        )
        assert kv["selected_gear"] == "rc_qualify"
        assert kv["rc_tag"] == "releases/v0.35.0"
        assert kv["target_sha"] == sha_cp1
        assert kv["last_green_sha"] == expected_control

    # Non-existent release branch override fails closed.
    with pytest.raises(ValueError, match="RC release branch"):
        post_merge.route_three_gears(
            ls_remote_data=ls_next,
            verified_pin=VERIFIED_PIN,
            release_baseline_tag="v0.34.0",
            requested_gear="rc_qualify",
            upstream_ref_override="releases/v0.99.0",
        )

    # Malformed rc_branch_states keys/statuses fail closed.
    for bad_branch_states in (
        {"releases/v0.20.1-python-from-source": {"sha": sha_cp1, "status": "pass"}},
        {"releases/v0.35.0": {"sha": sha_cp1, "status": "unknown"}},
        {
            "releases/v0.35.0": {
                "sha": sha_cp1,
                "status": "fail",
                "last_green_sha": "bad",
            }
        },
        {
            "releases/v0.35.0": {
                "sha": sha_cp1,
                "status": "pass",
                "green_history": ["not-a-sha"],
            }
        },
    ):
        with pytest.raises(ValueError):
            post_merge._sanitize_cursor(
                {**legacy_cursor, "rc_branch_states": bad_branch_states},
                verified_pin=VERIFIED_PIN,
            )


def test_review_r1_rc_green_baseline_retry_promotion_and_rerun_revocation_bisect():
    sha_main = _sha(1010)
    sha_main_green = _sha(1011)
    sha_a = _sha(1012)
    sha_b = _sha(1013)
    sha_c = _sha(1014)

    base_cur = _record_probe(None, sha_main_green)

    # Trigger A: release branch A pass -> rc1 B fail -> force rc1 B pass -> release branch C
    # Must promote B as last_green_sha once rc1 B passes on retry!
    c_a_pass = _record_rc(base_cur, sha_a, "releases/v0.35.0")
    c_rc1_fail = _record_rc(c_a_pass, sha_b, "v0.35.0rc1", status="fail")
    c_rc1_retry_pass = _record_rc(c_rc1_fail, sha_b, "v0.35.0rc1")
    route_after_retry = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        c_rc1_retry_pass,
    )
    assert route_after_retry["selected_gear"] == "rc_qualify"
    assert route_after_retry["rc_tag"] == "releases/v0.35.0"
    assert route_after_retry["target_sha"] == sha_c
    assert route_after_retry["last_green_sha"] == sha_b

    # Trigger B: release branch A pass -> rc1 B pass -> manual rc1 B fail -> release branch C
    # Must revoke B from branch green baseline and roll back to A so bisection converges to B!
    c_rc1_pass_first = _record_rc(c_a_pass, sha_b, "v0.35.0rc1")
    assert (
        c_rc1_pass_first["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_b
    )
    c_rc1_rerun_fail = _record_rc(c_rc1_pass_first, sha_b, "v0.35.0rc1", status="fail")
    assert (
        c_rc1_rerun_fail["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_a
    )
    route_after_revoke = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        c_rc1_rerun_fail,
    )
    assert route_after_revoke["selected_gear"] == "rc_qualify"
    assert route_after_revoke["last_green_sha"] == sha_a

    # Feed routed `last_green_sha` directly into `bisect_first_failing_sha` consumer (A pass, B/C fail).
    bisect_res = post_merge.bisect_first_failing_sha(
        last_green_sha=route_after_revoke["last_green_sha"],
        red_sha=route_after_revoke["target_sha"],
        commits=[sha_b, sha_c],
        probe_fn=lambda sha: (
            post_merge.ProbeOutcome(status="pass")
            if sha == sha_a
            else post_merge.ProbeOutcome(
                status="fail",
                stage="plugin_registration",
                target_signature="ModelRegistry.register_model",
                is_public_plugin_interface=True,
            )
        ),
        verify_baseline_first=True,
    )
    assert bisect_res["bisect_status"] == "converged"
    assert bisect_res["first_failing_sha"] == sha_b
    assert bisect_res["last_good_sha"] == sha_a

    # Sibling Trigger C (same-SHA branch or cross tag/branch re-run failure also revokes B and preserves main cursor).
    c_branch_b_fail = _record_rc(
        c_rc1_pass_first, sha_b, "releases/v0.35.0", status="fail"
    )
    assert (
        c_branch_b_fail["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_a
    )
    assert c_branch_b_fail["rc_tag_states"]["v0.35.0rc1"]["status"] == "fail"
    assert "v0.35.0rc1" not in c_branch_b_fail["tested_rc_tags"]
    assert c_branch_b_fail["last_ppu_green_sha"] == sha_main_green

    # If the ONLY green SHA on the branch (`sha_a`) is itself revoked on re-run, `last_green_sha` falls back to main's green SHA!
    c_only_a_revoked = _record_rc(c_a_pass, sha_a, "releases/v0.35.0", status="fail")
    assert (
        "last_green_sha" not in c_only_a_revoked["rc_branch_states"]["releases/v0.35.0"]
    )
    route_after_full_revoke = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        c_only_a_revoked,
    )
    assert route_after_full_revoke["last_green_sha"] == sha_main_green


def test_review_r2_sub1_symmetric_same_sha_multi_tag_and_cross_branch_recovery():
    sha_main = _sha(1020)
    sha_main_green = _sha(1021)
    sha_a = _sha(1022)
    sha_b = _sha(1023)
    sha_c = _sha(1024)
    sha_d = _sha(1025)

    base_cur = _record_probe(None, sha_main_green)
    cur_a = _record_rc(base_cur, sha_a, "releases/v0.35.0")

    # 1. R2 Counterexample 1:
    #    branch(A) pass -> rc1(B) pass -> rc2(B) pass -> rc1(B) fail -> rc1(B) retry pass -> route branch(C)
    cur_rc1_p = _record_rc(cur_a, sha_b, "v0.35.0rc1")
    cur_rc2_p = _record_rc(cur_rc1_p, sha_b, "v0.35.0rc2")
    cur_rc1_f = _record_rc(cur_rc2_p, sha_b, "v0.35.0rc1", status="fail")
    assert cur_rc1_f["rc_tag_states"]["v0.35.0rc2"]["status"] == "fail"
    assert cur_rc1_f["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"] == sha_a

    cur_rc1_retry_p = _record_rc(cur_rc1_f, sha_b, "v0.35.0rc1")
    assert cur_rc1_retry_p["rc_tag_states"]["v0.35.0rc1"]["status"] == "pass"
    assert cur_rc1_retry_p["rc_tag_states"]["v0.35.0rc2"]["status"] == "pass"
    assert "v0.35.0rc1" in cur_rc1_retry_p["tested_rc_tags"]
    assert "v0.35.0rc2" in cur_rc1_retry_p["tested_rc_tags"]
    assert (
        cur_rc1_retry_p["rc_branch_states"]["releases/v0.35.0"]["last_green_sha"]
        == sha_b
    )

    route_multi_tag = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b, "v0.35.0rc2": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        cur_rc1_retry_p,
    )
    assert route_multi_tag["selected_gear"] == "rc_qualify"
    assert route_multi_tag["last_green_sha"] == sha_b

    # 2. R2 Counterexample 2:
    #    branch(A) pass -> rc1(B) fail -> branch(B) pass -> branch(D) fail -> route branch(C)
    cur_tag_fail = _record_rc(cur_a, sha_b, "v0.35.0rc1", status="fail")
    cur_br_recover = _record_rc(cur_tag_fail, sha_b, "releases/v0.35.0")
    assert cur_br_recover["rc_tag_states"]["v0.35.0rc1"]["status"] == "pass"
    assert "v0.35.0rc1" in cur_br_recover["tested_rc_tags"]
    cur_br_d_fail = _record_rc(cur_br_recover, sha_d, "releases/v0.35.0", status="fail")
    route_after_cross = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        cur_br_d_fail,
    )
    assert route_after_cross["last_green_sha"] == sha_b
    assert cur_br_d_fail["last_ppu_green_sha"] == sha_main_green

    # 3. Hand-crafted conflicting raw cursor (`rc1(B)=fail` alongside `last_green_sha=B, green_history=[B, A]`):
    #    both `_sanitize_cursor` and `route_three_gears` fail closed consistently to `A`!
    conflicting_raw = {
        **cur_a,
        "rc_tag_states": {"v0.35.0rc1": {"sha": sha_b, "status": "fail"}},
        "rc_branch_states": {
            "releases/v0.35.0": {
                "sha": sha_d,
                "status": "fail",
                "last_green_sha": sha_b,
                "green_history": [sha_b, sha_a],
            }
        },
    }
    clean_conflicting = post_merge._sanitize_cursor(
        conflicting_raw, verified_pin=VERIFIED_PIN
    )
    assert clean_conflicting["rc_branch_states"]["releases/v0.35.0"] == {
        "sha": sha_d,
        "status": "fail",
        "last_green_sha": sha_a,
        "green_history": [sha_a],
        "revoked_shas": [sha_d, sha_b],
    }
    route_conflicting = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        conflicting_raw,
    )
    assert route_conflicting["last_green_sha"] == sha_a

    # 4. SUB1 R1 Trigger 1: conflicting `rc1(B)=pass` + `branch(B)=fail/infra_error`, followed by
    #    `advance_cursor(branch, C, fail)` and then `route(D)`: B must NEVER resurrect without passing retry!
    for bad_st in ("fail", "infra_error"):
        conflict_t1 = {
            **base_cur,
            "tested_rc_tags": ["v0.35.0rc1"],
            "rc_tag_states": {"v0.35.0rc1": {"sha": sha_b, "status": "pass"}},
            "rc_branch_states": {
                "releases/v0.35.0": {
                    "sha": sha_b,
                    "status": bad_st,
                    "last_green_sha": sha_b,
                    "green_history": [sha_b],
                }
            },
        }
        after_c_fail = _record_rc(conflict_t1, sha_c, "releases/v0.35.0", status="fail")
        assert after_c_fail["rc_tag_states"]["v0.35.0rc1"]["status"] == bad_st
        assert "v0.35.0rc1" not in after_c_fail["tested_rc_tags"]
        route_d = _poll_release(
            {
                "main_sha": sha_main,
                "tags": {"v0.35.0rc1": sha_b},
                "release_branches": {"releases/v0.35.0": sha_d},
            },
            after_c_fail,
        )
        assert route_d["last_green_sha"] == sha_main_green
        bisect_t1 = post_merge.bisect_first_failing_sha(
            last_green_sha=route_d["last_green_sha"],
            red_sha=route_d["target_sha"],
            commits=[sha_b, sha_c, sha_d],
            probe_fn=lambda sha: (
                post_merge.ProbeOutcome(status="pass")
                if sha == sha_main_green
                else post_merge.ProbeOutcome(
                    status="fail",
                    stage="plugin_registration",
                    target_signature="ModelRegistry.register_model",
                    is_public_plugin_interface=True,
                )
            ),
            verify_baseline_first=True,
        )
        assert bisect_t1["bisect_status"] == "converged"
        assert bisect_t1["first_failing_sha"] == sha_b

    # Same Trigger 1 with legacy `tested_rc_tags=["v0.35.0rc1"]` and empty `rc_tag_states={}`:
    # `revoked_shas` still prevents B from resurrecting after branch moves to C!
    legacy_conflict_t1 = {
        **base_cur,
        "tested_rc_tags": ["v0.35.0rc1"],
        "rc_tag_states": {},
        "rc_branch_states": {"releases/v0.35.0": {"sha": sha_b, "status": "fail"}},
    }
    legacy_after_c_fail = _record_rc(
        legacy_conflict_t1, sha_c, "releases/v0.35.0", status="fail"
    )
    route_legacy_d = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b},
            "release_branches": {"releases/v0.35.0": sha_d},
        },
        legacy_after_c_fail,
    )
    assert route_legacy_d["last_green_sha"] == sha_main_green

    # 5. SUB1 R1 Trigger 2: conflicting `rc1(B)=pass`, `rc2(B)=fail`, `branch={sha:D, status:fail, green_history:[B,A]}`
    #    followed by genuine passing retry `advance_cursor(rc1, B, pass)` -> MUST promote B ahead of A!
    conflict_t2 = {
        **cur_a,
        "tested_rc_tags": ["v0.35.0rc1"],
        "rc_tag_states": {
            "v0.35.0rc1": {"sha": sha_b, "status": "pass"},
            "v0.35.0rc2": {"sha": sha_b, "status": "fail"},
        },
        "rc_branch_states": {
            "releases/v0.35.0": {
                "sha": sha_d,
                "status": "fail",
                "last_green_sha": sha_b,
                "green_history": [sha_b, sha_a],
            }
        },
    }
    after_rc1_genuine_retry = _record_rc(conflict_t2, sha_b, "v0.35.0rc1")
    assert after_rc1_genuine_retry["rc_branch_states"]["releases/v0.35.0"][
        "green_history"
    ] == [sha_b, sha_a]
    assert (
        after_rc1_genuine_retry["rc_branch_states"]["releases/v0.35.0"][
            "last_green_sha"
        ]
        == sha_b
    )
    route_after_t2 = _poll_release(
        {
            "main_sha": sha_main,
            "tags": {"v0.35.0rc1": sha_b, "v0.35.0rc2": sha_b},
            "release_branches": {"releases/v0.35.0": sha_c},
        },
        after_rc1_genuine_retry,
    )
    assert route_after_t2["last_green_sha"] == sha_b


class _ReleaseCLI:
    """A private upstream checkout plus the files exchanged by route and publish."""

    branch = "releases/v0.35.0"

    def __init__(self, root, template, *, sail_sha):
        source, history = template
        self.repo = shutil.copytree(source, root / "upstream")
        self.root = root
        self.pin_file = root / "pin"
        self.baseline_tag = root / "release"
        self.refs_file = root / "ls-remote.txt"
        self.sail_sha = sail_sha
        self.pin, self.main_green, self.a, self.b, self.c = history
        self.pin_file.write_text(self.pin + "\n")
        self.baseline_tag.write_text("v0.34.0\n")

    def snapshot(self, tip, tags, *, branch=None):
        _git(self.repo, "update-ref", f"refs/heads/{branch or self.branch}", tip)
        for tag, sha in tags.items():
            _git(self.repo, "update-ref", f"refs/tags/{tag}", sha)
        refs = _git(
            self.repo,
            "ls-remote",
            str(self.repo),
            "refs/heads/main",
            "refs/heads/releases/v*",
            "refs/tags/v*",
        )
        self.refs_file.write_text(refs + "\n")

    def route(self, cursor, gear="auto", override="", *, vllm_repo=None, **options):
        output = self.root / "github-output"
        output.unlink(missing_ok=True)
        assert (
            _cli_call(
                "route",
                ls_remote_file=self.refs_file,
                verified_pin_file=self.pin_file,
                release_tag_file=self.baseline_tag,
                gear=gear,
                upstream_ref=override,
                github_output=output,
                cursor_file=cursor,
                vllm_repo=vllm_repo,
                **options,
            )
            == 0
        )
        return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def publish(
        self,
        label,
        cursor,
        gear,
        sha,
        rc_ref="",
        status="pass",
        *,
        cpu_status="pass",
        ppu_status=None,
        failure_stage=None,
        **options,
    ):
        public = self.root / label
        assert (
            _cli_call(
                "publish",
                gear=gear,
                upstream_sha=sha,
                verified_pin_file=self.pin_file,
                sail_sha=self.sail_sha,
                public_dir=public,
                status=status,
                cpu_status=cpu_status,
                ppu_status=status if ppu_status is None else ppu_status,
                rc_tag=rc_ref,
                cursor_in=cursor,
                failure_stage=failure_stage
                or ("rc_model_sanity" if status == "fail" else None),
                **options,
            )
            == 0
        )
        return public / "cursor.json"


def _release_template(repo, *, broken_setup):
    _init_git_repo(repo)
    if broken_setup:
        (repo / "vllm").mkdir()
        (repo / "vllm/__init__.py").write_text("__version__ = '0.35.0'\n")
        (repo / "setup.py").write_text("# ok\n")
    history = []
    for label in ("pin", "main-green", "A", "B", "C"):
        if broken_setup and label == "A":
            (repo / "setup.py").write_text(
                'raise RuntimeError("VLLM_TARGET_DEVICE=empty broken")\n'
            )
        history.append(_commit_repo_file(repo, "version", label + "\n", label))
    _git(repo, "checkout", "-qb", "main-green", history[1])
    _git(repo, "update-ref", "refs/heads/main", history[1])
    return repo, history


@pytest.fixture(scope="module")
def broken_template(tmp_path_factory):
    return _release_template(tmp_path_factory.mktemp("broken"), broken_setup=True)


@pytest.fixture(scope="module")
def release_template(tmp_path_factory):
    return _release_template(tmp_path_factory.mktemp("release"), broken_setup=False)


@pytest.fixture
def broken_release(tmp_path, broken_template):
    return _ReleaseCLI(tmp_path, broken_template, sail_sha=_sha(991))


@pytest.fixture
def release(tmp_path, release_template):
    return _ReleaseCLI(tmp_path, release_template, sail_sha="f" * 40)


def test_exact_sha_rc_retry_and_partial_rerun_cursor(broken_release, canary_jobs):
    cli = broken_release
    # --- 1. [P1 r4694815962] Exact-SHA RC retry updates matching release line & fails closed on ambiguity ---
    main_cursor = cli.publish("main-cursor", None, "probe", cli.main_green)
    a_pass = cli.publish("br-a-pass", main_cursor, "rc_qualify", cli.a, cli.branch)
    b_pass = cli.publish("br-b-pass", a_pass, "rc_qualify", cli.b, cli.branch)
    cli.snapshot(cli.b, {})

    for label, ref in (("exact-sha", cli.b), ("named-branch-control", cli.branch)):
        dec = cli.route(b_pass, "rc_qualify", ref)
        assert dec["target_sha"] == cli.b
        assert dec["rc_tag"] == cli.branch
        cur = cli.publish(
            f"pub-{label}", b_pass, dec["selected_gear"], cli.b, dec["rc_tag"], "fail"
        )
        persisted = _read_json(cur)["rc_branch_states"][cli.branch]
        assert persisted["status"] == "fail"
        cli.snapshot(cli.c, {})
        following = cli.route(cur)
        assert following["last_green_sha"] == cli.a
        cli.snapshot(cli.b, {})

    # Exact-SHA retry after branch tip already moved to C in ls-remote (matched via cursor history):
    cli.snapshot(cli.c, {})
    dec_hist_sha = cli.route(b_pass, "rc_qualify", cli.b)
    assert dec_hist_sha["rc_tag"] == cli.branch
    # Direct publish with empty --rc-tag also resolves unique release line in cursor:
    direct_empty_rc = cli.publish(
        "pub-direct-empty-rc", b_pass, "rc_qualify", cli.b, "", "fail"
    )
    assert (
        _read_json(direct_empty_rc)["rc_branch_states"][cli.branch]["last_green_sha"]
        == cli.a
    )
    # Ambiguous exact SHA across two active release lines fails closed:
    with pytest.raises(ValueError, match="ambiguous"):
        post_merge.route_three_gears(
            ls_remote_data={
                "main_sha": cli.main_green,
                "tags": {},
                "release_branches": {
                    "releases/v0.35.0": cli.b,
                    "releases/v0.36.0": cli.b,
                },
            },
            verified_pin=cli.pin,
            release_baseline_tag="v0.34.0",
            requested_gear="rc_qualify",
            upstream_ref_override=cli.b,
            cursor=_read_json(b_pass),
        )

    # --- 2. [P1 r4694815957] Partial retry (`Re-run failed jobs`) preserves route cursor & upstream artifacts ---
    wf = canary_jobs
    restore_step = next(
        s
        for s in wf["route"]["steps"]
        if s.get("name") == "Restore prior cursor artifact when available"
    )
    assert "continue-on-error" not in restore_step
    assert "has_route_cursor" in wf["route"]["outputs"]
    assert "route_artifact_name" in wf["route"]["outputs"]
    assert "fallback_green_shas" in wf["route"]["outputs"]
    assert "has_cpu_artifact" in wf["cpu-fast-check"]["outputs"]
    assert "cpu_artifact_name" in wf["cpu-fast-check"]["outputs"]
    assert "has_ppu_artifact" in wf["ppu-probe-smoke"]["outputs"]
    assert "ppu_artifact_name" in wf["ppu-probe-smoke"]["outputs"]

    pub_downloads = [
        s
        for s in wf["publish-and-triage"]["steps"]
        if s.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert len(pub_downloads) >= 3
    for dl in pub_downloads:
        assert "continue-on-error" not in dl
        assert "pattern" not in dl["with"]
        assert "github.run_attempt" not in dl["with"].get("name", "")

    route_dl = next(
        dl
        for dl in pub_downloads
        if dl["with"].get("name") == "${{ needs.route.outputs.route_artifact_name }}"
    )
    # Simulate attempt 1 producing `upstream-post-merge-route-42-1` and attempt 2 reusing `needs.route.outputs`:
    available_artifacts = {"upstream-post-merge-route-42-1"}
    route_output_from_attempt_1 = "upstream-post-merge-route-42-1"
    for attempt in (1, 2):
        requested_name = route_dl["with"]["name"].replace(
            "${{ needs.route.outputs.route_artifact_name }}",
            route_output_from_attempt_1,
        )
        assert requested_name in available_artifacts
        cur_attempt = cli.publish(
            f"attempt-{attempt}", b_pass, "rc_qualify", cli.c, cli.branch
        )
        loaded = _read_json(cur_attempt)
        assert loaded["last_ppu_green_sha"] == cli.main_green
        assert loaded["rc_branch_states"][cli.branch]["green_history"] == [
            cli.c,
            cli.b,
            cli.a,
        ]
        assert len(loaded["probe_history"]) == 1


def test_rc_backlog_and_divergent_main_require_verified_ancestor(
    tmp_path, broken_release
):
    cli = broken_release
    rc0, rc1 = "v0.35.0rc0", "v0.35.0rc1"
    main_cursor = cli.publish("main-cursor", None, "probe", cli.main_green)
    a_pass = cli.publish("br-a-pass", main_cursor, "rc_qualify", cli.a, cli.branch)
    # --- 3. [P2 r4694815973] Verified first-parent ancestor selected for RC backlog & post-cut divergent main ---
    cli.snapshot(cli.b, {rc0: cli.a, rc1: cli.b})
    first_poll = cli.route(main_cursor)
    assert first_poll["rc_tag"] == rc1 and first_poll["target_sha"] == cli.b
    cur_after_rc1 = cli.publish(
        "newer-tag-passed", main_cursor, "rc_qualify", cli.b, rc1
    )
    second_poll = cli.route(cur_after_rc1)
    assert second_poll["rc_tag"] == rc0 and second_poll["target_sha"] == cli.a
    # Even without --vllm-repo, rc0 must NOT pick newer sibling/descendant rc1(B) as its control:
    assert second_poll["last_green_sha"] == cli.main_green

    bisect_backlog = tmp_path / "bisect-backlog.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=cli.repo,
            last_green_sha=second_poll["last_green_sha"],
            red_sha=cli.a,
            probe_cmd="true",
            output_json=bisect_backlog,
        )
        == 0
    )
    backlog_res = _read_json(bisect_backlog)
    assert backlog_res["bisect_status"] == "converged"
    assert backlog_res["first_failing_sha"] == cli.a

    # Divergent main after release branch cut: `pin -> main-green -> newer_main` vs `pin -> main-green -> A`
    _git(cli.repo, "update-ref", "-d", f"refs/tags/{rc0}")
    _git(cli.repo, "update-ref", "-d", f"refs/tags/{rc1}")
    newer_main = _commit_repo_file(
        cli.repo, "version", "main after release cut\n", "main after release cut"
    )
    _git(cli.repo, "update-ref", "refs/heads/main", newer_main)
    advanced_main = cli.publish("main-after-cut", main_cursor, "probe", newer_main)
    cli.snapshot(cli.a, {})

    # (a) Repo-aware route (used by upstream-canary.yaml) picks verified ancestor `main_green` directly,
    #     including on an empty shallow clone with `origin` configured (matching `state/vllm-diff`):
    routed_with_repo = cli.route(advanced_main, vllm_repo=cli.repo)
    assert routed_with_repo["target_sha"] == cli.a
    assert routed_with_repo["last_green_sha"] == cli.main_green

    empty_diff_repo = _init_git_repo(tmp_path / "vllm-diff-sim")
    _git(empty_diff_repo, "remote", "add", "origin", cli.repo.as_uri())
    routed_shallow_origin = cli.route(advanced_main, vllm_repo=empty_diff_repo)
    assert routed_shallow_origin["target_sha"] == cli.a
    assert routed_shallow_origin["last_green_sha"] == cli.main_green

    # (b) Offline route without --vllm-repo emits fallback_green_shas, and bisect with --cursor-file /
    #     --fallback-green-shas walks older verified controls to `main_green` and converges to `sha_a`:
    routed_offline = cli.route(advanced_main)
    assert cli.main_green in routed_offline["fallback_green_shas"].split(",")
    bisect_divergent = tmp_path / "bisect-divergent.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=cli.repo,
            last_green_sha=routed_offline["last_green_sha"],
            fallback_green_shas=routed_offline["fallback_green_shas"],
            cursor_file=advanced_main,
            verified_pin_file=cli.pin_file,
            red_sha=cli.a,
            probe_cmd="true",
            output_json=bisect_divergent,
        )
        == 0
    )
    div_res = _read_json(bisect_divergent)
    assert div_res["bisect_status"] == "converged"
    assert div_res["first_failing_sha"] == cli.a
    assert div_res["last_good_sha"] == cli.main_green

    # Also verify source-build-triage resolves verified ancestor `main_green` when given divergent `newer_main`:
    sbt_div_dir = tmp_path / "sbt-divergent"
    sbt_div = post_merge.run_source_only_build_triage(
        vllm_repo=cli.repo,
        sail_root=REPO_ROOT,
        target_sha=cli.a,
        verified_pin=cli.pin,
        last_green_sha=routed_offline["last_green_sha"],
        fallback_green_shas=routed_offline["fallback_green_shas"].split(","),
        cursor=_read_json(advanced_main),
        rc_tag=cli.branch,
        output_dir=sbt_div_dir,
        probe_cmd=_SETUP_PROBE,
    )
    assert sbt_div["bisect"]["bisect_status"] == "converged"
    assert sbt_div["bisect"]["first_failing_sha"] == cli.a
    assert sbt_div["bisect"]["last_good_sha"] == cli.main_green

    # (c) Unverified fork-point control: if release branch forked from an unverified commit `unver_mid`
    #     (`pin -> unver_mid -> newer_main2` and `pin -> unver_mid -> rc_cut`), only verified `pin` is chosen!
    _git(cli.repo, "checkout", "-q", "--detach", cli.pin)
    unver_mid = _commit_repo_file(
        cli.repo, "version", "unverified-mid\n", "unverified-mid"
    )
    newer_main2 = _commit_repo_file(
        cli.repo, "version", "newer-main-2\n", "newer-main-2"
    )
    _git(cli.repo, "checkout", "-q", "--detach", unver_mid)
    rc_from_unver = _commit_repo_file(
        cli.repo, "version", "rc-from-unver\n", "rc-from-unver"
    )
    _git(cli.repo, "update-ref", "refs/heads/main", newer_main2)
    cur_only_pin_and_nm2 = cli.publish("only-nm2", None, "probe", newer_main2)
    cli.snapshot(rc_from_unver, {})
    routed_unver = cli.route(cur_only_pin_and_nm2, vllm_repo=cli.repo)
    assert routed_unver["last_green_sha"] == cli.pin

    # --- 4. [P2 r4694815979] Explicit `infra_error` verdict survives cursor reload & unrelated main probes ---
    cli.snapshot(cli.b, {})
    infra_cursor = cli.publish(
        "infra-rc",
        a_pass,
        "rc_qualify",
        cli.b,
        cli.branch,
        status="fail",
        cpu_status="not_run",
        ppu_status="not_run",
        failure_stage="wheel_build",
    )
    infra_summary = _read_json(tmp_path / "infra-rc" / "public-summary.json")
    assert infra_summary["status"] == "infra_error"
    assert (
        _read_json(infra_cursor)["rc_branch_states"][cli.branch]["status"]
        == "infra_error"
    )
    after_unrelated_main = cli.publish(
        "unrelated-main", infra_cursor, "probe", newer_main
    )
    after_data = _read_json(after_unrelated_main)
    assert after_data["rc_branch_states"][cli.branch]["status"] == "infra_error"
    assert cli.b in after_data["rc_branch_states"][cli.branch]["revoked_shas"]
    assert after_data["rc_branch_states"][cli.branch]["last_green_sha"] == cli.a

    # Same preservation when an RC tag also has `infra_error` while `fail` still wins on true conflict:
    tag_infra_cur = post_merge._sanitize_cursor(
        {
            **after_data,
            "rc_tag_states": {rc1: {"sha": cli.b, "status": "infra_error"}},
        },
        verified_pin=cli.pin,
    )
    assert tag_infra_cur["rc_tag_states"][rc1]["status"] == "infra_error"
    assert tag_infra_cur["rc_branch_states"][cli.branch]["status"] == "infra_error"
    tag_fail_conflict = post_merge._sanitize_cursor(
        {
            **after_data,
            "rc_tag_states": {rc1: {"sha": cli.b, "status": "fail"}},
        },
        verified_pin=cli.pin,
    )
    assert tag_fail_conflict["rc_tag_states"][rc1]["status"] == "fail"
    assert tag_fail_conflict["rc_branch_states"][cli.branch]["status"] == "fail"


def test_ambiguous_sha_publish_fails_closed(tmp_path, broken_release):
    cli = broken_release
    main_cursor = cli.publish("main-cursor", None, "probe", cli.main_green)
    a_pass = cli.publish("br-a-pass", main_cursor, "rc_qualify", cli.a, cli.branch)
    b_pass = cli.publish("br-b-pass", a_pass, "rc_qualify", cli.b, cli.branch)
    # --- 5. [R1 P1-1] Ambiguous empty --rc-tag publish fails closed for pass, fail, and infra_error ---
    ambig_cursor_path = tmp_path / "ambig-cursor.json"
    ambig_cursor_path.write_text(
        json.dumps(
            {
                **_read_json(b_pass),
                "rc_branch_states": {
                    "releases/v0.35.0": {
                        "sha": cli.b,
                        "status": "pass",
                        "last_green_sha": cli.b,
                        "green_history": [cli.b, cli.a],
                    },
                    "releases/v0.36.0": {
                        "sha": cli.b,
                        "status": "pass",
                        "last_green_sha": cli.b,
                        "green_history": [cli.b],
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    for ambig_st, ambig_stage in (
        ("pass", "none"),
        ("fail", "rc_model_sanity"),
        ("fail", "wheel_build"),
    ):
        ambig_pub_dir = tmp_path / f"ambig-pub-{ambig_st}-{ambig_stage}"
        with pytest.raises(ValueError, match="ambiguous"):
            _cli_call(
                "publish",
                gear="rc_qualify",
                upstream_sha=cli.b,
                verified_pin_file=cli.pin_file,
                sail_sha=cli.sail_sha,
                public_dir=ambig_pub_dir,
                status=ambig_st,
                cpu_status="not_run" if ambig_stage == "wheel_build" else "pass",
                ppu_status="not_run" if ambig_stage == "wheel_build" else ambig_st,
                failure_stage=ambig_stage,
                rc_tag="",
                cursor_in=ambig_cursor_path,
            )
        assert not (ambig_pub_dir / "cursor.json").exists()
        assert not (ambig_pub_dir / "public-summary.json").exists()


def test_revoked_rc_sha_excluded_across_release_lines_and_manual_controls(
    tmp_path, broken_release
):
    cli = broken_release
    pin, main_green, sha_a, sha_b, sha_c, repo, branch = (
        cli.pin,
        cli.main_green,
        cli.a,
        cli.b,
        cli.c,
        cli.repo,
        cli.branch,
    )
    # --- 6. [R1 P1-2] Revoked RC SHA that previously passed on main never re-enters control chain ---
    _git(repo, "update-ref", "refs/heads/main", sha_b)
    main_b_pass = cli.publish("p12-main-b-pass", None, "probe", sha_b)
    rc_b_revoked = cli.publish(
        "p12-rc-b-revoked", main_b_pass, "rc_qualify", sha_b, branch, status="fail"
    )
    cli.snapshot(sha_c, {})
    for routed_p12 in (
        cli.route(rc_b_revoked),
        cli.route(rc_b_revoked, vllm_repo=repo),
    ):
        assert routed_p12["target_sha"] == sha_c
        assert routed_p12["last_green_sha"] == pin
        assert sha_b not in routed_p12["fallback_green_shas"].split(",")

    # Downstream bisect & source-build-triage skip revoked `sha_b` even if passed as --last-green-sha:
    p12_bisect_json = tmp_path / "p12-bisect.json"
    p12_probe_cmd = (
        f'test "$CANDIDATE_SHA" = "{pin}" || test "$CANDIDATE_SHA" = "{main_green}"'
    )
    assert (
        _cli_call(
            "bisect",
            vllm_repo=repo,
            last_green_sha=sha_b,
            cursor_file=rc_b_revoked,
            verified_pin_file=cli.pin_file,
            red_sha=sha_c,
            probe_cmd=p12_probe_cmd,
            output_json=p12_bisect_json,
        )
        == 0
    )
    p12_bisect_res = _read_json(p12_bisect_json)
    assert p12_bisect_res["bisect_status"] == "converged"
    assert p12_bisect_res["last_good_sha"] == main_green
    assert p12_bisect_res["first_failing_sha"] == sha_a
    assert all(
        not (step["role"] == "baseline_control" and step["sha"] == sha_b)
        for step in p12_bisect_res["history"]
    )

    p12_sbt_dir = tmp_path / "p12-sbt"
    p12_sbt = post_merge.run_source_only_build_triage(
        vllm_repo=repo,
        sail_root=REPO_ROOT,
        target_sha=sha_c,
        verified_pin=pin,
        last_green_sha=sha_b,
        cursor=_read_json(rc_b_revoked),
        rc_tag=branch,
        output_dir=p12_sbt_dir,
        probe_cmd=_SETUP_PROBE,
    )
    assert p12_sbt["bisect"]["bisect_status"] == "converged"
    assert p12_sbt["bisect"]["last_good_sha"] == main_green
    assert p12_sbt["bisect"]["first_failing_sha"] == sha_a

    # Cross-release-line exclusion: `sha_b` revoked on `releases/v0.35.0` must also be excluded
    # when a newer release line (`releases/v0.36.0`) qualifies `sha_c` via route/bisect/source-build-triage:
    branch_036 = "releases/v0.36.0"
    cli.snapshot(sha_c, {}, branch=branch_036)
    for routed_036 in (
        cli.route(rc_b_revoked),
        cli.route(rc_b_revoked, vllm_repo=repo),
    ):
        assert routed_036["rc_tag"] == branch_036
        assert routed_036["target_sha"] == sha_c
        assert routed_036["last_green_sha"] == pin
        assert sha_b not in routed_036["fallback_green_shas"].split(",")

    p12_cross_bisect = tmp_path / "p12-cross-bisect.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=repo,
            last_green_sha=sha_b,
            rc_tag=branch_036,
            cursor_file=rc_b_revoked,
            verified_pin_file=cli.pin_file,
            red_sha=sha_c,
            probe_cmd=p12_probe_cmd,
            output_json=p12_cross_bisect,
        )
        == 0
    )
    cross_bisect_res = _read_json(p12_cross_bisect)
    assert cross_bisect_res["bisect_status"] == "converged"
    assert cross_bisect_res["last_good_sha"] == main_green
    assert cross_bisect_res["first_failing_sha"] == sha_a

    p12_cross_sbt = post_merge.run_source_only_build_triage(
        vllm_repo=repo,
        sail_root=REPO_ROOT,
        target_sha=sha_c,
        verified_pin=pin,
        last_green_sha=sha_b,
        cursor=_read_json(rc_b_revoked),
        rc_tag=branch_036,
        output_dir=tmp_path / "p12-cross-sbt",
        probe_cmd=_SETUP_PROBE,
    )
    assert p12_cross_sbt["bisect"]["bisect_status"] == "converged"
    assert p12_cross_sbt["bisect"]["last_good_sha"] == main_green
    assert p12_cross_sbt["bisect"]["first_failing_sha"] == sha_a

    # Manual `--last-green-sha` override on `route` (same-line, cross-line, and probe/daily_pin_bump)
    # also filters through `_collect_excluded_control_shas` so revoked `sha_b` never re-enters `route`:
    for gear_arg, ref_arg in (
        ("rc_qualify", branch),
        ("rc_qualify", branch_036),
        ("probe", sha_c),
        ("daily_pin_bump", ""),
    ):
        ovr_kv = cli.route(rc_b_revoked, gear_arg, ref_arg, last_green_sha=sha_b)
        assert ovr_kv["last_green_sha"] != sha_b
        assert sha_b not in ovr_kv["fallback_green_shas"].split(",")


def test_route_failure_cannot_publish_reset_cursor(release, canary_jobs):
    wf = canary_jobs
    assert (
        wf["route"]["outputs"]["prior_cursor_artifact"]
        == "${{ steps.prior.outputs.prior_cursor_artifact }}"
    )
    cursor_upload = next(
        s
        for s in wf["publish-and-triage"]["steps"]
        if s.get("name") == "Upload persistent post-merge cursor artifact"
    )
    assert "needs.route.result == 'success'" in cursor_upload["if"]
    assert "needs.route.outputs.target_sha != ''" in cursor_upload["if"]

    # Failed route (`upstream-sha=""`) must NOT emit a reset cursor.json:
    failed_route_cursor = release.publish(
        "route-failed-pub",
        None,
        "probe",
        "",
        status="infra_error",
        cpu_status="not_run",
        ppu_status="not_run",
        failure_stage="route",
    )
    assert not failed_route_cursor.exists()
    assert (
        _read_json(failed_route_cursor.parent / "public-summary.json")["status"]
        == "infra_error"
    )


@pytest.fixture(scope="module")
def node_bin():
    node = shutil.which("node")
    if not node:
        pytest.skip("executing the canary workflow JavaScript requires node")
    return node


@pytest.fixture(scope="module")
def discovery_scripts(canary_jobs):
    def script(job, step):
        return next(
            s["with"]["script"]
            for s in canary_jobs[job]["steps"]
            if s.get("id") == step
        )

    return script("route", "prior"), script("publish-and-triage", "latest_cursor")


def _cursor_artifact(run_id, attempt, art_id, created_at=None):
    return {
        "id": art_id,
        "name": f"upstream-post-merge-cursor-{run_id}-{attempt}",
        "expired": False,
        "created_at": created_at
        or f"2026-11-{min(art_id, 28):02d}T{art_id % 24:02d}:00:00Z",
    }


_DISCOVERY_DRIVER = """
const { script, runs, error, transient_count, recover, run_id, run_attempt, attempt_jobs } =
  JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const outputs = {}, calls = [];
let transientLeft = transient_count || 0;
function failIf(key, operation) {
  if (key !== error) return;
  if (transientLeft-- > 0) throw new Error(`503 transient while listing ${operation}`);
  if (!recover) throw new Error(`503 while listing ${operation}`);
}
function page(items, key, { page = 1, per_page = 100 }) {
  return { data: { total_count: items.length, [key]: items.slice((page - 1) * per_page, page * per_page) } };
}
const actions = {
  async listWorkflowRuns(input) {
    if (input.workflow_id !== 'upstream-canary.yaml') {
      process.exitCode = 1;
      throw new Error(`Unexpected workflow query: ${input.workflow_id}`);
    }
    calls.push(['listRuns', input.page || 1, input.per_page]);
    failIf('runs', 'workflow runs');
    const rows = runs.filter(r => !r.status || r.status === input.status).map(({ artifacts, ...run }) => run);
    return page(rows, 'workflow_runs', input);
  },
  async listWorkflowRunArtifacts(input) {
    calls.push(['listArtifacts', input.run_id, input.page || 1]);
    failIf(input.run_id, 'run artifacts');
    return page(runs.find(r => r.id === input.run_id).artifacts, 'artifacts', input);
  },
};
if (attempt_jobs !== undefined) actions.listJobsForWorkflowRunAttempt = async () => ({ data: { jobs: attempt_jobs } });
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
new AsyncFunction('github', 'context', 'core', 'require', script)(
  { rest: { actions } }, { repo: { owner: 'fixture', repo: 'fixture' }, runId: run_id, runAttempt: run_attempt },
  { setOutput: (k, v) => { outputs[k] = v; } }, require
).then(() => console.log(JSON.stringify({ ok: true, outputs, calls }))).catch(e => {
  console.error(e.message);
  console.log(JSON.stringify({ ok: false, message: e.message, outputs, calls }));
  process.exitCode = 1;
});
"""


@pytest.fixture
def run_discovery_js(tmp_path, node_bin):
    def run(script, runs, *, run_id=9999, extra_env=None, **scenario):
        return subprocess.run(
            [node_bin, "-e", _DISCOVERY_DRIVER],
            input=json.dumps(dict(script=script, runs=runs, run_id=run_id, **scenario)),
            cwd=tmp_path,
            env={
                **{k: v for k, v in os.environ.items() if k != "GITHUB_RUN_ATTEMPT"},
                "CURSOR_DISCOVERY_RETRY_MS": "2",
                **(extra_env or {}),
            },
            text=True,
            capture_output=True,
        )

    return run


def test_cursor_discovery_pagination_retries_and_late_reruns(
    discovery_scripts, run_discovery_js, release
):
    prior_script, latest_script = discovery_scripts
    main_cursor = release.publish("main-cursor", None, "probe", release.main_green)
    a_pass = release.publish(
        "br-a-pass", main_cursor, "rc_qualify", release.a, release.branch
    )
    b_pass = release.publish(
        "br-b-pass", a_pass, "rc_qualify", release.b, release.branch
    )
    b_fail = release.publish(
        "br-b-rejected", b_pass, "rc_qualify", release.b, release.branch, "fail"
    )
    release.snapshot(release.c, {})
    base_runs = [
        {"id": 12, "artifacts": [_cursor_artifact(12, 1, 12)]},
        {"id": 11, "artifacts": [_cursor_artifact(11, 1, 11)]},
    ]

    # [P1 r4702066251] Persistent 503 on artifact listing or run listing MUST fail closed:
    p_art_503 = run_discovery_js(prior_script, base_runs, error=12)
    assert p_art_503.returncode != 0
    assert "503 while listing run artifacts" in p_art_503.stderr

    p_runs_503 = run_discovery_js(prior_script, base_runs, error="runs")
    assert p_runs_503.returncode != 0
    assert "503 while listing workflow runs" in p_runs_503.stderr

    # Transient single/double 503 recovers cleanly via retry:
    p_rec_art = run_discovery_js(
        prior_script, base_runs, error=12, transient_count=2, recover=True
    )
    assert p_rec_art.returncode == 0, p_rec_art.stderr
    assert (
        json.loads(p_rec_art.stdout)["outputs"]["prior_cursor_artifact"]
        == "upstream-post-merge-cursor-12-1"
    )

    # 20 and 125 cursorless runs (spanning 2 pages of per_page=100) still recover run 12:
    for cursorless_n in (20, 125):
        padded = [
            {"id": 2000 - idx, "artifacts": []} for idx in range(cursorless_n)
        ] + base_runs
        p_pad = run_discovery_js(prior_script, padded)
        assert p_pad.returncode == 0, p_pad.stderr
        out_pad = json.loads(p_pad.stdout)["outputs"]
        assert out_pad["prior_canary_run_id"] == "12"
        assert out_pad["prior_cursor_artifact"] == "upstream-post-merge-cursor-12-1"
        dec_pad = release.route(
            b_fail, "rc_qualify", release.branch, vllm_repo=release.repo
        )
        assert dec_pad["last_green_sha"] == release.a

    # >100 non-cursor artifacts in a single run paginate to page 2:
    noise_arts = [
        {
            "id": 500 + idx,
            "name": f"other-artifact-{idx}",
            "expired": False,
            "created_at": "2026-11-12T00:00:00Z",
        }
        for idx in range(110)
    ] + [_cursor_artifact(12, 1, 12)]
    p_art_pages = run_discovery_js(prior_script, [{"id": 12, "artifacts": noise_arts}])
    assert p_art_pages.returncode == 0, p_art_pages.stderr
    assert (
        json.loads(p_art_pages.stdout)["outputs"]["prior_cursor_artifact"]
        == "upstream-post-merge-cursor-12-1"
    )

    # Genuine first run (0 cursors across successful listings) outputs empty strings:
    p_empty = run_discovery_js(prior_script, [{"id": 50, "artifacts": []}])
    assert p_empty.returncode == 0
    assert json.loads(p_empty.stdout)["outputs"] == {
        "prior_canary_run_id": "",
        "prior_cursor_artifact": "",
    }

    # [P1 r4702066258] Late rerun of older workflow run (run 12 attempt 2 after run 13 attempt 1):
    newer_probe = release.publish("intervening-probe", b_pass, "probe", release.a)
    rerun_fail = release.publish(
        "older-run-attempt-2",
        newer_probe,
        "rc_qualify",
        release.b,
        release.branch,
        "fail",
    )
    runs_late = [
        {"id": 13, "artifacts": [_cursor_artifact(13, 1, 13)]},
        {
            "id": 12,
            "artifacts": [_cursor_artifact(12, 2, 14), _cursor_artifact(12, 1, 12)],
        },
    ]
    p_late = run_discovery_js(prior_script, runs_late)
    assert p_late.returncode == 0, p_late.stderr
    assert json.loads(p_late.stdout)["outputs"] == {
        "prior_canary_run_id": "12",
        "prior_cursor_artifact": "upstream-post-merge-cursor-12-2",
    }
    dec_after_late = release.route(
        rerun_fail, "rc_qualify", release.branch, vllm_repo=release.repo
    )
    assert dec_after_late["last_green_sha"] == release.a
    after_c = _read_json(
        release.publish(
            "after-late-c", rerun_fail, "rc_qualify", release.c, release.branch
        )
    )
    assert release.b in after_c["rc_branch_states"][release.branch]["revoked_shas"]
    assert after_c["last_ppu_green_sha"] == release.a

    # Partial failed-job rerun on run 12 (`route` did not re-run; saw `11-1` while run 13 published `13-1`):
    p_superseded = run_discovery_js(
        latest_script,
        [
            {"id": 13, "artifacts": [_cursor_artifact(13, 1, 13)]},
            {"id": 12, "artifacts": [_cursor_artifact(12, 1, 12)]},
            {"id": 11, "artifacts": [_cursor_artifact(11, 1, 11)]},
        ],
        run_id=12,
        extra_env={"ROUTE_PRIOR_CURSOR_ARTIFACT": "upstream-post-merge-cursor-11-1"},
    )
    assert p_superseded.returncode == 0, p_superseded.stderr
    assert json.loads(p_superseded.stdout)["outputs"] == {
        "has_newer_external_cursor": "true",
        "latest_canary_run_id": "13",
        "latest_cursor_artifact": "upstream-post-merge-cursor-13-1",
    }
    # A rerun whose route already loaded the latest cursor needs no replacement.
    p_same_ext = run_discovery_js(
        latest_script,
        [
            {"id": 12, "artifacts": [_cursor_artifact(12, 1, 12)]},
            {"id": 11, "artifacts": [_cursor_artifact(11, 1, 11)]},
        ],
        run_id=12,
        extra_env={"ROUTE_PRIOR_CURSOR_ARTIFACT": "upstream-post-merge-cursor-12-1"},
    )
    assert p_same_ext.returncode == 0
    assert (
        json.loads(p_same_ext.stdout)["outputs"]["has_newer_external_cursor"] == "false"
    )


def test_untagged_branch_revocation_survives_history_limit(tmp_path, release):
    main_cursor = release.publish("main-cursor", None, "probe", release.main_green)
    # [P2 r4702066263] Untagged release branch retains live control revocations across >20 and >256 failures:
    _git(release.repo, "checkout", "-q", "--detach", release.main_green)
    cur_branch = main_cursor
    for idx in range(25):
        if idx == 0:
            tip_sha = release.main_green
        else:
            tip_sha = _commit(release.repo, f"release-tip-{idx}", allow_empty=True)
        release.snapshot(tip_sha, {})
        dec_tip = release.route(cur_branch, "auto", vllm_repo=release.repo)
        assert (
            dec_tip["selected_gear"] == "rc_qualify"
            and dec_tip["target_sha"] == tip_sha
        )
        assert dec_tip["last_green_sha"] == release.pin
        cur_branch = release.publish(
            f"untagged-fail-{idx}",
            cur_branch,
            "rc_qualify",
            tip_sha,
            dec_tip["rc_tag"],
            "fail",
        )
        cur_model = _read_json(cur_branch)
        assert cur_model["rc_tag_states"] == {} and cur_model["tested_rc_tags"] == []
        assert (
            release.main_green
            in cur_model["rc_branch_states"][release.branch]["revoked_shas"]
        )

    tip_26 = _commit(release.repo, "release-tip-after-25", allow_empty=True)
    release.snapshot(tip_26, {})
    dec_26 = release.route(cur_branch, "auto", vllm_repo=release.repo)
    assert dec_26["selected_gear"] == "rc_qualify"
    assert dec_26["last_green_sha"] == release.pin

    # Even after >MAX_EPHEMERAL_REVOKED_SHAS additional ephemeral failures, `main_green` stays revoked:
    cur_obj = _read_json(cur_branch)
    seed_n = post_merge.MAX_EPHEMERAL_REVOKED_SHAS - 5
    cur_obj["rc_branch_states"][release.branch]["revoked_shas"] = [
        *(f"{k + 1:040x}" for k in range(seed_n - 1, -1, -1)),
        *cur_obj["rc_branch_states"][release.branch]["revoked_shas"],
    ]
    for k in range(seed_n, post_merge.MAX_EPHEMERAL_REVOKED_SHAS + 20):
        cur_obj = _record_rc(
            cur_obj, f"{k + 1:040x}", release.branch, pin=release.pin, status="fail"
        )
    assert (
        release.main_green
        in cur_obj["rc_branch_states"][release.branch]["revoked_shas"]
    )
    assert (
        len(cur_obj["rc_branch_states"][release.branch]["revoked_shas"])
        == post_merge.MAX_EPHEMERAL_REVOKED_SHAS + 1
    )
    cur_300 = tmp_path / "cur-after-300.json"
    cur_300.write_text(json.dumps(cur_obj), encoding="utf-8")
    assert (
        release.route(cur_300, "auto", vllm_repo=release.repo)["last_green_sha"]
        == release.pin
    )

    # Passing requalification of `main_green` clears its revocation cleanly:
    cur_requal = release.publish(
        "requalify-main-green",
        cur_300,
        "rc_qualify",
        release.main_green,
        release.branch,
        "pass",
    )
    req_model = _read_json(cur_requal)
    assert release.main_green not in req_model["rc_branch_states"][release.branch].get(
        "revoked_shas", ()
    )
    assert (
        release.route(cur_requal, "auto", vllm_repo=release.repo)["last_green_sha"]
        == release.main_green
    )


def test_late_probe_rerun_cannot_regress_green_frontier(tmp_path, release):
    # [R1 P1-1] Late / out-of-order `probe` rerun on older SHA `B` after newer `C` already passed
    # must NOT regress `last_ppu_green_sha`, `probe_history` ordering, or `daily_pin_bump` candidate:
    probe_b_fail_dir = tmp_path / "probe-b-fail"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            upstream_sha=release.b,
            verified_pin_file=release.pin_file,
            sail_sha=release.sail_sha,
            public_dir=probe_b_fail_dir,
            status="fail",
            cpu_status="pass",
            ppu_status="fail",
            failure_stage="ppu_probe_smoke",
        )
        == 0
    )
    probe_c_pass = release.publish(
        "probe-c-pass",
        probe_b_fail_dir / "cursor.json",
        "probe",
        release.c,
        status="pass",
    )
    probe_b_late_pass = release.publish(
        "probe-b-late-pass", probe_c_pass, "probe", release.b, status="pass"
    )
    late_probe_model = _read_json(probe_b_late_pass)
    assert late_probe_model["last_ppu_green_sha"] == release.c
    assert late_probe_model["last_ppu_tested_sha"] == release.c
    assert late_probe_model["last_cpu_green_sha"] == release.c
    assert late_probe_model["last_probe_record"]["upstream_sha"] == release.c
    assert [r["upstream_sha"] for r in late_probe_model["probe_history"]] == [
        release.c,
        release.b,
    ]
    assert late_probe_model["probe_history"][1]["ppu_status"] == "pass"
    assert (
        post_merge.select_pin_bump_candidate(
            late_probe_model["probe_history"], verified_pin=release.pin
        )
        == release.c
    )

    # Same protection when `12/1` never uploaded a cursor (`B` absent from `probe_history = [C]`)
    # and `publish-and-triage` passes `--superseded-probe-frontier`:
    c_only_cursor = release.publish(
        "probe-c-only", None, "probe", release.c, status="pass"
    )
    sup_b_dir = tmp_path / "probe-b-superseded"
    assert (
        _cli_call(
            "publish",
            "--superseded-probe-frontier",
            gear="probe",
            upstream_sha=release.b,
            verified_pin_file=release.pin_file,
            sail_sha=release.sail_sha,
            public_dir=sup_b_dir,
            status="pass",
            cpu_status="pass",
            ppu_status="pass",
            cursor_in=c_only_cursor,
        )
        == 0
    )
    sup_b_model = _read_json(sup_b_dir / "cursor.json")
    assert sup_b_model["last_ppu_green_sha"] == release.c
    assert [r["upstream_sha"] for r in sup_b_model["probe_history"]] == [
        release.c,
        release.b,
    ]
    assert (
        post_merge.select_pin_bump_candidate(
            sup_b_model["probe_history"], verified_pin=release.pin
        )
        == release.c
    )

    # Docs-only `C` (`ppu_status="skipped"`) inheriting from `B` rolls back cleanly if late `B` fails:
    b_init_pass = release.publish(
        "probe-b-init-pass", None, "probe", release.b, status="pass"
    )
    c_docs_dir = tmp_path / "probe-c-docs"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            upstream_sha=release.c,
            verified_pin_file=release.pin_file,
            sail_sha=release.sail_sha,
            public_dir=c_docs_dir,
            status="pass",
            cpu_status="pass",
            ppu_status="skipped",
            ppu_skip_reason="docs_or_tests_only",
            cursor_in=b_init_pass,
        )
        == 0
    )
    b_late_fail = release.publish(
        "probe-b-late-fail",
        c_docs_dir / "cursor.json",
        "probe",
        release.b,
        status="fail",
    )
    docs_demoted = _read_json(b_late_fail)
    assert docs_demoted["last_ppu_green_sha"] == release.pin
    assert docs_demoted["last_ppu_status"] == "fail"
    assert docs_demoted["probe_history"][0]["upstream_sha"] == release.c
    assert docs_demoted["probe_history"][0]["last_ppu_result_status"] == "fail"
    assert (
        post_merge.select_pin_bump_candidate(
            docs_demoted["probe_history"], verified_pin=release.pin
        )
        is None
    )


def test_legacy_tag_cursor_requalifies_and_retains_revocations(tmp_path, release):
    # Legacy cursor with `tested_rc_tags=["v0.35.0rc1"]` and `rc_tag_states={}`
    # re-qualifies unmapped `v0.35.0rc1` and retains `sha_b` revocation across >256 (`300`) failures:
    legacy_seed = tmp_path / "legacy-rc-seed.json"
    legacy_seed.write_text(
        json.dumps(
            {
                "schema": 1,
                "last_cpu_checked_sha": release.pin,
                "last_cpu_green_sha": release.pin,
                "last_cpu_status": "pass",
                "last_ppu_tested_sha": release.pin,
                "last_ppu_green_sha": release.pin,
                "last_ppu_status": "pass",
                "tested_rc_tags": ["v0.35.0rc1"],
                "rc_tag_states": {},
                "rc_branch_states": {},
                "patch_fingerprints": {},
                "probe_history": [],
            }
        ),
        encoding="utf-8",
    )
    release.snapshot(release.b, {"v0.35.0rc1": release.b})
    assert (
        release.route(legacy_seed, "auto", vllm_repo=release.repo)["target_sha"]
        == release.b
    )
    leg_cur = release.publish(
        "legacy-b-fail", legacy_seed, "rc_qualify", release.b, release.branch, "fail"
    )
    leg_obj = _read_json(leg_cur)
    leg_br = leg_obj["rc_branch_states"][release.branch]
    leg_br["revoked_shas"] = [
        *(f"{k + 1000:040x}" for k in range(274, -1, -1)),
        *leg_br.get("revoked_shas", ()),
    ]
    for k in range(275, 300):
        leg_obj = _record_rc(
            leg_obj, f"{k + 1000:040x}", release.branch, pin=release.pin, status="fail"
        )
    leg_300_path = tmp_path / "legacy-after-300.json"
    leg_300_path.write_text(json.dumps(leg_obj), encoding="utf-8")
    release.snapshot(release.c, {})
    leg_dec = release.route(leg_300_path, "auto", vllm_repo=release.repo)
    assert leg_dec["selected_gear"] == "rc_qualify"
    assert leg_dec["target_sha"] == release.c
    assert leg_dec["last_green_sha"] == release.pin
    assert (
        release.b
        in _read_json(leg_300_path)["rc_branch_states"][release.branch]["revoked_shas"]
    )


def test_daily_pin_does_not_target_stale_route_or_context(canary_jobs):
    daily_steps = canary_jobs["daily-pin-bump"]["steps"]
    assert not any(
        "needs.route.outputs.target_sha" in str(s.get("env", {})) for s in daily_steps
    )
    assert not any(
        "parents: [context.sha]" in str(s.get("with", {})) for s in daily_steps
    )


def test_cursor_discovery_run_attempt_isolation(
    tmp_path, canary_jobs, discovery_scripts, run_discovery_js
):
    discover_js, latest_js = discovery_scripts
    (tmp_path / "state").mkdir()

    def run_attempt(
        script, records, *, current, run_attempt, prior="", attempt_jobs=None
    ):
        scenario = {} if attempt_jobs is None else {"attempt_jobs": attempt_jobs}
        proc = run_discovery_js(
            script,
            records,
            run_id=current,
            run_attempt=run_attempt,
            **scenario,
            extra_env={
                "GITHUB_RUN_ATTEMPT": str(run_attempt),
                "CURSOR_DISCOVERY_RETRY_MS": "0",
                "ROUTE_PRIOR_CURSOR_ARTIFACT": prior,
                "SELECTED_GEAR": "rc_qualify",
                "RUN_CPU": "true",
                "RUN_PPU": "true",
            },
        )
        return json.loads(proc.stdout)

    # 1. Full rerun of active run 12 (`status="in_progress"`, `attempt=2`) restores `12-1`:
    in_prog_records = [
        {
            "id": 12,
            "created_at": "2026-11-26T00:12:00Z",
            "updated_at": "2026-11-26T00:12:00Z",
            "run_attempt": 2,
            "status": "in_progress",
            "artifacts": [_cursor_artifact(12, 1, 12, "2026-11-26T00:12:00Z")],
        },
        {
            "id": 11,
            "created_at": "2026-11-26T00:11:00Z",
            "updated_at": "2026-11-26T00:11:00Z",
            "run_attempt": 1,
            "status": "completed",
            "artifacts": [_cursor_artifact(11, 1, 11, "2026-11-26T00:11:00Z")],
        },
    ]
    own_res = run_attempt(discover_js, in_prog_records, current=12, run_attempt=2)
    assert own_res["ok"] is True
    assert (
        own_res["outputs"]["prior_cursor_artifact"] == "upstream-post-merge-cursor-12-1"
    )

    # 2. Publisher-only partial retry (`retested_lanes == 0`) after external `13-1` fails closed:
    partial_records = [
        {
            "id": 13,
            "created_at": "2026-11-26T00:13:00Z",
            "updated_at": "2026-11-26T00:13:00Z",
            "run_attempt": 1,
            "status": "completed",
            "artifacts": [_cursor_artifact(13, 1, 13, "2026-11-26T00:13:00Z")],
        },
        *in_prog_records,
    ]
    pub_only_res = run_attempt(
        latest_js,
        partial_records,
        current=12,
        prior="upstream-post-merge-cursor-11-1",
        run_attempt=2,
        attempt_jobs=[
            {
                "name": "Publish allowlisted summary & dual-track triage",
                "status": "in_progress",
                "conclusion": None,
            }
        ],
    )
    assert pub_only_res["ok"] is False
    assert "retested_lanes=0" in pub_only_res["message"]

    def completed_job(job_key: str, leaf: str = "") -> dict[str, str]:
        return {
            "name": canary_jobs[job_key]["name"] + leaf,
            "status": "completed",
            "conclusion": "success",
        }

    rc_gates = [
        completed_job("build", " / PPU wheel build"),
        completed_job("cpu-fast-check"),
        completed_job("rc-pin-ut", " / main-verified"),
        completed_job("rc-fast-sanity", " / Fast sanity glm-5.3"),
        completed_job("rc-model-sanity", " / Model sanity & micro-E2E glm-5.3"),
    ]
    for attempt_jobs in (rc_gates[-1:], rc_gates[:2], rc_gates[:2] + rc_gates[3:]):
        partial_res = run_attempt(
            latest_js,
            partial_records,
            current=12,
            prior="upstream-post-merge-cursor-11-1",
            run_attempt=2,
            attempt_jobs=attempt_jobs,
        )
        assert partial_res["ok"] is False

    # In the same run and attempt all required gates allow adopting the external parent.
    retested_res = run_attempt(
        latest_js,
        partial_records,
        current=12,
        prior="upstream-post-merge-cursor-11-1",
        run_attempt=2,
        attempt_jobs=rc_gates,
    )
    assert retested_res["ok"] is True
    assert retested_res["outputs"]["has_newer_external_cursor"] == "true"
    assert (
        retested_res["outputs"]["latest_cursor_artifact"]
        == "upstream-post-merge-cursor-13-1"
    )

    # Attempt 2 already adopted run 13. Retrying just the publisher must
    # retain that parent even if route's old output still points at run 11.
    self_at_three = {
        **in_prog_records[0],
        "run_attempt": 3,
        "artifacts": [
            *in_prog_records[0]["artifacts"],
            _cursor_artifact(12, 2, 14, "2026-11-26T00:14:00Z"),
        ],
    }
    same_run_retry = run_attempt(
        latest_js,
        [partial_records[0], self_at_three, in_prog_records[1]],
        current=12,
        prior="upstream-post-merge-cursor-11-1",
        run_attempt=3,
        attempt_jobs=[],
    )
    assert same_run_retry["ok"] is True
    assert same_run_retry["outputs"]["latest_cursor_artifact"] == (
        "upstream-post-merge-cursor-12-2"
    )
    assert same_run_retry["outputs"]["has_newer_external_cursor"] == "true"


@pytest.fixture(scope="module")
def cursor_dag(tmp_path_factory):
    repo = _init_git_repo(tmp_path_factory.mktemp("cursor-dag"))

    def _mk(label: str) -> str:
        (repo / "src").mkdir(exist_ok=True)
        (repo / "docs").mkdir(exist_ok=True)
        if label != "C":  # C changes only docs.
            (repo / "src" / "code.py").write_text(f"v = {label!r}\n", encoding="utf-8")
        (repo / "docs" / "note.md").write_text(f"{label}\n", encoding="utf-8")
        return _commit(repo, label)

    pin = _mk("pin")
    sha_a = _mk("A")
    sha_b = _mk("B")
    _mk("X1")
    sha_c = _mk("C")
    sha_d = _mk("D")
    _git(repo, "checkout", "--detach", "-q", pin)
    sha_side = _mk("side")
    _git(repo, "update-ref", "refs/heads/main", sha_d)

    return repo, pin, sha_a, sha_b, sha_c, sha_d, sha_side


def test_rc_retag_and_first_parent_control(cursor_dag):
    repo, pin, sha_a, sha_b, sha_c, sha_d, sha_side = cursor_dag
    branch = "releases/v0.35.0"

    # 3. Retagged RC tag (`v0.35.0rc0` moved from `side` -> `B`) must re-qualify `B`
    #    and never supply unverified `B` as a green control for `v0.35.0rc1(C)`:
    cur_a = _record_probe(None, sha_a, pin=pin)
    cur_rc0_side = _record_rc(cur_a, sha_side, "v0.35.0rc0", pin=pin)
    retag_dec = _poll_release(
        {
            "main_sha": sha_a,
            "tags": {"v0.35.0rc0": sha_b},
            "release_branches": {branch: sha_b},
        },
        cur_rc0_side,
        vllm_repo=repo,
        pin=pin,
    )
    assert retag_dec["selected_gear"] == "rc_qualify"
    assert retag_dec["target_sha"] == sha_b
    retag_rc1_dec = _poll_release(
        {
            "main_sha": sha_a,
            "tags": {"v0.35.0rc0": sha_b, "v0.35.0rc1": sha_c},
            "release_branches": {branch: sha_c},
        },
        cur_rc0_side,
        vllm_repo=repo,
        pin=pin,
    )
    assert retag_rc1_dec["last_green_sha"] == sha_a

    # 4. Nearest strict first-parent ancestor (`C` wins over `B` even after historical rerun of `B`):
    cur_b_rc = _record_rc(cur_a, sha_b, branch, pin=pin)
    cur_c_rc = _record_rc(cur_b_rc, sha_c, branch, pin=pin)
    cur_b_rerun = _record_rc(cur_c_rc, sha_b, branch, pin=pin)
    chosen_ctrl, chosen_rng = post_merge.resolve_verified_bisect_control(
        repo,
        primary_green=sha_b,
        red_sha=sha_d,
        fallback_greens=[sha_c, sha_a, pin],
    )
    assert chosen_ctrl == sha_c
    assert chosen_rng == [sha_d]
    assert cur_b_rerun["rc_branch_states"][branch]["last_green_sha"] == sha_c


def _make_pin_repo(tmp_path, pin):
    pin_repo = tmp_path / "sail-pin-repo"
    (pin_repo / ".github").mkdir(parents=True)
    (pin_repo / "csrc" / "upstream").mkdir(parents=True)
    (pin_repo / ".github" / "vllm-main-verified.commit").write_text(
        pin + "\n", encoding="utf-8"
    )
    (pin_repo / "csrc" / "upstream" / "manifest.toml").write_text(
        f'upstream_ref = "{pin}"\n', encoding="utf-8"
    )
    return pin_repo


def test_revoked_review_cannot_fall_back_to_an_earlier_pass(tmp_path, cursor_dag):
    repo, pin, a, b, c, _, _ = cursor_dag
    sail = _make_pin_repo(tmp_path, pin)
    pin_file = sail / ".github/vllm-main-verified.commit"
    policy = sail / "scripts/ci/patch_drift_acceptance.json"
    policy.parent.mkdir(parents=True)
    target = "vllm.reviewed"
    opaque = post_merge.opaque_target_id(target)
    policy.write_text(
        json.dumps(
            [
                {
                    "verified_commit": pin,
                    "target": target,
                    "fingerprint": "a" * 64,
                    "reason": "Reviewed.",
                }
            ]
        )
    )
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    cpu = tmp_path / "cpu.json"
    cpu.write_text(
        json.dumps(
            {
                "status": "pass",
                "reviewed_drift_count": 1,
                "reviewed_targets": [opaque],
                "patch_fingerprints": {},
            }
        )
    )
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps({"patch_fingerprints": {target: "a" * 64, opaque: "a" * 64}})
    )
    for sha in (a, b):
        public = tmp_path / sha
        assert (
            _cli_call(
                "publish",
                gear="probe",
                status="pass",
                sail_sha=_sha(900),
                upstream_sha=sha,
                ppu_status="pass",
                verified_pin_file=pin_file,
                cpu_result_json=cpu,
                public_dir=public,
                cursor_in=path,
                acceptance_digest=digest,
            )
            == 0
        )
        path = public / "cursor.json"
    cursor = _read_json(path)
    assert cursor["reviewed_passes"] == {a: f"{pin}:{digest}", b: f"{pin}:{digest}"}
    assert cursor["patch_fingerprints"] == {}
    assert target not in path.read_text()
    route = partial(
        post_merge.route_three_gears,
        verified_pin=pin,
        release_baseline_tag="v0.34.0",
        ls_remote_data={"main_sha": b},
    )
    assert (
        route(cursor=cursor, acceptance_digest=digest)["ppu_skip_reason"]
        == "already_tested"
    )
    assert (
        route(cursor=cursor, acceptance_digest=digest, requested_gear="daily_pin_bump")[
            "target_sha"
        ]
        == b
    )

    policy.write_text("[]\n")
    revoked = hashlib.sha256(policy.read_bytes()).hexdigest()
    decision = route(
        cursor=cursor,
        acceptance_digest=revoked,
        last_green_sha_override=a,
        changed_paths_since_ppu=["docs/note.md"],
    )
    assert decision["run_cpu"] and decision["run_ppu"]
    assert decision["last_green_sha"] == decision["fallback_green_shas"] == pin
    failed = post_merge.advance_cursor(
        cursor,
        verified_pin=pin,
        selected_gear="probe",
        target_sha=b,
        status="fail",
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
        acceptance_digest=revoked,
    )
    assert failed["last_cpu_green_sha"] == failed["last_ppu_green_sha"] == pin
    for state in (cursor, failed):
        for override in ("", a):
            assert not route(
                cursor=state,
                acceptance_digest=revoked,
                requested_gear="daily_pin_bump",
                upstream_ref_override=override,
            )["target_sha"]
            assert (
                post_merge.prepare_pin_bump(
                    repo_root=sail, cursor=state, target_sha=override, vllm_repo=repo
                )["changed"]
                == "false"
            )

    # Both bisect entry points merge explicit controls with cursor history.
    probe = f'test "$CANDIDATE_SHA" = "{pin}"'
    result = tmp_path / "bisect.json"
    assert (
        _cli_call(
            "bisect",
            vllm_repo=repo,
            last_green_sha=b,
            fallback_green_shas=a,
            cursor_file=path,
            verified_pin_file=pin_file,
            red_sha=c,
            probe_cmd=probe,
            acceptance_digest=revoked,
            output_json=result,
        )
        == 0
    )
    assert _read_json(result)["history"][0]["sha"] == pin
    triage = post_merge.run_source_only_build_triage(
        vllm_repo=repo,
        sail_root=REPO_ROOT,
        target_sha=c,
        verified_pin=pin,
        last_green_sha=b,
        fallback_green_shas=[a],
        cursor=cursor,
        acceptance_digest=revoked,
        output_dir=tmp_path / "triage",
        probe_cmd=probe,
    )
    assert triage["bisect"]["history"][0]["sha"] == pin
    fresh = _record_probe(failed, a, pin=pin, acceptance_digest=revoked)
    assert (
        route(cursor=fresh, acceptance_digest=revoked, requested_gear="daily_pin_bump")[
            "target_sha"
        ]
        == a
    )


def test_stale_review_inherited_by_docs_and_replayed_history():
    pin, a, b, c = (_sha(i) for i in range(31, 35))
    digest = "a" * 64
    cur = _record_probe(None, a, pin=pin)
    cur = _record_probe(
        cur,
        b,
        pin=pin,
        acceptance_digest=digest,
        reviewed_targets=[post_merge.opaque_target_id("vllm.reviewed")],
    )
    cur = post_merge.advance_cursor(
        cur,
        verified_pin=pin,
        target_sha=c,
        selected_gear="probe",
        cpu_status="pass",
        ppu_status="skipped",
        ppu_skip_reason="allowlisted_non_ppu_changes",
        acceptance_digest=digest,
    )
    # Replaying an older independent pass cannot reinstate B as C's control.
    replay = _record_probe(cur, a, pin=pin, acceptance_digest="b" * 64)
    assert replay["last_ppu_green_sha"] == a
    assert replay["last_cpu_green_sha"] == c
    for state in (cur, replay):
        decision = post_merge.route_three_gears(
            ls_remote_data={"main_sha": c},
            cursor=state,
            verified_pin=pin,
            release_baseline_tag="v0.34.0",
            requested_gear="daily_pin_bump",
            acceptance_digest="b" * 64,
        )
        assert decision["target_sha"] == a
    with pytest.raises(ValueError, match="reviewed_passes"):
        _record_probe({"reviewed_passes": {a: "malformed"}}, c, pin=pin)


def test_reviewed_rc_requalifies_without_losing_independent_controls():
    pin, a, b = _sha(20), _sha(21), _sha(22)
    tag, branch = "v0.35.0rc1", "releases/v0.35.0"
    cur = _record_probe(None, a, pin=pin)
    for ref in (tag, branch):
        cur = post_merge.advance_cursor(
            cur,
            verified_pin=pin,
            selected_gear="rc_qualify",
            target_sha=b,
            rc_tag=ref,
            cpu_status="pass",
            ppu_status="pass",
            acceptance_digest="a" * 64,
            reviewed_targets=[post_merge.opaque_target_id("vllm.reviewed")],
        )
    for tags in ({tag: b}, {}):
        refs = {"main_sha": a, "tags": tags, "release_branches": {branch: b}}
        assert (
            _poll_release(refs, cur, pin=pin, acceptance_digest="a" * 64)[
                "selected_gear"
            ]
            == "probe"
        )
        decision = _poll_release(refs, cur, pin=pin, acceptance_digest="b" * 64)
        assert decision["selected_gear"] == "rc_qualify"
        assert decision["target_sha"] == b
        assert decision["last_green_sha"] == a
        assert b not in decision["fallback_green_shas"]


def test_reviewed_drift_report_checks_status_and_returncode():
    report = {
        "status": "reviewed_drift",
        "reviewed_drifted": ["vllm.reviewed"],
        "fingerprints": {"vllm.reviewed": "a" * 64, "vllm.clean": "b" * 64},
    }
    assert post_merge._parse_cpu_drift_report(report, returncode=0) == (
        "patch_baseline",
        0,
        1,
        {post_merge.opaque_target_id("vllm.clean"): "b" * 64},
    )
    with pytest.raises(ValueError, match="inconsistent"):
        post_merge._parse_cpu_drift_report(report, returncode=1)
    with pytest.raises(ValueError, match="inconsistent"):
        post_merge._parse_cpu_drift_report(report | {"status": "clean"}, returncode=0)


def test_shared_cpu_failure_revokes_probe_docs_skip_and_pin_bump(tmp_path, cursor_dag):
    repo, pin, sha_a, sha_b, sha_c, _, sha_side = cursor_dag
    branch = "releases/v0.35.0"
    cur_a = _record_probe(None, sha_a, pin=pin)
    # 5. Shared CPU gate failure in `rc_qualify` invalidates probe reuse, direct pin bump,
    #    and docs-only inheritance (plus `--force` bypasses `allowlisted_non_ppu_changes`):
    cur_main_b = _record_probe(cur_a, sha_b, pin=pin)
    cur_rc_cpu_fail = post_merge.advance_cursor(
        cur_main_b,
        verified_pin=pin,
        selected_gear="rc_qualify",
        target_sha=sha_b,
        rc_tag=branch,
        status="fail",
        cpu_status="fail",
        ppu_status="skipped",
        ppu_skip_reason="cpu_fast_check_failed",
    )
    reprobe_b = post_merge.route_three_gears(
        ls_remote_data={
            "main_sha": sha_b,
            "tags": {},
            "release_branches": {branch: sha_b},
        },
        verified_pin=pin,
        release_baseline_tag="v0.34.0",
        requested_gear="probe",
        cursor=cur_rc_cpu_fail,
        vllm_repo=repo,
    )
    assert reprobe_b["run_cpu"] is True and reprobe_b["run_ppu"] is True
    assert (
        post_merge.route_three_gears(
            ls_remote_data={
                "main_sha": sha_b,
                "tags": {},
                "release_branches": {branch: sha_b},
            },
            verified_pin=pin,
            release_baseline_tag="v0.34.0",
            requested_gear="daily_pin_bump",
            cursor=cur_rc_cpu_fail,
            vllm_repo=repo,
        )["target_sha"]
        == sha_a
    )
    docs_on_revoked = post_merge.route_three_gears(
        ls_remote_data={
            "main_sha": sha_c,
            "tags": {},
            "release_branches": {branch: sha_b},
        },
        verified_pin=pin,
        release_baseline_tag="v0.34.0",
        requested_gear="probe",
        cursor=cur_rc_cpu_fail,
        changed_paths_since_ppu=["docs/note.md"],
        changed_files_base_sha=sha_b,
        vllm_repo=repo,
    )
    assert docs_on_revoked["run_ppu"] is True
    forced_docs = post_merge.route_three_gears(
        ls_remote_data={"main_sha": sha_c, "tags": {}},
        verified_pin=pin,
        release_baseline_tag="v0.34.0",
        requested_gear="probe",
        cursor=cur_main_b,
        changed_paths_since_ppu=["docs/note.md"],
        changed_files_base_sha=sha_b,
        force=True,
        vllm_repo=repo,
    )
    assert forced_docs["run_ppu"] is True

    # 6. `prepare-pin-bump` revalidates cursor + upstream `main` first-parent membership:
    pin_repo = _make_pin_repo(tmp_path, pin)
    revoked_cur_file = tmp_path / "revoked-cur.json"
    revoked_cur_file.write_text(json.dumps(cur_rc_cpu_fail), encoding="utf-8")
    stale_bump_out = tmp_path / "stale-bump.json"
    assert (
        _cli_call(
            "prepare-pin-bump",
            repo_root=pin_repo,
            target_sha=sha_b,
            cursor_file=revoked_cur_file,
            vllm_repo=repo,
            output_json=stale_bump_out,
        )
        == 0
    )
    assert _read_json(stale_bump_out)["changed"] == "false"

    cur_off_main = _record_probe(cur_a, sha_side, pin=pin)
    assert (
        post_merge.route_three_gears(
            ls_remote_data={
                "main_sha": sha_c,
                "tags": {},
                "release_branches": {branch: sha_side},
            },
            verified_pin=pin,
            release_baseline_tag="v0.34.0",
            requested_gear="daily_pin_bump",
            cursor=cur_off_main,
            vllm_repo=repo,
        )["target_sha"]
        == sha_a
    )
    with pytest.raises(ValueError, match="upstream main first-parent"):
        post_merge.prepare_pin_bump(
            repo_root=pin_repo,
            target_sha=sha_side,
            vllm_repo=repo,
        )


def test_unbound_and_retagged_sha_revocation_and_unresolved_bisect(
    tmp_path, cursor_dag
):
    repo, pin, sha_a, sha_b, sha_c, sha_d, sha_side = cursor_dag
    branch = "releases/v0.35.0"
    cur_a = _record_probe(None, sha_a, pin=pin)
    cur_main_b = _record_probe(cur_a, sha_b, pin=pin)
    pin_file = tmp_path / "verified.commit"
    pin_file.write_text(pin + "\n", encoding="utf-8")
    rel_file = tmp_path / "release.tag"
    rel_file.write_text("v0.34.0\n", encoding="utf-8")
    pin_repo = _make_pin_repo(tmp_path, pin)
    # 7. Unbound exact-SHA RC failure, >256 revocations, corrupt `null` cursor, and empty unresolved `last_good_sha`:
    cur_unbound = _record_rc(cur_main_b, sha_b, "", pin=pin, status="fail")
    assert cur_unbound["rc_sha_states"] == {sha_b: "fail"}
    assert (
        post_merge.route_three_gears(
            ls_remote_data={
                "main_sha": sha_a,
                "tags": {},
                "release_branches": {branch: sha_c},
            },
            verified_pin=pin,
            release_baseline_tag="v0.34.0",
            requested_gear="rc_qualify",
            upstream_ref_override=branch,
            cursor=cur_unbound,
            vllm_repo=repo,
        )["last_green_sha"]
        == sha_a
    )

    null_cur = tmp_path / "null-cursor.json"
    null_cur.write_text("null", encoding="utf-8")
    ls_f = tmp_path / "ls-null.txt"
    ls_f.write_text(f"{sha_a}\trefs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        _cli_call(
            "route",
            ls_remote_file=ls_f,
            verified_pin_file=pin_file,
            release_tag_file=rel_file,
            cursor_file=null_cur,
        )

    for bad_ctrl in (sha_d, sha_side):
        bad_pin = tmp_path / "bad-pin.commit"
        bad_pin.write_text(bad_ctrl + "\n", encoding="utf-8")
        out_unres = tmp_path / f"unres-{bad_ctrl[:8]}.json"
        assert (
            _cli_call(
                "bisect",
                vllm_repo=repo,
                last_green_sha=bad_ctrl,
                verified_pin_file=bad_pin,
                rc_tag=branch,
                red_sha=sha_d,
                probe_cmd="true",
                output_json=out_unres,
            )
            == 0
        )
        unres_payload = _read_json(out_unres)
        assert unres_payload["bisect_status"] == "unresolved_history"
        assert unres_payload["last_good_sha"] == ""
        assert unres_payload["first_failing_sha"] == ""

        # [R1 B4] Passing unresolved bisect JSON (`last_good_sha=""`) to `publish` must NOT
        # backfill `last_good_sha` with `verified_pin` (especially when `verified_pin == red`!):
        pub_unres_dir = tmp_path / f"pub-unres-{bad_ctrl[:8]}"
        assert (
            _cli_call(
                "publish",
                gear="rc_qualify",
                status="fail",
                sail_sha="f" * 40,
                upstream_sha=sha_d,
                verified_pin_file=bad_pin,
                rc_tag=branch,
                cpu_status="pass",
                ppu_status="fail",
                failure_stage="rc_model_sanity",
                bisect_result_json=out_unres,
                public_dir=pub_unres_dir,
            )
            == 0
        )
        pub_unres_sum = _read_json(pub_unres_dir / "public-summary.json")
        assert pub_unres_sum["bisect"]["last_good_sha"] is None
        assert pub_unres_sum["bisect"]["first_failing_sha"] is None

    # [R1 B1] Failed RC tag overwritten by a successful retag (`v0.35.0rc1(B)=fail` -> `v0.35.0rc1(C)=pass`)
    # preserves `B`'s revocation across `daily_pin_bump` and `prepare_pin_bump` until `B` is requalified:
    cur_b1_fail = _record_rc(cur_main_b, sha_b, "v0.35.0rc1", pin=pin, status="fail")
    cur_b1_retag_c = _record_rc(cur_b1_fail, sha_c, "v0.35.0rc1", pin=pin)
    assert sha_b in post_merge._collect_excluded_control_shas(cur_b1_retag_c)
    assert (
        post_merge.route_three_gears(
            ls_remote_data={"main_sha": sha_c, "tags": {"v0.35.0rc1": sha_c}},
            verified_pin=pin,
            release_baseline_tag="v0.34.0",
            requested_gear="daily_pin_bump",
            cursor=cur_b1_retag_c,
            vllm_repo=repo,
        )["target_sha"]
        == sha_a
    )
    (pin_repo / ".github" / "vllm-main-verified.commit").write_text(
        pin + "\n", encoding="utf-8"
    )
    (pin_repo / "csrc" / "upstream" / "manifest.toml").write_text(
        f'upstream_ref = "{pin}"\n', encoding="utf-8"
    )
    assert (
        post_merge.prepare_pin_bump(
            repo_root=pin_repo,
            target_sha=sha_b,
            vllm_repo=repo,
            cursor=cur_b1_retag_c,
        )["changed"]
        == "false"
    )
    cur_b1_requal = _record_rc(cur_b1_retag_c, sha_b, "", pin=pin)
    assert sha_b not in post_merge._collect_excluded_control_shas(cur_b1_requal)


def _reload_rc_step(cursor, sha, ref, passed, *, pin):
    cursor = _record_rc(
        json.loads(json.dumps(cursor)),
        sha,
        ref,
        pin=pin,
        status="pass" if passed else "fail",
    )
    return post_merge._sanitize_cursor(json.loads(json.dumps(cursor)), verified_pin=pin)


def test_historical_rc_reruns_preserve_newest_green(cursor_dag):
    repo, pin, sha_a, sha_b, sha_c, sha_d, _ = cursor_dag
    branch = "releases/v0.35.0"
    cur_a = _record_probe(None, sha_a, pin=pin)
    # [R1 B3] `A pass -> B fail -> C pass -> historical B pass` on RC branch preserves `last_green_sha == C`:
    cur_b3_a = _record_rc(cur_a, sha_a, branch, pin=pin)
    cur_b3_bfail = _record_rc(cur_b3_a, sha_b, branch, pin=pin, status="fail")
    cur_b3_cpass = _record_rc(cur_b3_bfail, sha_c, branch, pin=pin)
    cur_b3_bpass = _record_rc(cur_b3_cpass, sha_b, branch, pin=pin)
    assert cur_b3_bpass["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert cur_b3_bpass["rc_branch_states"][branch]["green_history"] == [
        sha_c,
        sha_b,
        sha_a,
    ]

    rc_step = partial(_reload_rc_step, pin=pin)

    # (a) Repeated flip-flop: `A pass -> B fail -> C pass -> B pass -> B fail -> B pass` keeps `C`,
    #     and only rolls back to `B` if `C` itself subsequently fails:
    cur_b3_bfail2 = rc_step(cur_b3_bpass, sha_b, branch, False)
    assert cur_b3_bfail2["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert cur_b3_bfail2["rc_branch_states"][branch]["green_history"] == [sha_c, sha_a]
    cur_b3_bpass2 = rc_step(cur_b3_bfail2, sha_b, branch, True)
    assert cur_b3_bpass2["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert cur_b3_bpass2["rc_branch_states"][branch]["green_history"] == [
        sha_c,
        sha_b,
        sha_a,
    ]
    assert (
        _poll_release(
            {"main_sha": sha_d, "release_branches": {branch: sha_d}},
            cur_b3_bpass2,
            pin=pin,
        )["last_green_sha"]
        == sha_c
    )
    cur_b3_cfail = rc_step(cur_b3_bpass2, sha_c, branch, False)
    assert cur_b3_cfail["rc_branch_states"][branch]["last_green_sha"] == sha_b

    # (b) Mixed branch & tag sequences (in every combination):
    #     1) `A branch pass -> B branch fail -> C tag pass -> B branch pass -> B branch fail -> B branch pass`
    m1 = rc_step(cur_a, sha_a, branch, True)
    m1 = rc_step(m1, sha_b, branch, False)
    m1 = rc_step(m1, sha_c, "v0.35.0rc1", True)
    assert m1["rc_branch_states"][branch]["last_green_sha"] == sha_c
    m1 = rc_step(m1, sha_b, branch, True)
    assert m1["rc_branch_states"][branch]["last_green_sha"] == sha_c
    m1 = rc_step(m1, sha_b, branch, False)
    assert m1["rc_branch_states"][branch]["last_green_sha"] == sha_c
    m1 = rc_step(m1, sha_b, branch, True)
    assert m1["rc_branch_states"][branch]["last_green_sha"] == sha_c

    #     2) `v0.35.0rc0(B) tag fail -> v0.35.0rc1(C) tag pass -> B branch pass` (empty initial branch state)
    m2 = rc_step(cur_a, sha_b, "v0.35.0rc0", False)
    m2 = rc_step(m2, sha_c, "v0.35.0rc1", True)
    m2 = rc_step(m2, sha_b, branch, True)
    assert m2["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert m2["rc_branch_states"][branch]["green_history"] == [sha_c, sha_b]

    #     3) `A branch pass -> B branch fail -> C branch pass -> v0.35.0rc0(B) tag pass`
    m3 = rc_step(cur_a, sha_a, branch, True)
    m3 = rc_step(m3, sha_b, branch, False)
    m3 = rc_step(m3, sha_c, branch, True)
    m3 = rc_step(m3, sha_b, "v0.35.0rc0", True)
    assert m3["rc_branch_states"][branch]["last_green_sha"] == sha_c

    #     4) Retag (`v0.35.0rc1(B) fail -> v0.35.0rc1(C) pass`) followed by manual SHA B pass:
    m4 = rc_step(cur_a, sha_b, "v0.35.0rc1", False)
    m4 = rc_step(m4, sha_c, "v0.35.0rc1", True)
    m4 = rc_step(m4, sha_b, "", True)
    assert m4["rc_branch_states"][branch]["last_green_sha"] == sha_c

    # (c) Tip recovery after old green rerun (`A pass -> B fail -> old A rerun pass -> tip B recovery pass`
    #     and `A pass -> B fail -> old A fail -> old A pass -> tip B recovery pass`):
    rec1 = rc_step(cur_a, sha_a, branch, True)
    rec1 = rc_step(rec1, sha_b, branch, False)
    rec1 = rc_step(rec1, sha_a, branch, True)
    assert rec1["rc_branch_states"][branch]["sha"] == sha_b
    assert rec1["rc_branch_states"][branch]["status"] == "fail"
    assert rec1["rc_branch_states"][branch]["last_green_sha"] == sha_a
    rec1 = rc_step(rec1, sha_b, branch, True)
    assert rec1["rc_branch_states"][branch]["sha"] == sha_b
    assert rec1["rc_branch_states"][branch]["status"] == "pass"
    assert rec1["rc_branch_states"][branch]["last_green_sha"] == sha_b
    assert rec1["rc_branch_states"][branch]["green_history"] == [sha_b, sha_a]

    rec2 = rc_step(cur_a, sha_a, branch, True)
    rec2 = rc_step(rec2, sha_b, branch, False)
    rec2 = rc_step(rec2, sha_a, branch, False)
    rec2 = rc_step(rec2, sha_a, branch, True)
    rec2 = rc_step(rec2, sha_b, branch, True)
    assert rec2["rc_branch_states"][branch]["sha"] == sha_b
    assert rec2["rc_branch_states"][branch]["status"] == "pass"
    assert rec2["rc_branch_states"][branch]["last_green_sha"] == sha_b
    assert rec2["rc_branch_states"][branch]["green_history"] == [sha_b, sha_a]

    for bad_line_order in (
        "not-a-dict",
        [],
        False,
        0,
        "",
        {"releases/v0.35.0": [sha_a]},
        {"v0.35.0": "not-a-list"},
        {"v0.35.0": {}},
        {"v0.35.0": False},
        {"v0.35.0": ["bad-sha"]},
    ):
        with pytest.raises(ValueError):
            post_merge._sanitize_cursor(
                {**cur_a, "rc_line_commit_order": bad_line_order},
                verified_pin=pin,
            )

    for bad_root_cursor in ([], "", False, 0):
        with pytest.raises(ValueError):
            post_merge._sanitize_cursor(bad_root_cursor, verified_pin=pin)  # type: ignore[arg-type]

    # (d) [sub1 R1] Partial `rc_line_commit_order` (`[C, B]` with older `A` in `green_history: [C, A]`)
    #     preserves anchored order `[C, B, A]` instead of prepending `A` ahead of `C`:
    partial_order_raw = {
        **cur_a,
        "rc_branch_states": {
            branch: {
                "sha": sha_c,
                "status": "pass",
                "last_green_sha": sha_c,
                "green_history": [sha_c, sha_a],
                "revoked_shas": [sha_b],
                "superseded_shas": [sha_b],
            }
        },
        "rc_line_commit_order": {"v0.35.0": [sha_c, sha_b]},
    }
    partial_sanitized = post_merge._sanitize_cursor(partial_order_raw, verified_pin=pin)
    assert partial_sanitized["rc_line_commit_order"]["v0.35.0"] == [
        sha_c,
        sha_b,
        sha_a,
    ]
    partial_after_b = rc_step(partial_sanitized, sha_b, branch, True)
    assert partial_after_b["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert partial_after_b["rc_branch_states"][branch]["green_history"] == [
        sha_c,
        sha_b,
        sha_a,
    ]
    assert (
        _poll_release(
            {"main_sha": sha_d, "release_branches": {branch: sha_d}},
            partial_after_b,
            vllm_repo=repo,
            pin=pin,
        )["last_green_sha"]
        == sha_c
    )

    # (e) [sub1 R1] Stale `last_green_sha=A, green_history=[A]` with passing tip `sha=C` and
    #     `rc_line_commit_order=[C, B, A]` canonicalizes `green_history=[C, A]` and routes `C` on real Git DAG:
    stale_green_raw = {
        **cur_a,
        "rc_branch_states": {
            branch: {
                "sha": sha_c,
                "status": "pass",
                "last_green_sha": sha_a,
                "green_history": [sha_a],
                "revoked_shas": [sha_b],
            }
        },
        "rc_line_commit_order": {"v0.35.0": [sha_c, sha_b, sha_a]},
    }
    stale_sanitized = post_merge._sanitize_cursor(stale_green_raw, verified_pin=pin)
    assert stale_sanitized["rc_branch_states"][branch]["last_green_sha"] == sha_c
    assert stale_sanitized["rc_branch_states"][branch]["green_history"] == [
        sha_c,
        sha_a,
    ]
    assert (
        _poll_release(
            {"main_sha": sha_d, "release_branches": {branch: sha_d}},
            stale_green_raw,
            vllm_repo=repo,
            pin=pin,
        )["last_green_sha"]
        == sha_c
    )


def test_daily_pin_writer_aborts_if_main_moves(
    tmp_path, cursor_dag, canary_jobs, node_bin
):
    _, pin, _, sha_b, *_ = cursor_dag
    daily_steps = canary_jobs["daily-pin-bump"]["steps"]
    pin_repo = _make_pin_repo(tmp_path, pin)
    # [R1 B2] `daily-pin-bump` JS writer aborts if `heads/main` moved after `prep`:
    daily_writer_js = next(
        s["with"]["script"]
        for s in daily_steps
        if s.get("uses", "").startswith("actions/github-script@")
    )
    writer_driver = tmp_path / "b2_writer_driver.cjs"
    writer_driver.write_text(
        """
const fs = require("node:fs");
const p = JSON.parse(fs.readFileSync(0, "utf8"));
let wroteBranch = false;
const api = {
  git: {
    getRef: async (a) => a.ref === "heads/main" ? { data: { object: { sha: p.liveMain } } } : { data: {} },
    getCommit: async (a) => ({ data: { tree: { sha: "tree-" + a.commit_sha } } }),
    createBlob: async (a) => ({ data: { sha: a.content } }),
    createTree: async ({tree}) => {
      const policy = tree.find(item => item.path === "scripts/ci/patch_drift_acceptance.json");
      if (!policy || policy.content !== "[]\\n") throw Error("stale drift policy");
      return { data: { sha: "tree" } };
    },
    createCommit: async () => ({ data: { sha: "commit" } }),
    updateRef: async () => { wroteBranch = true; return { data: {} }; },
  },
  pulls: { list: async () => ({ data: [{ number: 1 }] }), update: async () => ({ data: {} }) },
};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const read = (path, fmt) => path === "/tmp/pin-bump.json" ? JSON.stringify(p.meta) : fs.readFileSync(path, fmt);
new AsyncFunction("github", "context", "require", p.script)(
  { rest: api },
  { repo: { owner: "o", repo: "r" }, sha: p.prepSail },
  (id) => id === "fs" ? { readFileSync: read } : require(id)
).then(() => {
  console.log(JSON.stringify({ ok: true, wroteBranch }));
}).catch((e) => {
  console.log(JSON.stringify({ ok: false, wroteBranch, message: e.message }));
});
""".strip()
        + "\n",
        encoding="utf-8",
    )
    race_proc = subprocess.run(
        [node_bin, str(writer_driver)],
        input=json.dumps(
            {
                "script": daily_writer_js,
                "prepSail": "1" * 40,
                "liveMain": "2" * 40,
                "meta": {
                    "changed": "true",
                    "previous_pin": pin,
                    "new_pin": sha_b,
                    "sail_base_sha": "1" * 40,
                    "title": "bump",
                    "body": "body",
                },
            }
        ),
        cwd=str(pin_repo),
        env={**os.environ, "SAIL_MAIN_SHA": "1" * 40},
        text=True,
        capture_output=True,
        check=True,
    )
    race_out = json.loads(race_proc.stdout)
    assert race_out["ok"] is False
    assert race_out["wroteBranch"] is False
    assert "heads/main advanced" in race_out["message"]
    success = subprocess.run(
        [node_bin, str(writer_driver)],
        input=json.dumps(
            {
                "script": daily_writer_js,
                "prepSail": "1" * 40,
                "liveMain": "1" * 40,
                "meta": {"changed": "true", "sail_base_sha": "1" * 40},
            }
        ),
        cwd=pin_repo,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(success.stdout) == {"ok": True, "wroteBranch": True}


def _make_sail_build_root(tmp_path, pin):
    sail_stub = tmp_path / "sail-stub"
    (sail_stub / "scripts" / "ci").mkdir(parents=True)
    (sail_stub / ".github").mkdir(parents=True)
    (sail_stub / "requirements").mkdir(parents=True)
    (sail_stub / "requirements" / "build.txt").write_text("wheel\n", encoding="utf-8")
    (sail_stub / ".github" / "vllm-main-verified.commit").write_text(
        pin + "\n", encoding="utf-8"
    )
    shutil.copy2(
        REPO_ROOT / "scripts/ci/ppu_wheel_manifest.py",
        sail_stub / "scripts/ci/ppu_wheel_manifest.py",
    )
    # Minimal native inputs required by ppu_wheel_manifest.py create
    for rel in (
        ".github/workflows/_ppu-build.yaml",
        "CMakeLists.txt",
        "pyproject.toml",
        "scripts/ci/build_ppu_wheels.sh",
        "scripts/ci/ppu_image_stack.py",
        "scripts/ci/ppu_native_fingerprint_compat.json",
        "setup.py",
        "vllm_sail/native/manifest.py",
        "vllm_sail/native/plugin_manifest.py",
        "vllm_sail/native/resources.py",
        "vllm_sail/native/toolchain.py",
        "cmake/stub.cmake",
        "csrc/stub.cpp",
    ):
        p = sail_stub / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("stub\n", encoding="utf-8")
    (sail_stub / "tests/ppu/policy").mkdir(parents=True)
    (sail_stub / "recipes/models/Qwen").mkdir(parents=True)
    (sail_stub / "recipes/models/Qwen/Qwen3.8-27B.yaml").write_text(
        "schema_version: ppu-serving/v1\n", encoding="utf-8"
    )
    shutil.copy2(
        REPO_ROOT / "scripts/ci/ppu_recipe.py",
        sail_stub / "scripts/ci/ppu_recipe.py",
    )
    return sail_stub


def _make_native_wheel_dir(tmp_path):
    sail_wheels_dir = tmp_path / "sail-wheels"
    sail_wheels_dir.mkdir()

    with zipfile.ZipFile(
        sail_wheels_dir / "vllm_sail-0.1.0-cp312-cp312-linux_x86_64.whl", "w"
    ) as zf:
        zf.writestr(
            "vllm_sail-0.1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: vllm-sail\nVersion: 0.1.0\n",
        )
        for mod in wheel_manifest.NATIVE_MODULES:
            zf.writestr(f"vllm_sail/{mod}.cpython-312-x86_64-linux-gnu.so", b"\x7fELF")

    return sail_wheels_dir


def test_daily_cursor_discovery_bounds(canary_jobs):
    wf_jobs = canary_jobs

    # 1. [P1 #1] `daily-pin-bump` delegates bounded cursor discovery to `discover-cursor`.
    daily_prep = next(
        s["run"] for s in wf_jobs["daily-pin-bump"]["steps"] if s.get("id") == "prep"
    )
    assert "ppu_upstream_post_merge.py discover-cursor" in daily_prep
    assert "actions/runs/{rid}/artifacts" not in daily_prep

    now_ms = 1_795_800_000_000.0  # fixed reference timestamp

    def _iso(delta_ms: float) -> str:
        from datetime import datetime, timezone

        dt = datetime.fromtimestamp((now_ms + delta_ms) / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    day_ms = 24 * 60 * 60 * 1000.0
    # 100 runs on page 1 + stale/skipped runs + late rerun at run 95; page 2 must NOT be fetched
    # because total_count == 100, and >65d / >32d / attempt==1 older-than-best runs skip /artifacts.
    page1_runs = [
        # Own active run (attempt 2): only attempt < 2 allowed.
        {
            "id": 500,
            "run_attempt": 2,
            "created_at": _iso(-1 * 3600 * 1000),
            "updated_at": _iso(-1 * 3600 * 1000),
        },
        # Older run 100 with attempt=2 late rerun (updated recently): MUST be scanned and win!
        {
            "id": 100,
            "run_attempt": 2,
            "created_at": _iso(-20 * day_ms),
            "updated_at": _iso(-60 * 1000),
        },
        # Run 200 attempt=1 finished 2 days ago: MUST be skipped by early-skip (updated + 60s < best.created_at)
        {
            "id": 200,
            "run_attempt": 1,
            "created_at": _iso(-2 * day_ms),
            "updated_at": _iso(-2 * day_ms),
        },
        # Run 300 untouched for 40 days (>32d): MUST be skipped by maxRunUpdatedAgeMs
        {
            "id": 300,
            "run_attempt": 1,
            "created_at": _iso(-40 * day_ms),
            "updated_at": _iso(-40 * day_ms),
        },
        # Run 400 created 70 days ago (>65d): triggers horizon break immediately
        {
            "id": 400,
            "run_attempt": 1,
            "created_at": _iso(-70 * day_ms),
            "updated_at": _iso(-70 * day_ms),
        },
    ]
    # Pad to 100 entries on page 1 after run 400 (horizon break stops before scanning them)
    for idx in range(95):
        page1_runs.append(
            {
                "id": 1000 + idx,
                "run_attempt": 1,
                "created_at": _iso(-80 * day_ms),
                "updated_at": _iso(-80 * day_ms),
            }
        )

    artifacts_by_run = {
        500: [
            _cursor_artifact(500, 1, 5001, _iso(-2 * 3600 * 1000)),
            _cursor_artifact(500, 2, 5002, _iso(-1000)),
        ],
        100: [
            _cursor_artifact(100, 1, 1001, _iso(-20 * day_ms)),
            _cursor_artifact(100, 2, 1002, _iso(-30 * 1000)),
        ],
        200: [_cursor_artifact(200, 1, 2001, _iso(-2 * day_ms))],
        300: [_cursor_artifact(300, 1, 3001, _iso(-40 * day_ms))],
        400: [_cursor_artifact(400, 1, 4001, _iso(-70 * day_ms))],
    }

    calls: list[str] = []

    def _fake_api(path: str) -> dict:
        calls.append(path)
        if "status=in_progress" in path:
            assert "page=1" in path
            return {
                "total_count": 2,
                "workflow_runs": [
                    page1_runs[0],
                    {"id": 501, "run_attempt": 1, "created_at": _iso(-1000)},
                ],
            }
        if "status=completed" in path:
            assert "page=1" in path, f"must not request page>=2: {path}"
            return {"total_count": 100, "workflow_runs": page1_runs[1:]}
        if "/artifacts" in path:
            rid = int(path.split("/runs/")[1].split("/")[0])
            assert rid in {500, 100}, f"unexpected artifact scan for run {rid}"
            arts = artifacts_by_run[rid]
            return {"total_count": len(arts), "artifacts": arts}
        raise AssertionError(f"unexpected API path: {path}")

    best = post_merge.discover_latest_cursor_artifact(
        repository="vllm-project/vllm-sail",
        current_run_id=500,
        current_run_attempt=2,
        now_ms=now_ms,
        retry_base_s=0.0,
        api_get=_fake_api,
    )
    assert best["run_id"] == 100
    assert best["name"] == "upstream-post-merge-cursor-100-2"
    assert sorted(
        int(p.split("/runs/")[1].split("/")[0]) for p in calls if "/artifacts" in p
    ) == [100, 500]

    # Exact total_count=100 on completed page 1 (all recent, no 65d break) also stops before page=2.
    recent_100 = [
        {
            "id": 700 + i,
            "run_attempt": 1,
            "created_at": _iso(-(i + 1) * 60 * 1000),
            "updated_at": _iso(-(i + 1) * 60 * 1000),
        }
        for i in range(100)
    ]

    def _fake_api_exact_100(path: str) -> dict:
        if "status=in_progress" in path:
            return {"total_count": 0, "workflow_runs": []}
        if "status=completed" in path:
            assert "page=1" in path
            return {"total_count": 100, "workflow_runs": recent_100}
        if "/artifacts" in path:
            rid = int(path.split("/runs/")[1].split("/")[0])
            assert rid == 700
            return {
                "total_count": 1,
                "artifacts": [_cursor_artifact(700, 1, 7001, _iso(-30 * 1000))],
            }
        raise AssertionError(path)

    best_100 = post_merge.discover_latest_cursor_artifact(
        repository="vllm-project/vllm-sail",
        now_ms=now_ms,
        retry_base_s=0.0,
        api_get=_fake_api_exact_100,
    )
    assert best_100["name"] == "upstream-post-merge-cursor-700-1"


def test_cursor_discovery_retries_and_redacts_http_errors(monkeypatch):
    now_ms = 1_795_800_000_000.0
    # Transient 503 retry succeeds while persistent 500 fails closed without leaking GH_TOKEN.
    attempts_seen = {"n": 0}
    monkeypatch.setenv("GH_TOKEN", "ghs_supersecret_token_value_123456")

    import urllib.error as url_err

    def _flaky_urlopen(req, timeout=30):
        attempts_seen["n"] += 1
        if attempts_seen["n"] == 1:
            raise url_err.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        return io.BytesIO(b'{"total_count":0,"workflow_runs":[]}')

    monkeypatch.setattr(post_merge.urllib.request, "urlopen", _flaky_urlopen)
    assert (
        post_merge.discover_latest_cursor_artifact(
            repository="vllm-project/vllm-sail",
            now_ms=now_ms,
            retry_base_s=0.0,
        )
        == {}
    )
    assert attempts_seen["n"] == 3

    def _always_500(req, timeout=30):
        raise url_err.HTTPError(req.full_url, 500, "Internal Error", {}, None)

    monkeypatch.setattr(post_merge.urllib.request, "urlopen", _always_500)
    with pytest.raises(RuntimeError) as exc_500:
        post_merge.discover_latest_cursor_artifact(
            repository="vllm-project/vllm-sail",
            now_ms=now_ms,
            retry_base_s=0.0,
        )
    assert "ghs_supersecret" not in str(exc_500.value)


def _probe_outcome(data):
    return post_merge.ProbeOutcome(
        status=data["status"],
        stage=data["stage"],
        target_signature=data["target_signature"],
        is_public_plugin_interface=data["is_public_plugin_interface"],
    )


def _commit_cpu(
    cpu_repo, req_text: str, *, oot_ok: bool, msg: str, extra_cuda_req: str = ""
) -> str:
    (cpu_repo / "requirements" / "build").mkdir(parents=True, exist_ok=True)
    (cpu_repo / "tools").mkdir(parents=True, exist_ok=True)
    (cpu_repo / "requirements" / "common.txt").write_text(req_text, encoding="utf-8")
    (cpu_repo / "requirements" / "build" / "cuda.txt").write_text(
        "torch==99.0.0\nninja\n" + extra_cuda_req, encoding="utf-8"
    )
    # Strip Torch pins in both common.txt and build/cuda.txt like upstream use_existing_torch.py.
    (cpu_repo / "tools" / "use_existing_torch.py").write_text(
        "from pathlib import Path\n"
        "for rel in ('requirements/common.txt', 'requirements/build/cuda.txt'):\n"
        "    p = Path(rel)\n"
        "    kept = [l for l in p.read_text().splitlines() if not l.lstrip().startswith('torch')]\n"
        "    p.write_text('\\n'.join(kept) + '\\n# stripped torch\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (cpu_repo / "marker.txt").write_text("OK" if oot_ok else "BREAK", encoding="utf-8")
    return _commit(cpu_repo, msg)


@pytest.fixture
def cpu_bisect_history(tmp_path, monkeypatch):
    cpu_repo = _init_git_repo(tmp_path / "cpu-vllm")
    cpu_pin = _commit_cpu(cpu_repo, "torch==2.10\n", oot_ok=True, msg="pin")
    cpu_g = _commit_cpu(cpu_repo, "torch==2.11\n", oot_ok=True, msg="good")
    cpu_b1 = _commit_cpu(cpu_repo, "torch==2.12\n", oot_ok=False, msg="bad1")
    cpu_r = _commit_cpu(cpu_repo, "torch==2.13\n", oot_ok=False, msg="red")
    constraint_file = tmp_path / "image-constraints.txt"
    constraint_file.write_text("torch==2.10.0\n", encoding="utf-8")
    monkeypatch.setenv("PIP_CONSTRAINT", str(constraint_file))
    return cpu_repo, cpu_pin, cpu_g, cpu_b1, cpu_r


def test_cpu_bisect_probe_strips_torch_and_fails_on_other_build_deps(
    tmp_path, monkeypatch, cpu_bisect_history, canary_jobs
):
    cpu_repo, cpu_pin, cpu_g, cpu_b1, cpu_r = cpu_bisect_history
    wf_jobs = canary_jobs
    # 2. [P1 #2a] `cpu-fast-check` bisection uses isolated worktrees, preserves clean repo,
    #    passes `--force-reinstall`, strips Torch before installing `requirements/build/cuda.txt`,
    #    and fails closed when CUDA build requirements cannot be satisfied.
    cpu_step = next(
        s["run"] for s in wf_jobs["cpu-fast-check"]["steps"] if s.get("id") == "check"
    )
    assert "--tags --depth=1 origin" in cpu_step
    assert "ppu_image_stack.py capture" in cpu_step
    assert "requirements/build.txt || true" not in cpu_step
    assert "/tmp/vllm-src/requirements/build/cuda.txt" not in cpu_step
    assert (
        'python3 -m pip install -q --index-url "${SAIL_PIP_INDEX_URL}" -r requirements/build.txt'
        in cpu_step
    )
    assert "cpu-bisect-probe" in cpu_step
    pip_log = tmp_path / "pip-calls.log"
    fake_cpu_py = tmp_path / "fake-cpu-py.sh"
    _write_executable(
        fake_cpu_py,
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
  {sys.executable} - "$@" <<'PY'
import pathlib, sys
args = sys.argv[1:]
for idx, tok in enumerate(args):
    if tok == "-r" and idx + 1 < len(args):
        content = pathlib.Path(args[idx + 1]).read_text(encoding="utf-8")
        if "torch==" in content or "broken-cuda-dep==" in content:
            sys.stderr.write("ERROR: Cannot install requirements due to conflicting dependencies: ResolutionImpossible\\n")
            raise SystemExit(1)
PY
  printf '%s\\n' "$*" >> "{pip_log}"
  exit 0
fi
exec {sys.executable} -S "$@"
""",
    )

    stub_cpu_calls: list[str] = []

    def _stub_cpu_check(**kwargs):
        stub_cpu_calls.append(kwargs["target_sha"])
        marker = (Path(kwargs["vllm_src"]) / "marker.txt").read_text(encoding="utf-8")
        out = Path(kwargs["output_json"])
        out.parent.mkdir(parents=True, exist_ok=True)
        ok = marker.strip() == "OK"
        out.write_text(
            json.dumps(
                {
                    "status": "pass" if ok else "fail",
                    "stage": "none" if ok else "plugin_registration",
                    "target_signature": "none" if ok else "CustomOp.register_oot",
                    "is_public_plugin_interface": not ok,
                }
            ),
            encoding="utf-8",
        )
        return 0 if ok else 1

    monkeypatch.setattr(post_merge, "run_sdk_cpu_fast_check", _stub_cpu_check)

    run_probe = partial(
        post_merge.run_cpu_bisect_probe,
        vllm_repo=cpu_repo,
        sail_root=REPO_ROOT,
        verified_pin=cpu_pin,
        pip_index_url="https://mirrors.example/simple",
        python_exe=str(fake_cpu_py),
    )

    def _cpu_probe(sha: str) -> post_merge.ProbeOutcome:
        pjson = tmp_path / f"cpu-probe-{sha[:8]}.json"
        rc = run_probe(candidate_sha=sha, output_json=pjson)
        data = _read_json(pjson)
        return (
            _probe_outcome(data)
            if rc in (0, 1, 2)
            else post_merge.ProbeOutcome(status="fail")
        )

    commits_cpu = post_merge.resolve_complete_first_parent_range(
        cpu_repo, last_green_sha=cpu_g, red_sha=cpu_r
    )
    res_cpu = post_merge.bisect_first_failing_sha(
        last_green_sha=cpu_g,
        red_sha=cpu_r,
        commits=commits_cpu,
        probe_fn=_cpu_probe,
        verify_baseline_first=True,
    )
    assert res_cpu["bisect_status"] == "converged"
    assert res_cpu["first_failing_sha"] == cpu_b1
    assert res_cpu["last_good_sha"] == cpu_g
    pip_log_text = pip_log.read_text(encoding="utf-8")
    assert "requirements/build/cuda.txt" in pip_log_text
    assert "--force-reinstall" in pip_log_text
    assert _git(cpu_repo, "status", "--porcelain") == ""

    # Counterexample: non-torch unsatisfied build dependency in cuda.txt must fail closed without calling cpu check.
    cpu_bad_dep = _commit_cpu(
        cpu_repo,
        "torch==2.13\n",
        oot_ok=True,
        msg="bad-cuda-dep",
        extra_cuda_req="broken-cuda-dep==0.0.1\n",
    )
    stub_calls_before = len(stub_cpu_calls)
    bad_dep_json = tmp_path / "cpu-bad-dep.json"
    bad_dep_rc = run_probe(candidate_sha=cpu_bad_dep, output_json=bad_dep_json)
    assert bad_dep_rc == 1
    bad_dep_data = _read_json(bad_dep_json)
    assert bad_dep_data["status"] == "fail"
    assert bad_dep_data["stage"] == "wheel_build"
    assert len(stub_cpu_calls) == stub_calls_before


def test_ppu_bisect_build_smoke_timeout_and_cleanup(
    tmp_path, monkeypatch, cpu_bisect_history, canary_jobs
):
    cpu_repo, cpu_pin, cpu_g, cpu_b1, cpu_r = cpu_bisect_history
    commits_cpu = post_merge.resolve_complete_first_parent_range(
        cpu_repo, last_green_sha=cpu_g, red_sha=cpu_r
    )
    wf_jobs = canary_jobs
    # 3. [P1 #2b] `ppu-probe-smoke` strips Torch before `cuda.txt`, builds Rust artifacts,
    #    passes real `ppu_wheel_manifest.py create`, cleans up containers on SIGTERM/SIGKILL timeouts,
    #    cleans up temp dirs, and catches missing vllm-rs.
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)
    assert post_merge.DEFAULT_PPU_SMOKE_TIMEOUT_SEC >= 3900

    ppu_steps = {s.get("id"): s for s in wf_jobs["ppu-probe-smoke"]["steps"]}
    assert "--tags" in ppu_steps["prepare-bisect"]["run"]
    assert "ppu-probe-bisect" in ppu_steps["bisect"]["with"]["command"]

    sail_stub = _make_sail_build_root(tmp_path, cpu_pin)
    _init_git_repo(sail_stub)
    _commit(sail_stub, "sail")

    sail_wheels_dir = _make_native_wheel_dir(tmp_path)
    runtime_calls = tmp_path / "runtime-calls.log"
    trap_ran = tmp_path / "trap-ran.marker"
    live_containers_dir = tmp_path / "live-containers"
    live_containers_dir.mkdir()
    _write_executable(
        sail_stub / "scripts/ci/ppu_runtime_container.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
container="vllm-sail-${{GITHUB_RUN_ID:-local}}-${{GITHUB_RUN_ATTEMPT:-1}}-$1"
cleanup() {{
  code=$?
  trap - EXIT
  set +e
  touch "{trap_ran}"
  docker stop --time=2 "$container" >/dev/null 2>&1 || true
  docker rm --force "$container" >/dev/null 2>&1 || true
  exit "$code"
}}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s %s\\n' "$1" "${{PPU_CI_EXPECTED_VLLM_COMMIT}}" >> "{runtime_calls}"
docker create --name "$container" dummy >"${{PPU_CI_ARTIFACT_DIR}}/container-id.txt"
docker start --attach "$container"
if [[ "${{PPU_CI_EXPECTED_VLLM_COMMIT}}" == "{cpu_g}" ]]; then
  exit 0
fi
exit 1
""",
    )

    docker_calls = tmp_path / "docker-calls.log"
    fake_docker = tmp_path / "bin" / "docker"
    fake_docker.parent.mkdir(parents=True)
    _write_executable(
        fake_docker,
        f"""#!/usr/bin/env python3
import os, signal, sys, time, zipfile
from pathlib import Path
args = sys.argv[1:]
sub = args[0]
live_dir = Path("{live_containers_dir}")
with open("{docker_calls}", "a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\\n")

if sub in ("stop", "rm"):
    target = args[-1]
    for marker in list(live_dir.iterdir()):
        if marker.name == target or marker.read_text(encoding="utf-8").strip() == target:
            marker.unlink(missing_ok=True)
    raise SystemExit(0)

if sub == "create":
    idx = args.index("--name")
    name = args[idx + 1]
    cid = f"cid-{{name}}"
    (live_dir / name).write_text(cid + "\\n", encoding="utf-8")
    print(cid)
    raise SystemExit(0)

if sub == "start":
    target = args[-1]
    hang_mode = os.environ.get("TEST_RUNTIME_HANG_MODE", "none")
    if hang_mode == "sigterm":
        time.sleep(30)
    elif hang_mode == "sigkill_only":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if not (live_dir / target).exists():
                raise SystemExit(0)
            time.sleep(0.05)
    raise SystemExit(0)

assert sub == "run", args
assert "--runtime=runc" in args, args
assert "NVIDIA_VISIBLE_DEVICES=void" in args, args
script = args[-1]
assert "tools/build_rust.py --release" in script, script
assert "requirements/build/cuda.txt" in script, script
assert script.index("tools/use_existing_torch.py") < script.index("requirements/build/cuda.txt"), script
assert "use_existing_torch.py >/dev/null 2>&1 || true" not in script, script
out_mount = next(a for a in args if a.endswith(":/out"))
out_dir = Path(out_mount[:-5])
out_dir.mkdir(parents=True, exist_ok=True)
omit_rs = os.environ.get("TEST_OMIT_VLLM_RS") == "1"
with zipfile.ZipFile(out_dir / "vllm-0.1.0-cp312-cp312-linux_x86_64.whl", "w") as zf:
    zf.writestr("vllm-0.1.0.dist-info/METADATA", "Metadata-Version: 2.1\\nName: vllm\\nVersion: 0.1.0\\n")
    if not omit_rs:
        zf.writestr("vllm/vllm-rs", b"rustbin")
""",
    )
    monkeypatch.setenv("PATH", f"{fake_docker.parent}:{os.environ['PATH']}")

    bisect_work = tmp_path / "bisect-work"
    bisect_work.mkdir()

    run_probe = partial(
        post_merge.run_ppu_bisect_probe,
        vllm_repo=cpu_repo,
        sail_root=sail_stub,
        sail_wheels_dir=sail_wheels_dir,
        bisect_dir=bisect_work,
        build_image="download.t-head.cn/docker_release/pytorch@sha256:" + "a" * 64,
        verified_pin=cpu_pin,
        python_exe=sys.executable,
    )

    def _ppu_probe(sha: str) -> post_merge.ProbeOutcome:
        pjson = tmp_path / f"ppu-probe-{sha[:8]}.json"
        run_probe(candidate_sha=sha, output_json=pjson)
        data = _read_json(pjson)
        return _probe_outcome(data)

    res_ppu = post_merge.bisect_first_failing_sha(
        last_green_sha=cpu_g,
        red_sha=cpu_r,
        commits=commits_cpu,
        probe_fn=_ppu_probe,
        verify_baseline_first=True,
    )
    assert res_ppu["bisect_status"] == "converged"
    assert res_ppu["first_failing_sha"] == cpu_b1
    assert res_ppu["last_good_sha"] == cpu_g
    assert list(live_containers_dir.iterdir()) == []
    # Temp wheels.*/art.* dirs must be cleaned up on both pass and fail.
    assert not list(bisect_work.glob("wheels.*"))
    assert not list(bisect_work.glob("art.*"))

    # Timeout counterexample 1: SIGTERM runs bash cleanup trap and cleans container.
    trap_ran.unlink(missing_ok=True)
    monkeypatch.setenv("TEST_RUNTIME_HANG_MODE", "sigterm")
    to_sigterm_json = tmp_path / "ppu-probe-timeout-sigterm.json"
    to_sigterm_rc = run_probe(
        candidate_sha=cpu_g,
        output_json=to_sigterm_json,
        smoke_timeout_sec=0.3,
        terminate_grace_sec=2.0,
    )
    assert to_sigterm_rc == 2
    assert _read_json(to_sigterm_json) == {
        "is_public_plugin_interface": False,
        "stage": "ppu_probe_smoke",
        "status": "infra_error",
        "target_signature": "Qwen/Qwen3.8-27B",
    }
    assert trap_ran.is_file()
    assert list(live_containers_dir.iterdir()) == []
    assert not list(bisect_work.glob("wheels.*"))
    assert not list(bisect_work.glob("art.*"))

    # Timeout counterexample 2: child ignoring SIGTERM falls back to explicit docker stop/rm.
    monkeypatch.setenv("TEST_RUNTIME_HANG_MODE", "sigkill_only")
    to_force_json = tmp_path / "ppu-probe-timeout-force.json"
    to_force_rc = run_probe(
        candidate_sha=cpu_g,
        output_json=to_force_json,
        smoke_timeout_sec=0.2,
        terminate_grace_sec=0.2,
    )
    assert to_force_rc == 2
    assert list(live_containers_dir.iterdir()) == []
    assert "rm --force vllm-sail-local-1-recipe-sanity" in docker_calls.read_text(
        encoding="utf-8"
    )
    assert not list(bisect_work.glob("wheels.*"))
    assert not list(bisect_work.glob("art.*"))
    monkeypatch.delenv("TEST_RUNTIME_HANG_MODE", raising=False)

    # Negative control: missing vllm/vllm-rs fails cleanly as wheel_build without crashing.
    monkeypatch.setenv("TEST_OMIT_VLLM_RS", "1")
    neg_json = tmp_path / "ppu-probe-neg.json"
    neg_rc = run_probe(candidate_sha=cpu_g, output_json=neg_json)
    assert neg_rc == 1
    neg_data = _read_json(neg_json)
    assert neg_data["status"] == "fail"
    assert neg_data["stage"] == "wheel_build"
    assert not list(bisect_work.glob("wheels.*"))
    assert not list(bisect_work.glob("art.*"))


@pytest.fixture(scope="module")
def fetched_bisect_repo(tmp_path_factory, mock_upstream_template):
    source, shas = mock_upstream_template
    repo = shutil.copytree(source, tmp_path_factory.mktemp("fetched") / "repo")
    candidate = shas["good"]
    # The pod receives a fetched git database, not a checked-out worktree.
    for path in repo.iterdir():
        if path.name != ".git":
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    return repo, candidate


@pytest.mark.parametrize(
    "case,rc,status,stage",
    [
        ("pass", 0, "pass", "ppu_probe_smoke"),
        ("smoke-fail", 1, "fail", "ppu_probe_smoke"),
        ("build-fail", 1, "fail", "wheel_build"),
        ("build-timeout", 2, "infra_error", "wheel_build"),
        ("smoke-timeout", 2, "infra_error", "ppu_probe_smoke"),
        ("smoke-sigterm", 143, "infra_error", "ppu_probe_smoke"),
    ],
)
def test_ppu_bisect_probe_in_container(
    tmp_path, monkeypatch, fetched_bisect_repo, case, rc, status, stage
):
    import signal

    from tests.ut.test_ppu_wheel_manifest import make_native_source, make_wheels

    repo, candidate = fetched_bisect_repo
    sail = make_native_source(
        tmp_path / "staged-sail"
    )  # no .git: use runner-verified SHA
    ci = sail / "scripts/ci"
    (sail / "tests/ppu/policy").mkdir(parents=True)
    (sail / "recipes/models").mkdir(parents=True)
    (sail / "recipes/models/probe.yaml").write_text("schema: 1\n")
    shutil.copy2(REPO_ROOT / "scripts/ci/ppu_recipe.py", ci)
    shutil.copy2(REPO_ROOT / "scripts/ci/ppu_wheel_manifest.py", ci)
    donor = tmp_path / "donor"
    donor.mkdir()
    built = make_wheels(donor)
    work = tmp_path / "bisect"
    work.mkdir()
    output = tmp_path / "probe-result.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    # Refuse online/container tools. Stand in only for pip/venv and the GPU
    # workload; run the actual checkout, manifest, process groups and finalizer.
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "envsetup.sh").write_text(
        ': > "$SDK_SETUP_CALLED"\nexport TEST_SDK_READY=1\n'
    )
    for tool in ("docker", "curl", "rustup"):
        exe = shim / tool
        _write_executable(exe, '#!/bin/sh\ntouch "$FORBIDDEN"\nexit 90\n')
    _write_executable(
        shim / "python3",
        """#!/bin/bash
set -eu
case "$1 $2" in
  "$SAIL_ROOT/scripts/ci/ppu_image_stack.py capture")
    test "$3:$4" = "--sdk:$PPU_SDK"
    test "$5:$6" = "--output:$BUILD_WORK/image-stack.json"
    test "$7:$8" = "--constraints:$PIP_CONSTRAINT"
    printf '{}\\n' > "$BUILD_WORK/image-stack.json"
    : > "$PIP_CONSTRAINT" ;;
  '-m venv') mkdir -p "$VIRTUAL_ENV/bin" ;;
  '-m pip')
    test "$TEST_SDK_READY" = 1
    test -f "$PIP_CONSTRAINT"
    test "$(git rev-parse HEAD)" = "$CANDIDATE_SHA"
    test "$PWD" = "$BUILD_WORK/src"
    if [[ "$3" == wheel ]]; then
      case "$CASE" in
        build-timeout) wait-for-signal ;;
        build-fail) exit 1 ;;
      esac
      cp "$BUILT" "$OUT_DIR/"
    fi ;;
  *) exit 91 ;;
esac
""",
    )
    (ci / "ppu_e2e_recipe_sanity.sh").write_text("""set -eu
test "$PPU_CI_SOURCE_ROOT" = "$SAIL"
test "$EXPECTED_SAIL_COMMIT" = "$PPU_RECIPE_SOURCE_SHA"
test "$EXPECTED_VLLM_COMMIT" = "$VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT"
test "$EXPECTED_SAIL_COMMIT" = "$PPU_CI_SOURCE_SHA"
test "$REQUIRE_PR_ARTIFACT:$PPU_CI_DEVICE_COUNT:$PPU_CI_RECIPE_HARDWARE" = false:1:zhenwu_m890
test "$MODEL_ID:$TIER" = Qwen/Qwen3.8-27B:fast_sanity
test "$RECIPE_PATH" = recipes/models/Qwen/Qwen3.8-27B.yaml
test "$POLICY_PATH" = tests/ppu/policy/probes/qwen3.8-27b-tp1.yaml
test "$CUDA_VISIBLE_DEVICES:$NVIDIA_VISIBLE_DEVICES" = 3:void
test "$HF_HOME:$DG_JIT_CACHE_DIR:$DG_CACHE_DIR" = hf:dg:dg
test -d "$RESULTS_DIR"
cp "$WHEELS_DIR/wheel-manifest.json" "$MANIFEST_COPY"
case "$CASE" in smoke-sigterm|smoke-timeout) wait-for-signal ;; smoke-fail) exit 1 ;; esac
""")
    _write_executable(
        shim / "wait-for-signal",
        f'#!{sys.executable}\nimport signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint("ready", flush=True)\ntime.sleep(20)\n',
    )
    for key, value in {
        "CASE": case,
        "BUILT": str(built),
        "SAIL": str(sail),
        "MANIFEST_COPY": str(tmp_path / "manifest"),
        "SDK_SETUP_CALLED": str(tmp_path / "sdk-setup-called"),
        "PATH": f"{shim}:{os.environ['PATH']}",
        "FORBIDDEN": str(tmp_path / "forbidden-tool"),
        "PPU_CI_SOURCE_SHA": _sha(42),
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_HOME": "hf",
        "DG_JIT_CACHE_DIR": "dg",
        "DG_CACHE_DIR": "dg",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    }.items():
        monkeypatch.setenv(key, value)
    interrupted = "timeout" in case or "sigterm" in case
    real_popen, real_killpg = subprocess.Popen, os.killpg
    killed = []
    process_output = []

    def popen(args, *a, **kw):
        build = args[0] == "bash" and args[1] == "-ceu"
        if build:
            assert "/usr/local/PPU_SDK/envsetup.sh" in args[2]
            args = [
                *args[:2],
                args[2].replace("/usr/local/PPU_SDK", str(sdk)),
                *args[3:],
            ]
        proc = real_popen(args, *a, **kw)
        if args[0] != "bash":
            return proc
        assert kw["start_new_session"] is True
        communicate = proc.communicate

        def capture_output(*args, **kwargs):
            output = communicate(*args, **kwargs)
            process_output.append(output)
            return output

        proc.communicate = capture_output
        if interrupted and build == case.startswith("build-"):
            # Do not race a wall clock: first wait until a TERM-resistant group
            # member is alive, then trigger the real timeout/cancellation path.
            original = proc.communicate

            def interrupt(*args, **kwargs):
                proc.communicate = original
                assert proc.stdout.readline() == "ready\n", original(timeout=5)
                if case.endswith("sigterm"):
                    signal.raise_signal(signal.SIGTERM)
                return original(timeout=0)

            proc.communicate = interrupt
        return proc

    def killpg(pid, sig):
        if sig:
            killed.append((pid, sig))
        real_killpg(pid, sig)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    args = dict(
        vllm_repo=repo,
        sail_root=sail,
        sail_wheels_dir=donor / "vllm_sail",
        bisect_dir=work,
        candidate_sha=candidate,
        verified_pin=VERIFIED_PIN,
        output_json=output,
    )
    with pytest.raises(ValueError, match="--build-image"):
        post_merge.run_ppu_bisect_probe(**args)
    assert (
        post_merge.run_ppu_bisect_probe(
            **args, in_container=True, terminate_grace_sec=0.1
        )
        == rc
    ), process_output
    assert _read_json(output) == {
        "status": status,
        "stage": stage,
        "is_public_plugin_interface": stage == "wheel_build",
        "target_signature": "VLLM_TARGET_DEVICE=empty"
        if stage == "wheel_build"
        else "Qwen/Qwen3.8-27B",
    }
    if stage != "wheel_build":
        assert _read_json(tmp_path / "manifest")["commits"] == {
            "vllm": candidate,
            "vllm-sail": _sha(42),
        }
    if interrupted:
        assert [sig for _, sig in killed] == [signal.SIGTERM, signal.SIGKILL]
        assert killed[0][0] == killed[1][0]
    assert list(work.iterdir()) == [work / "build-cache"]
    assert (tmp_path / "sdk-setup-called").is_file()
    assert not (tmp_path / "forbidden-tool").exists()


def _canary_runtime(tmp_path, steps, run_id="100"):
    workspace = tmp_path / "workspace"
    runner_temp = tmp_path / "runner-temp"
    workspace.mkdir()
    runner_temp.mkdir()
    output = tmp_path / "runtime.out"
    env = {
        **os.environ,
        "GITHUB_RUN_ID": run_id,
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_WORKSPACE": str(workspace),
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", steps["runtime"]["run"]],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    paths = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert set(result.stdout.splitlines()) == {
        f"::add-mask::{paths[k]}"
        for k in ("art_nonce", "bisect_art_nonce", "log_dir", "bisect_log_dir")
    }
    assert (
        paths["log_dir"] != paths["bisect_log_dir"]
        and paths["art_nonce"] != paths["bisect_art_nonce"]
    )
    for k in ("log_dir", "bisect_log_dir"):
        assert Path(paths[k]).stat().st_mode & 0o777 == 0o700
    for k, expr in steps["cleanup"]["env"].items():
        if expr.startswith("${{ steps.runtime.outputs."):
            env[k] = paths[
                expr.removeprefix("${{ steps.runtime.outputs.").removesuffix(" }}")
            ]
    env.setdefault("RUNTIME_OUTCOME", "success")
    env.setdefault("SMOKE_OUTCOME", "skipped")
    env.setdefault("SMOKE_JOB_NAME", "")
    env.setdefault("BISECT_OUTCOME", "skipped")
    env.setdefault("BISECT_JOB_NAME", "")
    return paths, env


@pytest.mark.parametrize(
    "invalid", ["", "SOURCE_REL", "ARTIFACT_DIR", "other-run", "rm"]
)
def test_ppu_probe_cleanup_is_scoped_and_fails_closed(tmp_path, invalid, canary_jobs):
    job = canary_jobs["ppu-probe-smoke"]
    steps = {s.get("id"): s for s in job["steps"]}
    cleanup = steps["cleanup"]["run"]
    assert "docker" not in cleanup
    assert r"^\.ppu-[a-z0-9-]+-[0-9]+-[0-9]+$" in cleanup
    paths, env = _canary_runtime(tmp_path, steps)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep").touch()
    for k in ("source", "trusted", "upstream"):
        Path(paths[k]).mkdir(mode=0o500)
    Path(paths["cursor"]).symlink_to(foreign, target_is_directory=True)
    if invalid == "rm":
        stub = tmp_path / "rm"
        _write_executable(
            stub, "#!/bin/sh\nexit 0\n"
        )  # success without removing anything
        env["PATH"] = f"{tmp_path}:{env['PATH']}"
    elif invalid == "other-run":
        sibling = Path(env["GITHUB_WORKSPACE"]) / ".ppu-probe-wheels-101-1"
        sibling.mkdir()
        env["SOURCE_REL"] = sibling.name
    elif invalid:
        env[invalid] = "../foreign" if invalid == "SOURCE_REL" else str(foreign)
    rc = subprocess.run(["bash", "-eu", "-c", cleanup], env=env).returncode
    assert rc == (1 if invalid else 0)
    assert (foreign / "keep").is_file()
    if invalid == "other-run":
        assert sibling.is_dir()
    if not invalid:
        assert list(Path(env["GITHUB_WORKSPACE"]).iterdir()) == []
        assert list(Path(env["RUNNER_TEMP"]).iterdir()) == []


@pytest.mark.parametrize(
    "target,last_green,fallback,can_bisect",
    [
        (VERIFIED_PIN, "", "", "false"),
        (_sha(7), _sha(7), "", "false"),
        (_sha(7), _sha(6), "", "true"),
        (_sha(7), "", _sha(6), "true"),
        ("not-a-sha", "", "", None),
    ],
)
def test_canary_probe_resolves_immutable_targets(
    tmp_path, target, last_green, fallback, can_bisect, canary_jobs
):
    job = canary_jobs["ppu-probe-smoke"]
    command = next(s["run"] for s in job["steps"] if s.get("id") == "upstream")
    out = tmp_path / "out"
    proc = subprocess.run(
        ["bash", "-eu", "-c", command],
        env={
            **os.environ,
            "SOURCE_DIR": str(REPO_ROOT),
            "GITHUB_OUTPUT": str(out),
            "VERIFIED_PIN": _sha(8),
            "TARGET_SHA": target,
            "LAST_GREEN_SHA": last_green,
            "FALLBACK_GREEN_SHAS": fallback,
        },
    )
    if can_bisect is None:
        assert proc.returncode != 0 and not out.exists()
        return
    assert proc.returncode == 0
    assert dict(line.split("=", 1) for line in out.read_text().splitlines()) == {
        "expected": target,
        "candidate": "" if target == VERIFIED_PIN else target,
        "verified": VERIFIED_PIN,
        "control_sha": last_green or _sha(8),
        "can_bisect": can_bisect,
    }


def test_host_ppu_probe_signal_exit_verifies_container_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy host callers still reclaim only their own containers after a signal."""

    cpu_repo = _init_git_repo(tmp_path / "cpu-vllm")
    (cpu_repo / "requirements" / "build").mkdir(parents=True, exist_ok=True)
    (cpu_repo / "tools").mkdir(parents=True, exist_ok=True)
    (cpu_repo / "requirements" / "common.txt").write_text("wheel\n", encoding="utf-8")
    (cpu_repo / "requirements" / "build" / "cuda.txt").write_text(
        "ninja\n", encoding="utf-8"
    )
    (cpu_repo / "tools" / "use_existing_torch.py").write_text(
        "pass\n", encoding="utf-8"
    )
    pin_sha = _commit(cpu_repo, "pin")

    sail_stub = _make_sail_build_root(tmp_path, pin_sha)
    # Stub launcher records genuine container & CID to host ledger, optionally tampers
    # writable PPU_CI_ARTIFACT_DIR/container-id.txt, then exits 137 via docker start.
    _write_executable(
        sail_stub / "scripts/ci/ppu_runtime_container.sh",
        """#!/usr/bin/env bash
set -euo pipefail
run_id_tag="${GITHUB_RUN_ID:-local}"
run_attempt_tag="${GITHUB_RUN_ATTEMPT:-1}"
container="vllm-sail-${run_id_tag}-${run_attempt_tag}-$1"
if [[ -n "${PPU_CI_OWNED_CONTAINERS_FILE:-}" && ! -L "${PPU_CI_OWNED_CONTAINERS_FILE}" ]]; then
  (umask 077; printf '%s\\n' "${container}" >>"${PPU_CI_OWNED_CONTAINERS_FILE}") || true
fi
docker create --name "${container}" \\
  --label "io.vllm-sail.managed=true" \\
  --label "io.vllm-sail.run-id=${run_id_tag}" \\
  --label "io.vllm-sail.run-attempt=${run_attempt_tag}" \\
  --label "io.vllm-sail.mode=$1" \\
  dummy >"${PPU_CI_ARTIFACT_DIR}/container-id.txt"
if [[ -n "${PPU_CI_OWNED_CONTAINERS_FILE:-}" && ! -L "${PPU_CI_OWNED_CONTAINERS_FILE}" ]]; then
  cid="$(tr -d '[:space:]' < "${PPU_CI_ARTIFACT_DIR}/container-id.txt" 2>/dev/null || true)"
  [[ -n "${cid}" ]] && (umask 077; printf '%s\\n' "${cid}" >>"${PPU_CI_OWNED_CONTAINERS_FILE}") || true
fi
if [[ -n "${TEST_TAMPER_CID:-}" ]]; then
  printf '%s\\n' "${TEST_TAMPER_CID}" >"${PPU_CI_ARTIFACT_DIR}/container-id.txt"
fi
docker start --attach "${container}"
""",
    )
    _init_git_repo(sail_stub)
    _commit(sail_stub, "sail")

    sail_wheels_dir = _make_native_wheel_dir(tmp_path)

    live_containers_dir = tmp_path / "live-containers"
    live_containers_dir.mkdir()
    docker_calls = tmp_path / "docker-calls.log"
    real_docker = tmp_path / "bin" / "docker"
    real_docker.parent.mkdir(parents=True)
    _write_executable(
        real_docker,
        f"""#!/usr/bin/env python3
import hashlib, json, os, re, sys, zipfile
from pathlib import Path

args = sys.argv[1:]
sub = args[0]
live_dir = Path("{live_containers_dir}")
with open("{docker_calls}", "a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\\n")

def _load_all():
    out = []
    for p in sorted(live_dir.iterdir()):
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8").strip()
        try:
            doc = json.loads(raw)
        except ValueError:
            doc = {{"name": p.name, "cid": raw, "labels": {{}}}}
        out.append((p, doc))
    return out

def _find_by_target(target):
    return [
        (p, doc)
        for p, doc in _load_all()
        if p.name == target or doc.get("name") == target or doc.get("cid") == target
    ]

if sub == "stop":
    target = args[-1]
    hits = _find_by_target(target)
    if not hits:
        print(f"Error response from daemon: No such container: {{target}}", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(0)

if sub == "rm":
    target = args[-1]
    hits = _find_by_target(target)
    if not hits:
        print(f"Error response from daemon: No such container: {{target}}", file=sys.stderr)
        raise SystemExit(1)
    for p, _ in hits:
        p.unlink(missing_ok=True)
    raise SystemExit(0)

if sub == "ps":
    filters = []
    idx = 1
    while idx < len(args):
        if args[idx] == "--filter" and idx + 1 < len(args):
            filters.append(args[idx + 1])
            idx += 2
        elif args[idx].startswith("--filter="):
            filters.append(args[idx].split("=", 1)[1])
            idx += 1
        else:
            idx += 1
    for _, doc in _load_all():
        ok = True
        for flt in filters:
            if flt.startswith("label="):
                k, _, v = flt[len("label="):].partition("=")
                if doc.get("labels", {{}}).get(k) != v:
                    ok = False
                    break
            elif flt.startswith("name="):
                if not re.search(flt[len("name="):], "/" + doc.get("name", "")):
                    ok = False
                    break
        if ok:
            print(doc["cid"])
    raise SystemExit(0)

if sub == "inspect":
    target = args[-1]
    hits = _find_by_target(target)
    if not hits:
        print(f"Error: No such object: {{target}}", file=sys.stderr)
        raise SystemExit(1)
    _, doc = hits[0]
    labels = doc.get("labels", {{}})
    if "{{.Id}}" in " ".join(args) or ".Id" in " ".join(args):
        print(doc["cid"])
    else:
        print(f"{{labels.get('io.vllm-sail.run-id', '')}}:{{labels.get('io.vllm-sail.run-attempt', '')}}:/{{doc.get('name', '')}}")
    raise SystemExit(0)

if sub == "create":
    name = args[args.index("--name") + 1]
    labels = {{}}
    i = 1
    while i < len(args):
        if args[i] == "--label" and i + 1 < len(args):
            k, _, v = args[i + 1].partition("=")
            labels[k] = v
            i += 2
        else:
            i += 1
    cid = hashlib.sha256(name.encode("utf-8")).hexdigest()
    (live_dir / name).write_text(json.dumps({{"name": name, "cid": cid, "labels": labels}}), encoding="utf-8")
    print(cid)
    raise SystemExit(0)

if sub == "start":
    raise SystemExit(137)

assert sub == "run", args
out_mount = next(a for a in args if a.endswith(":/out"))
out_dir = Path(out_mount[:-5])
out_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out_dir / "vllm-0.1.0-cp312-cp312-linux_x86_64.whl", "w") as zf:
    zf.writestr("vllm-0.1.0.dist-info/METADATA", "Metadata-Version: 2.1\\nName: vllm\\nVersion: 0.1.0\\n")
    zf.writestr("vllm/vllm-rs", b"rustbin")
""",
    )

    def _seed(name: str, cid: str, labels: dict[str, str]) -> None:
        (live_containers_dir / name).write_text(
            json.dumps({"name": name, "cid": cid, "labels": labels}), encoding="utf-8"
        )

    foreign_cid = "deadbeef" * 8
    other_run_cid = "1111" * 16
    _seed("monitoring-agent", foreign_cid, {})
    _seed(
        "vllm-sail-otherrun-1-recipe-sanity",
        other_run_cid,
        {
            "io.vllm-sail.managed": "true",
            "io.vllm-sail.run-id": "otherrun",
            "io.vllm-sail.run-attempt": "1",
        },
    )

    # Subcase 1: Tampered /artifacts/container-id.txt on 137 exit must be inspected & rejected.
    monkeypatch.setenv("PATH", f"{real_docker.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_RUN_ID", "374001")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("TEST_TAMPER_CID", foreign_cid)
    ledger_1 = tmp_path / "ledger-1.txt"
    ledger_1.write_text("", encoding="utf-8")
    monkeypatch.setenv("PPU_CI_OWNED_CONTAINERS_FILE", str(ledger_1))
    bisect_1 = tmp_path / "bisect-1"
    bisect_1.mkdir()
    calls_before_1 = docker_calls.stat().st_size if docker_calls.exists() else 0
    rc_1 = post_merge.run_ppu_bisect_probe(
        vllm_repo=cpu_repo,
        sail_root=sail_stub,
        sail_wheels_dir=sail_wheels_dir,
        bisect_dir=bisect_1,
        candidate_sha=pin_sha,
        build_image="download.t-head.cn/docker_release/pytorch@sha256:" + "a" * 64,
        verified_pin=pin_sha,
        output_json=tmp_path / "probe-1.json",
        python_exe=sys.executable,
    )
    assert rc_1 == 2
    calls_1 = docker_calls.read_text(encoding="utf-8")[calls_before_1:].splitlines()
    assert any(line.startswith("inspect ") and foreign_cid in line for line in calls_1)
    assert not any(
        line.startswith(("stop ", "rm ")) and foreign_cid in line for line in calls_1
    )
    assert (live_containers_dir / "monitoring-agent").is_file()
    assert (live_containers_dir / "vllm-sail-otherrun-1-recipe-sanity").is_file()
    assert not (live_containers_dir / "vllm-sail-374001-1-recipe-sanity").exists()

    # Subcase 2: Legitimate own 64-hex CID on 137 exit is inspected, verified, and removed.
    monkeypatch.delenv("TEST_TAMPER_CID", raising=False)
    ledger_2 = tmp_path / "ledger-2.txt"
    ledger_2.write_text("", encoding="utf-8")
    monkeypatch.setenv("PPU_CI_OWNED_CONTAINERS_FILE", str(ledger_2))
    bisect_2 = tmp_path / "bisect-2"
    bisect_2.mkdir()
    calls_before_2 = docker_calls.stat().st_size
    rc_2 = post_merge.run_ppu_bisect_probe(
        vllm_repo=cpu_repo,
        sail_root=sail_stub,
        sail_wheels_dir=sail_wheels_dir,
        bisect_dir=bisect_2,
        candidate_sha=pin_sha,
        build_image="download.t-head.cn/docker_release/pytorch@sha256:" + "a" * 64,
        verified_pin=pin_sha,
        output_json=tmp_path / "probe-2.json",
        python_exe=sys.executable,
    )
    assert rc_2 == 2
    calls_2 = docker_calls.read_text(encoding="utf-8")[calls_before_2:].splitlines()
    own_cid_2 = hashlib.sha256(b"vllm-sail-374001-1-recipe-sanity").hexdigest()
    assert any(line.startswith("inspect ") and own_cid_2 in line for line in calls_2)
    assert any(line.startswith("rm --force ") and own_cid_2 in line for line in calls_2)
    assert not (live_containers_dir / "vllm-sail-374001-1-recipe-sanity").exists()


def _run_smoke_case(
    tmp_path,
    ppu_steps,
    cleanup_step,
    publish_step,
    fail_gate_step,
    label,
    *,
    run_id,
    smoke_fail,
    cleanup_fail,
):
    case_dir = tmp_path / label
    case_dir.mkdir()
    paths, job_env = _canary_runtime(case_dir, ppu_steps, run_id)
    # Simulate the worker's exit at the action boundary; run the actual
    # workflow command, cleanup, resolver, publisher, and final gate.
    entrypoint = Path(paths["trusted"]) / "scripts/ci/ppu_k8s_pod_entrypoint.sh"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text('test "$1" = recipe-sanity || exit 2\nexit "$SMOKE_RC"\n')
    job_env.update(
        SOURCE_DIR=job_env["GITHUB_WORKSPACE"],
        SAIL_K8S_TRUSTED_REL=paths["trusted_rel"],
        SMOKE_RC=str(int(smoke_fail)),
    )
    smoke_proc = subprocess.run(
        ["bash", "-eu", "-c", ppu_steps["smoke"]["with"]["command"]], env=job_env
    )
    smoke_job_name = f"ppu-vllm-project-{run_id}-2-probe-smoke-abc123"
    job_log_dir = Path(paths["log_dir"]) / smoke_job_name
    job_log_dir.mkdir(parents=True, exist_ok=True)
    (job_log_dir / "cleanup.log").write_text(
        f"Cleanup complete: {smoke_job_name}\n", encoding="utf-8"
    )
    art_dir = Path(paths["artifacts"])
    (art_dir / "results").mkdir(parents=True, exist_ok=True)
    (art_dir / "results" / "summary.json").write_text(
        json.dumps({"status": "fail" if smoke_fail else "pass"}),
        encoding="utf-8",
    )
    cls_out = case_dir / "classify.out"
    subprocess.run(
        ["bash", "-eu", "-c", ppu_steps["classify_smoke"]["run"]],
        env={
            **job_env,
            "PPU_CI_SOURCE_DIR": str(REPO_ROOT),
            "GITHUB_OUTPUT": str(cls_out),
            "RUNTIME_OUTCOME": "success",
            "TRUSTED_OUTCOME": "success",
            "IMAGE_OUTCOME": "success",
            "SMOKE_STEP_OUTCOME": "success"
            if smoke_proc.returncode == 0
            else "failure",
            "SMOKE_JOB_STATUS": "succeeded" if smoke_proc.returncode == 0 else "failed",
            "SMOKE_TASK_PODS": f"{smoke_job_name}-worker-0",
            "COLLECT_OUTCOME": "success",
            "ARTIFACT_DIR": str(art_dir),
        },
        check=True,
    )
    cls_outputs = dict(line.split("=", 1) for line in cls_out.read_text().splitlines())
    if cleanup_fail:
        stub = case_dir / "rm"
        _write_executable(stub, "#!/bin/sh\nexit 1\n")
        job_env["PATH"] = f"{case_dir}:{job_env['PATH']}"
    job_env.update(
        {
            "RUNTIME_OUTCOME": "success",
            "SMOKE_OUTCOME": "success" if smoke_proc.returncode == 0 else "failure",
            "SMOKE_JOB_NAME": smoke_job_name,
            "BISECT_OUTCOME": "skipped",
            "BISECT_JOB_NAME": "",
        }
    )
    cleanup_proc = subprocess.run(
        ["bash", "-eu", "-c", cleanup_step["run"]], env=job_env
    )

    smoke_outcome = cls_outputs["smoke_outcome"]
    cleanup_outcome = "success" if cleanup_proc.returncode == 0 else "failure"
    ppu_job_result = (
        "success"
        if (smoke_outcome == "success" and cleanup_outcome == "success")
        else "failure"
    )

    pub_stage = case_dir / "pub-stage"
    meta_dir = pub_stage / "post-merge-meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "cpu-result.json").write_text(
        json.dumps({"status": "pass", "stage": "none"}), encoding="utf-8"
    )
    pub_out = case_dir / "pub.out"
    pub_summary = case_dir / "step-summary.md"
    pub_out.write_text("", encoding="utf-8")
    pub_summary.write_text("", encoding="utf-8")

    pub_script = publish_step["run"].replace(
        "/tmp/post-merge-", f"{pub_stage}/post-merge-"
    )
    pub_env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        "GITHUB_SHA": "c" * 40,
        "GITHUB_OUTPUT": str(pub_out),
        "GITHUB_STEP_SUMMARY": str(pub_summary),
        "VERIFIED_PIN": VERIFIED_PIN,
        "SELECTED_GEAR": "probe",
        "TARGET_SHA": "b" * 40,
        "RC_TAG": "",
        "RUN_CPU": "true",
        "RUN_PPU": "true",
        "PPU_SKIP_REASON": "none",
        "HAS_ROUTE_CURSOR": "false",
        "HAS_NEWER_EXTERNAL_CURSOR": "false",
        "BUILD_IMAGE": "",
        "ROUTE_RESULT": "success",
        "BUILD_RESULT": "success",
        "CPU_RESULT": "success",
        "PPU_JOB_RESULT": ppu_job_result,
        "PPU_SMOKE_RESULT": smoke_outcome,
        "PPU_CLEANUP_RESULT": cleanup_outcome,
        "RC_PIN_RESULT": "skipped",
        "RC_FAST_RESULT": "skipped",
        "RC_MODEL_RESULT": "skipped",
        "BUMP_RESULT": "skipped",
        "RUN_URL": "https://github.com/vllm-project/vllm-sail/actions/runs/999",
        "GITHUB_TOKEN": "dummy",
    }
    subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", pub_script],
        cwd=REPO_ROOT,
        env=pub_env,
        check=True,
        timeout=20,
    )
    pub_outputs = dict(
        line.split("=", 1) for line in pub_out.read_text(encoding="utf-8").splitlines()
    )
    final_proc = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", fail_gate_step["run"]],
        env={**os.environ, "FINAL_STATUS": pub_outputs["final_status"]},
        capture_output=True,
        text=True,
        timeout=20,
    )
    public_dir = pub_stage / "post-merge-public"
    return {
        "smoke_rc": smoke_proc.returncode,
        "cleanup_rc": cleanup_proc.returncode,
        "ppu_job_result": ppu_job_result,
        "final_gate_rc": final_proc.returncode,
        "final_status": pub_outputs["final_status"],
        "public_summary": _read_json(public_dir / "public-summary.json"),
        "cursor": _read_json(public_dir / "cursor.json"),
        "issue_payload": _read_json(public_dir / "issue-payload.json"),
    }


@pytest.fixture
def run_smoke_case(tmp_path, canary_jobs):
    """Use the workflow's actual steps and verify their output wiring before replay."""
    ppu_job = canary_jobs["ppu-probe-smoke"]
    publish_job = canary_jobs["publish-and-triage"]
    ppu_steps = {s.get("id") or s.get("name"): s for s in ppu_job["steps"]}
    cleanup_step = next(
        s
        for s in ppu_job["steps"]
        if s.get("name") == "Remove temporary runner directories"
    )
    assert ppu_steps["smoke"]["id"] == "smoke"
    assert ppu_steps["classify_smoke"]["id"] == "classify_smoke"
    assert cleanup_step.get("id") == "cleanup"
    assert (
        ppu_job["outputs"]["smoke_outcome"]
        == "${{ steps.classify_smoke.outputs.smoke_outcome }}"
    )
    assert ppu_job["outputs"]["cleanup_outcome"] == "${{ steps.cleanup.outcome }}"

    publish_step = next(s for s in publish_job["steps"] if s.get("id") == "publish")
    fail_gate_step = next(
        s
        for s in publish_job["steps"]
        if s.get("name")
        == "Fail workflow when compatibility regression or infra error occurred"
    )
    pub_env_cfg = publish_step["env"]
    assert pub_env_cfg["PPU_JOB_RESULT"] == "${{ needs.ppu-probe-smoke.result }}"
    assert (
        pub_env_cfg["PPU_SMOKE_RESULT"]
        == "${{ needs.ppu-probe-smoke.outputs.smoke_outcome || '' }}"
    )
    assert (
        pub_env_cfg["PPU_CLEANUP_RESULT"]
        == "${{ needs.ppu-probe-smoke.outputs.cleanup_outcome || '' }}"
    )
    assert '--ppu-job-result "${PPU_JOB_RESULT}"' in publish_step["run"]
    assert '--ppu-smoke-result "${PPU_SMOKE_RESULT}"' in publish_step["run"]
    assert '--ppu-cleanup-result "${PPU_CLEANUP_RESULT}"' in publish_step["run"]

    return partial(
        _run_smoke_case, tmp_path, ppu_steps, cleanup_step, publish_step, fail_gate_step
    )


def test_cleanup_failure_after_green_smoke_cannot_advance_cursor(run_smoke_case):
    target_sha, docs_sha = "b" * 40, "d" * 40
    # Case 1: Smoke passes, runner cleanup fails -> job remains red, infra_error, no compat failure / no SAIL issue.
    c1 = run_smoke_case(
        "smoke-pass-cleanup-fail", run_id="374501", smoke_fail=False, cleanup_fail=True
    )
    assert c1["smoke_rc"] == 0
    assert c1["cleanup_rc"] != 0
    assert c1["ppu_job_result"] == "failure"
    assert c1["final_gate_rc"] != 0
    assert c1["final_status"] == "infra_error"
    assert c1["public_summary"]["status"] == "infra_error"
    assert c1["public_summary"]["checks"]["cpu_fast_check"] == "pass"
    assert c1["public_summary"]["checks"]["ppu_smoke"] == "infra_error"
    assert c1["public_summary"]["triage"]["classification"] == "infra_error"
    assert c1["public_summary"]["triage"]["stage"] == "ppu_probe_cleanup"
    assert c1["public_summary"]["triage"]["bucket_key"] is None
    assert c1["public_summary"]["bisect"]["first_failing_sha"] is None
    assert c1["cursor"]["last_ppu_status"] == "pass"
    assert c1["cursor"]["last_ppu_tested_sha"] == VERIFIED_PIN
    assert c1["cursor"]["last_ppu_green_sha"] == VERIFIED_PIN
    assert c1["cursor"]["last_probe_record"]["ppu_status"] == "infra_error"
    assert c1["cursor"]["last_probe_record"]["last_ppu_result_status"] == "pass"
    assert c1["issue_payload"]["should_file_sail_issue"] is False
    assert c1["issue_payload"]["should_file_upstream_issue"] is False
    assert c1["issue_payload"]["title"] == ""

    # Downstream consumers on Case 1 cursor: re-polling target_sha cannot skip as already_tested,
    # real code diff from last_ppu_green_sha (VERIFIED_PIN) runs PPU, and pin bump returns None.
    repoll_target = post_merge.route_three_gears(
        ls_remote_data={"main_sha": target_sha, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="probe",
        cursor=c1["cursor"],
    )
    assert repoll_target["run_ppu"] is True
    assert repoll_target["ppu_skip_reason"] == "none"

    route_after_infra = post_merge.route_three_gears(
        ls_remote_data={"main_sha": docs_sha, "tags": {}},
        verified_pin=VERIFIED_PIN,
        release_baseline_tag="v0.33.0",
        requested_gear="probe",
        cursor=c1["cursor"],
        changed_paths_since_ppu=["vllm/v1/engine.py", "docs/readme.md"],
        changed_files_base_sha=c1["cursor"]["last_ppu_green_sha"],
    )
    assert route_after_infra["last_green_sha"] == VERIFIED_PIN
    assert route_after_infra["run_ppu"] is True
    assert route_after_infra["ppu_skip_reason"] == "none"
    assert (
        post_merge.select_pin_bump_candidate(
            c1["cursor"]["probe_history"], verified_pin=VERIFIED_PIN
        )
        is None
    )


def test_clean_smoke_can_promote_but_infra_rerun_revokes_green(run_smoke_case):
    target_sha = "b" * 40
    # Case 2: Smoke passes and cleanup succeeds -> pass, green cursor advances.
    c2 = run_smoke_case(
        "smoke-pass-cleanup-pass", run_id="374502", smoke_fail=False, cleanup_fail=False
    )
    assert c2["smoke_rc"] == 0
    assert c2["cleanup_rc"] == 0
    assert c2["final_gate_rc"] == 0
    assert c2["final_status"] == "pass"
    assert c2["public_summary"]["status"] == "pass"
    assert c2["public_summary"]["checks"]["cpu_fast_check"] == "pass"
    assert c2["public_summary"]["checks"]["ppu_smoke"] == "pass"
    assert c2["public_summary"]["triage"]["classification"] == "none"
    assert c2["cursor"]["last_ppu_status"] == "pass"
    assert c2["cursor"]["last_ppu_tested_sha"] == target_sha
    assert c2["cursor"]["last_ppu_green_sha"] == target_sha
    assert c2["issue_payload"]["should_file_sail_issue"] is False
    assert c2["issue_payload"]["should_file_upstream_issue"] is False
    assert (
        post_merge.select_pin_bump_candidate(
            c2["cursor"]["probe_history"], verified_pin=VERIFIED_PIN
        )
        == target_sha
    )

    forced_rerun_infra = post_merge.advance_cursor(
        c2["cursor"],
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=target_sha,
        status="infra_error",
        cpu_status="pass",
        ppu_status="infra_error",
    )
    assert forced_rerun_infra["last_ppu_status"] == "pass"
    assert forced_rerun_infra["last_ppu_green_sha"] == VERIFIED_PIN
    assert forced_rerun_infra["last_ppu_tested_sha"] == VERIFIED_PIN


def test_smoke_failure_keeps_compatibility_attribution(run_smoke_case):
    target_sha = "b" * 40
    # Case 3: Genuine smoke failure and cleanup succeeds -> preserves compatibility fail + SAIL issue.
    c3 = run_smoke_case(
        "smoke-fail-cleanup-pass", run_id="374503", smoke_fail=True, cleanup_fail=False
    )
    assert c3["smoke_rc"] != 0
    assert c3["cleanup_rc"] == 0
    assert c3["final_gate_rc"] != 0
    assert c3["final_status"] == "fail"
    assert c3["public_summary"]["status"] == "fail"
    assert c3["public_summary"]["checks"]["ppu_smoke"] == "fail"
    assert (
        c3["public_summary"]["triage"]["classification"] == "sail_internal_patch_drift"
    )
    assert c3["public_summary"]["triage"]["stage"] == "ppu_probe_smoke"
    assert c3["cursor"]["last_ppu_status"] == "fail"
    assert c3["cursor"]["last_ppu_tested_sha"] == target_sha
    assert c3["cursor"]["last_ppu_green_sha"] == VERIFIED_PIN
    assert c3["issue_payload"]["should_file_sail_issue"] is True
    assert c3["issue_payload"]["should_file_upstream_issue"] is False
    assert "ppu_probe_smoke" in c3["issue_payload"]["title"]

    # Case 3b: Both smoke and cleanup fail -> compatibility failure attribution still preserved!
    c3b = run_smoke_case(
        "smoke-fail-cleanup-fail", run_id="374504", smoke_fail=True, cleanup_fail=True
    )
    assert c3b["smoke_rc"] != 0 and c3b["cleanup_rc"] != 0
    assert c3b["final_status"] == "fail"
    assert c3b["public_summary"]["checks"]["ppu_smoke"] == "fail"
    assert c3b["cursor"]["last_ppu_status"] == "fail"
    assert c3b["issue_payload"]["should_file_sail_issue"] is True


def test_pre_smoke_infra_and_split_cpu_preservation():
    target_sha = "b" * 40
    # Edge cases: pre-smoke job failure & split-run deferred CPU preservation & forced green rerun infra_error.
    pre_smoke_fail = post_merge.evaluate_workflow_outcome(
        selected_gear="probe",
        target_sha=target_sha,
        run_cpu=True,
        run_ppu=True,
        ppu_skip_reason="none",
        build_result="success",
        cpu_result="success",
        ppu_job_result="failure",
        ppu_smoke_result="skipped",
        ppu_cleanup_result="success",
    )
    assert pre_smoke_fail == {
        "status": "infra_error",
        "cpu_status": "pass",
        "ppu_status": "infra_error",
        "ppu_skip_reason": "none",
        "failure_stage": "ppu_probe_smoke",
    }

    split_cpu_pass = post_merge.advance_cursor(
        None,
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=target_sha,
        status="deferred",
        cpu_status="pass",
        ppu_status="skipped",
        ppu_skip_reason="deferred_for_sail_pr_ci",
    )
    split_ppu_infra = post_merge.advance_cursor(
        split_cpu_pass,
        verified_pin=VERIFIED_PIN,
        selected_gear="probe",
        target_sha=target_sha,
        status="infra_error",
        cpu_status="not_run",
        ppu_status="infra_error",
    )
    assert split_ppu_infra["last_cpu_status"] == "pass"
    assert split_ppu_infra["last_cpu_green_sha"] == target_sha
    assert split_ppu_infra["last_ppu_status"] == "pass"
    assert split_ppu_infra["last_ppu_green_sha"] == VERIFIED_PIN
    assert split_ppu_infra["last_ppu_tested_sha"] == VERIFIED_PIN
    assert split_ppu_infra["probe_history"][0]["cpu_status"] == "pass"


def test_baseline_control_failure_downgrades_published_ppu_verdict(tmp_path):
    target_sha, sail_sha = "b" * 40, "c" * 40
    # PPU bisect hitting baseline_control_failed downgrades ppu_status to infra_error too.
    bisect_ctrl_dir = tmp_path / "bisect-ctrl-infra"
    bisect_ctrl_dir.mkdir()
    (bisect_ctrl_dir / "bisect-result.json").write_text(
        json.dumps(
            {
                "bisect_status": "baseline_control_failed",
                "stage": "ppu_probe_smoke",
                "target_signature": "runner_oom",
                "is_public_plugin_interface": False,
                "steps_executed": 1,
            }
        ),
        encoding="utf-8",
    )
    pub_bisect_ctrl = bisect_ctrl_dir / "public"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=sail_sha,
            upstream_sha=target_sha,
            cpu_status="pass",
            ppu_status="fail",
            failure_stage="ppu_probe_smoke",
            bisect_result_json=bisect_ctrl_dir / "bisect-result.json",
            public_dir=pub_bisect_ctrl,
        )
        == 0
    )
    ctrl_sum = _read_json(pub_bisect_ctrl / "public-summary.json")
    ctrl_cur = _read_json(pub_bisect_ctrl / "cursor.json")
    ctrl_iss = _read_json(pub_bisect_ctrl / "issue-payload.json")
    assert ctrl_sum["status"] == "infra_error"
    assert ctrl_sum["checks"]["ppu_smoke"] == "infra_error"
    assert ctrl_cur["last_ppu_status"] == "pass"
    assert ctrl_iss["should_file_sail_issue"] is False


@pytest.fixture
def cpu_deps_project(tmp_path, monkeypatch):
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0, raising=False)
    sail_root = tmp_path / "sail-root"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text(
        "pytest\ntransformers>=5.16.1,<5.20.0\n", encoding="utf-8"
    )

    constraint_file = tmp_path / "image-constraints.txt"
    constraint_file.write_text("torch==2.13.0\n", encoding="utf-8")
    monkeypatch.setenv("PIP_CONSTRAINT", str(constraint_file))
    monkeypatch.setenv("SAIL_PIP_INDEX_URL", "https://mirrors.example/simple")

    return sail_root, constraint_file


def test_cpu_runtime_deps_install_retry_and_fail_closed(
    tmp_path, monkeypatch, cpu_deps_project
):
    sail_root, constraint_file = cpu_deps_project

    # 1. `install_cpu_fast_check_deps` / CLI `install-cpu-deps`:
    #    installs sail dev.txt FIRST, then strips torch in a staged copy of vllm_src/requirements
    #    and installs common.txt without dirtying vllm_src while preserving PIP_CONSTRAINT.
    vllm_src = _init_git_repo(tmp_path / "vllm-src")
    (vllm_src / "requirements").mkdir(parents=True)
    (vllm_src / "tools").mkdir(parents=True)
    (vllm_src / "requirements" / "base-inc.txt").write_text(
        "torch==99.0.0\nfake-nested-dep==1.0.0\n", encoding="utf-8"
    )
    (vllm_src / "requirements" / "common.txt").write_text(
        "-r base-inc.txt\ntorch==99.0.0\nfake-async-dep==1.0.0\n",
        encoding="utf-8",
    )
    (vllm_src / "tools" / "use_existing_torch.py").write_text(
        "from pathlib import Path\n"
        "for p in sorted(Path('requirements').glob('*.txt')):\n"
        "    kept = [l for l in p.read_text().splitlines() if not l.lstrip().startswith('torch')]\n"
        "    p.write_text('\\n'.join(kept) + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _commit(vllm_src, "init")

    pip_log = tmp_path / "install-deps-pip.log"
    state_file = tmp_path / "pip-mode.txt"
    state_file.write_text("ok\n", encoding="utf-8")
    attempt_counter = tmp_path / "pip-attempts.txt"

    fake_py = tmp_path / "fake-deps-py.sh"
    _write_executable(
        fake_py,
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
  mode="$(tr -d '[:space:]' < "{state_file}")"
  count_file="{attempt_counter}"
  cnt=0
  if [[ -f "$count_file" ]]; then
    cnt="$(cat "$count_file")"
  fi
  cnt=$((cnt + 1))
  printf '%s' "$cnt" > "$count_file"
  {sys.executable} - "$@" <<'PY'
import os, pathlib, sys
assert os.environ.get("PIP_CONSTRAINT") == "{constraint_file}"
args = sys.argv[1:]
for idx, tok in enumerate(args):
    if tok == "-r" and idx + 1 < len(args):
        req_path = pathlib.Path(args[idx + 1])
        text = req_path.read_text(encoding="utf-8")
        if "torch==" in text:
            sys.stderr.write("ERROR: torch pin was not stripped before pip install\\n")
            raise SystemExit(1)
        inc = req_path.parent / "base-inc.txt"
        if inc.is_file() and "torch==" in inc.read_text(encoding="utf-8"):
            sys.stderr.write("ERROR: nested torch pin was not stripped\\n")
            raise SystemExit(1)
PY
  if [[ "$mode" == "transient_503" && "$cnt" -eq 1 ]]; then
    echo "ERROR: HTTPError: 503 Service Unavailable" >&2
    exit 1
  fi
  if [[ "$mode" == "persistent_enospc" ]]; then
    echo "ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device" >&2
    exit 1
  fi
  if [[ "$mode" == "resolution_impossible" && "$*" == *"common.txt"* ]]; then
    echo "ERROR: Cannot install requirements due to conflicting dependencies: ResolutionImpossible" >&2
    exit 1
  fi
  printf '%s\\n' "$*" >> "{pip_log}"
  exit 0
fi
exec {sys.executable} -S "$@"
""",
    )

    out_ok = tmp_path / "deps-ok.json"
    install_deps = partial(
        post_merge.install_cpu_fast_check_deps,
        vllm_src=vllm_src,
        sail_root=sail_root,
        python_exe=str(fake_py),
    )
    rc_ok = install_deps(output_json=out_ok)
    assert rc_ok == 0
    assert not out_ok.exists()
    pip_calls = pip_log.read_text(encoding="utf-8").splitlines()
    assert len(pip_calls) == 2
    assert str(sail_root / "requirements" / "dev.txt") in pip_calls[0]
    assert pip_calls[1].endswith("requirements/common.txt")
    assert str(vllm_src) not in pip_calls[1]
    assert _git(vllm_src, "status", "--porcelain") == ""

    # CLI subcommand `install-cpu-deps` parses and forwards args cleanly.
    cli_out = tmp_path / "deps-cli.json"
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", str(fake_py))
        assert (
            _cli_call(
                "install-cpu-deps",
                vllm_src=vllm_src,
                sail_root=sail_root,
                pip_index_url="https://mirrors.example/simple",
                output_json=cli_out,
            )
            == 0
        )

    # Transient HTTPError retries and recovers without failing the run.
    attempt_counter.unlink(missing_ok=True)
    state_file.write_text("transient_503\n", encoding="utf-8")
    out_retry = tmp_path / "deps-retry.json"
    assert install_deps(output_json=out_retry) == 0
    assert int(attempt_counter.read_text(encoding="utf-8")) == 3

    # Persistent infra failure returns rc=2 and writes status=infra_error.
    attempt_counter.unlink(missing_ok=True)
    state_file.write_text("persistent_enospc\n", encoding="utf-8")
    out_infra = tmp_path / "deps-infra.json"
    assert install_deps(output_json=out_infra) == 2
    infra_payload = _read_json(out_infra)
    assert infra_payload["status"] == "infra_error"

    # Staging copytree / temp-dir OSError(28) must return rc=2, emit infra_error JSON,
    # skip bisection, and publish status=infra_error with should_file_sail_issue=False.
    state_file.write_text("ok\n", encoding="utf-8")
    out_copy_infra = tmp_path / "deps-copy-infra.json"
    with monkeypatch.context() as mp:

        def _fail_copytree(*_args, **_kwargs):
            raise OSError(28, "No space left on device", str(tmp_path / "stage"))

        mp.setattr(post_merge.shutil, "copytree", _fail_copytree)
        assert install_deps(output_json=out_copy_infra) == 2
    copy_infra_payload = _read_json(out_copy_infra)
    assert copy_infra_payload["status"] == "infra_error"
    assert copy_infra_payload["stage"] == "wheel_build"

    pub_copy_infra = tmp_path / "pub-copy-infra"
    assert (
        _cli_call(
            "publish",
            gear="probe",
            status="fail",
            sail_sha=_sha(950),
            upstream_sha=_sha(951),
            cpu_status="fail",
            ppu_status="skipped",
            ppu_skip_reason="cpu_fast_check_failed",
            failure_stage="plugin_registration",
            cpu_result_json=out_copy_infra,
            public_dir=pub_copy_infra,
        )
        == 0
    )
    pub_copy_sum = _read_json(pub_copy_infra / "public-summary.json")
    pub_copy_iss = _read_json(pub_copy_infra / "issue-payload.json")
    assert pub_copy_sum["status"] == "infra_error"
    assert pub_copy_sum["triage"]["classification"] == "infra_error"
    assert pub_copy_iss["should_file_sail_issue"] is False

    # Even if TemporaryDirectory AND output_json write both fail on full disk, rc=2 is preserved.
    with monkeypatch.context() as mp:

        def _fail_tmpdir(*_args, **_kwargs):
            raise OSError(28, "No space left on device", "/tmp")

        def _fail_write(*_args, **_kwargs):
            raise OSError(28, "No space left on device", str(tmp_path / "full"))

        mp.setattr(post_merge.tempfile, "TemporaryDirectory", _fail_tmpdir)
        mp.setattr(post_merge, "_write_probe_result", _fail_write)
        assert (
            install_deps(output_json=tmp_path / "unwritable-dir" / "deps-full.json")
            == 2
        )

    # Non-infra ResolutionImpossible in common.txt returns rc=1 and writes status=fail.
    attempt_counter.unlink(missing_ok=True)
    state_file.write_text("resolution_impossible\n", encoding="utf-8")
    out_fail = tmp_path / "deps-fail.json"
    assert install_deps(output_json=out_fail) == 1
    fail_payload = _read_json(out_fail)
    assert fail_payload["status"] == "fail"
    assert fail_payload["stage"] == "wheel_build"
    assert fail_payload["is_public_plugin_interface"] is True


def test_cpu_runtime_deps_in_bisect_and_offline_reproducer(
    tmp_path, monkeypatch, cpu_deps_project
):
    sail_root, _ = cpu_deps_project
    # 2. `run_cpu_bisect_probe` must install BOTH `requirements/common.txt` and
    #    `requirements/build/cuda.txt` after `use_existing_torch.py`.
    bisect_repo = _init_git_repo(tmp_path / "bisect-vllm")
    (bisect_repo / "requirements" / "build").mkdir(parents=True)
    (bisect_repo / "tools").mkdir(parents=True)
    (bisect_repo / "requirements" / "common.txt").write_text(
        "torch==2.13.0\nfake-async-dep==1.0.0\n", encoding="utf-8"
    )
    (bisect_repo / "requirements" / "build" / "cuda.txt").write_text(
        "torch==2.13.0\nninja\n", encoding="utf-8"
    )
    (bisect_repo / "tools" / "use_existing_torch.py").write_text(
        "from pathlib import Path\n"
        "for rel in ('requirements/common.txt', 'requirements/build/cuda.txt'):\n"
        "    p = Path(rel)\n"
        "    kept = [l for l in p.read_text().splitlines() if not l.lstrip().startswith('torch')]\n"
        "    p.write_text('\\n'.join(kept) + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    good_sha = _commit(bisect_repo, "good")

    (bisect_repo / "requirements" / "common.txt").write_text(
        "torch==2.13.0\nbroken-common-dep==0.0.1\n", encoding="utf-8"
    )
    bad_common_sha = _commit(bisect_repo, "bad-common")

    bisect_pip_log = tmp_path / "bisect-pip.log"
    fake_bisect_py = tmp_path / "fake-bisect-py.sh"
    _write_executable(
        fake_bisect_py,
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
  {sys.executable} - "$@" <<'PY'
import pathlib, sys
args = sys.argv[1:]
for idx, tok in enumerate(args):
    if tok == "-r" and idx + 1 < len(args):
        text = pathlib.Path(args[idx + 1]).read_text(encoding="utf-8")
        if "torch==" in text or "broken-common-dep==" in text:
            sys.stderr.write("ERROR: Cannot install requirements due to conflicting dependencies: ResolutionImpossible\\n")
            raise SystemExit(1)
PY
  printf '%s\\n' "$*" >> "{bisect_pip_log}"
  exit 0
fi
exec {sys.executable} -S "$@"
""",
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            post_merge,
            "run_sdk_cpu_fast_check",
            lambda **kw: (
                Path(kw["output_json"]).write_text(
                    json.dumps(
                        {
                            "status": "pass",
                            "stage": "none",
                            "target_signature": "none",
                            "is_public_plugin_interface": False,
                        }
                    ),
                    encoding="utf-8",
                ),
                0,
            )[1],
        )
        assert (
            post_merge.run_cpu_bisect_probe(
                vllm_repo=bisect_repo,
                sail_root=sail_root,
                candidate_sha=good_sha,
                verified_pin=good_sha,
                pip_index_url="https://mirrors.example/simple",
                output_json=tmp_path / "bisect-good.json",
                python_exe=str(fake_bisect_py),
            )
            == 0
        )
        bisect_calls = bisect_pip_log.read_text(encoding="utf-8").splitlines()
        assert any("requirements/common.txt" in c for c in bisect_calls)
        assert any("requirements/build/cuda.txt" in c for c in bisect_calls)

        bad_common_out = tmp_path / "bisect-bad-common.json"
        assert (
            post_merge.run_cpu_bisect_probe(
                vllm_repo=bisect_repo,
                sail_root=sail_root,
                candidate_sha=bad_common_sha,
                verified_pin=good_sha,
                pip_index_url="https://mirrors.example/simple",
                output_json=bad_common_out,
                python_exe=str(fake_bisect_py),
            )
            == 1
        )
        bad_common_data = _read_json(bad_common_out)
        assert bad_common_data["status"] == "fail"
        assert bad_common_data["stage"] == "wheel_build"

    # 3. `_execute_vllm_worktree_build`: installs `requirements/common.txt` when
    #    index URL is configured (both `stub_plugin_cpu` and `cpu_empty_build`),
    #    and leaves offline behavior unchanged when index URL is unset.
    repro_calls: list[list[str]] = []

    def _fake_repro_run(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        repro_calls.append(cmd_list)
        _stage_fake_worktree(
            cmd_list, bisect_repo, common="fake-async-dep==1.0.0\n", cuda="ninja\n"
        )
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    with monkeypatch.context() as mp:
        mp.setattr(post_merge.subprocess, "run", _fake_repro_run)
        stub_site, check_script = post_merge.materialize_stub_plugin(
            "load_general_plugins", tmp_path / "repro-work"
        )
        repro_calls.clear()
        rc_stub, *_ = post_merge._execute_vllm_worktree_build(
            vllm_repo=bisect_repo,
            sha=good_sha,
            workdir=tmp_path / "repro-stub",
            step_tag="stub",
            mode="stub_plugin_cpu",
            base_env={"SAIL_PIP_INDEX_URL": "https://mirrors.example/simple"},
            stub_site=stub_site,
            check_script=check_script,
            python_exe=sys.executable,
            timeout_sec=60,
        )
        assert rc_stub == 0
        assert any(
            "pip" in c and any("requirements/common.txt" in arg for arg in c)
            for c in repro_calls
        )

        repro_calls.clear()
        rc_offline, *_ = post_merge._execute_vllm_worktree_build(
            vllm_repo=bisect_repo,
            sha=good_sha,
            workdir=tmp_path / "repro-offline",
            step_tag="offline",
            mode="stub_plugin_cpu",
            base_env={},
            stub_site=stub_site,
            check_script=check_script,
            python_exe=sys.executable,
            timeout_sec=60,
        )
        assert rc_offline == 0
        assert not any(
            "pip" in c and any("requirements/common.txt" in arg for arg in c)
            for c in repro_calls
        )


def test_canary_workflow_installs_cpu_runtime_deps_before_wheels(canary_jobs):
    # 4. `upstream-canary.yaml` `cpu-fast-check` wiring contract.
    cpu_step = next(
        s["run"]
        for s in canary_jobs["cpu-fast-check"]["steps"]
        if s.get("id") == "check"
    )
    assert "ppu_upstream_post_merge.py install-cpu-deps" in cpu_step
    assert 'if [[ "$rc" -eq 0 ]]; then' in cpu_step
    assert 'if [[ "$rc" -ne 0 && "$rc" -ne 2' in cpu_step
    assert "-f /tmp/post-merge-cpu/cpu-result.json" in cpu_step
    assert "--sail-wheels-dir /tmp/post-merge-wheels/vllm-sail" in cpu_step
    assert cpu_step.index("install-cpu-deps") < cpu_step.index(
        "/tmp/post-merge-wheels/vllm/*.whl"
    )
    assert cpu_step.index("/tmp/post-merge-wheels/vllm/*.whl") < cpu_step.index(
        "ppu_upstream_post_merge.py cpu-check"
    )


@pytest.fixture
def range_bisect_candidate(tmp_path):
    bisect_repo = _init_git_repo(tmp_path / "bisect-range-repo")
    (bisect_repo / "requirements" / "build").mkdir(parents=True)
    (bisect_repo / "requirements" / "common.txt").write_text(
        "numpy<2,>=2\n", encoding="utf-8"
    )
    (bisect_repo / "requirements" / "build" / "cuda.txt").write_text(
        "ninja\n", encoding="utf-8"
    )
    cand_sha = _commit(bisect_repo, "cand")
    return bisect_repo, cand_sha


def _stage_fake_worktree(cmd, repo, *, common, cuda=None):
    if cmd[:5] != ["git", "-C", str(repo), "worktree", "add"]:
        return
    requirements = Path(cmd[7]) / "requirements"
    (requirements / "build").mkdir(parents=True, exist_ok=True)
    (requirements / "common.txt").write_text(common, encoding="utf-8")
    if cuda is not None:
        (requirements / "build/cuda.txt").write_text(cuda, encoding="utf-8")


@pytest.mark.parametrize("entrypoint", ["install", "bisect"])
@pytest.mark.parametrize(
    "error, expected_rc, expected_status, expected_attempts",
    [
        pytest.param(
            (
                "ERROR: Could not find a version that satisfies the requirement "
                "example>=2.0 (from versions: 1.0)\n"
                "ERROR: No matching distribution found for example>=2.0\n"
            ),
            2,
            "infra_error",
            3,
            id="stale_mirror",
        ),
        pytest.param(
            (
                "ERROR: Could not find a version that satisfies the requirement "
                "ghostpkg==9.9.9 (from versions: none)\n"
                "ERROR: No matching distribution found for ghostpkg==9.9.9\n"
            ),
            2,
            "infra_error",
            3,
            id="none",
        ),
        pytest.param(
            (
                "ERROR: Could not find a version that satisfies the requirement "
                "ghostpkg==9.9.9\n"
            ),
            2,
            "infra_error",
            3,
            id="omitted_versions",
        ),
        pytest.param(
            (
                "WARNING: Retrying (Retry(total=4)) after connection broken by 'ReadTimeoutError': /simple/numpy/\n"
                "ERROR: Could not find a version that satisfies the requirement "
                "example>=2.0 (from versions: 1.0)\n"
            ),
            2,
            "infra_error",
            3,
            id="mixed_timeout",
        ),
        pytest.param(
            (
                "ERROR: Cannot install example>=2.0 because these package versions have conflicting dependencies.\n"
                "ERROR: ResolutionImpossible: for help visit "
                "https://pip.pypa.io/en/latest/topics/dependency-resolution/#dealing-with-dependency-conflicts\n"
            ),
            1,
            "fail",
            1,
            id="resolution_conflict",
        ),
    ],
)
def test_cpu_dependency_resolution_verdict_and_retries(
    tmp_path,
    monkeypatch,
    range_bisect_candidate,
    entrypoint,
    error,
    expected_rc,
    expected_status,
    expected_attempts,
):
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0)
    assert post_merge._is_infra_process_failure(1, error, "") is (
        expected_status == "infra_error"
    )
    vllm_src = tmp_path / "vllm-range-src"
    (vllm_src / "requirements").mkdir(parents=True)
    (vllm_src / "requirements" / "common.txt").write_text(
        "example>=2.0\n", encoding="utf-8"
    )
    sail_root = tmp_path / "sail-range"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text("pytest\n", encoding="utf-8")
    repo, sha = range_bisect_candidate
    attempts = []

    def fake_pip(cmd, **kwargs):
        args = list(map(str, cmd))
        if entrypoint == "bisect":
            _stage_fake_worktree(args, repo, common="numpy<2,>=2\n")
        if "common.txt" in " ".join(args) and (
            entrypoint == "install" or "pip" in args
        ):
            attempts.append(args)
            return subprocess.CompletedProcess(cmd, 1, "", error)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(post_merge.subprocess, "run", fake_pip)
    result = tmp_path / "result.json"
    options = dict(
        sail_root=sail_root,
        pip_index_url="https://mirrors.example/simple",
        output_json=result,
        python_exe=sys.executable,
    )
    if entrypoint == "install":
        rc = post_merge.install_cpu_fast_check_deps(vllm_src=vllm_src, **options)
    else:
        rc = post_merge.run_cpu_bisect_probe(
            vllm_repo=repo, candidate_sha=sha, verified_pin=sha, **options
        )
    assert rc == expected_rc
    assert len(attempts) == expected_attempts
    assert _read_json(result)["status"] == expected_status


def test_cpu_bisect_installs_required_sail_wheel_after_vllm(
    tmp_path, monkeypatch, range_bisect_candidate
):
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0)
    bisect_repo, cand_sha = range_bisect_candidate
    sail_root = tmp_path / "sail-range"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text("pytest\n", encoding="utf-8")
    # 3. `run_cpu_bisect_probe` & CLI `cpu-bisect-probe` with `--sail-wheels-dir`.
    sail_wheels = tmp_path / "sail-wheels"
    sail_wheels.mkdir()
    sail_whl = sail_wheels / "vllm_sail-0.1.0-py3-none-any.whl"
    sail_whl.write_text("dummy-wheel", encoding="utf-8")
    pin_file = tmp_path / "pin.commit"
    pin_file.write_text(cand_sha + "\n", encoding="utf-8")

    observed_cmds: list[list[str]] = []
    check_calls: list[Path] = []

    def _fake_probe_exec(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        observed_cmds.append(cmd_list)
        if post_merge._NUMPY_BINARY_PROBE_CODE in cmd_list:
            report = dict(
                ok=True,
                upgrade_specs=[],
                protected_failures=[],
                diagnostics=[],
                protected_versions={},
            )
            return subprocess.CompletedProcess(cmd_list, 0, json.dumps(report), "")
        _stage_fake_worktree(cmd_list, bisect_repo, common="six\n", cuda="ninja\n")
        return subprocess.CompletedProcess(cmd_list, 0, "", "")

    def _fake_cpu_fast_check(**kw):
        assert kw["acceptance_file"] == tmp_path / "reviewed.json"
        check_calls.append(Path(kw["vllm_src"]))
        Path(kw["output_json"]).write_text(
            json.dumps(
                {
                    "status": "pass",
                    "stage": "none",
                    "target_signature": "none",
                    "is_public_plugin_interface": False,
                }
            ),
            encoding="utf-8",
        )
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(post_merge.subprocess, "run", _fake_probe_exec)
        mp.setattr(post_merge, "run_sdk_cpu_fast_check", _fake_cpu_fast_check)
        cli_out = tmp_path / "cli-sail-wheel.json"
        rc_cli = _cli_call(
            "cpu-bisect-probe",
            vllm_repo=bisect_repo,
            sail_root=sail_root,
            sail_wheels_dir=sail_wheels,
            candidate_sha=cand_sha,
            verified_pin_file=pin_file,
            acceptance_file=tmp_path / "reviewed.json",
            pip_index_url="https://mirrors.example/simple",
            output_json=cli_out,
        )
        assert rc_cli == 0
        assert len(check_calls) == 1
        pip_cmds = [c for c in observed_cmds if "pip" in c]
        vllm_idx = next(i for i, c in enumerate(pip_cmds) if "." in c)
        sail_idx = next(i for i, c in enumerate(pip_cmds) if str(sail_whl) in c)
        assert vllm_idx < sail_idx
        assert "--no-deps" in pip_cmds[sail_idx]
        assert "--force-reinstall" in pip_cmds[sail_idx]

        # Empty sail-wheels-dir -> infra_error (rc=2) without calling cpu check.
        empty_wheels = tmp_path / "empty-sail-wheels"
        empty_wheels.mkdir()
        empty_out = tmp_path / "empty-sail-wheel.json"
        check_calls.clear()
        rc_empty = post_merge.run_cpu_bisect_probe(
            vllm_repo=bisect_repo,
            sail_root=sail_root,
            sail_wheels_dir=empty_wheels,
            candidate_sha=cand_sha,
            verified_pin=cand_sha,
            pip_index_url="https://mirrors.example/simple",
            output_json=empty_out,
            python_exe=sys.executable,
        )
        assert rc_empty == 2
        assert not check_calls
        assert _read_json(empty_out)["status"] == "infra_error"

        # Failed sail wheel pip install -> infra_error (rc=2) without calling cpu check.
        def _fail_sail_install(cmd, **kwargs):
            cmd_list = [str(c) for c in cmd]
            if str(sail_whl) in cmd_list:
                return subprocess.CompletedProcess(
                    cmd_list, 1, "", "wheel unpack error"
                )
            return _fake_probe_exec(cmd, **kwargs)

        mp.setattr(post_merge.subprocess, "run", _fail_sail_install)
        fail_out = tmp_path / "fail-sail-wheel.json"
        check_calls.clear()
        rc_fail = post_merge.run_cpu_bisect_probe(
            vllm_repo=bisect_repo,
            sail_root=sail_root,
            sail_wheels_dir=sail_wheels,
            candidate_sha=cand_sha,
            verified_pin=cand_sha,
            pip_index_url="https://mirrors.example/simple",
            output_json=fail_out,
            python_exe=sys.executable,
        )
        assert rc_fail == 2
        assert not check_calls
        assert _read_json(fail_out)["status"] == "infra_error"


@pytest.mark.parametrize(
    "topic,has_policy", [(False, True), (False, False), (True, True), (True, False)]
)
def test_canary_reads_acceptance_and_pin_from_same_main_commit(
    tmp_path, canary_jobs, topic, has_policy
):
    route = canary_jobs["route"]
    resolve = next(s["run"] for s in route["steps"] if s.get("id") == "pin")
    assert route["outputs"]["sail_main_sha"] == "${{ steps.pin.outputs.sail_main_sha }}"
    assert canary_jobs["cpu-fast-check"]["env"]["SAIL_MAIN_SHA"] == (
        "${{ needs.route.outputs.sail_main_sha }}"
    )
    check = next(
        s["run"]
        for s in canary_jobs["cpu-fast-check"]["steps"]
        if s.get("id") == "check"
    )
    snippet = check[: check.index("control_sha=")].replace(
        "/tmp/post-merge-cpu", str(tmp_path / "out")
    )
    main = tmp_path / "main"
    _init_git_repo(main)
    _git(main, "branch", "-M", "main")
    (main / ".github").mkdir()
    (main / "scripts/ci").mkdir(parents=True)
    pin = Path(".github/vllm-main-verified.commit")
    policy = Path("scripts/ci/patch_drift_acceptance.json")
    (main / pin).write_text(VERIFIED_PIN)
    if has_policy:
        (main / policy).write_text('["reviewed"]')
    verified_sha = _commit(main, "verified")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(main), str(checkout))
    (checkout / pin).write_text("b" * 40)
    (checkout / policy).parent.mkdir(parents=True, exist_ok=True)
    (checkout / policy).write_text("unreviewed")
    sha = _commit(checkout, "proposed policy") if topic else verified_sha
    output = tmp_path / "output"
    resolved = subprocess.run(
        ["bash", "-c", resolve],
        cwd=checkout,
        capture_output=True,
        env={
            **os.environ,
            "GITHUB_SHA": sha,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REF": "refs/heads/topic" if topic else "refs/heads/main",
        },
    )
    if not topic and not has_policy:
        assert resolved.returncode != 0
        assert b"patch_drift_acceptance.json" in resolved.stderr
        assert not output.exists()
        return
    resolved.check_returncode()
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert outputs["sail_main_sha"] == verified_sha
    # The CPU job runs in a fresh checkout after main has moved on.
    (main / pin).write_text("c" * 40)
    (main / policy).parent.mkdir(parents=True, exist_ok=True)
    (main / policy).write_text("new policy")
    _commit(main, "advance main")
    cpu = tmp_path / "cpu"
    _git(tmp_path, "clone", "-q", "--depth=1", main.as_uri(), str(cpu))
    subprocess.run(
        ["bash", "-c", snippet],
        cwd=cpu,
        check=True,
        env={
            **os.environ,
            "VERIFIED_PIN": outputs["verified_pin"],
            "SAIL_MAIN_SHA": outputs["sail_main_sha"],
            "ACCEPTANCE_DIGEST": outputs["acceptance_digest"],
            "GITHUB_REF": "refs/heads/topic" if topic else "refs/heads/main",
        },
    )
    assert (tmp_path / "out/verified.commit").read_text().strip() == VERIFIED_PIN
    assert _read_json(tmp_path / "out/acceptance.json") == (
        ["reviewed"] if has_policy else []
    )
    assert (
        outputs["acceptance_digest"]
        == hashlib.sha256((tmp_path / "out/acceptance.json").read_bytes()).hexdigest()
    )


def test_canary_topic_pin_is_not_a_verified_control(tmp_path, canary_jobs):
    upstream = _init_git_repo(tmp_path / "upstream")
    pin = _commit_repo_file(upstream, "core.py", "v1", "verified")
    proposed = _commit_repo_file(upstream, "core.py", "v2", "proposed")
    main = _init_git_repo(tmp_path / "main")
    (main / ".github").mkdir()
    pin_path = ".github/vllm-main-verified.commit"
    _commit_repo_file(main, pin_path, pin, "verified")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(main), str(checkout))
    sha = _commit_repo_file(checkout, pin_path, proposed, "pin bump")
    (checkout / "scripts/ci").mkdir(parents=True)
    shutil.copy(post_merge.__file__, checkout / "scripts/ci")
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        "GITHUB_SHA": sha,
        "GITHUB_REF": "refs/heads/topic",
        "GITHUB_OUTPUT": str(output),
        "REQUESTED_GEAR": "probe",
        "SCHEDULE_CRON": "",
        "UPSTREAM_REF_OVERRIDE": proposed,
        "LAST_GREEN_OVERRIDE": "",
        "FORCE_PROBE": "false",
        "PRIOR_CANARY_RUN_ID": "",
    }
    route = canary_jobs["route"]
    for step in route["steps"]:
        if step.get("id") in {"pin", "route"}:
            script = step["run"].replace(
                "https://github.com/vllm-project/vllm.git", upstream.as_uri()
            )
            subprocess.run(["bash", "-c", script], check=True, env=env, cwd=checkout)
    result = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert result["run_cpu"] == "true"
    assert result["last_green_sha"] == result["verified_pin"] == pin
    assert proposed not in result["fallback_green_shas"]
    assert route["outputs"]["verified_pin"] == "${{ steps.pin.outputs.verified_pin }}"
    assert canary_jobs["cpu-fast-check"]["env"]["VERIFIED_PIN"] == (
        "${{ needs.route.outputs.verified_pin }}"
    )
    publish = next(
        s
        for s in canary_jobs["publish-and-triage"]["steps"]
        if s.get("id") == "publish"
    )
    assert publish["env"]["VERIFIED_PIN"] == "${{ needs.route.outputs.verified_pin }}"
    assert "--verified-pin-file" in publish["run"]


def test_canary_cpu_fast_check_shell_routes_dependency_and_wheel_failures(
    tmp_path, canary_jobs
):
    # 4. Replay the extracted `upstream-canary.yaml` `cpu-fast-check` bash branch logic.
    cpu_step = next(
        s["run"]
        for s in canary_jobs["cpu-fast-check"]["steps"]
        if s.get("id") == "check"
    )
    start_idx = cpu_step.index("set +e\n")
    end_idx = cpu_step.index('\nexit "$rc"') + len('\nexit "$rc"')
    branch_snippet = cpu_step[start_idx:end_idx]

    replay_root = tmp_path / "bash-replay"
    cpu_dir = replay_root / "cpu"
    whl_dir = replay_root / "wheels"
    (whl_dir / "vllm").mkdir(parents=True)
    (whl_dir / "vllm-sail").mkdir(parents=True)
    (whl_dir / "vllm" / "vllm-0.1.0-py3-none-any.whl").write_text("x", encoding="utf-8")
    (whl_dir / "vllm-sail" / "vllm_sail-0.1.0-py3-none-any.whl").write_text(
        "y", encoding="utf-8"
    )
    req_build = replay_root / "requirements"
    req_build.mkdir(parents=True)
    (req_build / "build.txt").write_text("pytest\n", encoding="utf-8")

    # Preserve `--sail-wheels-dir /tmp/post-merge-wheels/vllm-sail` in probe_cmd while redirecting
    # live paths in bash to `tmp_path` so real execution writes only inside `tmp_path`.
    rewritten_snippet = (
        branch_snippet.replace("/tmp/post-merge-cpu", str(cpu_dir))
        .replace("/tmp/post-merge-wheels/vllm/", f"{whl_dir}/vllm/")
        .replace(
            "  /tmp/post-merge-wheels/vllm-sail/*.whl",
            f"  {whl_dir}/vllm-sail/*.whl",
        )
    )

    shim_bin = replay_root / "bin"
    shim_bin.mkdir()
    py_shim = shim_bin / "python3"
    _write_executable(
        py_shim,
        f"""#!{sys.executable}
import json, os, pathlib, sys

log_path = pathlib.Path(os.environ["REPLAY_LOG"])
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

mode = os.environ["REPLAY_MODE"]
if args and args[0] == "-":
    exec(compile(sys.stdin.read(), "<stdin>", "exec"))
if "install-cpu-deps" in args:
    out = pathlib.Path(args[args.index("--output-json") + 1])
    if mode == "deps_fail":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({{"status": "fail", "stage": "wheel_build"}}), encoding="utf-8")
        raise SystemExit(1)
    if mode == "stale_mirror_infra":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({{"status": "infra_error", "stage": "wheel_build"}}), encoding="utf-8")
        raise SystemExit(2)
    raise SystemExit(0)
if args[:2] == ["-m", "pip"] and any("vllm-0.1.0" in a for a in args):
    raise SystemExit(1 if mode == "wheel_fail" else 0)
if "cpu-check" in args:
    out = pathlib.Path(args[args.index("--output-json") + 1])
    out.write_text(json.dumps({{"status": "fail", "stage": "plugin_registration"}}), encoding="utf-8")
    raise SystemExit(1)
raise SystemExit(0)
""",
    )

    for mode_name, exp_rc, exp_bisect, exp_cpu_check in (
        ("stale_mirror_infra", 2, False, False),
        ("wheel_fail", 2, False, False),
        ("deps_fail", 1, True, False),
        ("candidate_drift", 1, True, True),
    ):
        for p in cpu_dir.glob("*.json"):
            p.unlink()
        cpu_dir.mkdir(parents=True, exist_ok=True)
        rlog = replay_root / f"replay-{mode_name}.jsonl"
        rlog.unlink(missing_ok=True)
        env_replay = {
            **os.environ,
            "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
            "REPLAY_LOG": str(rlog),
            "REPLAY_MODE": mode_name,
            "SAIL_PIP_INDEX_URL": "https://mirrors.example/simple",
            "TARGET_SHA": "b" * 40,
            "LAST_GREEN_SHA": "a" * 40,
            "FALLBACK_GREEN_SHAS": "",
            "RC_TAG": "",
            "control_sha": "a" * 40,
            "verified_pin_file": str(cpu_dir / "verified.commit"),
            "prior_cursor_path": str(cpu_dir / "prev-baseline.json"),
        }
        proc = subprocess.run(
            [
                "bash",
                "-c",
                'set -euo pipefail\nbaseline_arg=(--previous-baseline "$prior_cursor_path")\n'
                "cursor_arg=(--cursor-file dummy)\n" + rewritten_snippet,
            ],
            cwd=str(replay_root),
            env=env_replay,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == exp_rc, (mode_name, proc.stderr, proc.stdout)
        calls = [json.loads(ln) for ln in rlog.read_text(encoding="utf-8").splitlines()]
        assert any("cpu-check" in c for c in calls) is exp_cpu_check
        bisect_calls = [c for c in calls if "bisect" in c]
        assert bool(bisect_calls) is exp_bisect
        for call in calls:
            if "cpu-check" in call or "bisect" in call:
                assert (
                    call[call.index("--verified-pin-file") + 1]
                    == env_replay["verified_pin_file"]
                )
            if "cpu-check" in call:
                assert call[call.index("--acceptance-file") + 1] == str(
                    cpu_dir / "acceptance.json"
                )
                assert (
                    call[call.index("--previous-baseline") + 1]
                    == env_replay["prior_cursor_path"]
                )
        if exp_bisect:
            probe_cmd_val = bisect_calls[0][bisect_calls[0].index("--probe-cmd") + 1]
            assert "--sail-wheels-dir /tmp/post-merge-wheels/vllm-sail" in probe_cmd_val
            prior_cursor = cpu_dir / "prev-baseline.json"
            prior_cursor.write_text("{}", encoding="utf-8")
            nested = subprocess.run(
                ["bash", "-c", probe_cmd_val],
                cwd=replay_root,
                env={
                    **env_replay,
                    "SAIL_ROOT": str(replay_root),
                    "CANDIDATE_SHA": "c" * 40,
                    "BISECT_MAX_STAGE": "patch_drift",
                    "PROBE_RESULT_JSON": str(cpu_dir / "bisect-probe.json"),
                },
                capture_output=True,
                text=True,
            )
            prior_cursor.unlink()
            assert nested.returncode == 0, nested.stderr
            call = json.loads(rlog.read_text(encoding="utf-8").splitlines()[-1])
            assert "cpu-bisect-probe" in call
            assert call[call.index("--acceptance-file") + 1] == str(
                cpu_dir / "acceptance.json"
            )
            assert call[call.index("--previous-baseline") + 1] == str(prior_cursor)
            assert call[call.index("--candidate-sha") + 1] == "c" * 40
        if mode_name in ("wheel_fail", "stale_mirror_infra"):
            res_meta = _read_json(cpu_dir / "cpu-result.json")
            assert res_meta["status"] == "infra_error"
            assert res_meta["stage"] == "wheel_build"


@pytest.mark.parametrize(
    "username", ["ciuser", "alice%40alibaba-inc.com", "alice%40ci.alibaba-inc.com"]
)
def test_install_cpu_deps_timeout_redacts_index_userinfo(
    tmp_path, capsys, monkeypatch, username
):
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements" / "dev.txt").touch()
    output = tmp_path / "deps-timeout.json"

    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(post_merge.subprocess, "run", timeout)
    rc = post_merge.install_cpu_fast_check_deps(
        vllm_src=tmp_path,
        sail_root=tmp_path,
        output_json=output,
        pip_index_url=f"https://{username}:supersecret@pypi.example.com/simple",
        python_exe="python3",
    )
    assert rc == 2
    payload = _read_json(output)
    for text in (
        capsys.readouterr().err,
        payload["error_summary"],
        payload["traceback_excerpt"],
    ):
        assert "TimeoutExpired" in text
        assert "'<redacted:credential_or_token>pypi.example.com/simple'" in text
        assert "supersecret" not in text
        assert username not in text
        post_merge.assert_zero_sensitive_leaks(text)


@pytest.mark.parametrize("option", ["-u", "--user"])
def test_curl_quoted_user_redacts_entire_comma_password(option):
    argv = ["curl", option, "build:curlsecret,tailsecret"]
    text = post_merge._sanitize_diagnostic_text(
        f"{argv} ['python3', '-u', 'script.py']"
    )
    assert "<redacted:credential_or_token>" in text
    assert "curlsecret" not in text
    assert "tailsecret" not in text
    assert "['python3', '-u', 'script.py']" in text


@pytest.fixture
def cpu_diagnostic_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0, raising=False)
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "empty")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")

    sail_root = tmp_path / "sail"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text("pytest\n", encoding="utf-8")
    (sail_root / "tools").mkdir(parents=True)
    vllm_src = tmp_path / "vllm-src"
    (vllm_src / "requirements").mkdir(parents=True)
    (vllm_src / "requirements" / "common.txt").write_text("six\n", encoding="utf-8")

    return sail_root, vllm_src


@pytest.fixture
def cpu_patch_probe(tmp_path, cpu_diagnostic_roots):
    sail, upstream = cpu_diagnostic_roots
    return partial(
        post_merge.run_sdk_cpu_fast_check,
        sail_root=sail,
        vllm_src=upstream,
        verified_pin=VERIFIED_PIN,
        target_sha=_sha(901),
        output_json=tmp_path / "cpu-result.json",
    )


@pytest.mark.parametrize(
    ("contract_rc", "drift_rc", "limit", "expected_rc", "primary"),
    [
        (0, 0, "", 0, "none"),
        (1, 0, "", 1, "patch_contracts"),
        (0, 1, "", 1, "patch_drift"),
        (1, 1, "", 1, "patch_contracts"),
        (1, 2, "", 1, "patch_contracts"),
        (2, 1, "", 2, "patch_contracts"),
        (0, 2, "", 2, "patch_drift"),
        (1, None, "patch_contracts", 1, "patch_contracts"),
        (0, None, "patch_contracts", 0, "none"),
        (0, 1, "patch_drift", 1, "patch_drift"),
    ],
)
def test_cpu_patch_checks_are_independent(
    tmp_path,
    cpu_patch_probe,
    monkeypatch,
    capsys,
    contract_rc,
    drift_rc,
    limit,
    expected_rc,
    primary,
):
    result = tmp_path / "cpu-result.json"
    calls = []
    key = post_merge.opaque_target_id("vllm.changed")

    def run(cmd, **kwargs):
        if cmd[1] == "-c":
            rc = int(cmd[2] == "import sailify")
            return subprocess.CompletedProcess(cmd, rc, "", "")
        if cmd[1:3] == ["-m", "pytest"]:
            calls.append("patch_contracts")
            return subprocess.CompletedProcess(cmd, contract_rc, "vllm.contract", "")
        assert Path(cmd[1]).name == "check_patch_drift.py"
        calls.append("patch_drift")
        if drift_rc in (0, 1):
            Path(cmd[cmd.index("--json-output") + 1]).write_text(
                json.dumps(
                    {
                        "incremental_drifted": ["vllm.changed"] if drift_rc else [],
                        "known_soft_drifted": ["vllm.known"],
                        "reviewed_drifted": ["vllm.reviewed"],
                        "opaque_fingerprints": {key: "b" * 64},
                    }
                )
            )
        return subprocess.CompletedProcess(
            cmd, drift_rc, "", "ERROR: drift /tmp/private"
        )

    kernels = []
    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", run)
        mp.setattr(
            post_merge,
            "check_kernel_manifest_compatibility",
            lambda *a, **kw: kernels.append(True),
        )
        rc = cpu_patch_probe(max_stage=limit)
    assert calls == (
        ["patch_contracts"] if drift_rc is None else ["patch_contracts", "patch_drift"]
    )
    assert bool(kernels) == (not limit and expected_rc == 0)
    assert rc == expected_rc
    data = _read_json(result)
    assert data["stage"] == primary
    statuses = {0: "pass", 1: "fail", 2: "infra_error", None: "not_run"}
    assert data["status"] == statuses[expected_rc]
    checks = data["patch_checks"]
    assert checks["patch_contracts"]["status"] == statuses[contract_rc]
    assert checks["patch_drift"]["status"] == statuses[drift_rc]
    assert data["known_soft_drift_count"] == int(drift_rc in (0, 1))
    assert data["reviewed_drift_count"] == int(drift_rc in (0, 1))
    if expected_rc:
        assert "patch_fingerprints" not in data
        assert "reviewed_targets" not in data
    else:
        assert data["reviewed_targets"] == (
            [post_merge.opaque_target_id("vllm.reviewed")] if drift_rc == 0 else []
        )
        assert data["patch_fingerprints"] == ({key: "b" * 64} if drift_rc == 0 else {})
    assert not (tmp_path / "patch-drift-eval.json").exists()
    log = capsys.readouterr().err
    assert "/tmp/private" not in log + result.read_text()
    if contract_rc:
        assert data["target_signature"] == "vllm.contract"
        assert data["error_summary"] == "vllm.contract"
        assert "stage=patch_contracts" in log
    if drift_rc:
        assert "stage=patch_drift" in log
    if contract_rc == 1 and drift_rc in (0, 1):
        accepted = {key: "a" * 64}
        prior = _record_probe(None, _sha(899), patch_fingerprints=accepted)
        cursor = tmp_path / "prior.json"
        cursor.write_text(json.dumps(prior))
        public = tmp_path / "public"
        summary = tmp_path / "summary.md"
        assert (
            _cli_call(
                "publish",
                gear="probe",
                status="fail",
                sail_sha=_sha(900),
                upstream_sha=_sha(901),
                cpu_result_json=result,
                cursor_in=cursor,
                public_dir=public,
                step_summary=summary,
            )
            == 0
        )
        report = _read_json(public / "public-summary.json")
        assert report["triage"]["stage"] == "patch_contracts"
        assert report["checks"]["patch_drift"] == checks["patch_drift"]
        assert report["checks"]["patch_contracts"]["status"] == "fail"
        assert report["checks"]["reviewed_drift_count"] == 1
        assert "reviewed drift: " in summary.read_text()
        if drift_rc:
            assert checks["patch_drift"]["target_signature"] == "vllm.changed"
            assert "vllm.changed" in summary.read_text()
        assert "vllm.contract" in summary.read_text()
        updated = _read_json(public / "cursor.json")
        assert updated["patch_fingerprints"] == accepted
        assert updated["last_cpu_green_sha"] == prior["last_cpu_green_sha"]
        assert _read_json(cursor) == prior


@pytest.mark.parametrize("contract_rc", [0, 1])
@pytest.mark.parametrize("drift_rc", [0, 1])
@pytest.mark.parametrize(
    ("contents", "error"),
    [
        (None, "FileNotFoundError"),
        ('{"opaque_fingerprints":', "JSONDecodeError"),
        ('{"opaque_fingerprints": {"private-target": "bogus"}}', "ValueError"),
    ],
)
def test_invalid_drift_report_keeps_contract_result(
    tmp_path,
    cpu_patch_probe,
    monkeypatch,
    capsys,
    contract_rc,
    drift_rc,
    contents,
    error,
):
    result = tmp_path / "cpu-result.json"
    report = tmp_path / "patch-drift-eval.json"
    report.write_text('{"opaque_fingerprints": {}}')

    def run(cmd, **kwargs):
        if cmd[1] == "-m":
            return subprocess.CompletedProcess(cmd, contract_rc, "vllm.contract", "")
        if cmd[1].endswith("check_patch_drift.py"):
            assert not report.exists()
            if contents is not None:
                report.write_text(contents)
            return subprocess.CompletedProcess(
                cmd,
                drift_rc,
                "checking /tmp/private",
                "Traceback (most recent call last):\n"
                "ImportError: missing dependency at /tmp/private "
                "https://build:supersecret@internal.t-head.cn",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    rc = cpu_patch_probe()
    assert rc == (1 if contract_rc else 2)
    assert not report.exists()
    data = _read_json(result)
    assert data["stage"] == ("patch_contracts" if contract_rc else "patch_drift")
    assert data["patch_checks"]["patch_drift"]["status"] == "infra_error"
    assert "patch_fingerprints" not in data
    log = capsys.readouterr().err
    for channel in (log, result.read_text()):
        post_merge.assert_zero_sensitive_leaks(channel)
        for secret in (
            "supersecret",
            "internal.t-head.cn",
            "/tmp/private",
            "private-target",
        ):
            assert secret not in channel
    if contract_rc:
        assert data["error_summary"] == "vllm.contract"
    else:
        assert data["error_summary"].startswith("ImportError: missing dependency")
    for diagnostic in (log,) if contract_rc else (log, data["traceback_excerpt"]):
        assert "ImportError: missing dependency" in diagnostic
        assert f"rc={drift_rc}" in diagnostic
        assert "patch drift report" in diagnostic
        assert error in diagnostic


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("patch_contracts", OSError),
        ("patch_contracts", subprocess.TimeoutExpired),
        ("patch_drift", subprocess.TimeoutExpired),
    ],
)
def test_cpu_patch_checks_record_subprocess_errors(
    tmp_path, cpu_patch_probe, monkeypatch, capsys, stage, error
):
    result = tmp_path / "cpu-result.json"
    report = tmp_path / "patch-drift-eval.json"
    calls = []

    def run(cmd, **kwargs):
        if cmd[1] == "-c":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        check = "patch_contracts" if cmd[1] == "-m" else "patch_drift"
        calls.append(check)
        if check == "patch_drift":
            report.write_text('{"opaque_fingerprints": {}}')
        if check == stage:
            if error is subprocess.TimeoutExpired:
                assert kwargs["timeout"] > 0
                raise error(cmd, kwargs["timeout"])
            raise error("failed to launch /tmp/private")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert cpu_patch_probe() == 2
    assert calls == ["patch_contracts", "patch_drift"]
    assert not report.exists()
    data = _read_json(result)
    assert data["stage"] == stage
    assert data["status"] == "infra_error"
    assert "patch_fingerprints" not in data
    for check in calls:
        expected = "infra_error" if check == stage else "pass"
        assert data["patch_checks"][check]["status"] == expected
    for channel in (capsys.readouterr().err, result.read_text()):
        assert error.__name__ in channel
        assert "/tmp/private" not in channel
        post_merge.assert_zero_sensitive_leaks(channel)


def test_cpu_patch_checks_propagate_redaction_violation(
    tmp_path, cpu_patch_probe, monkeypatch, capsys
):
    result = tmp_path / "cpu-result.json"
    report = tmp_path / "patch-drift-eval.json"

    def run(cmd, **kwargs):
        if cmd[1].endswith("check_patch_drift.py"):
            report.write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def reject(*args, **kwargs):
        raise post_merge.RedactionViolationError("blocked")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(post_merge, "_parse_cpu_drift_report", reject)
    with pytest.raises(post_merge.RedactionViolationError, match="blocked"):
        cpu_patch_probe()
    assert not result.exists()
    assert not report.exists()
    assert not capsys.readouterr().err


def test_cpu_drift_report_legacy_fingerprints():
    target = "vllm.changed"
    sig, count, reviewed, fingerprints = post_merge._parse_cpu_drift_report(
        {
            "known_soft_drifted": [target],
            "fingerprints": {
                target: "a" * 64,
                "vllm.added": "additive",
                "vllm.removed": "missing",
            },
        },
        returncode=0,
    )
    assert (sig, count, reviewed) == ("patch_baseline", 1, 0)
    assert fingerprints == {
        post_merge.opaque_target_id(target): "a" * 64,
        post_merge.opaque_target_id("vllm.added"): "additive",
    }


@pytest.mark.parametrize(
    "fields",
    [
        {"incremental_drifted": ["vllm.changed"]},
        {"status": "incremental_drift"},
        {"removed": [None]},
        {"opaque_fingerprints": None, "fingerprints": {}},
    ],
)
def test_cpu_drift_report_rejects_invalid_success(fields):
    with pytest.raises(ValueError):
        post_merge._parse_cpu_drift_report(
            {"opaque_fingerprints": {}, **fields}, returncode=0
        )


def test_cpu_patch_checks_sanitize_targets(
    tmp_path, cpu_patch_probe, monkeypatch, capsys
):
    result = tmp_path / "cpu-result.json"
    target = "vllm.models.step5.attention"
    token = "ghp_" + "A" * 20
    opaque = f"opaque_target:{post_merge.opaque_target_id(target)}"

    def run(cmd, **kwargs):
        if cmd[1] == "-c":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1] == "-m":
            return subprocess.CompletedProcess(cmd, 1, f"vllm.{token}", "")
        Path(cmd[cmd.index("--json-output") + 1]).write_text(
            json.dumps({"removed": [target], "fingerprints": {target: "missing"}})
        )
        return subprocess.CompletedProcess(cmd, 1, f"REMOVED {target}", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert cpu_patch_probe() == 1
    data = _read_json(result)
    assert data["patch_checks"] == {
        "patch_contracts": {"status": "fail", "target_signature": "patch_contracts"},
        "patch_drift": {"status": "fail", "target_signature": opaque},
    }
    for channel in (capsys.readouterr().err, result.read_text()):
        assert opaque in channel
        assert target not in channel
        assert token not in channel
        post_merge.assert_zero_sensitive_leaks(channel)


def test_public_patch_checks_allowlist():
    checks = post_merge._public_patch_checks(
        {
            "patch_contracts": {"status": "pass", "traceback_excerpt": "/tmp/private"},
            "patch_drift": {"status": "fail", "target_signature": "/tmp/private"},
            "other": {"status": "pass"},
        }
    )
    assert checks == {
        "patch_contracts": {"status": "pass"},
        "patch_drift": {"status": "fail", "target_signature": "patch_drift"},
    }
    assert post_merge._public_patch_checks(None) == {
        "patch_contracts": {"status": "not_run"},
        "patch_drift": {"status": "not_run"},
    }


def test_sdk_cpu_check_redacts_tracebacks_and_keeps_pass_schema(
    tmp_path, monkeypatch, capsys, cpu_diagnostic_roots
):
    sail_root, vllm_src = cpu_diagnostic_roots
    pin_sha = "a" * 40
    cand_sha = "b" * 40
    prior = tmp_path / "cursor.json"
    prior.write_text(
        json.dumps(_record_probe(None, pin_sha, pin=pin_sha)), encoding="utf-8"
    )

    policy_path = tmp_path / "acceptance.json"
    policy_path.write_text("[]")
    check_sdk = partial(
        post_merge.run_sdk_cpu_fast_check,
        vllm_src=vllm_src,
        sail_root=sail_root,
        verified_pin=pin_sha,
        previous_baseline=prior,
        acceptance_file=policy_path,
    )
    # 1. Step 1 failure in `run_sdk_cpu_fast_check`: sanitized traceback in stderr & JSON
    fake_reg_py = tmp_path / "fake-reg-py.sh"
    _write_executable(
        fake_reg_py,
        """#!/usr/bin/env bash
cat >&2 <<'EOF'
Traceback (most recent call last):
  File "/home/runner/work/vllm-sail/vllm-sail/vllm_sail/patch/bugfix/async_llm_shutdown.py", line 40, in install
    from vllm.v1.engine.async_llm import AsyncLLM
  File "/tmp/post-merge-wheels/site-packages/vllm/v1/engine/async_llm.py", line 31, in <module>
    import missing_internal_pkg
ModuleNotFoundError: No module named 'missing_internal_pkg' from internal.t-head.cn and /tmp/secret-cache
EOF
exit 1
""",
    )
    cpu_fail_out = tmp_path / "cpu-step1-fail.json"
    capsys.readouterr()
    rc_step1 = check_sdk(
        target_sha=cand_sha, output_json=cpu_fail_out, python_exe=str(fake_reg_py)
    )
    assert rc_step1 == 1
    step1_err = capsys.readouterr().err
    assert "[cpu-fast-check]" in step1_err
    assert "Traceback (most recent call last):" in step1_err
    assert "ModuleNotFoundError: No module named 'missing_internal_pkg'" in step1_err
    assert 'File "vllm_sail/patch/bugfix/async_llm_shutdown.py"' in step1_err
    assert 'File "<site-packages>/vllm/v1/engine/async_llm.py"' in step1_err
    assert "t-head.cn" not in step1_err
    assert "/home/runner" not in step1_err
    assert "/tmp/secret-cache" not in step1_err
    post_merge.assert_zero_sensitive_leaks(step1_err)

    step1_raw = cpu_fail_out.read_text(encoding="utf-8")
    post_merge.assert_zero_sensitive_leaks(step1_raw)
    step1_payload = json.loads(step1_raw)
    assert step1_payload["status"] == "fail"
    assert step1_payload["stage"] == "plugin_registration"
    assert step1_payload["patch_checks"]["patch_contracts"]["status"] == "not_run"
    assert step1_payload["patch_checks"]["patch_drift"]["status"] == "not_run"
    assert step1_payload["target_signature"] == "vllm.v1.engine.async_llm"
    assert step1_payload["error_summary"].startswith(
        "ModuleNotFoundError: No module named 'missing_internal_pkg'"
    )
    assert "Traceback (most recent call last):" in step1_payload["traceback_excerpt"]

    # 2. `status == "pass"` keeps schema free of error_summary / traceback_excerpt
    pass_out = tmp_path / "cpu-pass.json"
    (sail_root / "tools" / "check_patch_drift.py").write_text(
        "import json, sys; from pathlib import Path\n"
        f"assert sys.argv[sys.argv.index('--verified-commit') + 1] == {pin_sha!r}\n"
        f"assert sys.argv[sys.argv.index('--candidate-commit') + 1] == {cand_sha!r}\n"
        f"assert sys.argv[sys.argv.index('--vllm-src') + 1] == {str(vllm_src.resolve())!r}\n"
        "assert '--fetch-missing' in sys.argv\n"
        "assert '--allow-known-soft-drift' in sys.argv\n"
        f"assert sys.argv[sys.argv.index('--acceptance-file') + 1] == {str(policy_path.resolve())!r}\n"
        "cursor = json.loads(Path(sys.argv[sys.argv.index('--previous-baseline') + 1]).read_text())\n"
        f"assert cursor['last_cpu_green_sha'] == {pin_sha!r}\n"
        "assert cursor['last_probe_record']['cpu_status'] == 'pass'\n"
        "p = Path(sys.argv[sys.argv.index('--json-output') + 1])\n"
        f"assert str(p) == {str(tmp_path.resolve() / 'patch-drift-eval.json')!r}\n"
        "p.write_text(json.dumps({'known_soft_drifted': [], 'opaque_fingerprints': {}}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_pass_py = tmp_path / "fake-pass-py.sh"
    _write_executable(
        fake_pass_py,
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-c" && "${{2:-}}" == "import sailify" ]]; then
  exit 1
fi
if [[ "${{1:-}}" == "-c" ]]; then
  exit 0
fi
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pytest" ]]; then
  exit 0
fi
exec {sys.executable} "$@"
""",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            post_merge, "check_kernel_manifest_compatibility", lambda *_a, **_kw: []
        )
        mp.chdir(sail_root)
        rc_pass = check_sdk(
            sail_root=Path("."),
            vllm_src=Path("../vllm-src"),
            previous_baseline=Path("../cursor.json"),
            acceptance_file=Path("../acceptance.json"),
            target_sha=cand_sha,
            output_json=Path("../cpu-pass.json"),
            python_exe=str(fake_pass_py),
        )
    assert rc_pass == 0
    pass_payload = _read_json(pass_out)
    assert pass_payload["status"] == "pass"
    assert "error_summary" not in pass_payload
    assert "traceback_excerpt" not in pass_payload

    # 5. Redaction completeness (URL userinfo, Basic auth, token in target_signature/header)
    fake_tok = "ghp_" + "AbCdEf0123456789AbCd"
    leak_reg_py = tmp_path / "fake-leak-reg.sh"
    _write_executable(
        leak_reg_py,
        f"""#!/usr/bin/env python3
import sys
sys.stderr.buffer.write(
    b"Traceback (most recent call last):\\n"
    b"  File \\"vllm_sail/patch/x.py\\", line 1\\n"
    b"RuntimeError: Authorization: Basic dXNlcjpwYXNzMTIz and Basic YWxpY2U6c2VjcmV0 vllm.{fake_tok.encode().decode()} "
    b"['curl', '-u', 'build:curlsecret123'] ['python3', '-u', 'script.py'] "
    b"and trailing invalid utf8: \\xff\\n"
)
raise SystemExit(1)
""",
    )
    leak_out = tmp_path / "cpu-leak-check.json"
    capsys.readouterr()
    rc_leak = check_sdk(
        target_sha=cand_sha, output_json=leak_out, python_exe=str(leak_reg_py)
    )
    assert rc_leak == 1
    leak_err = capsys.readouterr().err
    leak_json_raw = leak_out.read_text(encoding="utf-8")
    for channel in (leak_err, leak_json_raw):
        for secret in (
            "dXNlcjpwYXNzMTIz",
            "YWxpY2U6c2VjcmV0",
            "curlsecret123",
            fake_tok,
        ):
            assert secret not in channel
        post_merge.assert_zero_sensitive_leaks(channel)
    assert "python3" in leak_err and "script.py" in leak_err
    assert "target_signature=unspecified" in leak_err
    assert "\ufffd" in json.loads(leak_json_raw)["error_summary"]

    # Kernel manifest failures must report the missing Tier-A file.
    manifest_fail_out = tmp_path / "cpu-manifest-fail.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            post_merge,
            "check_kernel_manifest_compatibility",
            lambda *_a, **_kw: ["missing_tier_a_file:csrc/torch_bindings.cpp"],
        )
        capsys.readouterr()
        rc_manifest = check_sdk(
            target_sha=cand_sha,
            output_json=manifest_fail_out,
            python_exe=str(fake_pass_py),
        )
    assert rc_manifest == 1
    manifest_err = capsys.readouterr().err
    assert "missing_tier_a_file:csrc/torch_bindings.cpp" in manifest_err
    manifest_payload = _read_json(manifest_fail_out)
    assert (
        manifest_payload["error_summary"]
        == "missing_tier_a_file:csrc/torch_bindings.cpp"
    )


def test_dependency_and_bisect_failures_forward_sanitized_diagnostics(
    tmp_path, capsys, cpu_diagnostic_roots
):
    sail_root, vllm_src = cpu_diagnostic_roots
    # 3. `install_cpu_fast_check_deps` and `run_cpu_bisect_probe` failures emit diagnostics
    bad_pip_py = tmp_path / "fake-bad-pip.sh"
    _write_executable(
        bad_pip_py,
        """#!/usr/bin/env bash
echo "ERROR: No matching distribution found for ghostpkg from host.t-head.cn" >&2
exit 1
""",
    )
    deps_fail_out = tmp_path / "deps-fail.json"
    capsys.readouterr()
    rc_deps = post_merge.install_cpu_fast_check_deps(
        vllm_src=vllm_src,
        sail_root=sail_root,
        output_json=deps_fail_out,
        python_exe=str(bad_pip_py),
    )
    assert rc_deps == 2
    assert (
        "ERROR: No matching distribution found for ghostpkg" in capsys.readouterr().err
    )
    deps_payload = _read_json(deps_fail_out)
    assert deps_payload["error_summary"].startswith(
        "ERROR: No matching distribution found for ghostpkg"
    )
    post_merge.assert_zero_sensitive_leaks(deps_fail_out.read_text(encoding="utf-8"))

    # Init small git repo for `run_cpu_bisect_probe` and CLI `bisect`
    bisect_repo = _init_git_repo(tmp_path / "bisect-repo")
    (bisect_repo / "requirements").mkdir(parents=True)
    (bisect_repo / "requirements" / "common.txt").write_text("six\n", encoding="utf-8")
    base_sha = _commit(bisect_repo, "base")
    (bisect_repo / "f.txt").write_text("x\n", encoding="utf-8")
    red_sha = _commit(bisect_repo, "red")

    probe_out = tmp_path / "probe-fail.json"
    capsys.readouterr()
    rc_probe = post_merge.run_cpu_bisect_probe(
        vllm_repo=bisect_repo,
        sail_root=sail_root,
        candidate_sha=base_sha,
        verified_pin=base_sha,
        pip_index_url="https://mirrors.example/simple",
        output_json=probe_out,
        python_exe=str(bad_pip_py),
    )
    assert rc_probe == 1
    assert (
        "ERROR: No matching distribution found for ghostpkg" in capsys.readouterr().err
    )
    probe_payload = _read_json(probe_out)
    assert "ghostpkg" in probe_payload["error_summary"]

    # 4. `bisect` CLI `_shell_probe` forwards sanitized stderr when probe fails
    init_red = tmp_path / "init-red.json"
    init_red.write_text(
        json.dumps(
            {
                "status": "fail",
                "stage": "plugin_registration",
                "target_signature": "vllm.v1.engine.async_llm",
                "is_public_plugin_interface": False,
            }
        ),
        encoding="utf-8",
    )
    bisect_out = tmp_path / "bisect-res.json"
    probe_script = (
        "python3 -c 'import json, os, sys; from pathlib import Path; "
        'sys.stderr.write("Traceback (most recent call last):\\n  File \\"/home/runner/vllm_sail/x.py\\", line 1, in <module>\\nImportError: missing boom from a.t-head.cn\\n"); '
        'Path(os.environ["PROBE_RESULT_JSON"]).write_text(json.dumps({"status": "fail", "stage": "plugin_registration", "target_signature": "vllm.v1.engine.async_llm"})); '
        "raise SystemExit(1)'"
    )
    capsys.readouterr()
    rc_bisect = _cli_call(
        "bisect",
        vllm_repo=bisect_repo,
        last_green_sha=base_sha,
        red_sha=red_sha,
        probe_cmd=probe_script,
        initial_red_json=init_red,
        output_json=bisect_out,
    )
    assert rc_bisect == 0
    bisect_err = capsys.readouterr().err
    assert f"[bisect-probe sha={base_sha[:12]}]" in bisect_err
    assert "ImportError: missing boom" in bisect_err
    assert "t-head.cn" not in bisect_err
    assert "/home/runner" not in bisect_err

    # Non-UTF-8 byte in deps install
    bad_utf8_out = tmp_path / "deps-bad-utf8.json"
    bad_utf8_pip = tmp_path / "fake-bad-utf8-pip.sh"
    _write_executable(
        bad_utf8_pip,
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.buffer.write(b'pip broken bytes \\xff\\n')\n"
        "raise SystemExit(1)\n",
    )
    capsys.readouterr()
    assert (
        post_merge.install_cpu_fast_check_deps(
            vllm_src=vllm_src,
            sail_root=sail_root,
            output_json=bad_utf8_out,
            python_exe=str(bad_utf8_pip),
        )
        == 2
    )
    assert "\ufffd" in capsys.readouterr().err
    assert bad_utf8_out.is_file()

    empty_wheels_dir = tmp_path / "empty-wheels"
    empty_wheels_dir.mkdir()
    missing_whl_py = tmp_path / "fake-ok-pip-py.sh"
    _write_executable(
        missing_whl_py,
        f'#!/usr/bin/env bash\nif [[ "$1" == "-c" ]]; then exec "{sys.executable}" -S "$@"; fi\n',
    )
    missing_whl_out = tmp_path / "probe-missing-whl.json"
    capsys.readouterr()
    assert (
        post_merge.run_cpu_bisect_probe(
            vllm_repo=bisect_repo,
            sail_root=sail_root,
            candidate_sha=base_sha,
            verified_pin=base_sha,
            sail_wheels_dir=empty_wheels_dir,
            output_json=missing_whl_out,
            python_exe=str(missing_whl_py),
        )
        == 2
    )
    whl_err = capsys.readouterr().err
    assert "No SAIL wheel" in whl_err
    assert "No SAIL wheel" in _read_json(missing_whl_out)["error_summary"]

    # Silent subprocess writing only JSON diagnostic + host path target_signature is forwarded & sanitized
    silent_probe_cmd = (
        "python3 -c 'import json, os; from pathlib import Path; "
        'Path(os.environ["PROBE_RESULT_JSON"]).write_text(json.dumps({'
        '"status": "fail", "stage": "plugin_registration", '
        '"target_signature": "/home/runner/secret/mod.py", '
        '"error_summary": "RuntimeError: silent json diagnostic", '
        '"traceback_excerpt": "Traceback (most recent call last):\\nRuntimeError: silent json diagnostic"})); '
        "raise SystemExit(1)'"
    )
    capsys.readouterr()
    assert (
        _cli_call(
            "bisect",
            vllm_repo=bisect_repo,
            last_green_sha=base_sha,
            red_sha=red_sha,
            probe_cmd=silent_probe_cmd,
            initial_red_json=init_red,
            output_json=bisect_out,
        )
        == 0
    )
    silent_err = capsys.readouterr().err
    assert "RuntimeError: silent json diagnostic" in silent_err
    assert "/home/runner" not in silent_err
    assert "target_signature=unspecified" in silent_err


def _run_sdk_shim(check_code, fake_site, **env):
    shim_dir = fake_site.parent / "shim"
    shim_dir.mkdir()
    (shim_dir / "sitecustomize.py").write_text(
        post_merge._CPU_FAST_CHECK_NVML_SHIM, encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd="/tmp",
        env={
            **os.environ,
            **env,
            "PYTHONPATH": f"{shim_dir}{os.pathsep}{fake_site}",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.parametrize("nvml_present", [False, True])
def test_run_sdk_cpu_fast_check_nvml_shim_handles_missing_library_and_preserves_working_nvml(
    tmp_path: Path, nvml_present: bool
) -> None:
    """Scoped NVML shim supplies stub device metadata only when NVML is unavailable."""
    fake_site = tmp_path / "site"
    pkg = fake_site / "vllm" / "third_party"
    pkg.mkdir(parents=True)
    (fake_site / "vllm" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    if nvml_present:
        pynvml_src = (
            "def nvmlInit(): return None\n"
            "def nvmlShutdown(): return None\n"
            "def nvmlDeviceGetHandleByIndex(i): return i\n"
            "def nvmlDeviceGetName(h): return 'Real-PPU-890P'\n"
            "def nvmlDeviceGetCudaComputeCapability(h): return (9, 0)\n"
        )
    else:
        pynvml_src = (
            "class NVMLError_LibraryNotFound(Exception): pass\n"
            "def nvmlInit(): raise NVMLError_LibraryNotFound('NVML Shared Library Not Found')\n"
            "def nvmlShutdown(): raise RuntimeError('should be shimmed')\n"
        )
    (pkg / "pynvml.py").write_text(pynvml_src, encoding="utf-8")

    check_code = (
        "import json\n"
        "from vllm.third_party import pynvml\n"
        "pynvml.nvmlInit()\n"
        "h = pynvml.nvmlDeviceGetHandleByIndex(0)\n"
        "name = pynvml.nvmlDeviceGetName(h)\n"
        "cap = pynvml.nvmlDeviceGetCudaComputeCapability(h)\n"
        "is_hopper = ('NVIDIA H' in name) or (cap[0] >= 9)\n"
        "pynvml.nvmlShutdown()\n"
        "print(json.dumps({'name': name, 'cap': list(cap), 'is_hopper': is_hopper}))\n"
    )
    result = _run_sdk_shim(check_code, fake_site)
    if nvml_present:
        assert result == {"name": "Real-PPU-890P", "cap": [9, 0], "is_hopper": True}
    else:
        assert result == {"name": "PPU-CPU-Probe", "cap": [8, 9], "is_hopper": False}


@pytest.mark.parametrize("torchvision_present", [False, True])
def test_run_sdk_cpu_fast_check_companion_shim_handles_absent_torchvision_and_preserves_installed(
    tmp_path: Path, torchvision_present: bool
) -> None:
    """Companion shim stubs absent torchvision/torchaudio without masking real installs."""
    fake_site = tmp_path / "site"
    fake_site.mkdir()
    if torchvision_present:
        tv_pkg = fake_site / "torchvision"
        tv_pkg.mkdir()
        (tv_pkg / "__init__.py").write_text(
            "__version__ = '0.28.0-real'\n", encoding="utf-8"
        )
        (tv_pkg / "transforms.py").write_text(
            "InterpolationMode = 'REAL_MODE'\n", encoding="utf-8"
        )
        check_code = (
            "import json\n"
            "import torchvision\n"
            "from torchvision.transforms import InterpolationMode\n"
            "missing_raised = False\n"
            "try:\n"
            "    import torchvision.nonexistent_submod  # noqa: F401\n"
            "except ModuleNotFoundError:\n"
            "    missing_raised = True\n"
            "print(json.dumps({\n"
            "    'version': torchvision.__version__,\n"
            "    'mode': InterpolationMode,\n"
            "    'missing_raised': missing_raised,\n"
            "}))\n"
        )
    else:
        check_code = (
            "import json\n"
            "import torchaudio\n"
            "import torchvision\n"
            "import torchvision.transforms.v2.functional as tv_v2_f\n"
            "from torchvision.transforms import InterpolationMode\n"
            "other_missing_raised = False\n"
            "try:\n"
            "    import totally_nonexistent_pkg_for_test  # noqa: F401\n"
            "except ModuleNotFoundError:\n"
            "    other_missing_raised = True\n"
            "print(json.dumps({\n"
            "    'version': torchvision.__version__,\n"
            "    'ta_version': torchaudio.__version__,\n"
            "    'mode': InterpolationMode.BICUBIC.value,\n"
            "    'v2_mode': tv_v2_f.InterpolationMode.NEAREST.value,\n"
            "    'other_missing_raised': other_missing_raised,\n"
            "}))\n"
        )

    result = _run_sdk_shim(check_code, fake_site, PYTHONNOUSERSITE="1")
    if torchvision_present:
        assert result == {
            "version": "0.28.0-real",
            "mode": "REAL_MODE",
            "missing_raised": True,
        }
    else:
        assert result == {
            "version": "0.0.0+cpu-stub",
            "ta_version": "0.0.0+cpu-stub",
            "mode": "bicubic",
            "v2_mode": "nearest",
            "other_missing_raised": True,
        }


@pytest.mark.parametrize("triton_importable", [False, True])
def test_run_sdk_cpu_fast_check_triton_shim_enables_has_triton_only_when_triton_importable(
    tmp_path: Path, triton_importable: bool
) -> None:
    """Triton shim keeps HAS_TRITON enabled on CPU SDK pods only when Triton imports."""
    fake_site = tmp_path / "site"
    triton_utils_dir = fake_site / "vllm" / "triton_utils"
    triton_utils_dir.mkdir(parents=True)
    (fake_site / "vllm" / "__init__.py").write_text("", encoding="utf-8")
    (triton_utils_dir / "__init__.py").write_text("", encoding="utf-8")
    (triton_utils_dir / "importing.py").write_text(
        "HAS_TRITON = False\n", encoding="utf-8"
    )
    if triton_importable:
        for rel, content in (
            ("triton/__init__.py", ""),
            ("triton/language/__init__.py", ""),
            ("triton/language/core.py", "_aggregate = object()\n"),
            ("triton/language/extra/__init__.py", ""),
            ("triton/language/extra/libdevice.py", ""),
            ("triton/experimental/__init__.py", ""),
            ("triton/experimental/gluon/__init__.py", ""),
            ("triton/experimental/gluon/language.py", ""),
        ):
            target = fake_site / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    check_code = (
        "import json\n"
        "from vllm.triton_utils import importing\n"
        "print(json.dumps({'has_triton': importing.HAS_TRITON}))\n"
    )
    assert _run_sdk_shim(check_code, fake_site, PYTHONNOUSERSITE="1") == {
        "has_triton": triton_importable
    }


def _install_fake_dist(site, name, version, module, source=""):
    normalized = name.replace("-", "_")
    for old in site.glob(f"{normalized}-*.dist-info"):
        shutil.rmtree(old)
    info = site / f"{normalized}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )
    path = site.joinpath(*module.split(".")).with_suffix(".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return info


@pytest.fixture
def numpy_probe_site(tmp_path):
    """Run the real probe with only the synthetic site and the standard library."""
    site = tmp_path / "site"
    site.mkdir()
    python = tmp_path / "probe-python"
    _write_executable(
        python,
        '#!/bin/bash\nset -eu\n[[ "$1" == -c && "$PWD" -ef /tmp && -z "${PYTHONPATH+x}" ]]\n'
        f'exec env PYTHONPATH="{site}" "{sys.executable}" -BS "$@"\n',
    )
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("# Image constraints\n")

    def ensure():
        return post_merge._ensure_numpy_binary_compat(
            py_exe=str(python),
            cwd=tmp_path,
            base_env={
                **os.environ,
                "PIP_CONSTRAINT": str(constraints),
                "PYTHONPATH": ".",
            },
            eff_idx="https://mirror.example/simple",
            output_json=tmp_path / "result.json",
            timeout_sec=321,
        )

    return site, ensure


def test_numpy_guard_batches_all_installed_floor_upgrades(
    numpy_probe_site, tmp_path, monkeypatch
):
    site, ensure = numpy_probe_site
    _install_fake_dist(site, "numpy", "2.4.0", "numpy")
    packages = [
        ("scipy", "1.11.3", "1.14.1", "scipy.optimize"),
        ("scikit-learn", "1.3.2", "1.5.0", "sklearn.metrics"),
        ("joblib", "1.1.1", "1.2.0", "joblib"),
        ("numba", "0.59.1", "0.60.0", "numba"),
        ("llvmlite", "0.42.0", "0.43.0", "llvmlite.binding"),
        ("resampy", "0.4.2", "0.4.3", "resampy"),
        ("tifffile", "2022.10.10", "2024.5.10", "tifffile"),
    ]
    for name, old, _, module in packages:
        body = (
            'raise ValueError("numpy.dtype size changed")'
            if name == "scikit-learn"
            else ""
        )
        _install_fake_dist(site, name, old, module, body)

    calls = []
    guard_texts = []

    def upgrade(cmd, *, cwd, env, timeout_sec):
        calls.append(cmd[1:])
        assert cwd == str(tmp_path) and timeout_sec == 321
        assert env["PIP_CONSTRAINT"] == str(tmp_path / "constraints.txt")
        c_idx = cmd.index("-c")
        guard_texts.append(Path(cmd[c_idx + 1]).read_text(encoding="utf-8"))
        for name, _, floor, module in packages:
            _install_fake_dist(site, name, floor, module, 'print("import chatter")')
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(post_merge, "_run_pip_install_with_retry", upgrade)
    assert ensure() == 0
    specs = sorted(f"{name}>={floor}" for name, _, floor, _ in packages)
    assert len(calls) == 1
    assert calls[0][:6] == [
        "-m",
        "pip",
        "install",
        "-q",
        "--index-url",
        "https://mirror.example/simple",
    ]
    assert calls[0][6] == "-c"
    assert calls[0][8:] == ["--upgrade", *specs]
    assert guard_texts == ["numpy===2.4.0\n"]


@pytest.mark.parametrize(
    ("np_ver", "sklearn_ver", "broken_import", "expected_rc"),
    [
        (None, "1.3.2", True, 0),
        ("2.4.0", "1.5.0", False, 0),
        ("1.26.4", "1.3.2", False, 0),
        ("2.4.0", "1.3.2", False, 1),
        ("2.4.0", "1.5.0", True, 1),
        ("1.26.4", "1.3.2", True, 1),
    ],
)
def test_numpy_guard_respects_installed_versions_imports_and_constraints(
    numpy_probe_site, tmp_path, np_ver, sklearn_ver, broken_import, expected_rc
):
    site, ensure = numpy_probe_site
    (tmp_path / "constraints.txt").write_text(
        "# Comment\n\n-r ignored.txt\n--no-index\n  Scikit_LEARN <2  # keep\n"
    )
    if np_ver:
        _install_fake_dist(site, "numpy", np_ver, "numpy")
    _install_fake_dist(
        site,
        "scikit-learn",
        sklearn_ver,
        "sklearn.metrics",
        'raise ValueError("import failed")' if broken_import else "",
    )
    # The fixture's interpreter rejects any pip call.
    assert ensure() == expected_rc
    if expected_rc:
        result = _read_json(tmp_path / "result.json")
        assert result["status"] == "fail"
        assert "scikit-learn==" in result["error_summary"]


@pytest.mark.parametrize("name, expected_rc", [("mystery-ext", 0), ("deep-gemm", 1)])
def test_numpy_guard_detects_unlisted_binary_abi_failure(
    numpy_probe_site, tmp_path, monkeypatch, name, expected_rc
):
    site, ensure = numpy_probe_site
    _install_fake_dist(site, "numpy", "2.4.0", "numpy")
    package = name.replace("-", "_")
    info = _install_fake_dist(
        site,
        name,
        "0.1.0",
        f"{package}.__init__",
        'raise ValueError("numpy.dtype size changed, may indicate binary incompatibility. '
        'Expected 96 from C header, got 88 from PyObject")',
    )
    native = f"{package}/_native.cpython-312-x86_64-linux-gnu.so"
    (site / native).write_bytes(b"\x00numpy.dtype size changed\x00")
    (info / "RECORD").write_text(f"{native},,\n")
    calls = []

    def upgrade(cmd, **kwargs):
        calls.append(cmd[cmd.index("--upgrade") + 1 :])
        (site / native).unlink()
        _install_fake_dist(site, name, "0.2.0", f"{package}.__init__")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(post_merge, "_run_pip_install_with_retry", upgrade)
    assert ensure() == expected_rc
    assert calls == ([[name]] if expected_rc == 0 else [])
    if expected_rc:
        result = _read_json(tmp_path / "result.json")
        assert result["status"] == "fail"
        assert "numpy.dtype size changed" in result["error_summary"]


def test_numpy_guard_never_upgrades_broken_torch_interop(numpy_probe_site, tmp_path):
    site, ensure = numpy_probe_site
    _install_fake_dist(
        site,
        "numpy",
        "2.4.0",
        "numpy",
        "float32 = float\ndef zeros(n, dtype): return []",
    )
    _install_fake_dist(
        site,
        "torch",
        "2.13.0",
        "torch",
        "def from_numpy(a): raise RuntimeError('no bridge')",
    )
    _install_fake_dist(site, "joblib", "1.1.1", "joblib")
    assert ensure() == 1
    result = _read_json(tmp_path / "result.json")
    assert result["status"] == "fail"
    assert "torch==2.13.0 interop" in result["error_summary"]


def test_numpy_scanner_filters_files_and_scans_all_modules_past_16mib(
    tmp_path, monkeypatch
):
    info = _install_fake_dist(tmp_path, "codec", "1.0", "codec.__init__")
    records = [
        "codec/bundled.libs/lib.so",
        "codec/tests/fixture.so",
        "codec/test/fixture.so",
        "codec/__pycache__/fixture.so",
        "codec/non-package/lib.so",
        "codec/not-python.so",
        "codec/plugin.pyd",
        "codec/no_marker.so",
        "codec/plugins/boundary.abi3.so",
        *(f"codec/plugins/mod{i}.abi3.so" for i in range(10)),
    ]
    for record in records:
        path = tmp_path / record
        path.parent.mkdir(parents=True, exist_ok=True)
        if "no_marker" in record:
            content = b""
        elif record.endswith("boundary.abi3.so"):
            # Straddle the 1 MiB chunk read boundary.
            content = b"\x00" * (1024 * 1024 - 10) + b"numpy.core._multiarray_umath"
        elif record.endswith("mod9.abi3.so"):
            # Regression: markers beyond 16 MiB must still be detected.
            content = b"\x00" * (17 * 1024 * 1024) + b"numpy.core._multiarray_umath"
        else:
            content = b"numpy.core.multiarray"
        path.write_bytes(content)
    (info / "RECORD").write_text("".join(f"{record},,\n" for record in records))
    probed = []
    fail_on_mod9 = False

    def import_ext(mod):
        probed.append(mod)
        if fail_on_mod9 and mod == "codec.plugins.mod9":
            raise ValueError("numpy.dtype size changed")
        if mod.startswith("codec.plugins."):
            raise ImportError("unrelated missing codec library")

    monkeypatch.setattr(post_merge, "import_module", import_ext)
    dist = importlib.metadata.PathDistribution(info)
    assert post_merge._numpy_abi_failure(dist) == ""
    assert set(probed) == {
        "codec",
        "codec.plugins",
        "codec.plugins.boundary",
        *(f"codec.plugins.mod{i}" for i in range(10)),
    }

    fail_on_mod9 = True
    err = post_merge._numpy_abi_failure(dist)
    assert "codec.plugins.mod9" in err and "numpy.dtype size changed" in err


def test_numpy_guard_fails_closed_when_torch_interop_missing_zeros(
    numpy_probe_site, tmp_path
):
    site, ensure = numpy_probe_site
    _install_fake_dist(site, "numpy", "2.4.0", "numpy", "")
    _install_fake_dist(site, "torch", "2.13.0", "torch", "def from_numpy(a): return a")
    assert ensure() == 1
    result = _read_json(tmp_path / "result.json")
    assert result["status"] == "fail"
    assert "torch==2.13.0 interop" in result["error_summary"]


@pytest.mark.parametrize("directive", ["-c", "-r", "--constraint="])
def test_numpy_guard_respects_nested_and_cyclic_constraints_in_both_entrypoints(
    tmp_path, monkeypatch, directive
):
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0, raising=False)
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "empty")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")

    inner = tmp_path / "inner.txt"
    inner.write_text("joblib < 2\n-c cycle.txt\n", encoding="utf-8")
    cycle = tmp_path / "cycle.txt"
    cycle.write_text("-c inner.txt\n", encoding="utf-8")
    outer = tmp_path / "constraints.txt"
    if directive.endswith("="):
        outer.write_text(f"{directive}inner.txt\n", encoding="utf-8")
    else:
        outer.write_text(f"{directive} inner.txt\n", encoding="utf-8")
    monkeypatch.setenv("PIP_CONSTRAINT", str(outer))

    sail_root = tmp_path / "sail"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text("pytest\n", encoding="utf-8")
    vllm_src = tmp_path / "vllm-src"
    (vllm_src / "requirements").mkdir(parents=True)
    (vllm_src / "requirements" / "common.txt").write_text("numpy\n", encoding="utf-8")

    fake_site = tmp_path / "fake-site"
    fake_site.mkdir()
    _install_fake_dist(fake_site, "numpy", "2.4.0", "numpy", "")
    _install_fake_dist(fake_site, "joblib", "1.1.1", "joblib", "")

    pip_log = tmp_path / "pip-calls.log"
    fake_py = tmp_path / "fake-py.sh"
    _write_executable(
        fake_py,
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
  printf '%s\\n' "$*" >> "{pip_log}"
  exit 0
fi
if [[ "${{1:-}}" == "-c" ]]; then
  exec env PYTHONPATH="{fake_site}" {sys.executable} -BS "$@"
fi
exec {sys.executable} "$@"
""",
    )

    deps_out = tmp_path / "deps-nested.json"
    assert (
        post_merge.install_cpu_fast_check_deps(
            vllm_src=vllm_src,
            sail_root=sail_root,
            pip_index_url="https://mirrors.example/simple",
            output_json=deps_out,
            python_exe=str(fake_py),
        )
        == 1
    )
    assert not any("--upgrade" in ln for ln in pip_log.read_text().splitlines())
    assert "joblib==" in _read_json(deps_out)["error_summary"]

    bisect_repo = _init_git_repo(tmp_path / "bisect-repo")
    (bisect_repo / "requirements").mkdir(parents=True)
    (bisect_repo / "requirements" / "common.txt").write_text(
        "numpy\n", encoding="utf-8"
    )
    cand_sha = _commit(bisect_repo, "init")

    pip_log.unlink(missing_ok=True)
    sdk_calls = []
    bisect_out = tmp_path / "bisect-nested.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            post_merge,
            "run_sdk_cpu_fast_check",
            lambda **kw: sdk_calls.append(kw["target_sha"]) or 0,
        )
        assert (
            post_merge.run_cpu_bisect_probe(
                vllm_repo=bisect_repo,
                sail_root=sail_root,
                candidate_sha=cand_sha,
                verified_pin=cand_sha,
                pip_index_url="https://mirrors.example/simple",
                output_json=bisect_out,
                python_exe=str(fake_py),
            )
            == 1
        )
    assert sdk_calls == []
    assert not any("--upgrade" in ln for ln in pip_log.read_text().splitlines())
    assert "joblib==" in _read_json(bisect_out)["error_summary"]


@pytest.mark.parametrize("mutate_numpy", [False, True])
def test_numpy_guard_pins_protected_versions_and_rejects_transitive_drift(
    numpy_probe_site, tmp_path, monkeypatch, mutate_numpy
):
    site, ensure = numpy_probe_site
    (tmp_path / "constraints.txt").write_text("torch===2.13.0\n", encoding="utf-8")
    _install_fake_dist(
        site,
        "numpy",
        "1.26.4",
        "numpy",
        "float32 = float\ndef zeros(n, dtype): return []",
    )
    _install_fake_dist(
        site, "torch", "2.13.0", "torch", "def from_numpy(a): return a\n"
    )
    _install_fake_dist(
        site, "scipy", "1.11.3", "scipy.optimize", 'raise ValueError("broken")'
    )
    # Attach numpy-like numpy() method expectation cleanly.
    (site / "torch.py").write_text(
        "class _T:\n    def numpy(self): return []\ndef from_numpy(a): return _T()\n",
        encoding="utf-8",
    )

    guard_contents = []

    def upgrade(cmd, *, cwd, env, timeout_sec):
        assert env["PIP_CONSTRAINT"] == str(tmp_path / "constraints.txt")
        c_idx = cmd.index("-c")
        guard_contents.append(Path(cmd[c_idx + 1]).read_text(encoding="utf-8"))
        _install_fake_dist(site, "scipy", "1.17.0", "scipy.optimize", "")
        if mutate_numpy:
            _install_fake_dist(
                site,
                "numpy",
                "2.4.6",
                "numpy",
                "float32 = float\ndef zeros(n, dtype): return []",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(post_merge, "_run_pip_install_with_retry", upgrade)
    rc = ensure()
    assert guard_contents == ["numpy===1.26.4\ntorch===2.13.0\n"]
    if mutate_numpy:
        assert rc == 1
        result = _read_json(tmp_path / "result.json")
        assert result["status"] == "fail"
        assert "numpy: 1.26.4 -> 2.4.6" in result["error_summary"]
    else:
        assert rc == 0


@pytest.mark.parametrize("reprobe", [False, True])
@pytest.mark.parametrize(
    "rc,ok,specs",
    [
        (0, None, []),  # No JSON on stdout
        (10, None, []),
        (0, False, []),
        (0, True, ["joblib"]),
        (10, False, []),
        (10, False, ["--no-deps"]),
        (10, False, ["FLASH_Attn.3>=1"]),
        (10, False, ["Custom__Pkg"]),
    ],
)
def test_numpy_guard_rejects_invalid_reports_and_upgrade_specs(
    numpy_probe_site, tmp_path, monkeypatch, rc, ok, specs, reprobe
):
    _, ensure = numpy_probe_site
    (tmp_path / "constraints.txt").write_text("custom-pkg===1.0\n")
    valid = dict(
        ok=False,
        upgrade_specs=["joblib"],
        protected_failures=[],
        diagnostics=[],
        protected_versions={"numpy": "2.4.0"},
    )
    replies = [(10, json.dumps(valid))] if reprobe else []
    payload = {**valid, "ok": ok, "upgrade_specs": specs}
    replies.append((rc, "" if ok is None else json.dumps(payload)))
    installs = []

    def run(cmd, **kwargs):
        if "--upgrade" in cmd:
            installs.append(cmd[cmd.index("--upgrade") + 1 :])
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert kwargs["cwd"] == "/tmp" and kwargs["timeout"] == 120
        status, stdout = replies.pop(0)
        return subprocess.CompletedProcess(cmd, status, stdout, "")

    monkeypatch.setattr(post_merge.subprocess, "run", run)
    assert ensure() == 1
    assert installs == ([["joblib"]] if reprobe else [])
    assert not replies
    result = _read_json(tmp_path / "result.json")
    assert (result["status"], result["stage"]) == ("fail", "wheel_build")


@pytest.mark.parametrize("timeout_at", ["probe", "upgrade", "reprobe"])
def test_numpy_guard_timeout_is_infra_error(
    numpy_probe_site, tmp_path, monkeypatch, timeout_at
):
    _, ensure = numpy_probe_site
    phases = []

    def run(cmd, **kwargs):
        phase = "upgrade" if "--upgrade" in cmd else "reprobe" if phases else "probe"
        phases.append(phase)
        if phase == timeout_at:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        if phase == "upgrade":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        report = dict(
            ok=False,
            upgrade_specs=["joblib"],
            protected_failures=[],
            diagnostics=[],
            protected_versions={"numpy": "2.4.0"},
        )
        return subprocess.CompletedProcess(cmd, 10, json.dumps(report), "")

    monkeypatch.setattr(post_merge.subprocess, "run", run)
    assert ensure() == 2
    assert phases[-1] == timeout_at
    result = _read_json(tmp_path / "result.json")
    assert result["status"] == "infra_error"
    assert "timed out" in result["error_summary"]


def _set_scipy_probe_packages(
    fake_site, *, numpy_ver: str | None, scipy_ver: str | None, scipy_mode: str
) -> None:
    shutil.rmtree(fake_site)
    fake_site.mkdir()
    if numpy_ver is not None:
        _install_fake_dist(
            fake_site, "numpy", numpy_ver, "numpy", "inf = float('inf')\n"
        )
    if scipy_ver is not None:
        if scipy_mode == "ok":
            body = "from numpy import inf\n"
        elif scipy_mode == "inf_error":
            body = "from numpy import Inf\n"
        elif scipy_mode == "sigterm":
            body = "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n"
        else:
            body = "raise RuntimeError('post-upgrade still broken at internal.t-head.cn')\n"
        _install_fake_dist(fake_site, "scipy", scipy_ver, "scipy.optimize", body)


def test_cpu_deps_and_bisect_probe_upgrade_incompatible_scipy_after_numpy2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upgrade stale scipy via real Python metadata/import probe when NumPy 2 breaks scipy.optimize, and fail closed on probe crashes."""
    monkeypatch.setattr(post_merge, "_PIP_RETRY_BASE_S", 0.0, raising=False)
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "empty")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    constraint_file = tmp_path / "image-constraints.txt"
    constraint_file.write_text("torch===2.13.0\n", encoding="utf-8")
    monkeypatch.setenv("PIP_CONSTRAINT", str(constraint_file))

    sail_root = tmp_path / "sail"
    (sail_root / "requirements").mkdir(parents=True)
    (sail_root / "requirements" / "dev.txt").write_text("pytest\n", encoding="utf-8")
    vllm_src = tmp_path / "vllm-src"
    (vllm_src / "requirements").mkdir(parents=True)
    (vllm_src / "requirements" / "common.txt").write_text("numpy\n", encoding="utf-8")

    fake_site = tmp_path / "fake-site"
    fake_site.mkdir()

    pip_log = tmp_path / "pip-calls.log"
    state_file = tmp_path / "scipy-state.txt"
    fake_py = tmp_path / "fake-py.sh"
    _write_executable(
        fake_py,
        f"""#!/usr/bin/env bash
set -euo pipefail
mode="$(cat "{state_file}")"
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pip" ]]; then
  if [[ "${{PIP_CONSTRAINT:-}}" != "{constraint_file}" ]]; then
    echo "PIP_CONSTRAINT mismatch: ${{PIP_CONSTRAINT:-unset}}" >&2
    exit 1
  fi
  printf '%s\\n' "$*" >> "{pip_log}"
  if [[ "$mode" == "broken_upgrade_infra" && "$*" == *"scipy>=1.14.1"* ]]; then
    echo "ERROR: Could not install packages due to an OSError: Temporary failure in name resolution" >&2
    exit 1
  fi
  if [[ "$*" == *"scipy>=1.14.1"* ]]; then
    if [[ "$mode" == "broken_fixable" ]]; then
      {sys.executable} -c "from pathlib import Path; fs=Path('{fake_site}'); (fs/'scipy'/'optimize.py').write_text('from numpy import inf\\n')"
      mv "{fake_site}"/scipy-*.dist-info "{fake_site}/scipy-1.14.1.dist-info"
      printf 'Metadata-Version: 2.1\\nName: scipy\\nVersion: 1.14.1\\n' > "{fake_site}/scipy-1.14.1.dist-info/METADATA"
      printf 'upgraded' > "{state_file}"
    elif [[ "$mode" == "reprobe_sigterm" ]]; then
      {sys.executable} -c "from pathlib import Path; fs=Path('{fake_site}'); (fs/'scipy'/'optimize.py').write_text('import os, signal\\nos.kill(os.getpid(), signal.SIGTERM)\\n')"
    elif [[ "$mode" == "still_broken_reprobe" ]]; then
      cat <<'PYEOF' > "{fake_site}/scipy/optimize.py"
raise ImportError("cannot import name 'Inf' from 'numpy' at internal.t-head.cn")
PYEOF
    fi
  fi
  exit 0
fi
if [[ "${{1:-}}" == "-c" ]]; then
  exec env PYTHONPATH="{fake_site}" {sys.executable} -BS "$@"
fi
exec {sys.executable} "$@"
""",
    )

    install_deps = partial(
        post_merge.install_cpu_fast_check_deps,
        vllm_src=vllm_src,
        sail_root=sail_root,
        pip_index_url="https://mirrors.example/simple",
        python_exe=str(fake_py),
    )
    # 1. Missing scipy -> real probe exits 0 with zero extra pip calls.
    _set_scipy_probe_packages(
        fake_site, numpy_ver="2.4.0", scipy_ver=None, scipy_mode="ok"
    )
    state_file.write_text("ok", encoding="utf-8")
    out_ok = tmp_path / "deps-ok.json"
    assert install_deps(output_json=out_ok) == 0
    assert len(pip_log.read_text(encoding="utf-8").splitlines()) == 2

    # 2. Stale scipy + numpy>=2 -> real Python probe hits ImportError(Inf) rc=10, upgrades scipy with exact PIP_CONSTRAINT, reprobes -> 0
    pip_log.unlink()
    _set_scipy_probe_packages(
        fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
    )
    state_file.write_text("broken_fixable", encoding="utf-8")
    assert install_deps(output_json=out_ok) == 0
    calls_fixed = pip_log.read_text(encoding="utf-8").splitlines()
    assert len(calls_fixed) == 3
    assert calls_fixed[-1].startswith(
        "-m pip install -q --index-url https://mirrors.example/simple -c "
    )
    assert calls_fixed[-1].endswith(" --upgrade scipy>=1.14.1")
    assert state_file.read_text(encoding="utf-8") == "upgraded"

    # 3. Init git repo for run_cpu_bisect_probe: verifies exact call order + both passing & fail-closed signal paths
    bisect_repo = _init_git_repo(tmp_path / "bisect-scipy-repo")
    (bisect_repo / "requirements").mkdir(parents=True)
    (bisect_repo / "requirements" / "common.txt").write_text(
        "numpy\n", encoding="utf-8"
    )
    cand_sha = _commit(bisect_repo, "init")

    pip_log.unlink()
    _set_scipy_probe_packages(
        fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
    )
    state_file.write_text("broken_fixable", encoding="utf-8")
    bisect_probe = partial(
        post_merge.run_cpu_bisect_probe,
        vllm_repo=bisect_repo,
        sail_root=sail_root,
        candidate_sha=cand_sha,
        verified_pin=cand_sha,
        pip_index_url="https://mirrors.example/simple",
        python_exe=str(fake_py),
    )
    bisect_out = tmp_path / "bisect-scipy-ok.json"
    sdk_calls: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            post_merge,
            "run_sdk_cpu_fast_check",
            lambda **kw: sdk_calls.append(kw["target_sha"]) or 0,
        )
        rc_bisect = bisect_probe(output_json=bisect_out)
    assert rc_bisect == 0 and sdk_calls == [cand_sha]
    calls_bisect = pip_log.read_text(encoding="utf-8").splitlines()
    assert len(calls_bisect) == 3
    assert "common.txt" in calls_bisect[0]
    assert "--upgrade scipy>=1.14.1" in calls_bisect[1]
    assert calls_bisect[2].endswith("--force-reinstall .")

    # 3b. P1 regression: SIGTERM (-15) during initial probe OR reprobe MUST fail closed (rc=2, infra_error) & NEVER proceed to pip install . or SDK check
    for crash_case in ("initial_sigterm", "reprobe_sigterm"):
        pip_log.unlink(missing_ok=True)
        sdk_calls.clear()
        if crash_case == "initial_sigterm":
            _set_scipy_probe_packages(
                fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="sigterm"
            )
        else:
            _set_scipy_probe_packages(
                fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
            )
        state_file.write_text(crash_case, encoding="utf-8")

        deps_crash_out = tmp_path / f"deps-{crash_case}.json"
        capsys.readouterr()
        assert install_deps(output_json=deps_crash_out) == 2
        crash_payload = _read_json(deps_crash_out)
        assert crash_payload["status"] == "infra_error"
        assert "-15" in crash_payload["error_summary"]
        assert "-15" in capsys.readouterr().err

        if crash_case == "reprobe_sigterm":
            _set_scipy_probe_packages(
                fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
            )
        pip_log.unlink(missing_ok=True)
        bisect_crash_out = tmp_path / f"bisect-{crash_case}.json"
        capsys.readouterr()
        assert bisect_probe(output_json=bisect_crash_out) == 2
        assert sdk_calls == []
        bisect_pip_lines = pip_log.read_text(encoding="utf-8").splitlines()
        assert not any(ln.endswith("--force-reinstall .") for ln in bisect_pip_lines)
        assert _read_json(bisect_crash_out)["status"] == "infra_error"

    # 4a. Failed scipy upgrade classifies infra_error & emits sanitized stderr + JSON
    _set_scipy_probe_packages(
        fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
    )
    state_file.write_text("broken_upgrade_infra", encoding="utf-8")
    out_infra = tmp_path / "deps-scipy-infra.json"
    capsys.readouterr()
    assert install_deps(output_json=out_infra) == 2
    infra_err = capsys.readouterr().err
    infra_payload = _read_json(out_infra)
    assert infra_payload["status"] == "infra_error"
    assert infra_payload["stage"] == "wheel_build"
    assert "Temporary failure in name resolution" in infra_err
    assert "Temporary failure in name resolution" in infra_payload["error_summary"]

    # 4b. Post-upgrade probe still failing returns rc=1 & redacted diagnostics
    _set_scipy_probe_packages(
        fake_site, numpy_ver="2.4.0", scipy_ver="1.11.4", scipy_mode="inf_error"
    )
    state_file.write_text("still_broken_reprobe", encoding="utf-8")
    out_reprobe = tmp_path / "deps-scipy-reprobe-fail.json"
    capsys.readouterr()
    assert install_deps(output_json=out_reprobe) == 1
    reprobe_err = capsys.readouterr().err
    reprobe_raw = out_reprobe.read_text(encoding="utf-8")
    reprobe_payload = json.loads(reprobe_raw)
    assert reprobe_payload["status"] == "fail"
    assert "t-head.cn" not in reprobe_err and "t-head.cn" not in reprobe_raw
    assert (
        "ImportError: cannot import name 'Inf' from 'numpy'"
        in reprobe_payload["error_summary"]
    )
    post_merge.assert_zero_sensitive_leaks(reprobe_err)
    post_merge.assert_zero_sensitive_leaks(reprobe_raw)


def test_canary_smoke_scheduling_timeout_does_not_bisect_or_advance_cursor(
    tmp_path: Path, canary_jobs
) -> None:
    """Pre-model failures must classify as infra_error, block bisect, and preserve the cursor."""
    steps = {s.get("id"): s for s in canary_jobs["ppu-probe-smoke"]["steps"]}
    assert "classify_smoke" in steps
    classify = steps["classify_smoke"]
    assert canary_jobs["ppu-probe-smoke"]["outputs"]["smoke_outcome"] == (
        "${{ steps.classify_smoke.outputs.smoke_outcome }}"
    )
    assert (
        "steps.classify_smoke.outputs.allow_bisect == 'true'"
        in (steps["prepare-bisect"]["if"])
    )

    def _run_classify(
        name: str,
        *,
        smoke_step_outcome: str,
        job_status: str,
        task_pods: str,
        collect_outcome: str,
        summary_status: str | None,
        phase: str | None,
    ) -> dict[str, str]:
        art = tmp_path / name
        art.mkdir(parents=True, exist_ok=True)
        if summary_status is not None:
            (art / "results").mkdir(exist_ok=True)
            (art / "results" / "summary.json").write_text(
                json.dumps({"status": summary_status}), encoding="utf-8"
            )
        if phase is not None:
            (art / "recipe-phase.txt").write_text(phase + "\n", encoding="utf-8")
        out = tmp_path / f"{name}.out"
        res = subprocess.run(
            ["bash", "-eu", "-c", classify["run"]],
            env={
                **os.environ,
                "PPU_CI_SOURCE_DIR": str(REPO_ROOT),
                "GITHUB_OUTPUT": str(out),
                "RUNTIME_OUTCOME": "success",
                "TRUSTED_OUTCOME": "success",
                "IMAGE_OUTCOME": "success",
                "SMOKE_STEP_OUTCOME": smoke_step_outcome,
                "SMOKE_JOB_STATUS": job_status,
                "SMOKE_TASK_PODS": task_pods,
                "COLLECT_OUTCOME": collect_outcome,
                "ARTIFACT_DIR": str(art),
            },
            capture_output=True,
            text=True,
            check=True,
        )
        _ = res
        return dict(line.split("=", 1) for line in out.read_text().splitlines())

    for job_status, task_pods, phase in (
        ("timeout", "", None),
        ("failed", "ppu-job-worker-0", "platform_check"),
    ):
        infra_out = _run_classify(
            phase or "sched_timeout",
            smoke_step_outcome="failure",
            job_status=job_status,
            task_pods=task_pods,
            collect_outcome="success",
            summary_status=None,
            phase=phase,
        )
        assert infra_out["smoke_outcome"] == "infra_error"
        assert infra_out["allow_bisect"] == "false"

        resolved = post_merge.evaluate_workflow_outcome(
            selected_gear="probe",
            target_sha=_sha(901),
            run_cpu=True,
            run_ppu=True,
            ppu_skip_reason="none",
            route_result="success",
            build_result="success",
            cpu_result="success",
            ppu_job_result="failure",
            ppu_smoke_result=infra_out["smoke_outcome"],
            ppu_cleanup_result="success",
        )
        assert resolved["status"] == "infra_error"
        assert resolved["ppu_status"] == "infra_error"
        cursor = post_merge.advance_cursor(
            None,
            verified_pin=VERIFIED_PIN,
            selected_gear="probe",
            target_sha=_sha(901),
            status=resolved["status"],
            cpu_status=resolved["cpu_status"],
            ppu_status=resolved["ppu_status"],
        )
        assert cursor["last_ppu_tested_sha"] == VERIFIED_PIN

    # A failing summary or a later recipe phase is still evidence for bisect.
    for summary_status, phase in (
        ("fail", None),
        (None, "recipe_validation"),
        (None, "recipe_execution"),
    ):
        fail_out = _run_classify(
            phase or "failed_summary",
            smoke_step_outcome="failure",
            job_status="failed",
            task_pods="ppu-job-worker-0",
            collect_outcome="success",
            summary_status=summary_status,
            phase=phase,
        )
        assert fail_out["smoke_outcome"] == "failure"
        assert fail_out["allow_bisect"] == "true"


def test_canary_cleanup_rejects_unconfirmed_pod_removal_and_cleans_partial_runtime(
    tmp_path: Path, canary_jobs
) -> None:
    """cleanup must fail if pod removal was unconfirmed and still remove partial runtime dirs."""
    steps = {s.get("id"): s for s in canary_jobs["ppu-probe-smoke"]["steps"]}

    # 1. Unconfirmed cluster-run pod cleanup in cleanup.log causes cleanup exit 1
    (tmp_path / "unconfirmed").mkdir()
    paths, env = _canary_runtime(tmp_path / "unconfirmed", steps, run_id="200")
    smoke_job = "ppu-vllm-project-200-2-probe-smoke-abc123"
    (Path(paths["log_dir"]) / smoke_job).mkdir(parents=True)
    (Path(paths["log_dir"]) / smoke_job / "cleanup.log").write_text(
        f"Cleanup ended without confirmed cluster resource removal: {smoke_job}\n",
        encoding="utf-8",
    )
    env.update(
        {
            "RUNTIME_OUTCOME": "success",
            "SMOKE_OUTCOME": "failure",
            "SMOKE_JOB_NAME": smoke_job,
            "BISECT_OUTCOME": "skipped",
            "BISECT_JOB_NAME": "",
        }
    )
    rc_unconfirmed = subprocess.run(
        ["bash", "-eu", "-c", steps["cleanup"]["run"]], env=env
    ).returncode
    assert rc_unconfirmed != 0
    # Temp dirs are still deleted even when pod cleanup confirmation fails
    assert list(Path(env["RUNNER_TEMP"]).iterdir()) == []

    # 2. Mid-step runtime allocation failure: partially created dirs are still removed
    partial_ws = tmp_path / "partial" / "workspace"
    partial_tmp = tmp_path / "partial" / "runner-temp"
    partial_ws.mkdir(parents=True)
    partial_tmp.mkdir(parents=True)
    partial_out = tmp_path / "partial" / "out"
    partial_bin = tmp_path / "partial" / "bin"
    partial_bin.mkdir(parents=True)
    count_file = tmp_path / "partial" / "mktemp-count"
    count_file.write_text("0", encoding="utf-8")
    _write_executable(
        partial_bin / "mktemp",
        "#!/usr/bin/env bash\n"
        'n=$(cat "$MKTEMP_COUNT")\n'
        "n=$((n + 1))\n"
        'printf "%s" "$n" > "$MKTEMP_COUNT"\n'
        'if [ "$n" -ge 2 ]; then exit 1; fi\n'
        'exec /usr/bin/mktemp "$@"\n',
    )
    partial_env = {
        **os.environ,
        "PATH": f"{partial_bin}:{os.environ['PATH']}",
        "MKTEMP_COUNT": str(count_file),
        "GITHUB_RUN_ID": "300",
        "GITHUB_RUN_ATTEMPT": "4",
        "GITHUB_OUTPUT": str(partial_out),
        "RUNNER_TEMP": str(partial_tmp),
        "GITHUB_WORKSPACE": str(partial_ws),
        "RUNTIME_OUTCOME": "failure",
        "SMOKE_OUTCOME": "skipped",
        "SMOKE_JOB_NAME": "",
        "BISECT_OUTCOME": "skipped",
        "BISECT_JOB_NAME": "",
    }
    rt_proc = subprocess.run(
        ["bash", "-eu", "-c", steps["runtime"]["run"]],
        env=partial_env,
        capture_output=True,
        text=True,
    )
    assert rt_proc.returncode != 0
    # At least one log dir was created before the 3rd allocation failed
    assert len(list(partial_tmp.iterdir())) >= 1
    for k in (
        "WHEELS_DIR",
        "ARTIFACT_DIR",
        "BISECT_DIR",
        "LOG_DIR",
        "BISECT_LOG_DIR",
        "SOURCE_REL",
        "TRUSTED_REL",
        "WHEELS_REL",
        "UPSTREAM_REL",
        "CURSOR_REL",
    ):
        partial_env[k] = ""
    cl_proc = subprocess.run(
        ["bash", "-eu", "-c", steps["cleanup"]["run"]],
        env=partial_env,
        capture_output=True,
        text=True,
    )
    assert cl_proc.returncode == 0, cl_proc.stderr
    assert list(partial_tmp.iterdir()) == []
    assert list(partial_ws.iterdir()) == []


def test_canary_prepare_bisect_materializes_history_beyond_shallow_boundary(
    tmp_path: Path, canary_jobs
) -> None:
    """prepare-bisect + pod entrypoint must resolve control commits >250 commits behind target."""
    steps = {s.get("id"): s for s in canary_jobs["ppu-probe-smoke"]["steps"]}
    prep_run = steps["prepare-bisect"]["run"]
    assert "resolve_verified_bisect_control" in prep_run

    # Build a 260-commit upstream git repo so depth=250 does NOT reach commit #0
    origin = _init_git_repo(tmp_path / "origin")
    shas = []
    for i in range(260):
        shas.append(_commit_repo_file(origin, "f.txt", f"step {i}\n", f"c{i}"))
    control_sha, target_sha = shas[0], shas[-1]

    upstream_dir = tmp_path / "upstream"
    bisect_dir = tmp_path / "bisect"
    cursor_dir = tmp_path / "cursor"
    bisect_dir.mkdir()
    prep_cmd = prep_run.replace("https://github.com/vllm-project/vllm.git", str(origin))
    out = tmp_path / "prep.out"
    res = subprocess.run(
        ["bash", "-eu", "-c", prep_cmd],
        env={
            **os.environ,
            "GIT_ALLOW_PROTOCOL": "file",
            "GITHUB_OUTPUT": str(out),
            "SOURCE_DIR": str(REPO_ROOT),
            "TARGET_SHA": target_sha,
            "CONTROL_SHA": control_sha,
            "FALLBACK_GREEN_SHAS": "",
            "UPSTREAM_DIR": str(upstream_dir),
            "BISECT_DIR": str(bisect_dir),
            "CURSOR_DIR": str(cursor_dir),
            "CURSOR_REL": ".ppu-probe-cursor-1-1",
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    # Simulate cluster-run stage-source.sh stripping .git/config
    (upstream_dir / ".git" / "config").unlink(missing_ok=True)
    resolved_ctrl, rng = post_merge.resolve_verified_bisect_control(
        upstream_dir, primary_green=control_sha, red_sha=target_sha
    )
    assert resolved_ctrl == control_sha
    assert rng is not None and len(rng) == 259
