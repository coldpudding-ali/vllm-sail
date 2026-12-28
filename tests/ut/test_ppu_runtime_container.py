# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci/ppu_runtime_container.sh"


@pytest.mark.parametrize(
    ("mode", "diagnostic"),
    [
        ("kernel-perf", "Unknown runtime mode: kernel-perf"),
        ("pin-ut", "PPU_CI_SOURCE_DIR is required"),
        ("model-test", "PPU_CI_SOURCE_DIR is required"),
        ("upstream-reuse", "PPU_CI_SOURCE_DIR is required"),
        ("recipe-sanity", "PPU_CI_SOURCE_DIR is required"),
    ],
)
def test_runtime_wrapper_validates_mode_before_setting_up_container(mode, diagnostic):
    result = subprocess.run(
        ["bash", str(SCRIPT), mode],
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert diagnostic in result.stderr


def test_runtime_wrapper_uses_preloaded_image_and_explicit_ppu_devices():
    text = SCRIPT.read_text()
    assert 'bash "${script_dir}/ppu_runtime_image.sh" 9>&-' in text
    assert "${source_dir}/scripts/ci/ppu_runtime_image.sh" not in text
    resolver = (ROOT / "scripts/ci/ppu_runtime_image.sh").read_text()
    assert "Runner must configure PPU_CI_RUNTIME_IMAGE" in resolver
    assert 'docker image inspect "${runtime_image}"' in resolver
    assert 'pull_image_with_retry "${runtime_image}" "${pull_log}"' in resolver
    assert 'pull_image_with_retry "${pull_ref}" "${pull_log}"' in resolver
    assert 'docker pull "${ref}" >"${log_file}" 2>&1' in resolver
    assert "docker image ls" not in resolver
    assert "@sha256:" not in resolver
    assert "docker_release/llm" not in resolver
    assert "known_image_id" not in resolver
    assert "runtime-image.txt" not in text
    assert "--device=/dev/alixpu" in text
    assert "--device=/dev/alixpu_ctl" in text
    assert "--device=/dev/alixpu_sep" in text
    assert "/dev/alixpu_ppu${index}" in text
    assert "--env NVIDIA_VISIBLE_DEVICES=void" in text
    assert '--env CUDA_VISIBLE_DEVICES="${visible_csv}"' in text
    assert "--env PYTHONPYCACHEPREFIX=/tmp/pycache" in text
    assert "--privileged" not in text


def test_runtime_wrapper_mounts_inputs_read_only_and_artifacts_writable():
    text = SCRIPT.read_text()
    assert "target=/source,readonly" in text
    assert "target=/wheels,readonly" in text
    assert "source=${hf_home},target=${hf_home},readonly" in text
    # The view tree usually points outside HF_HOME, so both device lanes have to
    # mount the resolved snapshot explicitly.
    assert "mount_snapshot_if_external" in text
    assert "source=$1,target=$1,readonly" in text
    assert r"models--${model_id//\//--}" in text
    assert "--env HF_HUB_OFFLINE=1" in text
    assert "--env TRANSFORMERS_OFFLINE=1" in text
    assert 'target=/artifacts"' in text
    assert "/source/scripts/ci/ppu_pin_ut.sh" in text
    assert "/source/scripts/ci/ppu_e2e_smoke.sh" in text


@pytest.mark.parametrize("branch", ["upstream-reuse", "model-test"])
def test_runtime_wrapper_keeps_dynamic_module_cache_writable(branch):
    text = SCRIPT.read_text()
    assert "hf_modules_cache=/tmp/hf-modules" in text
    branch_body = text.split(f"\n    {branch})\n", 1)[1].split("\n        ;;", 1)[0]
    assert '--env HF_MODULES_CACHE="${hf_modules_cache}"' in branch_body


def test_runtime_wrapper_keeps_deep_gemm_cache_outside_the_container():
    text = SCRIPT.read_text()
    # Left to its default the cache lands under VLLM_CACHE_ROOT, i.e. in the
    # container's writable layer, which docker rm discards -- every accuracy
    # case then repeats the DeepGEMM JIT pass.
    assert 'dg_cache_root=$(realpath "${dg_cache_path}")' in text
    assert '[[ -d "${dg_cache_root}" ]]' in text
    assert '--mount "type=bind,source=${dg_cache_root},target=${dg_cache_root}"' in text
    # deep_gemm reads DG_JIT_CACHE_DIR; the SDK builds also honour the older
    # DG_CACHE_DIR, so both names point at the same directory.
    assert '--env DG_JIT_CACHE_DIR="${dg_cache_root}"' in text
    assert '--env DG_CACHE_DIR="${dg_cache_root}"' in text
    # One root serves every case: deep_gemm keys the cache by the toolchain
    # that produced the binaries, so the wrapper must not invent a second level
    # of its own on top of that.
    assert "${image_id#sha256:}" not in text
    assert "chmod 0777" not in text


@pytest.mark.parametrize("mode", ["pin-ut", "upstream-reuse"])
def test_ut_and_reuse_require_exact_read_only_upstream_source(mode):
    text = SCRIPT.read_text()
    branch = text.split(f"\n    {mode})\n", 1)[1].split("\n        ;;", 1)[0]
    assert "PPU_CI_UPSTREAM_DIR is required" in branch
    assert "source=${upstream_dir},target=/upstream,readonly" in branch
    assert "--env VLLM_SOURCE_ROOT=/upstream" in branch
    assert 'rev-parse HEAD)" == "${expected_vllm_commit}"' in branch
    assert "exit 2" in branch


def test_runtime_wrapper_serializes_jobs_and_verifies_source_identity():
    text = SCRIPT.read_text()
    assert "flock -n 9" in text
    assert "rev-parse HEAD" in text
    assert "PPU_CI_SOURCE_SHA" in text
    assert ".github/vllm-main-verified.commit" in text
    assert '--env EXPECTED_VLLM_COMMIT="${expected_vllm_commit}"' in text
    assert '--env EXPECTED_SAIL_COMMIT="${expected_sail_commit}"' in text
    assert '--label "io.vllm-sail.managed=true"' in text
    assert '--label "io.vllm-sail.run-id=${run_id_tag}"' in text
    assert '--label "io.vllm-sail.run-attempt=${run_attempt_tag}"' in text
    assert '--label "io.vllm-sail.mode=${mode}"' in text
    assert "PPU_CI_OWNED_CONTAINERS_FILE" in text
    assert "docker stop --time=2" in text
    assert "docker rm --force" in text


@pytest.mark.parametrize(
    "bad_env",
    [
        {"PPU_CI_RUNTIME_IMAGE_TAG": "evil.example/vllm-sail:latest"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "team/vllm-sail:nightly"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "nightly@sha256:" + "a" * 64},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "../escape"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "-flag"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": ".hidden"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "has space"},
        {"PPU_CI_RUNTIME_IMAGE_TAG": "t" * 129},
        {"PPU_CI_RUNTIME_IMAGE_DIGEST": "sha256:short"},
        {"PPU_CI_RUNTIME_IMAGE_DIGEST": "sha256:" + "A" * 64},
        {"PPU_CI_RUNTIME_IMAGE_DIGEST": "evil.example/repo@sha256:" + "a" * 64},
        {
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
            "PPU_CI_RUNTIME_IMAGE_REPO": "evil.example/other",
            "PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS": "registry.internal/team/",
        },
        {
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
            "PPU_CI_RUNTIME_IMAGE_REPO": "registry.internal/other/vllm",
        },
        {"PPU_CI_RUNTIME_VERSION": "v0.34.0", "PPU_CI_RUNTIME_IMAGE_V034": ""},
        {"PPU_CI_DOCKER_PULL_MAX_ATTEMPTS": "0"},
        {"PPU_CI_DOCKER_PULL_MAX_ATTEMPTS": "11"},
        {"PPU_CI_DOCKER_PULL_INITIAL_BACKOFF_S": "-1"},
    ],
)
def test_runtime_image_rejects_illegal_tag_digest_and_cross_repo(tmp_path, bad_env):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker_log = tmp_path / "docker.log"
    docker = bin_dir / "docker"
    docker.write_text(
        f'#!/usr/bin/env bash\necho "$*" >> {docker_log}\nexit 0\n',
        encoding="utf-8",
    )
    docker.chmod(0o755)

    proc = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "PPU_CI_RUNTIME_IMAGE": "registry.internal/team/vllm:base",
            **bad_env,
        },
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert not docker_log.exists()
    assert "registry.internal" not in proc.stdout + proc.stderr


@pytest.mark.parametrize("version", ["main", "v0.34.0"])
def test_runtime_image_forces_pull_and_verifies_digest_without_leaking_repo(
    tmp_path, version
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker_log = tmp_path / "docker.log"
    expected_id = "sha256:" + "1" * 64
    expected_digest = "sha256:" + "2" * 64
    wrong_digest = "sha256:" + "3" * 64
    image_name = "vllm" if version == "main" else "vllm-v034"
    default_ref = f"registry.internal/team/{image_name}-base:base"
    override_repo = f"registry.internal/team/{image_name}-nightly"
    docker = bin_dir / "docker"
    docker.write_text(
        f"""#!/usr/bin/env bash
echo "$*" >> "{docker_log}"
if [[ "$1" == "pull" ]]; then
    echo "Digest: {expected_digest}"
    exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
    if [[ "$*" == *"{{.Id}}"* ]]; then
        echo "{expected_id}"
        exit 0
    fi
    if [[ "$*" == *"RepoDigests"* ]]; then
        echo "${{FAKE_REPO_DIGEST:-{override_repo}@{expected_digest}}}"
        exit 0
    fi
fi
exit 1
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    digest_out = tmp_path / "digest.txt"

    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PPU_CI_RUNTIME_IMAGE": "registry.internal/team/vllm-base:base",
        "PPU_CI_RUNTIME_IMAGE_REPO": "registry.internal/team/vllm-nightly",
        "PPU_CI_RUNTIME_VERSION": version,
        "PPU_CI_RUNTIME_IMAGE_V034": "registry.internal/team/vllm-v034-base:base",
        "PPU_CI_RUNTIME_IMAGE_REPO_V034": "registry.internal/team/vllm-v034-nightly",
        "PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS": "registry.internal/team/",
        "PPU_CI_RUNTIME_DIGEST_OUT": str(digest_out),
    }

    proc = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == expected_id
    assert f"image inspect {default_ref} " in docker_log.read_text()
    docker_log.unlink()

    # Tag-only override forces docker pull and records redacted @sha256 digest.
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={**base_env, "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == expected_id
    assert digest_out.read_text().strip() == f"@{expected_digest}"
    assert "registry.internal" not in proc.stdout + proc.stderr + digest_out.read_text()
    assert f"pull {override_repo}:nightly-20261122" in docker_log.read_text()

    # Tag + matching digest pulls by immutable @sha256 and succeeds.
    docker_log.unlink()
    proc2 = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
            "PPU_CI_RUNTIME_IMAGE_DIGEST": expected_digest,
        },
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert f"pull {override_repo}@{expected_digest}" in docker_log.read_text()

    # Mismatched digest fails closed.
    proc3 = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
            "PPU_CI_RUNTIME_IMAGE_DIGEST": wrong_digest,
        },
        capture_output=True,
        text=True,
    )
    assert proc3.returncode == 2
    assert "registry.internal" not in proc3.stdout + proc3.stderr


def test_runtime_image_handles_multiple_repo_digests_without_stale_first_match(
    tmp_path,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    expected_id = "sha256:" + "1" * 64
    older_digest = "sha256:" + "3" * 64
    pulled_digest = "sha256:" + "2" * 64
    docker = bin_dir / "docker"
    docker.write_text(
        f"""#!/usr/bin/env bash
if [[ "$1" == "pull" ]]; then
    if [[ "${{OMIT_PULL_DIGEST:-0}}" != "1" ]]; then
        echo "Digest: {pulled_digest}"
    fi
    exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
    if [[ "$*" == *"{{.Id}}"* ]]; then
        echo "{expected_id}"
        exit 0
    fi
    if [[ "$*" == *"RepoDigests"* ]]; then
        printf '%s\\n%s\\n' \\
            "registry.internal/team/vllm-nightly@{older_digest}" \\
            "registry.internal/team/vllm-nightly@{pulled_digest}"
        exit 0
    fi
fi
exit 1
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    digest_out = tmp_path / "digest.txt"
    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PPU_CI_RUNTIME_IMAGE": "registry.internal/team/vllm-nightly:base",
        "PPU_CI_RUNTIME_DIGEST_OUT": str(digest_out),
    }

    # Tag override resolves the freshly pulled digest, not the older first RepoDigest.
    proc_tag = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={**base_env, "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122"},
        capture_output=True,
        text=True,
    )
    assert proc_tag.returncode == 0, proc_tag.stderr
    assert digest_out.read_text().strip() == f"@{pulled_digest}"

    # Pinned digest matching the second RepoDigests entry succeeds.
    proc_pin = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
            "PPU_CI_RUNTIME_IMAGE_DIGEST": pulled_digest,
        },
        capture_output=True,
        text=True,
    )
    assert proc_pin.returncode == 0, proc_pin.stderr
    assert digest_out.read_text().strip() == f"@{pulled_digest}"

    # Ambiguous multi-RepoDigests without a pull Digest line fails closed on tag override.
    proc_ambig = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "OMIT_PULL_DIGEST": "1",
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
        },
        capture_output=True,
        text=True,
    )
    assert proc_ambig.returncode == 2


def test_runtime_container_mounts_trusted_ci_entrypoint_for_separate_target_source(
    tmp_path,
):
    text = SCRIPT.read_text()
    assert 'container_ci_dir="/trusted-ci"' in text
    assert "target=/trusted-ci,readonly" in text
    assert "--env PPU_CI_SOURCE_ROOT=/source" in text
    assert '"${container_ci_dir}/ppu_e2e_recipe_sanity.sh"' in text


def test_runtime_container_prebuilt_mode_guards_and_relaxed_wheels():
    text = SCRIPT.read_text()
    assert 'skip_wheel_install="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"' in text
    assert "PPU_CI_SKIP_WHEEL_INSTALL is only supported for recipe-sanity" in text
    assert (
        "PPU_CI_SKIP_WHEEL_INSTALL is not allowed when PPU_CI_REQUIRE_PR_ARTIFACT is true"
        in text
    )
    assert (
        "PPU_CI_WHEELS_DIR must be unset when PPU_CI_SKIP_WHEEL_INSTALL is true" in text
    )
    assert "Prebuilt image mode requires a verified runtime image digest" in text
    assert '--env PPU_CI_SKIP_WHEEL_INSTALL="${skip_wheel_install}"' in text
    assert '--env PPU_CI_RUNTIME_IMAGE_DIGEST="${runtime_image_digest}"' in text
    assert '--env PPU_CI_RUNTIME_IMAGE_ID="${image_id}"' in text


def test_recipe_sanity_wrapper_and_entrypoint_propagate_device_quota():
    wrapper_text = SCRIPT.read_text(encoding="utf-8")
    recipe_branch = wrapper_text.split("\n    recipe-sanity)\n", 1)[1].split(
        "\n        ;;", 1
    )[0]
    assert '--env PPU_CI_DEVICE_COUNT="${PPU_CI_DEVICE_COUNT}"' in recipe_branch
    assert '--env VARIANT="${VARIANT:-}"' in recipe_branch

    entrypoint_text = (ROOT / "scripts/ci/ppu_e2e_recipe_sanity.sh").read_text(
        encoding="utf-8"
    )
    assert '--max-devices "${PPU_CI_DEVICE_COUNT}"' in entrypoint_text
    assert '--variant "${VARIANT}"' in entrypoint_text


def test_runtime_image_retries_transient_pull_failures_with_exponential_backoff(
    tmp_path,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pull_count_file = tmp_path / "pull_count.txt"
    sleep_log = tmp_path / "sleep.log"
    expected_id = "sha256:" + "4" * 64
    expected_digest = "sha256:" + "5" * 64

    docker = bin_dir / "docker"
    docker.write_text(
        f"""#!/usr/bin/env bash
if [[ "$1" == "pull" ]]; then
    count=0
    if [[ -f "{pull_count_file}" ]]; then
        count=$(<"{pull_count_file}")
    fi
    count=$((count + 1))
    printf '%s' "$count" > "{pull_count_file}"
    if (( count < ${{SUCCEED_ON_ATTEMPT:-3}} )); then
        echo "Error from registry.internal: TLS handshake timeout" >&2
        exit 1
    fi
    echo "Digest: {expected_digest}"
    exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
    if [[ "$*" == *"{{.Id}}"* ]]; then
        count=0
        if [[ -f "{pull_count_file}" ]]; then
            count=$(<"{pull_count_file}")
        fi
        if (( count < ${{SUCCEED_ON_ATTEMPT:-3}} )); then
            exit 1
        fi
        echo "{expected_id}"
        exit 0
    fi
    if [[ "$*" == *"RepoDigests"* ]]; then
        echo "registry.internal/team/vllm-nightly@{expected_digest}"
        exit 0
    fi
fi
exit 1
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)

    sleep_stub = bin_dir / "sleep"
    sleep_stub.write_text(
        f'#!/usr/bin/env bash\necho "$1" >> "{sleep_log}"\n',
        encoding="utf-8",
    )
    sleep_stub.chmod(0o755)

    digest_out = tmp_path / "digest.txt"
    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PPU_CI_RUNTIME_IMAGE": "registry.internal/team/vllm-base:base",
        "PPU_CI_RUNTIME_IMAGE_REPO": "registry.internal/team/vllm-nightly",
        "PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS": "registry.internal/team/",
        "PPU_CI_RUNTIME_DIGEST_OUT": str(digest_out),
    }

    # Case A: tag/digest override fails twice with transient error then succeeds on attempt 3.
    proc_a = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "SUCCEED_ON_ATTEMPT": "3",
            "PPU_CI_DOCKER_PULL_MAX_ATTEMPTS": "3",
            "PPU_CI_DOCKER_PULL_INITIAL_BACKOFF_S": "2",
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261201",
            "PPU_CI_RUNTIME_IMAGE_DIGEST": expected_digest,
        },
        capture_output=True,
        text=True,
    )
    assert proc_a.returncode == 0, proc_a.stderr
    assert proc_a.stdout.strip() == expected_id
    assert digest_out.read_text().strip() == f"@{expected_digest}"
    assert sleep_log.read_text().splitlines() == ["2", "4"]
    assert pull_count_file.read_text() == "3"
    assert "Retrying PPU runtime image pull (attempt 2/3) after 2s..." in proc_a.stderr
    assert "Retrying PPU runtime image pull (attempt 3/3) after 4s..." in proc_a.stderr
    assert "registry.internal" not in proc_a.stdout + proc_a.stderr
    assert list(tmp_path.glob(".vllm-sail-ppu-pull.*")) == []

    # Case B: default runtime_image missing locally -> transient pull failure x1 -> succeeds on attempt 2.
    pull_count_file.unlink()
    sleep_log.unlink()
    digest_out.unlink()
    proc_b = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "SUCCEED_ON_ATTEMPT": "2",
            "PPU_CI_DOCKER_PULL_MAX_ATTEMPTS": "3",
            "PPU_CI_DOCKER_PULL_INITIAL_BACKOFF_S": "2",
        },
        capture_output=True,
        text=True,
    )
    assert proc_b.returncode == 0, proc_b.stderr
    assert proc_b.stdout.strip() == expected_id
    assert sleep_log.read_text().splitlines() == ["2"]
    assert pull_count_file.read_text() == "2"
    assert "registry.internal" not in proc_b.stdout + proc_b.stderr
    assert list(tmp_path.glob(".vllm-sail-ppu-pull.*")) == []

    # Case C: persistent pull failure exhausts max_attempts and fails closed with exit code 2.
    pull_count_file.unlink()
    sleep_log.unlink()
    proc_c = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/ppu_runtime_image.sh")],
        env={
            **base_env,
            "SUCCEED_ON_ATTEMPT": "99",
            "PPU_CI_DOCKER_PULL_MAX_ATTEMPTS": "3",
            "PPU_CI_DOCKER_PULL_INITIAL_BACKOFF_S": "1",
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261201",
        },
        capture_output=True,
        text=True,
    )
    assert proc_c.returncode == 2
    assert proc_c.stdout == ""
    assert pull_count_file.read_text() == "3"
    assert sleep_log.read_text().splitlines() == ["1", "2"]
    assert (
        "Failed to pull the requested PPU runtime image after 3 attempt(s)"
        in proc_c.stderr
    )
    assert "registry.internal" not in proc_c.stdout + proc_c.stderr
    assert list(tmp_path.glob(".vllm-sail-ppu-pull.*")) == []
