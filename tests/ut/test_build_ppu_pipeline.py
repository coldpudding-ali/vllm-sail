# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ut.test_ppu_wheel_manifest import (
    make_donor,
    make_native_source,
    make_wheels,
    manifest,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "build_ppu_wheels.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-build.yaml"


@pytest.fixture
def release_workflow():
    import yaml

    return yaml.safe_load((WORKFLOW.parent / "release.yaml").read_text())


@pytest.mark.parametrize("sdk_version", ["2.1.1", "2.2.0"])
def test_release_plan_forwards_matrix_install_urls(monkeypatch, tmp_path, sdk_version):
    from scripts.ci import release_wheels

    configuration = {
        "python_version": "312",
        "os_version": "ubuntu2404",
        "runtime_version": "3",
        "torch_version": "2.13.0",
        "sdk_version": sdk_version,
    }
    entry = {
        **configuration,
        "image": "download.t-head.cn/docker_tool/ubuntu2404-py312:06",
        "sdk_url": f"https://example.invalid/sdk-{sdk_version}.run",
        "pccl_url": "https://example.invalid/pccl-2.2.1.tar.gz",
    }
    output = tmp_path / "output"
    monkeypatch.setenv("MATRIX_JSON", json.dumps({"include": [entry]}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("TAG_VERSION", "")
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setattr(release_wheels, "command", lambda *args: "")
    release_wheels.plan()
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    for key in ("image", "sdk_url", "pccl_url"):
        assert values[key] == entry[key]
    assert json.loads(values["configuration"]) == configuration
    assert values["tag"] == ""


@pytest.mark.parametrize("count", [0, 2])
def test_release_plan_rejects_non_single_matrix(monkeypatch, count):
    from scripts.ci import release_wheels

    monkeypatch.setenv("MATRIX_JSON", json.dumps({"include": [{}] * count}))
    with pytest.raises(ValueError, match="exactly one matrix entry"):
        release_wheels.plan()


def test_release_workflow_rejects_symlinked_pccl(release_workflow):
    steps = release_workflow["jobs"]["build-wheels"]["steps"]
    pccl = next(s for s in steps if '-- "$PCCL_URL"' in s.get("run", ""))
    assert 'test ! -L "$download_dir/extracted/pccl"' in pccl["run"]


def test_build_and_release_shell_syntax(release_workflow):
    subprocess.run(["bash", "-n", SCRIPT], check=True)
    for step in release_workflow["jobs"]["build-wheels"]["steps"]:
        if "run" in step:
            subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)


@pytest.mark.parametrize("torch_version", ["2.10.0", "2.13.0", ""])
@pytest.mark.parametrize("pip_status", [0, 1])
def test_release_build_installs_sail_torch_before_public_entrypoint(
    release_workflow, tmp_path, torch_version, pip_status
):
    step = next(
        s
        for s in release_workflow["jobs"]["build-wheels"]["steps"]
        if "scripts/build_wheels.sh" in s.get("run", "")
    )
    (tmp_path / "torch.py").write_text(f"__version__ = {torch_version + '+ppu'!r}\n")
    stubs = r"""
source() {
    test "$1" = /usr/local/PPU_SDK/envsetup.sh || return 1
    export PIP_INDEX_URL=https://sdk.invalid/simple
    export PIP_EXTRA_INDEX_URL=https://sdk.invalid/extra
    export LD_LIBRARY_PATH=/sdk/lib
}
python() {
    if [[ "$1" == -m && "$2" == pip ]]; then
        printf 'install:%s\n' "$*"
        test -z "$PIP_EXTRA_INDEX_URL" || return 1
        return "$PIP_STATUS"
    fi
    command "$TEST_PYTHON" "$@"
}
bash() {
    test "$1" = scripts/build_wheels.sh || return 1
    test "$2" = --output-dir || return 1
    test "$3" = "$PWD/artifacts/release-build" || return 1
    test "${PATH%%:*}" = "$PCCL_PATH/bin" || return 1
    test "$LD_LIBRARY_PATH" = "$PCCL_PATH/lib:/sdk/lib" || return 1
    test "$PIP_INDEX_URL" = https://mirrors.aliyun.com/pypi/simple/ || return 1
    test -z "$PIP_EXTRA_INDEX_URL" || return 1
    printf 'build-wheels-called\n'
}
"""
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", stubs + step["run"]],
        env={
            **os.environ,
            "TEST_PYTHON": sys.executable,
            "PIP_STATUS": str(pip_status),
            "PCCL_PATH": str(tmp_path / "pccl"),
            "TORCH_VERSION": torch_version,
            "PYTHONPATH": str(tmp_path),
            "RELEASE_CONFIGURATION": json.dumps(
                {
                    "python_version": f"{sys.version_info.major}{sys.version_info.minor}",
                    "torch_version": torch_version,
                }
            ),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    success = bool(torch_version) and pip_status == 0
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    assert ("build-wheels-called" in result.stdout) == success
    if torch_version:
        assert f"torch=={torch_version}" in result.stdout
        assert (
            "--index-url https://download.t-head.cn/artifactory/api/pypi/pypi_index/simple"
            in result.stdout
        )
    else:
        assert "install:" not in result.stdout


def test_build_script_does_not_install_runtime_only_ppu_dependencies() -> None:
    text = SCRIPT.read_text()
    assert '-r "${ROOT_DIR}/requirements/build.txt"' in text
    assert '-r "${ROOT_DIR}/requirements/ppu.txt"' not in text


@pytest.mark.parametrize(
    "cargo_env", ["", "export CARGO_NET_GIT_FETCH_WITH_CLI=false\n"]
)
def test_cargo_git_cli_is_exported_after_environment_setup(tmp_path, cargo_env):
    text = SCRIPT.read_text()
    start = text.index('    if [[ -r "${CARGO_HOME:-$HOME/.cargo}/env" ]]')
    end = text.index("    # Follow the Rust toolchain pinned")
    assert text.index("source /usr/local/PPU_SDK/envsetup.sh") < start
    assert start < end < text.index("cargo --version")
    assert end < text.index("python tools/build_rust.py --release")
    (tmp_path / "env").write_text(cargo_env)
    preserved = {
        "GIT_CONFIG_GLOBAL": str(tmp_path / "git-config"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "HTTPS_PROXY": "http://proxy.invalid:8080",
    }
    # Run the actual config snippet and verify that sourced exports reach subprocesses.
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-euo",
            "pipefail",
            "-c",
            text[start:end]
            + "\n\"$1\" -c 'import json, os; print(json.dumps(dict(os.environ)))'\n",
            "bash",
            sys.executable,
        ],
        env={
            "PATH": os.defpath,
            "HOME": str(tmp_path),
            "CARGO_HOME": str(tmp_path),
            **preserved,
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    child_env = json.loads(result.stdout)
    assert child_env.get("CARGO_NET_GIT_FETCH_WITH_CLI") == "true"
    assert {key: child_env[key] for key in preserved} == preserved


@pytest.mark.parametrize(
    "declared,present,binary,expected",
    [
        ([], {}, b"frontend", True),
        (["_rust_tool_parser"], {"_rust_tool_parser": b"bridge"}, b"frontend", True),
        (["_rust_tool_parser"], {}, b"frontend", False),
        ([], {"_rust_tool_parser": b"stale bridge"}, b"frontend", False),
        ([], {}, None, False),
        ([], {}, b"", False),
        (["_rust_tool_parser"], {"_rust_tool_parser": b""}, b"frontend", False),
    ],
)
def test_rust_artifact_gate_follows_upstream_declarations(
    tmp_path: Path,
    declared: list[str],
    present: dict[str, bytes],
    binary: bytes | None,
    expected: bool,
) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/build_rust.py").write_text(
        f"def rust_py_extension_module_names():\n    return {declared!r}\n"
    )
    output = tmp_path / "vllm"
    output.mkdir()
    if binary is not None:
        (output / "vllm-rs").write_bytes(binary)
    for module, contents in present.items():
        (output / f"{module}.abi3.so").write_bytes(contents)
    source = SCRIPT.read_text().split("python - <<'RUST_ARTIFACTS'\n", 1)[1]
    source = source.split("\nRUST_ARTIFACTS\n", 1)[0]
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == expected, result.stdout + result.stderr
    if expected:
        assert "Local Rust artifact: vllm/vllm-rs" in result.stdout


@pytest.mark.parametrize(
    ("advertises_v900", "expected_arch"),
    [(True, "ppu_15;ppu_10;ppu_17"), (False, "ppu_15;ppu_10")],
)
def test_build_script_default_arch_probes_the_selected_compiler(
    tmp_path, advertises_v900, expected_arch
) -> None:
    # PPU MODIFICATION: review scenario on PR #590 (comment 4869297241). The
    # wheel entry point must choose the default architecture list from "$HGCC",
    # the compiler it will actually build with, not from an hgcc on PATH: with
    # a V900-capable compiler supplied only through HGCC and no hgcc on PATH,
    # the wheel must include the V900 target; a compiler that does not
    # advertise it must keep the fail-closed pre-V900 list.
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    compiler = sdk / "hgcc"
    targets = "ppu_10 ppu_15 ppu_17" if advertises_v900 else "ppu_10 ppu_15"
    compiler.write_text(f'#!/bin/sh\nprintf "targets: {targets}\\n"\nexit 0\n')
    compiler.chmod(0o755)
    manifest = tmp_path / "build-manifest.txt"
    manifest.write_text("")
    script = SCRIPT.read_text()
    start = script.index("if ((PREPARED_ENV)); then\n    export PPU_SDK=")
    end = script.index("unset TORCH_CUDA_ARCH_LIST", start)
    header = 'fail() { printf "%s\\n" "$1" >&2; exit 97; }\n'
    env = {
        key: value for key, value in os.environ.items() if key != "PYTORCH_SAIL_ARCH"
    }
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail", "-c", header + script[start:end]],
        capture_output=True,
        text=True,
        env={
            **env,
            "PATH": "/usr/bin:/bin",
            "PREPARED_ENV": "1",
            "PPU_SDK": str(sdk),
            "HGCC": str(compiler),
            "MANIFEST": str(manifest),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"pytorch_sail_arch={expected_arch}\n" in manifest.read_text()


def test_build_script_keeps_an_explicit_arch_list_without_probing(tmp_path) -> None:
    # A pinned PYTORCH_SAIL_ARCH must win over the default probe: the SDK
    # setup still requires an executable compiler, but the probe must not
    # consult it (a V900-advertising mock must not append ppu_17 here).
    manifest = tmp_path / "build-manifest.txt"
    manifest.write_text("")
    script = SCRIPT.read_text()
    start = script.index("if ((PREPARED_ENV)); then\n    export PPU_SDK=")
    end = script.index("unset TORCH_CUDA_ARCH_LIST", start)
    header = 'fail() { printf "%s\\n" "$1" >&2; exit 97; }\n'
    sdk = tmp_path / "sdk"
    compiler = sdk / "hgcc"
    sdk.mkdir()
    compiler.write_text(
        '#!/bin/sh\nprintf "targets: ppu_10 ppu_15 ppu_17\\n"\nexit 0\n'
    )
    compiler.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_SAIL_ARCH"}
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail", "-c", header + script[start:end]],
        capture_output=True,
        text=True,
        env={
            **env,
            "PATH": "/usr/bin:/bin",
            "PREPARED_ENV": "1",
            "PPU_SDK": str(sdk),
            "HGCC": str(compiler),
            "PYTORCH_SAIL_ARCH": "ppu_10",
            "MANIFEST": str(manifest),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pytorch_sail_arch=ppu_10\n" in manifest.read_text()


def test_image_build_captures_the_pinned_image_stack_before_building():
    text = SCRIPT.read_text()
    for forbidden in (
        "SDK_URL",
        "TORCH_URL",
        "SDK_INSTALLER",
        "TORCH_ARCHIVE",
        'mv "${path}"',
        "torch_wheels",
        "download()",
    ):
        assert forbidden not in text
    capture = text.index('ppu_image_stack.py" capture')
    verify = text.index('ppu_image_stack.py" verify')
    assert capture < text.index("decision = decide(probe())")
    assert capture < text.index("python -m pip install") < verify
    assert verify < text.index("status=succeeded")


def test_pr_nightly_uses_the_verified_donor_build_for_the_requested_head():
    import yaml

    nightly = yaml.safe_load((WORKFLOW.parent / "ppu-pr-nightly.yaml").read_text())
    build = nightly["jobs"]["build"]
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert build["permissions"] == {"contents": "read", "actions": "read"}
    assert build["with"] == {
        "pr_head_sha": "${{ inputs.head_sha }}",
        "resolve_native_donors": True,
    }
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build"]["steps"]
    donors = next(step for step in steps if step.get("id") == "donors")
    assert donors["env"]["CANDIDATE_SHA"] == "${{ inputs.pr_head_sha || github.sha }}"
    assert 'ppu_wheel_manifest.py" reuse-native' in SCRIPT.read_text()


@pytest.mark.parametrize("tamper", ["none", "checkout", "helper", "symlink"])
def test_trusted_driver_creates_and_verifies_candidate_wheels(tmp_path, tamper):
    import yaml

    source = make_native_source(tmp_path / "candidate")
    (source / "recipes/models").mkdir(parents=True)
    (source / "recipes/models/test.yaml").write_text("candidate")
    (source / "tests/ppu").mkdir(parents=True)
    (source / "scripts/ci/ppu_recipe.py").write_text("# recipe")
    (source / "scripts/ci/ppu_wheel_manifest.py").write_text("raise SystemExit(91)")
    (source / "sitecustomize.py").write_text("raise SystemExit(92)")
    (source / ".git/refs").mkdir(parents=True)
    (source / ".git/objects").mkdir()
    (source / ".git/HEAD").write_text("a" * 40 + "\n")
    tools = tmp_path / "trusted/scripts/ci"
    tools.mkdir(parents=True)
    shutil.copy2(SCRIPT.parent / "ppu_wheel_manifest.py", tools)
    artifacts = tmp_path / "artifacts"
    (artifacts / "wheels").mkdir(parents=True)
    make_wheels(artifacts / "wheels")
    if tamper == "symlink":
        (artifacts / "wheels" / manifest.MANIFEST).symlink_to(
            tools / "ppu_wheel_manifest.py"
        )
    # Run the real argument handling and post-build checks around fixture wheels.
    script = SCRIPT.read_text()
    driver = tools / SCRIPT.name
    driver.write_text(
        script[: script.index("ARTIFACT_DIR=")]
        + 'VLLM_REUSE=1\nVLLM_SRC=unused\nfingerprint_args=()\nvllm_fingerprint=""\n'
        + 'fail() { echo "$1" >&2; exit 1; }\n'
        + (
            'echo "raise SystemExit(93)" > ppu_wheel_manifest.py\n'
            if tamper == "helper"
            else ""
        )
        + script[
            script.index('VLLM_COMMIT="${VLLM_REF}"') : script.index(
                "mapfile -t sail_wheels"
            )
        ]
    )
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build"]["steps"]
    package = next(s for s in steps if s.get("name") == "Build or repackage wheels")
    result = subprocess.run(
        ["bash", "-c", package["run"]],
        cwd=source,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": os.pathsep.join(
                (str(Path(sys.executable).parent), os.environ["PATH"])
            ),
            "PYTHONPATH": str(source),
            "ARTIFACT_DIR": str(artifacts),
            "EXPECTED_SAIL_COMMIT": ("c" if tamper == "checkout" else "a") * 40,
            "VLLM_REF": "b" * 40,
        },
    )
    if tamper == "helper":
        assert result.returncode == 1 and "manifest helper changed" in result.stderr
    elif tamper == "symlink":
        assert result.returncode and "destination cannot be a symlink" in result.stderr
    elif tamper == "checkout":
        assert (
            result.returncode and "Wheel manifest verification failed" in result.stdout
        )
    else:
        assert result.returncode == 0, result.stderr
        data = manifest.verify(
            artifacts / "wheels",
            sail_commit="a" * 40,
            vllm_commit="b" * 40,
            require_recipes=True,
        )
        assert data["native_reuse"]["fingerprint"] == manifest.native_fingerprint(
            source
        )


def test_public_diagnostics_ignore_candidate_and_reject_changed_sanitizer(tmp_path):
    import yaml

    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build"]["steps"]
    step = next(s for s in steps if s.get("id") == "sanitize_diagnostics")
    assert "steps.trusted.outcome == 'success'" in step["if"]
    assert step["env"]["SANITIZER_SHA"] == "${{ steps.trusted.outputs.sanitizer }}"
    helper = Path("scripts/ci/ppu_upstream_post_merge.py")
    trusted = tmp_path / "trusted" / helper
    trusted.parent.mkdir(parents=True)
    shutil.copy2(ROOT / helper, trusted)
    candidate = tmp_path / "candidate" / helper
    candidate.parent.mkdir(parents=True)
    candidate.write_text("raise SystemExit(93)")
    output = tmp_path / "artifacts/build-manifest.txt"
    output.parent.mkdir()
    output.write_text("status=succeeded\nsecret=never-publish\n")
    env = {
        **os.environ,
        "SANITIZER_SHA": hashlib.sha256(trusted.read_bytes()).hexdigest(),
    }
    command = ["bash", "-c", step["run"]]
    subprocess.run(command, env=env, cwd=tmp_path, check=True)
    assert output.read_text() == "status=succeeded\nbuild_image_digest=not_recorded\n"
    trusted.write_text("raise SystemExit(94)")
    assert subprocess.run(command, env=env, cwd=tmp_path).returncode == 1


def test_ci_uses_workflow_configured_build_and_runtime_image():
    import yaml

    from scripts.ci import ppu_ci_images

    image = ppu_ci_images.load_ci_images()["runtime_image"]
    sdk_image = ppu_ci_images.load_build_image()
    for wf_path in sorted(WORKFLOW.parent.glob("*.y*ml")):
        assert sdk_image not in wf_path.read_text()
        assert image not in wf_path.read_text(), (
            f"{wf_path.name} must read runtime_image from scripts/ci/ppu_ci_images.json"
        )
    workflow = yaml.safe_load(WORKFLOW.read_text())
    build = workflow["jobs"]["build"]
    sdk = workflow["jobs"]["sdk"]
    assert build["needs"] == "sdk"
    assert (
        sdk["outputs"]["image"]
        == "${{ inputs.build_image || steps.sdk.outputs.build_image }}"
    )
    checkout = next(s for s in sdk["steps"] if s.get("uses") == "actions/checkout@v4")
    assert checkout["with"]["ref"] == next(
        s["with"]["ref"] for s in build["steps"] if s.get("id") == "donor-checkout"
    )
    assert checkout["with"]["persist-credentials"] is False
    assert "ppu_ci_images.py --build-image" in sdk["steps"][-1]["run"]
    assert build["container"]["image"] == "${{ needs.sdk.outputs.image }}"
    assert build["env"]["VLLM_SAIL_BUILD_IMAGE"] == build["container"]["image"]
    assert "secrets" not in workflow[True]["workflow_call"]
    wheel_callers = {
        "ppu-pr-ci.yaml": "ppu",
        "ppu-accuracy-nightly.yaml": "build",
        "ppu-pr-nightly.yaml": "build",
        "ppu-recipe-fast-sanity.yaml": "build",
        "nightly-wheels.yaml": "build",
        "upstream-canary.yaml": "build",
    }
    for name, job_name in wheel_callers.items():
        jobs = yaml.safe_load((WORKFLOW.parent / name).read_text())["jobs"]
        assert "secrets" not in jobs[job_name]
    trusted_checkout_workflows = {
        "_ppu-recipe-model-sanity.yaml",
        "ppu-accuracy-nightly.yaml",
    }
    k8s_pr_leaf_workflows = {
        "_ppu-model-tests.yaml",
        "_ppu-pin-ut.yaml",
        "_ppu-recipe-fast-sanity.yaml",
        "_ppu-upstream-reuse.yaml",
    }

    k8s_leaf_scripts = set()
    for name in sorted(
        trusted_checkout_workflows | k8s_pr_leaf_workflows | {"upstream-canary.yaml"}
    ):
        runtime_workflow = yaml.safe_load((WORKFLOW.parent / name).read_text())
        job_with_image, set_image = next(
            (job, step)
            for job in runtime_workflow["jobs"].values()
            for step in job.get("steps", [])
            if step.get("name") == "Set the CI runtime image"
        )
        if name in trusted_checkout_workflows:
            if name == "_ppu-recipe-model-sanity.yaml":
                assert set_image["id"] == "runtime-image"
                assert (
                    'python3 -I "$TRUSTED_DIR/scripts/ci/ppu_ci_images.py" --recipe-image'
                    in set_image["run"]
                )
                assert (
                    set_image["env"]["TRUSTED_DIR"]
                    == "${{ steps.runtime.outputs.trusted }}"
                )
                assert any(
                    s.get("with", {}).get("ref") == "${{ github.sha }}"
                    and s["with"].get("path")
                    == "${{ steps.runtime.outputs.trusted_rel }}"
                    and s["with"].get("persist-credentials") is False
                    for s in job_with_image["steps"]
                )
                continue
            assert set_image["if"] == "github.event_name != 'pull_request'"
            trusted_checkout = next(
                step
                for step in job_with_image["steps"]
                if step.get("name") == "Check out trusted CI scripts"
            )
            assert "if" not in trusted_checkout
            assert "TRUSTED_DIR" in set_image["env"]
            assert (
                'python3 -I "${TRUSTED_DIR}/scripts/ci/ppu_ci_images.py" --github-env "$GITHUB_ENV"'
                in set_image["run"]
            )
        else:
            assert "if" not in set_image
            assert set_image["id"] == "runtime-image"
            assert "uses" not in set_image
            env = set_image["env"]
            if name == "upstream-canary.yaml":
                assert env["PR_IMAGE_DIGEST"] == ""
                assert env["TRUSTED_DIR"] == "${{ steps.runtime.outputs.trusted }}"
            else:
                assert env["PR_IMAGE_DIGEST"] == "${{ inputs.image_digest }}"
                pin = runtime_workflow[True]["workflow_call"]["inputs"]["image_digest"]
                assert pin["type"] == "string" and pin["default"] == ""
                assert env["TRUSTED_DIR"] == "${{ steps.runtime.outputs.trusted_host }}"
                host = next(
                    step
                    for step in job_with_image["steps"]
                    if step.get("with", {}).get("path")
                    == "${{ steps.runtime.outputs.trusted_host_rel }}"
                )
                assert "github.event.repository.default_branch" in host["with"]["ref"]
                assert host["with"]["persist-credentials"] is False
                assert host["with"]["sparse-checkout"] == "scripts/ci"
                assert job_with_image["steps"].index(host) < job_with_image[
                    "steps"
                ].index(set_image)
            assert (
                'python3 -I "$TRUSTED_DIR/scripts/ci/ppu_ci_images.py" --k8s-image'
                in set_image["run"]
            )
            assert (
                '--github-output "$GITHUB_OUTPUT" --github-env "$GITHUB_ENV"'
                in set_image["run"]
            )
            k8s_leaf_scripts.add(set_image["run"])
    assert len(k8s_leaf_scripts) == 1
    pipeline = yaml.safe_load((WORKFLOW.parent / "ppu-build-and-test.yaml").read_text())
    assert "runtime_image" not in pipeline[True]["workflow_call"]["inputs"]
    assert "secrets" not in pipeline[True]["workflow_call"]
    assert "secrets" not in pipeline["jobs"]["build"]
    for job in ("pin-unit-tests", "model-tests", "recipe-sanity"):
        assert not {"image", "runtime_image"} & pipeline["jobs"][job]["with"].keys()
    fast_inputs = yaml.safe_load(
        (WORKFLOW.parent / "_ppu-recipe-fast-sanity.yaml").read_text()
    )[True]["workflow_call"]["inputs"]
    assert not {"tier", "runtime_image", "skip_wheel_build"} & fast_inputs.keys()
    for name in (
        "_ppu-pin-ut.yaml",
        "_ppu-model-tests.yaml",
        "_ppu-recipe-fast-sanity.yaml",
        "ppu-debug.yaml",
    ):
        triggers = yaml.safe_load((WORKFLOW.parent / name).read_text())[True]
        for trigger in triggers.values():
            assert "image" not in trigger["inputs"]


def test_ppu_ci_images_cli_and_k8s_parity(tmp_path, monkeypatch, capsys):
    from scripts.ci import ppu_ci_images

    checked_in = ppu_ci_images.load_ci_images()
    assert set(checked_in) == {"schema", "runtime_image"}
    assert checked_in["schema"] == 1
    checked_in_ref = str(checked_in["runtime_image"])
    matching_files = [
        path.relative_to(ROOT).as_posix()
        for path in (
            *sorted((ROOT / ".github").rglob("*")),
            *sorted((ROOT / "scripts").rglob("*")),
            *sorted((ROOT / "tests" / "ut").rglob("*.py")),
        )
        if path.is_file()
        and "__pycache__" not in path.parts
        and checked_in_ref in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert matching_files == ["scripts/ci/ppu_ci_images.json"]

    out_file = tmp_path / "github_output"
    env_file = tmp_path / "github_env"
    rc = ppu_ci_images.main(
        [
            "--github-output",
            str(out_file),
            "--github-env",
            str(env_file),
        ]
    )
    assert rc == 0
    assert out_file.read_text() == f"runtime_image={checked_in_ref}\n"
    assert env_file.read_text() == f"PPU_CI_RUNTIME_IMAGE={checked_in_ref}\n"

    sdk_out = tmp_path / "sdk"
    assert ppu_ci_images.main(["--build-image", "--github-output", str(sdk_out)]) == 0
    sdk = ppu_ci_images.load_build_image()
    assert sdk_out.read_text() == f"build_image={sdk}\n"
    assert sdk.startswith("download.t-head.cn/docker_release/pytorch@sha256:")

    valid_refs = [
        checked_in_ref,
        "registry.internal:5000/team/vllm-nightly:main_20261201",
        "registry:5000/team/vllm-nightly:main_20261201",
        "localhost/team/vllm:dev_1",
        "download.t-head.cn/docker_test/vllm@sha256:" + "a" * 64,
    ]
    for ref in valid_refs:
        assert ppu_ci_images.validate_runtime_image(ref) == ref

    long_repo = "download.t-head.cn/" + ("a" * 245)
    assert len(long_repo) > 255
    invalid_payloads = [
        {**checked_in, "build_image": sdk},
        {"schema": 2, "runtime_image": valid_refs[0]},
        {"schema": True, "runtime_image": valid_refs[0]},
        {"schema": 1, "runtime_image": valid_refs[0], "extra": "nope"},
        {"schema": 1, "runtime_image": ""},
        {"schema": 1, "runtime_image": "download.t-head.cn/docker_test/vllm"},
        {"schema": 1, "runtime_image": "download.t-head.cn/docker_test/vllm:bad:tag"},
        {"schema": 1, "runtime_image": "download/docker_test/vllm:v1"},
        {
            "schema": 1,
            "runtime_image": "download/docker_test/vllm@sha256:" + "a" * 64,
        },
        {"schema": 1, "runtime_image": f"{long_repo}:v1"},
        {"schema": 1, "runtime_image": f"{long_repo}@sha256:" + "a" * 64},
        {"schema": 1, "runtime_image": "download.t-head.cn:0/docker_test/vllm:v1"},
        {"schema": 1, "runtime_image": "download.t-head.cn:70000/docker_test/vllm:v1"},
        {"schema": 1, "runtime_image": "download.t-head.cn/../vllm:v1"},
        {"schema": 1, "runtime_image": "download.t-head.cn//vllm:v1"},
        {"schema": 1, "runtime_image": "UpperCase.example/vllm:v1"},
        {"schema": 1, "runtime_image": "vllm:v1"},
        {"schema": 1, "runtime_image": "download.t-head.cn/vllm@sha256:short"},
        {
            "schema": 1,
            "runtime_image": "download.t-head.cn/vllm:tag@sha256:" + "a" * 64,
        },
        {"schema": 1, "runtime_image": "download.t-head.cn/vllm:v1\nINJECT=1"},
    ]
    for idx, bad in enumerate(invalid_payloads):
        cfg = tmp_path / f"bad-{idx}.json"
        cfg.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            ppu_ci_images.load_ci_images(cfg)

    cfg = tmp_path / "image.json"
    out = tmp_path / "step-output"
    env = tmp_path / "step-env"
    args = [
        "--k8s-image",
        "--config",
        str(cfg),
        "--github-output",
        str(out),
        "--github-env",
        str(env),
    ]
    digest = "sha256:" + "b" * 64
    capsys.readouterr()
    for ref in valid_refs:
        cfg.write_text(json.dumps({"schema": 1, "runtime_image": ref}))
        repo = ref.split("@")[0] if "@" in ref else ref.rsplit(":", 1)[0]
        for override, expected in (("", ref), (digest, repo + "@" + digest)):
            monkeypatch.setenv("PR_IMAGE_DIGEST", override)
            assert ppu_ci_images.main(args) == 0
            assert out.read_text() == f"image={expected}\n"
            assert env.read_text() == f"PPU_CI_RUNTIME_IMAGE={expected}\n"
            # add-mask would suppress the upstream reuse job output.
            assert capsys.readouterr() == ("", "")
            out.unlink()
            env.unlink()

    for bad in invalid_payloads:
        cfg.write_text(json.dumps(bad))
        assert ppu_ci_images.main(args) != 0
        assert not out.exists() and not env.exists()


def test_ppu_ci_images_python36_host_compat():
    import ast

    script_path = ROOT / "scripts/ci/ppu_ci_images.py"
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path), feature_version=(3, 6))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(alias.name != "annotations" for alias in node.names)

        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            annotations = [
                arg.annotation
                for arg in [
                    *getattr(node.args, "posonlyargs", []),
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                if arg.annotation is not None
            ]
            if node.args.vararg and node.args.vararg.annotation is not None:
                annotations.append(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                annotations.append(node.args.kwarg.annotation)
            if node.returns is not None:
                annotations.append(node.returns)

            for ann in annotations:
                for sub in ast.walk(ann):
                    assert not isinstance(sub, ast.Subscript)
                    assert not (
                        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                    )


def test_cpu_and_pin_ut_use_complementary_full_directory_selections():
    import shlex

    import yaml

    unit_tests = yaml.safe_load((WORKFLOW.parent / "ut.yaml").read_text())
    assert set(unit_tests["jobs"]) == {"cpu-unit-tests", "cpu-ut-gate"}
    cpu = unit_tests["jobs"]["cpu-unit-tests"]
    (command,) = [
        shlex.split(step["run"].splitlines()[0].removesuffix(" <<'PY'"))
        for step in cpu["steps"]
        if "pytest" in step.get("run", "")
    ]
    narrowing = {"-m", "-k", "--deselect", "--ignore", "--ignore-glob"}
    if command[:2] == ["python", "-"]:
        command = ["python", *command[2:]]
    assert command[:7] == ["python", "-m", "pytest", "tests/ut", "-q", "-rs", "-m"]
    assert command[7] == (
        "not upstream_source and not requires_runtime and not ppu "
        "and not cap80 and not cap89"
    )
    assert not [
        arg
        for arg in command[8:]
        if arg.split("=")[0] in narrowing or arg.startswith(("-k", "-m"))
    ]
    pin = (ROOT / "scripts/ci/ppu_pin_ut.sh").read_text()
    assert '-m "upstream_source or requires_runtime or ppu or cap80 or cap89"' in pin
    assert "--require-upstream-source" in pin


@pytest.fixture
def image_stack():
    import importlib.util

    path = ROOT / "scripts/ci/ppu_image_stack.py"
    assert path.is_file(), "image stack fingerprint helper is missing"
    spec = importlib.util.spec_from_file_location("image_stack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stack_trees(tmp_path):
    sdk = tmp_path / "sdk"
    torch = tmp_path / "torch"
    sdk.mkdir()
    torch.mkdir()
    (sdk / "hgcc").write_bytes(b"compiler")
    (torch / "_C.so").write_bytes(b"torch")
    return sdk, torch


def test_image_stack_hashes_installed_contents_and_ignores_bytecode(
    image_stack, stack_trees
):
    sdk, torch = stack_trees
    before = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    (torch / "__pycache__").mkdir()
    (torch / "__pycache__/generated.pyc").write_bytes(b"cache")
    after = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    image_stack.verify_unchanged(before, after)
    assert before["stack_source"] == "image"
    assert len(before["sdk_sha256"]) == len(before["torch_sha256"]) == 64
    assert before["sdk_sha256"] != before["torch_sha256"]


def test_sdk_jit_cache_is_separate_from_immutable_stack(image_stack, stack_trees):
    sdk, torch = stack_trees
    before = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    cache = sdk / "rtccache" / "PPU0015"
    cache.mkdir(parents=True)
    (cache / "generated.bin").write_bytes(b"compiled kernel")
    after = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    image_stack.verify_unchanged(before, after)
    # The unfiltered inventory still observes the newly generated bytes.
    assert image_stack.tree_digest(sdk) != after["sdk_sha256"]


@pytest.mark.parametrize("component", ["sdk_nested_cache", "torch_cache"])
def test_only_sdk_root_runtime_cache_is_excluded(image_stack, stack_trees, component):
    sdk, torch = stack_trees
    before = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    path = (
        sdk / "include" / "rtccache"
        if component == "sdk_nested_cache"
        else torch / "rtccache"
    )
    path.mkdir(parents=True)
    (path / "code.so").write_bytes(b"protected code")
    after = image_stack.snapshot(sdk, torch, "2.13.0", {"torch": "2.13.0"})
    with pytest.raises(ValueError, match="image stack changed"):
        image_stack.verify_unchanged(before, after)


@pytest.mark.parametrize("component", ["sdk", "torch", "packages", "version"])
def test_image_stack_rejects_changes(image_stack, stack_trees, component):
    sdk, torch = stack_trees
    versions = {"torch": "2.13.0", "triton": "3.5.0"}
    before = image_stack.snapshot(sdk, torch, "2.13.0", versions)
    version = "2.13.0"
    if component == "sdk":
        (sdk / "hgcc").write_bytes(b"replaced")
    elif component == "torch":
        (torch / "_C.so").write_bytes(b"replaced")
    elif component == "packages":
        versions = {**versions, "triton": "3.6.0"}
    else:
        version = "2.14.0"
    after = image_stack.snapshot(sdk, torch, version, versions)
    with pytest.raises(ValueError, match="image stack changed"):
        image_stack.verify_unchanged(before, after)


def test_image_stack_constraints_protect_installed_and_absent_device_packages(
    image_stack,
):
    from packaging.requirements import Requirement

    constraints = image_stack.constraints_text(
        {"torch": "2.13.0+ppu", "triton": "3.5.0"}
    )
    requirements = {r.name: r for r in map(Requirement, constraints.splitlines())}
    assert requirements["torch"].specifier.contains("2.13.0+ppu")
    assert not requirements["torch"].specifier.contains("2.13.0")
    assert not requirements["triton"].specifier.contains("3.6.0")
    assert not requirements["flash-attn"].specifier.contains("2.8.2")
    assert "vllm" not in requirements


def test_image_stack_rejects_missing_sdk(image_stack, tmp_path):
    with pytest.raises(ValueError, match="missing or empty"):
        image_stack.tree_digest(tmp_path / "missing")


def test_image_stack_hashes_symlinked_library_directories(
    image_stack, stack_trees, tmp_path
):
    sdk, _ = stack_trees
    libraries = tmp_path / "libraries"
    libraries.mkdir()
    (libraries / "runtime.so").write_bytes(b"runtime")
    (sdk / "lib").symlink_to(libraries, target_is_directory=True)
    before = image_stack.tree_digest(sdk)
    (libraries / "runtime.so").write_bytes(b"replacement")
    assert image_stack.tree_digest(sdk) != before


def test_image_stack_handles_directory_symlink_cycles(image_stack, stack_trees):
    sdk, _ = stack_trees
    (sdk / "back").symlink_to(sdk, target_is_directory=True)
    before = image_stack.tree_digest(sdk)
    assert image_stack.tree_digest(sdk) == before
    (sdk / "hgcc").write_bytes(b"changed")
    assert image_stack.tree_digest(sdk) != before


def test_image_stack_hashes_symlinked_files(image_stack, stack_trees, tmp_path):
    sdk, _ = stack_trees
    library = tmp_path / "runtime.so"
    library.write_bytes(b"runtime")
    (sdk / "runtime.so").symlink_to(library)
    before = image_stack.tree_digest(sdk)
    library.write_bytes(b"replacement")
    assert image_stack.tree_digest(sdk) != before


def test_image_stack_rejects_empty_sdk(image_stack, tmp_path):
    with pytest.raises(ValueError, match="missing or empty"):
        image_stack.tree_digest(tmp_path)


def test_image_stack_cli_capture_verify_and_refuse_mutation(tmp_path):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "hgcc").write_bytes(b"compiler")
    site = tmp_path / "site"
    torch = site / "torch"
    torch.mkdir(parents=True)
    (torch / ".ppu_compat").mkdir()
    (torch / ".ppu_compat/compatible_wrapper.h").write_text("header")
    (torch / "__init__.py").write_text('__version__ = "2.13.0"\n')
    dist = site / "torch-2.13.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: torch\nVersion: 2.13.0\n")
    output = tmp_path / "stack.json"
    constraints = tmp_path / "constraints.txt"
    script = ROOT / "scripts/ci/ppu_image_stack.py"

    def run(command, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(script),
                command,
                "--sdk",
                str(sdk),
                "--output",
                str(output),
                *extra,
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(site),
                "PPU_TORCH_ARCHIVE_URL": "not-a-url?query-secret",
            },
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )

    captured = run("capture", "--constraints", str(constraints))
    assert captured.returncode == 0, captured.stderr
    assert "stack_source=image" in captured.stdout
    assert "torch===2.13.0" in constraints.read_text()
    verified = run("verify")
    assert verified.returncode == 0, verified.stderr
    assert "stack_unchanged=true" in verified.stdout
    stock = output.read_text()
    output.write_text(json.dumps({**json.loads(stock), "torch_archive_url": TORCH_URL}))
    refused = run("verify")
    assert refused.returncode != 0
    assert "image stack changed: unexpected fields" in refused.stderr
    assert_no_torch_url(refused.stdout, refused.stderr)
    output.write_text(stock)
    (sdk / "hgcc").write_bytes(b"changed")
    refused = run("verify")
    assert refused.returncode != 0
    assert "image stack changed: sdk_sha256" in refused.stderr


def test_torch_override_is_content_pinned(image_stack):
    assert image_stack.TORCH_OVERRIDE == {
        "torch_archive_sha256": "63e23fedca52f1039b2deac29aa37d7b88d8ba7413f9b5600d223ffb095ec1f7",
        "torch_wheel_sha256": "24a95ab1e6bbc9d8dd61a4347020dd1975e7bdfb06e2110bbc618874a8675760",
    }


TORCH_URL = "https://artifacts.example.invalid/torch.tar.gz?signature=query-secret"
TORCH_LEAKS = (
    "artifacts.example.invalid",
    "signature=",
    "query-secret",
    "derived-secret",
)


def assert_no_torch_url(*texts):
    assert all(secret not in text for text in texts for secret in TORCH_LEAKS)


@pytest.fixture
def torch_archive(image_stack, tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    archive = tmp_path / "test-archive.tar.gz"
    wheel_data = b"verified torch wheel"
    monkeypatch.setenv("PPU_TORCH_ARCHIVE_URL", TORCH_URL)

    def open_archive(self, url, *, timeout):
        assert url == TORCH_URL
        assert timeout == 90
        return archive.open("rb")

    monkeypatch.setattr(image_stack.urllib.request.OpenerDirector, "open", open_archive)

    def create(names):
        with tarfile.open(archive, "w:gz") as target:
            for name in names:
                info = tarfile.TarInfo(name)
                info.size = len(wheel_data)
                target.addfile(info, io.BytesIO(wheel_data))
        monkeypatch.setattr(
            image_stack,
            "TORCH_OVERRIDE",
            {
                "torch_archive_sha256": hashlib.sha256(
                    archive.read_bytes()
                ).hexdigest(),
                "torch_wheel_sha256": hashlib.sha256(wheel_data).hexdigest(),
            },
        )
        return archive

    create(
        [
            "package/torch-2.13.0-cp312-cp312-linux_x86_64.whl",
            "package/torchvision-0.28.0-cp312-cp312-linux_x86_64.whl",
        ]
    )
    return create


@pytest.mark.parametrize(
    ("url", "message"),
    [
        (None, "required"),
        ("", "required"),
        (TORCH_URL.replace("https", "http"), "HTTPS"),
        (TORCH_URL.replace("https", "file"), "HTTPS"),
        (TORCH_URL.replace("://", "://user:query-secret@"), "inline credentials"),
        (TORCH_URL.replace("://", "://user@"), "inline credentials"),
        (TORCH_URL.replace(".invalid", ".invalid:99999"), "valid URL"),
        (TORCH_URL.replace(".invalid", ".invalid\\other"), "valid URL"),
        (TORCH_URL.replace(".invalid", ".invalid\n"), "valid URL"),
        (TORCH_URL.replace(".invalid", ".invalid:query-secret"), "valid URL"),
        ("https:///query-secret", "valid URL"),
        ("not-a-url?query-secret", "valid URL"),
    ],
)
def test_prepare_rejects_invalid_source_before_io(
    image_stack, tmp_path, monkeypatch, capsys, url, message
):
    if url is None:
        monkeypatch.delenv("PPU_TORCH_ARCHIVE_URL", raising=False)
    else:
        monkeypatch.setenv("PPU_TORCH_ARCHIVE_URL", url)
    monkeypatch.setattr(
        image_stack.urllib.request,
        "build_opener",
        lambda *a: pytest.fail("invalid source must not reach the downloader"),
    )
    output = tmp_path / "stack.json"
    constraints = tmp_path / "constraints.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stack",
            "prepare",
            "--sdk",
            str(tmp_path / "nonexistent-sdk"),
            "--output",
            str(output),
            "--constraints",
            str(constraints),
        ],
    )
    with pytest.raises(ValueError, match=f"PPU_TORCH_ARCHIVE_URL.*{message}") as caught:
        image_stack.main()
    assert_no_torch_url(*capsys.readouterr(), str(caught.value))
    assert not output.exists()
    assert not constraints.exists()


def test_prepare_installs_only_verified_torch_and_keeps_other_packages(
    image_stack, stack_trees, torch_archive, monkeypatch
):
    sdk, _ = stack_trees
    versions = {"torch": "2.13.0", "triton": "3.7.0", "torchvision": "0.28.0"}
    monkeypatch.setattr(image_stack, "package_versions", lambda: versions)
    monkeypatch.setenv("PIP_CONSTRAINT", "/not-yet-created/constraints.txt")
    commands = []

    def install(command, **kwargs):
        commands.append(command)
        assert command[:-1] == [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--force-reinstall",
        ]
        assert Path(command[-1]).name == "torch-2.13.0-cp312-cp312-linux_x86_64.whl"
        assert Path(command[-1]).read_bytes() == b"verified torch wheel"
        assert "PIP_CONSTRAINT" not in kwargs["env"]
        assert "PPU_TORCH_ARCHIVE_URL" not in kwargs["env"]
        assert_no_torch_url(*command)
        assert kwargs["check"] is True

    monkeypatch.setattr(subprocess, "run", install)
    before = image_stack.tree_digest(sdk)
    image_stack.install_torch(sdk)
    assert len(commands) == 1
    assert image_stack.tree_digest(sdk) == before


@pytest.mark.parametrize("failure", ["timeout", "connection", "read", "http503"])
def test_prepare_retries_transient_download_before_installing(
    image_stack, stack_trees, torch_archive, monkeypatch, capsys, failure
):
    import io
    import time
    import urllib.error

    opener = image_stack.urllib.request.OpenerDirector
    original_open = opener.open
    attempts, delays, installs, responses = [], [], [], []
    errors = {
        "timeout": TimeoutError(TORCH_URL),
        "connection": urllib.error.URLError(ConnectionResetError("derived-secret")),
        "http503": urllib.error.HTTPError(TORCH_URL, 503, "derived-secret", {}, None),
    }

    class InterruptedResponse(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise ConnectionResetError("derived-secret")
            return super().read(5)

    def open_archive(self, url, *, timeout):
        attempts.append((url, timeout))
        if len(attempts) <= 2:
            if failure != "read":
                raise errors[failure]
            response = InterruptedResponse(b"partial archive")
            responses.append(response)
            return response
        return original_open(self, url, timeout=timeout)

    def install(command, **kwargs):
        assert Path(command[-1]).read_bytes() == b"verified torch wheel"
        installs.append(command)

    monkeypatch.setattr(image_stack, "package_versions", lambda: {})
    monkeypatch.setattr(opener, "open", open_archive)
    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setattr(subprocess, "run", install)
    image_stack.install_torch(stack_trees[0])
    assert attempts == [(TORCH_URL, 90)] * 3
    assert delays == [1, 2]
    assert len(installs) == 1
    assert all(response.closed for response in responses)
    logs = capsys.readouterr()
    assert "retrying in 1s" in logs.err and "retrying in 2s" in logs.err
    assert_no_torch_url(*logs)


@pytest.mark.parametrize(
    ("kind", "expected_delays"), [("timeout", [1, 2]), ("http404", []), ("invalid", [])]
)
def test_prepare_download_failure_is_sanitized(
    image_stack, stack_trees, monkeypatch, capsys, kind, expected_delays
):
    import time
    import traceback
    import urllib.error

    failure = {
        "timeout": TimeoutError(TORCH_URL),
        "http404": urllib.error.HTTPError(TORCH_URL, 404, "derived-secret", {}, None),
        "invalid": ValueError("derived-secret"),
    }[kind]
    attempts, delays = [], []
    monkeypatch.setenv("PPU_TORCH_ARCHIVE_URL", TORCH_URL)

    def open_archive(self, url, *, timeout):
        attempts.append((url, timeout))
        raise failure

    monkeypatch.setattr(image_stack, "package_versions", lambda: {})
    monkeypatch.setattr(image_stack.urllib.request.OpenerDirector, "open", open_archive)
    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("failed downloads must not reach installation"),
    )
    with pytest.raises(ValueError, match="Torch archive download failed") as caught:
        image_stack.install_torch(stack_trees[0])
    assert attempts == [(TORCH_URL, 90)] * (len(expected_delays) + 1)
    assert delays == expected_delays
    assert caught.value.__context__ is None
    assert_no_torch_url(
        *capsys.readouterr(), "".join(traceback.format_exception(caught.value))
    )


@pytest.mark.parametrize(
    "redirect",
    [TORCH_URL.replace("https", "http"), TORCH_URL.replace("://", "://user@")],
)
def test_prepare_refuses_unsafe_redirect(image_stack, redirect):
    req = image_stack.urllib.request.Request(TORCH_URL)
    with pytest.raises(ValueError, match="Invalid Torch archive redirect") as caught:
        image_stack._HTTPSRedirect().redirect_request(req, None, 302, "", {}, redirect)
    assert_no_torch_url(str(caught.value))


@pytest.mark.parametrize("damage", ["archive", "wheel", "missing", "duplicate"])
def test_prepare_rejects_invalid_torch_before_pip(
    image_stack, stack_trees, torch_archive, monkeypatch, damage
):
    import time

    monkeypatch.setattr(
        time, "sleep", lambda _: pytest.fail("validation errors must not be retried")
    )
    if damage in ("archive", "wheel"):
        image_stack.TORCH_OVERRIDE[f"torch_{damage}_sha256"] = "0" * 64
    elif damage == "missing":
        torch_archive(["package/torchvision-0.28.0-cp312-cp312-linux_x86_64.whl"])
    else:
        torch_archive(
            [
                "first/torch-2.13.0-cp312-cp312-linux_x86_64.whl",
                "second/torch-2.13.0-cp312-cp312-linux_x86_64.whl",
            ]
        )
    monkeypatch.setattr(image_stack, "package_versions", lambda: {})
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("unverified packages must not be installed"),
    )
    message = (
        f"SHA256 mismatch for Torch {damage}"
        if damage in ("archive", "wheel")
        else "exactly one"
    )
    with pytest.raises(ValueError, match=message):
        image_stack.install_torch(stack_trees[0])


@pytest.mark.parametrize("damage", ["sdk", "packages"])
def test_prepare_rejects_changes_outside_torch(
    image_stack, stack_trees, torch_archive, monkeypatch, damage
):
    sdk, _ = stack_trees
    versions = {"torch": "2.13.0", "triton": "3.7.0"}
    monkeypatch.setattr(image_stack, "package_versions", lambda: dict(versions))

    def install(*args, **kwargs):
        if damage == "sdk":
            (sdk / "hgcc").write_bytes(b"changed")
        else:
            versions["triton"] = "different"

    monkeypatch.setattr(subprocess, "run", install)
    with pytest.raises(ValueError, match="image stack changed"):
        image_stack.install_torch(sdk)


def parse_build_diagnostics(text):
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        assert sep and key, f"Invalid build diagnostics: {line!r}"
        assert key == "status" or key not in fields, f"Duplicate build field: {key}"
        fields[key] = value
    return fields


@pytest.mark.parametrize(
    "extra,reason",
    [
        ("pip installation progress", "Invalid build diagnostics"),
        ("=missing-key", "Invalid build diagnostics"),
        ("sdk_sha256=second", "Duplicate build field: sdk_sha256"),
    ],
)
def test_build_diagnostics_reject_noise_and_duplicates(extra, reason):
    text = (
        "status=running\nsdk_sha256=first\nstack_source=image+torch\nstatus=succeeded\n"
    )
    assert parse_build_diagnostics(text)["status"] == "succeeded"
    with pytest.raises(AssertionError, match=reason):
        parse_build_diagnostics(text + extra)


@pytest.mark.parametrize("header", [True, False])
def test_prepare_records_replacement_provenance_and_checks_header(
    image_stack, stack_trees, torch_archive, tmp_path, monkeypatch, header, capsys
):
    from types import SimpleNamespace

    original_run = subprocess.run
    sdk, torch_root = stack_trees
    if header:
        (torch_root / ".ppu_compat").mkdir()
        (torch_root / ".ppu_compat/compatible_wrapper.h").write_text("header")
    output = tmp_path / "stack.json"
    constraints = tmp_path / "constraints.txt"
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(image_stack, "package_versions", lambda: {"torch": "2.13.0"})

    def install(*args, **kwargs):
        assert "torch" not in sys.modules
        assert "PPU_TORCH_ARCHIVE_URL" not in kwargs["env"]
        print("pip installation progress", file=kwargs.get("stdout"))
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(
                __file__=str(torch_root / "__init__.py"), __version__="2.13.0"
            ),
        )

    monkeypatch.setattr(subprocess, "run", install)
    argv = ["stack", "prepare", "--sdk", str(sdk), "--output", str(output)]
    monkeypatch.setattr(
        sys,
        "argv",
        [*argv, "--constraints", str(constraints), "--require-ppu-headers"],
    )
    if not header:
        with pytest.raises(ValueError, match="compatible_wrapper.h"):
            image_stack.main()
        assert not output.exists()
        assert_no_torch_url(*capsys.readouterr())
        return
    image_stack.main()
    captured = capsys.readouterr()

    manifest = tmp_path / "build-manifest.txt"
    text = SCRIPT.read_text()
    start = text.index("{\n    printf 'status=running")
    end = text.index('} >>"${MANIFEST}"', start) + len('} >>"${MANIFEST}"')
    original_run(
        ["bash", "-c", text[start:end]],
        env={
            **os.environ,
            "MANIFEST": str(manifest),
            "VLLM_REF": "a" * 40,
            "PYTORCH_SAIL_ARCH": "ppu_15;ppu_10",
        },
        check=True,
    )
    manifest.write_text(manifest.read_text() + captured.out)
    diagnostics = parse_build_diagnostics(manifest.read_text())
    assert diagnostics["stack_source"] == "image+torch"
    record = output.read_text()
    observed = json.loads(record)
    assert observed["stack_source"] == "image+torch"
    assert all(observed[k] == v for k, v in image_stack.TORCH_OVERRIDE.items())
    assert "torch_archive_url" not in observed
    assert "torch===2.13.0" in constraints.read_text()
    assert_no_torch_url(*captured, record, constraints.read_text())

    class UnreadableEnv:
        def get(self, key):
            pytest.fail(f"capture/verify must not read environment variable {key}")

    monkeypatch.setattr(image_stack, "os", SimpleNamespace(environ=UnreadableEnv()))
    monkeypatch.setattr(
        sys, "argv", ["stack", "capture", *argv[2:], "--constraints", str(constraints)]
    )
    image_stack.main()
    assert json.loads(output.read_text())["stack_source"] == "image"
    monkeypatch.setattr(sys, "argv", ["stack", "verify", *argv[2:]])
    for stack in (observed, {**observed, "torch_archive_url": TORCH_URL}):
        saved = json.dumps(stack)
        output.write_text(saved)
        image_stack.main()
        assert output.read_text() == saved  # Verify does not rewrite legacy records.
        verified = capsys.readouterr()
        assert "stack_unchanged=true" in verified.out
        assert_no_torch_url(*verified)
    legacy = {**observed, "torch_archive_url": TORCH_URL}
    for key in ("torch_archive_sha256", "torch_wheel_sha256", "packages", "sdk_sha256"):
        output.write_text(json.dumps({**legacy, key: "tampered"}))
        with pytest.raises(ValueError, match=key) as caught:
            image_stack.main()
        assert_no_torch_url(str(caught.value))
    output.write_text(json.dumps(legacy))
    (torch_root / "_C.so").write_bytes(b"modified after preparation")
    with pytest.raises(ValueError, match="torch_sha256"):
        image_stack.main()


@pytest.mark.parametrize("script", ["ppu_pin_ut.sh", "ppu_e2e_smoke.sh"])
def test_runtime_scripts_capture_same_image_stack_before_installing_wheels(script):
    text = (ROOT / "scripts/ci" / script).read_text()
    capture = text.index('ppu_image_stack.py" capture')
    install = text.index("python -m pip install")
    verify = text.index('ppu_image_stack.py" verify')
    assert capture < install < verify
    assert "--constraints" in text[capture:install]


@pytest.mark.parametrize(
    ("script", "package", "extra"),
    [
        ("ppu_e2e_smoke.sh", "transformers", ""),
        ("ppu_pin_ut.sh", "nvtx", "profiling"),
    ],
)
@pytest.mark.parametrize("preinstalled", [True, False])
def test_runtime_lanes_check_wheel_dependencies_before_verifying_image_stack(
    script, package, extra, preinstalled, tmp_path
):
    text = (ROOT / "scripts/ci" / script).read_text()
    start = text.index("python -m pip install")
    end = text.index("\n\n", text.index('ppu_image_stack.py" verify', start))
    dist_info = tmp_path / "vllm_sail-0.0.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Name: vllm-sail\n"
        "Version: 0.0.0\n"
        "Provides-Extra: profiling\n"
        "Requires-Dist: transformers==5.19.0\n"
        'Requires-Dist: transformers>=5.18.0; python_version >= "3.10"\n'
        'Requires-Dist: transformers==5.20.0; python_version < "3.10"\n'
        'Requires-Dist: nvtx>=0.2.17; extra == "profiling"\n'
        'Requires-Dist: nvtx==9.0.0; extra == "dev"\n'
        "Requires-Dist: unrelated>=1\n"
    )
    calls = tmp_path / "calls.jsonl"
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALLS'], 'a') as log:\n"
        "    log.write(json.dumps([sys.argv[1:], os.environ.get('PIP_CONSTRAINT')]) + '\\n')\n"
        "if sys.argv[1] == '-':\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "if '--dry-run' in sys.argv and os.environ['PREINSTALLED'] == '0':\n"
        "    sys.exit(1)\n"
    )
    python.chmod(0o755)
    subprocess.run(
        [
            "bash",
            "-euc",
            'source "${ROOT_DIR}/scripts/ci/ppu_ci_deps.sh"\n'
            "vllm_wheels=(/wheels/vllm.whl)\n"
            "sail_wheels=(/wheels/vllm_sail.whl)\n" + text[start:end],
        ],
        env={
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(tmp_path),
            "ROOT_DIR": str(ROOT),
            "WHEELS_DIR": str(tmp_path),
            "REUSE_RESULTS_DIR": str(tmp_path),
            "UT_RESULTS_DIR": str(tmp_path),
            "PIP_CONSTRAINT": str(tmp_path / "image-constraints.txt"),
            "CALLS": str(calls),
            "PREINSTALLED": str(int(preinstalled)),
            "BASH_ENV": "/dev/null",
        },
        cwd=tmp_path,
        check=True,
    )
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    assert recorded[-1][0][1] == "verify"
    metadata_index = next(
        i for i, (args, _) in enumerate(recorded) if args == ["-", package, extra]
    )
    installed_wheels = recorded[:metadata_index]
    assert installed_wheels
    assert all("--force-reinstall" in args for args, _ in installed_wheels)

    extra_args = {
        "ppu_pin_ut.sh": ["-r", str(ROOT / "requirements/dev.txt")],
    }.get(script, [])
    selected = {
        "transformers": ["transformers==5.19.0", "transformers>=5.18.0"],
        "nvtx": ["nvtx>=0.2.17"],
    }[package]
    pip = ["-m", "pip", "install"]
    expected = [[*pip, "--dry-run", "--no-index", *extra_args, *selected]]
    if not preinstalled:
        expected.append([*pip, *extra_args, *selected])
    constraint = str(tmp_path / "image-constraints.txt")
    assert recorded[metadata_index + 1 : -1] == [
        [args, constraint] for args in expected
    ]


@pytest.mark.parametrize(
    ("package", "installed", "error"),
    [
        ("pytest", "9.1.0", None),
        ("pytest", "9.2.0", None),
        ("pytest", "9.0.0", "needs pytest"),
        ("pytest", "10.0.0", "needs pytest"),
        ("pytest", None, "missing pytest"),
        ("tblib", "3.2.0", None),
        ("tblib", None, "missing tblib"),
        ("transformers", None, "missing transformers"),
        ("transformers", "5.17.0", "needs transformers>=5.18"),
        ("transformers", "5.20.0", "needs transformers<5.20"),
    ],
)
def test_reuse_checks_only_installed_dependencies_offline(
    tmp_path, package, installed, error
):
    import packaging

    # Run the real wheel metadata reader and preflight without host site-packages.
    (tmp_path / "packaging").symlink_to(Path(packaging.__file__).parent)
    versions = {"pytest": "9.1.0", "tblib": "3.1.0", "transformers": "5.19.0"}
    versions[package] = installed
    for name, value in {"vllm-sail": "1.0", **versions}.items():
        if value is None:
            continue
        dist = tmp_path / f"{name.replace('-', '_')}-{value}.dist-info"
        dist.mkdir()
        metadata = f"Name: {name}\nVersion: {value}\n"
        if name == "vllm-sail":
            metadata += (
                "Requires-Dist: transformers>=5.18\n"
                "Requires-Dist: transformers<5.20\n"
                'Requires-Dist: transformers==0; extra == "unrelated"\n'
            )
        (dist / "METADATA").write_text(metadata)

    script = (ROOT / "scripts/ci/ppu_upstream_reuse.sh").read_text()
    start = script.index("export PIP_NO_INDEX=")
    end = script.index("\n\n", script.index('ppu_image_stack.py" verify', start))
    result = subprocess.run(
        [
            "bash",
            "-euc",
            """
source "$CI_DEPS"
python() {
    if [[ "$1" == "-" ]]; then
        "$TEST_PYTHON" -S "$@"
    elif [[ "$1" == */ppu_image_stack.py ]]; then
        echo "$2" >> calls
    else
        echo "$PIP_NO_INDEX $*" >> calls
    fi
}
"""
            + script[start:end],
        ],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "BASH_ENV": "/dev/null",
            "CI_DEPS": str(ROOT / "scripts/ci/ppu_ci_deps.sh"),
            "TEST_PYTHON": sys.executable,
            "ROOT_DIR": str(ROOT),
            "REUSE_RESULTS_DIR": str(tmp_path),
            "WHEELS_DIR": "wheels",
        },
        capture_output=True,
        text=True,
    )
    expected_calls = [
        "1 -m pip install --no-index --no-deps --force-reinstall "
        "wheels/vllm/*.whl wheels/vllm-sail/*.whl"
    ]
    if error:
        assert result.returncode != 0
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert f"{package}=={installed}" in result.stdout
        expected_calls.append("verify")
    assert (tmp_path / "calls").read_text().splitlines() == expected_calls


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ("nvtx", "Missing active transformers requirement"),
        (
            "transformers @ https://example.invalid/transformers.whl",
            "Expected an index requirement for transformers",
        ),
    ],
)
def test_runtime_wheel_dependency_rejects_invalid_inputs_before_pip(
    spec, error, tmp_path
):
    metadata = tmp_path / "vllm_sail-0.0.0.dist-info" / "METADATA"
    metadata.parent.mkdir()
    metadata.write_text(f"Name: vllm-sail\nVersion: 0.0.0\nRequires-Dist: {spec}\n")
    result = subprocess.run(
        [
            "bash",
            "-euc",
            'source "$CI_DEPS"\n'
            'python() { "$TEST_PYTHON" "$@"; }\n'
            'ppu_ci_install_if_missing() { echo "unexpected pip invocation"; }\n'
            "ppu_ci_install_wheel_dependency transformers ''",
        ],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(tmp_path),
            "BASH_ENV": "/dev/null",
            "CI_DEPS": str(ROOT / "scripts/ci/ppu_ci_deps.sh"),
            "TEST_PYTHON": sys.executable,
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    ("first_failure", "selected"),
    [
        (None, 1),
        ("manifest", 2),
        ("wheel_hash", 2),
        ("extension_hash", 2),
        ("pin", 2),
        ("sail_commit", 2),
        ("fingerprint", 2),
        ("missing_sidecar", 2),
        ("invalid_sidecar", 2),
        ("extract", 2),
        ("copy", 2),
        ("third", 3),
        ("all", None),
        ("legacy", 1),
        ("vllm_only", None),
        ("vllm_fingerprint", None),
        ("vllm_wheel_hash", None),
        ("tagged_vllm_only", None),
        ("tagged_image_changed", None),
        ("tagged_image_unverified", None),
    ],
)
def test_native_repack_selects_first_verified_donor(
    tmp_path: Path, first_failure: str | None, selected: int | None
) -> None:
    source = make_native_source(tmp_path / "source")
    helper_path = "scripts/ci/ppu_wheel_manifest.py"
    (source / helper_path).write_text("raise RuntimeError('candidate helper ran')\n")
    arch = "ppu_15;ppu_10"
    fingerprint = manifest.native_fingerprint(
        source, pytorch_sail_arch=arch, vllm_sail_hg_flags="-O3"
    )
    pin, sail_commit = "1" * 40, "2" * 40
    tagged = first_failure in {
        "tagged_vllm_only",
        "tagged_image_changed",
        "tagged_image_unverified",
    }
    upstream_only = tagged or first_failure in {
        "vllm_only",
        "vllm_fingerprint",
        "vllm_wheel_hash",
    }
    image = f"sdk@sha256:{'a' * 64}" if upstream_only else ""
    image_id = ""
    if tagged:
        image = f"docker-image-id:sha256:{'a' * 64}"
        if first_failure != "tagged_image_unverified":
            digest = "b" if first_failure == "tagged_image_changed" else "a"
            image_id = f"sha256:{digest * 64}"
        else:
            fingerprint = manifest.native_fingerprint(
                source,
                build_image="sdk:ci",
                pytorch_sail_arch=arch,
                vllm_sail_hg_flags="-O3",
            )
    donor_root = tmp_path / "native-reuse"
    for slot in ("1", "2", "3", "upstream"):
        if slot == "upstream" and not upstream_only:
            continue
        donor = donor_root / slot
        data = make_donor(
            donor,
            vllm_commit=pin,
            sail_commit=sail_commit,
            fingerprint=(
                manifest.native_fingerprint(
                    source,
                    build_image=image,
                    pytorch_sail_arch=arch,
                    vllm_sail_hg_flags="-O3",
                )
                if slot == "upstream"
                else fingerprint
            ),
        )
        failure = first_failure if slot == "1" else None
        if first_failure == "all":
            failure = "sail_commit"
        elif first_failure == "third" and slot in {"1", "2"}:
            failure = "pin"
        if failure not in {"missing_sidecar", "legacy"}:
            expected = "invalid" if failure == "invalid_sidecar" else sail_commit
            donor.with_suffix(".source").write_text(expected + "\n")

        if failure == "wheel_hash":
            wheel = donor / data["wheels"]["vllm"]["file"]
            wheel.write_bytes(wheel.read_bytes() + b"changed")
        elif failure == "extension_hash":
            data["native_reuse"]["extensions"]["_C"]["sha256"] = "0" * 64
        elif failure == "pin":
            data["commits"]["vllm"] = "0" * 40
        elif failure == "sail_commit":
            data["commits"]["vllm-sail"] = "0" * 40
        elif failure == "fingerprint":
            data["native_reuse"]["fingerprint"] = "0" * 64
        if slot == "upstream":
            data["vllm_build_fingerprint"] = manifest.vllm_build_fingerprint(
                source, commit=pin, image=image
            )
            if first_failure == "vllm_fingerprint":
                data["vllm_build_fingerprint"] = "0" * 64
            elif first_failure == "vllm_wheel_hash":
                wheel = donor / data["wheels"]["vllm"]["file"]
                wheel.write_bytes(wheel.read_bytes() + b"changed")
        (donor / manifest.MANIFEST).write_text(
            "{" if failure == "manifest" else json.dumps(data)
        )

    # Inject failures after partial writes while exercising the real CLI and shell.
    injector = tmp_path / "fail_donor.py"
    injector.write_text(
        """
import os
import runpy
import sys

main = runpy.run_path(sys.argv.pop(1))["main"]
namespace = main.__globals__

def fail_extract(wheel, output):
    (output / "partial.so").write_bytes(b"partial")
    raise OSError("injected extraction failure")

def fail_copy(wheel, destination):
    destination.write_bytes(b"partial")
    raise OSError("injected copy failure")

if os.environ["TEST_FAILURE"] == "extract":
    namespace["_extract_native"] = fail_extract
else:
    namespace["shutil"].copyfile = fail_copy
main()
"""
    )
    headers = """
python() {
    [[ "$1" == -IS ]] || exit 77
    shift
    if [[ "$3" == "$TEST_FIRST_DONOR" && "$TEST_FAILURE" =~ ^(extract|copy)$ ]]; then
        "$TEST_PYTHON" "$TEST_INJECTOR" "$@"
    else
        "$TEST_PYTHON" "$@"
    fi
}
git() {
    [[ "$1" == init ]]
    printf 'entered cold build\n'
}
"""
    script = SCRIPT.read_text()
    start = script.index('VLLM_SRC="${WORK_DIR}/vllm"')
    cold_init = '    git init "${VLLM_SRC}"'
    end = script.index(cold_init, start) + len(cold_init)
    work = tmp_path / "work"
    wheels = tmp_path / "wheels"
    work.mkdir()
    wheels.mkdir()
    build_manifest = tmp_path / "build-manifest.txt"
    build_manifest.touch()
    result = subprocess.run(
        [
            "bash",
            "-e",
            "-u",
            "-o",
            "pipefail",
            "-c",
            headers + script[start:end] + "\nfi\n",
        ],
        env={
            **os.environ,
            "ROOT_DIR": str(source),
            "CI_DIR": str(SCRIPT.parent),
            "WORK_DIR": str(work),
            "VLLM_WHEEL_DIR": str(wheels),
            "VLLM_REF": pin,
            "PYTORCH_SAIL_ARCH": arch,
            "VLLM_SAIL_NATIVE_REUSE_DIR": str(donor_root / "1"),
            "VLLM_SAIL_NATIVE_REUSE_ROOT": (
                "" if first_failure == "legacy" else str(donor_root)
            ),
            "VLLM_SAIL_BUILD_IMAGE": "sdk:ci" if tagged else image,
            "VLLM_SAIL_BUILD_IMAGE_ID": image_id,
            "VLLM_REPOSITORY": "https://github.com/vllm-project/vllm.git",
            "PREPARED_ENV": "0",
            "CMAKE_BUILD_TYPE": "Release",
            "CMAKE_HGCC_DIR": "",
            "VLLM_SAIL_HG_FLAGS": "-O3",
            "VLLM_SAIL_HG_STD": "20",
            "MANIFEST": str(build_manifest),
            "TEST_PYTHON": sys.executable,
            "TEST_FIRST_DONOR": str(donor_root / "1"),
            "TEST_FAILURE": first_failure or "",
            "TEST_INJECTOR": str(injector),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    attempted = [
        line.rsplit("/", 1)[-1]
        for line in result.stdout.splitlines()
        if line.startswith("Verifying native reuse donor: ")
    ]
    expected_order = list(range(1, (selected or 3) + 1))
    if first_failure in {"missing_sidecar", "invalid_sidecar"}:
        expected_order.remove(1)
    elif first_failure == "tagged_image_unverified":
        expected_order = []
    assert attempted == [str(slot) for slot in expected_order]
    if first_failure in {"vllm_only", "tagged_vllm_only"}:
        assert "entered cold build" not in result.stdout
        assert "reuse_mode=vllm-only\n" in build_manifest.read_text()
        (wheel,) = wheels.iterdir()
        donor_wheel = next((donor_root / "upstream").rglob("vllm-*.whl"))
        assert wheel.read_bytes() == donor_wheel.read_bytes()
        assert not list(work.iterdir())
    elif selected is None:
        assert "entered cold build" in result.stdout
        assert "reuse_source=" not in build_manifest.read_text()
        assert not list(wheels.iterdir())
        assert not list(work.iterdir())
    else:
        assert "entered cold build" not in result.stdout
        assert (
            f"reuse_source={donor_root / str(selected)}\n" in build_manifest.read_text()
        )
        assert [wheel.name for wheel in wheels.iterdir()] == [
            next((donor_root / str(selected)).rglob("vllm-*.whl")).name
        ]
        (extensions,) = work.iterdir()
        assert {path.name for path in extensions.iterdir()} == {
            f"{module}.abi3.so" for module in manifest.NATIVE_MODULES
        }
