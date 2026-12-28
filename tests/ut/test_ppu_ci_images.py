# SPDX-License-Identifier: Apache-2.0
import base64
import hashlib
import io
import json
from email.message import Message
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler

import pytest

from scripts.ci import ppu_ci_images as images
from scripts.ci import ppu_pr_image
from scripts.ci.ppu_ci_command import Rejected

REPO = "registry.example/team/runtime"
CONFIG = {"schema": 1, "runtime_image": REPO + ":v0.34.0-build"}
BODY = b'{"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[]}'
DIGEST = "sha256:" + hashlib.sha256(BODY).hexdigest()


@pytest.fixture(autouse=True)
def isolate_image_environment(monkeypatch):
    for key in tuple(images.os.environ):
        if key.startswith("PPU_CI_RUNTIME_"):
            monkeypatch.delenv(key)

    def no_network(*args, **kwargs):
        pytest.fail("Unexpected registry lookup")

    monkeypatch.setattr(images, "build_opener", no_network)


@pytest.mark.parametrize(
    "digest",
    [
        "other.example/repo@" + DIGEST,
        "@" + DIGEST,
        DIGEST.upper(),
        DIGEST + "\nextra=1",
        "short",
        "",
    ],
)
def test_k8s_image_rejects_bad_digest_or_symlink_without_leaks(
    digest, tmp_path, monkeypatch, capsys
):
    config = tmp_path / "image.json"
    config.write_text(json.dumps(CONFIG))
    if not digest:
        link = tmp_path / "link.json"
        link.symlink_to(config)
        config = link
    out = tmp_path / "output"
    env = tmp_path / "environment"
    monkeypatch.setenv("PR_IMAGE_DIGEST", digest)
    args = [
        "--k8s-image",
        "--config",
        str(config),
        "--github-output",
        str(out),
        "--github-env",
        str(env),
    ]
    assert images.main(args) == 2
    assert not out.exists() and not env.exists()
    stdout, stderr = capsys.readouterr()
    assert not stdout and REPO not in stderr and (not digest or digest not in stderr)


def test_build_image_rejects_invalid_config_without_output(tmp_path, capsys):
    path = tmp_path / "sdk.json"
    out = tmp_path / "output"
    args = ["--build-image", "--config", str(path), "--github-output", str(out)]
    sdk = images.load_build_image()
    for payload in (
        CONFIG,
        {**CONFIG, "build_image": sdk},
        {"schema": True, "build_image": sdk},
        {"schema": 2, "build_image": sdk},
        {"schema": 1, "build_image": None},
        {
            "schema": 1,
            "build_image": "download.t-head.cn/docker_release/pytorch:latest",
        },
        {"schema": 1, "build_image": "other.example/sdk@" + DIGEST},
        {"schema": 1, "build_image": sdk + "\nOUTPUT=bad"},
    ):
        path.write_text(json.dumps(payload))
        assert images.main(args) != 0
        assert not out.exists()
        assert sdk not in capsys.readouterr().err
    alternate = sdk.split("@")[0] + "@" + DIGEST
    path.write_text(json.dumps({"schema": 1, "build_image": alternate}))
    assert images.main(args) == 0
    assert out.read_text() == f"build_image={alternate}\n"


@pytest.fixture
def pr_image(monkeypatch):
    from tests.ut.test_ppu_ci_command import (
        BLOB,
        CHANGED,
        OLD,
        PR,
        ROOT,
        SHA,
        add_tree,
        executor_setup,
        tree_entry,
        tree_payload,
    )

    monkeypatch.setattr(images, "load_ci_images", lambda: CONFIG)
    config = {"schema": 1, "runtime_image": REPO + ":candidate"}
    lock = {
        "tag": "candidate",
        "reference_sha256": hashlib.sha256(
            config["runtime_image"].encode()
        ).hexdigest(),
        "digest": DIGEST,
    }

    def select(
        *,
        paths=(ppu_pr_image.CONFIG, ppu_pr_image.LOCK),
        mode="100644",
        base="main",
        head=SHA,
        large=False,
        changed=True,
    ):
        control, gh, _ = executor_setup()
        pr = {
            **PR,
            "base": {**PR["base"], "ref": base, "sha": OLD},
            "changed_files": 301 if large else len(paths),
        }
        gh.add("GET", ROOT + "/pulls/7", pr)
        gh.page("/pulls/7/files", [{"filename": path} for path in paths])
        entries = [
            tree_entry(ppu_pr_image.CONFIG, oid=BLOB, mode=mode),
            tree_entry(ppu_pr_image.LOCK, oid=CHANGED),
        ]
        add_tree(gh, SHA, tree_payload(entries))
        if large:
            ancestor = "d" * 40
            gh.add(
                "GET",
                ROOT + f"/compare/{OLD}...{SHA}",
                {"merge_base_commit": {"sha": ancestor}},
                params={"per_page": 1},
            )
            add_tree(gh, ancestor, tree_payload([] if changed else entries))
        for oid, value in ((BLOB, config), (CHANGED, lock)):
            raw = json.dumps(value).encode()
            gh.add(
                "GET",
                ROOT + f"/git/blobs/{oid}",
                {
                    "encoding": "base64",
                    "size": len(raw),
                    "content": base64.b64encode(raw).decode(),
                },
            )
        return ppu_pr_image.select_digest(control, "7", head)

    return select, config, lock


def test_pr_image_selection_uses_only_explicit_changes(pr_image, monkeypatch):
    select, _, _ = pr_image
    calls = registry(monkeypatch)
    assert select() == DIGEST
    assert select(paths=[ppu_pr_image.LOCK]) == DIGEST
    assert select(large=True) == DIGEST
    assert [request.full_url for request, _ in calls] == [
        "https://registry.example/v2/team/runtime/manifests/candidate"
    ] * 3
    assert select(paths=["vllm_sail/platform.py"]) == ""
    assert select(base="releases/v0.34.0") == ""
    assert select(large=True, changed=False) == ""
    assert len(calls) == 3


def test_explicit_pin_overrides_old_tag_lock_without_registry(pr_image):
    select, config, lock = pr_image
    pin = "sha256:" + "7" * 64
    assert pin != lock["digest"]
    config["runtime_image"] = REPO + "@" + pin
    assert select(paths=[ppu_pr_image.CONFIG]) == pin
    assert images.select_recipe_image(config, {}) == {
        "image": config["runtime_image"],
        "digest": "@" + pin,
    }


def test_pr_image_rejects_well_formed_but_stale_lock(pr_image, monkeypatch):
    select, _, lock = pr_image
    lock["digest"] = "sha256:" + "e" * 64
    calls = registry(monkeypatch)
    with pytest.raises(Rejected, match="Invalid PR runtime image"):
        select(paths=[ppu_pr_image.LOCK])
    assert len(calls) == 1


def test_pr_image_registry_failure_does_not_fall_back_or_leak(pr_image, monkeypatch):
    select, _, _ = pr_image
    registry(monkeypatch, error=URLError("private registry details"))
    with pytest.raises(Rejected, match="Invalid PR runtime image") as exc:
        select()
    assert "private registry details" not in str(exc.value)


@pytest.mark.parametrize("field", ["tag", "reference_sha256", "digest"])
def test_pr_image_invalid_lock_fails_closed(pr_image, field):
    select, _, lock = pr_image
    lock[field] = "invalid"
    with pytest.raises(Rejected, match="Invalid PR runtime image"):
        select()


def test_pr_image_rejects_stale_head_symlink_and_foreign_repository(pr_image):
    select, config, _ = pr_image
    with pytest.raises(Rejected, match="head changed"):
        select(head="e" * 40)
    with pytest.raises(Rejected, match="Invalid PR runtime image"):
        select(mode="120000")
    config["runtime_image"] = REPO + "-other@" + DIGEST
    with pytest.raises(Rejected, match="Invalid PR runtime image"):
        select()


def registry(
    monkeypatch,
    *,
    digests=None,
    body=BODY,
    status=200,
    media_type=images._MANIFEST_TYPES[1],
    encoding=None,
    final_url=None,
    error=None,
):
    headers = Message()
    headers["Content-Type"] = media_type
    for digest in [DIGEST] if digests is None else digests:
        headers["Docker-Content-Digest"] = digest
    if encoding:
        headers["Content-Encoding"] = encoding
    calls = []

    def open_manifest(request, timeout):
        calls.append((request, timeout))
        if error:
            raise error
        response = io.BytesIO(body)
        response.status = status
        response.headers = headers

        def geturl():
            return final_url or request.full_url

        response.geturl = geturl
        return response

    def opener(*handlers):
        assert any(isinstance(h, images._NoRedirect) for h in handlers)
        proxy = next(h for h in handlers if isinstance(h, ProxyHandler))
        assert proxy.proxies == {}
        return SimpleNamespace(open=open_manifest)

    monkeypatch.setattr(images, "build_opener", opener)
    return calls


@pytest.mark.parametrize("media_type", images._MANIFEST_TYPES)
def test_https_tag_resolution_verifies_manifest(monkeypatch, media_type):
    calls = registry(monkeypatch, media_type=media_type)
    selected = images.select_recipe_image(
        CONFIG, {"PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1"}
    )
    assert selected == {"image": REPO + "@" + DIGEST, "digest": "@" + DIGEST}
    assert len(calls) == 1
    request, timeout = calls[0]
    assert (
        request.full_url
        == "https://registry.example/v2/team/runtime/manifests/nightly-1"
    )
    assert request.get_method() == "GET"
    assert request.get_header("Accept") == ", ".join(images._MANIFEST_TYPES)
    assert request.get_header("Accept-encoding") == "identity"
    assert timeout == 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"digests": []},
        {"digests": ["sha256:short"]},
        {"digests": ["sha256:" + "A" * 64]},
        {"digests": ["sha256:" + "a" * 64]},
        {"digests": [DIGEST, DIGEST]},
        {"digests": [DIGEST, "sha256:" + "b" * 64]},
        {"digests": [DIGEST + "," + DIGEST]},
        {"body": BODY + b" "},
        {"body": b""},
        {"status": 302},
        {"status": 401},
        {"media_type": "text/html"},
        {"encoding": "gzip"},
        {"final_url": "https://other.example/v2/team/runtime/manifests/nightly-1"},
    ],
)
def test_registry_invalid_responses_fail_closed(monkeypatch, kwargs):
    calls = registry(monkeypatch, **kwargs)
    with pytest.raises(ValueError):
        images.select_recipe_image(CONFIG, {"PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1"})
    assert len(calls) == 1


def test_pull_grant_is_repo_bound_and_not_redirected(monkeypatch):
    calls = registry(monkeypatch)
    for repo in ("other.example/team/runtime", REPO):
        monkeypatch.setenv(
            "PPU_CI_MANIFEST_PULL_AUTH",
            json.dumps({"repo": repo, "username": "reader", "password": "mock"}),
        )
        if repo != REPO:
            with pytest.raises(ValueError):
                images.resolve_manifest_digest(REPO, "nightly-1")
            assert not calls
        else:
            assert images.resolve_manifest_digest(REPO, "nightly-1") == DIGEST
            assert (
                calls[0][0]
                .unredirected_hdrs.get("Authorization", "")
                .startswith("Basic ")
            )


def test_manifest_size_is_bounded(monkeypatch):
    monkeypatch.setattr(images, "_MAX_MANIFEST_BYTES", len(BODY) - 1)
    registry(monkeypatch)
    with pytest.raises(ValueError, match="size"):
        images.resolve_manifest_digest(REPO, "nightly-1")


def test_redirects_are_rejected():
    with pytest.raises(ValueError):
        images._NoRedirect().redirect_request(
            None, None, 302, "redirect", {}, "https://other.example/manifest"
        )


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"PPU_CI_RUNTIME_VERSION": "main"},
        {"PPU_CI_RUNTIME_VERSION": "v0.34.0"},
        {"PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS": "other.example/team/"},
    ],
)
def test_default_versioned_tag_is_pinned(env, monkeypatch):
    calls = registry(monkeypatch)
    assert images.select_recipe_image(CONFIG, env) == {
        "image": REPO + "@" + DIGEST,
        "digest": "@" + DIGEST,
    }
    assert len(calls) == 1


def test_checked_in_default_uses_verified_digest_without_registry():
    config = images.load_ci_images()
    image = config["runtime_image"]
    if "@" in image:
        digest = image.split("@", 1)[1]
    else:
        lock = images.Path(images.__file__).with_name(
            "ppu_recipe_default_image.lock.json"
        )
        digest = json.loads(lock.read_text())["digest"]
    # The old host workflow exported the reviewed main config over any ambient
    # default image. Neither a stale default tag nor an unused override repo
    # may cause a private registry read for a no-input Nightly run.
    assert images.select_recipe_image(
        config,
        {
            "PPU_CI_RUNTIME_IMAGE": REPO + ":ambient",
            "PPU_CI_RUNTIME_IMAGE_REPO": "other.example/unused",
        },
    ) == {
        "image": images._image_repo(image) + "@" + digest,
        "digest": "@" + digest,
    }


@pytest.mark.parametrize(
    "env",
    [
        {"PPU_CI_RUNTIME_IMAGE_DIGEST": DIGEST},
        {
            "PPU_CI_RUNTIME_IMAGE_DIGEST": DIGEST,
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1",
        },
        {
            "PPU_CI_RUNTIME_VERSION": "v0.34.0",
            "PPU_CI_RUNTIME_IMAGE_V034": REPO + "@" + DIGEST,
        },
    ],
)
def test_pinned_references_and_supplied_digest_need_no_lookup(env):
    assert images.select_recipe_image(CONFIG, env) == {
        "image": REPO + "@" + DIGEST,
        "digest": "@" + DIGEST,
    }
    assert images.select_recipe_image(
        {"schema": 1, "runtime_image": REPO + "@" + DIGEST}, {}
    ) == {"image": REPO + "@" + DIGEST, "digest": "@" + DIGEST}


def test_tag_only_resolves_even_with_pinned_runner_image(monkeypatch):
    calls = registry(monkeypatch)
    selected = images.select_recipe_image(
        CONFIG,
        {
            "PPU_CI_RUNTIME_IMAGE": REPO + "@sha256:" + "a" * 64,
            "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-1",
        },
    )
    assert selected["digest"] == "@" + DIGEST
    assert len(calls) == 1


@pytest.mark.parametrize(
    "version,expected",
    [
        ("", ":v0.34.0-build"),
        ("main", ":v0.34.0-build"),
        ("v0.34.0", ":release-runner"),
        ("v0.35.0", ":v0.34.0-build"),
        ("v0.36.0", ":v0.34.0-build"),
    ],
)
def test_version_specific_runner_overrides(version, expected, monkeypatch):
    calls = registry(monkeypatch)
    env = {
        "PPU_CI_RUNTIME_VERSION": version,
        "PPU_CI_RUNTIME_IMAGE": REPO + ":main-runner",
        "PPU_CI_RUNTIME_IMAGE_V034": REPO + ":release-runner",
        "PPU_CI_RUNTIME_IMAGE_REPO": REPO,
        "PPU_CI_RUNTIME_IMAGE_REPO_V034": REPO,
    }
    assert images.select_recipe_image(CONFIG, env) == {
        "image": REPO + "@" + DIGEST,
        "digest": "@" + DIGEST,
    }
    assert calls[0][0].full_url.endswith("/manifests/" + expected[1:])


@pytest.mark.parametrize(
    "env",
    [
        {"PPU_CI_RUNTIME_VERSION": "v0.35.0-rc"},
        {"PPU_CI_RUNTIME_VERSION": "MAIN"},
        {
            "PPU_CI_RUNTIME_VERSION": "v0.34.0",
            "PPU_CI_RUNTIME_IMAGE_V034": REPO + ":bad\nOUTPUT=1",
        },
        {"PPU_CI_RUNTIME_IMAGE_REPO": REPO + "-other"},
        {
            "PPU_CI_RUNTIME_IMAGE_REPO": "other.example/team/runtime",
            "PPU_CI_RUNTIME_IMAGE_ALLOWED_REPOS": "other.example/team/",
        },
        {
            "PPU_CI_RUNTIME_VERSION": "v0.34.0",
            "PPU_CI_RUNTIME_IMAGE_V034": "other.example/team/runtime:base",
        },
        {
            "PPU_CI_RUNTIME_VERSION": "v0.34.0",
            "PPU_CI_RUNTIME_IMAGE_REPO_V034": REPO + "/child",
        },
        {"PPU_CI_RUNTIME_IMAGE_REPO": "https://registry.example/team/runtime"},
        {"PPU_CI_RUNTIME_IMAGE_REPO": REPO + "/"},
    ],
)
def test_repository_and_version_rejected_before_lookup(env):
    with pytest.raises(ValueError):
        images.select_recipe_image(
            CONFIG, {**env, "PPU_CI_RUNTIME_IMAGE_TAG": "requested"}
        )


@pytest.mark.parametrize(
    "tag",
    [
        "../escape",
        "-flag",
        ".hidden",
        "bad tag",
        "bad\ntag",
        "a" * 129,
        "repo:tag",
        "repo/tag",
        "tag@sha256:" + "a" * 64,
        "bad..tag",
    ],
)
def test_invalid_tag_rejected_even_when_digest_supplied(tag):
    with pytest.raises(ValueError):
        images.select_recipe_image(
            CONFIG,
            {
                "PPU_CI_RUNTIME_IMAGE_TAG": tag,
                "PPU_CI_RUNTIME_IMAGE_DIGEST": DIGEST,
            },
        )


@pytest.mark.parametrize(
    "digest",
    [
        "sha256:short",
        "sha256:" + "A" * 64,
        "sha512:" + "a" * 64,
        "@" + DIGEST,
        REPO + "@" + DIGEST,
        DIGEST + "\nINJECT=1",
    ],
)
def test_invalid_digest_rejected_before_lookup(digest):
    with pytest.raises(ValueError):
        images.select_recipe_image(CONFIG, {"PPU_CI_RUNTIME_IMAGE_DIGEST": digest})


def cli_args(tmp_path, mode):
    config = tmp_path / "images.json"
    config.write_text(json.dumps(CONFIG))
    output = tmp_path / "output"
    return [mode, "--config", str(config), "--github-output", str(output)], output


@pytest.mark.parametrize("pinned", [False, True])
def test_recipe_cli_masks_before_writing_outputs(monkeypatch, tmp_path, capsys, pinned):
    calls = registry(monkeypatch)
    args, output = cli_args(tmp_path, "--recipe-image")
    if pinned:
        monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_DIGEST", DIGEST)
    expected_image = REPO + "@" + DIGEST
    original_append = images._append_kv

    def append(target, key, value):
        if key == "image":
            assert not output.exists()
            assert capsys.readouterr().out == f"::add-mask::{expected_image}\n"
        original_append(target, key, value)

    monkeypatch.setattr(images, "_append_kv", append)
    assert images.main(args) == 0
    assert len(calls) == (0 if pinned else 1)
    expected_digest = "@" + DIGEST
    assert output.read_text() == f"image={expected_image}\ndigest={expected_digest}\n"
    assert capsys.readouterr().err == ""


def test_resolve_cli_exports_only_public_digest(monkeypatch, tmp_path, capsys):
    args, output = cli_args(tmp_path, "--resolve-image")
    monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_TAG", "nightly-1")
    registry(monkeypatch)
    assert images.main(args) == 0
    assert output.read_text() == f"image_digest={DIGEST}\n"
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_recipe_cli_tag_is_pinned_and_masked(monkeypatch, tmp_path, capsys):
    args, output = cli_args(tmp_path, "--recipe-image")
    monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_TAG", "nightly-1")
    calls = registry(monkeypatch)
    assert images.main(args) == 0
    assert len(calls) == 1
    assert output.read_text() == f"image={REPO}@{DIGEST}\ndigest=@{DIGEST}\n"
    captured = capsys.readouterr()
    assert captured.out == f"::add-mask::{REPO}@{DIGEST}\n"
    assert captured.err == ""


@pytest.mark.parametrize(
    "error",
    [
        URLError("https://registry.example/private/path: unavailable"),
        HTTPError(
            "https://registry.example/private/path", 401, "private reason", {}, None
        ),
        TimeoutError("registry.example private timeout"),
    ],
)
def test_cli_registry_errors_are_generic_without_retry(
    monkeypatch, tmp_path, capsys, error
):
    args, output = cli_args(tmp_path, "--recipe-image")
    monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_TAG", "nightly-1")
    calls = registry(monkeypatch, error=error)
    assert images.main(args) == 2
    assert len(calls) == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        captured.err == "::error::Runtime image selection failed (registry-manifest).\n"
    )


@pytest.mark.parametrize(
    "case,phase",
    [
        ("config", "trusted-config"),
        ("input", "reference-policy"),
        ("arguments", ""),
        ("unpinned", "registry-manifest"),
        ("lock", "default-lock"),
        ("output", "output-write"),
    ],
)
def test_cli_validation_errors_do_not_expose_inputs(
    monkeypatch, tmp_path, capsys, case, phase
):
    args, output = cli_args(tmp_path, "--resolve-image")
    if case == "config":
        args[2] = str(tmp_path / "private-missing-config.json")
    elif case == "input":
        monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_TAG", "registry.example/private/path")
    elif case == "arguments":
        args.append("--registry.example/private/path")
    elif case == "unpinned":
        registry(monkeypatch, digests=[])
    elif case == "lock":
        monkeypatch.setattr(
            images, "__file__", str(tmp_path / "private-uninstalled-module.py")
        )
    elif case == "output":
        monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_DIGEST", DIGEST)
        args[-1] = str(tmp_path / "private-missing-parent" / "output")
    assert images.main(args) == 2
    assert not output.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    suffix = f" ({phase})" if phase else ""
    assert captured.err == f"::error::Runtime image selection failed{suffix}.\n"


def test_image_selection_does_not_use_subprocess_or_docker():
    source = images.Path(images.__file__).read_text()
    assert "import subprocess" not in source
    assert "docker pull" not in source
    assert "os.system(" not in source
