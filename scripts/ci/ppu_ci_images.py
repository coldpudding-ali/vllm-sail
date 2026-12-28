#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate and export the single-source PPU CI image configuration."""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("ppu_ci_images.json")
BUILD_CONFIG_PATH = DEFAULT_CONFIG_PATH.with_name("ppu_build_image.json")
MAX_REPO_LENGTH = 255
_REPO_SEGMENT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?$")
_DOMAIN_LABEL_RE = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOTTED_HOST_RE = re.compile(rf"^{_DOMAIN_LABEL_RE}(?:\.{_DOMAIN_LABEL_RE})+$")
_SINGLE_HOST_RE = re.compile(rf"^{_DOMAIN_LABEL_RE}$")
_PORT_RE = re.compile(r"^[1-9][0-9]{0,4}$")
_TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
)
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024


class _ImageStageError(ValueError):
    """Public diagnostics must never contain exception text or image references."""


@contextmanager
def _stage(name):
    try:
        yield
    except _ImageStageError:
        raise
    except Exception:
        raise _ImageStageError(name) from None


def _validate_registry_host(host_port: str) -> None:
    if ":" in host_port:
        host, port_str = host_port.rsplit(":", 1)
        if not _PORT_RE.fullmatch(port_str) or int(port_str) > 65535:
            raise ValueError(f"Invalid image registry port: {host_port!r}")
        has_port = True
    else:
        host = host_port
        has_port = False

    if not host or len(host) > 253:
        raise ValueError(f"Invalid image registry host: {host_port!r}")
    if host == "localhost" or _DOTTED_HOST_RE.fullmatch(host):
        return
    if has_port and _SINGLE_HOST_RE.fullmatch(host):
        return
    raise ValueError(
        f"Image must specify an explicit registry host (got {host_port!r})"
    )


def _validate_repo(repo: str) -> None:
    if (
        not repo
        or len(repo) > MAX_REPO_LENGTH
        or ".." in repo
        or "//" in repo
        or "@" in repo
    ):
        raise ValueError(f"Invalid image repository: {repo!r}")
    parts = repo.split("/")
    if len(parts) < 2:
        raise ValueError(f"Invalid image repository path: {repo!r}")
    _validate_registry_host(parts[0])
    if any(not _REPO_SEGMENT_RE.fullmatch(seg) for seg in parts[1:]):
        raise ValueError(f"Invalid image repository path: {repo!r}")


def validate_runtime_image(value: object) -> str:
    """Validate a tagged or digest-pinned container image reference."""
    if not isinstance(value, str) or not value:
        raise ValueError("runtime_image must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError("runtime_image must not contain whitespace or control chars")
    if "@" in value:
        repo, digest = value.split("@", 1)
        _validate_repo(repo)
        if not _DIGEST_RE.fullmatch(digest):
            raise ValueError(f"Invalid image digest in runtime_image: {value!r}")
        return value
    last_segment = value.rsplit("/", 1)[-1]
    if ":" not in last_segment:
        raise ValueError(
            f"runtime_image must include an explicit tag or digest: {value!r}"
        )
    repo, tag = value.rsplit(":", 1)
    _validate_repo(repo)
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid image tag in runtime_image: {value!r}")
    return value


def load_ci_images(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load and validate ``ppu_ci_images.json``."""
    return _parse_config(json.loads(path.read_text(encoding="utf-8")))


def _parse_config(raw: object) -> dict:
    if not isinstance(raw, dict) or set(raw) != {"schema", "runtime_image"}:
        raise ValueError(
            "ppu_ci_images.json must contain exact keys: schema, runtime_image"
        )
    if raw["schema"] != 1 or isinstance(raw["schema"], bool):
        raise ValueError("ppu_ci_images.json schema must be integer 1")
    runtime_image = validate_runtime_image(raw["runtime_image"])
    return {"schema": 1, "runtime_image": runtime_image}


def load_build_image(path: Path = BUILD_CONFIG_PATH) -> str:
    """Load the pinned SDK independently of PR runtime image selection."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or set(raw) != {"schema", "build_image"}
        or type(raw["schema"]) is not int
        or raw["schema"] != 1
    ):
        raise ValueError("Invalid SDK image config")
    image = raw["build_image"]
    if not isinstance(image, str) or not re.fullmatch(
        r"download\.t-head\.cn/docker_release/pytorch@sha256:[0-9a-f]{64}", image
    ):
        raise ValueError("Expected a digest-pinned SDK build image")
    return image


def _image_repo(image: str) -> str:
    return image.split("@", 1)[0] if "@" in image else image.rsplit(":", 1)[0]


def pr_image_digest(config: object, lock: object) -> str:
    """Verify changed tags against the workflow's own runtime repository."""
    image = _parse_config(config)["runtime_image"]
    repo = _image_repo(load_ci_images()["runtime_image"])
    if _image_repo(image) != repo:
        raise ValueError("PR image repository is not allowed")
    if "@" in image:
        return image.split("@", 1)[1]
    tag = image.rsplit(":", 1)[1]
    if (
        not isinstance(lock, dict)
        or lock.get("tag") != tag
        or lock.get("reference_sha256") != hashlib.sha256(image.encode()).hexdigest()
        or not isinstance(lock.get("digest"), str)
        or not _DIGEST_RE.fullmatch(lock["digest"])
    ):
        raise ValueError("PR image requires a matching digest lock")
    with _stage("registry-manifest"):
        digest = resolve_manifest_digest(repo, tag)
    if digest != lock["digest"]:
        raise ValueError("PR image digest does not match the registry tag")
    return digest


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Registry redirects are not allowed")


def resolve_manifest_digest(repo: str, tag: str) -> str:
    """Verify an HTTPS registry manifest, without Docker, redirects or proxies.

    The caller must first authorize the repository against trusted config.
    GET (not HEAD) binds the one required digest header to the actual bytes.
    TLS verification remains enabled; authentication failures fail closed.
    """
    _validate_repo(repo)
    if not _TAG_RE.fullmatch(tag) or ".." in tag:
        raise ValueError("Invalid runtime image tag")
    host, path = repo.split("/", 1)
    request = Request(
        f"https://{host}/v2/{path}/manifests/{tag}",
        headers={"Accept": ", ".join(_MANIFEST_TYPES), "Accept-Encoding": "identity"},
        method="GET",
    )
    # Optional read-only registry grant, bound to an exact repository by the
    # operator (independent of the workflow checkout). Never forward on redirect.
    grant = os.environ.get("PPU_CI_MANIFEST_PULL_AUTH", "")
    if grant:
        record = json.loads(grant)
        if record["repo"] != repo or not all(
            isinstance(record[k], str) and record[k] for k in ("username", "password")
        ):
            raise ValueError("Invalid repository-bound manifest grant")
        auth = base64.b64encode(
            (record["username"] + ":" + record["password"]).encode()
        ).decode("ascii")
        request.add_unredirected_header("Authorization", "Basic " + auth)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=30) as response:
        if response.status != 200 or response.geturl() != request.full_url:
            raise ValueError("Invalid registry response")
        digests = response.headers.get_all("Docker-Content-Digest", [])
        if len(digests) != 1 or not _DIGEST_RE.fullmatch(digests[0]):
            raise ValueError("Invalid registry digest")
        if response.headers.get_content_type() not in _MANIFEST_TYPES:
            raise ValueError("Unsupported registry manifest")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Encoded registry manifest")
        body = response.read(_MAX_MANIFEST_BYTES + 1)
        if not body or len(body) > _MAX_MANIFEST_BYTES:
            raise ValueError("Invalid registry manifest size")
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        if digest != digests[0]:
            raise ValueError("Registry digest mismatch")
        return digest


def select_recipe_image(config: dict, environ=None) -> dict:
    """Select a digest, resolving mutable tags against the trusted repository.

    Only v0.34.0 has a runner-specific default. All other releases use
    checked-in config like main. A repository override is only relevant
    to an explicit tag or digest; neither can expand the repository allowlist.
    """
    env = os.environ if environ is None else environ
    version = env.get("PPU_CI_RUNTIME_VERSION", "")
    if version not in ("", "main") and not re.fullmatch(
        r"v[0-9]+\.[0-9]+\.[0-9]+", version
    ):
        raise ValueError("Unsupported runtime version")
    trusted_image = validate_runtime_image(config["runtime_image"])
    allowed_repo = _image_repo(trusted_image)
    suffix = "_V034" if version == "v0.34.0" else ""
    image = (env.get("PPU_CI_RUNTIME_IMAGE_V034") if suffix else None) or trusted_image
    image = validate_runtime_image(image)
    repo = _image_repo(image)
    tag = env.get("PPU_CI_RUNTIME_IMAGE_TAG", "")
    digest = env.get("PPU_CI_RUNTIME_IMAGE_DIGEST", "")
    override_repo = (
        env.get("PPU_CI_RUNTIME_IMAGE_REPO" + suffix, "") if tag or digest else ""
    )
    if override_repo:
        _validate_repo(override_repo)
    if repo != allowed_repo or (override_repo and override_repo != allowed_repo):
        raise ValueError("Runtime image repository is not allowed")
    if tag and (not _TAG_RE.fullmatch(tag) or ".." in tag):
        raise ValueError("Invalid runtime image tag")
    if digest and not _DIGEST_RE.fullmatch(digest):
        raise ValueError("Invalid runtime image digest")
    if not tag and not digest:
        if "@" in image:
            digest = image.split("@", 1)[1]
        else:
            tag = image.rsplit(":", 1)[1]
            # The default is already verified by the Nightly scheduler and its
            # run receipt. A changed reference cannot reuse this offline lock.
            with _stage("default-lock"):
                lock = json.loads(
                    Path(__file__)
                    .with_name("ppu_recipe_default_image.lock.json")
                    .read_text()
                )
                if (
                    image == trusted_image
                    and tag == lock["tag"]
                    and hashlib.sha256(image.encode()).hexdigest()
                    == lock["reference_sha256"]
                ):
                    digest = lock["digest"]
                    if not _DIGEST_RE.fullmatch(digest):
                        raise ValueError("Invalid default image lock")
    if not digest:
        with _stage("registry-manifest"):
            digest = resolve_manifest_digest(override_repo or repo, tag)
    return {"image": f"{override_repo or repo}@{digest}", "digest": "@" + digest}


def _append_kv(target: Path, key: str, value: str) -> None:
    if "\n" in value or "\r" in value or "\0" in value:
        raise ValueError(f"Refusing multiline value for {key}")
    with _stage("output-write"), target.open("a", encoding="utf-8") as handle:
        handle.write(f"{key}={value}\n")


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("Invalid image selection arguments")


def _main(argv=None) -> int:
    parser = _SafeArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--k8s-image",
        action="store_true",
        help="Export the configured image or its validated PR digest for cluster-run",
    )
    modes.add_argument("--build-image", action="store_true")
    modes.add_argument(
        "--recipe-image",
        action="store_true",
        help="Select a recipe image and append masked image and digest step outputs",
    )
    modes.add_argument(
        "--resolve-image",
        action="store_true",
        help="Append only an immutable image_digest for cross-job use",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Override the config path for the selected image mode",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Append image selection outputs to a GITHUB_OUTPUT file",
    )
    parser.add_argument(
        "--github-env",
        type=Path,
        default=None,
        help="Append PPU_CI_RUNTIME_IMAGE=<ref> to a GITHUB_ENV file",
    )
    parser.add_argument(
        "--print-runtime-image",
        action="store_true",
        help="Print validated runtime_image to stdout",
    )
    args = parser.parse_args(argv)

    with _stage("trusted-config"):
        if args.build_image:
            if not args.github_output or args.github_env or args.print_runtime_image:
                raise ValueError(
                    "Build image selection requires only a step output file"
                )
            image = load_build_image(args.config or BUILD_CONFIG_PATH)
            _append_kv(args.github_output, "build_image", image)
            return 0
        path = args.config or DEFAULT_CONFIG_PATH
        if args.k8s_image and (path.is_symlink() or not path.is_file()):
            raise ValueError("Expected a regular image config")
        config = load_ci_images(path)
    if args.k8s_image:
        if not args.github_output or not args.github_env or args.print_runtime_image:
            raise ValueError("K8s selection requires both step output and environment")
        # Keep tags as configured. Only the PR controller can supply a digest,
        # and it cannot change the repository. No registry access is needed.
        image = config["runtime_image"]
        digest = os.environ.get("PR_IMAGE_DIGEST", "")
        if digest:
            if not _DIGEST_RE.fullmatch(digest):
                raise ValueError("Invalid PR image digest")
            image = f"{_image_repo(image)}@{digest}"
        # Do not add-mask this value: reuse forwards it as a job output.
        _append_kv(args.github_env, "PPU_CI_RUNTIME_IMAGE", image)
        _append_kv(args.github_output, "image", image)
        return 0
    if args.recipe_image or args.resolve_image:
        if (
            args.github_output is None
            or args.github_env is not None
            or args.print_runtime_image
        ):
            raise ValueError("Image selection requires only a step output file")
        with _stage("reference-policy"):
            selected = select_recipe_image(config)
        if args.resolve_image:
            if not selected["digest"]:
                raise ValueError("An immutable runtime digest is required")
            # Full private references must never become cross-job outputs.
            _append_kv(args.github_output, "image_digest", selected["digest"][1:])
        else:
            print(f"::add-mask::{selected['image']}", flush=True)
            _append_kv(args.github_output, "image", selected["image"])
            _append_kv(args.github_output, "digest", selected["digest"])
        return 0
    runtime_image = str(config["runtime_image"])
    if args.github_output is not None or args.github_env is not None:
        print(f"::add-mask::{runtime_image}", flush=True)
    if args.github_output is not None:
        _append_kv(args.github_output, "runtime_image", runtime_image)
    if args.github_env is not None:
        _append_kv(args.github_env, "PPU_CI_RUNTIME_IMAGE", runtime_image)
    if args.print_runtime_image:
        print(runtime_image)
    return 0


def main(argv=None) -> int:
    """Fail closed without logging private references, paths or exception text."""
    try:
        return _main(argv)
    except _ImageStageError as exc:
        print(f"::error::Runtime image selection failed ({exc}).", file=sys.stderr)
        return 2
    except Exception:
        print("::error::Runtime image selection failed.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
