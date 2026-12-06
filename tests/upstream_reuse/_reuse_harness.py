# SPDX-License-Identifier: Apache-2.0
"""Harness that loads whitelisted upstream vLLM tests into the vllm-sail runtime.

vllm-sail pins an upstream vLLM release and disguises its PPU platform as CUDA
(``PPUPlatform._enum = PlatformEnum.CUDA``, so ``current_platform.is_cuda()`` is
True). Upstream tests written against the CUDA platform -- but that assert
scheduling / config / sampling / tokenization *logic* rather than concrete
kernel numerics -- therefore run unchanged inside the vllm-sail runtime. This
module is the mechanism that makes that reuse explicit, auditable and CI-gated.

Design rules (shared with the pinned-source contract tests):

* Importing this module never imports torch or vLLM. It only reads the
  committed ``REUSE_MANIFEST.toml`` and shells out. Collection stays CPU-only,
  so ``--collect-only`` reports 0 errors on a bare host.
* The upstream checkout is located from ``VLLM_SOURCE_ROOT`` (the same variable
  the rest of the suite uses). Without it, the whole directory is skipped.
* An upstream test file is executed as an **isolated pytest subprocess** rooted
  at the checkout, or a tests-only view in strict CI. This lets upstream's own
  ``conftest.py`` fixtures and markers resolve, and it confines an upstream
  ``ImportError`` (missing optional dependency, drifted module) to that one
  parameterized case instead of corrupting our collection. The subprocess
  inherits the ambient environment, which -- in CI -- has vllm-sail installed,
  so ``current_platform`` is the CUDA-disguised PPU platform while the upstream
  test body believes it is talking to CUDA.
* Results are read back from a JUnit XML report so pass/fail/skip/error counts
  and the exact failing node names are available for the expected-xfail logic in
  ``test_reuse_adapted.py``.

Everything here is Python 3.9-compatible: annotations are strings (PEP 563 via
``from __future__ import annotations``) and no runtime ``X | Y`` union or
``zip(strict=)`` is used.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse
from urllib.request import getproxies, proxy_bypass

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on 3.9/3.10
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFEST_PATH = HERE / "REUSE_MANIFEST.toml"

MANIFEST_SCHEMA = 1
VALID_MODES = ("direct", "adapted")
VALID_CHIPS = ("cpu", "810e", "890p")
_HUB_REPO_ID_PATTERN = r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*"
#: Subprocess wall-clock ceiling for one upstream test file.
RUN_TIMEOUT_SECONDS = 1800


class ReuseEntry(NamedTuple):
    """One whitelisted upstream test file and how to run it."""

    id: str
    path: str
    mode: str
    chips: tuple[str, ...]
    category: str
    reason: str
    min_tests: int
    markers: str
    keywords: str
    deselect: tuple[str, ...]
    env: dict[str, str]
    xfail: tuple[str, ...]
    skip_reason: str
    allowed_skips: tuple[dict[str, Any], ...] = ()
    hub_repos: tuple[str, ...] | None = None
    config_fixtures: tuple[str, ...] = ()
    nodeids: tuple[str, ...] = ()

    @property
    def cpu_runnable(self) -> bool:
        """True when the entry can execute on a device-less CPU runner."""
        return "cpu" in self.chips

    @property
    def device_only(self) -> bool:
        """True when the entry needs a real PPU (excluded from device-less runs)."""
        return not self.cpu_runnable


class RunResult(NamedTuple):
    """Parsed outcome of one upstream pytest subprocess."""

    returncode: int
    collected: int
    passed: int
    failures: int
    errors: int
    skipped: int
    failed_names: tuple[str, ...]
    tail: str
    skipped_by_manifest: bool = False
    environment_gap: str = ""
    skipped_cases: tuple[tuple[str, str, str], ...] = ()
    passed_names: tuple[str, ...] = ()


#: Verbatim marker pytest prints when a ``conftest.py`` it needs raises on
#: import.  Exit status 4 is pytest's "usage error", and a run that dies here
#: never collected a single test.
CONFTEST_IMPORT_MARKER = "ImportError while loading conftest"

#: pytest's exit status for a usage error (bad CLI expression, conftest that
#: fails to import, an unusable plugin, ...).
PYTEST_USAGE_ERROR = 4

#: How many lines of the conftest traceback to quote in a skip reason: enough to
#: name the missing module, short enough to stay readable in ``-rs`` output.
CONFTEST_REASON_LINES = 8

_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b")


def conftest_import_error(result: RunResult) -> str | None:
    """Verbatim reason when the ambient runtime cannot load upstream's conftest.

    ``None`` for every other outcome.  This is deliberately narrow: it only
    matches pytest's own *conftest import* failure on a run that collected
    nothing, which means the subprocess died before executing a line of any
    upstream test.  Upstream's ``tests/conftest.py`` imports test-only
    dependencies (``tblib`` at the pinned commit) that are not part of the
    vllm-sail runtime, so a container without them cannot run this lane at all.

    What this must never absorb:

    * a bad ``-m`` / ``-k`` / ``--deselect`` expression from our own manifest --
      also exit 4, but pytest reports it as ``Wrong expression passed to '-m'``
      and there is no conftest marker, so it stays a hard failure;
    * an ``ImportError`` inside one upstream *test module* -- that surfaces as a
      collection error with a JUnit ``<error>`` entry and a nonzero ``errors``,
      not as exit 4 with nothing collected.

    Both remain real regressions and keep failing the suite.
    """
    if result.returncode != PYTEST_USAGE_ERROR or result.collected:
        return None
    lines = [line.strip() for line in result.tail.splitlines() if line.strip()]
    start = next(
        (i for i, line in enumerate(lines) if CONFTEST_IMPORT_MARKER in line), None
    )
    if start is None:
        return None
    block = lines[start : start + CONFTEST_REASON_LINES]
    cause = next(
        (line for line in reversed(lines[start:]) if _EXCEPTION_LINE.match(line)), ""
    )
    if cause and cause not in block:
        block.append(cause)
    return " ".join(block)


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------
def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def load_manifest(path: Path = MANIFEST_PATH) -> list[ReuseEntry]:
    """Parse ``REUSE_MANIFEST.toml`` into validated :class:`ReuseEntry` rows."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    schema = meta.get("schema")
    if schema != MANIFEST_SCHEMA:
        raise AssertionError(f"unsupported REUSE_MANIFEST schema: {schema!r}")
    raw_entries = data.get("entry", [])
    if not isinstance(raw_entries, list) or not raw_entries:
        raise AssertionError("REUSE_MANIFEST.toml declares no [[entry]] rows")

    entries: list[ReuseEntry] = []
    seen: set[str] = set()
    for raw in raw_entries:
        entry_id = raw["id"]
        if entry_id in seen:
            raise AssertionError(f"duplicate manifest id: {entry_id!r}")
        seen.add(entry_id)
        mode = raw["mode"]
        if mode not in VALID_MODES:
            raise AssertionError(f"{entry_id}: invalid mode {mode!r}")
        chips = _as_str_tuple(raw.get("chips"))
        for chip in chips:
            if chip not in VALID_CHIPS:
                raise AssertionError(f"{entry_id}: invalid chip {chip!r}")
        if not chips:
            raise AssertionError(f"{entry_id}: declares no chips")
        if re.fullmatch(r"[A-Za-z0-9_-]+", entry_id) is None:
            raise AssertionError(f"invalid manifest id: {entry_id!r}")
        path = Path(raw["path"])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != "tests":
            raise AssertionError(f"{entry_id}: invalid upstream test path")
        nodeids = raw.get("nodeids", [])
        if "nodeids" in raw:
            prefix = f"{path.as_posix()}::"
            if (
                not isinstance(nodeids, list)
                or not nodeids
                or any(
                    not isinstance(node, str)
                    or not node.startswith(prefix)
                    or not node.removeprefix(prefix).strip()
                    for node in nodeids
                )
                or len(set(nodeids)) != len(nodeids)
            ):
                raise AssertionError(f"{entry_id}: invalid or duplicate nodeids")
            if mode != "adapted" or any(
                raw.get(key) for key in ("markers", "keywords", "deselect")
            ):
                raise AssertionError(
                    f"{entry_id}: nodeids require adapted mode without other selectors"
                )
        min_tests = int(raw.get("min_tests", len(nodeids) or 1))
        if min_tests < 1:
            raise AssertionError(f"{entry_id}: min_tests must be positive")
        if nodeids and min_tests != len(nodeids):
            raise AssertionError(f"{entry_id}: min_tests must match the nodeids count")
        hub_repos = raw.get("hub_repos")
        if hub_repos is not None and (
            not isinstance(hub_repos, list)
            or any(
                not isinstance(repo, str)
                or not re.fullmatch(_HUB_REPO_ID_PATTERN, repo)
                for repo in hub_repos
            )
        ):
            raise AssertionError(f"{entry_id}: hub_repos must be a list of repo IDs")
        config_fixtures = raw.get("config_fixtures", [])
        if not isinstance(config_fixtures, list) or any(
            not isinstance(repo, str) or not re.fullmatch(_HUB_REPO_ID_PATTERN, repo)
            for repo in config_fixtures
        ):
            raise AssertionError(f"{entry_id}: invalid config fixture repo ID")
        allowed_skips = raw.get("allowed_skips", [])
        for rule in allowed_skips:
            if set(rule) != {"nodeid", "reason", "max_count"}:
                raise AssertionError(f"{entry_id}: invalid skip rule")
            if not rule["nodeid"] or not rule["reason"]:
                raise AssertionError(
                    f"{entry_id}: skip rule must identify node and reason"
                )
            if type(rule["max_count"]) is not int or rule["max_count"] < 1:
                raise AssertionError(f"{entry_id}: skip count must be positive")
        env_raw = raw.get("env", {}) or {}
        entries.append(
            ReuseEntry(
                id=entry_id,
                path=raw["path"],
                mode=mode,
                chips=chips,
                category=raw.get("category", ""),
                reason=raw.get("reason", ""),
                min_tests=min_tests,
                markers=raw.get("markers", ""),
                keywords=raw.get("keywords", ""),
                deselect=_as_str_tuple(raw.get("deselect")),
                env={str(key): str(val) for key, val in env_raw.items()},
                xfail=_as_str_tuple(raw.get("xfail")),
                skip_reason=raw.get("skip_reason", ""),
                allowed_skips=tuple(allowed_skips),
                hub_repos=tuple(hub_repos) if hub_repos is not None else None,
                config_fixtures=tuple(config_fixtures),
                nodeids=tuple(nodeids),
            )
        )
    return entries


def entries_for_mode(mode: str, path: Path = MANIFEST_PATH) -> list[ReuseEntry]:
    """Manifest rows whose ``mode`` equals ``mode`` (order preserved)."""
    return [entry for entry in load_manifest(path) if entry.mode == mode]


def entry_marks(entry: ReuseEntry) -> list[pytest.MarkDecorator]:
    """Markers that route one entry through the shared device/chip gates.

    Every reused upstream test is an ``upstream_source`` check (it needs the
    selected checkout). Entries that cannot run on a device-less host are also
    marked ``ppu`` -- so a device-less run's ``-m "upstream_source and not ppu"``
    excludes them and ``tests/conftest.py`` auto-skips them without a real
    device. Chip-exclusive entries additionally carry ``cap80`` / ``cap89``.
    """
    marks = [pytest.mark.upstream_source]
    if entry.device_only:
        marks.append(pytest.mark.ppu)
        has_810e = "810e" in entry.chips
        has_890p = "890p" in entry.chips
        if has_810e and not has_890p:
            marks.append(pytest.mark.cap80)
        elif has_890p and not has_810e:
            marks.append(pytest.mark.cap89)
    return marks


def param_for_entry(entry: ReuseEntry) -> pytest.param:
    """A ``pytest.param`` carrying the entry, its id and its routing marks."""
    return pytest.param(entry, id=entry.id, marks=entry_marks(entry))


# ---------------------------------------------------------------------------
# Environment probes
# ---------------------------------------------------------------------------
def resolve_source_root(raw: str | None) -> Path | None:
    """Return the upstream checkout for ``raw``, or ``None`` when unusable.

    Unlike ``tests.support.source.source_root`` this never raises or calls
    ``pytest.skip`` -- the caller decides. ``None`` means "no upstream source",
    which the directory conftest turns into a whole-directory skip.
    """
    if not raw:
        return None
    root = Path(raw).expanduser().resolve()
    if not (root / "vllm" / "__init__.py").is_file():
        return None
    return root


def runtime_available() -> tuple[bool, str]:
    """Whether an installed vLLM + torch runtime can actually execute tests.

    Upstream test modules ``import vllm`` / ``import torch`` at module scope, so
    without both installed the reuse subprocess can only fail on import. We
    detect that up front and skip gracefully instead -- this is what keeps a
    bare host (no vLLM) at "all skipped, 0 errors".
    """
    if importlib.util.find_spec("torch") is None:
        return False, "torch is not installed in this environment"
    if importlib.util.find_spec("vllm") is None:
        return False, "vllm is not installed in this environment"
    return True, ""


# ---------------------------------------------------------------------------
# Hugging Face hub reachability
# ---------------------------------------------------------------------------
#: Where upstream resolves a checkpoint when a test names a repo id.  Overridable
#: through ``HF_ENDPOINT``, which :func:`hub_endpoint` honours.
DEFAULT_HUB_ENDPOINT = "https://huggingface.co"

#: Connect budget for the one probe per session.  Long enough to survive a slow
#: proxy handshake, short enough that an air-gapped runner does not spend minutes
#: finding out it is air-gapped.
HUB_PROBE_TIMEOUT_SECONDS = 5.0

#: Variables that disable outgoing hub traffic outright, no probe needed.
HUB_OFFLINE_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

#: One probe per (host, port, timeout); twenty entries share the answer.
_HUB_PROBE_CACHE: dict[tuple[str, int, float], tuple[bool, str]] = {}


def _env_flag(name: str) -> bool:
    """Truthy the way ``huggingface_hub`` reads its offline switches."""
    return os.environ.get(name, "").strip().lower() in {"1", "on", "true", "yes"}


def hub_endpoint() -> tuple[str, int]:
    """Host and port this runtime would dial to reach the hub."""
    raw = os.environ.get("HF_ENDPOINT") or DEFAULT_HUB_ENDPOINT
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = parsed.hostname or "huggingface.co"
    if parsed.port:
        return host, parsed.port
    return host, 443 if parsed.scheme == "https" else 80


def hub_reachable(timeout: float = HUB_PROBE_TIMEOUT_SECONDS) -> tuple[bool, str]:
    """Whether the runtime can attempt Hub access, and why it cannot if offline.

    Probed once per session and cached, so an air-gapped runner pays the connect
    timeout once instead of once per entry.  An explicit offline switch
    short-circuits without touching the network at all.
    """
    for name in HUB_OFFLINE_VARS:
        if _env_flag(name):
            return False, f"{name} is set, so outgoing hub traffic is disabled"
    host, port = hub_endpoint()
    proxies = getproxies()
    endpoint = os.environ.get("HF_ENDPOINT") or DEFAULT_HUB_ENDPOINT
    scheme = urlparse(endpoint).scheme if "://" in endpoint else "https"
    if (proxies.get(scheme) or proxies.get("all")) and not proxy_bypass(host):
        return True, ""
    key = (host, port, timeout)
    cached = _HUB_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with socket.create_connection((host, port), timeout=timeout):
            outcome: tuple[bool, str] = (True, "")
    except OSError as exc:
        outcome = (
            False,
            f"cannot reach {host}:{port} from this runtime "
            f"({type(exc).__name__}: {exc})",
        )
    _HUB_PROBE_CACHE[key] = outcome
    return outcome


def hub_cache_dir() -> Path:
    """The local hub cache, honouring the variables ``huggingface_hub`` reads."""
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = os.environ.get(name)
        if raw:
            return Path(raw).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def cached_repo_ids(cache: Path | None = None) -> frozenset[str]:
    """Repo ids already on disk, from the ``models--<org>--<name>`` layout."""
    root = cache if cache is not None else hub_cache_dir()
    if not root.is_dir():
        return frozenset()
    found: set[str] = set()
    for child in root.iterdir():
        if not child.is_dir() or not child.name.startswith("models--"):
            continue
        parts = child.name[len("models--") :].split("--")
        if len(parts) >= 2 and parts[0] and parts[1]:
            found.add("/".join(parts[:2]))
    return frozenset(found)


def offline_hub_gap(entry: ReuseEntry, probe: str) -> str | None:
    """Report only missing Hub dependencies declared for the selected tests."""
    if not entry.hub_repos:
        return None
    have = cached_repo_ids()
    missing = tuple(repo for repo in entry.hub_repos if repo not in have)
    if not missing:
        return None
    return (
        f"upstream resolves {', '.join(missing)} from the Hugging Face hub and "
        f"{probe}; these repositories are not in the local cache ({hub_cache_dir()})."
    )


# ---------------------------------------------------------------------------
# JUnit XML parsing
# ---------------------------------------------------------------------------
def _parse_junit(
    path: Path,
) -> tuple[int, int, int, int, list[str], list[tuple[str, str, str]], list[str]]:
    collected = failures = errors = skipped = 0
    failed_names: list[str] = []
    skipped_cases: list[tuple[str, str, str]] = []
    passed_names: list[str] = []
    if not path.is_file():
        return 0, 0, 0, 0, [], [], []
    root = ET.parse(path).getroot()  # noqa: S314 - trusted local CI artifact
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    for suite in suites:
        collected += int(suite.get("tests", "0") or 0)
        skipped += int(suite.get("skipped", "0") or 0)
        for case in suite.iter("testcase"):
            classname = case.get("classname", "")
            name = case.get("name", "")
            node = f"{classname}::{name}" if classname else name
            has_failure = case.find("failure") is not None
            has_error = case.find("error") is not None
            skipped_case = case.find("skipped")
            if has_failure:
                failures += 1
                failed_names.append(node)
            elif has_error:
                errors += 1
                failed_names.append(node)
            elif skipped_case is not None:
                skipped_cases.append(
                    (
                        node,
                        "\n".join(
                            value.strip()
                            for value in (
                                skipped_case.get("message", ""),
                                skipped_case.text,
                            )
                            if value
                        ),
                        skipped_case.get("type", ""),
                    )
                )
            else:
                passed_names.append(node)
    return (
        collected,
        failures,
        errors,
        skipped,
        failed_names,
        skipped_cases,
        passed_names,
    )


def _junit_node_name(nodeid: str) -> str:
    """Render a pytest node ID using the classname and name in JUnit."""
    path, _, item = nodeid.partition("::")
    selector, bracket, params = item.partition("[")
    classes, _, name = selector.rpartition("::")
    classname = path.removesuffix(".py").replace("/", ".")
    if classes:
        classname += "." + classes.replace("::", ".")
    return f"{classname}::{name}{bracket}{params}"


def strict_result_error(entry: ReuseEntry, result: RunResult) -> str | None:
    if result.skipped_by_manifest:
        return None
    if result.environment_gap:
        return result.environment_gap
    environment = conftest_import_error(result)
    if environment is not None:
        return environment
    if result.returncode not in (0, 1):
        return f"pytest exited with status {result.returncode}: {result.tail}"
    if result.errors:
        return f"upstream import/collection errors: {result.tail}"
    if result.returncode == 1 and not result.failures:
        return "pytest reported failure without matching test evidence"
    if result.collected < entry.min_tests:
        return f"collected {result.collected}, expected at least {entry.min_tests}"
    if entry.nodeids:
        expected = {_junit_node_name(node) for node in entry.nodeids}
        if (
            result.collected != len(expected)
            or result.passed != len(expected)
            or set(result.passed_names) != expected
        ):
            return f"selected nodeids did not match passing tests: {result.tail}"
    if result.passed < 1:
        return "no upstream test passed; structural checks do not establish coverage"
    unexpected = [
        name
        for name in result.failed_names
        if not any(pattern in name for pattern in entry.xfail)
    ]
    if unexpected or result.failures != len(result.failed_names):
        return f"unexpected upstream failures: {unexpected or result.tail}"
    if result.skipped != len(result.skipped_cases):
        return "skip counts lack matching node/reason evidence"
    counts = [0] * len(entry.allowed_skips)
    for node, reason, kind in result.skipped_cases:
        if kind == "pytest.xfail" and any(p in node for p in entry.xfail):
            continue
        matches = [
            index
            for index, rule in enumerate(entry.allowed_skips)
            if fnmatchcase(node, rule["nodeid"]) and rule["reason"] in reason
        ]
        if len(matches) != 1:
            return f"undeclared or ambiguous skip: {node}: {reason}"
        index = matches[0]
        counts[index] += 1
        if counts[index] > entry.allowed_skips[index]["max_count"]:
            return f"skip count exceeded for {node}: {reason}"
    return None


# ---------------------------------------------------------------------------
# Upstream test runner
# ---------------------------------------------------------------------------
RUNTIME_BOOTSTRAP = """\
import importlib
import json
import os
import sys
import sysconfig
from pathlib import Path

runtime = {"vllm": str(Path(importlib.import_module("vllm").__file__).resolve())}
target = os.environ.get("VLLM_UPSTREAM_REUSE_TARGET")
capabilities = {"810e": (8, 0), "890p": (8, 9)}
if target in capabilities:
    runtime["vllm_sail"] = str(Path(importlib.import_module("vllm_sail").__file__).resolve())
    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    for name, path in runtime.items():
        if site not in Path(path).parents:
            raise RuntimeError(f"{name} is not imported from the installed wheel: {path}")
    import torch
    from vllm.platforms import current_platform
    if not current_platform.is_ppu() or not torch.cuda.is_available():
        raise RuntimeError("upstream reuse requires a real PPU runtime")
    if torch.cuda.get_device_capability() != capabilities[target]:
        raise RuntimeError(f"upstream reuse target {target} requires {capabilities[target]}")
print("upstream reuse runtime: " + json.dumps(runtime), flush=True)
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
"""


class UpstreamRunner:
    def __init__(
        self,
        root: Path,
        *,
        strict: bool = False,
        execution_target: str = "cpu",
        report_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.strict = strict
        self.execution_target = execution_target
        self.report_dir = report_dir
        self.records: dict[str, dict[str, Any]] = {}
        self._view: tempfile.TemporaryDirectory | None = None

    def target(self, entry: ReuseEntry) -> Path:
        return self.root / entry.path

    def runtime_root(self) -> Path:
        if not self.strict:
            return self.root
        if self._view is None:
            self._view = tempfile.TemporaryDirectory(prefix="vllm_reuse_tests_")
            shutil.copytree(
                self.root / "tests",
                Path(self._view.name) / "tests",
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )
            # The pinned KV-cache wire-format test resolves this Rust fixture
            # relative to the copied test file. Keep package imports isolated.
            vector = Path(
                "rust/src/engine-core-client/src/tests/kv_event_batch_vector.json"
            )
            if (self.root / vector).is_file():
                destination = Path(self._view.name) / vector
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.root / vector, destination)
        return Path(self._view.name)

    def close(self) -> None:
        if self._view is not None:
            self._view.cleanup()
            self._view = None

    def build_command(self, entry: ReuseEntry, junit_path: Path) -> list[str]:
        command = [sys.executable]
        command += ["-c", RUNTIME_BOOTSTRAP] if self.strict else ["-m", "pytest"]
        command += [
            *(entry.nodeids or (entry.path,)),
            "-q",
            "-rN",
            "--no-header",
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            f"--junitxml={junit_path}",
        ]
        if entry.markers:
            command += ["-m", entry.markers]
        if entry.keywords:
            command += ["-k", entry.keywords]
        for node in entry.deselect:
            command += ["--deselect", node]
        return command

    def build_env(self, entry: ReuseEntry) -> dict[str, str]:
        env = dict(os.environ)
        if self.strict:
            env.update(entry.env)
            env["PYTHONPATH"] = str(self.runtime_root())
            env["VLLM_UPSTREAM_REUSE_TARGET"] = self.execution_target
        else:
            existing = env.get("PYTHONPATH", "")
            parts = [str(self.root)]
            if existing:
                parts.append(existing)
            env["PYTHONPATH"] = os.pathsep.join(parts)
            env.update(entry.env)
        return env

    def complete(self, entry: ReuseEntry, result: RunResult) -> RunResult:
        error = strict_result_error(entry, result)
        self.records[entry.id] = {
            "id": entry.id,
            "path": entry.path,
            "status": "parked"
            if result.skipped_by_manifest
            else "failed"
            if error
            else "passed",
            "collected": result.collected,
            "passed": result.passed,
            "failed": result.failures,
            "errors": result.errors,
            "skipped": result.skipped,
            "skipped_cases": [
                {"nodeid": node, "reason": reason, "type": kind}
                for node, reason, kind in result.skipped_cases
            ],
            "reason": result.tail if result.skipped_by_manifest else error,
        }
        if entry.nodeids:
            self.records[entry.id]["nodeids"] = list(entry.nodeids)
        if self.strict and error:
            raise AssertionError(f"{entry.id}: {error}")
        return result

    def write_report(self, entries: list[ReuseEntry]) -> dict[str, Any]:
        rows = []
        for entry in entries:
            if self.execution_target not in entry.chips:
                row = {"id": entry.id, "path": entry.path, "status": "not_applicable"}
            elif entry.skip_reason:
                row = {
                    "id": entry.id,
                    "path": entry.path,
                    "status": "parked",
                    "reason": entry.skip_reason,
                }
            else:
                row = self.records.get(
                    entry.id,
                    {"id": entry.id, "path": entry.path, "status": "not_run"},
                )
            rows.append(row)
        active = [
            entry
            for entry in entries
            if self.execution_target in entry.chips and not entry.skip_reason
        ]
        report = {
            "schema": 1,
            "target": self.execution_target,
            "strict": self.strict,
            "active_entries": len(active),
            "passed_entries": sum(row["status"] == "passed" for row in rows),
            "qualified": self.strict
            and bool(active)
            and all(
                self.records.get(entry.id, {}).get("status") == "passed"
                for entry in active
            ),
            "deferred_targets": (
                {}
                if self.execution_target == "810e"
                else {"810e": "skipped: no CI runner available"}
            ),
            "entries": rows,
        }
        if self.report_dir is not None:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            (self.report_dir / "report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        return report

    def run(self, entry: ReuseEntry) -> RunResult:
        if entry.skip_reason:
            return self.complete(
                entry, RunResult(0, 0, 0, 0, 0, 0, (), entry.skip_reason, True)
            )
        if not self.target(entry).is_file():
            return self.complete(
                entry,
                RunResult(
                    -1,
                    0,
                    0,
                    0,
                    1,
                    0,
                    (f"MISSING::{entry.path}",),
                    f"upstream test file not found at pinned commit: {entry.path}",
                ),
            )
        reachable, probe = (
            (False, "using bundled model configs")
            if entry.config_fixtures and entry.hub_repos == ()
            else hub_reachable()
        )
        if not reachable:
            gap = offline_hub_gap(entry, probe)
            if gap is not None:
                return self.complete(
                    entry, RunResult(0, 0, 0, 0, 0, 0, (), gap, environment_gap=gap)
                )
        env = self.build_env(entry)
        if not reachable:
            env.update(dict.fromkeys(HUB_OFFLINE_VARS, "1"))
        with tempfile.TemporaryDirectory(prefix="vllm_sail_reuse_") as workdir:
            junit_path = Path(workdir) / "report.xml"
            if entry.config_fixtures:
                # Redirect config-only model lookups in this subprocess, keeping
                # both the upstream tests and the shared HF cache untouched.
                mapping = {}
                for repo in entry.config_fixtures:
                    config_dir = HERE / "config_fixtures" / repo
                    if not (config_dir / "config.json").is_file():
                        raise FileNotFoundError(config_dir / "config.json")
                    mapping[repo] = str(config_dir)
                redirect = Path(workdir) / "model-redirect.json"
                redirect.write_text(json.dumps(mapping), encoding="utf-8")
                env["VLLM_MODEL_REDIRECT_PATH"] = str(redirect)
            command = self.build_command(entry, junit_path)
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(self.runtime_root()),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=RUN_TIMEOUT_SECONDS,
                    check=False,
                )
                returncode = completed.returncode
                output = completed.stdout + "\n" + completed.stderr
            except subprocess.TimeoutExpired as exc:
                returncode = -1
                output = f"upstream reuse run timed out after {RUN_TIMEOUT_SECONDS}s\n"
                output += (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            (
                collected,
                failures,
                errors,
                skipped,
                failed_names,
                skipped_cases,
                passed_names,
            ) = _parse_junit(junit_path)
            if self.report_dir is not None:
                self.report_dir.mkdir(parents=True, exist_ok=True)
                (self.report_dir / f"{entry.id}.log").write_text(
                    output, encoding="utf-8"
                )
                if junit_path.is_file():
                    shutil.copyfile(junit_path, self.report_dir / f"{entry.id}.xml")
        if returncode in (2, 3) and errors == 0:
            errors = 1
            if not failed_names:
                failed_names.append(f"PYTEST_EXIT_{returncode}::{entry.path}")
        # Code 5 means nothing was collected at all.  Force collected to 0
        # so the min_tests guard in consumers catches it reliably.
        if returncode == 5:
            collected = 0
        passed = max(collected - failures - errors - skipped, 0)
        tail = "\n".join(line for line in output.splitlines() if line.strip())[-2000:]
        return self.complete(
            entry,
            RunResult(
                returncode=returncode,
                collected=collected,
                passed=passed,
                failures=failures,
                errors=errors,
                skipped=skipped,
                failed_names=tuple(failed_names),
                tail=tail,
                skipped_cases=tuple(skipped_cases),
                passed_names=tuple(passed_names),
            ),
        )
