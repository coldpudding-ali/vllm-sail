# SPDX-License-Identifier: Apache-2.0
"""Run one upstream file in a fresh pytest process (one per distributed rank)."""

import json
import os
import sys
import sysconfig
from itertools import groupby
from pathlib import Path

import pytest

GROUPED_TOPK = "tests/kernels/moe/test_grouped_topk.py"
MTP = "tests/v1/spec_decode/test_mtp.py"
PER_TOKEN_GROUP_QUANT = "tests/kernels/quantization/test_per_token_group_quant.py"


def check_runtime(cards):
    import torch
    import vllm
    from vllm.platforms import current_platform

    import vllm_sail

    sites = {Path(sysconfig.get_path(k)).resolve() for k in ("purelib", "platlib")}
    for package in (vllm, vllm_sail):
        if not sites.intersection(Path(package.__file__).resolve().parents):
            raise RuntimeError(f"Expected an installed wheel for {package.__name__}")
    platform_ok = current_platform.is_ppu() if cards else current_platform.is_cpu()
    if not platform_ok or torch.cuda.device_count() != cards:
        raise RuntimeError("Unexpected reuse platform or device visibility")


def preload_sail() -> bool:
    import torch
    from vllm.plugins import load_general_plugins

    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    # Some tests bind functions by value on import. The platform entry point
    # alone does not install SAIL's patches, and discovery can skip a plugin.
    load_general_plugins()
    import vllm_sail.patch

    return (
        vllm_sail.patch.installed()
        and vllm_sail._REGISTRIES_APPLIED
        and vllm_sail._MODELS_REGISTERED
    )


class MTPInference:
    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        # Match GPUWorker.execute_model without changing fixture tensor semantics.
        import torch

        with torch.inference_mode():
            return (yield)


class GroupedTopK:
    """Keep the file-entry cleanup and reset the workspace for each case."""

    def pytest_collection_finish(self, session):
        # Upstream conservatively lists this file for per-case distributed
        # teardown and full GC. It runs alone here. Drop only this entry so
        # first-file, dist_init and single-rank cleanup still run upstream.
        path = Path(GROUPED_TOPK).absolute()
        config = session.config
        self.moe = config.pluginmanager.get_plugin(str(path.with_name("conftest.py")))
        if path.name not in getattr(self.moe, "NEEDS_CLEAN_ENTRY", ()):
            raise pytest.UsageError("Recheck the upstream Grouped TopK cleanup policy")
        patch = pytest.MonkeyPatch()
        config.add_cleanup(patch.undo)
        patch.setattr(
            self.moe, "NEEDS_CLEAN_ENTRY", self.moe.NEEDS_CLEAN_ENTRY - {path.name}
        )

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        # The upstream hook already resets the workspace on these boundaries.
        if (
            self.moe._last_path == item.path
            and "dist_init" not in item.fixturenames
            and not getattr(item.obj, "_uses_single_rank_groups", False)
        ):
            self.moe.reset_workspace_manager()


class PerTokenGroupQuant:
    """Keep global cleanup at the last shape of each FP8 configuration."""

    def pytest_configure(self, config):
        # The tests-only view omits upstream's pyproject.toml marker declarations.
        config.addinivalue_line("markers", "skip_global_cleanup: defer kernel cleanup")

    @staticmethod
    def _group(item):
        if (
            getattr(item, "originalname", None) != "test_per_token_group_quant_fp8"
            or "dist_init" in item.fixturenames
            or getattr(item.obj, "_uses_single_rank_groups", False)
        ):
            return None
        params = getattr(getattr(item, "callspec", None), "params", {})
        if "shape" not in params:
            return None
        return item.obj, {k: v for k, v in params.items() if k != "shape"}

    def pytest_collection_finish(self, session):
        # Only adjacent shapes share a cleanup. The kernel fixture still
        # restores the default torch device after every individual case.
        for group, items in groupby(session.items, self._group):
            if group is not None:
                for item in list(items)[:-1]:
                    item.add_marker("skip_global_cleanup")


class Receipt:
    """Count successful calls independently of collection and JUnit totals."""

    def __init__(self, base, sail_loaded):
        self.base = base
        self.sail_loaded = sail_loaded
        self.passed = 0
        self.deselected = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passed += 1

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def pytest_sessionfinish(self, session):
        rank = int(os.environ.get("RANK", "0"))
        Path(f"{self.base}-{rank}.json").write_text(
            json.dumps(
                {
                    "passed": self.passed,
                    "collected": session.testscollected,
                    "deselected": self.deselected,
                    "rank": rank,
                    "sail_loaded": self.sail_loaded,
                }
            )
        )


def main(base, path):
    cards = int(os.environ["REUSE_CARDS"])
    if os.environ.get("EXPECTED_VLLM_COMMIT"):
        check_runtime(cards)
    plugins = []
    sail_loaded = False
    if cards:
        sail_loaded = preload_sail()
        if not sail_loaded:
            raise RuntimeError("SAIL general plugin did not finish registration")
        if path == MTP:
            plugins.append(MTPInference())
        elif path == GROUPED_TOPK:
            plugins.append(GroupedTopK())
        elif (
            path == PER_TOKEN_GROUP_QUANT
            and cards == 1
            and "LOCAL_RANK" not in os.environ
        ):
            plugins.append(PerTokenGroupQuant())
    plugins.append(Receipt(base, sail_loaded=sail_loaded))
    rank = os.environ.get("RANK", "0")
    return pytest.main(
        [
            path,
            "-q",
            "-rs",
            "--no-header",
            "-p",
            "no:cacheprovider",
            f"--junitxml={base}-{rank}.xml",
        ],
        plugins=plugins,
    )


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
