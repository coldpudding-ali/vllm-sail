# SPDX-License-Identifier: Apache-2.0
"""Run one upstream file in a fresh pytest process (one per distributed rank)."""

import json
import os
import sys
import sysconfig
from pathlib import Path

import pytest

MTP = "tests/v1/spec_decode/test_mtp.py"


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
