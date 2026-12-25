# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.support.source import ROOT
from vllm_sail.native import hgml


def test_missing_library_reports_loader_error(monkeypatch):
    def missing(name):
        raise OSError(f"{name} not found")

    monkeypatch.setattr(hgml.C, "CDLL", missing)
    monkeypatch.setattr(hgml, "_instance", None)
    with pytest.raises(hgml.HgmlError, match="Cannot load SAIL SDK libhgml.so"):
        hgml.get_hgml()
    assert hgml._instance is None


def test_failed_initialization_can_retry(monkeypatch):
    statuses = iter([9, 0])
    library = SimpleNamespace(hgmlInit_v2=lambda: next(statuses))
    monkeypatch.setattr(hgml.C, "CDLL", lambda _: library)
    monkeypatch.setattr(hgml, "_instance", None)
    with pytest.raises(hgml.HgmlError, match="hgmlInit_v2.*status 9"):
        hgml.get_hgml()
    assert hgml.get_hgml() is hgml.get_hgml()


def test_uuid_resolution_needs_a_unique_match():
    devices = SimpleNamespace(
        count=lambda: 2, uuid=["GPU-ab01", "GPU-ab02"].__getitem__
    )
    assert hgml.Hgml.index_by_uuid(devices, "GPU-ab02") == 1
    for uuid in ("GPU-ab", "GPU-c"):
        with pytest.raises(ValueError, match="Expected one HGML match"):
            hgml.Hgml.index_by_uuid(devices, uuid)


def test_fork_reinitializes_even_when_parent_lock_is_held():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from vllm_sail.native import hgml
hgml.Hgml = os.getpid
parent = hgml.get_hgml()
with hgml._lock:
    pid = os.fork()
    if pid == 0:
        os._exit(0 if hgml.get_hgml() == os.getpid() else 1)
    assert os.waitpid(pid, 0) == (pid, 0)
assert hgml.get_hgml() == parent
""",
        ],
        cwd=ROOT,
        check=True,
        timeout=10,
    )
