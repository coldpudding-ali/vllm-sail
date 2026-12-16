# SPDX-License-Identifier: Apache-2.0
"""Cancellation of concurrent upstream pytest sessions."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress

import pytest

from scripts.ci import ppu_upstream_reuse as reuse


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_cancel_reaps_parallel_groups_and_stops_scheduling(tmp_path, signum):
    modules = tmp_path / reuse.MODULES
    modules.mkdir(parents=True)
    files = [f"tests/test_{i}.py" for i in range(4)]
    for i, path in enumerate(files):
        (tmp_path / path).write_text(f"""
import os, signal, time
from pathlib import Path

def test_worker():
    # Keep running after TERM to exercise the escalation to SIGKILL.
    signal.signal(signal.SIGTERM, lambda *_: Path({str(tmp_path / f"term-{i}")!r}).touch())
    Path({str(tmp_path / f"pid-{i}")!r}).write_text(str(os.getpid()))
    time.sleep(15)
""")
    (modules / "demo.json").write_text(
        json.dumps({"cpu": files, "ppu": [], "important": True})
    )
    args = [sys.executable, "-I", reuse.__file__, "run", "--module", "demo"]
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for key in ("EXPECTED_VLLM_COMMIT", "REUSE_CARDS"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [*args, "--source", ".", "--upstream", ".", "--results", "results"],
        cwd=tmp_path,
        env=env,
        start_new_session=True,
    )

    def wait_for(*markers):
        deadline = time.monotonic() + 15
        while not all((tmp_path / name).exists() for name in markers):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)

    try:
        wait_for("pid-0", "pid-1")
        os.killpg(proc.pid, signum)
        # A second cancellation must not interrupt the TERM-to-KILL grace period.
        wait_for("term-0", "term-1")
        proc.send_signal(signum)
        assert proc.wait(timeout=5) == 128 + signum
        assert not (tmp_path / "pid-2").exists()
        assert not (tmp_path / "pid-3").exists()
        for path in tmp_path.glob("pid-*"):
            with pytest.raises(ProcessLookupError):
                os.killpg(int(path.read_text()), 0)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for path in tmp_path.glob("pid-*"):
            if pid := path.read_text():
                with suppress(ProcessLookupError):
                    os.killpg(int(pid), signal.SIGKILL)
        raise


def test_late_cancellation_fails_and_restores_handlers():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    with pytest.raises(SystemExit) as exc, reuse.runner.cancel_on_signal():
        # No worker left to notice cancellation during shutdown.
        signal.raise_signal(signal.SIGTERM)
        signal.raise_signal(signal.SIGINT)
    assert exc.value.code == 128 + signal.SIGTERM
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
