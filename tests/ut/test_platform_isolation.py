# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual UT hooks and pytest's fixture finalizer ordering."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_platform_guard_runs_after_monkeypatch_undo(tmp_path):
    shutil.copyfile(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_example.py").write_text(
        """
import sys
from types import ModuleType

class Platform:
    def __init__(self):
        self.chip = "810e"
        self.existing = self.existing

    def existing(self):
        pass

    @classmethod
    def is_ppu(cls):
        return True

class Platforms(ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"unexpected lazy platform lookup: {name}")

module = sys.modules["vllm.platforms"] = Platforms("vllm.platforms")
platform = module._current_platform = Platform()

def test_leak(request):
    # Reproduce older MonkeyPatch.undo() even on pytest versions that fixed it.
    bound = platform.is_ppu
    request.addfinalizer(lambda: setattr(platform, "is_ppu", bound))
    monkeypatch = request.getfixturevalue("monkeypatch")
    monkeypatch.setattr(platform, "is_ppu", lambda: False)
    assert not platform.is_ppu()

def test_class_patch(monkeypatch):
    assert "is_ppu" not in vars(platform)
    assert "existing" in vars(platform)
    monkeypatch.setattr(type(platform), "is_ppu", classmethod(lambda cls: False))
    assert not platform.is_ppu()

def test_clean_teardown(monkeypatch):
    assert platform.is_ppu()
    monkeypatch.setattr(platform, "chip", "890p")
    monkeypatch.setitem(vars(platform), "is_ppu", lambda: False)

def test_no_lazy_resolution():
    assert platform.chip == "810e"
    assert platform.is_ppu()
    module._current_platform = None

def test_first_use():
    module.current_platform = Platform()
    module.current_platform.is_ppu = module.current_platform.is_ppu

def test_callable_shadow():
    module.current_platform = Platform()
    module.current_platform.is_ppu = lambda: False

def test_method_shadow():
    class SimplePlatform:
        def is_cuda(self):
            return True

    module.current_platform = SimplePlatform()
    module.current_platform.is_cuda = lambda: False

def test_repaired():
    assert module.current_platform.is_cuda()
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_example.py"],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "8 passed, 4 errors" in output, output
    for name, attr in (
        ("test_leak", "is_ppu"),
        ("test_first_use", "is_ppu"),
        ("test_callable_shadow", "is_ppu"),
        ("test_method_shadow", "is_cuda"),
    ):
        message = f"test_example.py::{name} leaked current_platform"
        assert f"{message} descriptor overrides: {attr}." in output, output
    assert "monkeypatch.setattr(type(current_platform)" in output, output
