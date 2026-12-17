# SPDX-License-Identifier: Apache-2.0
"""Exercise the Step-5 connector guard without torch or an installed vLLM."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_sail.patch import utils

_TARGET = "vllm.models.step5.nvidia.model"
_GUARD = "_verify_step5_dsa_kv_transfer_compatibility"


@pytest.fixture
def installed_guard(monkeypatch):
    original = Mock()
    hooks = {
        "vllm.config.kv_transfer": {"KVTransferConfig": SimpleNamespace},
        "vllm.platforms": {"current_platform": SimpleNamespace(is_ppu=lambda: True)},
        _TARGET: {_GUARD: original},
    }
    for name, attrs in hooks.items():
        stub = ModuleType(name)
        stub.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(utils, "PATCH_REGISTRY", [])

    path = (
        Path(__file__).resolve().parents[2]
        / "vllm_sail/patch/enhancement/step5_kv_transfer_mooncake.py"
    )
    spec = importlib.util.spec_from_file_location("_step5_mooncake_test_patch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install()
    guard = getattr(sys.modules[_TARGET], _GUARD)
    assert guard is not original
    module.install()
    assert getattr(sys.modules[_TARGET], _GUARD) is guard
    assert [record.target for record in utils.PATCH_REGISTRY] == [f"{_TARGET}.{_GUARD}"]
    return guard, original


def _connector(name, device="cuda"):
    return {"kv_connector": name, "kv_buffer_device": device}


def _multi(*children):
    return {
        "kv_connector": "MultiConnector",
        "kv_connector_extra_config": {"connectors": list(children)},
    }


_STORE = _connector("MooncakeStoreConnector")
_MOONCAKE = _connector("MooncakeConnector")
_LMCACHE = _connector("LMCacheMPConnector")
_NIXL = _connector("NixlConnector")
_CPU_NIXL = _connector("NixlConnector", "cpu")
_UNSUPPORTED = _connector("ExampleConnector")


@pytest.mark.parametrize(
    ("connector", "allowed"),
    [
        pytest.param(_MOONCAKE, True, id="standalone-mooncake"),
        pytest.param(_STORE, True, id="standalone-store"),
        pytest.param(_LMCACHE, True, id="standalone-lmcache"),
        pytest.param(_multi(_MOONCAKE, _LMCACHE), True, id="mooncake-lmcache"),
        pytest.param(_NIXL, True, id="cuda-nixl"),
        pytest.param(_CPU_NIXL, False, id="cpu-nixl"),
        pytest.param(_UNSUPPORTED, False, id="unsupported"),
        pytest.param(_multi(_STORE, _MOONCAKE), True, id="store-first"),
        pytest.param(_multi(_MOONCAKE, _STORE), True, id="mooncake-first"),
        pytest.param(_multi(_MOONCAKE, _CPU_NIXL), False, id="cpu-nixl-child"),
        pytest.param(_multi(_MOONCAKE, _UNSUPPORTED), False, id="unsupported-child"),
    ],
)
def test_ppu_whitelist(installed_guard, connector, allowed):
    guard, original = installed_guard
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_transfer_instance=True, **connector)
    )
    if allowed:
        assert guard(cfg) is None
    else:
        with pytest.raises(ValueError, match="Step5 DSA sparse summaries"):
            guard(cfg)
    original.assert_not_called()


@pytest.mark.parametrize(
    "config", [None, SimpleNamespace(is_kv_transfer_instance=False)]
)
def test_ppu_skips_inactive_kv_transfer(installed_guard, config):
    guard, original = installed_guard
    assert guard(SimpleNamespace(kv_transfer_config=config)) is None
    original.assert_not_called()


def test_non_ppu_delegates_to_upstream(installed_guard, monkeypatch):
    guard, original = installed_guard
    monkeypatch.setattr(
        sys.modules["vllm.platforms"].current_platform, "is_ppu", lambda: False
    )
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_transfer_instance=True, **_MOONCAKE)
    )
    original.side_effect = ValueError("upstream guard")
    with pytest.raises(ValueError, match="upstream guard"):
        guard(cfg)
    original.assert_called_once_with(cfg)
