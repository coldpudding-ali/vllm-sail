# SPDX-License-Identifier: Apache-2.0
"""Keep platform monkeypatches local to one UT, including fixture teardown."""

import inspect
import sys
from functools import cached_property

import pytest

_BEFORE = pytest.StashKey[tuple[object, dict]]()


def _loaded_platform():
    # vLLM resolves current_platform through module __getattr__. Never invoke
    # it here, even when the module has already been imported.
    module = sys.modules.get("vllm.platforms")
    if module is None:
        return None
    namespace = vars(module)
    platform = namespace.get("current_platform", namespace.get("_current_platform"))
    if not isinstance(platform, type) and hasattr(platform, "__dict__"):
        return platform
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    platform = _loaded_platform()
    if platform is not None:
        item.stash[_BEFORE] = platform, vars(platform).copy()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    # Wrap the whole teardown. MonkeyPatch.undo() itself can put a bound
    # classmethod back on the instance, hiding subsequent class patches.
    try:
        yield
    finally:
        _check_platform(item)


def _check_platform(item):
    original, before = item.stash.get(_BEFORE, (None, {}))
    if original is not None:
        del item.stash[_BEFORE]
    platform = _loaded_platform()
    if platform is None:
        return
    if platform is not original:
        # First lazy resolution during this test has no pre-init baseline.
        before = {}
    state = vars(platform)
    leaks = []
    for name in state.keys() | before.keys():
        if name in before and name in state and state[name] is before[name]:
            continue
        descriptor = inspect.getattr_static(type(platform), name, None)
        # A custom initializer may bind instance methods. Classmethods must
        # still resolve on the class, regardless of the shadowing value.
        if (
            platform is not original
            and type(platform).__init__ is not object.__init__
            and not isinstance(descriptor, classmethod)
        ):
            continue
        if not hasattr(type(descriptor), "__get__") or isinstance(
            descriptor, cached_property
        ):
            continue
        leaks.append(name)
        if name in before:
            state[name] = before[name]
        else:
            del state[name]
    if leaks:
        pytest.fail(
            f"{item.nodeid} leaked current_platform descriptor overrides: "
            f"{', '.join(sorted(leaks))}. Patch the class with "
            "monkeypatch.setattr(type(current_platform), ...) instead of the instance.",
            pytrace=False,
        )
