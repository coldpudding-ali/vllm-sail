# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PPU Multi-LoRA Punica registration and dispatch logic."""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest

from vllm_sail.native import plugin_manifest

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeTensor:
    """Minimal Tensor stand-in for CPU-only guard/dispatch unit tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "bf16",
        is_cuda: bool = True,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        if strides is None:
            st = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                st[i] = st[i + 1] * max(shape[i + 1], 1)
            self._strides = tuple(st)
        else:
            self._strides = tuple(strides)

    def dim(self) -> int:
        return len(self.shape)

    def size(self, i: int) -> int:
        return self.shape[i]

    def stride(self, i: int) -> int:
        return self._strides[i]

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def view(self, *shape: int) -> _FakeTensor:
        return self.reshape(*shape)

    def reshape(self, *shape: int) -> _FakeTensor:
        if len(shape) == 2 and shape[0] == -1:
            cols = shape[1]
            rows = self.numel() // cols
            return _FakeTensor(
                (rows, cols), dtype=self.dtype, is_cuda=self.is_cuda, device=self.device
            )
        return _FakeTensor(
            tuple(shape), dtype=self.dtype, is_cuda=self.is_cuda, device=self.device
        )

    def to(self, dtype: str) -> _FakeTensor:
        return _FakeTensor(
            self.shape, dtype=dtype, is_cuda=self.is_cuda, device=self.device
        )

    def __getitem__(self, idx: int) -> _FakeTensor:
        return _FakeTensor(
            self.shape[1:],
            dtype=self.dtype,
            is_cuda=self.is_cuda,
            device=self.device,
            strides=self._strides[1:],
        )


def test_plugin_manifest_registers_lora_punica_sources() -> None:
    extensions = {ext.name: ext for ext in plugin_manifest.load()}
    core = extensions["_C"]
    assert "csrc/plugin/lora/punica_ppu.hg" in core.device_sources
    assert "csrc/plugin/lora/punica_gather_scatter.hg" in core.device_sources
    assert "csrc/plugin/lora/punica_ops.cpp" in core.bindings


@pytest.fixture
def fake_platform_env(monkeypatch):
    cuda_enum = object()
    calls: list[str] = []

    class NvmlCudaPlatform:
        @classmethod
        def import_kernels(cls) -> None:
            calls.append("super.import_kernels")

        @classmethod
        def pre_register_and_update(cls, parser=None) -> None:
            calls.append(f"super.pre_register_and_update:{parser}")

        @classmethod
        def get_punica_wrapper(cls) -> str:
            return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    state = {"lora_ready": True}

    def ensure_lora_ops_initialized() -> bool:
        calls.append("ensure_lora_ops_initialized")
        return state["lora_ready"]

    fake_custom_ops = types.SimpleNamespace(
        ensure_lora_ops_initialized=ensure_lora_ops_initialized
    )
    fake_native = types.SimpleNamespace(install=lambda: calls.append("native.install"))

    modules = {
        "torch": types.SimpleNamespace(
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(enable_cudnn_sdp=lambda value: None)
            )
        ),
        "vllm.logger": types.SimpleNamespace(init_logger=logging.getLogger),
        "vllm.platforms.cuda": types.SimpleNamespace(NvmlCudaPlatform=NvmlCudaPlatform),
        "vllm.platforms.interface": types.SimpleNamespace(
            DeviceCapability=tuple, PlatformEnum=types.SimpleNamespace(CUDA=cuda_enum)
        ),
        "vllm.v1.attention.backends.registry": types.SimpleNamespace(
            AttentionBackendEnum=object
        ),
        "vllm_sail._custom_ops": fake_custom_ops,
        "vllm_sail.native": fake_native,
    }
    import vllm_sail

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(vllm_sail, "_custom_ops", fake_custom_ops, raising=False)
    monkeypatch.setattr(vllm_sail, "native", fake_native, raising=False)

    platform_mod = _load_module("_test_ppu_platform_lora", "vllm_sail/platform.py")
    return platform_mod.PPUPlatform, state, calls


def test_platform_hooks_wire_punica_wrapper_and_fallback(fake_platform_env) -> None:
    PPUPlatform, state, calls = fake_platform_env

    state["lora_ready"] = True
    assert (
        PPUPlatform.get_punica_wrapper() == "vllm_sail.lora.punica_ppu.PunicaWrapperPPU"
    )

    state["lora_ready"] = False
    assert (
        PPUPlatform.get_punica_wrapper()
        == "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"
    )

    calls.clear()
    PPUPlatform.import_kernels()
    assert calls == [
        "native.install",
        "ensure_lora_ops_initialized",
        "super.import_kernels",
    ]

    calls.clear()
    PPUPlatform.pre_register_and_update("parser")
    assert calls == [
        "ensure_lora_ops_initialized",
        "super.pre_register_and_update:parser",
    ]


def test_custom_ops_lora_init_registers_fakes_once(monkeypatch) -> None:
    registered: list[str] = []

    def register_fake(op_name: str):
        def decorator(fn):
            registered.append(op_name)
            return fn

        return decorator

    fake_ns = types.SimpleNamespace(
        ppu_bgmv_shrink=lambda *a, **k: None,
        ppu_bgmv_expand_slice=lambda *a, **k: None,
        ppu_sgmv_shrink=lambda *a, **k: None,
        ppu_sgmv_expand_slice=lambda *a, **k: None,
    )
    fake_torch = types.SimpleNamespace(
        Tensor=object,
        compiler=types.SimpleNamespace(assume_constant_result=lambda fn: fn),
        ops=types.SimpleNamespace(_ppu_C=fake_ns),
        library=types.SimpleNamespace(register_fake=register_fake),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm_sail._C", types.ModuleType("vllm_sail._C"))

    custom_ops = _load_module("_test_custom_ops_lora", "vllm_sail/_custom_ops.py")
    assert custom_ops.ensure_lora_ops_initialized() is True
    assert registered == [
        "_ppu_C::ppu_bgmv_shrink",
        "_ppu_C::ppu_bgmv_expand_slice",
        "_ppu_C::ppu_sgmv_shrink",
        "_ppu_C::ppu_sgmv_expand_slice",
    ]
    # Second call is idempotent and does not re-register fakes.
    assert custom_ops.ensure_lora_ops_initialized() is True
    assert len(registered) == 4


def test_custom_ops_lora_init_returns_false_when_ops_missing(monkeypatch) -> None:
    fake_torch = types.SimpleNamespace(
        Tensor=object,
        compiler=types.SimpleNamespace(assume_constant_result=lambda fn: fn),
        ops=types.SimpleNamespace(_ppu_C=types.SimpleNamespace()),
        library=types.SimpleNamespace(register_fake=lambda name: lambda fn: fn),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "vllm_sail._C", raising=False)

    custom_ops = _load_module(
        "_test_custom_ops_lora_missing", "vllm_sail/_custom_ops.py"
    )
    assert custom_ops.ensure_lora_ops_initialized() is False


def test_punica_wrapper_guards_and_dispatch(monkeypatch) -> None:
    recorded: list[tuple[str, tuple, dict]] = []

    class FakePunicaWrapperGPU:
        def add_shrink(self, *args, **kwargs):
            recorded.append(("super.add_shrink", args, kwargs))

        def add_expand(self, *args, **kwargs):
            recorded.append(("super.add_expand", args, kwargs))

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        empty=lambda shape, dtype, device: _FakeTensor(
            shape, dtype=dtype, device=device
        ),
    )
    fake_sail_ops = types.SimpleNamespace(
        ppu_bgmv_shrink=lambda *a, **k: recorded.append(("bgmv_shrink", a, k)),
        ppu_bgmv_expand_slice=lambda *a, **k: recorded.append(("bgmv_expand", a, k)),
        ppu_sgmv_shrink=lambda *a, **k: recorded.append(("sgmv_shrink", a, k)),
        ppu_sgmv_expand_slice=lambda *a, **k: recorded.append(("sgmv_expand", a, k)),
    )

    import vllm_sail

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "vllm.lora.punica_wrapper.punica_gpu",
        types.SimpleNamespace(PunicaWrapperGPU=FakePunicaWrapperGPU),
    )
    monkeypatch.setitem(sys.modules, "vllm_sail._custom_ops", fake_sail_ops)
    monkeypatch.setattr(vllm_sail, "_custom_ops", fake_sail_ops, raising=False)

    punica_mod = _load_module("_test_punica_ppu_mod", "vllm_sail/lora/punica_ppu.py")
    wrapper = punica_mod.PunicaWrapperPPU()
    wrapper.is_prefill = False
    wrapper.token_lora_indices = _FakeTensor((4,), dtype="int32")
    wrapper.token_mapping_meta = types.SimpleNamespace(
        no_lora_flag_cpu=_FakeTensor((1,), dtype="bool", is_cuda=False, device="cpu"),
        lora_token_start_loc=[0, 2, 4],
        num_tokens_per_lora=_FakeTensor((2,), dtype="int32"),
        active_lora_ids=_FakeTensor((2,), dtype="int32"),
        token_indices_sorted_by_lora_ids=_FakeTensor((4,), dtype="int32"),
    )

    x = _FakeTensor((4, 64), dtype="bf16")
    y_shrink = _FakeTensor((3, 4, 8), dtype="fp32")
    lora_a = (
        _FakeTensor((2, 1, 8, 64), dtype="bf16"),
        _FakeTensor((2, 1, 8, 64), dtype="bf16"),
        _FakeTensor((2, 1, 8, 64), dtype="bf16"),
    )
    lora_b = (
        _FakeTensor((2, 1, 32, 8), dtype="bf16"),
        _FakeTensor((2, 1, 16, 8), dtype="bf16"),
        _FakeTensor((2, 1, 16, 8), dtype="bf16"),
    )
    y_out = _FakeTensor((4, 64), dtype="bf16")

    # Decode BGMV dispatch (asymmetric 3-slice GQA offsets advance by B width).
    wrapper.add_lora_linear(y_out, x, lora_a, lora_b, 0.5, (32, 16, 16))
    assert [name for name, _, _ in recorded] == ["bgmv_shrink", "bgmv_expand"]
    expand_args = recorded[1][1]
    assert expand_args[5] == [0, 32, 48]  # slice_offsets
    assert expand_args[6] == [32, 16, 16]  # slice_sizes

    # Prefill SGMV dispatch.
    recorded.clear()
    wrapper.is_prefill = True
    wrapper.add_shrink(y_shrink, x, lora_a, 0.5)
    wrapper.add_expand(y_out, y_shrink, lora_b, (32, 16, 16), offset_start=0)
    assert [name for name, _, _ in recorded] == ["sgmv_shrink", "sgmv_expand"]
    assert recorded[0][1][3] == [0, 2]  # lora_token_start_loc[:-1]

    # Overlapping shrink output view falls back to super().add_shrink.
    recorded.clear()
    aliased_y = _FakeTensor((2, 4, 8), dtype="fp32", strides=(0, 8, 1))
    wrapper.add_shrink(aliased_y, x, lora_a[:2], 1.0)
    assert [name for name, _, _ in recorded] == ["super.add_shrink"]

    # >3 slices falls back to super().add_shrink.
    recorded.clear()
    y4 = _FakeTensor((4, 4, 8), dtype="fp32")
    wrapper.add_shrink(y4, x, lora_a + (lora_a[0],), 1.0)
    assert [name for name, _, _ in recorded] == ["super.add_shrink"]
