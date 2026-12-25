# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PPU HY V4 iHC boundary registration, FakeTensor, and wrapper."""

from __future__ import annotations

import importlib.util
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
    """Minimal Tensor stand-in validating shape, dtype, transpose, and narrow."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "bf16",
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        if strides is None:
            st = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                st[i] = st[i + 1] * max(shape[i + 1], 1)
            self._strides = tuple(st)
        else:
            self._strides = tuple(strides)

    def stride(self) -> tuple[int, ...]:
        return self._strides

    def new_empty(
        self, shape: tuple[int, ...], dtype: str | None = None
    ) -> _FakeTensor:
        return _FakeTensor(shape, dtype=self.dtype if dtype is None else dtype)

    def transpose(self, dim0: int, dim1: int) -> _FakeTensor:
        sh = list(self.shape)
        st = list(self._strides)
        sh[dim0], sh[dim1] = sh[dim1], sh[dim0]
        st[dim0], st[dim1] = st[dim1], st[dim0]
        return _FakeTensor(tuple(sh), dtype=self.dtype, strides=tuple(st))

    def narrow(self, dim: int, start: int, length: int) -> _FakeTensor:
        assert start == 0 and 0 <= length <= self.shape[dim]
        sh = list(self.shape)
        sh[dim] = length
        return _FakeTensor(tuple(sh), dtype=self.dtype, strides=self._strides)


def _fake_torch(*, is_compiling=False, **attrs):
    return types.SimpleNamespace(
        Tensor=_FakeTensor,
        float32="fp32",
        int32="int32",
        float8_e4m3fn="fp8_e4m3fn",
        compiler=types.SimpleNamespace(
            assume_constant_result=lambda fn: fn,
            is_compiling=lambda: is_compiling,
        ),
        **attrs,
    )


def test_plugin_manifest_registers_hy_v4_ihc_sources() -> None:
    extensions = {ext.name: ext for ext in plugin_manifest.load()}
    core = extensions["_C"]
    assert "csrc/plugin/hy_v4/hy_v4_ihc_boundary.hg" in core.device_sources
    assert "csrc/plugin/hy_v4/hy_v4_ihc_boundary_ops.cpp" in core.bindings


def test_custom_ops_hy_v4_ihc_init_registers_fake_once(monkeypatch) -> None:
    registered: dict[str, object] = {}
    reg_calls: list[str] = []

    def register_fake(op_name: str):
        def decorator(fn):
            reg_calls.append(op_name)
            registered[op_name] = fn
            return fn

        return decorator

    fake_ns = types.SimpleNamespace(hy_v4_ihc_boundary=lambda *a, **k: None)
    fake_torch = _fake_torch(
        _C=types.SimpleNamespace(
            _dispatch_has_kernel_for_dispatch_key=lambda name, key: (name, key)
            == ("_ppu_C::hy_v4_ihc_boundary", "CUDA")
        ),
        ops=types.SimpleNamespace(_ppu_C=fake_ns),
        library=types.SimpleNamespace(register_fake=register_fake),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm_sail._C", types.ModuleType("vllm_sail._C"))

    custom_ops = _load_module("_test_custom_ops_hy_v4_ihc", "vllm_sail/_custom_ops.py")
    assert custom_ops.ensure_hy_v4_ihc_ops_initialized() is True
    assert reg_calls == ["_ppu_C::hy_v4_ihc_boundary"]
    # Second call hits fast-path and does not re-register.
    assert custom_ops.ensure_hy_v4_ihc_ops_initialized() is True
    assert len(reg_calls) == 1

    # Shape support checks.
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 64) is True
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 2816) is True
    assert not custom_ops.hy_v4_ihc_boundary_supported(4, 2816, fp8_out=True)
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 8192, fp8_out=True)
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 3072) is True
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 6144) is True
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 8192) is True
    assert custom_ops.hy_v4_ihc_boundary_supported(2, 6144) is False
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 0) is False
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 63) is False
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 8256) is False


def test_custom_ops_hy_v4_ihc_init_returns_false_when_missing(monkeypatch) -> None:
    fake_torch = _fake_torch(
        ops=types.SimpleNamespace(_ppu_C=types.SimpleNamespace()),
        library=types.SimpleNamespace(register_fake=lambda name: lambda fn: fn),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "vllm_sail._C", raising=False)

    custom_ops = _load_module(
        "_test_custom_ops_hy_v4_ihc_missing", "vllm_sail/_custom_ops.py"
    )
    assert custom_ops.ensure_hy_v4_ihc_ops_initialized() is False
    assert custom_ops.hy_v4_ihc_boundary_supported(4, 6144) is False
    fake_torch.ops._ppu_C.hy_v4_ihc_boundary = object()
    fake_torch._C = types.SimpleNamespace(
        _dispatch_has_kernel_for_dispatch_key=lambda *args: False
    )
    assert not custom_ops.ensure_hy_v4_ihc_ops_initialized()


def test_cold_compile_leaves_hy_v4_ihc_extension_uninitialized(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(is_compiling=True))
    custom_ops = _load_module(
        "_test_custom_ops_cold_compile", "vllm_sail/_custom_ops.py"
    )

    assert custom_ops.ensure_hy_v4_ihc_ops_initialized() is False
    assert custom_ops._ext_state["_C"] is None
    assert not custom_ops._HY_V4_IHC_FAKE_REGISTERED


@pytest.mark.parametrize("num_tokens", [0, 1, 3, 4, 5, 16])
@pytest.mark.parametrize("hidden_size", [512, 2816, 3072, 6144])
@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("with_norm", [False, True])
@pytest.mark.parametrize("fp8_out", [False, True])
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_fake_tensor_shapes_dtypes_and_strides(
    monkeypatch, num_tokens, hidden_size, with_post, with_norm, fp8_out, dtype
) -> None:
    registered: dict[str, object] = {}

    def register_fake(op_name: str):
        def decorator(fn):
            registered[op_name] = fn
            return fn

        return decorator

    fake_ns = types.SimpleNamespace(hy_v4_ihc_boundary=lambda *a, **k: None)
    fake_torch = _fake_torch(
        _C=types.SimpleNamespace(
            _dispatch_has_kernel_for_dispatch_key=lambda name, key: (name, key)
            == ("_ppu_C::hy_v4_ihc_boundary", "CUDA")
        ),
        ops=types.SimpleNamespace(_ppu_C=fake_ns),
        library=types.SimpleNamespace(register_fake=register_fake),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm_sail._C", types.ModuleType("vllm_sail._C"))

    custom_ops = _load_module(
        f"_test_custom_ops_fake_{num_tokens}_{hidden_size}_{with_post}_{fp8_out}",
        "vllm_sail/_custom_ops.py",
    )
    assert custom_ops.ensure_hy_v4_ihc_ops_initialized() is True
    fake_fn = registered["_ppu_C::hy_v4_ihc_boundary"]

    residual = _FakeTensor((num_tokens, 4, hidden_size), dtype=dtype)
    x = _FakeTensor((num_tokens, hidden_size), dtype=dtype) if with_post else None
    post = _FakeTensor((num_tokens, 4), dtype="fp32") if with_post else None
    weight = _FakeTensor((8, 4 * hidden_size), dtype="fp32")
    hc_scale = _FakeTensor((2,), dtype="fp32")
    hc_base = _FakeTensor((8,), dtype="fp32")
    norm_weight = _FakeTensor((hidden_size,), dtype=dtype) if with_norm else None

    args = (
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        2.0,
        1e-6,
        1e-5,
        1e-5,
        False,
        fp8_out,
    )

    if fp8_out and hidden_size % 512:
        with pytest.raises(RuntimeError, match="fp8_out"):
            fake_fn(*args)
        return
    hidden_out, post_out, residual_out, q, s = fake_fn(*args)
    assert hidden_out.shape == (num_tokens, hidden_size)
    assert hidden_out.dtype == dtype
    assert post_out.shape == (num_tokens, 4)
    assert post_out.dtype == "fp32"
    assert residual_out.shape == (num_tokens if with_post else 0, 4, hidden_size)
    assert residual_out.dtype == dtype

    assert q.shape == (num_tokens if fp8_out else 0, hidden_size)
    assert q.dtype == "fp8_e4m3fn"
    assert s.dtype == "int32"
    if fp8_out:
        expected_scale_m = ((num_tokens + 3) // 4) * 4
        assert s.shape == (num_tokens, hidden_size // 512)
        assert s.stride() == (1, max(expected_scale_m, 1))
    else:
        assert s.shape == (0, 0)


def test_wrapper_returns_4tuple_with_optional_residual_and_fp8(monkeypatch) -> None:
    captured: list[tuple] = []

    def fake_op(*args):
        captured.append(args)
        residual, x = args[0], args[1]
        fp8_out = args[12]
        m, _, h = residual.shape
        return (
            _FakeTensor((m, h), dtype=residual.dtype),
            _FakeTensor((m, 4), dtype="fp32"),
            _FakeTensor((m if x is not None else 0, 4, h), dtype=residual.dtype),
            _FakeTensor((m if fp8_out else 0, h), dtype="fp8_e4m3fn"),
            _FakeTensor(
                (m if fp8_out else 0, h // 512 if fp8_out else 0), dtype="int32"
            ),
        )

    fake_torch = _fake_torch(
        ops=types.SimpleNamespace(
            _ppu_C=types.SimpleNamespace(hy_v4_ihc_boundary=fake_op)
        ),
        library=types.SimpleNamespace(register_fake=lambda name: lambda fn: fn),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    custom_ops = _load_module("_test_custom_ops_wrapper", "vllm_sail/_custom_ops.py")
    residual = _FakeTensor((4, 4, 512), dtype="bf16")
    x = _FakeTensor((4, 512), dtype="bf16")
    post = _FakeTensor((4, 4), dtype="fp32")
    w = _FakeTensor((8, 2048), dtype="fp32")
    sc = _FakeTensor((2,), dtype="fp32")
    bs = _FakeTensor((8,), dtype="fp32")

    # Without post, without fp8 -> returns input residual directly and None fp8.
    res_out, hidden_out, post_out, fp8_tuple = custom_ops.hy_v4_ihc_boundary(
        residual, None, None, w, sc, bs, None, 2.0, 1e-6, 1e-5, 1e-5
    )
    assert captured[-1][-1] is None
    assert res_out is residual
    assert hidden_out.shape == (4, 512)
    assert post_out.shape == (4, 4)
    assert fp8_tuple is None

    # With post, with fp8 -> returns new residual_out and (q, s).
    res_out2, _, _, fp8_tuple2 = custom_ops.hy_v4_ihc_boundary(
        residual,
        x,
        post,
        w,
        sc,
        bs,
        None,
        2.0,
        1e-6,
        1e-5,
        1e-5,
        True,
        True,
        post_eps=0.0,
    )
    assert captured[-1][-1] == 0.0
    assert res_out2 is not residual
    assert res_out2.shape == (4, 4, 512)
    assert fp8_tuple2 is not None
    q, s = fp8_tuple2
    assert q.shape == (4, 512) and q.dtype == "fp8_e4m3fn"
    assert s.shape == (4, 1) and s.dtype == "int32"
