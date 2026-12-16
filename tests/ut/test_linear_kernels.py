# SPDX-License-Identifier: Apache-2.0
"""Registration and support-predicate coverage for the PPU dense-GEMM kernels.

Phase-3 exit criterion: every registered kernel's support predicate is covered
by a unit test. The five ``scaled_mm/ppu.py`` kernels register through
``vllm_sail.registry.linear_kernels``; these tests assert they land *first* in
upstream's candidate lists and that their ``is_supported`` / ``can_implement``
predicates behave as specified on and off PPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from importlib.metadata import PackageNotFoundError, distribution
from types import SimpleNamespace

import pytest

from tests.support.source import function

_KERNEL_CLASSES = [
    "PPUInt8ScaledMMLinearKernel",
    "PPUDeepGemmFP8ScaledMMLinearKernel",
    "PPUCutlassFP8ScaledMMLinearKernel",
    "PPUDeepGemmFp8BlockScaledMMKernel",
    "PPUCutlassFp8BlockScaledMMKernel",
]

_EXPECTED_FIRST = {
    "_POSSIBLE_INT8_KERNELS": ["PPUInt8ScaledMMLinearKernel"],
    "_POSSIBLE_FP8_KERNELS": [
        "PPUDeepGemmFP8ScaledMMLinearKernel",
        "PPUCutlassFP8ScaledMMLinearKernel",
    ],
    "_POSSIBLE_FP8_BLOCK_KERNELS": [
        "PPUDeepGemmFp8BlockScaledMMKernel",
        "PPUCutlassFp8BlockScaledMMKernel",
    ],
}


@pytest.mark.parametrize(
    "shape,bf16,backend,available,expected",
    [
        ((5120, 576), True, "", True, True),
        ((128, 256), True, "deepgemm", True, True),
        ((96, 576), True, "", True, True),
        ((5120, 576), False, "", True, False),
        ((5120, 576), True, "cutlass", True, False),
        ((5120, 576), True, "", False, False),
    ],
)
def test_channelwise_deepgemm_preserves_k_and_other_gates(
    shape, bf16, backend, available, expected
):
    torch = SimpleNamespace(bfloat16=object())
    predicate = function(
        "vllm_sail/utils/deep_gemm.py",
        "should_use_deepgemm_for_fp8_linear",
        {
            "torch": torch,
            "ppu_envs": SimpleNamespace(VLLM_SAIL_DENSE_BACKEND=backend),
            "is_deep_gemm_supported": lambda: available,
        },
    )
    quant_keys = {
        name: object()
        for name in (
            "kFp8DynamicTokenSym",
            "kFp8DynamicTensorSym",
            "kFp8StaticTensorSym",
            "kFp8StaticChannelSym",
        )
    }
    can_implement = function(
        "vllm_sail/model_executor/kernels/linear/scaled_mm/ppu.py",
        "PPUDeepGemmFP8ScaledMMLinearKernel.can_implement",
        {"torch": torch, "should_use_deepgemm_for_fp8_linear": predicate, **quant_keys},
    )
    config = SimpleNamespace(
        out_dtype=torch.bfloat16 if bf16 else object(),
        weight_shape=shape,
        activation_quant_key=quant_keys["kFp8DynamicTokenSym"],
        weight_quant_key=quant_keys["kFp8StaticChannelSym"],
    )
    assert can_implement(None, config)[0] is expected


@pytest.mark.parametrize(
    "n,k,channelwise,blockwise",
    [
        (128, 576, True, False),  # blockwise rejects K % 128 != 0
        (128, 640, True, True),
        (96, 640, True, False),  # blockwise rejects N % 64 != 0
    ],
)
def test_fp8_scale_granularity_controls_shape_alignment(n, k, channelwise, blockwise):
    torch = SimpleNamespace(bfloat16=object())
    predicate = function(
        "vllm_sail/utils/deep_gemm.py",
        "should_use_deepgemm_for_fp8_linear",
        {
            "torch": torch,
            "ppu_envs": SimpleNamespace(VLLM_SAIL_DENSE_BACKEND=""),
        },
    )
    # Channelwise imposes no shape constraints; blockwise keeps both gates.
    assert predicate(torch.bfloat16, (n, k), True, block_quant=False) is channelwise
    assert predicate(torch.bfloat16, (n, k), True) is blockwise


@pytest.fixture(scope="module")
def kernels():
    """Load the real linear-kernel stack, or skip without vLLM/torch."""
    pytest.importorskip("torch")
    pytest.importorskip("vllm")

    from vllm.model_executor.kernels import linear as linear_module

    from vllm_sail.registry import linear_kernels

    linear_kernels.register()
    return linear_module, linear_kernels


def test_registry_package_is_importable_without_vllm() -> None:
    import importlib

    package = importlib.import_module("vllm_sail.registry.linear_kernels")
    assert callable(package.register)


@pytest.mark.requires_runtime
def test_general_plugin_registers_linear_kernels_in_fresh_process(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    try:
        distribution("vllm-sail")
    except PackageNotFoundError:
        pytest.skip("requires an installed vllm-sail distribution")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import sys
                from ast import literal_eval
                from vllm.plugins import load_general_plugins

                load_general_plugins()

                from vllm.model_executor.kernels import linear
                from vllm.platforms.interface import PlatformEnum
                from vllm_sail import register_out_of_tree

                registries = {}
                for name, expected in literal_eval(sys.argv[1]).items():
                    candidates = getattr(linear, name)[PlatformEnum.CUDA]
                    actual = [cls.__name__ for cls in candidates]
                    assert actual[:len(expected)] == expected, actual
                    assert all(actual.count(cls) == 1 for cls in expected), actual
                    registries[name] = tuple(candidates)

                register_out_of_tree()
                register_out_of_tree()
                for name, expected in registries.items():
                    assert tuple(getattr(linear, name)[PlatformEnum.CUDA]) == expected
            """),
            repr(_EXPECTED_FIRST),
        ],
        cwd=tmp_path,
        env={**os.environ, "VLLM_PLUGINS": "ppu"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("loader_error", ["OSError", "ImportError"])
@pytest.mark.requires_runtime
def test_registration_precedes_general_patches_and_optional_sdk_loading(
    tmp_path,
    loader_error,
) -> None:
    """Direct registry imports must work in a fresh installed-wheel process."""
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    try:
        distribution("vllm-sail")
    except PackageNotFoundError:
        pytest.skip("requires an installed vllm-sail distribution")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import builtins
                import sys
                import vllm_sail
                from vllm.platforms import current_platform

                assert not vllm_sail._PATCHES_APPLIED
                assert current_platform.is_ppu() is True
                original_import = builtins.__import__
                loader_error = getattr(builtins, sys.argv[1])
                attempted = []
                def guarded_import(name, *args, **kwargs):
                    if name == 'acext' or name.startswith('acext.'):
                        attempted.append(name)
                        raise loader_error('test SDK ABI load failure')
                    return original_import(name, *args, **kwargs)
                builtins.__import__ = guarded_import

                from vllm_sail.registry import linear_kernels
                linear_kernels.register()
                linear_kernels.register()
                assert attempted == []

                from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu
                assert ppu.PPUInt8ScaledMMLinearKernel.is_supported() == (True, None)
                assert attempted == []
                try:
                    ppu._get_acext_int8_gemm()
                except loader_error as exc:
                    assert str(exc) == 'test SDK ABI load failure'
                else:
                    raise AssertionError('SDK ABI failure was hidden')
                assert attempted == ['acext']
            """),
            loader_error,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.requires_runtime
def test_register_is_idempotent(kernels) -> None:
    linear_module, linear_kernels = kernels
    from vllm.platforms.interface import PlatformEnum

    snapshot = {
        attribute: list(getattr(linear_module, attribute)[PlatformEnum.CUDA])
        for attribute in _EXPECTED_FIRST
    }
    linear_kernels.register()
    linear_kernels.register()
    for attribute, candidates in snapshot.items():
        assert getattr(linear_module, attribute)[PlatformEnum.CUDA] == candidates


@pytest.mark.requires_runtime
def test_every_ppu_kernel_is_first_in_its_candidate_list(kernels) -> None:
    """register_linear_kernel appends; PPU kernels must win selection instead."""
    linear_module, _ = kernels
    from vllm.platforms.interface import PlatformEnum

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    for attribute, class_names in _EXPECTED_FIRST.items():
        candidates = getattr(linear_module, attribute)[PlatformEnum.CUDA]
        prefix = candidates[: len(class_names)]
        assert [cls.__name__ for cls in prefix] == class_names, attribute
        for cls in prefix:
            assert getattr(ppu_kernels, cls.__name__) is cls


@pytest.mark.parametrize("class_name", _KERNEL_CLASSES)
@pytest.mark.requires_runtime
def test_is_supported_is_false_off_ppu(monkeypatch, kernels, class_name) -> None:
    from vllm.platforms import current_platform

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    monkeypatch.setattr(type(current_platform), "is_ppu", lambda self: False)
    kernel_cls = getattr(ppu_kernels, class_name)
    supported, reason = kernel_cls.is_supported()
    assert supported is False
    assert reason


@pytest.mark.parametrize(
    ("class_name", "sm80", "deep_gemm", "expected"),
    [
        # Int8 and Cutlass kernels only require the platform itself.
        ("PPUInt8ScaledMMLinearKernel", True, False, True),
        ("PPUCutlassFP8ScaledMMLinearKernel", True, False, True),
        ("PPUCutlassFp8BlockScaledMMKernel", True, False, True),
        # DeepGEMM FP8 kernels are sm90-class only and need the SDK wrapper.
        ("PPUDeepGemmFP8ScaledMMLinearKernel", True, True, False),
        ("PPUDeepGemmFP8ScaledMMLinearKernel", False, False, False),
        ("PPUDeepGemmFP8ScaledMMLinearKernel", False, True, True),
        ("PPUDeepGemmFp8BlockScaledMMKernel", True, True, False),
        ("PPUDeepGemmFp8BlockScaledMMKernel", False, False, False),
        ("PPUDeepGemmFp8BlockScaledMMKernel", False, True, True),
    ],
)
@pytest.mark.requires_runtime
def test_is_supported_on_ppu_matrix(
    monkeypatch, kernels, class_name, sm80, deep_gemm, expected
) -> None:
    from vllm.platforms import current_platform

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    monkeypatch.setattr(type(current_platform), "is_ppu", lambda self: True)
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability",
        lambda self, cap: cap == (8, 0) and sm80,
    )
    monkeypatch.setattr(ppu_kernels, "is_deep_gemm_supported", lambda: deep_gemm)
    kernel_cls = getattr(ppu_kernels, class_name)
    supported, reason = kernel_cls.is_supported()
    assert supported is expected, (class_name, sm80, deep_gemm, reason)
    if not expected:
        assert reason


@pytest.mark.requires_runtime
def test_int8_and_cutlass_can_implement_accept_every_config(kernels) -> None:
    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    assert ppu_kernels.PPUInt8ScaledMMLinearKernel.can_implement(None) == (True, None)
    assert ppu_kernels.PPUCutlassFP8ScaledMMLinearKernel.can_implement(None) == (
        True,
        None,
    )


@pytest.mark.parametrize(
    ("activation_key", "weight_key", "expected"),
    [
        (
            "kFp8DynamicTokenSym",
            "kFp8StaticChannelSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
        (
            "kFp8DynamicTokenSym",
            "kFp8StaticTensorSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
        (
            "kFp8DynamicTensorSym",
            "kFp8StaticChannelSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
        (
            "kFp8StaticTensorSym",
            "kFp8StaticChannelSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
        (
            "kFp8DynamicTensorSym",
            "kFp8StaticTensorSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
        (
            "kFp8StaticTensorSym",
            "kFp8StaticTensorSym",
            "PPUDeepGemmFP8ScaledMMLinearKernel",
        ),
    ],
)
@pytest.mark.requires_runtime
@pytest.mark.parametrize("deep_gemm", [False, True])
def test_fp8_registry_selects_kernel_for_scale_granularity(
    monkeypatch, kernels, activation_key, weight_key, expected, deep_gemm
) -> None:
    """Check both ordinary FP8 candidates with the real upstream selector."""
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.utils import quant_utils
    from vllm.platforms import current_platform

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    linear_module, _ = kernels
    monkeypatch.setattr(type(current_platform), "is_ppu", lambda self: True)
    monkeypatch.setattr(
        type(current_platform), "is_device_capability", lambda self, cap: False
    )
    monkeypatch.setattr(ppu_kernels, "is_deep_gemm_supported", lambda: deep_gemm)
    # Keyword-only params (e.g. block_quant) must not break the stub.
    monkeypatch.setattr(
        ppu_kernels, "should_use_deepgemm_for_fp8_linear", lambda *args, **kwargs: True
    )
    config = ppu_kernels.Fp8LinearLayerConfig(
        activation_quant_key=getattr(quant_utils, activation_key),
        weight_quant_key=getattr(quant_utils, weight_key),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(128, 256),
    )
    with set_current_vllm_config(VllmConfig()):
        selected = linear_module.choose_scaled_mm_linear_kernel(
            config,
            linear_module._POSSIBLE_FP8_KERNELS,
            compute_capability=89,
            quantization="fp8_w8a8",
        )
    assert selected.__name__ == (
        expected if deep_gemm else "PPUCutlassFP8ScaledMMLinearKernel"
    )


@pytest.mark.requires_runtime
@pytest.mark.parametrize("scale_attr", ["weight_scale", "weight_scale_inv"])
def test_fp8_block_loading_keeps_the_checkpoint_scale_owner(kernels, scale_attr):
    """Exercise the actual base constructor and block post-load lifecycle."""
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu

    linear, _ = kernels
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((128, 256), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.register_parameter(
        scale_attr, torch.nn.Parameter(torch.ones((1, 2)), requires_grad=False)
    )

    with set_current_vllm_config(VllmConfig()):
        kernel = linear.init_fp8_linear_kernel(
            kFp8Dynamic128Sym,
            kFp8Static128BlockSym,
            torch.bfloat16,
            torch.bfloat16,
            (128, 256),
            force_kernel=ppu.PPUCutlassFp8BlockScaledMMKernel,
        )
        assert type(kernel) is ppu.PPUCutlassFp8BlockScaledMMKernel
        kernel.process_weights_after_loading(layer)

    assert layer.weight.shape == (128, 256)
    torch.testing.assert_close(getattr(layer, scale_attr), torch.ones((1, 2)))
    other = "weight_scale" if scale_attr == "weight_scale_inv" else "weight_scale_inv"
    assert not hasattr(layer, other)


@pytest.mark.parametrize(
    "class_name",
    ["PPUCutlassFp8BlockScaledMMKernel", "PPUDeepGemmFp8BlockScaledMMKernel"],
)
@pytest.mark.requires_runtime
def test_fp8_block_can_implement_requires_128_group_activations(
    monkeypatch, kernels, class_name
) -> None:
    """The PPU-added gate accepts only dynamic (1,128) activation groups."""
    import torch
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        ScaleDesc,
    )

    from vllm_sail.model_executor.kernels.linear.scaled_mm import ppu as ppu_kernels

    kernel_cls = getattr(ppu_kernels, class_name)
    base = kernel_cls.__mro__[1]
    monkeypatch.setattr(
        base, "can_implement", classmethod(lambda cls, config: (True, None))
    )

    def _config(group_shape):
        config = type("C", (), {})()
        config.activation_quant_key = type(
            "K", (), {"scale": ScaleDesc(torch.float32, False, group_shape)}
        )
        config.out_dtype = torch.bfloat16
        config.weight_shape = (4096, 4096)
        return config

    supported, reason = kernel_cls.can_implement(_config(GroupShape(1, 64)))
    assert supported is False
    assert "group_shape=(1,128)" in reason

    if class_name == "PPUDeepGemmFp8BlockScaledMMKernel":
        # The DeepGEMM variant additionally needs bf16 output and a live model
        # config; stop at the group-shape gate for the non-128 case and accept
        # that the 128 case proceeds to gates that need a real vLLM config.
        return
    supported, reason = kernel_cls.can_implement(_config(GroupShape(1, 128)))
    assert supported is True
