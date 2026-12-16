# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility wrapper for DeepGEMM API changes.

Users of vLLM should always import **only** these wrappers.
"""

import ast
import functools
import importlib
import json
import os
from collections.abc import Callable
from enum import Enum
from typing import Any, NoReturn

import torch
import vllm.envs as envs
from vllm.logger import logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_gemm as _has_deep_gemm
from vllm.utils.math_utils import cdiv

import vllm_sail.envs as ppu_envs


@torch.compiler.assume_constant_result
def has_deep_gemm() -> bool:
    return _has_deep_gemm()


best_configs = None
MAX_DECODE_BS = 1025
CANDIDATE_Ms = [1, 2, 4, 8] + list(range(16, MAX_DECODE_BS, 16))


@functools.cache
def get_deep_gemm_best_configs():
    # The modern SM90 API does not consume the legacy HGGC tuned-config table.
    if is_ppu_17():
        return None
    config_dir = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "deepgemm_configs"
    )
    if not os.path.exists(config_dir):
        return None
    configs = os.listdir(config_dir)

    config_dict_in_all = dict()

    device_name = current_platform.get_device_name().replace(" ", "_")
    device_name_signature = f",device_name={device_name}-"
    logger.info_once("ppu deepgemm start loading config......")

    for config in configs:
        if device_name_signature not in config:
            logger.debug_once(f"ppu deepgemm skipping device_name_signature {config}")
            continue
        logger.info_once(f"ppu deepgemm loading device_name_signature {config}")

        config_file_path = os.path.join(config_dir, config)
        config_dict = dict()

        try:
            with open(config_file_path) as f:
                config_dict = json.load(f)
            config_dict = dict(
                [((x["M"], x["N"], x["K"], x["num_groups"]), x) for x in config_dict]
            )
        except FileNotFoundError:
            logger.warning_once(f"Empty config found in {config_file_path}.")

        if config_dict:
            config_dict_in_all.update(config_dict)

    if not config_dict_in_all:
        logger.warning_once("No ppu deep gemm config found")

    return config_dict_in_all


@functools.cache
def get_deep_gemm_config(M, N, K, num_groups):
    best_configs = get_deep_gemm_best_configs()
    if best_configs is not None:
        # find neariest config
        config = None
        if (M, N, K, num_groups) in best_configs:
            config = ast.literal_eval(best_configs[(M, N, K, num_groups)]["config"])
            logger.debug_once("directly hit best config")
        else:

            def find_closest(lst, x):
                # As a dividing line of P and D
                if M > MAX_DECODE_BS:
                    return -1
                else:
                    return min(lst, key=lambda y: abs(y - x))

            candidate_Ms = CANDIDATE_Ms
            M_candidate = find_closest(candidate_Ms, M)
            if (M_candidate, N, K, num_groups) in best_configs:
                config = ast.literal_eval(
                    best_configs[(M_candidate, N, K, num_groups)]["config"]
                )
                logger.debug_once("find closest best config")
        if config is None:
            logger.debug_once(
                f"No config matched for M={M} N={N} K={K} num_groups = {num_groups}"
            )
            return None

        num_sms = config["num_min_sms"]
        block_m = config["best_block_m"]
        block_n = config["best_block_n"]
        block_k = config["block_k"]
        warp_m = config["warp_m"]
        warp_n = config["warp_n"]
        num_stages = config["best_num_stages"]
        smem_config = config["best_smem_config"]
        return (
            num_sms,
            block_m,
            block_n,
            block_k,
            warp_m,
            warp_n,
            num_stages,
            smem_config,
        )
    else:
        return None


class DeepGemmQuantScaleFMT(Enum):
    # Float32 scales in Float32 tensor
    FLOAT32 = 0
    # Compute float32 scales and ceil the scales to UE8M0.
    # Keep the scales in Float32 tensor.
    FLOAT32_CEIL_UE8M0 = 1
    # Compute float32 scales and ceil the scales to UE8M0.
    # Pack the scales into a int32 tensor where each int32
    # element contains 4 scale values.
    UE8M0 = 2

    @classmethod
    def init_oracle_cache(cls) -> None:
        """Initialize the oracle decision and store it in the class cache"""
        cached = getattr(cls, "_oracle_cache", None)
        if cached is not None:
            return

        use_e8m0 = (
            envs.VLLM_USE_DEEP_GEMM_E8M0
            and is_deep_gemm_supported()
            and (_fp8_gemm_nt_impl is not None)
        )
        if not use_e8m0:
            cls._oracle_cache = cls.FLOAT32  # type: ignore
            return

        cls._oracle_cache = (  # type: ignore
            cls.UE8M0
            if current_platform.is_device_capability_family(100)
            else cls.FLOAT32_CEIL_UE8M0
        )

    @classmethod
    def from_oracle(cls) -> "DeepGemmQuantScaleFMT":
        """Return the pre-initialized oracle decision"""
        cached = getattr(cls, "_oracle_cache", None)
        assert cached is not None, "DeepGemmQuantScaleFMT oracle cache not initialized"
        return cached


@functools.cache
def is_deep_gemm_supported() -> bool:
    """Return `True` if DeepGEMM is supported on the current platform.
    Currently, only Hopper and Blackwell GPUs are supported.
    """
    is_supported_arch = current_platform.is_ppu()
    return envs.VLLM_USE_DEEP_GEMM and has_deep_gemm() and is_supported_arch


@functools.cache
def is_deep_gemm_e8m0_used() -> bool:
    """Return `True` if vLLM is configured to use DeepGEMM "
    "E8M0 scale on a Hopper or Blackwell-class GPU.
    """
    logger.info_once("PPU DeepGEMM do not support E8M0", scope="local")
    return False


def _missing(*_: Any, **__: Any) -> NoReturn:
    """Placeholder for unavailable DeepGEMM backend."""
    raise RuntimeError(
        "PPU DeepGEMM backend is not available or outdated. Please install or "
        "update the `deep_gemm` to a newer version."
    )


# dense gemm and gourp gemm
_fp8_gemm_nt_impl: Callable[..., Any] | None = None
_fp8_einsum_impl: Callable[..., Any] | None = None
_fp8_grouped_nopad_impl: Callable[..., Any] | None = None
_grouped_masked_impl: Callable[..., Any] | None = None
_int8_gemm_nt_impl: Callable[..., Any] | None = None
_int8_einsum_impl: Callable[..., Any] | None = None
_int8_grouped_nopad_impl: Callable[..., Any] | None = None
_int8_grouped_masked_impl: Callable[..., Any] | None = None
_bf16_gemm_nt_impl: Callable[..., Any] | None = None
_bf16_grouped_nopad_impl: Callable[..., Any] | None = None
_bf16_grouped_masked_impl: Callable[..., Any] | None = None
_fp4_grouped_nopad_impl: Callable[..., Any] | None = None
_fp4_grouped_fused_impl: Callable[..., Any] | None = None
_fp4_grouped_masked_impl: Callable[..., Any] | None = None
_fp8_fp4_grouped_nopad_impl: Callable[..., Any] | None = None
_fp8_fp4_grouped_fused_impl: Callable[..., Any] | None = None
_fp8_fp4_grouped_masked_impl: Callable[..., Any] | None = None
_preprocess_weights_and_scales_impl: Callable[..., Any] | None = None
_w4a16_grouped_nopad_impl: Callable[..., Any] | None = None
_w4a16_grouped_fused_impl: Callable[..., Any] | None = None
_w4a16_grouped_masked_impl: Callable[..., Any] | None = None

# mqa logtiss
_fp8_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_paged_mqa_logits_impl: Callable[..., Any] | None = None
_int8_mqa_logits_impl: Callable[..., Any] | None = None
_int8_paged_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_fp4_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_fp4_paged_mqa_logits_impl: Callable[..., Any] | None = None
_fp4_mqa_avg_logits_impl: Callable[..., Any] | None = None
_fp4_paged_mqa_avg_logits_impl: Callable[..., Any] | None = None
_get_paged_mqa_logits_metadata_impl: Callable[..., Any] | None = None
_tf32_hc_prenorm_gemm_impl: Callable[..., Any] | None = None
_mega_mhc_impl: Callable[..., Any] | None = None

# auxiliary
_get_mn_major_tma_aligned_tensor_impl: Callable[..., Any] | None = None
_get_mk_alignment_for_contiguous_layout_impl: Callable[..., Any] | None = None
_transform_sf_into_required_layout_impl: Callable[..., Any] | None = None
_set_compile_mode_impl: Callable[..., Any] | None = None
_get_compile_mode_impl: Callable[..., Any] | None = None
_moe_align_block_size_impl: Callable[..., Any] | None = None

# fused activation (+ optional quant)
#
# `ActivationMode` picks the gate/up math, `QuantMode` the epilogue:
#   * `activation_and_mul(activation_mode, quant_mode, input, ...)` -- dense.
#   * `activation_and_mul_masked(activation_mode, quant_mode, input[E, T, 2N],
#     masked_m, ...)` -- the latter additionally skips every row beyond each
#     expert's valid token count.
_activation_mode_impl: Any | None = None
_quant_mode_impl: Any | None = None
_activation_and_mul_impl: Callable[..., Any] | None = None
_activation_and_mul_masked_impl: Callable[..., Any] | None = None

# Per-feature symbol table; load the SDK on first use instead of guessing
# capabilities from the distribution version.
_deep_gemm_apis: dict[str, Callable[..., Any] | None] = {}
_deep_gemm_initialized = False


def _lazy_init() -> None:
    """Import deep_gemm and resolve symbols on first use."""

    global _fp8_gemm_nt_impl, _fp8_einsum_impl
    global _grouped_masked_impl, _fp8_grouped_nopad_impl
    global _int8_gemm_nt_impl, _int8_einsum_impl
    global _int8_grouped_nopad_impl, _int8_grouped_masked_impl
    global _bf16_gemm_nt_impl
    global _bf16_grouped_nopad_impl, _bf16_grouped_masked_impl
    global _fp4_grouped_nopad_impl, _fp4_grouped_fused_impl, _fp4_grouped_masked_impl
    global \
        _fp8_fp4_grouped_nopad_impl, \
        _fp8_fp4_grouped_fused_impl, \
        _fp8_fp4_grouped_masked_impl
    global _preprocess_weights_and_scales_impl
    global \
        _w4a16_grouped_nopad_impl, \
        _w4a16_grouped_fused_impl, \
        _w4a16_grouped_masked_impl
    global _set_compile_mode_impl, _get_compile_mode_impl
    global _fp8_mqa_logits_impl, _fp8_paged_mqa_logits_impl
    global _int8_mqa_logits_impl, _int8_paged_mqa_logits_impl
    global _fp8_fp4_mqa_logits_impl, _fp8_fp4_paged_mqa_logits_impl
    global _fp4_mqa_avg_logits_impl, _fp4_paged_mqa_avg_logits_impl
    global _get_paged_mqa_logits_metadata_impl
    global _tf32_hc_prenorm_gemm_impl
    global _mega_mhc_impl
    global _get_mn_major_tma_aligned_tensor_impl
    global _get_mk_alignment_for_contiguous_layout_impl
    global _transform_sf_into_required_layout_impl
    global _moe_align_block_size_impl
    global \
        _activation_mode_impl, \
        _quant_mode_impl, \
        _activation_and_mul_impl, \
        _activation_and_mul_masked_impl

    global _deep_gemm_initialized

    # Cache only after a full resolution; a partial symbol set does not make
    # the whole API family available.
    if _deep_gemm_initialized:
        return

    if not has_deep_gemm():
        return

    # Set up deep_gemm cache path
    DEEP_GEMM_JIT_CACHE_ENV_NAME = "DG_JIT_CACHE_DIR"
    if not os.environ.get(DEEP_GEMM_JIT_CACHE_ENV_NAME, None):
        os.environ[DEEP_GEMM_JIT_CACHE_ENV_NAME] = os.path.join(
            envs.VLLM_CACHE_ROOT, "deep_gemm"
        )

    _dg = importlib.import_module("deep_gemm")

    _fp8_gemm_nt_impl = getattr(_dg, "gemm_fp8_fp8_bf16_nt", None)
    _fp8_einsum_impl = getattr(_dg, "fp8_einsum", None)
    _fp8_grouped_nopad_impl = getattr(_dg, "m_grouped_gemm_fp8_fp8_bf16_nt_nopad", None)
    _grouped_masked_impl = getattr(_dg, "fp8_m_grouped_gemm_nt_masked", None)
    _fp8_mqa_logits_impl = getattr(_dg, "fp8_mqa_logits", None)
    _fp8_paged_mqa_logits_impl = getattr(_dg, "fp8_paged_mqa_logits", None)
    _int8_mqa_logits_impl = getattr(_dg, "int8_mqa_logits", None)
    _int8_paged_mqa_logits_impl = getattr(_dg, "int8_paged_mqa_logits", None)
    _fp8_fp4_mqa_logits_impl = getattr(_dg, "fp8_fp4_mqa_logits", None)
    _fp8_fp4_paged_mqa_logits_impl = getattr(_dg, "fp8_fp4_paged_mqa_logits", None)
    _fp4_mqa_avg_logits_impl = getattr(_dg, "fp8_fp4_mqa_avg_logits", None)
    _fp4_paged_mqa_avg_logits_impl = getattr(_dg, "fp8_fp4_paged_mqa_avg_logits", None)
    _get_paged_mqa_logits_metadata_impl = getattr(
        _dg, "get_paged_mqa_logits_metadata", None
    )
    _tf32_hc_prenorm_gemm_impl = getattr(_dg, "tf32_hc_prenorm_gemm", None)
    _mega_mhc_impl = getattr(_dg, "mega_mhc", None)
    _get_mn_major_tma_aligned_tensor_impl = getattr(
        _dg, "get_mn_major_tma_aligned_tensor", None
    )
    _get_mk_alignment_for_contiguous_layout_impl = getattr(
        _dg, "get_mk_alignment_for_contiguous_layout", None
    )
    _transform_sf_into_required_layout_impl = getattr(
        _dg, "transform_sf_into_required_layout", None
    )
    _int8_gemm_nt_impl = getattr(_dg, "gemm_int8_int8_bf16_nt", None)
    _int8_einsum_impl = getattr(_dg, "int8_einsum", None)
    _int8_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_int8_int8_bf16_nt_nopad", None
    )
    _int8_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_int8_int8_bf16_nt_masked", None
    )
    _bf16_gemm_nt_impl = getattr(_dg, "gemm_bf16_bf16_bf16_nt", None)
    _bf16_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_bf16_bf16_bf16_nt_nopad", None
    )
    _bf16_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_bf16_bf16_bf16_nt_masked", None
    )
    _fp4_grouped_nopad_impl = getattr(_dg, "m_grouped_gemm_fp4_fp4_bf16_nt_nopad", None)
    _fp4_grouped_fused_impl = getattr(_dg, "m_grouped_gemm_fp4_fp4_bf16_nt_fused", None)
    _fp4_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_fp4_fp4_bf16_nt_masked", None
    )
    _fp8_fp4_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_fp8_fp4_bf16_nt_nopad", None
    )
    _fp8_fp4_grouped_fused_impl = getattr(
        _dg, "m_grouped_gemm_fp8_fp4_bf16_nt_fused", None
    )
    _fp8_fp4_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_fp8_fp4_bf16_nt_masked", None
    )
    _preprocess_weights_and_scales_impl = getattr(
        _dg, "preprocess_weights_and_scales", None
    )
    _w4a16_grouped_nopad_impl = getattr(_dg, "m_grouped_gemm_w4a16_nopad", None)
    _w4a16_grouped_fused_impl = getattr(_dg, "m_grouped_gemm_w4a16_fused", None)
    _w4a16_grouped_masked_impl = getattr(_dg, "m_grouped_gemm_w4a16_masked", None)
    _get_compile_mode_impl = getattr(_dg, "get_compile_mode", None)
    _set_compile_mode_impl = getattr(_dg, "set_compile_mode", None)
    _moe_align_block_size_impl = getattr(_dg, "moe_align_block_size", None)
    _activation_mode_impl = getattr(_dg, "ActivationMode", None)
    _quant_mode_impl = getattr(_dg, "QuantMode", None)
    _activation_and_mul_impl = getattr(_dg, "activation_and_mul", None)
    _activation_and_mul_masked_impl = getattr(_dg, "activation_and_mul_masked", None)

    if is_ppu_17():
        # Legacy HGGC aliases are not used on SM90; missing symbols stay
        # unavailable so callers fall back first.
        if dg_has_renamed_entries():
            # Unified line: the conflicting generic entries are legacy-arch
            # only; V900 resolves the ppu0017_* names instead.
            _fp8_gemm_nt_impl = getattr(_dg, "ppu0017_fp8_gemm_nt", None)
            _bf16_gemm_nt_impl = getattr(_dg, "bf16_gemm_nt", None)
            _bf16_grouped_masked_impl = getattr(
                _dg, "ppu0017_m_grouped_bf16_gemm_nt_masked", None
            )
            _grouped_masked_impl = getattr(
                _dg, "ppu0017_fp8_m_grouped_gemm_nt_masked", None
            )
        else:
            _fp8_gemm_nt_impl = getattr(_dg, "fp8_gemm_nt", None)
            _bf16_gemm_nt_impl = getattr(_dg, "bf16_gemm_nt", None)
            _bf16_grouped_masked_impl = getattr(
                _dg, "m_grouped_bf16_gemm_nt_masked", None
            )
        for name in (
            "m_grouped_fp8_gemm_nt_contiguous",
            "m_grouped_fp8_gemm_nt_nopad",
            "m_grouped_fp8_gemm_nt_fused",
            "m_grouped_fp8_fp4_gemm_nt_contiguous",
            "m_grouped_fp8_fp4_gemm_nt_nopad",
            "m_grouped_fp8_fp4_gemm_nt_masked",
            "m_grouped_fp8_fp4_gemm_nt_fused",
            "m_grouped_bf16_gemm_nt_contiguous",
            "m_grouped_bf16_gemm_nt_fused",
            "get_mk_alignment_for_contiguous_layout",
        ):
            function = getattr(_dg, name, None)
            _deep_gemm_apis[name] = function if callable(function) else None
        if dg_has_renamed_entries():
            # Unified line: the nopad names are legacy-arch only (fp8) or
            # removed (fp8_fp4); V900 nopad callers route through the unified
            # contiguous entry in the wrapper functions below. The fused and
            # masked families move to the ppu0017_* signatures.
            _deep_gemm_apis["m_grouped_fp8_gemm_nt_nopad"] = None
            _deep_gemm_apis["m_grouped_fp8_fp4_gemm_nt_nopad"] = None
            for legacy_name, renamed_name in (
                ("m_grouped_fp8_gemm_nt_fused", "ppu0017_m_grouped_fp8_gemm_nt_fused"),
                (
                    "m_grouped_fp8_fp4_gemm_nt_masked",
                    "ppu0017_m_grouped_fp8_fp4_gemm_nt_masked",
                ),
                (
                    "m_grouped_fp8_fp4_gemm_nt_fused",
                    "ppu0017_m_grouped_fp8_fp4_gemm_nt_fused",
                ),
                (
                    "m_grouped_bf16_gemm_nt_fused",
                    "ppu0017_m_grouped_bf16_gemm_nt_fused",
                ),
            ):
                function = getattr(_dg, renamed_name, None)
                _deep_gemm_apis[legacy_name] = function if callable(function) else None
            _deep_gemm_apis["ppu0017_moe_align_block_size"] = getattr(
                _dg, "ppu0017_moe_align_block_size", None
            )
    _deep_gemm_apis.update(
        fp8_gemm_nt=_fp8_gemm_nt_impl,
        bf16_gemm_nt=_bf16_gemm_nt_impl,
        int8_gemm_nt=_int8_gemm_nt_impl,
        int8_einsum=_int8_einsum_impl,
        bf16_m_grouped_gemm_nt_masked=_bf16_grouped_masked_impl,
        fp8_m_grouped_gemm_nt_masked=_grouped_masked_impl,
        fp8_einsum=_fp8_einsum_impl,
    )
    DeepGemmQuantScaleFMT.init_oracle_cache()
    _deep_gemm_initialized = True


def has_deep_gemm_api(name: str) -> bool:
    """Look up one adapted API; an installed package does not make every
    quantization combination executable."""
    _lazy_init()
    return callable(_deep_gemm_apis.get(name))


def _require_deep_gemm_api(name: str) -> Callable[..., Any]:
    _lazy_init()
    function = _deep_gemm_apis.get(name)
    if not callable(function):
        raise RuntimeError(
            f"SAIL DeepGEMM has no adapted interface {name}; select an "
            "available portable backend or install the SAIL SDK matching "
            "this device."
        )
    return function


def m_grouped_fp8_gemm_nt_contiguous(a, b, d, grouped_layout, **kwargs):
    """Modern block-padded contiguous layout; rejects compact nopad rows."""
    kwargs.setdefault("disable_ue8m0_cast", True)
    return _require_deep_gemm_api("m_grouped_fp8_gemm_nt_contiguous")(
        a, b, d, grouped_layout, **kwargs
    )


def m_grouped_fp8_gemm_nt_compact(a, b, d, m_rows, expected_m: int, **kwargs):
    """Modern true nopad; m_rows and the legacy per-row expert_ids are not
    interchangeable."""
    if type(expected_m) is not int or expected_m < 0:
        raise ValueError("compact nopad expected_m must be a non-negative host integer")
    kwargs.setdefault("disable_ue8m0_cast", True)
    return _require_deep_gemm_api("m_grouped_fp8_gemm_nt_nopad")(
        a, b, d, m_rows, expected_m, **kwargs
    )


def m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout, **kwargs):
    """Modern BF16 contiguous; no alias is fabricated when BF16 nopad is
    absent."""
    return _require_deep_gemm_api("m_grouped_bf16_gemm_nt_contiguous")(
        a, b, d, grouped_layout, **kwargs
    )


def get_num_sms() -> int:
    _lazy_init()
    _dg = importlib.import_module("deep_gemm")
    return int(_dg.get_num_sms())


@functools.cache
def get_deep_gemm_contiguous_alignment() -> int:
    """Logical M/K alignment of the modern contiguous layout, not the
    quantization scale group size."""
    alignment = _require_deep_gemm_api("get_mk_alignment_for_contiguous_layout")()
    if type(alignment) is not int or alignment <= 0:
        raise RuntimeError(
            "SAIL DeepGEMM contiguous alignment must be a positive integer"
        )
    return alignment


@functools.cache
def get_mk_alignment_for_contiguous_layout(
    is_blockwise: bool | None = False,
    is_mxfp4: bool | None = False,
) -> list[int]:
    # ppu bf16 and int8 don't need 128 align
    # ppu mxfp4 need 16 align
    if is_mxfp4:
        block = 16
    elif is_blockwise:
        block = 128
    else:
        block = 1
    if is_ppu_17():
        # Existing callers use the second entry as the scale group/storage
        # unit; it must not become TMA alignment. Modern callers query the
        # logical K alignment via get_deep_gemm_contiguous_alignment.
        return [get_deep_gemm_contiguous_alignment(), block]
    return [1, block]


def get_col_major_tma_aligned_tensor(x: torch.Tensor) -> torch.Tensor:
    """Wrapper for DeepGEMM's get_mn_major_tma_aligned_tensor"""
    _lazy_init()
    if _get_mn_major_tma_aligned_tensor_impl is None:
        return _missing()
    return _get_mn_major_tma_aligned_tensor_impl(x)


def fp8_gemm_nt(*args, **kwargs):
    _lazy_init()
    if _fp8_gemm_nt_impl is None:
        return _missing(*args, **kwargs)
    if is_ppu_17():
        kwargs.setdefault("disable_ue8m0_cast", True)
    return _fp8_gemm_nt_impl(*args, **kwargs)


def m_grouped_fp8_gemm_nt_nopad(a, b, d, rows, counts=None, **kwargs):
    _lazy_init()
    if is_ppu_17() and dg_has_renamed_entries():
        # Unified line: the legacy nopad entry rejects PPU 1.7. The permute
        # already produces the aligned m_indices layout (rows carry -1 for
        # padding), which is exactly the unified contiguous contract.
        # Channelwise scales ([M,1] with K>128) are not accepted by that
        # entry; channelwise FP8 MoE is routed to the portable backend by
        # the experts oracle and never reaches this wrapper at runtime.
        impl = _deep_gemm_apis.get("m_grouped_fp8_fp4_gemm_nt_contiguous")
        if not callable(impl):
            return _missing()
        if a[1].dim() == 2 and a[1].size(1) == 1 and a[0].size(1) > 128:
            raise RuntimeError(
                "PPU 1.7 unified DeepGEMM FP8 grouped GEMM accepts only "
                "128-block K-granularity scales; channelwise FP8 must use "
                "the portable MoE backend."
            )
        kwargs.setdefault("disable_ue8m0_cast", True)
        return impl(a, b, d, rows, **kwargs)
    if _fp8_grouped_nopad_impl is not None:
        if counts is None:
            return _fp8_grouped_nopad_impl(a, b, d, rows, **kwargs)
        return _fp8_grouped_nopad_impl(a, b, d, rows, counts, **kwargs)
    modern_impl = _deep_gemm_apis.get("m_grouped_fp8_gemm_nt_nopad")
    if not (is_ppu_17() and callable(modern_impl)):
        return _missing()
    # The PPU 1.7 build exposes only the 2.6 signature, which takes the
    # per-expert token counts as ``m_rows`` and a host ``expected_m``. The row
    # ids are only needed when no counts are passed (warmup).
    num_groups = b[0].shape[0]
    if counts is None:
        counts = torch.bincount(rows[rows >= 0], minlength=num_groups).to(torch.int32)
    align = get_mk_alignment_for_contiguous_layout(is_blockwise=True)[0]
    expected_m = max(1, -(-(d.shape[0] - num_groups * (align - 1)) // num_groups))
    kwargs.setdefault("disable_ue8m0_cast", True)
    # FP8 activation quant emits column-major scale views for the contiguous
    # kernels; the nopad entry asserts a plain contiguous 2-D scale tensor.
    if not a[1].is_contiguous():
        a = (a[0], a[1].contiguous())
    return modern_impl(a, b, d, counts, expected_m, **kwargs)


def fp8_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    if is_ppu_17():
        # Matches the other FP8 wrappers: the PPU 1.7 scale oracle resolves to
        # FLOAT32_CEIL_UE8M0, so keep the entry from re-casting UE8M0 scales.
        kwargs.setdefault("disable_ue8m0_cast", True)
    return _grouped_masked_impl(*args, **kwargs)


def int8_gemm_nt(*args, **kwargs):
    _lazy_init()
    if _int8_gemm_nt_impl is None:
        return _missing(*args, **kwargs)
    return _int8_gemm_nt_impl(*args, **kwargs)


def fp8_einsum(*args, **kwargs):
    _lazy_init()
    if _fp8_einsum_impl is None:
        return _missing(*args, **kwargs)
    return _fp8_einsum_impl(*args, **kwargs)


def has_fp8_einsum() -> bool:
    """Whether DeepGEMM exposes its FP8 einsum entry point."""
    if not is_deep_gemm_supported():
        return False
    _lazy_init()
    return _fp8_einsum_impl is not None


def int8_einsum(*args, **kwargs):
    _lazy_init()
    if _int8_einsum_impl is None:
        return _missing(*args, **kwargs)
    return _int8_einsum_impl(*args, **kwargs)


def m_grouped_int8_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if _int8_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _int8_grouped_nopad_impl(*args, **kwargs)


def int8_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _int8_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _int8_grouped_masked_impl(*args, **kwargs)


def bf16_gemm_nt(*args, **kwargs):
    _lazy_init()
    if _bf16_gemm_nt_impl is None:
        return _missing(*args, **kwargs)
    return _bf16_gemm_nt_impl(*args, **kwargs)


def m_grouped_bf16_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if is_ppu_17() and dg_has_renamed_entries():
        # Unified line: the bf16 nopad entry is legacy-arch only; the
        # aligned m_indices layout maps to the bf16 contiguous entry.
        impl = _deep_gemm_apis.get("m_grouped_bf16_gemm_nt_contiguous")
        if not callable(impl):
            return _missing()
        # Callers pass (a, b, d, m_indices, experts_for_rows); the unified
        # entry's 5th parameter is compiled_dims, so drop experts_for_rows
        # exactly like the fp8/fp4 nopad wrappers do.
        return impl(*args[:4], **kwargs)
    if _bf16_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _bf16_grouped_nopad_impl(*args, **kwargs)


def _mxfp4_e8m0_scales_to_fp32(scales: torch.Tensor) -> torch.Tensor:
    """Decode raw uint8 E8M0 MXFP4 scales to float32 (``2 ** (e - 127)``).

    The unified PPU 1.7 entries accept float32 gran-32 scales and pack them
    into UE8M0 internally when ``disable_ue8m0_cast=False``.
    """
    return (scales.to(torch.int32) << 23).view(torch.float32)


def _ppu17_unified_fp4_operands(a, b):
    """Adapt (packed-uint8, raw-uint8-scale) MXFP4 operands to the unified
    contiguous contract: int8-viewed packed FP4 plus float32 gran-32 scales
    (raw E8M0 decoded) or already-prepacked int32 weight scales."""
    a_q, a_sf = a
    b_q, b_sf = b
    if a_q.dtype == torch.uint8:
        a_q = a_q.view(torch.int8)
    if b_q.dtype == torch.uint8:
        b_q = b_q.view(torch.int8)
    if a_sf.dtype == torch.uint8:
        a_sf = _mxfp4_e8m0_scales_to_fp32(a_sf)
    elif a_sf.dtype == torch.uint16:
        a_sf = _mxfp4_e8m0_scales_to_fp32(a_sf.contiguous().view(torch.uint8))
    if b_sf.dtype == torch.uint8:
        b_sf = _mxfp4_e8m0_scales_to_fp32(b_sf)
    elif b_sf.dtype == torch.uint16:
        # Legacy col-major E8M0 pairs (preprocess_mxfp4_scales output):
        # decode to row-major float32; the library packs it per call.
        b_sf = _mxfp4_e8m0_scales_to_fp32(b_sf.contiguous().view(torch.uint8))
    return (a_q, a_sf), (b_q, b_sf)


def mxfp4_scales_to_ppu17_packed(
    scales: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Prepack preprocessed MXFP4 weight scales for the unified PPU 1.7 line.

    ``preprocess_mxfp4_scales`` returns uint16 col-major E8M0 pairs (the
    legacy-arch consumption format). The unified entries validate prepacked
    int32 UE8M0 scales, so decode to float32 row-major once at load time and
    let the library pack them — the same convention the library's own tests
    use (``transform_sf_into_required_layout(..., (1, 32), num_groups=E)``).
    """
    _lazy_init()
    transform = getattr(
        importlib.import_module("deep_gemm"),
        "transform_sf_into_required_layout",
        None,
    )
    if not callable(transform):
        return _missing()
    sf = _mxfp4_e8m0_scales_to_fp32(scales.contiguous().view(torch.uint8))
    num_groups, n, k_packed = weight.shape
    return transform(sf, n, k_packed * 2, (1, 32), num_groups=num_groups)


def m_grouped_fp4_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if is_ppu_17() and dg_has_renamed_entries():
        # Unified line: the generic fp4 nopad entry is legacy-arch only and
        # the dedicated ppu0017 nopad entry was removed. The aligned
        # m_indices permute maps to the unified contiguous entry, which
        # dispatches packed-FP4 operands to the PPU 1.7 1d1d kernels.
        impl = _deep_gemm_apis.get("m_grouped_fp8_fp4_gemm_nt_contiguous")
        if not callable(impl):
            return _missing()
        a, b, bias, d, m_indices = args[:5]
        if bias is not None and bias.numel() > 0:
            raise RuntimeError(
                "PPU 1.7 unified DeepGEMM fp4 contiguous GEMM has no bias "
                "epilogue; bias-bearing MXFP4 MoE needs the fused entry."
            )
        a, b = _ppu17_unified_fp4_operands(a, b)
        kwargs.setdefault("disable_ue8m0_cast", False)
        return impl(a, b, d, m_indices, **kwargs)
    if _fp4_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _fp4_grouped_nopad_impl(*args, **kwargs)


def m_grouped_fp4_gemm_nt_fused(*args, **kwargs):
    _lazy_init()
    if is_ppu_17() and dg_has_renamed_entries():
        # The legacy fp4 fused entry (m_rows/configs signature) is
        # legacy-arch only on the unified line. PPU 1.7 MXFP4 MoE uses the
        # unified contiguous path; the experts class gates the fused env
        # path off accordingly.
        raise RuntimeError(
            "The legacy fp4 fused MoE entry is not available for PPU 1.7 "
            "on the unified DeepGEMM line; use the unified contiguous path."
        )
    if _fp4_grouped_fused_impl is None:
        return _missing(*args, **kwargs)
    return _fp4_grouped_fused_impl(*args, **kwargs)


def fp4_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if is_ppu_17() and dg_has_renamed_entries():
        # Unified line: the generic fp4 masked entry is legacy-arch only;
        # the ppu0017 unified masked entry consumes both FP8 and packed-FP4
        # operands (float32 gran-32 scales are packed internally).
        impl = getattr(
            importlib.import_module("deep_gemm"),
            "ppu0017_m_grouped_fp8_fp4_gemm_nt_masked",
            None,
        )
        if not callable(impl):
            return _missing()
        a, b, bias, d, masked_m, expected_m = args[:6]
        if bias is not None and bias.numel() > 0:
            raise RuntimeError(
                "PPU 1.7 unified DeepGEMM fp4 masked GEMM has no bias epilogue."
            )
        a, b = _ppu17_unified_fp4_operands(a, b)
        kwargs.setdefault("disable_ue8m0_cast", False)
        return impl(a, b, d, masked_m, expected_m, **kwargs)
    if _fp4_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _fp4_grouped_masked_impl(*args, **kwargs)


def bf16_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _bf16_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _bf16_grouped_masked_impl(*args, **kwargs)


def m_grouped_fp8_fp4_gemm_nt_nopad(*args, **kwargs):
    """Grouped GEMM with FP8 per-token activations and W4A8-MXFP4 weights.

    lhs is ``(a_fp8, a_scales)`` with per-token FP8 scales [M, 1]; rhs is
    ``(packed_weight, preprocessed_scales)`` as returned by
    `preprocess_weights_and_scales(W4A8_MXFP4_MMA, ...)`. Pass the returned
    weight inverse scale as the ``inv_scale`` argument; the kernel applies it
    to the activation row scales, so they must stay plain ``amax / 448``.
    """
    _lazy_init()
    if _fp8_fp4_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _fp8_fp4_grouped_nopad_impl(*args, **kwargs)


def _fp8_fp4_fused_impl() -> Callable[..., Any] | None:
    """Resolve the fused FP8-activation grouped GEMM for the installed build."""
    _lazy_init()
    if is_ppu_17():
        # PPU 1.7 always takes the API-table entry: on the unified line the
        # table holds the ppu0017_* renamed fused signature, while the plain
        # module attribute is the legacy-arch-only generic entry.
        modern_impl = _deep_gemm_apis.get("m_grouped_fp8_fp4_gemm_nt_fused")
        if callable(modern_impl):
            return modern_impl
        return None
    if _fp8_fp4_grouped_fused_impl is not None:
        return _fp8_fp4_grouped_fused_impl
    return None


def m_grouped_fp8_fp4_gemm_nt_fused(*args, **kwargs):
    impl = _fp8_fp4_fused_impl()
    if impl is None:
        return _missing(*args, **kwargs)
    return impl(*args, **kwargs)


def fp8_fp4_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if is_ppu_17():
        # PPU 1.7 takes the API-table entry, which on the unified line holds
        # the ppu0017_* renamed masked signature (same positional contract:
        # (a, b, d, masked_m, expected_m, **kwargs)); the generic module
        # attribute is legacy-arch only there.
        modern_impl = _deep_gemm_apis.get("m_grouped_fp8_fp4_gemm_nt_masked")
        if callable(modern_impl):
            return modern_impl(*args, **kwargs)
        return _missing(*args, **kwargs)
    if _fp8_fp4_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _fp8_fp4_grouped_masked_impl(*args, **kwargs)


def get_preprocess_mode() -> Any:
    """Return DeepGEMM's `PreprocessMode` enum."""
    _lazy_init()
    if _preprocess_weights_and_scales_impl is None:
        return _missing()
    return importlib.import_module("deep_gemm").PreprocessMode


def preprocess_weights_and_scales(*args, **kwargs):
    """Preprocess packed W4 weights and raw group scales for DeepGEMM W4 GEMMs.

    For ``PreprocessMode.W4A8_MXFP4_MMA`` returns
    ``(weight, adjusted_scales, weight_inv_scale)``; the inverse scale must
    be applied exactly once per GEMM, preferably as that GEMM's ``inv_scale``
    argument (folding it into the activation row scales is the equivalent
    alternative).
    """
    _lazy_init()
    if _preprocess_weights_and_scales_impl is None:
        return _missing(*args, **kwargs)
    return _preprocess_weights_and_scales_impl(*args, **kwargs)


def m_grouped_w4a16_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if _w4a16_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _w4a16_grouped_nopad_impl(*args, **kwargs)


def m_grouped_w4a16_gemm_nt_fused(*args, **kwargs):
    _lazy_init()
    if _w4a16_grouped_fused_impl is None:
        return _missing(*args, **kwargs)
    return _w4a16_grouped_fused_impl(*args, **kwargs)


def w4a16_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _w4a16_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _w4a16_grouped_masked_impl(*args, **kwargs)


def transform_sf_into_required_layout(*args, **kwargs):
    _lazy_init()
    if _transform_sf_into_required_layout_impl is None:
        return _missing(*args, **kwargs)
    return _transform_sf_into_required_layout_impl(*args, **kwargs)


def moe_align_block_size(*args, **kwargs):
    _lazy_init()
    if _moe_align_block_size_impl is None:
        return _missing(*args, **kwargs)
    return _moe_align_block_size_impl(*args, **kwargs)


def has_fused_act_quant() -> bool:
    """Whether DeepGEMM exposes the fused activation(+quant) kernels.

    Older DeepGEMM builds only ship the activation inside the GEMM epilogue and
    therefore lack the standalone `activation_and_mul` entry point.
    """
    _lazy_init()
    return _activation_and_mul_impl is not None and _quant_mode_impl is not None


def has_fused_moe() -> bool:
    """Whether DeepGEMM exposes the PPU1.7 double-fused MoE entry points.

    `moe_align_block_size` produces the route/block metadata,
    `m_grouped_fp8_fp4_gemm_nt_fused` consumes it (gather-read GEMM), and
    `activation_and_mul(route_ids=...)` skips the invalid routes in place.
    """
    _lazy_init()
    return (
        _moe_align_block_size_impl is not None
        and _fp8_fp4_fused_impl() is not None
        and _activation_mode_impl is not None
        and _quant_mode_impl is not None
        and _activation_and_mul_impl is not None
        and "route_ids" in (_activation_and_mul_impl.__doc__ or "")
    )


def has_masked_fused_act_quant() -> bool:
    """Whether DeepGEMM can run activation(+quant) straight from a masked MoE
    buffer, i.e. `activation_and_mul_masked(..., masked_m, ...)` with per-row
    expert token counts.
    """
    _lazy_init()
    return (
        _activation_and_mul_masked_impl is not None
        and _activation_and_mul_impl is not None
        and _activation_mode_impl is not None
        and _quant_mode_impl is not None
    )


def has_int8_mqa_logits() -> bool:
    """Whether DeepGEMM exports both dense and paged INT8 MQA logits kernels."""
    _lazy_init()
    return _int8_mqa_logits_impl is not None and _int8_paged_mqa_logits_impl is not None


def get_activation_mode() -> Any:
    """Return DeepGEMM's current `ActivationMode` enum."""
    _lazy_init()
    if _activation_mode_impl is None:
        return _missing()
    return _activation_mode_impl


def get_quant_mode() -> Any:
    """Return DeepGEMM's current `QuantMode` enum."""
    _lazy_init()
    if _quant_mode_impl is None:
        return _missing()
    return _quant_mode_impl


def activation_and_mul(*args, **kwargs):
    """Fused `activation(gate) * up` with the `QuantMode` epilogue.

    Signature: `activation_and_mul(activation_mode, quant_mode, input, *,
    swiglu_limit=None, beta=None, linear_beta=None, weight_inv_scale=1.0,
    reorder_scale=None, route_ids=None)`.

    `weight_inv_scale` only shifts the `FP8_CHANNEL` row scales. Prefer the
    consuming W4A8 GEMM's ``inv_scale`` instead, so the activation scales stay
    plain per-token ``amax / 448`` and the shift is applied exactly once.
    """
    _lazy_init()
    if _activation_and_mul_impl is None:
        return _missing(*args, **kwargs)
    return _activation_and_mul_impl(*args, **kwargs)


def activation_and_mul_masked(*args, **kwargs):
    """Dense-layout activation on `[E, T, 2*N]` that only visits valid rows.

    `masked_m` is a contiguous int32 `[E]` device tensor with the per-expert
    token count; rows `>= masked_m[e]` are never written, so they must be
    treated as garbage by the caller (the masked GEMMs never read them).
    """
    _lazy_init()
    if _activation_and_mul_masked_impl is None:
        return _missing(*args, **kwargs)
    return _activation_and_mul_masked_impl(*args, **kwargs)


def fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
    *,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """Compute M890 FP8 DSA logits with FP32 weights and output.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N])
            with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.
        clean_logits: Must be False; invalid output columns are unspecified.
        max_seqlen_k: Positive query-window capacity enables relative columns.
            Zero retains global columns for legacy callers.

    Returns:
        FP32 [M, max_seqlen_k] in compressed mode, otherwise [M, N].
    """
    _lazy_init()
    if _fp8_mqa_logits_impl is None:
        return _missing()
    return _fp8_mqa_logits_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=clean_logits,
        max_seqlen_k=max_seqlen_k,
    )


def int8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
    *,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """Compute INT8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.int8` by caller.
        kv: Tuple `(k_int8, k_scales)` where `k_int8` has shape [N, D] with
            dtype `torch.int8` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: [M, H], BF16 or FP32, with Q scales already folded in.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.
        clean_logits: Must be False; invalid output columns are unspecified.
        max_seqlen_k: Positive query-window capacity enables relative columns.
            Zero retains global columns for legacy callers.

    Returns:
        [M, max_seqlen_k] in compressed mode, otherwise [M, N]. Output dtype
        follows weights (BF16 or FP32). Supported only on Zhenwu 810E.
    """
    _lazy_init()
    if _int8_mqa_logits_impl is None:
        return _missing()
    return _int8_mqa_logits_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=clean_logits,
        max_seqlen_k=max_seqlen_k,
    )


def fp8_fp4_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
    logits_dtype: torch.dtype | None = None,
    *,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Weighted MXFP4 API at DeepGEMM-for-sail 4869f1e3344a.

    Returns BF16 logits with columns relative to each query's K start.
    ``max_seqlen_k`` is a positive host-known bound in compressed KV-position
    units, covering every query's valid window. Weights must already be BF16;
    preserve caller-owned padded row views without casting or repacking.
    Legacy FP8 uses ``fp8_mqa_logits`` instead. The retained compatibility
    arguments must not request cleaning or an unsupported output dtype.
    """
    if clean_logits or logits_dtype not in (None, torch.bfloat16):
        raise ValueError("SAIL weighted MXFP4 emits BF16 logits with unfilled tails")
    if weights.dtype != torch.bfloat16:
        raise TypeError("SAIL weighted MXFP4 requires BF16 weights from the producer")
    if max_seqlen_k <= 0:
        raise ValueError("SAIL weighted MXFP4 requires positive max_seqlen_k")
    _lazy_init()
    if _fp8_fp4_mqa_logits_impl is None:
        return _missing()
    return _fp8_fp4_mqa_logits_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        max_seqlen_k=max_seqlen_k,
    )


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_size: int,
    num_sms: int,
    metadata_extra: tuple[int, int, int, torch.dtype],
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build opaque SAIL scheduling metadata for paged MQA logits.

    Args:
        context_lens: Tensor of shape [B, next_n], dtype int32; effective context
            length per query row. DeepGEMM requires the 2-D form here and checks
            ``next_n == metadata_extra[0]``. Weighted DSA flattens it to
            contiguous [Q,1] rows with ``metadata_extra=(1,H,logical_D,qk_dtype)``.
        block_size: KV-cache block size in tokens (e.g., 64).
        num_sms: Number of SMs available. Use the current PPU SM count,
            matching compute.
        metadata_extra: ``(next_n, num_heads, logical head_dim, qk_dtype)`` tile
            hint. Mandatory for every paged DSA/AVG metadata call on PPU:
            DeepGEMM rejects a missing hint rather than fall back to a possibly
            much slower schedule. Forwarded by keyword because the DeepGEMM
            entry's fourth positional parameter is `indices`.
        indices: Request ownership ids [Q] for the weighted MXFP4 path;
            legacy FP8/INT8 omit them.

    Returns:
        Backend-specific tensor consumed by `fp8_paged_mqa_logits` to
        schedule work across SMs.
    """
    _lazy_init()
    if _get_paged_mqa_logits_metadata_impl is None:
        return _missing()
    kwargs = {}
    if indices is not None:
        kwargs["indices"] = indices
    return _get_paged_mqa_logits_metadata_impl(
        context_lens,
        block_size,
        num_sms,
        metadata_extra=metadata_extra,
        **kwargs,
    )


def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute M890 FP8 paged DSA logits with FP32 weights/output.

    Q is [Q,1,H,D], weights [Q,H], contiguous int32 context_lens [Q,1],
    and block_tables has one int32 row per query. The byte-view KV cache
    [pages,P,1,D+4] stores all values then all FP32 scales within each page,
    with optional padding between pages. It is not interleaved per token.
    max_model_len bounds every context length in KV-position units.
    clean_logits must be False; top-k must mask unspecified tails.
    Return FP32 [Q,max_model_len].
    """
    _lazy_init()
    if _fp8_paged_mqa_logits_impl is None:
        return _missing()
    return _fp8_paged_mqa_logits_impl(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
    )


def int8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute 810E INT8 paged DSA logits; output dtype follows weights.

    q_fp8 and kv_cache_fp8 retain their legacy names but contain true INT8.
    Q is [Q,1,H,D], weights [Q,H] (BF16 or FP32, including Q scales),
    contiguous int32 context_lens [Q,1], and one block-table row per query.
    Each KV page stores an INT8 value plane then an FP32 scale plane.
    Return [Q,max_model_len], where max_model_len bounds every context in
    KV-position units. clean_logits must be False; tails need top-k masking.
    """
    _lazy_init()
    if _int8_paged_mqa_logits_impl is None:
        return _missing()
    return _int8_paged_mqa_logits_impl(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
    )


def fp8_fp4_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
    logits_dtype: torch.dtype | None = None,
    *,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Weighted MXFP4 paged logits, BF16 [Q, max_model_len].

    Q/scales/context/table are per-query with next_n=1. ``indices`` contains
    real request ownership, shared with metadata generation, including MTP.
    See DeepGEMM-for-sail 4869f1e3344a docs/api/indexer.md.
    """
    if clean_logits or logits_dtype not in (None, torch.bfloat16):
        raise ValueError("SAIL weighted MXFP4 emits BF16 logits with unfilled tails")
    if weights.dtype != torch.bfloat16:
        raise TypeError("SAIL weighted MXFP4 requires BF16 weights from the producer")
    _lazy_init()
    if _fp8_fp4_paged_mqa_logits_impl is None:
        return _missing()
    return _fp8_fp4_paged_mqa_logits_impl(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        indices=indices,
    )


# MXFP4 average-MQA geometry dictated by DeepGEMM's `fp4_paged_mqa_logits`.
# Only what `metadata_extra` needs lives here; the packed row layout is described
# by `vllm_sail.models.qwen4_exp.ops.mxfp4`.
FP4_AVG_NUM_HEADS = 4
# The M890 MXFP4 AVG kernels support eight heads when logits use BF16.
FP4_AVG_NUM_HEADS_SUPPORTED = (4, 8)
FP4_AVG_LOGICAL_HEAD_DIM = 128
# On M890 `torch.int8` denotes packed MXFP4, not integer arithmetic; DeepGEMM
# reads it together with the device arch and rejects `torch.uint8` /
# `torch.float4_e2m1fn_x2` here.
FP4_AVG_QK_DTYPE = torch.int8


def fp4_avg_metadata_extra(
    next_n: int, num_heads: int = FP4_AVG_NUM_HEADS
) -> tuple[int, int, int, torch.dtype]:
    """`metadata_extra` for `get_paged_mqa_logits_metadata` on the FP4 AVG path.

    DeepGEMM sizes the FP4 paged AVG schedule buffer from
    ``(next_n, num_heads, logical head_dim, qk_dtype)`` and rejects any other
    combination at launch. Use the scored query's head count to size the
    schedule. The head
    dimension is the logical one: DeepGEMM halves it internally for MXFP4, so
    passing the packed 64 would ask for a D32 tile, which it rejects.
    """
    if num_heads not in FP4_AVG_NUM_HEADS_SUPPORTED:
        raise ValueError(
            f"FP4 average MQA supports {FP4_AVG_NUM_HEADS_SUPPORTED} heads, "
            f"got {num_heads}"
        )
    return (
        next_n,
        num_heads,
        FP4_AVG_LOGICAL_HEAD_DIM,
        FP4_AVG_QK_DTYPE,
    )


def has_fp4_mqa_avg_logits() -> bool:
    """Whether DeepGEMM exposes the non-paged MXFP4 average MQA logits kernel.

    Available on DeepGEMM main, so the QSA prefill scorer can rely on it.
    """
    _lazy_init()
    return _fp4_mqa_avg_logits_impl is not None


def has_fp4_paged_mqa_avg_logits() -> bool:
    """Whether DeepGEMM exposes the paged MXFP4 average MQA logits kernel.

    DeepGEMM main rejects paged FP4 avg outright (`avg variant supports fp8
    only`); the entry point only exists in the PR that lifts that check. The QSA
    decode scorer keeps no bf16 fallback, so callers must fail loudly with this
    probe rather than degrade to a layout the kernels cannot read.
    """
    _lazy_init()
    return _fp4_paged_mqa_avg_logits_impl is not None


def fp4_mqa_avg_logits(
    q: tuple[torch.Tensor, torch.Tensor],
    kv: tuple[torch.Tensor, torch.Tensor],
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    q_scale: torch.Tensor | None = None,
    logits_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Score contiguous MXFP4 keys with the average MQA logits kernel.

    Average mode computes ``sum_h(relu(q_h . k)) * k_scale / sqrt(128)`` with
    unity head weights, so unlike `fp8_fp4_mqa_logits` there is no `weights`
    argument and `num_heads` must be in `FP4_AVG_NUM_HEADS_SUPPORTED`.
    Eight heads require BF16 logits. Normalization
    uses the logical head dimension (128), not the packed one.

    Args:
        q: Tuple ``(q_values, q_sf)`` where `q_values` is `[M, H, 64]` int8
            holding two E2M1 values per byte and `q_sf` is `[M, H]` int32
            holding the packed UE8M0 block scales, with H in (4, 8).
        kv: Tuple ``(k_values, k_sf)`` where `k_values` is `[N, 64]` int8 and
            `k_sf` is `[N]` int32.
        cu_seqlen_ks: Inclusive start of the valid K range per query row, shape
            `[M]`, dtype int32.
        cu_seqlen_ke: Exclusive end of the valid K range per query row, shape
            `[M]`, dtype int32.
        max_seqlen_k: Width of the compressed logits output, and a mandatory
            DeepGEMM argument on the FP4 average path -- it has no default. Must
            be a real upper bound on ``cu_seqlen_ke - cu_seqlen_ks``, which keeps
            the transient buffer proportional to each request's own context
            instead of the whole packed key space.
        q_scale: Optional scalar or per-Q-row multiplier applied after the head
            reduction.
        logits_dtype: Output dtype. Defaults to `torch.float32` because the
            DeepGEMM FP4 entries default to `torch.bfloat16`.

    Returns:
        Logits of shape `[M, max_seqlen_k]`, dtype `logits_dtype`, compacted
        relative to `cu_seqlen_ks`. Entries outside a row's valid range are left
        undefined rather than masked, so the caller has to keep them out of the
        selection itself: the QSA select passes the per-row valid block count to
        `persistent_topk` instead of pre-masking the row.
    """
    _lazy_init()
    if _fp4_mqa_avg_logits_impl is None:
        return _missing()
    if logits_dtype is None:
        logits_dtype = torch.float32
    kwargs = {} if q_scale is None else {"q_scale": q_scale}
    return _fp4_mqa_avg_logits_impl(
        q,
        kv,
        cu_seqlen_ks,
        cu_seqlen_ke,
        max_seqlen_k=max_seqlen_k,
        logits_dtype=logits_dtype,
        **kwargs,
    )


def fp4_paged_mqa_avg_logits(
    q: tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_context_len: int,
    logits_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Score a paged MXFP4 key cache with the average MQA logits kernel.

    Args:
        q: Tuple ``(q_values, q_sf)`` where `q_values` is `[B, next_n, H, 64]`
            int8 and `q_sf` is `[B, next_n, H]` int32, with H in (4, 8).
            `next_n` must be in `[1, 6]`.
        kv_cache: Paged cache of shape `[num_blocks, page_kv, 1, 68]`, dtype
            `torch.uint8`. Each page is planar: all `page_kv` rows of 64 packed
            value bytes first, then `page_kv` rows of 4 UE8M0 scale bytes. The
            kernel reads scales from `storage_offset + page_kv * head_dim`, so an
            interleaved per-row layout is silently misread.
            `page_kv` is a whole framework block of the QSA compressed cache and
            must be a multiple of 64, which is DeepGEMM's KV compute tile. That
            cache arrives as one strided slice of the combined hybrid KV block, so
            `stride(0)` is the block pitch and spans the other caches sharing it
            -- which is exactly the page pitch the kernel wants, letting the cache
            be scored in place rather than re-paged into a contiguous copy.
        context_lens: Effective context length per Q row, shape `[B, next_n]`,
            dtype int32. The 2-D form is what selects average mode. Logits
            outside a row's valid window are left undefined rather than masked,
            so the caller has to keep them out of the selection itself: the QSA
            select passes the per-row valid block count to DeepSelect's ``end``
            instead of pre-masking the row.
        block_tables: Logical-to-physical page map, shape `[B, max_blocks]`,
            dtype int32. One framework block is one page, so these are the
            framework block ids vLLM already maintains -- do not expand them.
        schedule_metadata: From `get_paged_mqa_logits_metadata` built with
            `metadata_extra=fp4_avg_metadata_extra(next_n, num_heads)`.
            DeepGEMM asserts its
            size matches `get_num_sms() * tb_per_cu` at launch.
        max_context_len: Maximum sequence length used to size the logits output.
        logits_dtype: Output dtype. Defaults to `torch.float32` because the
            DeepGEMM FP4 entries default to `torch.bfloat16`.

    Returns:
        Logits of shape `[B * next_n, max_context_len]`, dtype `logits_dtype`,
        indexed by absolute KV position.
    """
    _lazy_init()
    if _fp4_paged_mqa_avg_logits_impl is None:
        return _missing()
    if logits_dtype is None:
        logits_dtype = torch.float32
    return _fp4_paged_mqa_avg_logits_impl(
        q,
        kv_cache,
        context_lens,
        block_tables,
        schedule_metadata,
        max_context_len,
        logits_dtype=logits_dtype,
    )


def tf32_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_split: int,
) -> torch.Tensor:
    """
    Perform the following computation:
        out = x.float() @ fn.T
        sqrsum = x.float().square().sum(-1)

    See the caller function for shape requirement
    """
    _lazy_init()
    if _tf32_hc_prenorm_gemm_impl is None:
        return _missing()
    return _tf32_hc_prenorm_gemm_impl(
        x,
        fn,
        out,
        sqrsum,
        num_split,
    )


def get_compile_mode(*args, **kwargs):
    _lazy_init()
    if _get_compile_mode_impl is None:
        # Optional JIT tuning knob: the PPU deep_gemm 2.6.2 build does not
        # expose it, and warmup only uses it to force mode 1 around its
        # shape sweep, so its absence must not abort warmup. PPU 1.0/1.5
        # keep the original missing-symbol behaviour.
        if is_ppu_17():
            return None
        return _missing(*args, **kwargs)
    return _get_compile_mode_impl(*args, **kwargs)


def set_compile_mode(*args, **kwargs):
    _lazy_init()
    if _set_compile_mode_impl is None:
        if is_ppu_17():
            return None
        return _missing(*args, **kwargs)
    return _set_compile_mode_impl(*args, **kwargs)


def _ceil_to_ue8m0(x: torch.Tensor):
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def _align(x: int, y: int) -> int:
    return cdiv(x, y) * y


# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/v2.1.1/csrc/utils/math.hpp#L19
def get_tma_aligned_size(x: int, element_size: int) -> int:
    return _align(x, 16 // element_size)


DEFAULT_BLOCK_SIZE = [128, 128]


# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/dd6ed14acbc7445dcef224248a77ab4d22b5f240/deep_gemm/utils/math.py#L38
@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: list[int] = DEFAULT_BLOCK_SIZE, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = current_platform.fp8_dtype()
    assert x.dim() == 2
    m, n = x.shape
    block_m, block_n = block_size
    x_padded = torch.zeros(
        (_align(m, block_m), _align(n, block_n)), dtype=x.dtype, device=x.device
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, block_m, x_padded.size(1) // block_n, block_n)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    _, fp8_max = get_fp8_min_max()
    sf = x_amax / fp8_max
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(fp8_dtype)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(
        x_view.size(0), x_view.size(2)
    )


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    """Return a global difference metric for unit tests.

    DeepGEMM kernels on Blackwell/B200 currently exhibit noticeable per-element
    error, causing `torch.testing.assert_close` to fail.  Instead of checking
    every element, we compute a cosine-style similarity over the whole tensor
    and report `1 - sim`.  Once kernel accuracy improves this helper can be
    removed.
    """

    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def should_use_deepgemm_for_fp8_linear(
    output_dtype: torch.dtype,
    weight_shape: tuple[int, int],
    supports_deep_gemm: bool | None = None,
    *,
    block_quant: bool = True,
):
    if (
        ppu_envs.VLLM_SAIL_DENSE_BACKEND
        and ppu_envs.VLLM_SAIL_DENSE_BACKEND != "deepgemm"
    ):
        return False

    if supports_deep_gemm is None:
        supports_deep_gemm = is_deep_gemm_supported()

    # Channel/tensor scales do not partition K, so channelwise GEMM carries
    # no shape constraints; blockwise FP8 keeps the 128-element K blocks and
    # the N multiple.
    # NOTE: Also synchronized with test_w8a8_block_fp8_deep_gemm_matmul
    # test inside kernels/quantization/test_block_fp8.py
    N_MULTIPLE = 64
    K_MULTIPLE = 128

    supports_shape = not block_quant or (
        weight_shape[0] % N_MULTIPLE == 0 and weight_shape[1] % K_MULTIPLE == 0
    )
    return supports_deep_gemm and output_dtype == torch.bfloat16 and supports_shape


@functools.cache
def _is_ppu_15() -> bool:
    return current_platform.is_ppu() and current_platform.is_device_capability((8, 9))


@torch.compiler.assume_constant_result
def is_ppu_15() -> bool:
    """Return `True` on PPU 1.5 (890p), which reports capability (8, 9)."""
    return _is_ppu_15()


# Process-level invariants for the BF16 dense dispatch, resolved once at
# import time. should_use_deepgemm_for_bf16_linear() runs inside the
# torch.compile fullgraph capture of the model forward: has_deep_gemm()
# performs a trial importlib.import_module(), which Dynamo refuses to trace
# (importlib is a skip directory), and a cold capability probe is equally
# untraceable. A first evaluation inside the capture region therefore aborts
# serving with "Attempted to call function marked as skipped".
# Plain bool constants keep the traced predicate free of graph breaks; both
# probes fail closed so an early import (platform not yet PPU-aware, no
# device) only disables the DeepGEMM path, never breaks eager execution.
try:
    _BF16_DENSE_DEEPGEMM_AVAILABLE = bool(current_platform.is_ppu() and has_deep_gemm())
except Exception:
    _BF16_DENSE_DEEPGEMM_AVAILABLE = False

try:
    _BF16_DENSE_ANY_N = bool(current_platform.has_device_capability((8, 9)))
except Exception:
    _BF16_DENSE_ANY_N = False


@functools.cache
def is_ppu_17() -> bool:
    """Return `True` on PPU 1.7 (V900), which reports capability (9, 0).

    Exact match: NVIDIA SM90 and the other PPU generations must not hit the
    1.7-only branches.
    """
    return current_platform.is_ppu() and current_platform.is_device_capability((9, 0))


@functools.cache
def dg_has_renamed_entries() -> bool:
    """Whether the installed DeepGEMM is the renamed/unified PPU 1.7 line.

    The unified line moves the V900 entries behind ``ppu0017_*`` names and
    narrows the conflicting generic names (``fp8_gemm_nt``, the grouped
    masked/fused/nopad entries) to the legacy architectures. The older 2.6
    line exposes V900 under the generic names and has no ``ppu0017_*``
    symbols, so probing one renamed entry distinguishes the two lines.
    """
    if not has_deep_gemm():
        return False
    _dg = importlib.import_module("deep_gemm")
    return callable(getattr(_dg, "ppu0017_fp8_gemm_nt", None))


def bf16_dense_deepgemm_enabled() -> bool:
    """Whether unquantized BF16 dense GEMMs should run on DeepGEMM.

    An explicit `VLLM_SAIL_DENSE_BF16_DEEPGEMM` / `VLLM_SAIL_DENSE_BACKEND`
    always wins. When unset, PPU 1.7 (capability 9.0) defaults to enabled:
    ``F.linear`` there lands on the vendor runtime-compiled BF16 GEMM whose
    fused-bias kernel faults on device (``Invalid instruction``), while the
    DeepGEMM BF16 NT kernel is numerically equivalent. PPU 1.0/1.5 keep the
    original explicit-switch-only semantics.
    """
    if not is_ppu_17():
        # PPU 1.0/1.5 keep the pre-existing semantics verbatim: only the
        # explicit VLLM_SAIL_DENSE_BF16_DEEPGEMM switch decides.
        return ppu_envs.VLLM_SAIL_DENSE_BF16_DEEPGEMM
    dense_backend = ppu_envs.VLLM_SAIL_DENSE_BACKEND
    if dense_backend and dense_backend != "deepgemm":
        return False
    if ppu_envs.is_set("VLLM_SAIL_DENSE_BF16_DEEPGEMM"):
        return ppu_envs.VLLM_SAIL_DENSE_BF16_DEEPGEMM
    return True


def bf16_dense_deepgemm_available() -> bool:
    """Platform + API half of the BF16 dense DeepGEMM gate."""
    if not bf16_dense_deepgemm_enabled():
        return False
    if not (current_platform.is_ppu() and has_deep_gemm()):
        return False
    if is_ppu_15():
        return True
    if not is_ppu_17():
        return False
    return is_deep_gemm_supported() and has_deep_gemm_api("bf16_gemm_nt")


def bf16_dense_deepgemm_weight_ok(weight: torch.Tensor) -> bool:
    """Layout/shape half of the gate, shared by dispatch and warmup."""
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    if weight.shape[0] <= 0 or weight.shape[1] <= 0:
        return False
    if not (weight.is_cuda and weight.is_contiguous()):
        return False
    if is_ppu_15():
        # The 1.5 NT kernel tiles N in pairs and rejects an odd N at JIT time
        # (``BF16 dense GEMM requires even N``), N == 1 included.
        return weight.shape[0] % 2 == 0
    # 1.7 accepts arbitrary M/N/K (verified down to K=4 and odd N), so no
    # extra alignment is imposed.
    return True


# V900 (PPU 1.7) half of the same dispatch, under the same import-time
# discipline: the generation check, the env-switch priority and the DeepGEMM
# symbol-presence probe are all resolved once here, so the traced predicate
# below only reads plain bools and tensor attributes. Fail closed like the
# probes above: an early import only disables the V900 DeepGEMM path.
try:
    _IS_PPU_17 = bool(
        current_platform.is_ppu() and current_platform.is_device_capability((9, 0))
    )
except Exception:
    _IS_PPU_17 = False

try:
    _BF16_DENSE_V900_ENABLED = bool(
        _IS_PPU_17
        and (
            not ppu_envs.VLLM_SAIL_DENSE_BACKEND
            or ppu_envs.VLLM_SAIL_DENSE_BACKEND == "deepgemm"
        )
        and (
            ppu_envs.VLLM_SAIL_DENSE_BF16_DEEPGEMM
            if ppu_envs.is_set("VLLM_SAIL_DENSE_BF16_DEEPGEMM")
            else True
        )
    )
except Exception:
    _BF16_DENSE_V900_ENABLED = False

try:
    _BF16_DENSE_V900_AVAILABLE = bool(
        _BF16_DENSE_V900_ENABLED
        and _BF16_DENSE_DEEPGEMM_AVAILABLE
        and is_deep_gemm_supported()
        and has_deep_gemm_api("bf16_gemm_nt")
    )
except Exception:
    _BF16_DENSE_V900_AVAILABLE = False


def should_use_deepgemm_for_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Decide whether an unquantized BF16 dense GEMM should run on DeepGEMM.

    Non-V900 chips keep the existing gate: requires
    `VLLM_SAIL_DENSE_BF16_DEEPGEMM` (explicit opt-in on 810E;
    default-on on M890+); DeepGEMM dense
    GEMM only supports K-major (nt) operands, so both A `[..., K]` and
    B `[N, K]` must be contiguous BF16.  When *bias* is present the caller
    must fall back to acblas (``F.linear``) to avoid the extra elementwise
    add overhead.  Otherwise (no bias) callers can use DeepGEMM when all
    conditions are satisfied.

    N constraints follow DeepGEMM-for-sail `bf16_gemm_nt`: 890P+ runs any
    N (odd N and an optimized N=1 path); otherwise -- and on 810E -- N must
    be even, with the sole exception of the N=1 GEMV path (K % 8 == 0,
    16-byte-aligned operands). Anything else falls back to acblas instead of
    failing inside the JIT kernel.

    V900 defaults to enabled (an explicit `VLLM_SAIL_DENSE_BF16_DEEPGEMM` /
    `VLLM_SAIL_DENSE_BACKEND` still wins) and accepts any N. There ``bias``
    is accepted and added after the GEMM by :func:`bf16_dense_linear`: the
    kernel has no bias epilogue, and the fused-bias variant of the vendor
    runtime-compiled GEMM is exactly the kernel that faults on V900, so a
    bias must not force the acblas fallback. The generation check, the
    switch priority and the DeepGEMM symbol presence are resolved once at
    import time (_IS_PPU_17 / _BF16_DENSE_V900_ENABLED /
    _BF16_DENSE_V900_AVAILABLE), mirroring the non-V900 constants.

    Compile-safe by construction: apart from the lazy env read in the
    non-V900 branch, every check reads either a module-level constant
    resolved at import time or plain tensor attributes, so fullgraph capture
    never traces importlib or NVML probes. The odd-N alignment branch is dead
    code under fullgraph on M890+ (_BF16_DENSE_ANY_N is True); data_ptr()
    arithmetic is untraceable, so chips without any-N support must stay eager
    for odd-N GEMV.
    """
    if not _IS_PPU_17:
        # Non-V900 chips: the existing gate, verbatim (bias forces acblas,
        # explicit switch, import-time availability, N rules, contiguous
        # BF16 operands).
        if bias is not None:
            return False

        if not ppu_envs.VLLM_SAIL_DENSE_BF16_DEEPGEMM:
            return False

        if not _BF16_DENSE_DEEPGEMM_AVAILABLE:
            return False

        if weight.dim() != 2:
            return False

        # 890P+ runs any N; everything else needs even N, or the N=1 GEMV path
        # (K % 8 == 0, 16-byte-aligned x/w).
        n, k = weight.shape
        if n % 2 != 0 and not _BF16_DENSE_ANY_N:
            if n != 1 or k % 8 != 0:
                return False
            if x.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
                return False

        return (
            x.is_cuda
            and weight.is_cuda
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.is_contiguous()
            and weight.is_contiguous()
        )

    # V900: default-on with the env priority frozen at import time, bias
    # allowed (added after the GEMM), any N. Only import-time bools and plain
    # tensor attributes below, so this branch is compile-safe like the one
    # above. Layout half mirrors bf16_dense_deepgemm_weight_ok (the eager
    # helper shared with warmup); the 1.5 even-N rule does not apply here.
    if not _BF16_DENSE_V900_AVAILABLE:
        return False
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    if weight.shape[0] <= 0 or weight.shape[1] <= 0:
        return False
    if not (weight.is_cuda and weight.is_contiguous()):
        return False
    return (
        x.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.dim() >= 1
        and x.shape[-1] == weight.shape[1]
        and x.is_contiguous()
    )


# The TMA descriptors built by the DeepGEMM JIT require 16-byte-aligned
# global addresses; an unaligned operand makes
# ``lazy_cuTensorMapEncodeTiled`` fail with a driver error that PPU surfaces
# as 999 HGGC_ERROR_UNKNOWN. Contiguous views into stacked pixel data can
# start at an odd-element offset, so a fresh (allocator-aligned) copy is
# taken when the base address is misaligned.
_TMA_ADDR_ALIGNMENT_BYTES = 16


def _tma_aligned(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.data_ptr() % _TMA_ADDR_ALIGNMENT_BYTES == 0:
        return tensor
    return tensor.clone()


def bf16_dense_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16 dense linear via DeepGEMM (K-major operands only).

    Callers must check `should_use_deepgemm_for_bf16_linear` first. Operands
    whose base address is not TMA-aligned are copied, not rejected.
    """
    original_shape = x.shape
    x_2d = x.reshape(-1, original_shape[-1])
    m = x_2d.shape[0]
    n = weight.shape[0]
    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if is_ppu_17():
        if m != 0:
            bf16_gemm_nt(_tma_aligned(x_2d), _tma_aligned(weight), output)
    else:
        # PPU 1.0/1.5 keep the original call verbatim.
        bf16_gemm_nt(x_2d, weight, output)
    if bias is not None:
        output = output + bias
    return output.view(*original_shape[:-1], n)


def fp8_mqa_logits_torch(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging (CUDA fallback).

    This is a pure PyTorch fallback for CUDA when DeepGEMM is not available.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    kv_fp8, scale = kv
    seq_len_kv = kv_fp8.shape[0]
    k = kv_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)

    mask_lo = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    logits = logits.masked_fill(~mask, float("-inf"))

    return logits


def fp8_paged_mqa_logits_torch(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Compute FP8 MQA logits using paged KV-cache (CUDA fallback).

    This is a pure PyTorch fallback for CUDA when DeepGEMM is not available.
    Handles head_dim = 132 (128 + 4 for RoPE).

    Args:
        q: Query tensor of shape [B, next_n, H, D].
        kv_cache: Paged KV-cache in packed FP8+scale layout with shape
            [num_blocks, block_size, 1, D+4], dtype `torch.uint8`. The last
            4 bytes per (block,pos) store the `float` dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B], dtype int32; effective context length
            for each batch element.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        max_model_len: Maximum sequence length used to size the logits output.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    fp8_dtype = current_platform.fp8_dtype()
    batch_size, next_n, heads, dim = q.size()
    kv_cache, scale = kv_cache[..., :dim], kv_cache[..., dim:]
    scale = scale.contiguous().view(torch.float)
    q = q.float()
    kv_cache = kv_cache.view(fp8_dtype).float() * scale
    num_blocks, block_size, _, dim = kv_cache.size()
    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    for i in range(batch_size):
        context_len = context_lens[i].item()
        q_offsets = torch.arange(context_len - next_n, context_len, device=q.device)
        weight_slice = (
            weights[i * next_n : (i + 1) * next_n, :].transpose(0, 1).contiguous()
        )
        for block_idx in range(cdiv(context_len, block_size)):
            block_id = block_tables[i][block_idx]
            qx, kx = q[i], kv_cache[block_id]
            k_offsets = torch.arange(
                block_idx * block_size, (block_idx + 1) * block_size, device=q.device
            )
            mask = (k_offsets[None, :] < context_len) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            s = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            logits[
                i * next_n : (i + 1) * next_n,
                block_idx * block_size : (block_idx + 1) * block_size,
            ] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float("-inf"))
    return logits


def has_mega_mhc() -> bool:
    """Return `True` if the installed DeepGEMM exposes the Mega mHC kernel."""
    _lazy_init()
    return _mega_mhc_impl is not None


def mega_mhc(*args: Any, **kwargs: Any) -> None:
    """Run the PPU DeepGEMM Mega mHC kernel with caller-owned output tensors.

    Mirrors ``vllm.utils.deep_gemm.mega_mhc`` but resolves the symbol through
    the PPU-aware wrapper, so a missing kernel fails with the PPU-specific
    "outdated DeepGEMM" message instead of the upstream one.
    """
    _lazy_init()
    if _mega_mhc_impl is None:
        _missing(*args, **kwargs)
    _mega_mhc_impl(*args, **kwargs)


__all__ = [
    "calc_diff",
    "DeepGemmQuantScaleFMT",
    "fp8_gemm_nt",
    "fp8_einsum",
    "has_fp8_einsum",
    "m_grouped_fp8_gemm_nt_nopad",
    "m_grouped_fp8_gemm_nt_contiguous",
    "m_grouped_fp8_gemm_nt_compact",
    "m_grouped_bf16_gemm_nt_contiguous",
    "fp8_m_grouped_gemm_nt_masked",
    "int8_gemm_nt",
    "bf16_gemm_nt",
    "bf16_dense_linear",
    "m_grouped_int8_gemm_nt_nopad",
    "int8_m_grouped_gemm_nt_masked",
    "m_grouped_bf16_gemm_nt_nopad",
    "bf16_m_grouped_gemm_nt_masked",
    "m_grouped_fp4_gemm_nt_nopad",
    "m_grouped_fp4_gemm_nt_fused",
    "fp4_m_grouped_gemm_nt_masked",
    "m_grouped_fp8_fp4_gemm_nt_nopad",
    "m_grouped_fp8_fp4_gemm_nt_fused",
    "fp8_fp4_m_grouped_gemm_nt_masked",
    "preprocess_weights_and_scales",
    "get_preprocess_mode",
    "m_grouped_w4a16_gemm_nt_nopad",
    "m_grouped_w4a16_gemm_nt_fused",
    "w4a16_m_grouped_gemm_nt_masked",
    "fp8_mqa_logits",
    "fp8_mqa_logits_torch",
    "fp8_paged_mqa_logits",
    "fp8_paged_mqa_logits_torch",
    "int8_mqa_logits",
    "int8_paged_mqa_logits",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
    "fp4_mqa_avg_logits",
    "fp4_paged_mqa_avg_logits",
    "has_fp4_mqa_avg_logits",
    "has_fp4_paged_mqa_avg_logits",
    "fp4_avg_metadata_extra",
    "FP4_AVG_NUM_HEADS",
    "FP4_AVG_NUM_HEADS_SUPPORTED",
    "FP4_AVG_LOGICAL_HEAD_DIM",
    "FP4_AVG_QK_DTYPE",
    "get_paged_mqa_logits_metadata",
    "per_block_cast_to_fp8",
    "is_deep_gemm_e8m0_used",
    "is_deep_gemm_supported",
    "is_ppu_15",
    "is_ppu_17",
    "has_deep_gemm_api",
    "get_deep_gemm_contiguous_alignment",
    "should_use_deepgemm_for_bf16_linear",
    "bf16_dense_deepgemm_enabled",
    "bf16_dense_deepgemm_available",
    "bf16_dense_deepgemm_weight_ok",
    "get_num_sms",
    "should_use_deepgemm_for_fp8_linear",
    "get_col_major_tma_aligned_tensor",
    "get_mk_alignment_for_contiguous_layout",
    "moe_align_block_size",
    "has_mega_mhc",
    "mega_mhc",
    "has_fused_act_quant",
    "has_masked_fused_act_quant",
    "get_activation_mode",
    "get_quant_mode",
    "activation_and_mul",
    "activation_and_mul_masked",
]
