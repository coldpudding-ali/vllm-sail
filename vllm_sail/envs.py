# SPDX-License-Identifier: Apache-2.0
"""SAIL runtime environment variables — the single source of truth.

Rules (enforced in review):

1. Every SAIL-specific runtime environment variable is declared here. Do **not**
   read ``VLLM_SAIL_*`` or legacy ``VLLM_PPU_*`` runtime names elsewhere.
2. Access is lazy, via module ``__getattr__``, so a variable changed after
   import is still observed. Use :func:`is_set` to distinguish "explicitly set
   by the user" from "left at the default" — several PPU backend-selection paths
   depend on that difference.
3. ``VLLM_SAIL_*`` names take precedence over their ``VLLM_PPU_*`` aliases,
   including explicit false or empty values. Legacy Python attributes use the
   same resolution. Defaults are unchanged from the in-tree PPU fork.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

# ---------------------------------------------------------------------------
# Declarations for static analysis and IDE completion only.
#
# These MUST stay inside `if TYPE_CHECKING`. An annotated assignment at module
# scope creates a real module attribute, and a real attribute shadows the module
# `__getattr__` below — so the lazy getters would never run and every variable
# would read back as its literal default regardless of the environment. (This is
# also why vllm's own envs.py guards its declarations the same way.)
# ---------------------------------------------------------------------------
if TYPE_CHECKING:
    PPU_SDK: str = "/usr/local/PPU_SDK"
    VLLM_SAIL_STRICT_COMPAT: bool = False
    VLLM_SAIL_FUSED_RMSNORM_QUANT: bool = False
    VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT: bool = False
    VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS: int = 256
    # VLLM_SAIL_DENSE_BF16_DEEPGEMM defaults ON on M890 and later
    # (capability >= 8.9); ZW-810E keeps the legacy opt-in default False.
    # The two MoE DeepGEMM switches below default ON unconditionally.
    VLLM_SAIL_DENSE_BF16_DEEPGEMM: bool = False
    VLLM_SAIL_USE_PLA: bool = True
    VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED: bool = True
    VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT: bool = True
    VLLM_SAIL_USE_DEEPSELECT: bool = True
    VLLM_SAIL_MOE_BACKEND: str | None = None
    VLLM_SAIL_DENSE_BACKEND: str | None = None
    VLLM_SAIL_FUSED_GDN_DECODE: bool = True
    VLLM_SAIL_DISABLE_MOE_WNA16_CUDA: bool = False
    VLLM_SAIL_FORCE_MOE_WNA16_CUDA: bool = False
    VLLM_SAIL_ENABLE_MOE_MARLIN: bool = False
    VLLM_SAIL_MEGA_MOE_MMA_TYPE: str = "fp8xfp4"
    VLLM_SAIL_EPLB_PREFILL_BOOTSTRAP: bool = False
    VLLM_SAIL_INT8_MEGA_MOE_CHUNK_SIZE: int = 0
    VLLM_SAIL_INT8_MEGA_MOE_WORKSPACE_MIB: int = 0
    VLLM_SAIL_V41_PROJECTION_CHUNK_SIZE: int = 0
    VLLM_SAIL_DISABLE_MEGA_GATE: bool = False
    VLLM_SAIL_MEGA_GATE_VERBOSE: bool = True
    VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP: bool = True
    VLLM_SAIL_STEP5_TP_DENSE_FFN: bool = False
    VLLM_SAIL_MEGA_MOE_ULTRA_EP: bool = False
    VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS: int = 256
    VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS: int = 2
    VLLM_SAIL_DISABLE_MEGA_MHC: bool = False
    VLLM_SAIL_SPARSE_MLA_FP8_PREFILL: bool = False
    VLLM_SAIL_USE_TRITON_INT8_QUANT: bool = True
    VLLM_SAIL_FP8_LOAD_POLICY: str | None = None
    VLLM_SAIL_ENABLE_FP8_TO_INT8: bool = False
    VLLM_SAIL_OPT_PER_TOKEN_FP8: bool = False
    VLLM_SAIL_FUSE_SHARED_SILU_FP8: bool = False
    VLLM_SAIL_KPOOL_DECODE_LOGITS: str = "paged"
    VLLM_SAIL_KPOOL_MAX_DENSE_POOLS: int = 1 << 21
    VLLM_SAIL_QSA_KERNEL: str = "auto"
    VLLM_SAIL_STEP5_DSA_SCORES: str = "v0"
    VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES: int = 1 << 30
    VLLM_SAIL_STEP5_DSA_SCORE_DECODE: str = "v0"
    VLLM_SAIL_STEP5_JOINT_PREPARE: bool = True
    VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV: bool = True
    VLLM_SAIL_STEP5_FUSED_ROUTER: bool = True
    VLLM_SAIL_STEP5_FUSED_SWA_DECODE: bool = True
    VLLM_SAIL_STEP5_INDEXER_PER_TOKEN: bool = True
    VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS: int = 0
    VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE: int = 0
    VLLM_SAIL_STEP5_DSA_PREFILL_FP8: bool = False
    VLLM_SAIL_STEP5_DSA_SELECTOR_PPU: bool = False
    VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT: bool = True
    VLLM_SAIL_STEP5_DSA_PREFILL_PPU: bool = False
    VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND: str = "flashinfer"
    VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION: bool = False
    VLLM_STEP5_INDEXER_FP8_AS_FP16: bool = False
    VLLM_SAIL_MINIMAX_M3_MSA: bool = True
    VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON: bool = False
    VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON: bool = False
    VLLM_SAIL_NVTX_PROFILE: bool = False
    VLLM_SAIL_NVTX_DUMP_DICT: bool = False
    VLLM_SAIL_NVTX_DUMP_TOPK: bool = False
    VLLM_SAIL_NVTX_DUMP_TOPK_DIR: str = ""
    VLLM_SAIL_NVTX_VFA_DUMP_SEQLEN: bool = False
    VLLM_SAIL_FUSED_NORM_ROPE_ATTN: bool = False
    VLLM_SAIL_PPU_KV_MXFP8: bool = False
    VLLM_SAIL_PPU_KV_NVFP4: bool = False
    VLLM_SAIL_DEEPEP_LL_MAX_TOKENS: int = 0
    VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE: bool = False
    VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT: str | None = None
    VLLM_SAIL_FUSED_ATTN_METADATA_CACHE: bool = True
    VLLM_SAIL_FUSED_ATTN_FP4_DIRECT: bool = False
    VLLM_DEEPEPLL_RECV_HOOK: bool = True
    VLLM_GDN_DECODE_KERNEL: str = "auto"

    # Backward-compatible Python attributes; all reads resolve SAIL first.
    VLLM_PPU_STRICT_COMPAT: bool = False
    VLLM_PPU_FUSED_RMSNORM_QUANT: bool = False
    VLLM_PPU_USE_OPT_TOKEN_GROUP_QUANT: bool = False
    VLLM_PPU_SP_ALL_GATHER_FP8_MIN_TOKENS: int = 256
    VLLM_PPU_DENSE_BF16_DEEPGEMM: bool = False
    VLLM_PPU_USE_PLA: bool = True
    VLLM_PPU_DEEPGEMM_MOE_TP_FUSED: bool = True
    VLLM_PPU_DEEPGEMM_MOE_FUSED_ACT_QUANT: bool = True
    VLLM_PPU_USE_DEEPSELECT: bool = True
    VLLM_PPU_MOE_BACKEND: str | None = None
    VLLM_PPU_DENSE_BACKEND: str | None = None
    VLLM_PPU_FUSED_GDN_DECODE: bool = True
    VLLM_PPU_DISABLE_MOE_WNA16_CUDA: bool = False
    VLLM_PPU_FORCE_MOE_WNA16_CUDA: bool = False
    VLLM_PPU_ENABLE_MOE_MARLIN: bool = False
    VLLM_PPU_USE_TRITON_INT8_QUANT: bool = True
    VLLM_PPU_FP8_LOAD_POLICY: str | None = None
    VLLM_PPU_ENABLE_FP8_TO_INT8: bool = False
    VLLM_PPU_OPT_PER_TOKEN_FP8: bool = False
    VLLM_PPU_FUSE_SHARED_SILU_FP8: bool = False
    VLLM_PPU_STEP5_DSA_SCORES: str = "v0"
    VLLM_PPU_STEP5_DSA_SCORE_MAX_BYTES: int = 1 << 30
    VLLM_PPU_STEP5_DSA_SCORE_DECODE: str = "v0"
    VLLM_PPU_STEP5_JOINT_PREPARE: bool = True
    VLLM_PPU_STEP5_QKNORM_ROPE_CACHEKV: bool = True
    VLLM_PPU_STEP5_FUSED_ROUTER: bool = True
    VLLM_PPU_STEP5_FUSED_SWA_DECODE: bool = True
    VLLM_PPU_STEP5_TP_DENSE_FFN: bool = False
    VLLM_PPU_STEP5_INDEXER_PER_TOKEN: bool = True
    VLLM_PPU_STEP5_STATIC_REDUNDANT_EXPERTS: int = 0
    VLLM_PPU_STEP5_DSA_PREFILL_QUERY_TILE: int = 0
    VLLM_PPU_STEP5_DSA_PREFILL_FP8: bool = False
    VLLM_PPU_STEP5_DSA_SELECTOR_PPU: bool = False
    VLLM_PPU_STEP5_DSA_SELECTOR_FUSED_SORT: bool = True
    VLLM_PPU_STEP5_DSA_PREFILL_PPU: bool = False
    VLLM_PPU_STEP5_DSA_PREFILL_BACKEND: str = "flashinfer"
    VLLM_PPU_STEP5_DSA_PREFILL_BATCH_ATTENTION: bool = False
    VLLM_PPU_NVTX_PROFILE: bool = False
    VLLM_PPU_NVTX_DUMP_DICT: bool = False
    VLLM_PPU_NVTX_DUMP_TOPK: bool = False
    VLLM_PPU_NVTX_DUMP_TOPK_DIR: str = ""
    VLLM_PPU_NVTX_VFA_DUMP_SEQLEN: bool = False
    VLLM_PPU_FUSED_NORM_ROPE_ATTN: bool = False
    VLLM_PPU_PPU_KV_MXFP8: bool = False
    VLLM_PPU_PPU_KV_NVFP4: bool = False
    VLLM_PPU_FUSED_ATTN_PER_TOKEN_SCALE: bool = False
    VLLM_PPU_CANDIDATE_UPSTREAM_COMMIT: str | None = None
    VLLM_PPU_FUSED_ATTN_METADATA_CACHE: bool = True
    VLLM_PPU_FUSED_ATTN_FP4_DIRECT: bool = False

_TRUTHY = ("true", "1", "yes", "on")

#: Backend names accepted by both MoE and dense GEMM selection.
GEMM_BACKENDS = ("deepgemm", "acext", "triton")
GDN_DECODE_KERNELS = ("auto", "cuda", "pla", "triton")
KPOOL_DECODE_LOGITS_BACKENDS = ("non_paged", "paged")
#: Qwen4Exp QSA sparse-attention kernels. ``cuda`` is FA3's QSA path, which only
#: exists on PPU builds carrying the ``qsa_allow_aiu`` argument.
QSA_KERNELS = ("auto", "cuda", "triton")
MEGA_MOE_MMA_TYPES = ("fp4xfp4", "fp8xfp4", "bf16xfp4", "int8xint8")
STEP5_PREFILL_BACKENDS = ("flashinfer", "native")
STEP5_DSA_SCORE_MODES = ("v0", "v1", "v2", "v3")
STEP5_DSA_SCORE_DECODE_MODES = ("v0", "v1", "v2")


def _env_names(name: str) -> tuple[str, ...]:
    """Canonical name followed by its aliases, in precedence order."""
    name = _canonical_names.get(name, name)
    return (name, *_aliases.get(name, ()))


def _read_env(name: str) -> tuple[str, str | None]:
    for candidate in _env_names(name):
        raw = os.getenv(candidate)
        if raw is not None:
            return candidate, raw
    return name, None


def _bool(name: str, default: bool | Callable[[], bool]) -> Callable[[], bool]:
    """Read a boolean env var, falling back to aliases only when unset.

    ``default`` may be a zero-argument callable for hardware-dependent
    defaults (e.g. "on for M890 and later"); it is resolved lazily on each
    read, mirroring the lazy environment resolution.
    """

    def _get() -> bool:
        _, raw = _read_env(name)
        if raw is None:
            return default() if callable(default) else default
        return raw.strip().lower() in _TRUTHY

    return _get


def _default_on_m890_plus() -> Callable[[], bool]:
    """Lazily resolve ``True`` on PPU M890 and later (capability >= 8.9).

    The probe imports ``vllm.platforms`` on first read to avoid an import
    cycle at module import time, and fails closed (``False``) when the
    platform is unavailable or not a PPU — e.g. ZW-810E (capability 8.0)
    keeps the previous opt-in behaviour.
    """

    def _get() -> bool:
        try:
            from vllm.platforms import current_platform

            return current_platform.is_ppu() and current_platform.has_device_capability(
                (8, 9)
            )
        except Exception:
            return False

    return _get


def _int(name: str, default: int) -> Callable[[], int]:
    """Read an integer env var, falling back to aliases only when unset."""

    def _get() -> int:
        source, raw = _read_env(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw.strip())
        except ValueError:
            raise ValueError(
                f"Invalid value {raw!r} for {source}. Expected an integer."
            ) from None

    return _get


def _choice(
    name: str,
    default: str | None,
    choices: tuple[str, ...],
    value_aliases: dict[str, str] | None = None,
) -> Callable[[], str | None]:
    """Read a string env var constrained to ``choices`` (case-insensitive)."""

    def _get() -> str | None:
        source, raw = _read_env(name)
        if raw is None or raw.strip() == "":
            return default
        value = raw.strip().lower()
        if value_aliases is not None:
            value = value_aliases.get(value, value)
        if value not in choices:
            raise ValueError(
                f"Invalid value {raw!r} for {source}. Expected one of "
                f"{', '.join(choices)}."
            )
        return value

    return _get


def _nonnegative_int(name: str, default: int) -> Callable[[], int]:
    """Read a lazy score-output budget; zero explicitly disables consolidation."""
    getter = _int(name, default)

    def _get() -> int:
        value = getter()
        if value < 0:
            source, _ = _read_env(name)
            raise ValueError(f"{source} must be nonnegative, got {value}.")
        return value

    return _get


def _positive_int(name: str, default: int) -> Callable[[], int]:
    """Read a positive integer env var."""

    def _get() -> int:
        source, raw = _read_env(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"Expected an integer for {source}, got {raw!r}.") from exc
        if value <= 0:
            raise ValueError(f"{source} must be positive, got {value}.")
        return value

    return _get


def _sha1_commit(name: str, default: str | None = None) -> Callable[[], str | None]:
    """Read an exact 40-character lowercase hexadecimal Git commit SHA."""

    def _get() -> str | None:
        source, raw = _read_env(name)
        if raw is None:
            return default
        value = raw.strip()
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(
                f"Invalid value {raw!r} for {source}. Expected an exact "
                "40-character lowercase hexadecimal commit SHA."
            )
        return value

    return _get


@dataclass(frozen=True)
class EnvSpec:
    """Declarative metadata for one runtime environment variable."""

    name: str
    section: str
    kind: str
    default: Any
    description: str
    getter: Callable[[], Any]
    choices: tuple[str, ...] = ()
    extra_aliases: tuple[str, ...] = ()
    default_display: str | None = None

    @property
    def aliases(self) -> tuple[str, ...]:
        """Compatibility aliases in precedence order after the canonical name."""
        derived = (
            (self.name.replace("VLLM_SAIL_", "VLLM_PPU_", 1),)
            if self.name.startswith("VLLM_SAIL_")
            else ()
        )
        return (*derived, *self.extra_aliases)


def _str_spec(
    name: str,
    *,
    section: str,
    default: str,
    description: str,
    extra_aliases: tuple[str, ...] = (),
) -> EnvSpec:
    return EnvSpec(
        name=name,
        section=section,
        kind="str",
        default=default,
        description=description,
        getter=lambda: os.environ.get(name, default),
        extra_aliases=extra_aliases,
    )


def _bool_spec(
    name: str,
    *,
    section: str,
    default: bool | Callable[[], bool],
    description: str,
    extra_aliases: tuple[str, ...] = (),
    default_display: str | None = None,
) -> EnvSpec:
    """``default`` may be a zero-argument callable for hardware-dependent
    defaults (see ``_default_on_m890_plus``); pair it with ``default_display``
    so the rendered docs do not depend on the host."""
    return EnvSpec(
        name=name,
        section=section,
        kind="bool",
        default=default,
        description=description,
        getter=_bool(name, default),
        extra_aliases=extra_aliases,
        default_display=default_display,
    )


def _choice_spec(
    name: str,
    *,
    section: str,
    default: str | None,
    choices: tuple[str, ...],
    description: str,
    extra_aliases: tuple[str, ...] = (),
    value_aliases: dict[str, str] | None = None,
) -> EnvSpec:
    return EnvSpec(
        name=name,
        section=section,
        kind="choice",
        default=default,
        description=description,
        getter=_choice(name, default, choices, value_aliases),
        choices=choices,
        extra_aliases=extra_aliases,
    )


def _positive_int_spec(
    name: str,
    *,
    section: str,
    default: int,
    description: str,
    default_display: str | None = None,
    extra_aliases: tuple[str, ...] = (),
) -> EnvSpec:
    return EnvSpec(
        name=name,
        section=section,
        kind="positive_int",
        default=default,
        description=description,
        getter=_positive_int(name, default),
        default_display=default_display,
        extra_aliases=extra_aliases,
    )


def _sha1_commit_spec(
    name: str,
    *,
    section: str,
    default: str | None = None,
    description: str,
    default_display: str | None = None,
    extra_aliases: tuple[str, ...] = (),
) -> EnvSpec:
    return EnvSpec(
        name=name,
        section=section,
        kind="sha1_commit",
        default=default,
        description=description,
        getter=_sha1_commit(name, default),
        default_display=default_display,
        extra_aliases=extra_aliases,
    )


ENVIRONMENT_SPECS: tuple[EnvSpec, ...] = (
    # -- Runtime environment -----------------------------------------------
    _str_spec(
        "PPU_SDK",
        section="Runtime environment",
        default="/usr/local/PPU_SDK",
        description="SAIL SDK root used at runtime.",
    ),
    _bool_spec(
        "VLLM_SAIL_STRICT_COMPAT",
        section="Runtime environment",
        default=False,
        description=(
            "Fail closed when the installed vLLM build does not match the "
            "verified upstream ref in the packaged kernel manifest (default: warn)."
        ),
    ),
    _sha1_commit_spec(
        "VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT",
        section="Runtime environment",
        default=None,
        default_display="Unset",
        description=(
            "Exact 40-character lowercase hexadecimal upstream vLLM commit SHA "
            "authorized for post-merge candidate validation without rewriting "
            "`csrc/upstream/manifest.toml`."
        ),
    ),
    # -- Backend selection -------------------------------------------------
    # PPU MoE group-GEMM backend. Unset means "pick the best available",
    # which is why `is_set()` is meaningful here.
    _choice_spec(
        "VLLM_SAIL_MOE_BACKEND",
        section="Backend selection",
        default=None,
        choices=GEMM_BACKENDS,
        description="Select the PPU MoE group-GEMM backend instead of automatic selection.",
    ),
    # PPU dense-GEMM backend for quantized linear layers.
    _choice_spec(
        "VLLM_SAIL_DENSE_BACKEND",
        section="Backend selection",
        default=None,
        choices=GEMM_BACKENDS,
        description="Select the PPU dense-GEMM backend for quantized linear layers.",
    ),
    # Default ON for M890 and later (capability >= 8.9); ZW-810E stays
    # opt-in. The default is resolved lazily per read; ``default_display``
    # keeps the rendered docs host-independent.
    _bool_spec(
        "VLLM_SAIL_DENSE_BF16_DEEPGEMM",
        section="Backend selection",
        default=_default_on_m890_plus(),
        description=(
            "Route K-major BF16 dense GEMMs to DeepGEMM; on by default on Zhenwu "
            "M890 and later (capability >= 8.9), opt-in on ZW-810E."
        ),
        default_display=(
            "`1` on Zhenwu M890 and later (capability >= 8.9), `0` on ZW-810E"
        ),
    ),
    # Default ON.
    _bool_spec(
        "VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED",
        section="Backend selection",
        default=True,
        description="Enable the supported fused tensor-parallel DeepGEMM MoE path.",
    ),
    # Fuse the second GEMM's input quantization into DeepGEMM's activation
    # kernel (`silu_and_mul` / `situ_and_mul`) instead of running the activation
    # and a separate per-token/per-block quantize pass. The BF16 (w4a16 or
    # unquantized) experts use the same kernel's values-only epilogue. The same
    # epilogue also replaces the standalone `vllm::silu_and_mul` /
    # `vllm::situ_and_mul` that unquantized BF16 dense MLPs and shared experts
    # run on, through SiluAndMul / SituAndMul.
    # Default ON.
    _bool_spec(
        "VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT",
        section="Backend selection",
        default=True,
        description=(
            "Fuse activation and the second MoE GEMM's input quantization into "
            "DeepGEMM's SiLU/SiTU kernel for FP8 and MXFP4 experts; BF16 "
            "experts, unquantized dense MLPs and shared experts use its "
            "values-only epilogue."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_USE_PLA",
        section="Backend selection",
        default=True,
        description="Allow PLA linear-attention paths where available.",
    ),
    _bool_spec(
        "VLLM_SAIL_USE_DEEPSELECT",
        section="Backend selection",
        default=True,
        description=(
            "Allow the SAIL DeepSelect top-k backend for sparse indexers on "
            "Zhenwu M890."
        ),
    ),
    # Shared upstream name; PPU extends the choices through its general plugin.
    _choice_spec(
        "VLLM_GDN_DECODE_KERNEL",
        section="Backend selection",
        default="auto",
        choices=GDN_DECODE_KERNELS,
        description=(
            "Select the GDN decode kernel independently of prefill and KDA "
            "(shared upstream name)."
        ),
    ),
    # Qwen4Exp QSA sparse-attention kernel. ``auto`` (default) takes FA3's QSA
    # path when the shape gate, the platform gate and the wheel probe all pass,
    # and falls back to the upstream Triton kernel otherwise; ``cuda`` and
    # ``triton`` pin either side for A/B measurement. The fork hard-wires
    # ``Qwen4ExpQSAImpl`` on the layer, so this is the only selection point.
    _choice_spec(
        "VLLM_SAIL_QSA_KERNEL",
        section="Backend selection",
        default="auto",
        choices=QSA_KERNELS,
        description=(
            "Select the Qwen4Exp QSA sparse-attention kernel (`cuda` selects "
            "FA3's QSA path when supported)."
        ),
    ),
    # Sparse-MQA (DSA) prefill kernel, model-independent: upstream routes every
    # prefill token through the FP8 sparse decode kernel on the mixed-batch
    # route (fewer than 32 query heads per rank; e.g. Kimi K3.1-Pro TP8).
    # True -> take the separate prefill/decode path (FP8->BF16 upconverted
    # workspace) and run its prefill chunks through
    # flash_mla.flash_mla_sparse_quantized_fwd (native Q8/KV8 E4M3, in-kernel
    # quantization of the bf16 gather) on PPU sm89+, mirroring sglang-for-sail's
    # Q8KV8 sparse prefill. Default OFF (opt-in) until the PPU gsm8k and trace
    # comparison confirm accuracy and the win. Fails fast when a deployment does
    # not fit the kernel contract, so a switched route always reaches the
    # quantized kernel instead of paying the bf16 workspace for upstream's.
    _bool_spec(
        "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL",
        section="Backend selection",
        default=False,
        description=(
            "Run the sparse-MQA prefill chunks of `fp8_ds_mla` models through "
            "flash_mla quantized (Q8/KV8 E4M3) attention instead of the FP8 "
            "mixed-batch decode kernel; requires the 512+64 MLA head layout, "
            "topk a multiple of 64 and at most 2176, Zhenwu M890 (capability "
            "8.9) and a compatible `flash_mla` wheel. Fails fast when a "
            "deployment does not fit: set it to `0` to keep upstream's route."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_FUSED_RMSNORM_QUANT",
        section="Backend selection",
        default=False,
        description="Enable supported fused RMSNorm and quantization paths.",
    ),
    _bool_spec(
        "VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT",
        section="Backend selection",
        default=False,
        description="Enable the optimized token-group quantization path.",
    ),
    EnvSpec(
        name="VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS",
        section="Backend selection",
        kind="int",
        default=256,
        description=(
            "Minimum local rows per TP rank for FP8 AllGather before MiniMax M3 "
            "QKV on Zhenwu M890. Requires dynamic per-token FP8 DeepGEMM. "
            "Set the same value on every rank. Set to 0 to disable."
        ),
        getter=_nonnegative_int("VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS", 256),
    ),
    # Triton implementation of dynamic per-token int8 quant; faster than the
    # compiled kernel on PPU.
    _bool_spec(
        "VLLM_SAIL_USE_TRITON_INT8_QUANT",
        section="Backend selection",
        default=True,
        description="Use Triton dynamic per-token INT8 activation quantization.",
    ),
    # Forward-local schedule reuse with FlashMLA metadata ABI 1. Older wheels
    # keep their uncached decode path. Disable for controlled A/B measurements.
    _bool_spec(
        "VLLM_SAIL_FUSED_ATTN_METADATA_CACHE",
        section="Backend selection",
        default=True,
        description="Reuse FlashMLA decode schedules within a forward when metadata ABI 1 is available.",
    ),
    # Require the metadata-free H64 FP4 path for its supported query geometry.
    # SWA-only layers and small batches retain the existing split-KV dispatch.
    _bool_spec(
        "VLLM_SAIL_FUSED_ATTN_FP4_DIRECT",
        section="Backend selection",
        default=False,
        description="Require the metadata-free H64 FP4 decode path for supported M890 query geometry.",
    ),
    # DeepEP low-latency deferred recv hook. The hook only pays off on backends
    # that can overlap the deferred receive with other compute; setting this to
    # 0 selects an event-based fallback that is also a simpler debugging
    # baseline for overlap issues.
    _bool_spec(
        "VLLM_DEEPEPLL_RECV_HOOK",
        section="Backend selection",
        default=True,
        description=(
            "Use DeepEP low-latency deferred receive hook; `0` selects the "
            "event-based fallback (shared upstream name)."
        ),
    ),
    EnvSpec(
        name="VLLM_SAIL_DEEPEP_LL_MAX_TOKENS",
        section="Backend selection",
        kind="int",
        default=0,
        description=(
            "Per-rank DeepEP low-latency token capacity; `0` sizes the RDMA "
            "buffer and batched expert workspaces by `max_num_batched_tokens`, "
            "a positive value caps both and splits larger MoE batches into "
            "collective chunks."
        ),
        getter=_int("VLLM_SAIL_DEEPEP_LL_MAX_TOKENS", 0),
    ),
    # -- DeepSeek V4.1 -----------------------------------------------------
    _bool_spec(
        "VLLM_SAIL_EPLB_PREFILL_BOOTSTRAP",
        section="DeepSeek V4.1",
        default=False,
        description=(
            "Use live expert load to trigger early asynchronous placement for "
            "dedicated eager W8A8 prefill with TP1 and Gloo EPLB. "
            "Set before the serving process imports the model patches."
        ),
    ),
    EnvSpec(
        name="VLLM_SAIL_V41_PROJECTION_CHUNK_SIZE",
        section="DeepSeek V4.1",
        kind="int",
        default=0,
        description=(
            "Maximum rows per projection for V4.1 TP1 INT8 FlashMLA and "
            "Engram in eager mode. Zero uses the full step."
        ),
        getter=_int("VLLM_SAIL_V41_PROJECTION_CHUNK_SIZE", 0),
    ),
    EnvSpec(
        name="VLLM_SAIL_INT8_MEGA_MOE_WORKSPACE_MIB",
        section="DeepSeek V4.1",
        kind="int",
        default=0,
        description=(
            "Maximum MiB per INT8 MegaMoE symmetric workspace. A positive limit "
            "uses the DeepGEMM layout and EP-wide available memory to select "
            "capacity at warmup. Eager forwards balance rows across rounds. "
            "Keep the manual row cap at zero. Zero disables automatic sizing."
        ),
        getter=_int("VLLM_SAIL_INT8_MEGA_MOE_WORKSPACE_MIB", 0),
    ),
    EnvSpec(
        name="VLLM_SAIL_INT8_MEGA_MOE_CHUNK_SIZE",
        section="DeepSeek V4.1",
        kind="int",
        default=0,
        description=(
            "Cap the INT8 MegaMoE communication workspace per rank in tokens. "
            "Larger forwards reuse it over synchronized collective rounds. "
            "Zero allows automatic sizing or the scheduler capacity."
        ),
        getter=_int("VLLM_SAIL_INT8_MEGA_MOE_CHUNK_SIZE", 0),
    ),
    _choice_spec(
        "VLLM_SAIL_MEGA_MOE_MMA_TYPE",
        section="DeepSeek V4.1",
        default="fp8xfp4",
        choices=MEGA_MOE_MMA_TYPES,
        description=(
            "Activation precision for DeepGEMM MegaMoE MXFP4 routed experts "
            "(`fp4xfp4`=W4A4, `fp8xfp4`=W4A8, `bf16xfp4`=W4A16)."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_DISABLE_MEGA_GATE",
        section="Qwen4Exp",
        default=False,
        description="Use the standard softmax top-k router for Qwen4Exp MegaMoE.",
    ),
    _bool_spec(
        "VLLM_SAIL_MEGA_GATE_VERBOSE",
        section="Qwen4Exp",
        default=True,
        description="Log the MegaGate or fallback router selected for Qwen4Exp MegaMoE.",
    ),
    # Disable the PPU Mega mHC kernel so the upstream TileLang mHC path takes
    # over. The A/B baseline for bisecting mHC regressions: the two paths
    # compute the same shifted post/pre block, so a difference in the model's
    # output points at the Mega mHC kernel.
    _bool_spec(
        "VLLM_SAIL_DISABLE_MEGA_MHC",
        section="DeepSeek V4.1",
        default=False,
        extra_aliases=("SAIL_DISABLE_MEGA_MHC",),
        description=(
            "Disable the PPU DeepGEMM Mega mHC kernel on Zhenwu M890 and fall "
            "back to the upstream TileLang mHC path."
        ),
    ),
    # Master switch for the PPU fused norm-rope sparse-attention path. Default
    # OFF (opt-in): the baseline attention class runs unless the user sets 1.
    # Enabling also requires a compatible flash_mla wheel, PPU SM80/SM89,
    # the 528B KV record switch below, and a compatible V4.1 head/group
    # topology; when any gate is closed the selector falls back to baseline
    # and logs the reason.
    _bool_spec(
        "VLLM_SAIL_FUSED_NORM_ROPE_ATTN",
        section="DeepSeek V4.1",
        default=False,
        description=(
            "Opt into the PPU fused norm-rope sparse-attention path; requires "
            "`VLLM_SAIL_PPU_KV_MXFP8=1`, a compatible `flash_mla` wheel, and "
            "supported V4.1 topology."
        ),
    ),
    # KV record format for DeepSeek V4.1 on PPU: True -> 528B V4.1 MXFP8
    # record (required by the fused decode kernel; opt-in together with the
    # master switch above), False (default) -> 584B V4 record, identical to
    # the upstream non-SM100 default. Read once per process.
    _bool_spec(
        "VLLM_SAIL_PPU_KV_MXFP8",
        section="DeepSeek V4.1",
        default=False,
        description=(
            "Select the 528-byte V4.1 MXFP8 KV record required by the fused "
            "decode kernel instead of the default 584-byte V4 record (read "
            "once per process)."
        ),
    ),
    # INT8 W8A8 weights always use integer KV; this switch and its PPU aliases affect only non-INT8 weights.
    # Non-INT8 weights default to compressed MXFP8/528B; NVFP4/288B requires opt-in.
    # NVFP4 requires the main switch, 528B SWA main records, SM89 and sliding_window % 8 == 0.
    _bool_spec(
        "VLLM_SAIL_PPU_KV_NVFP4",
        section="DeepSeek V4.1",
        default=False,
        description=(
            "Compressed KV encoding for non-INT8 W8A8 weights: unset or explicit `0` "
            "selects MXFP8/528B; explicit `1` enables NVFP4/288B. "
            "Explicit SAIL values override "
            "PPU aliases. INT8 W8A8 weights always use integer KV regardless of this switch. "
            "NVFP4 requires `VLLM_SAIL_FUSED_NORM_ROPE_ATTN=1`, "
            "`VLLM_SAIL_PPU_KV_MXFP8=1`, Zhenwu-M890 (capability 8.9) "
            "and `sliding_window % 8 == 0` (lossy)."
        ),
    ),
    # Output FP8 scale format of the fused V4.1 norm-rope attention kernel.
    # False (default): num_per_channels=32 with packed UE8M0 scales.
    # True: one exact FP32 dequantization scale per token and WV group
    # (requires capability 8.9 / ZW-M890P and a compatible flash_mla wheel).
    _bool_spec(
        "VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE",
        section="DeepSeek V4.1",
        default=False,
        description=(
            "Use exact per-token FP32 output scales per WV group instead of "
            "packed per-32 UE8M0 scales in fused V4.1 attention; requires "
            "Zhenwu M890 (capability 8.9) and a compatible `flash_mla` wheel."
        ),
    ),
    # -- GLM-5-Next kpool --------------------------------------------------
    _choice_spec(
        "VLLM_SAIL_KPOOL_DECODE_LOGITS",
        section="GLM-5-Next kpool",
        default="paged",
        choices=KPOOL_DECODE_LOGITS_BACKENDS,
        description=(
            "Decode logits backend for the Zhenwu 810E INT8 kpool indexer; "
            "`non_paged` selects the gathered-cache fallback."
        ),
    ),
    # Dense decode fallback bound: batch * ceil(max_seq_len / kpool) pools.
    # Above it the fallback would materialise an O(batch * context) logits
    # matrix (the 1M-context warmup needs ~256 GiB), so fail loudly instead.
    _positive_int_spec(
        "VLLM_SAIL_KPOOL_MAX_DENSE_POOLS",
        section="GLM-5-Next kpool",
        default=1 << 21,
        default_display="`2097152` (`1 << 21`)",
        description=(
            "Upper bound on `batch * ceil(max_seq_len / kpool)` for the kpool "
            "dense decode fallback."
        ),
    ),
    # -- MiniMax M3 SAIL MSA sparse attention ------------------------------
    # Enabled by default: the SAIL path is selected whenever the platform, the
    # model shape and the installed `msa_for_sail` allow it; the dtypes follow
    # the platform and the KV cache dtype (see models/minimax_m3_msa/gating.py).
    # 0 keeps the PPU Triton implementation for both halves.
    _bool_spec(
        "VLLM_SAIL_MINIMAX_M3_MSA",
        section="MiniMax M3 SAIL MSA",
        default=True,
        description=(
            "Enable SAIL MSA sparse attention (`msa_for_sail`) when platform, "
            "shape and wheel gates pass; `0` keeps Triton for both halves."
        ),
    ),
    # Bisection switches: keep one half on the PPU Triton implementation while
    # the other half runs the SAIL kernels.
    _bool_spec(
        "VLLM_SAIL_MINIMAX_M3_MSA_INDEXER_TRITON",
        section="MiniMax M3 SAIL MSA",
        default=False,
        description=(
            "Bisection switch keeping the MiniMax M3 indexer on Triton while "
            "sparse attend uses SAIL MSA."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_MINIMAX_M3_MSA_ATTEND_TRITON",
        section="MiniMax M3 SAIL MSA",
        default=False,
        description=(
            "Bisection switch keeping MiniMax M3 sparse attend on Triton "
            "while the indexer uses SAIL MSA."
        ),
    ),
    # -- Step-5 DSA --------------------------------------------------------
    _bool_spec(
        "VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV",
        section="Step-5 DSA",
        default=True,
        description="Fuse QK norm, RoPE and KV cache writes on supported Step-5 inputs.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_FUSED_ROUTER",
        section="Step-5 DSA",
        default=True,
        description="Fuse the router reduction and TopK on supported M890 MegaMoE inputs.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_FUSED_SWA_DECODE",
        section="Step-5 DSA",
        default=True,
        description=(
            "Run the upstream Triton gated SWA decode kernel on M890 instead of "
            "FlashAttention plus a separate gate."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_INDEXER_PER_TOKEN",
        section="Step-5 DSA",
        default=True,
        description="Use per-token norm and RoPE for supported large M890 indexer batches.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP",
        section="Step-5 DSA",
        default=True,
        description="Overlap shared and routed experts for eligible sequence-parallel batches.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_TP_DENSE_FFN",
        section="Step-5 DSA",
        default=False,
        description=(
            "Build sequence-parallel Step5 dense FFN weights for the tensor-parallel "
            "layout instead of replicating them on every rank."
        ),
    ),
    # Read as an int so callers compare against 0; only 0 (off) and 32 are valid.
    EnvSpec(
        name="VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS",
        section="Step-5 DSA",
        kind="choice",
        default=0,
        choices=("0", "32"),
        description=(
            "Number of statically replicated Step5 routed experts (`32` requires "
            "the 352-expert MXFP4 model on TP4/DP16 with EP and no EPLB); `0` "
            "keeps dynamic routing."
        ),
        getter=lambda: int(
            _choice("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "0", ("0", "32"))()
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_MEGA_MOE_ULTRA_EP",
        section="Step-5 DSA",
        default=False,
        description="Enable optional UltraEP expert replicas for eligible MXFP4 prefill.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_DSA_PREFILL_FP8",
        section="Step-5 DSA",
        default=False,
        extra_aliases=("VLLM_STEP5_DSA_PREFILL_FP8",),
        description="Enable FP8 sparse attention and its KV preparation on supported native prefill inputs.",
    ),
    EnvSpec(
        name="VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS",
        section="Step-5 DSA",
        kind="int",
        default=256,
        description="Minimum local tokens for UltraEP; it must exceed the largest local capture size when CUDA graphs are enabled.",
        getter=_int("VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS", 256),
    ),
    EnvSpec(
        name="VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS",
        section="Step-5 DSA",
        kind="int",
        default=2,
        description="Number of UltraEP replica experts per EP rank.",
        getter=_int("VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS", 2),
    ),
    EnvSpec(
        name="VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE",
        section="Step-5 DSA",
        kind="int",
        default=0,
        description="Native BF16 prefill query tile: 0 selects automatically; 1, 2, 4 or 8 override it.",
        getter=_int("VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE", 0),
    ),
    # Prefill: v0 keeps upstream, v1 uses resident, v2 prefers compact, and v3
    # forces chunks with grouped H4 enabled. Read on every call.
    _choice_spec(
        "VLLM_SAIL_STEP5_DSA_SCORES",
        section="Step-5 DSA",
        default="v0",
        choices=STEP5_DSA_SCORE_MODES,
        value_aliases={"0": "v0", "1": "v1"},
        description=(
            "Select the Step-5 M890 prefill indexer scorer: upstream (`v0`), "
            "resident (`v1`), compact (`v2`), or forced chunks with grouped "
            "H4 (`v3`). Legacy values `0` (`v0`) and `1` (`v1`) remain supported."
        ),
    ),
    # Only scores are bounded, not total temporary memory. Zero keeps chunks.
    EnvSpec(
        name="VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES",
        section="Step-5 DSA",
        kind="int",
        default=1 << 30,
        default_display="`1073741824` (`1 << 30`)",
        description=(
            "Budget for the consolidated Step-5 prefill score output; `0` "
            "keeps the chunked plan. Only scores are bounded, not total "
            "temporary memory."
        ),
        getter=_nonnegative_int("VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES", 1 << 30),
    ),
    _choice_spec(
        "VLLM_SAIL_STEP5_DSA_SCORE_DECODE",
        section="Step-5 DSA",
        default="v0",
        choices=STEP5_DSA_SCORE_DECODE_MODES,
        description=(
            "Select the Step-5 M890 direct decode scorer: baseline (`v0`), "
            "resident (`v1`), or guarded MTP (`v2`)."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_JOINT_PREPARE",
        section="Step-5 DSA",
        default=True,
        description="Use the tuned joint-prepare launch for Step-5 TP4 MTP on M890.",
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_DSA_SELECTOR_PPU",
        section="Step-5 DSA",
        default=False,
        description=(
            "Opt into the native HGGC FP32 radix region selector (`0 < topk <= 1024`)."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT",
        section="Step-5 DSA",
        default=True,
        description=(
            "With the native DSA selector, emit the stable ascending region "
            "selection from the fused epilogue on decode-shaped rows."
        ),
    ),
    # Defaults to FlashInfer; native opts into the new prefill/decode and old
    # values raise.
    _choice_spec(
        "VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND",
        section="Step-5 DSA",
        default="flashinfer",
        choices=STEP5_PREFILL_BACKENDS,
        description=(
            "Select the Step-5 prefill/decode attention backend (`native` "
            "opts into the plugin's HGGC BF16 paged path)."
        ),
    ),
    # Selects native paged attention during prefill metadata planning.
    _bool_spec(
        "VLLM_SAIL_STEP5_DSA_PREFILL_PPU",
        section="Step-5 DSA",
        default=False,
        description=(
            "Boolean selector for `native` (`1`) vs `flashinfer` (`0`) when "
            "`VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND` is unset."
        ),
    ),
    # The indexer still runs in chunks; only the explicit native route may batch
    # attention at finish.
    _bool_spec(
        "VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION",
        section="Step-5 DSA",
        default=False,
        description=(
            "Enable chunked selection with batched attention at finish on the "
            "`native` Step-5 prefill route."
        ),
    ),
    # 0: E4M3 bytes; 1: E4M3-quantized values stored as FP16, using FP16 MMA.
    # The FP16 summary cache takes twice the memory; keeps the Step5 fork's name.
    # Read lazily; set it before the server starts and keep it fixed at runtime.
    _bool_spec(
        "VLLM_STEP5_INDEXER_FP8_AS_FP16",
        section="Step-5 DSA",
        default=False,
        description=(
            "Store E4M3-quantized indexer summaries, packed pages and queries "
            "as FP16 (2x summary cache memory, FP16 MMA with FP32 "
            "accumulation); set before startup and keep fixed."
        ),
    ),
    # -- Online quantization and compatibility -----------------------------
    _choice_spec(
        "VLLM_SAIL_FP8_LOAD_POLICY",
        section="Online quantization and compatibility",
        default=None,
        choices=("native", "bf16", "int8"),
        description=(
            "Default loading-time FP8 conversion policy when no explicit "
            "`--quantization` argument is supplied."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_OPT_PER_TOKEN_FP8",
        section="Quantization",
        default=False,
        description=(
            "On Zhenwu M890, use the native row quantizer for contiguous BF16 "
            "activations with dynamic per-token E4M3 scaling."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_FUSE_SHARED_SILU_FP8",
        section="Quantization",
        default=False,
        description=(
            "On Zhenwu M890, fuse clamped SwiGLU with per-token FP8 quantization "
            "for DeepSeek V4/V4.1 shared experts whose down projection accepts "
            "prequantized activations."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_ENABLE_FP8_TO_INT8",
        section="Online quantization and compatibility",
        default=False,
        description=(
            "Legacy loading-time FP8 switch used when "
            "`VLLM_SAIL_FP8_LOAD_POLICY` is unset (`1`=INT8, `0`=BF16 when "
            "explicitly set)."
        ),
    ),
    # Disable / force the wna16 CUDA MoE kernel on PPU. Both exist because the
    # heuristic that picks between the CUDA and Triton kernels is shape
    # dependent and occasionally needs a manual override in either direction.
    _bool_spec(
        "VLLM_SAIL_DISABLE_MOE_WNA16_CUDA",
        section="Online quantization and compatibility",
        default=False,
        description=(
            "Disable the native WNA16 MoE path; takes precedence over "
            "`VLLM_SAIL_FORCE_MOE_WNA16_CUDA`."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_FORCE_MOE_WNA16_CUDA",
        section="Online quantization and compatibility",
        default=False,
        description=(
            "Request the native WNA16 MoE path; raises if the kernel is unavailable."
        ),
    ),
    # Legacy Marlin selection gate. Native Marlin execution remains excluded
    # by the CUDA-free manifest; this flag cannot supply those kernels.
    _bool_spec(
        "VLLM_SAIL_ENABLE_MOE_MARLIN",
        section="Online quantization and compatibility",
        default=False,
        description=(
            "Legacy selection gate; does not enable excluded native Marlin kernels."
        ),
    ),
    # Legacy getter only. Current PLA/Triton dispatch uses VLLM_SAIL_USE_PLA.
    _bool_spec(
        "VLLM_SAIL_FUSED_GDN_DECODE",
        section="Online quantization and compatibility",
        default=True,
        description=(
            "Legacy getter; GDN decode dispatch now uses "
            "`VLLM_GDN_DECODE_KERNEL` and `VLLM_SAIL_USE_PLA`."
        ),
    ),
    # -- Profiling (opt-in; see vllm_sail/profiling/) ----------------------
    _bool_spec(
        "VLLM_SAIL_NVTX_PROFILE",
        section="Profiling",
        default=False,
        extra_aliases=("SAIL_NVTX_PROFILE",),
        description="Enable optional NVTX instrumentation.",
    ),
    # Step5 forward dict arguments expand only tensor shape/dtype; no device reads.
    _bool_spec(
        "VLLM_SAIL_NVTX_DUMP_DICT",
        section="Profiling",
        default=False,
        description=(
            "Expand Step-5 forward dictionary arguments as tensor shapes and "
            "dtypes in NVTX labels without device reads."
        ),
    ),
    _bool_spec(
        "VLLM_SAIL_NVTX_DUMP_TOPK",
        section="Profiling",
        default=False,
        description="Include top-k details in NVTX labels.",
    ),
    EnvSpec(
        name="VLLM_SAIL_NVTX_DUMP_TOPK_DIR",
        section="Profiling",
        kind="str",
        default="",
        description=(
            "Save Step-5 selector and attention input CPU snapshots as `.pt` "
            "files in this directory and name them in NVTX labels; empty means "
            "print only."
        ),
        getter=lambda: _read_env("VLLM_SAIL_NVTX_DUMP_TOPK_DIR")[1] or "",
    ),
    _bool_spec(
        "VLLM_SAIL_NVTX_VFA_DUMP_SEQLEN",
        section="Profiling",
        default=False,
        description="Include sequence lengths in FlashAttention NVTX labels.",
    ),
)

environment_specs: dict[str, EnvSpec] = {spec.name: spec for spec in ENVIRONMENT_SPECS}
environment_variables: dict[str, Callable[[], Any]] = {
    spec.name: spec.getter for spec in ENVIRONMENT_SPECS
}

# All plugin variables retain the corresponding PPU spelling. The shared
# upstream VLLM_DEEPEPLL_RECV_HOOK and VLLM_GDN_DECODE_KERNEL, and the Step5
# fork's VLLM_STEP5_INDEXER_FP8_AS_FP16, keep their names and have no plugin
# aliases.
_aliases: dict[str, tuple[str, ...]] = {
    spec.name: spec.aliases for spec in ENVIRONMENT_SPECS if spec.aliases
}
_canonical_names = {
    alias: name for name, aliases in _aliases.items() for alias in aliases
}


def aliases_of(name: str) -> tuple[str, ...]:
    """Compatibility aliases accepted for ``name``, in precedence order."""
    canonical = _canonical_names.get(name, name)
    return _aliases.get(canonical, ())


def __getattr__(name: str) -> Any:
    name = _canonical_names.get(name, name)
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return [*environment_variables, *_canonical_names]


def is_set(name: str) -> bool:
    """Whether ``name`` or any of its aliases was explicitly set.

    Backend selection distinguishes "user asked for X" from "user did not
    choose", so this is not the same as comparing against the default.
    """
    canonical = _canonical_names.get(name, name)
    return canonical in environment_variables and any(
        candidate in os.environ for candidate in _env_names(canonical)
    )


def snapshot() -> dict[str, Any]:
    """Effective runtime values under canonical names, for ``collect_env``."""
    return {name: getter() for name, getter in environment_variables.items()}
