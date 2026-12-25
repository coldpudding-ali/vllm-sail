# SPDX-License-Identifier: Apache-2.0
"""The PPU platform.

PPU hardware is CUDA-compatible, so this class inherits
:class:`vllm.platforms.cuda.CudaPlatformBase` and reuses upstream vLLM's CUDA
attention backends, distributed communication, compilation and kernel
infrastructure. Device management queries use the SAIL SDK's HGML library.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch
from vllm.logger import init_logger
from vllm.platforms.cuda import CudaPlatformBase
from vllm.platforms.interface import DeviceCapability, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_sail.native.hgml import HgmlError, get_hgml

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = init_logger(__name__)

# PyTorch >= 2.5 enables the cuDNN SDPA backend by default, which crashes on
# some models. See https://github.com/huggingface/diffusers/issues/9704.
torch.backends.cuda.enable_cudnn_sdp(False)


def _get_attn_backend_class(backend: AttentionBackendEnum) -> type[AttentionBackend]:
    return backend.get_class()


def _retarget_dense_draft_backend(
    speculative_config: SpeculativeConfig,
) -> None:
    """Point a dense MLA draft at PPU's native fp8 FlashMLA decoder.

    Upstream's Kimi K3 config hook (``configure_dense_draft``) pins a dense
    EAGLE3/DSpark MLA draft to ``FLASHINFER_MLA`` on an fp8 KV cache: the draft
    holds no cache of its own, it keeps plain fp8 rows at the head of the
    target's merged pages. PPU has no FlashInfer, so that pin dies in the
    selector with "compute capability not supported".

    The dense FlashMLA now has an FP8 decode path on PPU -- the patched
    get_mla_metadata_dense_fp8 forwards to the sail get_mla_metadata, the
    _build_decode patch attaches a lazy FlashMLASchedMeta, and
    flash_mla_with_kvcache_fp8 folds the q/k scales into the sail dense kernel
    -- so the draft retargets to ``FLASHMLA``, the same native decoder the
    target model uses, instead of the previous ``TRITON_MLA`` fallback. Only the
    decode backend changes: the KV format, the page binding and
    ``kv_cache_dtype="fp8"`` stay exactly as upstream set them.
    """
    if (
        speculative_config.attention_backend is AttentionBackendEnum.FLASHINFER_MLA
        and speculative_config.kv_cache_dtype in ("fp8", "fp8_e4m3")
    ):
        logger.info(
            "Retargeting the dense %s draft from FLASHINFER_MLA (unavailable on "
            "PPU) to FLASHMLA; the fp8 KV rows and page binding are unchanged.",
            speculative_config.method,
        )
        speculative_config.attention_backend = AttentionBackendEnum.FLASHMLA


class _BackendCandidate(NamedTuple):
    backend_class: type[AttentionBackend]
    backend: AttentionBackendEnum
    priority: int


@cache
def _get_backend_priorities(
    use_mla: bool,
    device_capability: DeviceCapability,
    num_heads: int | None = None,
) -> list[AttentionBackendEnum]:
    """PPU attention backend preference order.

    Lazily resolved to avoid a circular import at module load time.
    """
    if use_mla:
        return [
            AttentionBackendEnum.FLASHMLA,
            AttentionBackendEnum.TRITON_MLA,
            AttentionBackendEnum.FLASHMLA_SPARSE,
        ]
    return [
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.FLEX_ATTENTION,
    ]


class PPUPlatform(CudaPlatformBase):
    """vLLM platform for PPU accelerators.

    ``_enum`` is deliberately ``PlatformEnum.CUDA`` rather than
    ``PlatformEnum.OOT``. This is a *compatibility declaration*, not an
    oversight, and it is the single most consequential decision in this plugin:

    * It makes ``current_platform.is_cuda()`` and ``is_cuda_alike()`` true, so
      the ~207 upstream call sites that gate CUDA code paths behave correctly on
      PPU. Declaring ``OOT`` would flip all of them onto non-CUDA paths, which is
      exactly why vLLM-MetaX has to vendor its own copies of the attention
      backends, MLA layers and fused-MoE stack.
    * It makes ``is_out_of_tree()`` false, so the four upstream ``is_out_of_tree``
      short-circuits that fire *before* the CUDA logic
      (``model_executor/custom_op.py``, ``fused_moe/oracle/unquantized.py``,
      ``distributed/parallel_state.py``, ``distributed/stateless_coordinator.py``)
      correctly fall through to the CUDA behaviour PPU wants.

    PPU is distinguished from real CUDA by ``current_platform.is_ppu()``,
    available here before general plugins run. The platform-predicate patch
    later adds the method to the upstream base for non-PPU platforms.

    See ``docs/developer_guide/architecture.md``.
    """

    _enum = PlatformEnum.CUDA
    device_name: str = "ppu"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"
    ray_device_key: str = "GPU"
    dist_backend: str = "nccl"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    ]

    @classmethod
    def device_control_id_to_physical_device_id(cls, device_id: str) -> int:
        if device_id.strip().startswith(("GPU-", "PPU-")):
            return get_hgml().index_by_uuid(device_id.strip())
        index = int(device_id)
        if index < 0:
            raise ValueError(f"Invalid PPU device ID {device_id!r}")
        return index

    @classmethod
    def _visible_physical_ids(cls) -> list[int] | None:
        visible = os.environ.get(cls.device_control_env_var)
        if visible is None:
            return None
        if not visible or visible.split(",", 1)[0] == "-1":
            return []

        entries = visible.split(",")
        numeric = all(entry.isascii() and entry.isdecimal() for entry in entries)
        uuids = all(
            entry.startswith(("GPU-", "PPU-"))
            and len(entry) > 4
            and not any(char.isspace() for char in entry)
            for entry in entries
        )
        if not (numeric or uuids):
            raise ValueError(
                f"Cannot resolve {cls.device_control_env_var}={visible!r} via HGML: "
                "expected only ordinals or only UUIDs"
            )
        indices = [cls.device_control_id_to_physical_device_id(e) for e in entries]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate PPU devices in {cls.device_control_env_var}")
        return indices

    @classmethod
    def _hgml_visible_ids(cls) -> range | list[int]:
        indices = cls._visible_physical_ids()
        if indices == []:
            return indices
        count = get_hgml().count()
        if indices is None:
            return range(count)
        if max(indices) >= count:
            raise ValueError(
                f"{cls.device_control_env_var} references an ordinal outside "
                f"HGML's {count} devices"
            )
        return indices

    @classmethod
    def device_count(cls) -> int:
        if torch.cuda.is_initialized():
            # Query the runtime count directly. Some Torch versions prefer
            # a management-library probe even after initialization.
            return torch._C._cuda_getDeviceCount()
        try:
            return len(cls._hgml_visible_ids())
        except (HgmlError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot determine visible PPU count before Torch initialization: {exc}"
            ) from exc

    @classmethod
    def _logical_to_torch_device_id(
        cls, device_id: int, assigned: list[int] | None
    ) -> int:
        if assigned is None:
            return device_id
        physical_id = assigned[device_id]
        visible_ids = cls._visible_physical_ids()
        if visible_ids is None:
            return physical_id
        if len(visible_ids) != cls.device_count() or physical_id not in visible_ids:
            raise ValueError(
                f"Cannot map assigned PPU {physical_id} to a Torch-visible ordinal "
                f"using {cls.device_control_env_var}"
            )
        return visible_ids.index(physical_id)

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        try:
            if device_id < 0:
                raise IndexError(f"Negative visible PPU ordinal {device_id}")
            if torch.cuda.is_initialized():
                if device_id >= cls.device_count():
                    raise IndexError(f"PPU ordinal {device_id} is not visible to Torch")
                return DeviceCapability(*torch.cuda.get_device_capability(device_id))
            index = cls._hgml_visible_ids()[device_id]
            return DeviceCapability(*get_hgml().capability(index))
        except (RuntimeError, IndexError, ValueError) as exc:
            logger.debug(
                "Cannot query capability of visible PPU %s: %s", device_id, exc
            )
            return None

    @classmethod
    def _get_logical_device_property(cls, device_id: int, property_name: str):
        from vllm.platforms.interface import get_assigned_physical_gpu_ids

        if device_id < 0:
            raise IndexError(f"Negative logical PPU ordinal {device_id}")
        initialized = torch.cuda.is_initialized()
        assigned = get_assigned_physical_gpu_ids()
        try:
            # Assigned IDs already identify a physical PPU, including devices
            # outside this process's mask. Unassigned IDs follow Torch's
            # visible ordering once the runtime has applied the mask.
            if not initialized or assigned is not None:
                if assigned is None and os.environ.get(cls.device_control_env_var):
                    index = cls._hgml_visible_ids()[device_id]
                else:
                    index = cls.device_id_to_physical_device_id(device_id)
                return getattr(get_hgml(), property_name)(index)
        except (HgmlError, IndexError, ValueError) as exc:
            if not initialized:
                raise RuntimeError(
                    f"Cannot query {property_name} of logical PPU {device_id} "
                    f"before Torch initialization: {exc}"
                ) from exc
            logger.debug(
                "HGML %s query for logical PPU %s failed: %s",
                property_name,
                device_id,
                exc,
            )

        visible_id = cls._logical_to_torch_device_id(device_id, assigned)
        if not 0 <= visible_id < cls.device_count():
            raise IndexError(f"Logical PPU {device_id} is not visible to Torch")
        return getattr(torch.cuda.get_device_properties(visible_id), property_name)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return cls._get_logical_device_property(device_id, "name")

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return get_hgml().uuid(cls.device_id_to_physical_device_id(device_id))

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return cls._get_logical_device_property(device_id, "total_memory")

    @classmethod
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        # A positive HGML peer status alone does not establish the guarantees
        # required by vLLM's CUDA custom all-reduce or NVLink fabric paths.
        return False

    @classmethod
    def is_confidential_compute(cls) -> bool:
        return False

    @classmethod
    def log_warnings(cls) -> None:
        # vLLM invokes this during platform import. Keep SDK initialization
        # deferred until the first device query.
        pass

    @classmethod
    def get_all_gpu_pci_bus_ids(cls) -> dict[int, str]:
        hgml = get_hgml()
        buses = {index: hgml.pci_bus_id(index) for index in range(hgml.count())}
        if not buses:
            raise HgmlError("HGML returned no PPU PCI bus IDs")
        return buses

    @classmethod
    def _get_physical_device_numa_node(cls, index: int) -> int | None:
        try:
            node = get_hgml().numa_node(index)
            cpulist = Path(f"/sys/devices/system/node/node{node}/cpulist")
            if cpulist.read_text().strip():
                return node
        except (HgmlError, OSError):
            pass
        return None

    @classmethod
    def get_device_numa_node(cls, device_id: int = 0) -> int | None:
        try:
            index = cls.device_id_to_physical_device_id(device_id)
        except (HgmlError, IndexError, ValueError):
            return None
        return cls._get_physical_device_numa_node(index)

    @classmethod
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        try:
            nodes = []
            indices = cls._hgml_visible_ids()
            if torch.cuda.is_initialized() and len(indices) != cls.device_count():
                return None
            for index in indices:
                node = cls._get_physical_device_numa_node(index)
                if node is None:
                    return None
                nodes.append(node)
            return nodes
        except (HgmlError, IndexError, ValueError):
            return None

    @classmethod
    def is_ppu(cls) -> bool:
        """Expose PPU identity even before general-plugin patches install.

        Direct imports of registered kernels can precede that lifecycle. Relying
        on its additive base-class patch makes upstream's __getattr__ return
        None, turning is_ppu() into a NoneType call at import time.
        """
        return True

    @classmethod
    def is_cumem_allocator_available(cls) -> bool:
        from vllm_sail.native.cumem import is_available

        return is_available()

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config
        if model_config is not None and model_config.enable_cumem_allocator:
            cache_config = vllm_config.cache_config
            if cache_config.enable_extensible_kv_cache is True:
                raise ValueError(
                    "Extensible KV cache bypasses the native HGGC cuMem pool. "
                    "Disable it when using the cuMem allocator on PPU."
                )
            # vLLM resolves the automatic default after this platform hook.
            cache_config.enable_extensible_kv_cache = False
        super().check_and_update_config(vllm_config)

    @classmethod
    def get_hisparse_backend_cls(cls) -> str | None:
        """HiSparse compute kernels are excluded from the PPU native corpus."""
        return None

    @classmethod
    def import_kernels(cls) -> None:
        """Load PPU's own compiled kernels, then let upstream try its own.

        vLLM funnels all kernel imports through this hook, which makes it the
        seam for the namespace handshake: a ``VLLM_TARGET_DEVICE=empty`` vLLM
        leaves ``torch.ops._C`` / ``_moe_C`` unclaimed, and PPU's extensions
        register into them so every ``vllm/_custom_ops.py`` wrapper resolves
        with no patching. See ``docs/developer_guide/kernels.md``.
        """
        from vllm_sail import _custom_ops as sail_ops
        from vllm_sail import native

        native.install()
        sail_ops.ensure_lora_ops_initialized()
        super().import_kernels()

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        from vllm_sail import _custom_ops as sail_ops

        sail_ops.ensure_lora_ops_initialized()
        super().pre_register_and_update(parser)

    @classmethod
    def get_punica_wrapper(cls) -> str:
        from vllm_sail import _custom_ops as sail_ops

        if sail_ops.ensure_lora_ops_initialized():
            return "vllm_sail.lora.punica_ppu.PunicaWrapperPPU"
        return super().get_punica_wrapper()

    @classmethod
    def get_valid_backends(
        cls,
        device_capability: DeviceCapability,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> tuple[
        list[_BackendCandidate],
        dict[AttentionBackendEnum, tuple[int, list[str]]],
    ]:
        """Validate PPU's backend preference order against the model config.

        Overridden rather than inherited because PPU's viable backend set is a
        strict subset of CUDA's: FlashInfer, CUTLASS-MLA and the cuDNN paths are
        not available on PPU, and offering them produces confusing "no valid
        backend" diagnostics.
        """
        valid_backends_priorities: list[_BackendCandidate] = []
        invalid_reasons: dict[AttentionBackendEnum, tuple[int, list[str]]] = {}

        backend_priorities = _get_backend_priorities(
            attn_selector_config.use_mla,
            device_capability,
            num_heads,
        )
        for priority, backend in enumerate(backend_priorities):
            try:
                backend_class = _get_attn_backend_class(backend)
                invalid_reasons_i = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except ImportError:
                invalid_reasons_i = ["ImportError"]
            if invalid_reasons_i:
                invalid_reasons[backend] = (priority, invalid_reasons_i)
            else:
                valid_backends_priorities.append(
                    _BackendCandidate(backend_class, backend, priority)
                )

        return valid_backends_priorities, invalid_reasons

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list[AttentionBackendEnum]:
        """Vision-encoder attention backends available on PPU."""
        if cls.has_device_capability(80):
            return [
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.TORCH_SDPA,
            ]
        return [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
            AttentionBackendEnum.TRITON_ATTN,
        ]

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        """Inject PPU defaults into the resolved vLLM config.

        This is the sanctioned hook for platform-specific config defaults, and
        it is why none of these settings needs a patch.
        """
        if vllm_config.parallel_config.use_ubatching:
            from vllm_sail.registry.simulated_router import uniform_simulation_enabled

            if uniform_simulation_enabled():
                raise ValueError(
                    "SAIL uniform routing simulation does not support microbatching. "
                    "Disable --enable-dbo and set --ubatch-size 1."
                )

        # Registering PPU custom ops here (rather than at plugin import) keeps
        # the registration after torch and the platform are both initialised.
        from vllm_sail import ops  # noqa: F401
        from vllm_sail.models.deepseek_v41.config import normalize_expert_dtype
        from vllm_sail.renderers.qwen4exp_mode import select_qwen4exp_mode

        normalize_expert_dtype(vllm_config)
        from vllm_sail.models.step5.expert_layout import validate_static_experts_config

        if validate_static_experts_config(
            vllm_config
        ) and not cls.has_device_capability(89):
            raise ValueError(
                "Static Step5 experts require PPU compute capability >= 8.9"
            )

        # Qwen4Exp checkpoints render chat through a native Python encoder when
        # they ship no Jinja template; default them to the out-of-tree renderer.
        select_qwen4exp_mode(vllm_config.model_config)

        if vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe" and (
            getattr(vllm_config.model_config.hf_text_config, "model_type", None)
            != "step5_mtp"
        ):
            import torch

            from vllm_sail.utils.deep_gemm_mega import (
                check_mega_moe_supported,
                mma_type_for_expert_dtype,
                resolve_expert_dtype,
                step5_uses_int8_w8a8,
            )

            config = vllm_config.model_config.hf_text_config
            device = torch.device("cuda", torch.cuda.current_device())
            expert_dtype = resolve_expert_dtype(vllm_config)
            quant_config = vllm_config.quant_config
            if (
                getattr(config, "model_type", None) == "glm5_next_text"
                and quant_config is not None
                and quant_config.get_name() in ("mxfp4", "compressed-tensors")
            ):
                mma_type = "fp4xfp4" if quant_config.get_name() == "mxfp4" else None
            elif (
                quant_config is not None
                and quant_config.get_name() == "mxfp4"
                and expert_dtype in ("fp4", "mxfp4")
                and _is_glm_dsa_or_draft(vllm_config)
            ):
                mma_type = "fp4xfp4"
            elif step5_uses_int8_w8a8(vllm_config):
                parallel = vllm_config.parallel_config
                if parallel.enable_eplb or parallel.eplb_config.num_redundant_experts:
                    raise ValueError("Step5 INT8 MegaMoE does not support EPLB")
                mma_type = mma_type_for_expert_dtype("int8")
            elif expert_dtype == "int8":
                # INT8 weights require SM80 kernels, not deferred floating-point validation.
                mma_type = mma_type_for_expert_dtype(expert_dtype)
                if vllm_config.parallel_config.enable_eplb:
                    from vllm_sail.utils.deep_gemm_mega import check_int8_mega_moe_eplb

                    check_int8_mega_moe_eplb(vllm_config)
            elif (
                getattr(config, "expert_dtype", None) in (None, "fp8")
                and quant_config is not None
                and quant_config.get_name() == "compressed-tensors"
            ):
                # Preserve main's per-projection FP8 validation in the actual expert layer.
                mma_type = None
            else:
                if getattr(config, "expert_dtype", "fp4") != "fp4":
                    raise ValueError(
                        "SAIL MegaMoE requires MXFP4 experts (expert_dtype=fp4) "
                        "or channelwise FP8 experts."
                    )
                mma_type = mma_type_for_expert_dtype(expert_dtype)
            check_mega_moe_supported(
                device,
                config.hidden_size,
                getattr(config, "moe_intermediate_size", None),
                mma_type,
            )
            if mma_type is not None:
                logger.info_once(
                    "SAIL DeepGEMM MegaMoE selected MMA type %s.", mma_type
                )

        compilation_config = vllm_config.compilation_config
        attention_config = vllm_config.attention_config

        # 0 disables CUDA-graph-time split-KV heuristics, which measurably helps
        # FA3 on PPU.
        attention_config.flash_attn_max_num_splits_for_cuda_graph = 0

        # Dispatch to PPU's sparse_attn_indexer implementation (registered as the
        # `ppu_sparse_attn_indexer` custom op).
        if "+sparse_attn_indexer" not in compilation_config.custom_ops:
            compilation_config.custom_ops.append("+sparse_attn_indexer")

        # Same for the glm5_next kpool indexer (additionally registers the
        # `ppu_sparse_attn_indexer_kpool` custom op via vllm_sail.ops).
        if "+sparse_attn_indexer_kpool" not in compilation_config.custom_ops:
            compilation_config.custom_ops.append("+sparse_attn_indexer_kpool")

        # Prefer the compiled dynamic_per_token_scaled_fp8_quant kernel over the
        # fused Triton kernel torch.compile generates from forward_native: on PPU
        # the compiled path is faster. Respect an explicit user opt-out.
        if (
            "-quant_fp8" not in compilation_config.custom_ops
            and "+quant_fp8" not in compilation_config.custom_ops
        ):
            compilation_config.custom_ops.append("+quant_fp8")

        # Model config hooks have already run, so a dense MLA draft on a hybrid
        # (KDA + MLA) DSA target has been pinned to a backend PPU cannot select.
        if vllm_config.speculative_config is not None:
            _retarget_dense_draft_backend(vllm_config.speculative_config)

    @classmethod
    def is_arch_support_pdl(cls) -> bool:
        return False

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        """PPU has no custom all-reduce kernel; use NCCL."""
        return False


def _is_glm_dsa_or_draft(vllm_config):
    """The GLM DSA draft shares its model type with other DeepSeek drafts."""
    config = vllm_config.model_config.hf_text_config
    model_type = getattr(config, "model_type", None)
    if model_type == "glm_moe_dsa":
        return True
    if model_type != "deepseek_mtp":
        return False
    target = getattr(vllm_config.speculative_config, "target_model_config", None)
    return target is not None and target.hf_text_config.model_type == "glm_moe_dsa"
