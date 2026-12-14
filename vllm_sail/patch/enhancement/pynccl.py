# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""Keep basic PyNccl communication usable without PCCL suspend/resume APIs.

PPU's NCCL-compatible library may omit communicator memory suspension. Upstream
already tolerates those missing symbols on ROCm; PPU needs the same loader
policy. All other symbol requirements and the per-library caches stay upstream.

PPU also gathers packed uint16 MXFP4 scales through the byte-only collectives
because NCCL has no uint16 datatype.
"""

from __future__ import annotations

from vllm.distributed.device_communicators import pynccl as _pynccl
from vllm.distributed.device_communicators import pynccl_wrapper as _wrapper
from vllm.platforms import current_platform

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_WRAPPER = "vllm.distributed.device_communicators.pynccl_wrapper"
_COMMUNICATOR = "vllm.distributed.device_communicators.pynccl"
_upstream_suspend = _pynccl.PyNcclCommunicator.suspend


def _with_target_globals(fn):
    return bind_body(fn, _wrapper)


@patch(
    _WRAPPER,
    "NCCLLibrary.__init__",
    reason=(
        "SAIL's NCCL-compatible PCCL library may omit ncclCommSuspend and "
        "ncclCommResume. Upstream tolerates this only on ROCm, so loading "
        "the PPU library raises and silently disables PyNccl."
    ),
    remove_when=(
        "Upstream permits missing ncclCommSuspend/ncclCommResume on PPU, "
        "or the minimum supported SAIL SDK exports both symbols."
    ),
)
@_with_target_globals
def __init__(self, so_file: str | None = None):
    so_file = so_file or find_nccl_library()

    try:
        if so_file not in NCCLLibrary.path_to_dict_mapping:
            lib = ctypes.CDLL(so_file)
            NCCLLibrary.path_to_library_cache[so_file] = lib
        self.lib = NCCLLibrary.path_to_library_cache[so_file]
    except Exception as e:
        logger.error(
            "Failed to load NCCL library from %s. "
            "It is expected if you are not running on NVIDIA/AMD GPUs."
            "Otherwise, the nccl library might not exist, be corrupted "
            "or it does not support the current platform %s. "
            "If you already have the library, please set the "
            "environment variable VLLM_NCCL_SO_PATH"
            " to point to the correct nccl library path.",
            so_file,
            platform.platform(),
        )
        raise e

    if so_file not in NCCLLibrary.path_to_dict_mapping:
        _funcs: dict[str, Any] = {}
        for func in NCCLLibrary.exported_functions:
            try:
                f = getattr(self.lib, func.name)
                f.restype = func.restype
                f.argtypes = func.argtypes
                _funcs[func.name] = f
            except AttributeError:
                if func.name in [
                    "ncclCommWindowRegister",
                    "ncclCommWindowDeregister",
                ]:
                    if envs.VLLM_USE_NCCL_SYMM_MEM:
                        logger.warning_once(
                            "The symbol %s is not found in the NCCL "
                            "library %s. To enable VLLM_USE_NCCL_SYMM_MEM "
                            " please update your NCCL version to >= "
                            "2.27.03.",
                            func.name,
                            so_file,
                        )
                    if current_platform.is_rocm():
                        # Having an exception here on ROCm platform is
                        # not allowed during graph capturing
                        continue
                elif func.name == "ncclCommQueryProperties":
                    # Optional on NCCL versions older than 2.29.
                    continue
                elif func.name == "ncclGetLastError":
                    # Only used to enrich error messages.
                    continue
                elif func.name in ("ncclCommSuspend", "ncclCommResume"):
                    # RCCL doesn't export these; NCCL >= 2.29.7 does, and
                    # vLLM's CUDA path already requires that version.
                    # PyNcclCommunicator checks has_symbol() before
                    # calling either.
                    # PPU MODIFICATION: begin
                    if current_platform.is_rocm() or current_platform.is_ppu():
                        continue
                    # PPU MODIFICATION: end
                raise
        NCCLLibrary.path_to_dict_mapping[so_file] = _funcs
    self._funcs = NCCLLibrary.path_to_dict_mapping[so_file]


@patch(
    _COMMUNICATOR,
    "PyNcclCommunicator.suspend",
    reason=(
        "PPU must have both ncclCommSuspend and ncclCommResume before "
        "suspending a communicator; upstream checks only the former."
    ),
    remove_when=(
        "Upstream checks both suspend/resume symbols before suspension, "
        "or the minimum supported SAIL SDK exports both symbols."
    ),
)
def suspend(self):
    if current_platform.is_ppu() and not self.disabled and not self._suspended:
        if not all(
            self.nccl.has_symbol(name) for name in ("ncclCommSuspend", "ncclCommResume")
        ):
            _pynccl.logger.warning_once(
                "PCCL does not export both ncclCommSuspend and ncclCommResume; "
                "skipping communicator memory suspension on PPU."
            )
            return
    return _upstream_suspend(self)


_GATHER_REASON = (
    "PPU packs MXFP4 scales in uint16. NCCL gathers can move the same storage "
    "as uint8 with twice the element count."
)
_GATHER_REMOVE_WHEN = (
    "Upstream PyNccl supports gathering packed uint16 buffers on PPU."
)


def _with_communicator_globals(fn):
    return bind_body(fn, _pynccl)


@patch(
    _COMMUNICATOR,
    "PyNcclCommunicator.all_gather",
    reason=_GATHER_REASON,
    remove_when=_GATHER_REMOVE_WHEN,
)
@_with_communicator_globals
def all_gather(
    self,
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    stream: torch.Stream | None = None,
):
    if self.disabled:
        return
    # nccl communicator created on a specific device
    # will only work on tensors on the same device
    # otherwise it will cause "illegal memory access"
    assert input_tensor.device == self.device, (
        f"this nccl communicator is created to work on {self.device}, "
        f"but the input tensor is on {input_tensor.device}"
    )
    comm, nccl_stream = self._resolve_stream(stream)
    # PPU MODIFICATION: begin
    from vllm.platforms import current_platform

    count = input_tensor.numel()
    dtype = input_tensor.dtype
    if dtype == torch.uint16 and current_platform.is_ppu():
        count *= 2
        dtype = torch.uint8
    # PPU MODIFICATION: end
    self.nccl.ncclAllGather(
        buffer_type(input_tensor.data_ptr()),
        buffer_type(output_tensor.data_ptr()),
        # PPU MODIFICATION: begin
        count,
        ncclDataTypeEnum.from_torch(dtype),
        # PPU MODIFICATION: end
        comm,
        nccl_stream,
    )


@patch(
    _COMMUNICATOR,
    "PyNcclCommunicator.all_gatherv",
    reason=_GATHER_REASON,
    remove_when=_GATHER_REMOVE_WHEN,
)
@_with_communicator_globals
def all_gatherv(
    self,
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    sizes: list[int],
    stream: torch.Stream | None = None,
):
    if self.disabled:
        return
    # nccl communicator created on a specific device
    # will only work on tensors on the same device
    # otherwise it will cause "illegal memory access"
    assert input_tensor.device == self.device, (
        f"this nccl communicator is created to work on {self.device}, "
        f"but the input tensor is on {input_tensor.device}"
    )
    assert output_tensor.shape[0] == sum(sizes)
    comm, nccl_stream = self._resolve_stream(stream)
    # PPU MODIFICATION: begin
    from vllm.platforms import current_platform

    dtype = input_tensor.dtype
    count_multiplier = 1
    if dtype == torch.uint16 and current_platform.is_ppu():
        count_multiplier = 2
        dtype = torch.uint8
    # PPU MODIFICATION: end
    split_offset = 0
    self.nccl.ncclGroupStart()
    for root, split_size in enumerate(sizes):
        dst_slice = output_tensor[split_offset : split_offset + split_size]
        self.nccl.ncclBroadcast(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(dst_slice.data_ptr()),
            # PPU MODIFICATION: begin
            dst_slice.numel() * count_multiplier,
            ncclDataTypeEnum.from_torch(dtype),
            # PPU MODIFICATION: end
            root,
            comm,
            nccl_stream,
        )
        split_offset += split_size
    self.nccl.ncclGroupEnd()
