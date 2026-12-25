# SPDX-License-Identifier: Apache-2.0
"""Process-local bindings to the SAIL SDK's HGML management library."""

from __future__ import annotations

import ctypes as C
import os
from threading import Lock


class HgmlError(RuntimeError):
    """An HGML library, initialization, or query failure."""


class _Memory(C.Structure):
    _fields_ = [(name, C.c_ulonglong) for name in ("total", "free", "used")]


class _PciInfo(C.Structure):
    # hgmlPciInfo_t in hgml.h, including the trailing globalPpuId/snicProtoType.
    _fields_ = [
        ("bus_id_legacy", C.c_char * 16),
        ("domain", C.c_uint),
        ("bus", C.c_uint),
        ("device", C.c_uint),
        ("pci_device_id", C.c_uint),
        ("pci_subsystem_id", C.c_uint),
        ("bus_id", C.c_char * 28),
        ("global_ppu_id", C.c_uint),
    ]


class Hgml:
    def __init__(self) -> None:
        try:
            self._lib = C.CDLL("libhgml.so")
        except OSError as exc:
            raise HgmlError(f"Cannot load SAIL SDK libhgml.so: {exc}") from exc
        self._call("hgmlInit_v2", ())
        self._capabilities: dict[int, tuple[int, int]] = {}

    def _call(self, name: str, argtypes: tuple, *args) -> None:
        try:
            function = getattr(self._lib, name)
        except AttributeError as exc:
            raise HgmlError(f"SAIL SDK libhgml.so is missing {name}") from exc
        function.argtypes = argtypes
        function.restype = C.c_int
        status = function(*args)
        if status:
            raise HgmlError(f"{name} failed with HGML status {status}")

    def count(self) -> int:
        count = C.c_uint()
        self._call("hgmlDeviceGetCount_v2", (C.POINTER(C.c_uint),), C.byref(count))
        return count.value

    def _handle(self, index: int) -> C.c_void_p:
        if index < 0:
            raise IndexError(f"Negative HGML device index {index}")
        handle = C.c_void_p()
        self._call(
            "hgmlDeviceGetHandleByIndex_v2",
            (C.c_uint, C.POINTER(C.c_void_p)),
            index,
            C.byref(handle),
        )
        return handle

    def index_by_uuid(self, uuid: str) -> int:
        # CUDA accepts unique UUID prefixes. Match against the SDK UUIDs
        # locally so an ambiguous prefix never selects a device.
        matches = [
            index for index in range(self.count()) if self.uuid(index).startswith(uuid)
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one HGML match for device UUID {uuid!r}")
        return matches[0]

    def _string(self, name: str, index: int, size: int) -> str:
        value = C.create_string_buffer(size)
        self._call(
            name,
            (C.c_void_p, C.POINTER(C.c_char), C.c_uint),
            self._handle(index),
            value,
            size,
        )
        return value.value.decode()

    def name(self, index: int) -> str:
        return self._string("hgmlDeviceGetName", index, 64)

    def uuid(self, index: int) -> str:
        return self._string("hgmlDeviceGetUUID", index, 80)

    def capability(self, index: int) -> tuple[int, int]:
        if index not in self._capabilities:
            major, minor = C.c_int(), C.c_int()
            self._call(
                "hgmlDeviceGetHggcComputeCapability",
                (C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)),
                self._handle(index),
                C.byref(major),
                C.byref(minor),
            )
            self._capabilities[index] = (major.value, minor.value)
        return self._capabilities[index]

    def total_memory(self, index: int) -> int:
        memory = _Memory()
        self._call(
            "hgmlDeviceGetMemoryInfo",
            (C.c_void_p, C.POINTER(_Memory)),
            self._handle(index),
            C.byref(memory),
        )
        return memory.total

    def pci_bus_id(self, index: int) -> str:
        pci = _PciInfo()
        self._call(
            "hgmlDeviceGetPciInfo_v3",
            (C.c_void_p, C.POINTER(_PciInfo)),
            self._handle(index),
            C.byref(pci),
        )
        if not pci.bus_id:
            raise HgmlError(f"HGML returned no PCI bus ID for device {index}")
        return pci.bus_id.decode()

    def numa_node(self, index: int) -> int:
        node = C.c_uint()
        self._call(
            "hgmlDeviceGetNumaNodeId",
            (C.c_void_p, C.POINTER(C.c_uint)),
            self._handle(index),
            C.byref(node),
        )
        return node.value


_instance: Hgml | None = None
_lock = Lock()


def _after_fork() -> None:
    global _instance, _lock
    _instance = None
    _lock = Lock()


os.register_at_fork(after_in_child=_after_fork)


def get_hgml() -> Hgml:
    global _instance
    with _lock:
        if _instance is None:
            _instance = Hgml()
        return _instance
