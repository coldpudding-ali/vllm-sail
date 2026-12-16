// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compatibility gates for sailify-generated sources.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#if defined(__cplusplus)
#include <type_traits>
#endif

// HG preprocessing does not reliably support __has_include.
#if defined(__HGGCCC__)
#define PPU_COMPAT_HAS_SDK
#elif defined(__has_include)
#if __has_include(<hggc.h>)
#define PPU_COMPAT_HAS_SDK
#endif
#endif

#ifdef PPU_COMPAT_HAS_SDK
#include <hggc.h>
#if defined(__cplusplus)
#include <acblas_v2.h>
#endif
#endif

// Use SDK scalar types for stock torch CUDA spellings.
#if defined(__HGGCCC__) && defined(__cplusplus)
#include <hggc_fp16.h>
#include <hggc_bf16.h>
#include <hggc_runtime_api.h>
#include <hggc_runtime_api.hpp>
#define __CUDA_FP16_H__
#define __CUDA_BF16_H__
typedef __ppu_bfloat16 __nv_bfloat16;
typedef __ppu_bfloat162 __nv_bfloat162;
typedef __ppu_bfloat16_raw __nv_bfloat16_raw;
typedef __ppu_bfloat162_raw __nv_bfloat162_raw;
#endif

#ifndef COMPATIBLE_VERSION
#define COMPATIBLE_VERSION 13000
#endif

#ifndef COMPATIBLE_RT_VERSION
#define COMPATIBLE_RT_VERSION COMPATIBLE_VERSION
#endif

#ifndef __COMPATIBLECC_VER_MAJOR__
#define __COMPATIBLECC_VER_MAJOR__ 13
#endif
#ifndef __COMPATIBLECC_VER_MINOR__
#define __COMPATIBLECC_VER_MINOR__ 0
#endif
#ifndef __COMPATIBLECC_VER_BUILD__
#define __COMPATIBLECC_VER_BUILD__ 0
#endif

// Device-only, like __CUDA_ARCH__: undefined during the host pass.
#if defined(__HGGC_ARCH__) && !defined(COMPATIBLE_ARCH)
#if __HGGC_ARCH__ == 100
#define COMPATIBLE_ARCH 800
#elif __HGGC_ARCH__ == 150
#define COMPATIBLE_ARCH 890
#elif __HGGC_ARCH__ == 170
#define COMPATIBLE_ARCH 900
#else
#define COMPATIBLE_ARCH __HGGC_ARCH__
#endif
#endif

// PDL (programmatic dependent launch) device APIs are not usable on ppu_17 yet:
// SDK 2.3.0-483ca6 links the clang/18 device bitcode whose
// __ppukernel_trigger_programmatic_launch_completion_void() emits
// llvm.ppu.pre.exit, and the ppu0017 backend has no ISel pattern for it
// (hgcc crashes: "LLVM ERROR: Cannot select: intrinsic %llvm.ppu.pre.exit").
// Keep PDL disabled for ppu_17 so the arch can build; correctness is unaffected,
// only the early-launch overlap optimisation is lost.
// TODO(ppu_17): drop this exclusion once the SDK provides the missing ISel.
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 170)
#define VLLM_SAIL_PDL_AVAILABLE 0
#else
#define VLLM_SAIL_PDL_AVAILABLE 1
#endif

// Host-side PDL launch attributes must agree with the device-side gates. The
// device intrinsics are compiled out on ppu_17 (VLLM_SAIL_PDL_AVAILABLE == 0
// above), but the host pass has no device architecture macro (__HGGC_ARCH__
// is device-only, like __CUDA_ARCH__), so each launch site cannot gate on the
// target generation itself. hgcc is the only compiler for these sources and
// always defines __HGGCCC__, so the host attribute is disabled for the whole
// PPU build: setting it to 0 is a no-op on 810E/890P (capability major 8 makes
// numAttrs 0 or the runtime ignores the attribute below SM90, and every
// current in-tree caller already passes enable_pdl == false), and it restores
// host/device agreement on V900, where a stale attribute would relax the
// dependency edge while the kernel no longer performs the PDL handshake.
// TODO(ppu_17): re-enable together with VLLM_SAIL_PDL_AVAILABLE once the SDK
// provides the missing ISel (then move this gate onto the device arch too).
#if defined(__HGGCCC__)
#define VLLM_SAIL_PDL_HOST_ALLOWED 0
#else
#define VLLM_SAIL_PDL_HOST_ALLOWED 1
#endif

// hgcc defines this only for device code, like __CUDA_ARCH_LIST__.
#ifndef COMPATIBLE_ARCH_LIST
#if defined(__HGGCCC__)
#if defined(COMPATIBLE_ARCH)
#define COMPATIBLE_ARCH_LIST COMPATIBLE_ARCH
#else
#define COMPATIBLE_ARCH_LIST 800
#endif
#endif
#endif

// CUDA-spelling compiler gates for stock torch.
#if defined(__HGGCCC__) && !defined(__CUDACC__)
#define __CUDACC__ 1
#define __CUDACC_VER_MAJOR__ __COMPATIBLECC_VER_MAJOR__
#define __CUDACC_VER_MINOR__ __COMPATIBLECC_VER_MINOR__
#define __CUDACC_VER_BUILD__ __COMPATIBLECC_VER_BUILD__
#endif
#if defined(__HGGC_ARCH__) && !defined(__CUDA_ARCH__)
#define __CUDA_ARCH__ COMPATIBLE_ARCH
#endif
