# SPDX-License-Identifier: Apache-2.0
#
# Native build for the vllm-sail plugin.
#
# PPU is CUDA-free: device code is compiled by `hgcc` against HGGC headers, not
# by nvcc against CUDA headers. The `HG` language comes from t-head/cmake-hgcc.
#
# Everything that must be known before `project()` enables `HG` is set first --
# cmake-hgcc consumes those variables exactly once, at language-enable time.
#
# Invoked only by setup.py, and only after setup.py has confirmed hgcc exists:
# enabling `HG` without hgcc is a FATAL_ERROR with no recovery path.
#
# Design: docs/developer_guide/kernels.md

cmake_minimum_required(VERSION 3.26)

# ---------------------------------------------------------------------------
# cmake-hgcc discovery. Prefer an explicit checkout or an existing installation;
# fetch the pinned upstream revision when neither is configured. This must happen
# before project() enables the custom HG language.
# ---------------------------------------------------------------------------
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ResolveCmakeHgcc.cmake")
vllm_sail_resolve_cmake_hgcc()

# Default HG architecture list for the installed toolchain: ppu_17 joins only
# when the installed hgcc advertises the target (older SDK toolchains keep the
# pre-V900 list so unconfigured builds do not fail on an unknown target).
function(sail_default_hg_arch out_var)
  # PPU MODIFICATION: discover the compiler without pre-defining the result
  # variable (a normal variable set to "" shadows the find_program cache
  # entry and makes the search a no-op), and honour $ENV{HGCC} so a compiler
  # provided only through the environment or PATH is still probed.
  if(CMAKE_HG_COMPILER)
    set(_sail_hgcc "${CMAKE_HG_COMPILER}")
  elseif(NOT "$ENV{HGCC}" STREQUAL "")
    set(_sail_hgcc "$ENV{HGCC}")
  else()
    find_program(_sail_hgcc NAMES hgcc HINTS "$ENV{PPU_SDK}/bin" NO_CACHE)
  endif()
  set(_sail_hgcc_help "")
  set(_sail_hgcc_rc 1)
  if(_sail_hgcc)
    execute_process(COMMAND "${_sail_hgcc}" --help
      OUTPUT_VARIABLE _sail_hgcc_help
      ERROR_VARIABLE _sail_hgcc_help
      RESULT_VARIABLE _sail_hgcc_rc
      TIMEOUT 60)
  endif()
  if(_sail_hgcc_rc EQUAL 0 AND _sail_hgcc_help MATCHES "ppu_17")
    set(${out_var} "ppu_15;ppu_10;ppu_17" PARENT_SCOPE)
  else()
    set(${out_var} "ppu_15;ppu_10" PARENT_SCOPE)
  endif()
endfunction()

# ---------------------------------------------------------------------------
# HG language configuration. MUST precede project().
# ---------------------------------------------------------------------------
# Compile the ported corpus with HGGC's .hg source extension.

if(NOT CMAKE_HG_ARCHITECTURES)
  if(PYTORCH_SAIL_ARCH)
    set(CMAKE_HG_ARCHITECTURES "${PYTORCH_SAIL_ARCH}")
  elseif(DEFINED ENV{PYTORCH_SAIL_ARCH} AND NOT "$ENV{PYTORCH_SAIL_ARCH}" STREQUAL "")
    set(CMAKE_HG_ARCHITECTURES "$ENV{PYTORCH_SAIL_ARCH}")
  elseif(DEFINED ENV{VLLM_SAIL_HG_ARCH})
    set(CMAKE_HG_ARCHITECTURES "$ENV{VLLM_SAIL_HG_ARCH}")
  else()
    sail_default_hg_arch(CMAKE_HG_ARCHITECTURES)
  endif()
endif()
# setup.py resolves the environment once and passes both variables. Keep direct
# CMake invocations consistent too: Torch must not append a different -arch list.
string(REGEX REPLACE "[ \t\r\n]+" ";" CMAKE_HG_ARCHITECTURES "${CMAKE_HG_ARCHITECTURES}")
list(FILTER CMAKE_HG_ARCHITECTURES EXCLUDE REGEX "^$")
list(REMOVE_DUPLICATES CMAKE_HG_ARCHITECTURES)
if(NOT CMAKE_HG_ARCHITECTURES)
  sail_default_hg_arch(CMAKE_HG_ARCHITECTURES)
endif()
set(PYTORCH_SAIL_ARCH "${CMAKE_HG_ARCHITECTURES}")
message(STATUS "vllm-sail: HG and SAIL Torch architectures: ${CMAKE_HG_ARCHITECTURES}")
if(NOT DEFINED CMAKE_HG_STANDARD)
  set(CMAKE_HG_STANDARD 20)
endif()
set(CMAKE_HG_STANDARD_REQUIRED ON)

project(vllm_sail_native LANGUAGES CXX HG)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(HGGCToolkit REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# ---------------------------------------------------------------------------
# Torch. Found via the caller's Python, not via a bundled FindTorch.
# ---------------------------------------------------------------------------
if(NOT DEFINED TORCH_CMAKE_PREFIX)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import torch.utils; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
find_package(Torch REQUIRED)

# The PPU torch fork gates its CUDA-named stable-ABI entry points behind
# USE_CUDA, which is why a CUDA-free build still defines it. Mirrors the
# fork's own in-tree build.
set(PPU_DEFINES
  USE_PPU=1
  USE_SAIL=1
  PPU_SDK=1
  USE_CUDA=1
  USE_DISTRIBUTED=1)

# ---------------------------------------------------------------------------
# Source lists come from the upstream and plugin manifests through setup.py.
# CMake never globs.
# ---------------------------------------------------------------------------
function(ppu_add_extension target)
  cmake_parse_arguments(ARG "" "INCLUDE_ROOT" "SOURCES" ${ARGN})
  if(NOT ARG_SOURCES)
    message(STATUS "vllm-sail: ${target} has no sources; skipping")
    return()
  endif()
  Python_add_library(${target} MODULE WITH_SOABI ${ARG_SOURCES})
  # Resolve plugin headers within their owned tree before searching upstream.
  # Upstream targets use their generated include tree first.
  if(ARG_INCLUDE_ROOT)
    target_include_directories(${target} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/${ARG_INCLUDE_ROOT}")
  endif()
  target_include_directories(${target} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/upstream"
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
  target_compile_definitions(${target} PRIVATE ${PPU_DEFINES})
  # Supply sailify compatibility gates; SHELL: keeps the -include operand paired.
  target_compile_options(${target} PRIVATE
    "SHELL:-include ppu_compat.h")
  # cmake-hgcc emits the standard in CMAKE_HG_FLAGS during project(), but the
  # SAIL TorchConfig can append its own -std=c++17 afterwards. Target options
  # follow global flags, so keep the requested HG standard authoritative here.
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HG>:-std=c++${CMAKE_HG_STANDARD}>")
  # Upstream's FP8 conversion specializations are gated on ENABLE_FP8. The
  # native PPU SDK provides the HG equivalents translated by the port tool.
  target_compile_definitions(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HG>:ENABLE_FP8>")
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HG>:SHELL:-include ppu_kernel_compat.h>")
  # Match vLLM's get_torch_gpu_compiler_flags: its kernels require the SDK
  # half/BF16 operators and conversions that Torch's extension defaults disable.
  # Override only these targets, after Torch's global CMAKE_HG_FLAGS.
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HG>:-U__HGGC_NO_HALF_OPERATORS__>"
    "$<$<COMPILE_LANGUAGE:HG>:-U__HGGC_NO_HALF_CONVERSIONS__>"
    "$<$<COMPILE_LANGUAGE:HG>:-U__HGGC_NO_HALF2_OPERATORS__>"
    "$<$<COMPILE_LANGUAGE:HG>:-U__HGGC_NO_BFLOAT16_CONVERSIONS__>")
  # Avoid the extended-lambda device builtin during host compilation.
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HG>:-U__HGGCCC_EXTENDED_LAMBDA__>")
  target_link_libraries(${target} PRIVATE
    torch
    HGGC::toolkit)
  set_target_properties(${target} PROPERTIES
    HG_ARCHITECTURES "${CMAKE_HG_ARCHITECTURES}"
    HG_STANDARD "${CMAKE_HG_STANDARD}"
    LIBRARY_OUTPUT_DIRECTORY "${PPU_EXT_OUTPUT_DIR}")
  message(STATUS "vllm-sail: ${target} <- ${ARG_SOURCES}")
endfunction()

# Ported upstream kernels. These claim upstream's own op namespaces
# (_C, _C_cache_ops, _C_cuda_utils, _moe_C) -- see spec section 3.2.
ppu_add_extension(_upstream_C SOURCES ${PPU_UPSTREAM_EXT_SRC})
# Upstream guards both the declaration and schema/CUDA implementation binding.
# The independently built HGGC corpus must enable them as well as compile the TU.
target_compile_definitions(_upstream_C PRIVATE VLLM_ENABLE_FUSED_GDN_DECODE=1)
# Tune the 16-head BF16 prefill pipeline independently of the decode and selector TUs.
set_property(SOURCE csrc/plugin/step5/step5_native_prefill_h16.hg APPEND PROPERTY COMPILE_OPTIONS
  -O3
  -mllvm -ppu-max-vreg-count=256
  -mllvm -ppu-sink-matrix-addr=true
  -mllvm -ppu-max-alloca-byte-size=320
  -mllvm -ppu-sink-async-addr=true
  -mllvm -ppu-sink-load-addr=true
  -mllvm -ppu-sink-store-addr=true
  -mllvm -ppu-alloca-half-ldst-simplify=true
  -mllvm -ppu-force-warpage=true
  -mllvm -ppu-force-vregrr=true)

ppu_add_extension(_upstream_moe_C SOURCES ${PPU_UPSTREAM_MOE_EXT_SRC})

# Plugin-owned HGGC kernels and stable-ABI bindings, under private _ppu_* namespaces.
set_property(SOURCE csrc/plugin/step5/step5_dsa_fp8_prefill.hg PROPERTY COMPILE_OPTIONS
  -O3 --use_fast_math
  -mllvm -ppu-max-vreg-count=256
  -mllvm -ppu-sink-matrix-addr=true
  -mllvm -ppu-sink-async-addr=true
  -mllvm -ppu-sink-load-addr=true
  -mllvm -ppu-sink-store-addr=true
  -mllvm -ppu-max-alloca-byte-size=320
  -mllvm -ppu-alloca-half-ldst-simplify=true
  -mllvm -ppu-force-warpage=true
  -mllvm -ppu-force-vregrr=true)
# The Zhenwu 810E SM80 DSA attention pipeline is tuned with aggregate sinking; its
# ppu.tc01 instructions are excluded from the ppu_15 pass inside the source.
set_property(SOURCE csrc/plugin/step5/step5_dsa_attention_sm80.hg PROPERTY COMPILE_OPTIONS
  -mllvm -ppu-sink-aggre=true)
ppu_add_extension(_C
  INCLUDE_ROOT csrc/plugin
  SOURCES ${PPU_PLUGIN_EXT_SRC})
ppu_add_extension(_moe_C
  INCLUDE_ROOT csrc/plugin
  SOURCES ${PPU_PLUGIN_MOE_EXT_SRC})

Python_add_library(_cumem_allocator MODULE WITH_SOABI ${PPU_PLUGIN_CUMEM_EXT_SRC})
target_link_libraries(_cumem_allocator PRIVATE HGGC::hggc HGGC::hggcrt)
set_target_properties(_cumem_allocator PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${PPU_EXT_OUTPUT_DIR}")
