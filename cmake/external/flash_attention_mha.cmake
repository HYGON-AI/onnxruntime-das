# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Build the torch-free HIPC forward kernels and bridge from one pinned checkout.
include(FetchContent)
include(ExternalProject)

set(_ORT_FA_BACKEND "hipc")
set(ORT_FA_GIT_HEAD "${DEP_SHA1_flash_attention_hipc}")
string(LENGTH "${ORT_FA_GIT_HEAD}" _ORT_FA_SHA_LENGTH)
if(NOT DEP_URL_flash_attention_hipc OR NOT _ORT_FA_SHA_LENGTH EQUAL 40 OR
   NOT ORT_FA_GIT_HEAD MATCHES "^[0-9a-fA-F]+$")
  message(FATAL_ERROR "Pin flash_attention_hipc to a full Git commit in cmake/deps.txt")
endif()

# Call FetchContent directly: the ORT wrapper drops empty GIT_SUBMODULES.
# HIPC does not use the repository's other backends or their submodules.
message(STATUS "FlashAttention: ${DEP_URL_flash_attention_hipc} @ ${ORT_FA_GIT_HEAD}")
FetchContent_Declare(flash_attention_hipc
  GIT_REPOSITORY "${DEP_URL_flash_attention_hipc}"
  GIT_TAG "${ORT_FA_GIT_HEAD}"
  GIT_SUBMODULES ""
  GIT_PROGRESS TRUE
  EXCLUDE_FROM_ALL
)
FetchContent_GetProperties(flash_attention_hipc)
if(NOT flash_attention_hipc_POPULATED)
  FetchContent_Populate(flash_attention_hipc)
endif()
set(ORT_FA_SOURCE_DIR "${flash_attention_hipc_SOURCE_DIR}")
if(NOT EXISTS "${ORT_FA_SOURCE_DIR}/csrc/flash_attn_hipc/flash_hg_bridge.h")
  message(FATAL_ERROR "Missing HIPC bridge in ${ORT_FA_SOURCE_DIR}")
endif()

set(FA_BUILD_DIR "${CMAKE_BINARY_DIR}/flash-attention-hipc")
if(NOT CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(_fa_lib_out "${CMAKE_BINARY_DIR}")
else()
  set(_fa_lib_out "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
endif()
file(MAKE_DIRECTORY "${_fa_lib_out}")
file(MAKE_DIRECTORY "${FA_BUILD_DIR}")

set(ORT_FA_SO_NAME "libonnxruntime-multi-head-attention-hipc.so")
set(MHA_LIB_PATH "${FA_BUILD_DIR}/${ORT_FA_SO_NAME}")
set(MHA_BUILD_LIB "${_fa_lib_out}/${ORT_FA_SO_NAME}")

# Record so name for setup.py / packaging.
file(WRITE "${CMAKE_BINARY_DIR}/ort_fa_so_name.txt" "${ORT_FA_SO_NAME}\n")

# HEAD stamp: content change triggers ExternalProject rebuild.
set(_ORT_FA_HEAD_FILE "${CMAKE_BINARY_DIR}/fa_head.txt")
configure_file(
  "${PROJECT_SOURCE_DIR}/external/fa_head.txt.in"
  "${_ORT_FA_HEAD_FILE}"
  @ONLY
)

set(FA_ROCM_PATH "$ENV{ROCM_PATH}")
if(NOT FA_ROCM_PATH)
  set(FA_ROCM_PATH "/opt/dtk")
endif()

message(STATUS "FlashAttention: backend=${_ORT_FA_BACKEND} so=${ORT_FA_SO_NAME} BINARY_DIR=${FA_BUILD_DIR}")

# hipc / scheme B — default gfx936+gfx938 (same 768-VGPR family; multi --offload-arch).
# Use COMMA separators for --gfx (Makefile/sh treats ';' as command separator).
# Override: ORT_FA_HIPC_GFX=936,938  or  MHA_GPU_ARCHS=gfx936;gfx938
set(_ORT_FA_HIPC_GFX "936,938")
if(DEFINED ENV{ORT_FA_HIPC_GFX} AND NOT "$ENV{ORT_FA_HIPC_GFX}" STREQUAL "")
  set(_ORT_FA_HIPC_GFX "$ENV{ORT_FA_HIPC_GFX}")
elseif(DEFINED ENV{MHA_GPU_ARCHS} AND NOT "$ENV{MHA_GPU_ARCHS}" STREQUAL "")
  set(_ORT_FA_HIPC_GFX "$ENV{MHA_GPU_ARCHS}")
  string(REPLACE "gfx" "" _ORT_FA_HIPC_GFX "${_ORT_FA_HIPC_GFX}")
endif()
string(REPLACE ";" "," _ORT_FA_HIPC_GFX "${_ORT_FA_HIPC_GFX}")
message(STATUS "FlashAttention hipc GFX: ${_ORT_FA_HIPC_GFX}")

if(NOT Python3_EXECUTABLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

ExternalProject_Add(ort_flash_attention_build
  SOURCE_DIR "${ORT_FA_SOURCE_DIR}"
  BINARY_DIR "${FA_BUILD_DIR}"
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  PATCH_COMMAND ""
  CONFIGURE_COMMAND ""
  BUILD_COMMAND
    ${CMAKE_COMMAND} -E env
      "ROCM_PATH=${FA_ROCM_PATH}"
      "PATH=${FA_ROCM_PATH}/bin:${FA_ROCM_PATH}/aillvm/bin:${FA_ROCM_PATH}/llvm/bin:$ENV{PATH}"
      "FLASH_ATTN_HG_COMPILER=${FA_ROCM_PATH}/bin/aicc"
      "ORT_HCU_BUILD=$<BOOL:${onnxruntime_USE_HCU}>"
      "MAX_JOBS=$ENV{MAX_JOBS}"
      "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/external/build_fa_hipc.py"
        --fa-src "${ORT_FA_SOURCE_DIR}"
        # Ninja's HIP rules do not track included headers. Keep objects from
        # different FA revisions separate when the kernel ABI changes.
        --build-dir "${FA_BUILD_DIR}/${ORT_FA_GIT_HEAD}"
        --out-so "${MHA_LIB_PATH}"
        --gfx "${_ORT_FA_HIPC_GFX}"
        --version-script "${PROJECT_SOURCE_DIR}/external/fa_hipc_exports.map"
  INSTALL_COMMAND
    ${CMAKE_COMMAND} -E copy_if_different "${MHA_LIB_PATH}" "${MHA_BUILD_LIB}"
  BUILD_BYPRODUCTS "${MHA_LIB_PATH}" "${MHA_BUILD_LIB}"
  BUILD_ALWAYS FALSE
  USES_TERMINAL_BUILD TRUE
)

ExternalProject_Add_StepDependencies(ort_flash_attention_build build "${_ORT_FA_HEAD_FILE}")

add_library(multi-head-attention SHARED IMPORTED GLOBAL)
set_target_properties(multi-head-attention PROPERTIES
  IMPORTED_LOCATION "${MHA_BUILD_LIB}")
# Do not set IMPORTED_NO_SONAME: linker records ELF SONAME into NEEDED.
add_dependencies(multi-head-attention ort_flash_attention_build)

install(FILES "${MHA_LIB_PATH}" DESTINATION ${CMAKE_INSTALL_LIBDIR})

# fa_build_info for ORT (SHA/backend) — single TU to avoid rebuilding whole providers.
set(_ORT_FA_BUILD_INFO_CC "${CMAKE_BINARY_DIR}/fa_build_info.cc")
configure_file(
  "${PROJECT_SOURCE_DIR}/external/fa_build_info.cc.in"
  "${_ORT_FA_BUILD_INFO_CC}"
  @ONLY
)
set(ORT_FA_BUILD_INFO_CC "${_ORT_FA_BUILD_INFO_CC}" CACHE INTERNAL "fa_build_info.cc path")
set(ORT_FA_BACKEND_NAME "${_ORT_FA_BACKEND}" CACHE INTERNAL "FA backend name")
set(ORT_FA_SO_NAME "${ORT_FA_SO_NAME}" CACHE INTERNAL "FA shared library basename")
