#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Check the actual archive, not just its presence: an LFS pointer is a text file.
check_archive() {
    if [[ ! -f "$1" ]] || ! gzip -t -- "$1" 2>/dev/null; then
        echo "Missing or invalid archive: $1. Run git lfs pull before building offline." >&2
        return 1
    fi
}

deps_archive=cmake/onnxruntimefiles_v1_22_2.tar.gz
external_archive=cmake/external/onnxruntimefile.tar.gz
if [[ ! -d /data/onnxruntimefiles_v1_22_2 ]]; then
    check_archive "$deps_archive" || exit 1
fi
if [[ ! -d cmake/external/onnxruntimefile ]]; then
    check_archive "$external_archive" || exit 1
fi

#step1:激活环境
# shellcheck source=/dev/null
source /opt/dtk/env.sh || exit 1
export ORT_HCU_BUILD=1

# DTK 26.04.2+ 自带 flatbuffers 25.x，避免 CMake find_package 误用该版本
# （ORT 生成头文件锁定 23.5.26，见 cmake/external/onnxruntime_external_deps.cmake）
unset flatbuffers_DIR

# 容器内常以 root 编译，避免 setuptools_scm 因 dubious ownership 导致 bdist_wheel 失败
git config --global --add safe.directory "$(pwd)" 2>/dev/null || true

#step2:检测dtk环境并且更改
export amd_comgr_DIR=${ROCM_PATH}/lib64/cmake
ort_llvm14_path=${ROCM_PATH}/llvm/lib/clang/14.0.0
ort_llvm15_path=${ROCM_PATH}/llvm/lib/clang/15.0.0
ort_llvm17_path=${ROCM_PATH}/llvm/lib/clang/17.0.0

if [ -d "${ort_llvm14_path}" ]; then
    echo "llvm version is 14.0.0"
    if [ ! -d "${ort_llvm14_path}/../lib" ]; then
        ln -s "${ort_llvm14_path}/lib" "${ROCM_PATH}/llvm/lib/clang/lib"
    fi
fi

if [ -d "${ort_llvm15_path}" ]; then
    echo "llvm version is 15.0.0"
    if [ ! -d "${ort_llvm15_path}/../lib" ]; then
        ln -s "${ort_llvm15_path}/lib" "${ROCM_PATH}/llvm/lib/clang/lib"
    fi
fi

if [ -d "${ort_llvm17_path}" ]; then
    echo "llvm version is 17.0.0"
    if [ ! -d "${ort_llvm17_path}/../lib" ]; then
        ln -s "${ort_llvm17_path}/lib" "${ROCM_PATH}/llvm/lib/clang/lib"
    fi
fi

#安装必要的Python安装包用于编译生成whl包
echo "Installing Python build dependencies..."
pip3 install -r requirements-dev.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || exit 1

#假如/data文件夹不存在，则会创建该文件夹
if [ ! -d "/data" ]; then
   mkdir /data || exit 1
fi

#假如/data/onnxruntimefiles不存在则会解压一份
if [ ! -d "/data/onnxruntimefiles_v1_22_2" ]; then
   tar -xzf "$deps_archive" -C /data/ || exit 1
fi

if [ ! -d "./cmake/external/onnxruntimefile" ]; then
   tar -xzf "$external_archive" -C ./cmake/external/ || exit 1
fi

if [ ! -d "./build/Linux/Release" ]; then
   mkdir -p build/Linux || exit 1
   cp -R hcu/Linux/Release build/Linux/ || exit 1
fi

# HIPC uses the pinned public FlashAttention sources, including explicit masks.
# hipc GPU archs default gfx936,gfx938 — override: export ORT_FA_HIPC_GFX=936,938
# (use commas; ';' breaks Makefile ExternalProject command lines)
# Do NOT set AUDITWHEEL_PLAT on this DTK host — manylinux_2_28 repair fails (glibc/GLIBCXX too new).
export onnxruntime_ROCM_FA_BACKEND="${onnxruntime_ROCM_FA_BACKEND:-hipc}"
export ORT_FA_HIPC_GFX="${ORT_FA_HIPC_GFX:-936,938}"

# NOTE: --cmake_extra_defines must be space-separated KV pairs (not "a=1;b=2").
# Semicolon form collapses into one -D and fails to override CACHE (e.g. FA backend).
bash ./tools/ci_build/hcu_build.sh bash ./build.sh --config Release --build_wheel --skip_submodule_sync --update --build \
  --build_shared_lib --parallel --allow_running_as_root \
  --use_rocm --rocm_home="${ROCM_PATH}" --use_migraphx --migraphx_home="${ROCM_PATH}" \
  --cmake_extra_defines \
    onnxruntime_USE_HCU=ON \
    onnxruntime_USE_ROCM_NHWC_OPS=ON \
    ONNXRUNTIME_VERSION="$(cat ./VERSION_NUMBER)" \
    onnxruntime_ROCM_FA_BACKEND="${onnxruntime_ROCM_FA_BACKEND}" \
    onnxruntime_USE_ROCM_FLASH_ATTENTION=ON \
    onnxruntime_USE_HIPDNN=ON || exit $?

#编译c++的so文件；随后同步 capi、装 wheel、打 .run 并装进 DTK
#（packInstall 会自动定位 build/Linux/Release；ORT_SKIP_DTK_INSTALL=1 可跳过 DTK）
bash ./tools/ci_build/hcu_build.sh make -j128 -C ./build/Linux/Release || exit $?
bash ./hcu/Linux/Release/packInstall.sh
