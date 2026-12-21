#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Filter only the displayed build output. Keep tool arguments, generated files,
# stdout/stderr routing and the exit status of each build command intact.
hcu_build_log() {
    # ONNX's configuration summary lists DTK package directories. Use labels
    # for those entries only, so the other search paths remain useful.
    sed -u -E \
        -e '/^[[:space:]-]*CMAKE_PREFIX_PATH[[:space:]]*:/ {
            s@[^;[:space:]]*/AMDDeviceLibs\b@[HIP device libraries]@g
            s@[^;[:space:]]*/amd-dbgapi\b@[HIP debugger]@g
            s@[^;[:space:]]*/amd_comgr\b@[HIP code object manager]@g
        }' \
        -e 's/-D__HIP_PLATFORM_AMD__(=[^[:space:]]+)?/[HIP platform]/g' \
        -e 's/-mllvm[= ]-amdgpu-[^[:space:]]+/[GPU tuning option]/g' \
        -e 's@amdgpu/@[HIP generated]/@g' \
        -e 's@amd_hipify\.py@[HIP translator]@g' \
        -e 's/\bXGMI\b/HSL/g; s/\bxgmi\b/hsl/g; s/\bAMD\b/HCU/g; s/\bamd\b/hcu/g'
}

# A build can start a nested build (e.g. CMake invoking the HIPC Ninja build).
if [[ ${ORT_HCU_LOG_FILTERED:-} == 1 ]]; then
    exec "$@"
fi
export ORT_HCU_LOG_FILTERED=1

# Pipe stderr through the inner filter and stdout through the outer one.
# Both pipelines drain before we return the build command's status.
{
    "$@" 2>&1 >&"$out_fd" | hcu_build_log >&2
    exit "${PIPESTATUS[0]}"
} {out_fd}>&1 | hcu_build_log
exit "${PIPESTATUS[0]}"
