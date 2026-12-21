#! /usr/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Syncs so → onnxruntime/capi, rebuilds+installs wheel, packs .run, then
# installs the .run into DTK (default /opt/dtk; override ORT_DTK_INSTALL_PATH).
# Skip DTK step: ORT_SKIP_DTK_INSTALL=1
#
# Can be run from repo root or build/Linux/Release (auto-cd). Override:
#   ORT_BUILD_RELEASE=/path/to/build/Linux/Release
#
# Before install: if DTK already has ORT, or pip has onnxruntime, uninstall/clean;
# always drop stale onnxruntime-*.run and rebuild the package.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# hcu/Linux/Release/packInstall.sh → repo root; also OK if copied into build/Linux/Release.
ORT_ROOT="$(cd "${_SCRIPT_DIR}/../../.." && pwd)"
HCU_REL="${ORT_ROOT}/hcu/Linux/Release"
export ORT_HCU_BUILD=1

newest_file() {
  local candidate newest=""
  for candidate in "$@"; do
    if [[ -f "$candidate" && ( -z "$newest" || "$candidate" -nt "$newest" ) ]]; then
      newest="$candidate"
    fi
  done
  printf '%s\n' "$newest"
}

_ort_is_release_dir() {
  local d="${1}"
  [ -f "${d}/libonnxruntime_providers_rocm.so" ] || [ -f "${d}/libonnxruntime.so" ] || \
    [ -f "${d}/ort_fa_so_name.txt" ]
}

RELEASE_DIR=""
if [ -n "${ORT_BUILD_RELEASE:-}" ]; then
  RELEASE_DIR="$(cd "${ORT_BUILD_RELEASE}" && pwd)"
elif _ort_is_release_dir "$(pwd)"; then
  RELEASE_DIR="$(pwd)"
elif _ort_is_release_dir "${ORT_ROOT}/build/Linux/Release"; then
  RELEASE_DIR="${ORT_ROOT}/build/Linux/Release"
elif _ort_is_release_dir "${_SCRIPT_DIR}" && [ "${_SCRIPT_DIR}" != "${HCU_REL}" ]; then
  # Script was copied into the build tree.
  RELEASE_DIR="${_SCRIPT_DIR}"
fi

if [ -z "${RELEASE_DIR}" ] || ! _ort_is_release_dir "${RELEASE_DIR}"; then
  echo "ERROR: cannot find build/Linux/Release with ORT libs." >&2
  echo "  Build first, or: ORT_BUILD_RELEASE=/path/to/build/Linux/Release $0" >&2
  exit 1
fi

cd "${RELEASE_DIR}"
echo "Using Release dir: ${RELEASE_DIR}"

CAPI_DIR="${RELEASE_DIR}/onnxruntime/capi"
mkdir -p "${CAPI_DIR}"

DTK_DEST="${ORT_DTK_INSTALL_PATH:-${ROCM_PATH:-${DTKROOT:-/opt/dtk}}}"

_ort_clean_python() {
  if pip3 show onnxruntime >/dev/null 2>&1; then
    echo "Found pip onnxruntime; uninstalling..."
    pip3 uninstall -y onnxruntime >/dev/null 2>&1 || true
  else
    echo "No pip onnxruntime package (or metadata only)."
  fi
  # Hard-clean leftovers: pip metadata can linger after files were deleted,
  # which yields "Can't uninstall ... No files were found to uninstall."
  local _pyver
  _pyver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  local _sp
  for _sp in \
    "/usr/local/lib/python${_pyver}/site-packages" \
    "/usr/lib/python${_pyver}/site-packages" \
    "${HOME}/.local/lib/python${_pyver}/site-packages"
  do
    [ -d "${_sp}" ] || continue
    rm -rf "${_sp}/onnxruntime" \
           "${_sp}"/onnxruntime-*.dist-info \
           "${_sp}"/onnxruntime-*.egg-info \
           "${_sp}"/~onnxruntime* 2>/dev/null || true
  done
}

_ort_clean_dtk() {
  local root="${1}"
  local hit=0
  if [ -d "${root}/onnxruntime" ]; then hit=1; fi
  if ls "${root}/lib"/libonnxruntime*.so >/dev/null 2>&1; then hit=1; fi
  if ls "${root}/lib"/libonnxruntime-multi-head-attention*.so >/dev/null 2>&1; then hit=1; fi
  if [ -f "${root}/bin/onnxruntime_perf_test" ] || \
     [ -f "${root}/bin/onnx_test_runner" ] || \
     [ -f "${root}/bin/onnxruntime_test_all" ]; then
    hit=1
  fi
  if [ "${hit}" -eq 0 ]; then
    echo "No ORT install detected under ${root}; skip DTK clean."
    return 0
  fi
  echo "Found ORT under ${root}; removing..."
  rm -rf "${root}/onnxruntime"
  # ORT libs only — do NOT touch MIGraphX libmulti-head-attention.so (unprefixed).
  rm -f "${root}/lib"/libonnxruntime.so \
        "${root}/lib"/libonnxruntime.so.* \
        "${root}/lib"/libonnxruntime_providers_*.so \
        "${root}/lib"/libonnxruntime-multi-head-attention*.so
  rm -f "${root}/bin/onnxruntime_perf_test" \
        "${root}/bin/onnx_test_runner" \
        "${root}/bin/onnxruntime_test_all"
  rm -f "${root}/include/cpu_provider_factory.h" \
        "${root}/include/onnxruntime_c_api.h" \
        "${root}/include/onnxruntime_cxx_api.h" \
        "${root}/include/onnxruntime_cxx_inline.h" \
        "${root}/include/onnxruntime_run_options_config_keys.h" \
        "${root}/include/onnxruntime_session_options_config_keys.h" \
        "${root}/include/onnxruntime_float16.h" \
        "${root}/include/provider_options.h"
  echo "DTK ORT clean done: ${root}"
}

# Check the expected library before replacing an existing installation.
_fa=libonnxruntime-multi-head-attention-hipc.so
if [[ -f ort_fa_so_name.txt && ! -s "$_fa" ]]; then
  echo "Missing HIPC library: $_fa. Rebuild the ROCm provider before packaging." >&2
  exit 1
fi

# --- pre-clean: DTK ORT + pip package ---
_ort_clean_dtk "${DTK_DEST}"
_ort_clean_python

# --- stage shared libs into package capi ---
for _so in \
  libonnxruntime_providers_rocm.so \
  libonnxruntime_providers_shared.so \
  libonnxruntime_providers_migraphx.so \
  onnxruntime_pybind11_state.so
do
  [ -f "${_so}" ] && cp -f "${_so}" "${CAPI_DIR}/"
done
if [[ -f "$_fa" ]]; then
  cp -f "$_fa" "${CAPI_DIR}/"
fi

cp -f "${ORT_ROOT}"/{LICENSE,ThirdPartyNotices.txt,THIRD_PARTY_NOTICES.md} "${RELEASE_DIR}/onnxruntime/"
# Incremental builds may still contain an older version of the package initializer.
cp -f "${ORT_ROOT}/onnxruntime/__init__.py" "${RELEASE_DIR}/onnxruntime/"
python3 "${ORT_ROOT}/setup.py" bdist_wheel --use_rocm --use_migraphx
WHL="$(newest_file dist/onnxruntime-*.whl)"
if [[ -z "$WHL" ]]; then
  echo "ERROR: no onnxruntime wheel generated in dist/" >&2
  exit 1
fi
# Clean again right before pip install (setup.py / staging may leave stale trees).
_ort_clean_python
pip3 install --force-reinstall --no-cache-dir --no-deps "${WHL}"

# --- always refresh pack scripts; drop old .run and repack ---
cp -f "${HCU_REL}/GetPackage.sh" "${HCU_REL}/getRun.sh" "${HCU_REL}/install.sh" .
chmod +x GetPackage.sh getRun.sh install.sh
if ls onnxruntime-*.run >/dev/null 2>&1; then
  echo "Existing .run found; removing and repacking..."
  rm -f onnxruntime-*.run
fi
# getRun.sh also rm -f onnxruntime-*.run and rebuilds via GetPackage.sh
bash getRun.sh
echo "wheel: ${WHL}"

RUN_FILE="$(newest_file onnxruntime-*.run)"
if [ -z "${RUN_FILE}" ]; then
  echo "WARNING: no onnxruntime-*.run generated; skip DTK install" >&2
elif [ "${ORT_SKIP_DTK_INSTALL:-0}" = "1" ]; then
  echo "ORT_SKIP_DTK_INSTALL=1: skip installing ${RUN_FILE} into DTK"
elif [ -n "${ORT_DTK_INSTALL_PATH:-}" ]; then
  # Explicit path: non-interactive install (CI / scripted).
  echo "Installing ${RUN_FILE} → ${ORT_DTK_INSTALL_PATH}"
  printf '%s\n' "${ORT_DTK_INSTALL_PATH}" | "./${RUN_FILE}"
  echo "DTK install done: ${ORT_DTK_INSTALL_PATH}"
elif [ -t 0 ] && [ -t 1 ]; then
  # Interactive: install.sh prompts for path (30s timeout / Enter → /opt/dtk).
  echo "About to install ${RUN_FILE} (30s to enter path, else /opt/dtk)."
  "./${RUN_FILE}"
  echo "DTK install done."
else
  # No TTY: same default as prompt timeout.
  echo "No TTY: installing ${RUN_FILE} → ${DTK_DEST}"
  printf '%s\n' "${DTK_DEST}" | "./${RUN_FILE}"
  echo "DTK install done: ${DTK_DEST}"
fi
