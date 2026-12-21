#! /usr/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

# Repo root = build/Linux/Release -> ../../..
ORT_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
# When run from a copied script under build/, dirname is build/Linux/Release → still ../../.. = repo root.

COMMIT="$(git -C "${ORT_ROOT}" rev-parse --short=8 HEAD 2>/dev/null || true)"
if [ -z "${COMMIT}" ]; then
  COMMIT="nogit"
fi

DTK_ROOT="${ROCM_PATH:-${DTKROOT:-/opt/dtk}}"
DTK_VER=""
if [ -f "${DTK_ROOT}/.dtk_version" ]; then
  # e.g. DTK-26.04.2-beta-bugfix-0714-ubuntu20.04 → 26.04.2
  _raw="$(head -1 "${DTK_ROOT}/.dtk_version" | tr -d '\r')"
  _raw="${_raw#DTK-}"
  DTK_VER="$(printf '%s' "${_raw}" | sed -E 's/^([0-9]+(\.[0-9]+){1,2}).*/\1/')"
fi
if [ -z "${DTK_VER}" ]; then
  # Fallback: basename of resolved DTK path, e.g. dtk-26.04.2-beta-...
  _base="$(basename "$(readlink -f "${DTK_ROOT}" 2>/dev/null || echo "${DTK_ROOT}")")"
  DTK_VER="$(printf '%s' "${_base}" | sed -E 's/.*([0-9]+\.[0-9]+(\.[0-9]+)?).*/\1/;t;d')"
fi
if [ -z "${DTK_VER}" ]; then
  DTK_VER="unknown"
fi

PKG_DIR="onnxruntime-1.22.2-Linux"
PKG_TAR="${PKG_DIR}.tar.gz"
RUN_NAME="onnxruntime-${COMMIT}+dtk${DTK_VER}.run"

# Idempotent: drop previous staging tree / tarball before repack.
rm -rf "${PKG_DIR}" "${PKG_TAR}"
# Drop prior .run artifacts for this tree (any commit/dtk tag).
rm -f onnxruntime-*.run

bash GetPackage.sh
tar -zcvf "${PKG_TAR}" "${PKG_DIR}"
# The first archive line follows the entire installer, including its license header.
payload_line=$(( $(wc -l < install.sh) + 1 ))
sed "s/^lines=@PAYLOAD_LINE@$/lines=${payload_line}/" install.sh > "./${RUN_NAME}"
cat "./${PKG_TAR}" >> "./${RUN_NAME}"
chmod +x "./${RUN_NAME}"
echo "Generated: $(pwd)/${RUN_NAME}  (commit=${COMMIT} dtk=${DTK_VER})"
