#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -eo pipefail
cd "$(dirname "$0")/.."
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
devpi=${DEVPI_URL:-http://10.16.1.201:9929}
resource=http://42.228.13.241:18000
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

wget -O "$tmp/aicc.sh" "$resource/ai_cc/Nightly/hcu_llvm_installer.sh"
bash "$tmp/aicc.sh" --major 2.0.0 --dtk-dir /opt/dtk
source /opt/dtk/env.sh
wget -O "$tmp/migraphx.run" \
    "$resource/customized/migraphx/dtk-26.10-rocky/migraphx-5.4.0%2Bdas.opt1.dtk2610.2612211825.g8a5322-cp312-cp312-manylinux_2_28_x86_64.run"
echo "e7a621606f7dc07969a9706733521f4488f442da250c4237ef9c9b7beddbfb77  $tmp/migraphx.run" | sha256sum -c -
printf '\n\n' | bash "$tmp/migraphx.run"

python3 -m pip install wheel cmake auditwheel 'patchelf>=0.14.5'
python3 -m pip install ciupload -i "$devpi/nightly/dtk2610/+simple/" --trusted-host 10.16.1.201
ORT_SKIP_DTK_INSTALL=1 bash OnnxRuntimeinstall.sh

source /opt/dtk/env.sh
platform=$(ldd --version | awk 'NR == 1 {split($NF, v, /[.]/); print "manylinux_" v[1] "_" v[2] "_x86_64"}')
exclude=(
    libgalaxyhip libMIOpen librccl libhipblas libhipfft libhiprand libhipsolver
    libhipsparse libhipnn librocblas librocsolver librocfft librocrand librocsparse
    librocm_smi64 'librocfft-device-*' libc10 libc10_hip libtorch_cpu libtorch_hip
    libtorch_python libtorch libhipblaslt libnuma libomp
)
args=()
for lib in "${exclude[@]}"; do
    args+=(--exclude "$lib.so*")
done
for lib in libtorchaudio _torchaudio libavcodec libavdevice libavfilter libavformat \
           libavutil libsox libibverbs libnl libmpi libpmix libhipprof; do
    args+=(--exclude "$lib*")
done
auditwheel repair --plat "$platform" "${args[@]}" -w "$tmp" build/Linux/Release/dist/onnxruntime-*.whl
mkdir -p dist-manylinux
CIUpload REPAIR --dtk_version 2610 --git_commit "$(git rev-parse HEAD)" \
    --outputdir dist-manylinux -f "$tmp"/onnxruntime-*manylinux*.whl
wheels=(dist-manylinux/onnxruntime-*manylinux*.whl)
[[ ${#wheels[@]} == 1 && -r ${wheels[0]} ]] || { echo "Expected one repaired wheel" >&2; exit 1; }
