#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

mkdir onnxruntime-1.22.2-Linux
mkdir onnxruntime-1.22.2-Linux/bin
mkdir onnxruntime-1.22.2-Linux/include
mkdir onnxruntime-1.22.2-Linux/lib
mkdir onnxruntime-1.22.2-Linux/onnxruntime
mkdir onnxruntime-1.22.2-Linux/onnxruntime/bin
mkdir onnxruntime-1.22.2-Linux/onnxruntime/include
mkdir onnxruntime-1.22.2-Linux/onnxruntime/lib

cp onnx_test_runner ./onnxruntime-1.22.2-Linux/bin/
cp onnxruntime_perf_test ./onnxruntime-1.22.2-Linux/bin
cp onnxruntime_test_all ./onnxruntime-1.22.2-Linux/bin

cp libonnxruntime.so  ./onnxruntime-1.22.2-Linux/lib/
cp libonnxruntime.so.1 ./onnxruntime-1.22.2-Linux/lib/
cp libonnxruntime.so.1.22.2  ./onnxruntime-1.22.2-Linux/lib/
cp libonnxruntime_providers_migraphx.so  ./onnxruntime-1.22.2-Linux/lib/
cp libonnxruntime_providers_rocm.so  ./onnxruntime-1.22.2-Linux/lib/
cp libonnxruntime_providers_shared.so  ./onnxruntime-1.22.2-Linux/lib/

# Never bundle stale FA libraries from an earlier build.
FA_SO=libonnxruntime-multi-head-attention-hipc.so
if [ -f ort_fa_so_name.txt ] || [ -f "$FA_SO" ]; then
  cp "$FA_SO" ./onnxruntime-1.22.2-Linux/lib/ || exit 1
fi

#tar zxvf  onnxruntime-0.1.1-Linux.tar.gz
cp ../../../include/onnxruntime/core/providers/cpu/cpu_provider_factory.h ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_c_api.h ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_cxx_api.h  ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_cxx_inline.h  ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_run_options_config_keys.h  ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h   ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/session/onnxruntime_float16.h ./onnxruntime-1.22.2-Linux/include/
cp ../../../include/onnxruntime/core/framework/provider_options.h ./onnxruntime-1.22.2-Linux/include/

cp VERSION_NUMBER ./onnxruntime-1.22.2-Linux/onnxruntime
cp ../../../LICENSE ../../../ThirdPartyNotices.txt ../../../THIRD_PARTY_NOTICES.md \
   ./onnxruntime-1.22.2-Linux/onnxruntime/ || exit 1
cd ./onnxruntime-1.22.2-Linux/onnxruntime/lib || exit 1
ln -s ../../lib/libonnxruntime_providers_migraphx.so ./
ln -s ../../lib/libonnxruntime_providers_rocm.so ./
ln -s ../../lib/libonnxruntime_providers_shared.so ./
ln -s ../../lib/libonnxruntime.so ./
ln -s ../../lib/libonnxruntime.so.1 ./
ln -s ../../lib/libonnxruntime.so.1.22.2 ./
for _fa in ../../lib/lib*multi-head-attention*.so; do
  [ -e "${_fa}" ] && ln -sf "${_fa}" ./
done

cd ../bin || exit 1
ln -s ../../bin/onnxruntime_perf_test ./
ln -s ../../bin/onnx_test_runner ./
ln -s ../../bin/onnxruntime_test_all ./

cd ../include || exit 1
ln -s ../../include/cpu_provider_factory.h ./
ln -s ../../include/onnxruntime_c_api.h ./
ln -s ../../include/onnxruntime_cxx_api.h ./
ln -s ../../include/onnxruntime_cxx_inline.h ./
ln -s ../../include/onnxruntime_run_options_config_keys.h ./
ln -s ../../include/onnxruntime_session_options_config_keys.h ./
ln -s ../../include/provider_options.h ./
ln -s ../../include/onnxruntime_float16.h ./
