#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

lines=@PAYLOAD_LINE@

home_path=/opt/dtk
installpath=/opt/dtk
echo "输入安装路径，按下回车键确认，默认路径(${home_path})"
echo "30 秒内无输入将自动安装到 ${home_path}"
if ! read -r -t 30 -p "请输入:" installpath; then
   echo ""
   echo "超时无输入，使用默认路径 ${home_path}"
   installpath=${home_path}
fi
if [ -z "${installpath}" ]; then
   installpath=${home_path}
fi
echo "安装路径:${installpath}"

set -e
mkdir -p "${installpath}"/{bin,include,lib}

tail -n "+$lines" "$0" >./onnxruntime-1.22.2-Linux.tar.gz
tar zxvf ./onnxruntime-1.22.2-Linux.tar.gz

cp -R ./onnxruntime-1.22.2-Linux/bin/* "${installpath}/bin/"
cp -R ./onnxruntime-1.22.2-Linux/include/* "${installpath}/include/"
cp -R ./onnxruntime-1.22.2-Linux/lib/* "${installpath}/lib/"
cp -R ./onnxruntime-1.22.2-Linux/onnxruntime "${installpath}/"

rm -rf onnxruntime-1.22.2-Linux
rm -rf onnxruntime-1.22.2-Linux.tar.gz

exit 0
