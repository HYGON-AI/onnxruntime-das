---
name: build-hcu-wheel
description: 在 DTK 26.10 上编译 ONNX Runtime DAS、生成 manylinux wheel，并用 HCU 运行 onnxruntime_test_all。用于复现 PR 构建、测试或排查出包问题。
---

# 构建 ONNX Runtime HCU wheel

可直接请求「使用 $build-hcu-wheel 编译当前提交，安装最终 wheel 并汇总 HCU 测试结果」。

在有 HCU 和内网访问权限的临时容器中操作。镜像为
`10.16.1.152:5000/hcu/base/dtk:26.10-rockylinux8.6-py3.12`。
从仓库根目录运行，使用干净的检出目录。安装过程会改动容器里的 DTK 和 Python 环境。

## 编译与修复

```bash
dnf install -y git git-lfs wget
git lfs version
git lfs install --local
git lfs pull
bash scripts/build_hcu_wheel.sh
```

脚本安装 AICC 2.0.0 与指定的 MIGraphX，执行 `bash OnnxRuntimeinstall.sh`。
原始 wheel 位于 `build/Linux/Release/dist/`。随后按 glibc 版本执行 auditwheel repair，
再由 CIUpload REPAIR 写入 DTK 版本和提交信息。最终产物为
`dist-manylinux/onnxruntime-*manylinux*.whl`。构建本身不发布。

## 安装与测试

```bash
set -e
python3 -m pip install --force-reinstall --no-deps dist-manylinux/*.whl
source /opt/dtk/env.sh
cd build/Linux/Release
./onnxruntime_test_all --gtest_output=xml:junit.xml
```

测试程序使用同一次构建的 C++ 库。排查 Python 导入时请切换到源码和构建目录之外。
若编译提示归档无效，运行 `git lfs fsck` 并确认两个 tar.gz 已下载。
若 repair 报 GLIBC 或 GLIBCXX 版本过高，检查编译器和依赖库版本，保留错误日志。

## CI 行为

- 所有目标分支的 PR 都执行组织质量门禁。同仓 PR 自动构建。fork PR 需维护者审核当前提交并添加 `ready hcu`，更新后移除再添加。
- 查看 HCU build and test 的摘要及 `hcu-junit`、`hcu-wheel` 附件。报告工作流进入默认分支后自动更新 PR 评论。
- 仅上游 main 推送会在测试后调用 CIUpload NIGHTLY。测试失败仍上传并保留失败状态。上传使用只读 GitHub Token、`--record` 和组织密钥 `PYPI_PASSWORD`。
