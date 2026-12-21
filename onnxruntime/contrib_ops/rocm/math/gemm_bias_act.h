// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#pragma once

#include "core/providers/rocm/rocm_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

using namespace onnxruntime::rocm;

// com.hygon.GemmBiasAct — MatMul + Bias + Act via hipDNN gemm_act.
template <typename T>
class GemmBiasAct final : public RocmKernel {
 public:
  explicit GemmBiasAct(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  std::string activation_;
};

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
