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

// com.hygon.SkipLayerNorm — residual Add + LayerNorm via hipDNN FE.
template <typename T>
class SkipLayerNorm final : public RocmKernel {
 public:
  explicit SkipLayerNorm(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float epsilon_;
};

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
