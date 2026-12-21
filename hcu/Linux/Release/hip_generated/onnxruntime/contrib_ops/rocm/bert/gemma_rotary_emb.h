// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/common/common.h"
#include "core/providers/rocm/rocm_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

using onnxruntime::rocm::RocmKernel;
using onnxruntime::rocm::ToHipType;

template <typename T, typename U>
class GemmaRotaryEmbedding final : public RocmKernel {
 public:
  GemmaRotaryEmbedding(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;
};

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
