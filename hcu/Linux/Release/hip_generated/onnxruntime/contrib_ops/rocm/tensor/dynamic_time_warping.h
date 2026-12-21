// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/providers/rocm/rocm_kernel.h"
#include <core/common/safeint.h>

namespace onnxruntime {
namespace contrib {
namespace rocm {

using onnxruntime::OpKernelContext;
using onnxruntime::OpKernelInfo;
using onnxruntime::rocm::RocmKernel;
class DynamicTimeWarping final : public RocmKernel {
 public:
  DynamicTimeWarping(const OpKernelInfo& info) : RocmKernel(info) {}

  ~DynamicTimeWarping() = default;

  Status ComputeInternal(OpKernelContext* context) const override;
};

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
