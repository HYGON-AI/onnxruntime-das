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

// com.hygon.MultiHeadAttentionWithAttnMask — BSHD; fp16 HIPC FlashAttention or fp32 gemm+softmax generic.
class MultiHeadAttentionWithAttnMask final : public RocmKernel {
 public:
  explicit MultiHeadAttentionWithAttnMask(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int num_heads_;
  float scale_;  // 0 => 1/sqrt(head_dim)
};

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
