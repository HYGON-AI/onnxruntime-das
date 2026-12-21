// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#pragma once

#include "core/providers/rocm/rocm_kernel.h"

namespace onnxruntime {
namespace rocm {
class RocmKernel;
}  // namespace rocm

namespace contrib {
namespace rocm {

struct MaskedAttentionInputs {
  const Tensor& query;
  const Tensor& key;
  const Tensor& value;
  const Tensor* bias;  // optional
  const Tensor* mask;  // optional bool/uint8 or additive

  bool HasBooleanMask() const {
    return mask && (mask->IsDataType<bool>() || mask->IsDataType<uint8_t>());
  }
};

// BSHD fp32 reference path (MIGraphX multi_head_attention_generic-aligned):
// transpose→BHSD, QK^T gemm, bias/mask, softmax, PV gemm, transpose→BSHD.
Status RunMultiHeadAttentionWithAttnMaskGenericFp32(
    const onnxruntime::rocm::RocmKernel& kernel,
    OpKernelContext* context,
    const MaskedAttentionInputs& inputs,
    Tensor& output,
    int num_heads,
    float scale);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
