// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#pragma once

#include "contrib_ops/rocm/bert/attention_impl.h"
#include "core/providers/rocm/rocm_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

using namespace onnxruntime::rocm;

struct RocmFlashAttentionArgs {
  const RocmAttentionParameters* attention = nullptr;
  const hipDeviceProp_t* device_prop = nullptr;
  hipStream_t stream = nullptr;
  float scale = 0.f;
  bool is_fp16 = true;  // false => float inputs/outputs (cast path)
  bool unidirectional = false;

  // Optional device int32[B] valid key lengths. All query rows remain active.
  const int32_t* key_lengths = nullptr;
  const void* q = nullptr;
  const void* k = nullptr;
  const void* v = nullptr;
  void* out = nullptr;
};

bool CanUseRocmFlashAttention(const RocmFlashAttentionArgs& args);

Status RunRocmFlashAttention(const RocmFlashAttentionArgs& args,
                             const RocmKernel& kernel,
                             OpKernelContext* context);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
