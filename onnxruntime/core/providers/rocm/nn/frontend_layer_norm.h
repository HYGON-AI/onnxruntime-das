// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.
//
// Hipify-safe entry points for ROCm LayerNorm.
// IMPORTANT: hipified CUDA sources must not contain the substring "HIPDNN"
// (amd_hipify.py replaces HIPDNN -> MIOPEN, which breaks USE_HIPDNN guards).
// Use ORT_ROCM_HAS_FE_LN from this header instead.

#pragma once

#if defined(USE_HIPDNN)
#define ORT_ROCM_HAS_FE_LN 1

#include <cstdint>

#include "core/providers/rocm/rocm_kernel.h"

namespace onnxruntime {
namespace rocm {

struct FrontendLayerNormTensors {
  const Tensor& x;
  const Tensor& scale;
  const Tensor* bias;
  Tensor& y;
};

struct FrontendLayerNormConfig {
  int64_t axis;
  int64_t broadcast_param;
  float epsilon;
  bool simplified;
  bool need_stats;
};

// Returns false for unsupported inputs or a failed plan; the caller then uses HostApplyLayerNorm.
bool TryRunRocmFrontendLayerNorm(const RocmKernel& kernel, OpKernelContext* context,
                                 const FrontendLayerNormTensors& tensors, const FrontendLayerNormConfig& config);

}  // namespace rocm
}  // namespace onnxruntime

#else
#define ORT_ROCM_HAS_FE_LN 0
#endif
