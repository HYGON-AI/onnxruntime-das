// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/rocm/shared_inc/rocm_utils.h"
#include <hip/hip_fp16.h>
#include "core/framework/allocator.h"
#include "core/providers/rocm/rocm_common.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

template <typename T, typename QK>
Status CopyQK(hipStream_t stream,
              const int qk_size,
              const T* input,
              QK* output);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
