// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/providers/rocm/shared_inc/rocm_utils.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

size_t GetDynamicTimeWarpingBufferSize(size_t batch, size_t rows, size_t cols, size_t& max_index_len);

Status LaunchDynamicTimeWarping(
    hipStream_t stream,
    const hipDeviceProp_t& device_prop,
    size_t batch,
    size_t rows,
    size_t cols,
    const float* input,
    void* buffer,
    size_t& result_len);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
