// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/providers/rocm/shared_inc/rocm_utils.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

Status LaunchUnfoldTensor(
    hipStream_t stream,
    const hipDeviceProp_t& device_prop,
    size_t element_size,
    const void* input,
    void* output,
    int64_t leading_dims_size,
    int64_t tailing_dims_size,
    int64_t dim_size,
    int64_t unfold_size,
    int64_t step_size);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
