// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <stdint.h>

namespace onnxruntime {
namespace contrib {
namespace rocm {

template <typename T>
void LaunchBiasGeluKernel(hipStream_t stream, int64_t input_size, int64_t bias_size, const T* X, const T* B, T* Y);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
