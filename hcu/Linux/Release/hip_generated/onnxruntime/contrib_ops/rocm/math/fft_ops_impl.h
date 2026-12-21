/*All contributions by Facebook :
Copyright(c) 2016 Facebook Inc.
==============================================================================*/
/* Modifications Copyright (c) Microsoft. */

#pragma once
#include "core/providers/rocm/rocm_common.h"
#include "fft_ops.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {

template <typename T>
void PostProcess(hipStream_t stream, const std::vector<int64_t>& signal_dims, int64_t N, T* output_data);

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
