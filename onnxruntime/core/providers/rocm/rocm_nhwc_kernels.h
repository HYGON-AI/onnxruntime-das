// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2023 NVIDIA Corporation.
// Licensed under the MIT License.

#pragma once

#include "core/common/status.h"
// namespace onnxruntime::rocm {

// onnxruntime::common::Status RegisterRocmNhwcKernels(onnxruntime::KernelRegistry& kernel_registry);

// }  // namespace onnxruntime::rocm

#ifndef DISABLE_CONTRIB_OPS
namespace onnxruntime::contrib::rocm {

onnxruntime::common::Status RegisterRocmNhwcContribKernels(onnxruntime::KernelRegistry& kernel_registry);

}  // namespace onnxruntime::contrib::rocm
#endif
