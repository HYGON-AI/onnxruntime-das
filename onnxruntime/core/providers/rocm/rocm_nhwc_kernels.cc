// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2023 NVIDIA Corporation.
// Licensed under the MIT License.

#ifdef ENABLE_ROCM_NHWC_OPS

#include <utility>

#include "core/providers/shared_library/provider_api.h"
#include "core/providers/rocm/rocm_fwd.h"
#include "core/providers/rocm/rocm_nhwc_kernels.h"


#define ROCM_NHWC_OP_CLASS_NAME(ver, name) \
  ONNX_OPERATOR_KERNEL_CLASS_NAME(kRocmExecutionProvider, kMSInternalNHWCDomain, ver, name)
#define ROCM_NHWC_OP_TYPED_CLASS_NAME(ver, type, name) \
  ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kRocmExecutionProvider, kMSInternalNHWCDomain, ver, type, name)
#define ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(start_ver, end_ver, type, name)                  \
  ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kRocmExecutionProvider, kMSInternalNHWCDomain, \
                                                  start_ver, end_ver, type, name)

// namespace onnxruntime::rocm {

// // BatchNormalization declarations
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, float, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, double, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, MLFloat16, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, float, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, double, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, MLFloat16, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, float, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, double, BatchNormalization);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, MLFloat16, BatchNormalization);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(15, float, BatchNormalization);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(15, double, BatchNormalization);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(15, MLFloat16, BatchNormalization);

// // Conv declarations
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 10, float, Conv);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 10, MLFloat16, Conv);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(11, float, Conv);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(11, MLFloat16, Conv);

// // LRN declarations
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, float, LRN);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, double, LRN);
// class ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, MLFloat16, LRN);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(13, float, LRN);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(13, double, LRN);
// class ROCM_NHWC_OP_TYPED_CLASS_NAME(13, MLFloat16, LRN);

// Status RegisterRocmNhwcKernels(KernelRegistry& kernel_registry) {
//   static const BuildKernelCreateInfoFn nhwc_function_table[] = {
//       BuildKernelCreateInfo<void>,
//       // BatchNormalization
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, MLFloat16, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, float, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(7, 8, double, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, MLFloat16, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, float, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(9, 13, double, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, MLFloat16, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, float, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(14, 14, double, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(15, MLFloat16, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(15, float, BatchNormalization)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(15, double, BatchNormalization)>,

//       // Conv
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 10, MLFloat16, Conv)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 10, float, Conv)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(11, float, Conv)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(11, MLFloat16, Conv)>,

//       // LRN
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, float, LRN)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, double, LRN)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_VERSIONED_TYPED_CLASS_NAME(1, 12, MLFloat16, LRN)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(13, float, LRN)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(13, double, LRN)>,
//       BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(13, MLFloat16, LRN)>,
//   };

//   for (auto& function_table_entry : nhwc_function_table) {
//     KernelCreateInfo info = function_table_entry();
//     if (info.kernel_def != nullptr) {
//       ORT_RETURN_IF_ERROR(kernel_registry.Register(std::move(info)));
//     }
//   }
//   return Status::OK();
// }

// }  // namespace onnxruntime::rocm

#ifndef DISABLE_CONTRIB_OPS
namespace onnxruntime::contrib::rocm {

class ROCM_NHWC_OP_TYPED_CLASS_NAME(16, float, GridSample);
class ROCM_NHWC_OP_TYPED_CLASS_NAME(16, MLFloat16, GridSample);
onnxruntime::common::Status RegisterRocmNhwcContribKernels(onnxruntime::KernelRegistry& kernel_registry) {
  static const BuildKernelCreateInfoFn nhwc_function_table[] = {
      BuildKernelCreateInfo<void>,
      BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(16, float, GridSample)>,
      BuildKernelCreateInfo<ROCM_NHWC_OP_TYPED_CLASS_NAME(16, MLFloat16, GridSample)>,
  };

  for (auto& function_table_entry : nhwc_function_table) {
    KernelCreateInfo info = function_table_entry();
    if (info.kernel_def != nullptr) {
      ORT_RETURN_IF_ERROR(kernel_registry.Register(std::move(info)));
    }
  }
  return Status::OK();
}

}  // namespace onnxruntime::contrib::rocm
#endif

#endif
