// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2023 NVIDIA Corporation.
// Licensed under the MIT License.

#include <utility>

#include "conv_transpose.h"
#include <memory>

#include "core/providers/rocm/rocm_common.h"
#include "core/providers/rocm/rocm_kernel.h"
#include "core/providers/rocm/miopen_common.h"
#include "core/providers/rocm/nn/conv.h"
#include "core/providers/cpu/nn/conv_transpose_attributes.h"

#include "core/providers/rocm/tensor/transpose.h"

// To suppress FP static analyzer warnings:
// https://msdata.visualstudio.com/Vienna/_workitems/edit/1944928 and
// https://msdata.visualstudio.com/Vienna/_workitems/edit/1944950
#ifdef _WIN32
#pragma warning(push)
#pragma warning(disable : 26110)
#pragma warning(disable : 26117)
#endif

namespace onnxruntime {
namespace rocm {

template <typename T, bool NHWC>
Status ConvTranspose<T, NHWC>::DoConvTranspose(OpKernelContext* context, bool dynamic_padding) const {
  const Tensor* X = context->Input<Tensor>(0);
  const TensorShape& x_shape = X->Shape();
  auto x_dims = x_shape.AsShapeVector();
  auto x_data = reinterpret_cast<const HipT*>(X->Data<T>());

  auto x_dimensions = X->Shape().NumDimensions();
  if (x_dimensions < 3 || x_dimensions > 5) {
    // TODO: the error message should tell which operator raises it.
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input X must be 3-, 4- or 5-dimensional.",
                           " X: ", X->Shape().ToString().c_str());
  }

  // use pre-packed W if available
  const Tensor* W = W_ ? W_.get() : context->Input<Tensor>(1);

  const TensorShape& w_shape = W->Shape();
  TensorShapeVector w_dims = w_shape.AsShapeVector();
  auto w_data = reinterpret_cast<const HipT*>(W->Data<T>());

  size_t num_inputs = OpKernel::Node().InputDefs().size();
  bool has_bias = dynamic_padding ? num_inputs == 4 : num_inputs == 3;

  HipT* y_data = nullptr;

  const auto* rocm_ep = static_cast<const ROCMExecutionProvider*>(Info().GetExecutionProvider());

  // convert 1D to 2D
  if (x_dimensions == 3) {
    // we can either add a fake H or W dimension with a value of 1. to be consistent with the Conv behavior we use
    // GetMiopenConv1dPadToNc1d to determine which is added.
    // see Conv<T, NHWC>::UpdateState in /onnxruntime/core/providers/rocm/nn/conv.cc for more details.
    if (rocm_ep->GetMiopenConv1dPadToNc1d()) {
      // add fake H dimension
      const auto insert_at = NHWC ? 1 : 2;

      // NCHW: N, C, d1 -> N, C, 1, d1
      // NHWC: N, d1, C -> N, 1, d1, C
      x_dims.insert(x_dims.begin() + insert_at, 1);

      // 'M' is channels dim in ROCM implementation
      // NCHW: C, M/g, k1  -> C, M/g, 1, k1
      // NHWC: C, k1, M/g -> C, 1, k1, M/g
      w_dims.insert(w_dims.begin() + insert_at, 1);
    } else {
      // add fake W dimension
      const auto insert_at = NHWC ? 2 : 3;

      // NCHW: N, C, d1 -> N, C, d1, 1
      // NHWC: N, d1, C -> N, d1, 1, C
      x_dims.insert(x_dims.begin() + insert_at, 1);

      // NCHW: C, M/g, k1 -> C, M/g, k1, 1
      // NHWC: C, k1, M/g -> C, k1, 1, M/g
      w_dims.insert(w_dims.begin() + insert_at, 1);
    }
  }

  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    // MIOPEN_CONFIG_RETURN_IF_ERROR(miopenSetStream(MiopenHandle(), Stream(context)));
    // TODO: add a global cache if need to handle cases for multiple frames running simultaneously with
    //  different batch_size
    bool input_dims_changed = (s_.last_x_dims.AsShapeVector() != x_dims);
    bool w_dims_changed = (s_.last_w_dims.AsShapeVector() != w_dims);
    if (input_dims_changed || w_dims_changed) {
      if (input_dims_changed) {
        s_.last_x_dims = gsl::make_span(x_dims);
      }

      if (w_dims_changed) {
        s_.last_w_dims = gsl::make_span(w_dims);
        s_.cached_benchmark_results.clear();
      }

      ConvTransposeAttributes::Prepare p;
      // PrePack moves the M/group dimension of W to the end, with 'M' being interpreted as 'output channels'
      const bool transposed_input_channels = false;
      ORT_RETURN_IF_ERROR(
          conv_transpose_attrs_.PrepareForCompute(context, has_bias, p, dynamic_padding,
                                                  &w_shape, NHWC, transposed_input_channels));

      auto y_dims = p.Y->Shape().AsShapeVector();
      if (x_dimensions == 3) {
        if (rocm_ep->GetMiopenConv1dPadToNc1d()) {
          // add fake H dimension of 1
          // NCHW: N, M, d1 -> N, M, 1, d1 or
          // NHWC: N, d1, M -> N, 1, d1, M
          y_dims.insert(y_dims.begin() + (NHWC ? 1 : 2), 1);
          p.kernel_shape.insert(p.kernel_shape.begin(), 1);
          p.pads.insert(p.pads.begin(), 0);
          p.pads.insert(p.pads.begin() + 2, 0);
          p.strides.insert(p.strides.begin(), 1);
          p.dilations.insert(p.dilations.begin(), 1);
        } else {
          // add fake W dimension of 1
          // NCHW: N, M, d1 -> N, M, d1, 1 or
          // NHWC: N, d1, M -> N, d1, 1, M
          y_dims.insert(y_dims.begin() + (NHWC ? 2 : 3), 1);
          p.kernel_shape.push_back(1);
          p.pads.insert(p.pads.begin() + 1, 0);
          p.pads.push_back(0);
          p.strides.push_back(1);
          p.dilations.push_back(1);
        }
      }

      s_.y_dims = gsl::make_span(y_dims);

      if (w_dims_changed) {
        if constexpr (NHWC) {
          ORT_RETURN_IF_ERROR(s_.w_desc.Set(MIOPEN_TENSOR_NHWC, MiopenTensor::GetDataType<HipT>(),
                                            static_cast<int>(w_dims[0]), static_cast<int>(w_dims[3]),
                                            static_cast<int>(w_dims[1]), static_cast<int>(w_dims[2])));
        } else {
          ORT_RETURN_IF_ERROR(s_.w_desc.Set(w_dims, MiopenTensor::GetDataType<HipT>()));
        }
      }

      // Special case when there is a dim value of 0 in the shape.
      // Return only after we have cached the following for subsequent runs :
      // 1) `w_dims` in the `w_desc`
      // 2) `y_dims` in s_.y_dims
      if (p.Y->Shape().Size() == 0) {
        return Status::OK();
      }

      if constexpr (NHWC) {
        ORT_RETURN_IF_ERROR(s_.x_tensor.Set(MIOPEN_TENSOR_NHWC, MiopenTensor::GetDataType<HipT>(),
                                            static_cast<int>(x_dims[0]), static_cast<int>(x_dims[3]),
                                            static_cast<int>(x_dims[1]), static_cast<int>(x_dims[2])));
        ORT_RETURN_IF_ERROR(s_.y_tensor.Set(MIOPEN_TENSOR_NHWC, MiopenTensor::GetDataType<HipT>(),
                                            static_cast<int>(y_dims[0]), static_cast<int>(y_dims[3]),
                                            static_cast<int>(y_dims[1]), static_cast<int>(y_dims[2])));
      } else {
        ORT_RETURN_IF_ERROR(s_.x_tensor.Set(x_dims, MiopenTensor::GetDataType<HipT>()));
        ORT_RETURN_IF_ERROR(s_.y_tensor.Set(y_dims, MiopenTensor::GetDataType<HipT>()));
      }

      miopenConvolutionMode_t mode = MIOPEN_CROSS_CORRELATION;
      ORT_RETURN_IF_ERROR(s_.conv_desc.Set(p.kernel_shape.size(), p.pads, p.strides, p.dilations,
                                           gsl::narrow_cast<int>(conv_transpose_attrs_.group), mode,
                                           MiopenTensor::GetDataType<HipT>(),
                                           UseTF32()));

      if (has_bias) {
        const auto& b_shape = p.B->Shape();
        ORT_RETURN_IF_NOT(b_shape.NumDimensions() == 1, "bias should be 1D");
        TensorShapeVector b_dims(2 + p.kernel_shape.size());
        b_dims[0] = 1;                      // N
        b_dims[NHWC ? 3 : 1] = b_shape[0];  // C
        for (size_t i = 0; i < p.kernel_shape.size(); i++) {
          b_dims[(NHWC ? 1 : 2) + i] = 1;
        }

        ORT_RETURN_IF_ERROR(s_.b_tensor.Set(b_dims, MiopenTensor::GetDataType<HipT>(), NHWC));
      }

      y_data = reinterpret_cast<HipT*>(p.Y->MutableData<T>());

      if (!s_.cached_benchmark_results.contains(x_dims)) {
        IAllocatorUniquePtr<void> algo_search_workspace =
            GetScratchBuffer<void>(AlgoSearchWorkspaceSize, context->GetComputeStream());

        // set math type to tensor core before algorithm search
        if constexpr (std::is_same<T, MLFloat16>::value) {
          MIOPEN_RETURN_IF_ERROR(miopenSetConvolutionMathType(s_.conv_desc, MIOPEN_TENSOR_OP_MATH));
        } else if constexpr (std::is_same<T, float>::value) {
          if (!UseTF32()) {
            MIOPEN_RETURN_IF_ERROR(miopenSetConvolutionMathType(s_.conv_desc, MIOPEN_FMA_MATH));
          }
        }

        miopenConvolutionBwdDataAlgoPerf_t perf;
        int algo_count = 1;
        MIOPEN_RETURN_IF_ERROR(miopenFindConvolutionBackwardDataAlgorithmEx(
            GetMiopenHandle(context), s_.w_desc, w_data, s_.x_tensor, x_data, s_.conv_desc, s_.y_tensor, y_data, 1,
            &algo_count, &perf, algo_search_workspace.get(), AlgoSearchWorkspaceSize));
        s_.cached_benchmark_results.insert(x_dims, {perf.algo, perf.memory, perf.mathType});
      }

      const auto& perf = s_.cached_benchmark_results.at(x_dims);
      MIOPEN_RETURN_IF_ERROR(miopenSetConvolutionMathType(s_.conv_desc, perf.mathType));
      s_.algo = perf.algo;
      s_.workspace_bytes = perf.memory;
    }

    // The following block will be executed in case there has been no change in the shapes of the
    // input and the filter compared to the previous run
    if (!y_data) {
      auto y_dims = s_.y_dims.AsShapeVector();
      if (x_dimensions == 3) {
        if (rocm_ep->GetMiopenConv1dPadToNc1d()) {
          // erase the fake H dimension
          y_dims.erase(y_dims.begin() + (NHWC ? 1 : 2));
        } else {
          // erase the fake W dimension
          y_dims.erase(y_dims.begin() + (NHWC ? 2 : 3));
        }
      }

      Tensor* Y = context->Output(0, TensorShape(y_dims));
      y_data = reinterpret_cast<HipT*>(Y->MutableData<T>());

      // Bail out early if one of the output dimensions is zero.
      if (Y->Shape().Size() == 0) {
        return Status::OK();
      }
    }

    const auto alpha = Consts<HipT>::One;
    const auto beta = Consts<HipT>::Zero;

    IAllocatorUniquePtr<void> workspace = GetScratchBuffer<void>(s_.workspace_bytes, context->GetComputeStream());

    MIOPEN_RETURN_IF_ERROR(miopenConvolutionBackwardData(GetMiopenHandle(context), &alpha, s_.w_desc, w_data,
                                                       s_.x_tensor, x_data, s_.conv_desc, s_.algo, workspace.get(),
                                                       s_.workspace_bytes, &beta, s_.y_tensor, y_data));

    if (has_bias) {
      const Tensor* B = dynamic_padding ? context->Input<Tensor>(3) : context->Input<Tensor>(2);
      auto b_data = reinterpret_cast<const HipT*>(B->Data<T>());
      MIOPEN_RETURN_IF_ERROR(
          miopenAddTensor(GetMiopenHandle(context), &alpha, s_.b_tensor, b_data, &alpha, s_.y_tensor, y_data));
    }
  }

  return Status::OK();
}

}  // namespace rocm
}  // namespace onnxruntime

#ifdef _WIN32
#pragma warning(pop)
#endif
