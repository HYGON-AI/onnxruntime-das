// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "contrib_ops/rocm/vision/ms_deform_attention.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/rocm/rocm_common.h"

#if defined(USE_HIPDNN)
#define HIPDNN_FRONTEND_SKIP_JSON_LIB 1
#include <hipdnn_frontend.hpp>
#endif

using namespace onnxruntime::rocm;
using namespace ::onnxruntime::common;

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace {

#if defined(USE_HIPDNN)

namespace fe = hipdnn_frontend;
namespace fg = hipdnn_frontend::graph;

#define HIPDNN_FE_RETURN_IF_ERROR(expr)                                                          \
  do {                                                                                           \
    const fe::Error _hipdnn_err = (expr);                                                        \
    if (_hipdnn_err.is_bad()) {                                                                  \
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MSDeformAttn hipDNN: ",                    \
                             _hipdnn_err.get_message());                                         \
    }                                                                                            \
  } while (0)

std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i) + 1] * dims[static_cast<size_t>(i) + 1];
  }
  return strides;
}

std::shared_ptr<fg::TensorAttributes> MakeTensorAttr(const std::string& name,
                                                     const Tensor& tensor,
                                                     fe::DataType dtype,
                                                     int64_t uid) {
  const auto shape = tensor.Shape().GetDims();
  const std::vector<int64_t> dims(shape.begin(), shape.end());
  return std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name(name)
          .set_dim(dims)
          .set_stride(RowMajorStrides(dims))
          .set_data_type(dtype)
          .set_uid(uid));
}

struct DeformAttnInputs {
  const Tensor& value;
  const Tensor& spatial_shapes;
  const Tensor& level_start_index;
  const Tensor& sampling_locations;
  const Tensor& attention_weights;
};

Status ValidateInputRanks(const DeformAttnInputs& inputs) {
  const auto v_dims = inputs.value.Shape().GetDims();
  const auto ss_dims = inputs.spatial_shapes.Shape().GetDims();
  const auto lsi_dims = inputs.level_start_index.Shape().GetDims();
  const auto loc_dims = inputs.sampling_locations.Shape().GetDims();
  const auto aw_dims = inputs.attention_weights.Shape().GetDims();

  if (v_dims.size() != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: value must be rank-4 (B, NKeys, H, Dh)");
  }
  if (ss_dims.size() != 2 || ss_dims[1] != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: spatial_shapes must be (L, 2)");
  }
  if (lsi_dims.size() != 1) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: level_start_index must be rank-1 (L,)");
  }
  if (loc_dims.size() != 6 || loc_dims[5] != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: sampling_locations must be "
                           "(B, Nq, H, L, P, 2)");
  }
  if (aw_dims.size() != 5) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: attention_weights must be "
                           "(B, Nq, H, L, P)");
  }

  return Status::OK();
}

Status ValidateInputs(const DeformAttnInputs& inputs) {
  ORT_RETURN_IF_ERROR(ValidateInputRanks(inputs));
  const auto v_dims = inputs.value.Shape().GetDims();
  const auto ss_dims = inputs.spatial_shapes.Shape().GetDims();
  const auto lsi_dims = inputs.level_start_index.Shape().GetDims();
  const auto loc_dims = inputs.sampling_locations.Shape().GetDims();
  const auto aw_dims = inputs.attention_weights.Shape().GetDims();

  const int64_t batch = v_dims[0];
  const int64_t n_heads = v_dims[2];
  const int64_t head_dim = v_dims[3];
  const int64_t n_queries = loc_dims[1];
  const int64_t n_levels = loc_dims[3];
  const int64_t n_points = loc_dims[4];

  if (batch <= 0 || n_heads <= 0 || head_dim <= 0 || n_queries <= 0 ||
      n_levels <= 0 || n_points <= 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: invalid non-positive dimension");
  }
  if (ss_dims[0] != n_levels || lsi_dims[0] != n_levels) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: spatial_shapes/level_start_index L mismatch");
  }
  if (loc_dims[0] != batch || loc_dims[2] != n_heads) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: sampling_locations B/H mismatch vs value");
  }
  // Weights match the first five axes of [B, Nq, H, L, P, 2].
  if (!std::equal(aw_dims.begin(), aw_dims.end(), loc_dims.begin())) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: attention_weights shape mismatch");
  }
  if (!inputs.spatial_shapes.IsDataType<int64_t>() || !inputs.level_start_index.IsDataType<int64_t>()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MSDeformAttn: spatial_shapes and level_start_index must be int64");
  }
  return Status::OK();
}

Status RunHipdnnDeformAttnFprop(const RocmKernel& kernel, OpKernelContext* context,
                                const DeformAttnInputs& inputs, Tensor& output,
                                IAllocatorUniquePtr<void>& workspace) {
  const auto handle = kernel.GetHipdnnHandle(context);
  const auto io_dtype = inputs.value.IsDataType<MLFloat16>() ? fe::DataType::HALF : fe::DataType::FLOAT;
  ORT_RETURN_IF(handle == nullptr, "MSDeformAttn: hipDNN handle is null");

  auto graph = std::make_shared<fg::Graph>();
  graph->set_name("MSDeformAttn")
      .set_io_data_type(io_dtype)
      .set_compute_data_type(fe::DataType::FLOAT);

  constexpr int64_t kUidValue = 1;
  constexpr int64_t kUidSpatial = 2;
  constexpr int64_t kUidLevelStart = 3;
  constexpr int64_t kUidLoc = 4;
  constexpr int64_t kUidWeights = 5;
  constexpr int64_t kUidOutput = 6;

  auto value_t = MakeTensorAttr("value", inputs.value, io_dtype, kUidValue);
  auto spatial_t = MakeTensorAttr("spatial_shapes", inputs.spatial_shapes, fe::DataType::INT64,
                                  kUidSpatial);
  auto level_t = MakeTensorAttr("level_start_index", inputs.level_start_index, fe::DataType::INT64,
                                kUidLevelStart);
  auto loc_t = MakeTensorAttr("sampling_locations", inputs.sampling_locations, io_dtype, kUidLoc);
  auto weights_t = MakeTensorAttr("attention_weights", inputs.attention_weights, io_dtype, kUidWeights);

  auto attrs = fg::DeformAttnFpropAttributes().set_name("deform_attn_fprop");
  auto output_t = graph->deform_attn_fprop(value_t, spatial_t, level_t, loc_t, weights_t, attrs);
  const auto out_shape = output.Shape().GetDims();
  const std::vector<int64_t> output_dims(out_shape.begin(), out_shape.end());
  output_t->set_output(true)
      .set_uid(kUidOutput)
      .set_data_type(io_dtype)
      .set_dim(output_dims)
      .set_stride(RowMajorStrides(output_dims));

  HIPDNN_FE_RETURN_IF_ERROR(graph->validate());
  HIPDNN_FE_RETURN_IF_ERROR(graph->build(handle));

  int64_t workspace_bytes = 0;
  HIPDNN_FE_RETURN_IF_ERROR(graph->get_workspace_size(workspace_bytes));
  void* workspace_ptr = nullptr;
  if (workspace_bytes > 0) {
    workspace = kernel.GetScratchBuffer<void>(static_cast<size_t>(workspace_bytes),
                                              context->GetComputeStream());
    workspace_ptr = workspace.get();
  }

  std::unordered_map<int64_t, void*> variant_pack{
      {kUidValue, const_cast<void*>(inputs.value.DataRaw())},
      {kUidSpatial, const_cast<void*>(inputs.spatial_shapes.DataRaw())},
      {kUidLevelStart, const_cast<void*>(inputs.level_start_index.DataRaw())},
      {kUidLoc, const_cast<void*>(inputs.sampling_locations.DataRaw())},
      {kUidWeights, const_cast<void*>(inputs.attention_weights.DataRaw())},
      {kUidOutput, output.MutableDataRaw()},
  };

  HIPDNN_FE_RETURN_IF_ERROR(graph->execute(handle, variant_pack, workspace_ptr));
  return Status::OK();
}

#endif  // USE_HIPDNN

}  // namespace

#if defined(USE_HIPDNN)

#define REGISTER_MS_DEFORM_ATTENTION(T)                           \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      MSDeformAttn,                                          \
      kHygonDomain,                                               \
      1,                                                          \
      T,                                                          \
      kRocmExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())  \
          .TypeConstraint("Tind", DataTypeImpl::GetTensorType<int64_t>()), \
      MSDeformAttn<T>)

REGISTER_MS_DEFORM_ATTENTION(float);
REGISTER_MS_DEFORM_ATTENTION(MLFloat16);

template <typename T>
MSDeformAttn<T>::MSDeformAttn(const OpKernelInfo& info) : RocmKernel(info) {}

template <typename T>
Status MSDeformAttn<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* value = context->Input<Tensor>(0);
  const Tensor* spatial_shapes = context->Input<Tensor>(1);
  const Tensor* level_start_index = context->Input<Tensor>(2);
  const Tensor* sampling_locations = context->Input<Tensor>(3);
  const Tensor* attention_weights = context->Input<Tensor>(4);
  ORT_RETURN_IF(value == nullptr || spatial_shapes == nullptr || level_start_index == nullptr ||
                    sampling_locations == nullptr || attention_weights == nullptr,
                "MSDeformAttn: missing required input");

  const DeformAttnInputs inputs{*value, *spatial_shapes, *level_start_index, *sampling_locations, *attention_weights};
  ORT_RETURN_IF_ERROR(ValidateInputs(inputs));

  const auto& shape = value->Shape();
  const int64_t n_queries = sampling_locations->Shape()[1];
  Tensor* output = context->Output(0, TensorShape({shape[0], n_queries, shape[2] * shape[3]}));
  ORT_RETURN_IF(output == nullptr, "MSDeformAttn: failed to allocate output");

  IAllocatorUniquePtr<void> workspace;
  ORT_RETURN_IF_ERROR(RunHipdnnDeformAttnFprop(*this, context, inputs, *output, workspace));
  return HIP_CALL(hipGetLastError());
}

template class MSDeformAttn<float>;
template class MSDeformAttn<MLFloat16>;

#else  // !USE_HIPDNN

// Schema is always registered under USE_ROCM; without hipDNN, refuse at compute time.
template <typename T>
MSDeformAttn<T>::MSDeformAttn(const OpKernelInfo& info) : RocmKernel(info) {}

template <typename T>
Status MSDeformAttn<T>::ComputeInternal(OpKernelContext* /*context*/) const {
  return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                         "MSDeformAttn requires ORT built with onnxruntime_USE_HIPDNN=ON");
}

#define REGISTER_MS_DEFORM_ATTENTION_STUB(T)                      \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      MSDeformAttn,                                          \
      kHygonDomain,                                               \
      1,                                                          \
      T,                                                          \
      kRocmExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())  \
          .TypeConstraint("Tind", DataTypeImpl::GetTensorType<int64_t>()), \
      MSDeformAttn<T>)

REGISTER_MS_DEFORM_ATTENTION_STUB(float);
REGISTER_MS_DEFORM_ATTENTION_STUB(MLFloat16);

template class MSDeformAttn<float>;
template class MSDeformAttn<MLFloat16>;

#endif  // USE_HIPDNN

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
