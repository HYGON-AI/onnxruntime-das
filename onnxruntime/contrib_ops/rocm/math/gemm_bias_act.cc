// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "contrib_ops/rocm/math/gemm_bias_act.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/providers/rocm/hipdnn_frontend_graph_cache.h"
#include "core/providers/rocm/rocm_common.h"

#if defined(USE_HIPDNN)
#define HIPDNN_FRONTEND_SKIP_JSON_LIB 1
#include <hipdnn_frontend.hpp>
#endif

using namespace onnxruntime::rocm;

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace {

#if defined(USE_HIPDNN)

namespace fe = hipdnn_frontend;
namespace fg = hipdnn_frontend::graph;

#define HIPDNN_FE_RETURN_IF_ERROR(expr)                                                            \
  do {                                                                                             \
    const fe::Error _fe_err = (expr);                                                              \
    if (_fe_err.is_bad()) {                                                                        \
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "GemmBiasAct hipDNN: ", _fe_err.get_message());    \
    }                                                                                              \
  } while (0)

constexpr int64_t kUidA = 1;
constexpr int64_t kUidB = 2;
constexpr int64_t kUidBias = 3;
constexpr int64_t kUidY = 4;

std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i) + 1] * dims[static_cast<size_t>(i) + 1];
  }
  return strides;
}

Status MapActivation(const std::string& act, fe::PointwiseMode_t& mode, bool& is_relu) {
  is_relu = false;
  if (act == "gelu") {
    mode = fe::PointwiseMode_t::GELU_FWD;
  } else if (act == "gelu_tanh") {
    mode = fe::PointwiseMode_t::GELU_APPROX_TANH_FWD;
  } else if (act == "relu") {
    mode = fe::PointwiseMode_t::RELU_FWD;
    is_relu = true;
  } else if (act == "sigmoid") {
    mode = fe::PointwiseMode_t::SIGMOID_FWD;
  } else if (act == "tanh") {
    mode = fe::PointwiseMode_t::TANH_FWD;
  } else if (act == "swish") {
    mode = fe::PointwiseMode_t::SWISH_FWD;
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "GemmBiasAct: unsupported activation=", act);
  }
  return Status::OK();
}

// Expand 2D weight [K,N] to [B,K,N] with batch stride 0 when A is rank-3.
void MaybeBroadcastWeight(const std::vector<int64_t>& a_dims, const std::vector<int64_t>& b_dims,
                          std::vector<int64_t>& b_desc_dims, std::vector<int64_t>& b_desc_strides) {
  b_desc_dims = b_dims;
  b_desc_strides = RowMajorStrides(b_dims);
  if (a_dims.size() == 3 && b_dims.size() == 2) {
    b_desc_dims = {a_dims[0], b_dims[0], b_dims[1]};
    b_desc_strides = {0, b_dims[1], 1};
  } else if (a_dims.size() == 3 && b_dims.size() == 3 && b_dims[0] == 1 && a_dims[0] != 1) {
    b_desc_dims = {a_dims[0], b_dims[1], b_dims[2]};
    b_desc_strides = {0, b_dims[2], 1};
  }
}

void ExpandBiasToOutputRank(const std::vector<int64_t>& y_dims, const std::vector<int64_t>& bias_dims,
                            std::vector<int64_t>& bias_desc_dims, std::vector<int64_t>& bias_desc_strides) {
  // Right-align bias to Y; missing leading dims are 1 with stride 0.
  bias_desc_dims.assign(y_dims.size(), 1);
  bias_desc_strides.assign(y_dims.size(), 0);
  if (bias_dims.empty() || y_dims.empty()) {
    return;
  }
  const size_t n = std::min(bias_dims.size(), y_dims.size());
  for (size_t i = 0; i < n; ++i) {
    const size_t yi = y_dims.size() - 1 - i;
    const size_t bi = bias_dims.size() - 1 - i;
    bias_desc_dims[yi] = bias_dims[bi];
  }
  // Row-major strides on the expanded shape, but stride 0 where dim==1 for broadcast.
  int64_t run = 1;
  for (int i = static_cast<int>(bias_desc_dims.size()) - 1; i >= 0; --i) {
    if (bias_desc_dims[static_cast<size_t>(i)] == 1) {
      bias_desc_strides[static_cast<size_t>(i)] = 0;
    } else {
      bias_desc_strides[static_cast<size_t>(i)] = run;
      run *= bias_desc_dims[static_cast<size_t>(i)];
    }
  }
}

struct GemmActKey {
  hipdnnHandle_t handle = nullptr;
  bool is_fp16 = false;
  std::string activation;
  std::vector<int64_t> a_dims;
  std::vector<int64_t> b_desc_dims;
  std::vector<int64_t> b_desc_strides;
  std::vector<int64_t> bias_desc_dims;
  std::vector<int64_t> bias_desc_strides;
  std::vector<int64_t> y_dims;

  bool operator==(const GemmActKey& o) const {
    return handle == o.handle && is_fp16 == o.is_fp16 && activation == o.activation && a_dims == o.a_dims &&
           b_desc_dims == o.b_desc_dims && b_desc_strides == o.b_desc_strides &&
           bias_desc_dims == o.bias_desc_dims && bias_desc_strides == o.bias_desc_strides && y_dims == o.y_dims;
  }
};

struct GemmActKeyHash {
  size_t operator()(const GemmActKey& k) const {
    size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.handle));
    auto mix = [&h](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(std::hash<bool>{}(k.is_fp16));
    mix(std::hash<std::string>{}(k.activation));
    auto mix_vec = [&](const std::vector<int64_t>& v) {
      mix(v.size());
      for (int64_t x : v) mix(std::hash<int64_t>{}(x));
    };
    mix_vec(k.a_dims);
    mix_vec(k.b_desc_dims);
    mix_vec(k.b_desc_strides);
    mix_vec(k.bias_desc_dims);
    mix_vec(k.bias_desc_strides);
    mix_vec(k.y_dims);
    return h;
  }
};

struct CachedGemmAct {
  std::shared_ptr<fg::Graph> graph;
  int64_t workspace_bytes = 0;
  std::mutex exec_mu;
};

std::mutex& CacheMutex() {
  // Intentional leak: avoid static destruction after hipDNN teardown (exit segfault).
  static auto* mu = new std::mutex();
  return *mu;
}

std::unordered_map<GemmActKey, std::shared_ptr<CachedGemmAct>, GemmActKeyHash>& GraphCache() {
  // Heap-allocate map; never destroy it (same as LayerNorm FE cache).
  static auto* cache = new std::unordered_map<GemmActKey, std::shared_ptr<CachedGemmAct>, GemmActKeyHash>();
  return *cache;
}

void ClearCacheEntries(hipdnnHandle_t handle_or_all) {
  std::lock_guard<std::mutex> lock(CacheMutex());
  auto& cache = GraphCache();
  if (handle_or_all == nullptr) {
    cache.clear();
    return;
  }
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->first.handle == handle_or_all) {
      it = cache.erase(it);
    } else {
      ++it;
    }
  }
}

struct GemmBiasActCacheClearRegistrar {
  GemmBiasActCacheClearRegistrar() {
    RegisterRocmHipdnnFeGraphCacheClear([](hipdnnHandle_t handle_or_null) {
      ClearCacheEntries(handle_or_null);
    });
  }
};
const GemmBiasActCacheClearRegistrar kGemmBiasActCacheClearRegistrar;

Status BuildGemmActGraph(const GemmActKey& key, std::shared_ptr<CachedGemmAct>& out) {
  fe::PointwiseMode_t act_mode;
  bool is_relu = false;
  ORT_RETURN_IF_ERROR(MapActivation(key.activation, act_mode, is_relu));

  const fe::DataType io = key.is_fp16 ? fe::DataType::HALF : fe::DataType::FLOAT;
  auto graph = std::make_shared<fg::Graph>();
  graph->set_name("GemmBiasAct")
      .set_io_data_type(io)
      .set_intermediate_data_type(io)
      .set_compute_data_type(fe::DataType::FLOAT);

  auto a = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("A")
          .set_dim(key.a_dims)
          .set_stride(RowMajorStrides(key.a_dims))
          .set_data_type(io)
          .set_uid(kUidA));
  auto b = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("B")
          .set_dim(key.b_desc_dims)
          .set_stride(key.b_desc_strides)
          .set_data_type(io)
          .set_uid(kUidB));
  auto bias = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("Bias")
          .set_dim(key.bias_desc_dims)
          .set_stride(key.bias_desc_strides)
          .set_data_type(io)
          .set_uid(kUidBias));

  auto mm = graph->matmul(a, b, fg::MatmulAttributes().set_name("mm"));
  mm->set_data_type(io);
  auto bias_out =
      graph->pointwise(mm, bias, fg::PointwiseAttributes().set_name("bias").set_mode(fe::PointwiseMode_t::ADD));
  bias_out->set_data_type(io);

  auto act_attrs = fg::PointwiseAttributes().set_name("act").set_mode(act_mode);
  if (is_relu) {
    act_attrs.set_relu_lower_clip(0.0f);
  } else if (key.activation == "swish") {
    act_attrs.set_swish_beta(1.0f);
  }
  auto y = graph->pointwise(bias_out, act_attrs);
  y->set_output(true)
      .set_uid(kUidY)
      .set_data_type(io)
      .set_dim(key.y_dims)
      .set_stride(RowMajorStrides(key.y_dims));

  HIPDNN_FE_RETURN_IF_ERROR(graph->validate());
  HIPDNN_FE_RETURN_IF_ERROR(graph->build(key.handle));

  int64_t workspace_bytes = 0;
  HIPDNN_FE_RETURN_IF_ERROR(graph->get_workspace_size(workspace_bytes));

  auto cached = std::make_shared<CachedGemmAct>();
  cached->graph = std::move(graph);
  cached->workspace_bytes = workspace_bytes;
  out = std::move(cached);
  return Status::OK();
}

struct GemmActTensors {
  const Tensor& a;
  const Tensor& b;
  const Tensor& bias;
  Tensor& y;
};

std::vector<int64_t> TensorDims(const Tensor& tensor) {
  const auto dims = tensor.Shape().GetDims();
  return {dims.begin(), dims.end()};
}

Status RunGemmBiasAct(const RocmKernel& kernel, OpKernelContext* context, const GemmActTensors& tensors,
                      const std::string& activation, IAllocatorUniquePtr<void>& workspace) {
  const auto handle = kernel.GetHipdnnHandle(context);
  ORT_RETURN_IF(handle == nullptr, "GemmBiasAct: hipDNN handle is null");

  GemmActKey key;
  key.handle = handle;
  key.is_fp16 = tensors.a.IsDataType<MLFloat16>();
  key.activation = activation;
  key.a_dims = TensorDims(tensors.a);
  key.y_dims = TensorDims(tensors.y);
  MaybeBroadcastWeight(key.a_dims, TensorDims(tensors.b), key.b_desc_dims, key.b_desc_strides);
  ExpandBiasToOutputRank(key.y_dims, TensorDims(tensors.bias), key.bias_desc_dims, key.bias_desc_strides);

  std::shared_ptr<CachedGemmAct> entry;
  {
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& cache = GraphCache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;
    }
  }
  if (!entry) {
    std::shared_ptr<CachedGemmAct> built;
    ORT_RETURN_IF_ERROR(BuildGemmActGraph(key, built));
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& cache = GraphCache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;
    } else {
      cache.emplace(key, built);
      entry = std::move(built);
    }
  }

  std::lock_guard<std::mutex> exec_lock(entry->exec_mu);
  void* workspace_ptr = nullptr;
  if (entry->workspace_bytes > 0) {
    workspace = kernel.GetScratchBuffer<void>(static_cast<size_t>(entry->workspace_bytes),
                                              context->GetComputeStream());
    workspace_ptr = workspace.get();
  }
  std::unordered_map<int64_t, void*> variant_pack{
      {kUidA, const_cast<void*>(tensors.a.DataRaw())},
      {kUidB, const_cast<void*>(tensors.b.DataRaw())},
      {kUidBias, const_cast<void*>(tensors.bias.DataRaw())},
      {kUidY, tensors.y.MutableDataRaw()},
  };
  HIPDNN_FE_RETURN_IF_ERROR(entry->graph->execute(handle, variant_pack, workspace_ptr));
  return Status::OK();
}

#endif  // USE_HIPDNN

Status InferMatMulShape(const TensorShape& a, const TensorShape& b, TensorShape& y) {
  if (a.NumDimensions() < 2 || b.NumDimensions() < 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "GemmBiasAct: A/B must be rank >= 2");
  }
  const int64_t k_a = a[a.NumDimensions() - 1];
  const int64_t k_b = b[b.NumDimensions() - 2];
  const int64_t n = b[b.NumDimensions() - 1];
  if (k_a != k_b) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "GemmBiasAct: K mismatch A=", k_a, " B=", k_b);
  }
  std::vector<int64_t> out;
  out.reserve(a.NumDimensions());
  for (size_t i = 0; i + 1 < a.NumDimensions(); ++i) {
    out.push_back(a[i]);
  }
  out.push_back(n);
  y = TensorShape(out);
  return Status::OK();
}

}  // namespace

template <typename T>
GemmBiasAct<T>::GemmBiasAct(const OpKernelInfo& info) : RocmKernel(info) {
  activation_ = info.GetAttrOrDefault<std::string>("activation", "gelu");
}

#if defined(USE_HIPDNN)

#define REGISTER_GEMM_BIAS_ACT(T)                                \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                 \
      GemmBiasAct,                                               \
      kHygonDomain,                                              \
      1,                                                         \
      T,                                                         \
      kRocmExecutionProvider,                                    \
      (*KernelDefBuilder::Create())                              \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      GemmBiasAct<T>)

REGISTER_GEMM_BIAS_ACT(float);
REGISTER_GEMM_BIAS_ACT(MLFloat16);

template <typename T>
Status GemmBiasAct<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* A = context->Input<Tensor>(0);
  const Tensor* B = context->Input<Tensor>(1);
  const Tensor* Bias = context->Input<Tensor>(2);
  ORT_RETURN_IF(A == nullptr || B == nullptr || Bias == nullptr, "GemmBiasAct: missing input");

  TensorShape y_shape;
  ORT_RETURN_IF_ERROR(InferMatMulShape(A->Shape(), B->Shape(), y_shape));
  Tensor* Y = context->Output(0, y_shape);
  ORT_RETURN_IF(Y == nullptr, "GemmBiasAct: failed to allocate Y");
  if (y_shape.Size() == 0) {
    return Status::OK();
  }

  const GemmActTensors tensors{*A, *B, *Bias, *Y};
  IAllocatorUniquePtr<void> workspace;
  ORT_RETURN_IF_ERROR(RunGemmBiasAct(*this, context, tensors, activation_, workspace));
  return HIP_CALL(hipGetLastError());
}

template class GemmBiasAct<float>;
template class GemmBiasAct<MLFloat16>;

#else  // !USE_HIPDNN

#define REGISTER_GEMM_BIAS_ACT_STUB(T)                           \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                 \
      GemmBiasAct,                                               \
      kHygonDomain,                                              \
      1,                                                         \
      T,                                                         \
      kRocmExecutionProvider,                                    \
      (*KernelDefBuilder::Create())                              \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      GemmBiasAct<T>)

REGISTER_GEMM_BIAS_ACT_STUB(float);
REGISTER_GEMM_BIAS_ACT_STUB(MLFloat16);

template <typename T>
Status GemmBiasAct<T>::ComputeInternal(OpKernelContext* /*context*/) const {
  return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "GemmBiasAct requires ORT built with onnxruntime_USE_HIPDNN=ON");
}

template class GemmBiasAct<float>;
template class GemmBiasAct<MLFloat16>;

#endif  // USE_HIPDNN

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
