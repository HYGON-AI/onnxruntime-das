// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "contrib_ops/rocm/bert/hygon_skip_layer_norm.h"

#include <cstdint>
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

#define HIPDNN_FE_RETURN_IF_ERROR(expr)                                                              \
  do {                                                                                               \
    const fe::Error _fe_err = (expr);                                                                \
    if (_fe_err.is_bad()) {                                                                          \
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "SkipLayerNorm hipDNN: ", _fe_err.get_message());   \
    }                                                                                                \
  } while (0)

constexpr int64_t kUidX = 1;
constexpr int64_t kUidSkip = 2;
constexpr int64_t kUidGamma = 3;
constexpr int64_t kUidBeta = 4;
constexpr int64_t kUidY = 5;

std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i) + 1] * dims[static_cast<size_t>(i) + 1];
  }
  return strides;
}

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v));
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

struct SkipLnKey {
  hipdnnHandle_t handle = nullptr;
  bool is_fp16 = false;
  int64_t normalized_dim_count = 0;
  uint32_t epsilon_bits = 0;
  std::vector<int64_t> x_dims;
  std::vector<int64_t> gamma_dims;
  std::vector<int64_t> beta_dims;

  bool operator==(const SkipLnKey& o) const {
    return handle == o.handle && is_fp16 == o.is_fp16 &&
           normalized_dim_count == o.normalized_dim_count && epsilon_bits == o.epsilon_bits &&
           x_dims == o.x_dims && gamma_dims == o.gamma_dims && beta_dims == o.beta_dims;
  }
};

struct SkipLnKeyHash {
  size_t operator()(const SkipLnKey& k) const {
    size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.handle));
    auto mix = [&h](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(std::hash<bool>{}(k.is_fp16));
    mix(std::hash<int64_t>{}(k.normalized_dim_count));
    mix(std::hash<uint32_t>{}(k.epsilon_bits));
    auto mix_vec = [&](const std::vector<int64_t>& v) {
      mix(v.size());
      for (int64_t x : v) mix(std::hash<int64_t>{}(x));
    };
    mix_vec(k.x_dims);
    mix_vec(k.gamma_dims);
    mix_vec(k.beta_dims);
    return h;
  }
};

struct CachedSkipLn {
  std::shared_ptr<fg::Graph> graph;
  int64_t workspace_bytes = 0;
  std::mutex exec_mu;
};

std::mutex& CacheMutex() {
  // Intentional leak: avoid static destruction after hipDNN teardown.
  static auto* mu = new std::mutex();
  return *mu;
}

std::unordered_map<SkipLnKey, std::shared_ptr<CachedSkipLn>, SkipLnKeyHash>& GraphCache() {
  // Heap-allocate map; never destroy it (same as LayerNorm FE cache).
  static auto* cache = new std::unordered_map<SkipLnKey, std::shared_ptr<CachedSkipLn>, SkipLnKeyHash>();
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

struct SkipLnCacheClearRegistrar {
  SkipLnCacheClearRegistrar() {
    RegisterRocmHipdnnFeGraphCacheClear([](hipdnnHandle_t handle_or_null) {
      ClearCacheEntries(handle_or_null);
    });
  }
};
const SkipLnCacheClearRegistrar kSkipLnCacheClearRegistrar;

Status BuildSkipLnGraph(const SkipLnKey& key, float epsilon, std::shared_ptr<CachedSkipLn>& out) {
  const fe::DataType io = key.is_fp16 ? fe::DataType::HALF : fe::DataType::FLOAT;
  auto graph = std::make_shared<fg::Graph>();
  graph->set_name("SkipLayerNorm")
      .set_io_data_type(io)
      .set_intermediate_data_type(io)
      .set_compute_data_type(fe::DataType::FLOAT);

  auto x = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("X")
          .set_dim(key.x_dims)
          .set_stride(RowMajorStrides(key.x_dims))
          .set_data_type(io)
          .set_uid(kUidX));
  auto skip = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("Skip")
          .set_dim(key.x_dims)
          .set_stride(RowMajorStrides(key.x_dims))
          .set_data_type(io)
          .set_uid(kUidSkip));
  auto gamma = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("Gamma")
          .set_dim(key.gamma_dims)
          .set_stride(RowMajorStrides(key.gamma_dims))
          .set_data_type(io)
          .set_uid(kUidGamma));
  auto beta = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name("Beta")
          .set_dim(key.beta_dims)
          .set_stride(RowMajorStrides(key.beta_dims))
          .set_data_type(io)
          .set_uid(kUidBeta));
  auto epsilon_t = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes().set_name("epsilon").set_value(epsilon));

  auto sum = graph->pointwise(
      x, skip, fg::PointwiseAttributes().set_name("skip_add").set_mode(fe::PointwiseMode_t::ADD));
  sum->set_data_type(io);

  auto attrs = fg::LayernormAttributes()
                   .set_name("layernorm")
                   .set_epsilon(epsilon_t)
                   .set_forward_phase(fe::NormFwdPhase_t::INFERENCE)
                   .set_normalized_dim_count(key.normalized_dim_count);
  auto outputs = graph->layernorm(sum, gamma, beta, attrs);
  auto y = outputs[0];
  y->set_output(true)
      .set_uid(kUidY)
      .set_data_type(io)
      .set_dim(key.x_dims)
      .set_stride(RowMajorStrides(key.x_dims));

  HIPDNN_FE_RETURN_IF_ERROR(graph->validate());
  HIPDNN_FE_RETURN_IF_ERROR(graph->build(key.handle));

  int64_t workspace_bytes = 0;
  HIPDNN_FE_RETURN_IF_ERROR(graph->get_workspace_size(workspace_bytes));

  auto cached = std::make_shared<CachedSkipLn>();
  cached->graph = std::move(graph);
  cached->workspace_bytes = workspace_bytes;
  out = std::move(cached);
  return Status::OK();
}

struct SkipLnTensors {
  const Tensor& x;
  const Tensor& skip;
  const Tensor& gamma;
  const Tensor& beta;
  Tensor& y;
};

Status RunSkipLayerNorm(const RocmKernel& kernel, OpKernelContext* context, const SkipLnTensors& tensors,
                        float epsilon, IAllocatorUniquePtr<void>& workspace) {
  const auto handle = kernel.GetHipdnnHandle(context);
  ORT_RETURN_IF(handle == nullptr, "SkipLayerNorm: hipDNN handle is null");

  const auto dims = tensors.x.Shape().GetDims();
  SkipLnKey key;
  key.handle = handle;
  key.is_fp16 = tensors.x.IsDataType<MLFloat16>();
  key.normalized_dim_count = 1;
  key.epsilon_bits = FloatBits(epsilon);
  key.x_dims.assign(dims.begin(), dims.end());
  key.gamma_dims = {dims.back()};
  key.beta_dims = key.gamma_dims;

  std::shared_ptr<CachedSkipLn> entry;
  {
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& cache = GraphCache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;
    }
  }
  if (!entry) {
    std::shared_ptr<CachedSkipLn> built;
    ORT_RETURN_IF_ERROR(BuildSkipLnGraph(key, epsilon, built));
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
      {kUidX, const_cast<void*>(tensors.x.DataRaw())},
      {kUidSkip, const_cast<void*>(tensors.skip.DataRaw())},
      {kUidGamma, const_cast<void*>(tensors.gamma.DataRaw())},
      {kUidBeta, const_cast<void*>(tensors.beta.DataRaw())},
      {kUidY, tensors.y.MutableDataRaw()},
  };
  HIPDNN_FE_RETURN_IF_ERROR(entry->graph->execute(handle, variant_pack, workspace_ptr));
  return Status::OK();
}

#endif  // USE_HIPDNN

}  // namespace

template <typename T>
SkipLayerNorm<T>::SkipLayerNorm(const OpKernelInfo& info) : RocmKernel(info) {
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
}

#if defined(USE_HIPDNN)

#define REGISTER_SKIP_LAYER_NORM(T)                                  \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                     \
      SkipLayerNorm,                                                 \
      kHygonDomain,                                                  \
      1,                                                             \
      T,                                                             \
      kRocmExecutionProvider,                                        \
      (*KernelDefBuilder::Create())                                  \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()),    \
      SkipLayerNorm<T>)

REGISTER_SKIP_LAYER_NORM(float);
REGISTER_SKIP_LAYER_NORM(MLFloat16);

template <typename T>
Status SkipLayerNorm<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* X = context->Input<Tensor>(0);
  const Tensor* Skip = context->Input<Tensor>(1);
  const Tensor* Gamma = context->Input<Tensor>(2);
  const Tensor* Beta = context->Input<Tensor>(3);
  ORT_RETURN_IF(X == nullptr || Skip == nullptr || Gamma == nullptr || Beta == nullptr,
                "SkipLayerNorm: missing input");
  ORT_RETURN_IF(X->Shape() != Skip->Shape(), "SkipLayerNorm: X and Skip must have the same shape");

  const TensorShape& x_shape = X->Shape();
  Tensor* Y = context->Output(0, x_shape);
  ORT_RETURN_IF(Y == nullptr, "SkipLayerNorm: failed to allocate Y");
  if (x_shape.Size() == 0) {
    return Status::OK();
  }

  ORT_RETURN_IF(x_shape.NumDimensions() < 2, "SkipLayerNorm: rank must be >= 2");
  // axis = -1 → normalize last dim only (matches ground model LN axis=-1).
  const int64_t hidden_size = x_shape.GetDims().back();
  ORT_RETURN_IF(Gamma->Shape().Size() != hidden_size || Beta->Shape().Size() != hidden_size,
                "SkipLayerNorm: Gamma/Beta size must match normalized trailing dims");

  const SkipLnTensors tensors{*X, *Skip, *Gamma, *Beta, *Y};
  IAllocatorUniquePtr<void> workspace;
  ORT_RETURN_IF_ERROR(RunSkipLayerNorm(*this, context, tensors, epsilon_, workspace));
  return HIP_CALL(hipGetLastError());
}

template class SkipLayerNorm<float>;
template class SkipLayerNorm<MLFloat16>;

#else  // !USE_HIPDNN

#define REGISTER_SKIP_LAYER_NORM_STUB(T)                             \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                     \
      SkipLayerNorm,                                                 \
      kHygonDomain,                                                  \
      1,                                                             \
      T,                                                             \
      kRocmExecutionProvider,                                        \
      (*KernelDefBuilder::Create())                                  \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()),    \
      SkipLayerNorm<T>)

REGISTER_SKIP_LAYER_NORM_STUB(float);
REGISTER_SKIP_LAYER_NORM_STUB(MLFloat16);

template <typename T>
Status SkipLayerNorm<T>::ComputeInternal(OpKernelContext* /*context*/) const {
  return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "SkipLayerNorm requires ORT built with onnxruntime_USE_HIPDNN=ON");
}

template class SkipLayerNorm<float>;
template class SkipLayerNorm<MLFloat16>;

#endif  // USE_HIPDNN

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
