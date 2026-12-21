// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "core/providers/rocm/nn/frontend_layer_norm.h"

#if defined(USE_HIPDNN)

#include <cstdint>
#include <cstdio>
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

#define HIPDNN_FRONTEND_SKIP_JSON_LIB 1
#include <hipdnn_frontend.hpp>

namespace onnxruntime {
namespace rocm {
namespace {

namespace fe = hipdnn_frontend;
namespace fg = hipdnn_frontend::graph;

#define HIPDNN_FE_RETURN_IF_ERROR(expr)                                                         \
  do {                                                                                          \
    const fe::Error _fe_err = (expr);                                                           \
    if (_fe_err.is_bad()) {                                                                     \
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "LayerNorm frontend: ", _fe_err.get_message()); \
    }                                                                                           \
  } while (0)

constexpr int64_t kUidX = 1;
constexpr int64_t kUidScale = 2;
constexpr int64_t kUidBias = 3;
constexpr int64_t kUidY = 4;

std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i) + 1] * dims[static_cast<size_t>(i) + 1];
  }
  return strides;
}

std::shared_ptr<fg::TensorAttributes> MakeTensorAttr(const std::string& name,
                                                     const std::vector<int64_t>& dims,
                                                     fe::DataType dtype, int64_t uid) {
  return std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes()
          .set_name(name)
          .set_dim(dims)
          .set_stride(RowMajorStrides(dims))
          .set_data_type(dtype)
          .set_uid(uid));
}

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v));
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

struct LnGraphKey {
  hipdnnHandle_t handle = nullptr;
  bool is_fp16 = false;
  int64_t normalized_dim_count = 0;
  uint32_t epsilon_bits = 0;
  std::vector<int64_t> x_dims;
  std::vector<int64_t> scale_dims;
  std::vector<int64_t> bias_dims;

  bool operator==(const LnGraphKey& o) const {
    return handle == o.handle && is_fp16 == o.is_fp16 &&
           normalized_dim_count == o.normalized_dim_count && epsilon_bits == o.epsilon_bits &&
           x_dims == o.x_dims && scale_dims == o.scale_dims && bias_dims == o.bias_dims;
  }
};

struct LnGraphKeyHash {
  size_t operator()(const LnGraphKey& k) const {
    size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.handle));
    auto mix = [&h](size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(std::hash<bool>{}(k.is_fp16));
    mix(std::hash<int64_t>{}(k.normalized_dim_count));
    mix(std::hash<uint32_t>{}(k.epsilon_bits));
    auto mix_vec = [&](const std::vector<int64_t>& dims) {
      mix(dims.size());
      for (int64_t d : dims) {
        mix(std::hash<int64_t>{}(d));
      }
    };
    mix_vec(k.x_dims);
    mix_vec(k.scale_dims);
    mix_vec(k.bias_dims);
    return h;
  }
};

struct CachedLnGraph {
  std::shared_ptr<fg::Graph> graph;
  int64_t workspace_bytes = 0;
  std::mutex exec_mu;
};

using LnGraphCache = std::unordered_map<LnGraphKey, std::shared_ptr<CachedLnGraph>, LnGraphKeyHash>;

std::mutex& CacheMutex() {
  static std::mutex mu;
  return mu;
}

// Heap-allocate and never destroy the map itself. hipdnn_frontend::Graph::~Graph talks to the
// hipDNN backend; a function-local static map would run that destructor during process exit
// after the backend is already gone (SIGSEGV). Entries are cleared explicitly while hipDNN is
// still alive (stream destroy / provider Shutdown). Leaving the empty map leaked is intentional.
LnGraphCache& GraphCache() {
  static LnGraphCache* cache = new LnGraphCache();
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

Status BuildLayerNormGraph(const LnGraphKey& key, float epsilon, std::shared_ptr<CachedLnGraph>& out) {
  const fe::DataType io_dtype = key.is_fp16 ? fe::DataType::HALF : fe::DataType::FLOAT;

  auto graph = std::make_shared<fg::Graph>();
  graph->set_name("LayerNorm")
      .set_io_data_type(io_dtype)
      .set_compute_data_type(fe::DataType::FLOAT);

  auto x_t = MakeTensorAttr("x", key.x_dims, io_dtype, kUidX);
  auto scale_t = MakeTensorAttr("scale", key.scale_dims, io_dtype, kUidScale);
  auto bias_t = MakeTensorAttr("bias", key.bias_dims, io_dtype, kUidBias);
  auto epsilon_t = std::make_shared<fg::TensorAttributes>(
      fg::Tensor_attributes().set_name("epsilon").set_value(epsilon));

  auto attrs = fg::LayernormAttributes()
                   .set_name("layernorm_inference")
                   .set_epsilon(epsilon_t)
                   .set_forward_phase(fe::NormFwdPhase_t::INFERENCE)
                   .set_normalized_dim_count(key.normalized_dim_count);

  auto outputs = graph->layernorm(x_t, scale_t, bias_t, attrs);
  auto y_t = outputs[0];
  y_t->set_output(true)
      .set_uid(kUidY)
      .set_data_type(io_dtype)
      .set_dim(key.x_dims)
      .set_stride(RowMajorStrides(key.x_dims));

  HIPDNN_FE_RETURN_IF_ERROR(graph->validate());
  HIPDNN_FE_RETURN_IF_ERROR(graph->build(key.handle));

  int64_t workspace_bytes = 0;
  HIPDNN_FE_RETURN_IF_ERROR(graph->get_workspace_size(workspace_bytes));

  auto cached = std::make_shared<CachedLnGraph>();
  cached->graph = std::move(graph);
  cached->workspace_bytes = workspace_bytes;
  out = std::move(cached);
  return Status::OK();
}

Status ExecuteLayerNormGraph(const RocmKernel& kernel, OpKernelContext* context, const LnGraphKey& key,
                             float epsilon, const FrontendLayerNormTensors& tensors,
                             IAllocatorUniquePtr<void>& workspace) {
  ORT_RETURN_IF(key.handle == nullptr, "LayerNorm frontend: handle is null");
  const void* x = tensors.x.DataRaw();
  const void* scale = tensors.scale.DataRaw();
  const void* bias = tensors.bias->DataRaw();
  void* y = tensors.y.MutableDataRaw();
  ORT_RETURN_IF(x == nullptr || scale == nullptr || bias == nullptr || y == nullptr,
                "LayerNorm frontend: null tensor pointer");

  std::shared_ptr<CachedLnGraph> entry;
  {
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& cache = GraphCache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;
    }
  }

  if (!entry) {
    std::shared_ptr<CachedLnGraph> built;
    ORT_RETURN_IF_ERROR(BuildLayerNormGraph(key, epsilon, built));
    std::lock_guard<std::mutex> lock(CacheMutex());
    auto& cache = GraphCache();
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;  // another thread won the build race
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
      {kUidX, const_cast<void*>(x)},
      {kUidScale, const_cast<void*>(scale)},
      {kUidBias, const_cast<void*>(bias)},
      {kUidY, y},
  };

  HIPDNN_FE_RETURN_IF_ERROR(entry->graph->execute(key.handle, variant_pack, workspace_ptr));
  return Status::OK();
}

bool EnvFlagEnabled(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] == '1';
}

bool CanUseRocmFrontendLayerNorm(size_t x_rank, int64_t axis, int64_t broadcast_param, bool has_bias,
                                 bool need_mean_or_inv_var, bool simplified, bool dtype_supported) {
  // ORT_DISABLE_FRONTEND_LN=1 -> force HostApplyLayerNorm (A/B bench).
  if (EnvFlagEnabled("ORT_DISABLE_FRONTEND_LN")) {
    return false;
  }
  const bool log = EnvFlagEnabled("ORT_FRONTEND_LN_LOG");
  auto reject = [&](const char* why) {
    if (log) {
      static std::mutex log_mu;
      static int n = 0;
      std::lock_guard<std::mutex> g(log_mu);
      if (n < 32) {
        fprintf(stderr,
                "[frontend_ln] reject #%d: %s (rank=%zu axis=%ld bcast=%ld bias=%d stats=%d "
                "simp=%d dtype=%d)\n",
                n, why, x_rank, static_cast<long>(axis), static_cast<long>(broadcast_param),
                static_cast<int>(has_bias), static_cast<int>(need_mean_or_inv_var),
                static_cast<int>(simplified), static_cast<int>(dtype_supported));
        ++n;
      }
    }
    return false;
  };
  if (!dtype_supported) return reject("dtype");
  if (simplified) return reject("simplified");
  if (!has_bias) return reject("no_bias");
  if (need_mean_or_inv_var) return reject("need_stats");
  // Match MXR gate: frontend LN expects rank >= 3 and no scale/bias broadcast.
  if (x_rank < 3) return reject("rank<3");
  if (broadcast_param != 0) return reject("broadcast");
  if (axis < 0 || static_cast<size_t>(axis) >= x_rank) return reject("bad_axis");
  if (log) {
    static std::mutex log_mu;
    static int n = 0;
    std::lock_guard<std::mutex> g(log_mu);
    if (n < 16) {
      fprintf(stderr, "[frontend_ln] accept #%d rank=%zu axis=%ld\n", n, x_rank,
              static_cast<long>(axis));
      ++n;
    }
  }
  return true;
}

}  // namespace

bool TryRunRocmFrontendLayerNorm(const RocmKernel& kernel, OpKernelContext* context,
                                 const FrontendLayerNormTensors& tensors, const FrontendLayerNormConfig& config) {
  const auto dims = tensors.x.Shape().GetDims();
  const bool is_fp16 = tensors.x.IsDataType<MLFloat16>();
  const bool dtype_supported =
      (is_fp16 || tensors.x.IsDataType<float>()) && tensors.x.DataType() == tensors.y.DataType();
  if (!CanUseRocmFrontendLayerNorm(dims.size(), config.axis, config.broadcast_param,
                                   tensors.bias != nullptr, config.need_stats, config.simplified, dtype_supported)) {
    return false;
  }

  // The support check guarantees a valid axis and non-broadcast scale and bias.
  LnGraphKey key;
  key.handle = kernel.GetHipdnnHandle(context);
  key.is_fp16 = is_fp16;
  key.normalized_dim_count = static_cast<int64_t>(dims.size()) - config.axis;
  key.epsilon_bits = FloatBits(config.epsilon);
  key.x_dims.assign(dims.begin(), dims.end());
  key.scale_dims.assign(dims.begin() + config.axis, dims.end());
  key.bias_dims = key.scale_dims;

  IAllocatorUniquePtr<void> workspace;
  const Status st = ExecuteLayerNormGraph(kernel, context, key, config.epsilon, tensors, workspace);
  if (!st.IsOK()) {
    if (EnvFlagEnabled("ORT_FRONTEND_LN_LOG")) {
      static std::mutex log_mu;
      static int n = 0;
      std::lock_guard<std::mutex> g(log_mu);
      if (n < 16) {
        fprintf(stderr, "[frontend_ln] execute fail #%d: %s | x=[", n, st.ErrorMessage().c_str());
        for (size_t i = 0; i < key.x_dims.size(); ++i) {
          fprintf(stderr, "%ld%s", static_cast<long>(key.x_dims[i]), i + 1 == key.x_dims.size() ? "" : ",");
        }
        fprintf(stderr, "] fp16=%d ndc=%ld\n", static_cast<int>(key.is_fp16),
                static_cast<long>(key.normalized_dim_count));
        ++n;
      }
    }
  } else {
    if (EnvFlagEnabled("ORT_FRONTEND_LN_LOG")) {
      static std::mutex log_mu;
      static int n = 0;
      std::lock_guard<std::mutex> g(log_mu);
      if (n < 8) {
        fprintf(stderr, "[frontend_ln] execute OK #%d\n", n);
        ++n;
      }
    }
  }
  return st.IsOK();
}

namespace {
struct LayerNormCacheClearRegistrar {
  LayerNormCacheClearRegistrar() {
    RegisterRocmHipdnnFeGraphCacheClear([](hipdnnHandle_t handle_or_null) {
      ClearCacheEntries(handle_or_null);
    });
  }
};
const LayerNormCacheClearRegistrar kLayerNormCacheClearRegistrar;
}  // namespace

}  // namespace rocm
}  // namespace onnxruntime

#endif  // USE_HIPDNN
