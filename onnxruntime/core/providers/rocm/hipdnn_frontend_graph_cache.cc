// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#if defined(USE_HIPDNN)

#include "core/providers/rocm/hipdnn_frontend_graph_cache.h"

#include <mutex>
#include <vector>

namespace onnxruntime {
namespace rocm {

namespace {

std::mutex& RegistryMutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

std::vector<RocmHipdnnFeGraphCacheClearFn>& Registry() {
  // Heap-allocate: avoid static destruction ordering vs hipDNN teardown.
  static auto* fns = new std::vector<RocmHipdnnFeGraphCacheClearFn>();
  return *fns;
}

}  // namespace

void RegisterRocmHipdnnFeGraphCacheClear(RocmHipdnnFeGraphCacheClearFn fn) {
  if (fn == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(RegistryMutex());
  auto& fns = Registry();
  for (auto existing : fns) {
    if (existing == fn) {
      return;
    }
  }
  fns.push_back(fn);
}

void ClearRocmHipdnnFeGraphCaches(hipdnnHandle_t handle_or_null) {
  std::vector<RocmHipdnnFeGraphCacheClearFn> snapshot;
  {
    std::lock_guard<std::mutex> lock(RegistryMutex());
    snapshot = Registry();
  }
  for (auto fn : snapshot) {
    fn(handle_or_null);
  }
}

}  // namespace rocm
}  // namespace onnxruntime

#endif  // USE_HIPDNN
