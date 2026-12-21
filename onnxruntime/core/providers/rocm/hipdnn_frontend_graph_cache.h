// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.
//
// Common lifecycle for hipDNN frontend Graph caches:
// register a clear callback; call ClearRocmHipdnnFeGraphCaches before hipdnnDestroy.

#pragma once

#if defined(USE_HIPDNN)

#include <hipdnn_backend.h>

namespace onnxruntime {
namespace rocm {

// handle == nullptr clears entries for all handles.
using RocmHipdnnFeGraphCacheClearFn = void (*)(hipdnnHandle_t handle_or_null);

void RegisterRocmHipdnnFeGraphCacheClear(RocmHipdnnFeGraphCacheClearFn fn);

// Destroy cached frontend Graphs while the backend is still alive.
void ClearRocmHipdnnFeGraphCaches(hipdnnHandle_t handle_or_null = nullptr);

}  // namespace rocm
}  // namespace onnxruntime

#endif  // USE_HIPDNN
