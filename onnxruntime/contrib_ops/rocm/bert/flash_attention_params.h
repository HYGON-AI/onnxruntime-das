// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#pragma once

// Use the structures and exported bridge declarations from the same HIPC checkout.
#include "flash_hg_bridge.h"

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace flash_attn {

inline int RoundMultiple(int x, int m) {
  return (x + m - 1) / m * m;
}

}  // namespace flash_attn
}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
