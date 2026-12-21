// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#pragma once

#if defined(USE_ROCM)

#include "core/graph/onnx_protobuf.h"
#include "core/graph/contrib_ops/ms_schema.h"

namespace onnxruntime {
namespace contrib {

class ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, MultiHeadAttentionWithAttnMask);
class ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, MSDeformAttn);
class ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, GemmBiasAct);
class ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, SkipLayerNorm);

class OpSet_Hygon_ver1 {
 public:
  static void ForEachSchema(std::function<void(ONNX_NAMESPACE::OpSchema&&)> fn) {
    fn(GetOpSchema<ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, MultiHeadAttentionWithAttnMask)>());
    fn(GetOpSchema<ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, MSDeformAttn)>());
    fn(GetOpSchema<ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, GemmBiasAct)>());
    fn(GetOpSchema<ONNX_OPERATOR_SET_SCHEMA_CLASS_NAME(Hygon, 1, SkipLayerNorm)>());
  }
};

}  // namespace contrib
}  // namespace onnxruntime

#endif  // defined(USE_ROCM)
