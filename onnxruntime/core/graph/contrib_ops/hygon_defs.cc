// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "core/graph/constants.h"
#include "core/graph/contrib_ops/contrib_defs.h"

#if defined(USE_ROCM)

#if defined(_WIN32) && !defined(NDEBUG)
#pragma warning(disable : 26426)
#endif

using namespace ::ONNX_NAMESPACE;

namespace onnxruntime {
namespace contrib {

constexpr const char* MultiHeadAttentionWithAttnMask_ver1_doc = R"DOC(
Hygon Multi-Head Attention with explicit attention mask / bias (MIGraphX-aligned).

Inputs are BSHD: query/key/value shaped (batch, seqlen, num_heads, head_dim).
float16 uses HIPC FlashAttention: head_dim 32/64/128 for bool or uint8 masks,
and 32 for bias or bias with an additive mask. float uses a gemm+softmax generic path
(MIGraphX multi_head_attention_generic-aligned).
bias and mask are optional but at least one must be provided:
  - bias only -> relative bias (bias / bias_144)
  - bool/uint8 mask only -> attnmask
  - bias + additive mask -> additive (additive / additive_144)
)DOC";

ONNX_HYGON_OPERATOR_SET_SCHEMA(
    MultiHeadAttentionWithAttnMask, 1,
    OpSchema()
        .SetDoc(MultiHeadAttentionWithAttnMask_ver1_doc)
        .Attr("num_heads", "Number of attention heads", AttributeProto::INT)
        .Attr("scale",
              "Custom scale. Default is 1/sqrt(head_dim).",
              AttributeProto::FLOAT,
              OPTIONAL_VALUE)
        .Input(0, "query", "Query tensor (batch, seqlen_q, num_heads, head_dim), BSHD", "T")
        .Input(1, "key", "Key tensor (batch, seqlen_k, num_heads, head_dim), BSHD", "T")
        .Input(2, "value", "Value tensor (batch, seqlen_k, num_heads, head_dim), BSHD", "T")
        .Input(3, "bias",
               "Optional attention bias (num_heads, seqlen_q, seqlen_k) or "
               "(1, num_heads, seqlen_q, seqlen_k)",
               "T",
               OpSchema::Optional)
        .Input(4, "mask",
               "Optional bool/uint8 attention mask (batch, num_heads, seqlen_q, seqlen_k) or "
               "(1, batch, num_heads, seqlen_q, seqlen_k); or additive mask "
               "(num_windows, seqlen_q, seqlen_k) / (1, num_windows, 1, seqlen_q, seqlen_k)",
               "Tmask",
               OpSchema::Optional)
        .Output(0, "output", "Output tensor (batch, seqlen_q, num_heads, head_dim), BSHD", "T")
        .TypeConstraint("T", {"tensor(float)", "tensor(float16)"},
                        "Constrain Q/K/V/bias/output to float or float16.")
        .TypeConstraint("Tmask",
                        {"tensor(bool)", "tensor(uint8)", "tensor(float)", "tensor(float16)"},
                        "Bool/uint8 attnmask or float/float16 additive mask.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          ONNX_NAMESPACE::propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (hasInputShape(ctx, 0)) {
            ONNX_NAMESPACE::propagateShapeFromInputToOutput(ctx, 0, 0);
          }
        }));

constexpr const char* MSDeformAttn_ver1_doc = R"DOC(
Hygon Multi-Scale Deformable Attention (inference), backed by hipDNN deform_attn_fprop.

Inputs follow hipDNN DeformAttentionFprop:
  - value: (batch, n_keys, num_heads, head_dim)
  - spatial_shapes: (num_levels, 2) int64
  - level_start_index: (num_levels,) int64
  - sampling_locations: (batch, n_queries, num_heads, num_levels, num_points, 2)
  - attention_weights: (batch, n_queries, num_heads, num_levels, num_points)
Output:
  - output: (batch, n_queries, num_heads * head_dim)

float and float16 are supported. Failures from hipDNN are hard errors (no fallback).
)DOC";

ONNX_HYGON_OPERATOR_SET_SCHEMA(
    MSDeformAttn, 1,
    OpSchema()
        .SetDoc(MSDeformAttn_ver1_doc)
        .Input(0, "value",
               "Value tensor (batch, n_keys, num_heads, head_dim)", "T")
        .Input(1, "spatial_shapes",
               "Spatial shapes per level (num_levels, 2), int64", "Tind")
        .Input(2, "level_start_index",
               "Start index of each level in the key sequence (num_levels,), int64", "Tind")
        .Input(3, "sampling_locations",
               "Normalized sampling locations "
               "(batch, n_queries, num_heads, num_levels, num_points, 2)",
               "T")
        .Input(4, "attention_weights",
               "Attention weights "
               "(batch, n_queries, num_heads, num_levels, num_points)",
               "T")
        .Output(0, "output",
                "Output tensor (batch, n_queries, num_heads * head_dim)", "T")
        .TypeConstraint("T", {"tensor(float)", "tensor(float16)"},
                        "Constrain value/locations/weights/output to float or float16.")
        .TypeConstraint("Tind", {"tensor(int64)"},
                        "Constrain spatial_shapes and level_start_index to int64.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          ONNX_NAMESPACE::propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (!hasInputShape(ctx, 0) || !hasInputShape(ctx, 3)) {
            return;
          }
          const auto& value_shape = ctx.getInputType(0)->tensor_type().shape();
          const auto& loc_shape = ctx.getInputType(3)->tensor_type().shape();
          if (value_shape.dim_size() != 4 || loc_shape.dim_size() != 6) {
            return;
          }
          auto* out = ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();
          out->clear_dim();
          *out->add_dim() = value_shape.dim(0);  // batch
          *out->add_dim() = loc_shape.dim(1);    // n_queries
          auto* embed = out->add_dim();
          // num_heads * head_dim when both known
          if (value_shape.dim(2).has_dim_value() && value_shape.dim(3).has_dim_value()) {
            embed->set_dim_value(value_shape.dim(2).dim_value() * value_shape.dim(3).dim_value());
          }
        }));

constexpr const char* GemmBiasAct_ver1_doc = R"DOC(
Hygon fused MatMul + Bias + Activation (hipDNN gemm_act).

Y = Act(MatMul(A, B) + Bias)
  - A: (..., M, K)
  - B: (K, N) or (..., K, N); batch-broadcast weight uses stride-0 on batch
  - Bias: (N,) or broadcastable to (..., M, N) trailing dims
  - activation: "gelu" | "gelu_tanh" | "relu" | "sigmoid" | "tanh" | "swish"
)DOC";

ONNX_HYGON_OPERATOR_SET_SCHEMA(
    GemmBiasAct, 1,
    OpSchema()
        .SetDoc(GemmBiasAct_ver1_doc)
        .Attr("activation",
              "Activation after bias add. One of: gelu, gelu_tanh, relu, sigmoid, tanh, swish.",
              AttributeProto::STRING,
              std::string("gelu"))
        .Input(0, "A", "Left MatMul operand (..., M, K)", "T")
        .Input(1, "B", "Right MatMul operand (K, N) or (..., K, N)", "T")
        .Input(2, "Bias", "Bias broadcastable to MatMul output trailing dims", "T")
        .Output(0, "Y", "Activated output (..., M, N)", "T")
        .TypeConstraint("T", {"tensor(float)", "tensor(float16)"},
                        "Constrain A/B/Bias/Y to float or float16.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          ONNX_NAMESPACE::propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (!hasInputShape(ctx, 0) || !hasInputShape(ctx, 1)) {
            return;
          }
          const auto& a = ctx.getInputType(0)->tensor_type().shape();
          const auto& b = ctx.getInputType(1)->tensor_type().shape();
          if (a.dim_size() < 2 || b.dim_size() < 2) {
            return;
          }
          // Y dims = A[..., :-1] + B[-1]
          auto* out = ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();
          out->clear_dim();
          for (int i = 0; i < a.dim_size() - 1; ++i) {
            *out->add_dim() = a.dim(i);
          }
          *out->add_dim() = b.dim(b.dim_size() - 1);
        }));

constexpr const char* SkipLayerNorm_ver1_doc = R"DOC(
Hygon fused residual Add + LayerNormalization (hipDNN pointwise ADD + layernorm).

Y = LayerNorm(X + Skip; Gamma, Beta)
  - X, Skip: same shape (..., hidden)
  - Gamma, Beta: (hidden,) matching the normalized trailing dims (axis=-1)
  - epsilon: LN epsilon
)DOC";

ONNX_HYGON_OPERATOR_SET_SCHEMA(
    SkipLayerNorm, 1,
    OpSchema()
        .SetDoc(SkipLayerNorm_ver1_doc)
        .Attr("epsilon",
              "Epsilon to avoid division by zero in LayerNorm.",
              AttributeProto::FLOAT,
              1e-5f)
        .Input(0, "X", "Input tensor (..., hidden)", "T")
        .Input(1, "Skip", "Residual tensor, same shape as X", "T")
        .Input(2, "Gamma", "LayerNorm scale (hidden,)", "T")
        .Input(3, "Beta", "LayerNorm bias (hidden,)", "T")
        .Output(0, "Y", "Normalized output, same shape as X", "T")
        .TypeConstraint("T", {"tensor(float)", "tensor(float16)"},
                        "Constrain X/Skip/Gamma/Beta/Y to float or float16.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          ONNX_NAMESPACE::propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (hasInputShape(ctx, 0)) {
            ONNX_NAMESPACE::propagateShapeFromInputToOutput(ctx, 0, 0);
          }
        }));

}  // namespace contrib
}  // namespace onnxruntime

#endif  // defined(USE_ROCM)
