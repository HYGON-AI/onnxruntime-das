// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "contrib_ops/rocm/bert/multihead_attention_with_attn_mask.h"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "contrib_ops/rocm/bert/multihead_attention_with_attn_mask_generic.h"
#include "core/providers/rocm/rocm_common.h"

#if defined(USE_ROCM_FLASH_ATTENTION)
#include "contrib_ops/rocm/bert/flash_attention_params.h"
#include <hip/hip_fp16.h>
#endif

using namespace onnxruntime::rocm;
using namespace ::onnxruntime::common;
using namespace ONNX_NAMESPACE;

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace {

std::vector<MLDataType> SupportedTypes(bool is_mask) {
  std::vector<MLDataType> types{DataTypeImpl::GetTensorType<float>()};
#if defined(USE_ROCM_FLASH_ATTENTION)
  types.push_back(DataTypeImpl::GetTensorType<MLFloat16>());
#endif
  if (is_mask) {
    types.push_back(DataTypeImpl::GetTensorType<bool>());
    types.push_back(DataTypeImpl::GetTensorType<uint8_t>());
  }
  return types;
}

#if defined(USE_ROCM_FLASH_ATTENTION)

bool IsSpecializedArch(const hipDeviceProp_t& prop) {
  const std::string_view arch(prop.gcnArchName);
  const auto colon = arch.find(':');
  const std::string_view base = colon == std::string_view::npos ? arch : arch.substr(0, colon);
  return base == "gfx936" || base == "gfx938" || base == "gfx92a";
}

Status CheckBshdFp16(const Tensor& t, int64_t num_heads, const char* name) {
  if (!t.IsDataType<MLFloat16>()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: ", name, " must be float16");
  }
  const auto& dims = t.Shape().GetDims();
  if (dims.size() != 4 || dims[0] <= 0 || dims[1] <= 0 || dims[2] != num_heads || dims[3] <= 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: ", name,
                           " must be BSHD [batch, seqlen, num_heads, head_dim]");
  }
  return Status::OK();
}

Status CheckFp16Inputs(const MaskedAttentionInputs& inputs, int num_heads) {
  ORT_RETURN_IF_ERROR(CheckBshdFp16(inputs.query, num_heads, "query"));
  ORT_RETURN_IF_ERROR(CheckBshdFp16(inputs.key, num_heads, "key"));
  ORT_RETURN_IF_ERROR(CheckBshdFp16(inputs.value, num_heads, "value"));
  const auto& q = inputs.query.Shape();
  const auto& k = inputs.key.Shape();
  const auto& v = inputs.value.Shape();
  ORT_RETURN_IF(q[0] != k[0] || q[0] != v[0], "Q/K/V batch must match");
  ORT_RETURN_IF(q[3] != k[3] || q[3] != v[3], "Q/K/V head_dim must match");
  ORT_RETURN_IF(k[1] != v[1], "K/V seqlen must match");

  // HIPC strides and the fully masked row kernel use signed 32-bit indices.
  for (const Tensor* t : {&inputs.query, &inputs.key, &inputs.value, inputs.bias, inputs.mask}) {
    ORT_RETURN_IF(t && t->Shape().Size() > std::numeric_limits<int>::max(),
                  "MultiHeadAttentionWithAttnMask: tensor exceeds the HIPC indexing limit");
  }
  return Status::OK();
}

Status CheckBiasShape(const Tensor& bias, int64_t num_heads, int64_t seq_q, int64_t seq_k) {
  if (!bias.IsDataType<MLFloat16>()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: bias must be float16");
  }
  const auto& dims = bias.Shape().GetDims();
  if (dims.size() == 3) {
    if (dims[0] != num_heads || dims[1] != seq_q || dims[2] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: bias must be [num_heads, seqlen_q, seqlen_k]");
    }
  } else if (dims.size() == 4 && dims[0] == 1) {
    if (dims[1] != num_heads || dims[2] != seq_q || dims[3] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: bias must be [1, num_heads, seqlen_q, seqlen_k]");
    }
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: bias shape must be "
                           "[num_heads, seqlen_q, seqlen_k] or [1, num_heads, seqlen_q, seqlen_k]");
  }
  return Status::OK();
}

Status CheckBoolMaskShape(const Tensor& mask, int64_t batch, int64_t num_heads, int64_t seq_q, int64_t seq_k) {
  const auto& dims = mask.Shape().GetDims();
  if (dims.size() == 4) {
    if (dims[0] != batch || dims[1] != num_heads || dims[2] != seq_q || dims[3] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: attn_mask must be "
                             "[batch, num_heads, seqlen_q, seqlen_k]");
    }
  } else if (dims.size() == 5 && dims[0] == 1) {
    if (dims[1] != batch || dims[2] != num_heads || dims[3] != seq_q || dims[4] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: attn_mask must be "
                             "[1, batch, num_heads, seqlen_q, seqlen_k]");
    }
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: invalid attn_mask rank");
  }
  return Status::OK();
}

Status CheckAdditiveShape(const Tensor& mask, int64_t seq_q, int64_t seq_k, int64_t* num_windows) {
  const auto& dims = mask.Shape().GetDims();
  if (dims.size() == 3) {
    if (dims[1] != seq_q || dims[2] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: additive_mask must be "
                             "[num_windows, seqlen_q, seqlen_k]");
    }
    *num_windows = dims[0];
  } else if (dims.size() == 5 && dims[0] == 1 && dims[2] == 1) {
    if (dims[3] != seq_q || dims[4] != seq_k) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "MultiHeadAttentionWithAttnMask: additive_mask must be "
                             "[1, num_windows, 1, seqlen_q, seqlen_k]");
    }
    *num_windows = dims[1];
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "MultiHeadAttentionWithAttnMask: invalid additive_mask shape");
  }
  return Status::OK();
}

void FillBshdQkvStrides(Flash_fwd_params& params, int64_t Sq, int64_t Sk, int64_t H, int64_t D) {
  params.layout = 1;  // Contiguous BSHD.
  params.q_batch_stride = Sq * H * D;
  params.q_row_stride = H * D;
  params.q_head_stride = D;
  params.k_batch_stride = Sk * H * D;
  params.k_row_stride = H * D;
  params.k_head_stride = D;
  params.v_batch_stride = Sk * H * D;
  params.v_row_stride = H * D;
  params.v_head_stride = D;
  params.o_batch_stride = Sq * H * D;
  params.o_row_stride = H * D;
  params.o_head_stride = D;
  params.v_dim_stride = 1;
}

// HIPC aborts on unsupported combinations. Validate them before calling the bridge.
using MaskedForward = decltype(&flash_hg_run_mha_fwd_attnmask);

Status PrepareMask(const MaskedAttentionInputs& inputs, Flash_fwd_params_attnmask& params, MaskedForward& forward) {
  const Tensor* bias = inputs.bias;
  const Tensor* mask = inputs.mask;
  const int sq = params.seqlen_q;
  const int sk = params.seqlen_k;
  const bool is_144 = sq == 144 && sk == 144;

  if (inputs.HasBooleanMask()) {
    ORT_RETURN_IF(bias != nullptr, "bias cannot be combined with a boolean mask");
    ORT_RETURN_IF_ERROR(CheckBoolMaskShape(*mask, params.b, params.h, sq, sk));
    ORT_RETURN_IF(params.d != 32 && params.d != 64 && params.d != 128,
                  "attnmask variant requires head_dim 32, 64, or 128");
    // Optional leading singleton dimensions do not change contiguous strides.
    params.mask_ptr = const_cast<void*>(mask->DataRaw());
    params.mask_batch_stride = params.h * sq * sk;
    params.mask_head_stride = sq * sk;
    params.mask_seq_q_stride = sk;
    params.masked_value = -std::numeric_limits<float>::infinity();
    forward = flash_hg_run_mha_fwd_attnmask;
    return Status::OK();
  }

  ORT_RETURN_IF(!bias, "additive mask requires a bias input");
  ORT_RETURN_IF_ERROR(CheckBiasShape(*bias, params.h, sq, sk));
  ORT_RETURN_IF(params.d != 32, "bias and additive variants require head_dim 32");
  params.attn_bias_ptr = const_cast<void*>(bias->DataRaw());
  params.attn_bias_head_stride = sq * sk;
  params.attn_bias_seq_q_stride = sk;
  if (!mask) {
    forward = is_144 ? flash_hg_run_mha_fwd_attnmask_bias_144 : flash_hg_run_mha_fwd_attnmask_bias;
    return Status::OK();
  }

  int64_t windows = 0;
  ORT_RETURN_IF_ERROR(CheckAdditiveShape(*mask, sq, sk, &windows));
  ORT_RETURN_IF(windows <= 0 || params.b % windows != 0,
                "additive window count must be positive and divide batch");
  params.additive_mask_ptr = const_cast<void*>(mask->DataRaw());
  params.num_windows = static_cast<int>(windows);
  params.additive_mask_window_stride = sq * sk;
  params.additive_mask_seq_q_stride = sk;
  forward = is_144 ? flash_hg_run_mha_fwd_attnmask_additive_144 : flash_hg_run_mha_fwd_attnmask_additive;
  return Status::OK();
}

struct BoolMaskView {
  const uint8_t* data;
  int batch_stride;
  int head_stride;
  int row_stride;
};

// MIGraphX-aligned: rows where bool mask is all-false get mean(V) over seq_k.
__global__ void FillFullyMaskedRowsKernel(BoolMaskView mask,
                                          const half* __restrict__ value,  // BSHD [B,Sk,H,D]
                                          half* __restrict__ out,          // BSHD [B,Sq,H,D]
                                          int B, int H, int Sq, int Sk, int D) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * Sq * H;
  if (tid >= total) {
    return;
  }
  const int b = tid / (Sq * H);
  const int rem = tid % (Sq * H);
  const int sq = rem / H;
  const int h = rem % H;

  const uint8_t* row = mask.data + b * mask.batch_stride + h * mask.head_stride + sq * mask.row_stride;
  uint8_t kept = 0;
  for (int sk = 0; sk < Sk; ++sk) {
    kept = kept | row[sk];
  }
  if (kept != 0) {
    return;
  }

  // mean over Sk of V[b, sk, h, :]
  for (int d = 0; d < D; ++d) {
    float acc = 0.f;
    for (int sk = 0; sk < Sk; ++sk) {
      const int v_idx = ((b * Sk + sk) * H + h) * D + d;
      acc += __half2float(value[v_idx]);
    }
    acc /= static_cast<float>(Sk);
    const int o_idx = ((b * Sq + sq) * H + h) * D + d;
    out[o_idx] = __float2half(acc);
  }
}

Status LaunchFillFullyMaskedRows(hipStream_t stream, const Flash_fwd_params_attnmask& params) {
  const int total = params.b * params.seqlen_q * params.h;
  const int block = 256;
  const int grid = (total + block - 1) / block;
  const BoolMaskView mask{static_cast<const uint8_t*>(params.mask_ptr),
                          static_cast<int>(params.mask_batch_stride),
                          static_cast<int>(params.mask_head_stride),
                          static_cast<int>(params.mask_seq_q_stride)};
  FillFullyMaskedRowsKernel<<<grid, block, 0, stream>>>(
      mask, static_cast<const half*>(params.v_ptr), static_cast<half*>(params.o_ptr),
      params.b, params.h, params.seqlen_q, params.seqlen_k, params.d);
  return HIP_CALL(hipGetLastError());
}

#endif  // USE_ROCM_FLASH_ATTENTION

}  // namespace

ONNX_OPERATOR_KERNEL_EX(
    MultiHeadAttentionWithAttnMask,
    kHygonDomain,
    1,
    kRocmExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", SupportedTypes(/*is_mask=*/false))
        .TypeConstraint("Tmask", SupportedTypes(/*is_mask=*/true)),
    MultiHeadAttentionWithAttnMask);

MultiHeadAttentionWithAttnMask::MultiHeadAttentionWithAttnMask(const OpKernelInfo& info)
    : RocmKernel(info) {
  int64_t num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() && num_heads > 0);
  num_heads_ = static_cast<int>(num_heads);
  scale_ = info.GetAttrOrDefault<float>("scale", 0.0f);
}

Status MultiHeadAttentionWithAttnMask::ComputeInternal(OpKernelContext* context) const {
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* bias = context->Input<Tensor>(3);
  const Tensor* mask = context->Input<Tensor>(4);

  ORT_RETURN_IF(query == nullptr || key == nullptr || value == nullptr, "Q/K/V are required");
  const MaskedAttentionInputs inputs{*query, *key, *value, bias, mask};
  ORT_RETURN_IF(bias == nullptr && mask == nullptr,
                "MultiHeadAttentionWithAttnMask: at least one of bias or mask must be provided");
  // Tmask is independent of T in the schema. Do not silently ignore an FP16
  // additive mask in the FP32 implementation (or reinterpret it as FP32).
  ORT_RETURN_IF(mask && !inputs.HasBooleanMask() && mask->DataType() != query->DataType(),
                "MultiHeadAttentionWithAttnMask: additive mask must match the query type");

  // fp32 → gemm+softmax generic (MIGraphX-aligned). fp16 → FA below.
  if (query->IsDataType<float>()) {
    Tensor* output = context->Output(0, query->Shape());
    ORT_RETURN_IF(output == nullptr, "failed to allocate output");
    return RunMultiHeadAttentionWithAttnMaskGenericFp32(*this, context, inputs, *output, num_heads_, scale_);
  }

#if !defined(USE_ROCM_FLASH_ATTENTION)
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                         "MultiHeadAttentionWithAttnMask fp16 requires ROCm FlashAttention.");
#else
  if (!IsSpecializedArch(GetDeviceProp())) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "MultiHeadAttentionWithAttnMask FA requires gfx936/gfx938/gfx92a, got ",
                           GetDeviceProp().gcnArchName);
  }

  ORT_RETURN_IF_ERROR(CheckFp16Inputs(inputs, num_heads_));
  Tensor* output = context->Output(0, query->Shape());
  ORT_RETURN_IF(output == nullptr, "failed to allocate output");

  const auto& q = query->Shape();
  const int B = static_cast<int>(q[0]);
  const int Sq = static_cast<int>(q[1]);
  const int Sk = static_cast<int>(key->Shape()[1]);
  const int H = num_heads_;
  const int D = static_cast<int>(q[3]);
  const float scale = scale_ == 0.f ? (1.0f / std::sqrt(static_cast<float>(D))) : scale_;

  const size_t lse_elems = static_cast<size_t>(B) * Sq * H;
  auto lse_buf = GetScratchBuffer<float>(lse_elems, context->GetComputeStream());

  Flash_fwd_params_attnmask params{};
  params.q_ptr = const_cast<void*>(query->DataRaw());
  params.k_ptr = const_cast<void*>(key->DataRaw());
  params.v_ptr = const_cast<void*>(value->DataRaw());
  params.o_ptr = output->MutableDataRaw();
  params.softmax_lse_ptr = lse_buf.get();
  FillBshdQkvStrides(params, Sq, Sk, H, D);

  params.b = B;
  params.h = H;
  params.h_k = H;
  params.h_h_k_ratio = 1;
  params.seqlen_q = Sq;
  params.seqlen_k = Sk;
  params.seqlen_q_rounded = flash_attn::RoundMultiple(Sq, 128);
  params.seqlen_k_rounded = flash_attn::RoundMultiple(Sk, 128);
  params.d = D;
  params.d_rounded = D;
  params.d_value = D;
  params.d_value_rounded = params.d_rounded;
  params.scale_softmax = scale;
  params.scale_softmax_log2 = scale * static_cast<float>(M_LOG2E);
  // HIPC attnmask dispatch tests p_dropout > 0 (drop rate), unlike standard FA.
  params.p_dropout = 0.f;
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.f;
  params.scale_softmax_rp_dropout = scale;
  params.is_bf16 = false;
  params.is_causal = false;
  params.is_seqlens_k_cumulative = false;
  params.num_splits = 1;

  MaskedForward forward = nullptr;
  ORT_RETURN_IF_ERROR(PrepareMask(inputs, params, forward));
  hipStream_t stream = Stream(context);
  forward(params, stream);
  ORT_RETURN_IF_ERROR(HIP_CALL(hipGetLastError()));
  return params.mask_ptr ? LaunchFillFullyMaskedRows(stream, params) : Status::OK();
#endif  // USE_ROCM_FLASH_ATTENTION
}

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
