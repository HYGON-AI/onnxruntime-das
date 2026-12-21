// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#include "contrib_ops/rocm/bert/multihead_attention_with_attn_mask_generic.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/providers/rocm/shared_inc/fpgeneric.h"
#include "core/providers/rocm/rocm_common.h"

using namespace onnxruntime::rocm;
using namespace ::onnxruntime::common;

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace {

__global__ void BshdToBhsdKernel(const float* __restrict__ in, float* __restrict__ out,
                                 int B, int S, int H, int D) {
  const int64_t n = static_cast<int64_t>(B) * S * H * D;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int d = static_cast<int>(i % D);
    int64_t t = i / D;
    const int h = static_cast<int>(t % H);
    t /= H;
    const int s = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    // in BSHD [b,s,h,d] -> out BHSD [b,h,s,d]
    out[((((static_cast<int64_t>(b) * H + h) * S) + s) * D) + d] = in[i];
  }
}

__global__ void BhsdToBshdKernel(const float* __restrict__ in, float* __restrict__ out,
                                 int B, int S, int H, int D) {
  const int64_t n = static_cast<int64_t>(B) * S * H * D;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int d = static_cast<int>(i % D);
    int64_t t = i / D;
    const int s = static_cast<int>(t % S);
    t /= S;
    const int h = static_cast<int>(t % H);
    const int b = static_cast<int>(t / H);
    // in BHSD [b,h,s,d] -> out BSHD [b,s,h,d]
    out[((((static_cast<int64_t>(b) * S + s) * H) + h) * D) + d] = in[i];
  }
}

__global__ void SoftmaxLastDimKernel(float* __restrict__ scores, int rows, int cols) {
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    float* row_ptr = scores + static_cast<int64_t>(row) * cols;
    float max_v = -3.402823466e+38f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      max_v = fmaxf(max_v, row_ptr[c]);
    }
    // block reduce max
    __shared__ float smem[256];
    smem[threadIdx.x] = max_v;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
      }
      __syncthreads();
    }
    max_v = smem[0];
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float e = expf(row_ptr[c] - max_v);
      row_ptr[c] = e;
      sum += e;
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        smem[threadIdx.x] += smem[threadIdx.x + stride];
      }
      __syncthreads();
    }
    sum = smem[0];
    const float inv = 1.f / sum;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      row_ptr[c] *= inv;
    }
  }
}

__global__ void ScaleKernel(float* __restrict__ x, int64_t n, float scale) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    x[i] *= scale;
  }
}

__global__ void AddBiasBhsdKernel(float* __restrict__ scores, const float* __restrict__ bias,
                                  int B, int H, int Sq, int Sk, bool bias_has_leading_one) {
  const int64_t n = static_cast<int64_t>(B) * H * Sq * Sk;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int sk = static_cast<int>(i % Sk);
    int64_t t = i / Sk;
    const int sq = static_cast<int>(t % Sq);
    t /= Sq;
    const int h = static_cast<int>(t % H);
    // bias [H,Sq,Sk] or [1,H,Sq,Sk]
    const int64_t b_off =
        bias_has_leading_one
            ? ((((static_cast<int64_t>(0) * H + h) * Sq + sq) * Sk) + sk)
            : (((static_cast<int64_t>(h) * Sq + sq) * Sk) + sk);
    scores[i] += bias[b_off];
  }
}

__global__ void ApplyBoolMaskKernel(float* __restrict__ scores, const uint8_t* __restrict__ mask,
                                    int B, int H, int Sq, int Sk, bool mask_has_leading_one,
                                    float neg) {
  const int64_t n = static_cast<int64_t>(B) * H * Sq * Sk;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int sk = static_cast<int>(i % Sk);
    int64_t t = i / Sk;
    const int sq = static_cast<int>(t % Sq);
    t /= Sq;
    const int h = static_cast<int>(t % H);
    const int b = static_cast<int>(t / H);
    int64_t m_off;
    if (mask_has_leading_one) {
      m_off = ((((((static_cast<int64_t>(0) * B) + b) * H + h) * Sq) + sq) * Sk) + sk;
    } else {
      m_off = ((((static_cast<int64_t>(b) * H + h) * Sq + sq) * Sk) + sk);
    }
    if (mask[m_off] == 0) {
      scores[i] = neg;
    }
  }
}

__global__ void AddAdditiveWindowKernel(float* __restrict__ scores, const float* __restrict__ additive,
                                        int B, int H, int Sq, int Sk, int num_windows,
                                        bool additive_is_5d) {
  // Window follows batch: window = b % num_windows, broadcast over heads.
  const int64_t n = static_cast<int64_t>(B) * H * Sq * Sk;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int sk = static_cast<int>(i % Sk);
    int64_t t = i / Sk;
    const int sq = static_cast<int>(t % Sq);
    t /= Sq;
    // h unused for window indexing
    t /= H;
    const int b = static_cast<int>(t);
    const int w = b % num_windows;
    int64_t a_off;
    if (additive_is_5d) {
      // [1, W, 1, Sq, Sk]
      a_off = (((((static_cast<int64_t>(0) * num_windows + w) * 1) * Sq) + sq) * Sk) + sk;
    } else {
      // [W, Sq, Sk]
      a_off = ((static_cast<int64_t>(w) * Sq + sq) * Sk) + sk;
    }
    scores[i] += additive[a_off];
  }
}

inline int GridSize(int64_t n, int block) {
  const int64_t g = (n + block - 1) / block;
  return static_cast<int>(std::min<int64_t>(g, 65535));
}

Status CheckFp32Inputs(const MaskedAttentionInputs& inputs, int num_heads) {
  ORT_RETURN_IF(!inputs.query.IsDataType<float>() || !inputs.key.IsDataType<float>() || !inputs.value.IsDataType<float>(),
                "WithAttnMask generic path requires float Q/K/V");

  const auto& qd = inputs.query.Shape().GetDims();
  const auto& kd = inputs.key.Shape().GetDims();
  const auto& vd = inputs.value.Shape().GetDims();
  ORT_RETURN_IF(qd.size() != 4 || kd.size() != 4 || vd.size() != 4, "Q/K/V must be BSHD rank-4");
  const int B = static_cast<int>(qd[0]);
  const int H = num_heads;
  const int D = static_cast<int>(qd[3]);
  const int Sk = static_cast<int>(kd[1]);
  ORT_RETURN_IF(qd[2] != H || kd[2] != H || vd[2] != H, "num_heads mismatch");
  ORT_RETURN_IF(kd[0] != B || vd[0] != B || kd[3] != D || vd[3] != D || vd[1] != Sk,
                "Q/K/V shape mismatch");
  return Status::OK();
}

Status GetWindowCount(const Tensor& mask, int B, int& num_windows) {
  const auto& ad = mask.Shape().GetDims();
  if (ad.size() == 3) {
    num_windows = static_cast<int>(ad[0]);
  } else if (ad.size() == 5 && ad[0] == 1 && ad[2] == 1) {
    num_windows = static_cast<int>(ad[1]);
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "invalid additive mask shape");
  }
  ORT_RETURN_IF(num_windows <= 0 || (B % num_windows) != 0,
                "additive window count must divide batch");
  return Status::OK();
}

Status ApplyBiasAndMask(hipStream_t stream, float* scores, const MaskedAttentionInputs& inputs,
                        int B, int H, int Sq, int Sk) {
  const Tensor* bias = inputs.bias;
  const Tensor* mask = inputs.mask;
  const int threads = 256;
  const int64_t score_elems = static_cast<int64_t>(B) * H * Sq * Sk;
  if (bias != nullptr) {
    ORT_RETURN_IF(!bias->IsDataType<float>(), "generic WithAttnMask bias must be float");
    const auto& bd = bias->Shape().GetDims();
    const bool leading_one = (bd.size() == 4 && bd[0] == 1);
    ORT_RETURN_IF(!(bd.size() == 3 || leading_one), "invalid bias rank");
    AddBiasBhsdKernel<<<GridSize(score_elems, threads), threads, 0, stream>>>(
        scores, bias->Data<float>(), B, H, Sq, Sk, leading_one);
  }

  if (inputs.HasBooleanMask()) {
    ORT_RETURN_IF(bias != nullptr, "bool mask cannot combine with bias");
    const auto& md = mask->Shape().GetDims();
    const bool leading_one = (md.size() == 5 && md[0] == 1);
    const float neg = -std::numeric_limits<float>::max();
    const uint8_t* mptr = mask->IsDataType<bool>()
                              ? reinterpret_cast<const uint8_t*>(mask->Data<bool>())
                              : mask->Data<uint8_t>();
    ApplyBoolMaskKernel<<<GridSize(score_elems, threads), threads, 0, stream>>>(
        scores, mptr, B, H, Sq, Sk, leading_one, neg);
  } else if (mask && mask->IsDataType<float>()) {
    ORT_RETURN_IF(bias == nullptr, "additive mask requires bias");
    int num_windows = 0;
    ORT_RETURN_IF_ERROR(GetWindowCount(*mask, B, num_windows));
    const bool is_5d = mask->Shape().NumDimensions() == 5;
    AddAdditiveWindowKernel<<<GridSize(score_elems, threads), threads, 0, stream>>>(
        scores, mask->Data<float>(), B, H, Sq, Sk, num_windows, is_5d);
  }
  return Status::OK();
}

}  // namespace

Status RunMultiHeadAttentionWithAttnMaskGenericFp32(
    const onnxruntime::rocm::RocmKernel& kernel,
    OpKernelContext* context,
    const MaskedAttentionInputs& inputs,
    Tensor& output,
    int num_heads,
    float scale) {
  ORT_RETURN_IF_ERROR(CheckFp32Inputs(inputs, num_heads));
  const auto& q = inputs.query.Shape();
  const int B = static_cast<int>(q[0]);
  const int Sq = static_cast<int>(q[1]);
  const int Sk = static_cast<int>(inputs.key.Shape()[1]);
  const int H = num_heads;
  const int D = static_cast<int>(q[3]);

  const float attn_scale = scale == 0.f ? (1.f / std::sqrt(static_cast<float>(D))) : scale;
  hipStream_t stream = kernel.Stream(context);
  hipblasHandle_t blas = kernel.GetHipblasHandle(context);
  const int threads = 256;
  const int64_t q_elems = static_cast<int64_t>(B) * Sq * H * D;
  const int64_t k_elems = static_cast<int64_t>(B) * Sk * H * D;
  const int64_t score_elems = static_cast<int64_t>(B) * H * Sq * Sk;

  auto q_bhsd = kernel.GetScratchBuffer<float>(q_elems, context->GetComputeStream());
  auto k_bhsd = kernel.GetScratchBuffer<float>(k_elems, context->GetComputeStream());
  auto v_bhsd = kernel.GetScratchBuffer<float>(k_elems, context->GetComputeStream());
  auto scores = kernel.GetScratchBuffer<float>(score_elems, context->GetComputeStream());
  auto out_bhsd = kernel.GetScratchBuffer<float>(q_elems, context->GetComputeStream());

  BshdToBhsdKernel<<<GridSize(q_elems, threads), threads, 0, stream>>>(
      inputs.query.Data<float>(), q_bhsd.get(), B, Sq, H, D);
  BshdToBhsdKernel<<<GridSize(k_elems, threads), threads, 0, stream>>>(
      inputs.key.Data<float>(), k_bhsd.get(), B, Sk, H, D);
  BshdToBhsdKernel<<<GridSize(k_elems, threads), threads, 0, stream>>>(
      inputs.value.Data<float>(), v_bhsd.get(), B, Sk, H, D);

  // Gemm: scores[b*h] = Q[b*h] @ K[b*h]^T
  // hipBLAS: C = alpha * op(A) * op(B) + beta * C with column-major.
  // Row-major [M,K]*[K,N]^T -> use trans tricks: treat as
  // C^T = K * Q^T  with m=Sk, n=Sq, k=D for each batch.
  const float alpha = 1.f;
  const float beta0 = 0.f;
  const int batch = B * H;
  // Q BHSD: lda=D, stride=Sq*D; K: ldb=D, stride=Sk*D; scores: ldc=Sk, stride=Sq*Sk
  // Compute scores = Q * K^T in row-major via:
  //   hipblas: C = K * Q^T  writing column-major which equals row-major Q*K^T when
  //   m=Sk, n=Sq, k=D, A=K, B=Q, C=scores with leading dims.
  HIPBLAS_RETURN_IF_ERROR(hipblasGemmStridedBatchedHelper(
      blas,
      HIPBLAS_OP_T,  // op(K): K^T as (D, Sk) in col-major terms from row-major K[Sk,D]
      HIPBLAS_OP_N,  // op(Q): Q as (D, Sq)
      Sk, Sq, D,
      &alpha,
      k_bhsd.get(), D, static_cast<long long>(Sk) * D,
      q_bhsd.get(), D, static_cast<long long>(Sq) * D,
      &beta0,
      scores.get(), Sk, static_cast<long long>(Sq) * Sk,
      batch));

  ScaleKernel<<<GridSize(score_elems, threads), threads, 0, stream>>>(
      scores.get(), score_elems, attn_scale);

  ORT_RETURN_IF_ERROR(ApplyBiasAndMask(stream, scores.get(), inputs, B, H, Sq, Sk));

  SoftmaxLastDimKernel<<<std::min(batch * Sq, 65535), threads, 0, stream>>>(
      scores.get(), batch * Sq, Sk);

  // out_bhsd = scores @ V : [BH, Sq, D]
  HIPBLAS_RETURN_IF_ERROR(hipblasGemmStridedBatchedHelper(
      blas,
      HIPBLAS_OP_N,
      HIPBLAS_OP_N,
      D, Sq, Sk,
      &alpha,
      v_bhsd.get(), D, static_cast<long long>(Sk) * D,
      scores.get(), Sk, static_cast<long long>(Sq) * Sk,
      &beta0,
      out_bhsd.get(), D, static_cast<long long>(Sq) * D,
      batch));

  BhsdToBshdKernel<<<GridSize(q_elems, threads), threads, 0, stream>>>(
      out_bhsd.get(), output.MutableData<float>(), B, Sq, H, D);

  return HIP_CALL(hipGetLastError());
}

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
