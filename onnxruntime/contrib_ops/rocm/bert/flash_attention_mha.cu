// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Licensed under the MIT License.

#ifdef USE_ROCM_FLASH_ATTENTION

#include "contrib_ops/rocm/bert/flash_attention_mha.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

#include "contrib_ops/rocm/bert/batched_gemm_softmax_gemm_permute_pipelines.cuh"
#include "contrib_ops/rocm/bert/flash_attention_params.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/rocm/math/unary_elementwise_ops_impl.h"
#include "core/providers/rocm/rocm_kernel.h"

using namespace onnxruntime::rocm;

namespace onnxruntime {
namespace contrib {
namespace rocm {
namespace {

bool EnvDisabled(const char* name) {
  return ParseEnvironmentVariableWithDefault<bool>(name, false);
}

// hipc ALL_HEADDIM_SWITCH: d<=256 rounds up to a template; d>256 has no branch (silent no-op).
bool IsSupportedHeadSizeHipc(int head_size) {
  return head_size > 0 && head_size <= 256;
}

bool IsBsnhFamilyMode(AttentionMode mode) {
  switch (mode) {
    case BSNH_BLNH_BLNH_NONE_NONE_NONE_NONE:
    case BSNH_BNLH_BNLH_NONE_NONE_NONE_NONE:
    case BSNH_BLNH_BLNH_NONE_NONE_BNTH_BNTH:
    case BSNH_BNLH_BNLH_NONE_NONE_BNTH_BNTH:
    case BSNH_BLNH_BLNH_NONE_NONE_BNMH_BNMH:
    case BSNH_BNLH_BNLH_NONE_NONE_BNMH_BNMH:
    case BSNH_BLNH_BLNH_BNPH_BNPH_BNTH_BNTH:
    case BSNH_BNLH_BNLH_BNPH_BNPH_BNTH_BNTH:
    case BSNH_BLNH_BLNH_BNMH_BNMH_BNMH_BNMH:
    case BSNH_BNLH_BNLH_BNMH_BNMH_BNMH_BNMH:
      return true;
    default:
      return false;
  }
}

std::string ArchBaseName(const hipDeviceProp_t& prop) {
  const std::string_view arch(prop.gcnArchName);
  const auto colon = arch.find(':');
  return std::string(colon == std::string_view::npos ? arch : arch.substr(0, colon));
}

int HipcHeadSize(const RocmFlashAttentionArgs& args) {
  const int head_size = args.attention->head_size;
  // The mask kernels have D=32/64/128 specializations, but no D=96.
  return args.key_lengths && head_size > 64 ? 128 : flash_attn::RoundMultiple(head_size, 32);
}

bool CanUseKeyPadding(const RocmFlashAttentionArgs& args) {
  const auto& attn = *args.attention;
  const int head_size = HipcHeadSize(args);
  // PadHeadDim reads contiguous BSNH; a strided KV cache must not be repacked this way.
  if (attn.head_size != head_size && attn.mode != BSNH_BLNH_BLNH_NONE_NONE_NONE_NONE) {
    return false;
  }
  // HIPC and the pad kernels use signed 32-bit offsets.
  const int max_seq = std::numeric_limits<int>::max() / attn.batch_size / attn.num_heads / head_size;
  const int keys = attn.total_sequence_length > 0 ? attn.total_sequence_length : attn.kv_sequence_length;
  const auto arch = ArchBaseName(*args.device_prop);
  return !EnvDisabled("ORT_DISABLE_ROCM_FLASH_ATTENTION_PADDING") &&
         (arch == "gfx936" || arch == "gfx938" || arch == "gfx92a") &&
         attn.head_size <= 128 && attn.sequence_length > 0 && attn.sequence_length <= max_seq &&
         keys > 0 && keys <= max_seq;
}

// hipc getArch()/DeviceProperties hard-code device 0; refuse FA when current != 0 arch.
bool HipcCurrentDeviceMatchesDevice0(const hipDeviceProp_t& current_prop) {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return false;
  }
  if (device == 0) {
    return true;
  }
  hipDeviceProp_t prop0{};
  if (hipGetDeviceProperties(&prop0, 0) != hipSuccess) {
    return false;
  }
  return ArchBaseName(current_prop) == ArchBaseName(prop0);
}

// Pack [B,S,N,H] -> [B,S,N,H_pad] (zero-pad head dim). Tokens are contiguous BSNH.
__global__ void PadHeadDimKernel(const half* __restrict__ in, half* __restrict__ out,
                                 int tokens, int num_heads, int H, int H_pad) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * num_heads * H_pad;
  if (tid >= total) {
    return;
  }
  const int h = tid % H_pad;
  const int n = (tid / H_pad) % num_heads;
  const int tok = tid / (H_pad * num_heads);
  half v = __float2half(0.f);
  if (h < H) {
    v = in[tok * num_heads * H + n * H + h];
  }
  out[tid] = v;
}

__global__ void UnpadHeadDimKernel(const half* __restrict__ in, half* __restrict__ out,
                                   int tokens, int num_heads, int H, int H_pad) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * num_heads * H;
  if (tid >= total) {
    return;
  }
  const int h = tid % H;
  const int n = (tid / H) % num_heads;
  const int tok = tid / (H * num_heads);
  out[tid] = in[tok * num_heads * H_pad + n * H_pad + h];
}

Status LaunchPadHeadDim(hipStream_t stream, const half* in, half* out,
                        int tokens, int num_heads, int H, int H_pad) {
  const int total = tokens * num_heads * H_pad;
  const int block = 256;
  const int grid = (total + block - 1) / block;
  PadHeadDimKernel<<<grid, block, 0, stream>>>(in, out, tokens, num_heads, H, H_pad);
  return HIP_CALL(hipGetLastError());
}

Status LaunchUnpadHeadDim(hipStream_t stream, const half* in, half* out,
                          int tokens, int num_heads, int H, int H_pad) {
  const int total = tokens * num_heads * H;
  const int block = 256;
  const int grid = (total + block - 1) / block;
  UnpadHeadDimKernel<<<grid, block, 0, stream>>>(in, out, tokens, num_heads, H, H_pad);
  return HIP_CALL(hipGetLastError());
}

// Mirror FA set_params_fprop for the non-varlen BSHD path.
void FillHipcFwdParams(Flash_fwd_params& params, const RocmFlashAttentionArgs& args) {
  const auto& attn = *args.attention;
  const int S = attn.sequence_length;
  const int L = attn.total_sequence_length > 0 ? attn.total_sequence_length : attn.kv_sequence_length;
  const int N = attn.num_heads;
  // HIPC runs with a multiple of 32, but scaling always uses the original head size.
  const int H_run = HipcHeadSize(args);
  const float scale = args.scale == 0.f ? (1.0f / std::sqrt(static_cast<float>(attn.head_size))) : args.scale;

  std::memset(&params, 0, sizeof(params));
  params.is_bf16 = false;
  params.is_e4m3 = false;
  params.is_e5m2 = false;
  params.q_ptr = const_cast<void*>(args.q);
  params.k_ptr = const_cast<void*>(args.k);
  params.v_ptr = const_cast<void*>(args.v);
  params.o_ptr = args.out;

  // ORT strides are BSHD / BSNH.
  params.layout = 1;
  params.v_dim_stride = 1;

  if (H_run != attn.head_size) {
    params.q_batch_stride = S * N * H_run;
    params.q_row_stride = N * H_run;
    params.q_head_stride = H_run;
    params.k_batch_stride = L * N * H_run;
    params.k_row_stride = N * H_run;
    params.k_head_stride = H_run;
    params.v_batch_stride = L * N * H_run;
    params.v_row_stride = N * H_run;
    params.v_head_stride = H_run;
  } else {
    auto [q_strides, k_strides, v_strides] = GetQkvStrides(args.attention);
    const auto q = q_strides.ForBSNHCoord();
    const auto k = k_strides.ForBSNHCoord();
    const auto v = v_strides.ForBSNHCoord();
    params.q_batch_stride = static_cast<int>(q.x);
    params.q_row_stride = static_cast<int>(q.y);
    params.q_head_stride = static_cast<int>(q.z);
    params.k_batch_stride = static_cast<int>(k.x);
    params.k_row_stride = static_cast<int>(k.y);
    params.k_head_stride = static_cast<int>(k.z);
    params.v_batch_stride = static_cast<int>(v.x);
    params.v_row_stride = static_cast<int>(v.y);
    params.v_head_stride = static_cast<int>(v.z);
  }

  params.o_batch_stride = S * N * H_run;
  params.o_row_stride = N * H_run;
  params.o_head_stride = H_run;
  params.cu_seqlens_q = nullptr;
  params.cu_seqlens_k = nullptr;
  params.seqused_k = nullptr;
  params.seqused_q = nullptr;
  params.attn_mask = nullptr;
  params.padding_mask = nullptr;
  params.alibi_slopes_ptr = nullptr;
  params.alibi_slopes_batch_stride = 0;

  // Match FA: d / d_value use the effective (possibly padded) headdim.
  params.b = attn.batch_size;
  params.h = N;
  params.h_k = N;
  params.h_h_k_ratio = 1;
  params.seqlen_q = S;
  params.seqlen_k = L;
  params.seqlen_q_rounded = flash_attn::RoundMultiple(S, 128);
  params.seqlen_k_rounded = flash_attn::RoundMultiple(L, 128);
  params.d = H_run;
  params.d_rounded = H_run;
  params.d_value = H_run;
  params.d_value_rounded = H_run;
  params.seqlenq_ngroups_swapped = false;

  params.softcap = 0.f;
  params.scale_softmax = scale;
  params.scale_softmax_log2 = scale * static_cast<float>(M_LOG2E);

  // Keep-rate (p_dropout input to set_params_fprop is drop-rate; here drop=0).
  params.p_dropout = 1.f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.f;
  params.scale_softmax_rp_dropout = scale;

  params.is_causal = args.unidirectional;
  params.window_size_left = args.unidirectional ? L : -1;
  params.window_size_right = args.unidirectional ? 0 : -1;
  params.is_seqlens_k_cumulative = false;
  params.num_splits = 1;
}

// HIPC's padding_mask truncates Q as well as K. ORT only masks keys, so
// broadcast one byte per key across heads and queries in the attnmask kernel.
__global__ void BuildKeyMask(const int32_t* lengths, uint8_t* mask, int stride) {
  const int length = lengths[blockIdx.x];
  auto* row = mask + static_cast<size_t>(blockIdx.x) * stride;
  for (int k = threadIdx.x; k < stride; k += blockDim.x) {
    // Match MaskedSoftmaxKernel: an empty interval attends to all keys.
    row[k] = length <= 0 || k < length;
  }
}

Status RunHipcKeyPadding(Flash_fwd_params_attnmask& params, const RocmFlashAttentionArgs& args,
                         const RocmKernel& kernel, OpKernelContext* context) {
  // Align each row for vector loads even when the last key tile is partial.
  const int stride = flash_attn::RoundMultiple(params.seqlen_k, 16);
  auto mask = kernel.GetScratchBuffer<uint8_t>(static_cast<size_t>(params.b) * stride, context->GetComputeStream());
  BuildKeyMask<<<params.b, 256, 0, args.stream>>>(args.key_lengths, mask.get(), stride);
  ORT_RETURN_IF_ERROR(HIP_CALL(hipGetLastError()));

  params.mask_ptr = mask.get();
  params.mask_batch_stride = stride;
  params.mask_head_stride = 0;
  params.mask_seq_q_stride = 0;
  params.masked_value = -std::numeric_limits<float>::infinity();
  params.p_dropout = 0.f;  // attnmask uses drop rate, standard FA uses keep rate.
  flash_hg_run_mha_fwd_attnmask(params, args.stream);
  return HIP_CALL(hipGetLastError());
}

// Casting and padding each need a contiguous [Q, K, V, output] workspace.
struct HalfBuffers {
  half* q;
  half* k;
  half* v;
  half* out;

  HalfBuffers(half* base, size_t q_elems, size_t kv_elems)
      : q(base), k(q + q_elems), v(k + kv_elems), out(v + kv_elems) {}

  static size_t NumElements(size_t q_elems, size_t kv_elems) {
    return 2 * (q_elems + kv_elems);
  }

  void Bind(Flash_fwd_params& params) const {
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    params.o_ptr = out;
  }
};

}  // namespace

bool CanUseRocmFlashAttention(const RocmFlashAttentionArgs& args) {
  if (EnvDisabled("ORT_DISABLE_ROCM_FLASH_ATTENTION")) {
    return false;
  }
  if (args.attention == nullptr || args.device_prop == nullptr) {
    return false;
  }
  const auto* attn = args.attention;
  if (!IsBsnhFamilyMode(attn->mode)) {
    return false;
  }
  if (attn->head_size != attn->v_head_size) {
    return false;
  }
  if (attn->num_heads <= 0 || attn->batch_size <= 0) {
    return false;
  }
  if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.out == nullptr) {
    return false;
  }

  if (!IsSupportedHeadSizeHipc(attn->head_size)) {
    return false;
  }
  if (args.key_lengths && !CanUseKeyPadding(args)) {
    return false;
  }
  return HipcCurrentDeviceMatchesDevice0(*args.device_prop);
}

Status RunRocmFlashAttention(const RocmFlashAttentionArgs& args,
                             const RocmKernel& kernel,
                             OpKernelContext* context) {
  ORT_RETURN_IF_NOT(CanUseRocmFlashAttention(args), "ROCm FlashAttention preconditions not met");

  Flash_fwd_params_attnmask params{};
  FillHipcFwdParams(params, args);
  const int B = params.b;
  const int S = params.seqlen_q;
  const int L = params.seqlen_k;
  const int N = params.h;
  const int H = args.attention->head_size;
  const int H_run = params.d;

  const bool need_cast_qkv = !args.is_fp16;
  const bool need_headdim_pad = H_run != H;
  const size_t q_rows = static_cast<size_t>(B) * S * N;
  const size_t kv_rows = static_cast<size_t>(B) * L * N;
  const size_t q_elems = q_rows * H;
  const size_t kv_elems = kv_rows * H;
  const size_t cast_elems = need_cast_qkv ? HalfBuffers::NumElements(q_elems, kv_elems) : 0;
  const size_t pad_elems = need_headdim_pad ? HalfBuffers::NumElements(q_rows * H_run, kv_rows * H_run) : 0;

  const size_t lse_bytes = sizeof(float) * q_rows;
  const size_t workspace_bytes = lse_bytes + sizeof(half) * (cast_elems + pad_elems);
  auto workspace = kernel.GetScratchBuffer<void>(workspace_bytes, context->GetComputeStream());
  params.softmax_lse_ptr = workspace.get();
  auto* buffers = reinterpret_cast<half*>(static_cast<uint8_t*>(workspace.get()) + lse_bytes);

  hipStream_t stream = args.stream;
  if (need_cast_qkv) {
    const HalfBuffers cast(buffers, q_elems, kv_elems);
    Impl_Cast<float, half>(stream, static_cast<const float*>(args.q), cast.q, q_elems);
    Impl_Cast<float, half>(stream, static_cast<const float*>(args.k), cast.k, kv_elems);
    Impl_Cast<float, half>(stream, static_cast<const float*>(args.v), cast.v, kv_elems);
    cast.Bind(params);
  }

  // Unpad into the pre-padding output before any cast back to FP32.
  auto* out = static_cast<half*>(params.o_ptr);
  if (need_headdim_pad) {
    const HalfBuffers padded(buffers + cast_elems, q_rows * H_run, kv_rows * H_run);
    ORT_RETURN_IF_ERROR(LaunchPadHeadDim(stream, static_cast<const half*>(params.q_ptr), padded.q, B * S, N, H, H_run));
    ORT_RETURN_IF_ERROR(LaunchPadHeadDim(stream, static_cast<const half*>(params.k_ptr), padded.k, B * L, N, H, H_run));
    ORT_RETURN_IF_ERROR(LaunchPadHeadDim(stream, static_cast<const half*>(params.v_ptr), padded.v, B * L, N, H, H_run));
    padded.Bind(params);
  }

  static std::once_flag standard_once, padding_once;
  std::call_once(args.key_lengths ? padding_once : standard_once, [&]() {
    LOGS_DEFAULT(INFO) << "ROCm MultiHeadAttention FlashAttention backend=hipc kind="
                       << (args.key_lengths ? "padding" : "std")
                       << " B=" << B << " S=" << S << " L=" << L << " N=" << N << " H=" << H
                       << " H_run=" << H_run << " headdim_pad=" << need_headdim_pad
                       << " cast_fp32=" << need_cast_qkv
                       << " causal=" << args.unidirectional;
  });

  if (args.key_lengths) {
    ORT_RETURN_IF_ERROR(RunHipcKeyPadding(params, args, kernel, context));
  } else {
    flash_hg_run_mha_fwd(params, stream, /*force_split_kernel=*/false);
  }
  if (need_headdim_pad) {
    ORT_RETURN_IF_ERROR(LaunchUnpadHeadDim(stream, static_cast<const half*>(params.o_ptr), out, B * S, N, H, H_run));
  }

  if (need_cast_qkv) {
    Impl_Cast<half, float>(stream, out, static_cast<float*>(args.out), q_elems);
  }

  return HIP_CALL(hipGetLastError());
}

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime

#endif  // USE_ROCM_FLASH_ATTENTION
