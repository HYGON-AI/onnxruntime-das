#include "hip/hip_runtime.h"
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/rocm/cu_inc/common.cuh"
#include "grid_sample_impl.h"

using namespace onnxruntime::rocm;

namespace onnxruntime {
namespace contrib {
namespace rocm {

// Compute in float so both float and half specializations are correct.
template <typename T>
struct GsFloatCast {
  __device__ static inline float To(T v) { return static_cast<float>(v); }
  __device__ static inline T From(float v) { return static_cast<T>(v); }
};

template <>
struct GsFloatCast<half> {
  __device__ static inline float To(half v) { return __half2float(v); }
  __device__ static inline half From(float v) { return __float2half(v); }
};

template <typename T>
__device__ T GsDenormalize(T n, int64_t length, bool align_corners) {
  float nf = GsFloatCast<T>::To(n);
  float x = {};
  if (align_corners) {  // align_corners: true => [-1, 1] to [0, length - 1]
    x = (nf + 1.0f) / 2.0f * static_cast<float>(length - 1);
  } else {  // align_corners: false => [-1, 1] to [-0.5, length - 0.5]
    x = ((nf + 1.0f) * static_cast<float>(length) - 1.0f) / 2.0f;
  }
  return GsFloatCast<T>::From(x);
}

template <typename T>
__device__ T GsReflect(T x, float x_min, float x_max) {
  float fx = GsFloatCast<T>::To(x);
  float dx = {};
  float range = x_max - x_min;
  if (fx < x_min) {
    dx = x_min - fx;
    int n = static_cast<int>(dx / range);
    float r = dx - n * range;
    if (n % 2 == 0) {
      fx = x_min + r;
    } else {
      fx = x_max - r;
    }
  } else if (fx > x_max) {
    dx = fx - x_max;
    int n = static_cast<int>(dx / range);
    float r = dx - n * range;
    if (n % 2 == 0) {
      fx = x_max - r;
    } else {
      fx = x_min + r;
    }
  }
  // else fallthrough
  return GsFloatCast<T>::From(fx);
}

template <typename T, bool Layout>
__device__ T PixelAtGrid(const T* input_data, int64_t bIdx, int64_t cIdx, int64_t y, int64_t x,
                         int64_t padding_mode, int64_t N, int64_t C, int64_t H, int64_t W, float border[4]) {
  T pixel = GsFloatCast<T>::From(0.0f);

  auto PixelOffset = [bIdx, cIdx, C, H, W](int64_t x, int64_t y) -> int64_t {
    return Layout == LAYOUT_NCHW
               ? (bIdx * C * H * W + cIdx * H * W + y * W + x)
               : (bIdx * H * W * C + y * W * C + x * C + cIdx);
  };

  if (padding_mode == 0) {  // zeros
    if (x >= 0 && x < W && y >= 0 && y < H) {
      pixel = input_data[PixelOffset(x, y)];
    }
  } else if (padding_mode == 1) {  // border
    x = max((int64_t)0, min((int64_t)W - 1, (int64_t)x));
    y = max((int64_t)0, min((int64_t)H - 1, (int64_t)y));
    pixel = input_data[PixelOffset(x, y)];
  } else {  // Reflection
    x = static_cast<int64_t>(GsFloatCast<T>::To(
        GsReflect(GsFloatCast<T>::From(static_cast<float>(x)), border[0], border[2])));
    y = static_cast<int64_t>(GsFloatCast<T>::To(
        GsReflect(GsFloatCast<T>::From(static_cast<float>(y)), border[1], border[3])));
    pixel = input_data[PixelOffset(x, y)];
  }
  return pixel;
}

__device__ void GsGetCubicCoeffs(float x, float coeffs[4]) {
  float cubic_alpha = -0.75f;
  x = abs(x);
  coeffs[0] = (((cubic_alpha * (x + 1) - 5 * cubic_alpha) * (x + 1) + 8 * cubic_alpha) * (x + 1) - 4 * cubic_alpha);
  coeffs[1] = (((cubic_alpha + 2) * x - (cubic_alpha + 3)) * x * x + 1);
  coeffs[2] = (((cubic_alpha + 2) * (1 - x) - (cubic_alpha + 3)) * (1 - x) * (1 - x) + 1);
  coeffs[3] = (((cubic_alpha * (2 - x) - 5 * cubic_alpha) * (2 - x) + 8 * cubic_alpha) * (2 - x) - 4 * cubic_alpha);
}

template <typename T>
__device__ T GsBicubicInterpolate(T p[4][4], float x, float y) {
  float v[4] = {};
  float coeffs[4] = {};
  GsGetCubicCoeffs(x, coeffs);
  for (int64_t i = 0; i < 4; i++) {
    v[i] = coeffs[0] * GsFloatCast<T>::To(p[i][0]) + coeffs[1] * GsFloatCast<T>::To(p[i][1]) +
           coeffs[2] * GsFloatCast<T>::To(p[i][2]) + coeffs[3] * GsFloatCast<T>::To(p[i][3]);
  }
  GsGetCubicCoeffs(y, coeffs);
  return GsFloatCast<T>::From(coeffs[0] * v[0] + coeffs[1] * v[1] + coeffs[2] * v[2] + coeffs[3] * v[3]);
}

template <typename T, bool Layout>
__global__ void _GridSampleKernel(
    const T* input_data,
    const T* grid_data,
    const int64_t mode,
    const int64_t padding_mode,
    const int64_t align_corners,
    const int64_t N,
    const int64_t C,
    const int64_t H_in,
    const int64_t W_in,
    const int64_t H_out,
    const int64_t W_out,
    T* output_data) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(idx, N * C * H_out * W_out);
  // extract batch index, channel index, y index, x index for current thread
  int BIdx, yIdx, xIdx, cIdx;
  if constexpr (Layout == LAYOUT_NCHW) {
    BIdx = idx / (C * H_out * W_out);
    int tmpBCnt = BIdx * (C * H_out * W_out);

    cIdx = (idx - tmpBCnt) / (H_out * W_out);
    int tmpCCnt = tmpBCnt + cIdx * (H_out * W_out);

    yIdx = (idx - tmpCCnt) / W_out;
    int tmpHCnt = tmpCCnt + yIdx * W_out;

    xIdx = (idx - tmpHCnt);
  } else {
    static_assert(Layout == LAYOUT_NHWC, "Unsupported layout");

    BIdx = idx / (H_out * W_out * C);
    int tmpBCnt = BIdx * (H_out * W_out * C);

    yIdx = (idx - tmpBCnt) / (W_out * C);
    int tmpHCnt = tmpBCnt + yIdx * (W_out * C);

    xIdx = (idx - tmpHCnt) / C;
    int tmpWCnt = tmpHCnt + xIdx * C;

    cIdx = (idx - tmpWCnt);
  }

  int grid_idx = BIdx * H_out * W_out + yIdx * W_out + xIdx;
  T grid_X = grid_data[grid_idx * 2 + 0];
  T grid_Y = grid_data[grid_idx * 2 + 1];
  int outIdx = idx;

  float grid_x_imgSpace = GsFloatCast<T>::To(GsDenormalize(grid_X, W_in, align_corners == 1));
  float grid_y_imgSpace = GsFloatCast<T>::To(GsDenormalize(grid_Y, H_in, align_corners == 1));
  if (mode == 1) {  // nearest
    grid_x_imgSpace = nearbyintf(grid_x_imgSpace);
    grid_y_imgSpace = nearbyintf(grid_y_imgSpace);
  }
  float x_min = -0.5f;
  float x_max = W_in - 0.5f;
  float y_min = -0.5f;
  float y_max = H_in - 0.5f;

  if (align_corners) {
    x_min = 0.0f;
    x_max = W_in - 1.0f;
    y_min = 0.0f;
    y_max = H_in - 1.0f;
  }
  float border[] = {x_min, y_min, x_max, y_max};  // l-t-r-b
  if (grid_x_imgSpace < x_min || grid_x_imgSpace > x_max ||
      grid_y_imgSpace < y_min || grid_y_imgSpace > y_max) {  // out of bound
    if (padding_mode == 1) {                                  // border
      // Clamping must not be done here, see #10607
    } else if (padding_mode == 2) {  // reflection
      grid_x_imgSpace = GsFloatCast<T>::To(GsReflect(GsFloatCast<T>::From(grid_x_imgSpace), x_min, x_max));
      grid_y_imgSpace = GsFloatCast<T>::To(GsReflect(GsFloatCast<T>::From(grid_y_imgSpace), y_min, y_max));
    }
  }

  if (mode == 0) {  // bilinear
    int x1 = floorf(grid_x_imgSpace);
    int y1 = floorf(grid_y_imgSpace);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    float w_r = grid_x_imgSpace - x1;
    float w_l = 1.0f - w_r;
    float w_b = grid_y_imgSpace - y1;
    float w_t = 1.0f - w_b;

    float w_lt = w_t * w_l;
    float w_rt = w_t * w_r;
    float w_lb = w_b * w_l;
    float w_rb = w_b * w_r;

    T lt_v = PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, y1, x1, padding_mode, N, C, H_in, W_in, border);
    T rt_v = PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, y1, x2, padding_mode, N, C, H_in, W_in, border);
    T lb_v = PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, y2, x1, padding_mode, N, C, H_in, W_in, border);
    T rb_v = PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, y2, x2, padding_mode, N, C, H_in, W_in, border);
    float interpoV = w_lt * GsFloatCast<T>::To(lt_v) + w_rt * GsFloatCast<T>::To(rt_v) +
                     w_lb * GsFloatCast<T>::To(lb_v) + w_rb * GsFloatCast<T>::To(rb_v);
    output_data[outIdx] = GsFloatCast<T>::From(interpoV);
    return;
  }
  if (mode == 1) {  // nearest
    int x_n = static_cast<int>(grid_x_imgSpace);
    int y_n = static_cast<int>(grid_y_imgSpace);
    output_data[outIdx] =
        PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, y_n, x_n, padding_mode, N, C, H_in, W_in, border);
    return;
  }
  if (mode == 2) {                                                              // bicubic
    int64_t x0 = static_cast<int64_t>(std::floor(grid_x_imgSpace)) - 1;  // top-left corner of the bbox
    int64_t y0 = static_cast<int64_t>(std::floor(grid_y_imgSpace)) - 1;
    T p[4][4] = {};  // [H][W]
    for (int64_t h = 0; h < 4; h++) {
      for (int64_t w = 0; w < 4; w++) {
        p[h][w] =
            PixelAtGrid<T, Layout>(input_data, BIdx, cIdx, h + y0, w + x0, padding_mode, N, C, H_in, W_in, border);
      }
    }
    float dx = grid_x_imgSpace - x0 - 1;
    float dy = grid_y_imgSpace - y0 - 1;
    output_data[outIdx] = GsBicubicInterpolate(p, dx, dy);
  }
}

template <typename T, bool IsNHWC>
void GridSampleImpl(
    hipStream_t stream,
    const T* input_data,
    const T* grid_data,
    const int64_t mode,
    const int64_t padding_mode,
    const int64_t align_corners,
    const int64_t dims[4],
    const int64_t H_out,
    const int64_t W_out,
    T* output_data) {
  using Ch = Channels<IsNHWC>;

  int blocksPerGrid = static_cast<int>(
      ceil(static_cast<float>(dims[Ch::N] * dims[Ch::C] * H_out * W_out) / GridDim::maxThreadsPerBlock));
  _GridSampleKernel<T, IsNHWC><<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
      input_data, grid_data, mode, padding_mode, align_corners,
      dims[Ch::N], dims[Ch::C], dims[Ch::H], dims[Ch::W],
      H_out, W_out, output_data);
}

#define SPECIALIZED_IMPL(T, IsNHWC)                                                                                    \
  template void GridSampleImpl<T, IsNHWC>(hipStream_t stream, const T* input_data, const T* grid_data,                \
                                          const int64_t mode, const int64_t padding_mode, const int64_t align_corners, \
                                          const int64_t[4], const int64_t H_out, const int64_t W_out, T* output_data);

SPECIALIZED_IMPL(float, false)  // NCHW
SPECIALIZED_IMPL(float, true)   // NHWC
SPECIALIZED_IMPL(half, false)   // NCHW
SPECIALIZED_IMPL(half, true)    // NHWC

}  // namespace rocm
}  // namespace contrib
}  // namespace onnxruntime
