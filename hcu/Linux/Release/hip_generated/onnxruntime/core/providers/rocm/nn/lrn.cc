// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "lrn.h"

namespace onnxruntime {
namespace rocm {

#define REGISTER_KERNEL_VERSIONED_TYPED(START_VER, END_VER, T, DOMAIN, LAYOUT)             \
  ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_EX(                                                 \
      LRN,                                                                                 \
      DOMAIN,                                                                              \
      START_VER,                                                                           \
      END_VER,                                                                             \
      T,                                                                                   \
      kRocmExecutionProvider,                                                              \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      LRN<T, LAYOUT>);

#define REGISTER_KERNEL_TYPED(VER, T, DOMAIN, LAYOUT)                                      \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                           \
      LRN,                                                                                 \
      DOMAIN,                                                                              \
      VER,                                                                                 \
      T,                                                                                   \
      kRocmExecutionProvider,                                                              \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      LRN<T, LAYOUT>);

REGISTER_KERNEL_VERSIONED_TYPED(1, 12, float, kOnnxDomain, false)
REGISTER_KERNEL_VERSIONED_TYPED(1, 12, double, kOnnxDomain, false)
REGISTER_KERNEL_VERSIONED_TYPED(1, 12, MLFloat16, kOnnxDomain, false)

REGISTER_KERNEL_TYPED(13, float, kOnnxDomain, false)
REGISTER_KERNEL_TYPED(13, double, kOnnxDomain, false)
REGISTER_KERNEL_TYPED(13, MLFloat16, kOnnxDomain, false)

#ifdef ENABLE_ROCM_NHWC_OPS
REGISTER_KERNEL_VERSIONED_TYPED(1, 12, float, kMSInternalNHWCDomain, true)
REGISTER_KERNEL_VERSIONED_TYPED(1, 12, double, kMSInternalNHWCDomain, true)
REGISTER_KERNEL_VERSIONED_TYPED(1, 12, MLFloat16, kMSInternalNHWCDomain, true)

REGISTER_KERNEL_TYPED(13, float, kMSInternalNHWCDomain, true)
REGISTER_KERNEL_TYPED(13, double, kMSInternalNHWCDomain, true)
REGISTER_KERNEL_TYPED(13, MLFloat16, kMSInternalNHWCDomain, true)
#endif

template <typename T, bool Layout>
LRN<T, Layout>::LRN(const OpKernelInfo& info) : RocmKernel(info) {
  int64_t size;
  ORT_ENFORCE(info.GetAttr<int64_t>("size", &size).IsOK());
  ORT_ENFORCE(size > 0);
  ORT_ENFORCE(size % 2 == 1);

  float alpha;
  float beta;
  ORT_ENFORCE(info.GetAttr<float>("alpha", &alpha).IsOK());
  ORT_ENFORCE(alpha > 0.0f);
  ORT_ENFORCE(info.GetAttr<float>("beta", &beta).IsOK());
  ORT_ENFORCE(beta > 0.0f);
  float bias = info.GetAttrOrDefault<float>("bias", 1.0f);

  ORT_ENFORCE(norm_desc_.Set(
                            gsl::narrow_cast<uint32_t>(size),
                            static_cast<double>(alpha),
                            static_cast<double>(beta),
                            static_cast<double>(bias))
                  .IsOK());
}

template <typename T, bool Layout>
Status LRN<T, Layout>::ComputeInternal(OpKernelContext* context) const {
  typedef typename ToHipType<T>::MappedType HipT;

  const Tensor* X = context->Input<Tensor>(0);

  auto rank = X->Shape().NumDimensions();
  if (rank != 4 && rank != 5)
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "miopen LRN only supports 4D or 5D input");

  Tensor* Y = context->Output(0, X->Shape());

  MiopenTensor x_tensor;
  ORT_RETURN_IF_ERROR(x_tensor.Set(X->Shape().GetDims(), MiopenTensor::GetDataType<HipT>(), Layout == NHWC));

  const auto one = Consts<HipT>::One;
  const auto zero = Consts<HipT>::Zero;

  MIOPEN_RETURN_IF_ERROR(LRNCrossChannelForwardHelper(
      GetMiopenHandle(context),
      norm_desc_,
      miopenLRNCrossChannel,
      &one,
      x_tensor,
      reinterpret_cast<const HipT*>(X->Data<T>()),
      &zero,
      x_tensor,
      reinterpret_cast<HipT*>(Y->MutableData<T>())));

  return Status::OK();
}

MiopenLRNDescriptor::MiopenLRNDescriptor() : desc_(nullptr) {
}

MiopenLRNDescriptor::~MiopenLRNDescriptor() {
  if (desc_) {
    miopenDestroyLRNDescriptor(desc_);
    desc_ = nullptr;
  }
}

Status MiopenLRNDescriptor::Set(uint32_t N, double alpha, double beta, double K) {
  if (!desc_)
    MIOPEN_RETURN_IF_ERROR(miopenCreateLRNDescriptor(&desc_));

  MIOPEN_RETURN_IF_ERROR(SetLRNDescriptorHelper(desc_, N, alpha, beta, K));
  return Status::OK();
}

}  // namespace rocm
}  // namespace onnxruntime
