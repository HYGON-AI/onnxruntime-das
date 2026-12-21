# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

def get_support_ops():

    support_ops = ['Abs', 'Add', 'Affine', 'And', 'ArgMax', 'ArgMin', 'Attention', 'AveragePool',
                   'BatchNormalization', 'BeamSearch', 'BiasAdd', 'BiasDropout', 'BiasGelu', 'BiasSoftmax',
                   'BiasSplitGelu', 'BitmaskBiasDropout', 'BitmaskDropout', 'Cast', 'Ceil', 'Clip', 'ComplexMul',
                   'ComplexMulConj', 'Compress', 'Concat', 'ConcatFromSequence', 'ConstantOfShape', 'Conv', 'ConvTranspose',
                   'ConvTransposeWithDynamicPads', 'Cos', 'Crop', 'CumSum', 'DecoderAttention', 'DecoderMaskedMultiHeadAttention',
                   'DepthToSpace', 'DequantizeLinear', 'Div', 'Dropout', 'DynamicSlice', 'Einsum', 'Elu', 'EmbedLayerNormalization',
                   'Equal', 'Erf', 'Exp', 'Expand', 'EyeLike', 'FastGelu', 'Flatten', 'Floor', 'FusedAddRelu', 'FusedConv', 'FusedMatMul',
                   'GRU', 'Gather', 'GatherElements', 'GatherND', 'Gelu', 'Gemm', 'GemmFastGelu', 'GemmFloat8', 'GlobalAveragePool',
                   'GlobalMaxPool', 'Greater', 'GreaterOrEqual', 'GreedySearch', 'GridSample', 'GroupNorm', 'GroupQueryAttention',
                   'HardSigmoid', 'Identity', 'If', 'ImageScaler', 'InstanceNormalization', 'Irfft', 'IsInf', 'IsNaN', 'LRN', 'LSTM',
                   'LayerNormalization', 'LeakyRelu', 'Less', 'LessOrEqual', 'Log', 'LogSoftmax', 'LongformerAttention', 'Loop', 'MatMul',
                   'MatMulInteger', 'MatMulNBits', 'Max', 'MaxPool', 'MemcpyFromHost', 'MemcpyToHost', 'Min', 'Mod', 'Mul', 'MultiHeadAttention',
                   'NGramRepeatBlock', 'Neg', 'NonMaxSuppression', 'NonZero', 'Not', 'OneHot', 'Or', 'PRelu', 'Pad', 'ParametricSoftplus',
                   'Pow', 'QuantizeLinear', 'QuickGelu', 'RNN', 'RandomNormal', 'RandomNormalLike', 'RandomUniform', 'RandomUniformLike', 'Range',
                   'Reciprocal', 'ReduceL1', 'ReduceL2', 'ReduceLogSum', 'ReduceLogSumExp', 'ReduceMax', 'ReduceMean', 'ReduceMin', 'ReduceProd',
                   'ReduceSum', 'ReduceSumSquare', 'Relu', 'Reshape', 'Resize', 'ReverseSequence', 'Rfft', 'RoiAlign', 'Round', 'Sampling', 'ScaledTanh',
                   'Scan', 'Scatter', 'ScatterElements', 'ScatterND', 'Selu', 'SequenceAt', 'SequenceConstruct', 'SequenceEmpty', 'SequenceErase', 'SequenceInsert',
                   'SequenceLength', 'Shape', 'Shrink', 'Sigmoid', 'Sign', 'SimplifiedLayerNormalization', 'Sin', 'Size', 'SkipGroupNorm', 'SkipLayerNormalization',
                   'SkipSimplifiedLayerNormalization', 'Slice', 'Softmax', 'Softplus', 'Softsign', 'SpaceToDepth', 'Split', 'Sqrt', 'Squeeze', 'Sub', 'Sum', 'Tanh',
                   'ThresholdedRelu', 'Tile', 'TopK', 'Transpose', 'TransposeMatMul', 'Trilu', 'Unsqueeze', 'Upsample', 'Where', 'Xor']
    return support_ops
