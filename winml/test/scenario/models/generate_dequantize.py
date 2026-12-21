# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Regenerate the two WinML fixtures using synthetic 1x1 convolution weights."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


def make_model(domain):
    # Both graphs calculate (B + 2*G + R) / 4. Only the Microsoft scenario
    # receives a WinML image; the standard scenario binds a float tensor.
    source = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    result = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 224, 224])
    initializers = [
        helper.make_tensor("weights", TensorProto.UINT8, [1, 3, 1, 1], [2, 3, 2]),
        helper.make_tensor("scale", TensorProto.FLOAT, [], [0.25]),
        helper.make_tensor("zero", TensorProto.UINT8, [], [1]),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["weights", "scale", "zero"], ["kernel"], domain=domain),
        helper.make_node("Conv", ["input", "kernel"], ["output"]),
    ]
    opsets = [helper.make_opsetid("", 8 if domain else 10)]
    if domain:
        source.type.denotation = "IMAGE"
        opsets.append(helper.make_opsetid(domain, 1))
    graph = helper.make_graph(nodes, "WinML_DequantizeLinear", [source], [result], initializers)
    model = helper.make_model(graph, ir_version=4, opset_imports=opsets)
    if domain:
        helper.set_model_props(model, {"Image.BitmapPixelFormat": "Bgr8"})
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    for name, domain in [("dequantize.onnx", ""), ("ms_dequantize.onnx", "com.microsoft")]:
        onnx.save(make_model(domain), Path(__file__).with_name(name))
