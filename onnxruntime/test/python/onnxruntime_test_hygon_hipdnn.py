# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""GPU regression tests for ROCm LayerNormalization and the com.hygon hipDNN operators."""

import unittest

import numpy as np
from onnx import helper

import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, InvalidArgument


def make_session(op, feeds, **attributes):
    def info(name, array):
        return helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(array.dtype), array.shape)

    domain = "" if op == "LayerNormalization" else "com.hygon"
    node = helper.make_node(op, list(feeds), ["y"], domain=domain, **attributes)
    inputs = [info(name, array) for name, array in feeds.items()]
    output = helper.make_tensor_value_info("y", inputs[0].type.tensor_type.elem_type, None)
    model = helper.make_model(
        helper.make_graph([node], op, inputs, [output]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.hygon", 1)],
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(model.SerializeToString(), options, providers=["ROCMExecutionProvider"])


@unittest.skipUnless("ROCMExecutionProvider" in ort.get_available_providers(), "requires ROCm execution provider")
class TestHygonHipDnn(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(357)

    def tensor(self, shape, dtype):
        return self.rng.normal(0, 0.3, shape).astype(dtype)

    def check_output(self, session, feeds, reference):
        try:
            actual = session.run(None, feeds)[0]
        except Fail as exc:
            if "requires ORT built with onnxruntime_USE_HIPDNN=ON" in str(exc):
                self.skipTest("requires hipDNN")
            raise
        dtype = next(iter(feeds.values())).dtype
        self.assertEqual(actual.dtype, dtype)
        tol = 4e-3 if dtype == np.float16 else 2e-5
        np.testing.assert_allclose(actual, reference, atol=tol, rtol=tol)

    def test_layer_norm(self):
        for dtype in (np.float32, np.float16):
            for op in ("LayerNormalization", "SkipLayerNorm"):
                with self.subTest(dtype=dtype, op=op):
                    shape = (2, 16, 128)
                    feeds = {"x": self.tensor(shape, dtype)}
                    if op == "SkipLayerNorm":
                        feeds["skip"] = self.tensor(shape, dtype)
                    feeds["scale"] = self.tensor((shape[-1],), dtype)
                    feeds["bias"] = self.tensor((shape[-1],), dtype)
                    session = make_session(op, feeds, epsilon=1e-5)
                    for _ in range(2):
                        # A cached plan must bind the new input buffer on each execution.
                        feeds["x"] = self.tensor(shape, dtype)
                        x = (feeds["x"] + feeds.get("skip", 0)).astype(np.float32)
                        norm = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
                        self.check_output(session, feeds, norm * feeds["scale"] + feeds["bias"])

    def test_gemm_bias_act_broadcast(self):
        for dtype in (np.float32, np.float16):
            with self.subTest(dtype=dtype):
                feeds = {
                    "a": self.tensor((2, 16, 64), dtype),
                    "b": self.tensor((64, 128), dtype),
                    "bias": self.tensor((128,), dtype),
                }
                session = make_session("GemmBiasAct", feeds, activation="relu")
                for _ in range(2):
                    feeds["bias"] = self.tensor((128,), dtype)
                    product = feeds["a"].astype(np.float32) @ feeds["b"].astype(np.float32)
                    self.check_output(session, feeds, np.maximum(product + feeds["bias"], 0))

    def test_deform_attention(self):
        for dtype in (np.float32, np.float16):
            with self.subTest(dtype=dtype):
                # Sample the first four pixel centers at each level. No interpolation is needed.
                shapes = np.array([[4, 4], [2, 2]], dtype=np.int64)
                starts = np.array([0, 16], dtype=np.int64)
                value = self.tensor((2, 20, 4, 32), dtype)
                weights = self.tensor((2, 16, 4, 2, 4), dtype)
                locations = np.empty((*weights.shape, 2), dtype=dtype)
                for level, (height, width) in enumerate(shapes):
                    for p in range(4):
                        locations[..., level, p, :] = ((p % width + 0.5) / width, (p // width + 0.5) / height)
                feeds = {"v": value, "shapes": shapes, "starts": starts, "locations": locations, "weights": weights}
                sampled = value[:, starts[:, None] + np.arange(4)]
                ref = np.einsum("bqhlp,blphd->bqhd", weights, sampled, dtype=np.float32)
                self.check_output(make_session("MSDeformAttn", feeds), feeds, ref.reshape(2, 16, 128))

                feeds["weights"] = weights[..., :2].copy()
                session = make_session("MSDeformAttn", feeds)
                with self.assertRaisesRegex(InvalidArgument, "attention_weights shape mismatch"):
                    session.run(None, feeds)


if __name__ == "__main__":
    unittest.main()
