# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""ROCm regression tests for Hygon masked attention and standard MHA key lengths."""

import unittest

import numpy as np
from onnx import helper

import onnxruntime as ort


def run_attention(q, k, v, bias=None, mask=None, scale=0.0):
    feeds = {"q": q, "k": k, "v": v}
    names = list(feeds)
    for name, tensor in (("bias", bias), ("mask", mask)):
        names.append(name if tensor is not None else "")
        if tensor is not None:
            feeds[name] = tensor

    node = helper.make_node(
        "MultiHeadAttentionWithAttnMask", names, ["out"], domain="com.hygon", num_heads=q.shape[2], scale=scale
    )
    return run_node(node, feeds)


def run_node(node, feeds):
    def value_info(name, tensor):
        return helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(tensor.dtype), tensor.shape)

    inputs = [value_info(name, value) for name, value in feeds.items()]
    graph = helper.make_graph([node], "masked_attention", inputs, [value_info("out", feeds["q"])])
    model = helper.make_model(
        graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(node.domain, 1)]
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["ROCMExecutionProvider"])
    return session.run(None, feeds)[0]


@unittest.skipUnless("ROCMExecutionProvider" in ort.get_available_providers(), "requires ROCm execution provider")
class TestHygonMaskedAttention(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def tensor(self, shape, dtype=np.float16):
        return self.rng.normal(0, 0.6, shape).astype(dtype)

    def check_key_lengths(self, dim, queries, keys, causal, lengths):
        batch, heads = len(lengths), 2
        feeds = {name: self.tensor((batch, queries if name == "q" else keys, heads * dim)) for name in "qkv"}
        feeds["lengths"] = np.array(lengths, dtype=np.int32)
        node = helper.make_node(
            "MultiHeadAttention",
            ["q", "k", "v", "", "lengths"],
            ["out"],
            domain="com.microsoft",
            num_heads=heads,
            unidirectional=int(causal),
        )
        actual = run_node(node, feeds)
        q, k, v = (feeds[n].astype(np.float32).reshape(batch, -1, heads, dim).transpose(0, 2, 1, 3) for n in "qkv")
        scores = (q @ k.swapaxes(-1, -2)) * dim**-0.5
        # Mask keys only, including for query rows beyond the effective length.
        for b, length in enumerate(lengths):
            if length > 0:
                scores[b, :, :, length:] = -np.inf
        if causal:
            scores = np.where(np.arange(keys) <= np.arange(queries)[:, None] + keys - queries, scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        ref = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, queries, heads * dim)
        self.assertEqual(actual.dtype, np.float16)
        np.testing.assert_allclose(actual, ref, rtol=2e-3, atol=2e-3)

    def test_key_padding_lengths(self):
        for dim, queries, keys, causal in [(32, 49, 67, False), (64, 128, 128, False), (128, 97, 97, True)]:
            with self.subTest(dim=dim, queries=queries, keys=keys, causal=causal):
                self.check_key_lengths(dim, queries, keys, causal, [keys, 17, 1, 0, keys + 1])

    def test_key_padding_long_sequence(self):
        # D=96 runs on the D=128 masked kernel with the original softmax scale.
        self.check_key_lengths(96, 33, 2048, False, [1023, 2048])

    def test_key_padding_generic_fallback(self):
        # D=160 exceeds the HIPC mask kernel limit.
        self.check_key_lengths(160, 31, 67, False, [50, 12])

    def check_attention(self, q, k, v, bias=None, mask=None, scale=0.0):
        actual = run_attention(q, k, v, bias, mask, scale)
        query, key, value = (x.astype(np.float32).transpose(0, 2, 1, 3) for x in (q, k, v))
        scores = (query @ key.swapaxes(-1, -2)) * (scale or q.shape[-1] ** -0.5)
        if bias is not None:
            scores += bias
        if mask is not None:
            if bias is None:
                # All-false rows should yield uniform weights, i.e. mean(V).
                keep = mask.reshape(scores.shape).astype(bool)
                scores[~keep] = np.finfo(np.float32).min
            else:
                windows = mask.reshape(-1, *scores.shape[-2:])
                scores += windows[np.arange(len(q)) % len(windows), None]
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        reference = (weights @ value).transpose(0, 2, 1, 3)
        tol = 2e-3 if q.dtype == np.float16 else 2e-5
        self.assertEqual(actual.dtype, q.dtype)
        np.testing.assert_allclose(actual, reference, atol=tol, rtol=tol)

    def test_per_element_mask(self):
        # Exercise a complete key tile and a partial final tile, including a fully masked row.
        for dim, dtype in [(32, np.float16), (64, np.float16), (128, np.float16), (32, np.float32)]:
            for keys in (67, 64):
                with self.subTest(dim=dim, dtype=dtype, keys=keys):
                    q = self.tensor((2, 49, 2, dim), dtype)
                    k, v = (self.tensor((2, keys, 2, dim), dtype) for _ in range(2))
                    mask = self.rng.random((2, 2, 49, keys)) > 0.3
                    mask[1, 0, 7, :] = False
                    if dim == 64:
                        mask = mask[None].astype(np.uint8)
                    self.check_attention(q, k, v, mask=mask, scale=0.125)

    def test_bias_and_window_mask(self):
        for dtype in (np.float16, np.float32):
            for seq in (49, 144):
                q, k, v = (self.tensor((4, seq, 2, 32), dtype) for _ in range(3))
                bias = self.tensor((2, seq, seq), dtype)
                mask = self.tensor((2, seq, seq), dtype)
                if seq == 144:
                    bias = bias[None]
                    mask = mask[None, :, None]
                for additive in (False, True):
                    with self.subTest(dtype=dtype, seq=seq, additive=additive):
                        self.check_attention(q, k, v, bias=bias, mask=mask if additive else None)

    def test_invalid_window_count(self):
        for dtype in (np.float16, np.float32):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(Exception, "window count"):
                q, k, v = (self.tensor((2, 49, 2, 32), dtype) for _ in range(3))
                run_attention(q, k, v, bias=self.tensor((2, 49, 49), dtype), mask=self.tensor((3, 49, 49), dtype))

    def test_mixed_precision_additive_mask(self):
        q, k, v = (self.tensor((2, 49, 2, 32), np.float32) for _ in range(3))
        with self.assertRaisesRegex(Exception, "additive mask must match the query type"):
            run_attention(q, k, v, bias=self.tensor((2, 49, 49), np.float32), mask=self.tensor((2, 49, 49)))


if __name__ == "__main__":
    unittest.main()
