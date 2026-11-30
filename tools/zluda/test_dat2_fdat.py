#!/usr/bin/env python3
"""CPU parity of diagnostic rewrites; synthetic FP32 tensors, no GPU required."""
import unittest
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from export_dat2_fdat import rewrite

def run(model, x):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return s.run(None, {"x": x})[0]

class Parity(unittest.TestCase):
    def test_l2(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(2, 3, 7, 11)).astype(np.float32)
        for opset in (11, 13, 17, 18):
            for axis in (-1, 1):
                for keep in (0, 1):
                    with self.subTest(opset=opset, axis=axis, keep=keep):
                        shape = list(x.shape)
                        if keep:
                            shape[axis] = 1
                        else:
                            shape.pop(axis)
                        init = []
                        if opset >= 18:
                            init = [numpy_helper.from_array(np.array([axis], np.int64), "axes")]
                            n = helper.make_node("ReduceL2", ["x", "axes"], ["y"], keepdims=keep)
                        else:
                            n = helper.make_node("ReduceL2", ["x"], ["y"], axes=[axis], keepdims=keep)
                        g = helper.make_graph([n], "l2", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)], initializer=init)
                        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)], ir_version=9)
                        expected = run(m, x)
                        for mode in ("l2", "l2_matmul"):
                            trial = onnx.ModelProto()
                            trial.CopyFrom(m)
                            self.assertEqual(rewrite(trial, mode)["ReduceL2"], 1)
                            np.testing.assert_allclose(run(trial, x), expected, rtol=1e-5, atol=1e-6)
    def test_convtranspose(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(1, 3, 5, 7)).astype(np.float32)
        for r in (2, 4):
            for bias in (False, True):
                with self.subTest(r=r, bias=bias):
                    w = rng.normal(size=(3, 5, r, r)).astype(np.float32)
                    init = [numpy_helper.from_array(w, "w")]
                    ins = ["x", "w"]
                    if bias:
                        init.append(numpy_helper.from_array(rng.normal(size=5).astype(np.float32), "b"))
                        ins.append("b")
                    n = helper.make_node("ConvTranspose", ins, ["y"], strides=[r, r], kernel_shape=[r, r])
                    g = helper.make_graph([n], "convtranspose", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5, 5*r, 7*r])], initializer=init)
                    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
                    expected = run(m, x)
                    self.assertEqual(rewrite(m, "convtranspose")["ConvTranspose"], 1)
                    np.testing.assert_allclose(run(m, x), expected, rtol=1e-5, atol=2e-6)

    def test_overlapping_convtranspose(self):
        rng = np.random.default_rng(31)
        for h, width in ((1, 1), (5, 7), (13, 9)):
            for bias in (False, True):
                with self.subTest(h=h, width=width, bias=bias):
                    x = rng.normal(size=(1, 3, h, width)).astype(np.float32)
                    w = rng.normal(size=(3, 5, 4, 4)).astype(np.float32)
                    init = [numpy_helper.from_array(w, "w")]
                    ins = ["x", "w"]
                    if bias:
                        init.append(numpy_helper.from_array(rng.normal(size=5).astype(np.float32), "b"))
                        ins.append("b")
                    n = helper.make_node("ConvTranspose", ins, ["y"], strides=[2, 2],
                                         kernel_shape=[4, 4], pads=[1, 1, 1, 1])
                    g = helper.make_graph([n], "overlap", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5, 2*h, 2*width])], initializer=init)
                    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
                    expected = run(m, x)
                    self.assertEqual(rewrite(m, "convtranspose")["ConvTranspose"], 1)
                    np.testing.assert_allclose(run(m, x), expected, rtol=1e-5, atol=5e-6)

    def test_fp16_norm_promoted(self):
        # Sum of squares exceeds FP16 range; the final norm does not.
        # ORT CPU may not provide FP16 ReduceL2, so use FP32 NumPy reference.
        for axis in (-1, 1):
            for keep in (0, 1):
                with self.subTest(axis=axis, keep=keep):
                    x = np.full((2, 32, 64), 64.0, np.float16)
                    expected = np.linalg.norm(x.astype(np.float32), axis=axis, keepdims=bool(keep)).astype(np.float16)
                    n = helper.make_node("ReduceL2", ["x"], ["y"], axes=[axis], keepdims=keep)
                    g = helper.make_graph([n], "fp16_norm", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, list(x.shape))],
                                          [helper.make_tensor_value_info("y", TensorProto.FLOAT16, list(expected.shape))])
                    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
                    counts = rewrite(m, "l2_fp32_matmul")
                    self.assertEqual(counts["FP16_promoted"], 1)
                    actual = run(m, x)
                    self.assertEqual(actual.dtype, np.float16)
                    np.testing.assert_array_equal(actual, expected)

if __name__ == "__main__":
    unittest.main()
