#!/usr/bin/env python3
"""Compare isolated FP16 spatial ReduceMean to FP32-accumulation reference."""
import argparse
import gc
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

def model(tile, promote):
    nodes = []
    src, dest = "x", "y"
    if promote:
        nodes.append(helper.make_node("Cast", ["x"], ["x32"], to=TensorProto.FLOAT))
        src, dest = "x32", "y32"
    nodes.append(helper.make_node("ReduceMean", [src], [dest], axes=[2,3], keepdims=1))
    if promote:
        nodes.append(helper.make_node("Cast", ["y32"], ["y"], to=TensorProto.FLOAT16))
    graph = helper.make_graph(nodes, "pool_probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1,120,tile,tile])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1,120,1,1])])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("",17)], ir_version=9)
    onnx.checker.check_model(m)
    return m.SerializeToString()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", type=int, nargs="+", default=[64,128,256])
    a = p.parse_args()
    if any(t<1 or t>512 for t in a.tiles):
        p.error("tile must be 1..512")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        p.error("CUDA EP unavailable")
    for tile in a.tiles:
        # Constant channels with values spanning the observed magnitude, plus
        # nonconstant finite inputs, including zeros and negative means.
        x = np.random.default_rng(17).uniform(-2.5,2.5,(1,120,tile,tile)).astype(np.float16)
        x[:, :6] = np.array([0,1,-1,2.484375,-2.484375,0.5],np.float16).reshape(1,6,1,1)
        ref = x.astype(np.float32).mean(axis=(2,3),keepdims=True).astype(np.float16)
        for promote in (False,True):
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                s = ort.InferenceSession(model(tile,promote),so,providers=[
                    ("CUDAExecutionProvider",{"cudnn_conv_algo_search":"HEURISTIC"}),"CPUExecutionProvider"])
                if "CUDAExecutionProvider" not in s.get_providers():
                    raise RuntimeError("CUDA EP failed to initialize")
                s.disable_fallback()
                y = s.run(None,{"x":x})[0]
                finite = np.isfinite(y)
                err = float(np.max(np.abs(y[finite].astype(np.float32)-ref[finite].astype(np.float32)))) if finite.any() else None
                print(f"[POOL-PROBE] tile={tile} fp32={int(promote)} bad={int((~finite).sum())}/{y.size} max_abs={err} sample={y.reshape(-1)[:6].tolist()}",flush=True)
                del s
                gc.collect()
            except Exception as e:
                print(f"[POOL-PROBE] tile={tile} fp32={int(promote)} error={e}",flush=True)

if __name__ == "__main__":
    main()
