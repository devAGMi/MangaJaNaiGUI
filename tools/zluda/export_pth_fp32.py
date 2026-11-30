#!/usr/bin/env python3
"""Export an original MangaJaNai ESRGAN checkpoint and validate CPU FP32 parity."""
import argparse
from pathlib import Path
from collections import Counter
import tempfile
import shutil
import torch
import numpy as np
import onnx
import onnxruntime as ort
from spandrel import ImageModelDescriptor, ModelLoader

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("checkpoint", type=Path)
p.add_argument("destination", type=Path)
a = p.parse_args()
if a.destination.exists() or a.checkpoint.resolve() == a.destination.resolve():
    p.error("destination must be a new file")
torch.set_num_threads(4)
desc = ModelLoader(device="cpu").load_from_file(str(a.checkpoint))
if not isinstance(desc, ImageModelDescriptor) or desc.architecture.id != "ESRGAN":
    p.error("only ESRGAN image checkpoints are supported by this diagnostic")
net = desc.model
counts = Counter()
for v in net.state_dict().values():
    if v.is_floating_point():
        counts[str(v.dtype)] += v.numel()
print(f"loaded_weight_dtypes={dict(counts)} scale={desc.scale}")
if not counts or set(counts) != {"torch.float32"}:
    p.error("loaded model is not entirely FP32; inspect checkpoint before claiming original precision")
net = net.cpu().eval().float()
rng = np.random.default_rng(0)
x = rng.random((1, desc.input_channels, 64, 64), dtype=np.float32)
a.destination.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=a.destination.parent) as tmp:
    out = Path(tmp) / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(net, torch.from_numpy(x), str(out), opset_version=17,
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {2: "height", 3: "width"},
                                        "output": {2: "out_height", 3: "out_width"}},
                          do_constant_folding=True, dynamo=False)
    m = onnx.load(out)
    onnx.checker.check_model(m)
    weights = Counter()
    for t in m.graph.initializer:
        weights[onnx.TensorProto.DataType.Name(t.data_type)] += int(np.prod(t.dims, dtype=np.int64))
    print(f"onnx_weight_dtypes={dict(weights)}")
    if weights["FLOAT16"] or weights["BFLOAT16"] or not weights["FLOAT"]:
        p.error("export is not FP32")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(out), sess_options=so, providers=["CPUExecutionProvider"])
    for h, w in [(64,64), (48,80)]:
        data = rng.random((1,desc.input_channels,h,w),dtype=np.float32)
        with torch.inference_mode():
            expected = net(torch.from_numpy(data)).numpy()
        actual = sess.run(None, {"input":data})[0]
        if expected.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise RuntimeError("invalid CPU output")
        delta = np.abs(expected.astype(np.float64)-actual)
        print(f"shape={actual.shape} mae={delta.mean():.9g} max_abs={delta.max():.9g}")
        if not np.allclose(actual, expected, rtol=1e-3, atol=1e-4):
            raise RuntimeError("CPU parity outside tolerance; no output published")
    with out.open("rb") as f, a.destination.open("xb") as dst:
        shutil.copyfileobj(f, dst)
print(f"exported={a.destination} status=fp32_cpu_parity_passed")
