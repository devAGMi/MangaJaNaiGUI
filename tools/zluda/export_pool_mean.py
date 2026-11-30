#!/usr/bin/env python3
"""Diagnostic: replace GlobalAveragePool by spatial ReduceMean in a new ONNX file."""
import argparse
from pathlib import Path
from collections import Counter
import onnx
from onnx import helper, TensorProto

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("destination", type=Path)
p.add_argument("--fp32", action="store_true", help="Compute FP16 spatial pooling in FP32, then cast back")
a = p.parse_args()
if a.destination.exists() or a.source.resolve() == a.destination.resolve():
    p.error("destination must be a new file")
model = onnx.load(a.source, load_external_data=False)
g = model.graph
if any(t.data_location == TensorProto.EXTERNAL or t.external_data for t in g.initializer):
    p.error("external tensor data not supported")
if model.functions or model.training_info or any(
    attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
    for n in g.node for attr in n.attribute
):
    p.error("nested graphs/functions/training graphs not supported")
opset = next(x.version for x in model.opset_import if x.domain in ("", "ai.onnx"))
inferred = onnx.shape_inference.infer_shapes(model)
ranks, types = {}, {}
for v in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
    if v.type.HasField("tensor_type"):
        if v.type.tensor_type.elem_type:
            types[v.name] = v.type.tensor_type.elem_type
        if v.type.tensor_type.HasField("shape"):
            ranks[v.name] = len(v.type.tensor_type.shape.dim)
for t in g.initializer:
    types[t.name] = t.data_type
weights = {t.name: len(t.dims) for t in g.initializer}
producers = {out: n for n in g.node for out in n.output}
used = set(weights) | set(ranks) | set(types) | {x for n in g.node for x in (*n.input, *n.output, n.name)}
def fresh(name):
    while name in used:
        name += "_"
    used.add(name)
    return name
counts = Counter()
promoted = 0
nodes = []
for n in g.node:
    if n.domain not in ("", "ai.onnx") or n.op_type != "GlobalAveragePool":
        nodes.append(n)
        continue
    if len(n.input) != 1 or len(n.output) != 1 or n.attribute:
        raise ValueError(f"unexpected pooling schema: {n.name}")
    rank = ranks.get(n.input[0])
    prev = producers.get(n.input[0])
    if rank is None and prev is not None and prev.domain in ("", "ai.onnx") and prev.op_type == "Conv":
        rank = weights.get(prev.input[1])
    out_rank = ranks.get(n.output[0])
    if rank is None:
        rank = out_rank
    if rank is None or rank < 3 or (out_rank is not None and out_rank != rank):
        raise ValueError(f"spatial rank unknown or conflicting: {n.name}; no output written")
    axes = list(range(2, rank))
    x, y = n.input[0], n.output[0]
    in_type, out_type = types.get(x), types.get(y)
    promote = False
    if a.fp32:
        dtype = in_type or out_type
        if dtype not in (TensorProto.FLOAT16, TensorProto.FLOAT):
            raise ValueError(f"pool dtype unknown or unsupported: {n.name}, dtype={dtype}")
        if (in_type and in_type != dtype) or (out_type and out_type != dtype):
            raise ValueError(f"conflicting pool dtypes: {n.name}")
        promote = dtype == TensorProto.FLOAT16
    if promote:
        x32, y32 = fresh(y + "_pool_fp32_in"), fresh(y + "_pool_fp32_out")
        nodes.append(helper.make_node("Cast", [x], [x32], name=fresh(x32+"_cast"), to=TensorProto.FLOAT))
        n.input[0], n.output[0] = x32, y32
    n.op_type = "ReduceMean"
    n.attribute.append(helper.make_attribute("keepdims", 1))
    if opset >= 18:
        axes_name = fresh(n.output[0] + "_zluda_pool_axes")
        g.initializer.append(helper.make_tensor(axes_name, TensorProto.INT64, [len(axes)], axes))
        n.input.append(axes_name)
    else:
        n.attribute.append(helper.make_attribute("axes", axes))
    nodes.append(n)
    if promote:
        nodes.append(helper.make_node("Cast", [y32], [y], name=fresh(y+"_pool_fp16_cast"), to=TensorProto.FLOAT16))
        promoted += 1
    counts[rank] += 1
if not counts:
    raise SystemExit("no GlobalAveragePool nodes found")
del g.node[:]
g.node.extend(nodes)
onnx.checker.check_model(model)
data = model.SerializeToString()
with a.destination.open("xb") as f:
    f.write(data)
print(f"opset={opset} global_average_pool_rewritten={sum(counts.values())} ranks={dict(counts)} fp16_pool_promoted={promoted}")
print(f"exported={a.destination}")
