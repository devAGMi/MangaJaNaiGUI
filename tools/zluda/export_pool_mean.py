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
ranks = {}
for v in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
    if v.type.HasField("tensor_type") and v.type.tensor_type.HasField("shape"):
        ranks[v.name] = len(v.type.tensor_type.shape.dim)
weights = {t.name: len(t.dims) for t in g.initializer}
producers = {out: n for n in g.node for out in n.output}
used = set(weights) | set(ranks) | {x for n in g.node for x in (*n.input, *n.output)}
def fresh(name):
    while name in used:
        name += "_"
    used.add(name)
    return name
counts = Counter()
for n in g.node:
    if n.domain not in ("", "ai.onnx") or n.op_type != "GlobalAveragePool":
        continue
    if len(n.input) != 1 or len(n.output) != 1 or n.attribute:
        raise ValueError(f"unexpected pooling schema: {n.name}")
    rank = ranks.get(n.input[0])
    prev = producers.get(n.input[0])
    if rank is None and prev is not None and prev.domain in ("", "ai.onnx") and prev.op_type == "Conv":
        rank = weights.get(prev.input[1])
    if rank is None or rank < 3:
        raise ValueError(f"spatial rank unknown: {n.name}; no output written")
    axes = list(range(2, rank))
    n.op_type = "ReduceMean"
    n.attribute.append(helper.make_attribute("keepdims", 1))
    if opset >= 18:
        axes_name = fresh(n.output[0] + "_zluda_pool_axes")
        g.initializer.append(helper.make_tensor(axes_name, TensorProto.INT64, [len(axes)], axes))
        n.input.append(axes_name)
    else:
        n.attribute.append(helper.make_attribute("axes", axes))
    counts[rank] += 1
if not counts:
    raise SystemExit("no GlobalAveragePool nodes found")
onnx.checker.check_model(model)
data = model.SerializeToString()
with a.destination.open("xb") as f:
    f.write(data)
print(f"opset={opset} global_average_pool_rewritten={sum(counts.values())} ranks={dict(counts)}")
print(f"exported={a.destination}")
