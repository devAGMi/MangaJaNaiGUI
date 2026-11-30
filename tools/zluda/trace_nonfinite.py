#!/usr/bin/env python3
"""Trace nonfinite intermediates in an exact native-rewritten ONNX graph."""
import argparse
import copy
import gc
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort

FLOATS = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--tile", required=True, type=int)
    p.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--tensor", help="resume tracing a specific tensor (exact ONNX name)")
    p.add_argument("--input", choices=("zero", "random"), default="zero")
    a = p.parse_args()
    if a.tile < 1 or a.samples < 0 or a.steps < 0:
        p.error("invalid tile/samples/steps")
    m = onnx.load(a.model, load_external_data=False)
    g = m.graph
    if m.functions or m.training_info or g.sparse_initializer:
        p.error("unsupported graph structure")
    if any(t.external_data or t.data_location == TensorProto.EXTERNAL for t in g.initializer):
        p.error("external tensors unsupported")
    if any(at.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for n in g.node for at in n.attribute):
        p.error("nested graphs unsupported")
    inferred = onnx.shape_inference.infer_shapes(m)
    info = {v.name: v for v in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)}
    init = {t.name: t for t in g.initializer}
    nodes = list(g.node)
    producer = {out: i for i, n in enumerate(nodes) for out in n.output if out}
    ins = [v for v in g.input if v.name not in init]
    if len(ins) != 1 or len(g.output) != 1:
        p.error("expected one non-initializer input and one output")
    v = ins[0]
    tt = v.type.tensor_type
    dims = tt.shape.dim
    if len(dims) != 4 or dims[1].dim_value not in (1, 3) or tt.elem_type not in (TensorProto.FLOAT16, TensorProto.FLOAT):
        p.error("expected FP16/FP32 NCHW image")
    shape = (1, dims[1].dim_value, a.tile, a.tile)
    dt = np.float16 if tt.elem_type == TensorProto.FLOAT16 else np.float32
    data = (np.zeros(shape, dtype=dt) if a.input == "zero" else
            np.random.default_rng(17).random(shape, dtype=np.float32).astype(dt))
    providers = (["CPUExecutionProvider"] if a.provider == "cpu" else
                 [("CUDAExecutionProvider", {"device_id": a.device,
                   "cudnn_conv_algo_search": "HEURISTIC", "do_copy_in_default_stream": 1}),
                  "CPUExecutionProvider"])
    if a.provider == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        p.error("CUDAExecutionProvider unavailable in this Python environment")
    def dtype(name):
        if name in init:
            return init[name].data_type
        vi = info.get(name)
        return vi.type.tensor_type.elem_type if vi is not None and vi.type.HasField("tensor_type") else 0
    def probe(names, *, original=False):
        # Reproduce full graph first; subsequent probes restrict graph to
        # dependency closure, changing allocation/scheduling. Keep only the
        # requested outputs to avoid retaining all activations.
        if original:
            trial = m
        else:
            wanted = set(names)
            needed, stack = set(), list(names)
            while stack:
                name = stack.pop()
                i = producer.get(name)
                if i is not None and i not in needed:
                    needed.add(i)
                    for inp in nodes[i].input:
                        if inp:
                            wanted.add(inp)
                            stack.append(inp)
            trial = onnx.ModelProto()
            trial.CopyFrom(m)
            tg = trial.graph
            del tg.node[:]
            tg.node.extend(n for i, n in enumerate(nodes) if i in needed)
            del tg.output[:]
            tg.output.extend(info[name] for name in names)
            del tg.initializer[:]
            tg.initializer.extend(t for name, t in init.items() if name in wanted)
            del tg.value_info[:]
            # Internal metadata is not required; ORT infers it from the subgraph.
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.log_severity_level = 3
        session = ort.InferenceSession(trial.SerializeToString(), so, providers=providers)
        if a.provider == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("CUDA EP failed to initialize; refusing CPU-only result")
        session.disable_fallback()
        vals = session.run(names, {v.name: data})
        result = {}
        for name, value in zip(names, vals):
            if not np.issubdtype(value.dtype, np.floating):
                continue
            finite = np.isfinite(value)
            bad = int(value.size - np.count_nonzero(finite))
            maxabs = float(np.max(np.abs(value[finite].astype(np.float64)))) if np.any(finite) else None
            i = producer.get(name, -1)
            op = nodes[i].op_type if i >= 0 else "input"
            label = nodes[i].name if i >= 0 else name
            print(f"[FDAT-PROBE] node={i} op={op} name={label!r} tensor={name!r} "
                  f"shape={value.shape} dtype={value.dtype} bad={bad}/{value.size} maxabs={maxabs}", flush=True)
            result[name] = bad
        del vals, session, trial
        gc.collect()
        return result
    output = g.output[0].name
    print(f"[FDAT-PROBE] provider={a.provider} ort={ort.__version__} tile={a.tile} input={a.input}", flush=True)
    if not a.tensor:
        if not probe([output], original=True).get(output, 0):
            print("status=full_graph_finite")
            return
        current = output
        candidates = [out for n in nodes for out in n.output if out in info and
                      dtype(out) in FLOATS and n.op_type not in ("Constant", "Cast", "Identity", "Reshape")]
        if a.samples and candidates:
            # Sparse topological checkpoints, not a monotonic binary search.
            indices = sorted(set(np.linspace(0, len(candidates)-1, a.samples+2, dtype=int)[1:-1]))
            for i in indices:
                name = candidates[i]
                if name == output:
                    continue
                if probe([name]).get(name, 0):
                    current = name
                    break
    else:
        current = a.tensor
        if current not in info or dtype(current) not in FLOATS:
            p.error("unknown or nonfloating tensor")
    for _ in range(a.steps):
        i = producer.get(current)
        if i is None:
            print(f"status=bad_source tensor={current!r}")
            return
        n = nodes[i]
        parents = list(dict.fromkeys(x for x in n.input if x and x in info and x not in init and dtype(x) in FLOATS))
        unknown = [x for x in n.input if x and x not in init and not dtype(x)]
        bad_constant = [x for x in n.input if x in init and dtype(x) in FLOATS and
                        not np.isfinite(numpy_helper.to_array(init[x])).all()]
        if bad_constant:
            print(f"status=bad_initializer tensors={bad_constant!r}")
            return
        result = probe([current, *[x for x in parents if x != current]])
        if not result.get(current, 0):
            print(f"status=probe_changed_behavior tensor={current!r}")
            return
        bad = [x for x in parents if result.get(x, 0)]
        if not bad:
            print(f"status={'incomplete_input_types' if unknown else 'candidate_boundary'} "
                  f"node={i} op={n.op_type} name={n.name!r} tensor={current!r} unknown={unknown!r}")
            return
        current = min(bad, key=lambda x: producer.get(x, -1))
    print(f"status=trace_incomplete resume_tensor={current!r}")

if __name__ == "__main__":
    main()
