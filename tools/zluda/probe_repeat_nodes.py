#!/usr/bin/env python3
"""Find candidate nondeterministic reductions in an exact native-rewritten graph."""
import argparse
import gc
import hashlib
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto

FLOATS = {TensorProto.FLOAT16, TensorProto.FLOAT}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--start", type=int, default=0, help="skip this many eligible reductions")
    a = p.parse_args()
    if not 1 <= a.tile <= 512 or not 2 <= a.runs <= 20 or a.limit < 1 or a.start < 0:
        p.error("invalid arguments")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        p.error("CUDA EP unavailable")
    model = onnx.load(a.model, load_external_data=False)
    g = model.graph
    if model.functions or model.training_info or g.sparse_initializer or any(
        at.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for n in g.node for at in n.attribute):
        p.error("unsupported graph structure")
    if any(t.external_data or t.data_location == TensorProto.EXTERNAL for t in g.initializer):
        p.error("external initializers unsupported")
    inf = onnx.shape_inference.infer_shapes(model)
    info = {v.name:v for v in (*inf.graph.input,*inf.graph.value_info,*inf.graph.output)}
    nodes = list(g.node)
    init = {t.name:t for t in g.initializer}
    prod = {out:i for i,n in enumerate(nodes) for out in n.output if out}
    ins = [v for v in g.input if v.name not in init]
    if len(ins)!=1 or len(g.output)!=1:
        p.error("expected one data input and output")
    inp = ins[0]
    tt = inp.type.tensor_type
    ds = tt.shape.dim
    if len(ds)!=4 or ds[1].dim_value not in (1,3) or tt.elem_type not in FLOATS:
        p.error("expected FP16/FP32 NCHW image")
    dt = np.float16 if tt.elem_type==TensorProto.FLOAT16 else np.float32
    y,x = np.indices((a.tile,a.tile),dtype=np.int32)
    k = np.arange(ds[1].dim_value,dtype=np.int32)[:,None,None]
    data = (((3*x+5*y+47*k)%256).astype(np.float32)/255).astype(dt)[None,...]
    def floating(name):
        v=info.get(name)
        return v is not None and v.type.HasField("tensor_type") and v.type.tensor_type.elem_type in FLOATS
    candidates = [(i,n) for i,n in enumerate(nodes) if n.domain in ("","ai.onnx")
                  and n.op_type in ("ReduceMean","ReduceSum","ReduceL2")
                  and len(n.input)>=1 and len(n.output)==1
                  and floating(n.input[0]) and floating(n.output[0])]
    print(f"[NODE-REPEAT] tile={a.tile} runs={a.runs} eligible={len(candidates)}",flush=True)
    def measure(trial, names):
        so=ort.SessionOptions()
        so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s=ort.InferenceSession(trial.SerializeToString(),so,providers=[
            ("CUDAExecutionProvider",{"cudnn_conv_algo_search":"HEURISTIC",
             "do_copy_in_default_stream":1}),"CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in s.get_providers():
            raise RuntimeError("CUDA EP failed to initialize")
        s.disable_fallback()
        warm=s.run(names,{inp.name:np.zeros_like(data)})
        del warm
        first=s.run(names,{inp.name:data})
        stats=[{"changed":0,"max_abs":0.0,"bad":0,"hashes":set()} for _ in names]
        for run in range(a.runs):
            vals=first if run==0 else s.run(names,{inp.name:data})
            for st,base,val in zip(stats,first,vals):
                if val.shape!=base.shape or val.dtype!=base.dtype:
                    raise RuntimeError("output type/shape changed")
                st["hashes"].add(hashlib.sha256(val.tobytes()).digest())
                st["bad"]+=int(np.count_nonzero(~np.isfinite(val)))
                if run:
                    st["changed"]=max(st["changed"],int(np.count_nonzero(base!=val)))
                    finite=np.isfinite(base)&np.isfinite(val)
                    if finite.any():
                        st["max_abs"]=max(st["max_abs"],float(np.max(np.abs(base[finite].astype(np.float32)-val[finite].astype(np.float32)))))
            del vals
        del first,s
        gc.collect()
        return stats
    # Check full graph before extracting dependency closures, which can alter
    # memory layout and kernel behavior.
    result=measure(model,[g.output[0].name])[0]
    print(f"[NODE-REPEAT] full_graph hashes={len(result['hashes'])} changed={result['changed']} "
          f"max_abs={result['max_abs']:.9g} bad={result['bad']}",flush=True)
    for i,n in candidates[a.start:a.start+a.limit]:
        names=[n.input[0],n.output[0]]
        # Retain only ancestors of requested outputs; no other outputs kept.
        wanted=set(names)
        needed=set()
        stack=list(names)
        while stack:
            name=stack.pop()
            j=prod.get(name)
            if j is not None and j not in needed:
                needed.add(j)
                for v in nodes[j].input:
                    if v:
                        wanted.add(v)
                        stack.append(v)
        trial=onnx.ModelProto()
        trial.CopyFrom(model)
        tg=trial.graph
        del tg.node[:]
        tg.node.extend(nodes[j] for j in sorted(needed))
        del tg.output[:]
        tg.output.extend(info[name] for name in names)
        del tg.initializer[:]
        tg.initializer.extend(t for name,t in init.items() if name in wanted)
        del tg.value_info[:]
        try:
            before,after=measure(trial,names)
            print(f"[NODE-REPEAT] node={i} op={n.op_type} name={n.name!r} "
                  f"input_hashes={len(before['hashes'])} input_changed={before['changed']} "
                  f"input_max={before['max_abs']:.9g} input_bad={before['bad']} "
                  f"output_hashes={len(after['hashes'])} output_changed={after['changed']} "
                  f"output_max={after['max_abs']:.9g} output_bad={after['bad']}",flush=True)
            if len(before["hashes"])==1 and not before["bad"] and (len(after["hashes"])>1 or after["bad"]):
                kind = "nonfinite_and_varying" if after["bad"] and len(after["hashes"])>1 else (
                    "nonfinite" if after["bad"] else "varying")
                print(f"[NODE-REPEAT] status=candidate_boundary node={i} op={n.op_type} "
                      f"name={n.name!r} kind={kind}",flush=True)
                return
        except Exception as e:
            print(f"[NODE-REPEAT] node={i} error={e}",flush=True)
        finally:
            del trial
            gc.collect()
    print("[NODE-REPEAT] status=no_candidate_in_sample",flush=True)

if __name__=="__main__":
    main()
