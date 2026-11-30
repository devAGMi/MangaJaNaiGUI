#!/usr/bin/env python3
"""Compare repeated raw floating outputs of an exact native ONNX dump."""
import argparse
import gc
import hashlib
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

def compare(a, b):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return (f"changed={np.count_nonzero(diff)}/{diff.size} "
            f"max_abs={diff.max():.9g} mae={diff.mean(dtype=np.float64):.9g} "
            f"rmse={np.sqrt(np.mean(diff.astype(np.float64)**2)):.9g} "
            f"gt_1_255={np.count_nonzero(diff>1/255)} "
            f"gt_4_255={np.count_nonzero(diff>4/255)}")

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()[:16]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--mode", choices=("both","default","deterministic"), default="both")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if not 1 <= a.tile <= 512 or not 2 <= a.runs <= 20:
        p.error("tile 1..512, runs 2..20 required")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        p.error("CUDA EP unavailable")
    modes = [False,True] if a.mode=="both" else [a.mode=="deterministic"]
    print(f"[REPEAT-PROBE] ort={ort.__version__} tile={a.tile}",flush=True)
    for det in modes:
        s = None
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            if det:
                if not hasattr(so,"use_deterministic_compute"):
                    raise RuntimeError("deterministic option unavailable in this ORT build")
                so.use_deterministic_compute = True
            if a.profile:
                so.enable_profiling = True
                so.profile_file_prefix = f"fdat-repeat-det{int(det)}"
            s = ort.InferenceSession(str(a.model), so, providers=[
                ("CUDAExecutionProvider",{"cudnn_conv_algo_search":"HEURISTIC",
                 "do_copy_in_default_stream":1}),"CPUExecutionProvider"])
            if "CUDAExecutionProvider" not in s.get_providers():
                raise RuntimeError("CUDA EP failed to initialize")
            s.disable_fallback()
            if len(s.get_inputs())!=1 or len(s.get_outputs())!=1:
                raise RuntimeError("expected one input and output")
            inp=s.get_inputs()[0]
            if len(inp.shape)!=4 or inp.shape[1] not in (1,3):
                raise RuntimeError("expected NCHW image")
            dt={"tensor(float16)":np.float16,"tensor(float)":np.float32}.get(inp.type)
            if dt is None:
                raise RuntimeError("expected FP16/FP32 input")
            y,x=np.indices((a.tile,a.tile),dtype=np.int32)
            k=np.arange(inp.shape[1],dtype=np.int32)[:,None,None]
            data=(((3*x+5*y+47*k)%256).astype(np.float32)/255).astype(dt)[None,...]
            warm=s.run(None,{inp.name:np.zeros_like(data)})[0]
            if not np.isfinite(warm).all():
                raise RuntimeError("zero warmup produced nonfinite values")
            del warm
            first=None
            for run in range(1,a.runs+1):
                start=time.perf_counter()
                out=s.run(None,{inp.name:data})[0]
                elapsed=(time.perf_counter()-start)*1000
                if not np.isfinite(out).all():
                    raise RuntimeError(f"run {run} produced nonfinite values")
                if first is None:
                    first=out.copy()
                if out.shape!=first.shape or out.dtype!=first.dtype:
                    raise RuntimeError("output shape/dtype changed")
                print(f"[REPEAT-PROBE] det={int(det)} run={run} ms={elapsed:.1f} "
                      f"shape={out.shape} dtype={out.dtype} hash={digest(out)} "
                      +compare(first,out),flush=True)
                del out
        except Exception as e:
            print(f"[REPEAT-PROBE] det={int(det)} error={e}",flush=True)
        finally:
            if s is not None and a.profile:
                try:
                    print(f"[REPEAT-PROBE] det={int(det)} profile={s.end_profiling()}",flush=True)
                except Exception as e:
                    print(f"[REPEAT-PROBE] profile_error={e}",flush=True)
            del s
            gc.collect()

if __name__=="__main__":
    main()
