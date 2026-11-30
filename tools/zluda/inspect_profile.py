#!/usr/bin/env python3
"""Inspect ORT JSON profiling output without importing ONNX Runtime."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("profile", type=Path)
p.add_argument("--expect-conv", type=int, help="Expected CUDA Conv execution count")
a = p.parse_args()
events = json.loads(a.profile.read_text())
counts = defaultdict(Counter)
cpu = {}
for event in events:
    if event.get("cat") != "Node":
        continue
    info = event.get("args", {})
    provider = info.get("provider")
    if not provider:
        continue
    op = info.get("op_name", "unknown")
    counts[provider][op] += 1
    if provider == "CPUExecutionProvider":
        cpu[event.get("name", "unknown")] = {
            "op": op,
            "input_type_shape": info.get("input_type_shape"),
            "output_type_shape": info.get("output_type_shape"),
        }
print("profile_providers=" + json.dumps({k: sum(v.values()) for k, v in counts.items()}, sort_keys=True))
print("profile_operators=" + json.dumps(counts, sort_keys=True))
print("profile_cpu_nodes=" + json.dumps(cpu, sort_keys=True))
cuda = counts.get("CUDAExecutionProvider", {})
if not cuda:
    raise SystemExit("status=failed reason=no_cuda_nodes")
if a.expect_conv is not None and cuda.get("Conv", 0) != a.expect_conv:
    raise SystemExit("status=failed reason=unexpected_cuda_conv_count")
if any(k not in ("CUDAExecutionProvider", "CPUExecutionProvider") for k in counts):
    raise SystemExit("status=failed reason=unexpected_provider")
if counts.get("CPUExecutionProvider", {}).get("Conv", 0):
    raise SystemExit("status=failed reason=cpu_conv")
print("status=native_cuda_profile_confirmed")
