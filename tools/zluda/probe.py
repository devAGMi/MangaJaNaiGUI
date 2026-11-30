#!/usr/bin/env python3
"""Isolated Linux ZLUDA/ONNX Runtime compatibility probe; not the GUI backend."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zluda-dir", required=True, type=Path)
    p.add_argument("--runtime-dir", action="append", default=[], type=Path,
                   help="Additional compatible ROCm/CUDA library directory (repeatable)")
    p.add_argument("--audit-library", type=Path, help="Optional ZLUDA LD_AUDIT library")
    p.add_argument("--model", type=Path, help="ONNX image model; default is a synthetic Conv")
    p.add_argument("--size", type=int, default=64, help="Dynamic image height and width")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--conv-algo", choices=("HEURISTIC", "DEFAULT", "EXHAUSTIVE"),
                   default="HEURISTIC", help="cuDNN convolution algorithm selection")
    p.add_argument("--allow-cpu-nodes", action="store_true",
                   help="Explicit diagnostic mode: report mixed GPU/CPU execution")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def mapped_paths():
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.add(Path(fields[5]).resolve())
    return paths


def require_zluda(driver):
    expected = driver.resolve(strict=True)
    paths = mapped_paths()
    if expected not in paths:
        raise RuntimeError("ZLUDA driver is not mapped: " + str(expected))
    others = [str(p) for p in paths if p.name.startswith("libcuda.so") and p != expected]
    if others:
        raise RuntimeError("Conflicting CUDA driver mappings: " + ", ".join(others))
    print("cuda_driver=" + str(expected), flush=True)


def driver_probe(driver, index):
    api = ctypes.CDLL("libcuda.so.1")
    require_zluda(driver)
    for name, types in [
        ("cuInit", [ctypes.c_uint]),
        ("cuDeviceGetCount", [ctypes.POINTER(ctypes.c_int)]),
        ("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
        ("cuDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]),
    ]:
        fn = getattr(api, name)
        fn.argtypes = types
        fn.restype = ctypes.c_int

    def check(name, *args):
        code = getattr(api, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed: CUDA status {code}")

    check("cuInit", 0)
    count = ctypes.c_int()
    check("cuDeviceGetCount", ctypes.byref(count))
    if not 0 <= index < count.value:
        raise RuntimeError(f"CUDA device {index} not available; count={count.value}")
    device = ctypes.c_int()
    check("cuDeviceGet", ctypes.byref(device), index)
    name = ctypes.create_string_buffer(256)
    check("cuDeviceGetName", name, len(name), device)
    print(f"cuda_devices={count.value} device={name.value.decode(errors='replace')}", flush=True)
    return api


def synthetic_model():
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    shape = [1, 3, "height", "width"]
    weights = (np.eye(3, dtype=np.float32) * 2).reshape(3, 3, 1, 1)
    bias = np.full(3, 0.125, dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "weights", "bias"], ["output"],
                          kernel_shape=[1, 1])],
        "zluda_conv_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                             ir_version=8).SerializeToString()


def input_shape(shape, size):
    if len(shape) != 4:
        raise RuntimeError(f"Expected one NCHW image input; got {shape}")
    result = tuple(v if isinstance(v, int) and v > 0 else d
                   for v, d in zip(shape, (1, 3, size, size)))
    if result[0] != 1 or result[1] != 3:
        raise RuntimeError(f"Expected batch=1 and RGB channels=3; got {result}")
    return result


def provider_counts(events):
    counts = {}
    for event in events:
        if event.get("cat") != "Node":
            continue
        provider = event.get("args", {}).get("provider")
        if provider:
            counts[provider] = counts.get(provider, 0) + 1
    return counts


def worker(args):
    driver = args.zluda_dir / "libcuda.so.1"
    # Keep the handle alive until the ORT session has completed.
    api = driver_probe(driver, args.device)
    import numpy as np
    import onnxruntime as ort

    print(f"onnxruntime={ort.__version__} available={ort.get_available_providers()}", flush=True)
    if CUDA not in ort.get_available_providers():
        raise RuntimeError("Install a CUDA-enabled ONNX Runtime build, not the CPU-only package")
    source = str(args.model.resolve(strict=True)) if args.model else synthetic_model()

    with tempfile.TemporaryDirectory(prefix="mangajanai-zluda-") as tmp:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / "profile")
        if not args.allow_cpu_nodes:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        print(f"conv_algo_search={args.conv_algo}", flush=True)
        providers = [(CUDA, {"device_id": str(args.device), "cudnn_conv_algo_search": args.conv_algo})]
        if args.allow_cpu_nodes:
            providers.append(CPU)
        start = time.perf_counter()
        session = ort.InferenceSession(source, sess_options=options, providers=providers)
        session.disable_fallback()
        if CUDA not in session.get_providers():
            raise RuntimeError("CUDA provider failed to initialize (CPU fallback rejected)")
        require_zluda(driver)
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError("Probe supports models with exactly one image input")
        meta = inputs[0]
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        if meta.type not in dtypes:
            raise RuntimeError(f"Unsupported input dtype: {meta.type}; use fp32/fp16")
        shape = input_shape(meta.shape, args.size)
        data = np.random.default_rng(0).random(shape, dtype=np.float32).astype(dtypes[meta.type])
        print(f"session_seconds={time.perf_counter()-start:.3f} input={shape} dtype={meta.type}", flush=True)
        for run in range(2):
            start = time.perf_counter()
            result = session.run(None, {meta.name: data})
            if not result or any(not isinstance(x, np.ndarray) or not x.size or not np.isfinite(x).all()
                                 for x in result):
                raise RuntimeError("Inference produced empty, nonnumeric or nonfinite output")
            if not args.model:
                np.testing.assert_allclose(result[0], data * 2 + 0.125, rtol=1e-5, atol=1e-6)
            print(f"run={run+1} seconds={time.perf_counter()-start:.3f} "
                  f"output={[x.shape for x in result]}", flush=True)
        profile = session.end_profiling()
        counts = provider_counts(json.loads(Path(profile).read_text()))
        print("profile_providers=" + json.dumps(counts, sort_keys=True), flush=True)
        require_zluda(driver)
        if not counts.get(CUDA):
            raise RuntimeError("No CUDA node execution recorded in ONNX Runtime profile")
        other = {k: v for k, v in counts.items() if k != CUDA}
        if other and not args.allow_cpu_nodes:
            raise RuntimeError(f"Unexpected non-CUDA node execution: {other}")
        print("status=" + ("mixed_execution" if other else "gpu_probe_passed"), flush=True)
    return 0


def main():
    args = arguments()
    if sys.platform != "linux":
        raise RuntimeError("This probe is Linux-only")
    if args.size < 1 or args.device < 0:
        raise RuntimeError("Size must be positive and device nonnegative")
    if args.worker:
        return worker(args)
    zluda = args.zluda_dir.resolve(strict=True)
    driver = zluda / "libcuda.so.1"
    if not driver.is_file():
        raise RuntimeError(f"Missing {driver}; supply the extracted Linux ZLUDA directory")
    dirs = [zluda, *(p.resolve(strict=True) for p in args.runtime_dir)]
    if any(not p.is_dir() or ":" in str(p) for p in dirs):
        raise RuntimeError("Library directories must exist and cannot contain ':'")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join([*(str(p) for p in dirs),
                                      *(p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p)])
    if args.audit_library:
        audit = args.audit_library.resolve(strict=True)
        if not audit.is_file():
            raise RuntimeError("LD_AUDIT library is not a file")
        env["LD_AUDIT"] = str(audit) + (":" + env["LD_AUDIT"] if env.get("LD_AUDIT") else "")
    # The ELF loader reads LD_LIBRARY_PATH at process startup.
    return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                           env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"status=failed type={type(exc).__name__} error={exc}", file=sys.stderr, flush=True)
        sys.exit(1)
