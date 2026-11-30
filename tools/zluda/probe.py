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
    p.add_argument("--trace-dir", type=Path, help="Enable ZLUDA driver tracing to this directory")
    p.add_argument("--model", type=Path, help="ONNX image model; default is a synthetic Conv")
    p.add_argument("--size", type=int, default=64, help="Dynamic image height and width")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--conv-algo", choices=("HEURISTIC", "DEFAULT", "EXHAUSTIVE"),
                   default="HEURISTIC", help="cuDNN convolution algorithm selection")
    p.add_argument("--bias-mode", choices=("split", "none", "original", "add-only"), default="split",
                   help="Synthetic Conv bias mode, or isolated broadcast Add")
    p.add_argument("--split-conv-bias", action="store_true",
                   help="For a real model, split top-level 2D Conv constant bias into Add in memory")
    p.add_argument("--compare-cpu", action="store_true",
                   help="Compare real model output to the unmodified model using CPU EP")
    p.add_argument("--image", type=Path, help="Optional RGB image resized to the probe input dimensions (requires Pillow)")
    p.add_argument("--save-output", type=Path, help="Save raw input/output arrays as NPZ; include CPU output if available")
    p.add_argument("--verbose-placement", action="store_true",
                   help="Show ONNX Runtime node assignment diagnostics")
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


def require_zluda(driver, trace=False):
    expected = driver.resolve(strict=True)
    paths = mapped_paths()
    if expected not in paths:
        raise RuntimeError("ZLUDA driver is not mapped: " + str(expected))
    allowed = {expected}
    if trace:
        allowed.add((driver.parent / "trace" / "libcuda.so.1").resolve(strict=True))
    others = [str(p) for p in paths if p.name.startswith("libcuda.so") and p not in allowed]
    if others:
        raise RuntimeError("Conflicting CUDA driver mappings: " + ", ".join(others))
    print("cuda_driver=" + str(expected), flush=True)


def driver_probe(driver, index, trace=False):
    api = ctypes.CDLL("libcuda.so.1")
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
    require_zluda(driver, trace)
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


def synthetic_model(bias_mode):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    shape = [1, 3, "height", "width"]
    weights = (np.eye(3, dtype=np.float32) * 2).reshape(3, 3, 1, 1)
    bias = np.full(3, 0.125, dtype=np.float32)
    conv_inputs = ["input", "weights"] + (["bias"] if bias_mode == "original" else [])
    conv_output = "conv_output" if bias_mode == "split" else "output"
    nodes = [helper.make_node("Conv", conv_inputs, [conv_output], kernel_shape=[1, 1])]
    initializers = [numpy_helper.from_array(weights, "weights")]
    if bias_mode != "none":
        initializers.append(numpy_helper.from_array(
            bias.reshape(1, 3, 1, 1) if bias_mode == "split" else bias, "bias"))
    if bias_mode == "split":
        nodes.append(helper.make_node("Add", [conv_output, "bias"], ["output"]))
    if bias_mode == "add-only":
        nodes = [helper.make_node("Add", ["input", "bias"], ["output"])]
        initializers = [numpy_helper.from_array(bias.reshape(1, 3, 1, 1), "bias")]
    graph = helper.make_graph(
        nodes,
        "zluda_conv_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                             ir_version=8).SerializeToString()



def split_conv_bias(path):
    """Experimental top-level 2D Conv rewrite, preserving original output names."""
    import onnx
    from onnx import helper, numpy_helper
    model = onnx.load(str(path), load_external_data=True)
    graph = model.graph
    initializers = {x.name: x for x in graph.initializer}
    graph_inputs = {x.name for x in graph.input}
    used = {x.name for x in (*graph.input, *graph.output, *graph.value_info, *graph.initializer)}
    used.update(name for node in graph.node for name in (*node.input, *node.output))
    nodes = []
    rewritten = 0

    def fresh(base):
        candidate = base
        i = 0
        while candidate in used:
            i += 1
            candidate = f"{base}_{i}"
        used.add(candidate)
        return candidate

    for node in graph.node:
        if node.op_type != "Conv" or node.domain not in ("", "ai.onnx") or len(node.input) < 3 or not node.input[2]:
            nodes.append(node)
            continue
        weight, bias = (initializers.get(name) for name in node.input[1:3])
        if (weight is None or len(weight.dims) != 4 or bias is None or
                len(bias.dims) != 1 or bias.dims[0] != weight.dims[0] or
                node.input[2] in graph_inputs):
            raise RuntimeError(f"Cannot safely split nonconstant or non-2D Conv bias: {node.name or node.output[0]}")
        original_output = node.output[0]
        conv_output = fresh(original_output + "_zluda_conv")
        bias_name = fresh(node.input[2] + "_zluda_nchw")
        bias_array = numpy_helper.to_array(bias).reshape(1, -1, 1, 1)
        graph.initializer.append(numpy_helper.from_array(bias_array, bias_name))
        conv = onnx.NodeProto()
        conv.CopyFrom(node)
        del conv.input[2:]
        conv.output[0] = conv_output
        nodes.extend([conv, helper.make_node("Add", [conv_output, bias_name], [original_output])])
        rewritten += 1
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    print(f"conv_bias_rewritten={rewritten}", flush=True)
    return model.SerializeToString()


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
    api = driver_probe(driver, args.device, bool(args.trace_dir))
    import numpy as np
    import onnxruntime as ort

    print(f"onnxruntime={ort.__version__} available={ort.get_available_providers()}", flush=True)
    if CUDA not in ort.get_available_providers():
        raise RuntimeError("Install a CUDA-enabled ONNX Runtime build, not the CPU-only package")
    if args.compare_cpu and not args.model:
        raise RuntimeError("--compare-cpu requires --model")
    if args.split_conv_bias and not args.model:
        raise RuntimeError("--split-conv-bias requires --model")
    if args.model:
        path = args.model.resolve(strict=True)
        source = split_conv_bias(path) if args.split_conv_bias else str(path)
    else:
        source = synthetic_model(args.bias_mode)
        print(f"synthetic_bias_mode={args.bias_mode}", flush=True)

    with tempfile.TemporaryDirectory(prefix="mangajanai-zluda-") as tmp:
        options = ort.SessionOptions()
        if args.split_conv_bias or (not args.model and args.bias_mode in ("split", "add-only")):
            # ORT graph fusions may otherwise merge Add back into Conv.
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if args.verbose_placement:
            options.log_severity_level = 0
            options.log_verbosity_level = 1
        else:
            options.log_severity_level = 3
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
        require_zluda(driver, bool(args.trace_dir))
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError("Probe supports models with exactly one image input")
        meta = inputs[0]
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        if meta.type not in dtypes:
            raise RuntimeError(f"Unsupported input dtype: {meta.type}; use fp32/fp16")
        shape = input_shape(meta.shape, args.size)
        if args.image:
            from PIL import Image
            with Image.open(args.image) as image:
                image = image.convert("RGB").resize((shape[3], shape[2]), Image.Resampling.BICUBIC)
                data = (np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
            data = np.ascontiguousarray(data, dtype=dtypes[meta.type])
        else:
            data = np.random.default_rng(0).random(shape, dtype=np.float32).astype(dtypes[meta.type])
        print(f"session_seconds={time.perf_counter()-start:.3f} input={shape} dtype={meta.type}", flush=True)
        first = None
        for run in range(2):
            start = time.perf_counter()
            result = session.run(None, {meta.name: data})
            if not result or any(not isinstance(x, np.ndarray) or not x.size or not np.isfinite(x).all()
                                 for x in result):
                raise RuntimeError("Inference produced empty, nonnumeric or nonfinite output")
            if not args.model:
                np.testing.assert_allclose(result[0], data * (1 if args.bias_mode == "add-only" else 2) + (0 if args.bias_mode == "none" else 0.125),
                                           rtol=1e-5, atol=1e-6)
            print(f"run={run+1} seconds={time.perf_counter()-start:.3f} "
                  f"output={[x.shape for x in result]}", flush=True)
            if first is None:
                first = [x.copy() for x in result]
            else:
                print("repeat_max_abs=" + json.dumps([float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) for a,b in zip(first,result)]), flush=True)
        profile = session.end_profiling()
        events = json.loads(Path(profile).read_text())
        counts = provider_counts(events)
        ops = {}
        cpu_nodes = {}
        for event in events:
            if event.get("cat") != "Node":
                continue
            info = event.get("args", {})
            provider = info.get("provider")
            if not provider:
                continue
            op = info.get("op_name", "unknown")
            group = ops.setdefault(provider, {})
            group[op] = group.get(op, 0) + 1
            if provider == CPU:
                name = event.get("name", "unknown")
                cpu_nodes[name] = op
        print("profile_operators=" + json.dumps(ops, sort_keys=True), flush=True)
        print("profile_cpu_nodes=" + json.dumps(cpu_nodes, sort_keys=True), flush=True)
        print("profile_providers=" + json.dumps(counts, sort_keys=True), flush=True)
        require_zluda(driver, bool(args.trace_dir))
        if not counts.get(CUDA):
            raise RuntimeError("No CUDA node execution recorded in ONNX Runtime profile")
        other = {k: v for k, v in counts.items() if k != CUDA}
        if other and not args.allow_cpu_nodes:
            raise RuntimeError(f"Unexpected non-CUDA node execution: {other}")
        print("status=" + ("mixed_execution" if other else "gpu_probe_passed"), flush=True)
        cpu_result = None
        if args.compare_cpu:
            try:
                ref_options = ort.SessionOptions()
                ref_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                ref_options.log_severity_level = 3
                start = time.perf_counter()
                reference = ort.InferenceSession(str(path), sess_options=ref_options, providers=[CPU])
                reference.disable_fallback()
                cpu_result = reference.run(None, {meta.name: data})
                if len(cpu_result) != len(result):
                    raise RuntimeError("Reference output count differs")
                metrics = []
                for gpu, cpu in zip(result, cpu_result):
                    if gpu.shape != cpu.shape or not np.isfinite(cpu).all():
                        raise RuntimeError("Reference shape mismatch or nonfinite output")
                    diff = gpu.astype(np.float64) - cpu.astype(np.float64)
                    mse = float(np.mean(diff * diff))
                    metrics.append({"shape": list(gpu.shape),
                                    "mae": float(np.mean(np.abs(diff))),
                                    "max_abs": float(np.max(np.abs(diff))),
                                    "rmse": mse ** 0.5,
                                    "psnr_peak_1_db": -10 * float(np.log10(mse)) if mse > 0 else None,
                                    "exact_match": mse == 0})
                print(f"reference_cpu_seconds={time.perf_counter()-start:.3f}", flush=True)
                print("reference_metrics=" + json.dumps(metrics), flush=True)
                print("reference_status=compared", flush=True)
            except Exception as exc:
                cpu_result = None
                print(f"reference_status=failed type={type(exc).__name__} error={exc}", flush=True)
        if args.save_output:
            output_path = args.save_output.resolve()
            arrays = {"input": data, **{f"gpu_{i}": x for i,x in enumerate(result)}}
            if cpu_result is not None:
                arrays.update({f"cpu_{i}": x for i,x in enumerate(cpu_result)})
            with output_path.open("xb") as file:
                np.savez_compressed(file, **arrays)
            print(f"saved_output={output_path}", flush=True)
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
    # Select only the driver tracing shim, leaving cuDNN/cuBLAS on the tested paths.
    if args.trace_dir:
        trace_lib = zluda / "trace" / "libcuda.so.1"
        if not trace_lib.is_file():
            raise RuntimeError(f"Missing ZLUDA driver trace shim: {trace_lib}")
        log_dir = args.trace_dir.resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        env["ZLUDA_CUDA_LIB"] = str(driver)
        env["ZLUDA_LOG_DIR"] = str(log_dir)
        # Put only the CUDA driver shim in a temporary search directory: other trace
        # libraries may load NVIDIA implementations rather than ZLUDA ones.
        with tempfile.TemporaryDirectory(prefix="zluda-trace-loader-") as tmp:
            for name in ("libcuda.so", "libcuda.so.1"):
                Path(tmp, name).symlink_to(trace_lib)
            env["LD_LIBRARY_PATH"] = tmp + ":" + env["LD_LIBRARY_PATH"]
            return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"], env=env)
    # The ELF loader reads LD_LIBRARY_PATH at process startup.
    return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                           env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"status=failed type={type(exc).__name__} error={exc}", file=sys.stderr, flush=True)
        sys.exit(1)
