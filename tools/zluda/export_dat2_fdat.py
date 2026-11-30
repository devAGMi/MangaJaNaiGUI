#!/usr/bin/env python3
"""Diagnostic ONNX lowering for DAT2 FP32 norms and FDAT non-overlapping and 4x4/stride-2 deconvolutions."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

def rewrite(model, mode):
    g = model.graph
    if model.functions or model.training_info or g.sparse_initializer:
        raise ValueError("unsupported graph structure")
    for n in g.node:
        for a in n.attribute:
            if a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS,
                          onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS):
                raise ValueError("nested graphs or sparse tensors unsupported")
            for t in ([a.t] if a.HasField("t") else []) + list(a.tensors):
                if t.external_data or t.data_location == TensorProto.EXTERNAL:
                    raise ValueError("external tensor unsupported")
    if any(t.external_data or t.data_location == TensorProto.EXTERNAL for t in g.initializer):
        raise ValueError("external initializers unsupported")
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset < 11:
        raise ValueError("opset >=11 required")
    inferred = onnx.shape_inference.infer_shapes(model)
    types = {v.name: v.type.tensor_type.elem_type
             for v in (*inferred.graph.input, *inferred.graph.output, *inferred.graph.value_info)
             if v.type.HasField("tensor_type")}
    init = {t.name: t for t in g.initializer}
    inputs = {v.name for v in g.input}
    used = set(types) | set(init) | {x for n in g.node for x in (*n.input, *n.output, n.name)}
    constants = {n.output[0]: next((a.t for a in n.attribute if a.name == "value" and a.HasField("t")), None)
                 for n in g.node if n.domain in ("", "ai.onnx") and n.op_type == "Constant"
                 and len(n.output) == 1}
    def fresh(s):
        while s in used:
            s += "_"
        used.add(s)
        return s
    def tensor(base, array):
        name = fresh(base)
        g.initializer.append(numpy_helper.from_array(np.asarray(array), name))
        return name
    def static(name):
        if name in inputs:
            raise ValueError(f"overridable constant: {name}")
        t = init.get(name)
        if t is None:
            t = constants.get(name)
        if t is None:
            raise ValueError(f"expected constant tensor: {name}")
        return numpy_helper.to_array(t)
    nodes = []
    counts = Counter()
    def add(op, ins, out, **attrs):
        nodes.append(helper.make_node(op, ins, [out], name=fresh(out + "_node"), **attrs))
    for n in g.node:
        if n.domain not in ("", "ai.onnx"):
            nodes.append(n)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if mode in ("l2", "l2_matmul", "l2_fp32_matmul") and n.op_type == "ReduceL2":
            if len(n.output) != 1 or not 1 <= len(n.input) <= (2 if opset >= 18 else 1):
                raise ValueError(f"invalid L2 arity: {n.name}")
            x, y = n.input[0], n.output[0]
            if set(attrs) - ({"keepdims", "noop_with_empty_axes"} if opset >= 18 else {"axes", "keepdims"}):
                raise ValueError(f"unexpected L2 attributes: {n.name}")
            axes = static(n.input[1]) if opset >= 18 and len(n.input) == 2 and n.input[1] else attrs.get("axes", [])
            axes = np.asarray(axes, dtype=np.int64).reshape(-1)
            if len(axes) != 1:
                raise ValueError(f"single explicit L2 axis required: {n.name}, axes={axes}")
            dtype = types.get(x) or types.get(y)
            allowed_types = (TensorProto.FLOAT, TensorProto.FLOAT16) if mode == "l2_fp32_matmul" else (TensorProto.FLOAT,)
            if dtype not in allowed_types:
                raise ValueError(f"unsupported inferred L2 dtype: {n.name}, dtype={dtype}")
            if types.get(x, dtype) not in (0, dtype) or types.get(y, dtype) not in (0, dtype):
                raise ValueError(f"inconsistent L2 input/output types: {n.name}")
            promote = dtype == TensorProto.FLOAT16
            final_y = y
            if promote:
                final_y = fresh(y + "_zluda_fp32_norm")
            axis = int(axes[0])
            keep = int(attrs.get("keepdims", 1))
            if keep not in (0, 1):
                raise ValueError("invalid keepdims")
            if mode in ("l2_matmul", "l2_fp32_matmul"):
                ranks = {v.name: len(v.type.tensor_type.shape.dim)
                         for v in (*inferred.graph.input, *inferred.graph.output, *inferred.graph.value_info)
                         if v.type.HasField("tensor_type") and v.type.tensor_type.HasField("shape")}
                rank = ranks.get(x)
                if rank is None and y in ranks:
                    rank = ranks[y] + (1-keep)
                if rank is not None and (rank < 1 or not -rank <= axis < rank):
                    raise ValueError(f"invalid L2 axis: {n.name}")
                perm = None
                if axis != -1 and (rank is None or axis != rank-1):
                    if rank is None:
                        raise ValueError(f"L2 rank required for non-last axis: {n.name}, axis={axis}")
                    ax = axis % rank
                    if ax != rank-1:
                        perm = [i for i in range(rank) if i != ax] + [ax]
                base = y + "_zluda_matmul_l2"
                z = x
                if promote:
                    z = fresh(base + "_promoted")
                    add("Cast", [x], z, to=TensorProto.FLOAT)
                if perm is not None:
                    transposed = fresh(base + "_transposed")
                    add("Transpose", [z], transposed, perm=perm)
                    z = transposed
                sq, shape, count, dims, ones, total, root = [fresh(base + s) for s in
                    ("_square", "_shape", "_count", "_dims", "_ones", "_sum", "_root")]
                idx = tensor(base + "_index", np.array([-1], np.int64))
                one_dim = tensor(base + "_one_dim", np.array([1], np.int64))
                one = helper.make_tensor("value", TensorProto.FLOAT, [1], [1.0])
                add("Mul", [z, z], sq)
                add("Shape", [z], shape)
                add("Gather", [shape, idx], count, axis=0)
                add("Concat", [count, one_dim], dims, axis=0)
                add("ConstantOfShape", [dims], ones, value=one)
                add("MatMul", [sq, ones], total)
                add("Sqrt", [total], root if (not keep or perm is not None) else final_y)
                if not keep:
                    if opset >= 13:
                        axes_name = tensor(base + "_squeeze_axes", np.array([-1], np.int64))
                        add("Squeeze", [root, axes_name], final_y)
                    else:
                        add("Squeeze", [root], final_y, axes=[-1])
                elif perm is not None:
                    inv = [perm.index(i) for i in range(rank)]
                    add("Transpose", [root], final_y, perm=inv)
                if promote:
                    add("Cast", [final_y], y, to=TensorProto.FLOAT16)
                    counts["FP16_promoted"] += 1
                counts["ReduceL2"] += 1
                continue
            base = y + "_zluda_mean_l2"
            sq, mean, shape, count, count_fp, total = [fresh(base + s) for s in
                ("_square", "_mean", "_shape", "_count", "_count_fp32", "_total")]
            # A scalar index gives a scalar count that broadcasts over both
            # keepdims=0 and keepdims=1 outputs.
            idx = tensor(base + "_index", np.array(axis, dtype=np.int64))
            add("Mul", [x, x], sq)
            if opset >= 18:
                ax = tensor(base + "_axes", axes)
                add("ReduceMean", [sq, ax], mean, keepdims=keep)
            else:
                add("ReduceMean", [sq], mean, axes=[axis], keepdims=keep)
            add("Shape", [x], shape)
            add("Gather", [shape, idx], count, axis=0)
            add("Cast", [count], count_fp, to=TensorProto.FLOAT)
            add("Mul", [mean, count_fp], total)
            add("Sqrt", [total], y)
            counts["ReduceL2"] += 1
        elif mode == "convtranspose" and n.op_type == "ConvTranspose":
            if len(n.output) != 1 or len(n.input) not in (2, 3):
                raise ValueError(f"invalid ConvTranspose arity: {n.name}")
            x, y = n.input[0], n.output[0]
            if n.input[1] not in init or n.input[1] in inputs:
                raise ValueError(f"nonconstant ConvTranspose weight: {n.name}")
            w = static(n.input[1])
            print(f"ConvTranspose {n.name}: weight={w.shape} dtype={w.dtype} attrs={attrs}", flush=True)
            allowed = {"auto_pad", "dilations", "group", "kernel_shape", "output_padding", "pads", "strides"}
            if set(attrs) - allowed or w.ndim != 4 or w.dtype not in (np.float16, np.float32):
                raise ValueError(f"unsupported ConvTranspose schema: {n.name}")
            cin, cout, kh, kw = w.shape
            stride = list(attrs.get("strides", [1, 1]))
            pads = list(attrs.get("pads", [0, 0, 0, 0]))
            if not (kh == kw and kh >= 2 and cin > 0 and cout > 0
                    and list(attrs.get("kernel_shape", [kh, kw])) == [kh, kw]
                    and list(attrs.get("dilations", [1, 1])) == [1, 1]
                    and list(attrs.get("output_padding", [0, 0])) == [0, 0]
                    and attrs.get("auto_pad", b"NOTSET") in (b"NOTSET", b"VALID")
                    and attrs.get("group", 1) == 1):
                raise ValueError(f"unsupported ConvTranspose parameters: {n.name}")
            base = y + "_zluda_subpixel"
            if stride == [kh, kw] and pads == [0, 0, 0, 0]:
                # IOHW -> O,H,W,I -> (O*H*W),I,1,1, channel-major CRD.
                block = kh
                weights = w.transpose(1, 2, 3, 0).reshape(cout * block**2, cin, 1, 1)
                conv_attrs = {"kernel_shape": [1, 1]}
            elif (kh == 4 and stride == [2, 2] and pads == [1, 1, 1, 1]
                  and attrs.get("auto_pad", b"NOTSET") == b"NOTSET"):
                # Output y[2*i+r,2*j+s] uses source x[i+a,j+b]
                # and IOHW weight index (r+1-2*a,s+1-2*b).
                # Encode four spatial phases in a common 3x3 cross-correlation.
                # Out-of-range taps are exactly zero, and padding is symmetric.
                block = 2
                weights = np.zeros((cout * 4, cin, 3, 3), dtype=w.dtype)
                for r in range(2):
                    for s in range(2):
                        for j in range(3):
                            for k in range(3):
                                u, v = r + 1 - 2*(j-1), s + 1 - 2*(k-1)
                                if 0 <= u < 4 and 0 <= v < 4:
                                    weights[r*2+s::4, :, j, k] = w[:, :, u, v].T
                conv_attrs = {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}
            else:
                raise ValueError(f"unsupported ConvTranspose overlap/padding: {n.name}")
            wi = tensor(base + "_weight", np.ascontiguousarray(weights))
            expanded = fresh(base + "_expanded")
            add("Conv", [x, wi], expanded, **conv_attrs)
            has_bias = len(n.input) == 3 and bool(n.input[2])
            shuffled = fresh(base + "_shuffled") if has_bias else y
            add("DepthToSpace", [expanded], shuffled, blocksize=block, mode="CRD")
            if has_bias:
                b = static(n.input[2])
                if b.shape != (cout,) or b.dtype != w.dtype:
                    raise ValueError(f"invalid ConvTranspose bias: {n.name}")
                bi = tensor(base + "_bias", b.reshape(1, cout, 1, 1))
                add("Add", [shuffled, bi], y)
            counts["ConvTranspose"] += 1
        else:
            nodes.append(n)
    if not counts:
        raise ValueError(f"no matching nodes for {mode}")
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    return counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["l2", "l2_matmul", "l2_fp32_matmul", "convtranspose"])
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    if a.destination.exists() or a.source.resolve() == a.destination.resolve():
        p.error("destination must be a new file")
    m = onnx.load(a.source, load_external_data=False)
    counts = rewrite(m, a.mode)
    with a.destination.open("xb") as f:
        f.write(m.SerializeToString())
    print(f"rewritten={dict(counts)} exported={a.destination}")

if __name__ == "__main__":
    main()
