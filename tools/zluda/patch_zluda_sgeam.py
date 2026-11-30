#!/usr/bin/env python3
"""Add cublasSgeam forwarding to rocBLAS in a clean ZLUDA v7-preview.21 checkout."""
import argparse
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
a = p.parse_args()
root = a.source.resolve(strict=True)
def git(*args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
if git("rev-parse", "HEAD") != git("rev-parse", "v7-preview.21^{commit}"):
    p.error("expected ZLUDA v7-preview.21 checkout")
if git("status", "--porcelain"):
    p.error("source checkout must be clean")
lib = root / "zluda_blas/src/lib.rs"
impl = root / "zluda_blas/src/impl.rs"
s, t = lib.read_text(), impl.read_text()
def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("unexpected source: " + repr(old))
    return text.replace(old, new, 1)
s = replace(s, "            cublasSgemm_v2,\n", "            cublasSgemm_v2,\n            cublasSgeam,\n")
s = replace(s, "            rocblas_sgemm,\n", "            rocblas_sgemm,\n            rocblas_sgeam,\n")
t = replace(t, "pub(crate) fn destroy_v2(", """// Matrix addition / transpose; preserve the existing handle's stream and pointer mode.
pub(crate) unsafe fn sgeam(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    beta: *const f32,
    b: *const f32,
    ldb: ::core::ffi::c_int,
    c: *mut f32,
    ldc: ::core::ffi::c_int,
) -> rocblas_status {
    rocblas()?.rocblas_sgeam(
        handle.rocm_handle, transa, transb, m, n,
        alpha, a, lda, beta, b, ldb, c, ldc,
    )
}

pub(crate) fn destroy_v2(""")
lib.write_text(s)
impl.write_text(t)
print("status=zluda_sgeam_patch_applied")
