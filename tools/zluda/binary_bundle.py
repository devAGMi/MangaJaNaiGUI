#!/usr/bin/env python3
"""Local-only binary bundle test. No release publishing or third-party runtime bundling.

A verified SHA256 identifies a trusted artifact, not an untrusted file to run.
Do not publish a developer machine's binaries: ABI, license/source notices and
embedded build paths need separate CI review.
"""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import tempfile

FILES = ("hip_arch", "aji_zluda_smoke", "libaji_zluda.so",
         "libzluda_arch_fix.so", "libzluda_host_fix.so",
         "mangajanai_upscale", "libcublas.so")

def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()

def required(root):
    for p in [root / "app/MangaJaNaiConverterGui",
              root / "app/appstate2.json",
              *(root / "inference" / n for n in FILES)]:
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"missing regular bundle file: {p.name}")

def pack(prefix, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("destination already exists")
    if not (prefix / "app").is_dir():
        raise ValueError("not a bootstrap directory")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "inference").mkdir()
        for p in (prefix / "app").rglob("*"):
            if p.is_symlink() or not (p.is_file() or p.is_dir()):
                raise ValueError(f"unexpected app entry: {p.name}")
        shutil.copytree(prefix / "app", root / "app")
        for n in FILES:
            p = prefix / "inference" / n
            if n == "libcublas.so" and not p.exists():
                # Older validated bootstrap kept this under its pinned build.
                p = prefix / "src/zluda/target/release/libcublas.so"
            if not p.is_file() or p.is_symlink():
                raise ValueError(f"missing regular build output: {n}")
            shutil.copy2(p, root / "inference" / n)
        required(root)
        # Tar contains only app and allowlisted project build outputs, no
        # state, external ROCm, ORT, CUDA wheels, models, logs or Git trees.
        def scrub(info):
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode &= 0o755
            return info
        with tarfile.open(dest, "x:gz") as t:
            for part in ("app", "inference"):
                t.add(root / part, arcname=part, filter=scrub)
    print("bundle_sha256=" + digest(dest))
    print("status=local_bundle_created")

def extract(src, prefix):
    # Prefix is newly created by bootstrap; refuse pre-existing target files.
    for name in ("app", "inference"):
        p = prefix / name
        if p.is_symlink() or not p.is_dir() or any(p.iterdir()):
            raise ValueError("bundle target directories must be empty")
    with tarfile.open(src, "r:gz") as t:
        members = t.getmembers()
        seen = set()
        for m in members:
            p = PurePosixPath(m.name)
            if (p.is_absolute() or ".." in p.parts or "\\" in m.name
                    or not p.parts or p.parts[0] not in ("app", "inference")
                    or m.name != p.as_posix() or p in seen
                    or not (m.isdir() or m.isfile())):
                raise ValueError("unsafe or duplicate archive entry")
            if p.parts[0] == "inference" and len(p.parts) > 1:
                if len(p.parts) != 2 or p.name not in FILES or not m.isfile():
                    raise ValueError("unexpected inference entry")
            if len(p.parts) == 1 and not m.isdir():
                raise ValueError("archive root must be a directory")
            seen.add(p)
        for m in members:
            dest = prefix.joinpath(*PurePosixPath(m.name).parts)
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as inp, dest.open("xb") as out:
                    shutil.copyfileobj(inp, out)
                dest.chmod(m.mode & 0o755)
    required(prefix)
    print("status=local_bundle_extracted")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mode", choices=("pack", "extract"))
p.add_argument("source", type=Path)
p.add_argument("destination", type=Path)
a = p.parse_args()
if a.mode == "pack":
    pack(a.source.resolve(strict=True), a.destination.absolute())
else:
    extract(a.source.resolve(strict=True), a.destination.resolve(strict=True))
