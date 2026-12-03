#!/usr/bin/env python3
"""Apply an explicit Linux ZLUDA CLI experiment to pinned, disposable upstream checkouts."""
import argparse
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("cli", type=Path)
p.add_argument("yosh", type=Path)
a = p.parse_args()
cli, yosh = a.cli.resolve(strict=True), a.yosh.resolve(strict=True)
def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
if git(cli, "rev-parse", "HEAD") != git(cli, "rev-parse", "v0.9.6"):
    p.error("CLI checkout must be v0.9.6")
if git(yosh, "rev-parse", "HEAD") != "1c4e80e5f15548c49da5426da0556a02fda10c03":
    p.error("yosh checkout must be the pinned revision")
for root in (cli, yosh):
    if git(root, "status", "--porcelain"):
        p.error(f"checkout not clean: {root}")
changes = {}
def patch(path, pairs):
    s = path.read_text()
    for old,new in pairs:
        if s.count(old) != 1:
            raise RuntimeError(f"{path}: expected exactly one match: {old!r}")
        s = s.replace(old,new,1)
    changes[path] = s

patch(yosh / "crates/yosh-image/src/aji.rs", [
    ("    TensorRtRtx = 3,\n}", "    TensorRtRtx = 3,\n    Zluda = 5,\n}"),
    ('            Backend::TensorRtRtx => "TensorRT-RTX",', '            Backend::TensorRtRtx => "TensorRT-RTX",\n            Backend::Zluda => "ZLUDA",'),
])
# Keep is_cuda() as the TensorRT-family predicate (not CUDA ABI in general).
patch(cli / "Cargo.toml", [
    ('yosh-image = { git = "https://github.com/the-database/yosh", rev = "1c4e80e5f15548c49da5426da0556a02fda10c03", features = ["aji"] }',
     'yosh-image = { path = '+__import__("json").dumps(str(yosh / "crates/yosh-image"))+', features = ["aji"] }'),
])
# Add true AVIF lossless through statically built libavif + AOM; preserve ravif lossy.
# Insert code into tracked encode.rs so the applied source patch includes it.
avif_module = (Path(__file__).resolve().parent / "avif_lossless.rs").read_text()
# Add the new dependency to the already staged Cargo.toml change.
manifest = cli / "Cargo.toml"
anchor = 'ravif = { version = "0.13.0", default-features = false, features = ["threading"] }'
if changes[manifest].count(anchor) != 1:
    raise RuntimeError("unexpected ravif dependency")
changes[manifest] = changes[manifest].replace(anchor, anchor + '\nlibavif-sys = { version = "=0.17.0", default-features = false, features = ["codec-aom"] }', 1)
patch(cli / "src/encode.rs", [
    ("//! Output encoding: WebP and JPEG XL (lossy or lossless), PNG, JPEG and AVIF,", "//! Output encoding: WebP, JPEG XL and AVIF (lossy or lossless), PNG and JPEG,"),
    ("        Format::Avif => avif(img, quality),", "        Format::Avif if lossless => avif_lossless::encode(img),\n        Format::Avif => avif(img, quality),"),
    ("/// The largest JPEG XL distance libjxl takes", avif_module + "\n/// The largest JPEG XL distance libjxl takes"),
])
patch(cli / "src/config.rs", [
    ("; Lossless webp or jxl (yes or no).", "; Lossless webp, avif or jxl (yes or no)."),
])
patch(cli / "src/upscaler.rs", [
    ("    TensorRtRtx,\n}", "    TensorRtRtx,\n    Zluda,\n}"),
    ("            BackendChoice::TensorRtRtx => &[Backend::TensorRtRtx, Backend::TensorRt],",
     "            BackendChoice::TensorRtRtx => &[Backend::TensorRtRtx, Backend::TensorRt],\n            BackendChoice::Zluda => &[Backend::Zluda],"),
    ('            "tensorrt-rtx" | "trt-rtx" | "trtrtx" => Self::TensorRtRtx,',
     '            "tensorrt-rtx" | "trt-rtx" | "trtrtx" => Self::TensorRtRtx,\n            "zluda" if cfg!(target_os = "linux") => Self::Zluda,'),
    ("(auto, tensorrt, directml, tensorrt-rtx)", "(auto, tensorrt, directml, tensorrt-rtx, zluda)"),
    ("    if backend == Backend::DirectMl {\n        return (devices, Vec::new());",
     "    if matches!(backend, Backend::DirectMl | Backend::Zluda) {\n        return (devices, Vec::new());"),
    ("        let aji = load_aji(aji_dir)?;\n        let trtexec_env", "        let aji = load_aji_choice(aji_dir, choice)?;\n        let trtexec_env"),
    ("    let aji = load_aji(aji_dir)?;\n    let (devices, _) =", "    let aji = if backend == Backend::Zluda { load_aji_choice(aji_dir, BackendChoice::Zluda)? } else { load_aji(aji_dir)? };\n    let (devices, _) ="),
    ("    let aji = match load_aji(aji_dir) {", "    let aji = match load_aji_choice(aji_dir, choice) {"),
    ("    Aji::load(dir)\n}", '    Aji::load(dir)\n}\n\npub fn load_aji_choice(dir: &Path, choice: BackendChoice) -> Result<Aji, String> {\n    if choice == BackendChoice::Zluda {\n        Aji::load_file(&dir.join("libaji_zluda.so"))\n    } else {\n        load_aji(dir)\n    }\n}'),
    ("        if let Tile::Fixed(tw, th) = tile {\n            return Pick { even: self.even_tiles, ..Pick::tile((tw, th)) };\n        }",
     "        if self.backend == Backend::Zluda {\n            return match tile {\n                Tile::Fixed(tw, th) => Pick::tile((tw, th)),\n                Tile::Auto => Pick::tile((256, 256)), // conservative experimental fixed fallback\n            };\n        }\n        if let Tile::Fixed(tw, th) = tile {\n            return Pick { even: self.even_tiles, ..Pick::tile((tw, th)) };\n        }"),
    ("    let model = ctx.load_model(&LoadParams { onnx: path, tile: Some(tile), overlap, async_build: true, even_tiles })?;",
     "    let model = ctx.load_model(&LoadParams { onnx: path, tile: Some(tile), overlap, async_build: backend != Backend::Zluda, even_tiles: even_tiles && backend != Backend::Zluda })?;"),
    ("    if backend == Backend::DirectMl || native_off().is_some() {", "    if matches!(backend, Backend::DirectMl | Backend::Zluda) || native_off().is_some() {"),
    ("        if self.backend != Backend::DirectMl\n", "        if !matches!(self.backend, Backend::DirectMl | Backend::Zluda)\n"),
    ("    pub fn settled(&self, path: &Path, w: u32, h: u32) -> Option<String> {\n", '    pub fn settled(&self, path: &Path, w: u32, h: u32) -> Option<String> {\n        if self.backend == Backend::Zluda { return Some("256 (fixed fallback)".into()); }\n'),
    ("    fn measure(&mut self, path: &Path, model: &Model, tile: Shape) {\n", "    fn measure(&mut self, path: &Path, model: &Model, tile: Shape) {\n        if self.backend == Backend::Zluda { return; } // no per-model accounting yet\n"),
    ("            if !even {\n                self.record_engine", "            if !even && self.backend != Backend::Zluda {\n                self.record_engine"),
])
patch(cli / "src/precision.rs", [
    ("    use Precision::*;\n    if !backend.is_cuda() {", '    use Precision::*;\n    if backend == Backend::Zluda {\n        return (precision == Bf16).then(|| "Experimental ZLUDA backend: use FP16 or FP32 models; BF16 not validated.".into());\n    }\n    if !backend.is_cuda() {'),
])
patch(cli / "src/cli.rs", [
    ("--lossless                lossless webp or jxl", "--lossless                lossless webp, avif or jxl"),
    ("auto (default) | tensorrt | directml | tensorrt-rtx", "auto (default) | tensorrt | directml | tensorrt-rtx | zluda (Linux experimental)"),
    ("        Some(BackendChoice::TensorRtRtx) => Backend::TensorRtRtx,", "        Some(BackendChoice::TensorRtRtx) => Backend::TensorRtRtx,\n        Some(BackendChoice::Zluda) => Backend::Zluda,"),
    ("    let aji = upscaler::load_aji(aji_dir).map_err", "    let aji = upscaler::load_aji_choice(aji_dir, backend).map_err"),
    ("    let aji = upscaler::load_aji(&aji_dir).map_err", "    let aji = upscaler::load_aji_choice(&aji_dir, flags.backend.unwrap_or(BackendChoice::Auto)).map_err"),
    ("    if flags.aji_dir.is_none() && !ensure_runtime(&plan.aji_dir)? {", "    if plan.backend == BackendChoice::Zluda && plan.streams != 1 {\n        return Err(\"experimental ZLUDA requires --streams 1\".into());\n    }\n    if plan.backend != BackendChoice::Zluda && flags.aji_dir.is_none() && !ensure_runtime(&plan.aji_dir)? {"),
])
# Only write after all anchors checked.
for path,s in changes.items():
    path.write_text(s)
    print("patched="+str(path))
print("status=cli_patch_applied")
