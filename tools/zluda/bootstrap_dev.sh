#!/usr/bin/env bash
# Experimental source bootstrap: validated gfx1010 and opt-in gfx1200.
# Does not install drivers, change system configuration or publish a release.
set -euo pipefail
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
usage() {
    echo "Usage: bash tools/zluda/bootstrap_dev.sh --prefix NEW_DIR [--gpu-arch gfx1010|gfx1200] [--rocm DIR | --rocm-archive FILE] [--models-dir DIR] [--ort-sdk DIR] [--register-desktop]"
    echo "Without --models-dir, download the original FP16/FP32 model packs."
    echo "Default gfx1010: download and verify the pinned ROCm 7.13.0 gfx101X-dgpu archive."
    echo "Experimental gfx1200: use a trusted ROCm 7.13.0 gfx120X SDK (--rocm DIR) or supply its independently verified --rocm-sha256 HASH (optionally --rocm-archive FILE)."
    echo "gfx1200 requires exactly one visible HIP device; mixed-GPU systems must select it before installation."
    echo "Requires Linux x86_64, .NET SDK 10, Rust, C++ and Python for source builds."
    echo "  --build-only: compile without GPU checks or models; intended for a CI builder."
    echo "  --bundle FILE --bundle-sha256 HASH: install prebuilt project binaries; no compiler or .NET SDK."
    echo "  The official ORT 1.19.2 GPU package is SHA-256 pinned; --ort-sdk can reuse an existing SDK."
}
# Digest of the official package downloaded and signature-verified in the hardware test.
readonly ort_pin="005c253fbf49950fd5d72786b574bb9be9e91e96922942dcd27366bbef059418"
readonly gfx1010_rocm_pin="0cb099ec837e1206d710467674a254b07119c72fec765a5316d3703161c7bfe1"
gpu_arch=gfx1010
rocm="" prefix="" models="" ort="" rocm_sha="" rocm_archive="" desktop=0
build_only=0 bundle="" bundle_sha="" ort_sha=""
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --register-desktop) desktop=1; shift;;
        --build-only) build_only=1; shift;;
        --gpu-arch|--rocm|--prefix|--models-dir|--ort-sdk|--rocm-sha256|--rocm-archive|--bundle|--bundle-sha256|--ort-sha256)
            (($# >= 2)) || die "missing value for $1"
            case "$1" in
                --gpu-arch) gpu_arch="$2";;
                --rocm) rocm="$2";;
                --prefix) prefix="$2";;
                --models-dir) models="$2";;
                --ort-sdk) ort="$2";;
                --rocm-sha256) rocm_sha="$2";;
                --rocm-archive) rocm_archive="$2";;
                --bundle) bundle="$2";;
                --bundle-sha256) bundle_sha="$2";;
                --ort-sha256) ort_sha="$2";;
            esac
            shift 2;;
        *) die "unknown option: $1";;
    esac
done
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || die "Linux x86_64 required"
[[ -n "$prefix" ]] || { usage; exit 2; }
case "$gpu_arch" in
    gfx1010) archive_name=therock-dist-linux-gfx101X-dgpu-7.13.0.tar.gz; rocm_pin="$gfx1010_rocm_pin";;
    gfx1200)
        archive_name=therock-dist-linux-gfx120X-all-7.13.0.tar.gz
        rocm_pin="" # No independently verified project pin yet.
        [[ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ]] || die "unset HSA_OVERRIDE_GFX_VERSION for the RDNA4 test"
        ;;
    *) die "unsupported GPU profile: $gpu_arch";;
esac
if [[ -n "$rocm" ]]; then
    [[ -z "$rocm_sha" && -z "$rocm_archive" ]] || die "choose existing ROCm SDK or archive, not both"
else
    if [[ -n "$rocm_pin" ]]; then
        if [[ -n "$rocm_sha" ]]; then
            [[ "${rocm_sha,,}" == "$rocm_pin" ]] || die "ROCm digest differs from the validated archive pin"
        fi
        rocm_sha="$rocm_pin"
    else
        [[ "$rocm_sha" =~ ^[0-9a-fA-F]{64}$ ]] || die "gfx1200 requires --rocm DIR or an independently verified --rocm-sha256 HASH"
        rocm_sha="${rocm_sha,,}"
    fi
    if [[ -n "$rocm_archive" ]]; then
        rocm_archive="$(realpath -e "$rocm_archive")"
        [[ -f "$rocm_archive" ]] || die "ROCm archive must be a regular file"
        printf '%s  %s\n' "$rocm_sha" "$rocm_archive" | sha256sum -c --status || die "local ROCm archive checksum mismatch"
    fi
fi
if ((build_only)); then
    [[ -z "$bundle" && -z "$models" && "$desktop" == 0 ]] || die "--build-only is incompatible with bundle, models or desktop registration"
fi
if [[ -n "$bundle" ]]; then
    [[ "$bundle_sha" =~ ^[0-9a-fA-F]{64}$ ]] || die "trusted bundle SHA-256 required"
    bundle="$(realpath -e "$bundle")"
    [[ -f "$bundle" ]] || die "bundle must be a regular file"
    bundle_sha="${bundle_sha,,}"
    printf '%s  %s\n' "$bundle_sha" "$bundle" | sha256sum -c --status || die "bundle checksum mismatch"
else
    [[ -z "$bundle_sha" ]] || die "--bundle-sha256 requires --bundle"
    for tool in git cargo rustc cc g++ protoc pkg-config dotnet cmake nasm; do
        command -v "$tool" >/dev/null || die "missing build tool: $tool"
    done
    dotnet --list-sdks | grep -q '^10\.' || die ".NET SDK 10 required"
    pkg-config --exists protobuf || die "protobuf development package required"
fi
if [[ -n "$ort_sha" ]]; then
    [[ -z "$ort" && "${ort_sha,,}" == "$ort_pin" ]] || die "ORT digest differs from the fixed package pin or --ort-sdk was supplied"
fi
ort_sha="$ort_pin"
for tool in curl sha256sum tar unzip python3 realpath; do
    command -v "$tool" >/dev/null || die "missing tool: $tool"
done
if [[ -n "$rocm" ]]; then
    rocm="$(realpath -e "$rocm")"
    [[ -x "$rocm/bin/hipcc" && -d "$rocm/lib" ]] || die "invalid ROCm SDK directory"
fi
if ((!build_only)); then
    [[ -r /dev/kfd && -w /dev/kfd ]] || die "no read/write access to /dev/kfd"
fi
[[ ! -e "$prefix" && ! -L "$prefix" ]] || die "prefix must not exist (existing install is never overwritten)"
prefix="$(realpath -m "$prefix")"
[[ "$prefix" != *:* && "$rocm" != *:* ]] || die "colon in loader paths is unsupported"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ -n "$models" ]]; then models="$(realpath -e "$models")"; [[ -d "$models" ]] || die "models directory required"; fi
if [[ -n "$ort" ]]; then ort="$(realpath -e "$ort")"; fi
if [[ -z "$models" && "$build_only" == 0 ]]; then
    if command -v 7zz >/dev/null; then seven=7zz
    elif command -v 7z >/dev/null; then seven=7z
    else die "7zz or 7z required for model downloads"; fi
fi
umask 077
mkdir -p "$(dirname "$prefix")"
mkdir "$prefix"
mkdir -p "$prefix"/{src,runtime,inference,state/models,app,logs}
trap 'echo "Bootstrap failed; incomplete directory retained: $prefix" >&2' ERR
# Do not inherit experimental loader injections into compilers or GUI.
unset LD_PRELOAD LD_LIBRARY_PATH
cache="${XDG_CACHE_HOME:-$HOME/.cache}/mangajanai-zluda/downloads"
mkdir -p "$cache"
download() {
    local url="$1" target="$2" sha="${3:-}" tmp
    if [[ -n "$sha" && -f "$target" ]] && printf '%s  %s\n' "$sha" "$target" | sha256sum -c --status; then return; fi
    tmp="$(mktemp "$cache/download.XXXXXXXX")"
    curl --fail --location --proto '=https' --proto-redir '=https' --retry 3 -o "$tmp" "$url" || { rm -f "$tmp"; return 1; }
    if [[ -n "$sha" ]]; then
        printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c --status || { rm -f "$tmp"; die "checksum mismatch: $url"; }
    fi
    mv -f "$tmp" "$target"
}
checkout() {
    local url="$1" dest="$2" revision="$3" expected="$4"
    git init -q "$dest"
    git -C "$dest" remote add origin "$url"
    git -C "$dest" fetch --depth 1 origin "$revision"
    git -C "$dest" checkout --detach FETCH_HEAD
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$expected" ]] || die "unexpected revision: $url"
    if [[ "$revision" == refs/tags/* ]]; then
        git -C "$dest" tag "${revision#refs/tags/}" "$expected"
    fi
    git -C "$dest" submodule update --init --recursive
}
if [[ -z "$rocm" ]]; then
    echo "[0/7] Download and extract ROCm 7.13.0 ($gpu_arch: $archive_name)"
    if [[ -n "$rocm_archive" ]]; then
        archive="$rocm_archive"
        echo "Using verified local ROCm archive"
    else
        archive="$cache/$archive_name"
        download "https://repo.amd.com/rocm/tarball/$archive_name" "$archive" "$rocm_sha"
    fi
    printf '%s  %s\n' "$rocm_sha" "$archive" | sha256sum -c --status || die "ROCm archive checksum mismatch"
    mkdir "$prefix/runtime/rocm"
    tar --no-same-owner --no-same-permissions -xzf "$archive" -C "$prefix/runtime/rocm"
    # Support both the flat and single-root archive layouts. Do not choose
    # arbitrarily between multiple SDKs.
    mapfile -d '' hipccs < <(find "$prefix/runtime/rocm" -name hipcc -path '*/bin/hipcc' -print0)
    candidates=()
    for hipcc in "${hipccs[@]}"; do
        sdk="$(dirname "$(dirname "$hipcc")")"
        [[ -x "$hipcc" && -d "$sdk/lib" ]] && candidates+=("$sdk")
    done
    [[ "${#candidates[@]}" == 1 ]] || die "unexpected ROCm SDK archive layout"
    rocm="${candidates[0]}"
    printf '%s  %s\n' "$rocm_sha" "$archive_name" > "$prefix/logs/rocm-sha256.txt"
fi
export ROCM_PATH="$rocm" HIP_PATH="$rocm"
export PATH="$rocm/bin:$PATH"
printf "gpu_arch=%s\nrocm_sdk=%s\n" "$gpu_arch" "$rocm" > "$prefix/logs/gpu-profile.txt"
echo "[1/7] Prepare build or verify binary bundle ($gpu_arch)"
if [[ -z "$bundle" ]]; then
    "$rocm/bin/hipcc" --offload-arch="$gpu_arch" "$repo/tools/zluda/hip_arch.cpp" -o "$prefix/inference/hip_arch"
else
    python3 "$repo/tools/zluda/binary_bundle.py" extract "$bundle" "$prefix"
fi
if ((!build_only)); then
    env LD_LIBRARY_PATH="$rocm/lib" "$prefix/inference/hip_arch" | tee "$prefix/logs/hip-devices.tsv"
    awk -F '\t' -v arch="$gpu_arch" '$2==arch || index($2, arch ":")==1 {found=1} END{exit !found}' "$prefix/logs/hip-devices.tsv" ||
        die "no visible HIP device matches $gpu_arch"
    if [[ "$gpu_arch" == gfx1200 ]]; then
        [[ "$(wc -l < "$prefix/logs/hip-devices.tsv")" == 1 ]] || die "gfx1200 test requires exactly one visible HIP GPU; select it with ROCR_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES"
        echo "WARNING: gfx1200 is experimental; successful installation is not full model validation."
    fi
fi
echo "[2/7] Fetch pinned sources and ZLUDA binary"
if [[ -z "$bundle" ]]; then
checkout https://github.com/vosen/ZLUDA.git "$prefix/src/zluda" refs/tags/v7-preview.21 eb89ae3b23b2abaf8480e496fdd5d51f0651d330
checkout https://github.com/the-database/animejanai-inference.git "$prefix/src/aji" refs/tags/v0.33.0 5d2aa649052439d988306e0d94e768cfe5fbc116
checkout https://github.com/the-database/MangaJaNaiCLI.git "$prefix/src/cli" refs/tags/v0.9.6 a41ee4fe0b9641e69faebc58940134a3fc624e68
checkout https://github.com/the-database/yosh.git "$prefix/src/yosh" 1c4e80e5f15548c49da5426da0556a02fda10c03 1c4e80e5f15548c49da5426da0556a02fda10c03
checkout https://github.com/onnx/onnx.git "$prefix/src/onnx" refs/tags/v1.16.2 3bf92c03a9f27eba3bda1e5b9e63ea20ec213557
fi
asset="$cache/zluda-linux-eb89ae3b.tar.gz"
download https://github.com/vosen/ZLUDA/releases/download/v7-preview.21/zluda-linux-eb89ae3b.tar.gz "$asset" b02fb8fc0a97b8a0c77aa93cba89fe2ffefc32ba59021bcb07529128955a8a54
mkdir "$prefix/runtime/zluda-extracted"
tar -xzf "$asset" -C "$prefix/runtime/zluda-extracted"
mapfile -d '' drivers < <(find "$prefix/runtime/zluda-extracted" -name libnvcuda.so -print0)
[[ "${#drivers[@]}" == 1 ]] || die "unexpected ZLUDA archive layout"
zluda="$(dirname "${drivers[0]}")"
# Only local SONAME links in this private runtime.
[[ -e "$zluda/libcuda.so.1" ]] || ln -s libnvcuda.so "$zluda/libcuda.so.1"
echo "[3/7] Prepare patched ZLUDA BLAS and shims"
if [[ -z "$bundle" ]]; then
python3 "$repo/tools/zluda/patch_zluda_sgeam.py" "$prefix/src/zluda"
(cd "$prefix/src/zluda"; RUSTFLAGS="-L native=$rocm/lib" cargo build --release --locked -p zluda_blas)
"$rocm/bin/hipcc" --offload-arch="$gpu_arch" -shared -fPIC -O2 "$repo/tools/zluda/zluda_arch_fix.cpp" -o "$prefix/inference/libzluda_arch_fix.so" -ldl
cc -shared -fPIC -O2 "$repo/tools/zluda/host_callback_fix.c" -o "$prefix/inference/libzluda_host_fix.so" -ldl
cp "$prefix/src/zluda/target/release/libcublas.so" "$prefix/inference/libcublas.so"
fi
cp "$prefix/inference/libcublas.so" "$zluda/libcublas.so.new"
mv -Tf "$zluda/libcublas.so.new" "$zluda/libcublas.so"
for major in 11 12 13; do ln -sfn libcublas.so "$zluda/libcublas.so.$major"; done
echo "[4/7] ONNX Runtime and CUDA runtime dependencies"
if [[ -z "$ort" ]]; then
    nupkg="$cache/microsoft.ml.onnxruntime.gpu.linux.1.19.2.nupkg"
    download https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.19.2/microsoft.ml.onnxruntime.gpu.linux.1.19.2.nupkg "$nupkg" "$ort_sha"
    if [[ -z "$bundle" ]]; then dotnet nuget verify --all "$nupkg"; fi
    ort="$prefix/runtime/ort"
    unzip -q "$nupkg" -d "$ort"
else
    # Copy only, never modify caller's known-good SDK.
    cp -a "$ort" "$prefix/runtime/ort"
    ort="$prefix/runtime/ort"
fi
export ORT_INCLUDE="$ort/buildTransitive/native/include" ORT_LIB="$ort/runtimes/linux-x64/native"
[[ -f "$ORT_INCLUDE/onnxruntime_cxx_api.h" && -f "$ORT_LIB/libonnxruntime.so" && -f "$ORT_LIB/libonnxruntime_providers_cuda.so" ]] || die "ORT GPU SDK layout mismatch"
chmod u+rx "$ORT_LIB"/lib*.so*
[[ -e "$ORT_LIB/libonnxruntime.so.1" ]] || ln -s libonnxruntime.so "$ORT_LIB/libonnxruntime.so.1"
python3 -m venv "$prefix/runtime/cuda-venv"
py="$prefix/runtime/cuda-venv/bin/python"
"$py" -m pip --isolated install --only-binary=:all: --no-deps --require-hashes --index-url https://pypi.org/simple \
    -r "$repo/tools/zluda/cuda-linux-x64.lock"
cuda="$("$py" -c 'import nvidia.cuda_runtime, nvidia.curand, nvidia.cuda_nvrtc; print(":".join(list(m.__path__)[0]+"/lib" for m in (nvidia.cuda_runtime,nvidia.curand,nvidia.cuda_nvrtc)))')"
libs="$zluda:$rocm/lib:$cuda:$ORT_LIB"
export AJI_SRC="$prefix/src/aji" AJI_BUILD_DIR="$prefix/inference"
echo "[5/7] Prepare native backend, CLI and self-contained GUI"
if [[ -z "$bundle" ]]; then
bash "$repo/tools/zluda/build_native.sh" "$prefix/src/onnx/onnx/onnx.proto"
python3 "$repo/tools/zluda/patch_cli.py" "$prefix/src/cli" "$prefix/src/yosh"
# Path and codec dependency patches change Cargo.lock; first resolution is unlocked.
# JXL is vendored; libavif-sys uses the AOM codec, not system libavif.
(cd "$prefix/src/cli"; cargo build --release --no-default-features --features jxl --bin mangajanai_upscale)
if ((build_only)); then
    (cd "$prefix/src/cli"; cargo test --release --locked --no-default-features --features jxl --lib encode::)
    echo "status=encoder_tests_passed"
fi
cp "$prefix/src/cli/target/release/mangajanai_upscale" "$prefix/inference/"
dotnet publish "$repo/MangaJaNaiConverterGui/MangaJaNaiConverterGui.csproj" -c Release -r linux-x64 --self-contained true -o "$prefix/app"
fi
if ((build_only)); then
    echo "status=bootstrap_build_only_passed"
    echo "No GPU inference tested. Use binary_bundle.py pack to create a local test artifact."
    exit 0
fi
echo "[6/7] Models"
if [[ -n "$models" ]]; then
    while IFS= read -r -d '' f; do ln -s "$f" "$prefix/state/models/$(basename "$f")"; done < <(find -L "$models" -maxdepth 1 -type f -name '*.onnx' -print0)
else
    model_pack() {
        local version="$1" name="$2" hash="$3" unpack
        download "https://github.com/the-database/MangaJaNai/releases/download/$version/$name" "$cache/$name" "$hash"
        unpack="$(mktemp -d "$prefix/runtime/models.XXXXXXXX")"
        "$seven" x -y "-o$unpack" "$cache/$name"
        while IFS= read -r -d '' f; do
            local dst="$prefix/state/models/$(basename "$f")"
            [[ ! -e "$dst" ]] || die "duplicate model: $(basename "$f")"
            mv "$f" "$dst"
        done < <(find "$unpack" -type f -name '*.onnx' -print0)
    }
    model_pack 1.0.0 MangaJaNai_V1_ONNX_fp16.7z 2c3809d712e3e96d107e2a59802186c284fac49d91a211435c8c896432ba27ab
    model_pack 3.0.0 IllustrationJaNai_V3_ONNX_fp16.7z bd7db0632b37b95b06410e99f95347980010b2ccc54730e2d68501f25bae898c
    model_pack 3.0.0 IllustrationJaNai_V3_ONNX_fp32.7z 8b38bfdc95f194fb18eaa51d7ca869839ebbb1c29bed1e7a943a65b372d090ac
fi
echo "[7/7] Hardware inference and launcher"
preload="$prefix/inference/libzluda_arch_fix.so:$prefix/inference/libzluda_host_fix.so"
env LD_PRELOAD="$preload" LD_LIBRARY_PATH="$libs" AJI_ZLUDA_DEBUG=0 \
    "$prefix/inference/mangajanai_upscale" --list-devices --backend zluda --aji-dir "$prefix/inference" | tee "$prefix/logs/devices.json"
smoke_model="$prefix/state/models/2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16.onnx"
[[ -f "$smoke_model" ]] || die "ESRGAN smoke model is required: $smoke_model"
(cd "$prefix/logs"; env LD_PRELOAD="$preload" LD_LIBRARY_PATH="$libs" AJI_ZLUDA_DEBUG=0 \
    "$prefix/inference/aji_zluda_smoke" "$smoke_model" 64 multi | tee smoke.log)
python3 - "$prefix" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
p = root / "app" / "appstate2.json"
state = json.loads(p.read_text(encoding="utf-8-sig"))
state["UpscaleBackend"] = "ZLUDA"
state["ShowZludaDebugMessages"] = False
(root / "state" / "appstate2.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
PY
# Absolute runtime paths intentionally fixed to this install; no global env.
{
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    echo 'unset LD_PRELOAD LD_LIBRARY_PATH'
    if [[ "$gpu_arch" == gfx1200 ]]; then
        echo 'unset HSA_OVERRIDE_GFX_VERSION'
        # Keep the same visibility masks as the hardware smoke test.
        for var in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
            if [[ -v "$var" ]]; then printf 'export %s=%q\n' "$var" "${!var}"; else printf 'unset %s\n' "$var"; fi
        done
    fi
    printf 'export ROCM_PATH=%q HIP_PATH=%q\n' "$rocm" "$rocm"
    printf 'export ZLUDA_PATCHED_LIBS=%q\n' "$libs"
    printf 'export ZLUDA_ARCH_FIX=%q ZLUDA_HOST_FIX=%q\n' "$prefix/inference/libzluda_arch_fix.so" "$prefix/inference/libzluda_host_fix.so"
    printf 'export MANGAJANAI_BACKEND_DIR=%q MANGAJANAI_STATE_DIR=%q\n' "$prefix/inference" "$prefix/state"
    printf 'exec %q "$@"\n' "$prefix/app/MangaJaNaiConverterGui"
} > "$prefix/launch.sh"
chmod +x "$prefix/launch.sh"
if ((desktop)); then
    python3 "$repo/tools/zluda/register_desktop.py" "$prefix"
fi
echo "status=bootstrap_dev_passed"
printf 'Launch: %q\n' "$prefix/launch.sh"
