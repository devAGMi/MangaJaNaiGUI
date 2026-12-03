# <img src="logo.png" width="24" alt=""> MangaJaNai GUI — Linux AMD / ZLUDA

**English | [Español](README.es.md)**

This is an experimental fork of [MangaJaNai GUI](https://github.com/the-database/MangaJaNaiGUI), adding an AMD GPU inference backend for Linux through [ZLUDA](https://github.com/vosen/ZLUDA), ROCm and ONNX Runtime. MangaJaNai GUI upscales manga, illustrations and image archives using ONNX models, with workflows and model chains in an Avalonia/.NET GUI.

> **Development status:** working on an AMD Radeon RX 5700 XT (RDNA 1, gfx1010) under CachyOS x86-64. Source installation is the current supported experimental path. The standalone runtime installation has passed real-image use, restart/desktop launch and native ESRGAN smoke tests on that machine. Automatic model download and the local prebuilt-bundle path have passed a same-host test; the first hosted Ubuntu 24.04 build and package roundtrip passed; the first CI binary failed on CachyOS due to the Protobuf SONAME mismatch. The replacement static-Protobuf CI build passed both the loader check and the hardware-host installation on CachyOS (RX 5700 XT); other distributions remain untested. There is no public ZLUDA binary release yet.

Development takes place on **[experimental/linux-zluda](https://github.com/devAGMi/MangaJaNaiGUI/tree/experimental/linux-zluda)**. The upstream-based main branch and its original releases do not contain this experimental backend.

## AMD Linux: what works

| Feature | Status |
| --- | --- |
| Linux x86-64, RX 5700 XT (gfx1010) | Tested |
| Other RDNA 1 cards | Not yet tested |
| RDNA 2 / 3 / 4 and other AMD architectures | Not yet supported by this installer |
| MangaJaNai V1 ESRGAN FP16 | Native multi-tile smoke and GUI use |
| IllustrationJaNai V3 FDAT M / XL FP16 | Original 4x detail models pass repeat/cancellation smoke |
| IllustrationJaNai V3 DAT2 / HAT FP32 | Synthetic inference tested; final regression pending |
| Other ONNX models, 2x IllustrationJaNai | Compatibility not guaranteed; validation pending |
| BF16 | Not supported by this backend |
| Automatic tile estimation / concurrent inference | Not validated; use fixed tiles and one stream |
| Desktop entry and isolated local installation | Tested |
| Automatic AMD updates and public prebuilt package | Planned; not available yet |

This is a compatibility layer, not a replacement for all CUDA/TensorRT features. The backend rewrites certain ONNX operators in memory and does not modify the original model files. No NVIDIA driver or physical NVIDIA GPU is required for this AMD path. There is no CPU-only inference backend.

## Build and install from source (AMD Linux)

The installer builds the GUI, patched MangaJaNaiCLI, native ZLUDA backend and required shims. It downloads the pinned ROCm, ZLUDA, ONNX Runtime and CUDA runtime dependencies plus official FP16/FP32 model packs. It installs everything in a new user-owned directory, sets the environment in a launcher and runs a hardware smoke test. No system-wide ROCm or CUDA installation is needed for the default path.

### 1. Prerequisites

- Linux x86-64 with a working AMDGPU kernel driver and access to the GPU. The current installer requires a gfx1010 GPU and read/write access to /dev/kfd (and working render-device permissions).
- Git, Bash, curl, GNU coreutils, tar, gzip, unzip and 7-Zip (7zz or 7z for model downloads).
- Python 3 with venv and pip support.
- A recent Rust toolchain (Cargo and rustc; the CLI uses Rust edition 2024).
- C/C++ build toolchain (cc, g++, C++17 or newer), pkg-config, protoc and the matching Protobuf C++ development library. Upstream dependencies may also need standard native build tools such as make, CMake and NASM (CMake and NASM are required for the codec build).
- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) (not only the runtime).
- Normal desktop runtime dependencies for Avalonia/.NET, internet access and substantial free disk space for ROCm, model archives, build trees and caches. Plan for tens of GB; the full build is not a small download.

Install these prerequisites using your distribution's package manager and the official [.NET](https://learn.microsoft.com/dotnet/core/install/linux) and [Rust](https://www.rust-lang.org/tools/install) instructions. Package names and ABI versions vary between distributions. CachyOS is the tested distribution; other distributions have not been certified.

Check before starting:

~~~bash
dotnet --list-sdks
cargo --version
rustc --version
python3 --version
protoc --version
pkg-config --modversion protobuf
test -r /dev/kfd && test -w /dev/kfd && echo "KFD access OK"
~~~

If access is denied, consult your distribution's GPU permissions instructions (often membership in the render/video groups and a new login). Do not run the GUI or installer as root and do not change device permissions globally.

### 2. Clone and install

~~~bash
git clone --branch experimental/linux-zluda --single-branch https://github.com/devAGMi/MangaJaNaiGUI.git
cd MangaJaNaiGUI

bash tools/zluda/bootstrap_dev.sh \
    --prefix "$HOME/.local/share/mangajanai-zluda" \
    --register-desktop
~~~

The prefix must not already exist. Without optional arguments, the script downloads ROCm 7.13.0 for gfx101X-dgpu, ONNX Runtime GPU 1.19.2 and all three original model packs (MangaJaNai V1 FP16, IllustrationJaNai V3 FP16 and FP32). The ROCm download uses the SHA-256 of the known-good test archive, not a publisher signature. Other pinned versions and provenance are documented in [tools/zluda/README.md](tools/zluda/README.md).

Do not install the upstream NVIDIA package with its install.sh for this AMD setup. Do not export LD_PRELOAD or LD_LIBRARY_PATH globally.

A successful installation ends with:

~~~text
status=aji_zluda_smoke_passed_check_profile
status=bootstrap_dev_passed
~~~

If a stage fails, the incomplete prefix is retained for inspection; use a different new prefix for a retry. Verified downloads are cached under the XDG cache directory (normally ~/.cache/mangajanai-zluda/downloads). The entire bootstrap is not automatically resumable. Do not delete or overwrite your working installation to retry.

### 3. Reuse existing downloads (optional)

The following example reuses an existing compatible ROCm SDK and original ONNX files in one directory (non-recursive). It copies an already extracted ORT GPU SDK if supplied.

~~~bash
bash tools/zluda/bootstrap_dev.sh \
    --prefix "$HOME/.local/share/mangajanai-zluda-dev" \
    --rocm /path/to/rocm-7.13.0 \
    --models-dir /path/to/onnx-models \
    --ort-sdk /path/to/extracted-ort-sdk \
    --register-desktop
~~~

Instead of --rocm, use --rocm-archive /path/to/therock-dist-linux-gfx101X-dgpu-7.13.0.tar.gz to reuse the verified archive without downloading it again. Omit --models-dir to download the models, and omit --ort-sdk to fetch and verify the official NuGet package.

When using --models-dir, the installer creates symbolic links: keep the source files in place. The smoke test requires 2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16.onnx in that directory.

### 4. Launch and use

Start **MangaJaNai GUI (ZLUDA experimental)** from your desktop application menu, or run:

~~~bash
"$HOME/.local/share/mangajanai-zluda/launch.sh"
~~~

The launcher works after a new login/reboot without manually exporting environment variables. It configures the isolated inference directory and runtime for the child process. Do not move the installation directory after building: the generated launcher uses absolute paths.

In App Settings > Upscale Settings select ZLUDA (experimental) and the AMD GPU. Choose an input file/folder and an ONNX model in a workflow, select a fixed tile size and start Upscale.

Suggested initial tiles for the tested 8 GB RX 5700 XT (not universal VRAM limits):

| Model | Tile |
| --- | ---: |
| MangaJaNai ESRGAN | 256 |
| FDAT M / FDAT XL FP16 | 256 |
| DAT2 FP32 | 256 |
| HAT FP32 | 128 |

Reduce the tile if memory allocation fails. JPEG XL is built with its vendored encoder (lossy and lossless). AVIF offers a separate lossless setting using libavif/AOM with full-range identity 4:4:4 and lossless alpha; quality 100 in the ordinary AVIF lossy mode is not the same thing. The new codec build and tests are pending CI validation. PNG remains useful as a reference for initial validation. Use a single inference stream.

The **Show ZLUDA debug messages** checkbox controls routine architecture and host callback diagnostics. Errors, model rewrite summaries and progress remain visible. MIOpen may warn about missing gfx1010 FindDb or CK libraries; these warnings did not prevent the tested inference, but do not hide new errors or assume every model works.

### 5. Models, logs, updates and removal

The default isolated prefix contains app/, inference/, runtime/, state/, src/ and logs/. User models are in state/models; GUI settings are in state/appstate2.json; processing logs are in state/logs. Bootstrap smoke logs and device enumeration are in logs/.

Add custom ONNX models via App Settings > Models > Open Models Folder. Convert PyTorch checkpoints first; see [tools/onnx-export](tools/onnx-export). Use FP16 or FP32 models. Not every ONNX graph is compatible with ZLUDA.

The upstream automatic updater is not integrated with this experimental AMD installation. To update from source, pull the experimental branch and build into a new prefix, validate it, then migrate only the workflows/models you want to retain. Keep the prior working install until the replacement is verified.

To remove its desktop entry (while the install directory still exists):

~~~bash
python3 tools/zluda/register_desktop.py "$HOME/.local/share/mangajanai-zluda" --remove
~~~

Then remove the chosen installation directory after backing up its state/models and any outputs you want to keep. The shared download cache and any external model sources are not removed automatically. Keep the kernel driver and unrelated system packages.

## Developers and prebuilt package roadmap

For detailed patches, architecture, troubleshooting, test history and reproducibility notes, see [tools/zluda/README.md](tools/zluda/README.md). Run bash tools/zluda/bootstrap_dev.sh --help to inspect all flags.

The [ZLUDA experimental build workflow](.github/workflows/zluda-build.yml) uses --build-only on Ubuntu 24.04, skips hardware tests and models, checks a binary bundle roundtrip and stages a hardware-test candidate. Diagnostic reports are always uploaded; binary artifact upload is opt-in after the [distribution review](tools/zluda/DISTRIBUTION.md). The local binary_bundle.py tool and --bundle installer path passed a same-host test; the first hosted build passed; the static-Protobuf candidate works on the tested CachyOS host; wider distribution ABI validation remains pending. Do not distribute developer-machine archives as releases. They may contain build paths or depend on local system libraries. Public builds need a clean, documented ABI baseline, pinned dependency integrity, license/source notices and hardware validation. The ordinary upstream deploy workflow is not the ZLUDA release pipeline.

When reporting issues, include GPU name and gfx architecture, distribution, kernel, the relevant versions and the failing stage or sanitized log excerpt. Remove credentials, personal paths and unrelated data before posting. Do not attach complete model archives.

## Original project (Windows and NVIDIA Linux)

The following instructions describe the original upstream distribution, not a ZLUDA release from this fork.

[![Discord](https://img.shields.io/discord/1121653618173546546?label=Discord&logo=Discord&logoColor=white)](https://discord.gg/EeFfZUBvxj)

### Overview
Formerly MangaJaNaiConverterGui. This project provides a Windows and Linux GUI for upscaling manga images and archives with ONNX models, running on TensorRT-RTX, TensorRT or DirectML (TensorRT on Linux) through [animejanai-inference](https://github.com/the-database/animejanai-inference). It includes a set of models optimized for upscaling manga with Japanese and English text, but many other models are also supported. It also utilizes linear light downscaling to minimize halftone artifacts when downscaling. 

![image](https://github.com/the-database/MangaJaNaiConverterGui/assets/25811902/89095677-5b1f-46c9-9a1d-3d9df80cefe8)


### Upstream installation
Download and run `MangaJaNaiGUI-Setup-<version>.exe` from the [latest release](https://github.com/the-database/MangaJaNaiGUI/releases/latest). It installs for your user only, so no administrator rights are needed. Setup downloads the upscaling components for your GPU and the default models. Then select your input file or folder, choose your upscale settings, and click Upscale.

With **Auto Update** on (App Settings), updates download in the background and install when you close the app.

The portable zip (`MangaJaNaiGUI-full-package-<version>.zip`) keeps the TensorRT runtime and the models inside its own folder, so you can move the folder or copy it to another PC and it keeps working. The installed version keeps them in a folder shared with the other JaNai apps. You can change where they go in App Settings > Storage.

#### NVIDIA Linux
Download either the AppImage or the `linux-x64.tar.gz` from the [latest release](https://github.com/the-database/MangaJaNaiGUI/releases/latest). An NVIDIA GPU and driver are required; Linux runs the TensorRT backend only.
- **Tarball**: extract it anywhere and run `./install.sh` from inside the extracted folder. This adds a menu entry and installs the components for your GPU. The folder stays in place and updates itself in-app.
- **AppImage**: make it executable and run it. Run it once with `--install` to add a menu entry. The TensorRT kernels for your GPU download on first launch into `~/.local/share/MangaJaNaiGUI`.

Settings, your models and TensorRT engines are kept in `~/.config/MangaJaNaiConverterGui`.

#### Requirements
- An NVIDIA RTX GPU for the **TensorRT-RTX** and **TensorRT** backends (fastest), or any DirectX 12 GPU (NVIDIA, AMD, Intel) for the **DirectML** backend. Choose one in App Settings; **Auto** picks TensorRT-RTX when its component is installed, else TensorRT when it can run, else DirectML.
- TensorRT builds an engine for each model and tile size the first time it is used, which takes a few minutes. Later upscales reuse it.
- **TensorRT-RTX** builds its engines in seconds instead, and upscales faster. Setup installs it on GeForce RTX 20 / GTX 16 series and newer GPUs (on other NVIDIA GPUs you can add it in App Settings > Components). Its output is equivalent to TensorRT's but not bit-identical, and it falls back to TensorRT when it can't start or can't build a model's engine, with a warning in the status bar.
- There's no CPU backend.

Keep your NVIDIA drivers up to date.

#### Custom models
Put your own models in the models folder (App Settings > Models > Open Models Folder), then pick them in a chain. 2.0 runs ONNX models. Convert PyTorch models (`.pth`, `.safetensors`) to ONNX first: see [tools/onnx-export](tools/onnx-export), which also says which precision runs fastest on your GPU (fp32 is the slowest). Each chain shows its model's precision and says so when a faster one would run.

#### Upgrading from 1.x
Version 2.0 uses a new installer and doesn't update itself from 1.x. Install 2.0 with the setup above: it removes the 1.x install, its Python backend and its default PyTorch models, and keeps your workflows and the models you added. Workflows that use the default models switch to their ONNX versions automatically. Don't uninstall 1.x first; its uninstaller deletes the models folder, including any models you added.

#### Command line
The upscaling backend, `inference\mangajanai_upscale.exe` (`inference/mangajanai_upscale` on Linux), also runs on its own: `mangajanai_upscale --help`. For a full command line with its own settings file, see [MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI), the project this backend comes from.


### Resources
- [OpenModelDB](https://openmodeldb.info/): Repository of AI upscaling models.

### Related Projects
- [MangaJaNai](https://github.com/the-database/MangaJaNai): Main repository for manga upscaling models.
- [MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI): The same upscaling from the command line, on Windows and Linux
- [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai): Real-time anime upscaling in mpv
- [VideoJaNai](https://github.com/the-database/VideoJaNai): Upscale video files
- [yosh](https://github.com/the-database/yosh): Fast manga, comic and image reader
- [traiNNer-redux](https://github.com/the-database/traiNNer-redux): Train your own upscaling models

### Acknowledgments 
- [chaiNNer](https://github.com/chaiNNer-org/chaiNNer): General purpose tool for AI upscaling. MangaJaNai GUI 1.x used a modified version of its backend for running upscaling models.

For release preparation and exact build provenance, see [RELEASE.md](tools/zluda/RELEASE.md). CI collects dependency metadata, notices and a source recipe; complete corresponding-source review is still required.

## License and acknowledgments

This fork retains the [GNU GPL v3 license](LICENSE) and upstream credits. Third-party dependencies and model packs have their own licenses and distribution terms. Public ZLUDA binary redistribution remains under [license review](tools/zluda/DISTRIBUTION.md); upstream permissions for two compiled dependencies need clarification. Thanks to the upstream projects, ZLUDA, ROCm and ONNX Runtime.
