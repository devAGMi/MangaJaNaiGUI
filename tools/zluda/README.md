# Experimental Linux ZLUDA compatibility

For installation instructions see [English README](../../README.md) or [README en español](../../README.es.md). This is the historical engineering log; earlier sections describe the state at the time of each experiment.

This branch started as a compatibility investigation. The current experimental GUI backend is working on the tested RX 5700 XT; see the latest entries for remaining limitations.
The current GUI is Avalonia/.NET and its native CLI uses libaji/TensorRT 11
(CUDA 13), rather than the Python/PyTorch backend in GUI 1.x. ZLUDA implements
CUDA APIs, not a general replacement for TensorRT. No existing inference
libraries, system files, installers, or Windows settings are modified.

## First test: ONNX Runtime CUDA with ZLUDA

Use a Linux x86-64 AMD GPU supported by your selected ROCm and ZLUDA releases.
Verify that ROCm can see your GPU (rocminfo). Download a Linux build from
https://github.com/vosen/ZLUDA/releases and unpack it in a user-owned directory.
Use the ROCm version required by that build, not the Windows HIP SDK from older
instructions. The directory must contain a working libcuda.so.1.

In a dedicated Python 3.11 virtual environment:

~~~sh
python3.11 -m venv .venv-zluda
source .venv-zluda/bin/activate
python -m pip install 'numpy<2' onnx 'onnxruntime-gpu==1.19.2' \
  nvidia-cuda-runtime-cu12==12.4.127 nvidia-curand-cu12==10.3.5.147 \
  nvidia-cuda-nvrtc-cu12==12.4.127
~~~

ORT 1.19.2 is the current experimental candidate for CUDA 12/cuDNN 9.
ORT 1.20.2 failed to load seven auxiliary cuDNN 9 libraries not provided by
ZLUDA v6. ORT 1.19.2 initialized its CUDA EP on RX 5700 XT with ROCm 7.13.0,
but the DEFAULT convolution algorithm failed at workspace selection.
HEURISTIC is now the probe default so ZLUDA can report MIOpen-supported
algorithms. HEURISTIC advanced past workspace selection but failed at cudnnAddTensor,
which is not implemented in ZLUDA v6 or v7-preview.21. Actual inference
remains unverified. Supply compatible runtime libraries and matching
SONAMEs as required by the selected ZLUDA build and ORT; the Python wheel
alone does not supply all of them. See
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
and https://vosen.github.io/ZLUDA/. Do not install the CPU-only ORT wheel in
the same environment. Do not replace system libraries or rename arbitrary
versions to force ABI compatibility.

~~~sh
python tools/zluda/probe.py --zluda-dir "$HOME/zluda"
~~~

For ROCm/runtime libraries outside the loader's normal search path, add
--runtime-dir /path/to/lib (repeatable). The child process prepends ZLUDA to
LD_LIBRARY_PATH without changing system settings. If required by your ZLUDA
build, --audit-library /path/to/zluda_ld.so enables its Linux loader audit
mechanism explicitly; consult that build's instructions for the actual filename.

The optional --conv-algo DEFAULT reproduces the fixed-algorithm test;
--conv-algo HEURISTIC uses cudnnGetConvolutionForwardAlgorithm_v7.
Pass the installed CUDA runtime, cuRAND and NVRTC library directories with
--runtime-dir as needed. Do not add native NVIDIA cuDNN to the ZLUDA path.

The synthetic default is now --bias-mode split: Conv without bias followed by
broadcast Add, with graph optimizations disabled to prevent fusion. Compare
--bias-mode none (pure Conv) and --bias-mode original (original fused bias).
For real models, --split-conv-bias rewrites top-level 2D Conv with constant
bias in memory, preserving the original file. It is experimental and does
not handle nested subgraphs or dynamic bias. This is not full compatibility.

Hardware validation: RX 5700 XT, ROCm 7.13.0, ZLUDA v6 and ORT 1.19.2
passed the bias-free Conv twice with correct numerical output and CUDA-only
profiling. Split Conv + Add failed at Add with cudaErrorUnknown.
Use --bias-mode add-only to isolate the CUDA elementwise kernel and
--trace-dir /path/to/logs to collect driver tracing (PTX, compiler logs,
CUDA return codes) using ZLUDA's supplied trace shim. Do not treat an empty
PTX log by itself as proof of missing PTX. Compare v6 and a newer preview
in separate directories, leaving all other dependencies unchanged.

After the synthetic convolution passes, try a real MangaJaNai ONNX model:

~~~sh
python tools/zluda/probe.py --zluda-dir "$HOME/zluda" \
  --model /path/to/model.onnx --size 64
~~~

Start with an FP32 or FP16 RGB NCHW model, preferably ESRGAN, and use a size
compatible with the model's constraints. The probe uses deterministic random input by default, optionally accepts
an RGB image via --image (Pillow), and runs twice. It does not upscale archives.
--save-output saves raw input/output arrays in a new NPZ file. It checks the CUDA driver mapping from /proc/self/maps, device
initialization, CUDA EP initialization, actual profiled node execution and
finite outputs; the synthetic Conv also checks numerical correctness.
For real models finite output alone does not establish numerical equivalence.

By default CPU EP fallback is disabled; some real ONNX models legitimately
require CPU shape operations, so --allow-cpu-nodes is an explicit diagnostic
option. Mixed execution is reported separately and never silently called
GPU-only. If initialization fails, keep the error message and versions of
ROCm, ZLUDA and ORT. Do not interpret successful device enumeration alone
as proof of inference.

## Integration after hardware validation

- Add a separate ZLUDA inference backend, preserving the existing Windows and
  NVIDIA paths. Do not route it through TensorRT automatically.
- Preserve the GUI's CLI contract: --list-devices, --model-info, --settings,
  device IDs, progress, cancellation, image/archive processing and workflows.
- Validate model precision, tiling, color handling and output against the
  existing backend. A passing single model is not full GUI compatibility.
- Adapt component setup/updater so AMD Linux users are not required to install
  NVIDIA-only packs. Keep runtime installation local and opt-in.

A native ROCm backend may be considered separately if CUDA translation cannot
execute the necessary operators, but that is not ZLUDA compatibility.

## RX 5700 XT validation (2026-11-29)

ROCm 7.13.0 reports `gfx1010:xnack-` through HIP. ZLUDA v6 and
v7-preview.21 parse the architecture numerically without separating the
suffix, so PTX module loading returned CUDA status 999. A local experimental
LD_PRELOAD shim intercepting hipGetDevicePropertiesR0600 for ZLUDA callers
(libcuda.so / libnvcuda.so) normalized this exact string to gfx1010, leaving
MIOpen and rocBLAS unchanged. With v7-preview.21 the standalone PTX test
returned 42, and the FP32 split Conv + Add ONNX probe passed both runs with
four CUDA node executions (51.605 s first run; second rounded to 0.000 s).
The local shim is not yet a packaged backend or a general architecture fix.

The real model rewrite split 351 Conv biases. Strict GPU-only session
initialization rejected CPU-assigned nodes before inference. Test with
`--allow-cpu-nodes` and inspect `profile_operators` and `profile_cpu_nodes`;
`mixed_execution` is diagnostic only and does not establish GPU-only support.
Use `--verbose-placement` to inspect provider assignments. Real model numerical accuracy remained unverified at this stage.

## Host callback diagnostic

The FP16 RRDB model with 351 rewritten Conv biases created a mixed-provider session, but failed at cudaLaunchHostFunc(ReleaseCpuBufferCallback), CUDA status 801. ZLUDA v7-preview.21 does not implement cuLaunchHostFunc. `host_callback_fix.c` is a diagnostic synchronous substitute limited to calls and callbacks from the ORT CUDA provider ELF. Build with `cc -shared -fPIC -O2 tools/zluda/host_callback_fix.c -o libzluda_host_fix.so -ldl`. Preload alongside the local architecture shim and provide ROCm's lib directory before Python starts. Do not use in graph capture or concurrent inference. The following hardware test validated this specific ORT callback; this does not implement general asynchronous CUDA callback semantics.

## First full FP16 inference on gfx1010

With ZLUDA v7-preview.21, the architecture shim, host callback shim, HEURISTIC,
351 split Conv biases and --allow-cpu-nodes, a MangaJaNai 2x FP16 model
completed two runs (64x64 RGB -> 128x128 RGB): 0.628 s and 0.069 s.
The profile recorded 2776 CUDA and 12 CPU node executions across both runs.
All 702 Conv, 888 Add, 558 LeakyRelu and 552 Concat executions used CUDA.
CPU executed only Gather, Mul and Unsqueeze (six unique nodes); their names
suggest shape processing, but this does not prove GPU-only execution or
numerical accuracy. --compare-cpu compares against the original unmodified
model on CPU EP, which may promote FP16 operations internally or reject the
model. The metrics are diagnostic (raw MAE, max error, RMSE and PSNR with peak
1), not an automatic quality certification. --save-output preserves raw
arrays, not clipped images. --image assumes RGB normalized to [0,1].

## Numerical comparison and native transition

RX 5700 XT, FP16 2x model, same 64x64 deterministic input: repeated GPU
outputs identical; CPU original model comparison MAE 0.0004215612,
max absolute difference 0.00341796875, RMSE 0.0005850651, PSNR (peak 1)
64.6559 dB. This validates the tested input, not every image or model.
Warm runs for 64, 128, 256 and 512 square input tiles: 0.070, 0.099,
0.275 and 1.075 s. First runs: 0.678, 1.653, 4.904 and 19.177 s.
No VRAM measurement yet.

libaji v0.33.0 exposes the still-image ABI in include/aji_image.h.
The native dispatcher (src/aji_img_dispatch.cpp) loads a backend by enum and
library name. A separate ORT CUDA/ZLUDA backend should preserve the ABI,
reuse src/core/tiling.cpp and half conversion, and avoid TensorRT.
DirectML is an ORT-based reference for the host tiling flow, not a Linux backend.
An experimental Vulkan backend also exists upstream; it is a separate route.
Before implementing the new ABI, native_probe.cpp tests ORT's C++ interface
without Python. export_split_model.py exports the existing rewrite to a new
ONNX file. Use the official ORT 1.19.2 GPU C++ SDK, check ldd dependencies
against the working ZLUDA/ROCm paths, and inspect the native profile to
confirm CUDA nodes. The native probe has since completed the hardware test below.

## Native C++ inference milestone

The ONNX Runtime 1.19.2 Linux GPU NuGet package supplied C++ headers under
buildTransitive/native/include and libraries under runtimes/linux-x64/native.
Its libonnxruntime.so has SONAME libonnxruntime.so.1 (local symlink required).
The CUDA provider resolved its dependencies with the existing ROCm/ZLUDA
paths. With both preload shims and the exported split model, native_probe
completed two FP16 64x64 -> 128x128 runs in 2.21017 and 0.0672083 s.
Both runs returned finite, bit-identical outputs. Profile file generated;
provider counts subsequently confirmed in the following milestone. Use inspect_profile.py
PROFILE --expect-conv 702 to verify the two runs' convolution placement and
review CPU node tensor shapes. The native test uses different synthetic input
from the earlier Python comparison. Python is still used for model export
and diagnostic profile inspection, not native inference. The full libaji
backend, native model rewrite, tiling, VRAM reporting and CLI integration
remain pending.

## Native provider verified; standalone image ABI prototype

Native profile confirms 2776 CUDA executions, including all 702 Conv runs,
and 12 CPU executions. CPU Gather, Mul and Unsqueeze operate only on int64
scalars or shape vectors of length 1 or 4. No image tensors on CPU in this
profile. The diagnostic stage is complete for this tested model.

`aji_img_zluda.cpp` implements an isolated prototype of the still-image ABI
against upstream v0.33.0 headers and reuses upstream core/tiling.cpp and
core/half.h without copying them. It proposes backend enum 5 and loads
pre-split FP16/FP32 ONNX models, with serial runs, fixed tiles, reflect
padding, blending and progress/cancel callbacks. `aji_zluda_smoke.cpp`
links directly to the backend, tests a 97x81 RGB input at 2x with 64x64
tiles, repeat output equality, and cancellation; writes a PPM file.
Set AJI_ZLUDA_PROFILE=1 to flush ORT profiling on model release. Inspect
profile with inspect_profile.py (do not use the earlier 702 count for the
multi-tile smoke test). Build with g++ and the same NuGet SDK and shims.
Prototype subsequently passed the first hardware smoke test. No dispatcher, CLI or GUI edits;
no native bias rewrite, memory accounting, device reset or concurrent use.
Do not treat all models as validated; review profile before integration.

## Image ABI smoke test and memory diagnostics

The RX 5700 XT reports 8573157376 bytes of VRAM and PCI-based ID
9223372036854776576. The first direct ABI smoke test passed on gfx1010:
97x81 RGB -> 194x162, 64x64 tiles, 32 overlap, six tiles (3 columns x 2
rows), byte-identical repeat output, cancellation propagated. PPM is valid
RGB with the expected dimensions. Visual/numerical seam parity has not
been established. The expected profile for this original test is 14 model
runs (one discovery, six + six tiles, one cancelled after its first tile),
4914 Conv executions if the same 351-Conv model is used. Inspect actual
profile to confirm. New memory diagnostic uses driver primary-context
retain/push/mem-info/pop/release and reports device-wide free/total only.
No per-model allocation estimates or device reset yet. The smoke test
accepts an optional tile size 64..512 and prints memory before load, after
load, after upscale and after release. New code is not hardware-tested.
Do not use zeroed model memory fields for automatic tile sizing.

## VRAM test and native ONNX rewrite

All four direct ABI smoke tests passed (64/128/256/512 tiles). Observed extra
VRAM after model load and discovery: 358/486/1062/3300 MiB respectively.
Residual above baseline after release: 34/48/20/32 MiB. These are global
snapshots, not peak or per-model allocation measurements. Fixed tile 512
with overlap 128 is a candidate for this 2x FP16 model on RX 5700 XT.

The backend now uses the official ONNX 1.16.2 protobuf schema (onnx.proto)
and C++ protobuf to split top-level constant Conv bias in memory, preserving
other fields. No Python export required at runtime. Supports embedded models,
FP16/FP32 2D Conv with initializer weights/bias, ONNX opset >=7. Rejects
external data, nested graphs, sparse attributes/initializers and local
functions/training graphs rather than silently modifying them. Build via
build_native.sh PATH_TO_ONNX_PROTO (requires protoc, pkg-config, protobuf
C++ headers/library, and existing AJI_SRC/ORT_INCLUDE/ORT_LIB). New native
rewrite and build script have not yet been compiled or tested. Compare the
original model and previously exported split model with the smoke test.

## Native rewrite validated; experimental CLI connection

Original FP16 model loaded, 351 Conv biases split natively, 97x81 image
scaled to 194x162 using six tiles, repeat identical, cancellation passed.
Additional memory after load: 370 MiB. No Python model export required.
Profile generated; compare against prior pre-split output for parity.

For the first CLI integration, apply patch_cli.py to disposable clean
MangaJaNaiCLI v0.9.6 and yosh pinned revision
1c4e80e5f15548c49da5426da0556a02fda10c03. The Rust binding adds backend 5;
explicit --backend zluda loads libaji_zluda.so directly through Aji::load_file.
This avoids changing or impersonating the existing libaji dispatcher or
TensorRT backend. Auto backend selection remains unchanged. ZLUDA's auto tile
setting uses fixed 256 fallback (not adaptive memory estimation); explicit
--tile 512 is available. No asynchronous build/even tile flags. Use one
stream and one device; no concurrent use. Build --no-default-features for
initial CLI test (JXL output unavailable). The patch is pinned and checks
anchors before writing but has not been applied/compiled on a real checkout.
No upstream changes or GUI integration yet.

## CLI image test and IllustrationJaNai HAT FP32 limitation

User confirmed the patched CLI successfully upscaled a real manga image.
Comparison to a separately produced PyTorch JPEG shows a different finish;
controlled same-input/settings parity is pending. User reports identical
MD5 for ONNX FP16 and presumed FP32 output; verify the actual weight dtype,
explicit overwrite, model path and identical processing settings before
concluding precision is irrelevant.

HAT_L V3detail FP32 failed at /patch_embed/Transpose with CUBLAS status 15
in cublasTransposeHelper. ZLUDA v7-preview.21 has no cublasSgeam forwarding
in its implemented list, although rocblas-sys declares rocblas_sgeam.
patch_zluda_sgeam.py adds the forwarding to a clean checkout of that tag,
reusing the existing rocBLAS handle, stream and pointer mode; no fake success
or host fallback. Build only cargo package zluda_blas with ROCm lib path
provided via RUSTFLAGS=-L native=...; use a separate copy of the released
ZLUDA runtime with patched libcublas.so aliases, never replace the working
installation. Confirm ORT imports cublasSgeam before testing. This patch is
source-reviewed, not yet compiled or GPU-tested. Other HAT operators may
still require additional support. Main and upstream repositories untouched.

### Sgeam build and MangaJaNai precision check

User compiled patched libcublas.so successfully. ldd resolves rocBLAS 5,
HIP 7, hipBLASLt and other dependencies from ROCm 7.13.0 without missing
libraries. Actual HAT inference and symbol binding remain unverified.
Test using a separate copy of the v7-preview.21 runtime, patched libcublas
and its 11/12/13 aliases, and existing architecture/host callback shims.
Use a 64x64 CLI bench before attempting a full illustration.

Both tested MangaJaNai ONNX files report identical weight counts: fp16
16703172, fp32 4, bf16 0; both have dominant FP16 precision. Identical
output MD5 therefore does not establish FP32/FP16 parity. Verify model
hashes and use original PyTorch checkpoint (not upcast FP16 weights) for a
true FP32 export and controlled quality comparison.

## HAT Sgeam progress and next diagnostic

Patched cuBLAS allowed HAT_L FP32 to pass /patch_embed/Transpose; next failure
is GlobalAveragePool at cudnnCreatePoolingDescriptor, status 3000. Pooling
is not implemented in the tested ZLUDA cuDNN layer. export_pool_mean.py is a
standalone diagnostic that rewrites only verified spatial ranks to ReduceMean
(axes 2..rank-1, keepdims=1), handling opset 18 axes input vs earlier attribute.
Original file unchanged. Use with patched ZLUDA and existing native Conv
rewrite; not yet GPU-tested. No permanent backend pooling change yet.
export_pth_fp32.py exports original ESRGAN model via CPU Spandrel/PyTorch,
checks ONNX dtype and compares raw CPU outputs at two sizes before publishing.
Loaded state dtype alone is not proof of the original serialized checkpoint
precision; inspect checkpoint if needed. These scripts have not been run on
user models. Main remains unchanged.

## HAT benchmark and FP32 export validated; native pooling rewrite

HAT_L V3detail FP32 with diagnostic ReduceMean export and patched Sgeam
completed CLI bench 64x64 -> 256x256: 11803 ms first run, 261.8 ms warm
(single timed run). 306 Conv biases rewritten. This is a functional test,
not GPU placement, full-image quality, or VRAM validation.
The original MangaJaNai 1200p 2x ESRGAN 70k checkpoint exported to FP32
(16703171 FLOAT initializer elements). CPU PyTorch vs ONNX parity passed:
64x64 MAE 4.70152029e-7, max 4.23192978e-6; 48x80 MAE 4.66026891e-7,
max 3.63588333e-6. Padding trace warning noted; two sizes passed, not all.

Native rewrite now replaces GlobalAveragePool with ReduceMean using known
rank (metadata, initializer/Conv dimensions, conservative rank propagation).
Unknown rank fails closed. Opset >=18 uses axes initializer; older opsets
use axes attribute. Original files unchanged, optimization remains off.
Rebuild with build_native.sh and test original HAT_MODEL with patched
ZLUDA and both shims. This native pooling implementation has not yet been
compiled or tested. Compare original and diagnostic model results, profile
operators and validate full images before claiming broad compatibility.

## Native HAT and real-image MangaJaNai FP32 validation

Original HAT_L FP32 model now completes native rewrite (306 Conv biases,
72 GlobalAveragePool nodes), 64x64 RGB -> 256x256, first run 7481 ms,
261.4 ms mean for two timed runs. Profile generated but not yet inspected.
Patched cuBLAS and existing architecture/host callback shims used.
MangaJaNai 1200p 2x ESRGAN 70k FP32 export confirmed by CLI model-info:
16703171 FP32 elements, zero FP16/BF16. Real image FP16 and FP32 PNGs
both grayscale 2852x4096: 94.6055% identical pixels, MAE 0.05530/255,
RMSE 0.24366, PSNR 60.395 dB, max absolute delta 18; 99.9th percentile
absolute delta 2. Precision is unlikely to explain the prior visual
mismatch for this example. Earlier PTH JPEG and ONNX PNG are 1426x2048,
so compare same input, final dimensions, preprocessing, tiling and resize
algorithm before drawing conclusions about PTH parity. CLI v0.9.6 uses
linear-light Dot Gain resize for grayscale, Lanczos3 for color, and native
size by default. Explicit single-model chains disable auto levels by default.
No production compatibility claims for other architectures or HAT tile sizes.

HAT profile inspection: user reports status=native_cuda_profile_confirmed.
This confirms CUDA nodes present, no CPU Conv and no unexpected providers;
no expected Conv count specified and individual CPU operators not supplied.
Do not infer all image operators run on GPU from this status alone.

## DAT2 unknown-rank pooling fallback

Both DAT2 FP32 variants stopped during native rewrite at channel_interaction
GlobalAveragePool: rank could not be established statically. HAT still
passes 64x64 (261.9 ms mean). For unknown rank and opset >=10, the new
lowering uses Flatten(axis=2), ReduceMean(axis=1, keepdims=1), and Reshape
with [N,C,1,...,1] assembled from the runtime shape. This preserves valid
GlobalAveragePool semantics without guessing spatial rank; known-rank path
unchanged. Handles pre-18 and >=18 ReduceMean axes. Positive image dimensions
assumed, as in the existing image inference path. Native fallback not yet
compiled or GPU-tested; shape operators or later DAT2 nodes may expose
additional issues. Test both original DAT2 models and HAT regression.
Only three FP32 results received; check extracted FP16 filenames separately.

## DAT2 pooling validated; ReduceL2 diagnostic lowering

Both DAT2 FP32 variants now pass native graph rewrite (228 Conv biases,
36 GlobalAveragePool nodes) and fail at /layers.0/blocks.1/attn/ReduceL2
with cudnnCreateReduceTensorDescriptor returning NOT_SUPPORTED (3000).
Native lowering now expands ReduceL2 to Mul(x,x), ReduceSum, Sqrt, preserving
axes, keepdims, and noop_with_empty_axes; handles the ReduceSum axes input
change at opset 13 vs ReduceL2 at 18. Intended for floating-point inference;
rounding and overflow behavior may differ from fused L2. ReduceSum may still
select a cuDNN kernel; no GPU validation of this change yet. New counter
reduce_l2_rewritten. Rebuild only native backend; test DAT2 and regress HAT.
User inventory also contains four 4x FDAT FP16 models (M/XL, denoise/detail)
not yet benchmarked, and no 2x IllustrationJaNai models in reported list.

## DAT2 ReduceSum and FDAT ConvTranspose diagnostics

Both DAT2 FP32 variants reach the lowered ReduceSum (36 L2 nodes) but
fail with cudaErrorSymbolNotFound. All four FDAT FP16 variants reach
/upsampler/upsampler.0/ConvTranspose and fail at
cudnnFindConvolutionBackwardDataAlgorithmEx (status 3000). FDAT M rewrites
2 Conv biases, 12 pools, 24 L2; XL rewrites 2 Conv biases, 36 pools, 72 L2.
The exact missing CUDA symbol and actual FDAT ConvTranspose parameters are
not yet known.

export_dat2_fdat.py provides separate offline diagnostics before native
integration. DAT2: explicit single-axis FP32 ReduceL2 -> square, ReduceMean,
shape-derived scalar count, multiply, sqrt. FDAT: only constant nonoverlap
square kernel=stride, zero padding/output padding, group=1, dilation=1
ConvTranspose -> 1x1 Conv + DepthToSpace CRD + optional broadcast bias.
Other schemas fail with details; original files remain untouched. The
existing native backend is unchanged. test_dat2_fdat.py checks synthetic
CPU FP32 parity across supported opsets/axes and rectangular deconvolution
inputs with/without bias. These scripts are source-reviewed, not executed
here; run tests in .venv-export before using actual models. FP16 rounding,
GPU placement and later operator support remain unverified.

## FDAT overlapping transposed convolution

Actual FDAT M first ConvTranspose weight=(120,120,4,4) FP16, stride=2,
pads=[1,1,1,1], dilation=1, group=1, NOTSET. Previous non-overlap lowering
correctly rejected it. Added a specific overlapping 4x4/stride-2/pad-1
lowering to 3x3 Conv with 4*cout output channels, padding=1, CRD DepthToSpace
block=2 and optional broadcast bias. Phase weights are copied without
changing dtype; out-of-range taps are zero. Other schemas still reject.
Synthetic PyTorch CPU validation of equivalent weight mapping (3 input,
5 output channels; 1x1, 5x7, 13x9 inputs, with/without bias) passed:
FP32 max error <=1.91e-6; FP16 max error <=0.0078125 (rounding).
Added six ONNX CPU parity cases; these tests and actual FDAT model have
not yet been executed here. Dense 3x3 kernels contain zero taps and may be
slower or use more memory than native deconvolution. No native code changes.
DAT2 mean-norm diagnostic result not yet reported.

## FDAT M benchmark and native subpixel rewrite; DAT2 MatMul diagnostic

User confirmed FDAT_TEST (detail M FP16, offline ConvTranspose rewrite) passed
64x64 -> 256x256, first run 1400 ms, mean 33.7 ms (2 runs). DAT_TEST FP32
mean-norm fails at ReduceMean with cudaErrorSymbolNotFound. Root missing
CUDA symbol still unknown. New l2_matmul diagnostic uses squared tensor
MatMul with dynamically sized ones column, Sqrt and optional transpose/
squeeze. Single explicit axis FP32; known rank required for non-last axis.
Synthetic test extended to compare both norm paths. Not run here.
Native ConvTranspose rewrite mirrors offline CRD phase mapping for supported
nonoverlap and 4x4/stride2/pad1 only; raw or typed FP16/FP32 weights, no
external or overridable weights, optional broadcast bias. New counter
conv_transpose_rewritten. Native implementation source-reviewed, not built
or GPU-tested here. Test original FDAT model before all variants; numerical
parity and profile still pending. Existing ReduceL2 lowering remains for
FDAT; DAT2 diagnostic is offline only. Main untouched.

## All original FDAT 4x variants pass; DAT2 MatMul diagnostic passes

User reports 64x64 RGB -> 256x256, two timed runs, all four original FDAT
FP16 models exit 0, each with 2 ConvTranspose rewrites. M denoise: 1043 ms
first / 34.1 ms warm; M detail: 1030 / 34.0; XL denoise: 3585 / 144.7;
XL detail: 2709 / 140.1. M uses 2 bias/12 pool/24 L2; XL 2/36/72.
DAT2 detail offline MatMul diagnostic: 4415 ms first / 144.5 ms warm.
Native FP32 single-axis L2 MatMul lowering now added, gated by FP32-only
floating types visible in graph metadata, constants and explicit casts;
known tensor type preferred, conservative model-level FP32 inference if
missing. Last axis can use dynamic shape without rank; other axes require
known rank. Handles constant INT64 axes and pre-18 attributes, keepdims.
Original FP16 FDAT ReduceSum path remains unchanged. New log counter
reduce_l2_matmul_rewritten. Native code not compiled/tested here. Expect
36 MatMul norms for each original DAT2, 0 for FP16 FDAT; check regressions.
The reported tests establish execution, not full-image parity or peak VRAM.

## DAT2 dynamic-rank L2 MatMul fallback

Both original DAT2 variants stopped before inference at ReduceL2_1 because
native static rank inference could not establish the rank for a non-last
explicit axis. Offline Python MatMul variant already passed. Added native
runtime shape fallback: slice prefix and suffix around the axis, compute
products on INT64 shape vectors (append 1 for empty slices), reshape to
[P,K,S], transpose to [P,S,K], square, MatMul with [K,1] ones, sqrt, reshape
to original prefix/suffix with optional singleton dimension. Handles positive
and negative axes, keepdims 0/1; positive tensor dimensions assumed. The
original Gather validates the axis. Existing known-rank and FP16 paths unchanged.
Equivalent layout/math tested locally using NumPy FP32 on 48 cases, ranks
1,2,4,5, every positive/negative axis and both keepdims values; maximum
absolute error 2.384185791015625e-7 against np.linalg.norm. Native ONNX graph
not built or GPU-tested here; INT64 ReduceProd shape placement and possible
new runtime limitations remain to be checked. Rebuild native and test both
original DAT2 models, then run profile and regress FDAT/HAT.

## Native DAT2 validation complete at tile 64

Both original 4x DAT2 FP32 models exit 0 on RX 5700 XT, 64x64 -> 256x256,
with 228 Conv biases, 36 GlobalAveragePool, 36 ReduceL2 and 36 MatMul norm
rewrites; no ConvTranspose. Denoise: 4453 ms first, 145.8 ms mean warm,
6.86 images/s. Detail: 4362 ms first, 146.0 ms mean warm, 6.85 images/s.
Two timed iterations each. Dynamic-rank lowering works on these models.
All seven available 4x IllustrationJaNai V3 variants have now passed the
native benchmark at tile 64 across the development commits. Full-image
quality, larger tiles, profile checks for DAT2/FDAT, and final combined
regression remain pending. SPAN and FDAT 2x models not yet tested.
Next: benchmark representative models across tiles 128/256/512 (stop a
model on error), run profiles and full images, then integrate GUI/runtime.
Do not extrapolate tile 64 timings to real pages or claim peak VRAM safety.

## Larger tile benchmarks and FDAT precision diagnostic

RX 5700 XT, detail models, three timed runs: FDAT M FP16 tile128 122.7 ms,
tile256 nonfinite output; FDAT XL FP16 tile128 nonfinite output. DAT2 FP32
128/256/512: 519.2/2351.6/10882.5 ms. HAT FP32 128/256:
954.9/4403.9 ms; tile512 BFCArena allocation failure for 1610612736 bytes
(1.5 GiB single buffer, not peak VRAM). FDAT nonfinite is not an OOM.
Existing FP16 L2 decomposition stores squared values and their sum in FP16;
sum may overflow before sqrt although norm is representable. This is a
hypothesis, not a localized root cause. Other causes include underflow,
attention normalization or kernel issues. New offline l2_fp32_matmul mode
promotes FP16 L2 input to FP32 for square/MatMul/sqrt, casts only the final
norm back to FP16; original weights and all other ops unchanged. FP32
norms also supported. Reuses validated DAT2 diagnostic layout, requires
explicit single axis and rank for non-last axis. Added CPU synthetic test
with norm representable but sum of squares overflowing FP16. Tests not run
here (ONNX/ORT absent); GPU behavior unverified. Native backend unchanged
except error context distinguishing nonfinite zero-input warmup and actual
image tile. Retain nonfinite rejection. Test FDAT M256 and XL128 only;
if successful test larger tiles incrementally. Do not change global default
or claim production-safe tile limits until real-image tests and memory
measurement. Main untouched.

## FDAT mixed L2 did not resolve nonfinite output

User exported M (24 promoted L2) and XL (72 promoted L2). M tile256 and
XL tile128 still fail specifically during zero-input warmup. FP32 norm
accumulation alone is insufficient. No further speculative graph rewrite.
New optional AJI_ZLUDA_DUMP_ONNX saves exact rewritten model before ORT
initialization using exclusive creation. trace_nonfinite.py reproduces
full zero-input graph in Python ORT CUDA (same 1.19.2/HEURISTIC/disabled
optimizations), samples floating intermediate outputs, then traces bad
ancestors using dependency-closure subgraphs; can resume by tensor name.
Subgraph pruning can change execution/memory/provider placement, so a
candidate boundary is not definitive and may not reproduce. CPU reference
optional; CPU FP16 support may be incomplete. No claim of GPU-only probe
placement. Scripts and C++ changes source-reviewed, not executed here.
Normal backend behavior unchanged; retain finite-output guard. Test M256
first on original model dump. Main untouched.

## FDAT nonfinite boundary: spatial pooling

Exact native FDAT M graph, CUDA EP zero tile256: output entirely nonfinite.
Trace reports candidate_boundary node 295, /groups/groups.0/blocks.2/inter/cg/cg.0/GlobalAveragePool,
rewritten ReduceMean. Input [1,120,256,256] FP16 all finite, maxabs 2.484375;
output [1,120,1,1] FP16 has 1/120 nonfinite and remaining maxabs 0.
Downstream channel gating propagates invalid values. Subgraph probe is a
candidate, not a proof of kernel internals. Spatial count 65536 exceeds
FP16 max finite 65504; accumulation/divisor overflow plausible, but XL128
failure not yet localized. Added --fp32 option to export_pool_mean.py:
rewrite original GlobalAveragePool with inferred dtype/rank, Cast FP16 to
FP32, spatial ReduceMean, Cast back; FP32 pools unchanged. No L2 changes.
New probe_pool_precision.py compares isolated FP16 and promoted pooling
on tiles64/128/256 against NumPy reference (CUDA EP enabled, CPU fallback
for unsupported ops possible). Not run here. Test original FDAT M/XL
with pool-only diagnostic exports; native code unchanged, no rebuild.
If successful validate profile and real images before native integration.

## FP32 spatial pooling diagnostic validated; native integration

Isolated 120-channel ReduceMean test on ZLUDA: FP16 tile64 finite with max
absolute error 5.96e-8, tile128 finite and exact to FP16 reference, tile256
4/120 nonfinite and finite values also incorrect (max absolute error 0.5).
Promoted FP32 pooling followed by cast back is exact to the NumPy FP16
reference and finite at all three tested sizes. Actual FDAT M with only
12 pools promoted, tile256: 1966 ms first, 496.1 ms mean of 3 runs.
FDAT XL with only 36 pools promoted, tile128: 3500 ms first, 533.5 ms mean.
Both previously failed at zero-input warmup; L2 promotion not required for
these cases. Native integration promotes FP16 GlobalAveragePool before
ReduceMean and casts the result back, for both known and dynamic rank.
Dtype resolved from metadata, type-preserving producer chain, or adjacent
Conv constant weight type; unknown dtype in mixed graphs rejected rather
than guessed. FP32 graphs retain old path. Counter fp16_pool_promoted.
Native implementation source-reviewed but not compiled or tested here.
Test original FDAT M256 and XL128, then M512 and XL256 incrementally;
profile and real-image parity still pending. Do not change tile defaults
until larger-tile and image tests. Main untouched.

## Native FP32 pooling validation and larger FDAT tiles

User reports original FDAT M detail FP16 tile256: exit0, first1963 ms,
mean504.1 ms, 1.98 img/s; tile512: exit0, first39701 ms, mean2224.9 ms,
0.45 img/s. Original FDAT XL detail FP16 tile128: exit0, first3510 ms,
mean540.1 ms, 1.85 img/s; tile256: exit0, first22763 ms, mean2216.9 ms,
0.45 img/s. All have expected 12/36 promoted pools and 2 ConvTranspose
rewrites; 3 timed iterations each. Native pooling correction validated
for these cases. No additional kernel rewrite needed at present. Earlier
DAT2 tile512 succeeds, HAT tile512 fails allocation; do not extrapolate
FDAT XL512 or peak VRAM. Conservative test tiles: M256, XL256, DAT2 256,
HAT128. These are test choices, not production defaults.

Next: real image multi-tile processing with CLI --no-config --native
--format png --no-auto-levels --overlap 128 (64 for tile128 if desired),
explicit model and ZLUDA backend; profile via AJI_ZLUDA_PROFILE=1 and
inspect_profile.py. Profile inspector checks CUDA execution and no CPU Conv,
not all floating compute on GPU. Compare output with reference when
available, inspect seams and finite behavior; benchmark success alone
is not image fidelity. Extend aji_zluda_smoke to accept scale 2 or 4 for
repeat/cancel/memory snapshots, retaining output shape checks in backend.
Smoke output PPM is overwritten in current directory; run in separate
working directory. Snapshot memory is not peak VRAM. Smoke change not
compiled/tested here. No GUI or runtime changes in this commit.

## FDAT repeat diagnostic

User reports FDAT M tile256 direct ABI smoke test ends with repeat output
mismatch. Previous test combined a nonzero return code and byte inequality
in one message, so cause is not established. Updated smoke only: separate
inference return codes and backend errors, three runs on same loaded model,
compare runs 2/3 against run 1 (changed channels/pixels, thresholds >1/4/16,
max absolute difference, MAE, RMSE, PSNR, max location), save all successful
outputs, flush stdout. Optional single mode uses exactly one tile, skips
cancellation; default multi uses prior dimensions and cancellation check.
No tolerance accepted: nonidentical output still exits 2. Run in distinct
folders; PPM files are overwritten. No engine changes. Native tool not
compiled/tested here. Compare single and multi at tile256 before deciding
whether to instrument raw float inference or tiling. Main untouched.

## FDAT repeat results and raw tensor diagnostic

FDAT M original tile256, three successful inferences per mode. Single runs
2/3 vs 1: MAE 0.0186179/0.0920296, max uint8 difference 1/3, PSNR
65.4315/58.4485 dB. Multi runs 2/3: MAE 0.0367996/0.10187, max 2/11,
PSNR 62.4423/56.4683 dB; cancellation passed. Single-tile mismatch means
blending is not the sole cause. Memory snapshots show ~1828/1844 MiB extra
at load and ~30/32 MiB residual after release (not peak or leak proof).
New probe_repeat_raw.py consumes a FRESH exact native rewritten graph dump
(after FP32 pooling fix), runs zero warmup then repeated fixed normalized
pattern inputs, compares raw float outputs with SHA256, MAE/RMSE/max and
threshold counts. Separate sessions default vs ORT use_deterministic_compute
when available; no assumption that ZLUDA honors it. Optional profiles.
Python probe bypasses tiling and byte conversion; input pattern resembles
smoke, not guaranteed identical preprocessing. Not executed here. No
native backend edits, no tolerance change. Main untouched.

## Raw FDAT repeat and ORT deterministic-mode results

FDAT M tile256 exact rewritten graph, ORT1.19.2 CUDA: default runs 2/3
vs first differ in 1910581/1895690 of 3145728 FP16 values, MAE
0.000388619446/0.000384506338, max 0.0109863281/0.0107421875;
no differences above 4/255, all outputs finite. ~504 ms each. ORT
use_deterministic_compute=True fails at first spatial ReduceMean with
cudnnCreateReduceTensorDescriptor NOT_SUPPORTED (3000). Do not enable
this option globally. The mismatch occurs before tiling/uint8 conversion.

ROCm 7.13 documentation describes ROCBLAS_DEFAULT_ATOMICS_MODE=0 to
forbid atomics by default (already default, explicit API may override):
https://rocm.docs.amd.com/projects/rocBLAS/en/7.13.0-preview/conceptual/rocblas-design-notes.html
ZLUDA v7-preview.21 zluda_blas/src/impl.rs creates a rocBLAS handle; no
atomics-mode call found in that file. Setting the env var is a diagnostic,
not a fix or proof of backend-wide determinism. New probe_repeat_nodes.py
checks full graph raw repeat first and probes first six typed ReduceMean/
ReduceSum/ReduceL2 candidates, comparing data input/output hashes over
repeated runs of dependency-closure graphs. Candidate only: graph extraction
may alter scheduling/provider placement. No native algorithm changes.
Script source-reviewed, not executed here. Use current FDAT_REPEAT_DUMP,
not the pre-pooling-fix dump. Main untouched.

## FDAT repeat boundary: FP16 L2 sum; combined precision diagnostic

Explicit ROCBLAS_DEFAULT_ATOMICS_MODE=0 does not remove output variation:
5 unique hashes, max abs up to 0.0112304688, no values differing >4/255.
Reduction subgraph probe at tile256, 5 runs: first promoted spatial
ReduceMean (node96) input/output hashes=1/1, all finite. FP16 L2-lowered
ReduceSum nodes157 and169 have input/output hashes=1/5, finite inputs,
375 and195 nonfinite output elements accumulated over all five runs,
finite-pair max differences 160 each. Later reductions receive varying
inputs. The old candidate condition excluded nonfinite outputs, yielding
no_candidate_in_sample despite these observations. Updated probe to report
stable finite input with varying and/or nonfinite output, classify kind.
These are dependency-closure observations; exact kernel root cause still
not established, and nonfinite counts alone do not distinguish overflow
from other errors. Full graph output remains finite, which is not proof
of correct intermediate values.

Next diagnostic combines the already validated spatial-pool FP32 export
(FDAT_M_pool_fp32.onnx, 12 pools) with l2_fp32_matmul (24 promoted L2).
Previous norm-only experiment retained broken FP16 spatial pooling and
cannot exclude L2 as a separate issue. Native backend still handles
ConvTranspose and remaining Conv biases. Benchmark original tile256,
dump exact combined rewritten graph to a NEW path and repeat raw probe
with default ORT settings for five runs. Do not enable ORT deterministic
mode (known unsupported cuDNN path). If successful, test XL similarly and
integrate FP16 L2 promotion only after validation. No new native rewrite
in this commit. Existing scripts reused; probe edit not executed here.
Main untouched.

## Combined FP32 pooling and L2 diagnostic succeeds; native L2 integration

FDAT M combined export (12 promoted pools, 24 promoted L2), tile256:
first2494 ms, mean746.0 ms (3 runs). Five repeated raw runs 735.3–744.0 ms,
all hash 070bdce80325c741, zero differences in all 3145728 FP16 components.
Compared with native pool-only 504.1 ms, elapsed time increases ~48%.
This validates exact repeatability of this input/session, not universal
correctness, reference fidelity or cross-session determinism.
Native integration now promotes proven FP16 single-axis ReduceL2 via
Cast FP32, existing rank-aware/dynamic-rank MatMul norm, Cast FP16 after
sqrt and final shape restoration. FP32-only DAT2 route retained; no change
to pooling or deconvolution. Added dtype inference through standard
same-type data operators and explicit Cast/Constant/metadata. Unknown
norm type in mixed graph or unsupported FP16 axis schema fails closed;
no filename inference. New counter fp16_l2_promoted, included in existing
reduce_l2_matmul_rewritten count. Source reviewed, not built or run here.
Validate native original M and XL tile256, expecting 24/72 L2 promotions,
12/36 pool promotions. Compare exact raw outputs across 5 runs and native
multi-tile smoke; then regress DAT2/HAT and test real images. Larger tiles
must be revalidated due to additional FP32 intermediates. Main untouched.

## Native FDAT repeat validation and first GUI development integration

Original detail FDAT M/XL tile256 multi smoke, input289x273 output1156x1092:
exit0, three identical RGB outputs (3787056 components), cancellation OK.
Counters M/XL 12/36 pool promotions, 24/72 L2 promotions, 2 deconvs each.
Memory additional from before load: M1834 MiB loaded and after upscale,
36 MiB residual; XL1848 MiB loaded, 2856 MiB after upscale, 34 MiB residual
(rounded snapshots, not peaks). Both native precision fixes validated on
this synthetic test. Real-image reference parity and final regression pending.

First experimental GUI wiring: explicit Linux ZLUDA selection, CLI name
zluda, device query only ZLUDA (no Auto fallback), no NVIDIA compute filter,
allow dev inference directory with libaji_zluda.so and patched CLI. Child
process only receives ZLUDA_PATCHED_LIBS as loader path plus inference dir,
and ZLUDA_ARCH_FIX/ZLUDA_HOST_FIX as preloads. Do not export LD_PRELOAD to
GUI itself. Existing Auto/TensorRT selection remains unchanged. Shipped
BF16 variant selection uses FP16/FP32 preference; custom BF16 unsupported
by native backend. This is manual dev integration, not updater/installer.
Use MANGAJANAI_BACKEND_DIR and MANGAJANAI_STATE_DIR with isolated local
state, patched CLI copied/symlinked to inference directory, original
models symlinked into state/models. Build dotnet SDK10.0. Explicit fixed
tile256 FDAT/DAT2,128 HAT for initial GUI test; no automatic VRAM estimation.
C#/XAML changes source-reviewed, not compiled here. Main untouched.

## GUI development build confirmed; quiet shim logging

User confirms .NET 10 GUI builds (33 compiler warnings, no errors) and
works. Workload check warning did not block compilation. Repetitive shim
success logs flood console. host_callback_fix.c now logs successful ORT
callbacks only when AJI_ZLUDA_DEBUG=1; errors remain unconditional and
synchronization/callback behavior unchanged. Rebuild the existing host
shim at ZLUDA_HOST_FIX path. Local zluda_arch_fix.cpp is not tracked here;
guard only informational messages with the same environment variable,
retain failure logs and architecture normalization logic, then rebuild
with the same hipcc command. No global stderr suppression. Source edit
not compiled here. Main untouched.

## GUI ZLUDA debug toggle

App Settings > Upscale Settings > Show ZLUDA debug messages, visible for
explicit Linux ZLUDA selection, default false, persisted as DataMember
ShowZludaDebugMessages. Disabled during upscale; changes affect next child
launch. SetBackendEnvironment passes AJI_ZLUDA_DEBUG=0/1 to explicit ZLUDA
children, overriding inherited setting. RunCommand captures the choice at
launch and in quiet mode filters ONLY known routine success messages from
both stdout/stderr before the internal console and upscale.log, including
older local shims that ignore the environment variable. Nonzero HIP status,
callback synchronization errors, unknown shim messages, AJI model rewrite
summaries and CLI progress/error protocol remain visible. No filtering for
other backends. GUI-only change; no native rebuild required. Recompiled
shims still recommended to avoid generating the unused messages at source.
C#/XAML source reviewed, build/runtime validation pending on user's host.
Main untouched.

## Pre-publication audit and source bootstrap (experimental)

Audit of 43 branch-local commits through 7fdc681 (111 returned file patches):
no matches for common credential/token/private-key formats or personal
absolute home paths in those patches or commit messages. Not a complete
secret scan: inherited history, unreachable objects, untracked files,
metadata and GitHub-side artifacts need separate review. Commit author
emails do not use the standard GitHub noreply suffix; verify locally.
Do not rewrite published history automatically. Run locally with a full
clone: gitleaks git --redact=100 --log-opts="--all --full-history" .
Do not publish secret-scan reports. appstate2.json is unchanged from main
and contains no absolute path values in this check.

New bootstrap_dev.sh builds a NEW isolated prefix from a previously
installed ROCm 7.13.0 gfx101X SDK, without root or global loader changes.
Pinned Git revisions, verified ZLUDA release digest and upstream model
pack hashes; official NuGet 1.19.2 package signature verification on fresh
download; optional existing SDK copied, not reverified. CUDA runtime
wheels pinned by version from PyPI (hash lock still needed); CLI Cargo.lock
changes due to local yosh patch. .NET SDK10 and build tools are prerequisites.
Existing models may be linked with --models-dir or original packs downloaded.
No BF16 pack. Includes updated tracked arch shim (quiet by default), HIP
multi-device diagnostic, optional AJI_BUILD_DIR, native smoke at tile64
and launcher. Existing installs not overwritten; incomplete prefix retained
for troubleshooting, verified archives cached. No automatic system ROCm
installation, desktop registration, CI release or updater integration yet.
No redistributable bundle is produced; third-party license review pending.
Source only, build/hardware validation pending. Main untouched.

## Bootstrap validated and optional isolated ROCm download

User completed bootstrap through all seven stages, using an existing ROCm
7.13.0, local original models and copied ORT SDK. .NET publish successful
(33 warnings). CLI device enumeration RX5700XT, 8573157376 VRAM bytes.
ESRGAN FP16 original, 351 Conv bias splits, tile64 overlap32, six tiles,
97x81 -> 194x162, three identical RGB outputs, cancellation OK, exit0 and
status=bootstrap_dev_passed. The missing MIOpen FindDb warning did not
prevent inference. Gitleaks local scan: 397 commits, ~16.07 MB, no leaks
found; not a guarantee. Local main ref missing; use origin/main. Author
emails include non-noreply addresses; do not print them here. History
unchanged. No publication or visibility change.

Optional --rocm-sha256 HASH now downloads the official AMD gfx101X-dgpu
7.13.0 tarball into the cache, verifies an independently supplied expected
SHA-256 before extraction, and locates the HIP SDK inside the new prefix.
AMD index: https://repo.amd.com/rocm/tarball/. No publisher digest found;
no fabricated pin or unchecked download. A digest calculated on an
existing known-good archive can serve as a reproducibility pin, but is
not independent publisher authentication. --rocm DIR remains supported.
No GPU driver install. Only gfx1010 validation; other families not yet
supported. New --register-desktop optional, or run register_desktop.py
PREFIX after successful bootstrap; --remove removes just its menu entry.
No global environment changes. No compiler-free package or updater yet.
New paths source-reviewed, not executed on AMD here. Main untouched.

## RDNA1 ROCm archive pin supplied by hardware tester

The original ROCm 7.13.0 gfx101X-dgpu archive retained by the tester has
SHA-256 0cb099ec837e1206d710467674a254b07119c72fec765a5316d3703161c7bfe1.
This is a tester-provided known-good archive pin, NOT an AMD-published
checksum or independent authentication. Official source URL remains
https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx101X-dgpu-7.13.0.tar.gz.
Default bootstrap now downloads and checks this exact digest. Local archive
reuse: --rocm-archive FILE, with the same mandatory digest. --rocm DIR
continues to use an existing SDK. --rocm-sha256 is retained for compatibility
only if it matches the fixed pin. A changed archive fails closed. No personal
filesystem path is recorded. User accepts public Git author email metadata;
no history rewrite. Archive extraction route not yet hardware-tested.
Main untouched.

## Full isolated runtime validated; local binary-only installation experiment

User completed verified local ROCm archive extraction, fresh ORT package
fetch/signature verification, patched builds, GUI publish (33 warnings),
local model links, RX5700XT device enumeration, ESRGAN FP16 multi-tile
smoke (97x81 -> 194x162, tile64 overlap32, 351 bias splits), 3/3 byte-identical
outputs, cancel OK, desktop registration and bootstrap_dev_passed.
ROCm warning now points at the isolated runtime; old SDK not needed by
this install. GUI launch after fresh login and real-image test still advised.
Model links remain external. No need to retain old experimental runtimes
if other programs and launchers do not use them.

New --build-only path skips GPU enumeration, model download and smoke,
for future CI; no hardware validation claimed for build-only. New local
binary_bundle.py packs app and seven allowlisted project build outputs,
not ROCm/ORT/CUDA wheels/models/state/logs. --bundle FILE --bundle-sha256
HASH reuses verified project binaries and skips source checkout/build
including .NET SDK, Cargo, C++ and protoc. Needs Python3/venv/pip, curl,
archive tools and ABI-compatible host libraries including protobuf. For
ORT use existing --ort-sdk or trusted --ort-sha256 for exact nupkg;
source mode still verifies NuGet signatures. New native builds use
relative ORT RUNPATH; older local binaries may contain absolute build
paths, so never publish these test bundles. LD_LIBRARY_PATH set by launcher
still takes precedence. CI baseline, pinned wheel hashes, licensing/source
redistribution and clean public build artifacts pending. No release uploaded.
Source-reviewed only; new modes require validation. Main untouched.

## Public-facing source documentation

Tester confirms the isolated full installation launches and works after a
Linux reboot, without the previous shell environment. Source installation
is the documented experimental path, not a public binary release.
Root README now explains AMD Linux first, includes a source build guide,
prerequisites, runtime/model reuse, launch, fixed tiles, logs, removal,
compatibility and known limitations; README.es.md mirrors that guide in
Spanish. Original upstream instructions retained separately. New build-only
and binary bundle modes remain pending validation. Next milestone is local
bundle pack/install plus hardware tests, then clean CI and license review.
No personal paths added. No release, main branch or history changes.

## First local binary bundle and ORT package pin

Tester packed the validated full source installation successfully; local
bundle 54 MiB (du -sh), SHA-256 456a5ab02beb256145b649f3981850e4511d5c5e6e65f70f532d9e9d68e3bbbc.
This is a local test artifact, not a public release. Do not publish it.
Official ORT GPU Linux 1.19.2 nupkg downloaded and signature-verified by
the earlier source bootstrap has tester-reported SHA-256 005c253fbf49950fd5d72786b574bb9be9e91e96922942dcd27366bbef059418.
Pin this digest in both source and binary install modes. Source mode
continues NuGet signature verification; prebuilt mode verifies the pinned
SHA-256 without the SDK. --ort-sha256 is optional and, if given, must match
this pin. --ort-sdk remains an explicitly supplied existing SDK override.
No developer-specific bundle hash is hard-coded into the installer.
Next test: local bundle in a fresh prefix, reuse verified ROCm archive or
existing integrated SDK and original models; do not overwrite the working
installation. Older packed native binary may have an absolute RUNPATH to
the earlier build, so verify loader mappings before claiming relocation.
Package generation confirmed; prebuilt inference and clean CI pending.
No personal filesystem paths added. Main untouched.

## Local prebuilt install confirmed; first hosted CI build

Tester confirms prebuilt install and operation succeeded on CachyOS/RX5700XT
using the local bundle, existing isolated ROCm and local model links.
This validates same-host installation without compiling, not portability to
another distribution or independence of the earlier absolute RUNPATH.
Model pack auto-download is implemented, not yet exercised end-to-end.

New .github/workflows/zluda-build.yml is a separate read-only CI workflow
restricted to experimental/linux-zluda; push trigger for relevant changes.
Ubuntu 24.04 hosted runner, .NET10, Rust stable and system Protobuf.
Exact toolchain versions recorded, not yet fully pinned. It removes unused
SDKs on the disposable hosted runner and checks disk space, runs the same
pinned bootstrap in build-only mode (no /dev/kfd, models or inference),
packs binaries, validates archive roundtrip, reports ELF NEEDED/RUNPATH
and required GLIBC/GLIBCXX/CXXABI versions. Native smoke linker gets an
explicit rpath-link for ORT dependencies during build (not runtime RPATH).
Only reports/checksums are uploaded: no public binaries or release pending
license/source review. ZLUDA MIT/Apache license files and CLI GPLv3
confirmed, other dependencies and corresponding source obligations pending.
Manual dispatch may not be exposed until workflow exists on default branch;
first push should trigger if Actions enabled. CI execution not yet verified.
No changes to upstream deploy workflow, main, or releases.


## Hosted build passed; dependency publication review

GitHub Actions run 46561889538 (e2f12d8) completed successfully on
Ubuntu 24.04. Build-only, archive creation, extraction byte comparison,
ELF reporting and report upload all passed. GPU inference not run.
The first YAML validation failure was corrected in e2f12d8. The CI archive
was not uploaded; only the diagnostics artifact was retained.

Official model release asset SHA-256 metadata matches all three pins:
MangaJaNai V1 FP16 421712283 bytes, IllustrationJaNai V3 FP16 112554037
bytes, V3 FP32 234850558 bytes (769116878 total compressed bytes).
Extraction/download end-to-end still needs a hardware-host install
without --models-dir. Reuse the working isolated ROCm SDK and trusted
local bundle; choose a fresh prefix, omit --register-desktop and
--models-dir. Do not overwrite or delete the working install.

Publication gate: see [dependency license review](DISTRIBUTION.md).
The exact pinned animejanai-inference and yosh trees do not include
an identifiable general license. This is an unresolved permission
question, not proof of a prohibition or a legal determination. Do not
publish compiled bundles until upstream permission/terms and the full
corresponding-source and dependency notice obligations are clarified.
No personal paths, no release uploaded, main untouched.

## Automatic model installation confirmed; CI hardware test candidate

Tester confirms the binary install without --models-dir works correctly.
All three official pinned model packs are now exercised by the installer
on the RX5700XT/CachyOS test host. No individual model fidelity or new
GPU compatibility inferred. GPLv3 retained; maintainer reports no license
concerns, but no new upstream licensing documents supplied.
CI stages a test candidate archive plus compiler-free install.sh entry,
SHA256SUMS, bootstrap scripts, source revisions, CLI and ZLUDA lockfiles,
selected notices and build reports. Staging is always validated by CI;
artifact upload is disabled unless repository variable
ZLUDA_ENABLE_BINARY_ARTIFACTS=true. No release publishing; full legal and
corresponding-source review not replaced by selected notices. Hardware
validation of Ubuntu-built binaries and host ABI (especially libprotobuf)
remains pending. No changes to main or existing releases.

## Ubuntu candidate fails on Arch: static Protobuf portability experiment

CI run 46565632309 attempt2 uploaded the test bundle. On CachyOS the
installer reached stage7, then libaji_zluda.so dlopen failed. User's ldd,
readelf and ctypes.CDLL confirmed the single missing direct loader
dependency libprotobuf.so.32 (Ubuntu build); host has libprotobuf.so.36.1.0.
ORT resolves in isolated runtime; no symlink between incompatible SONAMEs.
New CI builds pinned Protobuf v21.12 (f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c)
from source as PIC static archive, with matching protoc/headers, no zlib
or tests. build_native.sh optionally takes AJI_PROTOBUF_STATIC_SDK;
source installations retain system Protobuf by default. Static archive
symbols hidden via --exclude-libs and link rejects unresolved references.
CI rejects direct shared Protobuf NEEDED on backend/smoke, tests ctypes
load on builder with no loader overrides (no GPU inference), records
source revision and includes Protobuf license in candidate. This fixes the
identified SONAME dependency by design, not a general distro ABI guarantee.
Arch/Ubuntu/Debian/Fedora package formats and separate builds can follow
if real ABI differences remain. No release or main changes. CI and host
retest pending.

## Static Protobuf candidate validated on CachyOS

GitHub Actions run [46571946414](https://github.com/devAGMi/MangaJaNaiGUI/actions/runs/46571946414)
(dbf31c0) succeeded: pinned PIC Protobuf build, native loader check,
archive roundtrip, ELF report, staging and opt-in candidate upload.
Candidate artifact size 56342728 bytes (outer Actions ZIP). Tester reports
that the replacement Ubuntu-built candidate works on the RX5700XT/CachyOS
host. This confirms the tested cross-distribution installation and use;
no new numerical model tests or other distro/GPU compatibility inferred.
Prefer one generic Linux x86-64 candidate for now, with distro-specific
packaging/ABI profiles only where needed. Keep GPLv3 and upstream notices;
remaining permission, complete corresponding-source and dependency review
are not resolved by this technical result. No release or main change.

## Release preparation: pinned CUDA wheels and build inventory

Pinned three exact Linux x86_64 wheels from PyPI release file hashes,
without changing versions. Rust compiler pinned to 1.100.1 observed in
successful static Protobuf build; .NET SDK still 10.x and Ubuntu packages
not exact-version pinned. New dependency_inventory.py reads Rust lockfiles
and NuGet assets after build, captures discovered notices, marks UNKNOWN
metadata; lockfile entries can include non-linked optional dependencies.
collect_source_recipe.sh records exact upstream refs/submodules, tracked
patches and lockfiles, normalized CLI path and our project source archive.
The staged candidate includes these records; no complete corresponding
source claim. Release procedure added; unresolved upstream permissions
and inventory review still required. New CI execution pending. Main intact.

## Restore JPEG XL output and implement true lossless AVIF

User reports JPEG XL output fails on the previously validated binary because
bootstrap used --no-default-features; other output formats work. Enable the
pinned CLI's vendored jxl feature. AVIF lossy remains ravif/rav1e unchanged;
new lossless path uses libavif-sys 0.17.0 + codec-aom, static native build,
full range identity matrix 4:4:4, 8-bit, lossless color and alpha, no alpha
premultiplication. Gray/gray-alpha expand to RGB/RGBA. The GUI exposes its
existing saved UseLosslessCompression setting for AVIF, hides quality in
lossless mode; existing true flag now affects AVIF. CLI --lossless/config
help updated. CI adds CMake/NASM prerequisites and runs encoder tests,
including exact decode comparison (odd dimensions, gray/GA/RGB/RGBA,
transparent pixels) plus existing JXL tests and GUI OutputFormatTests.
No GPU needed for these codec tests. New source/codec build pending CI.
Previous release-preparation CI run 47163753146 passed inventory, recipe
and candidate upload; 867 conservative dependency rows, 518 UNKNOWN
metadata rows (not necessarily linked). No release clearance implied.
New codec dependencies must be included in subsequent license inventory.
No main changes.


## Experimental second GPU profile: Radeon RX 9060 XT (gfx1200)

RDNA4 is supported by AMD ROCm 7.13.0, but has not yet passed this
project's hardware inference tests. Keep the validated gfx1010 installation
and install into a new prefix. The default profile and archive pin are
unchanged. No driver install or architecture override is performed.

Use the latest successful CI candidate (same host-side CLI, GUI, native
backend and ZLUDA patches; compatibility with RDNA4 still needs testing).
The official ROCm archive is:
https://repo.amd.com/rocm/tarball/therock-dist-linux-gfx120X-all-7.13.0.tar.gz

For an existing trusted ROCm 7.13.0 gfx120X SDK, from the extracted candidate:

~~~bash
bash install.sh --gpu-arch gfx1200 \
    --rocm /path/to/rocm-7.13.0-gfx120X \
    --prefix "$HOME/.local/share/mangajanai-zluda-gfx1200"
~~~

Alternatively use --rocm-sha256 HASH with an independently verified SHA-256
of the exact official archive (and optionally --rocm-archive FILE to reuse a
local copy). The installer downloads the correct archive when no local copy
is specified. No project hash has yet been verified for RDNA4; never substitute
a fabricated hash or treat a self-computed hash as independent authenticity
verification. Source builds accept the same profile flags.

For a mixed iGPU/dGPU machine, enumerate with rocminfo first and select just
the RX 9060 XT with ROCR_VISIBLE_DEVICES (prefer the GPU UUID) or
HIP_VISIBLE_DEVICES before invoking the installer. The experimental profile
requires exactly one visible HIP device, checks its real architecture and
preserves the visibility settings in launch.sh. Do not set
HSA_OVERRIDE_GFX_VERSION. The gfx1010-specific architecture shim remains
restricted to the original RDNA1 case; do not spoof RDNA4 as RDNA1.

First hardware test:
- Preserve logs/gpu-profile.txt, logs/hip-devices.tsv, logs/devices.json,
  logs/smoke.log, the CI commit and distribution/kernel version.
- Require successful HIP gfx1200 detection, ZLUDA device enumeration and
  the existing ESRGAN multi-tile smoke before running the GUI.
- Launch with launch.sh, test MangaJaNai V1 FP16 then IllustrationJaNai V3
  FP16 and FP32 at tile 256 and one stream. Compare representative images
  to known-good output, check finite values, seams, colors, VRAM and timing.
- Use profiling when checking CUDA provider placement; successful output
  alone does not prove every ONNX node executed on the GPU.
- Keep release claims limited to actually validated GPUs and distributions.
  CI still builds with the existing gfx1010 reference profile, without GPU.
