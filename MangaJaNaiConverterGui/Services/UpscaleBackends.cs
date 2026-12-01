using MangaJaNaiConverterGui.ViewModels;
using System;
using System.Collections.Generic;
using System.Linq;

namespace MangaJaNaiConverterGui.Services
{
    // The App Settings backend choices (the saved UpscaleBackend strings) and what each one asks of
    // mangajanai_upscale. A saved value this version doesn't know counts as Auto.
    public static class UpscaleBackends
    {
        public const string Auto = "Auto";

        // AJI_NATIVE for the backend process: native kernels are libaji's default, so only "off" is
        // set, and with them on an AJI_NATIVE the user set themselves is left alone.
        public static void ApplyNativeKernels(IDictionary<string, string?> environment, bool useNative)
        {
            if (!useNative)
            {
                environment["AJI_NATIVE"] = "off";
            }
        }
        public const string TensorRt = "TensorRT";
        // The trt-rtx component, which the updater installs on RTX 20 / GTX 16 series and newer: Auto's first
        // choice wherever it's installed, and an explicit choice on any NVIDIA GPU.
        public const string TensorRtRtx = "TensorRT-RTX";
        public const string DirectMl = "DirectML";
        public const string Zluda = "ZLUDA";

        // mangajanai_upscale's --backend names.
        public const string CliAuto = "auto";
        public const string CliTensorRt = "tensorrt";
        public const string CliTensorRtRtx = "tensorrt-rtx";
        public const string CliDirectMl = "directml";
        public const string CliZluda = "zluda";
        public static bool ZludaAvailable => OperatingSystem.IsLinux();

        // Filter only the known successful shim diagnostics, not entire
        // ARCH-FIX/HOST-FIX prefixes (those also carry real failures).
        public static bool IsRoutineZludaDiagnostic(string line)
        {
            return line == "[HOST-FIX] Stream synchronized; executing ORT callback"
                || line == "[ARCH-FIX] HIP status=0"
                || System.Text.RegularExpressions.Regex.IsMatch(line,
                    @"\A\[ARCH-FIX\] Function intercepted, device=-?\d+\z")
                || System.Text.RegularExpressions.Regex.IsMatch(line,
                    @"\A\[ARCH-FIX\] caller=.+ arch=gfx[0-9a-zA-Z_:+\-]+\z")
                || System.Text.RegularExpressions.Regex.IsMatch(line,
                    @"\A\[ARCH-FIX\] Architecture normalized: gfx[0-9a-zA-Z]+\z");
        }

        // DirectML and TensorRT-RTX run on Windows only (libaji builds neither for Linux), so on Linux
        // TensorRT is the one backend and Auto means TensorRT. The App Settings choices follow these.
        public static bool DirectMlAvailable => OperatingSystem.IsWindows();
        public static bool TensorRtRtxAvailable => OperatingSystem.IsWindows();
        public static bool TensorRtOnly => !DirectMlAvailable;

        public static string Normalize(string? choice) => Normalize(choice, OperatingSystem.IsWindows());

        // windows: whether DirectML and TensorRT-RTX exist here; a choice that doesn't counts as Auto.
        public static string Normalize(string? choice, bool windows) =>
            choice is TensorRt || (windows && choice is TensorRtRtx or DirectMl) || (!windows && choice == Zluda) ? choice! : Auto;

        // The backends asked for --list-devices, in order, until one lists a device. Auto: TensorRT-RTX
        // when its component is installed, then TensorRT where it can run, else DirectML (Windows).
        // TensorRT-RTX: its own list, else TensorRT's (the same cards, under the same PCI-address ids).
        public static string[] DeviceQueryOrder(string? choice, bool trtRtxInstalled) =>
            DeviceQueryOrder(choice, trtRtxInstalled, OperatingSystem.IsWindows());

        public static string[] DeviceQueryOrder(string? choice, bool trtRtxInstalled, bool windows) => Normalize(choice, windows) switch
        {
            TensorRt => [CliTensorRt],
            TensorRtRtx => [CliTensorRtRtx, CliTensorRt],
            DirectMl => [CliDirectMl],
            Zluda => [CliZluda],
            _ when !windows => [CliTensorRt],
            _ => trtRtxInstalled ? [CliTensorRtRtx, CliTensorRt, CliDirectMl] : [CliTensorRt, CliDirectMl],
        };

        // A --list-devices list from cliBackend, split into the devices it can upscale on and the NVIDIA
        // GPUs too old for TensorRT and TensorRT-RTX (GpuSupport.TrtMinComputeCapability). Only those
        // two backends drop any; an older backend lists them, so the app drops them itself. In a PC
        // with an old and a new NVIDIA GPU, only the old one is left out.
        public static (List<BackendDevice> Usable, List<BackendDevice> TooOld) SplitDevices(string cliBackend, IEnumerable<BackendDevice> devices)
        {
            var list = devices.ToList();
            if (cliBackend is not (CliTensorRt or CliTensorRtRtx))
            {
                return (list, []);
            }
            return (list.Where(d => GpuSupport.TensorRtCapable(d.ComputeCapability)).ToList(),
                    list.Where(d => !GpuSupport.TensorRtCapable(d.ComputeCapability)).ToList());
        }

        // When no backend listed a device it can use: why, if the reason is NVIDIA GPUs too old for
        // TensorRT (tooOld) while TensorRT or TensorRT-RTX is chosen, or Auto on Linux, where TensorRT
        // is the only backend; null otherwise (Auto on Windows has DirectML for them).
        public static string? TooOldGpuMessage(string? choice, IReadOnlyList<BackendDevice> tooOld) =>
            TooOldGpuMessage(choice, tooOld, OperatingSystem.IsWindows());

        public static string? TooOldGpuMessage(string? choice, IReadOnlyList<BackendDevice> tooOld, bool windows)
        {
            var normalized = Normalize(choice, windows);
            if (tooOld.Count == 0 || (normalized is DirectMl or Zluda) || (normalized == Auto && windows))
            {
                return null;
            }
            var names = GpuSupport.Describe(tooOld.GroupBy(d => d.Name).Select(g => (g.Key, g.First().ComputeCapability ?? "?")));
            return GpuSupport.TooOldMessage(names, windows);
        }

        // The --backend an upscale runs with, given the backend whose list supplied the devices (null
        // when none listed any): Auto runs whichever listed them. TensorRT-RTX stays TensorRT-RTX on
        // TensorRT's device list: the CLI falls back to TensorRT on its own when TensorRT-RTX can't
        // start, and per model when one can't build.
        public static string UpscaleBackend(string? choice, string? listedBy) =>
            Normalize(choice) == Zluda ? CliZluda
            : listedBy is null ? CliAuto
            : Normalize(choice) == TensorRtRtx ? CliTensorRtRtx
            : listedBy;

        public static string DisplayName(string cliBackend) => cliBackend switch
        {
            CliTensorRt => TensorRt,
            CliTensorRtRtx => TensorRtRtx,
            CliDirectMl => DirectMl,
            CliZluda => Zluda,
            _ => Auto,
        };

        // App Settings' setup check: with DirectML chosen while an NVIDIA GPU that TensorRT-RTX or
        // TensorRT can use is listed (nvidiaDevices, as Auto finds them, listed by nvidiaBackend),
        // the line saying Auto would be much faster there; null otherwise. Names the selected device
        // when it's one of them (ids are the card's PCI address on every backend), else the first.
        public static string? FasterBackendHint(string? choice, IReadOnlyList<BackendDevice>? nvidiaDevices, string? nvidiaBackend, string? selectedDeviceId)
        {
            if (Normalize(choice) != DirectMl || nvidiaDevices is not { Count: > 0 } ||
                nvidiaBackend is not (CliTensorRt or CliTensorRtRtx))
            {
                return null;
            }
            var device = nvidiaDevices.FirstOrDefault(d => d.Id == selectedDeviceId) ?? nvidiaDevices[0];
            return $"{DisplayName(nvidiaBackend)} is much faster on {device.Name}.";
        }

        // TensorRT-RTX runs on the trt-rtx component and needs trt-runtime too (its CUDA runtime, and
        // TensorRT for the fallback). Names what's missing, as App Settings > Components lists it;
        // null when the choice isn't TensorRT-RTX or nothing is missing.
        public static string? MissingComponentsMessage(string? choice, bool trtRtxInstalled, bool trtRuntimeInstalled)
        {
            if (Normalize(choice) != TensorRtRtx || (trtRtxInstalled && trtRuntimeInstalled))
            {
                return null;
            }
            var missing = new List<string>();
            if (!trtRtxInstalled)
            {
                missing.Add("\"TensorRT-RTX\"");
            }
            if (!trtRuntimeInstalled)
            {
                missing.Add("\"TensorRT runtime\"");
            }
            return missing.Count == 1
                ? $"TensorRT-RTX needs the {missing[0]} component. Install it in App Settings > Components, or choose another backend."
                : $"TensorRT-RTX needs the {missing[0]} and {missing[1]} components. Install them in App Settings > Components, or choose another backend.";
        }
    }
}
