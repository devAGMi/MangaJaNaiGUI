using Avalonia.Collections;
using Avalonia.Threading;
using MangaJaNaiConverterGui.Drivers;
using MangaJaNaiConverterGui.Services;
using Newtonsoft.Json;
using ReactiveUI;
using ReactiveUI.Primitives;
using Splat;
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Collections.Specialized;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.Serialization;
using System.Text;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using File = System.IO.File;
using Path = System.IO.Path;

namespace MangaJaNaiConverterGui.ViewModels
{
    [DataContract]
    public class MainWindowViewModel : ViewModelBase
    {
        // What the CLI upscales from a folder or as a single file (MangaJaNaiCLI's IMAGE_EXTENSIONS and
        // archive kinds), so the file picker, the counts and the progress total match what it does.
        public static readonly List<string> IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jxl"];
        public static readonly List<string> ARCHIVE_EXTENSIONS = [".zip", ".cbz", ".rar", ".cbr", ".7z", ".cb7"];

        private readonly DispatcherTimer _timer = new();

        // Auto update state: the latest release's version, the version staged by the background
        // download (installed when the app closes), and the download in flight.
        private string? _availableUpdateVersion;
        private string? _readyUpdateVersion;
        private CancellationTokenSource? _updateDownloadCts;
        private string _updateDownloadProgress = "";
        private string? _installError;
        private string? _downloadError;
        private bool _updateChecksStarted;
        private static readonly TimeSpan UpdateCheckInterval = TimeSpan.FromHours(6);

        private readonly IBackendService _backendService;
        private readonly IUpdateManagerService _updateManagerService;
        private readonly ISuspensionDriverService _suspensionDriverService;

        public MainWindowViewModel(IBackendService? backendService = null, IUpdateManagerService? updateManagerService = null, ISuspensionDriverService? suspensionDriverService = null)
        {
            _backendService = backendService ?? Locator.Current.GetService<IBackendService>()!;
            _updateManagerService = updateManagerService ?? Locator.Current.GetService<IUpdateManagerService>()!;
            _suspensionDriverService = suspensionDriverService ?? Locator.Current.GetService<ISuspensionDriverService>()!;

            var g1 = this.WhenAnyValue
            (
                x => x.SelectedWorkflowIndex
            ).Subscribe(x =>
            {
                CurrentWorkflow?.Validate();
                RefreshPrecisionTags();
            });

            _timer.Interval = TimeSpan.FromSeconds(1);
            _timer.Tick += _timer_Tick;

            ShowDialog = new Interaction<MainWindowViewModel, MainWindowViewModel?>();

            this.WhenAnyValue(x => x.ShowAppSettings).Subscribe(async x =>
            {
                if (x)
                {
                    await RefreshComponents();
                }
            });
        }

        private string[] _commonResolutions = [
"0x0",
"0x1250",
"0x1251",
"0x1350",
"0x1351",
"0x1450",
"0x1451",
"0x1550",
"0x1551",
"0x1760",
"0x1761",
"0x1984",
"0x1985",];

        private static readonly string DEFAULT_WORKFLOW = """
{
  "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleWorkflow, MangaJaNaiConverterGui",
  "WorkflowName": "Upscale Manga (Default)",
  "WorkflowIndex": 0,
  "SelectedTabIndex": 0,
  "InputFilePath": "",
  "InputFolderPath": "",
  "OutputFilename": "%filename%-mangajanai",
  "OutputFolderPath": "",
  "OverwriteExistingFiles": false,
  "UpscaleImages": true,
  "UpscaleArchives": true,
  "ResizeHeightAfterUpscale": 2160,
  "ResizeWidthAfterUpscale": 3840,
  "WebpSelected": true,
  "AvifSelected": false,
  "JxlSelected": false,
  "PngSelected": false,
  "JpegSelected": false,
  "UseLosslessCompression": false,
  "LossyCompressionQuality": 80,
  "UseJxlDistance": false,
  "JxlDistance": 1.0,
  "ShowLossySettings": true,
  "ModeScaleSelected": true,
  "UpscaleScaleFactor": 4,
  "ModeWidthSelected": false,
  "ModeHeightSelected": false,
  "ModeFitToDisplaySelected": false,
  "DisplayDevice": "Kobo Elipsa 2E (2023)",
  "DisplayDeviceWidth": 1404,
  "DisplayDeviceHeight": 1872,
  "DisplayPortraitSelected": true,
  "ShowAdvancedSettings": false,
  "GrayscaleDetectionThreshold": 12,
  "Chains": {
    "$type": "Avalonia.Collections.AvaloniaList`1[[MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui]], Avalonia.Base",
    "$values": [
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "1",
        "MinResolution": "0x0",
        "MaxResolution": "0x0",
        "IsGrayscale": false,
        "IsColor": true,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": false,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "2",
        "MinResolution": "0x0",
        "MaxResolution": "0x0",
        "IsGrayscale": false,
        "IsColor": true,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": false,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "3",
        "MinResolution": "0x0",
        "MaxResolution": "0x1250",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "4",
        "MinResolution": "0x0",
        "MaxResolution": "0x1250",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "5",
        "MinResolution": "0x1251",
        "MaxResolution": "0x1350",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1300p_V1_ESRGAN_75k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "6",
        "MinResolution": "0x1251",
        "MaxResolution": "0x1350",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1300p_V1_ESRGAN_75k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "7",
        "MinResolution": "0x1351",
        "MaxResolution": "0x1450",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1400p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "8",
        "MinResolution": "0x1351",
        "MaxResolution": "0x1450",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1400p_V1_ESRGAN_105k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "9",
        "MinResolution": "0x1451",
        "MaxResolution": "0x1550",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1500p_V1_ESRGAN_90k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "10",
        "MinResolution": "0x1451",
        "MaxResolution": "0x1550",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1500p_V1_ESRGAN_105k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "11",
        "MinResolution": "0x1551",
        "MaxResolution": "0x1760",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1600p_V1_ESRGAN_90k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "12",
        "MinResolution": "0x1551",
        "MaxResolution": "0x1760",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1600p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "13",
        "MinResolution": "0x1761",
        "MaxResolution": "0x1984",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_1920p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "14",
        "MinResolution": "0x1761",
        "MaxResolution": "0x1984",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_1920p_V1_ESRGAN_105k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "15",
        "MinResolution": "0x1985",
        "MaxResolution": "0x0",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 0,
        "MaxScaleFactor": 2,
        "ModelFilePath": "2x_MangaJaNai_2048p_V1_ESRGAN_95k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      },
      {
        "$type": "MangaJaNaiConverterGui.ViewModels.UpscaleChain, MangaJaNaiConverterGui",
        "ChainNumber": "16",
        "MinResolution": "0x1985",
        "MaxResolution": "0x0",
        "IsGrayscale": true,
        "IsColor": false,
        "MinScaleFactor": 2,
        "MaxScaleFactor": 0,
        "ModelFilePath": "4x_MangaJaNai_2048p_V1_ESRGAN_70k_fp16.onnx",
        "ModelTileSize": "Auto (Estimate)",
        "AutoAdjustLevels": true,
        "ResizeHeightBeforeUpscale": 0,
        "ResizeWidthBeforeUpscale": 0,
        "ResizeFactorBeforeUpscale": 100.0
      }
    ]
  }
}
""";

        public string[] CommonResolutions
        {
            get => _commonResolutions;
            set => this.RaiseAndSetIfChanged(ref _commonResolutions, value);
        }

        public Interaction<MainWindowViewModel, MainWindowViewModel?> ShowDialog { get; }

        private void _timer_Tick(object? sender, EventArgs e)
        {
            ElapsedTime = ElapsedTime.Add(TimeSpan.FromSeconds(1));
        }

        private CancellationTokenSource? _cancellationTokenSource;
        private Process? _runningProcess = null;
        private readonly IETACalculator _archiveEtaCalculator = new ETACalculator(2, 3.0);
        private readonly IETACalculator _totalEtaCalculator = new ETACalculator(2, 3.0);

        public TimeSpan ArchiveEtr => _archiveEtaCalculator.ETAIsAvailable ? _archiveEtaCalculator.ETR : TimeSpan.FromSeconds(0);
        public string ArchiveEta => _archiveEtaCalculator.ETAIsAvailable ? _archiveEtaCalculator.ETA.ToString("t") : "please wait";

        public TimeSpan TotalEtr => _totalEtaCalculator.ETAIsAvailable ? _totalEtaCalculator.ETR : ArchiveEtr + (ElapsedTime + ArchiveEtr) * (ProgressTotalFiles - (ProgressCurrentFile + 1));

        public string TotalEta => _totalEtaCalculator.ETAIsAvailable ? _totalEtaCalculator.ETA.ToString("t") : _archiveEtaCalculator.ETAIsAvailable ? DateTime.Now.Add(TotalEtr).ToString("t") : "please wait";

        public bool IsInstalled => _updateManagerService.IsInstalled;
        // The user's models folder; the backend also looks in the bundled one.
        [DataMember]
        public string ModelsDirectory => _backendService.UserModelsDirectory;

        private bool _showCheckUpdateButton = true;
        public bool ShowCheckUpdateButton
        {
            get => _showCheckUpdateButton;
            set => this.RaiseAndSetIfChanged(ref _showCheckUpdateButton, value);
        }

        private bool _showApplyButton = false;
        public bool ShowApplyButton
        {
            get => _showApplyButton;
            set
            {
                this.RaiseAndSetIfChanged(ref _showApplyButton, value);
                this.RaisePropertyChanged(nameof(ShowCheckUpdateButton));
            }
        }

        public string AppVersion => _updateManagerService.AppVersion;

        private string _updateStatusText = string.Empty;
        public string UpdateStatusText
        {
            get => _updateStatusText;
            set => this.RaiseAndSetIfChanged(ref _updateStatusText, value);
        }

        // Each tile size is its own TensorRT engine (built once per model on first use), so only a few.
        private string[] _tileSizes = [
            UpscaleChain.DefaultTileLabel,
            "256",
            "384",
            "512",
            "768",
            "1024"];

        public string[] TileSizes
        {
            get => _tileSizes;
            set => this.RaiseAndSetIfChanged(ref _tileSizes, value);
        }

        private string[] _deviceList = [];

        public string[] DeviceList
        {
            get => _deviceList;
            set
            {
                this.RaiseAndSetIfChanged(ref _deviceList, value);
                this.RaisePropertyChanged(nameof(SelectedDeviceIndex));
            }
        }

        // The console's height, dragged with the handle above it.
        private double _consoleHeight = 300;
        [DataMember]
        public double ConsoleHeight
        {
            get => _consoleHeight;
            set => this.RaiseAndSetIfChanged(ref _consoleHeight, value);
        }

        // The workflow sidebar's width, dragged with its splitter (app-wide, not per workflow).
        private double _sidebarWidth = 220;
        [DataMember]
        public double SidebarWidth
        {
            get => _sidebarWidth;
            set => this.RaiseAndSetIfChanged(ref _sidebarWidth, value);
        }

        private bool _autoUpdate = true;
        [DataMember]
        public bool AutoUpdateEnabled
        {
            get => _autoUpdate;
            set => this.RaiseAndSetIfChanged(ref _autoUpdate, value);
        }

        // libaji's native GPU kernels (RTX 30 and newer) for the models that have them, instead of
        // TensorRT engines. On by default; off runs the backend with AJI_NATIVE=off, so every model
        // uses TensorRT. DirectML ignores it.
        private bool _useNativeKernels = true;
        [DataMember]
        public bool UseNativeKernels
        {
            get => _useNativeKernels;
            set => this.RaiseAndSetIfChanged(ref _useNativeKernels, value);
        }

        // Persist independently of the selected backend. Read at child launch.
        private bool _showZludaDebugMessages;
        [DataMember]
        public bool ShowZludaDebugMessages
        {
            get => _showZludaDebugMessages;
            set => this.RaiseAndSetIfChanged(ref _showZludaDebugMessages, value);
        }

        // Which inference backend upscales: Auto (TensorRT-RTX where its component is installed, then
        // TensorRT when it can run, else DirectML), TensorRT, TensorRT-RTX or DirectML. See
        // UpscaleBackends.
        private string _upscaleBackend = UpscaleBackends.Auto;
        [DataMember]
        public string UpscaleBackend
        {
            get => _upscaleBackend;
            set
            {
                this.RaiseAndSetIfChanged(ref _upscaleBackend, value);
                this.RaisePropertyChanged(nameof(AutoBackendSelected));
                this.RaisePropertyChanged(nameof(TensorRtBackendSelected));
                this.RaisePropertyChanged(nameof(TensorRtRtxBackendSelected));
                this.RaisePropertyChanged(nameof(DirectMlBackendSelected));
                this.RaisePropertyChanged(nameof(ZludaBackendSelected));
            }
        }

        public bool AutoBackendSelected => UpscaleBackends.Normalize(UpscaleBackend) == UpscaleBackends.Auto;
        public bool TensorRtBackendSelected => UpscaleBackend == UpscaleBackends.TensorRt;
        public bool TensorRtRtxBackendSelected => UpscaleBackend == UpscaleBackends.TensorRtRtx;
        public bool DirectMlBackendSelected => UpscaleBackend == UpscaleBackends.DirectMl;
        public bool ZludaBackendSelected => UpscaleBackends.ZludaAvailable && UpscaleBackend == UpscaleBackends.Zluda;

        public async Task SetBackendAuto() => await SetBackend(UpscaleBackends.Auto);
        public async Task SetBackendTensorRt() => await SetBackend(UpscaleBackends.TensorRt);
        public async Task SetBackendTensorRtRtx() => await SetBackend(UpscaleBackends.TensorRtRtx);
        public async Task SetBackendDirectMl() => await SetBackend(UpscaleBackends.DirectMl);
        public async Task SetBackendZluda() => await SetBackend(UpscaleBackends.Zluda);

        private async Task SetBackend(string backend)
        {
            UpscaleBackend = backend;
            await RefreshDevices();
        }

        // The backend the device list belongs to (Auto resolves to the one it found devices on).
        private string _deviceBackend = "tensorrt";
        private string[] _deviceIds = [];
        private string[] _deviceNames = [];
        // Each listed device's CUDA compute capability ("8.9"; null on DirectML).
        private string?[] _deviceComputeCapabilities = [];
        private bool _refreshingDevices;
        private bool _devicesListed;

        private int _selectedDeviceIndex;
        [DataMember]
        public int SelectedDeviceIndex
        {
            get => _selectedDeviceIndex;
            set
            {
                var changed = _selectedDeviceIndex != value;
                this.RaiseAndSetIfChanged(ref _selectedDeviceIndex, value);
                if (value >= 0 && value < DeviceList.Length)
                {
                    SelectedDeviceName = _deviceNames[value];
                    SelectedDeviceId = _deviceIds[value];
                    // A device picked in the list (RefreshDevices does this itself once it's done).
                    if (changed && !_refreshingDevices)
                    {
                        OnBackendContextChanged();
                    }
                }
            }
        }

        // The --backend an upscale runs with (see UpscaleBackends.UpscaleBackend).
        private string CliBackend => UpscaleBackends.UpscaleBackend(UpscaleBackend, _deviceIds.Length > 0 ? _deviceBackend : null);

        private string? SelectedComputeCapability =>
            _selectedDeviceIndex >= 0 && _selectedDeviceIndex < _deviceComputeCapabilities.Length ? _deviceComputeCapabilities[_selectedDeviceIndex] : null;

        // bf16 models run here: TensorRT or TensorRT-RTX on a device of compute capability 8.0+.
        public bool Bf16Runnable => ModelVariants.Bf16Runnable(CliBackend, SelectedComputeCapability);

        // Upscales run on DirectML: chosen, or what Auto found devices on.
        public bool BackendIsDirectMl =>
            UpscaleBackends.Normalize(UpscaleBackend) == UpscaleBackends.DirectMl || CliBackend == UpscaleBackends.CliDirectMl;

        // ---- model variants ------------------------------------------------------------------

        private bool _applyingModelVariants;

        // The variant rule (ModelVariants.Resolve) over every workflow's chains, for the installed
        // models and the backend and device: on load, whenever the models, the backend or the device
        // change, and after a model is picked. A chain whose model moves shows its new model.
        public void ApplyModelVariants()
        {
            if (Workflows is null || _backendService is null)
            {
                return;
            }
            var installed = _backendService.AllModels.ToList();
            var bf16 = Bf16Runnable;
            var directMl = BackendIsDirectMl || ZludaBackendSelected;

            _applyingModelVariants = true;
            try
            {
                foreach (var chain in Workflows.SelectMany(w => w.Chains ?? []))
                {
                    chain.ApplyVariant(ModelVariants.Resolve(chain.ModelFilePath, installed, bf16, directMl));
                }
            }
            finally
            {
                _applyingModelVariants = false;
            }

            // Then the model list, filtered once the backend and device are known (before that, all
            // installed models). Each chain's picker follows it, holding on to the chain's model.
            var picker = _devicesListed ? ModelVariants.PickerModels(installed, bf16, directMl) : installed;
            if (!PickerModels.SequenceEqual(picker))
            {
                PickerModels.Clear();
                PickerModels.AddRange(picker);
            }
            RefreshPrecisionTags();
            CurrentWorkflow?.Validate();
        }

        // The models the chains' pickers list (ModelVariants.PickerModels), shared by every chain and
        // updated in place; every installed model until the first device list.
        private AvaloniaList<string>? _pickerModels;
        public AvaloniaList<string> PickerModels => _pickerModels ??= new AvaloniaList<string>(_backendService?.AllModels ?? []);

        // The backend or device changed: what runs where, and the hints that depend on it.
        private void OnBackendContextChanged()
        {
            UpdateBackendSetupHint();
            RebuildComponents();
            ApplyModelVariants();
        }

        internal void OnChainModelChanged(UpscaleChain chain)
        {
            if (_applyingModelVariants || CurrentWorkflow?.Chains?.Contains(chain) != true)
            {
                return;
            }
            RefreshPrecisionTag(chain);
            CurrentWorkflow.Validate();
            // A picked model goes through the variant rule too (the list only offers the variant it
            // picks, so this moves only a model that got there otherwise). After the ComboBox's
            // write-back, so the ComboBox shows the move.
            if (_backendService != null && _devicesListed)
            {
                var picked = chain.ModelFilePath;
                var choice = ModelVariants.Resolve(picked, _backendService.AllModels, Bf16Runnable, BackendIsDirectMl || ZludaBackendSelected);
                if (choice.Model != picked)
                {
                    Dispatcher.UIThread.Post(() =>
                    {
                        if (chain.ModelFilePath == picked)
                        {
                            chain.ApplyVariant(choice);
                        }
                    });
                }
            }
        }

        // Why a chain's model can't run on this backend, as a validation message; null if it can.
        // On DirectML a bf16 model of a shipped family can't run, and the variant rule moves it to an
        // installed fp16 or fp32 variant: this is the case where none is installed.
        public string? ModelVariantProblem(UpscaleChain chain)
        {
            if (_backendService is null || (!BackendIsDirectMl && !ZludaBackendSelected))
            {
                return null;
            }
            var choice = ModelVariants.Resolve(chain.ModelFilePath, _backendService.AllModels, false, true);
            return choice.MissingPack is string pack
                ? $"Chain {chain.ChainNumber}'s model {chain.ModelFilePath} is bf16, which {(ZludaBackendSelected ? "ZLUDA" : "DirectML")} can't run. Install the \"{ComponentItem.TitleOf(pack)}\" component in App Settings > Components, or choose another backend."
                : null;
        }

        // A chain's model that isn't installed (and that the variant rule can't replace with an
        // installed variant), as a validation message; null if it is, or for none / No Model.
        public string? ModelNotInstalledProblem(UpscaleChain chain)
        {
            var model = chain.ModelFilePath;
            if (_backendService is null || string.IsNullOrWhiteSpace(model) || model == BackendService.NoModel)
            {
                return null;
            }
            var installed = _backendService.AllModels;
            var runs = ModelVariants.Resolve(model, installed, Bf16Runnable, BackendIsDirectMl).Model;
            if (installed.Contains(runs, StringComparer.OrdinalIgnoreCase))
            {
                return null;
            }
            return $"Chain {chain.ChainNumber}'s model {model} isn't installed. Add it to the models folder (App Settings > Models), or choose another model. PyTorch models (.pth, .safetensors) need converting to ONNX first: {UpscaleChain.ConvertModelsUrl}";
        }

        // ---- precision tags --------------------------------------------------------------------
        // mangajanai_upscale --model-info per model file, backend and device, cached; run off the UI
        // thread, a couple at a time. A failed query is cached too (as no tag), until components change.

        private readonly ConcurrentDictionary<string, Task<ModelInfo?>> _modelInfoCache = new();
        private readonly SemaphoreSlim _modelInfoGate = new(2);
        private static readonly TimeSpan ModelInfoTimeout = TimeSpan.FromSeconds(60);

        // The tags of the shown workflow's chains (another workflow's refresh when it's shown).
        public void RefreshPrecisionTags()
        {
            foreach (var chain in CurrentWorkflow?.Chains ?? [])
            {
                RefreshPrecisionTag(chain);
            }
        }

        private void RefreshPrecisionTag(UpscaleChain chain)
        {
            // Until the first device list, the backend and device a tag depends on aren't known.
            if (_backendService is null || !_devicesListed)
            {
                return;
            }
            string? key = null;
            string? path = _backendService.IsBackendInstalled ? _backendService.ResolveModelPath(chain.ModelFilePath) : null;
            string? backend = null;
            string? device = null;
            if (path != null)
            {
                try
                {
                    var file = new FileInfo(path);
                    backend = CliBackend == UpscaleBackends.CliAuto ? null : CliBackend;
                    device = backend != null && _deviceIds.Length > 0 && !string.IsNullOrEmpty(SelectedDeviceId) ? SelectedDeviceId : null;
                    key = string.Join("|", path, file.Length, file.LastWriteTimeUtc.Ticks, backend, device);
                }
                catch (Exception ex)
                {
                    Debug.WriteLine(ex);
                }
            }
            if (key is null)
            {
                chain.PrecisionQueryKey = null;
                chain.SetPrecision(null, null);
                return;
            }
            if (chain.PrecisionQueryKey == key)
            {
                return; // already shown, or on its way
            }
            chain.PrecisionQueryKey = key;
            var query = _modelInfoCache.GetOrAdd(key, _ => Task.Run(() => QueryModelInfo(path!, backend, device)));
            if (query.IsCompletedSuccessfully)
            {
                chain.SetPrecision(query.Result?.Precision, query.Result?.Hint);
                return;
            }
            chain.SetPrecision(null, null);
            _ = ShowPrecisionWhenDone(chain, key, query);
        }

        private static async Task ShowPrecisionWhenDone(UpscaleChain chain, string key, Task<ModelInfo?> query)
        {
            ModelInfo? info = null;
            try
            {
                info = await query.ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                Debug.WriteLine(ex);
            }
            Dispatcher.UIThread.Post(() =>
            {
                if (chain.PrecisionQueryKey == key)
                {
                    chain.SetPrecision(info?.Precision, info?.Hint);
                }
            });
        }

        private async Task<ModelInfo?> QueryModelInfo(string path, string? backend, string? device)
        {
            await _modelInfoGate.WaitAsync().ConfigureAwait(false);
            try
            {
                var args = new List<string> { "--model-info", path };
                if (backend != null)
                {
                    args.AddRange(["--backend", backend]);
                }
                args.AddRange(["--aji-dir", _backendService.InferenceDirectory]);
                if (device != null)
                {
                    args.AddRange(["--device", device]);
                }
                return ModelInfo.Parse(await RunBackendQuery(ModelInfoTimeout, [.. args]).ConfigureAwait(false));
            }
            catch (Exception ex)
            {
                Debug.WriteLine(ex);
                return null;
            }
            finally
            {
                _modelInfoGate.Release();
            }
        }

        // ---- backend setup check -----------------------------------------------------------------
        // NVIDIA devices TensorRT or TensorRT-RTX can use, as Auto finds them (null until known): from
        // Auto's own device list, or asked once in the background when DirectML is chosen.
        private List<BackendDevice>? _nvidiaDevices;
        private string? _nvidiaDevicesBackend;
        private bool _probingNvidiaDevices;

        private string? _backendSetupHint;
        public string? BackendSetupHint
        {
            get => _backendSetupHint;
            set
            {
                this.RaiseAndSetIfChanged(ref _backendSetupHint, value);
                this.RaisePropertyChanged(nameof(ShowBackendSetupHint));
            }
        }

        public bool ShowBackendSetupHint => !string.IsNullOrEmpty(BackendSetupHint);

        private void UpdateBackendSetupHint() =>
            BackendSetupHint = UpscaleBackends.FasterBackendHint(UpscaleBackend, _nvidiaDevices, _nvidiaDevicesBackend, SelectedDeviceId);

        private async Task ProbeNvidiaDevices()
        {
            if (_probingNvidiaDevices || _backendService is null)
            {
                return;
            }
            _probingNvidiaDevices = true;
            try
            {
                foreach (var b in UpscaleBackends.DeviceQueryOrder(UpscaleBackends.Auto, _backendService.IsTensorRtRtxInstalled)
                    .Where(b => b != UpscaleBackends.CliDirectMl))
                {
                    var devices = UpscaleBackends.SplitDevices(b, await ListDevices(b)).Usable;
                    if (devices.Count > 0)
                    {
                        _nvidiaDevices = devices;
                        _nvidiaDevicesBackend = b;
                        break;
                    }
                }
                _nvidiaDevices ??= [];
            }
            finally
            {
                _probingNvidiaDevices = false;
            }
            UpdateBackendSetupHint();
        }

        // The selected device's id: the card's PCI address (animejanai-inference 0.18.2+), the same on
        // both backends and across reboots. It changes only when the card moves slot, and older
        // releases' DirectML ids changed every boot: a saved id that's gone falls back to
        // SelectedDeviceIndex and SelectedDeviceName.
        private string? _selectedDeviceId;
        [DataMember]
        public string? SelectedDeviceId
        {
            get => _selectedDeviceId;
            set => this.RaiseAndSetIfChanged(ref _selectedDeviceId, value);
        }

        // The version this state was last used with, so an update can refresh components once.
        private string? _lastRunVersion;
        [DataMember]
        public string? LastRunVersion
        {
            get => _lastRunVersion;
            set => this.RaiseAndSetIfChanged(ref _lastRunVersion, value);
        }

        // The selected device's name (as the backend lists it, without the label's id suffix).
        private string? _selectedDeviceName;
        [DataMember]
        public string? SelectedDeviceName
        {
            get => _selectedDeviceName;
            set => this.RaiseAndSetIfChanged(ref _selectedDeviceName, value);
        }


        private bool _upscaling = false;
        [IgnoreDataMember]
        public bool Upscaling
        {
            get => _upscaling;
            set
            {
                this.RaiseAndSetIfChanged(ref _upscaling, value);
                this.RaisePropertyChanged(nameof(UpscaleEnabled));
                this.RaisePropertyChanged(nameof(LeftStatus));
                this.RaisePropertyChanged(nameof(AllowComponentChanges));
                this.RaisePropertyChanged(nameof(AllowStorageChanges));
                this.RaisePropertyChanged(nameof(AllowSharedStorageChanges));
                this.RaisePropertyChanged(nameof(PauseEnabled));
                this.RaisePropertyChanged(nameof(ContinueEnabled));
            }
        }

        private string _validationText = string.Empty;
        public string ValidationText
        {
            get => _validationText;
            set
            {
                this.RaiseAndSetIfChanged(ref _validationText, value);
                this.RaisePropertyChanged(nameof(LeftStatus));
            }
        }

        private string _backendSetupMainStatus = string.Empty;
        public string BackendSetupMainStatus
        {
            get => this._backendSetupMainStatus;
            set
            {
                this.RaiseAndSetIfChanged(ref _backendSetupMainStatus, value);
            }
        }

        public string BackendSetupSubStatusText => string.Join("\n", BackendSetupSubStatusQueue);

        private static readonly int BACKEND_SETUP_SUB_STATUS_QUEUE_CAPACITY = 50;

        private ConcurrentQueue<string> _backendSetupSubStatusQueue = new();
        public ConcurrentQueue<string> BackendSetupSubStatusQueue
        {
            get => this._backendSetupSubStatusQueue;
            set
            {
                this.RaiseAndSetIfChanged(ref _backendSetupSubStatusQueue, value);
                this.RaisePropertyChanged(nameof(BackendSetupSubStatusText));
            }
        }

        public string ConsoleText => string.Join("\n", ConsoleQueue);

        private static readonly int CONSOLE_QUEUE_CAPACITY = 1000;

        private ConcurrentQueue<string> _consoleQueue = new();
        public ConcurrentQueue<string> ConsoleQueue
        {
            get => this._consoleQueue;
            set
            {
                this.RaiseAndSetIfChanged(ref _consoleQueue, value);
                this.RaisePropertyChanged(nameof(ConsoleText));
            }
        }

        private bool _showConsole = false;
        public bool ShowConsole
        {
            get => _showConsole;
            set => this.RaiseAndSetIfChanged(ref _showConsole, value);
        }

        private bool _showAppSettings = false;
        public bool RequestShowAppSettings
        {
            get => _showAppSettings;
            set
            {
                this.RaiseAndSetIfChanged(ref _showAppSettings, value);
                this.RaisePropertyChanged(nameof(ShowAppSettings));
                this.RaisePropertyChanged(nameof(ShowMainForm));
            }
        }

        private bool _isExtractingBackend = true;
        public bool IsExtractingBackend
        {
            get => _isExtractingBackend;
            set
            {
                this.RaiseAndSetIfChanged(ref _isExtractingBackend, value);
                this.RaisePropertyChanged(nameof(RequestShowAppSettings));
                this.RaisePropertyChanged(nameof(ShowMainForm));
            }
        }

        public bool ShowAppSettings => RequestShowAppSettings && !IsExtractingBackend;

        public bool ShowMainForm => !RequestShowAppSettings && !IsExtractingBackend;

        private bool _showEstimates = false;
        public bool ShowEstimates
        {
            get => _showEstimates;
            set => this.RaiseAndSetIfChanged(ref _showEstimates, value);
        }

        private string _inputStatusText = string.Empty;
        public string InputStatusText
        {
            get => _inputStatusText;
            set
            {
                this.RaiseAndSetIfChanged(ref _inputStatusText, value);
                this.RaisePropertyChanged(nameof(LeftStatus));
            }
        }

        public string LeftStatus =>
            Paused && PauseReleased ? "Paused: the GPU memory is free. Resume to continue the upscale, or cancel it." :
            Paused ? "Pausing once the image in progress is done..." :
            !string.IsNullOrEmpty(EngineStatusText) ? EngineStatusText :
            !CurrentWorkflow.Valid ? ValidationText.Replace("\n", " ") : $"{InputStatusText} selected for upscaling.";

        private int _progressCurrentFile = 0;
        public int ProgressCurrentFile
        {
            get => _progressCurrentFile;
            set => this.RaiseAndSetIfChanged(ref _progressCurrentFile, value);
        }

        private int _progressTotalFiles = 0;
        public int ProgressTotalFiles
        {
            get => _progressTotalFiles;
            set => this.RaiseAndSetIfChanged(ref _progressTotalFiles, value);
        }

        private int _progressCurrentFileInCurrentArchive = 0;
        public int ProgressCurrentFileInArchive
        {
            get => _progressCurrentFileInCurrentArchive;
            set => this.RaiseAndSetIfChanged(ref _progressCurrentFileInCurrentArchive, value);
        }

        private int _progressTotalFilesInCurrentArchive = 0;
        public int ProgressTotalFilesInCurrentArchive
        {
            get => _progressTotalFilesInCurrentArchive;
            set => this.RaiseAndSetIfChanged(ref _progressTotalFilesInCurrentArchive, value);
        }

        private bool _showArchiveProgressBar = false;
        public bool ShowArchiveProgressBar
        {
            get => _showArchiveProgressBar;
            set => this.RaiseAndSetIfChanged(ref _showArchiveProgressBar, value);
        }

        public bool UpscaleEnabled => CurrentWorkflow.Valid && !Upscaling;

        // Pause: the CLI (--control stdin) finishes the image it's on, then unloads its models, which
        // frees the GPU memory, and says PAUSED; Resume loads them again from the engine cache. The
        // clock stops meanwhile. A pause during an engine build takes effect once the build is done.
        private bool _paused;
        public bool Paused
        {
            get => _paused;
            set
            {
                this.RaiseAndSetIfChanged(ref _paused, value);
                this.RaisePropertyChanged(nameof(PauseEnabled));
                this.RaisePropertyChanged(nameof(LeftStatus));
            }
        }

        // The CLI said PAUSED: its models are unloaded.
        private bool _pauseReleased;
        public bool PauseReleased
        {
            get => _pauseReleased;
            set
            {
                this.RaiseAndSetIfChanged(ref _pauseReleased, value);
                this.RaisePropertyChanged(nameof(LeftStatus));
            }
        }

        public bool PauseEnabled => Upscaling;

        public void TogglePause()
        {
            if (_runningProcess is not Process process || !Upscaling)
            {
                return;
            }
            try
            {
                process.StandardInput.WriteLine(Paused ? "RESUME" : "PAUSE");
                process.StandardInput.Flush();
            }
            catch
            {
                return; // the run just ended
            }
            if (Paused)
            {
                Paused = false;
                PauseReleased = false;
                _archiveEtaCalculator.Reset();
                _totalEtaCalculator.Reset();
                _timer.Start();
            }
            else
            {
                Paused = true;
                _timer.Stop();
            }
        }

        // An upscale that didn't finish (canceled, the app closed, a crash): when it started (Unix
        // seconds) and which workflow it was. Set when a run starts and cleared when one finishes, so
        // Continue can run it again keeping the files it already saved, even when overwriting
        // (the CLI's --skip-written-since). Kept here rather than in the workflow, so exported
        // workflows don't carry it.
        private long? _interruptedRunSince;
        [DataMember]
        public long? InterruptedRunSince
        {
            get => _interruptedRunSince;
            set
            {
                this.RaiseAndSetIfChanged(ref _interruptedRunSince, value);
                this.RaisePropertyChanged(nameof(ContinueEnabled));
            }
        }

        private int _interruptedRunWorkflow;
        [DataMember]
        public int InterruptedRunWorkflow
        {
            get => _interruptedRunWorkflow;
            set
            {
                this.RaiseAndSetIfChanged(ref _interruptedRunWorkflow, value);
                this.RaisePropertyChanged(nameof(ContinueEnabled));
            }
        }

        // What the interrupted run upscaled: its input (file or folder) and output folder. Continue
        // shows only while the workflow still points there, so it goes away once the user sets up a
        // different job.
        private string _interruptedRunJob = string.Empty;
        [DataMember]
        public string InterruptedRunJob
        {
            get => _interruptedRunJob;
            set
            {
                this.RaiseAndSetIfChanged(ref _interruptedRunJob, value);
                this.RaisePropertyChanged(nameof(ContinueEnabled));
            }
        }

        public static string JobOf(UpscaleWorkflow w)
        {
            static string Full(string p)
            {
                try { return string.IsNullOrEmpty(p) ? "" : Path.TrimEndingDirectorySeparator(Path.GetFullPath(p)); } catch { return p; }
            }
            var input = w.SelectedTabIndex == 0 ? $"file:{Full(w.InputFilePath)}" : $"folder:{Full(w.InputFolderPath)}";
            var job = $"{input}\n{Full(w.OutputFolderPath)}";
            return OperatingSystem.IsWindows() ? job.ToLowerInvariant() : job;
        }

        public bool ContinueEnabled => !Upscaling && CurrentWorkflow?.Valid == true && InterruptedRunSince != null &&
            InterruptedRunWorkflow == SelectedWorkflowIndex && InterruptedRunJob == JobOf(CurrentWorkflow);

        public Task ContinueUpscale() => Upscale(resume: true);

        private TimeSpan _elapsedTime = TimeSpan.FromSeconds(0);
        public TimeSpan ElapsedTime
        {
            get => _elapsedTime;
            set
            {
                this.RaiseAndSetIfChanged(ref _elapsedTime, value);
            }
        }

        private AvaloniaList<UpscaleWorkflow>? _workflows;
        [DataMember]
        public AvaloniaList<UpscaleWorkflow>? Workflows
        {
            get => _workflows;
            set => this.RaiseAndSetIfChanged(ref _workflows, value);
        }

        public AvaloniaList<UpscaleWorkflow> CustomWorkflows => new(Workflows.Skip(1).ToList());

        private int _selectedWorkflowIndex = 0;
        [DataMember]
        public int SelectedWorkflowIndex
        {
            get => _selectedWorkflowIndex;
            set
            {
                this.RaiseAndSetIfChanged(ref _selectedWorkflowIndex, value);
                this.RaisePropertyChanged(nameof(CurrentWorkflow));
                this.RaisePropertyChanged(nameof(CurrentWorkflow.ActiveWorkflow));
                this.RaisePropertyChanged(nameof(ContinueEnabled));
            }
        }

        public UpscaleWorkflow? CurrentWorkflow
        {
            get => Workflows?[SelectedWorkflowIndex];
            set
            {
                if (Workflows != null)
                {
                    Workflows[SelectedWorkflowIndex] = value;
                    this.RaisePropertyChanged(nameof(CurrentWorkflow));
                    this.RaisePropertyChanged(nameof(CustomWorkflows));
                }
            }
        }

        public void HandleWorkflowSelected(int workflowIndex)
        {
            SelectedWorkflowIndex = workflowIndex;
            RequestShowAppSettings = false;
        }

        public void HandleAppSettingsSelected()
        {
            RequestShowAppSettings = true;
            _ = RefreshStorage();
        }

        public void CloseAppSettings()
        {
            RequestShowAppSettings = false;
        }

        // ---- component manager (App Settings) ------------------------------------------------

        private bool _componentsBusy = false;
        public bool ComponentsBusy
        {
            get => _componentsBusy;
            set
            {
                this.RaiseAndSetIfChanged(ref _componentsBusy, value);
                this.RaisePropertyChanged(nameof(AllowComponentChanges));
                this.RaisePropertyChanged(nameof(AllowStorageChanges));
                this.RaisePropertyChanged(nameof(AllowSharedStorageChanges));
            }
        }

        public bool AllowComponentChanges => !ComponentsBusy && !Upscaling;

        private AvaloniaList<ComponentItem> _components = [];
        public AvaloniaList<ComponentItem> Components
        {
            get => _components;
            set => this.RaiseAndSetIfChanged(ref _components, value);
        }

        private string _gpuStatusText = string.Empty;
        public string GpuStatusText
        {
            get => _gpuStatusText;
            set => this.RaiseAndSetIfChanged(ref _gpuStatusText, value);
        }

        private string _componentStatusText = string.Empty;
        public string ComponentStatusText
        {
            get => _componentStatusText;
            set => this.RaiseAndSetIfChanged(ref _componentStatusText, value);
        }

        public async Task RefreshComponents()
        {
            try
            {
                var output = await _updateManagerService.GetComponentsJsonAsync();
                if (string.IsNullOrWhiteSpace(output))
                {
                    return;
                }
                var (json, messages) = ComponentsOutput.Split(output);
                if (json is null)
                {
                    ComponentStatusText = $"Could not read components: {(messages.Count > 0 ? messages[^1] : "no output")}";
                    return;
                }
                var root = Newtonsoft.Json.Linq.JObject.Parse(json);
                var notes = ComponentsOutput.Notes((root["notes"] as Newtonsoft.Json.Linq.JArray)?.Select(x => (string?)x), messages);
                var gpu = root["gpu"];
                bool nvidia = (bool?)gpu?["nvidia"] ?? false;
                var gpuName = (string?)gpu?["name"] ?? "";
                var sm = (string?)gpu?["sm"] ?? "";
                // unsupported: NVIDIA GPUs too old for TensorRT, which "nvidia" leaves out (newer updaters)
                var unsupported = (string?)gpu?["unsupported"] ?? "";
                GpuStatusText = GpuStatus(nvidia, gpuName, sm, unsupported, UpscaleBackends.DirectMlAvailable);

                var packs = new List<ComponentItem>();
                foreach (var p in (Newtonsoft.Json.Linq.JArray?)root["packs"] ?? [])
                {
                    packs.Add(new ComponentItem((string?)p["name"] ?? "", (long?)p["bytes"] ?? 0,
                        (bool?)p["installed"] ?? false, (bool?)p["recommended"] ?? false));
                }
                _allComponents = packs;
                _gpuNvidia = nvidia;
                RebuildComponents();
                if (notes.Count > 0)
                {
                    ComponentStatusText = string.Join(" ", notes);
                }
            }
            catch (Exception ex)
            {
                ComponentStatusText = $"Could not read components: {ex.Message}";
            }
        }

        // App Settings' GPU line, from the updater's --components --json "gpu".
        public static string GpuStatus(bool nvidia, string gpuName, string sm, string unsupported, bool windows)
        {
            var tooOld = unsupported == "" ? ""
                : $"{unsupported} is too old for TensorRT (it needs an RTX 20 / GTX 16 series or newer)";
            if (nvidia)
            {
                return tooOld == "" ? $"{gpuName} ({sm})" : $"{gpuName} ({sm}). {tooOld}, so TensorRT leaves it out.";
            }
            if (tooOld != "")
            {
                return windows
                    ? $"{tooOld} — using the built-in DirectML engine."
                    : $"{tooOld}. On Linux, MangaJaNai GUI needs one (TensorRT).";
            }
            return windows
                ? "No NVIDIA GPU detected — using the built-in DirectML engine."
                : "No NVIDIA GPU detected. On Linux, MangaJaNai GUI needs an NVIDIA GPU (TensorRT).";
        }

        // Every pack the updater lists, and whether it found an NVIDIA GPU (the last RefreshComponents).
        private List<ComponentItem> _allComponents = [];
        private bool _gpuNvidia;

        // Only surface packs relevant to this machine: what it uses (recommended) or already has
        // (installed, so it can be removed), plus the TensorRT-RTX pack on any NVIDIA GPU (it's only
        // recommended on RTX 20 / GTX 16 series and newer) and the fp32 DAT2/HAT models while upscales
        // run on DirectML. Kernel packs for other GPU generations stay hidden; the updater CLI still
        // lists them all. Rebuilt when the backend changes too.
        private void RebuildComponents()
        {
            var directMl = BackendIsDirectMl;
            Components = new AvaloniaList<ComponentItem>(
                _allComponents.Where(c => ComponentItem.IsShown(c.Name, c.Installed, c.Recommended, _gpuNvidia, directMl)));
        }

        public async Task InstallComponent(ComponentItem item)
        {
            await RunComponentCommand(item, $"--install {item.Name}", $"Installing {item.Title}...");
        }

        public async Task RemoveComponent(ComponentItem item)
        {
            await RunComponentCommand(item, $"--remove {item.Name}", $"Removing {item.Title}...");
        }

        private async Task RunComponentCommand(ComponentItem item, string arguments, string status)
        {
            if (item is null || ComponentsBusy)
            {
                return;
            }
            ComponentsBusy = true;
            ComponentStatusText = status;
            try
            {
                await _updateManagerService.RunUpdaterStreamingAsync(arguments, line => ComponentStatusText = line);
            }
            catch (Exception ex) { ComponentStatusText = ex.Message; }
            ComponentsBusy = false;
            // Components change what runs: the models, the backends and what --model-info reports.
            _modelInfoCache.Clear();
            _nvidiaDevices = null;
            _backendService.RefreshModels();
            await RefreshComponents();
            await RefreshDevices(); // and the variant rule and model list for the models now installed
            await RefreshStorage(); // what's installed in the store, and its size
        }




        public Task RunUpscale() => Upscale(resume: false);

        private async Task Upscale(bool resume)
        {
            _cancellationTokenSource = new CancellationTokenSource();
            var ct = _cancellationTokenSource.Token;

            // A fresh run starts the clock for Continue; continuing keeps the first run's start, so
            // files saved by every attempt so far are kept.
            if (!resume || !ContinueEnabled)
            {
                InterruptedRunSince = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                InterruptedRunWorkflow = SelectedWorkflowIndex;
                InterruptedRunJob = JobOf(CurrentWorkflow);
            }
            var since = InterruptedRunSince.Value;

            await RefreshStorage();
            if (StorageMissing)
            {
                ConsoleQueueEnqueue(StoreLocation.MissingMessage(StorageFolderText));
                return;
            }
            if (resume)
            {
                CheckInputs(since); // the progress total: what's left
            }

            var task = Task.Run(async () =>
            {
                // The backend reads its settings from the saved state file.
                _suspensionDriverService.SuspensionDriver.SaveState(this);
                ElapsedTime = TimeSpan.FromSeconds(0);
                ShowEstimates = true;
                _archiveEtaCalculator.Reset();
                _totalEtaCalculator.Reset();
                ct.ThrowIfCancellationRequested();
                ConsoleQueueClear();
                BackendFallbackText = string.Empty;
                ModelHintText = string.Empty;
                Upscaling = true;
                ProgressCurrentFile = 0;
                ProgressCurrentFileInArchive = 0;
                ShowArchiveProgressBar = false;

                if (!_backendService.IsBackendInstalled)
                {
                    ConsoleQueueEnqueue($"The upscaling engine is missing ({_backendService.BackendExePath}). Install it from App Settings > Components.");
                    return;
                }
                // TensorRT chosen with only NVIDIA GPUs too old for it: say so now, not as a failed
                // engine build (and before asking for components that wouldn't help).
                if (_deviceIds.Length == 0 && _tooOldGpuMessage is string tooOld)
                {
                    ConsoleQueueEnqueue(tooOld);
                    return;
                }
                if (MissingBackendComponents() is string missing)
                {
                    ConsoleQueueEnqueue(missing);
                    return;
                }
                if (ZludaBackendSelected && _deviceIds.Length == 0)
                {
                    ConsoleQueueEnqueue("No ZLUDA device detected. Check App Settings > Device and the runtime paths.");
                    return;
                }
                Directory.CreateDirectory(_backendService.EngineCacheDirectory);
                var args = new List<string>
                {
                    "--settings", _backendService.AppStatePath,
                    "--aji-dir", _backendService.InferenceDirectory,
                    "--backend", CliBackend,
                    "--cache-dir", _backendService.EngineCacheDirectory,
                };
                foreach (var dir in _backendService.ModelsDirectories)
                {
                    args.AddRange(["--models-dir", dir]);
                }
                if (_deviceIds.Length > 0 && !string.IsNullOrEmpty(SelectedDeviceId))
                {
                    args.AddRange(["--device", SelectedDeviceId]);
                }
                if (resume)
                {
                    args.AddRange(["--skip-written-since", since.ToString(System.Globalization.CultureInfo.InvariantCulture)]);
                }
                args.AddRange(["--control", "stdin"]); // Pause
                ConsoleQueueEnqueue($"Upscaling with: {_backendService.BackendExePath} {string.Join(' ', args.Select(a => a.Contains(' ') ? $"\"{a}\"" : a))}");
                var exitCode = await RunCommand(args);

                // Finished on its own: nothing left to continue. Canceled or failed: Continue stays.
                if (!ct.IsCancellationRequested && exitCode == 0)
                {
                    InterruptedRunSince = null;
                    _suspensionDriverService.SuspensionDriver.SaveState(this);
                }

                CurrentWorkflow.Valid = true;
            }, ct);

            try
            {
                _timer.Start();
                await task;
                _timer.Stop();
                CurrentWorkflow.Validate();
            }
            catch (OperationCanceledException e)
            {
                _timer.Stop();
                Console.WriteLine($"{nameof(OperationCanceledException)} thrown with message: {e.Message}");
                Upscaling = false;
            }
            finally
            {
                _timer.Stop();
                _cancellationTokenSource.Dispose();
                Paused = false;
                PauseReleased = false;
                Upscaling = false;
            }
        }

        public void CancelUpscale()
        {
            try
            {
                _cancellationTokenSource?.Cancel();
                if (_runningProcess != null && !_runningProcess.HasExited)
                {
                    // Kill the process (a paused one too: it ends as it is)
                    _runningProcess.Kill(true);
                    _runningProcess = null; // Clear the reference to the terminated process
                }
                Paused = false;
                PauseReleased = false;
                CurrentWorkflow.Validate();
            }
            catch { }
        }


        // keepSince: count for Continue, which also keeps outputs written since then (Unix seconds).
        public void CheckInputs(long? keepSince = null)
        {
            if (CurrentWorkflow.Valid && !Upscaling)
            {
                var overwriteText = CurrentWorkflow.OverwriteExistingFiles ? "overwritten" : "skipped";
                // Whether the run writes this output, as the CLI decides it.
                bool Redo(string path) => !File.Exists(path) || (CurrentWorkflow.OverwriteExistingFiles &&
                    !(keepSince is long since && new DateTimeOffset(File.GetLastWriteTimeUtc(path)).ToUnixTimeMilliseconds() >= since * 1000));

                // input file
                if (CurrentWorkflow.SelectedTabIndex == 0)
                {
                    StringBuilder status = new();
                    var skipFiles = 0;



                    if (IMAGE_EXTENSIONS.Any(x => CurrentWorkflow.InputFilePath.ToLower().EndsWith(x)))
                    {
                        var outputFilePath = Path.Join(
                                                    Path.GetFullPath(CurrentWorkflow.OutputFolderPath),
                                                    CurrentWorkflow.OutputFilename.Replace("%filename%", Path.GetFileNameWithoutExtension(CurrentWorkflow.InputFilePath))) + $".{CurrentWorkflow.ImageFormat}";
                        if (File.Exists(outputFilePath))
                        {
                            status.Append($" (1 image already exists and will be {overwriteText})");
                            if (!Redo(outputFilePath))
                            {
                                skipFiles++;
                            }
                        }
                    }
                    else if (ARCHIVE_EXTENSIONS.Any(x => CurrentWorkflow.InputFilePath.ToLower().EndsWith(x)))
                    {
                        var outputFilePath = Path.Join(Path.GetFullPath(CurrentWorkflow.OutputFolderPath),
                            CurrentWorkflow.OutputFilename.Replace("%filename%", Path.GetFileNameWithoutExtension(CurrentWorkflow.InputFilePath))) + ".cbz";

                        if (File.Exists(outputFilePath))
                        {
                            status.Append($" (1 archive already exists and will be {overwriteText})");
                            if (!Redo(outputFilePath))
                            {
                                skipFiles++;
                            }
                        }
                    }
                    else
                    {
                        // TODO ???
                    }

                    var s = skipFiles > 0 ? "s" : "";
                    if (IMAGE_EXTENSIONS.Any(x => CurrentWorkflow.InputFilePath.ToLower().EndsWith(x)))
                    {
                        status.Insert(0, $"{1 - skipFiles} image{s}");
                    }
                    else if (ARCHIVE_EXTENSIONS.Any(x => CurrentWorkflow.InputFilePath.ToLower().EndsWith(x)))
                    {
                        status.Insert(0, $"{1 - skipFiles} archive{s}");
                    }
                    else
                    {
                        status.Insert(0, "0 files");
                    }

                    InputStatusText = status.ToString();
                    ProgressCurrentFile = 0;
                    ProgressTotalFiles = 1 - skipFiles;
                    ProgressCurrentFileInArchive = 0;
                    ProgressTotalFilesInCurrentArchive = 0;
                    ShowArchiveProgressBar = false;
                }
                else  // input folder
                {
                    List<string> statuses = new();
                    var existImageCount = 0;
                    var existArchiveCount = 0;
                    var totalFileCount = 0;

                    var images = CurrentWorkflow.UpscaleImages
                        ? Directory.EnumerateFiles(CurrentWorkflow.InputFolderPath, "*.*", SearchOption.AllDirectories)
                            .Where(file => IMAGE_EXTENSIONS.Any(ext => file.ToLower().EndsWith(ext))).ToList()
                        : [];
                    var archives = CurrentWorkflow.UpscaleArchives
                        ? Directory.EnumerateFiles(CurrentWorkflow.InputFolderPath, "*.*", SearchOption.AllDirectories)
                            .Where(file => ARCHIVE_EXTENSIONS.Any(ext => file.ToLower().EndsWith(ext))).ToList()
                        : [];
                    // Named together, as the run names them: outputs that would collide get unique names.
                    var outputPaths = OutputNames.Assign(
                        images.Select(f => (f, OutputDirectoryFor(f), CurrentWorkflow.ImageFormat))
                            .Concat(archives.Select(f => (f, OutputDirectoryFor(f), "cbz")))
                            .ToList(),
                        CurrentWorkflow.OutputFilename);

                    if (CurrentWorkflow.UpscaleImages)
                    {
                        var imagesCount = 0;

                        for (var i = 0; i < images.Count; i++)
                        {
                            var outputImagePath = outputPaths[i];
                            // if out file exists, exist count ++
                            // if overwrite image OR out file doesn't exist, count image++
                            var fileExists = File.Exists(outputImagePath);

                            if (fileExists)
                            {
                                existImageCount++;
                            }

                            if (Redo(outputImagePath))
                            {
                                imagesCount++;
                            }
                        }

                        var imageS = imagesCount == 1 ? "" : "s";
                        var existImageS = existImageCount == 1 ? "" : "s";

                        statuses.Add($"{imagesCount} image{imageS} ({existImageCount} image{existImageS} already exist and will be {overwriteText})");
                        totalFileCount += imagesCount;
                    }
                    if (CurrentWorkflow.UpscaleArchives)
                    {
                        var archivesCount = 0;

                        for (var i = 0; i < archives.Count; i++)
                        {
                            var outputArchivePath = outputPaths[images.Count + i];
                            var fileExists = File.Exists(outputArchivePath);

                            if (fileExists)
                            {
                                existArchiveCount++;
                            }

                            if (Redo(outputArchivePath))
                            {
                                archivesCount++;
                            }
                        }

                        var archiveS = archivesCount == 1 ? "" : "s";
                        var existArchiveS = existArchiveCount == 1 ? "" : "s";
                        statuses.Add($"{archivesCount} archive{archiveS} ({existArchiveCount} archive{existArchiveS} already exist and will be {overwriteText})");
                        totalFileCount += archivesCount;
                    }

                    if (!CurrentWorkflow.UpscaleArchives && !CurrentWorkflow.UpscaleImages)
                    {
                        InputStatusText = "0 files";
                    }
                    else
                    {
                        InputStatusText = $"{string.Join(" and ", statuses)}";
                    }

                    ProgressCurrentFile = 0;
                    ProgressTotalFiles = totalFileCount;
                    ProgressCurrentFileInArchive = 0;
                    ProgressTotalFilesInCurrentArchive = 0;
                    ShowArchiveProgressBar = false;

                }
            }
        }

        // A folder upscale mirrors the input's subfolders in the output folder.
        private string OutputDirectoryFor(string inputPath)
        {
            var relative = Path.GetRelativePath(Path.GetFullPath(CurrentWorkflow.InputFolderPath), Path.GetDirectoryName(Path.GetFullPath(inputPath)) ?? "");
            return Path.GetFullPath(Path.Join(CurrentWorkflow.OutputFolderPath, relative == "." ? "" : relative));
        }

        public void AddChain()
        {
            CurrentWorkflow?.Chains.Add(new UpscaleChain
            {
                Vm = this,
                ChainSectionExpanded = true,
            });
            UpdateChainHeaders();
        }

        public void DeleteChain(UpscaleChain chain)
        {
            try
            {
                CurrentWorkflow.Chains.Remove(chain);
            }
            catch (ArgumentOutOfRangeException)
            {

            }

            UpdateChainHeaders();
        }

        public void UpdateChainHeaders()
        {
            for (var i = 0; i < CurrentWorkflow.Chains.Count; i++)
            {
                CurrentWorkflow.Chains[i].ChainNumber = (i + 1).ToString();
            }
        }



        public async Task<int> RunCommand(IEnumerable<string> arguments)
        {
            _nativeStatus.Reset(offInSettings: !UseNativeKernels);
            RaiseNativeStatusChanged();
            using (var process = new Process())
            {
                _runningProcess = process;
                process.StartInfo.FileName = _backendService.BackendExePath;
                foreach (var a in arguments)
                {
                    process.StartInfo.ArgumentList.Add(a);
                }
                process.StartInfo.RedirectStandardInput = true; // PAUSE / RESUME
                process.StartInfo.RedirectStandardOutput = true;
                process.StartInfo.RedirectStandardError = true;
                process.StartInfo.UseShellExecute = false;
                process.StartInfo.CreateNoWindow = true;
                process.StartInfo.WorkingDirectory = _backendService.InferenceDirectory;
                process.StartInfo.StandardOutputEncoding = Encoding.UTF8;
                process.StartInfo.StandardErrorEncoding = Encoding.UTF8;
                SetBackendEnvironment(process.StartInfo);
                // Snapshot the child configuration for this run; older shims
                // may ignore AJI_ZLUDA_DEBUG and still emit routine messages.
                bool quietZluda = UpscaleBackends.ZludaAvailable &&
                    process.StartInfo.Environment.TryGetValue("AJI_ZLUDA_DEBUG", out var debugValue) &&
                    debugValue == "0" &&
                    Enumerable.Range(0, Math.Max(0, process.StartInfo.ArgumentList.Count - 1))
                        .Any(i => process.StartInfo.ArgumentList[i] == "--backend" &&
                            process.StartInfo.ArgumentList[i + 1] == UpscaleBackends.CliZluda);

                Directory.CreateDirectory(_backendService.LogsDirectory);
                using (var outputFile = new StreamWriter(Path.Combine(_backendService.LogsDirectory, "upscale.log"), append: false))
                {
                    process.ErrorDataReceived += (sender, e) =>
                    {
                        if (!string.IsNullOrEmpty(e.Data) &&
                            !(quietZluda && UpscaleBackends.IsRoutineZludaDiagnostic(e.Data)))
                        {
                            outputFile.WriteLine(e.Data); // Write the output to the log file
                            ConsoleQueueEnqueue(e.Data);
                        }
                    };

                    process.OutputDataReceived += (sender, e) =>
                    {
                        if (!string.IsNullOrEmpty(e.Data) &&
                            !(quietZluda && UpscaleBackends.IsRoutineZludaDiagnostic(e.Data)))
                        {
                            if (e.Data.StartsWith("PROGRESS="))
                            {
                                if (e.Data.Contains("_zip_image"))
                                {
                                    ShowArchiveProgressBar = true;
                                    ProgressCurrentFileInArchive++;
                                    UpdateEtas();
                                }
                                else
                                {
                                    ProgressCurrentFile++;
                                    UpdateEtas();

                                }
                            }
                            else if (e.Data.StartsWith("TOTALZIP="))
                            {
                                if (int.TryParse(e.Data.Replace("TOTALZIP=", ""), out var total))
                                {
                                    ShowArchiveProgressBar = true;
                                    ProgressCurrentFileInArchive = 0;
                                    ProgressTotalFilesInCurrentArchive = total;
                                    UpdateEtas();
                                }
                            }
                            else
                            {
                                // A first-use TensorRT engine build takes minutes: say so in the status bar.
                                // The line names the engine it builds: a TensorRT-RTX build takes about a
                                // second, and after a TensorRT-RTX fallback the build is TensorRT's.
                                // BACKEND_FALLBACK: TensorRT-RTX failed (at start, or for one model)
                                // and the CLI runs TensorRT instead; warned about until the next run.
                                // NATIVE / NATIVE_UNUSED / NATIVE_OFF: whether each model runs on native
                                // GPU kernels (NativeKernelStatus), shown until the next run.
                                if (_nativeStatus.Take(e.Data))
                                {
                                    RaiseNativeStatusChanged();
                                }
                                else if (e.Data.StartsWith("BACKEND_FALLBACK "))
                                {
                                    BackendFallbackText = e.Data["BACKEND_FALLBACK ".Length..];
                                    EngineStatusText = string.Empty; // a failed TensorRT-RTX build ends here
                                }
                                // HINT <model>: <text>: a model's precision is slow or can't run on this
                                // backend and GPU (once per model it loads); the latest is noted.
                                else if (e.Data.StartsWith("HINT "))
                                {
                                    ModelHintText = e.Data["HINT ".Length..];
                                }
                                else if (e.Data.StartsWith("ENGINE_BUILD "))
                                {
                                    var model = e.Data["ENGINE_BUILD ".Length..].Split(' ')[0];
                                    EngineStatusText = e.Data.Contains("TensorRT-RTX")
                                        ? $"Building the TensorRT-RTX engine for {model}..."
                                        : $"Building the TensorRT engine for {model} (a few minutes, once per model)...";
                                }
                                else if (e.Data.StartsWith("ENGINE_READY "))
                                {
                                    EngineStatusText = string.Empty;
                                }
                                else if (e.Data == "PAUSED")
                                {
                                    PauseReleased = true;
                                }
                                outputFile.WriteLine(e.Data); // Write the output to the log file
                                ConsoleQueueEnqueue(e.Data);
                                Debug.WriteLine(e.Data);
                            }
                        }
                    };

                    process.Start();
                    process.BeginOutputReadLine();
                    process.BeginErrorReadLine(); // Start asynchronous reading of the output
                    await process.WaitForExitAsync();
                    EngineStatusText = string.Empty;
                    return process.ExitCode;
                }

            }
        }

        // The CLI's last TensorRT-RTX fallback this run ("TensorRT-RTX failed (...); using TensorRT
        // instead"): a warning in the status bar, the full line as its tooltip.
        private string _backendFallbackText = string.Empty;
        public string BackendFallbackText
        {
            get => _backendFallbackText;
            set
            {
                this.RaiseAndSetIfChanged(ref _backendFallbackText, value);
                this.RaisePropertyChanged(nameof(ShowBackendFallback));
            }
        }

        public bool ShowBackendFallback => !string.IsNullOrEmpty(BackendFallbackText);

        // Whether this run's models ran on native GPU kernels (the CLI's NATIVE lines): "Native
        // kernels", "Native kernels for 1 of 2 models — <model>: <why>", or "Native kernels off
        // (App Settings)" in the status bar, every model's status as its tooltip.
        private readonly NativeKernelStatus _nativeStatus = new();
        public string NativeStatusText => _nativeStatus.Text;
        public string NativeStatusTooltip => _nativeStatus.Tooltip;
        public bool ShowNativeStatus => NativeStatusText.Length > 0;
        public bool NativeStatusAllNative => _nativeStatus.AllNative;

        private void RaiseNativeStatusChanged()
        {
            this.RaisePropertyChanged(nameof(NativeStatusText));
            this.RaisePropertyChanged(nameof(NativeStatusTooltip));
            this.RaisePropertyChanged(nameof(ShowNativeStatus));
            this.RaisePropertyChanged(nameof(NativeStatusAllNative));
        }

        // The CLI's last precision hint this run ("<model>: <text>"): a note in the status bar, the
        // full line as its tooltip.
        private string _modelHintText = string.Empty;
        public string ModelHintText
        {
            get => _modelHintText;
            set
            {
                this.RaiseAndSetIfChanged(ref _modelHintText, value);
                this.RaisePropertyChanged(nameof(ShowModelHint));
            }
        }

        public bool ShowModelHint => !string.IsNullOrEmpty(ModelHintText);

        private string _engineStatusText = string.Empty;
        public string EngineStatusText
        {
            get => _engineStatusText;
            set
            {
                this.RaiseAndSetIfChanged(ref _engineStatusText, value);
                this.RaisePropertyChanged(nameof(LeftStatus));
                this.RaisePropertyChanged(nameof(PauseEnabled));
            }
        }

        // Run the backend for a short query (e.g. --list-devices) and return its stdout.
        private Task<string> RunBackendQuery(params string[] arguments) => RunBackendQuery(null, arguments);

        // AJI_NATIVE=off when native kernels are turned off (libaji reads it on each model load).
        // Linux: libaji_trt.so asks for the TensorRT and CUDA libraries by soname, and the ones the
        // trt-runtime component puts beside it are found through the loader path (which trtexec, run by
        // the backend for engine builds, inherits).
        private void SetBackendEnvironment(ProcessStartInfo startInfo)
        {
            UpscaleBackends.ApplyNativeKernels(startInfo.Environment, UseNativeKernels);
            if (OperatingSystem.IsWindows())
            {
                return;
            }
            var dir = _backendService.InferenceDirectory;
            // Apply local ZLUDA runtime only to the explicitly selected child.
            var arguments = startInfo.ArgumentList;
            for (int i = 0; i + 1 < arguments.Count; i++)
            {
                if (arguments[i] != "--backend" || arguments[i + 1] != UpscaleBackends.CliZluda)
                    continue;
                // The GUI setting takes precedence over the launching shell.
                startInfo.Environment["AJI_ZLUDA_DEBUG"] = ShowZludaDebugMessages ? "1" : "0";
                var libs = Environment.GetEnvironmentVariable("ZLUDA_PATCHED_LIBS");
                startInfo.Environment["LD_LIBRARY_PATH"] = string.IsNullOrWhiteSpace(libs) ? dir : libs + ":" + dir;
                var preloads = new[] { Environment.GetEnvironmentVariable("ZLUDA_ARCH_FIX"),
                    Environment.GetEnvironmentVariable("ZLUDA_HOST_FIX") }
                    .Where(p => !string.IsNullOrWhiteSpace(p));
                var preload = string.Join(":", preloads);
                if (preload.Length > 0)
                    startInfo.Environment["LD_PRELOAD"] = preload;
                return;
            }
            var ldPath = Environment.GetEnvironmentVariable("LD_LIBRARY_PATH");
            startInfo.Environment["LD_LIBRARY_PATH"] = string.IsNullOrEmpty(ldPath) ? dir : $"{dir}:{ldPath}";
        }

        // The same, killed (and returning empty) after the timeout.
        private async Task<string> RunBackendQuery(TimeSpan? timeout, string[] arguments)
        {
            if (!_backendService.IsBackendInstalled)
            {
                return string.Empty;
            }
            using var process = new Process();
            process.StartInfo.FileName = _backendService.BackendExePath;
            foreach (var a in arguments)
            {
                process.StartInfo.ArgumentList.Add(a);
            }
            process.StartInfo.RedirectStandardOutput = true;
            process.StartInfo.RedirectStandardError = true;
            process.StartInfo.UseShellExecute = false;
            process.StartInfo.CreateNoWindow = true;
            process.StartInfo.WorkingDirectory = _backendService.InferenceDirectory;
            process.StartInfo.StandardOutputEncoding = Encoding.UTF8;
            SetBackendEnvironment(process.StartInfo);
            process.Start();
            var stdout = process.StandardOutput.ReadToEndAsync();
            _ = process.StandardError.ReadToEndAsync();
            if (timeout is null)
            {
                await process.WaitForExitAsync();
                return await stdout;
            }
            using var cts = new CancellationTokenSource(timeout.Value);
            try
            {
                await process.WaitForExitAsync(cts.Token);
            }
            catch (OperationCanceledException)
            {
                try { process.Kill(true); } catch { }
                return string.Empty;
            }
            return await stdout;
        }

        private async Task<List<BackendDevice>> ListDevices(string backend)
        {
            try
            {
                var json = await RunBackendQuery("--list-devices", "--backend", backend, "--aji-dir", _backendService.InferenceDirectory);
                return BackendDevice.ParseList(json);
            }
            catch (Exception ex)
            {
                Debug.WriteLine(ex);
                return [];
            }
        }

        // Fill the device list for the chosen backend (Auto: TensorRT-RTX's devices if its component
        // is installed, else TensorRT's if it can run here, else DirectML's; TensorRT-RTX: its own,
        // else TensorRT's), keeping the user's device while it's still there. NVIDIA GPUs too old for
        // TensorRT aren't TensorRT or TensorRT-RTX devices, so Auto goes on to DirectML for them.
        public async Task RefreshDevices()
        {
            var backends = UpscaleBackends.DeviceQueryOrder(UpscaleBackend, _backendService.IsTensorRtRtxInstalled);
            List<BackendDevice> devices = [];
            List<BackendDevice> tooOld = [];
            var backend = backends[0];
            foreach (var b in backends)
            {
                var (usable, old) = UpscaleBackends.SplitDevices(b, await ListDevices(b));
                devices = usable;
                tooOld.AddRange(old.Where(o => !tooOld.Any(t => t.Id == o.Id)));
                backend = b;
                if (devices.Count > 0)
                {
                    break;
                }
            }
            UseDeviceList(backend, devices, tooOld);
        }

        // Why no device can upscale, when that's NVIDIA GPUs too old for the chosen TensorRT or
        // TensorRT-RTX (the last UseDeviceList); an upscale then stops with it.
        private string? _tooOldGpuMessage;

        // The devices `backend` listed (the last one asked, if none did): the device list, the
        // device, and everything that depends on the backend and device. tooOld: the NVIDIA GPUs the
        // TensorRT backends listed that are too old for them (any in devices are moved there too).
        public void UseDeviceList(string backend, List<BackendDevice> devices, List<BackendDevice>? tooOld = null)
        {
            var split = UpscaleBackends.SplitDevices(backend, devices);
            devices = split.Usable;
            tooOld = [.. tooOld ?? [], .. split.TooOld];
            _tooOldGpuMessage = devices.Count == 0 ? UpscaleBackends.TooOldGpuMessage(UpscaleBackend, tooOld) : null;

            // Auto's list is the NVIDIA devices the setup check (UpdateBackendSetupHint) needs: what
            // TensorRT-RTX or TensorRT found, or none if it came down to DirectML.
            if (UpscaleBackends.Normalize(UpscaleBackend) == UpscaleBackends.Auto)
            {
                var nvidia = backend != UpscaleBackends.CliDirectMl && devices.Count > 0;
                _nvidiaDevices = nvidia ? devices : [];
                _nvidiaDevicesBackend = nvidia ? backend : null;
            }

            var selected = BackendDevice.Find(devices, SelectedDeviceId, SelectedDeviceName, SelectedDeviceIndex);
            _deviceBackend = backend;
            _deviceIds = devices.Select(d => d.Id).ToArray();
            _deviceNames = devices.Select(d => d.Name).ToArray();
            _deviceComputeCapabilities = devices.Select(d => d.ComputeCapability).ToArray();
            _devicesListed = true;
            // Replacing the items clears the ComboBox's selection; select after, as a real change,
            // so the ComboBox picks it up even when the index is the same as before.
            _refreshingDevices = true;
            try
            {
                _selectedDeviceIndex = -1;
                DeviceList = BackendDevice.Labels(devices);
                if (devices.Count > 0)
                {
                    SelectedDeviceIndex = selected;
                }
            }
            finally
            {
                _refreshingDevices = false;
            }
            var upscaleBackend = UpscaleBackends.UpscaleBackend(UpscaleBackend, devices.Count > 0 ? backend : null);
            DeviceStatusText = _tooOldGpuMessage ?? MissingBackendComponents() ?? (devices.Count == 0
                ? ZludaBackendSelected
                    ? "No ZLUDA GPU found. Check the local ZLUDA runtime, ROCm and library paths."
                    : UpscaleBackends.DirectMlAvailable
                    ? "No compatible GPU found. MangaJaNai GUI needs an NVIDIA GPU (TensorRT) or a DirectX 12 GPU (DirectML)."
                    : "No compatible GPU found. On Linux, MangaJaNai GUI needs an NVIDIA GPU (TensorRT) and its driver."
                : upscaleBackend == UpscaleBackends.CliTensorRtRtx
                    ? "Using TensorRT-RTX. If it can't run on this GPU, TensorRT is used instead."
                    : $"Using {UpscaleBackends.DisplayName(upscaleBackend)}.");

            OnBackendContextChanged();
            if (UpscaleBackends.Normalize(UpscaleBackend) == UpscaleBackends.DirectMl && _nvidiaDevices is null)
            {
                _ = ProbeNvidiaDevices();
            }
        }

        // The components the chosen backend needs that aren't installed, as a message; null if none.
        private string? MissingBackendComponents() =>
            UpscaleBackends.MissingComponentsMessage(UpscaleBackend, _backendService.IsTensorRtRtxInstalled, _backendService.IsTensorRtRuntimeInstalled);

        private string _deviceStatusText = string.Empty;
        public string DeviceStatusText
        {
            get => _deviceStatusText;
            set => this.RaiseAndSetIfChanged(ref _deviceStatusText, value);
        }

        public async void ShowSettingsDialog()
        {
            var result = await ShowDialog.Handle(this);
        }

        private void UpdateEtas()
        {
            if (ProgressTotalFilesInCurrentArchive > 0)
            {
                _archiveEtaCalculator.Update(ProgressCurrentFileInArchive / (float)ProgressTotalFilesInCurrentArchive);
            }

            if (ProgressTotalFiles > 0)
            {
                _totalEtaCalculator.Update(ProgressCurrentFile / (float)ProgressTotalFiles);
            }

            this.RaisePropertyChanged(nameof(ArchiveEtr));
            this.RaisePropertyChanged(nameof(ArchiveEta));
            this.RaisePropertyChanged(nameof(TotalEtr));
            this.RaisePropertyChanged(nameof(TotalEta));
        }

        private void ConsoleQueueClear()
        {
            ConsoleQueue.Clear();
            this.RaisePropertyChanged(nameof(ConsoleText));
        }

        private void ConsoleQueueEnqueue(string value)
        {
            while (ConsoleQueue.Count > CONSOLE_QUEUE_CAPACITY)
            {
                ConsoleQueue.TryDequeue(out var _);
            }
            ConsoleQueue.Enqueue(value);
            this.RaisePropertyChanged(nameof(ConsoleText));
        }

        private void BackendSetupSubStatusQueueEnqueue(string value)
        {
            while (BackendSetupSubStatusQueue.Count > BACKEND_SETUP_SUB_STATUS_QUEUE_CAPACITY)
            {
                BackendSetupSubStatusQueue.TryDequeue(out var _);
            }
            BackendSetupSubStatusQueue.Enqueue(value);
            this.RaisePropertyChanged(nameof(BackendSetupSubStatusText));
        }

        public void ReadWorkflowFileToCurrentWorkflow(string fullPath)
        {
            if (!File.Exists(fullPath))
            {
                return;
            }

            var lines = File.ReadAllText(fullPath);
            var workflow = JsonConvert.DeserializeObject<UpscaleWorkflow>(lines, NewtonsoftJsonSuspensionDriver.Settings);
            if (workflow != null && CurrentWorkflow != null)
            {
                workflow.WorkflowIndex = CurrentWorkflow.WorkflowIndex;
                foreach (var chain in workflow.Chains)
                {
                    chain.Migrate();
                }
                ReplaceCurrentWorkflow(workflow);
                ApplyModelVariants();
            }
        }

        // Wire up the new workflow and detach the replaced one so its subscriptions on this view model are disposed.
        private void ReplaceCurrentWorkflow(UpscaleWorkflow workflow)
        {
            workflow.Vm = this;
            foreach (var chain in workflow.Chains)
            {
                chain.Vm = this;
            }

            var old = CurrentWorkflow;
            CurrentWorkflow = workflow;
            if (old != null)
            {
                old.Vm = null;
                foreach (var chain in old.Chains)
                {
                    chain.Vm = null;
                }
            }
            workflow.Validate();
        }

        public void WriteCurrentWorkflowToFile(string fullPath)
        {
            var lines = JsonConvert.SerializeObject(CurrentWorkflow, NewtonsoftJsonSuspensionDriver.Settings);
            File.WriteAllText(fullPath, lines);
        }

        // On launch: an installed copy without its upscaling engine or models (a first run whose
        // component download failed, or components removed), or just updated to a new version, runs
        // the updater's --auto to install what this GPU needs. Then the models and devices are read.
        public async Task CheckAndExtractBackend()
        {
            var version = _updateManagerService.AppVersion;
            var updated = !string.IsNullOrEmpty(LastRunVersion) && LastRunVersion != version;
            if (_updateManagerService.IsInstalled && (!_backendService.IsBackendInstalled || !_backendService.AreModelsInstalled || updated))
            {
                IsExtractingBackend = true;
                BackendSetupMainStatus = "Setting up the upscaling components for this GPU...";
                try
                {
                    await Task.Run(() => _updateManagerService.RunUpdaterStreamingAsync("--auto", BackendSetupSubStatusQueueEnqueue));
                }
                catch (Exception ex)
                {
                    BackendSetupSubStatusQueueEnqueue(ex.Message);
                }
                await Task.Run(MoveEngineCacheFiles); // the install may use the store now
            }
            LastRunVersion = version;

            _backendService.RefreshModels();
            IsExtractingBackend = false;
            await RefreshDevices(); // and the variant rule, now that the models and the GPU are known
            CurrentWorkflow?.Validate();
        }

        // 1.x's Python backend and default models, left in the settings folder after an upgrade the
        // installer's cleanup missed (LegacyCleanup). Installed copies on Windows only: 1.x had no
        // other builds, and a dev build's settings folder is its own.
        // Engines built before they moved into the store's folder (BackendService.EngineCacheDirectory):
        // moved over once, so they aren't built again. At startup, and again right after the
        // first-launch component setup, which is when an install from before the store starts using
        // it (and so when the engines' place changes).
        public void MoveEngineCache() => Task.Run(MoveEngineCacheFiles);

        public void MoveEngineCacheFiles()
        {
            var old = Path.Combine(_backendService.AppStateFolder, "engines");
            var now = _backendService.EngineCacheDirectory;
            if (string.Equals(Path.GetFullPath(old), Path.GetFullPath(now), StringComparison.OrdinalIgnoreCase) || !Directory.Exists(old))
            {
                return;
            }
            {
                try
                {
                    Directory.CreateDirectory(now);
                    foreach (var file in Directory.EnumerateFiles(old).ToList())
                    {
                        var dest = Path.Combine(now, Path.GetFileName(file));
                        try
                        {
                            if (!File.Exists(dest))
                            {
                                File.Move(file, dest);
                            }
                        }
                        catch
                        {
                        }
                    }
                    if (!Directory.EnumerateFileSystemEntries(old).Any())
                    {
                        Directory.Delete(old);
                    }
                }
                catch
                {
                }
            }
        }

        // ---- Storage: where this copy keeps the TensorRT runtime and the models (App Settings > Storage)

        private StoreLocation.Info? _storage;
        public StoreLocation.Info? Storage
        {
            get => _storage;
            set
            {
                this.RaiseAndSetIfChanged(ref _storage, value);
                RaiseStorage();
            }
        }

        private static readonly string[] StorageProperties =
        [
            nameof(ShowStorage), nameof(StorageFolderText), nameof(StorageMoved), nameof(StorageMissing),
            nameof(StorageUnavailable), nameof(StorageText), nameof(HasStorageChoice), nameof(NoStorageChoice),
            nameof(StorageIsInside), nameof(StorageIsShared), nameof(StorageIsCustom), nameof(StorageInsideFolder),
            nameof(StorageSharedFolder), nameof(StorageCustomFolder), nameof(StorageSharedMissing),
            nameof(StorageCustomMissing), nameof(AllowSharedStorageChanges),
        ];

        // Also after a switch was cancelled, so the options show the current one again.
        public void RaiseStorage()
        {
            foreach (var p in StorageProperties)
            {
                this.RaisePropertyChanged(p);
            }
        }

        public bool ShowStorage => _updateManagerService.IsInstalled && Storage is not null;
        public string StorageFolderText => Storage?.Folder ?? "";
        public bool StorageMoved => Storage?.MovedHere == true;

        // This copy has its packs in its store (the updater says so, or the backend was set up to load
        // them from there). An updater from before the choice can't say: as before, assume it does.
        public bool StorageHasPacks =>
            Storage is { Choice: null } or { Installed: true } || File.Exists(Path.Combine(_backendService.InferenceDirectory, "aji-runtime.json"));

        // The folder is unavailable and this copy's packs are in it: they only look missing, and
        // upscaling can't start until the folder is back.
        public bool StorageMissing => Storage?.Missing == true && StorageHasPacks;
        public bool StorageUnavailable => Storage?.Missing == true;
        public string StorageText => Storage?.Text ?? "";

        // The three options (an updater from before them only has the shared folder).
        public bool HasStorageChoice => Storage?.Choice is not null;
        public bool NoStorageChoice => !HasStorageChoice;
        public bool StorageIsInside => Storage?.Choice == StoreLocation.StoreChoice.Inside;
        public bool StorageIsShared => Storage?.IsShared == true;
        public bool StorageIsCustom => Storage?.Choice == StoreLocation.StoreChoice.Custom;
        public string StorageInsideFolder => Storage?.Inside ?? "";
        public string StorageSharedFolder => Storage?.SharedFolder ?? "";
        public string StorageCustomFolder => StorageIsCustom ? Storage!.Root : "No folder chosen";
        public bool StorageSharedMissing => StorageIsShared && StorageUnavailable;
        public bool StorageCustomMissing => StorageIsCustom && StorageUnavailable;

        private bool _storageBusy;
        public bool StorageBusy
        {
            get => _storageBusy;
            set
            {
                this.RaiseAndSetIfChanged(ref _storageBusy, value);
                this.RaisePropertyChanged(nameof(AllowStorageChanges));
                this.RaisePropertyChanged(nameof(AllowSharedStorageChanges));
            }
        }

        // No storage change while components install, an upscale runs or another storage change runs.
        public bool AllowStorageChanges => !StorageBusy && AllowComponentChanges;

        // Move... and the others move the shared folder itself, so only while this copy uses it.
        public bool AllowSharedStorageChanges => AllowStorageChanges && StorageIsShared;

        private string _storageStatusText = string.Empty;
        public string StorageStatusText
        {
            get => _storageStatusText;
            set => this.RaiseAndSetIfChanged(ref _storageStatusText, value);
        }

        public async Task RefreshStorage()
        {
            if (!_updateManagerService.IsInstalled)
            {
                return;
            }
            Storage = await StoreLocation.ReadAsync();
        }

        // The store's size, for the Move... / Move Back confirmations (they move the whole folder).
        public long StorageBytes() => Storage is { } s ? StoreLocation.Size(s.Folder) : 0;

        // What a switch moves: this copy's packs (the updater's "bytes"), else the folder's size.
        public long SwitchBytes() => Storage?.Bytes is long b ? b : StorageBytes();

        public Task MoveStorage(string folder) => ChangeStorage(["move", StoreLocation.MoveTarget(folder)], "Moving the shared runtime");

        public Task MoveStorageBack() => ChangeStorage(["move", "--default"], "Moving the shared runtime back");

        // Switch this copy to another store ("inside", "shared" or a folder, StoreLocation.ChoiceArgument);
        // the updater moves its packs and engines along. Then the components and models are read
        // again, from there.
        public async Task<bool> SwitchStorage(string target)
        {
            bool installed = Storage?.Installed == true;
            bool ok = await RunStorageChange(progress => StoreLocation.SwitchAsync(target, progress),
                installed ? "Moving the components" : "Changing the folder");
            _modelInfoCache.Clear();
            _nvidiaDevices = null;
            _backendService.RefreshModels();
            await RefreshComponents();
            await RefreshDevices();
            return ok;
        }

        // Reset: the store's folder is gone, so the default folder starts empty and this app's
        // components are installed again (the other apps reinstall theirs when they next need them).
        public async Task ResetStorage()
        {
            await ChangeStorage(["reset"], "Resetting the storage location");
            if (Storage is { Moved: false })
            {
                await CheckAndExtractBackend();
            }
        }

        private Task<bool> ChangeStorage(string[] args, string doing) =>
            RunStorageChange(progress => StoreLocation.ChangeAsync(args, progress), doing);

        // Runs a storage change (null on success, else the error) with its progress in the status
        // line; no component changes meanwhile.
        private async Task<bool> RunStorageChange(Func<Action<long, long>, Task<string?>> change, string doing)
        {
            if (!AllowStorageChanges)
            {
                return false;
            }
            StorageBusy = true;
            ComponentsBusy = true; // no component installs meanwhile
            StorageStatusText = $"{doing}...";
            string? error;
            bool finished = false;
            try
            {
                error = await Task.Run(() => change((done, total) =>
                {
                    // a last progress line can arrive after the result
                    if (!finished)
                    {
                        StorageStatusText = total > 0 ? $"{doing}: {done / 1e9:0.0} of {total / 1e9:0.0} GB" : $"{doing}...";
                    }
                }));
            }
            catch (Exception ex)
            {
                error = ex.Message;
            }
            finished = true;
            StorageStatusText = error ?? "Done.";
            ComponentsBusy = false;
            StorageBusy = false;
            await RefreshStorage();
            return error is null;
        }

        public void RemoveLegacyFiles()
        {
            if (!OperatingSystem.IsWindows() || !_updateManagerService.IsInstalled)
            {
                return;
            }
            var folder = _backendService.AppStateFolder;
            Task.Run(() =>
            {
                var freed = LegacyCleanup.Run(folder);
                if (freed > 0)
                {
                    ConsoleQueueEnqueue($"Removed the files MangaJaNai GUI 1.x left behind (its Python backend and default models): {freed / 1e9:0.0} GB freed.");
                }
            });
        }

        public void CheckAndDoBackup()
        {
            Task.Run(() =>
            {
                try
                {
                    if (!File.Exists(_backendService.AppStatePath))
                        return;

                    var files = Directory.EnumerateFiles(_backendService.AppStateFolder)
                        .Where(f =>
                        {
                            var name = Path.GetFileName(f);
                            return name.StartsWith("autobackup_") &&
                                   name.EndsWith(_backendService.AppStateFilename);
                        })
                        .OrderByDescending(f => f)
                        .ToList();

                    var latestBackup = files.FirstOrDefault();
                    if (latestBackup is not null &&
                        FilesAreEqual(_backendService.AppStatePath, latestBackup))
                    {
                        return;
                    }

                    var backupName =
                        $"autobackup_{DateTime.Now:yyyyMMdd-HHmmss}_{_backendService.AppStateFilename}";
                    var backupPath = Path.Combine(_backendService.AppStateFolder, backupName);

                    File.Copy(_backendService.AppStatePath, backupPath);

                    files.Insert(0, backupPath);

                    const int maxBackups = 10;
                    if (files.Count > maxBackups)
                    {
                        foreach (var old in files.Skip(maxBackups))
                        {
                            try { File.Delete(old); }
                            catch { }
                        }
                    }
                }
                catch
                {
                }
            });
        }

        private static bool FilesAreEqual(string path1, string path2)
        {
            var info1 = new FileInfo(path1);
            var info2 = new FileInfo(path2);
            if (info1.Length != info2.Length)
                return false;

            var bytes1 = File.ReadAllBytes(path1);
            var bytes2 = File.ReadAllBytes(path2);

            return bytes1.AsSpan().SequenceEqual(bytes2);
        }

        public void ResetCurrentWorkflow()
        {
            if (CurrentWorkflow != null)
            {
                var workflow = JsonConvert.DeserializeObject<UpscaleWorkflow>(DEFAULT_WORKFLOW, NewtonsoftJsonSuspensionDriver.Settings);
                var workflowIndex = CurrentWorkflow.WorkflowIndex;
                var workflowName = $"Custom Workflow {workflowIndex}";

                if (workflow != null)
                {
                    ReplaceCurrentWorkflow(new UpscaleWorkflow
                    {
                        WorkflowIndex = workflowIndex,
                        WorkflowName = workflowName,
                        Chains = workflow.Chains
                    });
                    ApplyModelVariants();
                }
            }
        }

        // Avalonia 12 compiled bindings only convert zero/one-parameter methods to delegates.
        public Func<string?, CancellationToken, Task<IEnumerable<object>>> DevicesPopulator => PopulateDevicesAsync;

        // The monitors connected right now; the window supplies them (it knows the screens).
        public Func<IReadOnlyList<ReaderDevice>>? ConnectedMonitors { get; set; }

        // Searches the device list bundled with the app, plus the connected monitors; no network.
        // The devices picked in any workflow come first before anything is typed.
        public Task<IEnumerable<object>> PopulateDevicesAsync(string? searchText, CancellationToken cancellationToken) =>
            Task.FromResult<IEnumerable<object>>(ReaderDevice.Search(
                ReaderDevice.All.Concat(ConnectedMonitors?.Invoke() ?? []),
                searchText,
                Workflows?.Select(w => w?.DisplayDevice)));

        // Called once for the app's state (not every view model instance): check now, then
        // periodically, downloading in the background while Auto Update is on.
        public void StartUpdateChecks()
        {
            if (_updateChecksStarted || !_updateManagerService.IsInstalled)
            {
                return;
            }
            _updateChecksStarted = true;
            if (_updateManagerService.TakeLastUpdateError() is string error)
            {
                _installError = $"The last update failed to install: {error}";
            }
            bool autoUpdate = AutoUpdateEnabled;
            this.WhenAnyValue(x => x.AutoUpdateEnabled).Subscribe(on =>
            {
                if (on == autoUpdate)
                {
                    return; // the current value, delivered on subscribe
                }
                autoUpdate = on;
                if (on)
                {
                    StartUpdateDownload();
                }
                else
                {
                    CancelUpdateDownload();
                }
                UpdateStatus();
            });
            DispatcherTimer.Run(() =>
            {
                _ = CheckForUpdates();
                return true;
            }, UpdateCheckInterval);
            _ = CheckForUpdates();
        }

        public async Task CheckForUpdates()
        {
            try
            {
                if (_updateManagerService.IsInstalled)
                {
                    _availableUpdateVersion = await _updateManagerService.CheckForUpdateAsync().ConfigureAwait(true);
                    if (_readyUpdateVersion != _availableUpdateVersion)
                    {
                        _readyUpdateVersion = null; // a newer release replaced the staged one
                    }
                    UpdateStatus();
                    StartUpdateDownload();
                }
            }
            catch (Exception ex)
            {
                UpdateStatusText = $"Check for update failed: {ex.Message}";
            }
        }

        private void StartUpdateDownload()
        {
            if (!AutoUpdateEnabled || _availableUpdateVersion is null || _readyUpdateVersion == _availableUpdateVersion ||
                _updateDownloadCts != null)
            {
                return;
            }
            var cts = _updateDownloadCts = new CancellationTokenSource();
            _updateDownloadProgress = "";
            UpdateStatus();
            _ = Task.Run(async () =>
            {
                string? ready = null;
                string? failure = null;
                string lastLine = "";
                try
                {
                    ready = await _updateManagerService.DownloadUpdateAsync(line =>
                    {
                        lastLine = line;
                        var percent = Regex.Match(line, @"(\d+)%$");
                        var progress = percent.Success ? $"{percent.Groups[1].Value}%"
                            : line.StartsWith("Extracting") ? "unpacking" : null;
                        if (progress != null)
                        {
                            Dispatcher.UIThread.Post(() =>
                            {
                                _updateDownloadProgress = progress;
                                UpdateStatus();
                            });
                        }
                    }, cts.Token);
                    if (ready is null)
                    {
                        failure = lastLine;
                    }
                }
                catch (OperationCanceledException) { }
                catch (Exception ex)
                {
                    failure = ex.Message;
                }
                Dispatcher.UIThread.Post(() =>
                {
                    if (_updateDownloadCts == cts)
                    {
                        _updateDownloadCts = null;
                    }
                    cts.Dispose();
                    if (ready != null)
                    {
                        _readyUpdateVersion = ready;
                        _downloadError = null;
                    }
                    else if (failure != null)
                    {
                        _downloadError = $"Downloading the update failed: {failure}";
                    }
                    UpdateStatus();
                });
            });
        }

        private void CancelUpdateDownload()
        {
            _updateDownloadCts?.Cancel();
            _updateDownloadCts = null;
        }

        // The bundled updater downloads (unless already staged) + applies in one step, then relaunches.
        // Save the settings, launch it and exit so it can replace files.
        public void ApplyUpdate()
        {
            if (Upscaling)
            {
                return;
            }
            CancelUpdateDownload();
            ShowApplyButton = false;
            UpdateStatusText = "Updating and restarting...";
            // Environment.Exit skips the save a normal exit does.
            _suspensionDriverService.SuspensionDriver.SaveState(this);
            _updateManagerService.ApplyUpdateAndRestart();
            Environment.Exit(0);
        }

        // On close: install an update the background download has staged.
        public void OnAppExit()
        {
            CancelUpdateDownload();
            if (AutoUpdateEnabled && _readyUpdateVersion != null)
            {
                _updateManagerService.ApplyUpdateOnExit();
            }
        }

        private void UpdateStatus()
        {
            string status;
            if (string.IsNullOrEmpty(_availableUpdateVersion))
            {
                status = "No updates found";
            }
            else if (_updateDownloadCts != null)
            {
                status = string.IsNullOrEmpty(_updateDownloadProgress)
                    ? $"Downloading update {_availableUpdateVersion}..."
                    : $"Downloading update {_availableUpdateVersion} ({_updateDownloadProgress})...";
            }
            else if (_readyUpdateVersion == _availableUpdateVersion && AutoUpdateEnabled)
            {
                status = $"Version {_availableUpdateVersion} is ready and will install when you close MangaJaNai GUI.";
            }
            else
            {
                status = $"Update available: {_availableUpdateVersion}";
            }
            UpdateStatusText = string.Join("\n", new[] { _installError, _downloadError, status }.Where(x => x != null));
            ShowApplyButton = !string.IsNullOrEmpty(_availableUpdateVersion);
            ShowCheckUpdateButton = !ShowApplyButton;
        }

        public async void OpenModelsDirectory()
        {
            await Task.Run(() =>
            {
                Directory.CreateDirectory(_backendService.UserModelsDirectory);
                if (OperatingSystem.IsWindows())
                {
                    Process.Start("explorer.exe", _backendService.UserModelsDirectory);
                }
                else
                {
                    // the desktop's file manager; a system without xdg-open just doesn't open one
                    try
                    {
                        Process.Start(new ProcessStartInfo("xdg-open") { ArgumentList = { _backendService.UserModelsDirectory }, UseShellExecute = false });
                    }
                    catch (Exception ex)
                    {
                        Debug.WriteLine(ex);
                    }
                }
            });
        }
    }

    // A downloadable component pack, surfaced in the App Settings component manager.
    public class ComponentItem(string name, long bytes, bool installed, bool recommended)
    {
        public string Name { get; } = name;
        public long Bytes { get; } = bytes;
        public bool Installed { get; } = installed;
        public bool Recommended { get; } = recommended;

        // The TensorRT-RTX backend: recommended (so installed by setup and --auto) on RTX 30-series and
        // newer, and available to install on any other NVIDIA GPU.
        public const string TensorRtRtxPack = "trt-rtx";

        // Which packs the component manager lists: what this machine uses (recommended) or has
        // (installed, so it can be removed); on any NVIDIA GPU the TensorRT-RTX pack, so it can be
        // installed where it isn't recommended; and while upscales run on DirectML the fp32 DAT2/HAT
        // models, the ones DirectML can run (a GPU that runs bf16 isn't recommended them).
        public static bool IsShown(string name, bool installed, bool recommended, bool nvidia, bool directMl = false) =>
            installed || recommended || (nvidia && name == TensorRtRtxPack) ||
            (directMl && name == ModelVariants.IllustrationJaNaiFp32Pack);

        // User-facing label for the raw pack id. Only the packs relevant to this machine reach the
        // UI, so the GPU family shown is the user's own.
        public string Title => TitleOf(Name);

        public static string TitleOf(string name) => name switch
        {
            "trt-runtime" => "TensorRT runtime",
            TensorRtRtxPack => "TensorRT-RTX",
            "trt-ptx" => "TensorRT kernels: other NVIDIA GPUs",
            ModelVariants.MangaJaNaiPack => "MangaJaNai models (grayscale manga)",
            ModelVariants.IllustrationJaNaiPack => "IllustrationJaNai models (color)",
            ModelVariants.IllustrationJaNaiBf16Pack => "IllustrationJaNai DAT2/HAT, bf16 (NVIDIA)",
            ModelVariants.IllustrationJaNaiFp32Pack => UpscaleBackends.DirectMlAvailable
                ? "IllustrationJaNai DAT2/HAT, fp32 (DirectML, older NVIDIA)"
                : "IllustrationJaNai DAT2/HAT, fp32 (older NVIDIA)",
            _ when name.StartsWith("trt-sm") => $"TensorRT kernels: {SmFamily(name[6..])}",
            _ => name,
        };

        public string Description => Name switch
        {
            "trt-runtime" => UpscaleBackends.DirectMlAvailable
                ? "The fastest upscaling engine, for NVIDIA GPUs. Without it, upscaling uses the slower DirectML engine. TensorRT-RTX needs it too."
                : "The upscaling engine, for NVIDIA GPUs.",
            TensorRtRtxPack => "The fastest NVIDIA backend, installed by default on RTX 20 / GTX 16 series and newer. It builds engines in seconds instead of a TensorRT build's few minutes and upscales faster; output is equivalent to TensorRT's, though not bit-identical. Auto uses it when it's installed. Needs the TensorRT runtime, which it falls back to if it can't run.",
            "trt-ptx" => "Fallback kernels for NVIDIA GPUs without a dedicated kernel pack. The first engine build is slower.",
            ModelVariants.MangaJaNaiPack => "The default models for grayscale manga pages, one per source resolution.",
            ModelVariants.IllustrationJaNaiPack => "The default models for color pages and illustrations. The larger DAT2 and HAT models come separately, in the version that suits your GPU.",
            ModelVariants.IllustrationJaNaiBf16Pack => "Faster versions of the DAT2 and HAT models for NVIDIA RTX 30-series and newer, used with the TensorRT and TensorRT-RTX backends.",
            ModelVariants.IllustrationJaNaiFp32Pack => UpscaleBackends.DirectMlAvailable
                ? "The DAT2 and HAT models for DirectML and older NVIDIA GPUs (RTX 20 / GTX 16 series and older)."
                : "The DAT2 and HAT models for older NVIDIA GPUs (RTX 20 / GTX 16 series and older).",
            _ when Name.StartsWith("trt-sm") => "Engine-builder kernels matched to your GPU generation.",
            _ => "",
        };

        // CUDA compute capability (sm) -> consumer GPU family.
        private static string SmFamily(string sm) => sm switch
        {
            "75" => "GeForce RTX 20 series (Turing)",
            "80" or "86" => "GeForce RTX 30 series (Ampere)",
            "89" => "GeForce RTX 40 series (Ada)",
            "90" => "Hopper",
            "100" or "120" => "GeForce RTX 50 series (Blackwell)",
            _ => $"sm{sm}",
        };

        public string SizeText => $"{Bytes / 1048576} MB";
        public string StateText => Installed ? "installed" : Recommended ? "recommended" : "available";
        public bool CanInstall => !Installed;
        public bool CanRemove => Installed;
    }

    [DataContract]
    public class UpscaleWorkflow : ReactiveObject
    {
        public UpscaleWorkflow()
        {
            var g1 = this.WhenAnyValue
            (
                x => x.InputFilePath,
                x => x.OutputFilename,
                x => x.InputFolderPath,
                x => x.OutputFolderPath,
                x => x.SelectedTabIndex,
                x => x.DisplayDevice,
                x => x.DisplayPortraitSelected
            );

            var g2 = this.WhenAnyValue
            (
                x => x.UpscaleImages,
                x => x.UpscaleArchives,
                x => x.OverwriteExistingFiles,
                x => x.WebpSelected,
                x => x.PngSelected,
                x => x.JpegSelected,
                x => x.AvifSelected,
                x => x.JxlSelected
            );

            var g3 = this.WhenAnyValue
            (
                x => x.ModeFitToDisplaySelected,
                x => x.ModeHeightSelected,
                x => x.ModeWidthSelected,
                x => x.ResizeHeightAfterUpscale,
                x => x.ResizeWidthAfterUpscale
            );

            g1.Subscribe(x => Validate());
            g2.Subscribe(x => Validate());
            g3.Subscribe(x => Validate());

            this.WhenAnyValue(x => x.Vm).Subscribe(vm =>
            {
                sub?.Dispose();
                sub = null;
                // Vm is null until App wires it up after loading (and while deserializing);
                // ReactiveUI 26's generated WhenAnyValue throws on a null source.
                if (vm is null)
                {
                    return;
                }
                sub = vm.WhenAnyValue(
                    x => x.SelectedWorkflowIndex,
                    x => x.RequestShowAppSettings
                    ).Subscribe(x =>
                    {
                        this.RaisePropertyChanged(nameof(ActiveWorkflow));
                        Vm?.RaisePropertyChanged("Workflows");
                    });
            });

            this.WhenAnyValue(x => x.InputFilePath).Subscribe(x =>
            {
                if (string.IsNullOrWhiteSpace(OutputFolderPath) && !string.IsNullOrWhiteSpace(InputFilePath))
                {
                    try
                    {
                        OutputFolderPath = Directory.GetParent(InputFilePath)?.ToString() ?? "";
                    }
                    catch (Exception)
                    {

                    }
                }
            });

            this.WhenAnyValue(x => x.InputFolderPath).Subscribe(x =>
            {
                if (string.IsNullOrWhiteSpace(OutputFolderPath) && !string.IsNullOrWhiteSpace(InputFolderPath))
                {
                    try
                    {
                        OutputFolderPath = $"{InputFolderPath} mangajanai";
                    }
                    catch (Exception)
                    {

                    }
                }
            });

            // The collapsed sections' summaries follow every setting.
            PropertyChanged += (_, e) =>
            {
                if (e.PropertyName is not null && !e.PropertyName.EndsWith("Summary", StringComparison.Ordinal))
                {
                    RaiseSummaries();
                }
            };
        }

        // ---- collapsible sections ----------------------------------------------------------

        private bool _inputSectionExpanded = true;
        [DataMember]
        public bool InputSectionExpanded
        {
            get => _inputSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _inputSectionExpanded, value);
        }

        private bool _upscaleSectionExpanded = true;
        [DataMember]
        public bool UpscaleSectionExpanded
        {
            get => _upscaleSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _upscaleSectionExpanded, value);
        }

        private bool _outputSectionExpanded = true;
        [DataMember]
        public bool OutputSectionExpanded
        {
            get => _outputSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _outputSectionExpanded, value);
        }

        // The Model Chains section is open when ShowAdvancedSettings is on (the saved setting that
        // used to show those settings), so existing workflows keep how they looked.

        public string InputSummary
        {
            get
            {
                if (SelectedTabIndex == 0)
                {
                    return string.IsNullOrWhiteSpace(InputFilePath) ? "Single file · none selected" : $"Single file · {Path.GetFileName(InputFilePath)}";
                }
                var kinds = (UpscaleArchives, UpscaleImages) switch
                {
                    (true, true) => "archives + images",
                    (true, false) => "archives",
                    (false, true) => "images",
                    _ => "nothing selected",
                };
                return string.IsNullOrWhiteSpace(InputFolderPath) ? $"Batch folder · none selected" : $"Batch folder · {InputFolderPath} · {kinds}";
            }
        }

        public string UpscaleSummary
        {
            get
            {
                if (ModeWidthSelected)
                {
                    return $"Width {ResizeWidthAfterUpscale} px";
                }
                if (ModeHeightSelected)
                {
                    return $"Height {ResizeHeightAfterUpscale} px";
                }
                if (ModeFitToDisplaySelected)
                {
                    var orientation = DisplayPortraitSelected ? "portrait" : "landscape";
                    return string.IsNullOrWhiteSpace(DisplayDevice) ? "Fit to display" : $"Fit to {DisplayDevice} · {orientation}";
                }
                return $"Scale {UpscaleScaleFactor}x";
            }
        }

        public string ChainsSummary
        {
            get
            {
                var count = Chains?.Count ?? 0;
                return $"{count} {(count == 1 ? "chain" : "chains")} · grayscale threshold {GrayscaleDetectionThreshold}";
            }
        }

        public string OutputSummary
        {
            get
            {
                var format = WebpSelected ? "WebP" : PngSelected ? "PNG" : AvifSelected ? "AVIF" : JxlSelected ? "JPEG XL" : "JPEG";
                var quality = ShowJxlDistanceValue ? $" d{JxlDistance:0.##}" : ShowLossyCompressionQuality ? $" q{LossyCompressionQuality}" : ShowUseLosslessCompression ? " lossless" : "";
                return string.IsNullOrWhiteSpace(OutputFolderPath) ? $"{format}{quality}" : $"{format}{quality} → {OutputFolderPath}";
            }
        }

        public void ExpandAllSections() => SetAllSectionsExpanded(true);

        public void CollapseAllSections() => SetAllSectionsExpanded(false);

        private void SetAllSectionsExpanded(bool expanded)
        {
            InputSectionExpanded = expanded;
            UpscaleSectionExpanded = expanded;
            ShowAdvancedSettings = expanded;
            OutputSectionExpanded = expanded;
            foreach (var chain in Chains)
            {
                chain.ChainSectionExpanded = expanded;
            }
        }

        private void RaiseSummaries()
        {
            this.RaisePropertyChanged(nameof(InputSummary));
            this.RaisePropertyChanged(nameof(UpscaleSummary));
            this.RaisePropertyChanged(nameof(ChainsSummary));
            this.RaisePropertyChanged(nameof(OutputSummary));
        }

        private void ChainsCollectionChanged(object? sender, NotifyCollectionChangedEventArgs e) => this.RaisePropertyChanged(nameof(ChainsSummary));

        private IDisposable? sub;

        private MainWindowViewModel? _vm;
        public MainWindowViewModel? Vm
        {
            get => _vm;
            set => this.RaiseAndSetIfChanged(ref _vm, value);
        }

        private string _workflowName;
        [DataMember]
        public string WorkflowName
        {
            get => _workflowName;
            set => this.RaiseAndSetIfChanged(ref _workflowName, value);
        }

        private int _workflowIndex;
        [DataMember]
        public int WorkflowIndex
        {
            get => _workflowIndex;
            set => this.RaiseAndSetIfChanged(ref _workflowIndex, value);

        }

        public string WorkflowIcon => $"Numeric{WorkflowIndex}Circle";

        public bool ActiveWorkflow
        {
            get
            {
                Debug.WriteLine($"ActiveWorkflow {WorkflowIndex} == {Vm?.SelectedWorkflowIndex}; {Vm == null}");
                return WorkflowIndex == Vm?.SelectedWorkflowIndex && (!Vm?.ShowAppSettings ?? false);
            }

        }

        public bool IsDefaultWorkflow => WorkflowIndex == 0;

        private int _selectedTabIndex;
        [DataMember]
        public int SelectedTabIndex
        {
            get => _selectedTabIndex;
            set
            {
                if (_selectedTabIndex != value)
                {
                    this.RaiseAndSetIfChanged(ref _selectedTabIndex, value);
                    Vm?.RaisePropertyChanged(nameof(Vm.InputStatusText));  // TODO
                }
            }
        }

        private string _inputFilePath = string.Empty;
        [DataMember]
        public string InputFilePath
        {
            get => _inputFilePath;
            set
            {
                this.RaiseAndSetIfChanged(ref _inputFilePath, value);
                Vm?.RaisePropertyChanged(nameof(Vm.InputStatusText));  // TODO
            }
        }

        private string _inputFolderPath = string.Empty;
        [DataMember]
        public string InputFolderPath
        {
            get => _inputFolderPath;
            set
            {
                this.RaiseAndSetIfChanged(ref _inputFolderPath, value);
                Vm?.RaisePropertyChanged(nameof(Vm.InputStatusText)); // TODO
            }
        }

        private string _outputFilename = "%filename%-mangajanai";
        [DataMember]
        public string OutputFilename
        {
            get => _outputFilename;
            set => this.RaiseAndSetIfChanged(ref _outputFilename, value);
        }

        private string _outputFolderPath = string.Empty;
        [DataMember]
        public string OutputFolderPath
        {
            get => _outputFolderPath;
            set => this.RaiseAndSetIfChanged(ref _outputFolderPath, value);
        }

        private bool _overwriteExistingFiles = false;
        [DataMember]
        public bool OverwriteExistingFiles
        {
            get => _overwriteExistingFiles;
            set => this.RaiseAndSetIfChanged(ref _overwriteExistingFiles, value);
        }

        private bool _upscaleImages = false;
        [DataMember]
        public bool UpscaleImages
        {
            get => _upscaleImages;
            set => this.RaiseAndSetIfChanged(ref _upscaleImages, value);
        }

        private bool _upscaleArchives = true;
        [DataMember]
        public bool UpscaleArchives
        {
            get => _upscaleArchives;
            set => this.RaiseAndSetIfChanged(ref _upscaleArchives, value);
        }

        private int? _resizeHeightAfterUpscale = 2160;
        [DataMember]
        public int? ResizeHeightAfterUpscale
        {
            get => _resizeHeightAfterUpscale;
            set => this.RaiseAndSetIfChanged(ref _resizeHeightAfterUpscale, value ?? 2160);
        }

        private int? _resizeWidthAfterUpscale = 3840;
        [DataMember]
        public int? ResizeWidthAfterUpscale
        {
            get => _resizeWidthAfterUpscale;
            set => this.RaiseAndSetIfChanged(ref _resizeWidthAfterUpscale, value ?? 3840);
        }

        private bool _webpSelected = true;
        [DataMember]
        public bool WebpSelected
        {
            get => _webpSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _webpSelected, value);
                this.RaisePropertyChanged(nameof(ShowUseLosslessCompression));
                RaiseQualityRow();
            }
        }

        private bool _avifSelected = false;
        [DataMember]
        public bool AvifSelected
        {
            get => _avifSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _avifSelected, value);
                RaiseQualityRow();
                this.RaisePropertyChanged(nameof(ShowUseLosslessCompression));
            }
        }

        private bool _jxlSelected = false;
        [DataMember]
        public bool JxlSelected
        {
            get => _jxlSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _jxlSelected, value);
                RaiseQualityRow();
                this.RaisePropertyChanged(nameof(ShowUseLosslessCompression));
            }
        }

        private bool _pngSelected = false;
        [DataMember]
        public bool PngSelected
        {
            get => _pngSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _pngSelected, value);
            }
        }

        private bool _jpegSelected = false;
        [DataMember]
        public bool JpegSelected
        {
            get => _jpegSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _jpegSelected, value);
                RaiseQualityRow();
            }
        }

        public string ImageFormat => WebpSelected ? "webp" : PngSelected ? "png" : AvifSelected ? "avif" : JxlSelected ? "jxl" : "jpg";

        public bool ShowUseLosslessCompression => WebpSelected || JxlSelected || AvifSelected;

        private bool _useLosslessCompression = false;
        [DataMember]
        public bool UseLosslessCompression
        {
            get => _useLosslessCompression;
            set
            {
                this.RaiseAndSetIfChanged(ref _useLosslessCompression, value);
                RaiseQualityRow();
            }
        }

        public bool ShowLossyCompressionQuality => JpegSelected || ((WebpSelected || JxlSelected || AvifSelected) && !UseLosslessCompression);

        // JPEG XL's lossy setting is the quality or its own distance (cjxl's -d), picked beside the box.
        public bool ShowJxlQualityMode => JxlSelected && !UseLosslessCompression;

        public bool ShowQualityValue => ShowLossyCompressionQuality && !(ShowJxlQualityMode && UseJxlDistance);

        public bool ShowJxlDistanceValue => ShowJxlQualityMode && UseJxlDistance;

        public string LossyCompressionLabel => ShowJxlQualityMode ? "Lossy Compression" : "Lossy Compression Quality";

        public string LossyCompressionTip => ShowJxlQualityMode
            ? "Quality level for compression, or JPEG XL's own distance setting (as cjxl's -d, 0 to 25). Lower distance is better quality: 1 is visually lossless (about quality 90), 0.5 is about quality 95.5, and distance 0 or quality 100 is lossless."
            : "Quality level for compression. Note that a quality level of 100 is still lossy.";

        private void RaiseQualityRow()
        {
            this.RaisePropertyChanged(nameof(ShowLossyCompressionQuality));
            this.RaisePropertyChanged(nameof(ShowJxlQualityMode));
            this.RaisePropertyChanged(nameof(ShowQualityValue));
            this.RaisePropertyChanged(nameof(ShowJxlDistanceValue));
            this.RaisePropertyChanged(nameof(LossyCompressionLabel));
            this.RaisePropertyChanged(nameof(LossyCompressionTip));
        }

        private bool _useJxlDistance = false;
        [DataMember]
        public bool UseJxlDistance
        {
            get => _useJxlDistance;
            set
            {
                this.RaiseAndSetIfChanged(ref _useJxlDistance, value);
                this.RaisePropertyChanged(nameof(JxlQualityModeIndex));
                RaiseQualityRow();
            }
        }

        // The Quality / Distance dropdown: 0 is quality, 1 is distance.
        public int JxlQualityModeIndex
        {
            get => UseJxlDistance ? 1 : 0;
            set => UseJxlDistance = value == 1;
        }

        private double? _jxlDistance = 1.0;
        [DataMember]
        public double? JxlDistance
        {
            get => _jxlDistance;
            set => this.RaiseAndSetIfChanged(ref _jxlDistance, value ?? 1.0);
        }

        private int? _lossyCompressionQuality = 80;
        [DataMember]
        public int? LossyCompressionQuality
        {
            get => _lossyCompressionQuality;
            set => this.RaiseAndSetIfChanged(ref _lossyCompressionQuality, value ?? 80);
        }

        private bool _showLossySettings = true;
        [DataMember]
        public bool ShowLossySettings
        {
            get => _showLossySettings;
            set => this.RaiseAndSetIfChanged(ref _showLossySettings, value);
        }

        private bool _modeScaleSelected = true;
        [DataMember]
        public bool ModeScaleSelected
        {
            get => _modeScaleSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _modeScaleSelected, value);
            }
        }

        private int _upscaleScaleFactor = 4;
        [DataMember]
        public int UpscaleScaleFactor
        {
            get => _upscaleScaleFactor;
            set
            {
                this.RaiseAndSetIfChanged(ref _upscaleScaleFactor, value);
                this.RaisePropertyChanged(nameof(Is1x));
                this.RaisePropertyChanged(nameof(Is2x));
                this.RaisePropertyChanged(nameof(Is3x));
                this.RaisePropertyChanged(nameof(Is4x));
            }
        }

        public bool Is1x => UpscaleScaleFactor == 1;
        public bool Is2x => UpscaleScaleFactor == 2;
        public bool Is3x => UpscaleScaleFactor == 3;
        public bool Is4x => UpscaleScaleFactor == 4;


        public void SetUpscaleScaleFactor(int scaleFactor)
        {
            UpscaleScaleFactor = scaleFactor;
        }

        private bool _modeWidthSelected = false;
        [DataMember]
        public bool ModeWidthSelected
        {
            get => _modeWidthSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _modeWidthSelected, value);
            }
        }

        private bool _modeHeightSelected = false;
        [DataMember]
        public bool ModeHeightSelected
        {
            get => _modeHeightSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _modeHeightSelected, value);
            }
        }

        private bool _modeFitToDisplaySelected = false;
        [DataMember]
        public bool ModeFitToDisplaySelected
        {
            get => _modeFitToDisplaySelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _modeFitToDisplaySelected, value);
            }
        }

        // The display's two sides, in either order (the orientation picks which is the width).
        private int _displaySideA;
        private int _displaySideB;

        private string _displayDevice;
        [DataMember]
        public string DisplayDevice
        {
            get => _displayDevice;
            set
            {
                // A listed device or a typed size such as "1404 x 1872"; anything else has no size.
                var size = ReaderDevice.SizeOf(value);
                _displaySideA = size?.Item1 ?? 0;
                _displaySideB = size?.Item2 ?? 0;
                // A connected monitor picked: match how it's rotated now. (Loading a saved workflow
                // sets the saved orientation after this.)
                if (value != _displayDevice && size is (int w, int h) && ReaderDevice.IsRotatedMonitor(value))
                {
                    DisplayPortraitSelected = h > w;
                }
                this.RaiseAndSetIfChanged(ref _displayDevice, value);
                this.RaisePropertyChanged(nameof(DisplayDeviceWidth));
                this.RaisePropertyChanged(nameof(DisplayDeviceHeight));
            }
        }

        // Saved with the workflow, so the CLI (which reads them from the state) and the next launch keep
        // a device's size even after the list drops or renames it. The list wins for a device it has.
        [DataMember]
        public int DisplayDeviceWidth
        {
            get => DisplayPortraitSelected ? Math.Min(_displaySideA, _displaySideB) : Math.Max(_displaySideA, _displaySideB);
            private set => RestoreDisplaySide(ref _displaySideA, value);
        }

        [DataMember]
        public int DisplayDeviceHeight
        {
            get => DisplayPortraitSelected ? Math.Max(_displaySideA, _displaySideB) : Math.Min(_displaySideA, _displaySideB);
            private set => RestoreDisplaySide(ref _displaySideB, value);
        }

        private void RestoreDisplaySide(ref int side, int value)
        {
            if (value > 0 && ReaderDevice.SizeOf(DisplayDevice) == null)
            {
                side = value;
                this.RaisePropertyChanged(nameof(DisplayDeviceWidth));
                this.RaisePropertyChanged(nameof(DisplayDeviceHeight));
            }
        }

        private bool _displayPortraitSelected = true;
        [DataMember]
        public bool DisplayPortraitSelected
        {
            get => _displayPortraitSelected;
            set
            {
                this.RaiseAndSetIfChanged(ref _displayPortraitSelected, value);
                this.RaisePropertyChanged(nameof(DisplayDeviceWidth));
                this.RaisePropertyChanged(nameof(DisplayDeviceHeight));
            }
        }

        private bool _showAdvancedSettings = false;
        [DataMember]
        public bool ShowAdvancedSettings
        {
            get => _showAdvancedSettings;
            set => this.RaiseAndSetIfChanged(ref _showAdvancedSettings, value);
        }

        private int _grayscaleDetectionThreshold = 12;
        [DataMember]
        public int GrayscaleDetectionThreshold
        {
            get => _grayscaleDetectionThreshold;
            set => this.RaiseAndSetIfChanged(ref _grayscaleDetectionThreshold, value);
        }

        private AvaloniaList<UpscaleChain> _chains;
        [DataMember]
        public AvaloniaList<UpscaleChain> Chains
        {
            get => _chains;
            set
            {
                if (_chains != null)
                {
                    _chains.CollectionChanged -= ChainsCollectionChanged;
                }
                this.RaiseAndSetIfChanged(ref _chains, value);
                if (_chains != null)
                {
                    _chains.CollectionChanged += ChainsCollectionChanged;
                }
            }
        }

        private bool _valid = false;
        [IgnoreDataMember]
        public bool Valid
        {
            get => _valid;
            set
            {
                this.RaiseAndSetIfChanged(ref _valid, value);
                if (Vm != null)
                {
                    Vm.RaisePropertyChanged(nameof(Vm.UpscaleEnabled));  // TODO
                    Vm.RaisePropertyChanged(nameof(Vm.LeftStatus));  // TODO
                    Vm.RaisePropertyChanged(nameof(Vm.ContinueEnabled));
                }
            }
        }

        public void SetWebpSelected()
        {
            WebpSelected = true;
            PngSelected = false;
            JpegSelected = false;
            AvifSelected = false;
            JxlSelected = false;
        }

        public void SetPngSelected()
        {
            PngSelected = true;
            WebpSelected = false;
            JpegSelected = false;
            AvifSelected = false;
            JxlSelected = false;
        }

        public void SetJpegSelected()
        {
            JpegSelected = true;
            WebpSelected = false;
            PngSelected = false;
            AvifSelected = false;
            JxlSelected = false;
        }

        public void SetAvifSelected()
        {
            AvifSelected = true;
            JpegSelected = false;
            WebpSelected = false;
            PngSelected = false;
            JxlSelected = false;
        }

        public void SetJxlSelected()
        {
            JxlSelected = true;
            AvifSelected = false;
            JpegSelected = false;
            WebpSelected = false;
            PngSelected = false;
        }

        public void SetModeScaleSelected()
        {
            ModeScaleSelected = true;
            ModeWidthSelected = false;
            ModeHeightSelected = false;
            ModeFitToDisplaySelected = false;
        }

        public void SetModeWidthSelected()
        {
            ModeWidthSelected = true;
            ModeScaleSelected = false;
            ModeHeightSelected = false;
            ModeFitToDisplaySelected = false;
        }

        public void SetModeHeightSelected()
        {
            ModeHeightSelected = true;
            ModeScaleSelected = false;
            ModeWidthSelected = false;
            ModeFitToDisplaySelected = false;
        }

        public void SetModeFitToDisplaySelected()
        {
            ModeFitToDisplaySelected = true;
            ModeHeightSelected = false;
            ModeWidthSelected = false;
            ModeScaleSelected = false;
        }

        public void Validate()
        {
            var valid = true;
            var validationText = new List<string>();
            if (SelectedTabIndex == 0)
            {

                if (string.IsNullOrWhiteSpace(InputFilePath))
                {
                    valid = false;
                    validationText.Add("Input File is required.");
                }
                else if (!File.Exists(InputFilePath))
                {
                    valid = false;
                    validationText.Add("Input File does not exist.");
                }

            }
            else
            {
                if (string.IsNullOrWhiteSpace(InputFolderPath))
                {
                    valid = false;
                    validationText.Add("Input Folder is required.");
                }
                else if (!Directory.Exists(InputFolderPath))
                {
                    valid = false;
                    validationText.Add("Input Folder does not exist.");
                }
            }

            if (string.IsNullOrWhiteSpace(OutputFilename))
            {
                valid = false;
                validationText.Add("Output Filename is required.");
            }

            if (string.IsNullOrWhiteSpace(OutputFolderPath))
            {
                valid = false;
                validationText.Add("Output Folder is required.");
            }

            if (ModeHeightSelected && ResizeHeightAfterUpscale == 0)
            {
                valid = false;
                validationText.Add("Output Height is invalid. Enter a height larger than 0.");
            }

            if (ModeWidthSelected && ResizeWidthAfterUpscale == 0)
            {
                valid = false;
                validationText.Add("Output Width is invalid. Enter a width larger than 0.");
            }

            if (ModeFitToDisplaySelected && (DisplayDeviceWidth == 0 || DisplayDeviceHeight == 0))
            {
                valid = false;
                validationText.Add("Tablet Device or Display is invalid. Pick a device from the list, or type a size such as 1404 x 1872.");
            }

            foreach (var chain in Chains ?? [])
            {
                if (!chain.HasOnnxModel)
                {
                    valid = false;
                    validationText.Add($"Chain {chain.ChainNumber}'s model {chain.ModelFilePath} is a PyTorch model; MangaJaNai GUI 2.0 runs ONNX models. Convert it to ONNX: {UpscaleChain.ConvertModelsUrl}");
                }
                else if ((Vm?.ModelVariantProblem(chain) ?? Vm?.ModelNotInstalledProblem(chain)) is string problem)
                {
                    valid = false;
                    validationText.Add(problem);
                }
            }

            Valid = valid;

            if (Vm != null)
            {
                // TODO
                Vm.CheckInputs();
                if (Vm?.ProgressTotalFiles == 0)
                {
                    Valid = false;
                    validationText.Add($"{Vm?.InputStatusText} selected for upscaling. At least one file must be selected.");
                }
                Vm.ValidationText = string.Join("\n", validationText);
            }
        }
    }

    [DataContract]
    public class UpscaleChain : ReactiveObject
    {
        IBackendService _backendService;

        public UpscaleChain(IBackendService? backendService = null)
        {
            _backendService = backendService ?? Locator.Current.GetService<IBackendService>()!;

            this.WhenAnyValue(x => x.Vm).Subscribe(vm =>
            {
                sub?.Dispose();
                sub = null;
                // The picker lists the view model's (variant-filtered) models once wired up; a chain
                // taken off the view model lets go of its list.
                AttachModelSource(vm?.PickerModels);
                if (vm is null)
                {
                    return;
                }
                sub = vm.WhenAnyValue(
                    x => x.IsExtractingBackend
                    ).Subscribe(x =>
                    {
                        this.RaisePropertyChanged(nameof(ModelFilePath));
                    });
            });

            this.RaisePropertyChanged(nameof(ModelFilePath));

            // The collapsed chains' summaries follow every setting.
            PropertyChanged += (_, e) =>
            {
                if (e.PropertyName is { } name && !name.EndsWith("Summary", StringComparison.Ordinal) && !name.EndsWith("Expanded", StringComparison.Ordinal))
                {
                    this.RaisePropertyChanged(nameof(ChainSummary));
                    this.RaisePropertyChanged(nameof(ActivationSummary));
                    this.RaisePropertyChanged(nameof(UpscaleSummary));
                }
            };
        }

        private IDisposable? sub;

        private MainWindowViewModel? _vm;
        public MainWindowViewModel? Vm
        {
            get => _vm;
            set => this.RaiseAndSetIfChanged(ref _vm, value);
        }

        // ---- collapsible sections ----------------------------------------------------------
        // Saved with the chain (the backend ignores these keys). The default workflow has 16 chains,
        // so a chain starts collapsed, showing its summary; its inner sections start open.

        private bool _chainSectionExpanded = false;
        [DataMember]
        public bool ChainSectionExpanded
        {
            get => _chainSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _chainSectionExpanded, value);
        }

        private bool _activationSectionExpanded = true;
        [DataMember]
        public bool ActivationSectionExpanded
        {
            get => _activationSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _activationSectionExpanded, value);
        }

        private bool _upscaleSectionExpanded = true;
        [DataMember]
        public bool UpscaleSectionExpanded
        {
            get => _upscaleSectionExpanded;
            set => this.RaiseAndSetIfChanged(ref _upscaleSectionExpanded, value);
        }

        // ---- header summaries ------------------------------------------------------------------

        private static string RangeText(string? min, string? max, string any, string unit = "")
        {
            bool noMin = string.IsNullOrEmpty(min) || min == "0" || min == "0x0";
            bool noMax = string.IsNullOrEmpty(max) || max == "0" || max == "0x0";
            return (noMin, noMax) switch
            {
                (true, true) => any,
                (false, true) => $"{min}{unit}+",
                (true, false) => $"up to {max}{unit}",
                _ => $"{min}{unit} - {max}{unit}",
            };
        }

        // "0x1250" -> "1250p", "800x0" -> "800px wide"; a 0 dimension means any.
        private static string? ResolutionText(string? resolution)
        {
            var parts = resolution?.Split('x');
            if (parts is not [var w, var h])
            {
                return resolution;
            }
            return (w.Trim(), h.Trim()) switch
            {
                ("0", "0") => "0",
                ("0", var height) => $"{height}p",
                (var width, "0") => $"{width}px wide",
                _ => resolution,
            };
        }

        private string ResolutionRange => RangeText(ResolutionText(MinResolution), ResolutionText(MaxResolution), "any resolution");

        // "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.onnx" -> "2x IllustrationJaNai_V3denoise_FDAT_M (fp16)":
        // short, but with the precision the name states (a name without one shows none).
        public static string ShortModelName(string? fileName)
        {
            if (string.IsNullOrEmpty(fileName))
            {
                return "no model";
            }
            if (fileName == "No Model")
            {
                return "No Model";
            }
            var name = Path.GetFileNameWithoutExtension(fileName);
            var scale = Regex.Match(name, @"^(\d+x)_");
            if (scale.Success)
            {
                name = $"{scale.Groups[1].Value} {name[scale.Length..]}";
            }
            var cut = Regex.Match(name, @"_(unshuffle|fp16|fp32|bf16|\d+k)(_|$)", RegexOptions.IgnoreCase);
            var shortName = cut.Success && cut.Index > 0 ? name[..cut.Index] : name;
            return ModelVariants.NamedPrecision(fileName) is string precision ? $"{shortName} ({precision})" : shortName;
        }

        private string ImageKinds => (IsColor, IsGrayscale) switch
        {
            (true, true) => "color + grayscale",
            (true, false) => "color",
            (false, true) => "grayscale",
            _ => "no images",
        };

        public string ActivationSummary =>
            $"{ResolutionRange} · {RangeText(MinScaleFactor?.ToString(), MaxScaleFactor?.ToString(), "any scale", "x")} · {ImageKinds}";

        public string UpscaleSummary
        {
            get
            {
                var parts = new List<string> { ShortModelName(ModelFilePath), $"tile {TileLabel(ModelTileSize)}" };
                if (ResizeHeightBeforeUpscale > 0)
                {
                    parts.Add($"resize to {ResizeHeightBeforeUpscale}px tall first");
                }
                else if (ResizeWidthBeforeUpscale > 0)
                {
                    parts.Add($"resize to {ResizeWidthBeforeUpscale}px wide first");
                }
                else if (ResizeFactorBeforeUpscale is { } factor && factor != 100)
                {
                    parts.Add($"resize {factor}% first");
                }
                if (AutoAdjustLevels)
                {
                    parts.Add("auto levels");
                }
                return string.Join(" · ", parts);
            }
        }

        public string ChainSummary =>
            $"{ResolutionRange} · {ImageKinds} → {ShortModelName(ModelFilePath)}";

        private string _chainNumber = string.Empty;
        [DataMember]
        public string ChainNumber
        {
            get => _chainNumber;
            set => this.RaiseAndSetIfChanged(ref _chainNumber, value);
        }

        private string _minResolution = "0x0";
        [DataMember]
        public string MinResolution
        {
            get => _minResolution;
            set => this.RaiseAndSetIfChanged(ref _minResolution, value);
        }

        private string _maxResolution = "0x0";
        [DataMember]
        public string MaxResolution
        {
            get => _maxResolution;
            set => this.RaiseAndSetIfChanged(ref _maxResolution, value);
        }

        private bool _isGrayscale = false;
        [DataMember]
        public bool IsGrayscale
        {
            get => _isGrayscale;
            set => this.RaiseAndSetIfChanged(ref _isGrayscale, value);
        }

        private bool _isColor = false;
        [DataMember]
        public bool IsColor
        {
            get => _isColor;
            set => this.RaiseAndSetIfChanged(ref _isColor, value);
        }

        private int? _minScaleFactor = 0;
        [DataMember]
        public int? MinScaleFactor
        {
            get => _minScaleFactor;
            set => this.RaiseAndSetIfChanged(ref _minScaleFactor, value ?? 0);
        }

        private int? _maxScaleFactor = 0;
        [DataMember]
        public int? MaxScaleFactor
        {
            get => _maxScaleFactor;
            set => this.RaiseAndSetIfChanged(ref _maxScaleFactor, value ?? 0);
        }

        private string _modelFilePath = string.Empty;
        [DataMember]
        public string ModelFilePath
        {
            get => _modelFilePath;
            // Only a choice changes the model. The model ComboBox writes null whenever its selection
            // goes (bound before its list holds the model, the list replaced, the selected item
            // removed): ignored, so a saved model is never lost. Its list always holds this model
            // (ModelChoices), so it shows it, as missing if it isn't installed.
            set
            {
                if (value is null || value == _modelFilePath)
                {
                    return;
                }
                this.RaisePropertyChanging(nameof(ModelFilePath));
                _modelFilePath = value;
                // The list first, so the ComboBox finds the model when told about it.
                UpdateModelChoices();
                this.RaisePropertyChanged(nameof(ModelFilePath));
                this.RaisePropertyChanged(nameof(MissingModel));
                Vm?.OnChainModelChanged(this);
            }
        }

        // ---- the model picker's list -----------------------------------------------------------
        // One list per chain, kept as the same instance (the ComboBox clears its selection, and
        // writes null, when its list is replaced): the shared model list (PickerModels), plus this
        // chain's model last when the list doesn't hold it, marked missing. Last, so adding or
        // removing it never moves the other entries under the ComboBox's selection.

        private AvaloniaList<string>? _modelSource;
        private readonly AvaloniaList<ModelChoice> _modelChoices = [];

        // (A chain shown without a view model lists the installed models.)
        public AvaloniaList<ModelChoice> ModelChoices
        {
            get
            {
                if (_modelSource is null)
                {
                    AttachModelSource(Vm?.PickerModels ?? _backendService?.AllModels);
                }
                return _modelChoices;
            }
        }

        // The picker's items for a model list and the chain's model.
        public static List<ModelChoice> ModelChoicesFor(IEnumerable<string> listed, string model)
        {
            var names = listed.ToList();
            var choices = names.Select(n => new ModelChoice(n, false)).ToList();
            if (!string.IsNullOrEmpty(model) && !names.Contains(model))
            {
                choices.Add(new ModelChoice(model, true));
            }
            return choices;
        }

        private void AttachModelSource(AvaloniaList<string>? source)
        {
            if (ReferenceEquals(source, _modelSource))
            {
                return;
            }
            if (_modelSource != null)
            {
                _modelSource.CollectionChanged -= ModelSourceChanged;
            }
            _modelSource = source;
            if (_modelSource != null)
            {
                _modelSource.CollectionChanged += ModelSourceChanged;
            }
            UpdateModelChoices();
        }

        private void ModelSourceChanged(object? sender, NotifyCollectionChangedEventArgs e) => UpdateModelChoices();

        private bool _staleRemovalPosted;

        private void UpdateModelChoices()
        {
            var wanted = ModelChoicesFor((IEnumerable<string>?)_modelSource ?? [], _modelFilePath);
            if (_modelChoices.SequenceEqual(wanted))
            {
                return;
            }
            if (!_modelChoices.Where(c => !c.Missing).SequenceEqual(wanted.Where(c => !c.Missing)))
            {
                // The model list changed: rebuild, then show the model again.
                _modelChoices.Clear();
                _modelChoices.AddRange(wanted);
                ReselectModel();
                return;
            }
            // Only the missing entry changed. A new one goes in now, before the ComboBox is told
            // about the model; an old one goes after the change is through (removed now, while the
            // ComboBox is still writing a pick, it would disturb the selection).
            if (wanted.LastOrDefault() is { Missing: true } missing && !_modelChoices.Contains(missing))
            {
                _modelChoices.Add(missing);
            }
            if (!_staleRemovalPosted && _modelChoices.Any(c => c.Missing && c.Name != _modelFilePath))
            {
                _staleRemovalPosted = true;
                Dispatcher.UIThread.Post(() =>
                {
                    _staleRemovalPosted = false;
                    for (var i = _modelChoices.Count - 1; i >= 0; i--)
                    {
                        if (_modelChoices[i].Missing && _modelChoices[i].Name != _modelFilePath)
                        {
                            _modelChoices.RemoveAt(i);
                        }
                    }
                });
            }
        }

        // Nothing selected, as opposed to a deliberate "No Model": the images this chain matches
        // are still only resized, so say so.
        public bool MissingModel => string.IsNullOrWhiteSpace(ModelFilePath);

        // The saved value for the default tile size stays "Auto (Estimate)": saved settings, exported
        // workflows (.mwf) and MangaJaNaiCLI (chain::tile_size) all use it. Only the text shown says
        // what it does today: a 512 px tile on every GPU.
        public const string DefaultTile = "Auto (Estimate)";
        public const string DefaultTileLabel = "Default (512)";

        private string _modelTileSize = DefaultTile;
        [DataMember]
        public string ModelTileSize
        {
            get => _modelTileSize;
            set
            {
                this.RaiseAndSetIfChanged(ref _modelTileSize, value);
                this.RaisePropertyChanged(nameof(ModelTileSizeLabel));
            }
        }

        // The tile size box's text: ModelTileSize with the default shown as DefaultTileLabel.
        public string ModelTileSizeLabel
        {
            get => TileLabel(ModelTileSize);
            set => ModelTileSize = value?.Trim() == DefaultTileLabel ? DefaultTile : value ?? DefaultTile;
        }

        public static string TileLabel(string tile) => tile == DefaultTile ? DefaultTileLabel : tile;

        private bool _autoAdjustLevels = false;
        [DataMember]
        public bool AutoAdjustLevels
        {
            get => _autoAdjustLevels;
            set => this.RaiseAndSetIfChanged(ref _autoAdjustLevels, value);
        }

        private int? _resizeHeightBeforeUpscale = 0;
        [DataMember]
        public int? ResizeHeightBeforeUpscale
        {
            get => _resizeHeightBeforeUpscale;
            set => this.RaiseAndSetIfChanged(ref _resizeHeightBeforeUpscale, value ?? 0);
        }

        private int? _resizeWidthBeforeUpscale = 0;
        [DataMember]
        public int? ResizeWidthBeforeUpscale
        {
            get => _resizeWidthBeforeUpscale;
            set => this.RaiseAndSetIfChanged(ref _resizeWidthBeforeUpscale, value ?? 0);
        }

        private double? _resizeFactorBeforeUpscale = 100;
        [DataMember]
        public double? ResizeFactorBeforeUpscale
        {
            get => _resizeFactorBeforeUpscale;
            set => this.RaiseAndSetIfChanged(ref _resizeFactorBeforeUpscale, value ?? 100);
        }



        public const string ConvertModelsUrl = "https://github.com/the-database/MangaJaNaiGUI/tree/main/tools/onnx-export";

        // 2.0 runs ONNX models; an empty model or "No Model" runs none.
        public bool HasOnnxModel =>
            string.IsNullOrWhiteSpace(ModelFilePath) || ModelFilePath == BackendService.NoModel ||
            ModelFilePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase);

        // 1.x's default models were PyTorch files (.pth / .safetensors); 2.0 ships their ONNX exports
        // under the same names, so a saved or imported chain moves to the .onnx file.
        // Bring a chain saved by 1.x up to 2.0: the ONNX default models, and a tile size from the
        // shorter list.
        public void Migrate()
        {
            ModelFilePath = MigrateModelName(ModelFilePath);
            ModelTileSize = MigrateTileSize(ModelTileSize);
        }

        public static string MigrateTileSize(string tile) => tile switch
        {
            "Auto (Estimate)" or "256" or "384" or "512" or "768" or "1024" => tile,
            "128" or "192" => "256",
            "Maximum" or "No Tiling" or "2048" or "4096" => "1024",
            _ => "Auto (Estimate)",
        };

        // The name-only part (no installed models needed); the VM's ApplyModelVariants then moves a
        // shipped family's name to the variant installed (ModelVariants.Resolve).
        public static string MigrateModelName(string model) => ModelVariants.MigrateLegacyName(model);

        // Move to the variant the rule picked (ModelVariants.Resolve); true if the model changed.
        public bool ApplyVariant(ModelVariants.Choice choice)
        {
            if (choice.Model == ModelFilePath)
            {
                return false;
            }
            ModelFilePath = choice.Model;
            return true;
        }

        // Make the model ComboBox show the model again after its list was rebuilt: a rebuilt list
        // clears the ComboBox's selection without changing the setting, and setting the same value
        // again doesn't reselect it.
        public void ReselectModel()
        {
            var model = _modelFilePath;
            _modelFilePath = string.Empty;
            this.RaisePropertyChanged(nameof(ModelFilePath));
            _modelFilePath = model;
            this.RaisePropertyChanged(nameof(ModelFilePath));
        }

        // ---- precision tag -------------------------------------------------------------------
        // The model file's precision as mangajanai_upscale --model-info reads it, beside the model
        // picker; empty for No Model, a missing file or a failed query. The CLI's hint (a faster or
        // runnable precision exists for this backend and GPU) is its tooltip and colors it.

        private string _precisionTag = string.Empty;
        public string PrecisionTag
        {
            get => _precisionTag;
            private set
            {
                this.RaiseAndSetIfChanged(ref _precisionTag, value);
                this.RaisePropertyChanged(nameof(ShowPrecisionTag));
            }
        }

        private string? _precisionHint;
        public string? PrecisionHint
        {
            get => _precisionHint;
            private set
            {
                this.RaiseAndSetIfChanged(ref _precisionHint, value);
                this.RaisePropertyChanged(nameof(HasPrecisionHint));
                this.RaisePropertyChanged(nameof(PrecisionToolTip));
            }
        }

        public bool ShowPrecisionTag => !string.IsNullOrEmpty(PrecisionTag);
        public bool HasPrecisionHint => !string.IsNullOrEmpty(PrecisionHint);
        public string PrecisionToolTip => PrecisionHint ?? $"This model file stores its weights in {PrecisionTag}.";

        // The --model-info query the tag shows (or is waiting for); a result for an older one is dropped.
        internal string? PrecisionQueryKey { get; set; }

        internal void SetPrecision(string? precision, string? hint)
        {
            PrecisionTag = precision is ModelVariants.Fp16 or ModelVariants.Bf16 or ModelVariants.Fp32 ? precision : string.Empty;
            PrecisionHint = PrecisionTag.Length > 0 && !string.IsNullOrWhiteSpace(hint) ? hint : null;
        }

        private string[] _tileSizes = [
    "Auto (Estimate)",
            "Maximum",
            "No Tiling",
            "128",
            "192",
            "256",
            "384",
            "512",
            "768",
            "1024",
            "2048",
            "4096"];

        public string[] TileSizes
        {
            get => _tileSizes;
            set => this.RaiseAndSetIfChanged(ref _tileSizes, value);
        }
    }


    // An entry of a chain's model picker: a model file name, and whether it's missing (the chain's
    // saved model, which isn't installed).
    public sealed record ModelChoice(string Name, bool Missing)
    {
        public override string ToString() => Name;
    }

    // One entry of mangajanai_upscale --list-devices.
    public class BackendDevice
    {
        [JsonProperty("id")]
        public string Id { get; set; } = "";

        [JsonProperty("name")]
        public string Name { get; set; } = "";

        [JsonProperty("vram")]
        public long Vram { get; set; }

        // CUDA compute capability, "major.minor" ("8.9"); null on DirectML (and from older backends).
        [JsonProperty("compute_capability")]
        public string? ComputeCapability { get; set; }

        // The --list-devices output; empty if it isn't a device list.
        public static List<BackendDevice> ParseList(string? json)
        {
            try
            {
                return string.IsNullOrWhiteSpace(json) ? [] : JsonConvert.DeserializeObject<List<BackendDevice>>(json) ?? [];
            }
            catch (JsonException)
            {
                return [];
            }
        }

        // The device list shows every device the backend lists. Devices that share a name (two of the
        // same card) get the end of their id, just long enough to tell them apart: "RTX 5090 (#2600)".
        public static string[] Labels(IReadOnlyList<BackendDevice> devices) =>
            devices.Select(d =>
            {
                var twins = devices.Where(o => o.Name == d.Name).ToList();
                if (twins.Count < 2)
                {
                    return d.Name;
                }
                var longest = twins.Max(o => o.Id.Length);
                var n = Math.Min(4, longest);
                while (n < longest && twins.Select(o => Tail(o.Id, n)).Distinct().Count() < twins.Count)
                {
                    n++;
                }
                return $"{d.Name} (#{Tail(d.Id, n)})";
            }).ToArray();

        private static string Tail(string id, int n) => id.Length <= n ? id : id[^n..];

        // The saved device in a fresh list: by id; if that's gone, the device at the saved position
        // when it has the saved name (which tells identical cards apart), else the first with that
        // name; else the first device.
        public static int Find(IReadOnlyList<BackendDevice> devices, string? id, string? name, int index)
        {
            for (var i = 0; i < devices.Count; i++)
            {
                if (devices[i].Id == id)
                {
                    return i;
                }
            }
            if (index >= 0 && index < devices.Count && devices[index].Name == name)
            {
                return index;
            }
            for (var i = 0; i < devices.Count; i++)
            {
                if (devices[i].Name == name)
                {
                    return i;
                }
            }
            return 0;
        }
    }

    // mangajanai_upscale --model-info's output: the float precision holding most of the model's
    // weights ("fp32", "fp16", "bf16" or "unknown"), and with --backend, a one-sentence hint when that
    // precision is slow or can't run on the backend and GPU (else null).
    public class ModelInfo
    {
        [JsonProperty("precision")]
        public string? Precision { get; set; }

        [JsonProperty("hint")]
        public string? Hint { get; set; }

        // Null if the output isn't a model-info object (a failed query, or a backend without it).
        public static ModelInfo? Parse(string? json)
        {
            if (string.IsNullOrWhiteSpace(json))
            {
                return null;
            }
            try
            {
                return Newtonsoft.Json.Linq.JToken.Parse(json.Trim()) is Newtonsoft.Json.Linq.JObject o
                    ? new ModelInfo { Precision = (string?)o["precision"], Hint = (string?)o["hint"] }
                    : null;
            }
            catch (Exception ex) when (ex is JsonException or InvalidCastException or ArgumentException)
            {
                return null;
            }
        }
    }
}
