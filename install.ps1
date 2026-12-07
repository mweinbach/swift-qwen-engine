<#
.SYNOPSIS
    Universal Windows installer for Qwen4 Blackwell Swift Engine & Qwen Studio.
    Supports:
      - Windows x86_64 with NVIDIA RTX 5090 (sm_120a, 32 GiB GDDR7)
      - Windows ARM64  with NVIDIA RTX Spark N1X / GB10 (sm_121a, Unified LPDDR5X)

.DESCRIPTION
    Auto-detects your CPU architecture and Blackwell GPU (or accepts -Profile), checks CUDA
    driver & NVRTC/cuBLAS libraries, installs prebuilt standalone release binaries when available
    (or builds from source with Swift 6.4), bundles Swift runtime DLLs and CUDA kernel resources,
    adds the install folder to User PATH, creates Start Menu shortcuts, and verifies Blackwell
    kernels with `qwen-engine selftest --gpu-only`.

    Models (RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2) are downloaded automatically at runtime on
    first launch (or immediately if -DownloadModels is passed).

.EXAMPLE
    irm https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/install.ps1 | iex

.EXAMPLE
    .\install.ps1 -Profile rtx5090-x64 -WithStudio -DownloadModels

.EXAMPLE
    .\install.ps1 -Profile rtx-spark-arm64 -WithStudio
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "rtx5090-x64", "rtx-spark-arm64")]
    [string]$Profile = "auto",

    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "QwenEngine"),

    [string]$RepoUrl = "https://github.com/mweinbach/swift-qwen-engine.git",

    [string]$ReleaseTag = "latest",

    [switch]$WithStudio,

    [switch]$NoStudio,

    [switch]$FromSource,

    [switch]$DownloadModels,

    [switch]$SkipVerify,

    [switch]$NoShortcuts,

    [switch]$Uninstall,

    [switch]$RemoveModels
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

try {
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
} catch {}

function Write-Banner($title) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  $title" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
}

function Write-Step($msg) { Write-Host "[*] $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "[OK] $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "[ERROR] $msg" -ForegroundColor Red }

# Handle uninstall cleanly
if ($Uninstall) {
    Write-Banner "Uninstalling Qwen4 Blackwell Engine"
    $startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Qwen4 Blackwell Engine"
    if (Test-Path $startMenuDir) {
        Remove-Item -Recurse -Force $startMenuDir
        Write-Ok "Removed Start Menu shortcuts"
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($userPath) {
        $entries = $userPath.Split(";") | Where-Object { $_ -and ($_.TrimEnd("\") -ine $InstallDir.TrimEnd("\")) }
        [Environment]::SetEnvironmentVariable("Path", ($entries -join ";"), "User")
        Write-Ok "Removed $InstallDir from User PATH"
    }

    if (Test-Path $InstallDir) {
        $modelsDir = Join-Path $InstallDir "models"
        if (-not $RemoveModels -and (Test-Path $modelsDir)) {
            Get-ChildItem -Path $InstallDir -Force | Where-Object { $_.Name -ine "models" } | Remove-Item -Recurse -Force
            Write-Ok "Removed installed binaries (preserved cached models at $modelsDir; pass -RemoveModels to delete them)"
        } else {
            Remove-Item -Recurse -Force $InstallDir
            Write-Ok "Removed $InstallDir"
        }
    } else {
        Write-Warn "Install directory not found: $InstallDir"
    }
    exit 0
}

# 1. Detect Architecture & Target Profile
$rawArch = [Environment]::GetEnvironmentVariable("PROCESSOR_ARCHITECTURE")
if ([string]::IsNullOrWhiteSpace($rawArch)) { $rawArch = $env:PROCESSOR_ARCHITEW6432 }
$normArch = if ($rawArch -match "ARM64|aarch64") { "arm64" } else { "x64" }

if ($Profile -eq "auto") {
    if ($normArch -eq "arm64") {
        $Profile = "rtx-spark-arm64"
    } else {
        $Profile = "rtx5090-x64"
    }
}

if ($Profile -eq "rtx5090-x64") {
    $targetLabel   = "Windows x86_64 + NVIDIA RTX 5090 (sm_120a)"
    $expectedArch  = "x64"
    $expectedSm    = "sm_120a"
    $assetZipName  = "qwen-engine-windows-x64-rtx5090.zip"
    $defaultSeqLen = 16384
} else {
    $targetLabel   = "Windows ARM64 + NVIDIA RTX Spark N1X / GB10 (sm_121a)"
    $expectedArch  = "arm64"
    $expectedSm    = "sm_121a"
    $assetZipName  = "qwen-engine-windows-arm64-rtx-spark.zip"
    $defaultSeqLen = 16384
}

Write-Banner "Qwen4 Blackwell Engine Installer"
Write-Host "  Target Profile : $Profile ($targetLabel)"
Write-Host "  Host CPU Arch  : $rawArch ($normArch)"
Write-Host "  Install Dir    : $InstallDir"
Write-Host "  Models Cache   : $(Join-Path $InstallDir 'models') (auto-downloaded at runtime)"

if ($normArch -ne $expectedArch) {
    Write-Warn "Host CPU architecture is '$normArch' but profile '$Profile' expects '$expectedArch'."
    Write-Warn "Use -Profile rtx5090-x64 on x86_64 PCs or -Profile rtx-spark-arm64 on RTX Spark ARM64."
}

# 2. Probe NVIDIA Blackwell GPU & CUDA Libraries
Write-Step "Checking NVIDIA GPU and CUDA 12.8-13.5 runtime libraries..."
$gpuName = "Unknown NVIDIA GPU"
$gpuCap  = "unknown"
$gpuMem  = "unknown"
$driverV = "unknown"

$nvidiaSmiPath = $null
$nvidiaSmiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmiCmd) {
    $nvidiaSmiPath = $nvidiaSmiCmd.Source
} elseif (Test-Path "C:\Windows\System32\nvidia-smi.exe") {
    $nvidiaSmiPath = "C:\Windows\System32\nvidia-smi.exe"
}
if ($nvidiaSmiPath) {
    try {
        $smiOut = (& $nvidiaSmiPath --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($smiOut) {
            $parts = $smiOut.Split(",") | ForEach-Object { $_.Trim() }
            if ($parts.Count -ge 4) {
                $gpuName = $parts[0]
                $gpuCap  = $parts[1]
                $gpuMem  = $parts[2]
                $driverV = $parts[3]
            }
            Write-Ok "GPU Detected: $gpuName (Compute $gpuCap, Memory $gpuMem, Driver $driverV)"
            if ($gpuCap -notmatch "^12\.") {
                Write-Warn "Detected Compute Capability '$gpuCap'. This engine targets NVIDIA Blackwell SM 12.0 (RTX 5090) / SM 12.1 (RTX Spark GB10)."
            }
        }
    } catch {
        Write-Warn "Could not query nvidia-smi: $($_.Exception.Message)"
    }
} else {
    Write-Warn "nvidia-smi not found. Make sure the NVIDIA Blackwell Game Ready / Studio / Spark driver is installed."
}

function Find-CudaRuntimeDir {
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:CUDA_PATH) {
        $candidates.Add((Join-Path $env:CUDA_PATH "bin\arm64"))
        $candidates.Add((Join-Path $env:CUDA_PATH "bin\x64"))
        $candidates.Add((Join-Path $env:CUDA_PATH "bin"))
    }
    if ($env:USERPROFILE) {
        $candidates.Add((Join-Path $env:USERPROFILE "cuda-13.5-arm64\bin"))
        $candidates.Add((Join-Path $env:USERPROFILE "cuda-13.5\bin"))
        $candidates.Add((Join-Path $env:USERPROFILE "cuda\bin"))
    }
    if ($env:LOCALAPPDATA) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA "CUDA\bin"))
    }
    foreach ($ver in @("v13.5", "v13.4", "v13.2", "v13.1", "v13.0", "v12.9", "v12.8")) {
        foreach ($sub in @("bin\arm64", "bin\x64", "bin")) {
            $candidates.Add("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\$ver\$sub")
        }
    }
    foreach ($d in $candidates) {
        if (-not (Test-Path $d)) { continue }
        $hasNvrtc  = (Test-Path (Join-Path $d "nvrtc64_130_0.dll")) -or (Test-Path (Join-Path $d "nvrtc64_120_0.dll"))
        $hasCublas = (Test-Path (Join-Path $d "cublas64_13.dll"))   -or (Test-Path (Join-Path $d "cublas64_12.dll"))
        if ($hasNvrtc -and $hasCublas) {
            return $d
        }
    }
    return $null
}

$cudaBinDir = Find-CudaRuntimeDir
if ($cudaBinDir) {
    Write-Ok "CUDA NVRTC + cuBLAS runtime found: $cudaBinDir"
} else {
    Write-Warn "CUDA NVRTC/cuBLAS DLLs (nvrtc64_130_0.dll / cublas64_13.dll or 12.x) were not found."
    if ($Profile -eq "rtx5090-x64") {
        Write-Host "  Install NVIDIA CUDA Toolkit 12.8+ / 13.x for Windows x64:" -ForegroundColor Yellow
        Write-Host "    winget install -e --id Nvidia.CUDA" -ForegroundColor White
        Write-Host "    or https://developer.nvidia.com/cuda-downloads" -ForegroundColor White
    } else {
        Write-Host "  Install NVIDIA CUDA Toolkit 13.5 for Windows ARM64 (RTX Spark N1X):" -ForegroundColor Yellow
        Write-Host "    Extract to %USERPROFILE%\cuda-13.5-arm64 or set CUDA_PATH" -ForegroundColor White
    }
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

# Helper: Locate Swift runtime DLLs so installed binaries run standalone
function Copy-SwiftRuntimeDlls([string]$DestDir) {
    $dllDirs = @()
    foreach ($runtimeRoot in @(
        (Join-Path $env:LOCALAPPDATA "Programs\Swift\Runtimes"),
        "C:\Program Files\Swift\Runtimes"
    )) {
        if (Test-Path $runtimeRoot) {
            $found = Get-ChildItem -Path $runtimeRoot -Directory | Sort-Object Name -Descending | ForEach-Object {
                Join-Path $_.FullName "usr\bin"
            } | Where-Object { Test-Path $_ }
            if ($found) { $dllDirs += $found }
        }
    }
    if ($dllDirs.Count -eq 0) {
        $swiftCmd = Get-Command swift.exe -ErrorAction SilentlyContinue
        if ($swiftCmd) {
            $toolchainBin = Split-Path -Parent $swiftCmd.Source
            if (Test-Path (Join-Path $toolchainBin "swiftCore.dll")) {
                $dllDirs = @($toolchainBin)
            }
        }
    }
    if ($dllDirs.Count -gt 0) {
        $srcBin = $dllDirs[0]
        $dlls = Get-ChildItem -Path $srcBin -Filter "*.dll" -ErrorAction SilentlyContinue
        foreach ($dll in $dlls) {
            Copy-Item -Path $dll.FullName -Destination (Join-Path $DestDir $dll.Name) -Force
        }
        Write-Ok "Bundled $($dlls.Count) Swift runtime DLLs from $srcBin"
    }
}

# 3. Try Prebuilt Release Package (unless -FromSource or local prebuilt bundle exists)
$installedPrebuilt = $false

# 3a. Check if running inside an extracted portable release folder
$scriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$localPrebuiltEngine = Join-Path $scriptRoot "qwen-engine.exe"
if (-not $FromSource -and (Test-Path $localPrebuiltEngine) -and -not (Test-Path (Join-Path $scriptRoot "Package.swift"))) {
    Write-Step "Installing from local prebuilt package at $scriptRoot..."
    foreach ($item in @("qwen-engine.exe", "qwen-studio.exe", "qwen4_kernels.cu", "QwenEngine_QwenCUDA.bundle", "swift-rune_Rune.bundle", "swift-rune_RuneKit.bundle")) {
        $src = Join-Path $scriptRoot $item
        if (Test-Path $src) {
            Copy-Item -Path $src -Destination (Join-Path $InstallDir $item) -Recurse -Force
        }
    }
    Get-ChildItem -Path $scriptRoot -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $InstallDir $_.Name) -Force
    }
    $installedPrebuilt = $true
    Write-Ok "Copied prebuilt binaries and resource bundles to $InstallDir"
}

# 3b. Check GitHub Releases for a matching prebuilt zip
if (-not $FromSource -and -not $installedPrebuilt) {
    $apiUrl = if ($ReleaseTag -eq "latest") {
        "https://api.github.com/repos/mweinbach/swift-qwen-engine/releases/latest"
    } else {
        "https://api.github.com/repos/mweinbach/swift-qwen-engine/releases/tags/$ReleaseTag"
    }
    Write-Step "Checking GitHub Releases for prebuilt package ($assetZipName)..."
    try {
        $headers = @{ "User-Agent" = "qwen-engine-installer" }
        $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 15 -ErrorAction Stop
        $asset = $release.assets | Where-Object { $_.name -eq $assetZipName } | Select-Object -First 1
        if ($asset) {
            $tmpZip = Join-Path $env:TEMP $assetZipName
            $tmpExtract = Join-Path $env:TEMP ("qwen-install-" + [Guid]::NewGuid().ToString("N"))
            Write-Step "Downloading prebuilt release $($release.tag_name): $($asset.name)..."
            & curl.exe -fL --retry 3 -o $tmpZip $asset.browser_download_url
            if ($LASTEXITCODE -ne 0) { throw "Failed to download release asset" }
            Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force
            Get-ChildItem -Path $tmpExtract | ForEach-Object {
                Copy-Item -Path $_.FullName -Destination (Join-Path $InstallDir $_.Name) -Recurse -Force
            }
            Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue
            Remove-Item -Recurse -Force $tmpExtract -ErrorAction SilentlyContinue
            $installedPrebuilt = $true
            Write-Ok "Installed prebuilt release $($release.tag_name) to $InstallDir"
        } else {
            Write-Host "  No prebuilt asset '$assetZipName' published yet; falling back to local source build." -ForegroundColor DarkGray
        }
    } catch {
        Write-Host "  No GitHub Release found yet; building cleanly from source." -ForegroundColor DarkGray
    }
}

# 4. Build From Source Fallback (or explicit -FromSource)
if (-not $installedPrebuilt) {
    Write-Step "Preparing source build for $Profile..."

    # Locate or clone repo
    $repoDir = $null
    foreach ($cand in @($scriptRoot, (Split-Path -Parent $scriptRoot), (Split-Path -Parent (Split-Path -Parent $scriptRoot)), (Get-Location).Path)) {
        if ($cand -and (Test-Path (Join-Path $cand "Package.swift")) -and (Test-Path (Join-Path $cand "Sources\QwenCUDA\Kernels\qwen4_kernels.cu"))) {
            $repoDir = $cand
            break
        }
    }

    if (-not $repoDir) {
        $gitCmd = Get-Command git -ErrorAction SilentlyContinue
        if (-not $gitCmd) {
            throw "Git is required to clone swift-qwen-engine. Install Git (winget install Git.Git) and re-run."
        }
        $repoDir = Join-Path $InstallDir "src"
        if (Test-Path (Join-Path $repoDir ".git")) {
            Write-Step "Updating existing source checkout at $repoDir..."
            & git -C $repoDir pull --ff-only
        } else {
            Write-Step "Cloning $RepoUrl into $repoDir..."
            & git clone --depth 1 $RepoUrl $repoDir
            if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
        }
    } else {
        Write-Ok "Using local repository checkout: $repoDir"
    }

    # Verify Swift 6.3+ / 6.4+ toolchain
    $swiftCmd = Get-Command swift.exe -ErrorAction SilentlyContinue
    if (-not $swiftCmd) {
        Write-Warn "Swift toolchain not found in PATH."
        $wingetCmd = Get-Command winget -ErrorAction SilentlyContinue
        if ($wingetCmd) {
            Write-Host "  You can install Swift for Windows with: winget install -e --id Swift.Toolchain" -ForegroundColor Yellow
        }
        throw "Swift 6.4+ toolchain is required to build from source (https://www.swift.org/install/windows/)."
    }
    $swiftVer = (& swift --version | Select-Object -First 1)
    Write-Ok "Found $swiftVer"

    # Decide whether to also build Qwen Studio GUI
    $buildStudio = $false
    if ($WithStudio) {
        $buildStudio = $true
    } elseif (-not $NoStudio) {
        $hasVendorRune = Test-Path (Join-Path $repoDir "Vendor\swift-rune\Package.swift")
        if ($hasVendorRune) {
            $buildStudio = $true
        }
    }

    if ($buildStudio) {
        $vendorRune = Join-Path $repoDir "Vendor\swift-rune"
        if (-not (Test-Path (Join-Path $vendorRune "Package.swift"))) {
            $gitCmd = Get-Command git -ErrorAction SilentlyContinue
            if ($gitCmd) {
                Write-Step "Fetching mweinbach/swift-rune into Vendor/swift-rune for Qwen Studio UI..."
                New-Item -ItemType Directory -Force -Path (Join-Path $repoDir "Vendor") | Out-Null
                & git clone --depth 1 https://github.com/mweinbach/swift-rune.git $vendorRune
                if ($LASTEXITCODE -ne 0) {
                    Write-Warn "Could not clone swift-rune; continuing with CLI/API server (qwen-engine) only."
                    $buildStudio = $false
                }
            } else {
                Write-Warn "Git not available to fetch swift-rune; building qwen-engine CLI/server only."
                $buildStudio = $false
            }
        }
        if ($buildStudio) {
            $patchScript = Join-Path $repoDir "installers\apply-swift-rune-windows-patches.ps1"
            if (Test-Path $patchScript) {
                & $patchScript -RuneDir $vendorRune
            }
        }
    }

    Push-Location $repoDir
    try {
        Write-Step "Building release qwen-engine ($expectedSm Blackwell kernels + API server)..."
        & swift build -c release --product qwen-engine
        if ($LASTEXITCODE -ne 0) { throw "swift build --product qwen-engine failed (exit $LASTEXITCODE)" }
        Write-Ok "Built qwen-engine.exe"

        if ($buildStudio) {
            Write-Step "Building release qwen-studio (Swift-Rune native desktop UI; first release build may take several minutes)..."
            & swift build -c release --product qwen-studio
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "qwen-studio build failed (exit $LASTEXITCODE); continuing with qwen-engine.exe installed."
                $buildStudio = $false
            } else {
                Write-Ok "Built qwen-studio.exe"
            }
        }

        $relDir = Join-Path $repoDir ".build\release"
        Write-Step "Staging standalone binaries and resource bundles to $InstallDir..."
        Copy-Item -Path (Join-Path $relDir "qwen-engine.exe") -Destination (Join-Path $InstallDir "qwen-engine.exe") -Force
        if (Test-Path (Join-Path $relDir "QwenEngine_QwenCUDA.bundle")) {
            Copy-Item -Path (Join-Path $relDir "QwenEngine_QwenCUDA.bundle") -Destination (Join-Path $InstallDir "QwenEngine_QwenCUDA.bundle") -Recurse -Force
        }
        Copy-Item -Path (Join-Path $repoDir "Sources\QwenCUDA\Kernels\qwen4_kernels.cu") -Destination (Join-Path $InstallDir "qwen4_kernels.cu") -Force

        if ($buildStudio -and (Test-Path (Join-Path $relDir "qwen-studio.exe"))) {
            Copy-Item -Path (Join-Path $relDir "qwen-studio.exe") -Destination (Join-Path $InstallDir "qwen-studio.exe") -Force
            foreach ($b in @("swift-rune_Rune.bundle", "swift-rune_RuneKit.bundle")) {
                $bSrc = Join-Path $relDir $b
                if (Test-Path $bSrc) {
                    Copy-Item -Path $bSrc -Destination (Join-Path $InstallDir $b) -Recurse -Force
                }
            }
        }
        Copy-SwiftRuntimeDlls -DestDir $InstallDir
    } finally {
        Pop-Location
    }
}

# 5. Write Hardware Profile Metadata & Add to User PATH
$profileObj = [ordered]@{
    profile        = $Profile
    architecture   = $normArch
    targetArchSm   = $expectedSm
    detectedGpu    = $gpuName
    computeCap     = $gpuCap
    cudaDriver     = $driverV
    cudaRuntimeDir = $cudaBinDir
    defaultSeqLen  = $defaultSeqLen
    modelsRoot     = (Join-Path $InstallDir "models")
    installedAtUtc = (Get-Date).ToUniversalTime().ToString("o")
}
$profileObj | ConvertTo-Json -Depth 3 | Set-Content -Path (Join-Path $InstallDir "install-profile.json") -Encoding UTF8

# Save uninstall helper inside InstallDir
$selfScript = $MyInvocation.MyCommand.Path
if ($selfScript -and (Test-Path $selfScript)) {
    Copy-Item -Path $selfScript -Destination (Join-Path $InstallDir "install.ps1") -Force -ErrorAction SilentlyContinue
}

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathParts = @()
if ($userPath) { $pathParts = $userPath.Split(";") | Where-Object { $_ } }
$alreadyInPath = $pathParts | Where-Object { $_.TrimEnd("\") -ieq $InstallDir.TrimEnd("\") }
if (-not $alreadyInPath) {
    $newUserPath = ($pathParts + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    $env:Path = "$InstallDir;$env:Path"
    Write-Ok "Added $InstallDir to User PATH"
} else {
    Write-Ok "$InstallDir is already in User PATH"
}

# 6. Create Start Menu Shortcuts
if (-not $NoShortcuts) {
    try {
        $startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Qwen4 Blackwell Engine"
        New-Item -ItemType Directory -Force -Path $startMenuDir | Out-Null
        $wsh = New-Object -ComObject WScript.Shell

        $studioExe = Join-Path $InstallDir "qwen-studio.exe"
        if (Test-Path $studioExe) {
            $sc = $wsh.CreateShortcut((Join-Path $startMenuDir "Qwen4 Studio.lnk"))
            $sc.TargetPath = $studioExe
            $sc.WorkingDirectory = $InstallDir
            $sc.Description = "Qwen4-35B-A3B Blackwell Studio ($Profile)"
            $sc.Save()
        }

        $cliSc = $wsh.CreateShortcut((Join-Path $startMenuDir "Qwen4 Engine CLI.lnk"))
        $cliSc.TargetPath = "powershell.exe"
        $cliSc.Arguments = "-NoExit -Command `"Set-Location '$InstallDir'; .\qwen-engine.exe help`""
        $cliSc.WorkingDirectory = $InstallDir
        $cliSc.Description = "Qwen4 Blackwell Inference Engine CLI ($Profile)"
        $cliSc.Save()

        Write-Ok "Created Start Menu shortcuts in $startMenuDir"
    } catch {
        Write-Warn "Skipped Start Menu shortcuts: $($_.Exception.Message)"
    }
}

# 7. Verify Blackwell CUDA Kernels (--gpu-only requires zero model files!)
$installedEngine = Join-Path $InstallDir "qwen-engine.exe"
if (-not $SkipVerify -and (Test-Path $installedEngine)) {
    Write-Step "Verifying Blackwell CUDA kernels (qwen-engine selftest --gpu-only)..."
    & $installedEngine selftest --gpu-only
    if ($LASTEXITCODE -eq 0) {
        Write-Ok "Blackwell GPU kernel self-test PASSED!"
    } else {
        Write-Warn "GPU self-test exited with code $LASTEXITCODE. Ensure NVIDIA Blackwell driver + CUDA NVRTC/cuBLAS runtime are installed."
    }
}

# 8. Optional Immediate Model Download
if ($DownloadModels -and (Test-Path $installedEngine)) {
    Write-Step "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2 from Hugging Face..."
    & $installedEngine download
}

Write-Banner "Installation Complete ($Profile)"
Write-Host "  Installed to : $InstallDir" -ForegroundColor White
Write-Host "  CLI binary   : $installedEngine" -ForegroundColor White
if (Test-Path (Join-Path $InstallDir "qwen-studio.exe")) {
    Write-Host "  Desktop UI   : $(Join-Path $InstallDir 'qwen-studio.exe')" -ForegroundColor White
}
Write-Host ""
Write-Host "  Quick Start (models auto-download from Hugging Face on first run):" -ForegroundColor Cyan
Write-Host "    qwen-engine run --prompt `"Explain Blackwell NVFP4 MoE in 3 bullets.`"" -ForegroundColor White
Write-Host "    qwen-engine serve --host 127.0.0.1 --port 8080" -ForegroundColor White
Write-Host "    qwen-engine download     # pre-fetch & verify ~48.3 GiB models ahead of time" -ForegroundColor White
if (Test-Path (Join-Path $InstallDir "qwen-studio.exe")) {
    Write-Host "    qwen-engine ui           # launch Qwen4 Studio Control Center" -ForegroundColor White
}
Write-Host ""
