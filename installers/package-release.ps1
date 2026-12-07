<#
.SYNOPSIS
    Packages a standalone Windows release bundle (.zip and optional Inno Setup .exe) for:
      - rtx5090-x64      (Windows x86_64 + NVIDIA RTX 5090, sm_120a)
      - rtx-spark-arm64  (Windows ARM64  + NVIDIA RTX Spark N1X / GB10, sm_121a)

.DESCRIPTION
    Stages qwen-engine.exe, optional qwen-studio.exe, QwenEngine_QwenCUDA.bundle,
    swift-rune resource bundles, Swift runtime DLLs, and offline installer wrappers into
    dist/qwen-engine-<target>.zip. If Inno Setup (iscc.exe) is installed, also builds
    dist/Qwen4Engine-Setup-<target>-<version>.exe.
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "rtx5090-x64", "rtx-spark-arm64")]
    [string]$Profile = "auto",

    [string]$Version = "1.0.0",

    [string]$OutDir = "",

    [switch]$SkipBuild,

    [switch]$WithStudio,

    [switch]$RequireExe
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoDir = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $repoDir "dist"
}

$rawArch = [Environment]::GetEnvironmentVariable("PROCESSOR_ARCHITECTURE")
if ([string]::IsNullOrWhiteSpace($rawArch)) { $rawArch = $env:PROCESSOR_ARCHITEW6432 }
$normArch = if ($rawArch -match "ARM64|aarch64") { "arm64" } else { "x64" }

if ($Profile -eq "auto") {
    $Profile = if ($normArch -eq "arm64") { "rtx-spark-arm64" } else { "rtx5090-x64" }
}

if ($Profile -eq "rtx5090-x64") {
    $bundleName = "qwen-engine-windows-x64-rtx5090"
    $wrapperDir = Join-Path $PSScriptRoot "windows-x64-rtx5090"
} else {
    $bundleName = "qwen-engine-windows-arm64-rtx-spark"
    $wrapperDir = Join-Path $PSScriptRoot "windows-arm64-rtx-spark"
}

Push-Location $repoDir
try {
    if (-not $SkipBuild) {
        Write-Host "[*] Building release qwen-engine for $Profile..." -ForegroundColor Cyan
        & swift build -c release --product qwen-engine
        if ($LASTEXITCODE -ne 0) { throw "swift build qwen-engine failed" }

        if ($WithStudio) {
            $vendorRune = Join-Path $repoDir "Vendor\swift-rune"
            if (Test-Path (Join-Path $vendorRune "Package.swift")) {
                & (Join-Path $PSScriptRoot "apply-swift-rune-windows-patches.ps1") -RuneDir $vendorRune
                Write-Host "[*] Building release qwen-studio for $Profile..." -ForegroundColor Cyan
                & swift build -c release --product qwen-studio
                if ($LASTEXITCODE -ne 0) { throw "swift build qwen-studio failed" }
            } else {
                Write-Warning "Vendor/swift-rune not found; packaging qwen-engine without qwen-studio."
            }
        }
    }

    $relDir = Join-Path $repoDir ".build\release"
    if (-not (Test-Path (Join-Path $relDir "qwen-engine.exe"))) {
        throw "Release binary not found at $relDir\qwen-engine.exe. Run without -SkipBuild first."
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $stageDir = Join-Path $OutDir "stage-$bundleName"
    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

    Write-Host "[*] Staging binaries and bundles in $stageDir..." -ForegroundColor Cyan
    Copy-Item (Join-Path $relDir "qwen-engine.exe") $stageDir -Force
    Copy-Item (Join-Path $repoDir "Sources\QwenCUDA\Kernels\qwen4_kernels.cu") $stageDir -Force
    Copy-Item (Join-Path $repoDir "README.md") $stageDir -Force
    Copy-Item (Join-Path $repoDir "install.ps1") $stageDir -Force
    Get-ChildItem -Path $wrapperDir -File | ForEach-Object {
        Copy-Item $_.FullName $stageDir -Force
    }

    if (Test-Path (Join-Path $relDir "QwenEngine_QwenCUDA.bundle")) {
        Copy-Item (Join-Path $relDir "QwenEngine_QwenCUDA.bundle") (Join-Path $stageDir "QwenEngine_QwenCUDA.bundle") -Recurse -Force
    }

    $hasStudio = Test-Path (Join-Path $relDir "qwen-studio.exe")
    if ($hasStudio) {
        Copy-Item (Join-Path $relDir "qwen-studio.exe") $stageDir -Force
        foreach ($b in @("swift-rune_Rune.bundle", "swift-rune_RuneKit.bundle")) {
            $bPath = Join-Path $relDir $b
            if (Test-Path $bPath) {
                Copy-Item $bPath (Join-Path $stageDir $b) -Recurse -Force
            }
        }
    }

    # Bundle Swift runtime DLLs for standalone execution without requiring Swift installed
    $runtimeCandidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Swift\Runtimes"),
        "C:\Program Files\Swift\Runtimes"
    )
    $dllSrc = $null
    foreach ($runtimeRoot in $runtimeCandidates) {
        if (Test-Path $runtimeRoot) {
            $dllSrc = Get-ChildItem -Path $runtimeRoot -Directory | Sort-Object Name -Descending | ForEach-Object {
                Join-Path $_.FullName "usr\bin"
            } | Where-Object { Test-Path $_ } | Select-Object -First 1
            if ($dllSrc) { break }
        }
    }
    if (-not $dllSrc) {
        $swiftCmd = Get-Command swift.exe -ErrorAction SilentlyContinue
        if ($swiftCmd) {
            $tBin = Split-Path -Parent $swiftCmd.Source
            if (Test-Path (Join-Path $tBin "swiftCore.dll")) { $dllSrc = $tBin }
        }
    }
    if ($dllSrc) {
        Get-ChildItem -Path $dllSrc -Filter "*.dll" | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $stageDir $_.Name) -Force
        }
        Write-Host "[OK] Bundled Swift runtime DLLs from $dllSrc" -ForegroundColor Green
    } else {
        Write-Warning "Could not locate Swift runtime DLL directory!"
    }

    $zipPath = Join-Path $OutDir "$bundleName.zip"
    if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
    Write-Host "[*] Creating portable ZIP archive: $zipPath..." -ForegroundColor Cyan
    Compress-Archive -Path (Join-Path $stageDir "*") -DestinationPath $zipPath -CompressionLevel Optimal
    Write-Host "[OK] Created $zipPath ($([math]::Round((Get-Item $zipPath).Length / 1MB, 1)) MiB)" -ForegroundColor Green

    # Inno Setup native .exe wizard installer
    $isccPath = $null
    $isccCmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($isccCmd) {
        $isccPath = $isccCmd.Source
    } else {
        foreach ($p in @(
            (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
            "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
            "C:\Program Files\Inno Setup 6\ISCC.exe"
        )) {
            if (Test-Path $p) { $isccPath = $p; break }
        }
    }
    if ($isccPath) {
        Write-Host "[*] Building Inno Setup GUI installer (.exe) with $isccPath..." -ForegroundColor Cyan
        & $isccPath "/DAppVersion=$Version" "/DTargetProfile=$Profile" "/DStageDir=$stageDir" "/DOutDir=$OutDir" (Join-Path $PSScriptRoot "windows-setup.iss")
        if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit $LASTEXITCODE" }
        $builtExes = Get-ChildItem -Path $OutDir -Filter "Qwen4Engine-Setup-*.exe" | Sort-Object LastWriteTime -Descending
        foreach ($e in $builtExes | Select-Object -First 1) {
            Write-Host "[OK] Created $($e.FullName) ($([math]::Round($e.Length / 1MB, 1)) MiB)" -ForegroundColor Green
        }
    } else {
        if ($RequireExe) {
            throw "Inno Setup (ISCC.exe) is required when -RequireExe is specified. Install via: winget install -e --id JRSoftware.InnoSetup"
        }
        Write-Host "[INFO] Inno Setup (iscc) not installed; portable ZIP + script installers created in $OutDir." -ForegroundColor DarkGray
    }
} finally {
    Pop-Location
}
