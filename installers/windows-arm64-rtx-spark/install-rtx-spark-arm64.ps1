<#
.SYNOPSIS
    Dedicated Windows ARM64 installer for NVIDIA RTX Spark N1X / GB10 (sm_121a, Unified LPDDR5X).
    Installs Qwen4 Blackwell Swift Engine + optional Qwen4 Studio Control Center.
    Models (RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2) download automatically at runtime.

.EXAMPLE
    irm https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/windows-arm64-rtx-spark/install-rtx-spark-arm64.ps1 | iex
#>
[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "QwenEngine"),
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

$forward = @{
    Profile    = "rtx-spark-arm64"
    InstallDir = $InstallDir
    ReleaseTag = $ReleaseTag
}
if ($WithStudio)     { $forward["WithStudio"]     = $true }
if ($NoStudio)       { $forward["NoStudio"]       = $true }
if ($FromSource)     { $forward["FromSource"]     = $true }
if ($DownloadModels) { $forward["DownloadModels"] = $true }
if ($SkipVerify)     { $forward["SkipVerify"]     = $true }
if ($NoShortcuts)    { $forward["NoShortcuts"]    = $true }
if ($Uninstall)      { $forward["Uninstall"]      = $true }
if ($RemoveModels)   { $forward["RemoveModels"]   = $true }

$rootInstaller = $null
if ($PSScriptRoot) {
    foreach ($cand in @(
        (Join-Path $PSScriptRoot "install.ps1"),
        (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "install.ps1")
    )) {
        if (Test-Path $cand) { $rootInstaller = $cand; break }
    }
}

if ($rootInstaller) {
    & $rootInstaller @forward
} else {
    $tmp = Join-Path $env:TEMP ("qwen-install-rtx-spark-" + [Guid]::NewGuid().ToString("N") + ".ps1")
    try {
        [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/install.ps1" -OutFile $tmp
        & $tmp @forward
    } finally {
        Remove-Item -Force $tmp -ErrorAction SilentlyContinue
    }
}
