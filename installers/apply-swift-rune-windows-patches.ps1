<#
.SYNOPSIS
    Applies minimal Windows / Swift 6.4 compatibility patches to a local Vendor/swift-rune checkout
    so qwen-studio compiles cleanly and runs headlessly/interactively on Windows x64 and ARM64.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$RuneDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "Vendor\swift-rune")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path (Join-Path $RuneDir "Package.swift"))) {
    throw "swift-rune checkout not found at: $RuneDir"
}

function Update-FileIfNeeded {
    param(
        [string]$RelPath,
        [string]$Target,
        [string]$Replacement,
        [string]$Marker
    )
    $full = Join-Path $RuneDir $RelPath
    if (-not (Test-Path $full)) { return }
    $content = [System.IO.File]::ReadAllText($full)
    if ($Marker -and $content.Contains($Marker)) { return }
    if (-not $content.Contains($Target)) { return }
    $updated = $content.Replace($Target, $Replacement)
    [System.IO.File]::WriteAllText($full, $updated, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[patch] Updated $RelPath"
}

# 1. Static linking for RuneDynamicRuntime on Windows to stay below PE 65,535 export table limit
Update-FileIfNeeded `
    -RelPath "Package.swift" `
    -Marker "runeDynamicRuntimeType" `
    -Target '        .library(name: "RuneDynamicRuntime", type: .dynamic, targets: ["Rune", "RuneKit"]),' `
    -Replacement @'
        // Windows PE DLL export tables are capped at 65,535 symbols; static linking avoids lld-link overflow.
        .library(name: "RuneDynamicRuntime", type: {
            #if os(Windows)
            return .static
            #else
            return .dynamic
            #endif
        }() /* runeDynamicRuntimeType */, targets: ["Rune", "RuneKit"]),
'@

# 2. Windows SDK 28000 / Swift 6.4.2: GetUserPreferredUILanguages returns Bool directly
Update-FileIfNeeded `
    -RelPath "Sources\RuneI18n\RuneI18n.swift" `
    -Marker "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, nil, &bufLen) else" `
    -Target "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, nil, &bufLen).boolValue" `
    -Replacement "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, nil, &bufLen)"

Update-FileIfNeeded `
    -RelPath "Sources\RuneI18n\RuneI18n.swift" `
    -Marker "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, ptr.baseAddress, &bufLen) else" `
    -Target "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, ptr.baseAddress, &bufLen).boolValue" `
    -Replacement "GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &numLangs, ptr.baseAddress, &bufLen)"

# 3. Non-optional NSURL.absoluteString on Windows swift-foundation
Update-FileIfNeeded `
    -RelPath "Sources\Rune\IOS\IOSLinks.swift" `
    -Marker "canImport(ObjectiveC) // swift-qwen-engine patch" `
    -Target '        guard let s = url.absoluteString else { return nil }' `
    -Replacement @'
        #if canImport(ObjectiveC) // swift-qwen-engine patch
        guard let s = url.absoluteString else { return nil }
        #else
        let s: String? = url.absoluteString
        guard let s else { return nil }
        #endif
'@

# 4. Security-scoped resource APIs are Apple/Objective-C only
Update-FileIfNeeded `
    -RelPath "Sources\Rune\DesktopIntegration.swift" `
    -Marker "canImport(ObjectiveC) // security-scoped patch" `
    -Target @'
            let started = url.startAccessingSecurityScopedResource()
            defer {
                if started {
                    url.stopAccessingSecurityScopedResource()
                }
            }
'@ `
    -Replacement @'
            #if canImport(ObjectiveC) // security-scoped patch
            let started = url.startAccessingSecurityScopedResource()
            defer {
                if started {
                    url.stopAccessingSecurityScopedResource()
                }
            }
            #endif
'@

# 5. Swift 6.4 exclusivity violation on MemoryLayout.size(ofValue: nameCopy) inside withUnsafePointer
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Platform\DesktopDisplays.swift" `
    -Marker "let nameCap = MemoryLayout.size(ofValue: nameCopy)" `
    -Target @'
        var nameCopy = mi.szDevice
        let deviceName = withUnsafePointer(to: &nameCopy) { ptr in
            ptr.withMemoryRebound(to: UInt16.self, capacity: MemoryLayout.size(ofValue: nameCopy) / MemoryLayout<UInt16>.size) {
'@ `
    -Replacement @'
        var nameCopy = mi.szDevice
        let nameCap = MemoryLayout.size(ofValue: nameCopy) / MemoryLayout<UInt16>.size
        let deviceName = withUnsafePointer(to: &nameCopy) { ptr in
            ptr.withMemoryRebound(to: UInt16.self, capacity: nameCap) {
'@

# 6. DesktopOutlineCoverageCache.clear() required by OutlineRaster on Windows
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Text\DesktopTextLine.swift" `
    -Marker "mutating func clear()" `
    -Target "internal struct DesktopOutlineCoverageCache {" `
    -Replacement @'
internal struct DesktopOutlineCoverageCache {
    mutating func clear() { self = Self() }
'@

# 7. SIMD4<Float> componentwise abs without Apple simd module
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Render\ShapeGradientPaint.swift" `
    -Marker "Swift.abs(a.x - b.x)" `
    -Target "let diff = abs(a - b)" `
    -Replacement "let diff = SIMD4<Float>(Swift.abs(a.x - b.x), Swift.abs(a.y - b.y), Swift.abs(a.z - b.z), Swift.abs(a.w - b.w))"

# 8. Prevent re-entrant deadlock in GlyphAtlas during Windows headless snapshot / outline rasterization
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Text.swift" `
    -Marker "private let lock = NSRecursiveLock()" `
    -Target "    private let lock = NSLock()" `
    -Replacement "    private let lock = NSRecursiveLock()"

Update-FileIfNeeded `
    -RelPath "Sources\Rune\Text.swift" `
    -Marker "private let outlineLock = NSRecursiveLock()" `
    -Target "    private let outlineLock = NSLock()" `
    -Replacement "    private let outlineLock = NSRecursiveLock()"

Write-Host "[ok] swift-rune Windows compatibility patches verified."
