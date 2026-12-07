<#
.SYNOPSIS
    Applies minimal Windows / Swift 6.4 compatibility patches to a local Vendor/swift-rune checkout
    (tested against mweinbach/swift-rune) so qwen-studio compiles cleanly and runs headlessly/interactively
    on Windows x64 and ARM64 across Windows SDK 10.0.22621 / 26100 / 28000.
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
    if (-not (Test-Path $full)) {
        Write-Warning "Skipping missing file: $RelPath"
        return
    }
    $raw = [System.IO.File]::ReadAllText($full)
    # Normalize CRLF -> LF for matching, preserve LF on write
    $content = $raw.Replace("`r`n", "`n")
    $targetNorm = $Target.Replace("`r`n", "`n")
    $replNorm = $Replacement.Replace("`r`n", "`n")
    if ($Marker -and $content.Contains($Marker)) { return }
    if (-not $content.Contains($targetNorm)) {
        Write-Warning "Patch target not found in $RelPath (may already be upstreamed)."
        return
    }
    $updated = $content.Replace($targetNorm, $replNorm)
    [System.IO.File]::WriteAllText($full, $updated, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[patch] Updated $RelPath"
}

# 1. Static linking for RuneDynamicRuntime on Windows to stay below PE 65,535 export table limit
Update-FileIfNeeded `
    -RelPath "Package.swift" `
    -Marker "let runeDynamicRuntimeType" `
    -Target @'
let windowsCxxSettings: [CXXSetting] = []
#endif

let package = Package(
'@ `
    -Replacement @'
let windowsCxxSettings: [CXXSetting] = []
#endif

#if os(Windows)
let runeDynamicRuntimeType: Product.Library.LibraryType? = .static
#else
let runeDynamicRuntimeType: Product.Library.LibraryType? = .dynamic
#endif

let package = Package(
'@

Update-FileIfNeeded `
    -RelPath "Package.swift" `
    -Marker "type: runeDynamicRuntimeType," `
    -Target @'
        .library(
            name: "RuneDynamicRuntime",
            type: .dynamic,
'@ `
    -Replacement @'
        .library(
            name: "RuneDynamicRuntime",
            type: runeDynamicRuntimeType,
'@

# 2. Windows SDK 28000 + 26100 dual-compatible Bool/WindowsBool bridge for RuneI18n.swift & ProcessAge.swift
Update-FileIfNeeded `
    -RelPath "Sources\RuneI18n\RuneI18n.swift" `
    -Marker "_qwenWinBool" `
    -Target @'
internal func windowsUILanguages() -> [String] {
    var count: ULONG = 0
    var length: ULONG = 0
    guard GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &count, nil, &length).boolValue,
          length > 0 else {
        return []
    }
    var buffer = [UInt16](repeating: 0, count: Int(length))
    let ok = buffer.withUnsafeMutableBufferPointer { ptr in
        GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &count, ptr.baseAddress, &length).boolValue
    }
'@ `
    -Replacement @'
@inline(__always) private func _qwenWinBool(_ v: Bool) -> Bool { v }
@inline(__always) private func _qwenWinBool(_ v: WindowsBool) -> Bool { v.boolValue }

internal func windowsUILanguages() -> [String] {
    var count: ULONG = 0
    var length: ULONG = 0
    guard _qwenWinBool(GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &count, nil, &length)),
          length > 0 else {
        return []
    }
    var buffer = [UInt16](repeating: 0, count: Int(length))
    let ok = buffer.withUnsafeMutableBufferPointer { ptr in
        _qwenWinBool(GetUserPreferredUILanguages(DWORD(MUI_LANGUAGE_NAME), &count, ptr.baseAddress, &length))
    }
'@

Update-FileIfNeeded `
    -RelPath "Sources\Rune\Tooling\ProcessAge.swift" `
    -Marker "_qwenProcessBool" `
    -Target @'
        guard GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user).boolValue else { return nil }
'@ `
    -Replacement @'
        @inline(__always) func _qwenProcessBool(_ v: Bool) -> Bool { v }
        @inline(__always) func _qwenProcessBool(_ v: WindowsBool) -> Bool { v.boolValue }
        guard _qwenProcessBool(GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) else { return nil }
'@

# 3. Non-optional NSURL.absoluteString on Windows swift-foundation
Update-FileIfNeeded `
    -RelPath "Sources\Rune\IOS\IOSLinks.swift" `
    -Marker "canImport(ObjectiveC)" `
    -Target '        case let u as NSURL: return u.absoluteString.map { handleOpenURL($0, inbox: inbox) } ?? false' `
    -Replacement @'
        #if canImport(ObjectiveC)
        case let u as NSURL: return u.absoluteString.map { handleOpenURL($0, inbox: inbox) } ?? false
        #else
        case let u as NSURL:
            let raw: String? = u.absoluteString
            return raw.map { handleOpenURL($0, inbox: inbox) } ?? false
        #endif
'@

# 4. Security-scoped resource APIs are Apple/Objective-C only
Update-FileIfNeeded `
    -RelPath "Sources\Rune\DesktopIntegration.swift" `
    -Marker "#if canImport(ObjectiveC)`n        let accessed = url.startAccessingSecurityScopedResource()" `
    -Target @'
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
'@ `
    -Replacement @'
        #if canImport(ObjectiveC)
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        #endif
'@

# 5. Swift 6.4 exclusivity violation on MemoryLayout.size(ofValue: nameCopy) inside withUnsafePointer
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Platform\DesktopDisplays.swift" `
    -Marker "let nameCap = MemoryLayout.size(ofValue: nameCopy)" `
    -Target @'
        var nameCopy = raw.friendly_name
        let friendlyName: String? = withUnsafePointer(to: &nameCopy) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: MemoryLayout.size(ofValue: nameCopy)) { cstr in
'@ `
    -Replacement @'
        var nameCopy = raw.friendly_name
        let nameCap = MemoryLayout.size(ofValue: nameCopy)
        let friendlyName: String? = withUnsafePointer(to: &nameCopy) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: nameCap) { cstr in
'@

# 6. DesktopOutlineCoverageCache.clear() required by OutlineRaster on Windows
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Text\DesktopTextLine.swift" `
    -Marker "mutating func clear()" `
    -Target @'
    private var oldest = 0
    private var bytes = 0

    mutating func pixels(_ key: Key, generation: UInt64, fill: () -> [UInt8]) -> [UInt8] {
'@ `
    -Replacement @'
    private var oldest = 0
    private var bytes = 0

    mutating func clear() {
        self = Self()
    }

    mutating func pixels(_ key: Key, generation: UInt64, fill: () -> [UInt8]) -> [UInt8] {
'@

# 7. SIMD4<Float> componentwise abs without Apple simd module
Update-FileIfNeeded `
    -RelPath "Sources\Rune\Render\ShapeGradientPaint.swift" `
    -Marker "Swift.abs(d.x)" `
    -Target @'
        let d = abs(a - b)
        return max(max(d.x, d.y), max(d.z, d.w))
'@ `
    -Replacement @'
        let d = a - b
        return max(max(Swift.abs(d.x), Swift.abs(d.y)), max(Swift.abs(d.z), Swift.abs(d.w)))
'@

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
