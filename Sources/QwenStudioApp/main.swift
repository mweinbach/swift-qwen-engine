import Foundation
import QwenUI

private func findDefaultDir(_ folderName: String) -> String {
    let fm = FileManager.default
    let cwd = fm.currentDirectoryPath
    let home = ProcessInfo.processInfo.environment["HOME"]
        ?? ProcessInfo.processInfo.environment["USERPROFILE"]
        ?? ""
    var candidates = [
        (cwd as NSString).appendingPathComponent(folderName),
    ]
    if !home.isEmpty {
        candidates.append((home as NSString).appendingPathComponent(folderName))
        candidates.append(((home as NSString).appendingPathComponent("models") as NSString).appendingPathComponent(folderName))
    }
    #if os(Windows)
    candidates.append("C:\\Users\\maxw6\\.t3\\projects\\qwen-engine\\\(folderName)")
    #endif
    for c in candidates where fm.fileExists(atPath: c) {
        return c
    }
    return candidates[0]
}

var modelDir = findDefaultDir("Qwen4-35B-A3B-NVFP4")
var dflashDir = findDefaultDir("Qwen4-35B-A3B-Dflash2")
var maxSeqLen = 16_384
var autoLoad = false

let args = CommandLine.arguments
var i = 1
while i < args.count {
    switch args[i] {
    case "--model", "-m":
        if i + 1 < args.count { i += 1; modelDir = args[i] }
    case "--dflash-dir", "-d":
        if i + 1 < args.count { i += 1; dflashDir = args[i] }
    case "--max-seq-len":
        if i + 1 < args.count, let n = Int(args[i + 1]) { i += 1; maxSeqLen = n }
    case "--autoload":
        autoLoad = true
    default:
        break
    }
    i += 1
}

do {
    try MainActor.assumeIsolated {
        try QwenControlCenterLauncher.launch(
            modelDir: modelDir,
            dflashDir: dflashDir,
            maxSeqLen: maxSeqLen,
            autoLoad: autoLoad
        )
    }
} catch {
    fputs("Qwen Studio error: \(error)\n", stderr)
    exit(1)
}
