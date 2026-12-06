import Foundation
import QwenUI

private func defaultModelDir() -> String {
    let cwd = FileManager.default.currentDirectoryPath
    let candidate = (cwd as NSString).appendingPathComponent("Qwen4-35B-A3B-NVFP4")
    if FileManager.default.fileExists(atPath: candidate) { return candidate }
    return "C:\\Users\\maxw6\\.t3\\projects\\qwen-engine\\Qwen4-35B-A3B-NVFP4"
}

private func defaultDFlashDir() -> String {
    let cwd = FileManager.default.currentDirectoryPath
    let candidate = (cwd as NSString).appendingPathComponent("Qwen4-35B-A3B-Dflash2")
    if FileManager.default.fileExists(atPath: candidate) { return candidate }
    return "C:\\Users\\maxw6\\.t3\\projects\\qwen-engine\\Qwen4-35B-A3B-Dflash2"
}

var modelDir = defaultModelDir()
var dflashDir = defaultDFlashDir()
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
