import Foundation
import QwenCore
import QwenUI

var explicitModelDir: String? = nil
var explicitDFlashDir: String? = nil
var maxSeqLen = 16_384
var autoLoad = false
var autoDownload = QwenModelManager.autoDownloadEnabledByEnv

let args = CommandLine.arguments
var i = 1
while i < args.count {
    switch args[i] {
    case "--model", "-m":
        if i + 1 < args.count { i += 1; explicitModelDir = args[i] }
    case "--dflash-dir", "-d":
        if i + 1 < args.count { i += 1; explicitDFlashDir = args[i] }
    case "--max-seq-len":
        if i + 1 < args.count, let n = Int(args[i + 1]) { i += 1; maxSeqLen = n }
    case "--autoload":
        autoLoad = true
    case "--no-download":
        autoDownload = false
    case "--auto-download":
        autoDownload = true
    default:
        break
    }
    i += 1
}

let modelDir = QwenModelManager.resolveModelDir(explicit: explicitModelDir, spec: .qwen4NVFP4)
let dflashDir = QwenModelManager.resolveModelDir(explicit: explicitDFlashDir, spec: .dflash2)

do {
    try MainActor.assumeIsolated {
        try QwenControlCenterLauncher.launch(
            modelDir: modelDir,
            dflashDir: dflashDir,
            maxSeqLen: maxSeqLen,
            autoLoad: autoLoad,
            autoDownload: autoDownload
        )
    }
} catch {
    FileHandle.standardError.write(Data("Qwen Studio error: \(error)\n".utf8))
    exit(1)
}
