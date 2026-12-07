import Foundation
import Dispatch

/// Identifies a Hugging Face model repository required by `Qwen4Engine`.
public struct QwenModelSpec: Sendable, Equatable {
    public let name: String
    public let repoId: String
    public let folderName: String
    public let requiredFiles: [String]
    public let optionalMetadataFiles: [String]
    public let requiresShardedIndex: Bool

    public init(
        name: String,
        repoId: String,
        folderName: String,
        requiredFiles: [String],
        optionalMetadataFiles: [String],
        requiresShardedIndex: Bool
    ) {
        self.name = name
        self.repoId = repoId
        self.folderName = folderName
        self.requiredFiles = requiredFiles
        self.optionalMetadataFiles = optionalMetadataFiles
        self.requiresShardedIndex = requiresShardedIndex
    }

    public static var qwen4NVFP4: QwenModelSpec {
        let envRepo = ProcessInfo.processInfo.environment["QWEN_MODEL_REPO"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let repo = (envRepo?.isEmpty == false) ? envRepo! : "RadixArk/Qwen4-35B-A3B-NVFP4"
        return QwenModelSpec(
            name: "Qwen4-35B-A3B-NVFP4",
            repoId: repo,
            folderName: "Qwen4-35B-A3B-NVFP4",
            requiredFiles: [
                "config.json",
                "tokenizer_config.json",
                "tiktoken.model",
                "model.safetensors.index.json",
            ],
            optionalMetadataFiles: [
                "generation_config.json",
                "hf_quant_config.json",
            ],
            requiresShardedIndex: true
        )
    }

    public static var dflash2: QwenModelSpec {
        let envRepo = ProcessInfo.processInfo.environment["QWEN_DFLASH_REPO"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let repo = (envRepo?.isEmpty == false) ? envRepo! : "RadixArk/Qwen4-35B-A3B-Dflash2"
        return QwenModelSpec(
            name: "Qwen4-35B-A3B-Dflash2",
            repoId: repo,
            folderName: "Qwen4-35B-A3B-Dflash2",
            requiredFiles: [
                "config.json",
                "model.safetensors",
            ],
            optionalMetadataFiles: [],
            requiresShardedIndex: false
        )
    }

    public func withRepo(_ customRepoId: String?) -> QwenModelSpec {
        guard let custom = customRepoId?.trimmingCharacters(in: .whitespacesAndNewlines), !custom.isEmpty else {
            return self
        }
        return QwenModelSpec(
            name: name,
            repoId: custom,
            folderName: folderName,
            requiredFiles: requiredFiles,
            optionalMetadataFiles: optionalMetadataFiles,
            requiresShardedIndex: requiresShardedIndex
        )
    }
}

/// Real-time progress snapshot emitted during Hugging Face runtime model downloads.
public struct ModelDownloadProgress: Sendable {
    public let modelName: String
    public let repoId: String
    public let fraction: Double
    public let bytesCompleted: Int64
    public let bytesTotal: Int64
    public let bytesPerSecond: Double
    public let etaSeconds: Double?
    public let currentFile: String
    public let filesCompleted: Int
    public let filesTotal: Int

    public var completedGiB: Double { Double(bytesCompleted) / 1_073_741_824.0 }
    public var totalGiB: Double { Double(bytesTotal) / 1_073_741_824.0 }
    public var speedMBPerSec: Double { bytesPerSecond / 1_048_576.0 }

    public var etaString: String {
        guard let eta = etaSeconds, eta.isFinite, eta >= 1 else { return "—" }
        let secs = Int(eta.rounded())
        let h = secs / 3600
        let m = (secs % 3600) / 60
        let s = secs % 60
        if h > 0 { return String(format: "%dh%02dm", h, m) }
        if m > 0 { return String(format: "%dm%02ds", m, s) }
        return "\(s)s"
    }

    public var sizeSummary: String {
        if bytesTotal >= 1_073_741_824 {
            return String(format: "%.2f / %.2f GiB", completedGiB, totalGiB)
        }
        return String(format: "%.1f / %.1f MiB", Double(bytesCompleted) / 1_048_576.0, Double(bytesTotal) / 1_048_576.0)
    }

    public var summaryLine: String {
        let speedStr = speedMBPerSec >= 0.1 ? String(format: " · %.1f MB/s · ETA %@", speedMBPerSec, etaString) : ""
        return "Downloading \(modelName) · \(sizeSummary)\(speedStr) · \(filesCompleted)/\(filesTotal) files"
    }

    public var detailLine: String {
        currentFile.isEmpty ? repoId : "\(repoId) / \(currentFile)"
    }
}

/// Thread-safe cancellation handle that terminates active `curl` download processes
/// while preserving `.part` files so subsequent runs resume seamlessly.
public final class ModelDownloadCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var _cancelled = false
    private var activeProcesses: [ObjectIdentifier: Process] = [:]

    public init() {}

    public var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _cancelled
    }

    public func cancel() {
        lock.lock()
        _cancelled = true
        let procs = Array(activeProcesses.values)
        lock.unlock()
        for proc in procs where proc.isRunning {
            proc.terminate()
        }
    }

    internal func register(_ process: Process) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if _cancelled { return false }
        activeProcesses[ObjectIdentifier(process)] = process
        return true
    }

    internal func unregister(_ process: Process) {
        lock.lock()
        activeProcesses.removeValue(forKey: ObjectIdentifier(process))
        lock.unlock()
    }
}

public enum ModelDownloadError: Error, CustomStringConvertible, Sendable {
    case missingCurl
    case metadataFetchFailed(repoId: String, detail: String)
    case insufficientDiskSpace(requiredGiB: Double, availableGiB: Double, path: String)
    case fileDownloadFailed(file: String, detail: String)
    case sizeMismatch(file: String, expected: Int64, actual: Int64)
    case incompleteModel(path: String, detail: String)
    case cancelled
    case downloadDisabled(path: String, repoId: String)

    public var description: String {
        switch self {
        case .missingCurl:
            return "Could not find 'curl' executable to download models from Hugging Face."
        case let .metadataFetchFailed(repoId, detail):
            return "Failed to fetch Hugging Face manifest for '\(repoId)': \(detail)"
        case let .insufficientDiskSpace(req, avail, path):
            return String(
                format: "Insufficient disk space at '%@': need %.1f GiB free, only %.1f GiB available.",
                path, req, avail
            )
        case let .fileDownloadFailed(file, detail):
            return "Failed to download '\(file)': \(detail)"
        case let .sizeMismatch(file, expected, actual):
            return "Downloaded size mismatch for '\(file)': expected \(expected) bytes, got \(actual) bytes."
        case let .incompleteModel(path, detail):
            return "Model directory '\(path)' is still incomplete after download: \(detail)"
        case .cancelled:
            return "Model download cancelled (partial files kept for automatic resume)."
        case let .downloadDisabled(path, repoId):
            return "Model files not found at '\(path)' and runtime download is disabled. Run 'qwen-engine download' or remove --no-download to fetch '\(repoId)'."
        }
    }
}

/// Discovers, validates, and downloads `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`
/// directly from Hugging Face at runtime with byte-range resume and parallel shard fetching.
public enum QwenModelManager {
    private struct RemoteFile: Sendable {
        let path: String
        let size: Int64
    }

    public static var autoDownloadEnabledByEnv: Bool {
        guard let v = ProcessInfo.processInfo.environment["QWEN_NO_DOWNLOAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        else { return true }
        return !(v == "1" || v == "true" || v == "yes")
    }

    public static var huggingFaceEndpoint: String {
        let raw = ProcessInfo.processInfo.environment["HF_ENDPOINT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let base = raw.isEmpty ? "https://huggingface.co" : raw
        return base.hasSuffix("/") ? String(base.dropLast()) : base
    }

    private static var huggingFaceToken: String? {
        let env = ProcessInfo.processInfo.environment
        for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"] {
            if let t = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty {
                return t
            }
        }
        return nil
    }

    private static func homeDirectory() -> String {
        let env = ProcessInfo.processInfo.environment
        if let h = env["HOME"], !h.isEmpty { return h }
        if let u = env["USERPROFILE"], !u.isEmpty { return u }
        return FileManager.default.homeDirectoryForCurrentUser.path
    }

    private static func expandPath(_ raw: String) -> String {
        if raw == "~" { return homeDirectory() }
        if raw.hasPrefix("~/") || raw.hasPrefix("~\\") {
            let suffix = String(raw.dropFirst(2))
            return (homeDirectory() as NSString).appendingPathComponent(suffix)
        }
        return raw
    }

    /// Standard user-writable root directory where models are cached when downloaded at runtime.
    public static func defaultModelsRoot() -> String {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["QWEN_MODELS_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines), !custom.isEmpty {
            return expandPath(custom)
        }
        #if os(Windows)
        if let localApp = env["LOCALAPPDATA"], !localApp.isEmpty {
            return ((localApp as NSString).appendingPathComponent("QwenEngine") as NSString).appendingPathComponent("models")
        }
        return (homeDirectory() as NSString).appendingPathComponent("models")
        #else
        if let xdg = env["XDG_CACHE_HOME"], !xdg.isEmpty {
            return ((xdg as NSString).appendingPathComponent("qwen-engine") as NSString).appendingPathComponent("models")
        }
        return (((homeDirectory() as NSString).appendingPathComponent(".cache") as NSString)
            .appendingPathComponent("qwen-engine") as NSString)
            .appendingPathComponent("models")
        #endif
    }

    /// Resolves the best local directory for a model, preferring an existing complete checkout
    /// and falling back to the standard platform cache directory for automatic runtime download.
    public static func resolveModelDir(explicit: String? = nil, spec: QwenModelSpec) -> String {
        if let explicit, !explicit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return expandPath(explicit.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let env = ProcessInfo.processInfo.environment
        let envKey = spec.requiresShardedIndex ? "QWEN_MODEL_DIR" : "QWEN_DFLASH_DIR"
        if let override = env[envKey]?.trimmingCharacters(in: .whitespacesAndNewlines), !override.isEmpty {
            return expandPath(override)
        }

        let fm = FileManager.default
        let cwd = fm.currentDirectoryPath
        let home = homeDirectory()
        let cacheDir = (defaultModelsRoot() as NSString).appendingPathComponent(spec.folderName)

        var candidates: [String] = [
            (cwd as NSString).appendingPathComponent(spec.folderName),
            ((home as NSString).appendingPathComponent("models") as NSString).appendingPathComponent(spec.folderName),
            (home as NSString).appendingPathComponent(spec.folderName),
            cacheDir,
        ]
        // Deduplicate while preserving order
        var seen = Set<String>()
        candidates = candidates.filter { seen.insert($0).inserted }

        // 1. Prefer an already-complete model directory
        for c in candidates where isModelComplete(at: c, spec: spec) {
            return c
        }
        // 2. Otherwise prefer a directory that already exists (e.g., partial download to resume)
        for c in candidates where fm.fileExists(atPath: c) {
            return c
        }
        // 3. Default runtime download destination
        return cacheDir
    }

    /// Returns true if all required configuration, tokenizer, index, and safetensors shard files
    /// exist on disk with non-zero size.
    public static func isModelComplete(at directory: String, spec: QwenModelSpec) -> Bool {
        let fm = FileManager.default
        for rel in spec.requiredFiles {
            let full = (directory as NSString).appendingPathComponent(rel)
            guard fileSize(atPath: full, fm: fm) > 0 else { return false }
        }
        if spec.requiresShardedIndex {
            let indexPath = (directory as NSString).appendingPathComponent("model.safetensors.index.json")
            guard let shards = parseRequiredShards(fromIndexPath: indexPath), !shards.isEmpty else {
                return false
            }
            for shard in shards {
                let full = (directory as NSString).appendingPathComponent(shard)
                guard fileSize(atPath: full, fm: fm) > 0 else { return false }
            }
        } else {
            let sf = (directory as NSString).appendingPathComponent("model.safetensors")
            guard fileSize(atPath: sf, fm: fm) > 1_000_000 else { return false }
        }
        return true
    }

    /// Ensures the model is present and verified on disk, automatically downloading any missing
    /// or partial files from Hugging Face when `autoDownload` is enabled.
    public static func ensureModel(
        spec: QwenModelSpec,
        directory: String,
        autoDownload: Bool = true,
        cancellation: ModelDownloadCancellation? = nil,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)? = nil
    ) throws {
        if isModelComplete(at: directory, spec: spec) {
            return
        }
        guard autoDownload && autoDownloadEnabledByEnv else {
            throw ModelDownloadError.downloadDisabled(path: directory, repoId: spec.repoId)
        }
        if cancellation?.isCancelled == true {
            throw ModelDownloadError.cancelled
        }

        let curlPath = try findCurlExecutable()
        let fm = FileManager.default
        try fm.createDirectory(atPath: directory, withIntermediateDirectories: true)

        onProgress?(ModelDownloadProgress(
            modelName: spec.name,
            repoId: spec.repoId,
            fraction: 0.0,
            bytesCompleted: 0,
            bytesTotal: 0,
            bytesPerSecond: 0,
            etaSeconds: nil,
            currentFile: "Fetching file manifest…",
            filesCompleted: 0,
            filesTotal: 0
        ))

        let remoteFiles = try fetchRequiredRemoteFiles(spec: spec, curlPath: curlPath, cancellation: cancellation)
        let totalBytes = remoteFiles.reduce(Int64(0)) { $0 + max(0, $1.size) }
        let totalFiles = remoteFiles.count

        // Separate already-complete files from pending downloads
        var completedFiles = 0
        var completedBytes: Int64 = 0
        var pending: [RemoteFile] = []

        for rf in remoteFiles {
            let finalPath = (directory as NSString).appendingPathComponent(rf.path)
            let onDisk = fileSize(atPath: finalPath, fm: fm)
            if onDisk > 0 && (rf.size <= 0 || onDisk == rf.size) {
                completedFiles += 1
                completedBytes += max(onDisk, rf.size)
            } else {
                pending.append(rf)
            }
        }

        if pending.isEmpty {
            if !isModelComplete(at: directory, spec: spec) {
                throw ModelDownloadError.incompleteModel(path: directory, detail: "Required files missing after manifest check.")
            }
            return
        }

        // Compute remaining bytes needed (accounting for existing .part resume files)
        var remainingToWrite: Int64 = 0
        for rf in pending {
            let partPath = (directory as NSString).appendingPathComponent(rf.path + ".part")
            let partial = fileSize(atPath: partPath, fm: fm)
            remainingToWrite += max(0, rf.size - partial)
        }
        try checkFreeDiskSpace(at: directory, neededBytes: remainingToWrite)

        let envConc = Int(ProcessInfo.processInfo.environment["QWEN_DOWNLOAD_CONCURRENCY"] ?? "") ?? 3
        let concurrency = max(1, min(6, envConc))

        // Download small metadata files first so index/config are on disk immediately, then large shards in parallel
        let smallFiles = pending.filter { !$0.path.hasSuffix(".safetensors") }
        let largeFiles = pending.filter { $0.path.hasSuffix(".safetensors") }
        let orderedQueue = smallFiles + largeFiles

        let state = DownloadBatchState(
            spec: spec,
            directory: directory,
            totalFiles: totalFiles,
            totalBytes: totalBytes,
            initialCompletedFiles: completedFiles,
            initialCompletedBytes: completedBytes,
            queue: orderedQueue,
            onProgress: onProgress
        )

        // Start lightweight background poller for live byte-level progress & speed/ETA
        let stopPoll = DispatchSemaphore(value: 0)
        let pollQueue = DispatchQueue(label: "qwen.download.progress", qos: .utility)
        pollQueue.async {
            while stopPoll.wait(timeout: .now() + .milliseconds(250)) == .timedOut {
                state.emitProgress()
            }
        }

        let workerGroup = DispatchGroup()
        let workerQueue = DispatchQueue(label: "qwen.download.workers", qos: .userInitiated, attributes: .concurrent)

        for _ in 0..<min(concurrency, orderedQueue.count) {
            workerGroup.enter()
            workerQueue.async {
                defer { workerGroup.leave() }
                while let file = state.takeNextFile() {
                    if cancellation?.isCancelled == true || state.hasError {
                        return
                    }
                    state.setActiveFile(file)
                    do {
                        try downloadSingleFile(
                            spec: spec,
                            file: file,
                            directory: directory,
                            curlPath: curlPath,
                            cancellation: cancellation
                        )
                        state.markFileCompleted(file)
                    } catch {
                        state.setError(error)
                        cancellation?.cancel()
                        return
                    }
                }
            }
        }

        workerGroup.wait()
        stopPoll.signal()
        state.emitProgress(force: true)

        if let err = state.firstError {
            throw err
        }
        if cancellation?.isCancelled == true {
            throw ModelDownloadError.cancelled
        }
        guard isModelComplete(at: directory, spec: spec) else {
            throw ModelDownloadError.incompleteModel(path: directory, detail: "Expected shard files were not found after download.")
        }
    }

    // MARK: - Helpers

    private final class DownloadBatchState: @unchecked Sendable {
        private let lock = NSLock()
        private let spec: QwenModelSpec
        private let directory: String
        private let totalFiles: Int
        private let totalBytes: Int64
        private let startTime: UInt64
        private let onProgress: (@Sendable (ModelDownloadProgress) -> Void)?

        private var queue: [RemoteFile]
        private var queueIdx: Int = 0
        private var completedFiles: Int
        private var completedBytes: Int64
        private var activeFiles: [String: RemoteFile] = [:]
        private var lastActiveName: String = ""
        private var error: Error? = nil
        private var baselineBytes: Int64

        init(
            spec: QwenModelSpec,
            directory: String,
            totalFiles: Int,
            totalBytes: Int64,
            initialCompletedFiles: Int,
            initialCompletedBytes: Int64,
            queue: [RemoteFile],
            onProgress: (@Sendable (ModelDownloadProgress) -> Void)?
        ) {
            self.spec = spec
            self.directory = directory
            self.totalFiles = totalFiles
            self.totalBytes = totalBytes
            self.completedFiles = initialCompletedFiles
            self.completedBytes = initialCompletedBytes
            self.queue = queue
            self.onProgress = onProgress
            self.startTime = DispatchTime.now().uptimeNanoseconds

            // Include existing partial .part bytes in baseline so speed reflects only newly transferred bytes
            let fm = FileManager.default
            var existingPartBytes: Int64 = 0
            for rf in queue {
                let p = (directory as NSString).appendingPathComponent(rf.path + ".part")
                existingPartBytes += QwenModelManager.fileSize(atPath: p, fm: fm)
            }
            self.baselineBytes = initialCompletedBytes + existingPartBytes
        }

        var hasError: Bool {
            lock.lock()
            defer { lock.unlock() }
            return error != nil
        }

        var firstError: Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }

        func setError(_ err: Error) {
            lock.lock()
            if error == nil { error = err }
            lock.unlock()
        }

        func takeNextFile() -> RemoteFile? {
            lock.lock()
            defer { lock.unlock() }
            if error != nil || queueIdx >= queue.count { return nil }
            let item = queue[queueIdx]
            queueIdx += 1
            return item
        }

        func setActiveFile(_ file: RemoteFile) {
            lock.lock()
            activeFiles[file.path] = file
            lastActiveName = file.path
            lock.unlock()
        }

        func markFileCompleted(_ file: RemoteFile) {
            lock.lock()
            activeFiles.removeValue(forKey: file.path)
            completedFiles += 1
            completedBytes += max(0, file.size)
            lock.unlock()
        }

        func emitProgress(force: Bool = false) {
            guard let onProgress else { return }
            lock.lock()
            let doneFiles = completedFiles
            let doneBytes = completedBytes
            let active = Array(activeFiles.values)
            let curName = active.first?.path ?? lastActiveName
            let errPresent = (error != nil)
            lock.unlock()
            if errPresent && !force { return }

            let fm = FileManager.default
            var inflightBytes: Int64 = 0
            for rf in active {
                let partPath = (directory as NSString).appendingPathComponent(rf.path + ".part")
                let sz = QwenModelManager.fileSize(atPath: partPath, fm: fm)
                inflightBytes += rf.size > 0 ? min(sz, rf.size) : sz
            }

            let curTotal = min(totalBytes > 0 ? totalBytes : Int64.max, doneBytes + inflightBytes)
            let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds &- startTime) / 1e9
            let transferred = max(Int64(0), curTotal - baselineBytes)
            let bps = elapsedSec > 0.25 ? Double(transferred) / elapsedSec : 0.0
            let remaining = max(Int64(0), totalBytes - curTotal)
            let eta: Double? = (bps > 1024 && remaining > 0) ? (Double(remaining) / bps) : nil
            let frac = totalBytes > 0
                ? max(0.0, min(1.0, Double(curTotal) / Double(totalBytes)))
                : (totalFiles > 0 ? Double(doneFiles) / Double(totalFiles) : 0.0)

            onProgress(ModelDownloadProgress(
                modelName: spec.name,
                repoId: spec.repoId,
                fraction: frac,
                bytesCompleted: curTotal,
                bytesTotal: totalBytes,
                bytesPerSecond: bps,
                etaSeconds: eta,
                currentFile: curName,
                filesCompleted: doneFiles,
                filesTotal: totalFiles
            ))
        }
    }

    private static func fileSize(atPath path: String, fm: FileManager) -> Int64 {
        guard let attrs = try? fm.attributesOfItem(atPath: path),
              let num = attrs[.size] as? NSNumber else {
            return 0
        }
        return num.int64Value
    }

    private static func parseRequiredShards(fromIndexPath path: String) -> [String]? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = obj["weight_map"] as? [String: String] else {
            return nil
        }
        return Array(Set(weightMap.values)).sorted()
    }

    private static func checkFreeDiskSpace(at directory: String, neededBytes: Int64) throws {
        guard neededBytes > 0 else { return }
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        if let vals = try? url.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let availInt = vals.volumeAvailableCapacity {
            let safetyMargin: Int64 = 256 * 1024 * 1024
            if Int64(availInt) < neededBytes + safetyMargin {
                throw ModelDownloadError.insufficientDiskSpace(
                    requiredGiB: Double(neededBytes + safetyMargin) / 1_073_741_824.0,
                    availableGiB: Double(availInt) / 1_073_741_824.0,
                    path: directory
                )
            }
        }
    }

    private static func findCurlExecutable() throws -> String {
        let fm = FileManager.default
        #if os(Windows)
        let fixed = [
            "C:\\Windows\\System32\\curl.exe",
            "C:\\Windows\\Sysnative\\curl.exe",
        ]
        for p in fixed where fm.fileExists(atPath: p) {
            return p
        }
        let pathSep: Character = ";"
        let exeName = "curl.exe"
        #else
        let fixed = [
            "/usr/bin/curl",
            "/bin/curl",
            "/usr/local/bin/curl",
        ]
        for p in fixed where fm.isExecutableFile(atPath: p) {
            return p
        }
        let pathSep: Character = ":"
        let exeName = "curl"
        #endif

        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: pathSep) {
                let candidate = (String(dir) as NSString).appendingPathComponent(exeName)
                if fm.fileExists(atPath: candidate) {
                    return candidate
                }
            }
        }
        throw ModelDownloadError.missingCurl
    }

    private static func runCurlCapture(
        curlPath: String,
        arguments: [String],
        cancellation: ModelDownloadCancellation?
    ) throws -> (status: Int32, stdout: Data, stderr: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: curlPath)
        var args = arguments
        var stdinPipe: Pipe? = nil
        if let tok = huggingFaceToken {
            args.insert(contentsOf: ["-K", "-"], at: 0)
            let p = Pipe()
            let cfg = "header = \"Authorization: Bearer \(tok)\"\n"
            p.fileHandleForWriting.write(Data(cfg.utf8))
            p.fileHandleForWriting.closeFile()
            proc.standardInput = p
            stdinPipe = p
        }
        proc.arguments = args

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        if let cancellation, !cancellation.register(proc) {
            throw ModelDownloadError.cancelled
        }
        defer {
            cancellation?.unregister(proc)
            _ = stdinPipe
        }

        try proc.run()

        // Drain stdout and stderr concurrently to avoid pipe deadlocks on large JSON responses
        final class DataBox: @unchecked Sendable {
            var data = Data()
        }
        let outBox = DataBox()
        let errBox = DataBox()
        let ioGroup = DispatchGroup()
        ioGroup.enter()
        DispatchQueue.global(qos: .utility).async {
            outBox.data = outPipe.fileHandleForReading.readDataToEndOfFile()
            ioGroup.leave()
        }
        ioGroup.enter()
        DispatchQueue.global(qos: .utility).async {
            errBox.data = errPipe.fileHandleForReading.readDataToEndOfFile()
            ioGroup.leave()
        }

        proc.waitUntilExit()
        ioGroup.wait()

        if cancellation?.isCancelled == true {
            throw ModelDownloadError.cancelled
        }
        let errStr = String(data: errBox.data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return (proc.terminationStatus, outBox.data, errStr)
    }

    private static func fetchRequiredRemoteFiles(
        spec: QwenModelSpec,
        curlPath: String,
        cancellation: ModelDownloadCancellation?
    ) throws -> [RemoteFile] {
        let apiUrl = "\(huggingFaceEndpoint)/api/models/\(spec.repoId)/tree/main"
        let res = try runCurlCapture(
            curlPath: curlPath,
            arguments: ["-fsSL", "--retry", "4", "--retry-delay", "2", "--connect-timeout", "30", apiUrl],
            cancellation: cancellation
        )
        guard res.status == 0 else {
            let detail = res.stderr.isEmpty ? "curl exited with status \(res.status)" : res.stderr
            throw ModelDownloadError.metadataFetchFailed(repoId: spec.repoId, detail: detail)
        }
        guard let rawItems = try JSONSerialization.jsonObject(with: res.stdout) as? [[String: Any]] else {
            throw ModelDownloadError.metadataFetchFailed(repoId: spec.repoId, detail: "Unexpected JSON array format from Hugging Face API.")
        }

        let wantedExact = Set(spec.requiredFiles + spec.optionalMetadataFiles)
        var selected: [RemoteFile] = []

        for item in rawItems {
            guard let type = item["type"] as? String, type == "file",
                  let path = item["path"] as? String else {
                continue
            }
            let isNeeded = wantedExact.contains(path) || path.hasSuffix(".safetensors")
            guard isNeeded else { continue }

            var sz: Int64 = 0
            if let lfs = item["lfs"] as? [String: Any], let lfsSize = lfs["size"] as? NSNumber {
                sz = lfsSize.int64Value
            } else if let directSize = item["size"] as? NSNumber {
                sz = directSize.int64Value
            }
            selected.append(RemoteFile(path: path, size: sz))
        }

        // Verify all required files appear in the remote tree
        let foundPaths = Set(selected.map(\.path))
        for req in spec.requiredFiles where !foundPaths.contains(req) {
            throw ModelDownloadError.metadataFetchFailed(
                repoId: spec.repoId,
                detail: "Required file '\(req)' was not found in repository '\(spec.repoId)'."
            )
        }

        selected.sort { $0.path < $1.path }
        return selected
    }

    private static func downloadSingleFile(
        spec: QwenModelSpec,
        file: RemoteFile,
        directory: String,
        curlPath: String,
        cancellation: ModelDownloadCancellation?
    ) throws {
        let fm = FileManager.default
        let finalPath = (directory as NSString).appendingPathComponent(file.path)
        let partPath = finalPath + ".part"

        // Ensure parent subdirectory exists if any file has nested path
        let parentDir = (finalPath as NSString).deletingLastPathComponent
        if !fm.fileExists(atPath: parentDir) {
            try fm.createDirectory(atPath: parentDir, withIntermediateDirectories: true)
        }

        // If a .part file already finished writing all bytes before an interrupted rename, finalize it directly
        // (avoids HTTP 416 Range Not Satisfiable from curl -C -)
        let existingPartSize = fileSize(atPath: partPath, fm: fm)
        if file.size > 0 && existingPartSize == file.size {
            if fm.fileExists(atPath: finalPath) {
                try fm.removeItem(atPath: finalPath)
            }
            try fm.moveItem(atPath: partPath, toPath: finalPath)
            return
        }
        // If an oversized/corrupt .part file exists from an older revision, discard it before resuming
        if file.size > 0 && existingPartSize > file.size {
            try? fm.removeItem(atPath: partPath)
        }

        let encodedPath = file.path
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        let url = "\(huggingFaceEndpoint)/\(spec.repoId)/resolve/main/\(encodedPath)?download=true"

        let res = try runCurlCapture(
            curlPath: curlPath,
            arguments: [
                "-fL",
                "-sS",
                "--retry", "5",
                "--retry-delay", "2",
                "--connect-timeout", "30",
                "--speed-time", "60",
                "--speed-limit", "1024",
                "-C", "-",
                "-o", partPath,
                url,
            ],
            cancellation: cancellation
        )
        guard res.status == 0 else {
            let detail = res.stderr.isEmpty ? "curl exited with status \(res.status)" : res.stderr
            throw ModelDownloadError.fileDownloadFailed(file: file.path, detail: detail)
        }

        let downloadedSize = fileSize(atPath: partPath, fm: fm)
        if file.size > 0 && downloadedSize != file.size {
            throw ModelDownloadError.sizeMismatch(file: file.path, expected: file.size, actual: downloadedSize)
        }

        if fm.fileExists(atPath: finalPath) {
            try fm.removeItem(atPath: finalPath)
        }
        try fm.moveItem(atPath: partPath, toPath: finalPath)
    }
}
