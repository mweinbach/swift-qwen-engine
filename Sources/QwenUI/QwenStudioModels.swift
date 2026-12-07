import Foundation
import Dispatch
import Rune
import RuneKit
import RuneMotion
import QwenCUDA
import QwenTokenizer
import QwenNGram
import QwenCore

// MARK: - Crisp Studio SVG Icons

internal enum QwenIcons {
    static let bolt = SVGIcon(
        viewBox: 16,
        paths: ["M9 1.5L3.5 9H8L7 14.5L12.5 7H8L9 1.5Z"],
        strokeWidth: 1.35,
        body: #"<path d="M9 1.5L3.5 9H8L7 14.5L12.5 7H8L9 1.5Z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round" fill="none"/>"#
    )
    static let boltSolid = SVGIcon(
        viewBox: 16,
        paths: ["M9.2 1.5L3.4 9.1H7.9L6.8 14.5L12.6 6.9H8.1L9.2 1.5Z"],
        strokeWidth: nil,
        body: #"<path d="M9.2 1.5L3.4 9.1H7.9L6.8 14.5L12.6 6.9H8.1L9.2 1.5Z" fill="currentColor"/>"#
    )
    static let chat = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3.5H13.5V11H6.2L3.2 13.5V11H2.5Z"],
        strokeWidth: 1.25,
        body: #"<path d="M3.6 3H12.4A1.4 1.4 0 0 1 13.8 4.4V9.8A1.4 1.4 0 0 1 12.4 11.2H6.4L3.4 13.6V11.2H3.6A1.4 1.4 0 0 1 2.2 9.8V4.4A1.4 1.4 0 0 1 3.6 3Z" stroke="currentColor" stroke-width="1.25" stroke-linejoin="round" fill="none"/>"#
    )
    static let activity = SVGIcon(
        viewBox: 16,
        paths: ["M1.8 8.5H4.4L6.3 3.5L9.4 12.5L11.4 8.5H14.2"],
        strokeWidth: 1.3,
        body: #"<path d="M1.8 8.5H4.4L6.3 3.5L9.4 12.5L11.4 8.5H14.2" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let server = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3H13.5V6.5H2.5ZM2.5 9.5H13.5V13H2.5Z"],
        strokeWidth: 1.25,
        body: #"<rect x="2.5" y="2.8" width="11" height="4" rx="1.2" stroke="currentColor" stroke-width="1.25" fill="none"/><rect x="2.5" y="9.2" width="11" height="4" rx="1.2" stroke="currentColor" stroke-width="1.25" fill="none"/><circle cx="11" cy="4.8" r="0.75" fill="currentColor"/><circle cx="11" cy="11.2" r="0.75" fill="currentColor"/>"#
    )
    static let gpu = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 4.5H13.5V11.5H2.5Z"],
        strokeWidth: 1.2,
        body: #"<rect x="2.5" y="4.5" width="11" height="7" rx="1.5" stroke="currentColor" stroke-width="1.2" fill="none"/><circle cx="6.2" cy="8" r="1.75" stroke="currentColor" stroke-width="1.15" fill="none"/><path d="M10 6.5H11.8M10 9.5H11.8M5 2.5V4.5M8 2.5V4.5M11 2.5V4.5M5 11.5V13.5M8 11.5V13.5M11 11.5V13.5" stroke="currentColor" stroke-width="1.15" stroke-linecap="round"/>"#
    )
    static let disk = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3.5H13.5V12.5H2.5Z"],
        strokeWidth: 1.2,
        body: #"<rect x="2.5" y="3.5" width="11" height="9" rx="1.6" stroke="currentColor" stroke-width="1.2" fill="none"/><path d="M2.5 9.2H13.5" stroke="currentColor" stroke-width="1.15"/><circle cx="10.8" cy="10.9" r="0.8" fill="currentColor"/>"#
    )
    static let layers = SVGIcon(
        viewBox: 16,
        paths: ["M8 2.2L13.5 5.4L8 8.6L2.5 5.4Z"],
        strokeWidth: 1.2,
        body: #"<path d="M8 2.2L13.5 5.3L8 8.4L2.5 5.3Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" fill="none"/><path d="M2.5 8.4L8 11.5L13.5 8.4M2.5 11L8 14L13.5 11" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let brain = SVGIcon(
        viewBox: 16,
        paths: ["M8 3V13"],
        strokeWidth: 1.2,
        body: #"<path d="M8 3.2C6.4 3.2 5.2 4.3 5.2 5.7C4 6 3.2 7 3.2 8.2C3.2 9.6 4.3 10.7 5.6 10.8C5.9 12 6.9 12.8 8 12.8M8 3.2C9.6 3.2 10.8 4.3 10.8 5.7C12 6 12.8 7 12.8 8.2C12.8 9.6 11.7 10.7 10.4 10.8C10.1 12 9.1 12.8 8 12.8M8 3.2V12.8" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" fill="none"/>"#
    )
    static let sun = SVGIcon(
        viewBox: 16,
        paths: ["M8 2V3.4M8 12.6V14M2 8H3.4M12.6 8H14"],
        strokeWidth: 1.25,
        body: #"<circle cx="8" cy="8" r="2.7" stroke="currentColor" stroke-width="1.25" fill="none"/><path d="M8 2V3.3M8 12.7V14M2 8H3.3M12.7 8H14M3.75 3.75L4.7 4.7M11.3 11.3L12.25 12.25M12.25 3.75L11.3 4.7M4.7 11.3L3.75 12.25" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>"#
    )
    static let moon = SVGIcon(
        viewBox: 16,
        paths: ["M12.5 9.8A4.8 4.8 0 0 1 6.2 3.5A5.2 5.2 0 1 0 12.5 9.8Z"],
        strokeWidth: 1.25,
        body: #"<path d="M12.5 9.8A4.8 4.8 0 0 1 6.2 3.5A5.2 5.2 0 1 0 12.5 9.8Z" stroke="currentColor" stroke-width="1.25" stroke-linejoin="round" fill="none"/>"#
    )
    static let sendUp = SVGIcon(
        viewBox: 16,
        paths: ["M8 12.8V3.5M4.2 7.2L8 3.4L11.8 7.2"],
        strokeWidth: 1.6,
        body: #"<path d="M8 12.8V3.5M4.2 7.2L8 3.4L11.8 7.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let stop = SVGIcon(
        viewBox: 16,
        paths: ["M4.2 4.2H11.8V11.8H4.2Z"],
        strokeWidth: nil,
        body: #"<rect x="4.2" y="4.2" width="7.6" height="7.6" rx="1.6" fill="currentColor"/>"#
    )
    static let plus = SVGIcon(
        viewBox: 16,
        paths: ["M8 3.2V12.8M3.2 8H12.8"],
        strokeWidth: 1.5,
        body: #"<path d="M8 3.2V12.8M3.2 8H12.8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>"#
    )
    static let sidebar = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3.2H13.5V12.8H2.5ZM6.2 3.2V12.8"],
        strokeWidth: 1.2,
        body: #"<rect x="2.4" y="3" width="11.2" height="10" rx="1.6" stroke="currentColor" stroke-width="1.2" fill="none"/><path d="M6.2 3V13" stroke="currentColor" stroke-width="1.2"/>"#
    )
    static let sliders = SVGIcon(
        viewBox: 16,
        paths: ["M3 4.5H13M3 8H13M3 11.5H13"],
        strokeWidth: 1.25,
        body: #"<path d="M2.5 4.5H6M9 4.5H13.5M2.5 8H10M13 8H13.5M2.5 11.5H4.5M7.5 11.5H13.5" stroke="currentColor" stroke-width="1.25" stroke-linecap="round"/><circle cx="7.5" cy="4.5" r="1.4" stroke="currentColor" stroke-width="1.2" fill="none"/><circle cx="11.5" cy="8" r="1.4" stroke="currentColor" stroke-width="1.2" fill="none"/><circle cx="6" cy="11.5" r="1.4" stroke="currentColor" stroke-width="1.2" fill="none"/>"#
    )
    static let copy = SVGIcon(
        viewBox: 16,
        paths: ["M5.2 5.2H12.6V12.6H5.2Z"],
        strokeWidth: 1.2,
        body: #"<rect x="5.2" y="5.2" width="7.6" height="7.6" rx="1.4" stroke="currentColor" stroke-width="1.2" fill="none"/><path d="M3.4 10.6V4.4A1.2 1.2 0 0 1 4.6 3.2H10.6" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" fill="none"/>"#
    )
    static let refresh = SVGIcon(
        viewBox: 16,
        paths: ["M12.5 6A4.8 4.8 0 1 0 12.6 9.8"],
        strokeWidth: 1.25,
        body: #"<path d="M12.4 5.8A4.8 4.8 0 1 0 12.5 10" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" fill="none"/><path d="M12.6 3.1V6.1H9.6" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let code = SVGIcon(
        viewBox: 16,
        paths: ["M5.5 4.5L2.2 8L5.5 11.5M10.5 4.5L13.8 8L10.5 11.5"],
        strokeWidth: 1.3,
        body: #"<path d="M5.4 4.5L2.2 8L5.4 11.5M10.6 4.5L13.8 8L10.6 11.5M9.1 3.2L6.9 12.8" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let trash = SVGIcon(
        viewBox: 16,
        paths: ["M3.2 4.5H12.8M5.8 4.5V3H10.2V4.5"],
        strokeWidth: 1.2,
        body: #"<path d="M3 4.5H13M6 4.5V3.1A0.8 0.8 0 0 1 6.8 2.3H9.2A0.8 0.8 0 0 1 10 3.1V4.5M4.4 4.5L5 12.4A1.2 1.2 0 0 0 6.2 13.5H9.8A1.2 1.2 0 0 0 11 12.4L11.6 4.5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let arrowUpRight = SVGIcon(
        viewBox: 16,
        paths: ["M5 11L11 5M6 5H11V10"],
        strokeWidth: 1.3,
        body: #"<path d="M4.8 11.2L11.2 4.8M6.2 4.8H11.2V9.8" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
    static let spark = SVGIcon(
        viewBox: 16,
        paths: ["M8 2L9.4 6.6L14 8L9.4 9.4L8 14L6.6 9.4L2 8L6.6 6.6Z"],
        strokeWidth: 1.2,
        body: #"<path d="M8 2.2L9.4 6.6L13.8 8L9.4 9.4L8 13.8L6.6 9.4L2.2 8L6.6 6.6Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" fill="none"/>"#
    )
    static let check = SVGIcon(
        viewBox: 16,
        paths: ["M3.5 8.5L6.5 11.5L12.5 4.8"],
        strokeWidth: 1.5,
        body: #"<path d="M3.5 8.5L6.5 11.5L12.5 4.8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>"#
    )
}

// MARK: - Studio Workspace & Config Models

public enum StudioWorkspace: String, CaseIterable, Sendable, Hashable {
    case chat
    case telemetry
    case server

    public var title: String {
        switch self {
        case .chat: return "Studio"
        case .telemetry: return "Telemetry"
        case .server: return "API Server"
        }
    }

    internal var icon: SVGIcon {
        switch self {
        case .chat: return QwenIcons.chat
        case .telemetry: return QwenIcons.activity
        case .server: return QwenIcons.server
        }
    }
}

public enum StudioAccent: String, CaseIterable, Sendable, Hashable {
    case cobalt
    case emerald
    case violet
    case amber

    public var label: String {
        switch self {
        case .cobalt: return "Cobalt"
        case .emerald: return "Emerald"
        case .violet: return "Violet"
        case .amber: return "Amber"
        }
    }

    public func color(dark: Bool) -> Color {
        switch self {
        case .cobalt: return dark ? Color.hex("#4f8cff")! : Color.hex("#2563eb")!
        case .emerald: return dark ? Color.hex("#10b981")! : Color.hex("#059669")!
        case .violet: return dark ? Color.hex("#8b5cf6")! : Color.hex("#7c3aed")!
        case .amber: return dark ? Color.hex("#f59e0b")! : Color.hex("#d97706")!
        }
    }
}

public enum APIProtocolTab: String, CaseIterable, Sendable, Hashable, CustomStringConvertible {
    case openaiChat
    case openaiResponses
    case anthropic
    case gpuBatch

    public var description: String { title }
    public var title: String {
        switch self {
        case .openaiChat: return "OpenAI Chat"
        case .openaiResponses: return "Responses"
        case .anthropic: return "Anthropic"
        case .gpuBatch: return "GPU Batch"
        }
    }
}

public struct ChatTurn: Sendable, Equatable {
    public let id: Int
    public var userPrompt: String
    public var reasoning: String
    public var answer: String
    public var thinkingExpanded: Bool
    public var isStreaming: Bool
    public var generatedTokens: Int
    public var promptTokens: Int
    public var cachedPromptTokens: Int
    public var prefillTokPerSec: Double
    public var decodeTokPerSec: Double
    public var acceptanceLength: Double
    public var usedDFlash2: Bool
    public var ttftMs: Double
}

public struct ChatSession: Sendable, Equatable {
    public let id: Int
    public var title: String
    public var turns: [ChatTurn]

    public var lastSpeedTokPerSec: Double {
        turns.last(where: { $0.decodeTokPerSec > 0 })?.decodeTokPerSec ?? 0
    }
}

public enum EngineLoadState: Equatable, Sendable {
    case unloaded
    case downloading(progress: Double, message: String, detail: String)
    case loading(progress: Double, message: String)
    case ready
    case failed(String)
}

public enum CacheSizeOption: Int, CaseIterable, Sendable, Hashable, CustomStringConvertible {
    case mb128 = 128
    case mb256 = 256
    case mb512 = 512
    case gb1 = 1024

    public var description: String { label }
    public var label: String {
        switch self {
        case .mb128: return "128M"
        case .mb256: return "256M"
        case .mb512: return "512M"
        case .gb1: return "1 GiB"
        }
    }
}

public enum MaxTokOption: Int, CaseIterable, Sendable, Hashable, CustomStringConvertible {
    case t256 = 256
    case t512 = 512
    case t1024 = 1024
    case t2048 = 2048

    public var description: String { "\(rawValue)" }
    public var label: String { "\(rawValue)" }
}

// MARK: - Studio UI State

public struct QwenUIState {
    // Appearance & navigation
    public var darkOverride: Bool? = true
    public var accentPreset: StudioAccent = .cobalt
    public var workspace: StudioWorkspace = .chat
    public var showSidebar: Bool = true
    public var showInspector: Bool = true
    public var apiProtocolTab: APIProtocolTab = .openaiChat
    public var chartHoverIndex: Int? = nil
    public var copiedKey: String? = nil

    // Model paths & runtime auto-download status
    public var modelDir: String
    public var dflashDir: String
    public var modelsCachedLocally: Bool = true
    public var dflashCachedLocally: Bool = true
    public var autoDownloadModels: Bool = QwenModelManager.autoDownloadEnabledByEnv

    // Engine & Server status
    public var loadState: EngineLoadState = .unloaded
    public var isGenerating: Bool = false
    public var apiServerRunning: Bool = false
    public var apiServerHost: String = "127.0.0.1"
    public var apiServerPort: UInt16 = 8080
    public var statusBanner: String = "Ready to initialize Qwen4-35B-A3B-NVFP4 + DFlash2 on Blackwell"

    // Detected Hardware & Memory Telemetry
    public var gpuName: String = "NVIDIA Blackwell GPU"
    public var gpuComputeCap: String = "12.1"
    public var gpuSmCount: Int = 48
    public var gpuL2MiB: Double = 24.0
    public var gpuMemoryDesc: String = "256-bit LPDDR5X-9400"
    public var isUnifiedMemory: Bool = true
    public var theoreticalBandwidthGBs: Double = 300.8
    public var cudaDriver: String = "13.5"
    public var telemetry: GpuTelemetry = GpuTelemetry()
    public var vram: VramBreakdown = VramBreakdown()
    public var packedExpertLayers: Int = 0
    public var maxSeqLen: Int = 16_384
    public var maxPrefillBatch: Int = 512
    public var loadSeconds: Double = 0

    // Live Inference, Prefix Cache & SSD N-Gram Metrics
    public var lastMetrics: GenerationMetrics = GenerationMetrics()
    public var lastDraftMs: Double = 0
    public var lastVerifyMs: Double = 0
    public var lastPeakRooflineTokPerSec: Double = 0
    public var lastTraceLimitTokPerSec: Double = 0
    public var ngramStats: NGramStats = NGramStats()
    public var prefixCacheStats: PrefixCacheStats = PrefixCacheStats()
    public var enablePrefixCache: Bool = true
    public var arBaselineTokPerSec: Double = 62.5
    public var throughputHistory: [Float] = []

    // Interactive Engine Controls
    public var useDFlash2: Bool = true
    public var tapMode: DFlashTapMode = .nextAttnMixed
    public var reasoningEffort: ReasoningEffort = .high
    public var temperature: Float = 0.0
    public var topP: Float = 0.95
    public var topK: Int = 20
    public var presencePenalty: Float = 0.0
    public var maxTokOption: MaxTokOption = .t512
    public var cacheSizeOption: CacheSizeOption = .mb512
    public var directSSD: Bool = false
    public var systemPrompt: TextEdit = TextEdit("", multiline: true)

    // Multi-Session Conversation Studio
    public var sessions: [ChatSession] = [ChatSession(id: 1, title: "New Conversation", turns: [])]
    public var activeSessionId: Int = 1
    public var nextSessionId: Int = 2
    public var nextTurnId: Int = 1
    public var composer: TextEdit = TextEdit("", multiline: true)

    // Controller hook
    public weak var controller: QwenStudioController?

    public init(modelDir: String, dflashDir: String) {
        self.modelDir = modelDir
        self.dflashDir = dflashDir
    }

    public var activeSessionIndex: Int {
        sessions.firstIndex(where: { $0.id == activeSessionId }) ?? 0
    }

    public var activeTurns: [ChatTurn] {
        guard !sessions.isEmpty else { return [] }
        return sessions[activeSessionIndex].turns
    }

    public var shortGpuName: String {
        if gpuName.contains("RTX Spark N1X") { return "RTX Spark N1X" }
        if gpuName.contains("RTX 5090") { return "RTX 5090" }
        if gpuName.contains("GB10") { return "DGX Spark GB10" }
        return gpuName
            .replacingOccurrences(of: "NVIDIA GeForce ", with: "")
            .replacingOccurrences(of: "NVIDIA ", with: "")
    }

    public var memoryLabel: String {
        isUnifiedMemory ? "Unified LPDDR5X" : "GDDR7 VRAM"
    }
}

// MARK: - Background Engine & Telemetry Controller

public final class QwenStudioController: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: AppHandle<QwenUIState>?
    private var probeDevice: CudaDevice?
    private var engine: Qwen4Engine?
    private var server: OpenAIServer?
    private var telemetryTimer: DispatchSourceTimer?
    private var downloadCancellation: ModelDownloadCancellation?
    private let workQueue = DispatchQueue(label: "qwen.studio.work", qos: .userInitiated)
    private let modelDir: String
    private let dflashDir: String
    private let maxSeqLen: Int
    private let autoDownloadDefault: Bool

    public init(modelDir: String, dflashDir: String, maxSeqLen: Int = 16_384, autoDownload: Bool = true) {
        self.modelDir = modelDir
        self.dflashDir = dflashDir
        self.maxSeqLen = maxSeqLen
        self.autoDownloadDefault = autoDownload && QwenModelManager.autoDownloadEnabledByEnv
    }

    public func attach(handle: AppHandle<QwenUIState>, autoLoad: Bool) {
        lock.lock()
        self.handle = handle
        lock.unlock()

        workQueue.async { [weak self] in
            guard let self else { return }
            let targetCached = QwenModelManager.isModelComplete(at: self.modelDir, spec: .qwen4NVFP4)
            let dflashCached = QwenModelManager.isModelComplete(at: self.dflashDir, spec: .dflash2)

            if let dev = try? CudaDevice(ordinal: 0) {
                self.lock.lock()
                self.probeDevice = dev
                self.lock.unlock()
                let info = dev.info
                let tel = dev.pollTelemetry()
                handle.update { st, _ in
                    st.gpuName = info.name
                    st.gpuComputeCap = info.computeCapString
                    st.gpuSmCount = Int(info.smCount)
                    st.gpuL2MiB = Double(info.l2CacheBytes) / (1024.0 * 1024.0)
                    st.gpuMemoryDesc = info.memoryDescription
                    st.isUnifiedMemory = info.isUnifiedMemoryBlackwell
                    st.theoreticalBandwidthGBs = info.theoreticalBandwidthGBs
                    st.cudaDriver = info.cudaDriverString
                    st.telemetry = tel
                    st.maxSeqLen = self.maxSeqLen
                    st.modelsCachedLocally = targetCached
                    st.dflashCachedLocally = dflashCached
                    st.autoDownloadModels = self.autoDownloadDefault
                    st.arBaselineTokPerSec = info.isUnifiedMemoryBlackwell ? 62.5 : 162.0
                    let actionHint = (targetCached && dflashCached)
                        ? "click Load Engine to start"
                        : "click Download & Load to fetch models from Hugging Face"
                    st.statusBanner = "Detected \(st.shortGpuName) (SM \(info.computeCapString), \(info.smCount) SMs) — \(actionHint)"
                }
            } else {
                handle.update { st, _ in
                    st.modelsCachedLocally = targetCached
                    st.dflashCachedLocally = dflashCached
                    st.autoDownloadModels = self.autoDownloadDefault
                }
            }
            self.startTelemetryTimer()
            if autoLoad {
                self.loadEngine(cacheMiB: 512, directSSD: false, tapMode: .nextAttnMixed, autoDownload: self.autoDownloadDefault)
            }
        }
    }

    private func startTelemetryTimer() {
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        timer.schedule(deadline: .now() + 1.0, repeating: 1.0)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let dev = self.engine?.device ?? self.probeDevice
            let eng = self.engine
            let h = self.handle
            self.lock.unlock()
            guard let dev, let h else { return }
            let tel = dev.pollTelemetry()
            let ng = eng?.ngram.snapshotStats()
            let pc = eng?.snapshotPrefixCacheStats()
            h.update { st, _ in
                st.telemetry = tel
                if let ng { st.ngramStats = ng }
                if let pc { st.prefixCacheStats = pc }
            }
        }
        lock.lock()
        telemetryTimer?.cancel()
        telemetryTimer = timer
        lock.unlock()
        timer.resume()
    }

    public func cancelDownload() {
        lock.lock()
        let cancelToken = downloadCancellation
        lock.unlock()
        cancelToken?.cancel()
    }

    public func loadEngine(cacheMiB: Int, directSSD: Bool, tapMode: DFlashTapMode, autoDownload: Bool? = nil) {
        lock.lock()
        let h = self.handle
        if engine != nil { lock.unlock(); return }
        let cancelToken = ModelDownloadCancellation()
        self.downloadCancellation = cancelToken
        let allowDownload = autoDownload ?? self.autoDownloadDefault
        lock.unlock()

        let needDownload = !QwenModelManager.isModelComplete(at: self.modelDir, spec: .qwen4NVFP4)
            || !QwenModelManager.isModelComplete(at: self.dflashDir, spec: .dflash2)

        h?.update { st, _ in
            if needDownload && allowDownload {
                st.loadState = .downloading(
                    progress: 0.0,
                    message: "Preparing Hugging Face download…",
                    detail: "RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2"
                )
                st.statusBanner = "Downloading missing models from Hugging Face (resumable)…"
            } else {
                st.loadState = .loading(progress: 0.02, message: "Initializing Blackwell CUDA driver & NVRTC kernels...")
                st.statusBanner = "Loading Qwen4-35B-A3B-NVFP4 + DFlash2..."
            }
        }

        workQueue.async { [weak self] in
            guard let self else { return }
            let t0 = DispatchTime.now().uptimeNanoseconds
            do {
                let eng = try Qwen4Engine(
                    modelDir: self.modelDir,
                    dflashDir: self.dflashDir,
                    maxSeqLen: self.maxSeqLen,
                    ngramCacheMiB: cacheMiB,
                    directSSD: directSSD,
                    autoDownload: allowDownload,
                    downloadCancellation: cancelToken,
                    onDownloadProgress: { dl in
                        h?.update { st, _ in
                            st.loadState = .downloading(
                                progress: dl.fraction,
                                message: dl.summaryLine,
                                detail: dl.detailLine
                            )
                            st.statusBanner = dl.summaryLine
                        }
                    }
                ) { pct, msg in
                    h?.update { st, _ in
                        st.loadState = .loading(progress: pct, message: msg)
                    }
                }
                eng.tapMode = tapMode
                let dt = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1e9
                let vb = eng.vramBreakdown
                let ng = eng.ngram.snapshotStats()
                let pc = eng.snapshotPrefixCacheStats()
                let tel = eng.device.pollTelemetry()
                let info = eng.device.info
                let peakRoof = eng.dflashPeakRoofline()?.tokensPerSecond ?? 0
                let packedLayers = eng.weights.packedExpertLayers
                let maxB = eng.state.maxBatch

                self.lock.lock()
                self.engine = eng
                self.downloadCancellation = nil
                self.lock.unlock()

                h?.update { st, _ in
                    st.loadState = .ready
                    st.modelsCachedLocally = true
                    st.dflashCachedLocally = eng.dflash != nil
                    st.gpuName = info.name
                    st.gpuComputeCap = info.computeCapString
                    st.gpuSmCount = Int(info.smCount)
                    st.gpuL2MiB = Double(info.l2CacheBytes) / (1024.0 * 1024.0)
                    st.gpuMemoryDesc = info.memoryDescription
                    st.isUnifiedMemory = info.isUnifiedMemoryBlackwell
                    st.theoreticalBandwidthGBs = info.theoreticalBandwidthGBs
                    st.vram = vb
                    st.packedExpertLayers = packedLayers
                    st.maxPrefillBatch = maxB
                    st.lastPeakRooflineTokPerSec = peakRoof
                    st.ngramStats = ng
                    st.prefixCacheStats = pc
                    st.telemetry = tel
                    st.loadSeconds = dt
                    st.statusBanner = String(
                        format: "Ready on %@ (%.1fs) · MoE %d/40 VRAM · %.2f GiB · TC Prefill T=%d",
                        st.shortGpuName, dt, vb.residentExpertLayers, vb.totalEngineGiB, maxB
                    )
                }
            } catch ModelDownloadError.cancelled {
                self.lock.lock()
                self.downloadCancellation = nil
                self.lock.unlock()
                h?.update { st, _ in
                    st.loadState = .unloaded
                    st.statusBanner = "Download paused — partial shards saved and will resume automatically"
                }
            } catch {
                self.lock.lock()
                self.downloadCancellation = nil
                self.lock.unlock()
                h?.update { st, _ in
                    st.loadState = .failed("\(error)")
                    st.statusBanner = "Load error: \(error)"
                }
            }
        }
    }

    public func unloadEngine() {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let srv = self.server
            self.server = nil
            self.engine?.requestCancel()
            self.engine = nil
            let h = self.handle
            self.lock.unlock()
            srv?.stop()

            h?.update { st, _ in
                st.loadState = .unloaded
                st.isGenerating = false
                st.apiServerRunning = false
                st.vram = VramBreakdown()
                st.packedExpertLayers = 0
                st.statusBanner = "Engine unloaded — \(st.shortGpuName) memory released"
            }
        }
    }

    public func stopGeneration() {
        lock.lock()
        let eng = self.engine
        lock.unlock()
        eng?.requestCancel()
    }

    public func updateTapMode(_ mode: DFlashTapMode) {
        lock.lock()
        let eng = self.engine
        lock.unlock()
        eng?.tapMode = mode
    }

    public func setPrefixCacheEnabled(_ enabled: Bool) {
        lock.lock()
        let eng = self.engine
        lock.unlock()
        eng?.enablePrefixCache = enabled
    }

    public func clearPrefixCache() {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let eng = self.engine
            let h = self.handle
            self.lock.unlock()
            eng?.clearPrefixCache()
            if let stats = eng?.snapshotPrefixCacheStats() {
                h?.update { st, _ in
                    st.prefixCacheStats = stats
                    st.statusBanner = "Cleared Pinned-DDR5 prefix state cache"
                }
            }
        }
    }

    public func reconfigureNGram(cacheMiB: Int? = nil, directSSD: Bool? = nil) {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let eng = self.engine
            let h = self.handle
            self.lock.unlock()
            guard let eng else { return }
            do {
                try eng.ngram.reconfigureCache(cacheMiB: cacheMiB, directSSD: directSSD)
                let stats = eng.ngram.snapshotStats()
                h?.update { st, _ in
                    st.ngramStats = stats
                    st.statusBanner = "Updated SSD N-Gram cache: \(stats.cacheCapacityMiB) MiB, Direct SSD \(stats.directSSDMode ? "ON" : "OFF")"
                }
            } catch {
                h?.update { st, _ in
                    st.statusBanner = "SSD N-Gram reconfigure error: \(error)"
                }
            }
        }
    }

    public func clearNGramCache() {
        lock.lock()
        let eng = self.engine
        let h = self.handle
        lock.unlock()
        eng?.ngram.clearCache()
        if let stats = eng?.ngram.snapshotStats() {
            h?.update { st, _ in
                st.ngramStats = stats
                st.statusBanner = "Cleared DDR5 N-Gram cache — next lookups read directly from NVMe SSD"
            }
        }
    }

    public func toggleAPIServer(host: String, port: UInt16) {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let existing = self.server
            let eng = self.engine
            let h = self.handle
            self.lock.unlock()

            if let srv = existing, srv.isRunning {
                srv.stop()
                self.lock.lock()
                self.server = nil
                self.lock.unlock()
                h?.update { st, _ in
                    st.apiServerRunning = false
                    st.statusBanner = "Stopped local multi-protocol API server"
                }
                return
            }

            guard let eng else {
                h?.update { st, _ in
                    st.statusBanner = "Load the Qwen4 engine before starting the API server"
                }
                return
            }

            do {
                let srv = OpenAIServer(engine: eng, host: host, port: port)
                try srv.start()
                self.lock.lock()
                self.server = srv
                self.lock.unlock()
                h?.update { st, _ in
                    st.apiServerRunning = true
                    st.statusBanner = "Multi-protocol API live at http://\(host):\(port)"
                }
            } catch {
                h?.update { st, _ in
                    st.apiServerRunning = false
                    st.statusBanner = "API Server failed: \(error)"
                }
            }
        }
    }

    public func sendPrompt(
        sessionId: Int,
        history: [ChatTurn],
        turnId: Int,
        systemPrompt: String,
        config: GenerationConfig,
        tapMode: DFlashTapMode
    ) {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let eng = self.engine
            let h = self.handle
            self.lock.unlock()

            guard let eng else {
                h?.update { st, _ in
                    st.isGenerating = false
                    st.statusBanner = "Engine not loaded yet — click Load Engine in the titlebar"
                }
                return
            }
            eng.tapMode = tapMode

            var msgs: [ChatMessage] = []
            let sysTrim = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !sysTrim.isEmpty {
                msgs.append(ChatMessage(role: "system", content: sysTrim))
            }
            for turn in history {
                msgs.append(ChatMessage(role: "user", content: turn.userPrompt))
                if turn.id != turnId && (!turn.answer.isEmpty || !turn.reasoning.isEmpty) {
                    msgs.append(ChatMessage(
                        role: "assistant",
                        content: turn.answer,
                        reasoningContent: turn.reasoning.isEmpty ? nil : turn.reasoning
                    ))
                }
            }

            var lastPushNs = DispatchTime.now().uptimeNanoseconds
            var pendingReason = ""
            var pendingAnswer = ""
            var lastMetrics = GenerationMetrics()
            var lastNG = eng.ngram.snapshotStats()

            func flushToUI(final: Bool, traceLimit: Double = 0, prefixStats: PrefixCacheStats? = nil) {
                let rChunk = pendingReason
                let aChunk = pendingAnswer
                pendingReason = ""
                pendingAnswer = ""
                let mSnap = lastMetrics
                let ngSnap = lastNG
                let draftAvg = mSnap.avgDraftMs > 0
                    ? mSnap.avgDraftMs
                    : (mSnap.dflashSteps > 0 ? mSnap.dflashDraftTotalMs / Double(mSnap.dflashSteps) : 0)
                let verifyAvg = mSnap.avgVerifyMs

                h?.update { st, tx in
                    if let sIdx = st.sessions.firstIndex(where: { $0.id == sessionId }),
                       let tIdx = st.sessions[sIdx].turns.firstIndex(where: { $0.id == turnId }) {
                        st.sessions[sIdx].turns[tIdx].reasoning += rChunk
                        st.sessions[sIdx].turns[tIdx].answer += aChunk
                        st.sessions[sIdx].turns[tIdx].generatedTokens = mSnap.generatedTokens
                        st.sessions[sIdx].turns[tIdx].promptTokens = mSnap.promptTokens
                        st.sessions[sIdx].turns[tIdx].cachedPromptTokens = mSnap.cachedPromptTokens
                        st.sessions[sIdx].turns[tIdx].prefillTokPerSec = mSnap.prefillTokPerSec
                        st.sessions[sIdx].turns[tIdx].decodeTokPerSec = mSnap.decodeTokPerSec
                        st.sessions[sIdx].turns[tIdx].acceptanceLength = mSnap.acceptanceLength
                        st.sessions[sIdx].turns[tIdx].usedDFlash2 = mSnap.usedDFlash2
                        st.sessions[sIdx].turns[tIdx].ttftMs = mSnap.ttftMs
                        if final { st.sessions[sIdx].turns[tIdx].isStreaming = false }
                    }
                    st.lastMetrics = mSnap
                    st.lastDraftMs = draftAvg
                    st.lastVerifyMs = verifyAvg
                    st.ngramStats = ngSnap
                    if let prefixStats { st.prefixCacheStats = prefixStats }
                    if traceLimit > 0 { st.lastTraceLimitTokPerSec = traceLimit }
                    if mSnap.decodeTokPerSec > 0.1 {
                        st.throughputHistory.append(Float(mSnap.decodeTokPerSec))
                        if st.throughputHistory.count > 24 {
                            st.throughputHistory.removeFirst(st.throughputHistory.count - 24)
                        }
                    }
                    if final {
                        st.isGenerating = false
                        if !mSnap.usedDFlash2 && mSnap.decodeTokPerSec > 1.0 {
                            st.arBaselineTokPerSec = mSnap.decodeTokPerSec
                        }
                        st.statusBanner = String(
                            format: "Done · %d toks @ %.1f tok/s · Prefill %.0f tok/s · TTFT %.0f ms%@",
                            mSnap.generatedTokens, mSnap.decodeTokPerSec, mSnap.prefillTokPerSec, mSnap.ttftMs,
                            mSnap.usedDFlash2 ? String(format: " · DFlash2 AL %.2f", mSnap.acceptanceLength) : " · AR"
                        )
                    } else {
                        tx.scrollToBottom("chat-feed")
                    }
                }
            }

            do {
                let (_, _, finalM) = try eng.generateChat(messages: msgs, config: config) { ev in
                    pendingReason += ev.reasoningDelta
                    pendingAnswer += ev.answerDelta
                    lastMetrics = ev.metrics
                    lastNG = ev.ngramStats
                    let now = DispatchTime.now().uptimeNanoseconds
                    if now &- lastPushNs >= 33_000_000 {
                        lastPushNs = now
                        flushToUI(final: false)
                    }
                }
                lastMetrics = finalM
                lastNG = eng.ngram.snapshotStats()
                let traceLimit = eng.decodeRoofline(for: finalM.decodeWork)?.tokensPerSecond ?? 0
                let pcStats = eng.snapshotPrefixCacheStats()
                flushToUI(final: true, traceLimit: traceLimit, prefixStats: pcStats)
            } catch {
                h?.update { st, _ in
                    st.isGenerating = false
                    if let sIdx = st.sessions.firstIndex(where: { $0.id == sessionId }),
                       let tIdx = st.sessions[sIdx].turns.firstIndex(where: { $0.id == turnId }) {
                        st.sessions[sIdx].turns[tIdx].isStreaming = false
                        st.sessions[sIdx].turns[tIdx].answer += "\n\n**Error:** \(error)"
                    }
                    st.statusBanner = "Generation error: \(error)"
                }
            }
        }
    }
}
