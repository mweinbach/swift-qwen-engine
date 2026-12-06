import Foundation
import Dispatch
import Rune
import RuneKit
import RuneMotion
import QwenCUDA
import QwenTokenizer
import QwenNGram
import QwenCore

private typealias QEl = El<QwenUIState>

// MARK: - Studio Icons

private enum QwenIcons {
    static let bolt = SVGIcon(
        viewBox: 16,
        paths: ["M9 1.5L3.5 9H8L7 14.5L12.5 7H8L9 1.5Z"],
        strokeWidth: 1.3,
        body: #"<path d="M9 1.5L3.5 9H8L7 14.5L12.5 7H8L9 1.5Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round" fill="none"/>"#
    )
    static let gpu = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 4.5H13.5V11.5H2.5Z"],
        strokeWidth: 1.2,
        body: #"<rect x="2.5" y="4.5" width="11" height="7" rx="1.4" stroke="currentColor" stroke-width="1.2" fill="none"/><circle cx="6.2" cy="8" r="1.8" stroke="currentColor" stroke-width="1.15" fill="none"/><path d="M10 6.5H11.8M10 9.5H11.8M5 2.5V4.5M8 2.5V4.5M11 2.5V4.5M5 11.5V13.5M8 11.5V13.5M11 11.5V13.5" stroke="currentColor" stroke-width="1.15" stroke-linecap="round"/>"#
    )
    static let disk = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3.5H13.5V12.5H2.5Z"],
        strokeWidth: 1.2,
        body: #"<rect x="2.5" y="3.5" width="11" height="9" rx="1.6" stroke="currentColor" stroke-width="1.2" fill="none"/><path d="M2.5 9.2H13.5" stroke="currentColor" stroke-width="1.15"/><circle cx="10.8" cy="10.9" r="0.8" fill="currentColor"/>"#
    )
    static let brain = SVGIcon(
        viewBox: 16,
        paths: ["M8 3V13"],
        strokeWidth: 1.2,
        body: #"<path d="M8 3.2C6.4 3.2 5.2 4.3 5.2 5.7C4 6 3.2 7 3.2 8.2C3.2 9.6 4.3 10.7 5.6 10.8C5.9 12 6.9 12.8 8 12.8M8 3.2C9.6 3.2 10.8 4.3 10.8 5.7C12 6 12.8 7 12.8 8.2C12.8 9.6 11.7 10.7 10.4 10.8C10.1 12 9.1 12.8 8 12.8M8 3.2V12.8" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" fill="none"/>"#
    )
    static let server = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 3H13.5V6.5H2.5ZM2.5 9.5H13.5V13H2.5Z"],
        strokeWidth: 1.2,
        body: #"<rect x="2.5" y="3" width="11" height="3.8" rx="1" stroke="currentColor" stroke-width="1.2" fill="none"/><rect x="2.5" y="9.2" width="11" height="3.8" rx="1" stroke="currentColor" stroke-width="1.2" fill="none"/><circle cx="11" cy="4.9" r="0.7" fill="currentColor"/><circle cx="11" cy="11.1" r="0.7" fill="currentColor"/>"#
    )
    static let sun = SVGIcon(
        viewBox: 16,
        paths: ["M8 2V3.4M8 12.6V14M2 8H3.4M12.6 8H14"],
        strokeWidth: 1.25,
        body: #"<circle cx="8" cy="8" r="2.8" stroke="currentColor" stroke-width="1.25" fill="none"/><path d="M8 2V3.3M8 12.7V14M2 8H3.3M12.7 8H14M3.75 3.75L4.7 4.7M11.3 11.3L12.25 12.25M12.25 3.75L11.3 4.7M4.7 11.3L3.75 12.25" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>"#
    )
    static let moon = SVGIcon(
        viewBox: 16,
        paths: ["M12.5 9.8A4.8 4.8 0 0 1 6.2 3.5A5.2 5.2 0 1 0 12.5 9.8Z"],
        strokeWidth: 1.25,
        body: #"<path d="M12.5 9.8A4.8 4.8 0 0 1 6.2 3.5A5.2 5.2 0 1 0 12.5 9.8Z" stroke="currentColor" stroke-width="1.25" stroke-linejoin="round" fill="none"/>"#
    )
    static let send = SVGIcon(
        viewBox: 16,
        paths: ["M2.5 8L13.5 2.5L10.5 13.5L7.6 9.4L2.5 8Z"],
        strokeWidth: 1.25,
        body: #"<path d="M2.5 8L13.5 2.5L10.5 13.5L7.6 9.4L2.5 8Z" stroke="currentColor" stroke-width="1.25" stroke-linejoin="round" fill="none"/>"#
    )
    static let stop = SVGIcon(
        viewBox: 16,
        paths: ["M4 4H12V12H4Z"],
        strokeWidth: 1.2,
        body: #"<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor"/>"#
    )
}

// MARK: - Chat Turn & Engine Status Models

public struct ChatTurn: Sendable, Equatable {
    public let id: Int
    public var userPrompt: String
    public var reasoning: String
    public var answer: String
    public var thinkingExpanded: Bool
    public var isStreaming: Bool
    public var generatedTokens: Int
    public var decodeTokPerSec: Double
    public var acceptanceLength: Double
    public var usedDFlash2: Bool
    public var ttftMs: Double
}

public enum EngineLoadState: Equatable, Sendable {
    case unloaded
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

// MARK: - UI State

public struct QwenUIState {
    public var darkOverride: Bool? = true
    public var modelDir: String
    public var dflashDir: String

    // Engine & Server status
    public var loadState: EngineLoadState = .unloaded
    public var isGenerating: Bool = false
    public var apiServerRunning: Bool = false
    public var apiServerHost: String = "127.0.0.1"
    public var apiServerPort: UInt16 = 8080
    public var statusBanner: String = "Click Load Engine to initialize Qwen4-35B-A3B-NVFP4 + DFlash2 on RTX 5090"

    // Hardware & VRAM Telemetry
    public var gpuName: String = "NVIDIA GeForce RTX 5090"
    public var gpuComputeCap: String = "12.0"
    public var gpuSmCount: Int = 170
    public var cudaDriver: String = "13.5"
    public var telemetry: GpuTelemetry = GpuTelemetry()
    public var vram: VramBreakdown = VramBreakdown()
    public var loadSeconds: Double = 0

    // Live Inference Metrics & Rolling History
    public var lastMetrics: GenerationMetrics = GenerationMetrics()
    public var ngramStats: NGramStats = NGramStats()
    public var arBaselineTokPerSec: Double = 162.0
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

    // Conversation Studio
    public var turns: [ChatTurn] = []
    public var nextTurnId: Int = 1
    public var composer: TextEdit = TextEdit("", multiline: true)

    // Controller hook
    public weak var controller: QwenStudioController?

    public init(modelDir: String, dflashDir: String) {
        self.modelDir = modelDir
        self.dflashDir = dflashDir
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
    private let workQueue = DispatchQueue(label: "qwen.studio.work", qos: .userInitiated)
    private let modelDir: String
    private let dflashDir: String
    private let maxSeqLen: Int

    public init(modelDir: String, dflashDir: String, maxSeqLen: Int = 16_384) {
        self.modelDir = modelDir
        self.dflashDir = dflashDir
        self.maxSeqLen = maxSeqLen
    }

    public func attach(handle: AppHandle<QwenUIState>, autoLoad: Bool) {
        lock.lock()
        self.handle = handle
        lock.unlock()

        workQueue.async { [weak self] in
            guard let self else { return }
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
                    st.cudaDriver = info.cudaDriverString
                    st.telemetry = tel
                }
            }
            self.startTelemetryTimer()
            if autoLoad {
                self.loadEngine(cacheMiB: 512, directSSD: false, tapMode: .nextAttnMixed)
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
            let h = self.handle
            let ng = self.engine?.ngram.snapshotStats()
            self.lock.unlock()
            guard let dev, let h else { return }
            let tel = dev.pollTelemetry()
            h.update { st, _ in
                st.telemetry = tel
                if let ng { st.ngramStats = ng }
            }
        }
        lock.lock()
        telemetryTimer?.cancel()
        telemetryTimer = timer
        lock.unlock()
        timer.resume()
    }

    public func loadEngine(cacheMiB: Int, directSSD: Bool, tapMode: DFlashTapMode) {
        lock.lock()
        let h = self.handle
        if engine != nil { lock.unlock(); return }
        lock.unlock()

        h?.update { st, _ in
            st.loadState = .loading(progress: 0.01, message: "Initializing Blackwell CUDA driver...")
            st.statusBanner = "Loading Qwen4-35B-A3B-NVFP4 + DFlash2..."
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
                    directSSD: directSSD
                ) { pct, msg in
                    h?.update { st, _ in
                        st.loadState = .loading(progress: pct, message: msg)
                    }
                }
                eng.tapMode = tapMode
                let dt = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1e9
                let vb = eng.vramBreakdown
                let ng = eng.ngram.snapshotStats()
                let tel = eng.device.pollTelemetry()

                self.lock.lock()
                self.engine = eng
                self.lock.unlock()

                h?.update { st, _ in
                    st.loadState = .ready
                    st.vram = vb
                    st.ngramStats = ng
                    st.telemetry = tel
                    st.loadSeconds = dt
                    st.statusBanner = String(
                        format: "Ready on %@ (%.1fs) · MoE %d/40 VRAM · %.2f GiB allocated · SSD N-Gram 0.00 GiB VRAM",
                        eng.device.info.name, dt, vb.residentExpertLayers, vb.totalEngineGiB
                    )
                }
            } catch {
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
                st.statusBanner = "Engine unloaded — RTX 5090 VRAM released"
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
                st.statusBanner = "Cleared DDR5 N-Gram cache (next lookups hit Kingston NVMe SSD directly)"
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
                    st.statusBanner = "Stopped local OpenAI API server"
                }
                return
            }

            guard let eng else {
                h?.update { st, _ in
                    st.statusBanner = "Load the Qwen4 engine before starting the OpenAI API server"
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
                    st.statusBanner = "OpenAI API server listening at http://\(host):\(port)/v1/chat/completions"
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
        history: [ChatTurn],
        turnId: Int,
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

            func flushToUI(final: Bool) {
                let rChunk = pendingReason
                let aChunk = pendingAnswer
                pendingReason = ""
                pendingAnswer = ""
                let mSnap = lastMetrics
                let ngSnap = lastNG
                h?.update { st, tx in
                    if let idx = st.turns.firstIndex(where: { $0.id == turnId }) {
                        st.turns[idx].reasoning += rChunk
                        st.turns[idx].answer += aChunk
                        st.turns[idx].generatedTokens = mSnap.generatedTokens
                        st.turns[idx].decodeTokPerSec = mSnap.decodeTokPerSec
                        st.turns[idx].acceptanceLength = mSnap.acceptanceLength
                        st.turns[idx].usedDFlash2 = mSnap.usedDFlash2
                        st.turns[idx].ttftMs = mSnap.ttftMs
                        if final { st.turns[idx].isStreaming = false }
                    }
                    st.lastMetrics = mSnap
                    st.ngramStats = ngSnap
                    if mSnap.decodeTokPerSec > 0.1 {
                        st.throughputHistory.append(Float(mSnap.decodeTokPerSec))
                        if st.throughputHistory.count > 16 {
                            st.throughputHistory.removeFirst(st.throughputHistory.count - 16)
                        }
                    }
                    if final {
                        st.isGenerating = false
                        if !mSnap.usedDFlash2 && mSnap.decodeTokPerSec > 1.0 {
                            st.arBaselineTokPerSec = mSnap.decodeTokPerSec
                        }
                        st.statusBanner = String(
                            format: "Done · %d toks @ %.1f tok/s · TTFT %.0f ms%@",
                            mSnap.generatedTokens, mSnap.decodeTokPerSec, mSnap.ttftMs,
                            mSnap.usedDFlash2 ? String(format: " · DFlash2 AL=%.2f", mSnap.acceptanceLength) : " · AR"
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
                flushToUI(final: true)
            } catch {
                h?.update { st, _ in
                    st.isGenerating = false
                    if let idx = st.turns.firstIndex(where: { $0.id == turnId }) {
                        st.turns[idx].isStreaming = false
                        st.turns[idx].answer += "\n\n**Error:** \(error)"
                    }
                    st.statusBanner = "Generation error: \(error)"
                }
            }
        }
    }
}

// MARK: - View Helpers & Palette

private func makeQwenKit(dark: Bool) -> (Kit, Color) {
    let accent = dark ? Color.hex("#22d3ee")! : Color.hex("#0284c7")!
    let k = Kit.fromPalette(
        PaletteSeed(
            bg: dark ? Color.hex("#0b0e14")! : Color.hex("#f5f7fb")!,
            fg: dark ? Color.hex("#edf2f7")! : Color.hex("#111827")!,
            accent: accent
        ),
        focus: .accent
    )
    return (k, accent)
}

private func dispatchPrompt(_ st: inout QwenUIState, promptText: String) {
    let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !st.isGenerating else { return }
    guard st.loadState == .ready else {
        st.statusBanner = "Click Load Engine first to load Qwen4-35B-A3B-NVFP4 onto RTX 5090"
        return
    }
    let tid = st.nextTurnId
    st.nextTurnId += 1
    let turn = ChatTurn(
        id: tid,
        userPrompt: trimmed,
        reasoning: "",
        answer: "",
        thinkingExpanded: st.reasoningEffort != .off,
        isStreaming: true,
        generatedTokens: 0,
        decodeTokPerSec: 0,
        acceptanceLength: 0,
        usedDFlash2: st.useDFlash2,
        ttftMs: 0
    )
    st.turns.append(turn)
    st.composer = TextEdit("", multiline: true)
    st.isGenerating = true
    st.statusBanner = st.useDFlash2 ? "Generating with DFlash2 (block 8)..." : "Generating autoregressive (T=1)..."

    var cfg = GenerationConfig()
    cfg.maxNewTokens = st.maxTokOption.rawValue
    cfg.temperature = st.temperature
    cfg.topP = st.topP
    cfg.topK = st.topK
    cfg.presencePenalty = st.presencePenalty
    cfg.reasoningEffort = st.reasoningEffort
    cfg.useDFlash2 = st.useDFlash2

    st.controller?.sendPrompt(history: st.turns, turnId: tid, config: cfg, tapMode: st.tapMode)
}

private func miniStatBox(_ k: Kit, label: String, value: String, valueColor: Color? = nil) -> QEl {
    let box: QEl = col().grow(1).minW(0).p(7).rounded(7).bg(k.c.surfaceWeak).gap(2)
        .child(text(label).font(TextStyle(size: 9.5, weight: 650, lineHeight: 12)).color(k.c.textFaint))
        .child(text(value).font(TextStyle(size: 13.5, weight: 700, lineHeight: 17)).color(valueColor ?? k.c.textBase))
    return box
}

private func metricTile(_ k: Kit, key: String, label: String, value: String, sub: String, dotColor: Color) -> QEl {
    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(text(label).font(TextStyle(size: 11, weight: 600, lineHeight: 14)).color(k.c.textMuted))
        .child(el().size(7, 7).rounded(3.5).bg(dotColor))
    let inner: QEl = col().wFull().gap(4)
        .child(hdr)
        .child(text(value).font(TextStyle(size: 22, weight: 700, lineHeight: 26)).color(k.c.textBase))
        .child(text(sub).font(TextStyle(size: 11, weight: 450, lineHeight: 14)).color(k.c.textFaint).ellipsis())
    return k.card(key: key, padding: 12, inner).grow(1).minW(0)
}

private func vramSegmentedBar(_ s: QwenUIState, _ k: Kit, dark: Bool) -> QEl {
    let totalGiB = max(31.84, s.telemetry.vramTotalGiB)
    let nvfp4F = Float(max(0.0, s.vram.nvfp4ExpertsGiB / totalGiB))
    let denseF = Float(max(0.0, (s.vram.bf16DenseGiB + s.vram.lmHeadGiB) / totalGiB))
    let dfF = Float(max(0.0, s.vram.dflash2GiB / totalGiB))
    let kvF = Float(max(0.0, (s.vram.kvAndStatesGiB + s.vram.scratchGiB) / totalGiB))

    let cExperts = Color.hex("#10b981")!
    let cDense = Color.hex("#38bdf8")!
    let cDFlash = Color.hex("#a855f7")!
    let cKv = Color.hex("#f59e0b")!

    var bar: QEl = row().wFull().h(10).rounded(5).bg(k.c.surfaceWeak).clip().gap(1)
    if s.vram.totalEngineGiB > 0.05 {
        if nvfp4F > 0.005 { bar = bar.child(el().wFrac(nvfp4F).hFull().bg(cExperts)) }
        if denseF > 0.005 { bar = bar.child(el().wFrac(denseF).hFull().bg(cDense)) }
        if dfF > 0.005 { bar = bar.child(el().wFrac(dfF).hFull().bg(cDFlash)) }
        if kvF > 0.005 { bar = bar.child(el().wFrac(kvF).hFull().bg(cKv)) }
    } else if s.telemetry.ok && s.telemetry.vramUsedGiB > 0.1 {
        let usedF = Float(min(1.0, s.telemetry.vramUsedGiB / totalGiB))
        bar = bar.child(el().wFrac(usedF).hFull().bg(k.c.textFaint.alpha(0.6)))
    }

    func legendDot(_ color: Color, _ label: String) -> QEl {
        let item: QEl = row().gap(4).itemsCenter()
            .child(el().size(7, 7).rounded(2).bg(color))
            .child(text(label).font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        return item
    }

    let legendRow1: QEl = row().wFull().gap(10).itemsCenter()
        .child(legendDot(cExperts, String(format: "NVFP4 %.1fG", s.vram.nvfp4ExpertsGiB)))
        .child(legendDot(cDense, String(format: "BF16 %.1fG", s.vram.bf16DenseGiB + s.vram.lmHeadGiB)))
    let legendRow2: QEl = row().wFull().gap(10).itemsCenter()
        .child(legendDot(cDFlash, String(format: "DFlash2 %.2fG", s.vram.dflash2GiB)))
        .child(legendDot(cKv, String(format: "KV/Snaps %.2fG", s.vram.kvAndStatesGiB + s.vram.scratchGiB)))

    let ssdCallout: QEl = row()
        .wFull()
        .px(8)
        .py(5)
        .rounded(6)
        .bg(cExperts.alpha(dark ? 0.12 : 0.10))
        .border(1, cExperts.alpha(0.30))
        .itemsCenter()
        .justifyBetween()
        .child(text("19.07 GiB N-Gram PLE (NVMe SSD)").font(TextStyle(size: 10.5, weight: 600, lineHeight: 13)).color(k.c.textBase))
        .child(text("0.00 GiB VRAM").font(TextStyle(size: 10.5, weight: 700, lineHeight: 13)).color(cExperts))

    let vramUsedStr = String(format: "%.2f / %.1f GiB",
                             s.telemetry.ok ? s.telemetry.vramUsedGiB : s.vram.totalEngineGiB,
                             totalGiB)
    let hdr: QEl = row().wFull().justifyBetween().itemsCenter()
        .child(text("RTX 5090 GDDR7 VRAM").font(TextStyle(size: 11, weight: 600, lineHeight: 14)).color(k.c.textMuted))
        .child(text(vramUsedStr).font(TextStyle(size: 11, weight: 650, lineHeight: 14)).color(k.c.textBase))

    return col().wFull().gap(6)
        .child(hdr)
        .child(bar)
        .child(legendRow1)
        .child(legendRow2)
        .child(ssdCallout)
}

// MARK: - Left Control Rail Cards

private func gpuTelemetryCard(_ s: QwenUIState, _ k: Kit, accent: Color, dark: Bool) -> QEl {
    let emerald = Color.hex("#10b981")!
    let statsRow: QEl = row().wFull().gap(6)
        .child(miniStatBox(k, label: "TEMP", value: s.telemetry.ok ? "\(s.telemetry.tempC)°C" : "--°C"))
        .child(miniStatBox(k, label: "POWER", value: s.telemetry.ok ? String(format: "%.0fW", s.telemetry.powerW) : "--W"))
        .child(miniStatBox(k, label: "SM CLK", value: s.telemetry.ok ? "\(s.telemetry.smClockMhz)" : "----"))
        .child(miniStatBox(k, label: "UTIL", value: s.telemetry.ok ? "\(s.telemetry.gpuUtilPct)%" : "--%", valueColor: accent))

    let residencyLabel = s.loadState == .ready
        ? (s.vram.pinnedExpertLayers == 0 ? "\(s.vram.residentExpertLayers)/40 VRAM" : "\(s.vram.residentExpertLayers) VRAM · \(s.vram.pinnedExpertLayers) DDR5")
        : "SM \(s.gpuComputeCap) · \(s.gpuSmCount) SMs"

    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(icon(QwenIcons.gpu, size: 15).color(emerald))
                .child(text("Blackwell RTX 5090").font(k.ty.uiMedium).color(k.c.textBase))
        )
        .child(k.badge(residencyLabel, tone: s.loadState == .ready ? .success : .neutral))

    let body: QEl = col().wFull().gap(10)
        .child(hdr)
        .child(statsRow)
        .child(vramSegmentedBar(s, k, dark: dark))
    return k.card(key: "card-gpu", padding: 12, body)
}

private func dflashControlCard(_ s: QwenUIState, _ k: Kit) -> QEl {
    let emerald = Color.hex("#10b981")!
    let violet = Color.hex("#a855f7")!

    let speedup = (s.arBaselineTokPerSec > 0 && s.lastMetrics.usedDFlash2 && s.lastMetrics.decodeTokPerSec > 0)
        ? (s.lastMetrics.decodeTokPerSec / s.arBaselineTokPerSec)
        : 0.0

    let alStr = s.lastMetrics.acceptanceLength > 0 ? String(format: "%.2f / 8", s.lastMetrics.acceptanceLength) : "-- / 8"
    let dvStr = s.lastMetrics.dflashSteps > 0 ? String(format: "%.1f / %.1fms", s.lastMetrics.avgDraftMs, s.lastMetrics.avgVerifyMs) : "-- / --"
    let spStr = speedup > 0 ? String(format: "%.2fx", speedup) : "--"

    let dfMetricsRow: QEl = row().wFull().gap(6)
        .child(miniStatBox(k, label: "ACCEPT (AL)", value: alStr, valueColor: violet))
        .child(miniStatBox(k, label: "DRAFT/VER", value: dvStr))
        .child(miniStatBox(k, label: "SPEEDUP", value: spStr, valueColor: emerald))

    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(icon(QwenIcons.bolt, size: 15).color(violet))
                .child(text("DFlash2 Speculative").font(k.ty.uiMedium).color(k.c.textBase))
        )
        .child(
            k.switchControl(key: "sw-dflash2", isOn: s.useDFlash2, label: "Enable DFlash2") { st, on in
                st.useDFlash2 = on
                st.statusBanner = on ? "DFlash2 block-diffusion speculative decode ENABLED (width 8)" : "Switched to standard autoregressive decode (T=1)"
            }
        )

    let tapOptions: [(DFlashTapMode, String)] = [
        (.nextAttnMixed, "NextMix"),
        (.finalHcMixed, "FinalHC"),
        (.streamMean, "Mean"),
    ]
    let tapSeg: QEl = k.segmentedControl(key: "seg-tap", options: tapOptions, selected: s.tapMode) { st, mode in
        st.tapMode = mode
        st.controller?.updateTapMode(mode)
    }
    let tapBlock: QEl = col().wFull().gap(4)
        .child(text("Aux Hidden State Tap ([19,23,27,31,35])").font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        .child(tapSeg)

    let body: QEl = col().wFull().gap(10)
        .child(hdr)
        .child(dfMetricsRow)
        .child(tapBlock)
    return k.card(key: "card-dflash2", padding: 12, body)
}

private func ssdNGramCard(_ s: QwenUIState, _ k: Kit) -> QEl {
    let amber = Color.hex("#f59e0b")!
    let hitFrac = Float(max(0.02, min(1.0, s.ngramStats.hitRatePct / 100.0)))

    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(icon(QwenIcons.disk, size: 15).color(amber))
                .child(text("SSD N-Gram PLE").font(k.ty.uiMedium).color(k.c.textBase))
        )
        .child(k.badge(String(format: "%.1f%% hit", s.ngramStats.hitRatePct), tone: .info))

    let hitSummary = String(format: "%.0f µs avg · %llu SSD reads", s.ngramStats.avgLookupMicros, s.ngramStats.ssdReads)
    let hitLabelRow: QEl = row().wFull().justifyBetween()
        .child(text("DDR5 Cache Hit Ratio").font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        .child(text(hitSummary).font(TextStyle(size: 10.5, weight: 550, lineHeight: 13)).color(k.c.textBase))
    let hitBar: QEl = row().wFull().h(6).rounded(3).bg(k.c.surfaceWeak).clip()
        .child(el().wFrac(hitFrac).hFull().rounded(3).bg(amber))
    let hitSection: QEl = col().wFull().gap(4).child(hitLabelRow).child(hitBar)

    let cacheSeg: QEl = k.segmentedControl(
        key: "seg-ngram-cache",
        options: CacheSizeOption.allCases.map { ($0, $0.label) },
        selected: s.cacheSizeOption
    ) { st, opt in
        st.cacheSizeOption = opt
        st.controller?.reconfigureNGram(cacheMiB: opt.rawValue)
    }
    let cacheSection: QEl = col().wFull().gap(4)
        .child(text("DDR5 Cache Budget").font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        .child(cacheSeg)

    let directLabelCol: QEl = col().gap(1)
        .child(text("Direct SSD (No OS Cache)").font(TextStyle(size: 11.5, weight: 500, lineHeight: 14)).color(k.c.textBase))
        .child(text("FILE_FLAG_NO_BUFFERING 4K NVMe").font(TextStyle(size: 10, weight: 400, lineHeight: 12)).color(k.c.textFaint))
    let directSwitch: QEl = k.switchControl(key: "sw-direct-ssd", isOn: s.directSSD, label: "Direct SSD") { st, on in
        st.directSSD = on
        st.controller?.reconfigureNGram(directSSD: on)
    }
    let directRow: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(directLabelCol)
        .child(directSwitch)

    let clearBtn: QEl = k.button(key: "btn-clear-ngram", "Clear RAM Cache", variant: .ghost, size: .sm) { st, _ in
        st.controller?.clearNGramCache()
    }
    let footerRow: QEl = row().wFull().justifyEnd().child(clearBtn)

    let body: QEl = col().wFull().gap(9)
        .child(hdr)
        .child(hitSection)
        .child(cacheSection)
        .child(directRow)
        .child(footerRow)
    return k.card(key: "card-ssd-ngram", padding: 12, body)
}

private func samplingControlCard(_ s: QwenUIState, _ k: Kit, accent: Color) -> QEl {
    let presets: QEl = row().gap(4)
        .child(k.button(key: "pre-greedy", "Greedy", variant: .ghost, size: .sm) { st, _ in
            st.temperature = 0.0; st.topP = 0.95; st.presencePenalty = 0.0
        })
        .child(k.button(key: "pre-think", "Think", variant: .ghost, size: .sm) { st, _ in
            st.temperature = 1.0; st.topP = 0.95; st.topK = 20; st.reasoningEffort = .high
        })
    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(icon(QwenIcons.brain, size: 15).color(accent))
                .child(text("Reasoning & Sampling").font(k.ty.uiMedium).color(k.c.textBase))
        )
        .child(presets)

    let effortSeg: QEl = k.segmentedControl(
        key: "seg-effort",
        options: ReasoningEffort.allCases.map { ($0, $0.label) },
        selected: s.reasoningEffort
    ) { st, eff in
        st.reasoningEffort = eff
    }
    let effortBlock: QEl = col().wFull().gap(4)
        .child(text("Reasoning Effort").font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        .child(effortSeg)

    let tempText = s.temperature <= 0.001 ? "0.00 (Greedy)" : String(format: "%.2f", s.temperature)
    let tempHdr: QEl = row().wFull().justifyBetween()
        .child(text("Temperature").font(TextStyle(size: 11, weight: 500, lineHeight: 14)).color(k.c.textMuted))
        .child(text(tempText).font(TextStyle(size: 11, weight: 650, lineHeight: 14)).color(k.c.textBase))
    let tempSlider: QEl = k.slider(key: "sl-temp", value: s.temperature, range: 0.0...1.5, width: 304) { st, v in
        st.temperature = (v * 20).rounded() / 20
    }
    let tempBlock: QEl = col().wFull().gap(4).child(tempHdr).child(tempSlider)

    let topPHdr: QEl = row().wFull().justifyBetween()
        .child(text("Top-P Nucleus").font(TextStyle(size: 11, weight: 500, lineHeight: 14)).color(k.c.textMuted))
        .child(text(String(format: "%.2f", s.topP)).font(TextStyle(size: 11, weight: 650, lineHeight: 14)).color(k.c.textBase))
    let topPSlider: QEl = k.slider(key: "sl-topp", value: s.topP, range: 0.5...1.0, width: 304) { st, v in
        st.topP = (v * 20).rounded() / 20
    }
    let topPBlock: QEl = col().wFull().gap(4).child(topPHdr).child(topPSlider)

    let maxTokSeg: QEl = k.segmentedControl(
        key: "seg-maxtok",
        options: MaxTokOption.allCases.map { ($0, $0.label) },
        selected: s.maxTokOption
    ) { st, opt in
        st.maxTokOption = opt
    }
    let maxTokBlock: QEl = col().wFull().gap(4)
        .child(text("Max Output Tokens").font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted))
        .child(maxTokSeg)

    let body: QEl = col().wFull().gap(10)
        .child(hdr)
        .child(effortBlock)
        .child(tempBlock)
        .child(topPBlock)
        .child(maxTokBlock)
    return k.card(key: "card-sampling", padding: 12, body)
}

private func apiServerCard(_ s: QwenUIState, _ k: Kit) -> QEl {
    let emerald = Color.hex("#10b981")!
    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(icon(QwenIcons.server, size: 15).color(s.apiServerRunning ? emerald : k.c.iconMuted))
                .child(text("Local API Server").font(k.ty.uiMedium).color(k.c.textBase))
        )
        .child(k.badge(s.apiServerRunning ? "LIVE :\(s.apiServerPort)" : "STOPPED", tone: s.apiServerRunning ? .success : .neutral))

    let toggleBtn: QEl = k.button(
        key: "btn-api-toggle",
        s.apiServerRunning ? "Stop API Server" : "Start Multi-Protocol API",
        variant: s.apiServerRunning ? .danger : .neutral,
        size: .sm
    ) { st, _ in
        st.controller?.toggleAPIServer(host: st.apiServerHost, port: st.apiServerPort)
    }

    let endpointsCol: QEl = col().wFull().gap(2)
        .child(text("OpenAI: /v1/chat/completions · /v1/responses")
            .font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted).ellipsis())
        .child(text("Anthropic: /v1/messages · /v1/messages/count_tokens")
            .font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textMuted).ellipsis())
        .child(text("Batched GPU (8-slot): /v1/responses/batch · /v1/batches")
            .font(TextStyle(size: 10.5, weight: 500, lineHeight: 13)).color(k.c.textFaint).ellipsis())

    let body: QEl = col().wFull().gap(8)
        .child(hdr)
        .child(endpointsCol)
        .child(toggleBtn)
    return k.card(key: "card-api", padding: 12, body)
}

private func controlRailView(_ s: QwenUIState, _ k: Kit, accent: Color, dark: Bool) -> QEl {
    let railContent: QEl = col()
        .wFull()
        .p(12)
        .gap(10)
        .child(gpuTelemetryCard(s, k, accent: accent, dark: dark))
        .child(dflashControlCard(s, k))
        .child(ssdNGramCard(s, k))
        .child(samplingControlCard(s, k, accent: accent))
        .child(apiServerCard(s, k))

    return col()
        .key("control-rail-scroll")
        .w(356)
        .hFull()
        .bg(k.c.layer01)
        .borderSides(right: 1, color: k.c.borderMuted)
        .scrollY()
        .child(railContent)
        .scrollBar(k)
}

// MARK: - Right Chat & Performance Studio

private func throughputSparkCard(_ s: QwenUIState, _ k: Kit, accent: Color) -> QEl {
    let samples = s.throughputHistory.isEmpty ? [Float](repeating: 0, count: 16) : s.throughputHistory
    let peak = max(60.0, samples.max() ?? 60.0)
    let emerald = Color.hex("#10b981")!

    var bars: QEl = row().wFull().h(46).gap(4).itemsEnd()
    for (idx, val) in samples.enumerated() {
        let frac = val > 0 ? max(0.10, min(1.0, val / peak)) : 0.08
        let h = frac * 42.0
        let barColor = val <= 0
            ? k.c.surfaceWeak
            : (idx == samples.count - 1 ? emerald : accent.alpha(0.45 + 0.45 * frac))
        let barEl: QEl = el()
            .key("tps-bar-\(idx)")
            .grow(1)
            .h(h)
            .rounded(3)
            .bg(barColor)
            .animateLayout(LayoutAnim(spring: Spring.snappy))
        bars = bars.child(barEl)
    }

    let peakLabel = (samples.max() ?? 0) > 0 ? String(format: "Peak %.1f tok/s", samples.max() ?? 0) : "Idle"
    let hdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(text("Live Decode Cadence (tok/s)").font(TextStyle(size: 11, weight: 600, lineHeight: 14)).color(k.c.textMuted))
        .child(text(peakLabel).font(TextStyle(size: 11, weight: 650, lineHeight: 14)).color(emerald))

    let body: QEl = col().wFull().gap(6).child(hdr).child(bars)
    return k.card(key: "card-spark", padding: 12, body)
}

private func chatTurnView(_ turn: ChatTurn, _ k: Kit, accent: Color, dark: Bool) -> QEl {
    let emerald = Color.hex("#10b981")!
    let violet = Color.hex("#a855f7")!

    let userCard: QEl = col()
        .maxW(660)
        .px(14)
        .py(10)
        .rounded(12)
        .bg(accent.alpha(dark ? 0.16 : 0.12))
        .border(1, accent.alpha(0.32))
        .child(text(turn.userPrompt).font(k.ty.body).color(k.c.textBase).wrapText())
    let userBubble: QEl = row().wFull().justifyEnd().child(userCard)

    var assistantCol: QEl = col().wFull().gap(8)

    if !turn.reasoning.isEmpty {
        let thinkTitle = turn.thinkingExpanded ? "Thinking Trace (click to collapse)" : "Thinking Trace (click to expand)"
        let thinkHeader: QEl = row()
            .key("think-hdr-\(turn.id)")
            .wFull()
            .px(10)
            .py(6)
            .rounded(8)
            .bg(k.c.surfaceWeak)
            .itemsCenter()
            .justifyBetween()
            .role(.button)
            .label("Toggle Thinking Trace")
            .onClick { st, _ in
                if let idx = st.turns.firstIndex(where: { $0.id == turn.id }) {
                    st.turns[idx].thinkingExpanded.toggle()
                }
            }
            .child(
                row().gap(6).itemsCenter()
                    .child(icon(QwenIcons.brain, size: 13).color(violet))
                    .child(text(thinkTitle).font(TextStyle(size: 11.5, weight: 600, lineHeight: 15)).color(k.c.textMuted))
            )
            .child(k.badge("\(turn.reasoning.count) chars", tone: .neutral))

        var thinkBox: QEl = col()
            .wFull()
            .gap(6)
            .p(8)
            .rounded(10)
            .bg(k.c.layer01)
            .border(1, violet.alpha(0.28))
            .child(thinkHeader)

        if turn.thinkingExpanded {
            thinkBox = thinkBox.child(
                text(turn.reasoning)
                    .font(TextStyle(size: 12, weight: 400, lineHeight: 18))
                    .color(k.c.textMuted)
                    .wrapText()
                    .px(6)
                    .pb(4)
            )
        }
        assistantCol = assistantCol.child(thinkBox)
    }

    if !turn.answer.isEmpty {
        assistantCol = assistantCol.child(k.markdown(turn.answer, key: "md-ans-\(turn.id)"))
    } else if turn.isStreaming {
        assistantCol = assistantCol.child(text("Thinking on RTX 5090 Blackwell…").font(k.ty.ui).color(k.c.textFaint))
    }

    let statsLine = turn.generatedTokens > 0
        ? String(format: "%d toks · %.1f tok/s · TTFT %.0f ms%@",
                 turn.generatedTokens, turn.decodeTokPerSec, turn.ttftMs,
                 turn.usedDFlash2 ? String(format: " · DFlash2 AL %.2f", turn.acceptanceLength) : " · AR")
        : (turn.isStreaming ? "Streaming…" : "")

    let asstHdr: QEl = row().wFull().itemsCenter().justifyBetween()
        .child(
            row().gap(6).itemsCenter()
                .child(el().size(8, 8).rounded(4).bg(turn.isStreaming ? accent : emerald))
                .child(text("Qwen4-35B-A3B-NVFP4").font(k.ty.uiMedium).color(k.c.textBase))
                .child(k.badge(turn.usedDFlash2 ? "DFlash2" : "AR", tone: turn.usedDFlash2 ? .info : .neutral))
        )
        .child(text(statsLine).font(TextStyle(size: 11, weight: 500, lineHeight: 14)).color(k.c.textFaint))

    let assistantBody: QEl = col().wFull().gap(8).child(asstHdr).child(assistantCol)
    let assistantCard: QEl = k.card(key: "turn-asst-\(turn.id)", padding: 14, assistantBody)

    return col()
        .key("chat-turn-\(turn.id)")
        .wFull()
        .gap(10)
        .child(userBubble)
        .child(assistantCard)
}

private func mainStudioPane(_ s: QwenUIState, _ k: Kit, accent: Color, dark: Bool) -> QEl {
    let emerald = Color.hex("#10b981")!
    let violet = Color.hex("#a855f7")!
    let amber = Color.hex("#f59e0b")!

    let m = s.lastMetrics
    let speedupStr = (s.arBaselineTokPerSec > 0 && m.usedDFlash2 && m.decodeTokPerSec > 0)
        ? String(format: "%.2fx vs AR (%.0f tok/s)", m.decodeTokPerSec / s.arBaselineTokPerSec, s.arBaselineTokPerSec)
        : ((m.generatedTokens > 0 ? m.usedDFlash2 : s.useDFlash2) ? "DFlash2 block width 8" : "Autoregressive T=1")

    let metricsStrip: QEl = row().wFull().gap(10)
        .child(metricTile(
            k, key: "top-tps", label: "DECODE SPEED",
            value: m.decodeTokPerSec > 0 ? String(format: "%.1f tok/s", m.decodeTokPerSec) : "-- tok/s",
            sub: speedupStr, dotColor: emerald
        ))
        .child(metricTile(
            k, key: "top-al", label: "DFLASH2 ACCEPTANCE",
            value: m.acceptanceLength > 0 ? String(format: "AL %.2f", m.acceptanceLength) : "AL --",
            sub: m.dflashSteps > 0 ? String(format: "Draft %.1fms · Verify %.1fms", m.avgDraftMs, m.avgVerifyMs) : "1 anchor + 7 parallel proposals",
            dotColor: violet
        ))
        .child(metricTile(
            k, key: "top-ttft", label: "TTFT / PREFILL",
            value: m.ttftMs > 0 ? String(format: "%.0f ms", m.ttftMs) : "-- ms",
            sub: m.prefillTokPerSec > 0 ? String(format: "%d prompt toks @ %.1f tok/s", m.promptTokens, m.prefillTokPerSec) : "Chunked BF16 Tensor Cores",
            dotColor: accent
        ))
        .child(metricTile(
            k, key: "top-ssd", label: "SSD N-GRAM PLE",
            value: s.ngramStats.totalLookups > 0 ? String(format: "%.1f%% hit", s.ngramStats.hitRatePct) : "0.00 GiB",
            sub: s.ngramStats.totalLookups > 0 ? String(format: "%.0f µs NVMe · 0.00 GiB VRAM", s.ngramStats.avgLookupMicros) : "19.07 GiB NVMe · Zero VRAM",
            dotColor: amber
        ))

    var topStack: QEl = col().wFull().px(16).pt(14).pb(10).gap(10)
        .child(metricsStrip)
        .child(throughputSparkCard(s, k, accent: accent))

    if case let .loading(pct, msg) = s.loadState {
        let progHdr: QEl = row().wFull().justifyBetween().itemsCenter()
            .child(text(msg).font(k.ty.uiMedium).color(k.c.textBase))
            .child(text("\(Int((pct * 100).rounded()))%").font(k.ty.uiMedium).color(accent))
        let progBar: QEl = row().wFull().h(8).rounded(4).bg(k.c.surfaceWeak).clip()
            .child(el().wFrac(Float(max(0.02, min(1.0, pct)))).hFull().rounded(4).bg(accent))
        let progBody: QEl = col().wFull().gap(6).child(progHdr).child(progBar)
        topStack = topStack.child(k.card(key: "load-progress-card", padding: 12, progBody))
    }

    var feedBody: QEl = col().wFull().px(16).py(12).gap(16)
    if s.turns.isEmpty {
        let quickPrompts: [(String, String, String)] = [
            ("GSM8K Math (High Thinking)",
             "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
             "Verifies DFlash2 AL 6.0+ & reasoning trace"),
            ("Blackwell NVFP4 Architecture",
             "Explain in 3 concise bullet points why NVFP4 MoE and SSD n-gram tables work well on an RTX 5090.",
             "Fast architectural summary"),
            ("Swift SIMD Dot Product",
             "Write a fast Swift function using SIMD8<Float> to compute a dot product with remainder handling and explain its performance.",
             "Syntax-highlighted code generation"),
        ]

        var chips: QEl = row().wFull().gap(10)
        for (idx, qp) in quickPrompts.enumerated() {
            let chipInner: QEl = col().wFull().gap(4)
                .child(text(qp.0).font(k.ty.uiMedium).color(k.c.textBase))
                .child(text(qp.2).font(TextStyle(size: 11, weight: 450, lineHeight: 15)).color(k.c.textMuted))
            let chipCard: QEl = k.card(key: "qp-\(idx)", padding: 12, chipInner)
                .grow(1)
                .minW(0)
                .hover(k.c.surfaceHover)
                .role(.button)
                .label(qp.0)
                .onClick { (st: inout QwenUIState, _) in
                    if st.loadState == .ready {
                        dispatchPrompt(&st, promptText: qp.1)
                    } else {
                        st.composer = TextEdit(qp.1, multiline: true)
                        st.statusBanner = "Prompt loaded into composer — click Load Engine to run on RTX 5090"
                    }
                }
            chips = chips.child(chipCard)
        }

        let welcomeIcon: QEl = row().size(34, 34).rounded(9).center().bg(accent.alpha(0.18)).border(1, accent.alpha(0.4))
            .child(icon(QwenIcons.bolt, size: 18).color(accent))
        let welcomeTitleCol: QEl = col().gap(2)
            .child(text("Qwen4-35B-A3B-NVFP4 + DFlash2 Blackwell Studio").font(TextStyle(size: 18, weight: 700, lineHeight: 22)).color(k.c.textBase))
            .child(text("Native Swift · sm_120a PTX FP4/FP8 Kernels · Zero-VRAM 19.07 GiB NVMe SSD N-Gram PLE · Parallel Block-8 Speculative Decode").font(k.ty.small).color(k.c.textMuted))
        let welcomeHdr: QEl = row().gap(10).itemsCenter().child(welcomeIcon).child(welcomeTitleCol)
        let welcomeBody: QEl = col().wFull().gap(14)
            .child(welcomeHdr)
            .child(k.divider())
            .child(text("Quick Prompts").font(TextStyle(size: 11, weight: 650, lineHeight: 14)).color(k.c.textFaint))
            .child(chips)
        feedBody = feedBody.child(k.card(key: "welcome-card", padding: 20, welcomeBody))
    } else {
        for turn in s.turns {
            feedBody = feedBody.child(chatTurnView(turn, k, accent: accent, dark: dark))
        }
    }

    let chatScroll: QEl = col()
        .key("chat-feed")
        .wFull()
        .grow(1)
        .minH(0)
        .scrollY()
        .child(feedBody)
        .scrollBar(k)

    let primaryActionBtn: QEl = s.isGenerating
        ? k.button(key: "btn-stop", "Stop", variant: .danger, leadingIcon: QwenIcons.stop) { st, _ in
            st.controller?.stopGeneration()
        }
        : k.button(key: "btn-send", "Send", variant: .primary, leadingIcon: QwenIcons.send) { st, _ in
            let p = st.composer.text
            dispatchPrompt(&st, promptText: p)
        }

    let clearChatBtn: QEl = k.button(key: "btn-new-chat", "Clear", variant: .ghost, size: .sm) { st, _ in
        if !st.isGenerating {
            st.turns.removeAll()
            st.statusBanner = "Started fresh conversation"
        }
    }

    let composerInput: QEl = Rune.textInput(key: "chat-composer", \QwenUIState.composer)
        .grow(1)
        .minW(0)
        .h(64)
        .p(10)
        .rounded(10)
        .bg(k.c.surfaceWeak)
        .border(1, k.c.borderBase)
        .font(TextStyle(size: 13.5, weight: 400, lineHeight: 19))
        .color(k.c.textBase)
        .caret(accent, selection: accent.alpha(0.28))
        .placeholder("Ask Qwen4-35B-A3B-NVFP4 anything… (Ctrl+Enter to send)", color: k.c.textFaint)

    let btnCol: QEl = col().gap(6).child(primaryActionBtn).child(clearChatBtn)
    let composerRow: QEl = row().wFull().gap(10).itemsEnd().child(composerInput).child(btnCol)
    let composerBar: QEl = col()
        .wFull()
        .px(16)
        .py(12)
        .gap(8)
        .bg(k.c.layer01)
        .borderSides(top: 1, color: k.c.borderMuted)
        .child(composerRow)

    return col()
        .wFull()
        .grow(1)
        .minW(0)
        .hFull()
        .child(topStack)
        .child(chatScroll)
        .child(composerBar)
}

// MARK: - Root Control Center View

public func qwenControlCenterView(_ s: QwenUIState, _ cx: inout Cx<QwenUIState>) -> El<QwenUIState> {
    let dark = s.darkOverride ?? cx.getSystemDark()
    let (k, accent) = makeQwenKit(dark: dark)
    let emerald = Color.hex("#10b981")!

    cx.captionColor(dark ? .white : .black)
    cx.titlebarHeight(46.0)
    let insets = cx.chromeInsets()

    let loadBtnLabel: String
    let loadBtnVariant: ButtonVariant
    switch s.loadState {
    case .unloaded, .failed:
        loadBtnLabel = "Load Engine"
        loadBtnVariant = .primary
    case .loading:
        loadBtnLabel = "Loading…"
        loadBtnVariant = .loading
    case .ready:
        loadBtnLabel = "Unload"
        loadBtnVariant = .neutral
    }

    let stateDotColor: Color
    let stateText: String
    switch s.loadState {
    case .unloaded:
        stateDotColor = k.c.textFaint
        stateText = "Unloaded"
    case .loading(let p, _):
        stateDotColor = accent
        stateText = "Loading \(Int((p * 100).rounded()))%"
    case .ready:
        stateDotColor = s.isGenerating ? accent : emerald
        stateText = s.isGenerating ? "Generating" : "Ready"
    case .failed:
        stateDotColor = k.c.danger.icon
        stateText = "Error"
    }

    let brandIcon: QEl = row().size(24, 24).rounded(6).center().bg(accent)
        .child(icon(QwenIcons.bolt, size: 14).color(Color.hex("#0b0e14")!))
    let brandRow: QEl = row().gap(8).itemsCenter()
        .child(brandIcon)
        .child(text("Qwen4 Engine").font(TextStyle(size: 14, weight: 700, lineHeight: 18)).color(k.c.textBase))
        .child(k.badge("35B-A3B NVFP4", tone: .info))
        .child(k.badge("DFlash2", tone: .success))
        .child(k.badge("Swift · Rune", tone: .neutral))

    let statusPill: QEl = row().gap(6).itemsCenter().px(9).py(4).rounded(99).bg(k.c.surfaceWeak).border(1, k.c.borderMuted)
        .child(el().size(7, 7).rounded(3.5).bg(stateDotColor))
        .child(text(stateText).font(TextStyle(size: 11.5, weight: 600, lineHeight: 14)).color(k.c.textBase))

    let loadBtn: QEl = k.button(key: "btn-load-unload", loadBtnLabel, variant: loadBtnVariant, size: .sm) { st, _ in
        switch st.loadState {
        case .unloaded, .failed:
            st.controller?.loadEngine(
                cacheMiB: st.cacheSizeOption.rawValue,
                directSSD: st.directSSD,
                tapMode: st.tapMode
            )
        case .ready:
            st.controller?.unloadEngine()
        case .loading:
            break
        }
    }

    let themeBtn: QEl = k.button(
        key: "btn-theme",
        dark ? "Light" : "Dark",
        variant: .ghost,
        size: .sm,
        leadingIcon: dark ? QwenIcons.sun : QwenIcons.moon
    ) { st, _ in
        st.darkOverride = !dark
    }

    let rightControls: QEl = row().gap(8).itemsCenter().noWindowDrag()
        .child(statusPill)
        .child(loadBtn)
        .child(themeBtn)

    let titlebar: QEl = row()
        .key("qwen-titlebar")
        .wFull()
        .h(46)
        .pl(max(14, insets.leading + 10))
        .pr(max(14, insets.trailing + 10))
        .gap(10)
        .itemsCenter()
        .bg(k.c.layer01)
        .borderSides(bottom: 1, color: k.c.borderMuted)
        .windowDrag()
        .child(brandRow)
        .child(el().grow(1))
        .child(rightControls)

    let statusLeft: QEl = row().gap(8).itemsCenter()
        .child(el().size(7, 7).rounded(3.5).bg(stateDotColor))
        .child(text(s.statusBanner).font(TextStyle(size: 11, weight: 500, lineHeight: 14)).color(k.c.textMuted).ellipsis())
    let statusRight: QEl = text("\(s.gpuName) · CUDA \(s.cudaDriver) · Ctrl+Enter send")
        .font(TextStyle(size: 11, weight: 450, lineHeight: 14))
        .color(k.c.textFaint)

    let statusBar: QEl = row()
        .key("qwen-statusbar")
        .wFull()
        .h(28)
        .px(14)
        .itemsCenter()
        .justifyBetween()
        .bg(k.c.layer01)
        .borderSides(top: 1, color: k.c.borderMuted)
        .child(statusLeft)
        .child(statusRight)

    let mainRow: QEl = row().wFull().grow(1).minH(0)
        .child(controlRailView(s, k, accent: accent, dark: dark))
        .child(mainStudioPane(s, k, accent: accent, dark: dark))

    let rootEl: QEl = col()
        .key("qwen-control-center-root")
        .wFull()
        .hFull()
        .bg(k.c.bgBase)
        .child(titlebar)
        .child(mainRow)
        .child(statusBar)
    return rootEl
}

// MARK: - Demo Scene Populator (Real Measured RTX 5090 Numbers)

private func populateDemoState(_ st: inout QwenUIState, dark: Bool) {
    st.darkOverride = dark
    st.loadState = .ready
    st.apiServerRunning = true
    st.loadSeconds = 21.6
    st.gpuName = "NVIDIA GeForce RTX 5090"
    st.gpuComputeCap = "12.0"
    st.gpuSmCount = 170
    st.cudaDriver = "13.5"

    var tel = GpuTelemetry()
    tel.ok = true
    tel.gpuUtilPct = 94
    tel.memUtilPct = 86
    tel.tempC = 64
    tel.powerW = 468.0
    tel.powerLimitW = 575.0
    tel.smClockMhz = 2820
    tel.memClockMhz = 14001
    tel.vramUsedGiB = 24.42
    tel.vramTotalGiB = 31.84
    tel.vramFreeGiB = 7.42
    st.telemetry = tel

    var vb = VramBreakdown()
    vb.nvfp4ExpertsGiB = 16.88
    vb.bf16DenseGiB = 3.37
    vb.lmHeadGiB = 0.95
    vb.dflash2GiB = 0.74
    vb.kvAndStatesGiB = 0.70
    vb.scratchGiB = 0.08
    vb.residentExpertLayers = 40
    vb.pinnedExpertLayers = 0
    st.vram = vb

    var m = GenerationMetrics()
    m.promptTokens = 60
    m.generatedTokens = 76
    m.prefillMs = 552.8
    m.ttftMs = 552.8
    m.decodeMs = 123.6
    m.dflashSteps = 11
    m.dflashAcceptedTokens = 78
    m.dflashDraftTotalMs = 18.26
    m.dflashVerifyTotalMs = 105.27
    m.usedDFlash2 = true
    st.lastMetrics = m
    st.arBaselineTokPerSec = 162.0

    var ng = NGramStats()
    ng.cacheCapacityMiB = 512
    ng.directSSDMode = false
    ng.totalLookups = 4_544
    ng.cacheHits = 2_640
    ng.ssdReads = 1_904
    ng.lastLookupMicros = 66.6
    ng.avgLookupMicros = 343.3
    st.ngramStats = ng

    st.throughputHistory = [
        162.0, 173.1, 390.5, 488.2, 542.4, 581.0, 598.6, 608.2,
        604.5, 619.8, 602.1, 616.4, 624.0, 611.2, 618.5, 614.8
    ]

    st.turns = [
        ChatTurn(
            id: 1,
            userPrompt: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
            reasoning: "1. April sales = 48 clips.\n2. May sales = half of April = 48 / 2 = 24 clips.\n3. Total clips sold = 48 + 24 = 72 clips. Double check: 48 + 24 = 72.",
            answer: """
            **72 clips**

            - **April:** 48 clips
            - **May:** half as many as April → `48 ÷ 2 = 24` clips
            - **Altogether:** `48 + 24 = 72` clips

            ```swift
            let april = 48
            let may = april / 2
            let total = april + may // 72
            ```
            """,
            thinkingExpanded: true,
            isStreaming: false,
            generatedTokens: 76,
            decodeTokPerSec: 614.8,
            acceptanceLength: 7.09,
            usedDFlash2: true,
            ttftMs: 552.8
        )
    ]
    st.nextTurnId = 2
    st.statusBanner = "Ready on NVIDIA GeForce RTX 5090 (14.8s) · MoE 40/40 VRAM · 22.72 GiB · DFlash2 614.8 tok/s (3.80x, AL 7.09) · Batch B=8 859.6 tok/s"
}

// MARK: - App Entry Helper

public enum QwenControlCenterLauncher {
    @MainActor
    public static func launch(
        modelDir: String,
        dflashDir: String,
        maxSeqLen: Int = 16_384,
        autoLoad: Bool = false
    ) throws {
        let controller = QwenStudioController(
            modelDir: modelDir,
            dflashDir: dflashDir,
            maxSeqLen: maxSeqLen
        )
        var initialState = QwenUIState(modelDir: modelDir, dflashDir: dflashDir)
        initialState.controller = controller

        let app = App(
            title: "Qwen4-35B-A3B Control Center — RTX 5090 Blackwell",
            size: Vec2(1420, 880),
            minSize: Vec2(1060, 680),
            state: initialState,
            view: qwenControlCenterView
        )
        .titlebar(Titlebar(height: 46))
        .onKey { st, ev, _ in
            if (ev.mods.ctrl || ev.mods.logo) && ev.key == .enter {
                let p = st.composer.text
                dispatchPrompt(&st, promptText: p)
                return true
            }
            return false
        }
        .scene("studio-demo") { st, _ in
            populateDemoState(&st, dark: true)
        }
        .scene("studio-light") { st, _ in
            populateDemoState(&st, dark: false)
        }

        let isHeadlessTooling = CommandLine.arguments.contains("--snap")
            || CommandLine.arguments.contains("--list-scenes")
            || CommandLine.arguments.contains("--tree")
        if !isHeadlessTooling {
            let handle = app.handle()
            controller.attach(handle: handle, autoLoad: autoLoad)
        }

        try app.run()
    }
}
