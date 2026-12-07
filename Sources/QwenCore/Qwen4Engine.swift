import Foundation
import Dispatch
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenCUDA
import QwenTokenizer
import QwenNGram

public struct GenerationConfig: Sendable, Codable {
    public var maxNewTokens: Int = 1024
    public var temperature: Float = 0.0
    public var topP: Float = 0.95
    public var topK: Int = 20
    public var minP: Float = 0.0
    public var presencePenalty: Float = 0.0
    public var repetitionPenalty: Float = 1.0
    public var reasoningEffort: ReasoningEffort = .high
    public var preserveThinking: Bool = true
    public var useDFlash2: Bool = true
    public var sparseAttentionBudget: Int = 2048
    public var seed: UInt64 = 42
    public var stopSequences: [String] = []

    public init() {}

    public static func recommendedThinking() -> GenerationConfig {
        var c = GenerationConfig()
        c.temperature = 1.0
        c.topP = 0.95
        c.topK = 20
        c.presencePenalty = 0.0
        c.reasoningEffort = .high
        return c
    }

    public static func recommendedFast() -> GenerationConfig {
        var c = GenerationConfig()
        c.temperature = 0.7
        c.topP = 0.80
        c.topK = 20
        c.presencePenalty = 1.5
        c.reasoningEffort = .off
        return c
    }
}

public enum DFlashTapMode: String, CaseIterable, Sendable, CustomStringConvertible {
    case streamMean = "stream_mean"
    case nextAttnMixed = "next_attn_mixed"
    case currAttnMixed = "curr_attn_mixed"
    case mlpMixed = "mlp_mixed"
    case finalHcMixed = "final_hc_mixed"

    public var description: String { rawValue }
}

public struct GenerationMetrics: Sendable {
    public internal(set) var decodeWork = DecodeWork()
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var prefillMs: Double = 0
    public var decodeMs: Double = 0
    public var ttftMs: Double = 0
    public var dflashSteps: Int = 0
    public var dflashAcceptedTokens: Int = 0
    public var dflashDraftTotalMs: Double = 0
    public var dflashVerifyTotalMs: Double = 0
    public var usedDFlash2: Bool = false
    public var stopReason: String = "stop" // "stop", "length", "stop_sequence", "cancelled"
    public var matchedStopSequence: String? = nil
    public var cachedPromptTokens: Int = 0
    public var prefixRestoreMs: Double = 0

    public var prefillTokPerSec: Double {
        prefillMs > 0 ? Double(promptTokens) * 1000.0 / prefillMs : 0
    }
    public var decodeTokPerSec: Double {
        // Prefill already produced the first token.
        decodeMs > 0 ? Double(max(0, generatedTokens - 1)) * 1000.0 / decodeMs : 0
    }
    public var acceptanceLength: Double {
        dflashSteps > 0 ? Double(dflashAcceptedTokens) / Double(dflashSteps) : 0
    }
    public var avgDraftMs: Double {
        let drafts = decodeWork.modelDrafts
        return drafts > 0 ? dflashDraftTotalMs / Double(drafts) : 0
    }
    public var avgVerifyMs: Double {
        dflashSteps > 0 ? dflashVerifyTotalMs / Double(dflashSteps) : 0
    }

    public init() {}
}

public struct TokenEvent: Sendable {
    public let tokenId: Int32
    public let reasoningDelta: String
    public let answerDelta: String
    public let metrics: GenerationMetrics
    public let ngramStats: NGramStats
}

public struct BatchGenerationRequest: Sendable {
    public let id: String
    public let messages: [ChatMessage]
    public let config: GenerationConfig

    public init(id: String, messages: [ChatMessage], config: GenerationConfig) {
        self.id = id
        self.messages = messages
        self.config = config
    }
}

public struct BatchGenerationResult: Sendable {
    public let id: String
    public let reasoning: String
    public let answer: String
    public let metrics: GenerationMetrics
}

public struct BatchGenerationMetrics: Sendable {
    public internal(set) var decodeWork = DecodeWork()
    public let batchSize: Int
    public let totalPromptTokens: Int
    public let totalGeneratedTokens: Int
    public let totalWallMs: Double
    public let prefillWallMs: Double
    public let decodeWallMs: Double

    public var aggregateDecodeTokPerSec: Double {
        decodeWallMs > 0 ? Double(decodeWork.outputTokens) * 1000.0 / decodeWallMs : 0
    }
    public var aggregateTotalTokPerSec: Double {
        totalWallMs > 0 ? Double(totalGeneratedTokens) * 1000.0 / totalWallMs : 0
    }
}

/// Complete End-to-End Blackwell RTX 5090 Inference Engine for
/// `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` + Zero-VRAM SSD N-Gram PLE.
public final class Qwen4Engine: @unchecked Sendable {
    public let device: CudaDevice
    public let stream: CudaStream
    public let cublas: CublasHandle
    public let kernels: BlackwellKernels
    public let tokenizer: Qwen4Tokenizer
    public let chatEncoder = Qwen4ChatEncoder()
    public let ngram: SSDNGramStore
    public let weights: Qwen4Weights
    public let dflash: DFlash2Model?
    public let state: Qwen4State
    public let vramBreakdown: VramBreakdown

    public var decodeWeightBytes: Int {
        let original = Int(weights.vramBytesDense + weights.vramBytesLmHead)
        return weights.decodeMatrices.reduce(original) { $0 - $1.byteCount + kernels.decodeBytesRead($1) }
    }

    public var tapMode: DFlashTapMode = .nextAttnMixed

    private struct ForwardGraphKey: Hashable {
        let t: Int
        let verifyMode: Bool
        let captureAux: Bool
        let logitsRows: Int
        let tapMode: DFlashTapMode
        let fuseArgmax: Bool
        let sparseBudget: Int
    }
    private var forwardGraphs: [ForwardGraphKey: CudaGraphExec] = [:]
    private var firstLayerGraphs: [ForwardGraphKey: CudaGraphExec] = [:]
    internal var batchFirstLayerGraphs: [Int: CudaGraphExec] = [:]
    internal struct BatchGraphKey: Hashable {
        let b: Int
        let allGreedy: Bool
    }
    internal var batchForwardGraphs: [BatchGraphKey: CudaGraphExec] = [:]
    internal var slotPool: [SequenceSlotState] = []
    public let maxBatchSlots: Int = 8
    public let prefixCache: PrefixStateCache
    public var enablePrefixCache: Bool = true

    public func clearPrefixCache() {
        execLock.lock()
        prefixCache.clear()
        execLock.unlock()
    }

    public func snapshotPrefixCacheStats() -> PrefixCacheStats {
        execLock.lock()
        let s = prefixCache.snapshotStats()
        execLock.unlock()
        return s
    }

    /// Finds the clean turn boundary right before the final user turn (for system/tool/history prefix caching).
    internal func findSharedPrefixBoundary(in tokens: [Int32]) -> Int? {
        let imStart = tokenizer.imStartTokenId
        // Find all `<|im_start|>` positions; the last one is `<|im_start|>assistant`, the second-to-last is the final user turn!
        var starts: [Int] = []
        for i in 0..<tokens.count where tokens[i] == imStart {
            starts.append(i)
        }
        guard starts.count >= 3 else { return nil }
        let boundary = starts[starts.count - 2]
        if boundary >= prefixCache.minPrefixTokens && boundary + 4 <= tokens.count {
            return boundary
        }
        return nil
    }

    internal let execLock = NSLock()
    private let cancelLock = NSLock()
    private var cancelRequested: Bool = false

    public init(
        modelDir: String,
        dflashDir: String? = nil,
        maxSeqLen: Int = 32_768,
        ngramCacheMiB: Int? = nil,
        directSSD: Bool = false,
        maxResidentExpertLayers: Int? = nil,
        reserveVramGiB: Double = 2.0,
        autoDownload: Bool = true,
        modelRepoId: String? = nil,
        dflashRepoId: String? = nil,
        downloadCancellation: ModelDownloadCancellation? = nil,
        onDownloadProgress: (@Sendable (ModelDownloadProgress) -> Void)? = nil,
        onProgress: ((Double, String) -> Void)? = nil
    ) throws {
        // Ensure target model (and DFlash2 drafter if requested) are downloaded before allocating GPU memory
        let targetSpec = QwenModelSpec.qwen4NVFP4.withRepo(modelRepoId)
        let dflashSpec = QwenModelSpec.dflash2.withRepo(dflashRepoId)
        let effectiveAutoDownload = autoDownload && QwenModelManager.autoDownloadEnabledByEnv

        final class ProgressBridge: @unchecked Sendable {
            let lock = NSLock()
            let fn: ((Double, String) -> Void)?
            init(_ fn: ((Double, String) -> Void)?) { self.fn = fn }
            func report(_ p: Double, _ msg: String) {
                guard let fn else { return }
                lock.lock()
                fn(p, msg)
                lock.unlock()
            }
        }
        let bridge = ProgressBridge(onProgress)
        let forwardDownload: @Sendable (ModelDownloadProgress) -> Void = { prog in
            if let onDownloadProgress {
                onDownloadProgress(prog)
            } else {
                bridge.report(prog.fraction, prog.summaryLine)
            }
        }

        if !QwenModelManager.isModelComplete(at: modelDir, spec: targetSpec) {
            try QwenModelManager.ensureModel(
                spec: targetSpec,
                directory: modelDir,
                autoDownload: effectiveAutoDownload,
                cancellation: downloadCancellation,
                onProgress: forwardDownload
            )
        }
        if let dfDir = dflashDir, !dfDir.isEmpty,
           !QwenModelManager.isModelComplete(at: dfDir, spec: dflashSpec) {
            if effectiveAutoDownload {
                try QwenModelManager.ensureModel(
                    spec: dflashSpec,
                    directory: dfDir,
                    autoDownload: true,
                    cancellation: downloadCancellation,
                    onProgress: forwardDownload
                )
            }
        }

        onProgress?(0.0, "Initializing Blackwell CUDA driver & kernels...")
        self.device = try CudaDevice(ordinal: 0)
        self.stream = try CudaStream()
        self.cublas = try CublasHandle(stream: stream)
        self.kernels = try BlackwellKernels(device: device)

        // Auto-scale zero-VRAM unified-memory / DDR5 budgets on large-memory Blackwell systems (e.g. RTX/DGX Spark)
        let totalGiB = Double(device.info.totalVramBytes) / (1024.0 * 1024.0 * 1024.0)
        let prefixEntries = totalGiB >= 96.0 ? 32 : (totalGiB >= 48.0 ? 16 : 6)
        let maxPrefixToks = totalGiB >= 48.0 ? min(maxSeqLen, 16_384) : min(maxSeqLen, 8_192)
        self.prefixCache = PrefixStateCache(maxEntries: prefixEntries, minPrefixTokens: 16, maxPrefixTokens: maxPrefixToks)

        let effectiveNgramMiB: Int
        if let explicit = ngramCacheMiB, explicit > 0 {
            effectiveNgramMiB = explicit
        } else if device.info.isUnifiedMemoryBlackwell && totalGiB >= 96.0 {
            effectiveNgramMiB = 4096
        } else if device.info.isUnifiedMemoryBlackwell && totalGiB >= 48.0 {
            effectiveNgramMiB = 2048
        } else {
            effectiveNgramMiB = 512
        }

        onProgress?(0.02, "Loading Qwen4 Tiktoken vocabulary (248,320 tokens)...")
        self.tokenizer = try Qwen4Tokenizer(modelDir: modelDir)

        onProgress?(0.04, "Indexing 19.07 GiB SSD N-gram table (128 FP8 shards, 0 VRAM, \(effectiveNgramMiB) MiB RAM cache)...")
        self.ngram = try SSDNGramStore(
            modelDir: modelDir,
            eosTokenId: Int64(tokenizer.eosTokenId),
            cacheMiB: effectiveNgramMiB,
            directSSD: directSSD
        )

        let hasDFlash = dflashDir.map { FileManager.default.fileExists(atPath: ($0 as NSString).appendingPathComponent("model.safetensors")) } ?? false
        let estKvGiB = Double(maxSeqLen) / 32768.0 * 0.65 + 0.12 + 0.25
        let estExtraGiB = estKvGiB + (hasDFlash ? 0.78 : 0.0)

        self.weights = try Qwen4Weights(
            modelDir: modelDir,
            stream: stream,
            maxResidentExpertLayers: maxResidentExpertLayers,
            reserveVramGiB: reserveVramGiB,
            plannedExtraVramGiB: estExtraGiB,
            expertScalePacker: device.info.isRTXSparkN1X && ProcessInfo.processInfo.environment["QWEN_PACK_EXPERT_SCALES"] != "0" ? kernels : nil,
            onProgress: onProgress
        )

        var dfModel: DFlash2Model? = nil
        if hasDFlash, let dfDir = dflashDir {
            onProgress?(0.96, "Loading DFlash2 speculative drafter (754 MiB BF16)...")
            dfModel = try DFlash2Model(dflashDir: dfDir, stream: stream)
        }
        self.dflash = dfModel

        onProgress?(0.98, "Allocating hybrid KV / DeltaNet / DFlash2 verify cache...")
        let prefillBatch = totalGiB >= 28.0 ? 512 : 256
        self.state = try Qwen4State(maxSeqLen: maxSeqLen, maxBatch: prefillBatch, stream: stream)
        try self.state.bindDeltaNetReplayWeights(weights: self.weights)

        // Keep the original weights for prefill and for tiles that cannot be
        // compressed exactly. Never evict an expert layer to make room.
        if device.info.isRTXSparkN1X && weights.pinnedExpertLayers == 0
            && ProcessInfo.processInfo.environment["QWEN_PACK_BF16"] != "0" {
            let matrices = weights.decodeMatrices + (dfModel?.decodeMatrices ?? [])
            let cacheBytes = matrices.reduce(0) { $0 + $1.byteCount / 512 * 385 }
            let headroom = max(reserveVramGiB, 4.0) * 1_073_741_824
            if Double(device.memoryInfo().free) > Double(cacheBytes) + headroom {
                onProgress?(0.99, "Packing BF16 weights for lossless Spark decode...")
                do {
                    try kernels.prepareDecodeWeights(matrices, stream: stream)
                } catch CudaError.apiError(_, 2, _) {
                    // CUDA_ERROR_OUT_OF_MEMORY. The optional cache is installed
                    // only after every allocation and the pack pass succeed.
                    onProgress?(0.99, "Using original BF16 weights due to memory pressure.")
                }
            }
        }

        if kernels.decodeCacheBytes > 0 && ProcessInfo.processInfo.environment["QWEN_HEAD_INDEX"] != "0" {
            let bytes = BlackwellKernels.headIndexSize(vocab: weights.config.vocabSize)
            if Double(device.memoryInfo().free) > Double(bytes) + max(reserveVramGiB, 4.0) * 1_073_741_824 {
                do {
                    try kernels.prepareHeadIndex(weights.lmHead, vocab: weights.config.vocabSize, stream: stream)
                } catch CudaError.apiError(_, 2, _) {
                    onProgress?(0.99, "Using the full vocabulary projection due to memory pressure.")
                }
            }
        }

        let gib = 1024.0 * 1024.0 * 1024.0
        var vb = VramBreakdown()
        vb.nvfp4ExpertsGiB = Double(weights.vramBytesExperts) / gib
        vb.bf16DenseGiB = Double(weights.vramBytesDense) / gib
        vb.lmHeadGiB = Double(weights.vramBytesLmHead) / gib
        vb.dflash2GiB = Double(dfModel?.totalWeightBytes ?? 0) / gib
        vb.kvAndStatesGiB = Double(state.kvAndStateBytes) / gib
        vb.scratchGiB = Double(state.scratchBytes) / gib
        vb.decodeCacheGiB = Double(kernels.decodeCacheBytes) / gib
        vb.residentExpertLayers = weights.residentExpertLayers
        vb.pinnedExpertLayers = weights.pinnedExpertLayers
        self.vramBreakdown = vb
        self.slotPool = [SequenceSlotState(aliasing: state, eosTokenId: Int64(tokenizer.eosTokenId))]

        onProgress?(1.0, "Ready on \(device.info.name)!")
    }

    public func requestCancel() {
        cancelLock.lock()
        cancelRequested = true
        cancelLock.unlock()
    }

    internal func isCancelled() -> Bool {
        cancelLock.lock()
        let v = cancelRequested
        cancelLock.unlock()
        return v
    }

    internal func resetCancel() {
        cancelLock.lock()
        cancelRequested = false
        cancelLock.unlock()
    }

    /// Ensures at least `count` independent GPU sequence slots exist (up to `maxBatchSlots`).
    internal func ensureSlotCount(_ count: Int) throws {
        let target = min(maxBatchSlots, max(1, count))
        while slotPool.count < target {
            let slot = try SequenceSlotState(
                maxSeqLen: state.maxSeqLen,
                eosTokenId: Int64(tokenizer.eosTokenId),
                stream: stream
            )
            slotPool.append(slot)
        }
    }

    /// Enqueues a single decoder layer `l` on Slot 0 (with fused Blackwell kernels & CUDA-Graph-safe `posPtr`).
    private func enqueueLayer(
        _ l: Int,
        t: Int,
        posPtr: QwenDevicePtr,
        startPosImm: Int,
        verifyMode: Bool,
        captureAux: Bool,
        sparseGroupBudget: Int
    ) throws {
        let cfg = weights.config
        let hcDim = cfg.hcCount * cfg.hiddenSize
        let lw = weights.layers[l]

        // 2a. Layer 1 PLE (Per-Layer N-gram Embedding from SSD + dilated conv1d)
        // NOTE: `state.pleEmbedDev` is already populated before entering Layer 1 (enables CUDA Graph capture of Layers 1..39!)
        if let ple = lw.ple {
            try kernels.linearBF16(cublas: cublas, w: ple.keyProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleKey.ptr, m: hcDim, k: cfg.hiddenSize, t: t, stream: stream)
            try kernels.linearBF16(cublas: cublas, w: ple.valueProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleVal.ptr, m: cfg.hiddenSize, k: cfg.hiddenSize, t: t, stream: stream)
            try kernels.qwen4Rmsnorm(x: state.pleKey.ptr, w: ple.normKey.ptr, out: state.pleKeyNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
            try kernels.qwen4Rmsnorm(x: state.hyperStates.ptr, w: ple.normQuery.ptr, out: state.pleQueryNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
            try kernels.pleGate(keyNormed: state.pleKeyNorm.ptr, queryNormed: state.pleQueryNorm.ptr, value: state.pleVal.ptr, gatedOut: state.pleGated.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream)
            try kernels.qwen4Rmsnorm(x: state.pleGated.ptr, w: ple.normConv.ptr, out: state.pleGatedNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
            try kernels.causalConv1dSilu(
                x: state.pleGatedNorm.ptr,
                convState: state.pleConvState.ptr,
                convSnaps: verifyMode ? state.pleConvSnaps.ptr : 0,
                weight: ple.conv1d.ptr,
                out: state.pleConvOut.ptr,
                cDim: hcDim, tLen: t, kernelSize: cfg.pleConvKernelSize, dilation: cfg.pleConvDilation,
                stream: stream
            )
            try kernels.addInplace(dst: state.pleGated.ptr, src: state.pleConvOut.ptr, count: t * hcDim, stream: stream)
            try kernels.addInplace(dst: state.hyperStates.ptr, src: state.pleGated.ptr, count: t * hcDim, stream: stream)
        }

        // 2b. Fused Attention Hyper-Connection Mix (skipNorm=true for layers >= 2 when fused into prev MoE inject!)
        let skipAttnNorm = (l >= 2) && !(captureAux && tapMode == .finalHcMixed && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36))
        try runHyperConnectionMix(hc: lw.attnHC, t: t, computeInject: true, skipNorm: skipAttnNorm)

        if captureAux {
            if tapMode == .nextAttnMixed {
                let tapIdx: Int? = (l == 20 ? 0 : l == 24 ? 1 : l == 28 ? 2 : l == 32 ? 3 : l == 36 ? 4 : nil)
                if let idx = tapIdx {
                    try kernels.copyAuxTap(src: state.mixedIn.ptr, dstConcat: state.auxHiddenConcat.ptr, hiddenDim: cfg.hiddenSize, numTaps: 5, tapIdx: idx, t: t, stream: stream)
                }
            } else if tapMode == .currAttnMixed {
                let tapIdx: Int? = (l == 19 ? 0 : l == 23 ? 1 : l == 27 ? 2 : l == 31 ? 3 : l == 35 ? 4 : nil)
                if let idx = tapIdx {
                    try kernels.copyAuxTap(src: state.mixedIn.ptr, dstConcat: state.auxHiddenConcat.ptr, hiddenDim: cfg.hiddenSize, numTaps: 5, tapIdx: idx, t: t, stream: stream)
                }
            }
        }

        // 2c. Fused Token Mixer (Gated DeltaNet 4x-SM OR QSA Fused QKVIdx)
        switch lw.mixer {
        case let .linear(gdn):
            let li = state.linearIndexForLayer[l]
            let abDst = verifyMode ? state.gdnVerifyAB[li].ptr : state.gdnAB.ptr
            let qkvConvDst = verifyMode ? state.gdnVerifyQkv[li].ptr : state.gdnQkvConv.ptr
            try kernels.deltaNetInputs(
                cublas: cublas, wQkvZ: gdn.inProjQkvZ.ptr, wAB: gdn.inProjAB.ptr,
                x: state.mixedIn.ptr, qkvZ: state.gdnQkvZ.ptr, ab: abDst,
                hiddenDim: cfg.hiddenSize, t: t, stream: stream
            )

            try kernels.causalConv1dSiluStrided(
                x: state.gdnQkvZ.ptr,
                convState: state.gdnConvStates[li].ptr,
                convSnaps: verifyMode ? state.gdnConvSnaps[li].ptr : 0,
                weight: gdn.conv1d.ptr,
                out: qkvConvDst,
                cDim: 8192, inStride: 12_288, tLen: t, kernelSize: 4, dilation: 1,
                stream: stream
            )
            try kernels.gatedDeltaNetSplit4Fast(
                qkv: qkvConvDst, ab: abDst,
                aLog: gdn.aLog.ptr, dtBias: gdn.dtBias.ptr,
                state: state.gdnStates[li].ptr,
                readOnlyState: verifyMode,
                oRaw: state.gdnORaw.ptr,
                zBase: state.gdnQkvZ.ptr, zStride: 12_288, zOffset: 8192,
                normW: gdn.norm.ptr, out: state.gdnCoreOut.ptr,
                tLen: t, eps: cfg.rmsNormEps, stream: stream
            )
            try kernels.linearBF16(cublas: cublas, w: gdn.outProj.ptr, x: state.gdnCoreOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: t, stream: stream)

        case let .sparseAttn(qsa):
            let ai = state.attnIndexForLayer[l]
            try kernels.linearBF16(cublas: cublas, w: qsa.inProjQkvIdx.ptr, x: state.mixedIn.ptr, y: state.qsaQkvIdx.ptr, m: 9856, k: cfg.hiddenSize, t: t, stream: stream)

            try kernels.qsaPrepQGateRopeV2(
                qgIn: state.qsaQkvIdx.ptr, qNormW: qsa.qNorm.ptr,
                qOut: state.qsaQ.ptr, gateOut: state.qsaGate.ptr,
                posPtr: posPtr, startPosImm: startPosImm, inStride: 9856,
                t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
            )
            try kernels.qsaPrepKvRopeStoreV2(
                qkvIn: state.qsaQkvIdx.ptr, kNormW: qsa.kNorm.ptr,
                kCache: state.kCaches[ai].ptr, vCache: state.vCaches[ai].ptr,
                posPtr: posPtr, startPosImm: startPosImm, inStride: 9856, kOffset: 8192, vOffset: 8704,
                t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
            )
            try kernels.qsaIndexerPrepV2(
                qkvIn: state.qsaQkvIdx.ptr, qLnW: qsa.idxQLn.ptr, kLnW: qsa.idxKLn.ptr,
                tailK: state.idxTails[ai].ptr,
                tailSnaps: verifyMode ? state.idxTailSnaps[ai].ptr : 0,
                kCompCache: state.idxCompKCaches[ai].ptr, qIdxOut: state.qsaIdxQ.ptr,
                posPtr: posPtr, startPosImm: startPosImm, inStride: 9856, idxOffset: 9216,
                tLen: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
            )

            let maxCompleteGroups = (startPosImm + t) / 4
            let useSparse = maxCompleteGroups > sparseGroupBudget
            if useSparse {
                try kernels.qsaIndexerScoreAndSelect(
                    qIdx: state.qsaIdxQ.ptr, kCompCache: state.idxCompKCaches[ai].ptr,
                    scoresBuf: state.qsaIdxScores.ptr, topkGroupsOut: state.qsaTopkGroups.ptr,
                    posPtr: posPtr, startPos: startPosImm, t: t,
                    maxGroups: posPtr == 0 ? maxCompleteGroups : state.maxGroups,
                    groupBudget: sparseGroupBudget, stream: stream
                )
            }

            try kernels.qsaAttentionGatedV2(
                q: state.qsaQ.ptr, gate: state.qsaGate.ptr,
                kCache: state.kCaches[ai].ptr, vCache: state.vCaches[ai].ptr,
                topkGroups: state.qsaTopkGroups.ptr, out: state.qsaAttnOut.ptr,
                posPtr: posPtr, startPosImm: startPosImm, t: t,
                groupBudget: sparseGroupBudget, useSparse: useSparse, stream: stream
            )
            try kernels.linearBF16(cublas: cublas, w: qsa.oProj.ptr, x: state.qsaAttnOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: t, stream: stream)
        }

        // 2d+2e. Fused Attention HC Residual Injection + Next MLP HC RMSNorm + MLP HC Mix!
        try kernels.hcInjectAddRmsnorm(
            hyperStates: state.hyperStates.ptr, blockOut: state.mixerOut.ptr,
            injectLogits: state.injectLogits.ptr,
            nextNormW: lw.mlpHC.hcNorm.ptr, hcNormedOut: state.hcNormed.ptr,
            hcCount: cfg.hcCount, eps: cfg.rmsNormEps, t: t, stream: stream
        )
        try runHyperConnectionMix(hc: lw.mlpHC, t: t, computeInject: true, skipNorm: true)

        if captureAux && tapMode == .mlpMixed {
            let tapIdx: Int? = (l == 19 ? 0 : l == 23 ? 1 : l == 27 ? 2 : l == 31 ? 3 : l == 35 ? 4 : nil)
            if let idx = tapIdx {
                try kernels.copyAuxTap(src: state.mixedIn.ptr, dstConcat: state.auxHiddenConcat.ptr, hiddenDim: cfg.hiddenSize, numTaps: 5, tapIdx: idx, t: t, stream: stream)
            }
        }

        // 2f. Fused Sparse MoE (1 fused pre-proj + topk8 + shared_down_fast + 8 Routed NVFP4 Experts!)
        let moe = lw.moe
        try kernels.moePreprojFused(
            cublas: cublas,
            wPre: moe.moePreProj.ptr, x: state.mixedIn.ptr,
            routerLogits: state.routerLogits.ptr,
            sharedInter: state.sharedGate.ptr,
            sharedGateLogit: state.sharedGateLogit.ptr,
            gateUpScratch: state.hcMixUp.ptr,
            kDim: cfg.hiddenSize, t: t, stream: stream
        )
        try kernels.routerTopk8(logits: state.routerLogits.ptr, outIds: state.expertIds.ptr, outWeights: state.expertWeights.ptr, t: t, stream: stream)
        try kernels.sharedDownFast(cublas: cublas, wDown: moe.sharedDownProj.ptr, xInter: state.sharedGate.ptr, out: state.sharedOut.ptr, hiddenDim: cfg.hiddenSize, t: t, stream: stream)

        let guFp4Ptr: QwenDevicePtr
        let guScPtr: QwenDevicePtr
        let guGsPtr: QwenDevicePtr
        let dnFp4Ptr: QwenDevicePtr
        let dnScPtr: QwenDevicePtr
        let dnGsPtr: QwenDevicePtr

        switch moe.experts {
        case let .vram(guFp4, guSc, guGs, dnFp4, dnSc, dnGs):
            guFp4Ptr = guFp4.ptr; guScPtr = guSc.ptr; guGsPtr = guGs.ptr
            dnFp4Ptr = dnFp4.ptr; dnScPtr = dnSc.ptr; dnGsPtr = dnGs.ptr

        case let .pinnedHost(guFp4Pin, guScPin, guGs, dnFp4Pin, dnScPin, dnGs):
            let stage = weights.expertStaging!
            let idCount = t * cfg.numExpertsPerTok
            try state.expertIds.copyToHostAsync(stage.hostExpertIds.rawPtr, bytes: idCount * 4, on: stream)
            try stream.synchronize()

            let idPtr = stage.hostExpertIds.typed(Int32.self)
            var seen = [Bool](repeating: false, count: 256)
            var uniqueIds = [Int]()
            uniqueIds.reserveCapacity(min(256, idCount))
            for k in 0..<idCount {
                let e = Int(idPtr[k])
                if e >= 0 && e < 256 && !seen[e] {
                    seen[e] = true
                    uniqueIds.append(e)
                }
            }

            if uniqueIds.count <= 96 {
                let guStride = 1024 * 1024
                let guScStride = 1024 * 128
                let dnStride = 2048 * 256
                let dnScStride = 2048 * 32
                for e in uniqueIds {
                    try stage.gateUpFp4.copyFromHostAsync(guFp4Pin.rawPtr.advanced(by: e * guStride), bytes: guStride, dstOffset: e * guStride, on: stream)
                    try stage.gateUpScales.copyFromHostAsync(guScPin.rawPtr.advanced(by: e * guScStride), bytes: guScStride, dstOffset: e * guScStride, on: stream)
                    try stage.downFp4.copyFromHostAsync(dnFp4Pin.rawPtr.advanced(by: e * dnStride), bytes: dnStride, dstOffset: e * dnStride, on: stream)
                    try stage.downScales.copyFromHostAsync(dnScPin.rawPtr.advanced(by: e * dnScStride), bytes: dnScStride, dstOffset: e * dnScStride, on: stream)
                }
            } else {
                try stage.gateUpFp4.copyFromHostAsync(guFp4Pin.rawPtr, bytes: guFp4Pin.byteCount, on: stream)
                try stage.gateUpScales.copyFromHostAsync(guScPin.rawPtr, bytes: guScPin.byteCount, on: stream)
                try stage.downFp4.copyFromHostAsync(dnFp4Pin.rawPtr, bytes: dnFp4Pin.byteCount, on: stream)
                try stage.downScales.copyFromHostAsync(dnScPin.rawPtr, bytes: dnScPin.byteCount, on: stream)
            }
            guFp4Ptr = stage.gateUpFp4.ptr; guScPtr = stage.gateUpScales.ptr; guGsPtr = guGs.ptr
            dnFp4Ptr = stage.downFp4.ptr; dnScPtr = stage.downScales.ptr; dnGsPtr = dnGs.ptr
        }

        if t >= 2 && t <= 512 && cfg.hiddenSize == 2048 && cfg.moeIntermediateSize == 512 && cfg.numExpertsPerTok == 8 {
            try kernels.moeBuildExpertGroups(
                expertIds: state.expertIds.ptr,
                groupExpert: state.moeGroupExpert.ptr,
                groupCount: state.moeGroupCount.ptr,
                groupPairs: state.moeGroupPairs.ptr,
                totalPairs: t * 8,
                routedExperts: verifyMode ? state.expertCounter(for: moe.scaleLayout) : 0,
                stream: stream
            )
            try kernels.nvfp4MoeGateUpSiluGrouped(
                x: state.mixedIn.ptr,
                groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr,
                gateUpFp4: guFp4Ptr, gateUpScales: guScPtr, gateUpGscale: guGsPtr,
                outInter: state.moeInter.ptr,
                t: t, scaleLayout: moe.scaleLayout, stream: stream
            )
            try kernels.nvfp4MoeDownGrouped(
                inter: state.moeInter.ptr,
                groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr,
                expertWeights: state.expertWeights.ptr,
                downFp4: dnFp4Ptr, downScales: dnScPtr, downGscale: dnGsPtr,
                partialOut: state.moeDownPartial.ptr,
                sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr,
                out: state.moeOut.ptr,
                hiddenDim: cfg.hiddenSize, t: t, scaleLayout: moe.scaleLayout, stream: stream
            )
        } else {
            try kernels.nvfp4MoeGateUpSilu(
                x: state.mixedIn.ptr, expertIds: state.expertIds.ptr,
                gateUpFp4: guFp4Ptr, gateUpScales: guScPtr, gateUpGscale: guGsPtr,
                outInter: state.moeInter.ptr,
                hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: t,
                scaleLayout: moe.scaleLayout, stream: stream
            )
            try kernels.nvfp4MoeDownReduce(
                inter: state.moeInter.ptr, expertIds: state.expertIds.ptr, expertWeights: state.expertWeights.ptr,
                downFp4: dnFp4Ptr, downScales: dnScPtr, downGscale: dnGsPtr,
                sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr,
                out: state.moeOut.ptr,
                hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: t,
                scaleLayout: moe.scaleLayout, stream: stream
            )
        }

        // 2g. Fused MLP HC Residual Injection (+ Next Layer Attn / Final HC RMSNorm for l >= 1!)
        let isFinalHcTap = captureAux && tapMode == .finalHcMixed && (l == 19 || l == 23 || l == 27 || l == 31 || l == 35)
        if l >= 1 && !isFinalHcTap {
            let nextNormW = (l + 1 < cfg.numLayers) ? weights.layers[l + 1].attnHC.hcNorm.ptr : weights.finalHCMixer.hcNorm.ptr
            try kernels.hcInjectAddRmsnorm(
                hyperStates: state.hyperStates.ptr, blockOut: state.moeOut.ptr,
                injectLogits: state.injectLogits.ptr,
                nextNormW: nextNormW, hcNormedOut: state.hcNormed.ptr,
                hcCount: cfg.hcCount, eps: cfg.rmsNormEps, t: t, stream: stream
            )
        } else {
            try kernels.hcInjectAdd(
                hyperStates: state.hyperStates.ptr, blockOut: state.moeOut.ptr,
                injectLogits: state.injectLogits.ptr,
                hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream
            )
        }

        if captureAux {
            let tapIdx: Int? = (l == 19 ? 0 : l == 23 ? 1 : l == 27 ? 2 : l == 31 ? 3 : l == 35 ? 4 : nil)
            if let idx = tapIdx {
                if tapMode == .streamMean {
                    try kernels.hcStreamMean(hyperStates: state.hyperStates.ptr, out: state.tapTmp.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream)
                    try kernels.copyAuxTap(src: state.tapTmp.ptr, dstConcat: state.auxHiddenConcat.ptr, hiddenDim: cfg.hiddenSize, numTaps: 5, tapIdx: idx, t: t, stream: stream)
                } else if tapMode == .finalHcMixed {
                    try runHyperConnectionMix(hc: weights.finalHCMixer, t: t, computeInject: false, skipNorm: false)
                    try kernels.copyAuxTap(src: state.mixedIn.ptr, dstConcat: state.auxHiddenConcat.ptr, hiddenDim: cfg.hiddenSize, numTaps: 5, tapIdx: idx, t: t, stream: stream)
                }
            }
        }
    }

    /// Runs Qwen4's 40-layer forward pass for `tokens` (`1 <= T <= state.maxBatch`).
    /// Automatically uses CUDA Graph replay for Layers 1..39 + Final HC + lm_head (+ optional GPU argmax)
    /// for single-token decode and four- or eight-token verification.
    public func forwardBatch(
        tokens: [Int32],
        startPos: Int,
        verifyMode: Bool,
        captureAux: Bool,
        logitsRows: Int,
        sparseGroupBudget: Int = 512,
        fuseArgmax: Bool = false
    ) throws {
        let t = tokens.count
        precondition(t >= 1 && t <= state.maxBatch)
        let cfg = weights.config

        // 0. Kick off asynchronous Queue-Depth-64 NVMe SSD n-gram prefetch IMMEDIATELY to overlap with Layer 0!
        ngram.startPrefetch(inputIds: tokens, updateContext: !verifyMode)

        // 1. Gather embeddings from pinned DDR5 RAM -> H2D -> broadcast across 4 HC streams
        try state.waitForPrefillUpload()
        try weights.gatherEmbeddingsToDevice(
            tokenIds: tokens,
            hostScratch: state.hostEmbedStage,
            deviceDst: state.tokEmbed,
            stream: stream
        )
        let canUseGraph = weights.pinnedExpertLayers == 0 && (t == 1 || t == 8 || (verifyMode && t == 4))
        let key = ForwardGraphKey(
            t: t, verifyMode: verifyMode, captureAux: captureAux,
            logitsRows: logitsRows, tapMode: tapMode, fuseArgmax: fuseArgmax,
            sparseBudget: (startPos + t) / 4 > sparseGroupBudget ? sparseGroupBudget : 0
        )
        if canUseGraph {
            state.stepPosHost.typed(UInt32.self)[0] = UInt32(startPos)
            try state.stepPosDev.copyFromHostAsync(state.stepPosHost.rawPtr, bytes: 4, on: stream)
        }

        // Layer 0 can run while the SSD request is in flight. Keep it in
        // a separate graph so the CPU can submit it before joining the I/O.
        func enqueueFirstLayer() throws {
            try kernels.broadcastHc(
                src: state.tokEmbed.ptr, dst: state.hyperStates.ptr,
                hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream
            )
            try enqueueLayer(
                0, t: t, posPtr: canUseGraph ? state.stepPosDev.ptr : 0,
                startPosImm: startPos, verifyMode: verifyMode, captureAux: captureAux,
                sparseGroupBudget: sparseGroupBudget
            )
        }
        if canUseGraph, let graph = firstLayerGraphs[key] {
            try graph.launch(on: stream)
        } else {
            try enqueueFirstLayer()
            if canUseGraph {
                firstLayerGraphs[key] = try? CudaGraphExec.capture(on: stream, enqueueFirstLayer)
            }
        }

        // 3. Join overlapped NVMe SSD n-gram prefetch & H2D upload before Layer 1!
        let pleHost = try ngram.waitPrefetch()
        memcpy(state.pleEmbedHost.rawPtr, pleHost.baseAddress!, t * cfg.hiddenSize * 2)
        try state.pleEmbedDev.copyFromHostAsync(state.pleEmbedHost.rawPtr, bytes: t * cfg.hiddenSize * 2, on: stream)
        if logitsRows == 0 { try state.markPrefillUpload(on: stream) }

        func enqueueTail(usePosPtr: Bool) throws {
            let pPtr: QwenDevicePtr = usePosPtr ? state.stepPosDev.ptr : 0
            for l in 1..<cfg.numLayers {
                try enqueueLayer(
                    l, t: t,
                    posPtr: pPtr,
                    startPosImm: startPos,
                    verifyMode: verifyMode,
                    captureAux: captureAux,
                    sparseGroupBudget: sparseGroupBudget
                )
            }
            try runHyperConnectionMix(hc: weights.finalHCMixer, t: t, computeInject: false, skipNorm: true)
            if logitsRows > 0 {
                let startRow = t - logitsRows
                let xOff = state.mixedIn.offset(startRow * cfg.hiddenSize * 2)
                try projectTargetHead(x: xOff, rows: logitsRows, greedy: fuseArgmax)
            }
        }

        if canUseGraph {
            if let graph = forwardGraphs[key] {
                try graph.launch(on: stream)
            } else {
                // Warmup pass (ensures cuBLAS workspaces are initialized), then capture graph for all future steps!
                try enqueueTail(usePosPtr: true)
                try stream.synchronize()
                if let g = try? CudaGraphExec.capture(on: stream, { try enqueueTail(usePosPtr: true) }) {
                    forwardGraphs[key] = g
                }
            }
        } else {
            try enqueueTail(usePosPtr: false)
        }
    }

    /// Score pruning applies only to top-1 requests. Sampling needs every logit.
    internal func projectTargetHead(x: QwenDevicePtr, rows: Int, greedy: Bool) throws {
        let cfg = weights.config
        if greedy {
            try kernels.rankHead(
                cublas: cublas, w: weights.lmHead.ptr, x: x, logits: state.logits.ptr,
                vocab: cfg.vocabSize, hidden: cfg.hiddenSize, t: rows,
                k: 1, ids: state.argmaxOut.ptr, stream: stream
            ) {
                try kernels.argmaxRows(
                    logits: state.logits.ptr, blkMax: state.argmaxBlkMax.ptr,
                    blkIdx: state.argmaxBlkIdx.ptr, outTokens: state.argmaxOut.ptr,
                    rows: rows, vocabSize: cfg.vocabSize, stream: stream
                )
            }
        } else {
            try kernels.linearBF16(
                cublas: cublas, w: weights.lmHead.ptr, x: x, y: state.logits.ptr,
                m: cfg.vocabSize, k: cfg.hiddenSize, t: rows, yIsF32: true, stream: stream
            )
        }
    }

    internal func runHyperConnectionMix(hc: HyperConnectionWeights, t: Int, computeInject: Bool, skipNorm: Bool = false) throws {
        let cfg = weights.config
        let hcDim = cfg.hcCount * cfg.hiddenSize
        if !skipNorm {
            try kernels.qwen4Rmsnorm(
                x: state.hyperStates.ptr, w: hc.hcNorm.ptr, out: state.hcNormed.ptr,
                numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream
            )
        }
        let doInject = computeInject && hc.hasInject
        try kernels.hcMixDownSiluInject(
            cublas: cublas,
            x: state.hcNormed.ptr,
            wStacked: hc.mixDownAndInject.ptr,
            outLow: state.hcMixLow.ptr,
            outInject: doInject ? state.injectLogits.ptr : 0,
            kDim: hcDim, lowrank: cfg.hcLowrank, hasInject: doInject,
            invDiv: 1.0 / Float(cfg.hcCount), t: t, stream: stream
        )
        try kernels.hcMixUpReduce(
            cublas: cublas,
            wUp: hc.mixUp.ptr,
            low: state.hcMixLow.ptr,
            hNorm: state.hcNormed.ptr,
            out: state.mixedIn.ptr,
            mixUpScratch: state.hcMixUp.ptr,
            hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream
        )
    }

    /// Generates a full response for a list of chat messages, streaming `TokenEvent`s as tokens are produced.
    public func generateChat(
        messages: [ChatMessage],
        config: GenerationConfig,
        onToken: (TokenEvent) -> Void
    ) throws -> (reasoning: String, answer: String, metrics: GenerationMetrics) {
        let promptTokens = chatEncoder.renderTokens(
            tokenizer: tokenizer,
            messages: messages,
            reasoningEffort: config.reasoningEffort,
            preserveThinking: config.preserveThinking,
            addGenerationPrompt: true
        )
        return try generateFromTokens(promptTokens: promptTokens, config: config, onToken: onToken)
    }

    public func generateFromTokens(
        promptTokens: [Int32],
        config: GenerationConfig,
        onToken: (TokenEvent) -> Void
    ) throws -> (reasoning: String, answer: String, metrics: GenerationMetrics) {
        execLock.lock()
        defer { execLock.unlock() }
        resetCancel()

        let useDF = config.useDFlash2 && dflash != nil
        let groupBudget = max(16, config.sparseAttentionBudget / 4)

        var metrics = GenerationMetrics()
        metrics.promptTokens = promptTokens.count
        metrics.usedDFlash2 = useDF
        metrics.decodeWork.speculative = useDF

        let tStart = DispatchTime.now().uptimeNanoseconds

        // ---- 0. Automatic Zero-VRAM Pinned-DDR5 Prefix Cache Lookup ----
        var pos = 0
        if enablePrefixCache, let hit = prefixCache.lookup(for: promptTokens, requireDFlashRings: useDF) {
            let tRest0 = DispatchTime.now().uptimeNanoseconds
            try prefixCache.restore(entry: hit, into: slotPool[0], ngram: ngram, dflash: useDF ? dflash : nil, stream: stream)
            state.seqLen = hit.prefixLen
            pos = hit.prefixLen
            metrics.cachedPromptTokens = hit.prefixLen
            metrics.prefixRestoreMs = Double(DispatchTime.now().uptimeNanoseconds &- tRest0) / 1_000_000.0
        } else {
            try state.reset(on: stream)
            ngram.resetSequenceState()
            dflash?.resetCache()
        }

        let sharedBoundary: Int? = enablePrefixCache ? findSharedPrefixBoundary(in: promptTokens) : nil
        var capturedBoundary = false

        // ---- 1. Chunked Prefill (lands cleanly on shared system/history boundary for zero-overhead prefix capture!) ----
        while pos < promptTokens.count {
            if isCancelled() { break }
            var chunkEnd = min(promptTokens.count, pos + state.maxBatch)
            if let b = sharedBoundary, !capturedBoundary, pos < b && b < chunkEnd {
                chunkEnd = b
            }
            let chunk = Array(promptTokens[pos..<chunkEnd])
            let isLast = (chunkEnd == promptTokens.count)

            try forwardBatch(
                tokens: chunk,
                startPos: pos,
                verifyMode: false,
                captureAux: useDF,
                logitsRows: isLast ? 1 : 0,
                sparseGroupBudget: groupBudget
            )
            if useDF, let df = dflash {
                try df.materializeContextKV(
                    auxHiddenConcat: state.auxHiddenConcat.ptr,
                    startPos: pos, count: chunk.count,
                    kernels: kernels, cublas: cublas, stream: stream
                )
            }
            pos = chunkEnd
            state.seqLen = pos

            if let b = sharedBoundary, !capturedBoundary, pos == b {
                capturedBoundary = true
                slotPool[0].seqLen = pos
                try? prefixCache.capture(
                    tokens: Array(promptTokens[0..<pos]),
                    slot: slotPool[0],
                    ngramContext: ngram.saveContext(),
                    dflash: useDF ? dflash : nil,
                    stream: stream
                )
            }
        }

        // Capture full prompt prefix when beneficial (e.g. repeated prompts or short-reply follow-ups)
        if enablePrefixCache && !isCancelled() && promptTokens.count >= prefixCache.minPrefixTokens && promptTokens.count != sharedBoundary {
            slotPool[0].seqLen = state.seqLen
            try? prefixCache.capture(
                tokens: promptTokens,
                slot: slotPool[0],
                ngramContext: ngram.saveContext(),
                dflash: useDF ? dflash : nil,
                stream: stream
            )
        }
        var forwardedTokens = promptTokens

        var rng = SplitMix64Rng(seed: config.seed)
        var seenTokenCounts: [Int32: Int] = [:]
        seenTokenCounts.reserveCapacity(1024)
        for tok in promptTokens { seenTokenCounts[tok, default: 0] += 1 }

        // Sample first token from prefill logits
        if useDF { try state.routedExperts.zero(on: stream) }
        try kernels.resetHeadCounts(on: stream)
        var currentToken = try sampleFromLogitsRow(rowIndex: 0, config: config, seenCounts: seenTokenCounts, rng: &rng)
        let tAfterPrefill = DispatchTime.now().uptimeNanoseconds
        metrics.prefillMs = Double(tAfterPrefill &- tStart) / 1_000_000.0
        metrics.ttftMs = metrics.prefillMs

        var parser = ThinkingStreamParser(reasoningEffort: config.reasoningEffort, thinkEndId: tokenizer.thinkEndId)
        var fullReasoning = ""
        var fullAnswer = ""

        func emitToken(_ tok: Int32) -> Bool {
            if tokenizer.isStopToken(tok) { return false }
            seenTokenCounts[tok, default: 0] += 1
            metrics.generatedTokens += 1
            let now = DispatchTime.now().uptimeNanoseconds
            metrics.decodeMs = Double(now &- tAfterPrefill) / 1_000_000.0
            let (rDelta, aDelta) = parser.push(tokenId: tok, tokenizer: tokenizer)
            fullReasoning += rDelta
            var emitAnswerDelta = aDelta
            var hitStopSeq = false
            if !aDelta.isEmpty {
                fullAnswer += aDelta
                if !config.stopSequences.isEmpty {
                    for stopSeq in config.stopSequences where !stopSeq.isEmpty {
                        if let range = fullAnswer.range(of: stopSeq) {
                            let overflow = fullAnswer.distance(from: range.lowerBound, to: fullAnswer.endIndex)
                            fullAnswer.removeSubrange(range.lowerBound..<fullAnswer.endIndex)
                            if overflow < emitAnswerDelta.count {
                                emitAnswerDelta = String(emitAnswerDelta.dropLast(overflow))
                            } else {
                                emitAnswerDelta = ""
                            }
                            metrics.stopReason = "stop_sequence"
                            metrics.matchedStopSequence = stopSeq
                            hitStopSeq = true
                            break
                        }
                    }
                }
            }
            if !rDelta.isEmpty || !emitAnswerDelta.isEmpty || !hitStopSeq {
                onToken(TokenEvent(
                    tokenId: tok,
                    reasoningDelta: rDelta,
                    answerDelta: emitAnswerDelta,
                    metrics: metrics,
                    ngramStats: ngram.snapshotStats()
                ))
            }
            if hitStopSeq { return false }
            if metrics.generatedTokens >= config.maxNewTokens {
                metrics.stopReason = "length"
                return false
            }
            if isCancelled() {
                metrics.stopReason = "cancelled"
                return false
            }
            return true
        }

        if !emitToken(currentToken) {
            let (rf, af) = parser.flush()
            fullReasoning += rf; fullAnswer += af
            return (fullReasoning, fullAnswer, metrics)
        }

        var ungroupedVerifications = 0
        // ---- 2. Decode Loop ----
        if useDF, let df = dflash {
            // === DFlash2 Parallel Block-Diffusion Speculative Decode (width 8 = 1 anchor + 7 proposals) ===
            let isGreedy = config.temperature <= 1e-5 && config.presencePenalty == 0.0 && config.repetitionPenalty == 1.0

            let adaptive = device.info.isRTXSparkN1X && isGreedy
            let lookupEnabled = adaptive && ProcessInfo.processInfo.environment["QWEN_PROMPT_LOOKUP"] != "0"
            var lookup = PromptLookup()
            // The measured cost of checking eight positions exceeds the four-position
            // pass by more than 10%. Avoid truncating a promising draft on a close call.
            let threshold = Float(ProcessInfo.processInfo.environment["QWEN_DRAFT_GAIN"] ?? "") ?? 0.1
            while metrics.generatedTokens < config.maxNewTokens && !isCancelled() {
                let remaining = min(config.maxNewTokens - metrics.generatedTokens, state.maxSeqLen - state.seqLen - 1)
                if remaining <= 0 { metrics.stopReason = "length"; break }

                // A. Use an earlier continuation only for greedy verification.
                // Sampling needs the drafter's full candidate distributions.
                let reused = lookupEnabled && remaining > 1
                    ? lookup.propose(history: forwardedTokens, anchor: currentToken) : nil
                let draft: DFlash2DraftResult?
                let proposals: [Int32]
                if let reused {
                    draft = nil
                    proposals = reused
                } else if lookupEnabled && remaining == 1 {
                    // Only the bonus token fits. There is no proposal to check.
                    draft = nil
                    proposals = []
                    metrics.decodeWork.targetOnlySteps += 1
                } else {
                    let result = try df.draftBlock(
                        anchorToken: currentToken, anchorPos: state.seqLen,
                        targetWeights: weights, kernels: kernels, cublas: cublas,
                        stream: stream, temperature: isGreedy ? 0.0 : config.temperature, rng: &rng
                    )
                    metrics.dflashDraftTotalMs += result.draftMs
                    draft = result
                    proposals = result.draftTokens
                }

                // A copied span has a complete continuation. For a neural
                // draft, avoid costly extra expert reads on a low-confidence tail.
                let short = adaptive && (draft.map { $0.expectedTailGain < threshold } ?? false)
                let width = min(short ? 4 : DFlash2Model.blockSize, remaining)
                metrics.decodeWork.verifiedPositions += width
                if width == 4 { metrics.decodeWork.shortVerifications += 1 }
                if width == 1 { ungroupedVerifications += 1 }
                let verifyBlock = [currentToken] + proposals.prefix(width - 1)

                let savedNgramCtx = ngram.saveContext()
                let tVer0 = DispatchTime.now().uptimeNanoseconds

                try forwardBatch(
                    tokens: verifyBlock,
                    startPos: state.seqLen,
                    verifyMode: true,
                    captureAux: true,
                    logitsRows: width,
                    sparseGroupBudget: groupBudget,
                    fuseArgmax: isGreedy
                )

                var acceptedProposals = 0
                var nextAnchor: Int32 = tokenizer.eosTokenId

                if isGreedy {
                    try state.argmaxOut.copyToHostAsync(state.hostArgmax.rawPtr, bytes: width * 4, on: stream)
                    try stream.synchronize()

                    let argPtr = state.hostArgmax.typed(UInt32.self)
                    var matchedAll = true
                    for i in 0..<(width - 1) {
                        let targetPred = Int32(argPtr[i])
                        if targetPred == proposals[i] {
                            acceptedProposals += 1
                        } else {
                            nextAnchor = targetPred
                            matchedAll = false
                            break
                        }
                    }
                    if matchedAll {
                        nextAnchor = Int32(argPtr[width - 1])
                    }
                } else {
                    // Only the learned draft supplies a sampling distribution.
                    guard let draft else { preconditionFailure("Missing speculative sampling distribution") }
                    try state.logits.copyToHostAsync(state.hostLogits.rawPtr, bytes: width * weights.config.vocabSize * 4, on: stream)
                    try stream.synchronize()

                    let vocab = weights.config.vocabSize
                    let logitsBase = state.hostLogits.typed(Float.self)
                    var localSeen = seenTokenCounts
                    var matchedAll = true

                    for i in 0..<(width - 1) {
                        let rowPtr = logitsBase.advanced(by: i * vocab)
                        let pTarget = computeTargetDistribution(rowPtr: rowPtr, vocab: vocab, config: config, seenCounts: localSeen)
                        let proposed = proposals[i]

                        // Lookup q(proposed) in candidate set
                        var qVal: Float = 0.0
                        for c in 0..<DFlash2Model.selectorTopK {
                            if draft.candidateIds[i][c] == proposed {
                                qVal = draft.proposalProbs[i][c]
                                break
                            }
                        }
                        let pVal = pTarget[Int(proposed)]
                        let acceptProb = qVal > 0 ? min(1.0, pVal / qVal) : 0.0
                        if rng.nextUniformFloat() < acceptProb {
                            acceptedProposals += 1
                            localSeen[proposed, default: 0] += 1
                        } else {
                            // Resample from normalized max(0, p - q) residual distribution!
                            nextAnchor = sampleResidual(pTarget: pTarget, candIds: draft.candidateIds[i], qProbs: draft.proposalProbs[i], rng: &rng)
                            matchedAll = false
                            break
                        }
                    }
                    if matchedAll {
                        let rowPtr = logitsBase.advanced(by: (width - 1) * vocab)
                        let pTarget = computeTargetDistribution(rowPtr: rowPtr, vocab: vocab, config: config, seenCounts: localSeen)
                        nextAnchor = sampleFromProbs(pTarget, rng: &rng)
                    }
                }

                if reused != nil {
                    metrics.decodeWork.lookupSteps += 1
                    metrics.decodeWork.lookupProposals += width - 1
                    metrics.decodeWork.acceptedFromLookup += acceptedProposals
                    if acceptedProposals < width - 1 { lookup.rejected(at: state.seqLen) }
                }
                // Always advance both the target state and draft context, even
                // on a lookup hit. The next neural draft may follow immediately.
                let committed = acceptedProposals + 1
                try state.commitVerifySnapshotsFused(acceptedCount: committed, kernels: kernels, stream: stream)
                ngram.commitVerifiedContext(savedPrev: savedNgramCtx, blockTokens: verifyBlock, committedCount: committed)
                try df.materializeContextKV(
                    auxHiddenConcat: state.auxHiddenConcat.ptr,
                    startPos: state.seqLen, count: committed,
                    kernels: kernels, cublas: cublas, stream: stream
                )
                // The next draft or verification uses this same ordered stream.

                let tVer1 = DispatchTime.now().uptimeNanoseconds
                metrics.dflashVerifyTotalMs += Double(tVer1 &- tVer0) / 1_000_000.0
                metrics.dflashSteps += 1
                metrics.dflashAcceptedTokens += committed
                metrics.decodeWork.steps = metrics.dflashSteps
                metrics.decodeWork.acceptedProposals += acceptedProposals
                state.seqLen += committed
                forwardedTokens.append(contentsOf: verifyBlock[0..<committed])

                // D. Emit accepted proposals + bonus/resampled token
                var keepGoing = true
                for i in 0..<acceptedProposals {
                    if !emitToken(proposals[i]) {
                        keepGoing = false
                        break
                    }
                }
                if !keepGoing { break }
                if !emitToken(nextAnchor) { break }
                currentToken = nextAnchor
            }
        } else {
            // === Standard Autoregressive Decode (T = 1, CUDA-Graphed!) ===
            let isPureGreedy = config.temperature <= 1e-5 && config.presencePenalty == 0.0 && config.repetitionPenalty == 1.0
            while metrics.generatedTokens < config.maxNewTokens && !isCancelled() {
                if state.seqLen + 1 >= state.maxSeqLen { break }
                try forwardBatch(
                    tokens: [currentToken],
                    startPos: state.seqLen,
                    verifyMode: false,
                    captureAux: false,
                    logitsRows: 1,
                    sparseGroupBudget: groupBudget,
                    fuseArgmax: isPureGreedy
                )
                state.seqLen += 1
                forwardedTokens.append(currentToken)
                if isPureGreedy {
                    try state.argmaxOut.copyToHostAsync(state.hostArgmax.rawPtr, bytes: 4, on: stream)
                    try stream.synchronize()
                    currentToken = Int32(state.hostArgmax.typed(UInt32.self)[0])
                } else {
                    currentToken = try sampleFromLogitsRow(rowIndex: 0, config: config, seenCounts: seenTokenCounts, rng: &rng)
                }
                if !emitToken(currentToken) { break }
            }
        }

        let (rf, af) = parser.flush()
        fullReasoning += rf
        fullAnswer += af
        // Include the last asynchronous replay/commit in the decode timer.
        if useDF { try stream.synchronize() }
        let tEnd = DispatchTime.now().uptimeNanoseconds
        metrics.decodeMs = Double(tEnd &- tAfterPrefill) / 1_000_000.0
        let steps = useDF ? metrics.dflashSteps : max(0, state.seqLen - promptTokens.count)
        metrics.decodeWork.steps = steps
        metrics.decodeWork.sequences = steps
        if useDF { try recordRoutedExperts(into: &metrics.decodeWork) }
        recordSingleTokenExperts(steps: useDF ? ungroupedVerifications : steps, into: &metrics.decodeWork)
        metrics.decodeWork.outputTokens = max(0, metrics.generatedTokens - 1)
        try recordHeadCounts(into: &metrics.decodeWork)

        // Capture full end-of-turn state for instant multi-turn prefix reuse (`previous_response_id` / chat history)
        if enablePrefixCache && !isCancelled() && forwardedTokens.count == state.seqLen && forwardedTokens.count > promptTokens.count + 2 {
            slotPool[0].seqLen = state.seqLen
            try? prefixCache.capture(
                tokens: forwardedTokens,
                slot: slotPool[0],
                ngramContext: ngram.saveContext(),
                dflash: useDF ? dflash : nil,
                stream: stream
            )
        }
        return (fullReasoning, fullAnswer, metrics)
    }

    /// Profiles GPU vs CPU launch breakdown across one forward pass for `t` tokens (warmed up).
    public func profileBreakdown(t: Int, verifyMode: Bool, iters: Int = 5) throws -> String {
        execLock.lock()
        defer { execLock.unlock() }
        try state.reset(on: stream)
        ngram.resetSequenceState()
        dflash?.resetCache()

        let tokens = (0..<t).map { Int32(1000 + $0 * 7) }
        let fwdLogits = t <= 8 ? t : 0
        let headRows = t <= 8 ? t : 1
        let warmupIters = t <= 8 ? 6 : 2
        // Warm up the GPU and capture the matching CUDA graphs.
        for w in 0..<warmupIters {
            try forwardBatch(tokens: tokens, startPos: w * t, verifyMode: verifyMode, captureAux: verifyMode, logitsRows: fwdLogits, sparseGroupBudget: 512, fuseArgmax: true)
            try stream.synchronize()
        }

        // Measure total wall + GPU time for full forwardBatch
        let evStart = try CudaEvent()
        let evEnd = try CudaEvent()
        var wallTotalMs = 0.0
        var cpuSubmitMs = 0.0
        var gpuTotalMs = 0.0
        for it in 0..<iters {
            let t0 = DispatchTime.now().uptimeNanoseconds
            try evStart.record(on: stream)
            try forwardBatch(tokens: tokens, startPos: (warmupIters + it) * t, verifyMode: verifyMode, captureAux: verifyMode, logitsRows: fwdLogits, sparseGroupBudget: 512, fuseArgmax: true)
            try evEnd.record(on: stream)
            let tSub = DispatchTime.now().uptimeNanoseconds
            try stream.synchronize()
            let t1 = DispatchTime.now().uptimeNanoseconds
            cpuSubmitMs += Double(tSub &- t0) / 1e6
            wallTotalMs += Double(t1 &- t0) / 1e6
            gpuTotalMs += Double(try CudaEvent.elapsedMs(from: evStart, to: evEnd))
        }
        let inv = 1.0 / Double(iters)

        // Use event medians for the two large projection families. Rotate
        // every resident weight table to avoid timing a single cached layer.
        let evA = try CudaEvent()
        let evB = try CudaEvent()
        let stageRepeats = t <= 8 ? 8 : 3
        func timeGPU(repeats: Int = stageRepeats, samples: Int = 1, _ body: () throws -> Void) throws -> Double {
            try body()
            try stream.synchronize()
            let graph = t <= 8 ? (try? CudaGraphExec.capture(on: stream) {
                for _ in 0..<repeats { try body() }
            }) : nil
            var times: [Double] = []
            for _ in 0..<samples {
                try evA.record(on: stream)
                if let graph { try graph.launch(on: stream) }
                else { for _ in 0..<repeats { try body() } }
                try evB.record(on: stream)
                try stream.synchronize()
                times.append(Double(try CudaEvent.elapsedMs(from: evA, to: evB)) / Double(repeats))
            }
            return times.sorted()[samples / 2]
        }
        func timeProjection<Layer>(_ layers: [Layer], _ body: (Layer) throws -> Void) throws -> Double {
            guard !layers.isEmpty else { return 0 }
            let total = try timeGPU(repeats: 1, samples: t <= 8 ? 5 : 3) {
                for layer in layers { try body(layer) }
            }
            return total / Double(layers.count)
        }

        let cfg = weights.config
        let lwLin = weights.layers[0]
        let lwAttn = weights.layers[3]

        let hcMs = try timeGPU {
            try runHyperConnectionMix(hc: lwLin.attnHC, t: t, computeInject: true, skipNorm: true)
            try kernels.hcInjectAddRmsnorm(hyperStates: state.hyperStates.ptr, blockOut: state.mixerOut.ptr, injectLogits: state.injectLogits.ptr, nextNormW: lwLin.mlpHC.hcNorm.ptr, hcNormedOut: state.hcNormed.ptr, hcCount: cfg.hcCount, eps: cfg.rmsNormEps, t: t, stream: stream)
        }
        let linear = weights.layers.compactMap { layer -> GatedDeltaNetWeights? in
            if case let .linear(gdn) = layer.mixer { return gdn }
            return nil
        }
        let gdnInputMs = try timeProjection(linear) { gdn in
            try kernels.deltaNetInputs(
                cublas: cublas, wQkvZ: gdn.inProjQkvZ.ptr, wAB: gdn.inProjAB.ptr,
                x: state.mixedIn.ptr, qkvZ: state.gdnQkvZ.ptr, ab: state.gdnAB.ptr,
                hiddenDim: cfg.hiddenSize, t: t, stream: stream
            )
        }
        let gdnOutputMs = try timeProjection(linear) { gdn in
            try kernels.linearBF16(cublas: cublas, w: gdn.outProj.ptr, x: state.gdnCoreOut.ptr,
                                   y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: t, stream: stream)
        }
        let gdnLinMs = gdnInputMs + gdnOutputMs
        let gdnCoreMs: Double
        var gdnCoreDetail = ""
        if case let .linear(gdn) = lwLin.mixer {
            let abDst = verifyMode ? state.gdnVerifyAB[0].ptr : state.gdnAB.ptr
            let qkvDst = verifyMode ? state.gdnVerifyQkv[0].ptr : state.gdnQkvConv.ptr
            let gdnConvMs = try timeGPU {
                try kernels.causalConv1dSiluStrided(x: state.gdnQkvZ.ptr, convState: state.gdnConvStates[0].ptr, convSnaps: verifyMode ? state.gdnConvSnaps[0].ptr : 0, weight: gdn.conv1d.ptr, out: qkvDst, cDim: 8192, inStride: 12_288, tLen: t, kernelSize: 4, dilation: 1, stream: stream)
            }
            let gdnRecMs = try timeGPU {
                try kernels.gatedDeltaNetSplit4Fast(qkv: qkvDst, ab: abDst, aLog: gdn.aLog.ptr, dtBias: gdn.dtBias.ptr, state: state.gdnStates[0].ptr, readOnlyState: verifyMode, oRaw: state.gdnORaw.ptr, zBase: state.gdnQkvZ.ptr, zStride: 12_288, zOffset: 8192, normW: gdn.norm.ptr, out: state.gdnCoreOut.ptr, tLen: t, eps: cfg.rmsNormEps, stream: stream)
            }
            gdnCoreMs = gdnConvMs + gdnRecMs
            if t > 8 {
                gdnCoreDetail = String(format: " [30x conv=%.2f rec+norm=%.2f]", gdnConvMs * 30, gdnRecMs * 30)
            }
        } else { gdnCoreMs = 0 }

        let qsaPos = t <= 8 ? 64 : 1536
        let qsaMs: Double
        var qsaDetail = ""
        if case let .sparseAttn(qsa) = lwAttn.mixer {
            let qsaLinMs = try timeGPU {
                try kernels.linearBF16(cublas: cublas, w: qsa.inProjQkvIdx.ptr, x: state.mixedIn.ptr, y: state.qsaQkvIdx.ptr, m: 9856, k: cfg.hiddenSize, t: t, stream: stream)
                try kernels.linearBF16(cublas: cublas, w: qsa.oProj.ptr, x: state.qsaAttnOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: t, stream: stream)
            }
            let qsaPrepMs = try timeGPU {
                try kernels.qsaPrepQGateRopeV2(qgIn: state.qsaQkvIdx.ptr, qNormW: qsa.qNorm.ptr, qOut: state.qsaQ.ptr, gateOut: state.qsaGate.ptr, posPtr: 0, startPosImm: qsaPos, inStride: 9856, t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream)
                try kernels.qsaPrepKvRopeStoreV2(qkvIn: state.qsaQkvIdx.ptr, kNormW: qsa.kNorm.ptr, kCache: state.kCaches[0].ptr, vCache: state.vCaches[0].ptr, posPtr: 0, startPosImm: qsaPos, inStride: 9856, kOffset: 8192, vOffset: 8704, t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream)
                try kernels.qsaIndexerPrepV2(qkvIn: state.qsaQkvIdx.ptr, qLnW: qsa.idxQLn.ptr, kLnW: qsa.idxKLn.ptr, tailK: state.idxTails[0].ptr, tailSnaps: verifyMode ? state.idxTailSnaps[0].ptr : 0, kCompCache: state.idxCompKCaches[0].ptr, qIdxOut: state.qsaIdxQ.ptr, posPtr: 0, startPosImm: qsaPos, inStride: 9856, idxOffset: 9216, tLen: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream)
            }
            let qsaAttnMs = try timeGPU {
                try kernels.qsaAttentionGatedV2(q: state.qsaQ.ptr, gate: state.qsaGate.ptr, kCache: state.kCaches[0].ptr, vCache: state.vCaches[0].ptr, topkGroups: state.qsaTopkGroups.ptr, out: state.qsaAttnOut.ptr, posPtr: 0, startPosImm: qsaPos, t: t, groupBudget: 512, useSparse: false, stream: stream)
            }
            qsaMs = qsaLinMs + qsaPrepMs + qsaAttnMs
            if t > 8 {
                qsaDetail = String(format: " [10x lin=%.2f prep=%.2f attn@pos%d=%.2f]", qsaLinMs * 10, qsaPrepMs * 10, qsaPos, qsaAttnMs * 10)
            }
        } else { qsaMs = 0 }

        let moe = lwLin.moe
        let moeSharedMs = try timeGPU {
            try kernels.moePreprojFused(cublas: cublas, wPre: moe.moePreProj.ptr, x: state.mixedIn.ptr, routerLogits: state.routerLogits.ptr, sharedInter: state.sharedGate.ptr, sharedGateLogit: state.sharedGateLogit.ptr, gateUpScratch: state.hcMixUp.ptr, kDim: cfg.hiddenSize, t: t, stream: stream)
            try kernels.routerTopk8(logits: state.routerLogits.ptr, outIds: state.expertIds.ptr, outWeights: state.expertWeights.ptr, t: t, stream: stream)
            try kernels.sharedDownFast(cublas: cublas, wDown: moe.sharedDownProj.ptr, xInter: state.sharedGate.ptr, out: state.sharedOut.ptr, hiddenDim: cfg.hiddenSize, t: t, stream: stream)
        }
        // Hold layer 0's routes fixed for a reproducible reuse pattern. The
        // gate measurement includes grouping, down includes the slot sum.
        var ids = [Int32](repeating: 0, count: t * cfg.numExpertsPerTok)
        try ids.withUnsafeMutableBytes { try state.expertIds.copyToHost($0.baseAddress!, bytes: $0.count) }
        let resident = weights.layers.compactMap { layer -> MoENVFP4Weights? in
            if case .vram = layer.moe.experts { return layer.moe }
            return nil
        }
        let gateMs = try timeProjection(resident) { moe in
            guard case let .vram(fp4, scales, global, _, _, _) = moe.experts else { return }
            if t >= 2 && t <= 512 {
                try kernels.moeBuildExpertGroups(expertIds: state.expertIds.ptr,
                    groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr,
                    groupPairs: state.moeGroupPairs.ptr, totalPairs: t * 8, stream: stream)
                try kernels.nvfp4MoeGateUpSiluGrouped(x: state.mixedIn.ptr, groupExpert: state.moeGroupExpert.ptr,
                    groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, gateUpFp4: fp4.ptr,
                    gateUpScales: scales.ptr, gateUpGscale: global.ptr, outInter: state.moeInter.ptr,
                    t: t, scaleLayout: moe.scaleLayout, stream: stream)
            } else {
                try kernels.nvfp4MoeGateUpSilu(x: state.mixedIn.ptr, expertIds: state.expertIds.ptr,
                    gateUpFp4: fp4.ptr, gateUpScales: scales.ptr, gateUpGscale: global.ptr,
                    outInter: state.moeInter.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize,
                    topK: cfg.numExpertsPerTok, t: t, scaleLayout: moe.scaleLayout, stream: stream)
            }
        }
        let downMs = try timeProjection(resident) { moe in
            guard case let .vram(_, _, _, fp4, scales, global) = moe.experts else { return }
            if t >= 2 && t <= 512 {
                try kernels.nvfp4MoeDownGrouped(inter: state.moeInter.ptr, groupExpert: state.moeGroupExpert.ptr,
                    groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr,
                    expertWeights: state.expertWeights.ptr, downFp4: fp4.ptr, downScales: scales.ptr,
                    downGscale: global.ptr, partialOut: state.moeDownPartial.ptr, sharedOut: state.sharedOut.ptr,
                    sharedGate: state.sharedGateLogit.ptr, out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize,
                    t: t, scaleLayout: moe.scaleLayout, stream: stream)
            } else {
                try kernels.nvfp4MoeDownReduce(inter: state.moeInter.ptr, expertIds: state.expertIds.ptr,
                    expertWeights: state.expertWeights.ptr, downFp4: fp4.ptr, downScales: scales.ptr,
                    downGscale: global.ptr, sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr,
                    out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize,
                    topK: cfg.numExpertsPerTok, t: t, scaleLayout: moe.scaleLayout, stream: stream)
            }
        }
        let moeNvfp4Ms = gateMs + downMs
        let lmHeadMs = try timeGPU {
            try projectTargetHead(x: state.mixedIn.ptr, rows: headRows, greedy: true)
        }
        let commitMs = verifyMode ? (try timeGPU { try state.commitVerifySnapshotsFused(acceptedCount: min(t, 6), kernels: kernels, stream: stream) }) : 0.0
        let estHeadMs = fwdLogits > 0 ? lmHeadMs : 0.0
        let estSum = hcMs * 80 + gdnLinMs * 30 + gdnCoreMs * 30 + qsaMs * 10 + moeSharedMs * 40 + moeNvfp4Ms * 40 + estHeadMs
        let projectionSummary = String(format: """
          Projection medians per layer, 5 sweeps
            DeltaNet (%d layers)  input %.2f us | output %.2f us
            Experts (%d resident layers, %d fixed routes)  gate/up %.2f us | down %.2f us
        """, linear.count, gdnInputMs * 1000, gdnOutputMs * 1000,
             resident.count, Set(ids).count, gateMs * 1000, downMs * 1000)
        return String(format: """
        [PROFILE T=%d verify=%@] Wall=%.2f ms | CPU_submit=%.2f ms | GPU=%.2f ms
        \(projectionSummary)
          Stage estimates (other stages may reuse cached weights)
          80x HC Mix+Inject:     %.2f ms (%.3f ms each)
          30x DeltaNet Linear:   %.2f ms (%.3f ms each)
          30x DeltaNet Conv+Rec: %.2f ms (%.3f ms each)\(gdnCoreDetail)
          10x QSA Full Block:    %.2f ms (%.3f ms each)\(qsaDetail)
          40x MoE Router+Shared: %.2f ms (%.3f ms each)
          40x MoE NVFP4 Experts: %.2f ms (%.3f ms each)
           1x LM Head (%d rows): %.2f ms
           1x Commit Snapshots:  %.2f ms
          Estimated sum:        %.2f ms (gap includes cache effects: %.2f ms)
        """,
            t, verifyMode ? "true" : "false", wallTotalMs * inv, cpuSubmitMs * inv, gpuTotalMs * inv,
            hcMs * 80, hcMs,
            gdnLinMs * 30, gdnLinMs,
            gdnCoreMs * 30, gdnCoreMs,
            qsaMs * 10, qsaMs,
            moeSharedMs * 40, moeSharedMs,
            moeNvfp4Ms * 40, moeNvfp4Ms,
            headRows, lmHeadMs,
            commitMs,
            estSum,
            (gpuTotalMs * inv) - estSum
        )
    }

    // ---- Sampling Helpers ----

    internal func sampleFromLogitsRow(
        rowIndex: Int,
        config: GenerationConfig,
        seenCounts: [Int32: Int],
        rng: inout SplitMix64Rng
    ) throws -> Int32 {
        let vocab = weights.config.vocabSize
        let isPureGreedy = config.temperature <= 1e-5 && config.presencePenalty == 0.0 && config.repetitionPenalty == 1.0
        if isPureGreedy {
            try kernels.argmaxRows(
                logits: state.logits.offset(rowIndex * vocab * 4),
                blkMax: state.argmaxBlkMax.ptr, blkIdx: state.argmaxBlkIdx.ptr,
                outTokens: state.argmaxOut.ptr, rows: 1, vocabSize: vocab, stream: stream
            )
            try state.argmaxOut.copyToHostAsync(state.hostArgmax.rawPtr, bytes: 4, on: stream)
            try stream.synchronize()
            return Int32(state.hostArgmax.typed(UInt32.self)[0])
        }

        try state.logits.copyToHostAsync(state.hostLogits.rawPtr, bytes: vocab * 4, srcOffset: rowIndex * vocab * 4, on: stream)
        try stream.synchronize()
        let ptr = state.hostLogits.typed(Float.self)
        if config.temperature <= 1e-5 {
            var bestId: Int32 = 0
            var bestVal: Float = -1e38
            for i in 0..<vocab {
                var v = ptr[i]
                if let cnt = seenCounts[Int32(i)], cnt > 0 {
                    if config.presencePenalty != 0 { v -= config.presencePenalty }
                    if config.repetitionPenalty != 1.0 {
                        v = v > 0 ? (v / config.repetitionPenalty) : (v * config.repetitionPenalty)
                    }
                }
                if v > bestVal { bestVal = v; bestId = Int32(i) }
            }
            return bestId
        }
        let probs = computeTargetDistribution(rowPtr: ptr, vocab: vocab, config: config, seenCounts: seenCounts)
        return sampleFromProbs(probs, rng: &rng)
    }

    internal func computeTargetDistribution(
        rowPtr: UnsafeMutablePointer<Float>,
        vocab: Int,
        config: GenerationConfig,
        seenCounts: [Int32: Int]
    ) -> [Float] {
        // Apply penalties only to seen tokens (O(|seen|), super fast!)
        if config.presencePenalty != 0.0 || config.repetitionPenalty != 1.0 {
            for (tid, cnt) in seenCounts where cnt > 0 {
                let idx = Int(tid)
                if idx >= 0 && idx < vocab {
                    var v = rowPtr[idx]
                    if config.presencePenalty != 0.0 { v -= config.presencePenalty }
                    if config.repetitionPenalty != 1.0 {
                        v = v > 0 ? (v / config.repetitionPenalty) : (v * config.repetitionPenalty)
                    }
                    rowPtr[idx] = v
                }
            }
        }

        let invT = 1.0 / max(config.temperature, 1e-5)
        let kLimit = (config.topK > 0 && config.topK < vocab) ? config.topK : min(vocab, 64)

        // Maintain top-kLimit candidates via fast linear scan
        var topVals = [Float](repeating: -1e38, count: kLimit)
        var topIds = [Int](repeating: 0, count: kLimit)
        var minPos = 0
        var minVal: Float = -1e38

        for i in 0..<vocab {
            let v = rowPtr[i] * invT
            if v > minVal {
                topVals[minPos] = v
                topIds[minPos] = i
                // Recompute min in tiny kLimit (typically 20)
                var mp = 0; var mv = topVals[0]
                for j in 1..<kLimit {
                    if topVals[j] < mv { mv = topVals[j]; mp = j }
                }
                minPos = mp; minVal = mv
            }
        }

        // Sort descending
        let order = (0..<kLimit).sorted { topVals[$0] > topVals[$1] }
        let maxV = topVals[order[0]]

        var expVals = [Float](repeating: 0, count: kLimit)
        var sumE: Float = 0
        for r in 0..<kLimit {
            let e = expf(topVals[order[r]] - maxV)
            expVals[r] = e
            sumE += e
        }
        let invSum = 1.0 / max(sumE, 1e-12)
        for r in 0..<kLimit { expVals[r] *= invSum }

        // Apply min_p & top_p truncation
        let topProb = expVals[0]
        var keep = kLimit
        if config.minP > 0 {
            let cutoff = topProb * config.minP
            for r in 1..<keep {
                if expVals[r] < cutoff { keep = r; break }
            }
        }
        if config.topP < 1.0 {
            var cum: Float = 0
            for r in 0..<keep {
                cum += expVals[r]
                if cum >= config.topP { keep = r + 1; break }
            }
        }

        var normSum: Float = 0
        for r in 0..<keep { normSum += expVals[r] }
        let invNorm = 1.0 / max(normSum, 1e-12)

        var fullProbs = [Float](repeating: 0, count: vocab)
        for r in 0..<keep {
            fullProbs[topIds[order[r]]] = expVals[r] * invNorm
        }
        return fullProbs
    }

    internal func sampleFromProbs(_ probs: [Float], rng: inout SplitMix64Rng) -> Int32 {
        let u = rng.nextUniformFloat()
        var cdf: Float = 0
        var lastNonZero: Int32 = 0
        for i in 0..<probs.count {
            let p = probs[i]
            if p > 0 {
                lastNonZero = Int32(i)
                cdf += p
                if u < cdf { return Int32(i) }
            }
        }
        return lastNonZero
    }

    private func sampleResidual(pTarget: [Float], candIds: [Int32], qProbs: [Float], rng: inout SplitMix64Rng) -> Int32 {
        var res = pTarget
        for c in 0..<candIds.count {
            let id = Int(candIds[c])
            if id >= 0 && id < res.count {
                res[id] = max(0.0, res[id] - qProbs[c])
            }
        }
        var sum: Float = 0
        for p in res where p > 0 { sum += p }
        if sum <= 1e-12 {
            return sampleFromProbs(pTarget, rng: &rng)
        }
        let u = rng.nextUniformFloat() * sum
        var cdf: Float = 0
        var lastNZ: Int32 = 0
        for i in 0..<res.count {
            let p = res[i]
            if p > 0 {
                lastNZ = Int32(i)
                cdf += p
                if u < cdf { return Int32(i) }
            }
        }
        return lastNZ
    }
}
