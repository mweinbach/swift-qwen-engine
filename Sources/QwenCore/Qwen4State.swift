import Foundation
import CCudaBridge
import QwenCUDA

/// Per-sequence recurrent & KV cache state for one active slot in multi-slot GPU batched decode.
public final class SequenceSlotState: @unchecked Sendable {
    public let maxSeqLen: Int
    public let maxGroups: Int
    public let gdnStates: [CudaBuffer]        // 30 x [32, 128, 128] F32 (60 MiB)
    public let gdnConvStates: [CudaBuffer]    // 30 x [3, 8192] BF16 (1.4 MiB)
    public let pleConvState: CudaBuffer       // [9, 8192] BF16 (144 KiB)
    public let kCaches: [CudaBuffer]          // 10 x [maxSeqLen, 2, 256] BF16
    public let vCaches: [CudaBuffer]          // 10 x [maxSeqLen, 2, 256] BF16
    public let idxCompKCaches: [CudaBuffer]   // 10 x [maxGroups, 128] BF16
    public let idxTails: [CudaBuffer]         // 10 x [4, 128] F32
    public var seqLen: Int = 0
    public var ngramPrevContext: [Int64] = []

    /// Creates a new independent GPU slot (allocates ~232 MiB at maxSeqLen=8192).
    public init(maxSeqLen: Int, eosTokenId: Int64, stream: CudaStream) throws {
        self.maxSeqLen = maxSeqLen
        self.maxGroups = max(512, (maxSeqLen + 3) / 4)
        self.ngramPrevContext = [eosTokenId, eosTokenId]

        var gSt: [CudaBuffer] = []
        var gConv: [CudaBuffer] = []
        for _ in 0..<30 {
            gSt.append(try CudaBuffer(bytes: 32 * 128 * 128 * 4))
            gConv.append(try CudaBuffer(bytes: 3 * 8192 * 2))
        }
        self.gdnStates = gSt
        self.gdnConvStates = gConv
        self.pleConvState = try CudaBuffer(bytes: 9 * 8192 * 2)

        var kc: [CudaBuffer] = []
        var vc: [CudaBuffer] = []
        var ikc: [CudaBuffer] = []
        var it: [CudaBuffer] = []
        for _ in 0..<10 {
            kc.append(try CudaBuffer(bytes: maxSeqLen * 2 * 256 * 2))
            vc.append(try CudaBuffer(bytes: maxSeqLen * 2 * 256 * 2))
            ikc.append(try CudaBuffer(bytes: self.maxGroups * 128 * 2))
            it.append(try CudaBuffer(bytes: 4 * 128 * 4))
        }
        self.kCaches = kc
        self.vCaches = vc
        self.idxCompKCaches = ikc
        self.idxTails = it
        try reset(eosTokenId: eosTokenId, on: stream)
    }

    /// Non-owning alias wrapper over Slot 0's primary buffers inside `Qwen4State`.
    internal init(aliasing state: Qwen4State, eosTokenId: Int64) {
        self.maxSeqLen = state.maxSeqLen
        self.maxGroups = state.maxGroups
        self.gdnStates = state.gdnStates
        self.gdnConvStates = state.gdnConvStates
        self.pleConvState = state.pleConvState
        self.kCaches = state.kCaches
        self.vCaches = state.vCaches
        self.idxCompKCaches = state.idxCompKCaches
        self.idxTails = state.idxTails
        self.ngramPrevContext = [eosTokenId, eosTokenId]
    }

    public func reset(eosTokenId: Int64, on stream: CudaStream) throws {
        seqLen = 0
        ngramPrevContext = [eosTokenId, eosTokenId]
        for b in gdnStates { try b.zero(on: stream) }
        for b in gdnConvStates { try b.zero(on: stream) }
        try pleConvState.zero(on: stream)
        for b in idxTails { try b.zero(on: stream) }
    }
}

/// Complete hybrid runtime state & scratch workspace for Qwen4-35B-A3B-NVFP4 + DFlash2 verify rollback + multi-slot batching.
public final class Qwen4State: @unchecked Sendable {
    public let maxSeqLen: Int
    public let maxBatch: Int
    public let verifyWidth: Int = 8
    public let maxGroups: Int

    // 30 Gated DeltaNet layers (indexed by linearIdx 0..<30)
    public let gdnStates: [CudaBuffer]        // 30 x [32, 128, 128] F32 (2 MiB each = 60 MiB)
    public let gdnConvStates: [CudaBuffer]    // 30 x [3, 8192] BF16 (48 KiB each = 1.4 MiB)
    public let gdnVerifyQkv: [CudaBuffer]     // 30 x [8, 8192] BF16 (128 KiB each = 3.84 MiB — replaces 480 MiB state snaps!)
    public let gdnVerifyAB: [CudaBuffer]      // 30 x [8, 64] F32 (2 KiB each = 60 KiB)
    public let gdnConvSnaps: [CudaBuffer]     // 30 x [8, 3, 8192] BF16 (11.2 MiB)

    // 1 PLE layer (layer 1)
    public let pleConvState: CudaBuffer       // [9, 8192] BF16 (144 KiB)
    public let pleConvSnaps: CudaBuffer       // [8, 9, 8192] BF16 (1.15 MiB)

    // 10 Qwen Sparse Attention layers (indexed by attnIdx 0..<10)
    public let kCaches: [CudaBuffer]          // 10 x [maxSeqLen, 2, 256] BF16
    public let vCaches: [CudaBuffer]          // 10 x [maxSeqLen, 2, 256] BF16
    public let idxCompKCaches: [CudaBuffer]   // 10 x [maxGroups, 128] BF16
    public let idxTails: [CudaBuffer]         // 10 x [4, 128] F32
    public let idxTailSnaps: [CudaBuffer]     // 10 x [8, 4, 128] F32

    // Current sequence length (committed tokens in KV / DeltaNet / PLE caches)
    public var seqLen: Int = 0

    // Shared scratch buffers (sized for maxBatch = 256 prefill chunks)
    public let tokEmbed: CudaBuffer           // [maxBatch, 2048] BF16
    public let hyperStates: CudaBuffer        // [maxBatch, 8192] BF16
    public let hcNormed: CudaBuffer           // [maxBatch, 8192] BF16
    public let hcMixLow: CudaBuffer           // [maxBatch, 256] BF16
    public let hcMixUp: CudaBuffer            // [maxBatch, 8192] BF16
    public let mixedIn: CudaBuffer            // [maxBatch, 2048] BF16
    public let injectLogits: CudaBuffer       // [maxBatch, 4] F32

    // PLE scratch
    public let pleEmbedHost: PinnedBuffer     // [maxBatch, 2048] BF16
    public let pleEmbedDev: CudaBuffer        // [maxBatch, 2048] BF16
    public let pleKey: CudaBuffer             // [maxBatch, 8192] BF16
    public let pleKeyNorm: CudaBuffer         // [maxBatch, 8192] BF16
    public let pleQueryNorm: CudaBuffer       // [maxBatch, 8192] BF16
    public let pleVal: CudaBuffer             // [maxBatch, 2048] BF16
    public let pleGated: CudaBuffer           // [maxBatch, 8192] BF16
    public let pleGatedNorm: CudaBuffer       // [maxBatch, 8192] BF16
    public let pleConvOut: CudaBuffer         // [maxBatch, 8192] BF16

    // Gated DeltaNet scratch (fused QKVZ & AB + split4 o_raw!)
    public let gdnQkvZ: CudaBuffer            // [maxBatch, 12288] BF16 (0..8191 qkv, 8192..12287 z)
    public let gdnQkvConv: CudaBuffer         // [maxBatch, 8192] BF16
    public let gdnAB: CudaBuffer              // [maxBatch, 64] F32 (0..31 a, 32..63 b)
    public let gdnORaw: CudaBuffer            // [maxBatch, 4096] F32
    public let gdnCoreOut: CudaBuffer         // [maxBatch, 4096] BF16
    public let mixerOut: CudaBuffer           // [maxBatch, 2048] BF16

    // QSA scratch (fused QKVIdx!)
    public let qsaQkvIdx: CudaBuffer          // [maxBatch, 9856] BF16 (0..8191 qg, 8192..8703 k, 8704..9215 v, 9216..9855 idx_qk)
    public let qsaQ: CudaBuffer               // [maxBatch, 4096] BF16
    public let qsaGate: CudaBuffer            // [maxBatch, 4096] BF16
    public let qsaIdxQ: CudaBuffer            // [maxBatch, 512] BF16
    public let qsaIdxScores: CudaBuffer       // [maxBatch, maxGroups] F32
    public let qsaTopkGroups: CudaBuffer      // [maxBatch, maxGroups] I32
    public let qsaAttnOut: CudaBuffer         // [maxBatch, 4096] BF16

    // CUDA Graph metadata + Single-Kernel Snapshot & Replay Commit Pointer Tables
    public let stepPosDev: CudaBuffer         // [1] U32
    public let stepPosHost: PinnedBuffer      // [1] U32
    public let commitDstPtrs: CudaBuffer      // [41] U64 (30x gdnConv + 1x pleConv + 10x idxTail)
    public let commitSrcPtrs: CudaBuffer      // [41] U64
    public let commitByteSizes: CudaBuffer    // [41] U32
    public let commitBufCount: Int = 41
    public let commitGdnStatePtrs: CudaBuffer // [30] U64
    public let commitGdnQkvPtrs: CudaBuffer   // [30] U64
    public let commitGdnABPtrs: CudaBuffer    // [30] U64
    public let commitGdnALogPtrs: CudaBuffer  // [30] U64
    public let commitGdnDtBiasPtrs: CudaBuffer// [30] U64

    // Multi-slot Batched Decode Pointer Tables (max 16 concurrent slots!)
    public let maxBatchSlotsCap: Int = 16
    public let batchPosDev: CudaBuffer        // [16] U32
    public let batchPosHost: PinnedBuffer     // [16] U32
    public let batchGdnPtrsDev: CudaBuffer    // [30 * 16] U64
    public let batchGdnConvPtrsDev: CudaBuffer// [30 * 16] U64
    public let batchPleConvPtrsDev: CudaBuffer// [16] U64
    public let batchKCachePtrsDev: CudaBuffer // [10 * 16] U64
    public let batchVCachePtrsDev: CudaBuffer // [10 * 16] U64
    public let batchIdxTailPtrsDev: CudaBuffer// [10 * 16] U64
    public let batchIdxCompPtrsDev: CudaBuffer// [10 * 16] U64
    public let batchPtrsHost: PinnedBuffer    // scratch for async H2D pointer table uploads

    // MoE scratch (including Grouped NVFP4 deduplication buckets & L2-resident FP32 partial buffer!)
    public let routerLogits: CudaBuffer       // [maxBatch, 256] F32
    public let expertIds: CudaBuffer          // [maxBatch, 8] I32
    public let expertWeights: CudaBuffer      // [maxBatch, 8] F32
    public let moeGroupExpert: CudaBuffer     // [tiles] I32
    public let moeGroupCount: CudaBuffer      // [tiles] U32
    public let moeGroupPairs: CudaBuffer      // [tiles, 8] U16, indexes up to 2,048 pairs
    public let moeDownPartial: CudaBuffer     // [maxBatch * 8, 2048] F32
    internal let routedExperts: CudaBuffer    // FP8 and packed scale reads across decode layers/steps
    internal func expertCounter(for layout: ExpertScaleLayout) -> QwenDevicePtr {
        routedExperts.offset(layout == .packed6 ? 4 : 0)
    }
    public let moeInter: CudaBuffer           // [maxBatch, 8, 512] BF16
    public let sharedGate: CudaBuffer         // [maxBatch, 512] BF16
    public let sharedUp: CudaBuffer           // [maxBatch, 512] BF16
    public let sharedOut: CudaBuffer          // [maxBatch, 2048] BF16
    public let sharedGateLogit: CudaBuffer    // [maxBatch] F32
    public let moeOut: CudaBuffer             // [maxBatch, 2048] BF16

    // DFlash2 aux hidden state tap scratch
    public let tapTmp: CudaBuffer             // [maxBatch, 2048] BF16
    public let auxHiddenConcat: CudaBuffer    // [maxBatch, 10240] BF16 (5 taps * 2048)

    // Output logits + GPU argmax buffers (sized for up to 16 concurrent batch slots OR verifyWidth = 8!)
    public let logits: CudaBuffer             // [16, 248320] F32 (~15.9 MiB)
    public let argmaxBlkMax: CudaBuffer       // [16, 256] F32
    public let argmaxBlkIdx: CudaBuffer       // [16, 256] U32
    public let argmaxOut: CudaBuffer          // [16] U32
    public let hostEmbedStage: PinnedBuffer   // [maxBatch, 2048] BF16
    public let hostLogits: PinnedBuffer       // [16, 248320] F32
    public let hostArgmax: PinnedBuffer       // [16] U32

    // A long prompt can enqueue another chunk before the previous H2D
    // transfers have run. Wait only for these copies, not the decoder tail.
    private let prefillUploaded: CudaEvent
    private var pendingUpload = false

    internal func markPrefillUpload(on stream: CudaStream) throws {
        try prefillUploaded.record(on: stream)
        pendingUpload = true
    }

    internal func waitForPrefillUpload() throws {
        guard pendingUpload else { return }
        try prefillUploaded.synchronize()
        pendingUpload = false
    }

    public let kvAndStateBytes: UInt64
    public let scratchBytes: UInt64

    public let linearIndexForLayer: [Int]     // length 40 (-1 if full_attn)
    public let attnIndexForLayer: [Int]       // length 40 (-1 if linear_attn)

    public init(maxSeqLen: Int = 32_768, maxBatch: Int = 256, stream: CudaStream) throws {
        self.prefillUploaded = try CudaEvent()
        self.maxSeqLen = maxSeqLen
        self.maxBatch = maxBatch
        self.maxGroups = max(512, (maxSeqLen + 3) / 4)

        var linMap = [Int](repeating: -1, count: 40)
        var attnMap = [Int](repeating: -1, count: 40)
        var li = 0
        var ai = 0
        for l in 0..<40 {
            if (l % 4) == 3 {
                attnMap[l] = ai; ai += 1
            } else {
                linMap[l] = li; li += 1
            }
        }
        self.linearIndexForLayer = linMap
        self.attnIndexForLayer = attnMap

        var kvBytes: UInt64 = 0
        func allocKV(_ b: Int) throws -> CudaBuffer {
            kvBytes &+= UInt64(b)
            return try CudaBuffer(bytes: b)
        }

        var gSt: [CudaBuffer] = []
        var gConv: [CudaBuffer] = []
        var gVQkv: [CudaBuffer] = []
        var gVAB: [CudaBuffer] = []
        var gCSn: [CudaBuffer] = []
        for _ in 0..<30 {
            gSt.append(try allocKV(32 * 128 * 128 * 4))
            gConv.append(try allocKV(3 * 8192 * 2))
            gVQkv.append(try allocKV(8 * 8192 * 2))
            gVAB.append(try allocKV(8 * 64 * 4))
            gCSn.append(try allocKV(8 * 3 * 8192 * 2))
        }
        self.gdnStates = gSt
        self.gdnConvStates = gConv
        self.gdnVerifyQkv = gVQkv
        self.gdnVerifyAB = gVAB
        self.gdnConvSnaps = gCSn

        self.pleConvState = try allocKV(9 * 8192 * 2)
        self.pleConvSnaps = try allocKV(8 * 9 * 8192 * 2)

        var kc: [CudaBuffer] = []
        var vc: [CudaBuffer] = []
        var ikc: [CudaBuffer] = []
        var it: [CudaBuffer] = []
        var its: [CudaBuffer] = []
        for _ in 0..<10 {
            kc.append(try allocKV(maxSeqLen * 2 * 256 * 2))
            vc.append(try allocKV(maxSeqLen * 2 * 256 * 2))
            ikc.append(try allocKV(self.maxGroups * 128 * 2))
            it.append(try allocKV(4 * 128 * 4))
            its.append(try allocKV(8 * 4 * 128 * 4))
        }
        self.kCaches = kc
        self.vCaches = vc
        self.idxCompKCaches = ikc
        self.idxTails = it
        self.idxTailSnaps = its
        self.kvAndStateBytes = kvBytes

        var scBytes: UInt64 = 0
        func allocS(_ b: Int) throws -> CudaBuffer {
            scBytes &+= UInt64(b)
            return try CudaBuffer(bytes: b)
        }

        self.tokEmbed = try allocS(maxBatch * 2048 * 2)
        self.hyperStates = try allocS(maxBatch * 8192 * 2)
        self.hcNormed = try allocS(maxBatch * 8192 * 2)
        self.hcMixLow = try allocS(maxBatch * 256 * 2)
        self.hcMixUp = try allocS(maxBatch * 8192 * 2)
        self.mixedIn = try allocS(maxBatch * 2048 * 2)
        self.injectLogits = try allocS(maxBatch * 4 * 4)

        self.pleEmbedHost = try PinnedBuffer(bytes: maxBatch * 2048 * 2)
        self.pleEmbedDev = try allocS(maxBatch * 2048 * 2)
        self.pleKey = try allocS(maxBatch * 8192 * 2)
        self.pleKeyNorm = try allocS(maxBatch * 8192 * 2)
        self.pleQueryNorm = try allocS(maxBatch * 8192 * 2)
        self.pleVal = try allocS(maxBatch * 2048 * 2)
        self.pleGated = try allocS(maxBatch * 8192 * 2)
        self.pleGatedNorm = try allocS(maxBatch * 8192 * 2)
        self.pleConvOut = try allocS(maxBatch * 8192 * 2)

        self.gdnQkvZ = try allocS(maxBatch * 12_288 * 2)
        self.gdnQkvConv = try allocS(maxBatch * 8192 * 2)
        self.gdnAB = try allocS(maxBatch * 64 * 4)
        self.gdnORaw = try allocS(maxBatch * 4096 * 4)
        self.gdnCoreOut = try allocS(maxBatch * 4096 * 2)
        self.mixerOut = try allocS(maxBatch * 2048 * 2)

        self.qsaQkvIdx = try allocS(maxBatch * 9856 * 2)
        self.qsaQ = try allocS(maxBatch * 4096 * 2)
        self.qsaGate = try allocS(maxBatch * 4096 * 2)
        self.qsaIdxQ = try allocS(maxBatch * 512 * 2)
        self.qsaIdxScores = try allocS(maxBatch * self.maxGroups * 4)
        self.qsaTopkGroups = try allocS(maxBatch * self.maxGroups * 4)
        self.qsaAttnOut = try allocS(maxBatch * 4096 * 2)

        self.stepPosDev = try allocS(4)
        self.stepPosHost = try PinnedBuffer(bytes: 4)
        self.commitDstPtrs = try allocS(41 * 8)
        self.commitSrcPtrs = try allocS(41 * 8)
        self.commitByteSizes = try allocS(41 * 4)
        self.commitGdnStatePtrs = try allocS(30 * 8)
        self.commitGdnQkvPtrs = try allocS(30 * 8)
        self.commitGdnABPtrs = try allocS(30 * 8)
        self.commitGdnALogPtrs = try allocS(30 * 8)
        self.commitGdnDtBiasPtrs = try allocS(30 * 8)

        self.batchPosDev = try allocS(16 * 4)
        self.batchPosHost = try PinnedBuffer(bytes: 16 * 4)
        self.batchGdnPtrsDev = try allocS(30 * 16 * 8)
        self.batchGdnConvPtrsDev = try allocS(30 * 16 * 8)
        self.batchPleConvPtrsDev = try allocS(16 * 8)
        self.batchKCachePtrsDev = try allocS(10 * 16 * 8)
        self.batchVCachePtrsDev = try allocS(10 * 16 * 8)
        self.batchIdxTailPtrsDev = try allocS(10 * 16 * 8)
        self.batchIdxCompPtrsDev = try allocS(10 * 16 * 8)
        self.batchPtrsHost = try PinnedBuffer(bytes: 101 * 16 * 8)

        self.routerLogits = try allocS(maxBatch * 256 * 4)
        self.expertIds = try allocS(maxBatch * 8 * 4)
        self.expertWeights = try allocS(maxBatch * 8 * 4)
        let decodeTiles = BlackwellKernels.moeTileCapacity(tokens: min(8, maxBatch))
        let prefillTiles = BlackwellKernels.moePrefillTileCapacity(tokens: min(512, maxBatch))
        let tiles = max(decodeTiles, prefillTiles)
        self.moeGroupExpert = try allocS(tiles * 4)
        self.moeGroupCount = try allocS(tiles * 4)
        self.moeGroupPairs = try allocS(max(decodeTiles * 8, prefillTiles * 32) * 2)
        self.moeDownPartial = try allocS(maxBatch * 8 * 2048 * 4)
        self.routedExperts = try allocS(8)
        try routedExperts.zero(on: stream)
        self.moeInter = try allocS(maxBatch * 8 * 512 * 2)
        self.sharedGate = try allocS(maxBatch * 512 * 2)
        self.sharedUp = try allocS(maxBatch * 512 * 2)
        self.sharedOut = try allocS(maxBatch * 2048 * 2)
        self.sharedGateLogit = try allocS(maxBatch * 4)
        self.moeOut = try allocS(maxBatch * 2048 * 2)

        self.tapTmp = try allocS(maxBatch * 2048 * 2)
        self.auxHiddenConcat = try allocS(maxBatch * 10240 * 2)

        self.logits = try allocS(16 * 248_320 * 4)
        self.argmaxBlkMax = try allocS(16 * 256 * 4)
        self.argmaxBlkIdx = try allocS(16 * 256 * 4)
        self.argmaxOut = try allocS(16 * 4)
        self.hostEmbedStage = try PinnedBuffer(bytes: maxBatch * 2048 * 2)
        self.hostLogits = try PinnedBuffer(bytes: 16 * 248_320 * 4)
        self.hostArgmax = try PinnedBuffer(bytes: 16 * 4)
        self.scratchBytes = scBytes

        // Pre-upload 41-entry tiny conv/tail snapshot commit table + 30-layer GDN replay pointers once at startup!
        var dsts: [UInt64] = []
        var srcs: [UInt64] = []
        var lens: [UInt32] = []
        dsts.reserveCapacity(41); srcs.reserveCapacity(41); lens.reserveCapacity(41)
        var gdnStP: [UInt64] = []
        var gdnQkvP: [UInt64] = []
        var gdnAbP: [UInt64] = []
        gdnStP.reserveCapacity(30); gdnQkvP.reserveCapacity(30); gdnAbP.reserveCapacity(30)
        for i in 0..<30 {
            gdnStP.append(gdnStates[i].ptr)
            gdnQkvP.append(gdnVerifyQkv[i].ptr)
            gdnAbP.append(gdnVerifyAB[i].ptr)
            dsts.append(gdnConvStates[i].ptr); srcs.append(gdnConvSnaps[i].ptr); lens.append(UInt32(3 * 8192 * 2))
        }
        dsts.append(pleConvState.ptr); srcs.append(pleConvSnaps.ptr); lens.append(UInt32(9 * 8192 * 2))
        for i in 0..<10 {
            dsts.append(idxTails[i].ptr); srcs.append(idxTailSnaps[i].ptr); lens.append(UInt32(4 * 128 * 4))
        }
        try dsts.withUnsafeBytes { try commitDstPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try srcs.withUnsafeBytes { try commitSrcPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try lens.withUnsafeBytes { try commitByteSizes.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try gdnStP.withUnsafeBytes { try commitGdnStatePtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try gdnQkvP.withUnsafeBytes { try commitGdnQkvPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try gdnAbP.withUnsafeBytes { try commitGdnABPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }

        try reset(on: stream)
    }

    /// Binds per-layer GDN `aLog` and `dtBias` device pointers once for single-kernel 30-layer verify replay-commit!
    public func bindDeltaNetReplayWeights(weights: Qwen4Weights) throws {
        var aLogs: [UInt64] = []
        var dtBiases: [UInt64] = []
        aLogs.reserveCapacity(30); dtBiases.reserveCapacity(30)
        for l in 0..<weights.layers.count {
            if case let .linear(gdn) = weights.layers[l].mixer {
                aLogs.append(gdn.aLog.ptr)
                dtBiases.append(gdn.dtBias.ptr)
            }
        }
        precondition(aLogs.count == 30)
        try aLogs.withUnsafeBytes { try commitGdnALogPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try dtBiases.withUnsafeBytes { try commitGdnDtBiasPtrs.copyFromHost($0.baseAddress!, bytes: $0.count) }
    }

    public func reset(on stream: CudaStream) throws {
        seqLen = 0
        for b in gdnStates { try b.zero(on: stream) }
        for b in gdnConvStates { try b.zero(on: stream) }
        try pleConvState.zero(on: stream)
        for b in idxTails { try b.zero(on: stream) }
        try stream.synchronize()
    }

    /// Commits `acceptedCount` (`1..8`) verified tokens:
    /// 1) Replays exact FP32 Gated DeltaNet recurrence in-place across all 30 layers in ONE kernel (0 snapshot writes during verify!)
    /// 2) Copies the 41 tiny conv/indexer tail snapshots (`1.57 MiB` total) in ONE kernel!
    public func commitVerifySnapshotsFused(acceptedCount: Int, kernels: BlackwellKernels, stream: CudaStream) throws {
        precondition(acceptedCount >= 1 && acceptedCount <= verifyWidth)
        try kernels.commitGdnReplayAll30(
            statePtrs: commitGdnStatePtrs.ptr,
            qkvPtrs: commitGdnQkvPtrs.ptr,
            abPtrs: commitGdnABPtrs.ptr,
            aLogPtrs: commitGdnALogPtrs.ptr,
            dtBiasPtrs: commitGdnDtBiasPtrs.ptr,
            committedCount: acceptedCount,
            stream: stream
        )
        try kernels.commitVerifySnapsFused(
            dstPtrs: commitDstPtrs.ptr,
            srcBasePtrs: commitSrcPtrs.ptr,
            bytesPerSnap: commitByteSizes.ptr,
            numBufs: commitBufCount,
            snapIdx: acceptedCount - 1,
            stream: stream
        )
    }
}
