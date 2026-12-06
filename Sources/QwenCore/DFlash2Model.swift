import Foundation
import Dispatch
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenCUDA

public struct DFlash2LayerWeights {
    public let inputLayernorm: CudaBuffer        // [2048] BF16 (1-centered)
    public let postAttentionLayernorm: CudaBuffer// [2048] BF16 (1-centered)
    public let attnConvBase: CudaBuffer          // [2, 2, 2048] BF16
    public let attnConvProj: CudaBuffer          // [512, 2048] BF16
    public let mlpConvBase: CudaBuffer           // [2, 2, 2048] BF16
    public let mlpConvProj: CudaBuffer           // [512, 2048] BF16
    public let qkvProj: CudaBuffer               // Fused [2560, 2048] BF16 (2048 Q + 256 K + 256 V)
    public let oProj: CudaBuffer                 // [2048, 2048] BF16
    public let qNorm: CudaBuffer                 // [128] BF16 (1-centered)
    public let kNorm: CudaBuffer                 // [128] BF16 (1-centered)
    public let gateUpProj: CudaBuffer            // Fused [12288, 2048] BF16 (6144 gate + 6144 up)
    public let downProj: CudaBuffer              // [2048, 6144] BF16

    public var kProjPtr: QwenDevicePtr { qkvProj.offset(2048 * 2048 * 2) }
    public var vProjPtr: QwenDevicePtr { qkvProj.offset((2048 + 256) * 2048 * 2) }
}

public struct DFlash2DraftResult {
    /// 7 proposed token IDs `[d_1 .. d_7]` following the anchor token.
    public let draftTokens: [Int32]
    /// `[7][16]` candidate token IDs per proposal slot (for exact rejection sampling).
    public let candidateIds: [[Int32]]
    /// `[7][16]` proposal probabilities over the 16 candidates per slot.
    public let proposalProbs: [[Float]]
    /// Draft GPU latency in milliseconds.
    public let draftMs: Double
    internal let expectedTailGain: Float
}

/// Complete `RadixArk/Qwen4-35B-A3B-Dflash2` Block-Diffusion Speculative Drafter on RTX 5090!
/// - 5 causal sliding-window (2048) GQA layers (16Q/2KV, head_dim=128, full RoPE-128)
/// - 2-tap grouped dynamic convolutions (group_size=16) wrapping every Attention & MLP sublayer
/// - Rank-256 Top-16 Low-Rank Candidate Path Selector (`predecessor_codebook`, `successor_codebook`, `hidden_projection`)
/// - Block width 8 (1 anchor + 7 parallel proposals)
public final class DFlash2Model: @unchecked Sendable {
    public static let numLayers = 5
    public static let hiddenSize = 2048
    public static let intermediateSize = 6144
    public static let blockSize = 8
    public static let numProposals = 7
    public static let slidingWindow = 2048
    public static let ringSize = 2056
    public static let maskTokenId: Int32 = 248_077
    public static let targetLayerIds: [Int] = [19, 23, 27, 31, 35]
    public static let selectorRank = 256
    public static let selectorTopK = 16
    public static let ropeTheta: Float = 10_000_000.0
    public static let eps: Float = 1e-6

    // Weights
    public let fc: CudaBuffer                    // [2048, 10240] BF16
    public let hiddenNorm: CudaBuffer            // [2048] BF16 (1-centered)
    public let finalNorm: CudaBuffer             // [2048] BF16 (1-centered)
    public let layers: [DFlash2LayerWeights]
    public let predCodebook: CudaBuffer          // [248320, 256] BF16
    public let succCodebook: CudaBuffer          // [248320, 256] BF16
    public let hiddenProj: CudaBuffer            // [256, 2048] BF16
    public let totalWeightBytes: UInt64

    internal var decodeMatrices: [CudaBuffer] {
        [fc] + layers.flatMap { [$0.qkvProj, $0.oProj, $0.gateUpProj, $0.downProj] }
    }

    // Sliding-window draft context KV ring buffers (5 layers x [2056, 2, 128] BF16 = 10.5 MiB!)
    internal let kRings: [CudaBuffer]
    internal let vRings: [CudaBuffer]
    public internal(set) var materializedCtxLen: Int = 0

    // Scratch buffers (all sized for up to maxCtxBatch=256 during prefill ctx materialization, and blockSize=8 during draft!)
    private let maxCtxBatch = 256
    private let ctxProjected: CudaBuffer         // [256, 2048] BF16
    private let ctxNormed: CudaBuffer            // [256, 2048] BF16
    private let ctxKV: CudaBuffer                // [256, 512] BF16 (fused K +0..255, V +256..511!)
    private let ctxMetaDev: CudaBuffer           // [2] U32: [startPos, 0]
    private let ctxMetaHost: PinnedBuffer        // [2] U32
    private var ctxGraphs: [Int: (auxPtr: QwenDevicePtr, graph: CudaGraphExec)] = [:]

    // Block=8 draft scratch buffers
    private let blkX: CudaBuffer                 // [8, 2048] BF16
    private let blkRes: CudaBuffer               // [8, 2048] BF16
    private let blkNorm: CudaBuffer              // [8, 2048] BF16
    private let blkConvCoeffs: CudaBuffer        // [8, 512] BF16
    private let blkConvOut: CudaBuffer           // [8, 2048] BF16
    private let blkQkv: CudaBuffer               // [8, 2560] BF16 (Q +0, K +2048, V +2304)
    private let blkQRot: CudaBuffer              // [8, 2048] BF16
    private let blkKRot: CudaBuffer              // [8, 256] BF16
    private let blkAttnOut: CudaBuffer           // [8, 2048] BF16
    private let blkOOut: CudaBuffer              // [8, 2048] BF16
    private let blkGateUp: CudaBuffer            // [8, 12288] BF16
    private let blkGateAct: CudaBuffer           // [8, 6144] BF16
    private let blkMlpOut: CudaBuffer            // [8, 2048] BF16

    // CUDA Graph state for zero-overhead single-launch DFlash2 drafting!
    private let draftMetaDev: CudaBuffer         // [2] U32: [anchorPos, anchorId]
    private let draftMetaHost: PinnedBuffer      // [2] U32
    private var draftGraph: CudaGraphExec? = nil
    private var draftGraphLmHeadPtr: QwenDevicePtr = 0

    // Candidate selector scratch
    private let unaryLogitsFull: CudaBuffer      // [7, 248320] F32 (~6.95 MiB)
    private let topkTmpVals: CudaBuffer          // [7, 2048] F32
    private let topkTmpIds: CudaBuffer           // [7, 2048] I32
    private let topkVals: CudaBuffer             // [7, 16] F32
    private let topkIds: CudaBuffer              // [7, 16] I32
    private let hProjOut: CudaBuffer             // [7, 256] BF16
    private let latticeScores: CudaBuffer        // [7, 16, 16] F32
    private let hostEmbedStage: PinnedBuffer     // [8, 2048] BF16 (32 KiB)
    private let hostCandIds: PinnedBuffer        // [7, 16] I32
    private let hostScores: PinnedBuffer         // [7, 16, 16] F32

    public init(dflashDir: String, stream: CudaStream) throws {
        let modelPath = (dflashDir as NSString).appendingPathComponent("model.safetensors")
        let sf = try MmapSafetensorsFile(path: modelPath)
        let staging = try PinnedBuffer(bytes: 16 * 1024 * 1024)
        var bytesSum: UInt64 = 0

        func upload(_ name: String) throws -> CudaBuffer {
            let (entry, ptr) = try sf.tensor(name)
            let buf = try CudaBuffer(bytes: entry.byteCount)
            var off = 0
            while off < entry.byteCount {
                let chunk = min(staging.byteCount, entry.byteCount - off)
                memcpy(staging.rawPtr, ptr.advanced(by: off), chunk)
                try buf.copyFromHostAsync(staging.rawPtr, bytes: chunk, dstOffset: off, on: stream)
                try stream.synchronize()
                off += chunk
            }
            bytesSum &+= UInt64(entry.byteCount)
            return buf
        }

        func uploadStacked(_ names: [String]) throws -> CudaBuffer {
            var parts: [(Int, UnsafeRawPointer)] = []
            var total = 0
            for n in names {
                let (e, p) = try sf.tensor(n)
                parts.append((e.byteCount, p))
                total += e.byteCount
            }
            let buf = try CudaBuffer(bytes: total)
            var dstOff = 0
            for (len, ptr) in parts {
                var off = 0
                while off < len {
                    let chunk = min(staging.byteCount, len - off)
                    memcpy(staging.rawPtr, ptr.advanced(by: off), chunk)
                    try buf.copyFromHostAsync(staging.rawPtr, bytes: chunk, dstOffset: dstOff + off, on: stream)
                    try stream.synchronize()
                    off += chunk
                }
                dstOff += len
            }
            bytesSum &+= UInt64(total)
            return buf
        }

        self.fc = try upload("fc.weight")
        self.hiddenNorm = try upload("hidden_norm.weight")
        self.finalNorm = try upload("norm.weight")
        self.predCodebook = try upload("candidate_selector.predecessor_codebook")
        self.succCodebook = try upload("candidate_selector.successor_codebook")
        self.hiddenProj = try upload("candidate_selector.hidden_projection.weight")

        var ls: [DFlash2LayerWeights] = []
        ls.reserveCapacity(Self.numLayers)
        for l in 0..<Self.numLayers {
            let p = "layers.\(l)"
            ls.append(DFlash2LayerWeights(
                inputLayernorm: try upload("\(p).input_layernorm.weight"),
                postAttentionLayernorm: try upload("\(p).post_attention_layernorm.weight"),
                attnConvBase: try upload("\(p).attention_conv.base_kernel"),
                attnConvProj: try upload("\(p).attention_conv.kernel_projection.weight"),
                mlpConvBase: try upload("\(p).mlp_conv.base_kernel"),
                mlpConvProj: try upload("\(p).mlp_conv.kernel_projection.weight"),
                qkvProj: try uploadStacked([
                    "\(p).self_attn.q_proj.weight",
                    "\(p).self_attn.k_proj.weight",
                    "\(p).self_attn.v_proj.weight",
                ]),
                oProj: try upload("\(p).self_attn.o_proj.weight"),
                qNorm: try upload("\(p).self_attn.q_norm.weight"),
                kNorm: try upload("\(p).self_attn.k_norm.weight"),
                gateUpProj: try uploadStacked([
                    "\(p).mlp.gate_proj.weight",
                    "\(p).mlp.up_proj.weight",
                ]),
                downProj: try upload("\(p).mlp.down_proj.weight")
            ))
        }
        self.layers = ls
        self.totalWeightBytes = bytesSum

        // Draft sliding-window KV rings
        let ringBytes = Self.ringSize * 2 * 128 * 2
        var kr: [CudaBuffer] = []
        var vr: [CudaBuffer] = []
        for _ in 0..<Self.numLayers {
            kr.append(try CudaBuffer(bytes: ringBytes))
            vr.append(try CudaBuffer(bytes: ringBytes))
        }
        self.kRings = kr
        self.vRings = vr

        // Scratch allocations
        self.ctxProjected = try CudaBuffer(bytes: maxCtxBatch * Self.hiddenSize * 2)
        self.ctxNormed = try CudaBuffer(bytes: maxCtxBatch * Self.hiddenSize * 2)
        self.ctxKV = try CudaBuffer(bytes: maxCtxBatch * 512 * 2)
        self.ctxMetaDev = try CudaBuffer(bytes: 2 * 4)
        self.ctxMetaHost = try PinnedBuffer(bytes: 2 * 4)

        self.blkX = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkRes = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkNorm = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkConvCoeffs = try CudaBuffer(bytes: Self.blockSize * 512 * 2)
        self.blkConvOut = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkQkv = try CudaBuffer(bytes: Self.blockSize * 2560 * 2)
        self.blkQRot = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkKRot = try CudaBuffer(bytes: Self.blockSize * 256 * 2)
        self.blkAttnOut = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkOOut = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.blkGateUp = try CudaBuffer(bytes: Self.blockSize * (2 * Self.intermediateSize) * 2)
        self.blkGateAct = try CudaBuffer(bytes: Self.blockSize * Self.intermediateSize * 2)
        self.blkMlpOut = try CudaBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.draftMetaDev = try CudaBuffer(bytes: 2 * 4)
        self.draftMetaHost = try PinnedBuffer(bytes: 2 * 4)

        self.unaryLogitsFull = try CudaBuffer(bytes: Self.numProposals * 248_320 * 4)
        self.topkTmpVals = try CudaBuffer(bytes: Self.numProposals * 2048 * 4)
        self.topkTmpIds = try CudaBuffer(bytes: Self.numProposals * 2048 * 4)
        self.topkVals = try CudaBuffer(bytes: Self.numProposals * Self.selectorTopK * 4)
        self.topkIds = try CudaBuffer(bytes: Self.numProposals * Self.selectorTopK * 4)
        self.hProjOut = try CudaBuffer(bytes: Self.numProposals * Self.selectorRank * 2)
        self.latticeScores = try CudaBuffer(bytes: Self.numProposals * Self.selectorTopK * Self.selectorTopK * 4)

        self.hostEmbedStage = try PinnedBuffer(bytes: Self.blockSize * Self.hiddenSize * 2)
        self.hostCandIds = try PinnedBuffer(bytes: Self.numProposals * Self.selectorTopK * 4)
        self.hostScores = try PinnedBuffer(bytes: Self.numProposals * Self.selectorTopK * Self.selectorTopK * 4)
    }

    public func resetCache() {
        materializedCtxLen = 0
    }

    /// Projects concatenated target aux hidden states `[count, 10240]` BF16 -> `hidden_norm` ->
    /// materializes K (with k_norm + full RoPE-128) & V into all 5 draft KV rings at `[startPos ..< startPos+count)`.
    public func materializeContextKV(
        auxHiddenConcat: QwenDevicePtr,
        startPos: Int,
        count: Int,
        kernels: BlackwellKernels,
        cublas: CublasHandle,
        stream: CudaStream
    ) throws {
        if count <= 0 { return }
        // Fast CUDA-Graphed path for speculative decode commit (1 <= count <= 8, replaces 22 eager launches with 1!)
        if count <= Self.blockSize {
            ctxMetaHost.typed(UInt32.self)[0] = UInt32(startPos)
            try ctxMetaDev.copyFromHostAsync(ctxMetaHost.rawPtr, bytes: 4, on: stream)

            func enqueueCtxChunk() throws {
                try kernels.linearBF16(
                    cublas: cublas, w: fc.ptr, x: auxHiddenConcat, y: ctxProjected.ptr,
                    m: Self.hiddenSize, k: 10240, t: count, stream: stream
                )
                try kernels.stdRmsnorm(
                    x: ctxProjected.ptr, w: hiddenNorm.ptr, out: ctxNormed.ptr,
                    numGroups: 1, groupSize: Self.hiddenSize, t: count, eps: Self.eps, stream: stream
                )
                for l in 0..<Self.numLayers {
                    let lw = layers[l]
                    // Fused K+V projection [512, 2048] (contiguous at lw.kProjPtr inside lw.qkvProj!)
                    try kernels.linearBF16(cublas: cublas, w: lw.kProjPtr, x: ctxNormed.ptr, y: ctxKV.ptr, m: 512, k: Self.hiddenSize, t: count, stream: stream)
                    try kernels.dflashNormRope128V2(
                        src: ctxKV.ptr, normW: lw.kNorm.ptr, dst: kRings[l].ptr,
                        metaPtr: ctxMetaDev.ptr, startPosImm: 0, inStride: 512, inOffset: 0,
                        numHeads: 2, t: count, ringSize: Self.ringSize,
                        ropeTheta: Self.ropeTheta, eps: Self.eps, stream: stream
                    )
                    try kernels.dflashStoreVRingV2(
                        vSrc: ctxKV.ptr, vRing: vRings[l].ptr,
                        metaPtr: ctxMetaDev.ptr, startPosImm: 0, inStride: 512, inOffset: 256,
                        numKvHeads: 2, t: count, ringSize: Self.ringSize, stream: stream
                    )
                }
            }

            if let cached = ctxGraphs[count], cached.auxPtr == auxHiddenConcat {
                try cached.graph.launch(on: stream)
            } else {
                try enqueueCtxChunk()
                try stream.synchronize()
                if let g = try? CudaGraphExec.capture(on: stream, enqueueCtxChunk) {
                    ctxGraphs[count] = (auxHiddenConcat, g)
                }
            }
            materializedCtxLen = startPos + count
            return
        }

        var done = 0
        while done < count {
            let chunk = min(maxCtxBatch, count - done)
            let srcOff = auxHiddenConcat &+ UInt64(done * 10240 * 2)

            try kernels.linearBF16(
                cublas: cublas, w: fc.ptr, x: srcOff, y: ctxProjected.ptr,
                m: Self.hiddenSize, k: 10240, t: chunk, stream: stream
            )
            try kernels.stdRmsnorm(
                x: ctxProjected.ptr, w: hiddenNorm.ptr, out: ctxNormed.ptr,
                numGroups: 1, groupSize: Self.hiddenSize, t: chunk, eps: Self.eps, stream: stream
            )

            for l in 0..<Self.numLayers {
                let lw = layers[l]
                try kernels.linearBF16(cublas: cublas, w: lw.kProjPtr, x: ctxNormed.ptr, y: ctxKV.ptr, m: 512, k: Self.hiddenSize, t: chunk, stream: stream)
                try kernels.dflashNormRope128V2(
                    src: ctxKV.ptr, normW: lw.kNorm.ptr, dst: kRings[l].ptr,
                    metaPtr: 0, startPosImm: startPos + done, inStride: 512, inOffset: 0,
                    numHeads: 2, t: chunk, ringSize: Self.ringSize,
                    ropeTheta: Self.ropeTheta, eps: Self.eps, stream: stream
                )
                try kernels.dflashStoreVRingV2(
                    vSrc: ctxKV.ptr, vRing: vRings[l].ptr,
                    metaPtr: 0, startPosImm: startPos + done, inStride: 512, inOffset: 256,
                    numKvHeads: 2, t: chunk, ringSize: Self.ringSize, stream: stream
                )
            }
            done += chunk
        }
        materializedCtxLen = startPos + count
    }

    /// Runs ONE parallel 8-token DFlash2 block forward pass + Rank-256 Candidate Path Selector -> 7 draft tokens!
    public func draftBlock(
        anchorToken: Int32,
        anchorPos: Int,
        targetWeights: Qwen4Weights,
        kernels: BlackwellKernels,
        cublas: CublasHandle,
        stream: CudaStream,
        temperature: Float,
        rng: inout SplitMix64Rng
    ) throws -> DFlash2DraftResult {
        let t0 = DispatchTime.now().uptimeNanoseconds

        // 1. Build 8-token draft input [anchorToken, MASK, MASK, MASK, MASK, MASK, MASK, MASK] + update 8B metadata
        var blockIds = [Int32](repeating: Self.maskTokenId, count: Self.blockSize)
        blockIds[0] = anchorToken
        try targetWeights.gatherEmbeddingsToDevice(
            tokenIds: blockIds,
            hostScratch: hostEmbedStage,
            deviceDst: blkX,
            stream: stream
        )
        let metaPtr = draftMetaHost.typed(UInt32.self)
        metaPtr[0] = UInt32(anchorPos)
        metaPtr[1] = UInt32(bitPattern: anchorToken)
        try draftMetaDev.copyFromHostAsync(draftMetaHost.rawPtr, bytes: 8, on: stream)

        // 2. Capture or Replay ONE single CUDA Graph covering all 5 layers + lm_head + topk16 + selector lattice!
        func enqueueDraftBody() throws {
            for l in 0..<Self.numLayers {
                let lw = layers[l]
                try CudaBuffer.copyDeviceToDeviceAsync(dst: blkRes.ptr, src: blkX.ptr, bytes: Self.blockSize * Self.hiddenSize * 2, on: stream)
                try kernels.stdRmsnorm(x: blkX.ptr, w: lw.inputLayernorm.ptr, out: blkNorm.ptr, numGroups: 1, groupSize: Self.hiddenSize, t: Self.blockSize, eps: Self.eps, stream: stream)

                try kernels.linearBF16(cublas: cublas, w: lw.attnConvProj.ptr, x: blkNorm.ptr, y: blkConvCoeffs.ptr, m: 512, k: Self.hiddenSize, t: Self.blockSize, stream: stream)
                try kernels.dflashGroupedConv(x: blkNorm.ptr, coeffs: blkConvCoeffs.ptr, baseKernel: lw.attnConvBase.ptr, out: blkConvOut.ptr, hiddenDim: Self.hiddenSize, groupSize: 16, blockSize: Self.blockSize, side: 0, t: Self.blockSize, stream: stream)

                // Fused QKV [2560, 2048]
                try kernels.linearBF16(cublas: cublas, w: lw.qkvProj.ptr, x: blkConvOut.ptr, y: blkQkv.ptr, m: 2560, k: Self.hiddenSize, t: Self.blockSize, stream: stream)

                // Q/K 1-centered norm + full RoPE-128 reading anchorPos from GPU metadata!
                try kernels.dflashNormRope128V2(src: blkQkv.ptr, normW: lw.qNorm.ptr, dst: blkQRot.ptr, metaPtr: draftMetaDev.ptr, startPosImm: 0, inStride: 2560, inOffset: 0, numHeads: 16, t: Self.blockSize, ringSize: 0, ropeTheta: Self.ropeTheta, eps: Self.eps, stream: stream)
                try kernels.dflashNormRope128V2(src: blkQkv.ptr, normW: lw.kNorm.ptr, dst: blkKRot.ptr, metaPtr: draftMetaDev.ptr, startPosImm: 0, inStride: 2560, inOffset: 2048, numHeads: 2, t: Self.blockSize, ringSize: 0, ropeTheta: Self.ropeTheta, eps: Self.eps, stream: stream)

                try kernels.dflashSlidingAttnV2(
                    qBlk: blkQRot.ptr, kBlk: blkKRot.ptr, vBlkSrc: blkQkv.ptr,
                    kRing: kRings[l].ptr, vRing: vRings[l].ptr, out: blkAttnOut.ptr,
                    metaPtr: draftMetaDev.ptr, vStride: 2560, vOffset: 2304,
                    blockSize: Self.blockSize, ringSize: Self.ringSize, slidingWindow: Self.slidingWindow,
                    stream: stream
                )

                try kernels.linearBF16(cublas: cublas, w: lw.oProj.ptr, x: blkAttnOut.ptr, y: blkOOut.ptr, m: Self.hiddenSize, k: 2048, t: Self.blockSize, stream: stream)
                try kernels.dflashGroupedConv(x: blkOOut.ptr, coeffs: blkConvCoeffs.ptr, baseKernel: lw.attnConvBase.ptr, out: blkConvOut.ptr, hiddenDim: Self.hiddenSize, groupSize: 16, blockSize: Self.blockSize, side: 1, t: Self.blockSize, stream: stream)
                try kernels.addInplace(dst: blkRes.ptr, src: blkConvOut.ptr, count: Self.blockSize * Self.hiddenSize, stream: stream)

                try kernels.stdRmsnorm(x: blkRes.ptr, w: lw.postAttentionLayernorm.ptr, out: blkNorm.ptr, numGroups: 1, groupSize: Self.hiddenSize, t: Self.blockSize, eps: Self.eps, stream: stream)
                try kernels.linearBF16(cublas: cublas, w: lw.mlpConvProj.ptr, x: blkNorm.ptr, y: blkConvCoeffs.ptr, m: 512, k: Self.hiddenSize, t: Self.blockSize, stream: stream)
                try kernels.dflashGroupedConv(x: blkNorm.ptr, coeffs: blkConvCoeffs.ptr, baseKernel: lw.mlpConvBase.ptr, out: blkConvOut.ptr, hiddenDim: Self.hiddenSize, groupSize: 16, blockSize: Self.blockSize, side: 0, t: Self.blockSize, stream: stream)

                // Fused SwiGLU MLP gateUp [12288, 2048] -> siluMulStrided -> downProj
                try kernels.linearBF16(cublas: cublas, w: lw.gateUpProj.ptr, x: blkConvOut.ptr, y: blkGateUp.ptr, m: 2 * Self.intermediateSize, k: Self.hiddenSize, t: Self.blockSize, stream: stream)
                try kernels.siluMulStrided(gateUp: blkGateUp.ptr, out: blkGateAct.ptr, inter: Self.intermediateSize, t: Self.blockSize, stream: stream)
                try kernels.linearBF16(cublas: cublas, w: lw.downProj.ptr, x: blkGateAct.ptr, y: blkMlpOut.ptr, m: Self.hiddenSize, k: Self.intermediateSize, t: Self.blockSize, stream: stream)

                try kernels.dflashGroupedConv(x: blkMlpOut.ptr, coeffs: blkConvCoeffs.ptr, baseKernel: lw.mlpConvBase.ptr, out: blkConvOut.ptr, hiddenDim: Self.hiddenSize, groupSize: 16, blockSize: Self.blockSize, side: 1, t: Self.blockSize, stream: stream)
                try kernels.addBf16(a: blkRes.ptr, b: blkConvOut.ptr, out: blkX.ptr, count: Self.blockSize * Self.hiddenSize, stream: stream)
            }

            let predHiddenSrc = blkX.offset(1 * Self.hiddenSize * 2)
            let predHiddenNorm = blkNorm.ptr
            try kernels.stdRmsnorm(x: predHiddenSrc, w: finalNorm.ptr, out: predHiddenNorm, numGroups: 1, groupSize: Self.hiddenSize, t: Self.numProposals, eps: Self.eps, stream: stream)

            try kernels.rankHead(
                cublas: cublas, w: targetWeights.lmHead.ptr, x: predHiddenNorm, logits: unaryLogitsFull.ptr,
                vocab: targetWeights.config.vocabSize, hidden: Self.hiddenSize, t: Self.numProposals,
                k: Self.selectorTopK, ids: topkIds.ptr, stream: stream
            ) {
                try kernels.topk16Rows(
                    logits: unaryLogitsFull.ptr, tmpVals: topkTmpVals.ptr, tmpIds: topkTmpIds.ptr,
                    outVals: topkVals.ptr, outIds: topkIds.ptr,
                    rows: Self.numProposals, vocabSize: targetWeights.config.vocabSize, stream: stream
                )
            }
            try kernels.linearBF16(
                cublas: cublas, w: hiddenProj.ptr, x: predHiddenNorm, y: hProjOut.ptr,
                m: Self.selectorRank, k: Self.hiddenSize, t: Self.numProposals, stream: stream
            )
            try kernels.dflashSelectorLatticeV2(
                predCb: predCodebook.ptr, succCb: succCodebook.ptr, hProj: hProjOut.ptr,
                candIds: topkIds.ptr, unaryLogits: topkVals.ptr,
                metaPtr: draftMetaDev.ptr, outScores: latticeScores.ptr,
                slots: Self.numProposals, stream: stream
            )
        }

        if draftGraph == nil || draftGraphLmHeadPtr != targetWeights.lmHead.ptr {
            // Warmup once before capture (cuBLAS workspace init) then capture graph!
            try enqueueDraftBody()
            try stream.synchronize()
            if let g = try? CudaGraphExec.capture(on: stream, enqueueDraftBody) {
                draftGraph = g
                draftGraphLmHeadPtr = targetWeights.lmHead.ptr
            }
        } else {
            try draftGraph!.launch(on: stream)
        }

        // 6. Copy ONLY 7*16 IDs (448 bytes) + 7*16*16 scores (7 KB) to host & walk path!
        try topkIds.copyToHostAsync(hostCandIds.rawPtr, bytes: Self.numProposals * Self.selectorTopK * 4, on: stream)
        try latticeScores.copyToHostAsync(hostScores.rawPtr, bytes: Self.numProposals * Self.selectorTopK * Self.selectorTopK * 4, on: stream)
        try stream.synchronize()

        let candPtr = hostCandIds.typed(Int32.self)
        let scorePtr = hostScores.typed(Float.self)

        var candIds2D: [[Int32]] = []
        candIds2D.reserveCapacity(Self.numProposals)
        for e in 0..<Self.numProposals {
            var row = [Int32](repeating: 0, count: Self.selectorTopK)
            for c in 0..<Self.selectorTopK { row[c] = candPtr[e * Self.selectorTopK + c] }
            candIds2D.append(row)
        }

        var draftTokens = [Int32](repeating: 0, count: Self.numProposals)
        var qRows: [[Float]] = []
        qRows.reserveCapacity(Self.numProposals)

        let isGreedy = temperature <= 1e-5
        var prevCandIdx = 0
        var prefixChance: Float = 1, firstFour: Float = 1, tail: Float = 0

        for e in 0..<Self.numProposals {
            let pIdx = (e == 0) ? 0 : prevCandIdx
            let rowOff = (e * Self.selectorTopK + pIdx) * Self.selectorTopK

            if isGreedy {
                var bestC = 0
                var bestV = scorePtr[rowOff]
                for c in 1..<Self.selectorTopK {
                    let v = scorePtr[rowOff + c]
                    if v > bestV { bestV = v; bestC = c }
                }
                // A conservative estimate of the benefit of verifying slots
                // 5...8. This only schedules work. The target still decides
                // every emitted token, including the bonus prediction.
                var mass: Float = 0
                for j in 0..<Self.selectorTopK { mass += expf(scorePtr[rowOff + j] - bestV) }
                prefixChance /= max(mass, 1)
                if e < 3 { firstFour += prefixChance } else { tail += prefixChance }
                prevCandIdx = bestC
                draftTokens[e] = candIds2D[e][bestC]
                var oneHot = [Float](repeating: 0.0, count: Self.selectorTopK)
                oneHot[bestC] = 1.0
                qRows.append(oneHot)
            } else {
                // Softmax(scores / temp) over K=16 candidates
                let invT = 1.0 / temperature
                var maxS: Float = -1e30
                for c in 0..<Self.selectorTopK {
                    let s = scorePtr[rowOff + c] * invT
                    if s > maxS { maxS = s }
                }
                var probs = [Float](repeating: 0, count: Self.selectorTopK)
                var sumP: Float = 0
                for c in 0..<Self.selectorTopK {
                    let p = expf(scorePtr[rowOff + c] * invT - maxS)
                    probs[c] = p
                    sumP += p
                }
                let invSum = 1.0 / max(sumP, 1e-12)
                for c in 0..<Self.selectorTopK { probs[c] *= invSum }

                let u = rng.nextUniformFloat()
                var cdf: Float = 0
                var chosen = Self.selectorTopK - 1
                for c in 0..<Self.selectorTopK {
                    cdf += probs[c]
                    if u < cdf { chosen = c; break }
                }
                prevCandIdx = chosen
                draftTokens[e] = candIds2D[e][chosen]
                qRows.append(probs)
            }
        }

        let draftMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
        return DFlash2DraftResult(
            draftTokens: draftTokens,
            candidateIds: candIds2D,
            proposalProbs: qRows,
            draftMs: draftMs, expectedTailGain: tail / firstFour
        )
    }
}

/// Fast deterministic SplitMix64 PRNG for reproducible speculative sampling.
public struct SplitMix64Rng: Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
    }

    @inline(__always)
    public mutating func nextU64() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    @inline(__always)
    public mutating func nextUniformFloat() -> Float {
        Float(nextU64() >> 40) * (1.0 / 16777216.0)
    }
}
