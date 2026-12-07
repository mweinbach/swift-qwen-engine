import Foundation
import Dispatch
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenCUDA
import QwenTokenizer
import QwenNGram

// MARK: - Multi-Slot GPU Batched Inference Extension on Qwen4Engine

extension Qwen4Engine {
    /// Helper to resolve VRAM or pinned-DDR5 expert pointers for arbitrary batch size `t`.
    private func resolveExpertPointers(
        moe: MoENVFP4Weights,
        t: Int
    ) throws -> (guFp4: QwenDevicePtr, guSc: QwenDevicePtr, guGs: QwenDevicePtr, dnFp4: QwenDevicePtr, dnSc: QwenDevicePtr, dnGs: QwenDevicePtr) {
        let cfg = weights.config
        switch moe.experts {
        case let .vram(guFp4, guSc, guGs, dnFp4, dnSc, dnGs):
            return (guFp4.ptr, guSc.ptr, guGs.ptr, dnFp4.ptr, dnSc.ptr, dnGs.ptr)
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
            return (stage.gateUpFp4.ptr, stage.gateUpScales.ptr, guGs.ptr, stage.downFp4.ptr, stage.downScales.ptr, dnGs.ptr)
        }
    }

    /// Prefills `tokens` into a specific `SequenceSlotState` (supports chunked prefill up to `state.maxSeqLen`).
    /// Returns the number of prompt tokens reused from `PrefixStateCache`.
    @discardableResult
    private func prefillIntoSlot(
        slot: SequenceSlotState,
        tokens: [Int32],
        sparseGroupBudget: Int = 512
    ) throws -> Int {
        let cfg = weights.config
        let hcDim = cfg.hcCount * cfg.hiddenSize
        var pos = 0
        var cachedCount = 0

        if enablePrefixCache, let hit = prefixCache.lookup(for: tokens, requireDFlashRings: false) {
            try prefixCache.restore(entry: hit, into: slot, ngram: ngram, dflash: nil, stream: stream)
            pos = hit.prefixLen
            cachedCount = hit.prefixLen
        } else {
            try slot.reset(eosTokenId: Int64(tokenizer.eosTokenId), on: stream)
            ngram.restoreContext(slot.ngramPrevContext)
        }

        let sharedBoundary: Int? = enablePrefixCache ? findSharedPrefixBoundary(in: tokens) : nil
        var capturedBoundary = false

        while pos < tokens.count {
            var chunkEnd = min(tokens.count, pos + state.maxBatch)
            if let b = sharedBoundary, !capturedBoundary, pos < b && b < chunkEnd {
                chunkEnd = b
            }
            let chunk = Array(tokens[pos..<chunkEnd])
            let t = chunk.count
            let isLast = (chunkEnd == tokens.count)

            ngram.startPrefetch(inputIds: chunk, updateContext: true)
            try state.waitForPrefillUpload()
            try weights.gatherEmbeddingsToDevice(
                tokenIds: chunk, hostScratch: state.hostEmbedStage, deviceDst: state.tokEmbed, stream: stream
            )
            try kernels.broadcastHc(
                src: state.tokEmbed.ptr, dst: state.hyperStates.ptr,
                hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream
            )

            for l in 0..<cfg.numLayers {
                let lw = weights.layers[l]
                if let ple = lw.ple {
                    let pleHost = try ngram.waitPrefetch()
                    memcpy(state.pleEmbedHost.rawPtr, pleHost.baseAddress!, t * cfg.hiddenSize * 2)
                    try state.pleEmbedDev.copyFromHostAsync(state.pleEmbedHost.rawPtr, bytes: t * cfg.hiddenSize * 2, on: stream)
                    if !isLast { try state.markPrefillUpload(on: stream) }
                    try kernels.linearBF16(cublas: cublas, w: ple.keyProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleKey.ptr, m: hcDim, k: cfg.hiddenSize, t: t, stream: stream)
                    try kernels.linearBF16(cublas: cublas, w: ple.valueProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleVal.ptr, m: cfg.hiddenSize, k: cfg.hiddenSize, t: t, stream: stream)
                    try kernels.qwen4Rmsnorm(x: state.pleKey.ptr, w: ple.normKey.ptr, out: state.pleKeyNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                    try kernels.qwen4Rmsnorm(x: state.hyperStates.ptr, w: ple.normQuery.ptr, out: state.pleQueryNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                    try kernels.pleGate(keyNormed: state.pleKeyNorm.ptr, queryNormed: state.pleQueryNorm.ptr, value: state.pleVal.ptr, gatedOut: state.pleGated.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream)
                    try kernels.qwen4Rmsnorm(x: state.pleGated.ptr, w: ple.normConv.ptr, out: state.pleGatedNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: t, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                    try kernels.causalConv1dSilu(
                        x: state.pleGatedNorm.ptr, convState: slot.pleConvState.ptr, convSnaps: 0,
                        weight: ple.conv1d.ptr, out: state.pleConvOut.ptr,
                        cDim: hcDim, tLen: t, kernelSize: cfg.pleConvKernelSize, dilation: cfg.pleConvDilation, stream: stream
                    )
                    try kernels.addInplace(dst: state.pleGated.ptr, src: state.pleConvOut.ptr, count: t * hcDim, stream: stream)
                    try kernels.addInplace(dst: state.hyperStates.ptr, src: state.pleGated.ptr, count: t * hcDim, stream: stream)
                }

                try runHyperConnectionMix(hc: lw.attnHC, t: t, computeInject: true)

                switch lw.mixer {
                case let .linear(gdn):
                    let li = state.linearIndexForLayer[l]
                    try kernels.deltaNetInputs(
                        cublas: cublas, wQkvZ: gdn.inProjQkvZ.ptr, wAB: gdn.inProjAB.ptr,
                        x: state.mixedIn.ptr, qkvZ: state.gdnQkvZ.ptr, ab: state.gdnAB.ptr,
                        hiddenDim: cfg.hiddenSize, t: t, stream: stream
                    )
                    try kernels.causalConv1dSiluStrided(
                        x: state.gdnQkvZ.ptr, convState: slot.gdnConvStates[li].ptr, convSnaps: 0,
                        weight: gdn.conv1d.ptr, out: state.gdnQkvConv.ptr,
                        cDim: 8192, inStride: 12_288, tLen: t, kernelSize: 4, dilation: 1, stream: stream
                    )
                    try kernels.gatedDeltaNetSplit4Fast(
                        qkv: state.gdnQkvConv.ptr, ab: state.gdnAB.ptr,
                        aLog: gdn.aLog.ptr, dtBias: gdn.dtBias.ptr,
                        state: slot.gdnStates[li].ptr, readOnlyState: false,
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
                        qgIn: state.qsaQkvIdx.ptr, qNormW: qsa.qNorm.ptr, qOut: state.qsaQ.ptr, gateOut: state.qsaGate.ptr,
                        posPtr: 0, startPosImm: pos, inStride: 9856, t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                    )
                    try kernels.qsaPrepKvRopeStoreV2(
                        qkvIn: state.qsaQkvIdx.ptr, kNormW: qsa.kNorm.ptr, kCache: slot.kCaches[ai].ptr, vCache: slot.vCaches[ai].ptr,
                        posPtr: 0, startPosImm: pos, inStride: 9856, kOffset: 8192, vOffset: 8704,
                        t: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                    )
                    try kernels.qsaIndexerPrepV2(
                        qkvIn: state.qsaQkvIdx.ptr, qLnW: qsa.idxQLn.ptr, kLnW: qsa.idxKLn.ptr,
                        tailK: slot.idxTails[ai].ptr, tailSnaps: 0, kCompCache: slot.idxCompKCaches[ai].ptr, qIdxOut: state.qsaIdxQ.ptr,
                        posPtr: 0, startPosImm: pos, inStride: 9856, idxOffset: 9216, tLen: t, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                    )
                    let maxCompleteGroups = (pos + t) / 4
                    let useSparse = maxCompleteGroups > sparseGroupBudget
                    if useSparse {
                        try kernels.qsaIndexerScoreAndSelect(
                            qIdx: state.qsaIdxQ.ptr, kCompCache: slot.idxCompKCaches[ai].ptr,
                            scoresBuf: state.qsaIdxScores.ptr, topkGroupsOut: state.qsaTopkGroups.ptr,
                            startPos: pos, t: t, maxGroups: maxCompleteGroups, groupBudget: sparseGroupBudget, stream: stream
                        )
                    }
                    try kernels.qsaAttentionGatedV2(
                        q: state.qsaQ.ptr, gate: state.qsaGate.ptr, kCache: slot.kCaches[ai].ptr, vCache: slot.vCaches[ai].ptr,
                        topkGroups: state.qsaTopkGroups.ptr, out: state.qsaAttnOut.ptr,
                        posPtr: 0, startPosImm: pos, t: t, groupBudget: sparseGroupBudget, useSparse: useSparse, stream: stream
                    )
                    try kernels.linearBF16(cublas: cublas, w: qsa.oProj.ptr, x: state.qsaAttnOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: t, stream: stream)
                }

                try kernels.hcInjectAdd(hyperStates: state.hyperStates.ptr, blockOut: state.mixerOut.ptr, injectLogits: state.injectLogits.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream)
                try runHyperConnectionMix(hc: lw.mlpHC, t: t, computeInject: true)

                let moe = lw.moe
                try kernels.moePreprojFused(cublas: cublas, wPre: moe.moePreProj.ptr, x: state.mixedIn.ptr, routerLogits: state.routerLogits.ptr, sharedInter: state.sharedGate.ptr, sharedGateLogit: state.sharedGateLogit.ptr, gateUpScratch: state.hcMixUp.ptr, kDim: cfg.hiddenSize, t: t, stream: stream)
                try kernels.routerTopk8(logits: state.routerLogits.ptr, outIds: state.expertIds.ptr, outWeights: state.expertWeights.ptr, t: t, stream: stream)
                try kernels.sharedDownFast(cublas: cublas, wDown: moe.sharedDownProj.ptr, xInter: state.sharedGate.ptr, out: state.sharedOut.ptr, hiddenDim: cfg.hiddenSize, t: t, stream: stream)

                let ep = try resolveExpertPointers(moe: moe, t: t)
                if t >= 2 && t <= 512 && cfg.hiddenSize == 2048 && cfg.moeIntermediateSize == 512 && cfg.numExpertsPerTok == 8 {
                    try kernels.moeBuildExpertGroups(expertIds: state.expertIds.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, totalPairs: t * 8, stream: stream)
                    try kernels.nvfp4MoeGateUpSiluGrouped(x: state.mixedIn.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, gateUpFp4: ep.guFp4, gateUpScales: ep.guSc, gateUpGscale: ep.guGs, outInter: state.moeInter.ptr, t: t, scaleLayout: moe.scaleLayout, stream: stream)
                    try kernels.nvfp4MoeDownGrouped(inter: state.moeInter.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, expertWeights: state.expertWeights.ptr, downFp4: ep.dnFp4, downScales: ep.dnSc, downGscale: ep.dnGs, partialOut: state.moeDownPartial.ptr, sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr, out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize, t: t, scaleLayout: moe.scaleLayout, stream: stream)
                } else {
                    try kernels.nvfp4MoeGateUpSilu(x: state.mixedIn.ptr, expertIds: state.expertIds.ptr, gateUpFp4: ep.guFp4, gateUpScales: ep.guSc, gateUpGscale: ep.guGs, outInter: state.moeInter.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: t, scaleLayout: moe.scaleLayout, stream: stream)
                    try kernels.nvfp4MoeDownReduce(inter: state.moeInter.ptr, expertIds: state.expertIds.ptr, expertWeights: state.expertWeights.ptr, downFp4: ep.dnFp4, downScales: ep.dnSc, downGscale: ep.dnGs, sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr, out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: t, scaleLayout: moe.scaleLayout, stream: stream)
                }
                try kernels.hcInjectAdd(hyperStates: state.hyperStates.ptr, blockOut: state.moeOut.ptr, injectLogits: state.injectLogits.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: t, stream: stream)
            }

            if isLast {
                try runHyperConnectionMix(hc: weights.finalHCMixer, t: t, computeInject: false)
                let xOff = state.mixedIn.offset((t - 1) * cfg.hiddenSize * 2)
                try kernels.linearBF16(cublas: cublas, w: weights.lmHead.ptr, x: xOff, y: state.logits.ptr, m: cfg.vocabSize, k: cfg.hiddenSize, t: 1, yIsF32: true, stream: stream)
            }
            pos = chunkEnd
            slot.seqLen = pos
            if let b = sharedBoundary, !capturedBoundary, pos == b {
                capturedBoundary = true
                try? prefixCache.capture(
                    tokens: Array(tokens[0..<pos]),
                    slot: slot,
                    ngramContext: ngram.saveContext(),
                    dflash: nil,
                    stream: stream
                )
            }
        }
        slot.ngramPrevContext = ngram.saveContext()
        return cachedCount
    }

    /// Uploads device pointer tables for the currently active slots (only re-uploaded when active slot set changes!).
    private func uploadBatchPointerTables(activeSlots: [SequenceSlotState]) throws {
        let b = activeSlots.count
        let cap = state.maxBatchSlotsCap
        let hostPtr = state.batchPtrsHost.typed(UInt64.self)

        // Layout in batchPtrsHost:
        // [0 ..< 30*cap]: gdnStates
        // [30*cap ..< 60*cap]: gdnConvStates
        // [60*cap ..< 61*cap]: pleConvState
        // [61*cap ..< 71*cap]: kCaches
        // [71*cap ..< 81*cap]: vCaches
        // [81*cap ..< 91*cap]: idxTails
        // [91*cap ..< 101*cap]: idxCompKCaches
        for li in 0..<30 {
            for s in 0..<b {
                hostPtr[li * cap + s] = activeSlots[s].gdnStates[li].ptr
                hostPtr[(30 + li) * cap + s] = activeSlots[s].gdnConvStates[li].ptr
            }
        }
        for s in 0..<b {
            hostPtr[60 * cap + s] = activeSlots[s].pleConvState.ptr
        }
        for ai in 0..<10 {
            for s in 0..<b {
                hostPtr[(61 + ai) * cap + s] = activeSlots[s].kCaches[ai].ptr
                hostPtr[(71 + ai) * cap + s] = activeSlots[s].vCaches[ai].ptr
                hostPtr[(81 + ai) * cap + s] = activeSlots[s].idxTails[ai].ptr
                hostPtr[(91 + ai) * cap + s] = activeSlots[s].idxCompKCaches[ai].ptr
            }
        }
        let raw = state.batchPtrsHost.rawPtr
        try state.batchGdnPtrsDev.copyFromHostAsync(raw.advanced(by: 0), bytes: 30 * cap * 8, on: stream)
        try state.batchGdnConvPtrsDev.copyFromHostAsync(raw.advanced(by: 30 * cap * 8), bytes: 30 * cap * 8, on: stream)
        try state.batchPleConvPtrsDev.copyFromHostAsync(raw.advanced(by: 60 * cap * 8), bytes: cap * 8, on: stream)
        try state.batchKCachePtrsDev.copyFromHostAsync(raw.advanced(by: 61 * cap * 8), bytes: 10 * cap * 8, on: stream)
        try state.batchVCachePtrsDev.copyFromHostAsync(raw.advanced(by: 71 * cap * 8), bytes: 10 * cap * 8, on: stream)
        try state.batchIdxTailPtrsDev.copyFromHostAsync(raw.advanced(by: 81 * cap * 8), bytes: 10 * cap * 8, on: stream)
        try state.batchIdxCompPtrsDev.copyFromHostAsync(raw.advanced(by: 91 * cap * 8), bytes: 10 * cap * 8, on: stream)
    }

    /// Runs ONE true GPU-batched 40-layer forward pass for `B` independent active sequences simultaneously!
    /// Reads all 4.32 GiB of dense BF16 + lm_head weights ONCE across all `B` sequences!
    private func forwardBatchedDecodeStep(
        activeSlots: [SequenceSlotState],
        tokens: [Int32],
        allGreedy: Bool
    ) throws {
        let b = activeSlots.count
        let cfg = weights.config
        let hcDim = cfg.hcCount * cfg.hiddenSize
        let cap = state.maxBatchSlotsCap

        // 0. Compute per-slot n-gram indices and launch ONE Queue-Depth-64 async NVMe prefetch for all B sequences!
        var allRowIndices: [UInt32] = []
        allRowIndices.reserveCapacity(b * SSDNGramStore.numHeads)
        for i in 0..<b {
            var ctx = activeSlots[i].ngramPrevContext
            let rows = ngram.computeSingleTokenRows(tokenId: tokens[i], prevCtx: &ctx)
            activeSlots[i].ngramPrevContext = ctx
            allRowIndices.append(contentsOf: rows)
        }
        ngram.startPrefetchBatch(rowIndices: allRowIndices, tokenCount: b)

        // Upload per-slot positions [B]
        let posHost = state.batchPosHost.typed(UInt32.self)
        for i in 0..<b { posHost[i] = UInt32(activeSlots[i].seqLen) }
        try state.batchPosDev.copyFromHostAsync(state.batchPosHost.rawPtr, bytes: b * 4, on: stream)

        // 1. Gather embeddings for all B tokens -> broadcast across 4 HC streams
        try weights.gatherEmbeddingsToDevice(
            tokenIds: tokens, hostScratch: state.hostEmbedStage, deviceDst: state.tokEmbed, stream: stream
        )

        // 2. Helper to enqueue one batched transformer layer (100% CUDA-Graph safe for Layers 1..39!)
        func enqueueBatchLayer(_ l: Int) throws {
            let lw = weights.layers[l]

            if let ple = lw.ple {
                try kernels.linearBF16(cublas: cublas, w: ple.keyProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleKey.ptr, m: hcDim, k: cfg.hiddenSize, t: b, stream: stream)
                try kernels.linearBF16(cublas: cublas, w: ple.valueProj.ptr, x: state.pleEmbedDev.ptr, y: state.pleVal.ptr, m: cfg.hiddenSize, k: cfg.hiddenSize, t: b, stream: stream)
                try kernels.qwen4Rmsnorm(x: state.pleKey.ptr, w: ple.normKey.ptr, out: state.pleKeyNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: b, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                try kernels.qwen4Rmsnorm(x: state.hyperStates.ptr, w: ple.normQuery.ptr, out: state.pleQueryNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: b, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                try kernels.pleGate(keyNormed: state.pleKeyNorm.ptr, queryNormed: state.pleQueryNorm.ptr, value: state.pleVal.ptr, gatedOut: state.pleGated.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: b, stream: stream)
                try kernels.qwen4Rmsnorm(x: state.pleGated.ptr, w: ple.normConv.ptr, out: state.pleGatedNorm.ptr, numGroups: cfg.hcCount, groupSize: cfg.hiddenSize, t: b, weightShared: false, eps: cfg.rmsNormEps, stream: stream)
                try kernels.causalConv1dSiluBatched(
                    x: state.pleGatedNorm.ptr, convStatePtrs: state.batchPleConvPtrsDev.ptr,
                    weight: ple.conv1d.ptr, out: state.pleConvOut.ptr,
                    cDim: hcDim, inStride: hcDim, b: b, kernelSize: cfg.pleConvKernelSize, dilation: cfg.pleConvDilation, stream: stream
                )
                try kernels.addInplace(dst: state.pleGated.ptr, src: state.pleConvOut.ptr, count: b * hcDim, stream: stream)
                try kernels.addInplace(dst: state.hyperStates.ptr, src: state.pleGated.ptr, count: b * hcDim, stream: stream)
            }

            try runHyperConnectionMix(hc: lw.attnHC, t: b, computeInject: true, skipNorm: l >= 2)

            switch lw.mixer {
            case let .linear(gdn):
                let li = state.linearIndexForLayer[l]
                try kernels.deltaNetInputs(
                    cublas: cublas, wQkvZ: gdn.inProjQkvZ.ptr, wAB: gdn.inProjAB.ptr,
                    x: state.mixedIn.ptr, qkvZ: state.gdnQkvZ.ptr, ab: state.gdnAB.ptr,
                    hiddenDim: cfg.hiddenSize, t: b, stream: stream
                )
                try kernels.causalConv1dSiluBatched(
                    x: state.gdnQkvZ.ptr,
                    convStatePtrs: state.batchGdnConvPtrsDev.offset(li * cap * 8),
                    weight: gdn.conv1d.ptr, out: state.gdnQkvConv.ptr,
                    cDim: 8192, inStride: 12_288, b: b, kernelSize: 4, dilation: 1, stream: stream
                )
                try kernels.gatedDeltaNetBatched(
                    qkv: state.gdnQkvConv.ptr, ab: state.gdnAB.ptr,
                    aLog: gdn.aLog.ptr, dtBias: gdn.dtBias.ptr,
                    statePtrs: state.batchGdnPtrsDev.offset(li * cap * 8),
                    oRaw: state.gdnORaw.ptr,
                    zBase: state.gdnQkvZ.ptr, zStride: 12_288, zOffset: 8192,
                    normW: gdn.norm.ptr, out: state.gdnCoreOut.ptr,
                    b: b, eps: cfg.rmsNormEps, stream: stream
                )
                try kernels.linearBF16(cublas: cublas, w: gdn.outProj.ptr, x: state.gdnCoreOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: b, stream: stream)

            case let .sparseAttn(qsa):
                let ai = state.attnIndexForLayer[l]
                try kernels.linearBF16(cublas: cublas, w: qsa.inProjQkvIdx.ptr, x: state.mixedIn.ptr, y: state.qsaQkvIdx.ptr, m: 9856, k: cfg.hiddenSize, t: b, stream: stream)
                try kernels.qsaPrepQGateRopeBatched(
                    qgIn: state.qsaQkvIdx.ptr, qNormW: qsa.qNorm.ptr, qOut: state.qsaQ.ptr, gateOut: state.qsaGate.ptr,
                    positions: state.batchPosDev.ptr, inStride: 9856, b: b, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                )
                try kernels.qsaPrepKvRopeStoreBatched(
                    qkvIn: state.qsaQkvIdx.ptr, kNormW: qsa.kNorm.ptr,
                    kCachePtrs: state.batchKCachePtrsDev.offset(ai * cap * 8),
                    vCachePtrs: state.batchVCachePtrsDev.offset(ai * cap * 8),
                    positions: state.batchPosDev.ptr, inStride: 9856, kOffset: 8192, vOffset: 8704,
                    b: b, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                )
                try kernels.qsaIndexerPrepBatched(
                    qkvIn: state.qsaQkvIdx.ptr, qLnW: qsa.idxQLn.ptr, kLnW: qsa.idxKLn.ptr,
                    tailPtrs: state.batchIdxTailPtrsDev.offset(ai * cap * 8),
                    kCompPtrs: state.batchIdxCompPtrsDev.offset(ai * cap * 8),
                    qIdxOut: state.qsaIdxQ.ptr,
                    positions: state.batchPosDev.ptr, inStride: 9856, idxOffset: 9216,
                    b: b, ropeTheta: cfg.ropeTheta, eps: cfg.rmsNormEps, stream: stream
                )
                try kernels.qsaAttentionGatedBatched(
                    q: state.qsaQ.ptr, gate: state.qsaGate.ptr,
                    kCachePtrs: state.batchKCachePtrsDev.offset(ai * cap * 8),
                    vCachePtrs: state.batchVCachePtrsDev.offset(ai * cap * 8),
                    out: state.qsaAttnOut.ptr, positions: state.batchPosDev.ptr, b: b, stream: stream
                )
                try kernels.linearBF16(cublas: cublas, w: qsa.oProj.ptr, x: state.qsaAttnOut.ptr, y: state.mixerOut.ptr, m: cfg.hiddenSize, k: 4096, t: b, stream: stream)
            }

            try kernels.hcInjectAddRmsnorm(hyperStates: state.hyperStates.ptr, blockOut: state.mixerOut.ptr, injectLogits: state.injectLogits.ptr, nextNormW: lw.mlpHC.hcNorm.ptr, hcNormedOut: state.hcNormed.ptr, hcCount: cfg.hcCount, eps: cfg.rmsNormEps, t: b, stream: stream)
            try runHyperConnectionMix(hc: lw.mlpHC, t: b, computeInject: true, skipNorm: true)

            let moe = lw.moe
            try kernels.moePreprojFused(wPre: moe.moePreProj.ptr, x: state.mixedIn.ptr, routerLogits: state.routerLogits.ptr, sharedInter: state.sharedGate.ptr, sharedGateLogit: state.sharedGateLogit.ptr, kDim: cfg.hiddenSize, t: b, stream: stream)
            try kernels.routerTopk8(logits: state.routerLogits.ptr, outIds: state.expertIds.ptr, outWeights: state.expertWeights.ptr, t: b, stream: stream)
            try kernels.sharedDownFast(wDown: moe.sharedDownProj.ptr, xInter: state.sharedGate.ptr, out: state.sharedOut.ptr, hiddenDim: cfg.hiddenSize, t: b, stream: stream)

            let ep = try resolveExpertPointers(moe: moe, t: b)
            if b >= 2 && b <= 8 && cfg.hiddenSize == 2048 && cfg.moeIntermediateSize == 512 && cfg.numExpertsPerTok == 8 {
                try kernels.moeBuildExpertGroups(expertIds: state.expertIds.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, totalPairs: b * 8, routedExperts: state.expertCounter(for: moe.scaleLayout), stream: stream)
                try kernels.nvfp4MoeGateUpSiluGrouped(x: state.mixedIn.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, gateUpFp4: ep.guFp4, gateUpScales: ep.guSc, gateUpGscale: ep.guGs, outInter: state.moeInter.ptr, t: b, scaleLayout: moe.scaleLayout, stream: stream)
                try kernels.nvfp4MoeDownGrouped(inter: state.moeInter.ptr, groupExpert: state.moeGroupExpert.ptr, groupCount: state.moeGroupCount.ptr, groupPairs: state.moeGroupPairs.ptr, expertWeights: state.expertWeights.ptr, downFp4: ep.dnFp4, downScales: ep.dnSc, downGscale: ep.dnGs, partialOut: state.moeDownPartial.ptr, sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr, out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize, t: b, scaleLayout: moe.scaleLayout, stream: stream)
            } else {
                try kernels.nvfp4MoeGateUpSilu(x: state.mixedIn.ptr, expertIds: state.expertIds.ptr, gateUpFp4: ep.guFp4, gateUpScales: ep.guSc, gateUpGscale: ep.guGs, outInter: state.moeInter.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: b, scaleLayout: moe.scaleLayout, stream: stream)
                try kernels.nvfp4MoeDownReduce(inter: state.moeInter.ptr, expertIds: state.expertIds.ptr, expertWeights: state.expertWeights.ptr, downFp4: ep.dnFp4, downScales: ep.dnSc, downGscale: ep.dnGs, sharedOut: state.sharedOut.ptr, sharedGate: state.sharedGateLogit.ptr, out: state.moeOut.ptr, hiddenDim: cfg.hiddenSize, interDim: cfg.moeIntermediateSize, topK: cfg.numExpertsPerTok, t: b, scaleLayout: moe.scaleLayout, stream: stream)
            }
            if l >= 1 {
                let nextNormW = (l + 1 < cfg.numLayers) ? weights.layers[l + 1].attnHC.hcNorm.ptr : weights.finalHCMixer.hcNorm.ptr
                try kernels.hcInjectAddRmsnorm(hyperStates: state.hyperStates.ptr, blockOut: state.moeOut.ptr, injectLogits: state.injectLogits.ptr, nextNormW: nextNormW, hcNormedOut: state.hcNormed.ptr, hcCount: cfg.hcCount, eps: cfg.rmsNormEps, t: b, stream: stream)
            } else {
                try kernels.hcInjectAdd(hyperStates: state.hyperStates.ptr, blockOut: state.moeOut.ptr, injectLogits: state.injectLogits.ptr, hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: b, stream: stream)
            }
        }

        // Decouple the first layer from the graph that needs the SSD result.
        func enqueueFirstLayer() throws {
            try kernels.broadcastHc(
                src: state.tokEmbed.ptr, dst: state.hyperStates.ptr,
                hiddenDim: cfg.hiddenSize, hcCount: cfg.hcCount, t: b, stream: stream
            )
            try enqueueBatchLayer(0)
        }
        if let graph = batchFirstLayerGraphs[b] {
            try graph.launch(on: stream)
        } else {
            try enqueueFirstLayer()
            if weights.pinnedExpertLayers == 0 {
                batchFirstLayerGraphs[b] = try? CudaGraphExec.capture(on: stream, enqueueFirstLayer)
            }
        }

        // Join overlapped NVMe SSD n-gram prefetch & H2D upload before Layer 1!
        let pleHost = try ngram.waitPrefetch()
        memcpy(state.pleEmbedHost.rawPtr, pleHost.baseAddress!, b * cfg.hiddenSize * 2)
        try state.pleEmbedDev.copyFromHostAsync(state.pleEmbedHost.rawPtr, bytes: b * cfg.hiddenSize * 2, on: stream)

        // 3. Layers 1..39 + Final HC + Batched LM Head (+ optional GPU argmax) — CUDA-Graph Accelerated!
        func enqueueBatchTail() throws {
            for l in 1..<cfg.numLayers {
                try enqueueBatchLayer(l)
            }
            try runHyperConnectionMix(hc: weights.finalHCMixer, t: b, computeInject: false, skipNorm: true)
            try projectTargetHead(x: state.mixedIn.ptr, rows: b, greedy: allGreedy)
        }

        if weights.pinnedExpertLayers == 0 {
            let key = BatchGraphKey(b: b, allGreedy: allGreedy)
            if let graph = batchForwardGraphs[key] {
                try graph.launch(on: stream)
            } else {
                try enqueueBatchTail()
                try stream.synchronize()
                if let g = try? CudaGraphExec.capture(on: stream, { try enqueueBatchTail() }) {
                    batchForwardGraphs[key] = g
                }
            }
        } else {
            try enqueueBatchTail()
        }
    }

    /// Executes an arbitrary list of requests in parallel GPU waves of up to `maxBatchSlots` (8) concurrent sequences!
    /// - When `requests.count == 1`, automatically uses our fastest CUDA-Graphed DFlash2 single-stream path!
    /// - When `requests.count >= 2`, executes true lockstep GPU batched decode across all slots, streaming per-item `TokenEvent`s!
    public func generateBatch(
        requests: [BatchGenerationRequest],
        onToken: ((Int, TokenEvent) -> Void)? = nil
    ) throws -> (results: [BatchGenerationResult], metrics: BatchGenerationMetrics) {
        if requests.isEmpty {
            return ([], BatchGenerationMetrics(batchSize: 0, totalPromptTokens: 0, totalGeneratedTokens: 0, totalWallMs: 0, prefillWallMs: 0, decodeWallMs: 0))
        }
        if requests.count == 1 {
            let req = requests[0]
            let (r, a, m) = try generateChat(messages: req.messages, config: req.config) { ev in
                onToken?(0, ev)
            }
            let res = BatchGenerationResult(id: req.id, reasoning: r, answer: a, metrics: m)
            let bm = BatchGenerationMetrics(
                decodeWork: m.decodeWork,
                batchSize: 1,
                totalPromptTokens: m.promptTokens,
                totalGeneratedTokens: m.generatedTokens,
                totalWallMs: m.prefillMs + m.decodeMs,
                prefillWallMs: m.prefillMs,
                decodeWallMs: m.decodeMs
            )
            return ([res], bm)
        }

        let tBatchStart = DispatchTime.now().uptimeNanoseconds
        var allResults = [BatchGenerationResult?](repeating: nil, count: requests.count)
        var totalPromptToks = 0
        var totalGenToks = 0
        var totalPrefillMs = 0.0
        var totalDecodeMs = 0.0
        var work = DecodeWork()

        execLock.lock()
        defer { execLock.unlock() }
        resetCancel()

        // Process in GPU parallel waves of up to `maxBatchSlots` (8)
        try state.routedExperts.zero(on: stream)
        try kernels.resetHeadCounts(on: stream)
        var waveStart = 0
        while waveStart < requests.count {
            let waveEnd = min(requests.count, waveStart + maxBatchSlots)
            let waveCount = waveEnd - waveStart
            try ensureSlotCount(waveCount)

            struct ActiveItem {
                let globalIndex: Int
                let request: BatchGenerationRequest
                let slot: SequenceSlotState
                var rng: SplitMix64Rng
                var seenCounts: [Int32: Int]
                var parser: ThinkingStreamParser
                var metrics: GenerationMetrics
                var currentToken: Int32
                var fullReasoning: String
                var fullAnswer: String
                var finished: Bool
            }

            let tPre0 = DispatchTime.now().uptimeNanoseconds
            var items: [ActiveItem] = []
            items.reserveCapacity(waveCount)

            // 1. Prefill each request in this wave into its dedicated GPU slot
            for localIdx in 0..<waveCount {
                let gIdx = waveStart + localIdx
                let req = requests[gIdx]
                let slot = slotPool[localIdx]
                let promptTokens = chatEncoder.renderTokens(
                    tokenizer: tokenizer,
                    messages: req.messages,
                    reasoningEffort: req.config.reasoningEffort,
                    preserveThinking: req.config.preserveThinking,
                    addGenerationPrompt: true
                )
                totalPromptToks += promptTokens.count

                let tItem0 = DispatchTime.now().uptimeNanoseconds
                let cachedToks = try prefillIntoSlot(slot: slot, tokens: promptTokens, sparseGroupBudget: max(16, req.config.sparseAttentionBudget / 4))

                var rng = SplitMix64Rng(seed: req.config.seed &+ UInt64(gIdx))
                var seen: [Int32: Int] = [:]
                seen.reserveCapacity(512)
                for tk in promptTokens { seen[tk, default: 0] += 1 }
                let firstTok = try sampleFromLogitsRow(rowIndex: 0, config: req.config, seenCounts: seen, rng: &rng)
                let itemPreMs = Double(DispatchTime.now().uptimeNanoseconds &- tItem0) / 1e6

                var m = GenerationMetrics()
                m.promptTokens = promptTokens.count
                m.cachedPromptTokens = cachedToks
                m.prefillMs = itemPreMs
                m.ttftMs = itemPreMs
                m.usedDFlash2 = false

                var item = ActiveItem(
                    globalIndex: gIdx,
                    request: req,
                    slot: slot,
                    rng: rng,
                    seenCounts: seen,
                    parser: ThinkingStreamParser(reasoningEffort: req.config.reasoningEffort, thinkEndId: tokenizer.thinkEndId),
                    metrics: m,
                    currentToken: firstTok,
                    fullReasoning: "",
                    fullAnswer: "",
                    finished: false
                )

                // Emit first sampled token
                if tokenizer.isStopToken(firstTok) {
                    item.finished = true
                    item.metrics.stopReason = "stop"
                } else {
                    item.seenCounts[firstTok, default: 0] += 1
                    item.metrics.generatedTokens += 1
                    totalGenToks += 1
                    let (rD, aD) = item.parser.push(tokenId: firstTok, tokenizer: tokenizer)
                    item.fullReasoning += rD
                    item.fullAnswer += aD
                    onToken?(gIdx, TokenEvent(tokenId: firstTok, reasoningDelta: rD, answerDelta: aD, metrics: item.metrics, ngramStats: ngram.snapshotStats()))
                    if item.metrics.generatedTokens >= req.config.maxNewTokens {
                        item.finished = true
                        item.metrics.stopReason = "length"
                    }
                }
                items.append(item)
            }
            let tPre1 = DispatchTime.now().uptimeNanoseconds
            totalPrefillMs += Double(tPre1 &- tPre0) / 1e6

            // 2. True GPU Lockstep Batched Decode across all unfinished items in this wave!
            let tDec0 = DispatchTime.now().uptimeNanoseconds
            var lastActiveIndices: [Int] = []

            while !isCancelled() {
                var activeIndices: [Int] = []
                activeIndices.reserveCapacity(waveCount)
                for idx in 0..<items.count {
                    if !items[idx].finished && items[idx].slot.seqLen + 1 < items[idx].slot.maxSeqLen {
                        activeIndices.append(idx)
                    }
                }
                if activeIndices.isEmpty { break }

                let activeSlots = activeIndices.map { items[$0].slot }
                let activeTokens = activeIndices.map { items[$0].currentToken }
                let allGreedy = activeIndices.allSatisfy { idx in
                    let c = items[idx].request.config
                    return c.temperature <= 1e-5 && c.presencePenalty == 0.0 && c.repetitionPenalty == 1.0
                }

                // Upload slot pointer tables only when the active slot set changes!
                if activeIndices != lastActiveIndices {
                    try uploadBatchPointerTables(activeSlots: activeSlots)
                    lastActiveIndices = activeIndices
                }

                try forwardBatchedDecodeStep(activeSlots: activeSlots, tokens: activeTokens, allGreedy: allGreedy)

                let b = activeIndices.count
                work.steps += 1
                work.sequences += b
                if b == 1 { recordSingleTokenExperts(steps: 1, into: &work) }
                var sampledTokens = [Int32](repeating: tokenizer.eosTokenId, count: b)
                if allGreedy {
                    try state.argmaxOut.copyToHostAsync(state.hostArgmax.rawPtr, bytes: b * 4, on: stream)
                    try stream.synchronize()
                    let argPtr = state.hostArgmax.typed(UInt32.self)
                    for r in 0..<b { sampledTokens[r] = Int32(argPtr[r]) }
                } else {
                    let vocab = weights.config.vocabSize
                    try state.logits.copyToHostAsync(state.hostLogits.rawPtr, bytes: b * vocab * 4, on: stream)
                    try stream.synchronize()
                    let basePtr = state.hostLogits.typed(Float.self)
                    for r in 0..<b {
                        let idx = activeIndices[r]
                        let cfg = items[idx].request.config
                        let rowPtr = basePtr.advanced(by: r * vocab)
                        if cfg.temperature <= 1e-5 && cfg.presencePenalty == 0.0 && cfg.repetitionPenalty == 1.0 {
                            var bestId: Int32 = 0
                            var bestVal: Float = -1e38
                            for v in 0..<vocab {
                                let x = rowPtr[v]
                                if x > bestVal { bestVal = x; bestId = Int32(v) }
                            }
                            sampledTokens[r] = bestId
                        } else if cfg.temperature <= 1e-5 {
                            var bestId: Int32 = 0
                            var bestVal: Float = -1e38
                            for v in 0..<vocab {
                                var x = rowPtr[v]
                                if let cnt = items[idx].seenCounts[Int32(v)], cnt > 0 {
                                    if cfg.presencePenalty != 0 { x -= cfg.presencePenalty }
                                    if cfg.repetitionPenalty != 1.0 {
                                        x = x > 0 ? (x / cfg.repetitionPenalty) : (x * cfg.repetitionPenalty)
                                    }
                                }
                                if x > bestVal { bestVal = x; bestId = Int32(v) }
                            }
                            sampledTokens[r] = bestId
                        } else {
                            let probs = computeTargetDistribution(rowPtr: rowPtr, vocab: vocab, config: cfg, seenCounts: items[idx].seenCounts)
                            sampledTokens[r] = sampleFromProbs(probs, rng: &items[idx].rng)
                        }
                    }
                }

                let nowNs = DispatchTime.now().uptimeNanoseconds
                let waveDecMs = Double(nowNs &- tDec0) / 1e6

                for r in 0..<b {
                    let idx = activeIndices[r]
                    items[idx].slot.seqLen += 1
                    let tok = sampledTokens[r]
                    items[idx].currentToken = tok

                    if tokenizer.isStopToken(tok) {
                        items[idx].finished = true
                        items[idx].metrics.stopReason = "stop"
                        items[idx].metrics.decodeMs = waveDecMs
                        continue
                    }

                    items[idx].seenCounts[tok, default: 0] += 1
                    items[idx].metrics.generatedTokens += 1
                    items[idx].metrics.decodeMs = waveDecMs
                    totalGenToks += 1
                    work.outputTokens += 1

                    let (rD, aD) = items[idx].parser.push(tokenId: tok, tokenizer: tokenizer)
                    items[idx].fullReasoning += rD
                    var emitAns = aD
                    var hitStop = false
                    if !aD.isEmpty {
                        items[idx].fullAnswer += aD
                        let stops = items[idx].request.config.stopSequences
                        if !stops.isEmpty {
                            for stopSeq in stops where !stopSeq.isEmpty {
                                if let range = items[idx].fullAnswer.range(of: stopSeq) {
                                    let overflow = items[idx].fullAnswer.distance(from: range.lowerBound, to: items[idx].fullAnswer.endIndex)
                                    items[idx].fullAnswer.removeSubrange(range.lowerBound..<items[idx].fullAnswer.endIndex)
                                    emitAns = overflow < emitAns.count ? String(emitAns.dropLast(overflow)) : ""
                                    items[idx].metrics.stopReason = "stop_sequence"
                                    items[idx].metrics.matchedStopSequence = stopSeq
                                    hitStop = true
                                    break
                                }
                            }
                        }
                    }

                    if !rD.isEmpty || !emitAns.isEmpty || !hitStop {
                        onToken?(items[idx].globalIndex, TokenEvent(
                            tokenId: tok, reasoningDelta: rD, answerDelta: emitAns,
                            metrics: items[idx].metrics, ngramStats: ngram.snapshotStats()
                        ))
                    }
                    if hitStop {
                        items[idx].finished = true
                    } else if items[idx].metrics.generatedTokens >= items[idx].request.config.maxNewTokens {
                        items[idx].finished = true
                        items[idx].metrics.stopReason = "length"
                    }
                }
            }

            let tDec1 = DispatchTime.now().uptimeNanoseconds
            totalDecodeMs += Double(tDec1 &- tDec0) / 1e6

            for idx in 0..<items.count {
                let (rf, af) = items[idx].parser.flush()
                items[idx].fullReasoning += rf
                items[idx].fullAnswer += af
                allResults[items[idx].globalIndex] = BatchGenerationResult(
                    id: items[idx].request.id,
                    reasoning: items[idx].fullReasoning,
                    answer: items[idx].fullAnswer,
                    metrics: items[idx].metrics
                )
            }
            waveStart = waveEnd
        }

        let totalWallMs = Double(DispatchTime.now().uptimeNanoseconds &- tBatchStart) / 1e6
        try recordRoutedExperts(into: &work)
        try recordHeadCounts(into: &work)
        let finalResults = allResults.compactMap { $0 }
        let bm = BatchGenerationMetrics(
            decodeWork: work,
            batchSize: requests.count,
            totalPromptTokens: totalPromptToks,
            totalGeneratedTokens: totalGenToks,
            totalWallMs: totalWallMs,
            prefillWallMs: totalPrefillMs,
            decodeWallMs: totalDecodeMs
        )
        return (finalResults, bm)
    }
}

// MARK: - Live Continuous-Batching Request Coordinator for Concurrent HTTP Clients

/// Coalesces simultaneously arriving HTTP requests (Chat Completions, Responses, Anthropic Messages)
/// into true multi-slot GPU batches, while dispatching lone requests immediately to the 463+ tok/s DFlash2 fast path!
public final class BatchedRequestScheduler: @unchecked Sendable {
    private struct PendingJob {
        let request: BatchGenerationRequest
        let onToken: @Sendable (TokenEvent) -> Void
        let sem: DispatchSemaphore
        var result: Result<BatchGenerationResult, Error>?
    }

    private let engine: Qwen4Engine
    private let lock = NSLock()
    private var queue: [PendingJob] = []
    private var workerRunning = false
    private let coalesceWindowUs: UInt32
    private let workerQueue = DispatchQueue(label: "qwen.batch.scheduler", qos: .userInitiated)

    public init(engine: Qwen4Engine, coalesceWindowMs: Int = 6) {
        self.engine = engine
        self.coalesceWindowUs = UInt32(max(0, coalesceWindowMs) * 1000)
    }

    public var activeQueueDepth: Int {
        lock.lock(); defer { lock.unlock() }
        return queue.count
    }

    /// Submits a single streaming or non-streaming request; if other requests arrive while the GPU is busy
    /// (or within the tiny coalesce window), they automatically execute together in one GPU batch!
    public func submit(
        request: BatchGenerationRequest,
        onToken: @escaping @Sendable (TokenEvent) -> Void
    ) throws -> BatchGenerationResult {
        let sem = DispatchSemaphore(value: 0)
        let jobIdx: Int
        var shouldKick = false

        lock.lock()
        jobIdx = queue.count
        queue.append(PendingJob(request: request, onToken: onToken, sem: sem, result: nil))
        if !workerRunning {
            workerRunning = true
            shouldKick = true
        }
        lock.unlock()

        _ = jobIdx
        if shouldKick {
            workerQueue.async { [weak self] in
                self?.drainLoop()
            }
        }

        sem.wait()
        lock.lock()
        let finalRes = completedResults.removeValue(forKey: request.id)
        lock.unlock()

        switch finalRes {
        case let .success(r): return r
        case let .failure(e): throw e
        case nil:
            throw NSError(domain: "BatchedRequestScheduler", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing batch result for \(request.id)"])
        }
    }

    private var completedResults: [String: Result<BatchGenerationResult, Error>] = [:]

    /// Executes an explicit batch directly on the GPU in parallel waves of up to 8 slots.
    public func executeExplicitBatch(
        requests: [BatchGenerationRequest],
        onToken: ((Int, TokenEvent) -> Void)? = nil
    ) throws -> (results: [BatchGenerationResult], metrics: BatchGenerationMetrics) {
        return try engine.generateBatch(requests: requests, onToken: onToken)
    }

    private func drainLoop() {
        while true {
            // Brief coalesce window only if a single item just arrived, allowing concurrent burst requests to batch cleanly
            if coalesceWindowUs > 0 {
                Thread.sleep(forTimeInterval: Double(coalesceWindowUs) / 1_000_000.0)
            }

            lock.lock()
            if queue.isEmpty {
                workerRunning = false
                lock.unlock()
                return
            }
            let take = min(queue.count, engine.maxBatchSlots)
            let batchJobs = Array(queue.prefix(take))
            queue.removeFirst(take)
            lock.unlock()

            let reqs = batchJobs.map(\.request)
            do {
                let (results, _) = try engine.generateBatch(requests: reqs) { localIdx, ev in
                    if localIdx >= 0 && localIdx < batchJobs.count {
                        batchJobs[localIdx].onToken(ev)
                    }
                }
                lock.lock()
                for (i, job) in batchJobs.enumerated() {
                    if i < results.count {
                        completedResults[job.request.id] = .success(results[i])
                    } else {
                        completedResults[job.request.id] = .failure(
                            NSError(domain: "BatchedRequestScheduler", code: -2, userInfo: [NSLocalizedDescriptionKey: "Batch item missing"])
                        )
                    }
                }
                lock.unlock()
            } catch {
                lock.lock()
                for job in batchJobs {
                    completedResults[job.request.id] = .failure(error)
                }
                lock.unlock()
            }

            for job in batchJobs {
                job.sem.signal()
            }
        }
    }
}
