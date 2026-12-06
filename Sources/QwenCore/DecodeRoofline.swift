import QwenCUDA

/// Work actually issued after prefill. A target step can advance one
/// speculative sequence, or several independent sequences in a batch.
public struct DecodeWork: Sendable {
    public internal(set) var steps = 0
    public internal(set) var sequences = 0
    public internal(set) var expertReads = 0
    public internal(set) var packedExpertReads = 0
    public internal(set) var outputTokens = 0
    public internal(set) var speculative = false
    public internal(set) var shortVerifications = 0
    /// Counts the anchor and all positions checked, including discarded proposals.
    public internal(set) var verifiedPositions = 0
    public internal(set) var acceptedProposals = 0
    public internal(set) var lookupSteps = 0
    public internal(set) var lookupProposals = 0
    public internal(set) var acceptedFromLookup = 0
    public internal(set) var targetOnlySteps = 0
    public var modelDrafts: Int { speculative ? steps - lookupSteps - targetOnlySteps : 0 }
    public internal(set) var indexedTargetSteps = 0
    public internal(set) var targetRows = 0
    public internal(set) var indexedDraftSteps = 0
    public internal(set) var draftRows = 0

    /// One full block. The same top-k experts serve every position, all
    /// proposals match, and the target emits the bonus token. Screening
    /// scores the initial k candidates exactly, then rechecks at least k
    /// candidates in refinement (one per winner, including the cutoff).
    package static func idealDFlash2(layers: Int, expertsPerToken: Int, indexed: Bool, packedLayers: Int = 0) -> DecodeWork {
        let width = DFlash2Model.blockSize
        let proposals = DFlash2Model.numProposals
        var work = DecodeWork(steps: 1, sequences: 1, expertReads: layers * expertsPerToken,
                              packedExpertReads: packedLayers * expertsPerToken, outputTokens: width, speculative: true,
                              verifiedPositions: width, acceptedProposals: proposals)
        if indexed {
            work.indexedTargetSteps = 1
            work.targetRows = 2 * width
            work.indexedDraftSteps = 1
            work.draftRows = 2 * proposals * DFlash2Model.selectorTopK
        }
        return work
    }
}

/// An optimistic streaming bound for this checkpoint and routing trace.
/// Counts each active matrix once per pass. Excludes activations, KV traffic,
/// kernel latency, n-grams, sampling and other users of shared memory bandwidth.
public struct DecodeRoofline: Sendable {
    public let peakGBs: Double
    public let targetBytes: Double
    public let expertBytes: Double
    public let recurrentBytes: Double
    public let draftBytes: Double
    public let expertsPerLayer: Double
    public let outputPerStep: Double
    public var bytesPerStep: Double { targetBytes + expertBytes + recurrentBytes + draftBytes }
    public var idealStepMs: Double { bytesPerStep / (peakGBs * 1e6) }
    public var tokensPerSecond: Double { outputPerStep * 1000 / idealStepMs }
}

extension Qwen4Engine {
    /// Graphs count the two scale formats separately. A single host copy
    /// at the end also covers batches whose active slot count changed.
    internal func recordRoutedExperts(into work: inout DecodeWork) throws {
        var counts = [UInt32](repeating: 0, count: 2)
        try counts.withUnsafeMutableBytes { try state.routedExperts.copyToHost($0.baseAddress!, bytes: $0.count) }
        work.expertReads += Int(counts[0]) + Int(counts[1])
        work.packedExpertReads += Int(counts[1])
    }

    internal func recordSingleTokenExperts(steps: Int, into work: inout DecodeWork) {
        let perLayer = steps * weights.config.numExpertsPerTok
        work.expertReads += weights.config.numLayers * perLayer
        work.packedExpertReads += weights.packedExpertLayers * perLayer
    }

    internal func recordHeadCounts(into work: inout DecodeWork) throws {
        let counters = try kernels.readHeadCounts()
        work.indexedTargetSteps = counters.targetSteps
        work.targetRows = counters.targetRows
        work.indexedDraftSteps = counters.draftSteps
        work.draftRows = counters.draftRows
    }

    /// Optimistic single-stream bandwidth limit of the loaded DFlash2 path.
    /// This deliberately depends on the checkpoint and active caches only.
    /// Use decodeRoofline(for:) for the routing and acceptance of a real run.
    public func dflashPeakRoofline() -> DecodeRoofline? {
        guard dflash != nil else { return nil }
        let ideal = DecodeWork.idealDFlash2(layers: weights.config.numLayers,
                                             expertsPerToken: weights.config.numExpertsPerTok,
                                             indexed: kernels.indexedHeadBytes > 0,
                                             packedLayers: weights.packedExpertLayers)
        return decodeRoofline(for: ideal)
    }

    public func decodeRoofline(for work: DecodeWork, originalBF16: Bool = false) -> DecodeRoofline? {
        let bandwidth = device.info.theoreticalBandwidthGBs
        guard work.steps > 0, bandwidth > 0, !work.speculative || dflash != nil else { return nil }
        let cfg = weights.config
        let steps = Double(work.steps)
        let base = Int(weights.vramBytesDense + weights.vramBytesLmHead)
        // A screened pass replaces the full packed projection with the index
        // plus one original BF16 row per refinement. Count repeated reads
        // across output positions, which may also benefit from the L2 cache.
        func headAdjustment(indexed: Int, rows: Int) -> Double {
            if originalBF16 || indexed == 0 { return 0 }
            let diff = kernels.indexedHeadBytes - kernels.decodeBytesRead(weights.lmHead)
            return (Double(diff) * Double(indexed) + Double(rows * cfg.hiddenSize * 2)) / steps
        }
        let target = Double(originalBF16 ? base : decodeWeightBytes)
            + headAdjustment(indexed: work.indexedTargetSteps, rows: work.targetRows)
        // Three FP4 matrices per expert with one FP8 scale per 16 values
        // and one global FP32 scale per matrix.
        let elements = cfg.hiddenSize * cfg.moeIntermediateSize
        let expert = 3 * (elements / 2 + elements / 16 + 4)
        // Packed layers save two bits per scale even with the original
        // BF16 projections. Only charge the saving to routes that used them.
        let scaleSavings = 3 * (elements / 64) * work.packedExpertReads
        let recurrent = state.gdnStates.reduce(0) { $0 + $1.byteCount }
        // Ordinary decode reads and writes each sequence's recurrent state.
        // Verification reads it once more before replaying the accepted prefix.
        let passes = work.speculative ? 3 : 2
        var draftBytes = 0.0
        if work.speculative, let df = dflash {
            // The lattice uses one anchor, k predecessors for subsequent
            // slots and k successors per slot. Charge each logical row once
            // per slot. The context pass rereads the K,V slices of QKV.
            var draft = Int(df.totalWeightBytes) - df.predCodebook.byteCount - df.succCodebook.byteCount
            let candidateRows = 1 + (2 * DFlash2Model.numProposals - 1) * DFlash2Model.selectorTopK
            draft += candidateRows * DFlash2Model.selectorRank * 2
            let kvBytes = df.layers.count * 512 * cfg.hiddenSize * 2
            draft += kvBytes
            draft += weights.lmHead.byteCount
            if !originalBF16 {
                for w in df.decodeMatrices + [weights.lmHead] {
                    draft -= w.byteCount - kernels.decodeBytesRead(w)
                }
            }
            // A lookup bypasses the draft transformer and its vocabulary
            // projection. We still project the target taps and update all
            // five draft KV rings so the next neural draft has full context.
            let context = (originalBF16 ? df.fc.byteCount : kernels.decodeBytesRead(df.fc))
                + df.hiddenNorm.byteCount + kvBytes + df.layers.reduce(0) { $0 + $1.kNorm.byteCount }
            let skipped = work.lookupSteps + work.targetOnlySteps
            draftBytes = (Double(draft) * Double(work.modelDrafts) + Double(context) * Double(skipped)) / steps
        }
        return DecodeRoofline(
            peakGBs: bandwidth, targetBytes: target,
            expertBytes: Double(expert * work.expertReads - scaleSavings) / steps,
            recurrentBytes: Double(recurrent * passes) * Double(work.sequences) / steps,
            draftBytes: draftBytes + headAdjustment(indexed: work.indexedDraftSteps, rows: work.draftRows),
            expertsPerLayer: Double(work.expertReads) / (steps * Double(cfg.numLayers)),
            outputPerStep: Double(work.outputTokens) / steps
        )
    }
}
