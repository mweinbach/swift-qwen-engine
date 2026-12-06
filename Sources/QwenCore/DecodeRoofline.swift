import QwenCUDA

/// Work actually issued after prefill. A target step can advance one
/// speculative sequence, or several independent sequences in a batch.
public struct DecodeWork: Sendable {
    public internal(set) var steps = 0
    public internal(set) var sequences = 0
    public internal(set) var expertReads = 0
    public internal(set) var outputTokens = 0
    public internal(set) var speculative = false
    public internal(set) var shortVerifications = 0
    public internal(set) var indexedTargetSteps = 0
    public internal(set) var targetRows = 0
    public internal(set) var indexedDraftSteps = 0
    public internal(set) var draftRows = 0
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
    /// Count sparse reads on the device while the graphs run. Read the
    /// counter once per generation, never once per layer or decode step.
    internal func readRoutedExperts() throws -> Int {
        var count: UInt32 = 0
        try state.routedExperts.copyToHost(&count, bytes: 4)
        return Int(count)
    }

    internal func recordHeadCounts(into work: inout DecodeWork) throws {
        let counters = try kernels.readHeadCounts()
        work.indexedTargetSteps = counters.targetSteps
        work.targetRows = counters.targetRows
        work.indexedDraftSteps = counters.draftSteps
        work.draftRows = counters.draftRows
    }

    public func decodeRoofline(for work: DecodeWork, originalBF16: Bool = false) -> DecodeRoofline? {
        let bandwidth = device.info.theoreticalBandwidthGBs
        guard work.steps > 0, bandwidth > 0 else { return nil }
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
        let recurrent = state.gdnStates.reduce(0) { $0 + $1.byteCount }
        // Ordinary decode reads and writes each sequence's recurrent state.
        // Verification reads it once more before replaying the accepted prefix.
        let passes = work.speculative ? 3 : 2
        var draft = 0
        if work.speculative, let df = dflash {
            // The selector gathers a few rows of each codebook. Do not charge
            // two full codebooks. The context pass rereads K,V slices of QKV.
            draft = Int(df.totalWeightBytes) - df.predCodebook.byteCount - df.succCodebook.byteCount
            draft += df.layers.count * 512 * cfg.hiddenSize * 2
            draft += weights.lmHead.byteCount
            if !originalBF16 {
                for w in df.decodeMatrices + [weights.lmHead] {
                    draft -= w.byteCount - kernels.decodeBytesRead(w)
                }
            }
        }
        return DecodeRoofline(
            peakGBs: bandwidth, targetBytes: target,
            expertBytes: Double(expert) * Double(work.expertReads) / steps,
            recurrentBytes: Double(recurrent * passes) * Double(work.sequences) / steps,
            draftBytes: Double(draft) + headAdjustment(indexed: work.indexedDraftSteps, rows: work.draftRows),
            expertsPerLayer: Double(work.expertReads) / (steps * Double(cfg.numLayers)),
            outputPerStep: Double(work.outputTokens) / steps
        )
    }
}
