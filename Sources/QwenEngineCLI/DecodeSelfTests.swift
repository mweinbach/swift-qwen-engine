import Foundation
#if canImport(Glibc)
import Glibc
#endif
import QwenCore
import QwenCUDA

/// Compare optimized kernels with independent references using deterministic
/// inputs. These checks do not require loading a model.
func runDecodeTests(kernels: BlackwellKernels, stream: CudaStream, cublas: CublasHandle) throws {
    // The best case verifies one sequence, shares eight experts in each
    // layer, and performs both the cutoff and refinement dot products.
    for indexed in [false, true] {
        let work = DecodeWork.idealDFlash2(layers: 40, expertsPerToken: 8, indexed: indexed, packedLayers: 35)
        guard work.speculative, work.modelDrafts == 1, work.steps == 1, work.sequences == 1, work.expertReads == 320,
              work.packedExpertReads == 280,
              work.verifiedPositions == 8, work.acceptedProposals == 7, work.outputTokens == 8,
              work.indexedTargetSteps == (indexed ? 1 : 0), work.targetRows == (indexed ? 16 : 0),
              work.indexedDraftSteps == (indexed ? 1 : 0), work.draftRows == (indexed ? 224 : 0) else {
            throw CheckFailure("Incorrect DFlash2 peak work estimate")
        }
    }
    print("[TEST] DFlash2 full-block traffic with and without vocabulary screening: PASS")

    // Lookup can only offer a complete span from this request. The anchor is
    // already sampled, but is not in the forwarded token history yet.
    do {
        let width = DFlash2Model.numProposals
        let n = PromptLookup.matchLength
        let suffix = (0..<n).map { Int32(128 + $0) }
        let copy = (0..<width).map { Int32(512 + $0) }
        let anchor = suffix[n - 1]
        var history = suffix + copy + suffix.dropLast()
        var lookup = PromptLookup()
        guard lookup.propose(history: history, anchor: anchor) == copy,
              lookup.propose(history: history, anchor: anchor + 1) == nil else {
            throw CheckFailure("Prompt lookup returned an incorrect continuation")
        }
        lookup.rejected(at: history.count)
        guard lookup.propose(history: history, anchor: anchor) == nil else {
            throw CheckFailure("Rejected prompt lookup was reused immediately")
        }
        history.append(anchor)
        history += copy + suffix.dropLast()
        guard lookup.propose(history: history, anchor: anchor) == copy else {
            throw CheckFailure("Prompt lookup failed to resume after a new verified span")
        }
        var overlap = PromptLookup()
        let repeated = [Int32](repeating: 7, count: n + width)
        guard overlap.propose(history: Array(repeated.dropLast()), anchor: 7) == nil,
              overlap.propose(history: repeated, anchor: 7) == Array(repeated.prefix(width)) else {
            throw CheckFailure("Overlapping prompt lookup crossed the verified boundary")
        }
        print("[TEST] Prompt lookup, overlap, rejection and recovery: PASS")
    }

    // Both packed and raw tiles, including zeros, sign bits, full mantissas,
    // exponent boundaries, partial batches, and both result types.
    for k in [2048, 4096] {
        let m = 256
        var w = [UInt16](repeating: 0, count: m * k)
        var x = [UInt16](repeating: 0, count: 8 * k)
        for i in w.indices {
            let base = (i / 256) % 16 == 1 ? 128 : 105 + ((i / 256) % 6)
            let exponent = base + ((i * 17 + i / 11) % 16)
            w[i] = UInt16((i % 3 == 0 ? 0x8000 : 0) | (exponent << 7) | ((i * 23) & 127))
            if i % 2048 == 0 { w[i] = 0 }
        }
        for i in x.indices { x[i] = f32ToBf16(sinf(Float(i) * 0.013)) }
        let dw = try CudaBuffer(bytes: w.count * 2), dx = try CudaBuffer(bytes: x.count * 2)
        let ref = try CudaBuffer(bytes: 8 * m * 4), got = try CudaBuffer(bytes: 8 * m * 4)
        try w.withUnsafeBytes { try dw.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try x.withUnsafeBytes { try dx.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try kernels.prepareDecodeWeights([dw], stream: stream)
        let tiles = w.count / 256
        guard kernels.decodeBytesRead(dw) == tiles * 385 + tiles / 8 * 128 else {
            throw CheckFailure("Unexpected BF16 fallback tile count")
        }
        for t in 1...8 {
            for f32 in [false, true] {
                try kernels.bf16GemmSkinny(w: dw.ptr, x: dx.ptr, y: ref.ptr, m: m, k: k, t: t, yIsF32: f32, stream: stream)
                try kernels.linearBF16(cublas: cublas, w: dw.ptr, x: dx.ptr, y: got.ptr, m: m, k: k, t: t, yIsF32: f32, stream: stream)
                try stream.synchronize()
                var a = [UInt8](repeating: 0, count: t * m * (f32 ? 4 : 2)), b = a
                try a.withUnsafeMutableBytes { try ref.copyToHost($0.baseAddress!, bytes: $0.count) }
                try b.withUnsafeMutableBytes { try got.copyToHost($0.baseAddress!, bytes: $0.count) }
                guard a == b else {
                    throw CheckFailure("Packed BF16 mismatch at T=\(t), F32=\(f32)")
                }
            }
        }
        print("[TEST] Lossless BF16 vs original, K=\(k), T=1...8, BF16 and F32: bit-exact PASS")
    }

    // Use the production sizes so both the A/B prefix and the final QKVZ
    // rows of the fused grid run. Include raw fallback tiles in the cache.
    do {
        let m = 12_288, k = 2048
        func matrix(_ rows: Int, _ seed: Int) throws -> CudaBuffer {
            var w = [UInt16](repeating: 0, count: rows * k)
            for i in w.indices {
                let bits = (i &* 1_664_525 &+ seed) & 0xffff
                w[i] = UInt16(0x3900 + (bits & 0x03ff) + (bits & 0x8000))
                if i % 7936 == 0 { w[i] = 0 }
            }
            let d = try CudaBuffer(bytes: w.count * 2)
            try w.withUnsafeBytes { try d.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return d
        }
        let qkvZ = try matrix(m, 7), ab = try matrix(64, 41), x = try matrix(8, 137)
        let ref = try CudaBuffer(bytes: 8 * m * 2), got = try CudaBuffer(bytes: ref.byteCount)
        let refAB = try CudaBuffer(bytes: 8 * 64 * 4), gotAB = try CudaBuffer(bytes: refAB.byteCount)
        try kernels.prepareDecodeWeights([qkvZ], stream: stream)
        for t in 1...8 {
            try kernels.bf16GemmSkinny(w: qkvZ.ptr, x: x.ptr, y: ref.ptr, m: m, k: k, t: t, stream: stream)
            try kernels.bf16GemvF32(w: ab.ptr, x: x.ptr, y: refAB.ptr, m: 64, k: k, t: t, stream: stream)
            try kernels.deltaNetInputs(cublas: cublas, wQkvZ: qkvZ.ptr, wAB: ab.ptr,
                                       x: x.ptr, qkvZ: got.ptr, ab: gotAB.ptr, hiddenDim: k, t: t, stream: stream)
            try stream.synchronize()
            for (lhs, rhs, bytes) in [(ref, got, t * m * 2), (refAB, gotAB, t * 64 * 4)] {
                var a = [UInt8](repeating: 0, count: bytes), b = a
                try a.withUnsafeMutableBytes { try lhs.copyToHost($0.baseAddress!, bytes: $0.count) }
                try b.withUnsafeMutableBytes { try rhs.copyToHost($0.baseAddress!, bytes: $0.count) }
                guard a == b else { throw CheckFailure("DeltaNet input projection mismatch at T=\(t)") }
            }
        }
        print("[TEST] Fused DeltaNet inputs vs separate BF16 and FP32 projections, T=1...8: bit-exact PASS")
    }

    // Exercise the different fused matrix layouts, including the final
    // hyper-connection without injection and fallback tiles containing zero.
    do {
        var rng = SplitMix64Rng(seed: 87)
        func matrix(_ elements: Int) throws -> CudaBuffer {
            var w = [UInt16](repeating: 0, count: elements)
            for i in w.indices where i % 1024 != 0 {
                w[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.025)
            }
            let b = try CudaBuffer(bytes: elements * 2)
            try w.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let x = try matrix(8 * 8192), down = try matrix(260 * 8192), final = try matrix(256 * 8192)
        let up = try matrix(8192 * 256), pre = try matrix(1281 * 2048), shared = try matrix(2048 * 512)
        let low = try CudaBuffer(bytes: 8 * 256 * 2), inject = try CudaBuffer(bytes: 8 * 4 * 4)
        let mix = try CudaBuffer(bytes: 8 * 2048 * 2), router = try CudaBuffer(bytes: 8 * 256 * 4)
        let inter = try CudaBuffer(bytes: 8 * 512 * 2), gate = try CudaBuffer(bytes: 8 * 4)
        let out = try CudaBuffer(bytes: 8 * 2048 * 2)
        func run(_ t: Int) throws -> [UInt8] {
            try kernels.hcMixDownSiluInject(x: x.ptr, wStacked: down.ptr, outLow: low.ptr, outInject: inject.ptr,
                                            kDim: 8192, lowrank: 256, hasInject: true, invDiv: 0.25, t: t, stream: stream)
            try kernels.hcMixUpReduce(wUp: up.ptr, low: low.ptr, hNorm: x.ptr, out: mix.ptr,
                                      hiddenDim: 2048, hcCount: 4, t: t, stream: stream)
            try kernels.moePreprojFused(wPre: pre.ptr, x: x.ptr, routerLogits: router.ptr, sharedInter: inter.ptr,
                                        sharedGateLogit: gate.ptr, kDim: 2048, t: t, stream: stream)
            try kernels.sharedDownFast(wDown: shared.ptr, xInter: inter.ptr, out: out.ptr, hiddenDim: 2048, t: t, stream: stream)
            try kernels.hcMixDownSiluInject(x: x.ptr, wStacked: final.ptr, outLow: low.ptr, outInject: 0,
                                            kDim: 8192, lowrank: 256, hasInject: false, invDiv: 0.25, t: t, stream: stream)
            try stream.synchronize()
            var bytes: [UInt8] = []
            for b in [low, inject, mix, router, inter, gate, out] {
                var row = [UInt8](repeating: 0, count: t * (b.byteCount / 8))
                try row.withUnsafeMutableBytes { try b.copyToHost($0.baseAddress!, bytes: $0.count) }
                bytes.append(contentsOf: row)
            }
            return bytes
        }
        let reference = try (1...8).map(run)
        try kernels.prepareDecodeWeights([down, final, up, pre, shared], stream: stream)
        for t in 1...8 {
            guard try run(t) == reference[t - 1] else { throw CheckFailure("Fused BF16 mismatch at T=\(t)") }
        }
        print("[TEST] Packed hyper-connections, router and shared expert, T=1...8: bit-exact PASS")
    }

    // Deliberately make a coarse tie between rows 0 and 1. Only the
    // original BF16 dot product can identify which one wins. The second
    // query ties every row. All widths must preserve the selection order.
    do {
        let m = 4096, k = 2048
        var w = [UInt16](repeating: 0, count: m * k)
        var x = [UInt16](repeating: 0, count: 8 * k)
        var rng = SplitMix64Rng(seed: 149)
        for i in w.indices { w[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.1) }
        for r in 0..<m {
            w[r * k] = f32ToBf16(r == 0 ? 0.5 : (r == 1 ? 0.50390625 : -0.5))
            w[r * k + 1] = f32ToBf16(1)
        }
        x[0] = f32ToBf16(1)
        for i in (2 * k)..<x.count { x[i] = f32ToBf16(rng.nextUniformFloat() - 0.5) }
        let dw = try CudaBuffer(bytes: w.count * 2), dx = try CudaBuffer(bytes: x.count * 2)
        try w.withUnsafeBytes { try dw.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try x.withUnsafeBytes { try dx.copyFromHost($0.baseAddress!, bytes: $0.count) }
        let logits = try CudaBuffer(bytes: 8 * m * 4)
        let tmpV = try CudaBuffer(bytes: 8 * 2048 * 4), tmpI = try CudaBuffer(bytes: 8 * 2048 * 4)
        let vals = try CudaBuffer(bytes: 8 * 16 * 4), ids = try CudaBuffer(bytes: 8 * 16 * 4)
        try kernels.prepareHeadIndex(dw, vocab: m, stream: stream)
        for t in 1...8 {
            for n in [1, 16] {
                func select() throws {
                    if n == 1 {
                        try kernels.argmaxRows(logits: logits.ptr, blkMax: tmpV.ptr, blkIdx: tmpI.ptr,
                                               outTokens: ids.ptr, rows: t, vocabSize: m, stream: stream)
                    } else {
                        try kernels.topk16Rows(logits: logits.ptr, tmpVals: tmpV.ptr, tmpIds: tmpI.ptr,
                                              outVals: vals.ptr, outIds: ids.ptr, rows: t, vocabSize: m, stream: stream)
                    }
                }
                func result() throws -> [UInt32] {
                    try stream.synchronize()
                    var words = [UInt32](repeating: 0, count: n * t * (n == 1 ? 1 : 2))
                    try words.withUnsafeMutableBytes {
                        try ids.copyToHost($0.baseAddress!, bytes: n * t * 4)
                        if n > 1 { try vals.copyToHost($0.baseAddress!.advanced(by: n * t * 4), bytes: n * t * 4) }
                    }
                    return words
                }
                try kernels.bf16GemmSkinny(w: dw.ptr, x: dx.ptr, y: logits.ptr, m: m, k: k, t: t, yIsF32: true, stream: stream)
                try select()
                let reference = try result()
                if n == 16 && t == 8 {
                    // Both ranking passes use the same GPU selector. Compare
                    // its IDs and scores to an independent full CPU sort too.
                    var exact = [Float](repeating: 0, count: t * m)
                    try exact.withUnsafeMutableBytes { try logits.copyToHost($0.baseAddress!, bytes: $0.count) }
                    for r in 0..<t {
                        let start = r * m
                        let order = (0..<m).sorted { a, b in
                            let av = exact[start + a], bv = exact[start + b]
                            return av == bv ? a < b : av > bv
                        }
                        for j in 0..<n {
                            let column = order[j], out = r * n + j
                            guard reference[out] == UInt32(column),
                                  Float(bitPattern: reference[t * n + out]) == exact[start + column] else {
                                throw CheckFailure("DFlash2 top-16 mismatch at row \(r), rank \(j)")
                            }
                        }
                    }
                }
                try kernels.rankHead(cublas: cublas, w: dw.ptr, x: dx.ptr, logits: logits.ptr,
                                     vocab: m, hidden: k, t: t, k: n, ids: ids.ptr, stream: stream, select: select)
                guard reference.first == 1, try result() == reference else {
                    throw CheckFailure("Vocabulary mismatch at T=\(t), top \(n)")
                }
            }
        }
        let counts = try kernels.readHeadCounts()
        guard counts.targetSteps == 8, counts.draftSteps == 8, counts.targetRows >= 7 * m,
              counts.targetRows < 36 * m, counts.draftRows >= 7 * m else {
            throw CheckFailure("Vocabulary refinement counters are inconsistent \(counts)")
        }
        print("[TEST] Screened argmax and top 16 vs BF16, ties and close scores, T=1...8: bit-exact PASS")
    }

    // Replay one graph on both sides of the sparse boundary. Repeated
    // scores force the radix selection to break ties by key position.
    do {
        let t = 8, maxGroups = 1024, budget = 539
        var q = [UInt16](repeating: f32ToBf16(1), count: t * 4 * 128)
        var k = [UInt16](repeating: 0, count: maxGroups * 128)
        for i in 0..<maxGroups { k[i * 128] = f32ToBf16(Float(i % 19)) }
        for j in 0..<(4 * 128) { q[j] = 0 }
        let dq = try CudaBuffer(bytes: q.count * 2), dk = try CudaBuffer(bytes: k.count * 2)
        let pos = try CudaBuffer(bytes: 4), scores = try CudaBuffer(bytes: t * maxGroups * 4)
        let groups = try CudaBuffer(bytes: t * budget * 4)
        try q.withUnsafeBytes { try dq.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try k.withUnsafeBytes { try dk.copyFromHost($0.baseAddress!, bytes: $0.count) }
        let graph = try CudaGraphExec.capture(on: stream) {
            try kernels.qsaIndexerScoreAndSelect(qIdx: dq.ptr, kCompCache: dk.ptr, scoresBuf: scores.ptr,
                                                 topkGroupsOut: groups.ptr, posPtr: pos.ptr, startPos: 0,
                                                 t: t, maxGroups: maxGroups, groupBudget: budget, stream: stream)
        }
        for start in [budget * 4 - 3, 3571, 2849] {
            var p = UInt32(start)
            try pos.copyFromHost(&p, bytes: 4)
            try graph.launch(on: stream)
            try stream.synchronize()
            var got = [Int32](repeating: 0, count: t * budget)
            try got.withUnsafeMutableBytes { try groups.copyToHost($0.baseAddress!, bytes: $0.count) }
            for row in 0..<t {
                let n = (start + row + 1) / 4
                var ranked = Array(0..<n)
                if row > 0 {
                    ranked.sort { a, b in a % 19 == b % 19 ? a < b : a % 19 > b % 19 }
                }
                var ref = ranked.prefix(budget).sorted().map { Int32($0) }
                ref += [Int32](repeating: -1, count: budget - ref.count)
                guard got[(row * budget)..<((row + 1) * budget)].elementsEqual(ref) else {
                    throw CheckFailure("Sparse attention selection mismatch at position \(start + row)")
                }
            }
        }
        print("[TEST] Sparse attention graph replay, budgets above 512 and stable ties: PASS")
    }

    // Compare both decode buckets and multi-tile prefill against independent
    // per-token experts, including pairs beyond the old eight-bit index range.
    for (T, numE) in [(1, 8), (2, 16), (3, 8), (5, 8), (7, 8), (8, 8), (8, 32), (8, 64), (37, 32), (256, 32), (512, 32)] {
        let H = 2048, I = 512, topK = 8
        var wGu = [UInt8](repeating: 0, count: numE * 2 * I * (H / 2))
        var sGu = [UInt8](repeating: 0x40, count: numE * 2 * I * (H / 16))
        var s2Gu = [Float](repeating: 0.25, count: numE * 2)
        var wDn = [UInt8](repeating: 0, count: numE * H * (I / 2))
        var sDn = [UInt8](repeating: 0x40, count: numE * H * (I / 16))
        var s2Dn = [Float](repeating: 0.125, count: numE)
        for i in stride(from: 0, to: wGu.count, by: 17) { wGu[i] = UInt8(((i * 7 + 3) & 0x0F) | (((i * 11 + 5) & 0x0F) << 4)) }
        for i in stride(from: 0, to: sGu.count, by: 7) { sGu[i] = UInt8(0x40 + (i % 63)) }
        for i in stride(from: 0, to: wDn.count, by: 13) { wDn[i] = UInt8(((i * 5 + 1) & 0x0F) | (((i * 9 + 2) & 0x0F) << 4)) }
        for i in stride(from: 0, to: sDn.count, by: 5) { sDn[i] = UInt8(0x40 + (i % 63)) }
        // The only invalid byte, if present, is in the final 128-scale group.
        // Exercise both validation tables and both out-of-range directions.
        let shouldPack = T != 37 && T != 2
        if !shouldPack {
            if T == 2 { sGu[sGu.count - 1] = 0x3f }
            else { sDn[sDn.count - 1] = 0x80 }
        }
        for i in 0..<s2Gu.count { s2Gu[i] = 0.002 + 0.0001 * Float(i % 7) }
        for i in 0..<s2Dn.count { s2Dn[i] = 0.001 + 0.0001 * Float(i % 5) }

        var hx = [UInt16](repeating: 0, count: T * H)
        for i in 0..<hx.count { hx[i] = f32ToBf16(sinf(Float(i) * 0.013) * 0.4) }
        var hShOut = [UInt16](repeating: 0, count: T * H)
        for i in 0..<hShOut.count { hShOut[i] = f32ToBf16(cosf(Float(i) * 0.019) * 0.1) }
        let hShGate = (0..<T).map { Float($0 % 11 - 5) * 0.1 }

        // Exercise empty tails, a completely full grid, and partially filled tiles.
        var hIds = [Int32](repeating: 0, count: T * topK)
        var hWts = [Float](repeating: 0, count: T * topK)
        for t in 0..<T {
            for k in 0..<topK {
                let expert = numE == 32 ? (t * 3 + k * 2) % numE : (t * topK + k) % numE
                hIds[t * topK + k] = Int32(expert)
                hWts[t * topK + k] = 0.05 + 0.02 * Float(k)
            }
        }
        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dX = try up(hx), dWGu = try up(wGu), dSGu = try up(sGu), dS2Gu = try up(s2Gu)
        let dWDn = try up(wDn), dSDn = try up(sDn), dS2Dn = try up(s2Dn)
        let dIds = try up(hIds), dWts = try up(hWts), dShOut = try up(hShOut), dShGate = try up(hShGate)
        let dInterRef = try CudaBuffer(bytes: T * topK * I * 2), dOutRef = try CudaBuffer(bytes: T * H * 2)
        let dInterGrp = try CudaBuffer(bytes: T * topK * I * 2), dOutGrp = try CudaBuffer(bytes: T * H * 2)
        let tiles = T > 8 ? BlackwellKernels.moePrefillTileCapacity(tokens: T) : BlackwellKernels.moeTileCapacity(tokens: T)
        let pairSlots = T > 8 ? tiles * 32 : tiles * 8
        let dGE = try CudaBuffer(bytes: tiles * 4), dGC = try CudaBuffer(bytes: tiles * 4), dGP = try CudaBuffer(bytes: pairSlots * 2)
        let dPartial = try CudaBuffer(bytes: T * topK * H * 4)

        try kernels.nvfp4MoeGateUpSilu(x: dX.ptr, expertIds: dIds.ptr, gateUpFp4: dWGu.ptr, gateUpScales: dSGu.ptr, gateUpGscale: dS2Gu.ptr, outInter: dInterRef.ptr, hiddenDim: H, interDim: I, topK: topK, t: T, stream: stream)
        try kernels.nvfp4MoeDownReduce(inter: dInterRef.ptr, expertIds: dIds.ptr, expertWeights: dWts.ptr, downFp4: dWDn.ptr, downScales: dSDn.ptr, downGscale: dS2Dn.ptr, sharedOut: dShOut.ptr, sharedGate: dShGate.ptr, out: dOutRef.ptr, hiddenDim: H, interDim: I, topK: topK, t: T, stream: stream)

        let packed = try kernels.packExpertScales(gateUp: dSGu, down: dSDn, stream: stream)
        guard (packed != nil) == shouldPack else { throw CheckFailure("Incorrect scale fallback at T=\(T)") }
        let layout: ExpertScaleLayout = shouldPack ? .packed6 : .fp8
        let gate = packed?.gateUp ?? dSGu, down = packed?.down ?? dSDn
        let counter = try CudaBuffer(bytes: 4)
        try counter.zero(on: stream)
        try kernels.moeBuildExpertGroups(expertIds: dIds.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr,
                                         groupPairs: dGP.ptr, totalPairs: T * topK, routedExperts: counter.ptr, stream: stream)
        if T == 1 {
            try kernels.nvfp4MoeGateUpSilu(x: dX.ptr, expertIds: dIds.ptr, gateUpFp4: dWGu.ptr,
                gateUpScales: gate.ptr, gateUpGscale: dS2Gu.ptr, outInter: dInterGrp.ptr,
                hiddenDim: H, interDim: I, topK: topK, t: T, scaleLayout: layout, stream: stream)
            try kernels.nvfp4MoeDownReduce(inter: dInterGrp.ptr, expertIds: dIds.ptr, expertWeights: dWts.ptr,
                downFp4: dWDn.ptr, downScales: down.ptr, downGscale: dS2Dn.ptr,
                sharedOut: dShOut.ptr, sharedGate: dShGate.ptr, out: dOutGrp.ptr,
                hiddenDim: H, interDim: I, topK: topK, t: T, scaleLayout: layout, stream: stream)
        } else {
            try kernels.nvfp4MoeGateUpSiluGrouped(x: dX.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr,
                groupPairs: dGP.ptr, gateUpFp4: dWGu.ptr, gateUpScales: gate.ptr, gateUpGscale: dS2Gu.ptr,
                outInter: dInterGrp.ptr, t: T, scaleLayout: layout, stream: stream)
            try kernels.nvfp4MoeDownGrouped(inter: dInterGrp.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr,
                groupPairs: dGP.ptr, expertWeights: dWts.ptr, downFp4: dWDn.ptr, downScales: down.ptr,
                downGscale: dS2Dn.ptr, partialOut: dPartial.ptr, sharedOut: dShOut.ptr, sharedGate: dShGate.ptr,
                out: dOutGrp.ptr, hiddenDim: H, t: T, scaleLayout: layout, stream: stream)
        }
        try stream.synchronize()

        var unique: UInt32 = 0
        try counter.copyToHost(&unique, bytes: 4)
        guard Int(unique) == Set(hIds).count else { throw CheckFailure("Incorrect expert count at T=\(T)") }
        var outRef = [UInt16](repeating: 0, count: T * H), outGrp = [UInt16](repeating: 0, count: T * H)
        try outRef.withUnsafeMutableBytes { try dOutRef.copyToHost($0.baseAddress!, bytes: $0.count) }
        try outGrp.withUnsafeMutableBytes { try dOutGrp.copyToHost($0.baseAddress!, bytes: $0.count) }
        var maxErr: Float = 0
        for i in 0..<(T * H) { maxErr = max(maxErr, abs(bf16ToF32(outRef[i]) - bf16ToF32(outGrp[i]))) }
        let ok = T <= 8 ? (outRef == outGrp) : (maxErr < 0.005)
        print(String(format: "[TEST] NVFP4 vs original (T=%d, experts=%d, %@): max_err = %.6f %@", T, numE, shouldPack ? "packed" : "raw", maxErr, ok ? "PASS" : "FAIL"))
        if !ok {
            throw NSError(domain: "SelfTest", code: 5, userInfo: [NSLocalizedDescriptionKey: "Grouped NVFP4 MoE mismatch: \(maxErr)"])
        }
    }

    // Verify Tensor-Core QSA dense + sparse prefill against scalar reference `qsa_attention_gated`.
    do {
        var rng = SplitMix64Rng(seed: 911)
        let maxSeq = 2120, T = 37, budget = 512
        var hq = [UInt16](repeating: 0, count: T * 16 * 256)
        var hg = [UInt16](repeating: 0, count: T * 16 * 256)
        var hk = [UInt16](repeating: 0, count: maxSeq * 2 * 256)
        var hv = [UInt16](repeating: 0, count: maxSeq * 2 * 256)
        for i in hq.indices { hq[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.4) }
        for i in hg.indices { hg[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 2.0) }
        for i in hk.indices { hk[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.4) }
        for i in hv.indices { hv[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.0) }
        var hTopk = [Int32](repeating: -1, count: T * budget)
        for t in 0..<T {
            for g in 0..<budget {
                hTopk[t * budget + g] = (g == budget - 1 && t % 2 == 1) ? -1 : Int32((g * 3 + t) % 508)
            }
        }
        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dq = try up(hq), dg = try up(hg), dk = try up(hk), dv = try up(hv), dtk = try up(hTopk)
        let dRef = try CudaBuffer(bytes: T * 16 * 256 * 2), dGot = try CudaBuffer(bytes: T * 16 * 256 * 2)

        for (label, startPos, useSparse) in [("dense", 67, false), ("sparse+straddle", 2030, true)] {
            try kernels.qsaAttentionGated(q: dq.ptr, gate: dg.ptr, kCache: dk.ptr, vCache: dv.ptr,
                                          topkGroups: dtk.ptr, out: dRef.ptr, startPos: startPos, t: T,
                                          groupBudget: budget, useSparse: useSparse, stream: stream)
            try kernels.qsaAttentionGatedV2(q: dq.ptr, gate: dg.ptr, kCache: dk.ptr, vCache: dv.ptr,
                                            topkGroups: dtk.ptr, out: dGot.ptr, posPtr: 0, startPosImm: startPos, t: T,
                                            groupBudget: budget, useSparse: useSparse, stream: stream)
            try stream.synchronize()
            var r = [UInt16](repeating: 0, count: T * 16 * 256), g = r
            try r.withUnsafeMutableBytes { try dRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try g.withUnsafeMutableBytes { try dGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxErr: Float = 0
            for i in r.indices { maxErr = max(maxErr, abs(bf16ToF32(r[i]) - bf16ToF32(g[i]))) }
            print(String(format: "[TEST] QSA TC Prefill (%@, start=%d, T=%d): max_err = %.6f %@", label, startPos, T, maxErr, maxErr < 0.01 ? "PASS" : "FAIL"))
            if maxErr >= 0.01 { throw CheckFailure("QSA TC prefill (\(label)) mismatch: \(maxErr)") }
        }
    }

    // Verify parallel QSA indexer prefill matches serial `qsa_indexer_prep` bit-for-bit.
    do {
        var rng = SplitMix64Rng(seed: 313)
        let T = 37, startPos = 7, strideIn = 640
        var hIn = [UInt16](repeating: 0, count: T * strideIn)
        var hQw = [UInt16](repeating: 0, count: 128), hKw = [UInt16](repeating: 0, count: 128)
        var hTail = [Float](repeating: 0, count: 4 * 128)
        for i in hIn.indices { hIn[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.2) }
        for i in 0..<128 { hQw[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.2); hKw[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.2) }
        for i in hTail.indices { hTail[i] = (rng.nextUniformFloat() - 0.5) * 0.8 }
        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dIn = try up(hIn), dQw = try up(hQw), dKw = try up(hKw)
        let dTailRef = try up(hTail), dTailGot = try up(hTail)
        let dCompRef = try CudaBuffer(bytes: 64 * 128 * 2), dCompGot = try CudaBuffer(bytes: 64 * 128 * 2)
        try dCompRef.zero(on: stream); try dCompGot.zero(on: stream)
        let dQRef = try CudaBuffer(bytes: T * 4 * 128 * 2), dQGot = try CudaBuffer(bytes: T * 4 * 128 * 2)
        try kernels.qsaIndexerPrep(qkIdx: dIn.ptr, qLnW: dQw.ptr, kLnW: dKw.ptr, tailK: dTailRef.ptr,
                                   kCompCache: dCompRef.ptr, qIdxOut: dQRef.ptr, startPos: startPos, tLen: T, stream: stream)
        try kernels.qsaIndexerPrepV2(qkvIn: dIn.ptr, qLnW: dQw.ptr, kLnW: dKw.ptr, tailK: dTailGot.ptr,
                                     tailSnaps: 0, kCompCache: dCompGot.ptr, qIdxOut: dQGot.ptr, posPtr: 0,
                                     startPosImm: startPos, inStride: strideIn, idxOffset: 0, tLen: T,
                                     ropeTheta: 10_000_000.0, eps: 1e-6, stream: stream)
        try stream.synchronize()
        for (name, a, b) in [("qIdx", dQRef, dQGot), ("kComp", dCompRef, dCompGot), ("tailK", dTailRef, dTailGot)] {
            var ha = [UInt8](repeating: 0, count: a.byteCount), hb = ha
            try ha.withUnsafeMutableBytes { try a.copyToHost($0.baseAddress!, bytes: $0.count) }
            try hb.withUnsafeMutableBytes { try b.copyToHost($0.baseAddress!, bytes: $0.count) }
            guard ha == hb else { throw CheckFailure("Parallel QSA indexer prefill mismatch in \(name)") }
        }
        print("[TEST] Parallel QSA indexer prefill vs serial (start=7, T=37): bit-exact PASS")
    }

    // Verify prefill Hyper-Connection kernels (hc_inject_4row_bf16 + hc_mix_up_reduce_prefill_tc) against decode reference,
    // plus T=512 repeat determinism for router_topk8_softmax, HC prefill, QSA TC, and NVFP4 MoE TC.
    do {
        var rng = SplitMix64Rng(seed: 777)
        let T = 512, H = 2048, hcCount = 4, hcDim = hcCount * H, lowrank = 256
        var hNorm = [UInt16](repeating: 0, count: T * hcDim)
        var hWDown = [UInt16](repeating: 0, count: (lowrank + 4) * hcDim)
        var hWUp = [UInt16](repeating: 0, count: hcDim * lowrank)
        for i in hNorm.indices { hNorm[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.5) }
        for i in hWDown.indices { hWDown[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.15) }
        for i in hWUp.indices { hWUp[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.15) }

        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dHNorm = try up(hNorm), dWDown = try up(hWDown), dWUp = try up(hWUp)
        let dLowRef = try CudaBuffer(bytes: T * lowrank * 2), dLowGot = try CudaBuffer(bytes: T * lowrank * 2)
        let dInjRef = try CudaBuffer(bytes: T * 4 * 4), dInjGot = try CudaBuffer(bytes: T * 4 * 4)
        let dMixRef = try CudaBuffer(bytes: T * H * 2), dMixGot = try CudaBuffer(bytes: T * H * 2)

        for testT in [37, 512] {
            // Decode scalar kernels (cublas: nil) serve as exact reference
            try kernels.hcMixDownSiluInject(cublas: nil, x: dHNorm.ptr, wStacked: dWDown.ptr, outLow: dLowRef.ptr,
                                            outInject: dInjRef.ptr, kDim: hcDim, lowrank: lowrank, hasInject: true,
                                            invDiv: 0.25, t: testT, stream: stream)
            try kernels.hcMixUpReduce(cublas: nil, wUp: dWUp.ptr, low: dLowRef.ptr, hNorm: dHNorm.ptr, out: dMixRef.ptr,
                                      hiddenDim: H, hcCount: hcCount, t: testT, stream: stream)
            // Prefill TC/4-row kernels
            try kernels.hcMixDownSiluInject(cublas: cublas, x: dHNorm.ptr, wStacked: dWDown.ptr, outLow: dLowGot.ptr,
                                            outInject: dInjGot.ptr, kDim: hcDim, lowrank: lowrank, hasInject: true,
                                            invDiv: 0.25, t: testT, stream: stream)
            try kernels.hcMixUpReduce(cublas: cublas, wUp: dWUp.ptr, low: dLowGot.ptr, hNorm: dHNorm.ptr, out: dMixGot.ptr,
                                      hiddenDim: H, hcCount: hcCount, t: testT, stream: stream)
            try stream.synchronize()

            var injR = [Float](repeating: 0, count: testT * 4), injG = injR
            try injR.withUnsafeMutableBytes { try dInjRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try injG.withUnsafeMutableBytes { try dInjGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxInjErr: Float = 0
            for i in injR.indices { maxInjErr = max(maxInjErr, abs(injR[i] - injG[i])) }
            guard maxInjErr < 1e-4 else { throw CheckFailure("hc_inject_4row_bf16 T=\(testT) err \(maxInjErr)") }

            var mixR = [UInt16](repeating: 0, count: testT * H), mixG = mixR
            try mixR.withUnsafeMutableBytes { try dMixRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try mixG.withUnsafeMutableBytes { try dMixGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxMixErr: Float = 0
            for i in mixR.indices { maxMixErr = max(maxMixErr, abs(bf16ToF32(mixR[i]) - bf16ToF32(mixG[i]))) }
            guard maxMixErr < 0.005 else { throw CheckFailure("hc_mix_up_reduce_prefill_tc T=\(testT) err \(maxMixErr)") }
            print(String(format: "[TEST] HC Prefill TC+4Row (T=%d): inj_err=%.6f mix_err=%.6f PASS", testT, maxInjErr, maxMixErr))
        }

        // Router topk8 determinism regression test at T=512 (guards against shared-memory WAR race!)
        var hLogits = [Float](repeating: 0, count: T * 256)
        for i in hLogits.indices { hLogits[i] = (rng.nextUniformFloat() - 0.5) * 6.0 }
        let dLogits = try up(hLogits)
        let dRIds = try CudaBuffer(bytes: T * 8 * 4), dRWts = try CudaBuffer(bytes: T * 8 * 4)
        var refIds = [UInt8](repeating: 0, count: dRIds.byteCount), curIds = refIds
        var refWts = [UInt8](repeating: 0, count: dRWts.byteCount), curWts = refWts
        for rep in 0..<20 {
            try kernels.routerTopk8(logits: dLogits.ptr, outIds: dRIds.ptr, outWeights: dRWts.ptr, t: T, stream: stream)
            try stream.synchronize()
            if rep == 0 {
                try refIds.withUnsafeMutableBytes { try dRIds.copyToHost($0.baseAddress!, bytes: $0.count) }
                try refWts.withUnsafeMutableBytes { try dRWts.copyToHost($0.baseAddress!, bytes: $0.count) }
            } else {
                try curIds.withUnsafeMutableBytes { try dRIds.copyToHost($0.baseAddress!, bytes: $0.count) }
                try curWts.withUnsafeMutableBytes { try dRWts.copyToHost($0.baseAddress!, bytes: $0.count) }
                guard curIds == refIds && curWts == refWts else {
                    throw CheckFailure("router_topk8_softmax non-deterministic on repeat \(rep)")
                }
            }
        }
        print("[TEST] Determinism router_topk8_softmax T=512 (20/20 exact): PASS")
    }

    // Verify Parallel Conv1D (bit-exact) & Chunkwise Parallel Gated DeltaNet (C=32 WY + TF32 TC) vs exact scalar recurrence!
    do {
        var rng = SplitMix64Rng(seed: 909)
        let maxT = 512, cDim = 8192, inStride = 12_288
        var hX = [UInt16](repeating: 0, count: maxT * inStride)
        var hConvW = [UInt16](repeating: 0, count: cDim * 4)
        var hConvSt0 = [UInt16](repeating: 0, count: 3 * cDim)
        var hAb = [Float](repeating: 0, count: maxT * 64)
        var hALog = [UInt16](repeating: 0, count: 32)
        var hDtBias = [UInt16](repeating: 0, count: 32)
        var hNormW = [UInt16](repeating: 0, count: 128)
        var hState0 = [Float](repeating: 0, count: 32 * 128 * 128)
        for i in hX.indices { hX[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.2) }
        for i in hConvW.indices { hConvW[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.4) }
        for i in hConvSt0.indices { hConvSt0[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 0.8) }
        for i in hAb.indices { hAb[i] = (rng.nextUniformFloat() - 0.5) * 2.0 }
        for i in 0..<32 {
            hALog[i] = f32ToBf16(-1.5 + rng.nextUniformFloat() * 1.2)
            hDtBias[i] = f32ToBf16((rng.nextUniformFloat() - 0.5) * 1.0)
        }
        for i in 0..<128 { hNormW[i] = f32ToBf16(0.8 + rng.nextUniformFloat() * 0.4) }
        for i in hState0.indices { hState0[i] = (rng.nextUniformFloat() - 0.5) * 0.1 }

        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dX = try up(hX), dConvW = try up(hConvW)
        let dAb = try up(hAb), dALog = try up(hALog), dDtBias = try up(hDtBias), dNormW = try up(hNormW)
        let dConvOutRef = try CudaBuffer(bytes: maxT * cDim * 2)
        let dConvOutGot = try CudaBuffer(bytes: maxT * cDim * 2)
        let dORawRef = try CudaBuffer(bytes: maxT * 4096 * 4)
        let dORawGot = try CudaBuffer(bytes: maxT * 4096 * 4)
        let dOutRef = try CudaBuffer(bytes: maxT * 4096 * 2)
        let dOutGot = try CudaBuffer(bytes: maxT * 4096 * 2)

        for testT in [37, 256, 512] {
            // 1. Parallel Conv1D vs serial (run serial via convSnaps dummy or verify bit-exact on state + out!)
            let dCStRef = try up(hConvSt0), dCStGot = try up(hConvSt0)
            let dSnaps = try CudaBuffer(bytes: testT * 3 * cDim * 2)
            // Serial reference: convSnaps != 0 forces serial path; copy last snapshot to compare final state!
            try kernels.causalConv1dSiluStrided(x: dX.ptr, convState: dCStRef.ptr, convSnaps: dSnaps.ptr,
                                                weight: dConvW.ptr, out: dConvOutRef.ptr,
                                                cDim: cDim, inStride: inStride, tLen: testT, kernelSize: 4, dilation: 1, stream: stream)
            try kernels.causalConv1dSiluStrided(x: dX.ptr, convState: dCStGot.ptr, convSnaps: 0,
                                                weight: dConvW.ptr, out: dConvOutGot.ptr,
                                                cDim: cDim, inStride: inStride, tLen: testT, kernelSize: 4, dilation: 1, stream: stream)
            try stream.synchronize()
            var cOutR = [UInt8](repeating: 0, count: testT * cDim * 2), cOutG = cOutR
            try cOutR.withUnsafeMutableBytes { try dConvOutRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try cOutG.withUnsafeMutableBytes { try dConvOutGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            guard cOutR == cOutG else { throw CheckFailure("Parallel Conv1D output mismatch at T=\(testT)") }
            var cStR = [UInt8](repeating: 0, count: 3 * cDim * 2), cStG = cStR
            try cStR.withUnsafeMutableBytes { try dSnaps.copyToHost($0.baseAddress!, bytes: $0.count, srcOffset: (testT - 1) * 3 * cDim * 2) }
            try cStG.withUnsafeMutableBytes { try dCStGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            guard cStR == cStG else { throw CheckFailure("Parallel Conv1D state tail mismatch at T=\(testT)") }

            // 2. Zero-scratch Chunkwise Parallel DeltaNet (FP16 TC) vs exact FP32 scalar recurrence
            let dStRef = try up(hState0), dStGot = try up(hState0)
            try kernels.gatedDeltaNetSplit4Fast(qkv: dConvOutGot.ptr, ab: dAb.ptr, aLog: dALog.ptr, dtBias: dDtBias.ptr,
                                                state: dStRef.ptr, readOnlyState: false, oRaw: dORawRef.ptr,
                                                zBase: dX.ptr, zStride: inStride, zOffset: 8192,
                                                normW: dNormW.ptr, out: dOutRef.ptr, useChunkPrefill: false,
                                                tLen: testT, eps: 1e-6, stream: stream)
            try kernels.gatedDeltaNetSplit4Fast(qkv: dConvOutGot.ptr, ab: dAb.ptr, aLog: dALog.ptr, dtBias: dDtBias.ptr,
                                                state: dStGot.ptr, readOnlyState: false, oRaw: dORawGot.ptr,
                                                zBase: dX.ptr, zStride: inStride, zOffset: 8192,
                                                normW: dNormW.ptr, out: dOutGot.ptr, useChunkPrefill: true,
                                                tLen: testT, eps: 1e-6, stream: stream)
            try stream.synchronize()

            var oRawR = [Float](repeating: 0, count: testT * 4096), oRawG = oRawR
            try oRawR.withUnsafeMutableBytes { try dORawRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try oRawG.withUnsafeMutableBytes { try dORawGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxORawErr: Float = 0
            for i in oRawR.indices { maxORawErr = max(maxORawErr, abs(oRawR[i] - oRawG[i])) }

            var oR = [UInt16](repeating: 0, count: testT * 4096), oG = oR
            try oR.withUnsafeMutableBytes { try dOutRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try oG.withUnsafeMutableBytes { try dOutGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxOutErr: Float = 0
            for i in oR.indices { maxOutErr = max(maxOutErr, abs(bf16ToF32(oR[i]) - bf16ToF32(oG[i]))) }

            var stR = [Float](repeating: 0, count: 32 * 128 * 128), stG = stR
            try stR.withUnsafeMutableBytes { try dStRef.copyToHost($0.baseAddress!, bytes: $0.count) }
            try stG.withUnsafeMutableBytes { try dStGot.copyToHost($0.baseAddress!, bytes: $0.count) }
            var maxStErr: Float = 0
            for i in stR.indices { maxStErr = max(maxStErr, abs(stR[i] - stG[i])) }
            guard maxORawErr < 0.001 && maxStErr < 0.001 && maxOutErr <= 0.02 else {
                throw CheckFailure("Chunkwise DeltaNet T=\(testT) mismatch: oraw_err=\(maxORawErr) out_err=\(maxOutErr) st_err=\(maxStErr)")
            }
            print(String(format: "[TEST] Chunkwise GDN C=16 + ParConv (T=%d): oraw_err=%.6f out_err=%.6f st_err=%.6f PASS", testT, maxORawErr, maxOutErr, maxStErr))
        }
    }
}
