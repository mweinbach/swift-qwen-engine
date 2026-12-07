import Foundation
import Dispatch
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenCUDA
import QwenTokenizer
import QwenNGram
import QwenCore

private func defaultModelDir() -> String {
    QwenModelManager.resolveModelDir(spec: .qwen4NVFP4)
}

private func defaultDFlashDir() -> String {
    QwenModelManager.resolveModelDir(spec: .dflash2)
}

private func writeStderr(_ s: String) {
    FileHandle.standardError.write(Data(s.utf8))
}

private final class CLIDownloadPrinter: @unchecked Sendable {
    private let lock = NSLock()
    private var lastEmitNs: UInt64 = 0
    private var lastFilesDone: Int = -1
    private var printedAny: Bool = false

    func report(_ p: ModelDownloadProgress) {
        lock.lock()
        let now = DispatchTime.now().uptimeNanoseconds
        let elapsedMs = Double(now &- lastEmitNs) / 1e6
        let force = (p.filesCompleted != lastFilesDone) || p.fraction >= 1.0 || !printedAny
        if !force && elapsedMs < 900.0 {
            lock.unlock()
            return
        }
        lastEmitNs = now
        lastFilesDone = p.filesCompleted
        printedAny = true
        lock.unlock()

        let pct = Int((p.fraction * 100.0).rounded())
        let speed = p.speedMBPerSec >= 0.1 ? String(format: " (%.1f MB/s, ETA %@)", p.speedMBPerSec, p.etaString) : ""
        let fileNote = p.currentFile.isEmpty ? "" : " · \(p.currentFile)"
        writeStderr(String(format: "[DOWNLOAD %3d%%] %@ · %@%@ · %d/%d files%@\n",
                           pct, p.modelName, p.sizeSummary, speed, p.filesCompleted, p.filesTotal, fileNote))
    }
}

private struct CLIArgs {
    var command: String = "help"
    var modelDir: String = defaultModelDir()
    var dflashDir: String = defaultDFlashDir()
    var modelRepoId: String? = nil
    var dflashRepoId: String? = nil
    var autoDownload: Bool = QwenModelManager.autoDownloadEnabledByEnv
    var gpuOnly: Bool = false
    var useDFlash: Bool = true
    var prompt: String = "Explain in 3 concise bullet points why NVFP4 MoE + SSD n-gram tables work well on Blackwell GPUs."
    var systemPrompt: String = ""
    var effort: ReasoningEffort = .high
    var maxTokens: Int = 256
    var repeatCount = 1
    var temperature: Float = 0.0
    var topP: Float = 0.95
    var topK: Int = 20
    var presencePenalty: Float = 0.0
    var seed: UInt64 = 42
    var tapMode: DFlashTapMode = .nextAttnMixed
    var maxSeqLen: Int = 16_384
    var ngramCacheMiB: Int? = nil
    var directSSD: Bool = false
    var host: String = "127.0.0.1"
    var port: UInt16 = 8080
    var compareTaps: Bool = false
    var vramLayers: Int? = nil
    var rawArgs: [String] = []
}

private func parseArgs(_ args: [String]) -> CLIArgs {
    var cfg = CLIArgs()
    cfg.rawArgs = args
    guard args.count >= 2 else { return cfg }
    var i = 1
    if !args[1].hasPrefix("-") {
        cfg.command = args[1]
        i = 2
    } else {
        cfg.command = "help"
    }
    while i < args.count {
        let a = args[i]
        func nextVal() -> String? {
            if i + 1 < args.count { i += 1; return args[i] }
            return nil
        }
        switch a {
        case "--model", "-m":
            if let v = nextVal() { cfg.modelDir = v }
        case "--dflash-dir", "-d":
            if let v = nextVal() { cfg.dflashDir = v }
        case "--model-repo", "--repo":
            if let v = nextVal() { cfg.modelRepoId = v }
        case "--dflash-repo":
            if let v = nextVal() { cfg.dflashRepoId = v }
        case "--no-download":
            cfg.autoDownload = false
        case "--auto-download":
            cfg.autoDownload = true
        case "--gpu-only":
            cfg.gpuOnly = true
        case "--no-dflash":
            cfg.useDFlash = false
        case "--dflash":
            cfg.useDFlash = true
        case "--prompt", "-p":
            if let v = nextVal() { cfg.prompt = v }
        case "--system", "-s":
            if let v = nextVal() { cfg.systemPrompt = v }
        case "--effort", "-e":
            if let v = nextVal(), let e = ReasoningEffort(rawValue: v.lowercased()) { cfg.effort = e }
        case "--max-tokens", "-n":
            if let v = nextVal(), let n = Int(v) { cfg.maxTokens = n }
        case "--repeat":
            if let v = nextVal(), let n = Int(v), n > 0 { cfg.repeatCount = n }
        case "--temp", "--temperature":
            if let v = nextVal(), let f = Float(v) { cfg.temperature = f }
        case "--top-p":
            if let v = nextVal(), let f = Float(v) { cfg.topP = f }
        case "--top-k":
            if let v = nextVal(), let k = Int(v) { cfg.topK = k }
        case "--presence-penalty":
            if let v = nextVal(), let f = Float(v) { cfg.presencePenalty = f }
        case "--seed":
            if let v = nextVal(), let s = UInt64(v) { cfg.seed = s }
        case "--tap":
            if let v = nextVal(), let t = DFlashTapMode(rawValue: v) { cfg.tapMode = t }
        case "--max-seq-len":
            if let v = nextVal(), let n = Int(v) { cfg.maxSeqLen = n }
        case "--ngram-cache-mib":
            if let v = nextVal(), let n = Int(v) { cfg.ngramCacheMiB = n }
        case "--direct-ssd":
            cfg.directSSD = true
        case "--host":
            if let v = nextVal() { cfg.host = v }
        case "--port":
            if let v = nextVal(), let p = UInt16(v) { cfg.port = p }
        case "--compare-taps":
            cfg.compareTaps = true
        case "--vram-layers":
            if let v = nextVal(), let n = Int(v) { cfg.vramLayers = n }
        default:
            break
        }
        i += 1
    }
    return cfg
}

// MARK: - Self-Test (CUDA Kernels, Tokenizer, SSD N-Gram)

@inline(__always)
func f32ToBf16(_ x: Float) -> UInt16 {
    let bits = x.bitPattern
    let roundingBias: UInt32 = 0x7FFF + ((bits >> 16) & 1)
    return UInt16((bits &+ roundingBias) >> 16)
}

@inline(__always)
func bf16ToF32(_ b: UInt16) -> Float {
    Float(bitPattern: UInt32(b) << 16)
}

struct CheckFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

private func runSelfTest(_ cfg: CLIArgs) throws {
    print("============================================================")
    print("  Qwen4-35B-A3B-NVFP4 + DFlash2 Swift Blackwell Self-Test")
    print("============================================================")

    // 1. CUDA + Blackwell sm_120a Kernels
    let dev = try CudaDevice(ordinal: 0)
    let stream = try CudaStream()
    let cublas = try CublasHandle(stream: stream)
    let kernels = try BlackwellKernels(device: dev)
    let tel = dev.pollTelemetry()
    print(String(format: "[GPU] %@ (SM %@, %d SMs, L2 %.1f MiB, %@ Memory, %@, CUDA Driver %@)",
                 dev.info.name, dev.info.computeCapString, dev.info.smCount,
                 Double(dev.info.l2CacheBytes) / (1024.0 * 1024.0),
                 dev.info.isUnifiedMemoryBlackwell ? "Unified" : "Discrete",
                 dev.info.memoryDescription,
                 dev.info.cudaDriverString))
    if tel.ok {
        let pwrStr = tel.powerLimitW > 0 ? String(format: "%.1f/%.0fW", tel.powerW, tel.powerLimitW) : String(format: "%.1fW", tel.powerW)
        print(String(format: "[NVML] Temp %u°C | Power %@ | VRAM %.2f/%.2f GiB | SM %u MHz",
                     tel.tempC, pwrStr, tel.vramUsedGiB, tel.vramTotalGiB, tel.smClockMhz))
    }

    // 1a. Verify Qwen4 0-centered RMSNorm vs CPU FP32
    do {
        let rows = 4
        let dim = 2048
        var hx = [UInt16](repeating: 0, count: rows * dim)
        var hw = [UInt16](repeating: 0, count: dim)
        for i in 0..<hx.count { hx[i] = f32ToBf16(sinf(Float(i) * 0.013) * 1.5) }
        for i in 0..<hw.count { hw[i] = f32ToBf16(cosf(Float(i) * 0.021) * 0.2) }

        let dx = try CudaBuffer(bytes: hx.count * 2)
        let dw = try CudaBuffer(bytes: hw.count * 2)
        let dy = try CudaBuffer(bytes: hx.count * 2)
        try hx.withUnsafeBytes { try dx.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try hw.withUnsafeBytes { try dw.copyFromHost($0.baseAddress!, bytes: $0.count) }
        try kernels.qwen4Rmsnorm(x: dx.ptr, w: dw.ptr, out: dy.ptr, numGroups: 1, groupSize: dim, t: rows, weightShared: false, eps: 1e-6, stream: stream)
        try stream.synchronize()

        var hy = [UInt16](repeating: 0, count: rows * dim)
        try hy.withUnsafeMutableBytes { try dy.copyToHost($0.baseAddress!, bytes: $0.count) }

        var maxErr: Float = 0
        for r in 0..<rows {
            var ss: Float = 0
            for j in 0..<dim {
                let v = bf16ToF32(hx[r * dim + j])
                ss += v * v
            }
            let inv = 1.0 / sqrtf(ss / Float(dim) + 1e-6)
            for j in 0..<dim {
                let ref = bf16ToF32(hx[r * dim + j]) * inv * (1.0 + bf16ToF32(hw[j]))
                let got = bf16ToF32(hy[r * dim + j])
                maxErr = max(maxErr, abs(ref - got))
            }
        }
        print(String(format: "[TEST] qwen4_rmsnorm_bf16 (0-centered): max_abs_err = %.6f %@", maxErr, maxErr < 0.02 ? "PASS" : "FAIL"))
        if maxErr >= 0.02 { throw NSError(domain: "SelfTest", code: 1, userInfo: [NSLocalizedDescriptionKey: "RMSNorm failed"]) }
    }

    // 1b. Verify NVFP4 Dequant + Fused MoE Gate/Up/SiLU + Down/Reduce vs CPU FP32
    do {
        // Test with 8 experts, H=64, I=32 (multiples of 16)
        let H = 64
        let I = 32
        let T = 2
        let topK = 8
        let numE = 8

        let fp4Lut: [Float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        func decodeE4M3(_ b: UInt8) -> Float {
            let sign: Float = (b & 0x80) != 0 ? -1.0 : 1.0
            let exp = Int((b >> 3) & 0x0F)
            let man = Int(b & 0x07)
            if exp == 0 { return sign * Float(man) * (1.0 / 512.0) }
            return sign * (1.0 + Float(man) / 8.0) * powf(2.0, Float(exp - 7))
        }

        // Pack synthetic NVFP4 gate_up weights [numE, 2*I, H/2], scales [numE, 2*I, H/16], gscale [numE, 2]
        var wGu = [UInt8](repeating: 0, count: numE * 2 * I * (H / 2))
        var sGu = [UInt8](repeating: 0x38, count: numE * 2 * I * (H / 16))
        let s2Gu = [Float](repeating: 0.25, count: numE * 2) // [gate_s2, up_s2] per expert
        for i in 0..<wGu.count {
            let lo = UInt8((i * 7 + 3) & 0x0F)
            let hi = UInt8((i * 11 + 5) & 0x0F)
            wGu[i] = lo | (hi << 4)
        }
        for i in 0..<sGu.count {
            sGu[i] = UInt8(0x30 + (i % 12))
        }

        var wDn = [UInt8](repeating: 0, count: numE * H * (I / 2))
        let sDn = [UInt8](repeating: 0x38, count: numE * H * (I / 16))
        let s2Dn = [Float](repeating: 0.125, count: numE)
        for i in 0..<wDn.count {
            wDn[i] = UInt8(((i * 5 + 1) & 0x0F) | (((i * 9 + 2) & 0x0F) << 4))
        }

        var hx = [UInt16](repeating: 0, count: T * H)
        for i in 0..<hx.count { hx[i] = f32ToBf16(cosf(Float(i) * 0.17) * 0.5) }
        var hSharedOut = [UInt16](repeating: 0, count: T * H)
        for i in 0..<hSharedOut.count { hSharedOut[i] = f32ToBf16(0.1 * Float(i % 7)) }
        let hSharedGate: [Float] = [0.5, -0.3]

        let hExpertIds: [Int32] = [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0]
        let hExpertW: [Float] = Array(repeating: 0.125, count: T * topK)

        func upload<T>(_ arr: [T]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<T>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }

        let dX = try upload(hx)
        let dWGu = try upload(wGu)
        let dSGu = try upload(sGu)
        let dS2Gu = try upload(s2Gu)
        let dWDn = try upload(wDn)
        let dSDn = try upload(sDn)
        let dS2Dn = try upload(s2Dn)
        let dEIds = try upload(hExpertIds)
        let dEW = try upload(hExpertW)
        let dInter = try CudaBuffer(bytes: T * topK * I * 2)
        let dShOut = try upload(hSharedOut)
        let dShGate = try upload(hSharedGate)
        let dOut = try CudaBuffer(bytes: T * H * 2)

        try kernels.nvfp4MoeGateUpSilu(
            x: dX.ptr, expertIds: dEIds.ptr,
            gateUpFp4: dWGu.ptr, gateUpScales: dSGu.ptr, gateUpGscale: dS2Gu.ptr,
            outInter: dInter.ptr, hiddenDim: H, interDim: I, topK: topK, t: T, stream: stream
        )
        try kernels.nvfp4MoeDownReduce(
            inter: dInter.ptr, expertIds: dEIds.ptr, expertWeights: dEW.ptr,
            downFp4: dWDn.ptr, downScales: dSDn.ptr, downGscale: dS2Dn.ptr,
            sharedOut: dShOut.ptr, sharedGate: dShGate.ptr,
            out: dOut.ptr, hiddenDim: H, interDim: I, topK: topK, t: T, stream: stream
        )
        try stream.synchronize()

        var gotInter = [UInt16](repeating: 0, count: T * topK * I)
        var gotOut = [UInt16](repeating: 0, count: T * H)
        try gotInter.withUnsafeMutableBytes { try dInter.copyToHost($0.baseAddress!, bytes: $0.count) }
        try gotOut.withUnsafeMutableBytes { try dOut.copyToHost($0.baseAddress!, bytes: $0.count) }

        // CPU reference
        var maxInterErr: Float = 0
        var maxOutErr: Float = 0
        for t in 0..<T {
            var accOut = [Float](repeating: 0, count: H)
            for k in 0..<topK {
                let eid = Int(hExpertIds[t * topK + k])
                let rw = hExpertW[t * topK + k]
                var interF = [Float](repeating: 0, count: I)
                for r in 0..<I {
                    var gAcc: Float = 0
                    var uAcc: Float = 0
                    for b in 0..<(H / 16) {
                        let gs = decodeE4M3(sGu[((eid * 2 * I + r) * (H / 16)) + b]) * s2Gu[eid * 2]
                        let us = decodeE4M3(sGu[((eid * 2 * I + I + r) * (H / 16)) + b]) * s2Gu[eid * 2 + 1]
                        for j in 0..<8 {
                            let c0 = b * 16 + j * 2
                            let c1 = c0 + 1
                            let gb = wGu[((eid * 2 * I + r) * (H / 2)) + b * 8 + j]
                            let ub = wGu[((eid * 2 * I + I + r) * (H / 2)) + b * 8 + j]
                            let x0 = bf16ToF32(hx[t * H + c0])
                            let x1 = bf16ToF32(hx[t * H + c1])
                            gAcc += (fp4Lut[Int(gb & 0xF)] * x0 + fp4Lut[Int(gb >> 4)] * x1) * gs
                            uAcc += (fp4Lut[Int(ub & 0xF)] * x0 + fp4Lut[Int(ub >> 4)] * x1) * us
                        }
                    }
                    let siluG = gAcc / (1.0 + expf(-gAcc))
                    let val = siluG * uAcc
                    interF[r] = bf16ToF32(f32ToBf16(val))
                    let got = bf16ToF32(gotInter[(t * topK + k) * I + r])
                    maxInterErr = max(maxInterErr, abs(val - got))
                }
                for h in 0..<H {
                    var dAcc: Float = 0
                    for b in 0..<(I / 16) {
                        let ds = decodeE4M3(sDn[((eid * H + h) * (I / 16)) + b]) * s2Dn[eid]
                        for j in 0..<8 {
                            let c0 = b * 16 + j * 2
                            let c1 = c0 + 1
                            let db = wDn[((eid * H + h) * (I / 2)) + b * 8 + j]
                            dAcc += (fp4Lut[Int(db & 0xF)] * interF[c0] + fp4Lut[Int(db >> 4)] * interF[c1]) * ds
                        }
                    }
                    accOut[h] += rw * dAcc
                }
            }
            let sg = 1.0 / (1.0 + expf(-hSharedGate[t]))
            for h in 0..<H {
                let ref = accOut[h] + sg * bf16ToF32(hSharedOut[t * H + h])
                let got = bf16ToF32(gotOut[t * H + h])
                maxOutErr = max(maxOutErr, abs(ref - got))
            }
        }
        print(String(format: "[TEST] nvfp4_moe_gate_up_silu (PTX e2m1x2/e4m3x2): max_err = %.6f %@", maxInterErr, maxInterErr < 0.05 ? "PASS" : "FAIL"))
        print(String(format: "[TEST] nvfp4_moe_down_reduce + shared gate:        max_err = %.6f %@", maxOutErr, maxOutErr < 0.08 ? "PASS" : "FAIL"))
        if maxInterErr >= 0.05 || maxOutErr >= 0.08 {
            throw NSError(domain: "SelfTest", code: 2, userInfo: [NSLocalizedDescriptionKey: "NVFP4 MoE kernel mismatch"])
        }
    }

    // 1c. Verify cuBLAS BF16 Tensor Core GEMM vs BF16 GEMV
    do {
        let M = 8, K = 256, N = 128
        var hA = [UInt16](repeating: 0, count: M * K)
        var hB = [UInt16](repeating: 0, count: N * K)
        for i in 0..<hA.count { hA[i] = f32ToBf16(sinf(Float(i) * 0.07) * 0.5) }
        for i in 0..<hB.count { hB[i] = f32ToBf16(cosf(Float(i) * 0.05) * 0.5) }
        let dA = try CudaBuffer(bytes: hA.count * 2); try hA.withUnsafeBytes { try dA.copyFromHost($0.baseAddress!, bytes: $0.count) }
        let dB = try CudaBuffer(bytes: hB.count * 2); try hB.withUnsafeBytes { try dB.copyFromHost($0.baseAddress!, bytes: $0.count) }
        let dC1 = try CudaBuffer(bytes: M * N * 2)
        let dC2 = try CudaBuffer(bytes: M * N * 2)
        try cublas.gemmBF16NT(m: M, n: N, k: K, a: dA.ptr, w: dB.ptr, c: dC1.ptr, cIsF32: false)
        try kernels.bf16Gemv(w: dB.ptr, x: dA.ptr, y: dC2.ptr, m: N, k: K, t: M, stream: stream)
        try stream.synchronize()
        var c1 = [UInt16](repeating: 0, count: M * N)
        var c2 = [UInt16](repeating: 0, count: M * N)
        try c1.withUnsafeMutableBytes { try dC1.copyToHost($0.baseAddress!, bytes: $0.count) }
        try c2.withUnsafeMutableBytes { try dC2.copyToHost($0.baseAddress!, bytes: $0.count) }
        var maxErr: Float = 0
        for i in 0..<(M * N) { maxErr = max(maxErr, abs(bf16ToF32(c1[i]) - bf16ToF32(c2[i]))) }
        print(String(format: "[TEST] cuBLAS BF16 Tensor Core GEMM vs bf16_gemv:  max_err = %.6f %@", maxErr, maxErr < 0.08 ? "PASS" : "FAIL"))
        if maxErr >= 0.08 {
            throw NSError(domain: "SelfTest", code: 3, userInfo: [NSLocalizedDescriptionKey: "cuBLAS GEMM mismatch"])
        }
    }

    try runDecodeTests(kernels: kernels, stream: stream, cublas: cublas)

    // 1e. Verify v4 4-Warp Split-R DeltaNet vs Original Split4 Reference
    do {
        let T = 8
        var hQkv = [UInt16](repeating: 0, count: T * 8192)
        var hZ = [UInt16](repeating: 0, count: T * 12288)
        var hAb = [Float](repeating: 0, count: T * 64)
        var hALog = [UInt16](repeating: 0, count: 32)
        var hDt = [UInt16](repeating: 0, count: 32)
        var hNw = [UInt16](repeating: 0, count: 128)
        for i in 0..<hQkv.count { hQkv[i] = f32ToBf16(sinf(Float(i) * 0.017) * 0.5) }
        for i in 0..<hZ.count { hZ[i] = f32ToBf16(cosf(Float(i) * 0.011) * 0.5) }
        for i in 0..<hAb.count { hAb[i] = sinf(Float(i) * 0.13) * 0.4 }
        for i in 0..<32 { hALog[i] = f32ToBf16(-0.5 + 0.02 * Float(i)); hDt[i] = f32ToBf16(-0.2 + 0.01 * Float(i)) }
        for i in 0..<128 { hNw[i] = f32ToBf16(0.9 + 0.002 * Float(i)) }

        func up<U>(_ arr: [U]) throws -> CudaBuffer {
            let b = try CudaBuffer(bytes: arr.count * MemoryLayout<U>.stride)
            try arr.withUnsafeBytes { try b.copyFromHost($0.baseAddress!, bytes: $0.count) }
            return b
        }
        let dQkv = try up(hQkv), dZ = try up(hZ), dAb = try up(hAb), dAL = try up(hALog), dDt = try up(hDt), dNw = try up(hNw)
        let dStRef = try CudaBuffer(bytes: 32 * 128 * 128 * 4); try dStRef.zero(on: stream)
        let dStNew = try CudaBuffer(bytes: 32 * 128 * 128 * 4); try dStNew.zero(on: stream)
        let dORaw = try CudaBuffer(bytes: T * 4096 * 4)
        let dOutRef = try CudaBuffer(bytes: T * 4096 * 2), dOutNew = try CudaBuffer(bytes: T * 4096 * 2)

        try kernels.gatedDeltaNetSplit4(qkv: dQkv.ptr, ab: dAb.ptr, aLog: dAL.ptr, dtBias: dDt.ptr, state: dStRef.ptr, stateSnaps: 0, oRaw: dORaw.ptr, zBase: dZ.ptr, zStride: 12288, zOffset: 8192, normW: dNw.ptr, out: dOutRef.ptr, tLen: T, eps: 1e-6, stream: stream)
        try kernels.gatedDeltaNetSplit4Fast(qkv: dQkv.ptr, ab: dAb.ptr, aLog: dAL.ptr, dtBias: dDt.ptr, state: dStNew.ptr, readOnlyState: false, oRaw: dORaw.ptr, zBase: dZ.ptr, zStride: 12288, zOffset: 8192, normW: dNw.ptr, out: dOutNew.ptr, tLen: T, eps: 1e-6, stream: stream)
        try stream.synchronize()

        var outR = [UInt16](repeating: 0, count: T * 4096), outN = [UInt16](repeating: 0, count: T * 4096)
        var stR = [Float](repeating: 0, count: 32 * 128 * 128), stN = [Float](repeating: 0, count: 32 * 128 * 128)
        try outR.withUnsafeMutableBytes { try dOutRef.copyToHost($0.baseAddress!, bytes: $0.count) }
        try outN.withUnsafeMutableBytes { try dOutNew.copyToHost($0.baseAddress!, bytes: $0.count) }
        try stR.withUnsafeMutableBytes { try dStRef.copyToHost($0.baseAddress!, bytes: $0.count) }
        try stN.withUnsafeMutableBytes { try dStNew.copyToHost($0.baseAddress!, bytes: $0.count) }
        var maxOutErr: Float = 0, maxStErr: Float = 0
        for i in 0..<outR.count { maxOutErr = max(maxOutErr, abs(bf16ToF32(outR[i]) - bf16ToF32(outN[i]))) }
        for i in 0..<stR.count { maxStErr = max(maxStErr, abs(stR[i] - stN[i])) }
        print(String(format: "[TEST] gated_deltanet_split4_fast (4-warp, T=8):   out_err=%.6f st_err=%.6f %@", maxOutErr, maxStErr, (maxOutErr < 0.005 && maxStErr < 1e-4) ? "PASS" : "FAIL"))
        if maxOutErr >= 0.005 || maxStErr >= 1e-4 {
            throw NSError(domain: "SelfTest", code: 6, userInfo: [NSLocalizedDescriptionKey: "4-warp DeltaNet mismatch"])
        }
    }

    if cfg.gpuOnly {
        print("============================================================")
        print("  ALL GPU SELF-TESTS PASSED! (--gpu-only)")
        print("============================================================")
        return
    }

    // 2. Tokenizer + Chat Encoder (auto-downloads models on demand unless --no-download)
    let dlPrinter = CLIDownloadPrinter()
    try QwenModelManager.ensureModel(
        spec: QwenModelSpec.qwen4NVFP4.withRepo(cfg.modelRepoId),
        directory: cfg.modelDir,
        autoDownload: cfg.autoDownload
    ) { dlPrinter.report($0) }
    let tTok0 = DispatchTime.now().uptimeNanoseconds
    let tokenizer = try Qwen4Tokenizer(modelDir: cfg.modelDir)
    let tTok1 = DispatchTime.now().uptimeNanoseconds
    print(String(format: "[TOK] Loaded %d tokens (eos=%d, im_start=%d, im_end=%d, mask=%d) in %.1f ms",
                 tokenizer.vocabSize, tokenizer.eosTokenId, tokenizer.imStartTokenId, tokenizer.imEndTokenId, tokenizer.maskTokenId,
                 Double(tTok1 &- tTok0) / 1e6))

    let testSamples = [
        "Hello, world! RTX 5090 + NVFP4 + DFlash2.",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "你好世界！Qwen4 35B-A3B 推理引擎 🚀",
        "Don't can't won't I'm you've they'll 1234567890   \n\n  tabs\t\there"
    ]
    for s in testSamples {
        let ids = tokenizer.encode(s, allowSpecial: false)
        let dec = tokenizer.decode(ids)
        let ok = (dec == s)
        print("[TOK] Roundtrip (\(ids.count) toks): \(ok ? "PASS" : "FAIL") — first 6 ids: \(ids.prefix(6))")
        if !ok {
            throw NSError(domain: "SelfTest", code: 4, userInfo: [NSLocalizedDescriptionKey: "Tokenizer roundtrip mismatch for: \(s)"])
        }
    }

    let chatEnc = Qwen4ChatEncoder()
    let chatIds = chatEnc.renderTokens(
        tokenizer: tokenizer,
        messages: [ChatMessage(role: "user", content: "What is 2+2?")],
        reasoningEffort: .high
    )
    print("[TOK] ChatEncoder (.high) produced \(chatIds.count) tokens: \(chatIds)")

    // 3. SSD N-Gram Store (19.07 GiB NVMe, 0 VRAM!)
    let ngram = try SSDNGramStore(
        modelDir: cfg.modelDir,
        eosTokenId: Int64(tokenizer.eosTokenId),
        cacheMiB: cfg.ngramCacheMiB ?? 512,
        directSSD: cfg.directSSD
    )
    let probeTokens: [Int32] = [9707, 11, 1879, 0, 248044, 785, 3914, 374]

    // Cold SSD read
    ngram.resetSequenceState()
    ngram.clearCache()
    let tCold0 = DispatchTime.now().uptimeNanoseconds
    let coldVec = try ngram.lookupBF16(inputIds: probeTokens, updateContext: true)
    let tCold1 = DispatchTime.now().uptimeNanoseconds
    let coldUs = Double(tCold1 &- tCold0) / 1000.0
    var firstVals: [Float] = []
    for j in 0..<8 { firstVals.append(bf16ToF32(coldVec[j])) }

    // Warm RAM-cached read
    ngram.resetSequenceState()
    let tWarm0 = DispatchTime.now().uptimeNanoseconds
    _ = try ngram.lookupBF16(inputIds: probeTokens, updateContext: false)
    let tWarm1 = DispatchTime.now().uptimeNanoseconds
    let warmUs = Double(tWarm1 &- tWarm0) / 1000.0
    let stats = ngram.snapshotStats()

    print(String(format: "[SSD-NGRAM] 128 shards indexed (0 VRAM) | scale=%.12f | Cold 8-tok NVMe: %.1f µs (%.1f µs/tok) | Warm cache: %.1f µs | Hit rate: %.1f%%",
                 ngram.weightScale, coldUs, coldUs / Double(probeTokens.count), warmUs, stats.hitRatePct))
    print("[SSD-NGRAM] First 8 dequant BF16 vals of token[0]: \(firstVals.map { String(format: "%.6f", $0) }.joined(separator: ", "))")

    // Single-token cold random NVMe latency benchmark (100 tokens)
    ngram.clearCache()
    ngram.resetSequenceState()
    var randToks: [Int32] = []
    for i in 0..<100 { randToks.append(Int32((i * 1337 + 42) % 200_000)) }
    let tR0 = DispatchTime.now().uptimeNanoseconds
    for tok in randToks {
        _ = try ngram.lookupBF16(inputIds: [tok], updateContext: true)
    }
    let tR1 = DispatchTime.now().uptimeNanoseconds
    let avgSingleUs = Double(tR1 &- tR0) / 1000.0 / Double(randToks.count)
    print(String(format: "[SSD-NGRAM] 100-token sequential cold SSD avg: %.1f µs/token (Layer 0 GPU takes ~150-350 µs -> fully overlapped!)", avgSingleUs))
    print("============================================================")
    print("  ALL SELF-TESTS PASSED!")
    print("============================================================")
}

private func runDownload(_ cfg: CLIArgs) throws {
    let targetSpec = QwenModelSpec.qwen4NVFP4.withRepo(cfg.modelRepoId)
    let dflashSpec = QwenModelSpec.dflash2.withRepo(cfg.dflashRepoId)
    let printer = CLIDownloadPrinter()

    print("============================================================")
    print("  Qwen4 Runtime Model Downloader (Hugging Face)")
    print("============================================================")
    print("Target Model:  \(targetSpec.repoId) -> \(cfg.modelDir)")
    if cfg.useDFlash {
        print("DFlash2 Draft: \(dflashSpec.repoId) -> \(cfg.dflashDir)")
    }

    if QwenModelManager.isModelComplete(at: cfg.modelDir, spec: targetSpec) {
        print("[OK] \(targetSpec.name) is already complete at \(cfg.modelDir)")
    } else {
        try QwenModelManager.ensureModel(spec: targetSpec, directory: cfg.modelDir, autoDownload: true) {
            printer.report($0)
        }
        print("[OK] \(targetSpec.name) verified at \(cfg.modelDir)")
    }

    if cfg.useDFlash {
        let dfPrinter = CLIDownloadPrinter()
        if QwenModelManager.isModelComplete(at: cfg.dflashDir, spec: dflashSpec) {
            print("[OK] \(dflashSpec.name) is already complete at \(cfg.dflashDir)")
        } else {
            try QwenModelManager.ensureModel(spec: dflashSpec, directory: cfg.dflashDir, autoDownload: true) {
                dfPrinter.report($0)
            }
            print("[OK] \(dflashSpec.name) verified at \(cfg.dflashDir)")
        }
    }
    print("All requested models are ready.")
}

// MARK: - Single Prompt Run

private func runPrompt(_ cfg: CLIArgs) throws {
    let tLoad0 = DispatchTime.now().uptimeNanoseconds
    let dlPrinter = CLIDownloadPrinter()
    let engine = try Qwen4Engine(
        modelDir: cfg.modelDir,
        dflashDir: cfg.useDFlash ? cfg.dflashDir : nil,
        maxSeqLen: cfg.maxSeqLen,
        ngramCacheMiB: cfg.ngramCacheMiB,
        directSSD: cfg.directSSD,
        maxResidentExpertLayers: cfg.vramLayers,
        autoDownload: cfg.autoDownload,
        modelRepoId: cfg.modelRepoId,
        dflashRepoId: cfg.dflashRepoId,
        onDownloadProgress: { dlPrinter.report($0) }
    ) { pct, msg in
        let bar = Int(pct * 100)
        if bar == 0 || bar == 2 || bar == 4 || bar == 96 || bar == 98 || bar == 100 || bar % 20 == 0 {
            writeStderr(String(format: "[LOAD %3d%%] %@\n", bar, msg))
        }
    }
    engine.tapMode = cfg.tapMode
    let loadSec = Double(DispatchTime.now().uptimeNanoseconds &- tLoad0) / 1e9
    let vb = engine.vramBreakdown
    writeStderr(String(format: "[READY] Loaded in %.2fs | MoE Experts: %d/40 VRAM, %d/40 Pinned DDR5 | VRAM: %.2f GiB (NVFP4 %.2f + Dense %.2f + lm_head %.2f + DFlash2 %.2f + KV/States %.2f + Scratch %.2f + Packed %.2f) | SSD N-gram: 0.00 GiB VRAM\n",
                       loadSec, vb.residentExpertLayers, vb.pinnedExpertLayers, vb.totalEngineGiB, vb.nvfp4ExpertsGiB, vb.bf16DenseGiB, vb.lmHeadGiB, vb.dflash2GiB, vb.kvAndStatesGiB, vb.scratchGiB, vb.decodeCacheGiB))

    var genCfg = GenerationConfig()
    genCfg.maxNewTokens = cfg.maxTokens
    genCfg.temperature = cfg.temperature
    genCfg.topP = cfg.topP
    genCfg.topK = cfg.topK
    genCfg.presencePenalty = cfg.presencePenalty
    genCfg.reasoningEffort = cfg.effort
    genCfg.useDFlash2 = cfg.useDFlash
    genCfg.seed = cfg.seed

    var messages: [ChatMessage] = []
    if !cfg.systemPrompt.isEmpty {
        messages.append(ChatMessage(role: "system", content: cfg.systemPrompt))
    }
    messages.append(ChatMessage(role: "user", content: cfg.prompt))

    var printedThinkHdr = false
    var printedAnsHdr = false

    let (_, _, metrics) = try engine.generateChat(messages: messages, config: genCfg) { ev in
        if !ev.reasoningDelta.isEmpty {
            if !printedThinkHdr {
                print("\n<think>")
                printedThinkHdr = true
            }
            print(ev.reasoningDelta, terminator: "")
            fflush(nil)
        }
        if !ev.answerDelta.isEmpty {
            if printedThinkHdr && !printedAnsHdr {
                print("\n</think>\n")
                printedAnsHdr = true
            }
            print(ev.answerDelta, terminator: "")
            fflush(nil)
        }
    }
    print("\n")
    let ng = engine.ngram.snapshotStats()
    let tel = engine.device.pollTelemetry()
    print("------------------------------------------------------------")
    print(String(format: "Prompt: %d toks | Generated: %d toks | TTFT: %.1f ms | Prefill: %.1f tok/s | Decode: %.1f tok/s",
                 metrics.promptTokens, metrics.generatedTokens, metrics.ttftMs, metrics.prefillTokPerSec, metrics.decodeTokPerSec))
    if metrics.usedDFlash2 {
        print(String(format: "DFlash2 (%@): Steps %d | AL = %.2f toks/step | Avg Draft: %.2f ms | Avg Verify: %.2f ms",
                     engine.tapMode.rawValue, metrics.dflashSteps, metrics.acceptanceLength, metrics.avgDraftMs, metrics.avgVerifyMs))
    }
    print(String(format: "SSD N-Gram: Lookups %llu | Hit Rate %.1f%% | SSD Reads %llu | Avg %.1f µs",
                 ng.totalLookups, ng.hitRatePct, ng.ssdReads, ng.avgLookupMicros))
    if tel.ok {
        print(String(format: "%@: %u°C | %.1fW | SM %u MHz | VRAM %.2f / %.2f GiB",
                     engine.device.info.name, tel.tempC, tel.powerW, tel.smClockMhz, tel.vramUsedGiB, tel.vramTotalGiB))
    }
}

// MARK: - Benchmark Suite (AR vs DFlash2 + Tap Comparison + Greedy Parity)

// The fastest speculative block is independent of the benchmark prompt.
// Keep the trace-specific estimate next to the measured rate below.
private func reportDFlashPeak(_ engine: Qwen4Engine) {
    guard let peak = engine.dflashPeakRoofline() else { return }
    print(String(format: "[DFlash2 peak] %.1f tok/s theoretical with full drafting | %.0f outputs (all %d proposals + bonus) | %.2f ms/block at %.1f GB/s",
                 peak.tokensPerSecond, peak.outputPerStep, DFlash2Model.numProposals, peak.idealStepMs, peak.peakGBs))
    print(String(format: "  %.3f GB/block (target %.3f + draft %.3f + experts %.3f + state %.3f) | same %.0f experts/layer across the block, minimum head rechecks",
                 peak.bytesPerStep / 1e9, peak.targetBytes / 1e9, peak.draftBytes / 1e9,
                 peak.expertBytes / 1e9, peak.recurrentBytes / 1e9, peak.expertsPerLayer))
}

private func reportRoofline(_ engine: Qwen4Engine, work: DecodeWork, ms: Double) {
    guard ms > 0, work.outputTokens > 0,
          let r = engine.decodeRoofline(for: work),
          let original = engine.decodeRoofline(for: work, originalBF16: true) else { return }
    let actual = Double(work.outputTokens) * 1000 / ms
    if work.speculative, let peak = engine.dflashPeakRoofline() {
        let offered = work.verifiedPositions - work.steps
        if work.modelDrafts == work.steps {
            print(String(format: "  DFlash2 accepted %d/%d proposals | %d/%d four-position passes | %.1f%% of theoretical peak",
                         work.acceptedProposals, offered, work.shortVerifications, work.steps,
                         100 * actual / peak.tokensPerSecond))
        } else {
            print("  DFlash2 model drafts \(work.modelDrafts) (\(work.acceptedProposals - work.acceptedFromLookup)/\(offered - work.lookupProposals) accepted)" +
                  " | Prompt lookup \(work.lookupSteps) (\(work.acceptedFromLookup)/\(work.lookupProposals) accepted)" +
                  " | Target only \(work.targetOnlySteps)")
        }
    }
    if work.indexedTargetSteps + work.indexedDraftSteps > 0 {
        print(String(format: "  Exact vocabulary rows/pass (sum across positions) target %.1f | draft %.1f",
                     Double(work.targetRows) / Double(max(work.indexedTargetSteps, 1)),
                     Double(work.draftRows) / Double(max(work.indexedDraftSteps, 1))))
    }
    print(String(format: "  %d steps | %.2f experts/layer | %.2f output/step | %.3f GB/step (target %.3f + experts %.3f + state %.3f + draft %.3f)",
                 work.steps, r.expertsPerLayer, r.outputPerStep, r.bytesPerStep / 1e9,
                 r.targetBytes / 1e9, r.expertBytes / 1e9, r.recurrentBytes / 1e9, r.draftBytes / 1e9))
    print(String(format: "  [Trace @ %.1f GB/s] BF16 limit %.1f | Current limit %.1f | Measured %.1f tok/s (%.1f%% of trace limit, excludes first token per request)",
                 r.peakGBs, original.tokensPerSecond, r.tokensPerSecond, actual, 100 * actual / r.tokensPerSecond))
    // Estimated matrix and state bytes over elapsed time, not a DRAM counter.
    let stepMs = ms / Double(work.steps)
    print(String(format: "  Modeled traffic %.1f GB/s | %.2f ms/step measured | %.2f ms/step at peak bandwidth",
                 r.bytesPerStep / (stepMs * 1e6), stepMs, r.idealStepMs))
}

private func runBench(_ cfg: CLIArgs) throws {
    print("============================================================")
    print("  Qwen4-35B-A3B-NVFP4 + DFlash2 Blackwell Benchmark Suite")
    print("============================================================")
    let tLoad0 = DispatchTime.now().uptimeNanoseconds
    let dlPrinter = CLIDownloadPrinter()
    let engine = try Qwen4Engine(
        modelDir: cfg.modelDir,
        dflashDir: cfg.useDFlash ? cfg.dflashDir : nil,
        maxSeqLen: cfg.maxSeqLen,
        ngramCacheMiB: cfg.ngramCacheMiB,
        directSSD: cfg.directSSD,
        maxResidentExpertLayers: cfg.vramLayers,
        autoDownload: cfg.autoDownload,
        modelRepoId: cfg.modelRepoId,
        dflashRepoId: cfg.dflashRepoId,
        onDownloadProgress: { dlPrinter.report($0) }
    )
    let loadSec = Double(DispatchTime.now().uptimeNanoseconds &- tLoad0) / 1e9
    let vb = engine.vramBreakdown
    print(String(format: "Model Load: %.2f s | MoE: %d/40 VRAM, %d/40 Pinned DDR5 | VRAM Allocated: %.2f GiB (NVFP4 %.2f + Dense %.2f + lm_head %.2f + DFlash2 %.2f + KV/Snaps %.2f + Scratch %.2f + Packed %.2f)",
                 loadSec, vb.residentExpertLayers, vb.pinnedExpertLayers, vb.totalEngineGiB, vb.nvfp4ExpertsGiB, vb.bf16DenseGiB, vb.lmHeadGiB, vb.dflash2GiB, vb.kvAndStatesGiB, vb.scratchGiB, vb.decodeCacheGiB))

    print("[Expert scales] \(engine.weights.packedExpertLayers)/\(engine.weights.config.numLayers) layers packed losslessly")
    print(String(format: "[Decode Cache] %.2f GiB extra | Dense + full head %.3f GB -> %.3f GB before screening",
                 vb.decodeCacheGiB, Double(engine.weights.vramBytesDense + engine.weights.vramBytesLmHead) / 1e9,
                 Double(engine.decodeWeightBytes) / 1e9))
    reportDFlashPeak(engine)
    var reference: [Int32]?
    for round in 1...cfg.repeatCount {
        if cfg.repeatCount > 1 { print("\n[Run \(round) of \(cfg.repeatCount)]") }
        try runBenchRound(engine, cfg, reference: &reference, includePrefixCheck: round == 1)
    }
}

// FNV-1a over little-endian token IDs lets separate processes compare their
// results. Within one benchmark always check the entire sequence directly.
private func tokenDigest(_ tokens: [Int32]) -> String {
    var h: UInt64 = 14695981039346656037
    for token in tokens {
        var bits = UInt32(bitPattern: token)
        for _ in 0..<4 {
            h = (h ^ UInt64(bits & 255)) &* 1099511628211
            bits >>= 8
        }
    }
    return String(h, radix: 16)
}

private func runBenchRound(_ engine: Qwen4Engine, _ cfg: CLIArgs, reference: inout [Int32]?, includePrefixCheck: Bool) throws {
    let benchPrompt = cfg.prompt
    let messages = [ChatMessage(role: "user", content: benchPrompt)]
    engine.enablePrefixCache = false

    // 1. Greedy Autoregressive Baseline (no DFlash2)
    var arCfg = GenerationConfig()
    arCfg.maxNewTokens = cfg.maxTokens
    arCfg.temperature = 0.0
    arCfg.reasoningEffort = cfg.effort
    arCfg.useDFlash2 = false

    var arTokens: [Int32] = []
    let (_, arAns, arMetrics) = try engine.generateChat(messages: messages, config: arCfg) { ev in
        arTokens.append(ev.tokenId)
    }
    print(String(format: "[AR Baseline]    %3d toks | TTFT %6.1f ms | Prefill %7.1f tok/s | Decode %6.1f tok/s",
                 arMetrics.generatedTokens, arMetrics.ttftMs, arMetrics.prefillTokPerSec, arMetrics.decodeTokPerSec))
    print("  Token digest \(tokenDigest(arTokens))")
    reportRoofline(engine, work: arMetrics.decodeWork, ms: arMetrics.decodeMs)
    if let reference, reference != arTokens {
        throw CheckFailure("Repeated greedy generation changed token IDs")
    }
    reference = arTokens

    // 2. DFlash2 Greedy (test all tap modes when --compare-taps is passed)
    if cfg.useDFlash && engine.dflash == nil {
        throw CheckFailure("DFlash2 weights are unavailable. Use --no-dflash for an AR-only benchmark.")
    }
    let tapModes: [DFlashTapMode] = !cfg.useDFlash ? [] : (cfg.compareTaps ? DFlashTapMode.allCases : [cfg.tapMode])
    for mode in tapModes {
        engine.tapMode = mode
        var dfCfg = arCfg
        dfCfg.useDFlash2 = true
        var dfTokens: [Int32] = []
        let (_, _, dfMetrics) = try engine.generateChat(messages: messages, config: dfCfg) { ev in
            dfTokens.append(ev.tokenId)
        }
        let exactMatch = (dfTokens == arTokens)
        var firstDiff = min(arTokens.count, dfTokens.count)
        for k in 0..<min(dfTokens.count, arTokens.count) {
            if dfTokens[k] != arTokens[k] { firstDiff = k; break }
        }
        let speedup = arMetrics.decodeTokPerSec > 0 ? dfMetrics.decodeTokPerSec / arMetrics.decodeTokPerSec : 0
        print(String(format: "[DFlash2 %-15@] %3d toks | Decode %6.1f tok/s (%.2fx) | AL = %.2f | Draft %.2f ms | Verify %.2f ms | Parity: %@",
                     mode.rawValue, dfMetrics.generatedTokens, dfMetrics.decodeTokPerSec, speedup,
                     dfMetrics.acceptanceLength, dfMetrics.avgDraftMs, dfMetrics.avgVerifyMs,
                     exactMatch ? "EXACT 100%" : "DIFF@\(firstDiff) (ar:\(arTokens.count) vs df:\(dfTokens.count))"))
        reportRoofline(engine, work: dfMetrics.decodeWork, ms: dfMetrics.decodeMs)
        if !exactMatch { throw CheckFailure("DFlash2 differs from greedy decoding at token \(firstDiff)") }
    }
    guard includePrefixCheck else { return }

    // 3. Zero-VRAM Pinned-DDR5 Prefix Cache TTFT & Bit-Exact Parity Check (shared ~220-tok system prompt)
    engine.enablePrefixCache = true
    engine.clearPrefixCache()
    let longSys = """
    You are a precision Blackwell GPU systems engineering assistant specializing in NVIDIA RTX 5090 (sm_120a), \
    CUDA Graphs, NVFP4 E2M1x2 block-16 quantization, Gated DeltaNet recurrent layers, Qwen Sparse Attention with \
    compressed 4-token indexers, and zero-VRAM NVMe SSD n-gram Per-Layer Embeddings. Always answer concisely, \
    accurately, and directly. Verify arithmetic carefully before writing the final answer. Use clean Markdown formatting. \
    Follow all tool schemas and constraints strictly without adding unnecessary boilerplate.
    """
    var pcCfg = GenerationConfig()
    pcCfg.maxNewTokens = 16
    pcCfg.temperature = 0.0
    pcCfg.reasoningEffort = .off
    pcCfg.useDFlash2 = cfg.useDFlash

    let pcMsgs1 = [ChatMessage(role: "system", content: longSys), ChatMessage(role: "user", content: "What is 14 * 15? Number only.")]
    let pcMsgs2 = [ChatMessage(role: "system", content: longSys), ChatMessage(role: "user", content: "What is 16 * 17? Number only.")]
    _ = try engine.generateChat(messages: pcMsgs1, config: pcCfg) { _ in }
    var pcWarmToks: [Int32] = []
    let (_, _, pcWarmM) = try engine.generateChat(messages: pcMsgs2, config: pcCfg) { pcWarmToks.append($0.tokenId) }
    engine.enablePrefixCache = false
    var pcRefToks: [Int32] = []
    let (_, _, pcRefM) = try engine.generateChat(messages: pcMsgs2, config: pcCfg) { pcRefToks.append($0.tokenId) }
    let pcParity = (pcWarmToks == pcRefToks) ? "EXACT 100%" : "DIFF"
    let pcSpeedup = pcWarmM.ttftMs > 0 ? pcRefM.ttftMs / pcWarmM.ttftMs : 0
    print(String(format: "[Prefix Cache]   Cold TTFT %.1f ms -> Warm TTFT %.1f ms (%.2fx faster, %d/%d cached toks, restore %.2f ms) | Parity: %@",
                 pcRefM.ttftMs, pcWarmM.ttftMs, pcSpeedup, pcWarmM.cachedPromptTokens, pcWarmM.promptTokens, pcWarmM.prefixRestoreMs, pcParity))
    guard pcWarmToks == pcRefToks else { throw CheckFailure("Restoring a prefix changed the result") }

    let ng = engine.ngram.snapshotStats()
    print(String(format: "[SSD N-Gram]     Lookups %llu | Hit %.1f%% | SSD Reads %llu | Avg %.1f µs",
                 ng.totalLookups, ng.hitRatePct, ng.ssdReads, ng.avgLookupMicros))
    print("\n--- Sample Answer Preview (first 300 chars) ---")
    print(String(arAns.prefix(300)))
}

// MARK: - Multi-Slot Batched Decode Benchmark (`bench-batch`)

private func runBenchBatch(_ cfg: CLIArgs) throws {
    print("============================================================")
    print("  Qwen4-35B-A3B-NVFP4 Multi-Slot GPU Batch Benchmark")
    print("============================================================")
    let dlPrinter = CLIDownloadPrinter()
    let engine = try Qwen4Engine(
        modelDir: cfg.modelDir,
        dflashDir: cfg.useDFlash ? cfg.dflashDir : nil,
        maxSeqLen: min(cfg.maxSeqLen, 8192),
        ngramCacheMiB: cfg.ngramCacheMiB,
        directSSD: cfg.directSSD,
        maxResidentExpertLayers: cfg.vramLayers,
        autoDownload: cfg.autoDownload,
        modelRepoId: cfg.modelRepoId,
        dflashRepoId: cfg.dflashRepoId,
        onDownloadProgress: { dlPrinter.report($0) }
    )

    reportDFlashPeak(engine)
    let prompts = [
        "What is 17 * 23? Show the steps briefly and give the final integer.",
        "Write a concise 4-line Swift function to check if a string is a palindrome.",
        "Explain in 2 short sentences why NVFP4 quantization fits a 35B MoE model on an RTX 5090.",
        "Name the 4 largest moons of Jupiter in one comma-separated sentence.",
        "Convert 255 decimal to hexadecimal and binary in one line.",
        "Write a 1-sentence explanation of what CUDA Graphs eliminate on Windows WDDM.",
        "If a train travels 90 miles in 1.5 hours, what is its average speed in mph?",
        "List 3 benefits of keeping a 19 GiB n-gram table on NVMe SSD instead of GPU VRAM.",
    ]

    var genCfg = GenerationConfig()
    genCfg.maxNewTokens = min(cfg.maxTokens, 96)
    genCfg.temperature = 0.0
    genCfg.reasoningEffort = cfg.effort
    genCfg.useDFlash2 = cfg.useDFlash

    var references = [Int: [[Int32]]]()
    func measureBatches(showSamples: Bool) throws {
        for bSize in [1, 4, 8] {
            var reqs: [BatchGenerationRequest] = []
            for i in 0..<bSize {
                reqs.append(BatchGenerationRequest(
                    id: "b\(bSize)_\(i)",
                    messages: [ChatMessage(role: "user", content: prompts[i % prompts.count])],
                    config: genCfg
                ))
            }
            var generated = Array(repeating: [Int32](), count: bSize)
            let (results, bm) = try engine.generateBatch(requests: reqs) { slot, event in
                generated[slot].append(event.tokenId)
            }
            if let previous = references[bSize], generated != previous {
                throw CheckFailure("Repeated batch of \(bSize) changed token IDs")
            }
            references[bSize] = generated
            print(String(format: "[Batch B=%d] %4d total toks | Prefill %6.1f ms | Decode %6.1f ms | Aggregate Decode: %6.1f tok/s (%.1f tok/s/req)",
                         bSize, bm.totalGeneratedTokens, bm.prefillWallMs, bm.decodeWallMs,
                         bm.aggregateDecodeTokPerSec, bm.aggregateDecodeTokPerSec / Double(bSize)))
            reportRoofline(engine, work: bm.decodeWork, ms: bm.decodeWallMs)
            print("  Token digests \(generated.map(tokenDigest).joined(separator: ", "))")
            if bSize == 8 && showSamples {
                print("--- Sample B=8 Answers (first 90 chars each) ---")
                for (i, r) in results.enumerated() {
                    let preview = r.answer.replacingOccurrences(of: "\n", with: " ").prefix(90)
                    print("  [\(i)] (\(r.metrics.generatedTokens) toks): \(preview)")
                }
            }
        }
    }
    for round in 1...cfg.repeatCount {
        if cfg.repeatCount > 1 { print("\n[Run \(round) of \(cfg.repeatCount)]") }
        engine.clearPrefixCache()
        try measureBatches(showSamples: round == 1)
    }
}

// MARK: - Hardware Micro-Benchmark (`microbench`, zero model weights required!)

private func runMicrobench() throws {
    let dev = try CudaDevice(ordinal: 0)
    let stream = try CudaStream()
    let cublas = try CublasHandle(stream: stream)
    let kernels = try BlackwellKernels(device: dev)
    let info = dev.info
    print("============================================================")
    print("  Blackwell Hardware Micro-Benchmark")
    print("============================================================")
    print(String(format: "[GPU] %@ | SM %@ (%d SMs) | L2 %.1f MiB | %@ | %@ (Peak ~%.1f GB/s)",
                 info.name, info.computeCapString, info.smCount,
                 Double(info.l2CacheBytes) / (1024.0 * 1024.0),
                 info.isUnifiedMemoryBlackwell ? "Unified Memory" : "Discrete VRAM",
                 info.memoryDescription,
                 info.theoreticalBandwidthGBs))

    let evA = try CudaEvent()
    let evB = try CudaEvent()
    func benchMs(_ iters: Int = 20, _ body: () throws -> Void) throws -> Double {
        for _ in 0..<4 { try body() }
        try stream.synchronize()
        try evA.record(on: stream)
        for _ in 0..<iters { try body() }
        try evB.record(on: stream)
        try stream.synchronize()
        return Double(try CudaEvent.elapsedMs(from: evA, to: evB)) / Double(iters)
    }

    // 1. D2D, H2D, D2H Bandwidth (256 MiB / 64 MiB)
    do {
        let d2dBytes = 256 * 1024 * 1024
        let a = try CudaBuffer(bytes: d2dBytes)
        let b = try CudaBuffer(bytes: d2dBytes)
        try a.zero(on: stream); try b.zero(on: stream)
        let ms = try benchMs(15) {
            try CudaBuffer.copyDeviceToDeviceAsync(dst: b.ptr, src: a.ptr, bytes: d2dBytes, on: stream)
        }
        let gbs = (Double(d2dBytes) * 2.0) / (ms * 1e6)
        print(String(format: "[BW]  D2D 256 MiB: %.2f ms -> %.1f GB/s", ms, gbs))

        let pBytes = 64 * 1024 * 1024
        let pHost = try PinnedBuffer(bytes: pBytes)
        memset(pHost.rawPtr, 1, pBytes)
        let h2dMs = try benchMs(15) { try a.copyFromHostAsync(pHost.rawPtr, bytes: pBytes, on: stream) }
        let d2hMs = try benchMs(15) { try a.copyToHostAsync(pHost.rawPtr, bytes: pBytes, on: stream) }
        print(String(format: "[BW]  Pinned 64 MiB: H2D %.2f ms (%.1f GB/s) | D2H %.2f ms (%.1f GB/s)",
                     h2dMs, Double(pBytes) / (h2dMs * 1e6), d2hMs, Double(pBytes) / (d2hMs * 1e6)))
    }

    // 2. BF16 Linear Shapes: Skinny vs cuBLAS vs 2Row across T=1, 4, 7, 8
    print("\n--- BF16 Linear Kernel Comparison (ms | effective Weight GB/s) ---")
    let maxW = 248_320 * 2048 * 2
    let dW = try CudaBuffer(bytes: maxW)
    let dX = try CudaBuffer(bytes: 16 * 8192 * 2)
    let dY = try CudaBuffer(bytes: 16 * 248_320 * 4)
    try dW.zero(on: stream); try dX.zero(on: stream); try dY.zero(on: stream)

    let shapes: [(name: String, m: Int, k: Int, f32: Bool)] = [
        ("GDN inProjQkvZ [12288x2048]", 12288, 2048, false),
        ("QSA inProjQkvIdx [9856x2048]", 9856, 2048, false),
        ("OutProj [2048x4096]", 2048, 4096, false),
        ("DFlash Down [2048x6144]", 2048, 6144, false),
        ("LM Head [248320x2048] F32", 248320, 2048, true),
    ]
    for sh in shapes {
        let wBytes = Double(sh.m * sh.k * 2)
        for t in [1, 4, 7, 8] {
            if sh.m > 65536 && t == 4 { continue }
            let cublasMs = try benchMs(sh.m > 65536 ? 8 : 20) {
                try cublas.gemmBF16NT(m: t, n: sh.m, k: sh.k, a: dX.ptr, w: dW.ptr, c: dY.ptr, cIsF32: sh.f32)
            }
            let skinnyMs = try benchMs(sh.m > 65536 ? 8 : 20) {
                try kernels.bf16GemmSkinny(w: dW.ptr, x: dX.ptr, y: dY.ptr, m: sh.m, k: sh.k, t: t, yIsF32: sh.f32, stream: stream)
            }
            var extra = ""
            if t == 1 {
                let g1Ms = try benchMs(sh.m > 65536 ? 8 : 20) {
                    if sh.f32 {
                        try kernels.bf16GemvF32(w: dW.ptr, x: dX.ptr, y: dY.ptr, m: sh.m, k: sh.k, t: 1, stream: stream)
                    } else {
                        try kernels.bf16Gemv(w: dW.ptr, x: dX.ptr, y: dY.ptr, m: sh.m, k: sh.k, t: 1, stream: stream)
                    }
                }
                extra = String(format: " | gemv=%.3fms (%.0f GB/s)", g1Ms, wBytes / (g1Ms * 1e6))
            }
            print(String(format: "  %-30@ T=%d: cuBLAS=%.3fms (%5.1f GB/s) | skinny=%.3fms (%5.1f GB/s)%@",
                         sh.name, t,
                         cublasMs, wBytes / (cublasMs * 1e6),
                         skinnyMs, wBytes / (skinnyMs * 1e6),
                         extra))
        }
    }

    // 3. Synthetic 1-Layer NVFP4 MoE Benchmark (T=1 vs T=8 distinct vs T=8 realistic 36 unique experts)
    print("\n--- NVFP4 MoE 1-Layer Benchmark (256 experts, top-8, H=2048, I=512) ---")
    let dGuFp4 = try CudaBuffer(bytes: 256 * 1024 * 1024)
    let dGuSc  = try CudaBuffer(bytes: 256 * 1024 * 128)
    let dGuGs  = try CudaBuffer(bytes: 256 * 2 * 4)
    let dDnFp4 = try CudaBuffer(bytes: 256 * 2048 * 256)
    let dDnSc  = try CudaBuffer(bytes: 256 * 2048 * 32)
    let dDnGs  = try CudaBuffer(bytes: 256 * 4)
    let dIds   = try CudaBuffer(bytes: 8 * 8 * 4)
    let dWts   = try CudaBuffer(bytes: 8 * 8 * 4)
    let dInter = try CudaBuffer(bytes: 8 * 8 * 512 * 2)
    let dOut   = try CudaBuffer(bytes: 8 * 2048 * 2)
    let dShOut = try CudaBuffer(bytes: 8 * 2048 * 2)
    let dShG   = try CudaBuffer(bytes: 8 * 4)
    try dGuFp4.zero(on: stream); try dGuSc.zero(on: stream); try dGuGs.zero(on: stream)
    try dDnFp4.zero(on: stream); try dDnSc.zero(on: stream); try dDnGs.zero(on: stream)
    try dWts.zero(on: stream); try dShOut.zero(on: stream); try dShG.zero(on: stream)

    // Case A: T=1 (8 unique experts = 13.5 MiB)
    let idsT1: [Int32] = [3, 17, 42, 88, 105, 144, 201, 250]
    try idsT1.withUnsafeBytes { try dIds.copyFromHost($0.baseAddress!, bytes: $0.count) }
    let guT1 = try benchMs(30) {
        try kernels.nvfp4MoeGateUpSilu(x: dX.ptr, expertIds: dIds.ptr, gateUpFp4: dGuFp4.ptr, gateUpScales: dGuSc.ptr, gateUpGscale: dGuGs.ptr, outInter: dInter.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 1, stream: stream)
    }
    let dnT1 = try benchMs(30) {
        try kernels.nvfp4MoeDownReduce(inter: dInter.ptr, expertIds: dIds.ptr, expertWeights: dWts.ptr, downFp4: dDnFp4.ptr, downScales: dDnSc.ptr, downGscale: dDnGs.ptr, sharedOut: dShOut.ptr, sharedGate: dShG.ptr, out: dOut.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 1, stream: stream)
    }
    print(String(format: "  T=1 (8 unique = 13.5 MiB):   gateUp=%.3fms + down=%.3fms = %.3fms (%.1f GB/s) -> 40x=%.2fms",
                 guT1, dnT1, guT1 + dnT1, 13.5 * 1.048576 / (guT1 + dnT1), (guT1 + dnT1) * 40))

    // Case B: T=8 (64 distinct experts = 108 MiB)
    let idsT8All = (0..<64).map { Int32(($0 * 3 + 5) % 256) }
    try idsT8All.withUnsafeBytes { try dIds.copyFromHost($0.baseAddress!, bytes: $0.count) }
    let guT8All = try benchMs(15) {
        try kernels.nvfp4MoeGateUpSilu(x: dX.ptr, expertIds: dIds.ptr, gateUpFp4: dGuFp4.ptr, gateUpScales: dGuSc.ptr, gateUpGscale: dGuGs.ptr, outInter: dInter.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 8, stream: stream)
    }
    let dnT8All = try benchMs(15) {
        try kernels.nvfp4MoeDownReduce(inter: dInter.ptr, expertIds: dIds.ptr, expertWeights: dWts.ptr, downFp4: dDnFp4.ptr, downScales: dDnSc.ptr, downGscale: dDnGs.ptr, sharedOut: dShOut.ptr, sharedGate: dShG.ptr, out: dOut.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 8, stream: stream)
    }
    print(String(format: "  T=8 (64 distinct = 108 MiB): gateUp=%.3fms + down=%.3fms = %.3fms (%.1f GB/s) -> 40x=%.2fms",
                 guT8All, dnT8All, guT8All + dnT8All, 108.0 * 1.048576 / (guT8All + dnT8All), (guT8All + dnT8All) * 40))

    // Case C: T=8 (realistic DFlash2 32 unique experts across 64 slots = 54 MiB unique)
    let idsT8Dup = (0..<64).map { Int32(($0 % 32) * 7) }
    try idsT8Dup.withUnsafeBytes { try dIds.copyFromHost($0.baseAddress!, bytes: $0.count) }
    let guT8Dup = try benchMs(15) {
        try kernels.nvfp4MoeGateUpSilu(x: dX.ptr, expertIds: dIds.ptr, gateUpFp4: dGuFp4.ptr, gateUpScales: dGuSc.ptr, gateUpGscale: dGuGs.ptr, outInter: dInter.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 8, stream: stream)
    }
    let dnT8Dup = try benchMs(15) {
        try kernels.nvfp4MoeDownReduce(inter: dInter.ptr, expertIds: dIds.ptr, expertWeights: dWts.ptr, downFp4: dDnFp4.ptr, downScales: dDnSc.ptr, downGscale: dDnGs.ptr, sharedOut: dShOut.ptr, sharedGate: dShG.ptr, out: dOut.ptr, hiddenDim: 2048, interDim: 512, topK: 8, t: 8, stream: stream)
    }
    print(String(format: "  T=8 (32 unique = 54 MiB) ungrouped: gateUp=%.3fms + down=%.3fms = %.3fms -> 40x=%.2fms",
                 guT8Dup, dnT8Dup, guT8Dup + dnT8Dup, (guT8Dup + dnT8Dup) * 40))

    // Case D: Grouped NVFP4 MoE on the exact same 32 unique experts across 64 slots!
    let dGE = try CudaBuffer(bytes: 64 * 4)
    let dGC = try CudaBuffer(bytes: 64 * 4)
    let dGP = try CudaBuffer(bytes: 64 * 8 * 2)
    let dPart = try CudaBuffer(bytes: 8 * 8 * 2048 * 4)
    let grpGu = try benchMs(15) {
        try kernels.moeBuildExpertGroups(expertIds: dIds.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr, groupPairs: dGP.ptr, totalPairs: 64, stream: stream)
        try kernels.nvfp4MoeGateUpSiluGrouped(x: dX.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr, groupPairs: dGP.ptr, gateUpFp4: dGuFp4.ptr, gateUpScales: dGuSc.ptr, gateUpGscale: dGuGs.ptr, outInter: dInter.ptr, t: 8, stream: stream)
    }
    let grpDn = try benchMs(15) {
        try kernels.nvfp4MoeDownGrouped(inter: dInter.ptr, groupExpert: dGE.ptr, groupCount: dGC.ptr, groupPairs: dGP.ptr, expertWeights: dWts.ptr, downFp4: dDnFp4.ptr, downScales: dDnSc.ptr, downGscale: dDnGs.ptr, partialOut: dPart.ptr, sharedOut: dShOut.ptr, sharedGate: dShG.ptr, out: dOut.ptr, hiddenDim: 2048, t: 8, stream: stream)
    }
    print(String(format: "  T=8 (32 unique = 54 MiB) GROUPED:   gateUp=%.3fms + down=%.3fms = %.3fms (%.1f GB/s) -> 40x=%.2fms",
                 grpGu, grpDn, grpGu + grpDn, 54.0 * 1.048576 / (grpGu + grpDn), (grpGu + grpDn) * 40))
}

// MARK: - Multi-Protocol API Server (OpenAI Chat + Responses + Anthropic Messages + Batched APIs)

private func runServe(_ cfg: CLIArgs) throws {
    let dlPrinter = CLIDownloadPrinter()
    let engine = try Qwen4Engine(
        modelDir: cfg.modelDir,
        dflashDir: cfg.useDFlash ? cfg.dflashDir : nil,
        maxSeqLen: cfg.maxSeqLen,
        ngramCacheMiB: cfg.ngramCacheMiB,
        directSSD: cfg.directSSD,
        maxResidentExpertLayers: cfg.vramLayers,
        autoDownload: cfg.autoDownload,
        modelRepoId: cfg.modelRepoId,
        dflashRepoId: cfg.dflashRepoId,
        onDownloadProgress: { dlPrinter.report($0) }
    ) { pct, msg in
        writeStderr(String(format: "[LOAD %3d%%] %@\n", Int(pct * 100), msg))
    }
    engine.tapMode = cfg.tapMode
    let server = OpenAIServer(engine: engine, host: cfg.host, port: cfg.port)
    try server.start()
    print("Qwen4 Blackwell Multi-Protocol API Server listening on http://\(cfg.host):\(cfg.port)")
    print("  OpenAI Chat:       POST /v1/chat/completions  (streaming, tools, reasoning, batched n>1)")
    print("  OpenAI Responses:  POST /v1/responses         (SSE events, previous_response_id, GET/DELETE)")
    print("  Anthropic:         POST /v1/messages          (SSE events, thinking, tools) | POST /v1/messages/count_tokens")
    print("  Batched GPU APIs:  POST /v1/responses/batch | /v1/batches | /v1/messages/batches")
    print("  Discovery:         GET  /health | GET /v1/models")
    print("Press Ctrl+C to stop.")
    dispatchMain()
}

// MARK: - Main Entry

private func printHelp() {
    print("""
    qwen-engine — Native Swift Blackwell Inference Engine (RTX 5090 sm_120a / RTX & DGX Spark GB10 sm_121a)
    Target: RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2 + Zero-VRAM SSD N-Gram PLE

    Commands:
      ui          Launch the Swift-Rune Blackwell Control Center desktop UI (qwen-studio)
      download    Download and verify Qwen4-35B-A3B-NVFP4 + DFlash2 from Hugging Face
      selftest    Verify Blackwell PTX kernels, Tiktoken tokenizer, and SSD n-gram reads (--gpu-only skips model files)
      microbench  Benchmark raw GPU memory bandwidth, BF16 linear, and NVFP4 MoE kernels
      run         Generate a response (auto-downloads models if missing)
      bench       Benchmark AR vs DFlash2 throughput, acceptance length, and greedy parity
      bench-batch Benchmark multi-slot GPU batched decode (B=1 vs B=4 vs B=8 aggregate tok/s)
      profile     Profile Blackwell kernel stages and CUDA Graph launch overhead
      serve       Start OpenAI Chat + Responses + Anthropic Messages + Batched HTTP/SSE server

    Common flags:
      --model <dir>           Path to Qwen4-35B-A3B-NVFP4 directory (auto-downloaded if missing)
      --dflash-dir <dir>      Path to Qwen4-35B-A3B-Dflash2 directory (auto-downloaded if missing)
      --model-repo <id>       Override target Hugging Face repo (default: RadixArk/Qwen4-35B-A3B-NVFP4)
      --dflash-repo <id>      Override DFlash2 Hugging Face repo (default: RadixArk/Qwen4-35B-A3B-Dflash2)
      --no-download           Disable automatic Hugging Face model downloads at runtime
      --gpu-only              In selftest mode, verify CUDA/NVRTC Blackwell kernels without requiring model files
      --no-dflash             Disable DFlash2 speculative decoding
      --prompt <text>         User prompt
      --system <text>         Optional system prompt
      --effort off|low|high|xhigh
      --max-tokens <N>        Maximum generated tokens (default 256)
      --repeat <N>            Repeat bench, bench-batch or profile on one load. Benchmarks check token IDs.
      --temp <F>              Temperature (0.0 = greedy)
      --tap next_attn_mixed|final_hc_mixed|stream_mean|mlp_mixed|curr_attn_mixed (default: next_attn_mixed)
      --compare-taps          In bench mode, benchmark all DFlash2 tap modes against AR baseline
      --ngram-cache-mib <N>   DDR5 cache size for SSD n-gram table (default 512)
      --direct-ssd            Bypass Windows OS page cache (FILE_FLAG_NO_BUFFERING)
      --max-seq-len <N>       Maximum KV cache length (default 16384)
      --host <ip> --port <p>  OpenAI API bind address
    """)
}

do {
    let cfg = parseArgs(CommandLine.arguments)
    switch cfg.command {
    case "ui":
        #if os(Windows)
        let studioName = "qwen-studio.exe"
        #else
        let studioName = "qwen-studio"
        #endif
        let exeDir = (CommandLine.arguments[0] as NSString).deletingLastPathComponent
        let parentDir = (exeDir as NSString).deletingLastPathComponent
        let cwd = FileManager.default.currentDirectoryPath
        let candidates = [
            (exeDir as NSString).appendingPathComponent(studioName),
            ((parentDir as NSString).appendingPathComponent("release") as NSString).appendingPathComponent(studioName),
            ((parentDir as NSString).appendingPathComponent("debug") as NSString).appendingPathComponent(studioName),
            (((cwd as NSString).appendingPathComponent(".build") as NSString).appendingPathComponent("release") as NSString).appendingPathComponent(studioName),
            (((cwd as NSString).appendingPathComponent(".build") as NSString).appendingPathComponent("debug") as NSString).appendingPathComponent(studioName),
        ]
        guard let studioExe = candidates.first(where: { FileManager.default.fileExists(atPath: $0) }) else {
            writeStderr("\(studioName) not found. Build it with: swift build -c release --product qwen-studio\n")
            exit(1)
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: studioExe)
        p.arguments = Array(CommandLine.arguments.dropFirst(2))
        try p.run()
        p.waitUntilExit()
        exit(p.terminationStatus)
    case "download":
        try runDownload(cfg)
    case "selftest":
        try runSelfTest(cfg)
    case "run":
        try runPrompt(cfg)
    case "bench":
        try runBench(cfg)
    case "bench-batch":
        try runBenchBatch(cfg)
    case "profile":
        let dlPrinter = CLIDownloadPrinter()
        let engine = try Qwen4Engine(
            modelDir: cfg.modelDir,
            dflashDir: cfg.useDFlash ? cfg.dflashDir : nil,
            maxSeqLen: min(cfg.maxSeqLen, 8192),
            ngramCacheMiB: cfg.ngramCacheMiB,
            directSSD: cfg.directSSD,
            maxResidentExpertLayers: cfg.vramLayers,
            autoDownload: cfg.autoDownload,
            modelRepoId: cfg.modelRepoId,
            dflashRepoId: cfg.dflashRepoId,
            onDownloadProgress: { dlPrinter.report($0) }
        )
        for round in 1...cfg.repeatCount {
            if cfg.repeatCount > 1 { print("\n[Run \(round) of \(cfg.repeatCount)]") }
            print(try engine.profileBreakdown(t: 1, verifyMode: false))
            print(try engine.profileBreakdown(t: 8, verifyMode: true))
            print(try engine.profileBreakdown(t: 256, verifyMode: false))
            if engine.state.maxBatch >= 512 {
                print(try engine.profileBreakdown(t: 512, verifyMode: false))
            }
        }
    case "microbench":
        try runMicrobench()
    case "serve":
        try runServe(cfg)
    default:
        printHelp()
    }
} catch {
    writeStderr("ERROR: \(error)\n")
    exit(1)
}
