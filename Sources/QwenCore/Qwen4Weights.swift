import Foundation
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenCUDA

public struct Qwen4Config: Sendable {
    public let hiddenSize: Int = 2048
    public let hcCount: Int = 4
    public let hcLowrank: Int = 256
    public let numLayers: Int = 40
    public let vocabSize: Int = 248_320
    public let numExperts: Int = 256
    public let numExpertsPerTok: Int = 8
    public let moeIntermediateSize: Int = 512
    public let sharedExpertIntermediateSize: Int = 512
    public let numAttentionHeads: Int = 16
    public let numKeyValueHeads: Int = 2
    public let headDim: Int = 256
    public let linearNumKeyHeads: Int = 16
    public let linearNumValueHeads: Int = 32
    public let linearHeadDim: Int = 128
    public let linearConvKernelDim: Int = 4
    public let pleLayerIdx: Int = 1 // 0-indexed (ple_layer_ids = [2])
    public let pleConvKernelSize: Int = 4
    public let pleConvDilation: Int = 3
    public let indexerNHeads: Int = 4
    public let indexerKvHeads: Int = 1
    public let indexerHeadDim: Int = 128
    public let indexerBudget: Int = 2048
    public let indexerCompressRatio: Int = 4
    public let ropeTheta: Float = 10_000_000.0
    public let rmsNormEps: Float = 1e-6

    public init() {}

    @inline(__always)
    public func isFullAttention(layer: Int) -> Bool {
        (layer % 4) == 3
    }
}

public struct HyperConnectionWeights {
    public let hcNorm: CudaBuffer           // [8192] BF16
    public let mixDownAndInject: CudaBuffer // [260, 8192] BF16 (256 mixDown + 4 blockInject) or [256, 8192] for final
    public let mixUp: CudaBuffer            // [8192, 256] BF16
    public let hasInject: Bool
}

public struct GatedDeltaNetWeights {
    public let inProjQkvZ: CudaBuffer       // Fused [12288, 2048] BF16 (8192 qkv + 4096 z)
    public let inProjAB: CudaBuffer         // Fused [64, 2048] BF16 (32 a + 32 b)
    public let outProj: CudaBuffer          // [2048, 4096] BF16
    public let conv1d: CudaBuffer           // [8192, 4] BF16
    public let aLog: CudaBuffer             // [32] BF16
    public let dtBias: CudaBuffer           // [32] BF16
    public let norm: CudaBuffer             // [128] BF16 (1-centered!)
}

public struct QSAWeights {
    public let inProjQkvIdx: CudaBuffer     // Fused [9856, 2048] BF16 (8192 q + 512 k + 512 v + 640 idx_qk)
    public let oProj: CudaBuffer            // [2048, 4096] BF16
    public let qNorm: CudaBuffer            // [256] BF16 (0-centered)
    public let kNorm: CudaBuffer            // [256] BF16 (0-centered)
    public let idxQLn: CudaBuffer           // [128] BF16 (0-centered)
    public let idxKLn: CudaBuffer           // [128] BF16 (0-centered)
}

public struct PLEWeights {
    public let keyProj: CudaBuffer      // [8192, 2048] BF16
    public let valueProj: CudaBuffer    // [2048, 2048] BF16
    public let conv1d: CudaBuffer       // [8192, 4] BF16
    public let normKey: CudaBuffer      // [8192] BF16 (0-centered, group=2048)
    public let normQuery: CudaBuffer    // [8192] BF16 (0-centered, group=2048)
    public let normConv: CudaBuffer     // [8192] BF16 (0-centered, group=2048)
}

public enum ExpertBacking {
    case vram(
        gateUpFp4: CudaBuffer,     // [256, 1024, 1024] U8 (256 MiB)
        gateUpScales: CudaBuffer,  // 32 MiB FP8 or 24 MiB packed
        gateUpGscale: CudaBuffer,  // [256, 2] F32
        downFp4: CudaBuffer,       // [256, 2048, 256] U8 (128 MiB)
        downScales: CudaBuffer,    // 16 MiB FP8 or 12 MiB packed
        downGscale: CudaBuffer     // [256] F32
    )
    case pinnedHost(
        gateUpFp4: PinnedBuffer,   // [256, 1024, 1024] U8 (256 MiB in DDR5)
        gateUpScales: PinnedBuffer,// [256, 1024, 128] F8_E4M3 (32 MiB in DDR5)
        gateUpGscale: CudaBuffer,  // [256, 2] F32 (2 KiB in VRAM)
        downFp4: PinnedBuffer,     // [256, 2048, 256] U8 (128 MiB in DDR5)
        downScales: PinnedBuffer,  // [256, 2048, 32] F8_E4M3 (16 MiB in DDR5)
        downGscale: CudaBuffer     // [256] F32 (1 KiB in VRAM)
    )
}

/// Reusable 1-layer VRAM staging buffer (432 MiB) used ONLY when overflow MoE layers live in pinned DDR5 RAM.
public final class ExpertStagingBuffer: @unchecked Sendable {
    public let gateUpFp4: CudaBuffer    // 256 MiB
    public let gateUpScales: CudaBuffer // 32 MiB
    public let downFp4: CudaBuffer      // 128 MiB
    public let downScales: CudaBuffer   // 16 MiB
    public let hostExpertIds: PinnedBuffer // [256 * 8] I32 (8 KiB)

    public init() throws {
        self.gateUpFp4 = try CudaBuffer(bytes: 256 * 1024 * 1024)
        self.gateUpScales = try CudaBuffer(bytes: 256 * 1024 * 128)
        self.downFp4 = try CudaBuffer(bytes: 256 * 2048 * 256)
        self.downScales = try CudaBuffer(bytes: 256 * 2048 * 32)
        self.hostExpertIds = try PinnedBuffer(bytes: 256 * 8 * 4)
    }

    public var vramBytes: UInt64 {
        UInt64(gateUpFp4.byteCount + gateUpScales.byteCount + downFp4.byteCount + downScales.byteCount)
    }
}

public struct MoENVFP4Weights {
    public let experts: ExpertBacking
    public let scaleLayout: ExpertScaleLayout

    // Router & Shared Expert in exact BF16 (always VRAM resident):
    // Stacked [1281, 2048] = [0..255 routerGate, 256..767 sharedGateProj, 768..1279 sharedUpProj, 1280 sharedExpertGate]
    public let moePreProj: CudaBuffer       // [1281, 2048] BF16
    public let sharedDownProj: CudaBuffer   // [2048, 512] BF16
}

public enum TokenMixerWeights {
    case linear(GatedDeltaNetWeights)
    case sparseAttn(QSAWeights)
}

public struct Qwen4LayerWeights {
    public let layerIdx: Int
    public let ple: PLEWeights?
    public let attnHC: HyperConnectionWeights
    public let mixer: TokenMixerWeights
    public let mlpHC: HyperConnectionWeights
    public let moe: MoENVFP4Weights
}

public struct VramBreakdown: Sendable {
    public var nvfp4ExpertsGiB: Double = 0
    public var bf16DenseGiB: Double = 0
    public var lmHeadGiB: Double = 0
    public var dflash2GiB: Double = 0
    public var kvAndStatesGiB: Double = 0
    public var scratchGiB: Double = 0
    public var decodeCacheGiB: Double = 0
    public var residentExpertLayers: Int = 40
    public var pinnedExpertLayers: Int = 0
    public var totalEngineGiB: Double {
        nvfp4ExpertsGiB + bf16DenseGiB + lmHeadGiB + dflash2GiB + kvAndStatesGiB + scratchGiB + decodeCacheGiB
    }

    public init() {}
}

/// Complete resident GPU+Pinned weight container for `RadixArk/Qwen4-35B-A3B-NVFP4`.
/// Automatically keeps all 40 MoE layers in RTX 5090 GDDR7 VRAM when free VRAM allows,
/// and seamlessly overflows excess MoE layers to pinned DDR5 RAM with active-expert PCIe staging
/// when other GPU applications are running.
public final class Qwen4Weights: @unchecked Sendable {
    public let config = Qwen4Config()
    /// Kept in pinned host RAM (`248320 * 2048 * 2 = 0.947 GiB`) to save ~1 GiB of RTX 5090 VRAM!
    public let embedTokensPinned: PinnedBuffer
    public let lmHead: CudaBuffer
    public let finalHCMixer: HyperConnectionWeights
    public let layers: [Qwen4LayerWeights]
    public let expertStaging: ExpertStagingBuffer?
    public let residentExpertLayers: Int
    public let pinnedExpertLayers: Int
    public let vramBytesExperts: UInt64
    public let vramBytesDense: UInt64
    public let vramBytesLmHead: UInt64

    public let packedExpertLayers: Int

    /// Immutable BF16 matrices read by the decode and verification kernels.
    internal var decodeMatrices: [CudaBuffer] {
        var result = [lmHead, finalHCMixer.mixDownAndInject, finalHCMixer.mixUp]
        for layer in layers {
            result += [layer.attnHC.mixDownAndInject, layer.attnHC.mixUp,
                       layer.mlpHC.mixDownAndInject, layer.mlpHC.mixUp,
                       layer.moe.moePreProj, layer.moe.sharedDownProj]
            if let ple = layer.ple { result += [ple.keyProj, ple.valueProj] }
            switch layer.mixer {
            case .linear(let gdn): result += [gdn.inProjQkvZ, gdn.outProj]
            case .sparseAttn(let qsa): result += [qsa.inProjQkvIdx, qsa.oProj]
            }
        }
        return result
    }

    public init(
        modelDir: String,
        stream: CudaStream,
        maxResidentExpertLayers: Int? = nil,
        reserveVramGiB: Double = 2.0,
        plannedExtraVramGiB: Double = 2.0,
        expertScalePacker: BlackwellKernels? = nil,
        onProgress: ((Double, String) -> Void)? = nil
    ) throws {
        let loader = try ShardedSafetensors(dir: modelDir)
        defer { loader.closeAll() }

        // Determine how many MoE expert layers fit cleanly inside currently free RTX 5090 VRAM
        var freeB: UInt64 = 0
        var totalB: UInt64 = 0
        _ = qwen_cuda_mem_info(&freeB, &totalB)
        let gib = 1024.0 * 1024.0 * 1024.0
        let freeGiB = Double(freeB) / gib
        let fixedDenseAndHeadGiB = 3.37 + 0.95
        let layerExpertGiB = 432.0 / 1024.0 // 0.421875 GiB per MoE layer
        let residentLimit: Int
        if let explicit = maxResidentExpertLayers {
            residentLimit = max(0, min(40, explicit))
        } else {
            let needAll40 = fixedDenseAndHeadGiB + plannedExtraVramGiB + 40.0 * layerExpertGiB + 0.8
            if freeGiB >= needAll40 {
                residentLimit = 40
            } else {
                // Leave safety headroom + 0.422 GiB for 1-layer staging buffer
                let avail = max(0.0, freeGiB - fixedDenseAndHeadGiB - plannedExtraVramGiB - reserveVramGiB - layerExpertGiB)
                residentLimit = max(0, min(39, Int(avail / layerExpertGiB)))
            }
        }

        let stageCap = 64 * 1024 * 1024
        let staging = try PinnedBuffer(bytes: stageCap)

        var denseBytes: UInt64 = 0
        var expertBytes: UInt64 = 0

        func uploadBuffer(_ key: String, countAsDense: Bool = true) throws -> CudaBuffer {
            let (entry, ptr) = try loader.tensor(key)
            let buf = try CudaBuffer(bytes: entry.byteCount)
            if entry.byteCount <= stageCap {
                memcpy(staging.rawPtr, ptr, entry.byteCount)
                try buf.copyFromHostAsync(staging.rawPtr, bytes: entry.byteCount, on: stream)
                try stream.synchronize()
            } else {
                var off = 0
                while off < entry.byteCount {
                    let chunk = min(stageCap, entry.byteCount - off)
                    memcpy(staging.rawPtr, ptr.advanced(by: off), chunk)
                    try buf.copyFromHostAsync(staging.rawPtr, bytes: chunk, dstOffset: off, on: stream)
                    try stream.synchronize()
                    off += chunk
                }
            }
            if countAsDense { denseBytes &+= UInt64(entry.byteCount) }
            return buf
        }

        func uploadStacked(_ keys: [String], countAsDense: Bool = true) throws -> CudaBuffer {
            var parts: [(byteCount: Int, ptr: UnsafeRawPointer)] = []
            parts.reserveCapacity(keys.count)
            var totalBytes = 0
            for k in keys {
                let (e, p) = try loader.tensor(k)
                parts.append((e.byteCount, p))
                totalBytes += e.byteCount
            }
            let buf = try CudaBuffer(bytes: totalBytes)
            var dstOff = 0
            for part in parts {
                var off = 0
                while off < part.byteCount {
                    let chunk = min(stageCap, part.byteCount - off)
                    memcpy(staging.rawPtr, part.ptr.advanced(by: off), chunk)
                    try buf.copyFromHostAsync(staging.rawPtr, bytes: chunk, dstOffset: dstOff + off, on: stream)
                    try stream.synchronize()
                    off += chunk
                }
                dstOff += part.byteCount
            }
            if countAsDense { denseBytes &+= UInt64(totalBytes) }
            return buf
        }

        func loadHC(_ prefix: String, hasCombine: Bool) throws -> HyperConnectionWeights {
            let downKeys = hasCombine
                ? ["\(prefix).input_mix_weight_down.weight", "\(prefix).block_inject_weight.weight"]
                : ["\(prefix).input_mix_weight_down.weight"]
            return HyperConnectionWeights(
                hcNorm: try uploadBuffer("\(prefix).hc_norm.weight"),
                mixDownAndInject: try uploadStacked(downKeys),
                mixUp: try uploadBuffer("\(prefix).input_mix_weight_up.weight"),
                hasInject: hasCombine
            )
        }

        onProgress?(0.01, "Loading embed_tokens into pinned DDR5 RAM...")
        let (embEntry, embPtr) = try loader.tensor("model.language_model.embed_tokens.weight")
        let embPin = try PinnedBuffer(bytes: embEntry.byteCount)
        memcpy(embPin.rawPtr, embPtr, embEntry.byteCount)
        self.embedTokensPinned = embPin

        onProgress?(0.03, "Uploading lm_head & final HC mixer to GPU (plan: \(residentLimit)/40 NVFP4 layers in VRAM)...")
        let lmHeadBuf = try uploadBuffer("lm_head.weight", countAsDense: false)
        self.lmHead = lmHeadBuf
        self.vramBytesLmHead = UInt64(lmHeadBuf.byteCount)
        self.finalHCMixer = try loadHC("model.language_model.hyper_connection_mixer", hasCombine: false)

        let expStageBuf: ExpertStagingBuffer?
        if residentLimit < 40 {
            let sb = try ExpertStagingBuffer()
            expertBytes &+= sb.vramBytes
            expStageBuf = sb
        } else {
            expStageBuf = nil
        }
        self.expertStaging = expStageBuf

        let gateUpFp4LayerBytes = 256 * 1024 * 1024   // 256 MiB
        let gateUpScLayerBytes = 256 * 1024 * 128     // 32 MiB
        let downFp4LayerBytes = 256 * 2048 * 256      // 128 MiB
        let downScLayerBytes = 256 * 2048 * 32        // 16 MiB

        let chunkExperts = 32
        let hostScGu = try PinnedBuffer(bytes: gateUpScLayerBytes)
        let hostScDn = try PinnedBuffer(bytes: downScLayerBytes)
        var hostGsGu = [Float](repeating: 1.0, count: 256 * 2)
        var hostGsDn = [Float](repeating: 1.0, count: 256)

        var builtLayers: [Qwen4LayerWeights] = []
        builtLayers.reserveCapacity(40)
        var resCount = 0
        var pinCount = 0

        for l in 0..<40 {
            let p = "model.language_model.layers.\(l)"
            let frac = 0.05 + 0.90 * (Double(l) / 40.0)
            let keepInVram = (l < residentLimit)
            onProgress?(frac, "Loading layer \(l + 1)/40 (\(keepInVram ? "VRAM" : "Pinned DDR5") NVFP4 + BF16 dense)...")

            let ple: PLEWeights?
            if l == config.pleLayerIdx {
                ple = PLEWeights(
                    keyProj: try uploadBuffer("\(p).ple.key_proj.weight"),
                    valueProj: try uploadBuffer("\(p).ple.value_proj.weight"),
                    conv1d: try uploadBuffer("\(p).ple.conv1d.weight"),
                    normKey: try uploadBuffer("\(p).ple.norm_key.weight"),
                    normQuery: try uploadBuffer("\(p).ple.norm_query.weight"),
                    normConv: try uploadBuffer("\(p).ple.norm_conv.weight")
                )
            } else {
                ple = nil
            }

            let attnHC = try loadHC("\(p).attn_hyper_connection", hasCombine: true)
            let mixer: TokenMixerWeights
            if config.isFullAttention(layer: l) {
                mixer = .sparseAttn(QSAWeights(
                    inProjQkvIdx: try uploadStacked([
                        "\(p).self_attn.q_proj.weight",
                        "\(p).self_attn.k_proj.weight",
                        "\(p).self_attn.v_proj.weight",
                        "\(p).self_attn.indexer.index_qk_proj.weight",
                    ]),
                    oProj: try uploadBuffer("\(p).self_attn.o_proj.weight"),
                    qNorm: try uploadBuffer("\(p).self_attn.q_norm.weight"),
                    kNorm: try uploadBuffer("\(p).self_attn.k_norm.weight"),
                    idxQLn: try uploadBuffer("\(p).self_attn.indexer.q_layernorm.weight"),
                    idxKLn: try uploadBuffer("\(p).self_attn.indexer.k_layernorm.weight")
                ))
            } else {
                mixer = .linear(GatedDeltaNetWeights(
                    inProjQkvZ: try uploadStacked([
                        "\(p).linear_attn.in_proj_qkv.weight",
                        "\(p).linear_attn.in_proj_z.weight",
                    ]),
                    inProjAB: try uploadStacked([
                        "\(p).linear_attn.in_proj_a.weight",
                        "\(p).linear_attn.in_proj_b.weight",
                    ]),
                    outProj: try uploadBuffer("\(p).linear_attn.out_proj.weight"),
                    conv1d: try uploadBuffer("\(p).linear_attn.conv1d.weight"),
                    aLog: try uploadBuffer("\(p).linear_attn.A_log"),
                    dtBias: try uploadBuffer("\(p).linear_attn.dt_bias"),
                    norm: try uploadBuffer("\(p).linear_attn.norm.weight")
                ))
            }

            let mlpHC = try loadHC("\(p).mlp_hyper_connection", hasCombine: true)

            let expGateBytes = 512 * 1024 // 512 KiB
            let expGuScBytes = 512 * 128  // 64 KiB
            let expDnBytes = 2048 * 256   // 512 KiB
            let expDnScBytes = 2048 * 32  // 64 KiB

            let guGsDev = try CudaBuffer(bytes: 256 * 2 * 4)
            let dnGsDev = try CudaBuffer(bytes: 256 * 4)
            let backing: ExpertBacking
            var scaleLayout = ExpertScaleLayout.fp8

            if keepInVram {
                let guFp4Dev = try CudaBuffer(bytes: gateUpFp4LayerBytes)
                var guScDev = try CudaBuffer(bytes: gateUpScLayerBytes)
                let dnFp4Dev = try CudaBuffer(bytes: downFp4LayerBytes)
                var dnScDev = try CudaBuffer(bytes: downScLayerBytes)

                for baseE in stride(from: 0, to: 256, by: chunkExperts) {
                    let endE = min(256, baseE + chunkExperts)
                    for e in baseE..<endE {
                        let ep = "\(p).mlp.experts.\(e)"
                        let (_, gwPtr) = try loader.tensor("\(ep).gate_proj.weight")
                        let (_, uwPtr) = try loader.tensor("\(ep).up_proj.weight")
                        let (_, gsPtr) = try loader.tensor("\(ep).gate_proj.weight_scale")
                        let (_, usPtr) = try loader.tensor("\(ep).up_proj.weight_scale")
                        let (_, gs2Ptr) = try loader.tensor("\(ep).gate_proj.weight_scale_2")
                        let (_, us2Ptr) = try loader.tensor("\(ep).up_proj.weight_scale_2")

                        let localIdx = e - baseE
                        let dstQ = staging.rawPtr.advanced(by: localIdx * (2 * expGateBytes))
                        memcpy(dstQ, gwPtr, expGateBytes)
                        memcpy(dstQ.advanced(by: expGateBytes), uwPtr, expGateBytes)

                        let dstS = hostScGu.rawPtr.advanced(by: e * (2 * expGuScBytes))
                        memcpy(dstS, gsPtr, expGuScBytes)
                        memcpy(dstS.advanced(by: expGuScBytes), usPtr, expGuScBytes)

                        hostGsGu[e * 2] = gs2Ptr.load(as: Float.self)
                        hostGsGu[e * 2 + 1] = us2Ptr.load(as: Float.self)
                    }
                    let bytesToCopy = (endE - baseE) * (2 * expGateBytes)
                    try guFp4Dev.copyFromHostAsync(staging.rawPtr, bytes: bytesToCopy, dstOffset: baseE * (2 * expGateBytes), on: stream)
                    try stream.synchronize()
                }
                try guScDev.copyFromHostAsync(hostScGu.rawPtr, bytes: gateUpScLayerBytes, on: stream)
                try hostGsGu.withUnsafeBytes { try guGsDev.copyFromHost($0.baseAddress!, bytes: $0.count) }

                for baseE in stride(from: 0, to: 256, by: chunkExperts) {
                    let endE = min(256, baseE + chunkExperts)
                    for e in baseE..<endE {
                        let ep = "\(p).mlp.experts.\(e)"
                        let (_, dwPtr) = try loader.tensor("\(ep).down_proj.weight")
                        let (_, dsPtr) = try loader.tensor("\(ep).down_proj.weight_scale")
                        let (_, ds2Ptr) = try loader.tensor("\(ep).down_proj.weight_scale_2")

                        let localIdx = e - baseE
                        memcpy(staging.rawPtr.advanced(by: localIdx * expDnBytes), dwPtr, expDnBytes)
                        memcpy(hostScDn.rawPtr.advanced(by: e * expDnScBytes), dsPtr, expDnScBytes)
                        hostGsDn[e] = ds2Ptr.load(as: Float.self)
                    }
                    let bytesToCopy = (endE - baseE) * expDnBytes
                    try dnFp4Dev.copyFromHostAsync(staging.rawPtr, bytes: bytesToCopy, dstOffset: baseE * expDnBytes, on: stream)
                    try stream.synchronize()
                }
                try dnScDev.copyFromHostAsync(hostScDn.rawPtr, bytes: downScLayerBytes, on: stream)
                try hostGsDn.withUnsafeBytes { try dnGsDev.copyFromHost($0.baseAddress!, bytes: $0.count) }
                try stream.synchronize()

                // Validate and replace a single resident layer at a time. The original
                // scale buffers are released before allocating the next layer.
                if let packer = expertScalePacker {
                    do {
                        if let packed = try packer.packExpertScales(gateUp: guScDev, down: dnScDev, stream: stream) {
                            guScDev = packed.gateUp
                            dnScDev = packed.down
                            scaleLayout = .packed6
                        }
                    } catch CudaError.apiError(_, 2, _) {
                        // Temporary buffers did not fit. Keep the original FP8 tables.
                    }
                }
                expertBytes &+= UInt64(gateUpFp4LayerBytes + guScDev.byteCount + downFp4LayerBytes + dnScDev.byteCount + 256 * 3 * 4)
                resCount += 1
                backing = .vram(
                    gateUpFp4: guFp4Dev, gateUpScales: guScDev, gateUpGscale: guGsDev,
                    downFp4: dnFp4Dev, downScales: dnScDev, downGscale: dnGsDev
                )
            } else {
                // Pack into pinned DDR5 RAM (432 MiB/layer); only the 8 active experts per token (~13.5 MiB) stream over PCIe!
                let guFp4Pin = try PinnedBuffer(bytes: gateUpFp4LayerBytes)
                let guScPin = try PinnedBuffer(bytes: gateUpScLayerBytes)
                let dnFp4Pin = try PinnedBuffer(bytes: downFp4LayerBytes)
                let dnScPin = try PinnedBuffer(bytes: downScLayerBytes)

                for e in 0..<256 {
                    let ep = "\(p).mlp.experts.\(e)"
                    let (_, gwPtr) = try loader.tensor("\(ep).gate_proj.weight")
                    let (_, uwPtr) = try loader.tensor("\(ep).up_proj.weight")
                    let (_, gsPtr) = try loader.tensor("\(ep).gate_proj.weight_scale")
                    let (_, usPtr) = try loader.tensor("\(ep).up_proj.weight_scale")
                    let (_, gs2Ptr) = try loader.tensor("\(ep).gate_proj.weight_scale_2")
                    let (_, us2Ptr) = try loader.tensor("\(ep).up_proj.weight_scale_2")

                    let dstQ = guFp4Pin.rawPtr.advanced(by: e * (2 * expGateBytes))
                    memcpy(dstQ, gwPtr, expGateBytes)
                    memcpy(dstQ.advanced(by: expGateBytes), uwPtr, expGateBytes)

                    let dstS = guScPin.rawPtr.advanced(by: e * (2 * expGuScBytes))
                    memcpy(dstS, gsPtr, expGuScBytes)
                    memcpy(dstS.advanced(by: expGuScBytes), usPtr, expGuScBytes)

                    hostGsGu[e * 2] = gs2Ptr.load(as: Float.self)
                    hostGsGu[e * 2 + 1] = us2Ptr.load(as: Float.self)

                    let (_, dwPtr) = try loader.tensor("\(ep).down_proj.weight")
                    let (_, dsPtr) = try loader.tensor("\(ep).down_proj.weight_scale")
                    let (_, ds2Ptr) = try loader.tensor("\(ep).down_proj.weight_scale_2")

                    memcpy(dnFp4Pin.rawPtr.advanced(by: e * expDnBytes), dwPtr, expDnBytes)
                    memcpy(dnScPin.rawPtr.advanced(by: e * expDnScBytes), dsPtr, expDnScBytes)
                    hostGsDn[e] = ds2Ptr.load(as: Float.self)
                }
                try hostGsGu.withUnsafeBytes { try guGsDev.copyFromHost($0.baseAddress!, bytes: $0.count) }
                try hostGsDn.withUnsafeBytes { try dnGsDev.copyFromHost($0.baseAddress!, bytes: $0.count) }
                expertBytes &+= UInt64(256 * 3 * 4)
                pinCount += 1
                backing = .pinnedHost(
                    gateUpFp4: guFp4Pin, gateUpScales: guScPin, gateUpGscale: guGsDev,
                    downFp4: dnFp4Pin, downScales: dnScPin, downGscale: dnGsDev
                )
            }

            let moe = MoENVFP4Weights(
                experts: backing, scaleLayout: scaleLayout,
                moePreProj: try uploadStacked([
                    "\(p).mlp.gate.weight",
                    "\(p).mlp.shared_expert.gate_proj.weight",
                    "\(p).mlp.shared_expert.up_proj.weight",
                    "\(p).mlp.shared_expert_gate.weight",
                ]),
                sharedDownProj: try uploadBuffer("\(p).mlp.shared_expert.down_proj.weight")
            )

            builtLayers.append(Qwen4LayerWeights(
                layerIdx: l,
                ple: ple,
                attnHC: attnHC,
                mixer: mixer,
                mlpHC: mlpHC,
                moe: moe
            ))
        }

        self.layers = builtLayers
        self.packedExpertLayers = builtLayers.filter { $0.moe.scaleLayout == .packed6 }.count
        self.residentExpertLayers = resCount
        self.pinnedExpertLayers = pinCount
        self.vramBytesExperts = expertBytes
        self.vramBytesDense = denseBytes
        onProgress?(0.96, "Qwen4-35B-A3B-NVFP4 loaded (\(resCount)/40 VRAM, \(pinCount)/40 Pinned DDR5)!")
    }

    /// Gathers BF16 token embeddings from pinned DDR5 RAM into a pinned scratch slice and copies H2D.
    public func gatherEmbeddingsToDevice(
        tokenIds: [Int32],
        hostScratch: PinnedBuffer,
        deviceDst: CudaBuffer,
        stream: CudaStream
    ) throws {
        let rowBytes = config.hiddenSize * 2 // 4096 bytes per token
        let srcBase = embedTokensPinned.rawPtr
        let dstBase = hostScratch.rawPtr
        for (i, tok) in tokenIds.enumerated() {
            let tid = max(0, min(config.vocabSize - 1, Int(tok)))
            memcpy(dstBase.advanced(by: i * rowBytes), srcBase.advanced(by: tid * rowBytes), rowBytes)
        }
        try deviceDst.copyFromHostAsync(dstBase, bytes: tokenIds.count * rowBytes, on: stream)
    }
}
