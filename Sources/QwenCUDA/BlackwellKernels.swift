import Foundation
import CCudaBridge

/// Bytes required to store 128 FP8 block scales in a resident expert table.
public enum ExpertScaleLayout: UInt64, Sendable {
    case fp8 = 128
    case packed6 = 96
}

/// Compiles (with persistent disk cubin cache) and launches all Blackwell sm_120a kernels
/// for Qwen4-35B-A3B-NVFP4 + DFlash2 speculative decoding.
public final class BlackwellKernels: @unchecked Sendable {
    private let module: QwenModule

    public let fnBf16Gemv: QwenFunction
    public let fnBf16GemvF32: QwenFunction
    public let fnBf16GemvSmallMF32: QwenFunction
    public let fnNvfp4MoeGateUpSilu: QwenFunction
    public let fnNvfp4MoeDownReduce: QwenFunction
    public let fnNvfp4DequantF32: QwenFunction
    public let fnQwen4Rmsnorm: QwenFunction
    public let fnStdRmsnorm: QwenFunction
    public let fnSiluDiv: QwenFunction
    public let fnHcMixReduce: QwenFunction
    public let fnHcInjectAdd: QwenFunction
    public let fnBroadcastHc: QwenFunction
    public let fnHcStreamMean: QwenFunction
    public let fnCopyAuxTap: QwenFunction
    public let fnPleGate: QwenFunction
    public let fnCausalConv1dSilu: QwenFunction
    public let fnAddInplace: QwenFunction
    public let fnAddBf16: QwenFunction
    public let fnSiluMul: QwenFunction
    public let fnRouterTopk8: QwenFunction
    public let fnGatedDeltaNet: QwenFunction
    public let fnQsaPrepQGateRope: QwenFunction
    public let fnQsaPrepKvRopeStore: QwenFunction
    public let fnQsaIndexerPrep: QwenFunction
    public let fnQsaIndexerScore: QwenFunction
    public let fnQsaSelectTopk: QwenFunction
    public let fnQsaAttentionGated: QwenFunction
    public let fnDflashGroupedConv: QwenFunction
    public let fnDflashNormRope128: QwenFunction
    public let fnDflashStoreVRing: QwenFunction
    public let fnDflashSlidingAttn: QwenFunction
    public let fnTopk16Stage1: QwenFunction
    public let fnTopk16Stage2: QwenFunction
    public let fnDflashSelectorLattice: QwenFunction
    public let fnArgmaxStage1: QwenFunction
    public let fnArgmaxStage2: QwenFunction

    // Fused Blackwell High-Bandwidth + CUDA-Graph Pos-Ptr + Multi-Slot Batched Kernels
    public let fnBf16Gemv2Row: QwenFunction
    public let fnBf16Gemv2RowF32: QwenFunction
    public let fnHcMixDownSiluInject: QwenFunction
    public let fnHcMixUpReduce: QwenFunction
    public let fnMoePreprojFused: QwenFunction
    public let fnSharedDownFast: QwenFunction
    public let fnCausalConv1dSiluStrided: QwenFunction
    public let fnGatedDeltaNetSplit4: QwenFunction
    public let fnGdnGatedRmsnormStrided: QwenFunction
    public let fnQsaPrepQGateRopeV2: QwenFunction
    public let fnQsaPrepKvRopeStoreV2: QwenFunction
    public let fnQsaIndexerPrepV2: QwenFunction
    public let fnQsaAttentionGatedV2: QwenFunction
    public let fnCommitVerifySnapsFused: QwenFunction
    public let fnSiluMulStrided: QwenFunction
    public let fnDflashNormRope128V2: QwenFunction
    public let fnDflashSlidingAttnV2: QwenFunction
    public let fnDflashSelectorLatticeV2: QwenFunction
    public let fnCausalConv1dSiluBatched: QwenFunction
    public let fnGatedDeltaNetBatched: QwenFunction
    public let fnQsaPrepQGateRopeBatched: QwenFunction
    public let fnQsaPrepKvRopeStoreBatched: QwenFunction
    public let fnQsaIndexerPrepBatched: QwenFunction
    public let fnQsaAttentionGatedBatched: QwenFunction

    // v3 Zero-Spill High-BW Blackwell Kernels
    public let fnNvfp4MoeDownReduceFast: QwenFunction
    public let fnHcInjectAddRmsnorm: QwenFunction
    public let fnBf16GemmSkinny: QwenFunction
    public let fnBf16GemmSkinnyF32: QwenFunction
    private let fnPackExpertScales: QwenFunction
    private let fnPackBF16: QwenFunction
    private let fnPackedLinear: QwenFunction
    private let fnGdnPackedInput: QwenFunction
    private let fnBuildHeadIndex: QwenFunction
    private let fnScreenHead: QwenFunction
    private let fnHeadThreshold: QwenFunction
    private let fnRefineHead: QwenFunction
    private var headIndex: HeadIndex?
    // Populated once before graph capture. Retain the originals as well, so a
    // cached device address can never be recycled for a different matrix.
    private var decodeWeights: [QwenDevicePtr: (source: CudaBuffer, packed: CudaBuffer, bytesRead: Int)] = [:]

    // v4 GB10 / RTX Spark N1X Bandwidth-Optimal Kernels
    public let isUnifiedMemoryBlackwell: Bool
    public let fnMoeBuildExpertGroups: QwenFunction
    public let fnNvfp4MoeGateUpSiluGrouped: QwenFunction
    public let fnNvfp4MoeDownGrouped: QwenFunction
    public let fnMoeSumSlotsShared: QwenFunction
    public let fnGatedDeltaNetSplit4Fast: QwenFunction
    public let fnCommitGdnReplayAll30: QwenFunction
    public let fnGatedDeltaNetBatchedFast: QwenFunction
    public let fnDflashStoreVRingV2: QwenFunction

    // v5 Prefill-Specialized Kernels
    public let fnQsaIndexerPrepPrefillMain: QwenFunction
    public let fnQsaIndexerPrepPrefillTail: QwenFunction
    public let fnQsaAttentionPrefillDenseTc: QwenFunction
    public let fnQsaAttentionPrefillSparseTc: QwenFunction
    public let fnMoeBuildExpertGroupsPrefill: QwenFunction
    public let fnNvfp4MoeGateUpSiluPrefillTc: QwenFunction
    public let fnNvfp4MoeDownPrefillTc: QwenFunction
    public let fnHcInject4Row: QwenFunction
    public let fnHcMixUpReducePrefillTc: QwenFunction
    public let fnCausalConv1dSiluStridedPrefill: QwenFunction
    public let fnCausalConv1dStateTail: QwenFunction
    public let fnGdnChunk16FusedF16Tc: QwenFunction

    public init(device: CudaDevice, kernelSourcePath: String? = nil) throws {
        self.isUnifiedMemoryBlackwell = device.info.isUnifiedMemoryBlackwell
        let archCandidates: [String]
        if device.info.computeMajor == 12 && device.info.computeMinor == 1 {
            // NVIDIA GB10 Blackwell (DGX / RTX Spark): prefer sm_121a, fall back to sm_120a if older NVRTC
            archCandidates = ["sm_121a", "sm_120a"]
        } else if device.info.computeMajor >= 12 {
            archCandidates = ["sm_120a"]
        } else if device.info.computeMajor >= 10 {
            archCandidates = ["sm_100a"]
        } else {
            archCandidates = ["sm_\(device.info.computeMajor)\(device.info.computeMinor)"]
        }

        let source = try Self.loadKernelSource(explicitPath: kernelSourcePath)
        var compiledData: Data? = nil
        var lastError: Error? = nil
        for arch in archCandidates {
            do {
                compiledData = try Self.compileOrLoadCachedCubin(source: source, arch: arch)
                break
            } catch {
                lastError = error
            }
        }
        guard let cubinData = compiledData else {
            throw lastError ?? CudaError.compileError("Failed to compile kernels for \(archCandidates)")
        }

        var mod: QwenModule?
        let rc = cubinData.withUnsafeBytes { ptr in
            qwen_cuda_module_load_data(ptr.baseAddress!, &mod)
        }
        if rc != 0 || mod == nil {
            throw CudaError.apiError(call: "cuModuleLoadData", code: rc)
        }
        self.module = mod!

        func getFn(_ name: String) throws -> QwenFunction {
            var fn: QwenFunction?
            let r = name.withCString { qwen_cuda_module_get_function(mod!, $0, &fn) }
            if r != 0 || fn == nil {
                throw CudaError.missingKernel(name)
            }
            return fn!
        }

        self.fnBf16Gemv = try getFn("bf16_gemv")
        self.fnBf16GemvF32 = try getFn("bf16_gemv_f32")
        self.fnBf16GemvSmallMF32 = try getFn("bf16_gemv_small_m_f32")
        self.fnNvfp4MoeGateUpSilu = try getFn("nvfp4_moe_gate_up_silu")
        self.fnNvfp4MoeDownReduce = try getFn("nvfp4_moe_down_reduce")
        self.fnNvfp4DequantF32 = try getFn("nvfp4_dequant_f32")
        self.fnQwen4Rmsnorm = try getFn("qwen4_rmsnorm_bf16")
        self.fnStdRmsnorm = try getFn("std_rmsnorm_bf16")
        self.fnSiluDiv = try getFn("silu_div_bf16")
        self.fnHcMixReduce = try getFn("hc_mix_reduce_bf16")
        self.fnHcInjectAdd = try getFn("hc_inject_add_bf16")
        self.fnBroadcastHc = try getFn("broadcast_hc_bf16")
        self.fnHcStreamMean = try getFn("hc_stream_mean_bf16")
        self.fnCopyAuxTap = try getFn("copy_aux_tap_bf16")
        self.fnPleGate = try getFn("ple_gate_bf16")
        self.fnCausalConv1dSilu = try getFn("causal_conv1d_silu_bf16")
        self.fnAddInplace = try getFn("add_inplace_bf16")
        self.fnAddBf16 = try getFn("add_bf16")
        self.fnSiluMul = try getFn("silu_mul_bf16")
        self.fnRouterTopk8 = try getFn("router_topk8_softmax")
        self.fnGatedDeltaNet = try getFn("gated_deltanet_fused")
        self.fnQsaPrepQGateRope = try getFn("qsa_prep_q_gate_rope")
        self.fnQsaPrepKvRopeStore = try getFn("qsa_prep_kv_rope_store")
        self.fnQsaIndexerPrep = try getFn("qsa_indexer_prep")
        self.fnQsaIndexerScore = try getFn("qsa_indexer_score")
        self.fnQsaSelectTopk = try getFn("qsa_select_topk_groups")
        self.fnQsaAttentionGated = try getFn("qsa_attention_gated")
        self.fnDflashGroupedConv = try getFn("dflash_grouped_conv_bf16")
        self.fnDflashNormRope128 = try getFn("dflash_norm_rope128_bf16")
        self.fnDflashStoreVRing = try getFn("dflash_store_v_ring_bf16")
        self.fnDflashSlidingAttn = try getFn("dflash_sliding_attn_bf16")
        self.fnTopk16Stage1 = try getFn("topk16_stage1_f32")
        self.fnTopk16Stage2 = try getFn("topk16_stage2_f32")
        self.fnDflashSelectorLattice = try getFn("dflash_selector_lattice")
        self.fnArgmaxStage1 = try getFn("argmax_stage1_f32")
        self.fnArgmaxStage2 = try getFn("argmax_stage2_f32")

        self.fnBf16Gemv2Row = try getFn("bf16_gemv_2row")
        self.fnBf16Gemv2RowF32 = try getFn("bf16_gemv_2row_f32")
        self.fnHcMixDownSiluInject = try getFn("hc_mix_down_silu_inject_bf16")
        self.fnHcMixUpReduce = try getFn("hc_mix_up_reduce_bf16")
        self.fnMoePreprojFused = try getFn("moe_preproj_fused_bf16")
        self.fnSharedDownFast = try getFn("shared_down_fast_bf16")
        self.fnCausalConv1dSiluStrided = try getFn("causal_conv1d_silu_strided_bf16")
        self.fnGatedDeltaNetSplit4 = try getFn("gated_deltanet_split4_stage1")
        self.fnGdnGatedRmsnormStrided = try getFn("gdn_gated_rmsnorm_strided")
        self.fnQsaPrepQGateRopeV2 = try getFn("qsa_prep_q_gate_rope_v2")
        self.fnQsaPrepKvRopeStoreV2 = try getFn("qsa_prep_kv_rope_store_v2")
        self.fnQsaIndexerPrepV2 = try getFn("qsa_indexer_prep_v2")
        self.fnQsaAttentionGatedV2 = try getFn("qsa_attention_gated_v2")
        self.fnCommitVerifySnapsFused = try getFn("commit_verify_snaps_fused")
        self.fnSiluMulStrided = try getFn("silu_mul_strided_bf16")
        self.fnDflashNormRope128V2 = try getFn("dflash_norm_rope128_v2")
        self.fnDflashSlidingAttnV2 = try getFn("dflash_sliding_attn_v2")
        self.fnDflashSelectorLatticeV2 = try getFn("dflash_selector_lattice_v2")
        self.fnCausalConv1dSiluBatched = try getFn("causal_conv1d_silu_batched_bf16")
        self.fnGatedDeltaNetBatched = try getFn("gated_deltanet_batched_stage1")
        self.fnQsaPrepQGateRopeBatched = try getFn("qsa_prep_q_gate_rope_batched")
        self.fnQsaPrepKvRopeStoreBatched = try getFn("qsa_prep_kv_rope_store_batched")
        self.fnQsaIndexerPrepBatched = try getFn("qsa_indexer_prep_batched")
        self.fnQsaAttentionGatedBatched = try getFn("qsa_attention_gated_batched")

        self.fnNvfp4MoeDownReduceFast = try getFn("nvfp4_moe_down_reduce_fast")
        self.fnHcInjectAddRmsnorm = try getFn("hc_inject_add_rmsnorm_bf16")
        self.fnBf16GemmSkinny = try getFn("bf16_gemm_skinny_bf16")
        self.fnBf16GemmSkinnyF32 = try getFn("bf16_gemm_skinny_f32")
        self.fnPackExpertScales = try getFn("pack_expert_scales")
        self.fnPackBF16 = try getFn("pack_bf16_tiles")
        self.fnPackedLinear = try getFn("packed_bf16_linear")
        self.fnGdnPackedInput = try getFn("gdn_packed_input")
        self.fnBuildHeadIndex = try getFn("build_head_index")
        self.fnScreenHead = try getFn("screen_head")
        self.fnHeadThreshold = try getFn("head_threshold")
        self.fnRefineHead = try getFn("refine_head")

        self.fnMoeBuildExpertGroups = try getFn("moe_build_expert_groups")
        self.fnNvfp4MoeGateUpSiluGrouped = try getFn("nvfp4_moe_gate_up_silu_grouped")
        self.fnNvfp4MoeDownGrouped = try getFn("nvfp4_moe_down_grouped")
        self.fnMoeSumSlotsShared = try getFn("moe_sum_slots_shared")
        self.fnGatedDeltaNetSplit4Fast = try getFn("gated_deltanet_split4_fast")
        self.fnCommitGdnReplayAll30 = try getFn("commit_gdn_replay_all30")
        self.fnGatedDeltaNetBatchedFast = try getFn("gated_deltanet_batched_fast")
        self.fnDflashStoreVRingV2 = try getFn("dflash_store_v_ring_v2")

        self.fnQsaIndexerPrepPrefillMain = try getFn("qsa_indexer_prep_prefill_main")
        self.fnQsaIndexerPrepPrefillTail = try getFn("qsa_indexer_prep_prefill_tail")
        self.fnQsaAttentionPrefillDenseTc = try getFn("qsa_attention_prefill_dense_tc")
        self.fnQsaAttentionPrefillSparseTc = try getFn("qsa_attention_prefill_sparse_tc")
        self.fnMoeBuildExpertGroupsPrefill = try getFn("moe_build_expert_groups_prefill")
        self.fnNvfp4MoeGateUpSiluPrefillTc = try getFn("nvfp4_moe_gate_up_silu_prefill_tc")
        self.fnNvfp4MoeDownPrefillTc = try getFn("nvfp4_moe_down_prefill_tc")
        self.fnHcInject4Row = try getFn("hc_inject_4row_bf16")
        self.fnHcMixUpReducePrefillTc = try getFn("hc_mix_up_reduce_prefill_tc")
        self.fnCausalConv1dSiluStridedPrefill = try getFn("causal_conv1d_silu_strided_prefill")
        self.fnCausalConv1dStateTail = try getFn("causal_conv1d_state_tail_bf16")
        self.fnGdnChunk16FusedF16Tc = try getFn("gdn_chunk16_fused_f16tc")
    }

    deinit {
        _ = qwen_cuda_module_unload(module)
    }

    private static func loadKernelSource(explicitPath: String?) throws -> String {
        var candidates: [String] = []
        if let p = explicitPath { candidates.append(p) }
        let cwd = FileManager.default.currentDirectoryPath
        candidates.append((cwd as NSString).appendingPathComponent("Sources/QwenCUDA/Kernels/qwen4_kernels.cu"))
        if let resUrl = Bundle.module.url(forResource: "qwen4_kernels", withExtension: "cu", subdirectory: "Kernels") {
            candidates.append(resUrl.path)
        }
        if let resUrl2 = Bundle.module.url(forResource: "qwen4_kernels", withExtension: "cu") {
            candidates.append(resUrl2.path)
        }
        let exeDir = (CommandLine.arguments[0] as NSString).deletingLastPathComponent
        candidates.append((exeDir as NSString).appendingPathComponent("qwen4_kernels.cu"))

        for path in candidates {
            if let text = try? String(contentsOfFile: path, encoding: .utf8), !text.isEmpty {
                return text
            }
        }
        throw CudaError.compileError("Could not locate qwen4_kernels.cu in any candidate path: \(candidates)")
    }

    private static func fnv1a64(_ s: String) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        for b in s.utf8 {
            h ^= UInt64(b)
            h = h &* 0x100000001b3
        }
        return h
    }

    private static func compileOrLoadCachedCubin(source: String, arch: String) throws -> Data {
        let hash = fnv1a64(arch + "|" + source)
        let cacheDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("qwen-engine-cubin", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let cacheFile = cacheDir.appendingPathComponent(String(format: "qwen4_%@_%016llx.cubin", arch, hash))

        if let cached = try? Data(contentsOf: cacheFile), !cached.isEmpty {
            return cached
        }

        var cubinPtr: UnsafeMutablePointer<UInt8>?
        var cubinLen: Int = 0
        var logBuf = [CChar](repeating: 0, count: 16384)
        let rc = source.withCString { cSrc in
            arch.withCString { cArch in
                qwen_nvrtc_compile_cubin(cSrc, cArch, &cubinPtr, &cubinLen, &logBuf, logBuf.count)
            }
        }
        if rc != 0 || cubinPtr == nil || cubinLen == 0 {
            let log = logBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw CudaError.compileError("rc=\(rc)\n\(log)")
        }
        let data = Data(bytes: cubinPtr!, count: cubinLen)
        qwen_nvrtc_free_buffer(cubinPtr)
        try? data.write(to: cacheFile, options: .atomic)
        return data
    }

    @inline(__always)
    private func launch(
        _ fn: QwenFunction,
        grid: (UInt32, UInt32, UInt32),
        block: (UInt32, UInt32, UInt32),
        stream: CudaStream,
        params: inout [UnsafeMutableRawPointer?]
    ) throws {
        let rc = params.withUnsafeMutableBufferPointer { buf in
            qwen_cuda_launch(
                fn,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                0,
                stream.raw,
                buf.baseAddress
            )
        }
        if rc != 0 {
            throw CudaError.apiError(call: "cuLaunchKernel", code: rc)
        }
    }

    // CUDA copies each argument using the size in the kernel signature. On
    // these little-endian hosts a slot holds a pointer or a low 32-bit scalar.
    // Keep all storage alive and at stable addresses through cuLaunchKernel.
    private func launch(_ fn: QwenFunction, blocks: Int, gridY: Int = 1, gridZ: Int = 1, threads: UInt32, stream: CudaStream, args: [UInt64]) throws {
        var slots = args
        try slots.withUnsafeMutableBufferPointer { buf in
            var params: [UnsafeMutableRawPointer?] = buf.indices.map { UnsafeMutableRawPointer(buf.baseAddress! + $0) }
            try launch(fn, grid: (UInt32(blocks), UInt32(gridY), UInt32(gridZ)), block: (threads, 1, 1), stream: stream, params: &params)
        }
    }

    /// Try both tables together so the entire layer has one scale format.
    /// A single out-of-range byte keeps the original buffers in use.
    package func packExpertScales(
        gateUp: CudaBuffer, down: CudaBuffer, stream: CudaStream
    ) throws -> (gateUp: CudaBuffer, down: CudaBuffer)? {
        precondition(gateUp.byteCount % 128 == 0 && down.byteCount % 128 == 0)
        let invalid = try CudaBuffer(bytes: 4)
        let packedGate = try CudaBuffer(bytes: gateUp.byteCount / 128 * 96)
        let packedDown = try CudaBuffer(bytes: down.byteCount / 128 * 96)
        try invalid.zero(on: stream)
        for (input, output) in [(gateUp, packedGate), (down, packedDown)] {
            let rows = input.byteCount / 128
            try launch(fnPackExpertScales, blocks: (rows + 7) / 8, threads: 256, stream: stream,
                       args: [input.ptr, output.ptr, invalid.ptr, UInt64(rows)])
        }
        try stream.synchronize()
        var failed: UInt32 = 0
        try invalid.copyToHost(&failed, bytes: 4)
        return failed == 0 ? (packedGate, packedDown) : nil
    }

    /// Build a read-only cache of immutable whole matrices. One extra byte per
    /// 256 values selects either a shared exponent base or the raw BF16 tile.
    package func prepareDecodeWeights(_ matrices: [CudaBuffer], stream: CudaStream) throws {
        guard !matrices.isEmpty else { return }
        let counts = try CudaBuffer(bytes: matrices.count * 4)
        try counts.zero(on: stream)
        var buffers: [CudaBuffer] = []
        for (index, w) in matrices.enumerated() {
            precondition(w.byteCount % 512 == 0)
            let tiles = w.byteCount / 512
            let packed = try CudaBuffer(bytes: tiles * 385)
            try launch(fnPackBF16, blocks: (tiles + 7) / 8, threads: 256, stream: stream,
                       args: [w.ptr, packed.ptr, counts.offset(index * 4), UInt64(tiles)])
            buffers.append(packed)
        }
        try stream.synchronize()
        var fallback = [UInt32](repeating: 0, count: matrices.count)
        try fallback.withUnsafeMutableBytes { try counts.copyToHost($0.baseAddress!, bytes: $0.count) }
        for (index, w) in matrices.enumerated() {
            // A raw tile reads 512 bytes in place of its 384-byte payload.
            let read = buffers[index].byteCount + Int(fallback[index]) * 128
            decodeWeights[w.ptr] = (w, buffers[index], read)
        }
    }

    package var decodeCacheBytes: Int {
        let head = headIndex.map { $0.rows.byteCount + $0.bounds.byteCount + $0.counts.byteCount } ?? 0
        return decodeWeights.values.reduce(head) { $0 + $1.packed.byteCount }
    }

    package func decodeBytesRead(_ w: CudaBuffer) -> Int {
        decodeWeights[w.ptr]?.bytesRead ?? w.byteCount
    }

    private func packedPointer(_ w: QwenDevicePtr, elements: Int) -> QwenDevicePtr {
        guard let entry = decodeWeights[w], entry.source.byteCount == elements * 2 else { return 0 }
        return entry.packed.ptr
    }

    // This index only supports ranking. Ordinary sampling and any caller
    // consuming all logits still use the full original or losslessly packed head.
    private struct HeadIndex {
        let source: CudaBuffer
        let rows: CudaBuffer
        let bounds: CudaBuffer
        // UInt64 pass and refinement counts, separately for target and drafter.
        let counts: CudaBuffer
    }

    package static func headIndexSize(vocab: Int) -> Int { vocab * (1536 + 8) }

    package func prepareHeadIndex(_ w: CudaBuffer, vocab: Int, stream: CudaStream) throws {
        precondition(vocab % 128 == 0 && w.byteCount == vocab * 2048 * 2)
        let rows = try CudaBuffer(bytes: Self.headIndexSize(vocab: vocab))
        let bounds = try CudaBuffer(bytes: 8 * 8)
        let counts = try CudaBuffer(bytes: 4 * 8)
        try counts.zero(on: stream)
        try launch(fnBuildHeadIndex, blocks: vocab / 4, threads: 128, stream: stream,
                   args: [w.ptr, rows.ptr, UInt64(vocab)])
        try stream.synchronize()
        headIndex = HeadIndex(source: w, rows: rows, bounds: bounds, counts: counts)
    }

    package var indexedHeadBytes: Int { headIndex?.rows.byteCount ?? 0 }

    package func resetHeadCounts(on stream: CudaStream) throws {
        try headIndex?.counts.zero(on: stream)
    }

    package func readHeadCounts() throws -> (targetSteps: Int, targetRows: Int, draftSteps: Int, draftRows: Int) {
        guard let counts = headIndex?.counts else { return (0, 0, 0, 0) }
        var data = [UInt64](repeating: 0, count: 4)
        try data.withUnsafeMutableBytes { try counts.copyToHost($0.baseAddress!, bytes: $0.count) }
        return (Int(data[0]), Int(data[1]), Int(data[2]), Int(data[3]))
    }

    /// Compute an exact argmax or top 16. The selection kernel runs twice
    /// when screening is enabled. The first pass establishes a score bound,
    /// the second sees exact scores for all possible winners, including ties.
    /// The logits buffer is scratch and cannot be used for sampling.
    package func rankHead(
        cublas: CublasHandle, w: QwenDevicePtr, x: QwenDevicePtr, logits: QwenDevicePtr,
        vocab: Int, hidden: Int, t: Int, k: Int, ids: QwenDevicePtr, stream: CudaStream,
        select: () throws -> Void
    ) throws {
        precondition(k == 1 || k == 16)
        if let h = headIndex, w == h.source.ptr, hidden == 2048,
           vocab * hidden * 2 == h.source.byteCount, (1...8).contains(t) {
            let stats = h.counts.offset(k == 1 ? 0 : 16)
            try launch(fnScreenHead, blocks: vocab / 4, threads: 128, stream: stream,
                       args: [h.rows.ptr, x, logits, UInt64(vocab), UInt64(t)])
            try select()
            try launch(fnHeadThreshold, blocks: t, threads: 256, stream: stream,
                       args: [w, x, ids, h.bounds.ptr, UInt64(vocab), UInt64(k), stats])
            try launch(fnRefineHead, blocks: vocab / 128, gridY: t, threads: 128, stream: stream,
                       args: [w, h.rows.ptr, x, logits, h.bounds.ptr, stats + 8, UInt64(vocab)])
        } else {
            try linearBF16(cublas: cublas, w: w, x: x, y: logits,
                           m: vocab, k: hidden, t: t, yIsF32: true, stream: stream)
        }
        try select()
    }

    // ---- Typed Kernel Launchers ----

    public func bf16Gemv(
        w: QwenDevicePtr, x: QwenDevicePtr, y: QwenDevicePtr,
        m: Int, k: Int, t: Int = 1, scale: Float = 1.0,
        stream: CudaStream
    ) throws {
        var wP = w; var xP = x; var yP = y
        var mU = UInt32(m); var kU = UInt32(k); var sc = scale
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &yP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sc) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnBf16Gemv, grid: (UInt32((m + 7) / 8), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func bf16GemvF32(
        w: QwenDevicePtr, x: QwenDevicePtr, y: QwenDevicePtr,
        m: Int, k: Int, t: Int = 1, scale: Float = 1.0,
        stream: CudaStream
    ) throws {
        var wP = w; var xP = x; var yP = y
        var mU = UInt32(m); var kU = UInt32(k); var sc = scale
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &yP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sc) { UnsafeMutableRawPointer($0) },
        ]
        if m <= 64 {
            try launch(fnBf16GemvSmallMF32, grid: (UInt32(m), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
        } else {
            try launch(fnBf16GemvF32, grid: (UInt32((m + 7) / 8), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
        }
    }

    /// Compute DeltaNet's BF16 QKVZ and FP32 A/B together when its large
    /// input matrix is cached. Prefill and uncached models use the same
    /// independent projections as before.
    package func deltaNetInputs(
        cublas: CublasHandle, wQkvZ: QwenDevicePtr, wAB: QwenDevicePtr,
        x: QwenDevicePtr, qkvZ: QwenDevicePtr, ab: QwenDevicePtr,
        hiddenDim: Int, t: Int, stream: CudaStream
    ) throws {
        if (1...8).contains(t), hiddenDim == 2048 {
            let packed = packedPointer(wQkvZ, elements: 12_288 * 2048)
            if packed != 0 {
                try launch(fnGdnPackedInput, blocks: 64 * t + 12_288 / 4, threads: 128, stream: stream,
                           args: [wQkvZ, packed, wAB, x, qkvZ, ab, UInt64(t)])
                return
            }
        }
        try linearBF16(cublas: cublas, w: wQkvZ, x: x, y: qkvZ,
                       m: 12_288, k: hiddenDim, t: t, stream: stream)
        try linearBF16(cublas: cublas, w: wAB, x: x, y: ab,
                       m: 64, k: hiddenDim, t: t, yIsF32: true, stream: stream)
    }

    /// Unified BF16 Linear: uses zero-spill shared-X skinny-M Blackwell kernel for T=1..8 (saturating all 170 SMs!)
    /// and Blackwell BF16 Tensor Core cuBLAS for prefill (T > 8) and lm_head!
    public func linearBF16(
        cublas: CublasHandle,
        w: QwenDevicePtr, x: QwenDevicePtr, y: QwenDevicePtr,
        m: Int, k: Int, t: Int,
        yIsF32: Bool = false,
        scale: Float = 1.0,
        stream: CudaStream
    ) throws {
        let allowSkinnyLargeM = isUnifiedMemoryBlackwell || m < 65_536
        if t >= 1 && t <= 8 && m >= 128 && allowSkinnyLargeM && (k & 511) == 0 {
            if m % 4 == 0, let entry = decodeWeights[w], entry.source.byteCount == m * k * 2 {
                try launch(fnPackedLinear, blocks: m / 4, threads: 128, stream: stream,
                           args: [w, entry.packed.ptr, x, y, UInt64(m), UInt64(k), UInt64(t),
                                  yIsF32 ? 1 : 0, UInt64(scale.bitPattern)])
                return
            }
            try bf16GemmSkinny(w: w, x: x, y: y, m: m, k: k, t: t, yIsF32: yIsF32, scale: scale, stream: stream)
        } else if t == 1 {
            if m >= 65_536 && (k & 255) == 0 {
                // Huge vocab projection (lm_head [248320, 2048]): cuBLAS Blackwell kernel hits ~1.6 TB/s!
                try cublas.gemmBF16NT(m: 1, n: m, k: k, a: x, w: w, c: y, cIsF32: yIsF32, alpha: scale, beta: 0.0)
            } else if (k & 255) == 0 && m >= 128 {
                var wP = w; var xP = x; var yP = y
                var mU = UInt32(m); var kU = UInt32(k); var sc = scale
                var params: [UnsafeMutableRawPointer?] = [
                    withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
                    withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
                    withUnsafeMutablePointer(to: &yP) { UnsafeMutableRawPointer($0) },
                    withUnsafeMutablePointer(to: &mU) { UnsafeMutableRawPointer($0) },
                    withUnsafeMutablePointer(to: &kU) { UnsafeMutableRawPointer($0) },
                    withUnsafeMutablePointer(to: &sc) { UnsafeMutableRawPointer($0) },
                ]
                try launch(yIsF32 ? fnBf16Gemv2RowF32 : fnBf16Gemv2Row, grid: (UInt32((m + 15) / 16), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
            } else if yIsF32 {
                try bf16GemvF32(w: w, x: x, y: y, m: m, k: k, t: 1, scale: scale, stream: stream)
            } else {
                try bf16Gemv(w: w, x: x, y: y, m: m, k: k, t: 1, scale: scale, stream: stream)
            }
        } else if t <= 8 && m <= 64 && yIsF32 {
            // Narrow small-M F32 projection (like DeltaNet AB [64, 2048]): custom small-M GEMV beats cuBLAS M=8!
            try bf16GemvF32(w: w, x: x, y: y, m: m, k: k, t: t, scale: scale, stream: stream)
        } else {
            try cublas.gemmBF16NT(m: t, n: m, k: k, a: x, w: w, c: y, cIsF32: yIsF32, alpha: scale, beta: 0.0)
        }
    }

    public func bf16GemmSkinny(
        w: QwenDevicePtr, x: QwenDevicePtr, y: QwenDevicePtr,
        m: Int, k: Int, t: Int, yIsF32: Bool = false, scale: Float = 1.0,
        stream: CudaStream
    ) throws {
        var wP = w; var xP = x; var yP = y
        var mU = UInt32(m); var kU = UInt32(k); var tU = UInt32(t); var sc = scale
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &yP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sc) { UnsafeMutableRawPointer($0) },
        ]
        try launch(yIsF32 ? fnBf16GemmSkinnyF32 : fnBf16GemmSkinny, grid: (UInt32((m + 3) / 4), 1, 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func nvfp4MoeGateUpSilu(
        x: QwenDevicePtr, expertIds: QwenDevicePtr,
        gateUpFp4: QwenDevicePtr, gateUpScales: QwenDevicePtr, gateUpGscale: QwenDevicePtr,
        outInter: QwenDevicePtr,
        hiddenDim: Int, interDim: Int, topK: Int, t: Int,
        scaleLayout: ExpertScaleLayout = .fp8, stream: CudaStream
    ) throws {
        precondition(scaleLayout == .fp8 || hiddenDim == 2048)
        try launch(fnNvfp4MoeGateUpSilu, blocks: (interDim + 3) / 4, gridY: topK, gridZ: t,
                   threads: 128, stream: stream,
                   args: [x, expertIds, gateUpFp4, gateUpScales, gateUpGscale, outInter,
                          UInt64(hiddenDim), UInt64(interDim), UInt64(topK), scaleLayout.rawValue])
    }

    public func nvfp4MoeDownReduce(
        inter: QwenDevicePtr, expertIds: QwenDevicePtr, expertWeights: QwenDevicePtr,
        downFp4: QwenDevicePtr, downScales: QwenDevicePtr, downGscale: QwenDevicePtr,
        sharedOut: QwenDevicePtr, sharedGate: QwenDevicePtr,
        out: QwenDevicePtr,
        hiddenDim: Int, interDim: Int, topK: Int, t: Int,
        scaleLayout: ExpertScaleLayout = .fp8, stream: CudaStream
    ) throws {
        if interDim == 512 && topK == 8 {
            try launch(fnNvfp4MoeDownReduceFast, blocks: (hiddenDim + 7) / 8, gridY: t,
                       threads: 128, stream: stream,
                       args: [inter, expertIds, expertWeights, downFp4, downScales, downGscale,
                              sharedOut, sharedGate, out, UInt64(hiddenDim), scaleLayout.rawValue])
            return
        }
        precondition(scaleLayout == .fp8)
        var inP = inter; var idsP = expertIds; var wP = expertWeights
        var fp4P = downFp4; var scP = downScales; var gsP = downGscale
        var shP = sharedOut; var sgP = sharedGate; var outP = out
        var hU = UInt32(hiddenDim); var iU = UInt32(interDim); var kU = UInt32(topK)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &inP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &idsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &fp4P) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &scP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &shP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sgP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &outP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &iU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnNvfp4MoeDownReduce, grid: (UInt32((hiddenDim + 7) / 8), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func nvfp4DequantF32(
        wFp4: QwenDevicePtr, wScales: QwenDevicePtr, gscale: Float,
        outF32: QwenDevicePtr, numBlocks16: Int, stream: CudaStream
    ) throws {
        var fp4P = wFp4; var scP = wScales; var gs = gscale; var outP = outF32; var nb = UInt32(numBlocks16)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &fp4P) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &scP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gs) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &outP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nb) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnNvfp4DequantF32, grid: (UInt32((numBlocks16 + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qwen4Rmsnorm(
        x: QwenDevicePtr, w: QwenDevicePtr, out: QwenDevicePtr,
        numGroups: Int, groupSize: Int, t: Int,
        weightShared: Bool = false, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var xP = x; var wP = w; var oP = out
        var ng = UInt32(numGroups); var gs = UInt32(groupSize); var ws: UInt32 = weightShared ? 1 : 0; var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ng) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gs) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ws) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQwen4Rmsnorm, grid: (ng, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func stdRmsnorm(
        x: QwenDevicePtr, w: QwenDevicePtr, out: QwenDevicePtr,
        numGroups: Int, groupSize: Int, t: Int, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var xP = x; var wP = w; var oP = out
        var ng = UInt32(numGroups); var gs = UInt32(groupSize); var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ng) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gs) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnStdRmsnorm, grid: (ng, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func siluDiv(x: QwenDevicePtr, count: Int, invDiv: Float, stream: CudaStream) throws {
        var xP = x; var nU = UInt32(count); var d = invDiv
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &d) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnSiluDiv, grid: (UInt32((count + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func hcMixReduce(
        mixUp: QwenDevicePtr, hNorm: QwenDevicePtr, out: QwenDevicePtr,
        hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream
    ) throws {
        var mP = mixUp; var nP = hNorm; var oP = out
        var hU = UInt32(hiddenDim); var hcU = UInt32(hcCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &mP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnHcMixReduce, grid: (UInt32((hiddenDim + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func hcInjectAdd(
        hyperStates: QwenDevicePtr, blockOut: QwenDevicePtr, injectLogits: QwenDevicePtr,
        hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream
    ) throws {
        var hsP = hyperStates; var bP = blockOut; var iP = injectLogits
        var hU = UInt32(hiddenDim); var hcU = UInt32(hcCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &hsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &iP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnHcInjectAdd, grid: (UInt32((hiddenDim * hcCount + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func broadcastHc(src: QwenDevicePtr, dst: QwenDevicePtr, hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream) throws {
        var sP = src; var dP = dst; var hU = UInt32(hiddenDim); var hcU = UInt32(hcCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnBroadcastHc, grid: (UInt32((hiddenDim * hcCount + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func hcStreamMean(hyperStates: QwenDevicePtr, out: QwenDevicePtr, hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream) throws {
        var hsP = hyperStates; var oP = out; var hU = UInt32(hiddenDim); var hcU = UInt32(hcCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &hsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnHcStreamMean, grid: (UInt32((hiddenDim + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func copyAuxTap(src: QwenDevicePtr, dstConcat: QwenDevicePtr, hiddenDim: Int, numTaps: Int, tapIdx: Int, t: Int, stream: CudaStream) throws {
        var sP = src; var dP = dstConcat; var hU = UInt32(hiddenDim); var nt = UInt32(numTaps); var ti = UInt32(tapIdx)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ti) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCopyAuxTap, grid: (UInt32((hiddenDim + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func pleGate(keyNormed: QwenDevicePtr, queryNormed: QwenDevicePtr, value: QwenDevicePtr, gatedOut: QwenDevicePtr, hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream) throws {
        var kP = keyNormed; var qP = queryNormed; var vP = value; var oP = gatedOut
        var hU = UInt32(hiddenDim); var hcU = UInt32(hcCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &kP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnPleGate, grid: (hcU, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func causalConv1dSilu(
        x: QwenDevicePtr, convState: QwenDevicePtr, convSnaps: QwenDevicePtr = 0,
        weight: QwenDevicePtr, out: QwenDevicePtr,
        cDim: Int, tLen: Int, kernelSize: Int = 4, dilation: Int = 1, stream: CudaStream
    ) throws {
        var xP = x; var csP = convState; var snP = convSnaps; var wP = weight; var oP = out
        var cU = UInt32(cDim); var tU = UInt32(tLen); var ksU = UInt32(kernelSize); var dU = UInt32(dilation)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &csP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &snP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &cU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ksU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCausalConv1dSilu, grid: (UInt32((cDim + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func addInplace(dst: QwenDevicePtr, src: QwenDevicePtr, count: Int, stream: CudaStream) throws {
        var dP = dst; var sP = src; var nU = UInt32(count)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnAddInplace, grid: (UInt32((count + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func addBf16(a: QwenDevicePtr, b: QwenDevicePtr, out: QwenDevicePtr, count: Int, stream: CudaStream) throws {
        var aP = a; var bP = b; var oP = out; var nU = UInt32(count)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &aP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnAddBf16, grid: (UInt32((count + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func siluMul(gate: QwenDevicePtr, up: QwenDevicePtr, out: QwenDevicePtr, count: Int, stream: CudaStream) throws {
        var gP = gate; var uP = up; var oP = out; var nU = UInt32(count)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &gP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &uP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnSiluMul, grid: (UInt32((count + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func routerTopk8(logits: QwenDevicePtr, outIds: QwenDevicePtr, outWeights: QwenDevicePtr, t: Int, stream: CudaStream) throws {
        var lP = logits; var iP = outIds; var wP = outWeights
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &lP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &iP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnRouterTopk8, grid: (UInt32(t), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func gatedDeltaNet(
        qkv: QwenDevicePtr, z: QwenDevicePtr, a: QwenDevicePtr, b: QwenDevicePtr,
        aLog: QwenDevicePtr, dtBias: QwenDevicePtr, normW: QwenDevicePtr,
        state: QwenDevicePtr, stateSnaps: QwenDevicePtr = 0, out: QwenDevicePtr,
        tLen: Int, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var qP = qkv; var zP = z; var aP = a; var bP = b
        var alP = aLog; var dtP = dtBias; var nwP = normW
        var stP = state; var snP = stateSnaps; var oP = out
        var tU = UInt32(tLen); var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &aP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &alP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dtP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &snP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGatedDeltaNet, grid: (32, 1, 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func qsaPrepQGateRope(
        qgIn: QwenDevicePtr, qNormW: QwenDevicePtr, qOut: QwenDevicePtr, gateOut: QwenDevicePtr,
        startPos: Int, t: Int, ropeTheta: Float = 10_000_000.0, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var qgP = qgIn; var wP = qNormW; var qP = qOut; var gP = gateOut
        var sp = UInt32(startPos); var th = ropeTheta; var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qgP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &th) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepQGateRope, grid: (16, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaPrepKvRopeStore(
        kIn: QwenDevicePtr, vIn: QwenDevicePtr, kNormW: QwenDevicePtr,
        kCache: QwenDevicePtr, vCache: QwenDevicePtr,
        startPos: Int, t: Int, ropeTheta: Float = 10_000_000.0, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var kP = kIn; var vP = vIn; var wP = kNormW; var kcP = kCache; var vcP = vCache
        var sp = UInt32(startPos); var th = ropeTheta; var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &kP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &th) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepKvRopeStore, grid: (2, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaIndexerPrep(
        qkIdx: QwenDevicePtr, qLnW: QwenDevicePtr, kLnW: QwenDevicePtr,
        tailK: QwenDevicePtr, tailSnaps: QwenDevicePtr = 0,
        kCompCache: QwenDevicePtr, qIdxOut: QwenDevicePtr,
        startPos: Int, tLen: Int, ropeTheta: Float = 10_000_000.0, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var qkP = qkIdx; var qwP = qLnW; var kwP = kLnW
        var tkP = tailK; var tsP = tailSnaps; var kcP = kCompCache; var qoP = qIdxOut
        var sp = UInt32(startPos); var tl = UInt32(tLen); var th = ropeTheta; var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qkP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tkP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qoP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tl) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &th) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaIndexerPrep, grid: (1, 1, 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func qsaIndexerScoreAndSelect(
        qIdx: QwenDevicePtr, kCompCache: QwenDevicePtr,
        scoresBuf: QwenDevicePtr, topkGroupsOut: QwenDevicePtr,
        posPtr: QwenDevicePtr = 0, startPos: Int, t: Int, maxGroups: Int, groupBudget: Int = 512, stream: CudaStream
    ) throws {
        precondition(groupBudget > 0 && groupBudget <= maxGroups)
        try launch(fnQsaIndexerScore, blocks: (maxGroups + 7) / 8, gridY: t, threads: 256, stream: stream,
                   args: [qIdx, kCompCache, scoresBuf, posPtr, UInt64(startPos), UInt64(maxGroups)])
        try launch(fnQsaSelectTopk, blocks: t, threads: 256, stream: stream,
                   args: [scoresBuf, topkGroupsOut, posPtr, UInt64(startPos), UInt64(maxGroups), UInt64(groupBudget)])
    }

    public func qsaAttentionGated(
        q: QwenDevicePtr, gate: QwenDevicePtr,
        kCache: QwenDevicePtr, vCache: QwenDevicePtr, topkGroups: QwenDevicePtr,
        out: QwenDevicePtr, startPos: Int, t: Int,
        groupBudget: Int = 512, useSparse: Bool, stream: CudaStream
    ) throws {
        var qP = q; var gP = gate; var kcP = kCache; var vcP = vCache; var tkP = topkGroups; var oP = out
        var sp = UInt32(startPos); var gb = UInt32(groupBudget); var us: UInt32 = useSparse ? 1 : 0
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tkP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gb) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &us) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaAttentionGated, grid: (16, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    // ---- DFlash2 Launchers ----

    public func dflashGroupedConv(
        x: QwenDevicePtr, coeffs: QwenDevicePtr, baseKernel: QwenDevicePtr, out: QwenDevicePtr,
        hiddenDim: Int, groupSize: Int = 16, blockSize: Int = 8, side: Int, t: Int, stream: CudaStream
    ) throws {
        var xP = x; var cP = coeffs; var bP = baseKernel; var oP = out
        var hU = UInt32(hiddenDim); var gU = UInt32(groupSize); var blU = UInt32(blockSize); var sdU = UInt32(side)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &cP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &blU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sdU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashGroupedConv, grid: (UInt32((hiddenDim + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func dflashNormRope128(
        src: QwenDevicePtr, normW: QwenDevicePtr, dst: QwenDevicePtr,
        numHeads: Int, startPos: Int, t: Int, ringSize: Int = 0,
        ropeTheta: Float = 10_000_000.0, eps: Float = 1e-6, stream: CudaStream
    ) throws {
        var sP = src; var wP = normW; var dP = dst
        var nh = UInt32(numHeads); var sp = UInt32(startPos); var rs = UInt32(ringSize); var th = ropeTheta; var e = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nh) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rs) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &th) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &e) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashNormRope128, grid: (nh, UInt32(t), 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func dflashStoreVRing(
        vSrc: QwenDevicePtr, vRing: QwenDevicePtr,
        numKvHeads: Int, startPos: Int, t: Int, ringSize: Int, stream: CudaStream
    ) throws {
        var sP = vSrc; var rP = vRing
        var nh = UInt32(numKvHeads); var sp = UInt32(startPos); var rs = UInt32(ringSize)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nh) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sp) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rs) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashStoreVRing, grid: (nh, UInt32(t), 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func dflashSlidingAttn(
        qBlk: QwenDevicePtr, kBlk: QwenDevicePtr, vBlk: QwenDevicePtr,
        kRing: QwenDevicePtr, vRing: QwenDevicePtr, out: QwenDevicePtr,
        anchorPos: Int, blockSize: Int = 8, ringSize: Int = 2056, slidingWindow: Int = 2048,
        stream: CudaStream
    ) throws {
        var qP = qBlk; var kP = kBlk; var vP = vBlk; var krP = kRing; var vrP = vRing; var oP = out
        var ap = UInt32(anchorPos); var rs = UInt32(ringSize); var sw = UInt32(slidingWindow)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &krP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vrP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ap) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rs) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sw) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashSlidingAttn, grid: (16, UInt32(blockSize), 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func topk16Rows(
        logits: QwenDevicePtr,
        tmpVals: QwenDevicePtr, tmpIds: QwenDevicePtr,
        outVals: QwenDevicePtr, outIds: QwenDevicePtr,
        rows: Int, vocabSize: Int, stream: CudaStream
    ) throws {
        var lP = logits; var tvP = tmpVals; var tiP = tmpIds; var vU = UInt32(vocabSize)
        var p1: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &lP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tvP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tiP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnTopk16Stage1, grid: (128, UInt32(rows), 1), block: (256, 1, 1), stream: stream, params: &p1)

        var ovP = outVals; var oiP = outIds
        var p2: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &tvP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tiP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ovP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oiP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnTopk16Stage2, grid: (UInt32(rows), 1, 1), block: (256, 1, 1), stream: stream, params: &p2)
    }

    public func dflashSelectorLattice(
        predCb: QwenDevicePtr, succCb: QwenDevicePtr, hProj: QwenDevicePtr,
        candIds: QwenDevicePtr, unaryLogits: QwenDevicePtr,
        anchorId: Int32, outScores: QwenDevicePtr, slots: Int = 7, stream: CudaStream
    ) throws {
        var pcP = predCb; var scP = succCb; var hpP = hProj
        var ciP = candIds; var ulP = unaryLogits; var anc = anchorId; var osP = outScores
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &pcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &scP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hpP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ciP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ulP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &anc) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &osP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashSelectorLattice, grid: (16, 16, UInt32(slots)), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func argmaxRows(
        logits: QwenDevicePtr,
        blkMax: QwenDevicePtr, blkIdx: QwenDevicePtr,
        outTokens: QwenDevicePtr, rows: Int, vocabSize: Int, stream: CudaStream
    ) throws {
        var lP = logits; var bmP = blkMax; var biP = blkIdx; var vU = UInt32(vocabSize)
        var p1: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &lP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bmP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &biP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnArgmaxStage1, grid: (256, UInt32(rows), 1), block: (256, 1, 1), stream: stream, params: &p1)

        var otP = outTokens
        var p2: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &bmP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &biP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &otP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnArgmaxStage2, grid: (UInt32(rows), 1, 1), block: (256, 1, 1), stream: stream, params: &p2)
    }

    // ---- Fused Blackwell High-Bandwidth + CUDA-Graph Pos-Ptr + Multi-Slot Batched Launchers ----

    public func hcMixDownSiluInject(
        cublas: CublasHandle? = nil,
        x: QwenDevicePtr, wStacked: QwenDevicePtr,
        outLow: QwenDevicePtr, outInject: QwenDevicePtr,
        kDim: Int, lowrank: Int, hasInject: Bool, invDiv: Float, t: Int, stream: CudaStream
    ) throws {
        if t > 8, let cublas {
            try cublas.gemmBF16NT(m: t, n: lowrank, k: kDim, a: x, w: wStacked, c: outLow, cIsF32: false)
            try siluDiv(x: outLow, count: t * lowrank, invDiv: invDiv, stream: stream)
            if hasInject && outInject != 0 {
                let wInj = wStacked &+ UInt64(lowrank * kDim * 2)
                if (kDim & 7) == 0 {
                    try launch(fnHcInject4Row, blocks: t, threads: 256, stream: stream,
                               args: [x, wInj, outInject, UInt64(kDim)])
                } else {
                    try cublas.gemmBF16NT(m: t, n: 4, k: kDim, a: x, w: wInj, c: outInject, cIsF32: true)
                }
            }
            return
        }
        let rows = lowrank + (hasInject ? 4 : 0)
        let packed = t <= 8 && kDim == 8192 ? packedPointer(wStacked, elements: rows * kDim) : 0
        try launch(fnHcMixDownSiluInject, blocks: (rows + 1) / 2, gridY: (t + 7) / 8, threads: 128, stream: stream,
                   args: [x, wStacked, outLow, outInject, UInt64(kDim), UInt64(lowrank), UInt64(t), UInt64(invDiv.bitPattern), packed])
    }

    public func hcMixUpReduce(
        cublas: CublasHandle? = nil,
        wUp: QwenDevicePtr, low: QwenDevicePtr, hNorm: QwenDevicePtr, out: QwenDevicePtr,
        mixUpScratch: QwenDevicePtr = 0,
        hiddenDim: Int, hcCount: Int, t: Int, stream: CudaStream
    ) throws {
        if t > 8 && hcCount == 4 && (hiddenDim % 64) == 0 {
            try launch(fnHcMixUpReducePrefillTc, blocks: hiddenDim / 64, gridY: (t + 31) / 32,
                       threads: 128, stream: stream,
                       args: [wUp, low, hNorm, out, UInt64(hiddenDim), UInt64(t)])
            return
        }
        if t > 8, let cublas, mixUpScratch != 0 {
            try cublas.gemmBF16NT(m: t, n: hiddenDim * hcCount, k: 256, a: low, w: wUp, c: mixUpScratch, cIsF32: false)
            try hcMixReduce(mixUp: mixUpScratch, hNorm: hNorm, out: out, hiddenDim: hiddenDim, hcCount: hcCount, t: t, stream: stream)
            return
        }
        let packed = t <= 8 && hiddenDim * hcCount == 8192 ? packedPointer(wUp, elements: 8192 * 256) : 0
        try launch(fnHcMixUpReduce, blocks: (hiddenDim + 3) / 4, gridY: (t + 7) / 8, threads: 128, stream: stream,
                   args: [wUp, low, hNorm, out, UInt64(hiddenDim), UInt64(hcCount), UInt64(t), packed])
    }

    public func moePreprojFused(
        cublas: CublasHandle? = nil,
        wPre: QwenDevicePtr, x: QwenDevicePtr,
        routerLogits: QwenDevicePtr, sharedInter: QwenDevicePtr, sharedGateLogit: QwenDevicePtr,
        gateUpScratch: QwenDevicePtr = 0,
        kDim: Int, t: Int, stream: CudaStream
    ) throws {
        if t > 8, let cublas, gateUpScratch != 0 {
            try cublas.gemmBF16NT(m: t, n: 256, k: kDim, a: x, w: wPre, c: routerLogits, cIsF32: true)
            let wGateUp = wPre &+ UInt64(256 * kDim * 2)
            try cublas.gemmBF16NT(m: t, n: 1024, k: kDim, a: x, w: wGateUp, c: gateUpScratch, cIsF32: false)
            try siluMulStrided(gateUp: gateUpScratch, out: sharedInter, inter: 512, t: t, stream: stream)
            let wSharedGate = wPre &+ UInt64(1280 * kDim * 2)
            try bf16GemvF32(w: wSharedGate, x: x, y: sharedGateLogit, m: 1, k: kDim, t: t, stream: stream)
            return
        }
        let packed = t <= 8 && kDim == 2048 ? packedPointer(wPre, elements: 1281 * kDim) : 0
        try launch(fnMoePreprojFused, blocks: 385, gridY: (t + 7) / 8, threads: 64, stream: stream,
                   args: [wPre, x, routerLogits, sharedInter, sharedGateLogit, UInt64(kDim), UInt64(t), packed])
    }

    public func sharedDownFast(
        cublas: CublasHandle? = nil,
        wDown: QwenDevicePtr, xInter: QwenDevicePtr, out: QwenDevicePtr,
        hiddenDim: Int, t: Int, stream: CudaStream
    ) throws {
        if t > 8, let cublas {
            try cublas.gemmBF16NT(m: t, n: hiddenDim, k: 512, a: xInter, w: wDown, c: out, cIsF32: false)
            return
        }
        let packed = t <= 8 && hiddenDim == 2048 ? packedPointer(wDown, elements: hiddenDim * 512) : 0
        try launch(fnSharedDownFast, blocks: (hiddenDim + 3) / 4, gridY: (t + 7) / 8, threads: 128, stream: stream,
                   args: [wDown, xInter, out, UInt64(hiddenDim), UInt64(t), packed])
    }

    public func causalConv1dSiluStrided(
        x: QwenDevicePtr, convState: QwenDevicePtr, convSnaps: QwenDevicePtr,
        weight: QwenDevicePtr, out: QwenDevicePtr,
        cDim: Int, inStride: Int, tLen: Int, kernelSize: Int, dilation: Int, stream: CudaStream
    ) throws {
        if tLen > 8 && convSnaps == 0 && kernelSize == 4 && dilation == 1 {
            let cBlocks = (cDim + 255) / 256
            try launch(fnCausalConv1dSiluStridedPrefill, blocks: cBlocks, gridY: (tLen + 15) / 16,
                       threads: 256, stream: stream,
                       args: [x, convState, weight, out, UInt64(cDim), UInt64(inStride), UInt64(tLen)])
            try launch(fnCausalConv1dStateTail, blocks: cBlocks, threads: 256, stream: stream,
                       args: [x, convState, UInt64(cDim), UInt64(inStride), UInt64(tLen)])
            return
        }
        var xP = x; var csP = convState; var snP = convSnaps; var wP = weight; var oP = out
        var cU = UInt32(cDim); var stU = UInt32(inStride); var tU = UInt32(tLen)
        var ksU = UInt32(kernelSize); var dlU = UInt32(dilation)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &csP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &snP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &cU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ksU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dlU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCausalConv1dSiluStrided, grid: (UInt32((cDim + 255) / 256), 1, 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func gatedDeltaNetSplit4(
        qkv: QwenDevicePtr, ab: QwenDevicePtr,
        aLog: QwenDevicePtr, dtBias: QwenDevicePtr,
        state: QwenDevicePtr, stateSnaps: QwenDevicePtr,
        oRaw: QwenDevicePtr,
        zBase: QwenDevicePtr, zStride: Int, zOffset: Int,
        normW: QwenDevicePtr, out: QwenDevicePtr,
        tLen: Int, eps: Float, stream: CudaStream
    ) throws {
        var qkvP = qkv; var abP = ab; var alP = aLog; var dtP = dtBias
        var stP = state; var snP = stateSnaps; var orP = oRaw; var tU = UInt32(tLen)
        var p1: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qkvP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &abP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &alP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dtP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &snP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGatedDeltaNetSplit4, grid: (32, 4, 1), block: (32, 1, 1), stream: stream, params: &p1)

        var zP = zBase; var nwP = normW; var oP = out
        var zsU = UInt32(zStride); var zoU = UInt32(zOffset); var ep = eps
        var p2: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zoU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGdnGatedRmsnormStrided, grid: (32, UInt32(tLen), 1), block: (128, 1, 1), stream: stream, params: &p2)
    }

    public func qsaPrepQGateRopeV2(
        qgIn: QwenDevicePtr, qNormW: QwenDevicePtr, qOut: QwenDevicePtr, gateOut: QwenDevicePtr,
        posPtr: QwenDevicePtr, startPosImm: Int, inStride: Int, t: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var qgP = qgIn; var nwP = qNormW; var qoP = qOut; var goP = gateOut; var ppP = posPtr
        var spU = UInt32(startPosImm); var stU = UInt32(inStride); var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qgP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qoP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &goP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ppP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepQGateRopeV2, grid: (16, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaPrepKvRopeStoreV2(
        qkvIn: QwenDevicePtr, kNormW: QwenDevicePtr, kCache: QwenDevicePtr, vCache: QwenDevicePtr,
        posPtr: QwenDevicePtr, startPosImm: Int, inStride: Int, kOffset: Int, vOffset: Int,
        t: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var inP = qkvIn; var nwP = kNormW; var kcP = kCache; var vcP = vCache; var ppP = posPtr
        var spU = UInt32(startPosImm); var stU = UInt32(inStride); var koU = UInt32(kOffset); var voU = UInt32(vOffset)
        var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &inP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ppP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &koU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &voU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepKvRopeStoreV2, grid: (2, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaIndexerPrepV2(
        qkvIn: QwenDevicePtr, qLnW: QwenDevicePtr, kLnW: QwenDevicePtr,
        tailK: QwenDevicePtr, tailSnaps: QwenDevicePtr, kCompCache: QwenDevicePtr, qIdxOut: QwenDevicePtr,
        posPtr: QwenDevicePtr, startPosImm: Int, inStride: Int, idxOffset: Int,
        tLen: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        if tLen > 8 && tailSnaps == 0 && posPtr == 0 {
            try launch(fnQsaIndexerPrepPrefillMain, blocks: tLen, threads: 128, stream: stream,
                       args: [qkvIn, qLnW, kLnW, tailK, kCompCache, qIdxOut,
                              UInt64(startPosImm), UInt64(inStride), UInt64(idxOffset),
                              UInt64(ropeTheta.bitPattern), UInt64(eps.bitPattern)])
            try launch(fnQsaIndexerPrepPrefillTail, blocks: 1, threads: 128, stream: stream,
                       args: [qkvIn, tailK, UInt64(startPosImm), UInt64(inStride), UInt64(idxOffset), UInt64(tLen)])
            return
        }
        var inP = qkvIn; var qlP = qLnW; var klP = kLnW; var tkP = tailK; var tsP = tailSnaps
        var kcP = kCompCache; var qoP = qIdxOut; var ppP = posPtr
        var spU = UInt32(startPosImm); var stU = UInt32(inStride); var ioU = UInt32(idxOffset); var tU = UInt32(tLen)
        var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &inP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qlP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &klP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tkP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tsP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qoP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ppP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ioU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaIndexerPrepV2, grid: (1, 1, 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func qsaAttentionGatedV2(
        q: QwenDevicePtr, gate: QwenDevicePtr, kCache: QwenDevicePtr, vCache: QwenDevicePtr,
        topkGroups: QwenDevicePtr, out: QwenDevicePtr,
        posPtr: QwenDevicePtr, startPosImm: Int, t: Int, groupBudget: Int, useSparse: Bool, stream: CudaStream
    ) throws {
        if t > 8 && posPtr == 0 {
            let maxCompleteGroups = (startPosImm + t) / 4
            if !useSparse || maxCompleteGroups <= groupBudget {
                try launch(fnQsaAttentionPrefillDenseTc, blocks: 2, gridY: (t + 3) / 4, threads: 128, stream: stream,
                           args: [q, gate, kCache, vCache, out, UInt64(startPosImm), UInt64(t)])
            } else {
                try launch(fnQsaAttentionPrefillSparseTc, blocks: 2, gridY: t, threads: 128, stream: stream,
                           args: [q, gate, kCache, vCache, topkGroups, out, UInt64(startPosImm), UInt64(groupBudget)])
            }
            return
        }
        var qP = q; var gP = gate; var kcP = kCache; var vcP = vCache; var tgP = topkGroups; var oP = out; var ppP = posPtr
        var spU = UInt32(startPosImm); var gbU = UInt32(groupBudget); var spF: UInt32 = useSparse ? 1 : 0
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tgP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ppP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gbU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spF) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaAttentionGatedV2, grid: (16, UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func commitVerifySnapsFused(
        dstPtrs: QwenDevicePtr, srcBasePtrs: QwenDevicePtr, bytesPerSnap: QwenDevicePtr,
        numBufs: Int, snapIdx: Int, stream: CudaStream
    ) throws {
        var dP = dstPtrs; var sP = srcBasePtrs; var bP = bytesPerSnap; var siU = UInt32(snapIdx)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &siU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCommitVerifySnapsFused, grid: (64, UInt32(numBufs), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func siluMulStrided(gateUp: QwenDevicePtr, out: QwenDevicePtr, inter: Int, t: Int, stream: CudaStream) throws {
        var guP = gateUp; var oP = out; var iU = UInt32(inter)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &guP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &iU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnSiluMulStrided, grid: (UInt32((inter + 255) / 256), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func dflashNormRope128V2(
        src: QwenDevicePtr, normW: QwenDevicePtr, dst: QwenDevicePtr,
        metaPtr: QwenDevicePtr, startPosImm: Int, inStride: Int, inOffset: Int,
        numHeads: Int, t: Int, ringSize: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var sP = src; var nwP = normW; var dP = dst; var mP = metaPtr
        var spU = UInt32(startPosImm); var stU = UInt32(inStride); var ofU = UInt32(inOffset)
        var nhU = UInt32(numHeads); var rsU = UInt32(ringSize); var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ofU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nhU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashNormRope128V2, grid: (UInt32(numHeads), UInt32(t), 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func dflashSlidingAttnV2(
        qBlk: QwenDevicePtr, kBlk: QwenDevicePtr, vBlkSrc: QwenDevicePtr,
        kRing: QwenDevicePtr, vRing: QwenDevicePtr, out: QwenDevicePtr,
        metaPtr: QwenDevicePtr, vStride: Int, vOffset: Int,
        blockSize: Int, ringSize: Int, slidingWindow: Int, stream: CudaStream
    ) throws {
        var qP = qBlk; var kP = kBlk; var vP = vBlkSrc; var krP = kRing; var vrP = vRing; var oP = out; var mP = metaPtr
        var vsU = UInt32(vStride); var voU = UInt32(vOffset); var rsU = UInt32(ringSize); var swU = UInt32(slidingWindow)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &krP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vrP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &voU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &swU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashSlidingAttnV2, grid: (16, UInt32(blockSize), 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func dflashSelectorLatticeV2(
        predCb: QwenDevicePtr, succCb: QwenDevicePtr, hProj: QwenDevicePtr,
        candIds: QwenDevicePtr, unaryLogits: QwenDevicePtr,
        metaPtr: QwenDevicePtr, outScores: QwenDevicePtr, slots: Int = 7, stream: CudaStream
    ) throws {
        var pcP = predCb; var scP = succCb; var hpP = hProj; var ciP = candIds
        var ulP = unaryLogits; var mP = metaPtr; var osP = outScores
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &pcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &scP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hpP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ciP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ulP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &osP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashSelectorLatticeV2, grid: (16, 16, UInt32(slots)), block: (256, 1, 1), stream: stream, params: &params)
    }

    // ---- Multi-Slot Batched State Launchers ----

    public func causalConv1dSiluBatched(
        x: QwenDevicePtr, convStatePtrs: QwenDevicePtr, weight: QwenDevicePtr, out: QwenDevicePtr,
        cDim: Int, inStride: Int, b: Int, kernelSize: Int, dilation: Int, stream: CudaStream
    ) throws {
        var xP = x; var cpP = convStatePtrs; var wP = weight; var oP = out
        var cU = UInt32(cDim); var stU = UInt32(inStride); var ksU = UInt32(kernelSize); var dlU = UInt32(dilation)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &xP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &cpP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &cU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ksU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dlU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCausalConv1dSiluBatched, grid: (UInt32((cDim + 255) / 256), UInt32(b), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func gatedDeltaNetBatched(
        qkv: QwenDevicePtr, ab: QwenDevicePtr, aLog: QwenDevicePtr, dtBias: QwenDevicePtr,
        statePtrs: QwenDevicePtr, oRaw: QwenDevicePtr,
        zBase: QwenDevicePtr, zStride: Int, zOffset: Int,
        normW: QwenDevicePtr, out: QwenDevicePtr,
        b: Int, eps: Float, stream: CudaStream
    ) throws {
        var qkvP = qkv; var abP = ab; var alP = aLog; var dtP = dtBias; var spP = statePtrs; var orP = oRaw
        var p1: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qkvP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &abP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &alP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dtP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGatedDeltaNetBatchedFast, grid: (32, 4, UInt32(b)), block: (32, 4, 1), stream: stream, params: &p1)

        var zP = zBase; var nwP = normW; var oP = out
        var zsU = UInt32(zStride); var zoU = UInt32(zOffset); var ep = eps
        var p2: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zoU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGdnGatedRmsnormStrided, grid: (32, UInt32(b), 1), block: (128, 1, 1), stream: stream, params: &p2)
    }

    public func qsaPrepQGateRopeBatched(
        qgIn: QwenDevicePtr, qNormW: QwenDevicePtr, qOut: QwenDevicePtr, gateOut: QwenDevicePtr,
        positions: QwenDevicePtr, inStride: Int, b: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var qgP = qgIn; var nwP = qNormW; var qoP = qOut; var goP = gateOut; var posP = positions
        var stU = UInt32(inStride); var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qgP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qoP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &goP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &posP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepQGateRopeBatched, grid: (16, UInt32(b), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaPrepKvRopeStoreBatched(
        qkvIn: QwenDevicePtr, kNormW: QwenDevicePtr, kCachePtrs: QwenDevicePtr, vCachePtrs: QwenDevicePtr,
        positions: QwenDevicePtr, inStride: Int, kOffset: Int, vOffset: Int, b: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var inP = qkvIn; var nwP = kNormW; var kcP = kCachePtrs; var vcP = vCachePtrs; var posP = positions
        var stU = UInt32(inStride); var koU = UInt32(kOffset); var voU = UInt32(vOffset); var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &inP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &posP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &koU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &voU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaPrepKvRopeStoreBatched, grid: (2, UInt32(b), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func qsaIndexerPrepBatched(
        qkvIn: QwenDevicePtr, qLnW: QwenDevicePtr, kLnW: QwenDevicePtr,
        tailPtrs: QwenDevicePtr, kCompPtrs: QwenDevicePtr, qIdxOut: QwenDevicePtr,
        positions: QwenDevicePtr, inStride: Int, idxOffset: Int, b: Int, ropeTheta: Float, eps: Float, stream: CudaStream
    ) throws {
        var inP = qkvIn; var qlP = qLnW; var klP = kLnW; var tpP = tailPtrs; var kcP = kCompPtrs
        var qoP = qIdxOut; var posP = positions; var stU = UInt32(inStride); var ioU = UInt32(idxOffset)
        var rt = ropeTheta; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &inP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qlP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &klP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &tpP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qoP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &posP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ioU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rt) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaIndexerPrepBatched, grid: (UInt32(b), 1, 1), block: (128, 1, 1), stream: stream, params: &params)
    }

    public func qsaAttentionGatedBatched(
        q: QwenDevicePtr, gate: QwenDevicePtr, kCachePtrs: QwenDevicePtr, vCachePtrs: QwenDevicePtr,
        out: QwenDevicePtr, positions: QwenDevicePtr, b: Int, stream: CudaStream
    ) throws {
        var qP = q; var gP = gate; var kcP = kCachePtrs; var vcP = vCachePtrs; var oP = out; var posP = positions
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &qP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &gP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &kcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &vcP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &posP) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnQsaAttentionGatedBatched, grid: (16, UInt32(b), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    public func hcInjectAddRmsnorm(
        hyperStates: QwenDevicePtr, blockOut: QwenDevicePtr, injectLogits: QwenDevicePtr,
        nextNormW: QwenDevicePtr, hcNormedOut: QwenDevicePtr,
        hcCount: Int, weightShared: Bool = false, eps: Float = 1e-6, t: Int, stream: CudaStream
    ) throws {
        var hP = hyperStates; var bP = blockOut; var iP = injectLogits
        var nwP = nextNormW; var oP = hcNormedOut
        var hcU = UInt32(hcCount); var wsU: UInt32 = weightShared ? 1 : 0; var ep = eps
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &hP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &bP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &iP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &hcU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &wsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnHcInjectAddRmsnorm, grid: (UInt32(hcCount), UInt32(t), 1), block: (256, 1, 1), stream: stream, params: &params)
    }

    // ---- v4 GB10 / RTX Spark N1X Bandwidth-Optimal Launchers ----

    /// Upper bound on eight-pair decode tiles.
    public static func moeTileCapacity(tokens: Int) -> Int {
        precondition((1...256).contains(tokens))
        return min(tokens * 8, 224 + tokens)
    }

    /// Upper bound on 32-pair prefill tiles (supports up to 512 tokens = 4,096 pairs).
    public static func moePrefillTileCapacity(tokens: Int) -> Int {
        precondition((1...512).contains(tokens))
        return min(tokens * 8, 256 + (tokens * 8) / 32)
    }

    public func moeBuildExpertGroups(
        expertIds: QwenDevicePtr,
        groupExpert: QwenDevicePtr,
        groupCount: QwenDevicePtr,
        groupPairs: QwenDevicePtr,
        totalPairs: Int,
        routedExperts: QwenDevicePtr = 0,
        stream: CudaStream
    ) throws {
        if totalPairs > 64 {
            precondition((1...4096).contains(totalPairs) && totalPairs % 8 == 0)
            try launch(fnMoeBuildExpertGroupsPrefill, blocks: 1, threads: 256, stream: stream,
                       args: [expertIds, groupExpert, groupCount, groupPairs, UInt64(totalPairs), routedExperts])
            return
        }
        precondition((1...2048).contains(totalPairs) && totalPairs % 8 == 0)
        try launch(fnMoeBuildExpertGroups, blocks: 1, threads: 256, stream: stream,
                   args: [expertIds, groupExpert, groupCount, groupPairs, UInt64(totalPairs), routedExperts])
    }

    public func nvfp4MoeGateUpSiluGrouped(
        x: QwenDevicePtr,
        groupExpert: QwenDevicePtr, groupCount: QwenDevicePtr, groupPairs: QwenDevicePtr,
        gateUpFp4: QwenDevicePtr, gateUpScales: QwenDevicePtr, gateUpGscale: QwenDevicePtr,
        outInter: QwenDevicePtr,
        t: Int, scaleLayout: ExpertScaleLayout = .fp8, stream: CudaStream
    ) throws {
        if t > 8 {
            try launch(fnNvfp4MoeGateUpSiluPrefillTc, blocks: 8, gridY: Self.moePrefillTileCapacity(tokens: t),
                       threads: 128, stream: stream,
                       args: [x, groupExpert, groupCount, groupPairs, gateUpFp4, gateUpScales,
                              gateUpGscale, outInter, scaleLayout.rawValue])
            return
        }
        try launch(fnNvfp4MoeGateUpSiluGrouped, blocks: 64, gridY: Self.moeTileCapacity(tokens: t),
                   threads: 256, stream: stream,
                   args: [x, groupExpert, groupCount, groupPairs, gateUpFp4, gateUpScales,
                          gateUpGscale, outInter, scaleLayout.rawValue])
    }

    public func nvfp4MoeDownGrouped(
        inter: QwenDevicePtr,
        groupExpert: QwenDevicePtr, groupCount: QwenDevicePtr, groupPairs: QwenDevicePtr,
        expertWeights: QwenDevicePtr,
        downFp4: QwenDevicePtr, downScales: QwenDevicePtr, downGscale: QwenDevicePtr,
        partialOut: QwenDevicePtr,
        sharedOut: QwenDevicePtr, sharedGate: QwenDevicePtr,
        out: QwenDevicePtr,
        hiddenDim: Int, t: Int, scaleLayout: ExpertScaleLayout = .fp8, stream: CudaStream
    ) throws {
        if t > 8 && hiddenDim == 2048 {
            let capacity = Self.moePrefillTileCapacity(tokens: t)
            try launch(fnNvfp4MoeDownPrefillTc, blocks: hiddenDim / 64, gridY: capacity,
                       threads: 128, stream: stream,
                       args: [inter, groupExpert, groupCount, groupPairs, expertWeights, downFp4,
                              downScales, downGscale, partialOut, UInt64(hiddenDim), scaleLayout.rawValue])
            try launch(fnMoeSumSlotsShared, blocks: (hiddenDim + 255) / 256, gridY: t, threads: 256, stream: stream,
                       args: [partialOut, sharedOut, sharedGate, out, UInt64(hiddenDim)])
            return
        }
        let capacity = Self.moeTileCapacity(tokens: t)
        // Decode typically uses only a fraction of the available tiles.
        // Keep neighboring tiles together on the much larger prefill grids.
        let groups = t <= 8 ? min(16, capacity) : capacity
        try launch(fnNvfp4MoeDownGrouped, blocks: (hiddenDim + 15) / 16, gridY: groups,
                   threads: 256, stream: stream,
                   args: [inter, groupExpert, groupCount, groupPairs, expertWeights, downFp4,
                          downScales, downGscale, partialOut, UInt64(hiddenDim), UInt64(capacity), scaleLayout.rawValue])
        try launch(fnMoeSumSlotsShared, blocks: (hiddenDim + 255) / 256, gridY: t, threads: 256, stream: stream,
                   args: [partialOut, sharedOut, sharedGate, out, UInt64(hiddenDim)])
    }

    public func gatedDeltaNetSplit4Fast(
        qkv: QwenDevicePtr, ab: QwenDevicePtr,
        aLog: QwenDevicePtr, dtBias: QwenDevicePtr,
        state: QwenDevicePtr, readOnlyState: Bool,
        oRaw: QwenDevicePtr,
        zBase: QwenDevicePtr, zStride: Int, zOffset: Int,
        normW: QwenDevicePtr, out: QwenDevicePtr,
        useChunkPrefill: Bool = true,
        tLen: Int, eps: Float, stream: CudaStream
    ) throws {
        if tLen > 8 && useChunkPrefill {
            try launch(fnGdnChunk16FusedF16Tc, blocks: 32, gridY: 4, threads: 128, stream: stream,
                       args: [qkv, ab, aLog, dtBias, state, oRaw, UInt64(tLen), readOnlyState ? 1 : 0])
        } else {
            var qkvP = qkv; var abP = ab; var alP = aLog; var dtP = dtBias
            var stP = state; var orP = oRaw; var tU = UInt32(tLen); var roU: UInt32 = readOnlyState ? 1 : 0
            var p1: [UnsafeMutableRawPointer?] = [
                withUnsafeMutablePointer(to: &qkvP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &abP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &alP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &dtP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &stP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &tU) { UnsafeMutableRawPointer($0) },
                withUnsafeMutablePointer(to: &roU) { UnsafeMutableRawPointer($0) },
            ]
            try launch(fnGatedDeltaNetSplit4Fast, grid: (32, 4, 1), block: (32, 4, 1), stream: stream, params: &p1)
        }

        var orP = oRaw; var zP = zBase; var nwP = normW; var oP = out
        var zsU = UInt32(zStride); var zoU = UInt32(zOffset); var ep = eps
        var p2: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &orP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nwP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &oP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zsU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &zoU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ep) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnGdnGatedRmsnormStrided, grid: (32, UInt32(tLen), 1), block: (128, 1, 1), stream: stream, params: &p2)
    }

    public func commitGdnReplayAll30(
        statePtrs: QwenDevicePtr,
        qkvPtrs: QwenDevicePtr,
        abPtrs: QwenDevicePtr,
        aLogPtrs: QwenDevicePtr,
        dtBiasPtrs: QwenDevicePtr,
        committedCount: Int,
        stream: CudaStream
    ) throws {
        var stP = statePtrs; var qkvP = qkvPtrs; var abP = abPtrs; var alP = aLogPtrs; var dtP = dtBiasPtrs
        var ccU = UInt32(committedCount)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &stP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &qkvP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &abP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &alP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &dtP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ccU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnCommitGdnReplayAll30, grid: (32, 4, 30), block: (32, 4, 1), stream: stream, params: &params)
    }

    public func dflashStoreVRingV2(
        vSrc: QwenDevicePtr, vRing: QwenDevicePtr,
        metaPtr: QwenDevicePtr, startPosImm: Int, inStride: Int, inOffset: Int,
        numKvHeads: Int, t: Int, ringSize: Int, stream: CudaStream
    ) throws {
        var sP = vSrc; var rP = vRing; var mP = metaPtr
        var spU = UInt32(startPosImm); var stU = UInt32(inStride); var ofU = UInt32(inOffset)
        var nhU = UInt32(numKvHeads); var rsU = UInt32(ringSize)
        var params: [UnsafeMutableRawPointer?] = [
            withUnsafeMutablePointer(to: &sP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &mP) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &spU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &stU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &ofU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &nhU) { UnsafeMutableRawPointer($0) },
            withUnsafeMutablePointer(to: &rsU) { UnsafeMutableRawPointer($0) },
        ]
        try launch(fnDflashStoreVRingV2, grid: (nhU, UInt32(t), 1), block: (128, 1, 1), stream: stream, params: &params)
    }
}
