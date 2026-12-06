import Foundation
import CCudaBridge

public enum CudaError: Error, CustomStringConvertible, Sendable {
    case apiError(call: String, code: Int32, detail: String = "")
    case compileError(String)
    case missingKernel(String)

    public var description: String {
        switch self {
        case let .apiError(call, code, detail):
            return detail.isEmpty ? "CUDA \(call) failed (code \(code))" : "CUDA \(call) failed (code \(code)): \(detail)"
        case let .compileError(log):
            return "NVRTC compile failed:\n\(log)"
        case let .missingKernel(name):
            return "Missing CUDA kernel function: \(name)"
        }
    }
}

public struct GpuInfo: Sendable {
    public let name: String
    public let computeMajor: Int32
    public let computeMinor: Int32
    public let smCount: Int32
    public let l2CacheBytes: Int32
    public let isIntegrated: Bool
    public let memBusWidthBits: Int32
    public let memClockKhz: Int32
    public let totalVramBytes: UInt64
    public let freeVramBytes: UInt64
    public let driverVersion: Int32

    public var computeCapString: String { "\(computeMajor).\(computeMinor)" }
    public var cudaDriverString: String { "\(driverVersion / 1000).\((driverVersion % 1000) / 10)" }
    public var isUnifiedMemoryBlackwell: Bool {
        isIntegrated || (computeMajor == 12 && computeMinor == 1)
    }
    public var isRTXSparkN1X: Bool {
        computeMajor == 12 && computeMinor == 1 && name.contains("RTX Spark N1X")
    }
    public var memoryDescription: String {
        if isRTXSparkN1X { return "256-bit LPDDR5X-9400 (N1X specification)" }
        guard memBusWidthBits > 0, memClockKhz > 0 else { return "memory bus not reported" }
        return "\(memBusWidthBits)-bit @ \(memClockKhz / 1000) MHz"
    }
    public var theoreticalBandwidthGBs: Double {
        // WDDM reports zero bus width and a controller clock on the N1X.
        // Use its rated transfer rate, not the clock of a different Spark SKU.
        if isRTXSparkN1X { return 9400.0 * (256.0 / 8.0) / 1000.0 }
        guard memClockKhz > 0 && memBusWidthBits > 0 else { return 0 }
        return Double(memClockKhz) * 1000.0 * 2.0 * (Double(memBusWidthBits) / 8.0) / 1e9
    }
}

public struct GpuTelemetry: Sendable {
    public var ok: Bool = false
    public var gpuUtilPct: UInt32 = 0
    public var memUtilPct: UInt32 = 0
    public var tempC: UInt32 = 0
    public var powerW: Double = 0
    public var powerLimitW: Double = 0
    public var smClockMhz: UInt32 = 0
    public var memClockMhz: UInt32 = 0
    public var vramUsedGiB: Double = 0
    public var vramTotalGiB: Double = 0
    public var vramFreeGiB: Double = 0

    public init() {}
}

public final class CudaDevice: @unchecked Sendable {
    public let ordinal: Int32
    public let info: GpuInfo

    public init(ordinal: Int32 = 0) throws {
        self.ordinal = ordinal
        var raw = QwenGpuInfo()
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = qwen_cuda_init(ordinal, &raw, &errBuf, errBuf.count)
        if rc != 0 {
            let msg = errBuf.withUnsafeBufferPointer { ptr -> String in
                String(cString: ptr.baseAddress!)
            }
            throw CudaError.apiError(call: "qwen_cuda_init", code: rc, detail: msg)
        }
        let nameStr = withUnsafeBytes(of: raw.name) { bytes -> String in
            let ptr = bytes.bindMemory(to: CChar.self).baseAddress!
            return String(cString: ptr)
        }
        self.info = GpuInfo(
            name: nameStr,
            computeMajor: raw.major,
            computeMinor: raw.minor,
            smCount: raw.sm_count,
            l2CacheBytes: raw.l2_cache_bytes,
            isIntegrated: raw.is_integrated != 0,
            memBusWidthBits: raw.mem_bus_width_bits,
            memClockKhz: raw.mem_clock_khz,
            totalVramBytes: raw.total_vram,
            freeVramBytes: raw.free_vram,
            driverVersion: raw.driver_version
        )
    }

    public func memoryInfo() -> (free: UInt64, total: UInt64) {
        var freeB: UInt64 = 0
        var totalB: UInt64 = 0
        _ = qwen_cuda_mem_info(&freeB, &totalB)
        return (freeB, totalB)
    }

    public func pollTelemetry() -> GpuTelemetry {
        var s = QwenNvmlStats()
        _ = qwen_nvml_poll(ordinal, &s)
        var t = GpuTelemetry()
        if s.ok != 0 {
            t.ok = true
            t.gpuUtilPct = s.gpu_util_pct
            t.memUtilPct = s.mem_util_pct
            t.tempC = s.temp_c
            t.powerW = Double(s.power_mw) / 1000.0
            t.powerLimitW = Double(s.power_limit_mw) / 1000.0
            t.smClockMhz = s.sm_clock_mhz
            t.memClockMhz = s.mem_clock_mhz
            let gib = 1024.0 * 1024.0 * 1024.0
            t.vramUsedGiB = Double(s.mem_used_bytes) / gib
            t.vramTotalGiB = Double(s.mem_total_bytes) / gib
            t.vramFreeGiB = Double(s.mem_free_bytes) / gib
        } else {
            let (f, tot) = memoryInfo()
            let gib = 1024.0 * 1024.0 * 1024.0
            t.vramTotalGiB = Double(tot) / gib
            t.vramFreeGiB = Double(f) / gib
            t.vramUsedGiB = Double(tot &- f) / gib
        }
        return t
    }
}

public final class CudaStream: @unchecked Sendable {
    public let raw: QwenStream

    public init() throws {
        var s: QwenStream?
        let rc = qwen_cuda_stream_create(&s)
        if rc != 0 || s == nil {
            throw CudaError.apiError(call: "cuStreamCreate", code: rc)
        }
        self.raw = s!
    }

    deinit {
        _ = qwen_cuda_stream_destroy(raw)
    }

    public func synchronize() throws {
        let rc = qwen_cuda_stream_sync(raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuStreamSynchronize", code: rc)
        }
    }
}

public final class CudaEvent: @unchecked Sendable {
    public let raw: QwenEvent

    public init() throws {
        var e: QwenEvent?
        let rc = qwen_cuda_event_create(&e)
        if rc != 0 || e == nil {
            throw CudaError.apiError(call: "cuEventCreate", code: rc)
        }
        self.raw = e!
    }

    deinit {
        _ = qwen_cuda_event_destroy(raw)
    }

    public func record(on stream: CudaStream) throws {
        let rc = qwen_cuda_event_record(raw, stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuEventRecord", code: rc)
        }
    }

    public func synchronize() throws {
        let rc = qwen_cuda_event_sync(raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuEventSynchronize", code: rc)
        }
    }

    public static func elapsedMs(from start: CudaEvent, to end: CudaEvent) throws -> Float {
        var ms: Float = 0
        let rc = qwen_cuda_event_elapsed_ms(start.raw, end.raw, &ms)
        if rc != 0 {
            throw CudaError.apiError(call: "cuEventElapsedTime", code: rc)
        }
        return ms
    }
}

public final class CudaGraphExec: @unchecked Sendable {
    public let raw: QwenGraphExec

    private init(raw: QwenGraphExec) {
        self.raw = raw
    }

    deinit {
        _ = qwen_cuda_graph_exec_destroy(raw)
    }

    /// Captures all GPU operations enqueued on `stream` during `body` into an executable CUDA Graph.
    public static func capture(on stream: CudaStream, _ body: () throws -> Void) throws -> CudaGraphExec {
        let rc1 = qwen_cuda_graph_begin_capture(stream.raw)
        if rc1 != 0 {
            throw CudaError.apiError(call: "cuStreamBeginCapture", code: rc1)
        }
        var graph: QwenGraph?
        do {
            try body()
        } catch {
            _ = qwen_cuda_graph_end_capture(stream.raw, &graph)
            if let g = graph { _ = qwen_cuda_graph_destroy(g) }
            throw error
        }
        let rc2 = qwen_cuda_graph_end_capture(stream.raw, &graph)
        if rc2 != 0 || graph == nil {
            throw CudaError.apiError(call: "cuStreamEndCapture", code: rc2)
        }
        defer { _ = qwen_cuda_graph_destroy(graph!) }
        var exec: QwenGraphExec?
        let rc3 = qwen_cuda_graph_instantiate(graph!, &exec)
        if rc3 != 0 || exec == nil {
            throw CudaError.apiError(call: "cuGraphInstantiate", code: rc3)
        }
        return CudaGraphExec(raw: exec!)
    }

    @inline(__always)
    public func launch(on stream: CudaStream) throws {
        let rc = qwen_cuda_graph_launch(raw, stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuGraphLaunch", code: rc)
        }
    }
}

public final class CudaBuffer: @unchecked Sendable {
    public let ptr: QwenDevicePtr
    public let byteCount: Int

    public init(bytes: Int) throws {
        precondition(bytes > 0)
        var p: QwenDevicePtr = 0
        let rc = qwen_cuda_alloc(UInt64(bytes), &p)
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemAlloc(\(bytes) B)", code: rc)
        }
        self.ptr = p
        self.byteCount = bytes
    }

    deinit {
        _ = qwen_cuda_free(ptr)
    }

    @inline(__always)
    public func offset(_ byteOffset: Int) -> QwenDevicePtr {
        ptr &+ UInt64(byteOffset)
    }

    public func zero(on stream: CudaStream) throws {
        let rc = qwen_cuda_memset_zero(ptr, UInt64(byteCount), stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemsetD8Async", code: rc)
        }
    }

    public func copyFromHost(_ src: UnsafeRawPointer, bytes: Int, dstOffset: Int = 0) throws {
        let rc = qwen_cuda_memcpy_h2d(ptr &+ UInt64(dstOffset), src, UInt64(bytes))
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemcpyHtoD", code: rc)
        }
    }

    public func copyFromHostAsync(_ src: UnsafeRawPointer, bytes: Int, dstOffset: Int = 0, on stream: CudaStream) throws {
        let rc = qwen_cuda_memcpy_h2d_async(ptr &+ UInt64(dstOffset), src, UInt64(bytes), stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemcpyHtoDAsync", code: rc)
        }
    }

    public func copyToHost(_ dst: UnsafeMutableRawPointer, bytes: Int, srcOffset: Int = 0) throws {
        let rc = qwen_cuda_memcpy_d2h(dst, ptr &+ UInt64(srcOffset), UInt64(bytes))
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemcpyDtoH", code: rc)
        }
    }

    public func copyToHostAsync(_ dst: UnsafeMutableRawPointer, bytes: Int, srcOffset: Int = 0, on stream: CudaStream) throws {
        let rc = qwen_cuda_memcpy_d2h_async(dst, ptr &+ UInt64(srcOffset), UInt64(bytes), stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemcpyDtoHAsync", code: rc)
        }
    }

    public static func copyDeviceToDeviceAsync(
        dst: QwenDevicePtr,
        src: QwenDevicePtr,
        bytes: Int,
        on stream: CudaStream
    ) throws {
        let rc = qwen_cuda_memcpy_d2d_async(dst, src, UInt64(bytes), stream.raw)
        if rc != 0 {
            throw CudaError.apiError(call: "cuMemcpyDtoDAsync", code: rc)
        }
    }
}

public final class PinnedBuffer: @unchecked Sendable {
    public let rawPtr: UnsafeMutableRawPointer
    public let byteCount: Int

    public init(bytes: Int) throws {
        precondition(bytes > 0)
        var p: UnsafeMutableRawPointer?
        let rc = qwen_cuda_alloc_pinned(UInt64(bytes), &p)
        if rc != 0 || p == nil {
            throw CudaError.apiError(call: "cuMemHostAlloc(\(bytes) B)", code: rc)
        }
        self.rawPtr = p!
        self.byteCount = bytes
    }

    deinit {
        _ = qwen_cuda_free_pinned(rawPtr)
    }

    public func typed<T>(_ type: T.Type) -> UnsafeMutablePointer<T> {
        rawPtr.assumingMemoryBound(to: T.self)
    }
}

public final class CublasHandle: @unchecked Sendable {
    public let raw: QwenCublasHandle

    public init(stream: CudaStream) throws {
        var h: QwenCublasHandle?
        let rc = qwen_cublas_create(&h)
        if rc != 0 || h == nil {
            throw CudaError.apiError(call: "cublasCreate", code: rc)
        }
        self.raw = h!
        let rc2 = qwen_cublas_set_stream(raw, stream.raw)
        if rc2 != 0 {
            throw CudaError.apiError(call: "cublasSetStream", code: rc2)
        }
    }

    deinit {
        _ = qwen_cublas_destroy(raw)
    }

    /// Computes Row-Major C[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * C[M, N] using Blackwell BF16 Tensor Cores!
    @inline(__always)
    public func gemmBF16NT(
        m: Int, n: Int, k: Int,
        a: QwenDevicePtr,
        w: QwenDevicePtr,
        c: QwenDevicePtr,
        cIsF32: Bool = false,
        alpha: Float = 1.0,
        beta: Float = 0.0
    ) throws {
        let rc = qwen_cublas_gemm_bf16_nt(
            raw,
            Int32(m), Int32(n), Int32(k),
            alpha, beta,
            a, w, c,
            cIsF32 ? 1 : 0
        )
        if rc != 0 {
            throw CudaError.apiError(call: "cublasGemmEx(M=\(m),N=\(n),K=\(k))", code: rc)
        }
    }
}
