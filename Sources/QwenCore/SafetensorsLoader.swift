import Foundation
import CCudaBridge

public enum ModelLoadError: Error, CustomStringConvertible, Sendable {
    case missingFile(String)
    case missingTensor(String)
    case invalidHeader(String)
    case shapeMismatch(String)
    case mmapFailed(String, Int32)

    public var description: String {
        switch self {
        case let .missingFile(p): return "Missing model file: \(p)"
        case let .missingTensor(k): return "Missing tensor in checkpoint: \(k)"
        case let .invalidHeader(m): return "Invalid safetensors header: \(m)"
        case let .shapeMismatch(m): return "Tensor shape mismatch: \(m)"
        case let .mmapFailed(p, c): return "Memory map failed for \(p) (code \(c))"
        }
    }
}

public struct TensorEntry: Sendable {
    public let dtype: String
    public let shape: [Int]
    public let dataOffset: Int
    public let byteCount: Int
}

public final class MmapSafetensorsFile: @unchecked Sendable {
    public let path: String
    private var map: QwenMmap
    public let tensors: [String: TensorEntry]

    public init(path: String) throws {
        self.path = path
        var m = QwenMmap()
        let rc = path.withCString { qwen_mmap_open($0, &m) }
        if rc != 0 || m.view == nil || m.size < 8 {
            throw ModelLoadError.mmapFailed(path, rc)
        }
        self.map = m

        let hlen = UnsafeRawPointer(m.view!).load(as: UInt64.self)
        let dataStart = 8 + Int(hlen)
        guard UInt64(dataStart) <= m.size else {
            qwen_mmap_close(&self.map)
            throw ModelLoadError.invalidHeader("Header len \(hlen) exceeds file size \(m.size)")
        }

        let hdrData = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: m.view!.advanced(by: 8)), count: Int(hlen), deallocator: .none)
        guard let obj = try JSONSerialization.jsonObject(with: hdrData) as? [String: Any] else {
            qwen_mmap_close(&self.map)
            throw ModelLoadError.invalidHeader("Header is not JSON object in \(path)")
        }

        var dict: [String: TensorEntry] = [:]
        dict.reserveCapacity(obj.count)
        for (k, v) in obj {
            if k == "__metadata__" { continue }
            guard let td = v as? [String: Any],
                  let dt = td["dtype"] as? String,
                  let shpNums = td["shape"] as? [NSNumber],
                  let offs = td["data_offsets"] as? [NSNumber], offs.count == 2 else {
                continue
            }
            let o0 = offs[0].intValue
            let o1 = offs[1].intValue
            dict[k] = TensorEntry(
                dtype: dt,
                shape: shpNums.map { $0.intValue },
                dataOffset: dataStart + o0,
                byteCount: o1 - o0
            )
        }
        self.tensors = dict
    }

    deinit {
        qwen_mmap_close(&map)
    }

    @inline(__always)
    public func pointer(for entry: TensorEntry) -> UnsafeRawPointer {
        UnsafeRawPointer(map.view!.advanced(by: entry.dataOffset))
    }

    public func tensor(_ name: String) throws -> (entry: TensorEntry, ptr: UnsafeRawPointer) {
        guard let e = tensors[name] else {
            throw ModelLoadError.missingTensor(name)
        }
        return (e, pointer(for: e))
    }
}

/// Manages multi-shard safetensors directory using lazy Win32 mmap (instant zero-copy tensor lookup).
public final class ShardedSafetensors: @unchecked Sendable {
    public let dir: String
    public let weightMap: [String: String]
    private var openFiles: [String: MmapSafetensorsFile] = [:]

    public init(dir: String) throws {
        self.dir = dir
        let idxPath = (dir as NSString).appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: idxPath)),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let wm = obj["weight_map"] as? [String: String] else {
            throw ModelLoadError.missingFile(idxPath)
        }
        self.weightMap = wm
    }

    public func file(named shardName: String) throws -> MmapSafetensorsFile {
        if let f = openFiles[shardName] { return f }
        let full = (dir as NSString).appendingPathComponent(shardName)
        let f = try MmapSafetensorsFile(path: full)
        openFiles[shardName] = f
        return f
    }

    public func tensor(_ key: String) throws -> (entry: TensorEntry, ptr: UnsafeRawPointer) {
        guard let shardName = weightMap[key] else {
            throw ModelLoadError.missingTensor(key)
        }
        let f = try file(named: shardName)
        return try f.tensor(key)
    }

    public func hasTensor(_ key: String) -> Bool {
        weightMap[key] != nil
    }

    /// Release all mmap views once weights have been uploaded to RTX 5090 VRAM!
    public func closeAll() {
        openFiles.removeAll()
    }
}
