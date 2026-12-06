import Foundation
import Dispatch
#if canImport(Glibc)
import Glibc
#endif
import CCudaBridge
import QwenTokenizer

public typealias APIServer = OpenAIServer

// MARK: - Tool Calling Helpers (Qwen4 XML <tool_call> <-> OpenAI / Anthropic Schemas)

private struct ParsedToolCall {
    let id: String
    let name: String
    let argumentsJSON: String
    let argumentsObject: Any
}

private enum ToolProtocolHelper {
    /// Formats OpenAI (`{type:"function", function:{name, description, parameters}}`) or
    /// Anthropic (`{name, description, input_schema}`) tool definitions into Qwen4's exact native
    /// `encoding_qwen4.py` tool block (`<tools>...</tools>` + `<tool_call><function=...><parameter=...>`).
    static func buildToolSystemPrompt(tools: [[String: Any]], toolChoice: Any?) -> String {
        guard !tools.isEmpty else { return "" }
        var lines: [String] = []
        lines.append("# Tools")
        lines.append("")
        lines.append("You may call one or more functions to assist with the user query.")
        lines.append("")
        lines.append("You are provided with function signatures within <tools></tools> XML tags:")
        lines.append("<tools>")
        for tool in tools {
            let normalized: [String: Any]
            if tool["type"] as? String == "function", let fn = tool["function"] as? [String: Any] {
                normalized = ["type": "function", "function": fn]
            } else if let name = tool["name"] as? String {
                var fn: [String: Any] = ["name": name]
                if let desc = tool["description"] as? String { fn["description"] = desc }
                if let schema = tool["input_schema"] ?? tool["parameters"] { fn["parameters"] = schema }
                normalized = ["type": "function", "function": fn]
            } else {
                normalized = ["type": "function", "function": tool]
            }
            if let data = try? JSONSerialization.data(withJSONObject: normalized),
               let s = String(data: data, encoding: .utf8) {
                lines.append(s)
            }
        }
        lines.append("</tools>")
        lines.append("")
        lines.append("If you choose to call a function, use exactly this format:")
        lines.append("<tool_call>")
        lines.append("<function={function-name}>")
        lines.append("<parameter={parameter-name}>")
        lines.append("{parameter-value}")
        lines.append("</parameter>")
        lines.append("</function>")
        lines.append("</tool_call>")
        if let tcStr = toolChoice as? String {
            if tcStr == "required" || tcStr == "any" {
                lines.append("\nYou MUST invoke at least one tool using the <tool_call> format above.")
            } else if tcStr == "none" {
                lines.append("\nDo not invoke any tools; answer directly.")
            }
        } else if let tcObj = toolChoice as? [String: Any] {
            if let t = tcObj["type"] as? String, (t == "any" || t == "required") {
                lines.append("\nYou MUST invoke at least one tool using the <tool_call> format above.")
            } else if let name = (tcObj["name"] as? String) ?? ((tcObj["function"] as? [String: Any])?["name"] as? String) {
                lines.append("\nYou MUST call the function \"\(name)\" using the <tool_call> format above.")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Formats a historical tool call into Qwen4's native `<tool_call><function=...><parameter=...>` XML markup.
    static func formatNativeToolCall(name: String, arguments: Any) -> String {
        var pairs: [(String, Any)] = []
        if let dict = arguments as? [String: Any] {
            pairs = dict.sorted { $0.key < $1.key }
        } else if let s = arguments as? String, let d = s.data(using: .utf8),
                  let dict = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
            pairs = dict.sorted { $0.key < $1.key }
        }
        var body = "<tool_call>\n<function=\(name)>\n"
        for (k, v) in pairs {
            let valStr: String
            if let s = v as? String {
                valStr = s
            } else if let d = try? JSONSerialization.data(withJSONObject: v),
                      let s = String(data: d, encoding: .utf8) {
                valStr = s
            } else {
                valStr = "\(v)"
            }
            body += "<parameter=\(k)>\n\(valStr)\n</parameter>\n"
        }
        body += "</function>\n</tool_call>"
        return body
    }

    /// Extracts Qwen4 native `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
    /// (with fallback to legacy JSON `<tool_call>{"name":...,"arguments":...}</tool_call>`) from model output.
    static func extractToolCalls(from text: String, idPrefix: String) -> (cleanText: String, calls: [ParsedToolCall]) {
        guard text.contains("<tool_call>") else { return (text, []) }
        var remaining = text
        var calls: [ParsedToolCall] = []
        var idx = 0

        while let openRange = remaining.range(of: "<tool_call>"),
              let closeRange = remaining.range(of: "</tool_call>", range: openRange.upperBound..<remaining.endIndex) {
            let inner = String(remaining[openRange.upperBound..<closeRange.lowerBound])
                .replacingOccurrences(of: "\r\n", with: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)

            var parsedName: String? = nil
            var parsedArgsObj: Any = [String: Any]()

            // 1. Native Qwen4 XML format: <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
            if let fnOpen = inner.range(of: "<function="),
               let fnGt = inner.range(of: ">", range: fnOpen.upperBound..<inner.endIndex) {
                let fnName = String(inner[fnOpen.upperBound..<fnGt.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let bodyEnd = inner.range(of: "</function>", range: fnGt.upperBound..<inner.endIndex)?.lowerBound ?? inner.endIndex
                let body = String(inner[fnGt.upperBound..<bodyEnd])
                var argsDict: [String: Any] = [:]
                var scan = body.startIndex
                while let pOpen = body.range(of: "<parameter=", range: scan..<body.endIndex),
                      let pGt = body.range(of: ">", range: pOpen.upperBound..<body.endIndex),
                      let pClose = body.range(of: "</parameter>", range: pGt.upperBound..<body.endIndex) {
                    let key = String(body[pOpen.upperBound..<pGt.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    var rawVal = String(body[pGt.upperBound..<pClose.lowerBound])
                    if rawVal.hasPrefix("\n") { rawVal.removeFirst() }
                    if rawVal.hasSuffix("\n") { rawVal.removeLast() }
                    // Decode JSON primitive/object/array if valid, else keep string (matches qwen4_detector.py!)
                    if let vd = rawVal.data(using: .utf8),
                       let decoded = try? JSONSerialization.jsonObject(with: vd, options: [.fragmentsAllowed]) {
                        argsDict[key] = decoded
                    } else {
                        argsDict[key] = rawVal
                    }
                    scan = pClose.upperBound
                }
                if !fnName.isEmpty {
                    parsedName = fnName
                    parsedArgsObj = argsDict
                }
            }
            // 2. Fallback: JSON inside <tool_call>{...}</tool_call>
            else if let data = inner.data(using: .utf8),
                    let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                    let name = obj["name"] as? String {
                parsedName = name
                let argsObj = obj["arguments"] ?? obj["input"] ?? [String: Any]()
                if let s = argsObj as? String, let d = s.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: d) {
                    parsedArgsObj = parsed
                } else {
                    parsedArgsObj = argsObj
                }
            }

            if let name = parsedName {
                let argsJSON: String
                if let s = parsedArgsObj as? String {
                    argsJSON = s
                } else if let d = try? JSONSerialization.data(withJSONObject: parsedArgsObj),
                          let s = String(data: d, encoding: .utf8) {
                    argsJSON = s
                } else {
                    argsJSON = "{}"
                }
                calls.append(ParsedToolCall(
                    id: "\(idPrefix)_\(UInt64(Date().timeIntervalSince1970 * 1000))_\(idx)",
                    name: name,
                    argumentsJSON: argsJSON,
                    argumentsObject: parsedArgsObj
                ))
                idx += 1
            }
            remaining.removeSubrange(openRange.lowerBound..<closeRange.upperBound)
        }
        return (remaining.trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    /// Builds a strict JSON / JSON-Schema constraint system instruction for `response_format` or `text.format`.
    static func buildResponseFormatPrompt(format raw: Any?) -> String {
        guard let fmt = raw as? [String: Any], let fType = (fmt["type"] as? String)?.lowercased() else { return "" }
        if fType == "json_object" {
            return "You MUST respond with a single valid JSON object only. Do not include markdown code fences, commentary, or any text outside the JSON object."
        }
        if fType == "json_schema" {
            let js = (fmt["json_schema"] as? [String: Any]) ?? fmt
            let name = (js["name"] as? String) ?? "response"
            var schemaStr = "{}"
            if let schemaObj = js["schema"],
               let d = try? JSONSerialization.data(withJSONObject: schemaObj),
               let s = String(data: d, encoding: .utf8) {
                schemaStr = s
            }
            return "You MUST respond with a single valid JSON value matching the JSON Schema '\(name)' below. Do not include markdown code fences or any text outside the JSON:\n\(schemaStr)"
        }
        return ""
    }
}

/// Incremental `<tool_call>...</tool_call>` streaming detector mirroring `qwen4_detector.py`.
/// Holds back partial `<tool_call>` prefixes so XML tags never leak into streamed text deltas,
/// and yields structured `ParsedToolCall` objects the moment each `</tool_call>` closes.
private final class StreamingToolCallFilter: @unchecked Sendable {
    private let enabled: Bool
    private let idPrefix: String
    private var buffer: String = ""
    private var emittedNormalPos: Int = 0
    private var insideToolZone: Bool = false
    private var emittedCallCount: Int = 0
    private let openTag = "<tool_call>"

    init(enabled: Bool, idPrefix: String) {
        self.enabled = enabled
        self.idPrefix = idPrefix
    }

    private func partialOpenSuffixLen(_ s: String) -> Int {
        let maxLen = min(s.count, openTag.count - 1)
        if maxLen <= 0 { return 0 }
        for sz in stride(from: maxLen, through: 1, by: -1) {
            if openTag.hasPrefix(s.suffix(sz)) { return sz }
        }
        return 0
    }

    func push(_ delta: String) -> (textDelta: String, newCalls: [ParsedToolCall]) {
        guard !delta.isEmpty else { return ("", []) }
        guard enabled else { return (delta, []) }

        buffer += delta
        if !insideToolZone {
            if let openRange = buffer.range(of: openTag) {
                let openOffset = buffer.distance(from: buffer.startIndex, to: openRange.lowerBound)
                var textOut = ""
                if openOffset > emittedNormalPos {
                    let sIdx = buffer.index(buffer.startIndex, offsetBy: emittedNormalPos)
                    textOut = String(buffer[sIdx..<openRange.lowerBound])
                    emittedNormalPos = openOffset
                }
                insideToolZone = true
                let (_, calls) = ToolProtocolHelper.extractToolCalls(from: String(buffer[openRange.lowerBound...]), idPrefix: idPrefix)
                var fresh: [ParsedToolCall] = []
                if calls.count > emittedCallCount {
                    fresh = Array(calls[emittedCallCount...])
                    emittedCallCount = calls.count
                }
                return (textOut, fresh)
            } else {
                let hold = partialOpenSuffixLen(buffer)
                let safeLimit = buffer.count - hold
                if safeLimit > emittedNormalPos {
                    let sIdx = buffer.index(buffer.startIndex, offsetBy: emittedNormalPos)
                    let eIdx = buffer.index(buffer.startIndex, offsetBy: safeLimit)
                    emittedNormalPos = safeLimit
                    return (String(buffer[sIdx..<eIdx]), [])
                }
                return ("", [])
            }
        } else {
            guard let openRange = buffer.range(of: openTag) else { return ("", []) }
            let (_, calls) = ToolProtocolHelper.extractToolCalls(from: String(buffer[openRange.lowerBound...]), idPrefix: idPrefix)
            if calls.count > emittedCallCount {
                let fresh = Array(calls[emittedCallCount...])
                emittedCallCount = calls.count
                return ("", fresh)
            }
            return ("", [])
        }
    }

    func finish() -> (textDelta: String, newCalls: [ParsedToolCall], totalCalls: Int) {
        guard enabled else { return ("", [], 0) }
        if !insideToolZone {
            if emittedNormalPos < buffer.count {
                let sIdx = buffer.index(buffer.startIndex, offsetBy: emittedNormalPos)
                emittedNormalPos = buffer.count
                return (String(buffer[sIdx...]), [], 0)
            }
            return ("", [], 0)
        }
        guard let openRange = buffer.range(of: openTag) else { return ("", [], emittedCallCount) }
        let (_, calls) = ToolProtocolHelper.extractToolCalls(from: String(buffer[openRange.lowerBound...]), idPrefix: idPrefix)
        var fresh: [ParsedToolCall] = []
        if calls.count > emittedCallCount {
            fresh = Array(calls[emittedCallCount...])
            emittedCallCount = calls.count
        }
        return ("", fresh, emittedCallCount)
    }
}

// MARK: - Stored Response & Async Batch State

private struct StoredResponseEntry {
    let id: String
    let payload: [String: Any]
    let conversationHistory: [ChatMessage]
}

private enum BatchProtocolKind {
    case openaiBatch
    case anthropicMessageBatch
}

private final class AsyncBatchJob: @unchecked Sendable {
    let id: String
    let kind: BatchProtocolKind
    let endpoint: String
    let createdAt: Int
    var completedAt: Int? = nil
    var status: String // OpenAI: "in_progress"|"completed"|"failed"|"cancelled"; Anthropic: "in_progress"|"ended"|"canceling"
    var totalCount: Int
    var completedCount: Int = 0
    var failedCount: Int = 0
    var cancelled: Bool = false
    var resultLines: [String] = []
    var batchMetrics: BatchGenerationMetrics? = nil

    init(id: String, kind: BatchProtocolKind, endpoint: String, totalCount: Int) {
        self.id = id
        self.kind = kind
        self.endpoint = endpoint
        self.createdAt = Int(Date().timeIntervalSince1970)
        self.status = "in_progress"
        self.totalCount = totalCount
    }
}

// MARK: - Full Multi-Protocol Local API Server (OpenAI Chat + OpenAI Responses + Anthropic Messages + Batched APIs)

/// Production-grade zero-dependency HTTP/1.1 + SSE inference server built on WinSock2 and
/// backed by the RTX 5090 Blackwell engine + multi-slot continuous batching scheduler.
///
/// Supported Endpoints:
/// - `GET  /health`
/// - `GET  /v1/models`, `GET /v1/models/{id}`
/// - `POST /v1/chat/completions`        (OpenAI Chat Completions, streaming/non-streaming, tools, reasoning, batched `n > 1`)
/// - `POST /v1/responses`               (OpenAI Responses API, streaming SSE events, `previous_response_id`, tools, reasoning)
/// - `GET  /v1/responses/{id}`, `DELETE /v1/responses/{id}`
/// - `POST /v1/responses/batch`         (Synchronous true GPU-batched Responses endpoint with aggregate throughput metrics)
/// - `POST /v1/messages`                (Anthropic Messages API, streaming SSE events, thinking blocks, tools, stop_sequences)
/// - `POST /v1/messages/count_tokens`   (Exact Qwen4 Tiktoken token counter)
/// - `POST /v1/batches`, `GET /v1/batches`, `GET /v1/batches/{id}`, `GET /v1/batches/{id}/results`, `POST /v1/batches/{id}/cancel`
/// - `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{id}`, `GET /v1/messages/batches/{id}/results`, `POST /v1/messages/batches/{id}/cancel`
public final class OpenAIServer: @unchecked Sendable {
    public let host: String
    public let port: UInt16
    public let modelId: String = "Qwen4-35B-A3B-NVFP4"
    private let engine: Qwen4Engine
    private let scheduler: BatchedRequestScheduler
    private var listenSock: Int64 = -1
    private var running = false
    private let acceptQueue = DispatchQueue(label: "qwen.api.accept", qos: .userInitiated)
    private let batchQueue = DispatchQueue(label: "qwen.api.batches", qos: .utility)
    private let lock = NSLock()
    private let storeLock = NSLock()

    // In-memory state for `previous_response_id` chaining and async batch jobs
    private var storedResponses: [String: StoredResponseEntry] = [:]
    private var storedResponseOrder: [String] = []
    private var batchJobs: [String: AsyncBatchJob] = [:]
    private var batchJobOrder: [String] = []
    private var idCounter: UInt64 = 0
    private var totalRequestsServed: UInt64 = 0
    private let serverStartTime: Date = Date()

    public var defaultConfig: GenerationConfig = .recommendedThinking()

    public init(engine: Qwen4Engine, host: String = "127.0.0.1", port: UInt16 = 8080) {
        self.engine = engine
        self.scheduler = BatchedRequestScheduler(engine: engine, coalesceWindowMs: 4)
        self.host = host
        self.port = port
    }

    public var isRunning: Bool {
        lock.lock(); defer { lock.unlock() }
        return running
    }

    private func nextUniqueId(prefix: String) -> String {
        storeLock.lock()
        idCounter &+= 1
        let seq = idCounter
        storeLock.unlock()
        let ts = UInt64(Date().timeIntervalSince1970 * 1000)
        return "\(prefix)_\(ts)_\(seq)"
    }

    public func start() throws {
        lock.lock()
        if running { lock.unlock(); return }
        _ = qwen_net_init()
        let sock = host.withCString { qwen_net_listen($0, port) }
        if sock < 0 {
            lock.unlock()
            throw NSError(domain: "APIServer", code: Int(sock), userInfo: [NSLocalizedDescriptionKey: "Failed to bind \(host):\(port)"])
        }
        listenSock = sock
        running = true
        lock.unlock()

        acceptQueue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    public func stop() {
        lock.lock()
        running = false
        let s = listenSock
        listenSock = -1
        lock.unlock()
        if s >= 0 { qwen_net_close(s) }
    }

    private func acceptLoop() {
        while isRunning {
            let client = qwen_net_accept(listenSock)
            if client < 0 { break }
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.handleClient(client)
                qwen_net_close(client)
            }
        }
    }

    // MARK: - HTTP/1.1 Parsing (Content-Length & Chunked Transfer-Encoding)

    private struct HTTPRequest {
        let method: String
        let path: String
        let headers: [String: String]
        let body: Data
    }

    private func readHTTPRequest(_ sock: Int64) -> HTTPRequest? {
        var raw = Data()
        var buf = [UInt8](repeating: 0, count: 65536)
        var headerEnd: Int? = nil
        var contentLen = 0
        var isChunked = false
        var headers: [String: String] = [:]

        while true {
            let n = buf.withUnsafeMutableBufferPointer { qwen_net_recv(sock, $0.baseAddress!, Int32($0.count)) }
            if n <= 0 { break }
            raw.append(contentsOf: buf[0..<Int(n)])
            if headerEnd == nil, let range = raw.range(of: Data("\r\n\r\n".utf8)) {
                headerEnd = range.upperBound
                let hdrStr = String(decoding: raw[0..<range.lowerBound], as: UTF8.self)
                let lines = hdrStr.split(separator: "\r\n")
                for line in lines.dropFirst() {
                    if let colon = line.firstIndex(of: ":") {
                        let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                        let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                        headers[k] = v
                    }
                }
                if let cl = headers["content-length"], let v = Int(cl) {
                    contentLen = max(0, v)
                }
                if let te = headers["transfer-encoding"], te.lowercased().contains("chunked") {
                    isChunked = true
                }
            }
            if let he = headerEnd {
                if isChunked {
                    if raw[he...].range(of: Data("0\r\n\r\n".utf8)) != nil { break }
                } else if raw.count >= he + contentLen {
                    break
                }
            }
        }

        guard let he = headerEnd else { return nil }
        let hdrStr = String(decoding: raw[0..<he], as: UTF8.self)
        let firstLine = hdrStr.split(separator: "\r\n").first ?? ""
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else { return nil }

        let method = String(parts[0]).uppercased()
        var rawPath = String(parts[1])
        if let qIdx = rawPath.firstIndex(of: "?") {
            rawPath = String(rawPath[..<qIdx])
        }
        while rawPath.count > 1 && rawPath.hasSuffix("/") {
            rawPath.removeLast()
        }

        let bodyData: Data
        if isChunked {
            bodyData = decodeChunkedBody(Data(raw[he...]))
        } else {
            let end = min(raw.count, he + contentLen)
            bodyData = Data(raw[he..<end])
        }
        return HTTPRequest(method: method, path: rawPath, headers: headers, body: bodyData)
    }

    private func decodeChunkedBody(_ data: Data) -> Data {
        var out = Data()
        var pos = data.startIndex
        let crlf = Data("\r\n".utf8)
        while pos < data.endIndex {
            guard let lineEnd = data.range(of: crlf, in: pos..<data.endIndex) else { break }
            let sizeStr = String(decoding: data[pos..<lineEnd.lowerBound], as: UTF8.self)
                .split(separator: ";").first.map(String.init)?.trimmingCharacters(in: .whitespaces) ?? "0"
            guard let chunkSize = Int(sizeStr, radix: 16), chunkSize > 0 else { break }
            let chunkStart = lineEnd.upperBound
            let chunkEnd = min(data.endIndex, chunkStart + chunkSize)
            out.append(data[chunkStart..<chunkEnd])
            pos = min(data.endIndex, chunkEnd + 2)
        }
        return out
    }

    // MARK: - Router

    private func handleClient(_ sock: Int64) {
        guard let req = readHTTPRequest(sock) else { return }

        if req.method == "OPTIONS" {
            sendResponse(sock, status: "204 No Content", contentType: "text/plain", body: Data())
            return
        }

        let path = req.path
        let isAnthropicPath = path.hasPrefix("/v1/messages")
        storeLock.lock()
        totalRequestsServed &+= 1
        storeLock.unlock()

        // Health, Metrics & Models
        if req.method == "GET" && (path == "/health" || path == "/v1/health") {
            let pc = engine.snapshotPrefixCacheStats()
            let obj: [String: Any] = [
                "status": "ok",
                "model": modelId,
                "dflash2": engine.dflash != nil,
                "max_batch_slots": engine.maxBatchSlots,
                "vram_gib": round(engine.vramBreakdown.totalEngineGiB * 100) / 100,
                "prefix_cache": [
                    "enabled": engine.enablePrefixCache,
                    "entries": pc.entryCount,
                    "max_entries": pc.maxEntries,
                    "hits": pc.hits,
                    "misses": pc.misses,
                    "cached_tokens_reused": pc.totalCachedTokensReused,
                ],
                "endpoints": [
                    "/v1/chat/completions",
                    "/v1/responses",
                    "/v1/responses/batch",
                    "/v1/messages",
                    "/v1/messages/count_tokens",
                    "/v1/batches",
                    "/v1/messages/batches",
                    "/v1/models",
                    "/metrics",
                ],
            ]
            sendJSON(sock, status: "200 OK", object: obj)
            return
        }

        if req.method == "GET" && (path == "/metrics" || path == "/v1/metrics") {
            handleMetrics(sock, headers: req.headers)
            return
        }

        if req.method == "GET" && path == "/v1/models" {
            let now = Int(Date().timeIntervalSince1970)
            let obj: [String: Any] = [
                "object": "list",
                "data": [
                    ["id": modelId, "object": "model", "created": now, "owned_by": "local-swift-blackwell"],
                    ["id": "qwen4-35b-a3b", "object": "model", "created": now, "owned_by": "local-swift-blackwell"],
                ],
            ]
            sendJSON(sock, status: "200 OK", object: obj)
            return
        }

        if req.method == "GET" && path.hasPrefix("/v1/models/") {
            let requested = String(path.dropFirst("/v1/models/".count))
            let obj: [String: Any] = [
                "id": requested.isEmpty ? modelId : requested,
                "object": "model",
                "created": Int(Date().timeIntervalSince1970),
                "owned_by": "local-swift-blackwell",
            ]
            sendJSON(sock, status: "200 OK", object: obj)
            return
        }

        // OpenAI Chat Completions
        if req.method == "POST" && path == "/v1/chat/completions" {
            handleOpenAIChatCompletions(sock, body: req.body)
            return
        }

        // OpenAI Responses API & Batched Responses
        if req.method == "POST" && path == "/v1/responses/batch" {
            handleBatchedResponses(sock, body: req.body)
            return
        }
        if req.method == "POST" && path == "/v1/responses" {
            handleOpenAIResponses(sock, body: req.body)
            return
        }
        if path.hasPrefix("/v1/responses/") {
            let respId = String(path.dropFirst("/v1/responses/".count))
            if req.method == "GET" {
                handleGetResponse(sock, id: respId)
                return
            } else if req.method == "DELETE" {
                handleDeleteResponse(sock, id: respId)
                return
            }
        }

        // Anthropic Messages API & Token Counter & Message Batches
        if req.method == "POST" && path == "/v1/messages/count_tokens" {
            handleAnthropicCountTokens(sock, body: req.body)
            return
        }
        if path == "/v1/messages/batches" {
            if req.method == "POST" {
                handleCreateAnthropicBatch(sock, body: req.body)
                return
            } else if req.method == "GET" {
                handleListBatches(sock, kind: .anthropicMessageBatch)
                return
            }
        }
        if path.hasPrefix("/v1/messages/batches/") {
            let tail = String(path.dropFirst("/v1/messages/batches/".count))
            if tail.hasSuffix("/results") && req.method == "GET" {
                let id = String(tail.dropLast("/results".count))
                handleGetBatchResults(sock, id: id, kind: .anthropicMessageBatch)
                return
            } else if tail.hasSuffix("/cancel") && req.method == "POST" {
                let id = String(tail.dropLast("/cancel".count))
                handleCancelBatch(sock, id: id, kind: .anthropicMessageBatch)
                return
            } else if req.method == "GET" {
                handleGetBatch(sock, id: tail, kind: .anthropicMessageBatch)
                return
            }
        }
        if req.method == "POST" && path == "/v1/messages" {
            handleAnthropicMessages(sock, body: req.body)
            return
        }

        // OpenAI Batches API
        if path == "/v1/batches" {
            if req.method == "POST" {
                handleCreateOpenAIBatch(sock, body: req.body)
                return
            } else if req.method == "GET" {
                handleListBatches(sock, kind: .openaiBatch)
                return
            }
        }
        if path.hasPrefix("/v1/batches/") {
            let tail = String(path.dropFirst("/v1/batches/".count))
            if tail.hasSuffix("/results") && req.method == "GET" {
                let id = String(tail.dropLast("/results".count))
                handleGetBatchResults(sock, id: id, kind: .openaiBatch)
                return
            } else if tail.hasSuffix("/cancel") && req.method == "POST" {
                let id = String(tail.dropLast("/cancel".count))
                handleCancelBatch(sock, id: id, kind: .openaiBatch)
                return
            } else if req.method == "GET" {
                handleGetBatch(sock, id: tail, kind: .openaiBatch)
                return
            }
        }

        sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Unknown endpoint: \(req.method) \(path)", anthropic: isAnthropicPath)
    }

    // MARK: - Shared Message / Config Extraction Helpers

    private static func extractTextFromContent(_ raw: Any?) -> String {
        if let s = raw as? String { return s }
        guard let blocks = raw as? [[String: Any]] else { return "" }
        var parts: [String] = []
        for b in blocks {
            let t = (b["type"] as? String ?? "").lowercased()
            if t == "text" || t == "input_text" || t == "output_text" || t == "summary_text" {
                if let s = b["text"] as? String { parts.append(s) }
            } else if t == "tool_result" {
                let bodyText = extractTextFromContent(b["content"])
                parts.append(bodyText)
            } else if t == "tool_use" {
                let name = b["name"] as? String ?? ""
                let input = b["input"] ?? [String: Any]()
                parts.append(ToolProtocolHelper.formatNativeToolCall(name: name, arguments: input))
            }
        }
        return parts.joined(separator: "\n")
    }

    private static func extractThinkingFromContent(_ raw: Any?) -> String? {
        guard let blocks = raw as? [[String: Any]] else { return nil }
        let parts = blocks.compactMap { b -> String? in
            if (b["type"] as? String) == "thinking" { return b["thinking"] as? String }
            return nil
        }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    private static func jsonEscapeString(_ s: String) -> String {
        if let d = try? JSONSerialization.data(withJSONObject: [s]),
           let arr = String(data: d, encoding: .utf8),
           arr.count >= 2 {
            return String(arr.dropFirst().dropLast())
        }
        return "\"\""
    }

    private static func parseStopSequences(_ raw: Any?) -> [String] {
        if let s = raw as? String, !s.isEmpty { return [s] }
        if let arr = raw as? [String] { return arr.filter { !$0.isEmpty } }
        return []
    }

    private static func mapReasoningEffort(_ raw: String?) -> ReasoningEffort? {
        guard let s = raw?.lowercased() else { return nil }
        switch s {
        case "off", "none", "disabled": return .off
        case "low", "minimal": return .low
        case "medium", "high", "enabled", "adaptive": return .high
        case "xhigh", "max": return .xhigh
        default: return ReasoningEffort(rawValue: s)
        }
    }

    private func parseOpenAIMessages(_ rawMsgs: [[String: Any]], tools: [[String: Any]], toolChoice: Any?) -> [ChatMessage] {
        var msgs: [ChatMessage] = []
        let toolSys = ToolProtocolHelper.buildToolSystemPrompt(tools: tools, toolChoice: toolChoice)
        var injectedTools = false

        for m in rawMsgs {
            var role = (m["role"] as? String ?? "user").lowercased()
            if role == "developer" { role = "system" }
            var content = Self.extractTextFromContent(m["content"])
            let reasoning = (m["reasoning_content"] as? String) ?? (m["reasoning"] as? String)

            if role == "assistant", let tcArr = m["tool_calls"] as? [[String: Any]], !tcArr.isEmpty {
                var tcBlocks: [String] = []
                for tc in tcArr {
                    if let fn = tc["function"] as? [String: Any], let name = fn["name"] as? String {
                        tcBlocks.append(ToolProtocolHelper.formatNativeToolCall(name: name, arguments: fn["arguments"] ?? [:]))
                    }
                }
                if !tcBlocks.isEmpty {
                    content = content.isEmpty ? tcBlocks.joined(separator: "\n") : (content + "\n" + tcBlocks.joined(separator: "\n"))
                }
            }

            if role == "system" && !toolSys.isEmpty && !injectedTools {
                content = content.isEmpty ? toolSys : (content + "\n\n" + toolSys)
                injectedTools = true
            }
            msgs.append(ChatMessage(role: role, content: content, reasoningContent: reasoning))
        }

        if !toolSys.isEmpty && !injectedTools {
            msgs.insert(ChatMessage(role: "system", content: toolSys), at: 0)
        }
        return msgs
    }

    private func parseOpenAIGenConfig(_ obj: [String: Any]) -> GenerationConfig {
        var cfg = defaultConfig
        if let maxT = (obj["max_completion_tokens"] as? Int) ?? (obj["max_tokens"] as? Int) ?? (obj["max_output_tokens"] as? Int) {
            cfg.maxNewTokens = max(1, maxT)
        }
        if let temp = obj["temperature"] as? Double { cfg.temperature = Float(temp) }
        if let tp = obj["top_p"] as? Double { cfg.topP = Float(tp) }
        if let tk = obj["top_k"] as? Int { cfg.topK = tk }
        if let pp = obj["presence_penalty"] as? Double { cfg.presencePenalty = Float(pp) }
        if let seed = obj["seed"] as? Int { cfg.seed = UInt64(bitPattern: Int64(seed)) }
        if let stops = obj["stop"] { cfg.stopSequences = Self.parseStopSequences(stops) }
        if let re = Self.mapReasoningEffort(obj["reasoning_effort"] as? String) { cfg.reasoningEffort = re }
        if let rObj = obj["reasoning"] as? [String: Any],
           let re = Self.mapReasoningEffort(rObj["effort"] as? String) {
            cfg.reasoningEffort = re
        }
        if let ct = obj["chat_template_kwargs"] as? [String: Any] {
            if let re = Self.mapReasoningEffort(ct["reasoning_effort"] as? String) { cfg.reasoningEffort = re }
            if let pt = ct["preserve_thinking"] as? Bool { cfg.preserveThinking = pt }
        }
        return cfg
    }

    private func parseAnthropicRequest(_ obj: [String: Any]) -> (messages: [ChatMessage], config: GenerationConfig, tools: [[String: Any]])? {
        guard let rawMsgs = obj["messages"] as? [[String: Any]] else { return nil }
        let tools = (obj["tools"] as? [[String: Any]]) ?? []
        let toolChoice = obj["tool_choice"]
        let toolSys = ToolProtocolHelper.buildToolSystemPrompt(tools: tools, toolChoice: toolChoice)

        var msgs: [ChatMessage] = []
        var sysText = Self.extractTextFromContent(obj["system"])
        if !toolSys.isEmpty {
            sysText = sysText.isEmpty ? toolSys : (sysText + "\n\n" + toolSys)
        }
        if !sysText.isEmpty {
            msgs.append(ChatMessage(role: "system", content: sysText))
        }

        for m in rawMsgs {
            let role = (m["role"] as? String ?? "user").lowercased()
            let content = Self.extractTextFromContent(m["content"])
            let thinking = Self.extractThinkingFromContent(m["content"])
            msgs.append(ChatMessage(role: role, content: content, reasoningContent: thinking))
        }

        var cfg = defaultConfig
        cfg.reasoningEffort = .off // Anthropic defaults to non-thinking unless `thinking` is enabled!
        if let maxT = obj["max_tokens"] as? Int { cfg.maxNewTokens = max(1, maxT) }
        if let temp = obj["temperature"] as? Double { cfg.temperature = Float(temp) }
        if let tp = obj["top_p"] as? Double { cfg.topP = Float(tp) }
        if let tk = obj["top_k"] as? Int { cfg.topK = tk }
        if let stops = obj["stop_sequences"] { cfg.stopSequences = Self.parseStopSequences(stops) }
        if let thinking = obj["thinking"] as? [String: Any] {
            let tType = (thinking["type"] as? String ?? "disabled").lowercased()
            if tType == "enabled" || tType == "adaptive" {
                let budget = thinking["budget_tokens"] as? Int ?? 4096
                cfg.reasoningEffort = budget <= 1024 ? .low : (budget >= 16_384 ? .xhigh : .high)
            } else {
                cfg.reasoningEffort = .off
            }
        }
        return (msgs, cfg, tools)
    }

    private func parseResponsesRequest(_ obj: [String: Any]) -> (messages: [ChatMessage], config: GenerationConfig, tools: [[String: Any]], prevId: String?)? {
        let tools = (obj["tools"] as? [[String: Any]]) ?? []
        let toolChoice = obj["tool_choice"]
        let toolSys = ToolProtocolHelper.buildToolSystemPrompt(tools: tools, toolChoice: toolChoice)
        let instructions = obj["instructions"] as? String ?? ""
        let prevId = obj["previous_response_id"] as? String

        var msgs: [ChatMessage] = []
        if let pid = prevId {
            storeLock.lock()
            let prev = storedResponses[pid]
            storeLock.unlock()
            if let prev {
                msgs.append(contentsOf: prev.conversationHistory)
            }
        }

        var sysCombined = instructions
        if !toolSys.isEmpty {
            sysCombined = sysCombined.isEmpty ? toolSys : (sysCombined + "\n\n" + toolSys)
        }
        let textFmtSys = ToolProtocolHelper.buildResponseFormatPrompt(format: (obj["text"] as? [String: Any])?["format"] ?? obj["response_format"])
        if !textFmtSys.isEmpty {
            sysCombined = sysCombined.isEmpty ? textFmtSys : (sysCombined + "\n\n" + textFmtSys)
        }
        if !sysCombined.isEmpty {
            if msgs.first?.role == "system" {
                msgs[0] = ChatMessage(role: "system", content: sysCombined)
            } else {
                msgs.insert(ChatMessage(role: "system", content: sysCombined), at: 0)
            }
        }

        if let inputStr = obj["input"] as? String {
            msgs.append(ChatMessage(role: "user", content: inputStr))
        } else if let inputArr = obj["input"] as? [[String: Any]] {
            for item in inputArr {
                let itemType = (item["type"] as? String ?? "").lowercased()
                if itemType == "function_call_output" {
                    let output = item["output"] as? String ?? ""
                    msgs.append(ChatMessage(role: "tool", content: output))
                } else if itemType == "function_call" {
                    let name = item["name"] as? String ?? ""
                    let args = item["arguments"] ?? "{}"
                    msgs.append(ChatMessage(role: "assistant", content: ToolProtocolHelper.formatNativeToolCall(name: name, arguments: args)))
                } else {
                    var role = (item["role"] as? String ?? "user").lowercased()
                    if role == "developer" { role = "system" }
                    let text = Self.extractTextFromContent(item["content"])
                    msgs.append(ChatMessage(role: role, content: text))
                }
            }
        } else if let rawMsgs = obj["messages"] as? [[String: Any]] {
            // Convenience fallback if caller passed `messages` to `/v1/responses/batch`
            msgs = parseOpenAIMessages(rawMsgs, tools: tools, toolChoice: toolChoice)
        } else {
            return nil
        }

        let cfg = parseOpenAIGenConfig(obj)
        return (msgs, cfg, tools, prevId)
    }

    // MARK: - 1. OpenAI Chat Completions (`POST /v1/chat/completions`)

    private func buildOpenAIChatResponse(
        reqId: String,
        model: String,
        results: [BatchGenerationResult],
        hasTools: Bool
    ) -> [String: Any] {
        var choices: [[String: Any]] = []
        var promptToks = 0
        var compToks = 0

        for (i, res) in results.enumerated() {
            promptToks = max(promptToks, res.metrics.promptTokens)
            compToks += res.metrics.generatedTokens

            var answerText = res.answer
            var toolCallsPayload: [[String: Any]] = []
            if hasTools {
                let (clean, calls) = ToolProtocolHelper.extractToolCalls(from: res.answer, idPrefix: "call")
                if !calls.isEmpty {
                    answerText = clean
                    toolCallsPayload = calls.map { c in
                        [
                            "id": c.id,
                            "type": "function",
                            "function": ["name": c.name, "arguments": c.argumentsJSON],
                        ]
                    }
                }
            }

            let msgContent: Any = (toolCallsPayload.isEmpty || !answerText.isEmpty) ? answerText : NSNull()
            var msg: [String: Any] = [
                "role": "assistant",
                "content": msgContent,
            ]
            if !res.reasoning.isEmpty {
                msg["reasoning_content"] = res.reasoning
            }
            if !toolCallsPayload.isEmpty {
                msg["tool_calls"] = toolCallsPayload
            }
            let finishReason: String
            if !toolCallsPayload.isEmpty {
                finishReason = "tool_calls"
            } else if res.metrics.stopReason == "length" {
                finishReason = "length"
            } else {
                finishReason = "stop"
            }
            choices.append([
                "index": i,
                "message": msg,
                "logprobs": NSNull(),
                "finish_reason": finishReason,
            ])
        }

        let cachedToks = results.first?.metrics.cachedPromptTokens ?? 0
        return [
            "id": reqId,
            "object": "chat.completion",
            "created": Int(Date().timeIntervalSince1970),
            "model": model,
            "choices": choices,
            "usage": [
                "prompt_tokens": promptToks,
                "completion_tokens": compToks,
                "total_tokens": promptToks + compToks,
                "prompt_tokens_details": [
                    "cached_tokens": cachedToks,
                ],
            ],
        ]
    }

    private func handleOpenAIChatCompletions(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let rawMsgs = obj["messages"] as? [[String: Any]] else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing or invalid 'messages' array", anthropic: false)
            return
        }

        let tools = (obj["tools"] as? [[String: Any]]) ?? []
        let toolChoice = obj["tool_choice"]
        var msgs = parseOpenAIMessages(rawMsgs, tools: tools, toolChoice: toolChoice)
        let fmtSys = ToolProtocolHelper.buildResponseFormatPrompt(format: obj["response_format"])
        if !fmtSys.isEmpty {
            if let idx = msgs.firstIndex(where: { $0.role == "system" }) {
                msgs[idx].content = msgs[idx].content.isEmpty ? fmtSys : (msgs[idx].content + "\n\n" + fmtSys)
            } else {
                msgs.insert(ChatMessage(role: "system", content: fmtSys), at: 0)
            }
        }
        let cfg = parseOpenAIGenConfig(obj)
        let reqModel = obj["model"] as? String ?? modelId
        let stream = obj["stream"] as? Bool ?? false
        let includeUsage = ((obj["stream_options"] as? [String: Any])?["include_usage"] as? Bool) ?? false
        let nChoices = max(1, min(engine.maxBatchSlots, (obj["n"] as? Int) ?? 1))
        let reqId = nextUniqueId(prefix: "chatcmpl")
        let created = Int(Date().timeIntervalSince1970)
        let hasTools = !tools.isEmpty

        if stream && nChoices == 1 {
            startSSE(sock)
            sendSSEData(sock, object: [
                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                "choices": [["index": 0, "delta": ["role": "assistant", "content": ""], "finish_reason": NSNull()]],
            ])
            final class ChatStreamState: @unchecked Sendable {
                let lock = NSLock()
                let filter: StreamingToolCallFilter
                var toolCallIdx = 0
                init(hasTools: Bool) { self.filter = StreamingToolCallFilter(enabled: hasTools, idPrefix: "call") }
            }
            let st = ChatStreamState(hasTools: hasTools)

            do {
                let jobReq = BatchGenerationRequest(id: reqId, messages: msgs, config: cfg)
                let res = try scheduler.submit(request: jobReq) { [self] ev in
                    st.lock.lock()
                    defer { st.lock.unlock() }
                    if !ev.reasoningDelta.isEmpty {
                        self.sendSSEData(sock, object: [
                            "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                            "choices": [["index": 0, "delta": ["reasoning_content": ev.reasoningDelta], "finish_reason": NSNull()]],
                        ])
                    }
                    if !ev.answerDelta.isEmpty {
                        let (textD, calls) = st.filter.push(ev.answerDelta)
                        if !textD.isEmpty {
                            self.sendSSEData(sock, object: [
                                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                                "choices": [["index": 0, "delta": ["content": textD], "finish_reason": NSNull()]],
                            ])
                        }
                        for c in calls {
                            let idx = st.toolCallIdx
                            st.toolCallIdx += 1
                            self.sendSSEData(sock, object: [
                                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                                "choices": [[
                                    "index": 0,
                                    "delta": ["tool_calls": [[
                                        "index": idx, "id": c.id, "type": "function",
                                        "function": ["name": c.name, "arguments": c.argumentsJSON],
                                    ]]],
                                    "finish_reason": NSNull(),
                                ]],
                            ])
                        }
                    }
                }
                let (remText, remCalls, totalCalls) = st.filter.finish()
                if !remText.isEmpty {
                    sendSSEData(sock, object: [
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                        "choices": [["index": 0, "delta": ["content": remText], "finish_reason": NSNull()]],
                    ])
                }
                for c in remCalls {
                    let idx = st.toolCallIdx
                    st.toolCallIdx += 1
                    sendSSEData(sock, object: [
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                        "choices": [[
                            "index": 0,
                            "delta": ["tool_calls": [[
                                "index": idx, "id": c.id, "type": "function",
                                "function": ["name": c.name, "arguments": c.argumentsJSON],
                            ]]],
                            "finish_reason": NSNull(),
                        ]],
                    ])
                }
                let finishReason = totalCalls > 0 ? "tool_calls" : (res.metrics.stopReason == "length" ? "length" : "stop")
                sendSSEData(sock, object: [
                    "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                    "choices": [["index": 0, "delta": [String: Any](), "finish_reason": finishReason]],
                ])
                if includeUsage {
                    sendSSEData(sock, object: [
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                        "choices": [],
                        "usage": [
                            "prompt_tokens": res.metrics.promptTokens,
                            "completion_tokens": res.metrics.generatedTokens,
                            "total_tokens": res.metrics.promptTokens + res.metrics.generatedTokens,
                            "prompt_tokens_details": [
                                "cached_tokens": res.metrics.cachedPromptTokens,
                            ],
                        ],
                    ])
                }
                sendRaw(sock, Data("data: [DONE]\n\n".utf8))
            } catch {
                sendSSEData(sock, object: ["error": ["message": "\(error)", "type": "server_error"]])
                sendRaw(sock, Data("data: [DONE]\n\n".utf8))
            }
            return
        }

        do {
            let results: [BatchGenerationResult]
            if nChoices > 1 {
                var batchReqs: [BatchGenerationRequest] = []
                for i in 0..<nChoices {
                    var c = cfg
                    c.seed = cfg.seed &+ UInt64(i * 997)
                    if c.temperature <= 1e-5 { c.temperature = 0.7 }
                    batchReqs.append(BatchGenerationRequest(id: "\(reqId)_\(i)", messages: msgs, config: c))
                }
                let (rs, _) = try scheduler.executeExplicitBatch(requests: batchReqs)
                results = rs
            } else {
                let jobReq = BatchGenerationRequest(id: reqId, messages: msgs, config: cfg)
                results = [try scheduler.submit(request: jobReq) { _ in }]
            }

            let resp = buildOpenAIChatResponse(reqId: reqId, model: reqModel, results: results, hasTools: !tools.isEmpty)
            sendJSON(sock, status: "200 OK", object: resp)
        } catch {
            sendError(sock, status: "500 Internal Server Error", type: "server_error", message: "\(error)", anthropic: false)
        }
    }

    // MARK: - 2. OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`)

    private func buildOpenAIResponseObject(
        respId: String,
        model: String,
        createdAt: Int,
        prevId: String?,
        instructions: String?,
        metadata: [String: Any],
        res: BatchGenerationResult,
        hasTools: Bool
    ) -> [String: Any] {
        var answerText = res.answer
        var toolCalls: [ParsedToolCall] = []
        if hasTools {
            let (clean, calls) = ToolProtocolHelper.extractToolCalls(from: res.answer, idPrefix: "fc")
            if !calls.isEmpty {
                answerText = clean
                toolCalls = calls
            }
        }

        var outputItems: [[String: Any]] = []
        if !res.reasoning.isEmpty {
            outputItems.append([
                "id": "rs_\(respId)",
                "type": "reasoning",
                "status": "completed",
                "summary": [["type": "summary_text", "text": res.reasoning]],
            ])
        }
        if !answerText.isEmpty || toolCalls.isEmpty {
            outputItems.append([
                "id": "msg_\(respId)",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [[
                    "type": "output_text",
                    "text": answerText,
                    "annotations": [],
                ]],
            ])
        }
        for tc in toolCalls {
            outputItems.append([
                "id": tc.id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.argumentsJSON,
            ])
        }

        let status = res.metrics.stopReason == "length" ? "incomplete" : "completed"
        var out: [String: Any] = [
            "id": respId,
            "object": "response",
            "created_at": createdAt,
            "status": status,
            "error": NSNull(),
            "incomplete_details": status == "incomplete" ? ["reason": "max_output_tokens"] : NSNull(),
            "instructions": instructions.map { $0 as Any } ?? NSNull(),
            "model": model,
            "output": outputItems,
            "output_text": answerText,
            "previous_response_id": prevId.map { $0 as Any } ?? NSNull(),
            "metadata": metadata,
            "usage": [
                "input_tokens": res.metrics.promptTokens,
                "input_tokens_details": [
                    "cached_tokens": res.metrics.cachedPromptTokens,
                ],
                "output_tokens": res.metrics.generatedTokens,
                "total_tokens": res.metrics.promptTokens + res.metrics.generatedTokens,
                "output_tokens_details": [
                    "reasoning_tokens": res.reasoning.isEmpty ? 0 : max(1, res.reasoning.count / 4),
                ],
            ],
        ]
        if res.metrics.usedDFlash2 {
            out["qwen_engine_metrics"] = [
                "decode_tok_per_sec": round(res.metrics.decodeTokPerSec * 10) / 10,
                "dflash2_al": round(res.metrics.acceptanceLength * 100) / 100,
                "dflash2_model_drafts": res.metrics.decodeWork.modelDrafts,
                "prompt_lookup_steps": res.metrics.decodeWork.lookupSteps,
                "prompt_lookup_proposed": res.metrics.decodeWork.lookupProposals,
                "target_only_steps": res.metrics.decodeWork.targetOnlySteps,
                "prompt_lookup_accepted": res.metrics.decodeWork.acceptedFromLookup,
                "ttft_ms": round(res.metrics.ttftMs * 10) / 10,
            ]
        }
        return out
    }

    private func storeResponseIfNeeded(
        store: Bool,
        respId: String,
        payload: [String: Any],
        inputMsgs: [ChatMessage],
        res: BatchGenerationResult
    ) {
        guard store else { return }
        var history = inputMsgs
        history.append(ChatMessage(role: "assistant", content: res.answer, reasoningContent: res.reasoning.isEmpty ? nil : res.reasoning))
        storeLock.lock()
        storedResponses[respId] = StoredResponseEntry(id: respId, payload: payload, conversationHistory: history)
        storedResponseOrder.append(respId)
        if storedResponseOrder.count > 256 {
            let old = storedResponseOrder.removeFirst()
            storedResponses.removeValue(forKey: old)
        }
        storeLock.unlock()
    }

    private func handleOpenAIResponses(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let parsed = parseResponsesRequest(obj) else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing or invalid 'input' for /v1/responses", anthropic: false)
            return
        }

        let reqModel = obj["model"] as? String ?? modelId
        let stream = obj["stream"] as? Bool ?? false
        let store = obj["store"] as? Bool ?? true
        let instructions = obj["instructions"] as? String
        let metadata = (obj["metadata"] as? [String: Any]) ?? [:]
        let respId = nextUniqueId(prefix: "resp")
        let createdAt = Int(Date().timeIntervalSince1970)

        if stream {
            startSSE(sock)
            let hasTools = !parsed.tools.isEmpty
            final class ResponsesStreamState: @unchecked Sendable {
                let lock = NSLock()
                let server: OpenAIServer
                let sock: Int64
                let reasoningItemId: String
                let msgItemId: String
                let filter: StreamingToolCallFilter
                var seqNum = 0
                var reasoningOpened = false
                var reasoningClosed = false
                var msgOpened = false
                var msgClosed = false
                var nextOutIdx = 0
                var reasoningOutIdx = 0
                var msgOutIdx = 0
                var accReasoning = ""
                var accText = ""
                var emittedCalls = 0

                init(server: OpenAIServer, sock: Int64, respId: String, hasTools: Bool) {
                    self.server = server
                    self.sock = sock
                    self.reasoningItemId = "rs_\(respId)"
                    self.msgItemId = "msg_\(respId)"
                    self.filter = StreamingToolCallFilter(enabled: hasTools, idPrefix: "fc")
                }

                func sendEvent(_ name: String, _ payload: [String: Any]) {
                    var p = payload
                    p["type"] = name
                    p["sequence_number"] = seqNum
                    seqNum += 1
                    server.sendNamedSSE(sock, event: name, object: p)
                }

                func closeReasoningIfNeeded() {
                    if reasoningOpened && !reasoningClosed {
                        reasoningClosed = true
                        sendEvent("response.reasoning_summary_text.done", [
                            "item_id": reasoningItemId, "output_index": reasoningOutIdx, "summary_index": 0, "text": accReasoning,
                        ])
                        sendEvent("response.reasoning_summary_part.done", [
                            "item_id": reasoningItemId, "output_index": reasoningOutIdx, "summary_index": 0,
                            "part": ["type": "summary_text", "text": accReasoning],
                        ])
                        sendEvent("response.output_item.done", [
                            "output_index": reasoningOutIdx,
                            "item": ["id": reasoningItemId, "type": "reasoning", "status": "completed", "summary": [["type": "summary_text", "text": accReasoning]]],
                        ])
                    }
                }

                func closeMessageIfNeeded() {
                    if msgOpened && !msgClosed {
                        msgClosed = true
                        sendEvent("response.output_text.done", [
                            "item_id": msgItemId, "output_index": msgOutIdx, "content_index": 0, "text": accText,
                        ])
                        sendEvent("response.content_part.done", [
                            "item_id": msgItemId, "output_index": msgOutIdx, "content_index": 0,
                            "part": ["type": "output_text", "text": accText, "annotations": []],
                        ])
                        sendEvent("response.output_item.done", [
                            "output_index": msgOutIdx,
                            "item": ["id": msgItemId, "type": "message", "status": "completed", "role": "assistant", "content": [["type": "output_text", "text": accText, "annotations": []]]],
                        ])
                    }
                }

                func emitTextDelta(_ textD: String) {
                    guard !textD.isEmpty else { return }
                    closeReasoningIfNeeded()
                    if !msgOpened {
                        msgOpened = true
                        msgOutIdx = nextOutIdx
                        nextOutIdx += 1
                        sendEvent("response.output_item.added", [
                            "output_index": msgOutIdx,
                            "item": ["id": msgItemId, "type": "message", "status": "in_progress", "role": "assistant", "content": []],
                        ])
                        sendEvent("response.content_part.added", [
                            "item_id": msgItemId, "output_index": msgOutIdx, "content_index": 0,
                            "part": ["type": "output_text", "text": "", "annotations": []],
                        ])
                    }
                    accText += textD
                    sendEvent("response.output_text.delta", [
                        "item_id": msgItemId, "output_index": msgOutIdx, "content_index": 0,
                        "delta": textD,
                    ])
                }

                func emitFunctionCall(_ c: ParsedToolCall) {
                    closeReasoningIfNeeded()
                    closeMessageIfNeeded()
                    let fcIdx = nextOutIdx
                    nextOutIdx += 1
                    emittedCalls += 1
                    sendEvent("response.output_item.added", [
                        "output_index": fcIdx,
                        "item": ["id": c.id, "type": "function_call", "status": "in_progress", "call_id": c.id, "name": c.name, "arguments": ""],
                    ])
                    sendEvent("response.function_call_arguments.delta", [
                        "item_id": c.id, "output_index": fcIdx, "delta": c.argumentsJSON,
                    ])
                    sendEvent("response.function_call_arguments.done", [
                        "item_id": c.id, "output_index": fcIdx, "arguments": c.argumentsJSON,
                    ])
                    sendEvent("response.output_item.done", [
                        "output_index": fcIdx,
                        "item": ["id": c.id, "type": "function_call", "status": "completed", "call_id": c.id, "name": c.name, "arguments": c.argumentsJSON],
                    ])
                }
            }

            let st = ResponsesStreamState(server: self, sock: sock, respId: respId, hasTools: hasTools)
            let initialResp: [String: Any] = [
                "id": respId, "object": "response", "created_at": createdAt, "status": "in_progress",
                "model": reqModel, "output": [], "metadata": metadata,
            ]
            st.sendEvent("response.created", ["response": initialResp])
            st.sendEvent("response.in_progress", ["response": initialResp])

            do {
                let jobReq = BatchGenerationRequest(id: respId, messages: parsed.messages, config: parsed.config)
                let res = try scheduler.submit(request: jobReq) { ev in
                    st.lock.lock()
                    defer { st.lock.unlock() }
                    if !ev.reasoningDelta.isEmpty {
                        if !st.reasoningOpened {
                            st.reasoningOpened = true
                            st.reasoningOutIdx = st.nextOutIdx
                            st.nextOutIdx += 1
                            st.sendEvent("response.output_item.added", [
                                "output_index": st.reasoningOutIdx,
                                "item": ["id": st.reasoningItemId, "type": "reasoning", "status": "in_progress", "summary": []],
                            ])
                            st.sendEvent("response.reasoning_summary_part.added", [
                                "item_id": st.reasoningItemId, "output_index": st.reasoningOutIdx, "summary_index": 0,
                                "part": ["type": "summary_text", "text": ""],
                            ])
                        }
                        st.accReasoning += ev.reasoningDelta
                        st.sendEvent("response.reasoning_summary_text.delta", [
                            "item_id": st.reasoningItemId, "output_index": st.reasoningOutIdx, "summary_index": 0,
                            "delta": ev.reasoningDelta,
                        ])
                    }
                    if !ev.answerDelta.isEmpty {
                        let (textD, calls) = st.filter.push(ev.answerDelta)
                        st.emitTextDelta(textD)
                        for c in calls { st.emitFunctionCall(c) }
                    }
                }

                let (remText, remCalls, _) = st.filter.finish()
                st.emitTextDelta(remText)
                for c in remCalls { st.emitFunctionCall(c) }
                st.closeReasoningIfNeeded()
                if !st.msgOpened && st.emittedCalls == 0 {
                    st.msgOpened = true
                    st.msgOutIdx = st.nextOutIdx
                    st.nextOutIdx += 1
                    st.sendEvent("response.output_item.added", [
                        "output_index": st.msgOutIdx,
                        "item": ["id": st.msgItemId, "type": "message", "status": "in_progress", "role": "assistant", "content": []],
                    ])
                    st.sendEvent("response.content_part.added", [
                        "item_id": st.msgItemId, "output_index": st.msgOutIdx, "content_index": 0,
                        "part": ["type": "output_text", "text": "", "annotations": []],
                    ])
                }
                st.closeMessageIfNeeded()

                let finalObj = buildOpenAIResponseObject(
                    respId: respId, model: reqModel, createdAt: createdAt, prevId: parsed.prevId,
                    instructions: instructions, metadata: metadata, res: res, hasTools: hasTools
                )
                storeResponseIfNeeded(store: store, respId: respId, payload: finalObj, inputMsgs: parsed.messages, res: res)
                st.sendEvent("response.completed", ["response": finalObj])
            } catch {
                st.sendEvent("error", ["message": "\(error)"])
            }
            return
        }

        do {
            let jobReq = BatchGenerationRequest(id: respId, messages: parsed.messages, config: parsed.config)
            let res = try scheduler.submit(request: jobReq) { _ in }
            let finalObj = buildOpenAIResponseObject(
                respId: respId, model: reqModel, createdAt: createdAt, prevId: parsed.prevId,
                instructions: instructions, metadata: metadata, res: res, hasTools: !parsed.tools.isEmpty
            )
            storeResponseIfNeeded(store: store, respId: respId, payload: finalObj, inputMsgs: parsed.messages, res: res)
            sendJSON(sock, status: "200 OK", object: finalObj)
        } catch {
            sendError(sock, status: "500 Internal Server Error", type: "server_error", message: "\(error)", anthropic: false)
        }
    }

    private func handleGetResponse(_ sock: Int64, id: String) {
        storeLock.lock()
        let entry = storedResponses[id]
        storeLock.unlock()
        guard let entry else {
            sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Response '\(id)' not found", anthropic: false)
            return
        }
        sendJSON(sock, status: "200 OK", object: entry.payload)
    }

    private func handleDeleteResponse(_ sock: Int64, id: String) {
        storeLock.lock()
        let existed = storedResponses.removeValue(forKey: id) != nil
        storeLock.unlock()
        guard existed else {
            sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Response '\(id)' not found", anthropic: false)
            return
        }
        sendJSON(sock, status: "200 OK", object: ["id": id, "object": "response", "deleted": true])
    }

    // MARK: - 3. Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`)

    private func buildAnthropicMessageObject(
        msgId: String,
        model: String,
        res: BatchGenerationResult,
        hasTools: Bool
    ) -> [String: Any] {
        var answerText = res.answer
        var toolCalls: [ParsedToolCall] = []
        if hasTools {
            let (clean, calls) = ToolProtocolHelper.extractToolCalls(from: res.answer, idPrefix: "toolu")
            if !calls.isEmpty {
                answerText = clean
                toolCalls = calls
            }
        }

        var contentBlocks: [[String: Any]] = []
        if !res.reasoning.isEmpty {
            contentBlocks.append(["type": "thinking", "thinking": res.reasoning])
        }
        if !answerText.isEmpty || toolCalls.isEmpty {
            contentBlocks.append(["type": "text", "text": answerText])
        }
        for tc in toolCalls {
            contentBlocks.append([
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.argumentsObject,
            ])
        }

        let stopReason: String
        if !toolCalls.isEmpty {
            stopReason = "tool_use"
        } else if res.metrics.stopReason == "length" {
            stopReason = "max_tokens"
        } else if res.metrics.stopReason == "stop_sequence" {
            stopReason = "stop_sequence"
        } else {
            stopReason = "end_turn"
        }

        return [
            "id": msgId,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": contentBlocks,
            "stop_reason": stopReason,
            "stop_sequence": res.metrics.matchedStopSequence.map { $0 as Any } ?? NSNull(),
            "usage": [
                "input_tokens": res.metrics.promptTokens,
                "cache_read_input_tokens": res.metrics.cachedPromptTokens,
                "output_tokens": res.metrics.generatedTokens,
            ],
        ]
    }

    private func handleAnthropicMessages(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let parsed = parseAnthropicRequest(obj) else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing or invalid 'messages' array", anthropic: true)
            return
        }

        let reqModel = obj["model"] as? String ?? modelId
        let stream = obj["stream"] as? Bool ?? false
        let msgId = nextUniqueId(prefix: "msg")

        if stream {
            startSSE(sock)
            let estInputTokens = engine.chatEncoder.renderTokens(
                tokenizer: engine.tokenizer,
                messages: parsed.messages,
                reasoningEffort: parsed.config.reasoningEffort,
                preserveThinking: parsed.config.preserveThinking,
                addGenerationPrompt: true
            ).count

            sendNamedSSE(sock, event: "message_start", object: [
                "type": "message_start",
                "message": [
                    "id": msgId, "type": "message", "role": "assistant", "model": reqModel,
                    "content": [], "stop_reason": NSNull(), "stop_sequence": NSNull(),
                    "usage": ["input_tokens": estInputTokens, "output_tokens": 0],
                ],
            ])
            sendNamedSSE(sock, event: "ping", object: ["type": "ping"])

            final class AnthropicStreamState: @unchecked Sendable {
                let lock = NSLock()
                let filter: StreamingToolCallFilter
                var blockIdx = 0
                var thinkingOpen = false
                var thinkingBlockIdx = 0
                var textOpen = false
                var textBlockIdx = 0
                var emittedCalls = 0
                init(hasTools: Bool) { self.filter = StreamingToolCallFilter(enabled: hasTools, idPrefix: "toolu") }
            }
            let st = AnthropicStreamState(hasTools: !parsed.tools.isEmpty)

            do {
                let jobReq = BatchGenerationRequest(id: msgId, messages: parsed.messages, config: parsed.config)
                let res = try scheduler.submit(request: jobReq) { [self] ev in
                    st.lock.lock()
                    defer { st.lock.unlock() }
                    if !ev.reasoningDelta.isEmpty {
                        if !st.thinkingOpen {
                            st.thinkingOpen = true
                            st.thinkingBlockIdx = st.blockIdx
                            st.blockIdx += 1
                            self.sendNamedSSE(sock, event: "content_block_start", object: [
                                "type": "content_block_start", "index": st.thinkingBlockIdx,
                                "content_block": ["type": "thinking", "thinking": ""],
                            ])
                        }
                        self.sendNamedSSE(sock, event: "content_block_delta", object: [
                            "type": "content_block_delta", "index": st.thinkingBlockIdx,
                            "delta": ["type": "thinking_delta", "thinking": ev.reasoningDelta],
                        ])
                    }
                    if !ev.answerDelta.isEmpty {
                        let (textD, calls) = st.filter.push(ev.answerDelta)
                        if !textD.isEmpty {
                            if st.thinkingOpen {
                                st.thinkingOpen = false
                                self.sendNamedSSE(sock, event: "content_block_stop", object: [
                                    "type": "content_block_stop", "index": st.thinkingBlockIdx,
                                ])
                            }
                            if !st.textOpen {
                                st.textOpen = true
                                st.textBlockIdx = st.blockIdx
                                st.blockIdx += 1
                                self.sendNamedSSE(sock, event: "content_block_start", object: [
                                    "type": "content_block_start", "index": st.textBlockIdx,
                                    "content_block": ["type": "text", "text": ""],
                                ])
                            }
                            self.sendNamedSSE(sock, event: "content_block_delta", object: [
                                "type": "content_block_delta", "index": st.textBlockIdx,
                                "delta": ["type": "text_delta", "text": textD],
                            ])
                        }
                        for c in calls {
                            if st.thinkingOpen {
                                st.thinkingOpen = false
                                self.sendNamedSSE(sock, event: "content_block_stop", object: [
                                    "type": "content_block_stop", "index": st.thinkingBlockIdx,
                                ])
                            }
                            if st.textOpen {
                                st.textOpen = false
                                self.sendNamedSSE(sock, event: "content_block_stop", object: [
                                    "type": "content_block_stop", "index": st.textBlockIdx,
                                ])
                            }
                            let tIdx = st.blockIdx
                            st.blockIdx += 1
                            st.emittedCalls += 1
                            self.sendNamedSSE(sock, event: "content_block_start", object: [
                                "type": "content_block_start", "index": tIdx,
                                "content_block": ["type": "tool_use", "id": c.id, "name": c.name, "input": [String: Any]()],
                            ])
                            self.sendNamedSSE(sock, event: "content_block_delta", object: [
                                "type": "content_block_delta", "index": tIdx,
                                "delta": ["type": "input_json_delta", "partial_json": c.argumentsJSON],
                            ])
                            self.sendNamedSSE(sock, event: "content_block_stop", object: [
                                "type": "content_block_stop", "index": tIdx,
                            ])
                        }
                    }
                }

                let (remText, remCalls, totalCalls) = st.filter.finish()
                if !remText.isEmpty {
                    if st.thinkingOpen {
                        st.thinkingOpen = false
                        sendNamedSSE(sock, event: "content_block_stop", object: ["type": "content_block_stop", "index": st.thinkingBlockIdx])
                    }
                    if !st.textOpen {
                        st.textOpen = true
                        st.textBlockIdx = st.blockIdx
                        st.blockIdx += 1
                        sendNamedSSE(sock, event: "content_block_start", object: [
                            "type": "content_block_start", "index": st.textBlockIdx,
                            "content_block": ["type": "text", "text": ""],
                        ])
                    }
                    sendNamedSSE(sock, event: "content_block_delta", object: [
                        "type": "content_block_delta", "index": st.textBlockIdx,
                        "delta": ["type": "text_delta", "text": remText],
                    ])
                }
                if st.thinkingOpen {
                    sendNamedSSE(sock, event: "content_block_stop", object: ["type": "content_block_stop", "index": st.thinkingBlockIdx])
                }
                if st.textOpen {
                    sendNamedSSE(sock, event: "content_block_stop", object: ["type": "content_block_stop", "index": st.textBlockIdx])
                }
                for c in remCalls {
                    let tIdx = st.blockIdx
                    st.blockIdx += 1
                    st.emittedCalls += 1
                    sendNamedSSE(sock, event: "content_block_start", object: [
                        "type": "content_block_start", "index": tIdx,
                        "content_block": ["type": "tool_use", "id": c.id, "name": c.name, "input": [String: Any]()],
                    ])
                    sendNamedSSE(sock, event: "content_block_delta", object: [
                        "type": "content_block_delta", "index": tIdx,
                        "delta": ["type": "input_json_delta", "partial_json": c.argumentsJSON],
                    ])
                    sendNamedSSE(sock, event: "content_block_stop", object: [
                        "type": "content_block_stop", "index": tIdx,
                    ])
                }
                let stopReason: String
                if totalCalls > 0 || st.emittedCalls > 0 { stopReason = "tool_use" }
                else if res.metrics.stopReason == "length" { stopReason = "max_tokens" }
                else if res.metrics.stopReason == "stop_sequence" { stopReason = "stop_sequence" }
                else { stopReason = "end_turn" }

                sendNamedSSE(sock, event: "message_delta", object: [
                    "type": "message_delta",
                    "delta": [
                        "stop_reason": stopReason,
                        "stop_sequence": res.metrics.matchedStopSequence.map { $0 as Any } ?? NSNull(),
                    ],
                    "usage": [
                        "output_tokens": res.metrics.generatedTokens,
                        "cache_read_input_tokens": res.metrics.cachedPromptTokens,
                    ],
                ])
                sendNamedSSE(sock, event: "message_stop", object: ["type": "message_stop"])
            } catch {
                sendNamedSSE(sock, event: "error", object: [
                    "type": "error", "error": ["type": "api_error", "message": "\(error)"],
                ])
            }
            return
        }

        do {
            let jobReq = BatchGenerationRequest(id: msgId, messages: parsed.messages, config: parsed.config)
            let res = try scheduler.submit(request: jobReq) { _ in }
            let msgObj = buildAnthropicMessageObject(msgId: msgId, model: reqModel, res: res, hasTools: !parsed.tools.isEmpty)
            sendJSON(sock, status: "200 OK", object: msgObj)
        } catch {
            sendError(sock, status: "500 Internal Server Error", type: "api_error", message: "\(error)", anthropic: true)
        }
    }

    private func handleAnthropicCountTokens(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let parsed = parseAnthropicRequest(obj) else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing or invalid 'messages'", anthropic: true)
            return
        }
        let toks = engine.chatEncoder.renderTokens(
            tokenizer: engine.tokenizer,
            messages: parsed.messages,
            reasoningEffort: parsed.config.reasoningEffort,
            preserveThinking: parsed.config.preserveThinking,
            addGenerationPrompt: true
        )
        sendJSON(sock, status: "200 OK", object: ["input_tokens": toks.count])
    }

    // MARK: - 4. Synchronous Batched Responses (`POST /v1/responses/batch`)

    private func handleBatchedResponses(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let rawItems = obj["requests"] as? [[String: Any]], !rawItems.isEmpty else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Expected non-empty 'requests' array", anthropic: false)
            return
        }

        struct ParsedItemMeta {
            let customId: String
            let respId: String
            let model: String
            let instructions: String?
            let metadata: [String: Any]
            let prevId: String?
            let hasTools: Bool
            let store: Bool
            let messages: [ChatMessage]
        }

        var batchReqs: [BatchGenerationRequest] = []
        var metas: [ParsedItemMeta] = []
        batchReqs.reserveCapacity(rawItems.count)
        metas.reserveCapacity(rawItems.count)

        for (i, item) in rawItems.enumerated() {
            let bodyObj = (item["body"] as? [String: Any]) ?? item
            guard let parsed = parseResponsesRequest(bodyObj) else {
                sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Invalid request item at index \(i)", anthropic: false)
                return
            }
            let cid = (item["custom_id"] as? String) ?? "req_\(i)"
            let rid = nextUniqueId(prefix: "resp")
            let m = (bodyObj["model"] as? String) ?? (obj["model"] as? String) ?? modelId
            batchReqs.append(BatchGenerationRequest(id: rid, messages: parsed.messages, config: parsed.config))
            metas.append(ParsedItemMeta(
                customId: cid, respId: rid, model: m,
                instructions: bodyObj["instructions"] as? String,
                metadata: (bodyObj["metadata"] as? [String: Any]) ?? [:],
                prevId: parsed.prevId,
                hasTools: !parsed.tools.isEmpty,
                store: (bodyObj["store"] as? Bool) ?? true,
                messages: parsed.messages
            ))
        }

        do {
            let createdAt = Int(Date().timeIntervalSince1970)
            let (results, bm) = try scheduler.executeExplicitBatch(requests: batchReqs)
            var outData: [[String: Any]] = []
            outData.reserveCapacity(results.count)
            for (i, res) in results.enumerated() {
                let meta = metas[i]
                let respObj = buildOpenAIResponseObject(
                    respId: meta.respId, model: meta.model, createdAt: createdAt, prevId: meta.prevId,
                    instructions: meta.instructions, metadata: meta.metadata, res: res, hasTools: meta.hasTools
                )
                storeResponseIfNeeded(store: meta.store, respId: meta.respId, payload: respObj, inputMsgs: meta.messages, res: res)
                outData.append([
                    "custom_id": meta.customId,
                    "response": respObj,
                ])
            }
            sendJSON(sock, status: "200 OK", object: [
                "object": "list",
                "data": outData,
                "metrics": [
                    "batch_size": bm.batchSize,
                    "total_prompt_tokens": bm.totalPromptTokens,
                    "total_generated_tokens": bm.totalGeneratedTokens,
                    "prefill_ms": round(bm.prefillWallMs * 10) / 10,
                    "decode_ms": round(bm.decodeWallMs * 10) / 10,
                    "total_wall_ms": round(bm.totalWallMs * 10) / 10,
                    "aggregate_decode_tok_per_sec": round(bm.aggregateDecodeTokPerSec * 10) / 10,
                ],
            ])
        } catch {
            sendError(sock, status: "500 Internal Server Error", type: "server_error", message: "\(error)", anthropic: false)
        }
    }

    // MARK: - 5. Async OpenAI Batches (`/v1/batches`) & Anthropic Message Batches (`/v1/messages/batches`)

    private func serializeBatchJob(_ job: AsyncBatchJob) -> [String: Any] {
        switch job.kind {
        case .openaiBatch:
            var d: [String: Any] = [
                "id": job.id,
                "object": "batch",
                "endpoint": job.endpoint,
                "status": job.status,
                "created_at": job.createdAt,
                "completed_at": job.completedAt.map { $0 as Any } ?? NSNull(),
                "results_url": "/v1/batches/\(job.id)/results",
                "request_counts": [
                    "total": job.totalCount,
                    "completed": job.completedCount,
                    "failed": job.failedCount,
                ],
            ]
            if let bm = job.batchMetrics {
                d["metrics"] = [
                    "aggregate_decode_tok_per_sec": round(bm.aggregateDecodeTokPerSec * 10) / 10,
                    "total_generated_tokens": bm.totalGeneratedTokens,
                    "total_wall_ms": round(bm.totalWallMs * 10) / 10,
                ]
            }
            return d

        case .anthropicMessageBatch:
            let processing = max(0, job.totalCount - job.completedCount - job.failedCount)
            var d: [String: Any] = [
                "id": job.id,
                "type": "message_batch",
                "processing_status": job.status,
                "created_at": ISO8601DateFormatter().string(from: Date(timeIntervalSince1970: TimeInterval(job.createdAt))),
                "ended_at": job.completedAt.map { ISO8601DateFormatter().string(from: Date(timeIntervalSince1970: TimeInterval($0))) as Any } ?? NSNull(),
                "results_url": job.status == "ended" ? "/v1/messages/batches/\(job.id)/results" : NSNull(),
                "request_counts": [
                    "processing": job.cancelled ? 0 : processing,
                    "succeeded": job.completedCount,
                    "errored": job.failedCount,
                    "canceled": job.cancelled ? processing : 0,
                    "expired": 0,
                ],
            ]
            if let bm = job.batchMetrics {
                d["metrics"] = [
                    "aggregate_decode_tok_per_sec": round(bm.aggregateDecodeTokPerSec * 10) / 10,
                    "total_generated_tokens": bm.totalGeneratedTokens,
                    "total_wall_ms": round(bm.totalWallMs * 10) / 10,
                ]
            }
            return d
        }
    }

    private func handleCreateOpenAIBatch(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Invalid JSON body", anthropic: false)
            return
        }

        var items: [[String: Any]] = (obj["requests"] as? [[String: Any]]) ?? []
        if items.isEmpty, let jsonl = obj["input_jsonl"] as? String {
            for line in jsonl.split(separator: "\n") {
                if let d = line.data(using: .utf8), let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
                    items.append(o)
                }
            }
        }
        guard !items.isEmpty else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Provide non-empty 'requests' array or 'input_jsonl'", anthropic: false)
            return
        }

        let endpoint = (obj["endpoint"] as? String) ?? "/v1/chat/completions"
        let batchId = nextUniqueId(prefix: "batch")
        let job = AsyncBatchJob(id: batchId, kind: .openaiBatch, endpoint: endpoint, totalCount: items.count)

        storeLock.lock()
        batchJobs[batchId] = job
        batchJobOrder.append(batchId)
        storeLock.unlock()

        // Parse up front so invalid payloads fail immediately
        var reqs: [BatchGenerationRequest] = []
        var customIds: [String] = []
        var itemUrls: [String] = []
        var itemModels: [String] = []
        var itemHasTools: [Bool] = []

        for (i, item) in items.enumerated() {
            let cid = (item["custom_id"] as? String) ?? "req_\(i)"
            let url = (item["url"] as? String) ?? endpoint
            let itemBody = (item["body"] as? [String: Any]) ?? item
            let m = (itemBody["model"] as? String) ?? modelId
            let tools = (itemBody["tools"] as? [[String: Any]]) ?? []

            if url.contains("/responses") {
                guard let parsed = parseResponsesRequest(itemBody) else {
                    sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Invalid response item \(cid)", anthropic: false)
                    return
                }
                reqs.append(BatchGenerationRequest(id: "\(batchId)_\(i)", messages: parsed.messages, config: parsed.config))
            } else {
                guard let rawMsgs = itemBody["messages"] as? [[String: Any]] else {
                    sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing messages in item \(cid)", anthropic: false)
                    return
                }
                let msgs = parseOpenAIMessages(rawMsgs, tools: tools, toolChoice: itemBody["tool_choice"])
                let cfg = parseOpenAIGenConfig(itemBody)
                reqs.append(BatchGenerationRequest(id: "\(batchId)_\(i)", messages: msgs, config: cfg))
            }
            customIds.append(cid)
            itemUrls.append(url)
            itemModels.append(m)
            itemHasTools.append(!tools.isEmpty)
        }

        sendJSON(sock, status: "200 OK", object: serializeBatchJob(job))

        let frozenReqs = reqs
        let frozenCustomIds = customIds
        let frozenUrls = itemUrls
        let frozenModels = itemModels
        let frozenHasTools = itemHasTools

        // Execute asynchronously in true GPU-batched waves!
        batchQueue.async { [weak self] in
            guard let self else { return }
            do {
                let (results, bm) = try self.scheduler.executeExplicitBatch(requests: frozenReqs)
                var lines: [String] = []
                let createdAt = Int(Date().timeIntervalSince1970)
                for (i, res) in results.enumerated() {
                    let bodyPayload: [String: Any]
                    if frozenUrls[i].contains("/responses") {
                        bodyPayload = self.buildOpenAIResponseObject(
                            respId: self.nextUniqueId(prefix: "resp"), model: frozenModels[i], createdAt: createdAt,
                            prevId: nil, instructions: nil, metadata: [:], res: res, hasTools: frozenHasTools[i]
                        )
                    } else {
                        bodyPayload = self.buildOpenAIChatResponse(
                            reqId: self.nextUniqueId(prefix: "chatcmpl"), model: frozenModels[i],
                            results: [res], hasTools: frozenHasTools[i]
                        )
                    }
                    let lineObj: [String: Any] = [
                        "id": "batch_req_\(i)",
                        "custom_id": frozenCustomIds[i],
                        "response": ["status_code": 200, "request_id": res.id, "body": bodyPayload],
                        "error": NSNull(),
                    ]
                    if let d = try? JSONSerialization.data(withJSONObject: lineObj),
                       let s = String(data: d, encoding: .utf8) {
                        lines.append(s)
                    }
                }
                self.storeLock.lock()
                job.resultLines = lines
                job.completedCount = results.count
                job.batchMetrics = bm
                job.completedAt = Int(Date().timeIntervalSince1970)
                job.status = job.cancelled ? "cancelled" : "completed"
                self.storeLock.unlock()
            } catch {
                self.storeLock.lock()
                job.failedCount = job.totalCount
                job.completedAt = Int(Date().timeIntervalSince1970)
                job.status = "failed"
                self.storeLock.unlock()
            }
        }
    }

    private func handleCreateAnthropicBatch(_ sock: Int64, body: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let items = obj["requests"] as? [[String: Any]], !items.isEmpty else {
            sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Missing or empty 'requests' array", anthropic: true)
            return
        }

        let batchId = nextUniqueId(prefix: "msgbatch")
        let job = AsyncBatchJob(id: batchId, kind: .anthropicMessageBatch, endpoint: "/v1/messages", totalCount: items.count)

        var reqs: [BatchGenerationRequest] = []
        var customIds: [String] = []
        var models: [String] = []
        var hasToolsList: [Bool] = []

        for (i, item) in items.enumerated() {
            let cid = (item["custom_id"] as? String) ?? "req_\(i)"
            let params = (item["params"] as? [String: Any]) ?? item
            guard let parsed = parseAnthropicRequest(params) else {
                sendError(sock, status: "400 Bad Request", type: "invalid_request_error", message: "Invalid params for custom_id '\(cid)'", anthropic: true)
                return
            }
            reqs.append(BatchGenerationRequest(id: "\(batchId)_\(i)", messages: parsed.messages, config: parsed.config))
            customIds.append(cid)
            models.append((params["model"] as? String) ?? modelId)
            hasToolsList.append(!parsed.tools.isEmpty)
        }

        storeLock.lock()
        batchJobs[batchId] = job
        batchJobOrder.append(batchId)
        storeLock.unlock()

        sendJSON(sock, status: "200 OK", object: serializeBatchJob(job))

        let frozenReqs = reqs
        let frozenCustomIds = customIds
        let frozenModels = models
        let frozenHasTools = hasToolsList

        batchQueue.async { [weak self] in
            guard let self else { return }
            do {
                let (results, bm) = try self.scheduler.executeExplicitBatch(requests: frozenReqs)
                var lines: [String] = []
                for (i, res) in results.enumerated() {
                    let msgObj = self.buildAnthropicMessageObject(
                        msgId: self.nextUniqueId(prefix: "msg"), model: frozenModels[i], res: res, hasTools: frozenHasTools[i]
                    )
                    let lineObj: [String: Any] = [
                        "custom_id": frozenCustomIds[i],
                        "result": ["type": "succeeded", "message": msgObj],
                    ]
                    if let d = try? JSONSerialization.data(withJSONObject: lineObj),
                       let s = String(data: d, encoding: .utf8) {
                        lines.append(s)
                    }
                }
                self.storeLock.lock()
                job.resultLines = lines
                job.completedCount = results.count
                job.batchMetrics = bm
                job.completedAt = Int(Date().timeIntervalSince1970)
                job.status = "ended"
                self.storeLock.unlock()
            } catch {
                self.storeLock.lock()
                job.failedCount = job.totalCount
                job.completedAt = Int(Date().timeIntervalSince1970)
                job.status = "ended"
                self.storeLock.unlock()
            }
        }
    }

    private func handleListBatches(_ sock: Int64, kind: BatchProtocolKind) {
        storeLock.lock()
        let jobs = batchJobOrder.reversed().compactMap { batchJobs[$0] }.filter { $0.kind == kind }
        let serialized = jobs.map { serializeBatchJob($0) }
        storeLock.unlock()
        sendJSON(sock, status: "200 OK", object: ["object": "list", "data": serialized])
    }

    private func handleGetBatch(_ sock: Int64, id: String, kind: BatchProtocolKind) {
        storeLock.lock()
        let job = batchJobs[id]
        let payload = job.map { serializeBatchJob($0) }
        storeLock.unlock()
        guard let payload else {
            sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Batch '\(id)' not found", anthropic: kind == .anthropicMessageBatch)
            return
        }
        sendJSON(sock, status: "200 OK", object: payload)
    }

    private func handleGetBatchResults(_ sock: Int64, id: String, kind: BatchProtocolKind) {
        storeLock.lock()
        let job = batchJobs[id]
        let lines = job?.resultLines ?? []
        let status = job?.status ?? ""
        storeLock.unlock()
        guard job != nil else {
            sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Batch '\(id)' not found", anthropic: kind == .anthropicMessageBatch)
            return
        }
        if status == "in_progress" {
            sendError(sock, status: "409 Conflict", type: "invalid_request_error", message: "Batch '\(id)' is still in progress", anthropic: kind == .anthropicMessageBatch)
            return
        }
        let body = (lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n"))
        sendResponse(sock, status: "200 OK", contentType: "application/x-ndjson", body: Data(body.utf8))
    }

    private func handleCancelBatch(_ sock: Int64, id: String, kind: BatchProtocolKind) {
        storeLock.lock()
        guard let job = batchJobs[id] else {
            storeLock.unlock()
            sendError(sock, status: "404 Not Found", type: "not_found_error", message: "Batch '\(id)' not found", anthropic: kind == .anthropicMessageBatch)
            return
        }
        job.cancelled = true
        if job.status == "in_progress" {
            job.status = (kind == .anthropicMessageBatch) ? "canceling" : "cancelling"
        }
        let payload = serializeBatchJob(job)
        storeLock.unlock()
        engine.requestCancel()
        sendJSON(sock, status: "200 OK", object: payload)
    }

    // MARK: - Low-Level HTTP & SSE Writers

    private func startSSE(_ sock: Int64) {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n"
        sendRaw(sock, Data(hdr.utf8))
    }

    private func sendSSEData(_ sock: Int64, object: [String: Any]) {
        if let jd = try? JSONSerialization.data(withJSONObject: object),
           let js = String(data: jd, encoding: .utf8) {
            sendRaw(sock, Data("data: \(js)\n\n".utf8))
        }
    }

    private func sendNamedSSE(_ sock: Int64, event: String, object: [String: Any]) {
        if let jd = try? JSONSerialization.data(withJSONObject: object),
           let js = String(data: jd, encoding: .utf8) {
            sendRaw(sock, Data("event: \(event)\ndata: \(js)\n\n".utf8))
        }
    }

    private func sendJSON(_ sock: Int64, status: String, object: [String: Any]) {
        let jd = (try? JSONSerialization.data(withJSONObject: object)) ?? Data("{}".utf8)
        sendResponse(sock, status: status, contentType: "application/json", body: jd)
    }

    private func sendError(_ sock: Int64, status: String, type: String, message: String, anthropic: Bool) {
        let obj: [String: Any] = anthropic
            ? ["type": "error", "error": ["type": type, "message": message]]
            : ["error": ["message": message, "type": type, "code": NSNull()]]
        sendJSON(sock, status: status, object: obj)
    }

    private func sendResponse(_ sock: Int64, status: String, contentType: String, body: Data) {
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: \(contentType)\r\nContent-Length: \(body.count)\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n"
        var all = Data(hdr.utf8)
        all.append(body)
        sendRaw(sock, all)
    }

    private func handleMetrics(_ sock: Int64, headers: [String: String]) {
        let tel = engine.device.pollTelemetry()
        let ng = engine.ngram.snapshotStats()
        let pc = engine.snapshotPrefixCacheStats()
        let uptimeSec = Date().timeIntervalSince(serverStartTime)
        storeLock.lock()
        let reqCount = totalRequestsServed
        let storedRespCount = storedResponses.count
        let batchCount = batchJobs.count
        storeLock.unlock()

        let accept = (headers["accept"] ?? "").lowercased()
        if accept.contains("text/plain") {
            let prom = """
            # HELP qwen_requests_total Total HTTP requests served
            # TYPE qwen_requests_total counter
            qwen_requests_total \(reqCount)
            # HELP qwen_uptime_seconds Server uptime in seconds
            # TYPE qwen_uptime_seconds gauge
            qwen_uptime_seconds \(String(format: "%.2f", uptimeSec))
            # HELP qwen_gpu_temp_celsius Blackwell GPU temperature in Celsius
            # TYPE qwen_gpu_temp_celsius gauge
            qwen_gpu_temp_celsius \(tel.tempC)
            # HELP qwen_gpu_power_watts Blackwell GPU board power draw in Watts
            # TYPE qwen_gpu_power_watts gauge
            qwen_gpu_power_watts \(String(format: "%.1f", tel.powerW))
            # HELP qwen_gpu_vram_used_gib VRAM used in GiB
            # TYPE qwen_gpu_vram_used_gib gauge
            qwen_gpu_vram_used_gib \(String(format: "%.2f", tel.vramUsedGiB))
            # HELP qwen_prefix_cache_hits_total Prefix state cache hits
            # TYPE qwen_prefix_cache_hits_total counter
            qwen_prefix_cache_hits_total \(pc.hits)
            # HELP qwen_prefix_cache_tokens_reused_total Total prompt tokens served from prefix cache
            # TYPE qwen_prefix_cache_tokens_reused_total counter
            qwen_prefix_cache_tokens_reused_total \(pc.totalCachedTokensReused)
            # HELP qwen_ssd_ngram_lookups_total Total SSD n-gram lookups
            # TYPE qwen_ssd_ngram_lookups_total counter
            qwen_ssd_ngram_lookups_total \(ng.totalLookups)
            # HELP qwen_ssd_ngram_hit_rate_pct SSD n-gram RAM cache hit rate percent
            # TYPE qwen_ssd_ngram_hit_rate_pct gauge
            qwen_ssd_ngram_hit_rate_pct \(String(format: "%.2f", ng.hitRatePct))
            """
            sendResponse(sock, status: "200 OK", contentType: "text/plain; version=0.0.4; charset=utf-8", body: Data(prom.utf8))
            return
        }

        let obj: [String: Any] = [
            "model": modelId,
            "uptime_seconds": round(uptimeSec * 10) / 10,
            "requests_total": reqCount,
            "stored_responses": storedRespCount,
            "batch_jobs": batchCount,
            "gpu": [
                "name": engine.device.info.name,
                "temp_c": tel.tempC,
                "power_w": round(tel.powerW * 10) / 10,
                "sm_clock_mhz": tel.smClockMhz,
                "util_pct": tel.gpuUtilPct,
                "vram_used_gib": round(tel.vramUsedGiB * 100) / 100,
                "vram_total_gib": round(tel.vramTotalGiB * 100) / 100,
            ],
            "prefix_cache": [
                "enabled": engine.enablePrefixCache,
                "entries": pc.entryCount,
                "max_entries": pc.maxEntries,
                "hits": pc.hits,
                "misses": pc.misses,
                "hit_rate_pct": round(pc.hitRatePct * 10) / 10,
                "cached_tokens_reused": pc.totalCachedTokensReused,
                "pinned_mib": round(Double(pc.pinnedBytesUsed) / (1024.0 * 1024.0) * 10) / 10,
            ],
            "ssd_ngram": [
                "vram_gib": 0.0,
                "lookups": ng.totalLookups,
                "ssd_reads": ng.ssdReads,
                "hit_rate_pct": round(ng.hitRatePct * 10) / 10,
                "avg_lookup_us": round(ng.avgLookupMicros * 10) / 10,
            ],
        ]
        sendJSON(sock, status: "200 OK", object: obj)
    }

    private func sendRaw(_ sock: Int64, _ data: Data) {
        data.withUnsafeBytes { ptr in
            if let base = ptr.bindMemory(to: UInt8.self).baseAddress {
                _ = qwen_net_send_all(sock, base, Int32(data.count))
            }
        }
    }
}
