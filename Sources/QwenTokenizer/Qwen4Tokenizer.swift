import Foundation

public enum TokenizerError: Error, CustomStringConvertible, Sendable {
    case missingFile(String)
    case invalidFormat(String)

    public var description: String {
        switch self {
        case let .missingFile(p): return "Missing tokenizer file: \(p)"
        case let .invalidFormat(m): return "Invalid tokenizer format: \(m)"
        }
    }
}

/// Pure-Swift exact implementation of `Qwen4Tokenizer` (tiktoken.model + 276 special/reserved tokens).
public final class Qwen4Tokenizer: @unchecked Sendable {
    public static let expectedVocabSize = 248_320
    public static let numReservedSpecialTokens = 276

    public let vocabSize: Int
    public let numBaseTokens: Int
    public let eosTokenId: Int32      // 248044 (<|endoftext|>)
    public let imStartTokenId: Int32  // 248045 (<|im_start|>)
    public let imEndTokenId: Int32    // 248046 (<|im_end|>)
    public let thinkStartId: Int32
    public let thinkEndId: Int32
    public let maskTokenId: Int32     // 248077 (<|MASK|>)

    private let encoder: [[UInt8]: Int32]
    private let decoder: [[UInt8]]
    private let specialToId: [String: Int32]
    private let idToSpecial: [Int32: String]
    private let sortedSpecials: [(String, Int32)]

    public init(modelDir: String) throws {
        let vocabPath = (modelDir as NSString).appendingPathComponent("tiktoken.model")
        let cfgPath = (modelDir as NSString).appendingPathComponent("tokenizer_config.json")

        guard FileManager.default.fileExists(atPath: vocabPath) else {
            throw TokenizerError.missingFile(vocabPath)
        }

        let rawVocab = try Data(contentsOf: URL(fileURLWithPath: vocabPath))
        var enc: [[UInt8]: Int32] = [:]
        enc.reserveCapacity(260_000)
        var dec: [[UInt8]] = Array(repeating: [], count: Self.expectedVocabSize)

        var baseCount = 0
        rawVocab.withUnsafeBytes { rawBuf in
            let bytes = rawBuf.bindMemory(to: UInt8.self)
            var i = 0
            let n = bytes.count
            while i < n {
                // Skip leading newlines/CR
                while i < n && (bytes[i] == 10 || bytes[i] == 13) { i += 1 }
                if i >= n { break }
                let lineStart = i
                var spacePos = -1
                while i < n && bytes[i] != 10 && bytes[i] != 13 {
                    if bytes[i] == 32 && spacePos == -1 { spacePos = i }
                    i += 1
                }
                let lineEnd = i
                if spacePos > lineStart && spacePos + 1 < lineEnd {
                    let b64Slice = Data(bytes[lineStart..<spacePos])
                    var rank: Int32 = 0
                    var k = spacePos + 1
                    while k < lineEnd {
                        let d = bytes[k]
                        if d >= 48 && d <= 57 {
                            rank = rank &* 10 &+ Int32(d - 48)
                        }
                        k += 1
                    }
                    if let decoded = Data(base64Encoded: b64Slice) {
                        let arr = [UInt8](decoded)
                        enc[arr] = rank
                        let rIdx = Int(rank)
                        if rIdx >= 0 && rIdx < dec.count {
                            dec[rIdx] = arr
                        }
                        baseCount += 1
                    }
                }
            }
        }

        guard baseCount == Self.expectedVocabSize - Self.numReservedSpecialTokens else {
            throw TokenizerError.invalidFormat("Expected \(Self.expectedVocabSize - Self.numReservedSpecialTokens) base BPE tokens, got \(baseCount)")
        }

        // Parse tokenizer_config.json added_tokens_decoder
        var knownSpecials: [Int32: String] = [:]
        if let cfgData = try? Data(contentsOf: URL(fileURLWithPath: cfgPath)),
           let obj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
           let added = obj["added_tokens_decoder"] as? [String: Any] {
            for (kStr, val) in added {
                if let id = Int32(kStr), let dict = val as? [String: Any], let content = dict["content"] as? String {
                    knownSpecials[id] = content
                }
            }
        }

        var spToId: [String: Int32] = [:]
        var idToSp: [Int32: String] = [:]
        spToId.reserveCapacity(Self.numReservedSpecialTokens)
        idToSp.reserveCapacity(Self.numReservedSpecialTokens)

        for id in Int32(baseCount)..<Int32(Self.expectedVocabSize) {
            let content = knownSpecials[id] ?? "<|reserved_token_\(id)|>"
            spToId[content] = id
            idToSp[id] = content
            dec[Int(id)] = [UInt8](content.utf8)
        }

        self.vocabSize = Self.expectedVocabSize
        self.numBaseTokens = baseCount
        self.encoder = enc
        self.decoder = dec
        self.specialToId = spToId
        self.idToSpecial = idToSp
        // Sort specials longest-first for greedy matching
        self.sortedSpecials = spToId.sorted { $0.key.utf8.count > $1.key.utf8.count }

        self.eosTokenId = spToId["<|endoftext|>"] ?? 248_044
        self.imStartTokenId = spToId["<|im_start|>"] ?? 248_045
        self.imEndTokenId = spToId["<|im_end|>"] ?? 248_046
        self.thinkStartId = spToId["<think>"] ?? 248_068
        self.thinkEndId = spToId["</think>"] ?? 248_069
        self.maskTokenId = spToId["<|MASK|>"] ?? 248_077
    }

    public func specialTokenId(_ name: String) -> Int32? {
        specialToId[name]
    }

    public func isStopToken(_ id: Int32) -> Bool {
        id == imEndTokenId || id == eosTokenId
    }

    /// Encodes a text segment with exact `allowSpecial` control matching `Qwen4Tokenizer.tokenize_segment`.
    public func encode(_ text: String, allowSpecial: Bool = false) -> [Int32] {
        if text.isEmpty { return [] }
        if !allowSpecial {
            return encodeOrdinary(text)
        }
        // Split around special tokens (longest match first)
        var result: [Int32] = []
        var pos = text.startIndex
        let end = text.endIndex
        var chunkStart = pos

        while pos < end {
            var matched: (String, Int32)? = nil
            let ch = text[pos]
            if ch == "<" {
                for (sp, id) in sortedSpecials {
                    if text[pos...].hasPrefix(sp) {
                        matched = (sp, id)
                        break
                    }
                }
            }
            if let (sp, id) = matched {
                if chunkStart < pos {
                    result.append(contentsOf: encodeOrdinary(String(text[chunkStart..<pos])))
                }
                result.append(id)
                pos = text.index(pos, offsetBy: sp.count)
                chunkStart = pos
            } else {
                pos = text.index(after: pos)
            }
        }
        if chunkStart < end {
            result.append(contentsOf: encodeOrdinary(String(text[chunkStart..<end])))
        }
        return result
    }

    /// Exact Qwen4 `pat_str` pre-tokenization + Tiktoken BPE merge.
    public func encodeOrdinary(_ text: String) -> [Int32] {
        let scalars = Array(text.unicodeScalars)
        let n = scalars.count
        var out: [Int32] = []
        out.reserveCapacity(n / 3 + 8)

        var i = 0
        while i < n {
            let start = i
            let end = nextPreTokenEnd(scalars, from: i)
            i = end
            var pieceBytes: [UInt8] = []
            pieceBytes.reserveCapacity((end - start) * 2)
            for k in start..<end {
                for b in scalars[k].utf8 { pieceBytes.append(b) }
            }
            if let direct = encoder[pieceBytes] {
                out.append(direct)
            } else {
                bpeMerge(pieceBytes, into: &out)
            }
        }
        return out
    }

    // ---- Unicode Category Helpers matching Python regex `\p{L}`, `\p{M}`, `\p{N}`, `\s` ----

    @inline(__always)
    private static func isLetter(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return false
        }
    }

    @inline(__always)
    private static func isMark(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .nonspacingMark, .spacingMark, .enclosingMark:
            return true
        default:
            return false
        }
    }

    @inline(__always)
    private static func isNumber(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .decimalNumber, .letterNumber, .otherNumber:
            return true
        default:
            return false
        }
    }

    @inline(__always)
    private static func isWhitespace(_ s: Unicode.Scalar) -> Bool {
        s.properties.isWhitespace
    }

    @inline(__always)
    private static func isCrLf(_ s: Unicode.Scalar) -> Bool {
        s.value == 0x0A || s.value == 0x0D
    }

    @inline(__always)
    private static func asciiLower(_ s: Unicode.Scalar) -> UInt32 {
        let v = s.value
        return (v >= 65 && v <= 90) ? (v + 32) : v
    }

    /// Exact match for Qwen4 `pat_str`:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    private func nextPreTokenEnd(_ s: [Unicode.Scalar], from i: Int) -> Int {
        let n = s.count
        let c0 = s[i]

        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0.value == 0x27 /* ' */ && i + 1 < n {
            let c1 = Self.asciiLower(s[i + 1])
            if c1 == 115 || c1 == 116 || c1 == 109 || c1 == 100 { // s, t, m, d
                return i + 2
            }
            if i + 2 < n {
                let c2 = Self.asciiLower(s[i + 2])
                if (c1 == 114 && c2 == 101) || (c1 == 118 && c2 == 101) || (c1 == 108 && c2 == 108) { // re, ve, ll
                    return i + 3
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if Self.isLetter(c0) || Self.isMark(c0) {
            var j = i + 1
            while j < n && (Self.isLetter(s[j]) || Self.isMark(s[j])) { j += 1 }
            return j
        }
        if !Self.isCrLf(c0) && !Self.isLetter(c0) && !Self.isNumber(c0) && i + 1 < n && (Self.isLetter(s[i + 1]) || Self.isMark(s[i + 1])) {
            var j = i + 2
            while j < n && (Self.isLetter(s[j]) || Self.isMark(s[j])) { j += 1 }
            return j
        }

        // 3. \p{N} (single digit/number scalar!)
        if Self.isNumber(c0) {
            return i + 1
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        @inline(__always)
        func isPunct(_ sc: Unicode.Scalar) -> Bool {
            !Self.isWhitespace(sc) && !Self.isLetter(sc) && !Self.isMark(sc) && !Self.isNumber(sc)
        }
        if isPunct(c0) {
            var j = i + 1
            while j < n && isPunct(s[j]) { j += 1 }
            while j < n && Self.isCrLf(s[j]) { j += 1 }
            return j
        }
        if c0.value == 0x20 /* ' ' */ && i + 1 < n && isPunct(s[i + 1]) {
            var j = i + 2
            while j < n && isPunct(s[j]) { j += 1 }
            while j < n && Self.isCrLf(s[j]) { j += 1 }
            return j
        }

        // 5. \s*[\r\n]+  (if whitespace run contains any \r or \n, consume through last \r/\n in that ws run)
        if Self.isWhitespace(c0) {
            var wsEnd = i
            var lastNewline = -1
            while wsEnd < n && Self.isWhitespace(s[wsEnd]) {
                if Self.isCrLf(s[wsEnd]) { lastNewline = wsEnd }
                wsEnd += 1
            }
            if lastNewline >= i {
                return lastNewline + 1
            }
            // 6. \s+(?!\S)
            // If wsEnd < n (followed by non-whitespace) and wsEnd - i > 1, match up to wsEnd - 1!
            if wsEnd < n && (wsEnd - i) > 1 {
                return wsEnd - 1
            }
            // 7. \s+
            return wsEnd
        }

        return i + 1
    }

    /// Standard Tiktoken byte-pair merge algorithm.
    private func bpeMerge(_ piece: [UInt8], into out: inout [Int32]) {
        if piece.count == 1 {
            if let r = encoder[piece] { out.append(r) }
            return
        }
        // parts[k] = (byteStartOffset, mergeRankWithNext)
        var parts: [(Int, Int32)] = []
        parts.reserveCapacity(piece.count + 1)
        for idx in 0..<piece.count {
            parts.append((idx, Int32.max))
        }
        parts.append((piece.count, Int32.max))

        @inline(__always)
        func pairRank(_ parts: [(Int, Int32)], _ idx: Int) -> Int32 {
            if idx + 2 >= parts.count { return Int32.max }
            let a = parts[idx].0
            let b = parts[idx + 2].0
            return encoder[Array(piece[a..<b])] ?? Int32.max
        }

        for idx in 0..<(parts.count - 2) {
            parts[idx].1 = pairRank(parts, idx)
        }

        while parts.count > 2 {
            var minRank = Int32.max
            var minIdx = -1
            for idx in 0..<(parts.count - 2) {
                let r = parts[idx].1
                if r < minRank {
                    minRank = r
                    minIdx = idx
                }
            }
            if minRank == Int32.max || minIdx < 0 { break }
            // Merge minIdx with minIdx + 1 (remove part at minIdx + 1)
            parts.remove(at: minIdx + 1)
            parts[minIdx].1 = pairRank(parts, minIdx)
            if minIdx > 0 {
                parts[minIdx - 1].1 = pairRank(parts, minIdx - 1)
            }
        }

        for idx in 0..<(parts.count - 1) {
            let slice = Array(piece[parts[idx].0..<parts[idx + 1].0])
            if let r = encoder[slice] {
                out.append(r)
            }
        }
    }

    public func decodeBytes(_ tokenIds: [Int32]) -> [UInt8] {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIds.count * 4)
        for id in tokenIds {
            let idx = Int(id)
            if idx >= 0 && idx < decoder.count {
                bytes.append(contentsOf: decoder[idx])
            }
        }
        return bytes
    }

    public func decode(_ tokenIds: [Int32]) -> String {
        let bytes = decodeBytes(tokenIds)
        return String(decoding: bytes, as: UTF8.self)
    }

    public func decodeSingleBytes(_ id: Int32) -> [UInt8] {
        let idx = Int(id)
        if idx >= 0 && idx < decoder.count { return decoder[idx] }
        return []
    }
}

/// Incremental UTF-8 streaming decoder that holds back incomplete multi-byte sequences until complete.
public struct StreamingUtf8Decoder: Sendable {
    private var pending: [UInt8] = []

    public init() {}

    public mutating func push(_ bytes: [UInt8]) -> String {
        pending.append(contentsOf: bytes)
        let validLen = validUtf8PrefixLength(pending)
        if validLen == 0 { return "" }
        let out = String(decoding: pending[0..<validLen], as: UTF8.self)
        pending.removeFirst(validLen)
        return out
    }

    public mutating func flush() -> String {
        if pending.isEmpty { return "" }
        let out = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return out
    }

    private func validUtf8PrefixLength(_ b: [UInt8]) -> Int {
        let n = b.count
        if n == 0 { return 0 }
        // Walk backwards up to 3 bytes to check for an incomplete leading byte at the end
        var i = n - 1
        var trailingCont = 0
        while i >= 0 && (b[i] & 0xC0) == 0x80 && trailingCont < 3 {
            trailingCont += 1
            i -= 1
        }
        if i < 0 { return n } // malformed leading continuations -> flush as replacement
        let lead = b[i]
        let expectedLen: Int
        if lead < 0x80 { expectedLen = 1 }
        else if (lead & 0xE0) == 0xC0 { expectedLen = 2 }
        else if (lead & 0xF0) == 0xE0 { expectedLen = 3 }
        else if (lead & 0xF8) == 0xF0 { expectedLen = 4 }
        else { expectedLen = 1 }

        let avail = n - i
        if avail < expectedLen {
            return i // incomplete multi-byte sequence at tail; wait for next token
        }
        return n
    }
}
