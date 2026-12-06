import Foundation

public enum ReasoningEffort: String, CaseIterable, Sendable, Codable, CustomStringConvertible {
    case off = "off"
    case low = "low"
    case high = "high"
    case xhigh = "xhigh"

    public var description: String { rawValue }

    public var label: String {
        switch self {
        case .off: return "Off"
        case .low: return "Low"
        case .high: return "High"
        case .xhigh: return "XHigh"
        }
    }
}

public struct ChatMessage: Sendable, Codable {
    public var role: String
    public var content: String
    public var reasoningContent: String?

    public init(role: String, content: String, reasoningContent: String? = nil) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

/// Exact Swift implementation of `encoding_qwen4.py` (`Qwen4ChatEncoder`).
public struct Qwen4ChatEncoder: Sendable {
    public struct Segment: Sendable {
        public let text: String
        public let allowSpecial: Bool
    }

    public init() {}

    public func encodeSegments(
        messages: [ChatMessage],
        reasoningEffort: ReasoningEffort = .high,
        preserveThinking: Bool = true,
        addGenerationPrompt: Bool = true
    ) -> [Segment] {
        var msgs = messages.map { m -> ChatMessage in
            var copy = m
            if copy.role == "developer" { copy.role = "system" }
            return copy
        }

        if !preserveThinking {
            if let lastUser = msgs.lastIndex(where: { $0.role == "user" }) {
                for i in 0..<lastUser where msgs[i].role == "assistant" {
                    msgs[i].reasoningContent = nil
                }
            }
        }

        // Prepend reasoning effort instruction as leading system turn (exact match to encoding_qwen4.py line 278!)
        let effortMsg = ChatMessage(role: "system", content: "Reasoning effort is set to \(reasoningEffort.rawValue).")
        msgs.insert(effortMsg, at: 0)

        var segs: [Segment] = []
        @inline(__always) func sp(_ t: String) { if !t.isEmpty { segs.append(Segment(text: t, allowSpecial: true)) } }
        @inline(__always) func dt(_ t: String) { if !t.isEmpty { segs.append(Segment(text: t, allowSpecial: false)) } }

        /// Emits text while preserving real Qwen4 `<tool_call>` / `</tool_call>` control token IDs (248058 / 248059)
        /// for system tool schemas and historical assistant tool calls (exact match to `encoding_qwen4.py`).
        func dtPreservingToolControlTokens(_ text: String) {
            guard text.contains("<tool_call>") || text.contains("</tool_call>") else {
                dt(text)
                return
            }
            var idx = text.startIndex
            while idx < text.endIndex {
                let openR = text.range(of: "<tool_call>", range: idx..<text.endIndex)
                let closeR = text.range(of: "</tool_call>", range: idx..<text.endIndex)
                let nextR: Range<String.Index>?
                switch (openR, closeR) {
                case let (a?, b?): nextR = a.lowerBound < b.lowerBound ? a : b
                case let (a?, nil): nextR = a
                case let (nil, b?): nextR = b
                case (nil, nil): nextR = nil
                }
                guard let r = nextR else {
                    dt(String(text[idx..<text.endIndex]))
                    break
                }
                if r.lowerBound > idx {
                    dt(String(text[idx..<r.lowerBound]))
                }
                sp(String(text[r]))
                idx = r.upperBound
            }
        }

        for m in msgs {
            switch m.role {
            case "system":
                sp("<|im_start|>system\n")
                dtPreservingToolControlTokens(m.content)
                sp("<|im_end|>\n")
            case "user":
                sp("<|im_start|>user\n")
                dt(m.content)
                sp("<|im_end|>\n")
            case "tool":
                sp("<|im_start|>tool\n")
                dt(m.content)
                sp("\n<|im_end|>\n")
            case "assistant":
                sp("<|im_start|>assistant\n")
                let rText = (m.reasoningContent ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                sp("<think>")
                dt(rText)
                sp("</think>")
                let cText = m.content.trimmingCharacters(in: .whitespacesAndNewlines)
                dtPreservingToolControlTokens(cText)
                sp("<|im_end|>\n")
            default:
                sp("<|im_start|>\(m.role)\n")
                dt(m.content)
                sp("<|im_end|>\n")
            }
        }

        if addGenerationPrompt {
            sp("<|im_start|>assistant\n")
            sp("<think>")
            if reasoningEffort == .off {
                sp("</think>")
            }
        }
        return segs
    }

    public func renderTokens(
        tokenizer: Qwen4Tokenizer,
        messages: [ChatMessage],
        reasoningEffort: ReasoningEffort = .high,
        preserveThinking: Bool = true,
        addGenerationPrompt: Bool = true
    ) -> [Int32] {
        let segs = encodeSegments(
            messages: messages,
            reasoningEffort: reasoningEffort,
            preserveThinking: preserveThinking,
            addGenerationPrompt: addGenerationPrompt
        )
        var ids: [Int32] = []
        for s in segs {
            ids.append(contentsOf: tokenizer.encode(s.text, allowSpecial: s.allowSpecial))
        }
        return ids
    }
}

/// Splits a stream of generated tokens into `(reasoningDelta, answerDelta)` chunks.
public struct ThinkingStreamParser: Sendable {
    public private(set) var inThinking: Bool
    private let thinkEndId: Int32
    private var reasoningDecoder = StreamingUtf8Decoder()
    private var answerDecoder = StreamingUtf8Decoder()

    public init(reasoningEffort: ReasoningEffort, thinkEndId: Int32) {
        self.inThinking = (reasoningEffort != .off)
        self.thinkEndId = thinkEndId
    }

    public mutating func push(tokenId: Int32, tokenizer: Qwen4Tokenizer) -> (reasoning: String, answer: String) {
        if inThinking && tokenId == thinkEndId {
            inThinking = false
            let rem = reasoningDecoder.flush()
            return (rem, "")
        }
        let bytes = tokenizer.decodeSingleBytes(tokenId)
        if inThinking {
            return (reasoningDecoder.push(bytes), "")
        } else {
            return ("", answerDecoder.push(bytes))
        }
    }

    public mutating func flush() -> (reasoning: String, answer: String) {
        (reasoningDecoder.flush(), answerDecoder.flush())
    }
}
