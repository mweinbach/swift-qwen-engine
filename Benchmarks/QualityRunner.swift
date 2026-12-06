// Built against each revision's unchanged inference libraries by Evaluate-Quality.py.
// One request per JSON line. The driver never receives answer keys.
import Foundation
import QwenCore
import QwenTokenizer

struct Request: Decodable {
    let id: String
    let prompt: String
    let effort: ReasoningEffort
    let limit: Int
    let speculative: Bool
}

struct Response: Encodable {
    let id: String
    let answer: String
    let tokens: [Int32]
    let promptTokens: Int
    let verifiedBlocks: Int
    let stop: String
}

let args = CommandLine.arguments
let engine = try Qwen4Engine(modelDir: args[1], dflashDir: args[2], maxSeqLen: 8192)
engine.enablePrefixCache = false
let encoder = JSONEncoder()
let decoder = JSONDecoder()
while let line = readLine() {
    let row = try decoder.decode(Request.self, from: Data(line.utf8))
    var config = GenerationConfig()
    config.temperature = 0
    config.useDFlash2 = row.speculative
    config.reasoningEffort = row.effort
    config.maxNewTokens = row.limit
    config.seed = 42
    var ids: [Int32] = []
    let result = try engine.generateChat(messages: [ChatMessage(role: "user", content: row.prompt)], config: config) {
        ids.append($0.tokenId)
    }
    let metrics = result.metrics
    guard metrics.usedDFlash2 == row.speculative, ids.count == metrics.generatedTokens else {
        throw NSError(domain: "QualityRunner", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unexpected decoder or token count for \(row.id)"])
    }
    let response = Response(id: row.id, answer: result.answer, tokens: ids, promptTokens: metrics.promptTokens,
                            verifiedBlocks: metrics.dflashSteps, stop: metrics.stopReason)
    var data = try encoder.encode(response)
    data.append(10)
    try FileHandle.standardOutput.write(contentsOf: data)
}
