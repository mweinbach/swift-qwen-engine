/// Request-local proposals for greedy decoding. Only the prompt and tokens
/// already committed by Qwen enter the index. The verifier still checks every
/// proposed token, and a different target token ends the accepted prefix.
package struct PromptLookup {
    package static let matchLength = 12
    private static let count = DFlash2Model.numProposals
    private var nextEnd = matchLength - 1
    private var lastEnd: [UInt64: Int] = [:]
    private var resumeAt = 0

    package init() {}

    // Store offsets instead of ArraySlice keys. Retaining a slice would force
    // the engine to copy its entire token history on every append.
    private func key(_ history: [Int32], end: Int, last: Int32) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        for i in (end + 1 - Self.matchLength)..<end {
            h = (h ^ UInt64(UInt32(bitPattern: history[i]))) &* 0x100000001b3
        }
        return h ^ UInt64(UInt32(bitPattern: last))
    }

    /// The current anchor follows the last entry in history. A match may
    /// overlap the suffix being looked up, but its entire continuation must
    /// already be in history. Hash collisions can only cause a missed lookup.
    package mutating func propose(history: [Int32], anchor: Int32) -> [Int32]? {
        let n = history.count
        guard n >= Self.matchLength + Self.count, n >= resumeAt else { return nil }
        while nextEnd + Self.count < n {
            let hash = key(history, end: nextEnd, last: history[nextEnd])
            lastEnd[hash] = nextEnd
            nextEnd += 1
        }
        guard let end = lastEnd[key(history, end: n, last: anchor)],
              history[end] == anchor,
              history[(end + 1 - Self.matchLength)..<end].elementsEqual(history.suffix(Self.matchLength - 1))
        else { return nil }
        return Array(history[(end + 1)...(end + Self.count)])
    }

    /// A rejected continuation is common at the end of a copied span. Give
    /// DFlash2 at least one block to establish the new context before retrying.
    package mutating func rejected(at position: Int) {
        resumeAt = position + DFlash2Model.blockSize
    }
}
