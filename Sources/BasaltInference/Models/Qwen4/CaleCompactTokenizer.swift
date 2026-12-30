import BasaltCore
import Foundation
import MLXLMCommon

struct CaleCompactTokenizer: MLXLMCommon.Tokenizer {
    private struct Donor: Decodable {
        struct Kind: Decodable { let type: String }
        struct Added: Decodable { let id: Int }
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int]?
        }
        let model: Model
        let decoder: Kind
        let added_tokens: [Added]
    }

    private struct Node: Sendable {
        var next: [Unicode.Scalar: Int] = [:]
        var id: Int?
    }

    let base: any MLXLMCommon.Tokenizer
    private let kept: Set<Int>
    private var nodes = [Node()]

    static func addedIDs(_ data: Data, path: String, vocabularySize: Int? = nil) throws(BasaltError) -> Set<Int> {
        guard let donor = try? JSONDecoder().decode(Donor.self, from: data),
              donor.model.type == "BPE", donor.decoder.type == "ByteLevel" else {
            throw .modelConfigurationInvalid(path: path, reason: "CALE requires byte-level BPE")
        }
        let ids = Set(donor.added_tokens.map(\.id))
        guard ids.count == donor.added_tokens.count, ids.allSatisfy({ $0 >= 256 }) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid CALE added token IDs")
        }
        if let vocabularySize {
            guard let vocab = donor.model.vocab, !vocab.isEmpty,
                  vocab.values.allSatisfy({ (0 ..< vocabularySize).contains($0) }),
                  ids.allSatisfy({ $0 < vocabularySize }) else {
                throw .modelConfigurationInvalid(path: path, reason: "CALE donor token outside the backbone vocabulary")
            }
        }
        return ids
    }

    init(base: any MLXLMCommon.Tokenizer, kept: Set<Int>, added: Set<Int>, path: String) throws(BasaltError) {
        self.base = base
        self.kept = kept
        guard kept.isSuperset(of: added), kept.isSuperset(of: 0 ..< 256) else {
            throw .modelConfigurationInvalid(path: path, reason: "CALE vocabulary lacks a byte or added token")
        }
        for id in kept where !added.contains(id) {
            guard let piece = base.convertIdToToken(id), !piece.isEmpty, insert(piece, id: id) else {
                throw .modelConfigurationInvalid(path: path, reason: "incompatible CALE BPE piece at ID \(id)")
            }
        }
        guard nodes[0].next.count == 256, nodes[0].next.values.allSatisfy({ nodes[$0].id != nil }) else {
            throw .modelConfigurationInvalid(path: path, reason: "incomplete CALE byte alphabet")
        }
    }

    private mutating func insert(_ piece: String, id: Int) -> Bool {
        var at = 0
        for scalar in piece.unicodeScalars {
            if let next = nodes[at].next[scalar] {
                at = next
            } else {
                let next = nodes.count
                nodes[at].next[scalar] = next
                nodes.append(Node())
                at = next
            }
        }
        guard nodes[at].id == nil else { return false }
        nodes[at].id = id
        return true
    }

    private func append(_ piece: String, to result: inout [Int]) -> Bool {
        let symbols = piece.unicodeScalars
        var start = symbols.startIndex
        while start < symbols.endIndex {
            var at = 0, cursor = start
            var best: (Int, String.Index)?
            while cursor < symbols.endIndex, let next = nodes[at].next[symbols[cursor]] {
                at = next
                symbols.formIndex(after: &cursor)
                if let id = nodes[at].id { best = (id, cursor) }
            }
            guard let (id, end) = best else { return false }
            result.append(id)
            start = end
        }
        return !piece.isEmpty
    }

    func expanded(_ ids: [Int]) throws(BasaltError) -> [Int] {
        guard let first = ids.firstIndex(where: { !kept.contains($0) }) else { return ids }
        var result = Array(ids[..<first])
        result.reserveCapacity(ids.count)
        for id in ids[first...] {
            if kept.contains(id) {
                result.append(id)
            } else if let piece = base.convertIdToToken(id), append(piece, to: &result) {
                continue
            } else {
                throw .inferenceError("No lossless CALE representation for token \(id)")
            }
        }
        return result
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        (try? expanded(base.encode(text: text, addSpecialTokens: addSpecialTokens))) ?? []
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try expanded(base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext))
    }
}
