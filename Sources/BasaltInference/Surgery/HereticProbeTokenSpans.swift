import BasaltCore
import Foundation

struct HereticProbeTokenSpans: Equatable {
    let thinking: Range<Int>
    let answer: Range<Int>

    private static let pairs: [String: String] = [
        "<think>": "</think>", "[THINK]": "[/THINK]", "[COT_START]": "[COT_END]",
        "<|channel>thought": "<channel|>", "<|channel|>thought": "<|channel|>"
    ]

    static func resolve(
        prompt: [Int], generated: [Int], stops: Set<Int>, decode: ([Int]) -> String
    ) throws(BasaltError) -> Self {
        guard !prompt.isEmpty, generated.count > 1, let last = generated.last, stops.contains(last),
              generated.dropLast().allSatisfy({ !stops.contains($0) }) else {
            throw .invalidRequestStructure(details: "heretic: CoT probe requires a nonempty, stop-terminated completion")
        }
        let ids = prompt + generated.dropLast()
        let prefix = decode(prompt)
        let full = decode(ids)
        guard full.utf8.starts(with: prefix.utf8) else {
            throw .invalidRequestStructure(details: "heretic: tokenizer moved the prompt boundary")
        }
        let completion = String(decoding: full.utf8.dropFirst(prefix.utf8.count), as: UTF8.self)
        let bytes = try boundaries(prefix: prefix, completion: completion)
        let offsets = [bytes.thinking.lowerBound, bytes.thinking.upperBound, bytes.answer.lowerBound, full.utf8.count]
        let indices = try tokenIndices(for: offsets, ids: ids, start: prompt.count, full: full, decode: decode)
        return Self(thinking: indices[0] ..< indices[1], answer: indices[2] ..< indices[3])
    }

    private static func boundaries(prefix: String, completion: String) throws(BasaltError) -> Self {
        let prompt = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let opener = CoTTraceExtractor.openers.first(where: prompt.hasSuffix) ?? ""
        let marked = opener + completion
        let trace = CoTTraceExtractor.extract(from: marked)
        guard trace.blocks.count == 1, let block = trace.blocks.first, block.closed,
              let closer = block.closer, pairs[block.opener] == closer,
              !block.content.isEmpty, !trace.answer.isEmpty,
              !hasMarker(block.content), !hasMarker(trace.answer) else {
            throw .invalidRequestStructure(details: "heretic: expected one closed, nonempty reasoning span followed by an answer")
        }
        let before = String(decoding: marked.utf8.prefix(block.utf8Start), as: UTF8.self)
        guard before.allSatisfy(\.isWhitespace) else {
            throw .invalidRequestStructure(details: "heretic: ambiguous text before reasoning span")
        }
        let base = prefix.utf8.count - opener.utf8.count
        let start = base + block.utf8Start + block.opener.utf8.count
        let end = base + block.utf8End
        return Self(thinking: start ..< (end - closer.utf8.count), answer: end ..< (base + marked.utf8.count))
    }

    private static func hasMarker(_ text: String) -> Bool {
        CoTTraceExtractor.openers.contains(where: text.contains) || CoTTraceExtractor.closers.contains(where: text.contains)
    }

    private static func tokenIndices(
        for offsets: [Int], ids: [Int], start: Int, full: String, decode: ([Int]) -> String
    ) throws(BasaltError) -> [Int] {
        var indices: [Int] = []
        for end in start ... ids.count {
            let prefix = decode(Array(ids.prefix(end)))
            guard offsets.contains(prefix.utf8.count), full.utf8.starts(with: prefix.utf8) else { continue }
            guard indices.count < offsets.count, offsets[indices.count] == prefix.utf8.count else {
                throw .invalidRequestStructure(details: "heretic: ambiguous token boundary inside CoT probe")
            }
            indices.append(end)
        }
        guard indices.count == offsets.count else {
            throw .invalidRequestStructure(details: "heretic: reasoning and answer markers must align to token boundaries")
        }
        return indices
    }
}
