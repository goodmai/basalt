import Foundation

struct ThinkingSplitter: Sendable {
    enum Segment: Equatable, Sendable {
        case reasoning(String)
        case answer(String)
    }

    private(set) var isThinking: Bool
    private let specialClosers: Set<String>
    private let reopens: Bool
    private var closed = false
    private var trimsAnswerStart = false
    private var dropsNewline = false
    private var buffer = ""
    private var chunkStarts: [Int] = []
    private var continuesAnswer = false

    init(startsThinking: Bool, specialClosers: Set<String> = [], reopens: Bool = true) {
        isThinking = startsThinking
        self.specialClosers = specialClosers
        self.reopens = reopens
    }

    mutating func feed(_ text: String, final: Bool = false) -> [Segment] {
        if !text.isEmpty { chunkStarts.append(buffer.unicodeScalars.count) }
        buffer.append(text)
        dropLeadingNewline()
        var segments: [Segment] = []
        while !buffer.isEmpty {
            guard let boundary = nextMarker() else {
                let cut = final ? buffer.endIndex : pendingMarkerStart()
                guard cut != buffer.startIndex else { break }
                append(String(buffer[..<cut]), to: &segments)
                consume(upTo: cut)
                break
            }
            let opensThinking = !isThinking && (reopens || !closed) && MLXInferenceEngine.thinkingOpeners.contains(String(buffer[boundary]))
            append(String(buffer[..<boundary.lowerBound]), to: &segments)
            consume(upTo: boundary.upperBound)
            dropsNewline = true
            dropLeadingNewline()
            if isThinking {
                trimsAnswerStart = true
                closed = true
            }
            isThinking = opensThinking
        }
        return segments
    }

    private mutating func dropLeadingNewline() {
        guard dropsNewline, let first = buffer.first else { return }
        dropsNewline = false
        if first == "\n" { consume(upTo: buffer.index(after: buffer.startIndex)) }
    }

    private mutating func consume(upTo end: String.Index) {
        let count = buffer.unicodeScalars.distance(from: buffer.startIndex, to: end)
        continuesAnswer = false
        buffer.removeSubrange(..<end)
        chunkStarts = chunkStarts.compactMap { $0 >= count ? $0 - count : nil }
    }

    private func pendingMarkerStart() -> String.Index {
        let tail = buffer.suffix(MLXInferenceEngine.thinkingMarkerHoldback)
        let closers = isThinking ? MLXInferenceEngine.thinkingClosers : MLXInferenceEngine.strayThinkingClosers
        for start in tail.indices where MLXInferenceEngine.thinkingMarkerLeadCharacters.contains(tail[start]) {
            let suffix = tail[start...]
            if !isThinking, MLXInferenceEngine.thinkingOpeners.contains(where: { $0.hasPrefix(suffix) }) {
                return start
            }
            if specialClosers.isEmpty, closers.contains(where: { $0.hasPrefix(suffix) }) {
                return start
            }
        }
        return buffer.endIndex
    }

    private func nextMarker() -> Range<String.Index>? {
        if isThinking { return firstCloser(MLXInferenceEngine.thinkingClosers) }
        return [MLXInferenceEngine.firstMarker(MLXInferenceEngine.thinkingOpeners, in: buffer),
                firstCloser(MLXInferenceEngine.strayThinkingClosers)]
            .compactMap { $0 }.min { $0.lowerBound < $1.lowerBound }
    }

    private func firstCloser(_ closers: [String]) -> Range<String.Index>? {
        let active = specialClosers.isEmpty ? closers : closers.filter { specialClosers.contains($0) }
        return active.compactMap { closer -> Range<String.Index>? in
            var from = buffer.startIndex
            while let found = buffer.range(of: closer, range: from..<buffer.endIndex) {
                if specialClosers.isEmpty || arrivedAsWholeChunk(found) { return found }
                from = buffer.index(after: found.lowerBound)
            }
            return nil
        }.min { $0.lowerBound < $1.lowerBound }
    }

    private func arrivedAsWholeChunk(_ range: Range<String.Index>) -> Bool {
        let scalars = buffer.unicodeScalars
        let lower = scalars.distance(from: scalars.startIndex, to: range.lowerBound)
        let upper = scalars.distance(from: scalars.startIndex, to: range.upperBound)
        let starts = chunkStarts.contains(lower)
        let ends = upper == scalars.count || chunkStarts.contains(upper)
        return starts && ends && !chunkStarts.contains { $0 > lower && $0 < upper }
    }

    private mutating func append(_ text: String, to segments: inout [Segment]) {
        guard !text.isEmpty else { return }
        guard !isThinking else { return segments.append(.reasoning(text)) }
        guard trimsAnswerStart else { return segments.append(.answer(text)) }
        let visible = String(text.drop(while: \.isNewline))
        guard !visible.isEmpty else { return }
        trimsAnswerStart = false
        segments.append(.answer(visible))
    }
}

extension ThinkingSplitter {
    mutating func markAnswerEmitted() {
        continuesAnswer = !isThinking && !buffer.isEmpty
    }

    mutating func releaseLiteral(before text: String, final: Bool) -> [(text: String, continuesAnswer: Bool)] {
        guard !isThinking, !buffer.isEmpty, final || !text.isEmpty else { return [] }
        let candidate = buffer + text.prefix(MLXInferenceEngine.thinkingMarkerHoldback + 1)
        func matches(_ marker: String) -> Bool {
            candidate.hasPrefix(marker) || !final && marker.hasPrefix(candidate)
        }
        if MLXInferenceEngine.thinkingOpeners.contains(where: matches) { return [] }
        if specialClosers.isEmpty && MLXInferenceEngine.strayThinkingClosers.contains(where: matches) { return [] }
        let scalars = Array(buffer.unicodeScalars)
        let starts = [0] + chunkStarts.filter { $0 > 0 }
        let pieces = zip(starts, starts.dropFirst() + [scalars.count]).map { start, end in
            (String(String.UnicodeScalarView(scalars[start..<end])), start == 0 && continuesAnswer)
        }
        consume(upTo: buffer.endIndex)
        trimsAnswerStart = false
        return pieces
    }
}
