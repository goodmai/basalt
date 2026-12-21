import Foundation

public struct RAGChunkConfiguration: Sendable, Codable, Equatable {
    public var maxChunkChars: Int
    public var overlapChars: Int
    public var topK: Int
    public var rerankTopK: Int
    public var minCosineScore: Float
    public var rrfK: Double
    public var temperature: Float

    public init(
        maxChunkChars: Int = 512,
        overlapChars: Int = 64,
        topK: Int = 8,
        rerankTopK: Int = 4,
        minCosineScore: Float = -1.0,
        rrfK: Double = 60.0
    ) {
        self.maxChunkChars = maxChunkChars
        self.overlapChars = overlapChars
        self.topK = topK
        self.rerankTopK = rerankTopK
        self.minCosineScore = minCosineScore
        self.rrfK = rrfK
        self.temperature = 0.05
    }

    public func withTemperature(_ temperature: Float) -> Self {
        var copy = self
        copy.temperature = temperature
        return copy
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        try validateChunking()
        try validateScoring()
        return self
    }

    private func validateChunking() throws(BasaltError) {
        guard maxChunkChars > 0 else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration maxChunkChars must be > 0, got \(maxChunkChars)"
            )
        }
        guard overlapChars >= 0, overlapChars < maxChunkChars else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration overlapChars (\(overlapChars)) must lie in 0 ..< \(maxChunkChars)"
            )
        }
        guard topK > 0 else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration topK must be > 0, got \(topK)"
            )
        }
        guard rerankTopK > 0, rerankTopK <= topK else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration rerankTopK (\(rerankTopK)) must lie in 1 ... \(topK)"
            )
        }
    }

    private func validateScoring() throws(BasaltError) {
        guard minCosineScore.isFinite, minCosineScore >= -1.0, minCosineScore <= 1.0 else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration minCosineScore (\(minCosineScore)) must be finite in [-1, 1]"
            )
        }
        guard rrfK.isFinite, rrfK > 0 else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration rrfK (\(rrfK)) must be finite and > 0"
            )
        }
        guard temperature.isFinite, temperature > 0 else {
            throw .invalidRequestStructure(
                details: "RAGChunkConfiguration temperature (\(temperature)) must be finite and > 0"
            )
        }
    }
}

public struct RAGDocumentChunk: Sendable, Codable, Equatable, Hashable {
    public let id: String
    public let documentID: String
    public let text: String
    public let offsetStart: Int
    public let offsetEnd: Int

    public init(
        id: String,
        documentID: String,
        text: String,
        offsetStart: Int,
        offsetEnd: Int
    ) {
        self.id = id
        self.documentID = documentID
        self.text = text
        self.offsetStart = offsetStart
        self.offsetEnd = offsetEnd
    }
}

public struct RAGRetrievalHit: Sendable, Codable, Equatable {
    public let chunk: RAGDocumentChunk
    public let denseScore: Float
    public let lexicalScore: Float
    public let fusedScore: Float

    public init(
        chunk: RAGDocumentChunk,
        denseScore: Float,
        lexicalScore: Float = 0,
        fusedScore: Float? = nil
    ) {
        self.chunk = chunk
        self.denseScore = denseScore
        self.lexicalScore = lexicalScore
        self.fusedScore = fusedScore ?? denseScore
    }
}

public enum ContrastiveRAGCore: Sendable {
    public static func chunkDocument(
        documentID: String,
        text: String,
        config: RAGChunkConfiguration
    ) throws(BasaltError) -> [RAGDocumentChunk] {
        try config.validated()
        guard !documentID.isEmpty else {
            throw .invalidRequestStructure(details: "RAG documentID must be non-empty")
        }
        let characters = Array(text)
        guard !characters.isEmpty else { return [] }

        var chunks: [RAGDocumentChunk] = []
        var start = 0
        var chunkIndex = 0

        while start < characters.count {
            let hardEnd = min(start + config.maxChunkChars, characters.count)
            let end = resolveChunkEnd(
                characters: characters,
                start: start,
                hardEnd: hardEnd,
                config: config
            )
            chunks.append(
                RAGDocumentChunk(
                    id: "\(documentID)#\(chunkIndex)",
                    documentID: documentID,
                    text: String(characters[start ..< end]),
                    offsetStart: start,
                    offsetEnd: end
                )
            )
            chunkIndex += 1
            if end >= characters.count {
                break
            }
            let nextStart = max(start + 1, end - config.overlapChars)
            start = nextStart
        }
        return chunks
    }

    public static func reciprocalRankFusion(
        denseRanking: [String],
        lexicalRanking: [String],
        k: Double = 60.0
    ) -> [(id: String, score: Double)] {
        let effectiveK = (k.isFinite && k >= 0) ? k : 60.0
        var scores: [String: Double] = [:]
        accumulateRRF(ranking: denseRanking, k: effectiveK, into: &scores)
        accumulateRRF(ranking: lexicalRanking, k: effectiveK, into: &scores)

        return scores
            .map { (id: $0.key, score: $0.value) }
            .sorted { lhs, rhs in
                if lhs.score != rhs.score {
                    return lhs.score > rhs.score
                }
                return lhs.id < rhs.id
            }
    }

    public static func lexicalOverlapScore(query: String, text: String) -> Float {
        let queryTerms = normalizedTerms(in: query)
        return lexicalOverlapScore(queryTerms: queryTerms, text: text)
    }

    public static func lexicalOverlapScore(queryTerms: Set<String>, text: String) -> Float {
        guard !queryTerms.isEmpty else { return 0 }
        let textTerms = normalizedTerms(in: text)
        guard !textTerms.isEmpty else { return 0 }

        var matched = 0
        for term in queryTerms where textTerms.contains(term) {
            matched += 1
        }
        guard matched > 0 else { return 0 }
        let recall = Double(matched) / Double(queryTerms.count)
        let unionCount = queryTerms.count + textTerms.count - matched
        let jaccard = Double(matched) / Double(max(1, unionCount))
        return Float(0.8 * recall + 0.2 * jaccard)
    }

    public static func assembleRAGPrompt(
        query: String,
        hits: [RAGRetrievalHit],
        maxContextChars: Int
    ) -> String {
        guard maxContextChars > 0, !hits.isEmpty else {
            return "Question: \(query)\nAnswer:"
        }
        var entries: [String] = []
        var usedChars = 0

        for (index, hit) in hits.enumerated() {
            let prefix = "[\(index + 1)] "
            let fullEntry = prefix + hit.chunk.text
            let separator = entries.isEmpty ? 0 : 1
            if usedChars + separator + fullEntry.count <= maxContextChars {
                entries.append(fullEntry)
                usedChars += separator + fullEntry.count
                continue
            }
            if entries.isEmpty, maxContextChars > prefix.count {
                let remaining = maxContextChars - prefix.count
                entries.append(prefix + String(hit.chunk.text.prefix(remaining)))
            }
            break
        }

        guard !entries.isEmpty else {
            return "Question: \(query)\nAnswer:"
        }
        let context = entries.joined(separator: "\n")
        return "Context:\n\(context)\n\nQuestion: \(query)\nAnswer:"
    }

    private static func resolveChunkEnd(
        characters: [Character],
        start: Int,
        hardEnd: Int,
        config: RAGChunkConfiguration
    ) -> Int {
        guard hardEnd < characters.count else { return hardEnd }
        let minBreak = max(start + config.overlapChars + 1, start + (config.maxChunkChars / 2))
        guard minBreak < hardEnd else { return hardEnd }
        var cursor = hardEnd
        while cursor > minBreak {
            if characters[cursor - 1].isWhitespace {
                return cursor
            }
            cursor -= 1
        }
        return hardEnd
    }

    private static func accumulateRRF(
        ranking: [String],
        k: Double,
        into scores: inout [String: Double]
    ) {
        var seen: Set<String> = []
        var rank = 0
        for id in ranking where seen.insert(id).inserted {
            rank += 1
            scores[id, default: 0] += 1.0 / (k + Double(rank))
        }
    }

    public static func normalizedTerms(in text: String) -> Set<String> {
        var terms: Set<String> = []
        var buffer = ""
        for scalar in text.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                buffer.unicodeScalars.append(scalar)
            } else if !buffer.isEmpty {
                terms.insert(buffer.lowercased())
                buffer.removeAll(keepingCapacity: true)
            }
        }
        if !buffer.isEmpty {
            terms.insert(buffer.lowercased())
        }
        return terms
    }
}

extension ContrastiveRAGCore {
    public static func infoNCELossReference(
        queries: [[Double]],
        positives: [[Double]],
        temperature: Double = 0.05,
        symmetric: Bool = true
    ) -> Double {
        if queries.isEmpty && positives.isEmpty {
            return 0
        }
        guard isValidBatch(queries: queries, positives: positives, temperature: temperature) else {
            return .nan
        }
        let normQ = queries.map(l2NormalizeCPU)
        let normP = positives.map(l2NormalizeCPU)
        let batchSize = normQ.count
        var logits = Array(repeating: Array(repeating: 0.0, count: batchSize), count: batchSize)

        for row in 0 ..< batchSize {
            for col in 0 ..< batchSize {
                logits[row][col] = dotProduct(normQ[row], normP[col]) / temperature
            }
        }
        let forward = diagonalCrossEntropy(logits: logits, transpose: false)
        guard symmetric else { return forward }
        let backward = diagonalCrossEntropy(logits: logits, transpose: true)
        return 0.5 * (forward + backward)
    }

    private static func isValidBatch(
        queries: [[Double]],
        positives: [[Double]],
        temperature: Double
    ) -> Bool {
        guard queries.count == positives.count, !queries.isEmpty else { return false }
        guard temperature.isFinite, temperature > 0 else { return false }
        let width = queries[0].count
        guard width > 0 else { return false }
        for idx in 0 ..< queries.count {
            if queries[idx].count != width || positives[idx].count != width {
                return false
            }
        }
        return true
    }

    private static func l2NormalizeCPU(_ vector: [Double]) -> [Double] {
        var sumSq = 0.0
        for value in vector {
            sumSq += value * value
        }
        let denom = max(sumSq.squareRoot(), 1e-12)
        return vector.map { $0 / denom }
    }

    private static func dotProduct(_ lhs: [Double], _ rhs: [Double]) -> Double {
        var total = 0.0
        for idx in 0 ..< lhs.count {
            total += lhs[idx] * rhs[idx]
        }
        return total
    }

    private static func diagonalCrossEntropy(logits: [[Double]], transpose: Bool) -> Double {
        let count = logits.count
        var lossSum = 0.0
        for row in 0 ..< count {
            var rowMax = -Double.infinity
            for col in 0 ..< count {
                let value = transpose ? logits[col][row] : logits[row][col]
                if value > rowMax {
                    rowMax = value
                }
            }
            var expSum = 0.0
            for col in 0 ..< count {
                let value = transpose ? logits[col][row] : logits[row][col]
                expSum += Foundation.exp(value - rowMax)
            }
            let targetLogit = logits[row][row]
            lossSum += (rowMax + Foundation.log(expSum)) - targetLogit
        }
        return lossSum / Double(count)
    }
}
