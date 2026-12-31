import Foundation

public enum QwenAudio4ASRContextSource: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case glossary
    case screen
    case document
}

public struct QwenAudio4ASRContextEntry: Sendable, Codable, Equatable, Hashable {
    public let phrase: String
    public let tokenIds: [Int]
    public let boost: Float
    public let source: QwenAudio4ASRContextSource

    public init(
        phrase: String,
        tokenIds: [Int] = [],
        boost: Float = 2.0,
        source: QwenAudio4ASRContextSource = .glossary
    ) {
        self.phrase = phrase
        self.tokenIds = tokenIds
        self.boost = boost
        self.source = source
    }
}

public struct QwenAudio4ASRContextBiasPlan: Sendable, Codable, Equatable {
    public let languageTag: String?
    public let entries: [QwenAudio4ASRContextEntry]
    public let tokenLogitBoosts: [Int: Float]
    public let maxContextEntries: Int

    public init(
        languageTag: String?,
        entries: [QwenAudio4ASRContextEntry],
        tokenLogitBoosts: [Int: Float],
        maxContextEntries: Int
    ) {
        self.languageTag = languageTag
        self.entries = entries
        self.tokenLogitBoosts = tokenLogitBoosts
        self.maxContextEntries = maxContextEntries
    }
}

public struct QwenAudio4DiarizationConfig: Sendable, Codable, Equatable {
    public var embeddingDim: Int
    public var maxSpeakers: Int
    public var similarityThreshold: Float
    public var prototypeEMAWeight: Float

    public init(
        embeddingDim: Int = 192,
        maxSpeakers: Int = QwenAudio4ASRContextAndDiarizationCore.defaultMaxSpeakers,
        similarityThreshold: Float = 0.72,
        prototypeEMAWeight: Float = 0.25
    ) {
        self.embeddingDim = embeddingDim
        self.maxSpeakers = maxSpeakers
        self.similarityThreshold = similarityThreshold
        self.prototypeEMAWeight = prototypeEMAWeight
    }

    public func validated() throws(BasaltError) -> QwenAudio4DiarizationConfig {
        guard embeddingDim >= 2 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embeddingDim must be >= 2")
        }
        guard (1 ... QwenAudio4ASRContextAndDiarizationCore.maxAllowedSpeakers).contains(maxSpeakers) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: maxSpeakers must be in 1...\(QwenAudio4ASRContextAndDiarizationCore.maxAllowedSpeakers)")
        }
        guard similarityThreshold.isFinite, (-1.0 ... 1.0).contains(similarityThreshold) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: similarityThreshold must be finite in -1...1")
        }
        guard prototypeEMAWeight.isFinite, (0.0 ... 1.0).contains(prototypeEMAWeight) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: prototypeEMAWeight must be finite in 0...1")
        }
        return self
    }
}

public struct QwenAudio4DiarizationSegment: Sendable, Codable, Equatable {
    public let speakerIndex: Int
    public let startMs: Double
    public let endMs: Double
    public let similarity: Float
    public let isOverlapping: Bool
    public let isNewSpeaker: Bool

    public var speakerLabel: String { "speaker_\(speakerIndex)" }

    public init(
        speakerIndex: Int,
        startMs: Double,
        endMs: Double,
        similarity: Float,
        isOverlapping: Bool,
        isNewSpeaker: Bool
    ) {
        self.speakerIndex = speakerIndex
        self.startMs = startMs
        self.endMs = endMs
        self.similarity = similarity
        self.isOverlapping = isOverlapping
        self.isNewSpeaker = isNewSpeaker
    }
}

public struct QwenAudio4DiarizationTracker: Sendable, Equatable {
    public let config: QwenAudio4DiarizationConfig
    private var prototypes: [[Float]] = []
    public private(set) var segments: [QwenAudio4DiarizationSegment] = []
    private var lastStartMs: Double = 0
    private var maxEndMs: Double = 0

    public var activeSpeakerCount: Int { prototypes.count }

    public init(config: QwenAudio4DiarizationConfig = QwenAudio4DiarizationConfig()) throws(BasaltError) {
        self.config = try config.validated()
    }

    public mutating func reset() {
        prototypes.removeAll()
        segments.removeAll()
        lastStartMs = 0
        maxEndMs = 0
    }

    public mutating func assign(
        embedding: [Float],
        startMs: Double,
        endMs: Double
    ) throws(BasaltError) -> QwenAudio4DiarizationSegment {
        guard embedding.count == config.embeddingDim else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: expected embeddingDim \(config.embeddingDim), got \(embedding.count)")
        }
        try validateTimestamps(startMs: startMs, endMs: endMs)
        let unit = try QwenAudio4ASRContextAndDiarizationCore.l2Normalized(embedding)
        let overlapping = !segments.isEmpty && startMs < maxEndMs
        let (speakerIdx, similarity, isNew) = try matchOrAllocateSpeaker(unit)
        lastStartMs = startMs
        maxEndMs = max(maxEndMs, endMs)
        let segment = QwenAudio4DiarizationSegment(
            speakerIndex: speakerIdx,
            startMs: startMs,
            endMs: endMs,
            similarity: similarity,
            isOverlapping: overlapping,
            isNewSpeaker: isNew
        )
        segments.append(segment)
        return segment
    }

    private func validateTimestamps(startMs: Double, endMs: Double) throws(BasaltError) {
        guard startMs.isFinite, endMs.isFinite, startMs >= 0, endMs > startMs else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: timestamps must be finite with 0 <= startMs < endMs")
        }
        if !segments.isEmpty, startMs < lastStartMs {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: non-monotonic startMs \(startMs) < \(lastStartMs)")
        }
    }

    private mutating func matchOrAllocateSpeaker(
        _ unit: [Float]
    ) throws(BasaltError) -> (index: Int, similarity: Float, isNew: Bool) {
        var bestIdx = -1
        var bestSim: Float = -.infinity
        for (idx, proto) in prototypes.enumerated() {
            let sim = try QwenAudio4ASRContextAndDiarizationCore.cosineSimilarity(unit, proto)
            if sim > bestSim {
                bestSim = sim
                bestIdx = idx
            }
        }
        if bestIdx >= 0 && bestSim >= config.similarityThreshold {
            updatePrototype(at: bestIdx, with: unit)
            return (bestIdx, bestSim, false)
        }
        if prototypes.count < config.maxSpeakers {
            let newIdx = prototypes.count
            prototypes.append(unit)
            return (newIdx, 1.0, true)
        }
        updatePrototype(at: bestIdx, with: unit)
        return (bestIdx, bestSim, false)
    }

    private mutating func updatePrototype(at index: Int, with unit: [Float]) {
        let alpha = Double(config.prototypeEMAWeight)
        guard alpha > 0 else { return }
        let keep = 1.0 - alpha
        var blended = prototypes[index]
        for i in 0 ..< blended.count {
            blended[i] = Float(keep * Double(blended[i]) + alpha * Double(unit[i]))
        }
        if let normalized = try? QwenAudio4ASRContextAndDiarizationCore.l2Normalized(blended) {
            prototypes[index] = normalized
        }
    }
}

public enum QwenAudio4ASRContextAndDiarizationCore: Sendable {
    public static let supportedLanguageCount = 153
    public static let defaultMaxContextEntries = 128
    public static let maxAllowedContextEntries = 512
    public static let maxEntryScalarLength = 128
    public static let maxHotwordBoost: Float = 12.0
    public static let defaultMaxSpeakers = 8
    public static let maxAllowedSpeakers = 32
    public static let minNormSquared: Double = 1e-12

    public static func buildContextBiasPlan(
        entries: [QwenAudio4ASRContextEntry],
        maxContextEntries: Int = defaultMaxContextEntries,
        vocabSize: Int? = nil,
        languageTag: String? = nil
    ) throws(BasaltError) -> QwenAudio4ASRContextBiasPlan {
        guard (1 ... maxAllowedContextEntries).contains(maxContextEntries) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: maxContextEntries must be in 1...\(maxAllowedContextEntries)")
        }
        guard !entries.isEmpty else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: context biasing requires at least one entry")
        }
        guard entries.count <= maxContextEntries else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: context entry count (\(entries.count)) exceeds maxContextEntries (\(maxContextEntries))")
        }
        if let vocabSize, vocabSize <= 0 {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: vocabSize must be positive")
        }
        let cleanLang = try validateOptionalLanguageTag(languageTag)
        var dedupIndex: [String: Int] = [:]
        var sanitized: [QwenAudio4ASRContextEntry] = []
        var boosts: [Int: Float] = [:]
        for entry in entries {
            let cleanEntry = try sanitizeContextEntry(entry, vocabSize: vocabSize)
            for tokenId in cleanEntry.tokenIds {
                boosts[tokenId] = max(boosts[tokenId] ?? 0, cleanEntry.boost)
            }
            let dedupKey = "\(cleanEntry.source.rawValue):\(cleanEntry.phrase.lowercased())"
            if let existingIdx = dedupIndex[dedupKey] {
                let prev = sanitized[existingIdx]
                let mergedTokens = Array(Set(prev.tokenIds + cleanEntry.tokenIds)).sorted()
                sanitized[existingIdx] = QwenAudio4ASRContextEntry(
                    phrase: prev.phrase,
                    tokenIds: mergedTokens,
                    boost: max(prev.boost, cleanEntry.boost),
                    source: prev.source
                )
            } else {
                dedupIndex[dedupKey] = sanitized.count
                sanitized.append(cleanEntry)
            }
        }
        return QwenAudio4ASRContextBiasPlan(
            languageTag: cleanLang,
            entries: sanitized,
            tokenLogitBoosts: boosts,
            maxContextEntries: maxContextEntries
        )
    }

    public static func applyHotwordLogitBiasReference(
        logits: [Float],
        boosts: [Int: Float]
    ) throws(BasaltError) -> [Float] {
        guard !logits.isEmpty else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: logits must be non-empty")
        }
        guard logits.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        var biased = logits
        for (tokenId, boost) in boosts {
            guard (0 ..< logits.count).contains(tokenId) else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: hotword tokenId \(tokenId) out of bounds for vocab \(logits.count)")
            }
            guard boost.isFinite, boost >= 0, boost <= maxHotwordBoost else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: hotword boost \(boost) outside 0...\(maxHotwordBoost)")
            }
            let sum = biased[tokenId] + boost
            guard sum.isFinite else { throw .nonFiniteLogits }
            biased[tokenId] = sum
        }
        return biased
    }

    public static func l2Normalized(_ vector: [Float]) throws(BasaltError) -> [Float] {
        guard !vector.isEmpty else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embedding must be non-empty")
        }
        var normSq = 0.0
        for value in vector {
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embedding contains non-finite value")
            }
            normSq += Double(value) * Double(value)
        }
        guard normSq > minNormSquared, normSq.isFinite else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embedding has near-zero or non-finite L2 norm")
        }
        let invNorm = 1.0 / normSq.squareRoot()
        return vector.map { Float(Double($0) * invNorm) }
    }

    public static func cosineSimilarity(_ lhs: [Float], _ rhs: [Float]) throws(BasaltError) -> Float {
        guard !lhs.isEmpty, lhs.count == rhs.count else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embeddings must be non-empty and match in length")
        }
        var dot = 0.0
        var lhsNormSq = 0.0
        var rhsNormSq = 0.0
        for i in 0 ..< lhs.count {
            let a = lhs[i]
            let b = rhs[i]
            guard a.isFinite, b.isFinite else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: embeddings must contain only finite values")
            }
            dot += Double(a) * Double(b)
            lhsNormSq += Double(a) * Double(a)
            rhsNormSq += Double(b) * Double(b)
        }
        guard lhsNormSq > minNormSquared, rhsNormSq > minNormSquared else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: zero-norm embedding cannot be scored")
        }
        let sim = dot / (lhsNormSq.squareRoot() * rhsNormSq.squareRoot())
        guard sim.isFinite else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr diarization: cosine similarity is non-finite")
        }
        return Float(min(1.0, max(-1.0, sim)))
    }

    private static func validateOptionalLanguageTag(_ raw: String?) throws(BasaltError) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.unicodeScalars.count >= 2, trimmed.unicodeScalars.count <= 32 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: languageTag must be 2...32 characters")
        }
        let valid = trimmed.unicodeScalars.allSatisfy { s in
            (s.value >= 65 && s.value <= 90)
                || (s.value >= 97 && s.value <= 122)
                || (s.value >= 48 && s.value <= 57)
                || s == "-" || s == "_"
        }
        guard valid else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: languageTag '\(trimmed)' contains invalid characters")
        }
        return trimmed
    }

    private static func sanitizeContextEntry(
        _ entry: QwenAudio4ASRContextEntry,
        vocabSize: Int?
    ) throws(BasaltError) -> QwenAudio4ASRContextEntry {
        let filteredScalars = entry.phrase.unicodeScalars.filter { !CharacterSet.controlCharacters.contains($0) }
        let cleanPhrase = String(String.UnicodeScalarView(filteredScalars)).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanPhrase.isEmpty, cleanPhrase.unicodeScalars.count <= maxEntryScalarLength else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: context phrase must be 1...\(maxEntryScalarLength) non-control scalars")
        }
        guard entry.boost.isFinite, entry.boost > 0, entry.boost <= maxHotwordBoost else {
            throw .invalidRequestStructure(details: "qwen_audio_4_asr: context boost \(entry.boost) outside (0, \(maxHotwordBoost)]")
        }
        for tokenId in entry.tokenIds {
            guard tokenId >= 0 else {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: negative hotword tokenId \(tokenId)")
            }
            if let vocabSize, tokenId >= vocabSize {
                throw .invalidRequestStructure(details: "qwen_audio_4_asr: hotword tokenId \(tokenId) exceeds vocabSize \(vocabSize)")
            }
        }
        return QwenAudio4ASRContextEntry(
            phrase: cleanPhrase,
            tokenIds: entry.tokenIds,
            boost: entry.boost,
            source: entry.source
        )
    }
}
