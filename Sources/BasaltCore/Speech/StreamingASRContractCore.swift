import Foundation

public enum StreamingASRBackendKind: String, Sendable, Codable, Equatable, CaseIterable {
    case tinyASRZipformerINT4CPU = "tinyasr_zipformer_int4_cpu"
    case mlxBatch = "mlx_batch"

    public var isCPUOnly: Bool {
        switch self {
        case .tinyASRZipformerINT4CPU: true
        case .mlxBatch: false
        }
    }

    public var maxAllowedCPUThreads: Int {
        switch self {
        case .tinyASRZipformerINT4CPU: 4
        case .mlxBatch: 8
        }
    }

    public var defaultCPUThreads: Int {
        switch self {
        case .tinyASRZipformerINT4CPU: 2
        case .mlxBatch: 4
        }
    }
}

public struct StreamingASRAudioFormat: Sendable, Codable, Equatable {
    public static let requiredSampleRateHz = 16_000
    public static let requiredChannels = 1
    public static let minChunkDurationMs = 20
    public static let maxChunkDurationMs = 4_000

    public var sampleRateHz: Int
    public var channels: Int
    public var chunkDurationMs: Int

    public var chunkSampleCount: Int { (sampleRateHz * chunkDurationMs) / 1_000 }
    public var chunkDurationSeconds: Double { Double(chunkDurationMs) / 1_000.0 }

    public init(sampleRateHz: Int = 16_000, channels: Int = 1, chunkDurationMs: Int = 320) {
        self.sampleRateHz = sampleRateHz
        self.channels = channels
        self.chunkDurationMs = chunkDurationMs
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard sampleRateHz == Self.requiredSampleRateHz else {
            throw .invalidRequestStructure(details: "streaming ASR requires 16000 Hz audio, got \(sampleRateHz) Hz")
        }
        guard channels == Self.requiredChannels else {
            throw .invalidRequestStructure(details: "streaming ASR requires mono audio, got \(channels) channels")
        }
        guard (Self.minChunkDurationMs ... Self.maxChunkDurationMs).contains(chunkDurationMs) else {
            throw .invalidRequestStructure(details: "chunkDurationMs must be in 20...4000, got \(chunkDurationMs)")
        }
        return self
    }
}

public struct StreamingASREndOfTurnPolicy: Sendable, Codable, Equatable {
    public static let maxSilenceSeconds = 30.0
    public static let maxHoldChunks = 64

    public var vadSpeechThreshold: Float
    public var vadSilenceThreshold: Float
    public var minSpeechSeconds: Double
    public var endOfTurnSilenceSeconds: Double
    public var minHoldChunks: Int

    public init(
        vadSpeechThreshold: Float = 0.50, vadSilenceThreshold: Float = 0.35,
        minSpeechSeconds: Double = 0.16, endOfTurnSilenceSeconds: Double = 0.70, minHoldChunks: Int = 2
    ) {
        self.vadSpeechThreshold = vadSpeechThreshold
        self.vadSilenceThreshold = vadSilenceThreshold
        self.minSpeechSeconds = minSpeechSeconds
        self.endOfTurnSilenceSeconds = endOfTurnSilenceSeconds
        self.minHoldChunks = minHoldChunks
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard vadSpeechThreshold.isFinite, (0.05 ... 1.0).contains(vadSpeechThreshold) else {
            throw .invalidRequestStructure(details: "vadSpeechThreshold must be finite in 0.05...1.0")
        }
        guard vadSilenceThreshold.isFinite, (0.0 ... 1.0).contains(vadSilenceThreshold) else {
            throw .invalidRequestStructure(details: "vadSilenceThreshold must be finite in 0.0...1.0")
        }
        guard vadSilenceThreshold <= vadSpeechThreshold else {
            throw .invalidRequestStructure(details: "vadSilenceThreshold must not exceed vadSpeechThreshold")
        }
        guard minSpeechSeconds.isFinite, minSpeechSeconds > 0, minSpeechSeconds <= Self.maxSilenceSeconds else {
            throw .invalidRequestStructure(details: "minSpeechSeconds must be finite in (0, 30]")
        }
        guard endOfTurnSilenceSeconds.isFinite, endOfTurnSilenceSeconds > 0, endOfTurnSilenceSeconds <= Self.maxSilenceSeconds else {
            throw .invalidRequestStructure(details: "endOfTurnSilenceSeconds must be finite in (0, 30]")
        }
        guard (1 ... Self.maxHoldChunks).contains(minHoldChunks) else {
            throw .invalidRequestStructure(details: "minHoldChunks must be in 1...64, got \(minHoldChunks)")
        }
        return self
    }
}

public struct StreamingASRConfig: Sendable, Codable, Equatable {
    private static let disallowedLanguageTags: Set<String> = ["auto", "multi", "multilingual", "und"]

    public var backend: StreamingASRBackendKind
    public var audioFormat: StreamingASRAudioFormat
    public var language: String
    public var endOfTurn: StreamingASREndOfTurnPolicy
    public var maxCPUThreads: Int

    public var sampleRateHz: Int { audioFormat.sampleRateHz }
    public var channels: Int { audioFormat.channels }
    public var chunkDurationMs: Int { audioFormat.chunkDurationMs }
    public var chunkSampleCount: Int { audioFormat.chunkSampleCount }

    public init(
        backend: StreamingASRBackendKind = .tinyASRZipformerINT4CPU,
        audioFormat: StreamingASRAudioFormat = StreamingASRAudioFormat(),
        language: String = "en",
        endOfTurn: StreamingASREndOfTurnPolicy = StreamingASREndOfTurnPolicy(),
        maxCPUThreads: Int = 2
    ) {
        self.backend = backend; self.audioFormat = audioFormat; self.language = language
        self.endOfTurn = endOfTurn; self.maxCPUThreads = maxCPUThreads
    }

    public static func validatedLanguageCode(_ raw: String) throws(BasaltError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "streaming ASR requires a single non-empty language code")
        }
        let normalized = trimmed.lowercased()
        guard !disallowedLanguageTags.contains(normalized) else {
            throw .invalidRequestStructure(details: "streaming ASR requires one explicit language per session, got '\(trimmed.prefix(16))'")
        }
        guard trimmed.wholeMatch(of: /[A-Za-z]{2,3}(-[A-Za-z0-9]{2,4})?/) != nil else {
            throw .invalidRequestStructure(details: "language must be one ISO-639-1/BCP-47 code such as en or en-US, got '\(trimmed.prefix(16))'")
        }
        return normalized
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        let validFormat = try audioFormat.validated()
        let validEndOfTurn = try endOfTurn.validated()
        let validLanguage = try Self.validatedLanguageCode(language)
        let threadCap = backend.maxAllowedCPUThreads
        guard (1 ... threadCap).contains(maxCPUThreads) else {
            throw .invalidRequestStructure(details: "maxCPUThreads for \(backend.rawValue) must be in 1...\(threadCap), got \(maxCPUThreads)")
        }
        return StreamingASRConfig(
            backend: backend, audioFormat: validFormat, language: validLanguage,
            endOfTurn: validEndOfTurn, maxCPUThreads: maxCPUThreads
        )
    }
}

public struct StreamingASRAudioChunk: Sendable, Equatable {
    public static let maxChunkSeconds = 30.0

    public let samples: [Float]
    public let sampleRateHz: Int
    public let channels: Int

    public var durationSeconds: Double { Double(samples.count) / Double(sampleRateHz) }

    public init(
        samples: [Float],
        sampleRateHz: Int = StreamingASRAudioFormat.requiredSampleRateHz,
        channels: Int = StreamingASRAudioFormat.requiredChannels
    ) throws(BasaltError) {
        guard sampleRateHz == StreamingASRAudioFormat.requiredSampleRateHz else {
            throw .invalidRequestStructure(details: "streaming ASR requires 16000 Hz audio, got \(sampleRateHz) Hz")
        }
        guard channels == StreamingASRAudioFormat.requiredChannels else {
            throw .invalidRequestStructure(details: "streaming ASR requires mono audio, got \(channels) channels")
        }
        guard !samples.isEmpty else {
            throw .invalidRequestStructure(details: "streaming ASR audio chunk must not be empty")
        }
        let maxSamples = Int(Self.maxChunkSeconds) * StreamingASRAudioFormat.requiredSampleRateHz
        guard samples.count <= maxSamples else {
            throw .invalidRequestStructure(details: "streaming ASR audio chunk has \(samples.count) samples, over \(maxSamples)")
        }
        for sample in samples {
            guard sample.isFinite else {
                throw .invalidRequestStructure(details: "streaming ASR audio chunk contains non-finite samples")
            }
        }
        self.samples = samples
        self.sampleRateHz = sampleRateHz
        self.channels = channels
    }
}

public struct StreamingWordTimestamp: Sendable, Codable, Equatable {
    public let word: String
    public let startSeconds: Double
    public let endSeconds: Double
    public let confidence: Float
    public let isCommitted: Bool

    public var durationSeconds: Double { max(0, endSeconds - startSeconds) }

    public init(
        word: String, startSeconds: Double, endSeconds: Double,
        confidence: Float = 1.0, isCommitted: Bool = false
    ) {
        let cleanStart = startSeconds.isFinite ? max(0, startSeconds) : 0
        let cleanEnd = endSeconds.isFinite ? max(cleanStart, endSeconds) : cleanStart
        self.word = word
        self.startSeconds = cleanStart
        self.endSeconds = cleanEnd
        self.confidence = confidence.isFinite ? min(1, max(0, confidence)) : 0
        self.isCommitted = isCommitted
    }

    public func toWordTimestamp() -> WordTimestamp {
        WordTimestamp(word: word, start: startSeconds, end: endSeconds, probability: confidence)
    }

    func clamped(toFloor floorSeconds: Double, committed: Bool) -> StreamingWordTimestamp {
        let floor = floorSeconds.isFinite ? max(0, floorSeconds) : 0
        let start = max(floor, startSeconds)
        return StreamingWordTimestamp(word: word, startSeconds: start, endSeconds: max(start, endSeconds), confidence: confidence, isCommitted: committed)
    }
}

public enum StreamingASRHypothesisMode: String, Sendable, Codable, Equatable {
    case fullUtterance
    case incrementalDelta
}

public struct StreamingASRHypothesis: Sendable, Codable, Equatable {
    public let words: [StreamingWordTimestamp]
    public let speechProbability: Float?
    public let isFinal: Bool
    public let mode: StreamingASRHypothesisMode

    public init(
        words: [StreamingWordTimestamp] = [], speechProbability: Float? = nil,
        isFinal: Bool = false, mode: StreamingASRHypothesisMode = .fullUtterance
    ) {
        self.words = words; self.speechProbability = speechProbability
        self.isFinal = isFinal; self.mode = mode
    }
}

public struct StreamingASRTelemetry: Sendable, Codable, Equatable {
    public let audioSecondsProcessed: Double
    public let wallSecondsElapsed: Double
    public let chunksProcessed: Int
    public let committedWordCount: Int
    public let pendingWordCount: Int

    public var realTimeFactor: Double {
        guard audioSecondsProcessed > 0 else { return 0 }
        let ratio = wallSecondsElapsed / audioSecondsProcessed
        return ratio.isFinite ? max(0, ratio) : 0
    }

    public var isFasterThanRealTime: Bool { audioSecondsProcessed > 0 && realTimeFactor < 1.0 }

    public init(
        audioSecondsProcessed: Double = 0, wallSecondsElapsed: Double = 0,
        chunksProcessed: Int = 0, committedWordCount: Int = 0, pendingWordCount: Int = 0
    ) {
        self.audioSecondsProcessed = audioSecondsProcessed.isFinite ? max(0, audioSecondsProcessed) : 0
        self.wallSecondsElapsed = wallSecondsElapsed.isFinite ? max(0, wallSecondsElapsed) : 0
        self.chunksProcessed = max(0, chunksProcessed)
        self.committedWordCount = max(0, committedWordCount)
        self.pendingWordCount = max(0, pendingWordCount)
    }
}

public enum StreamingASRResetReason: String, Sendable, Codable, Equatable {
    case manual
    case languageChanged
    case endOfTurnCompleted
}

public enum StreamingASREvent: Sendable, Codable, Equatable {
    case partial(epoch: UInt64, words: [StreamingWordTimestamp], telemetry: StreamingASRTelemetry)
    case commit(epoch: UInt64, newlyCommitted: [StreamingWordTimestamp], transcript: String, telemetry: StreamingASRTelemetry)
    case endOfTurn(epoch: UInt64, turnIndex: Int, committedWords: [StreamingWordTimestamp], transcript: String, trailingSilenceSeconds: Double, telemetry: StreamingASRTelemetry)
    case sessionReset(epoch: UInt64, language: String, reason: StreamingASRResetReason)
}

public struct StreamingASRTranscriptSnapshot: Sendable, Codable, Equatable {
    public let sessionEpoch: UInt64
    public let language: String
    public let committedWords: [StreamingWordTimestamp]
    public let unstableWords: [StreamingWordTimestamp]
    public let telemetry: StreamingASRTelemetry

    public var allWords: [StreamingWordTimestamp] { committedWords + unstableWords }
    public var committedText: String { committedWords.map(\.word).joined(separator: " ") }
    public var fullText: String { allWords.map(\.word).joined(separator: " ") }

    public init(
        sessionEpoch: UInt64, language: String,
        committedWords: [StreamingWordTimestamp], unstableWords: [StreamingWordTimestamp],
        telemetry: StreamingASRTelemetry
    ) {
        self.sessionEpoch = sessionEpoch; self.language = language
        self.committedWords = committedWords; self.unstableWords = unstableWords
        self.telemetry = telemetry
    }

    public func toTranscription() -> Transcription {
        let words = allWords
        let text = fullText
        let segments: [Transcription.Segment]
        if let first = words.first, let last = words.last, !text.isEmpty {
            segments = [Transcription.Segment(start: first.startSeconds, end: last.endSeconds, text: text)]
        } else {
            segments = []
        }
        return Transcription(text: text, language: language, segments: segments, words: words.map { $0.toWordTimestamp() })
    }
}

public struct StreamingASRTranscriptReducer: Sendable, Equatable {
    public private(set) var config: StreamingASRConfig
    public private(set) var sessionEpoch: UInt64 = 1
    public private(set) var committedWords: [StreamingWordTimestamp] = []
    public private(set) var unstableWords: [StreamingWordTimestamp] = []
    public private(set) var completedTurnCount: Int = 0
    public private(set) var isSpeaking: Bool = false
    public private(set) var speechSecondsInTurn: Double = 0
    public private(set) var trailingSilenceSeconds: Double = 0
    public private(set) var consecutiveSilentChunks: Int = 0
    public private(set) var audioSecondsProcessed: Double = 0
    public private(set) var wallSecondsElapsed: Double = 0
    public private(set) var chunksProcessed: Int = 0
    private var turnCommittedStartIndex: Int = 0

    public var telemetry: StreamingASRTelemetry {
        StreamingASRTelemetry(
            audioSecondsProcessed: audioSecondsProcessed, wallSecondsElapsed: wallSecondsElapsed,
            chunksProcessed: chunksProcessed, committedWordCount: committedWords.count, pendingWordCount: unstableWords.count
        )
    }

    public var snapshot: StreamingASRTranscriptSnapshot {
        StreamingASRTranscriptSnapshot(
            sessionEpoch: sessionEpoch, language: config.language,
            committedWords: committedWords, unstableWords: unstableWords, telemetry: telemetry
        )
    }

    public var monotonicFloorSeconds: Double { committedWords.last?.endSeconds ?? 0 }

    public init(config: StreamingASRConfig = StreamingASRConfig()) throws(BasaltError) {
        self.config = try config.validated()
    }

    public func validateSessionLanguage(_ requestedLanguage: String?) throws(BasaltError) {
        guard let requestedLanguage else { return }
        let normalized = try StreamingASRConfig.validatedLanguageCode(requestedLanguage)
        guard normalized == config.language else {
            throw .invalidRequestStructure(details: "session locked to '\(config.language)'; reset to switch to '\(normalized)'")
        }
    }

    public mutating func ingest(
        hypothesis: StreamingASRHypothesis,
        audioDurationSeconds: Double,
        wallDurationSeconds: Double,
        vadProbability: Float
    ) -> [StreamingASREvent] {
        let cleanAudio = audioDurationSeconds.isFinite ? max(0, audioDurationSeconds) : 0
        audioSecondsProcessed += cleanAudio
        wallSecondsElapsed += wallDurationSeconds.isFinite ? max(0, wallDurationSeconds) : 0
        chunksProcessed += 1

        var newlyCommitted = mergeWords(from: hypothesis, forceFinal: false)
        let hysteresis = advanceTurnHysteresis(vadProbability: vadProbability, audioDurationSeconds: cleanAudio)
        let shouldFinalize = hypothesis.isFinal || hysteresis.triggered
        if shouldFinalize, !unstableWords.isEmpty {
            newlyCommitted.append(contentsOf: promoteRemainingUnstableWords())
        }
        return buildTurnEvents(newlyCommitted: newlyCommitted, shouldFinalize: shouldFinalize, silenceSeconds: hysteresis.silenceSeconds)
    }

    public mutating func flush(hypothesis: StreamingASRHypothesis? = nil, wallDurationSeconds: Double = 0) -> [StreamingASREvent] {
        wallSecondsElapsed += wallDurationSeconds.isFinite ? max(0, wallDurationSeconds) : 0
        var newlyCommitted: [StreamingWordTimestamp] = []
        if let hypothesis {
            newlyCommitted.append(contentsOf: mergeWords(from: hypothesis, forceFinal: true))
        }
        if !unstableWords.isEmpty {
            newlyCommitted.append(contentsOf: promoteRemainingUnstableWords())
        }
        return buildTurnEvents(newlyCommitted: newlyCommitted, shouldFinalize: true, silenceSeconds: trailingSilenceSeconds)
    }

    public mutating func reset(language: String? = nil, reason: StreamingASRResetReason = .manual) throws(BasaltError) -> StreamingASREvent {
        if let language {
            config.language = try StreamingASRConfig.validatedLanguageCode(language)
        }
        sessionEpoch &+= 1
        committedWords.removeAll()
        unstableWords.removeAll()
        completedTurnCount = 0
        turnCommittedStartIndex = 0
        resetTurnHysteresisState()
        audioSecondsProcessed = 0
        wallSecondsElapsed = 0
        chunksProcessed = 0
        return .sessionReset(epoch: sessionEpoch, language: config.language, reason: reason)
    }
}

extension StreamingASRTranscriptReducer {
    private mutating func mergeWords(from hypothesis: StreamingASRHypothesis, forceFinal: Bool) -> [StreamingWordTimestamp] {
        let cleaned = sanitizedWords(hypothesis.words)
        let finalizeAll = forceFinal || hypothesis.isFinal
        if cleaned.isEmpty {
            switch hypothesis.mode {
            case .incrementalDelta:
                return finalizeAll ? promoteRemainingUnstableWords() : []
            case .fullUtterance:
                if finalizeAll { return promoteRemainingUnstableWords() }
                unstableWords.removeAll()
                return []
            }
        }
        let suffix = suffixWords(from: cleaned, mode: hypothesis.mode)
        var newlyCommitted: [StreamingWordTimestamp] = []
        var floor = monotonicFloorSeconds
        var index = 0
        while index < suffix.count, finalizeAll || suffix[index].isCommitted {
            let stamped = suffix[index].clamped(toFloor: floor, committed: true)
            committedWords.append(stamped)
            newlyCommitted.append(stamped)
            floor = stamped.endSeconds
            index += 1
        }
        var nextUnstable: [StreamingWordTimestamp] = []
        while index < suffix.count {
            let stamped = suffix[index].clamped(toFloor: floor, committed: false)
            nextUnstable.append(stamped)
            floor = stamped.endSeconds
            index += 1
        }
        unstableWords = nextUnstable
        return newlyCommitted
    }

    private mutating func promoteRemainingUnstableWords() -> [StreamingWordTimestamp] {
        guard !unstableWords.isEmpty else { return [] }
        var floor = monotonicFloorSeconds
        var promoted: [StreamingWordTimestamp] = []
        promoted.reserveCapacity(unstableWords.count)
        for word in unstableWords {
            let stamped = word.clamped(toFloor: floor, committed: true)
            committedWords.append(stamped)
            promoted.append(stamped)
            floor = stamped.endSeconds
        }
        unstableWords.removeAll()
        return promoted
    }

    private func suffixWords(from cleaned: [StreamingWordTimestamp], mode: StreamingASRHypothesisMode) -> [StreamingWordTimestamp] {
        switch mode {
        case .incrementalDelta:
            return cleaned
        case .fullUtterance:
            guard cleaned.count > committedWords.count else { return [] }
            return Array(cleaned[committedWords.count...])
        }
    }

    private func sanitizedWords(_ raw: [StreamingWordTimestamp]) -> [StreamingWordTimestamp] {
        var output: [StreamingWordTimestamp] = []
        output.reserveCapacity(raw.count)
        for item in raw {
            let trimmed = item.word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            output.append(StreamingWordTimestamp(
                word: trimmed, startSeconds: item.startSeconds, endSeconds: item.endSeconds,
                confidence: item.confidence, isCommitted: item.isCommitted
            ))
        }
        return output
    }
}

extension StreamingASRTranscriptReducer {
    private mutating func advanceTurnHysteresis(
        vadProbability: Float,
        audioDurationSeconds: Double
    ) -> (triggered: Bool, silenceSeconds: Double) {
        let cleanVAD: Float = vadProbability.isFinite ? min(1, max(0, vadProbability)) : 0
        let policy = config.endOfTurn
        if isSpeaking {
            if cleanVAD < policy.vadSilenceThreshold { isSpeaking = false }
        } else if cleanVAD >= policy.vadSpeechThreshold {
            isSpeaking = true
        }
        if isSpeaking {
            speechSecondsInTurn += audioDurationSeconds
            trailingSilenceSeconds = 0
            consecutiveSilentChunks = 0
            return (false, 0)
        }
        guard speechSecondsInTurn + 1e-9 >= policy.minSpeechSeconds else {
            trailingSilenceSeconds = 0
            consecutiveSilentChunks = 0
            return (false, 0)
        }
        trailingSilenceSeconds += audioDurationSeconds
        consecutiveSilentChunks += 1
        let reachedSilence = trailingSilenceSeconds + 1e-9 >= policy.endOfTurnSilenceSeconds
        return (reachedSilence && consecutiveSilentChunks >= policy.minHoldChunks, trailingSilenceSeconds)
    }

    private mutating func buildTurnEvents(
        newlyCommitted: [StreamingWordTimestamp],
        shouldFinalize: Bool,
        silenceSeconds: Double
    ) -> [StreamingASREvent] {
        var events: [StreamingASREvent] = []
        let currentTelemetry = telemetry
        if !newlyCommitted.isEmpty {
            let transcript = committedWords.map(\.word).joined(separator: " ")
            events.append(.commit(epoch: sessionEpoch, newlyCommitted: newlyCommitted, transcript: transcript, telemetry: currentTelemetry))
        }
        if !unstableWords.isEmpty {
            events.append(.partial(epoch: sessionEpoch, words: unstableWords, telemetry: currentTelemetry))
        }
        let hasTurnContent = committedWords.count > turnCommittedStartIndex
            || speechSecondsInTurn + 1e-9 >= config.endOfTurn.minSpeechSeconds
        if shouldFinalize, hasTurnContent {
            let turnWords = Array(committedWords[turnCommittedStartIndex...])
            completedTurnCount += 1
            turnCommittedStartIndex = committedWords.count
            resetTurnHysteresisState()
            events.append(.endOfTurn(
                epoch: sessionEpoch, turnIndex: completedTurnCount, committedWords: turnWords,
                transcript: turnWords.map(\.word).joined(separator: " "),
                trailingSilenceSeconds: silenceSeconds, telemetry: telemetry
            ))
        }
        return events
    }

    private mutating func resetTurnHysteresisState() {
        isSpeaking = false
        speechSecondsInTurn = 0
        trailingSilenceSeconds = 0
        consecutiveSilentChunks = 0
    }
}
