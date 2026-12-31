import Foundation

public enum QwenAudioLanguageCatalog: Sendable {
    public static let supportedCount = 153

    public static let supportedCodes: Set<String> = [
        "af", "ak", "am", "ar", "as", "ast", "az", "ba", "be", "bg",
        "bm", "bn", "bo", "br", "bs", "ca", "ce", "ceb", "ckb", "cmn",
        "cs", "cv", "cy", "da", "de", "dz", "ee", "el", "en", "eo",
        "es", "et", "eu", "fa", "ff", "fi", "fil", "fo", "fr", "fy",
        "ga", "gd", "gl", "gn", "gu", "ha", "hak", "haw", "he", "hi",
        "hr", "ht", "hu", "hy", "id", "ig", "ilo", "is", "it", "ja",
        "jv", "ka", "kab", "kam", "kea", "kk", "km", "kn", "ko", "ks",
        "ku", "ky", "la", "lb", "lg", "ln", "lo", "lt", "luo", "lv",
        "mg", "mi", "min", "mk", "ml", "mn", "mr", "ms", "mt", "my",
        "nan", "ne", "nl", "no", "nso", "ny", "oc", "om", "or", "os",
        "pa", "pap", "pl", "ps", "pt", "qu", "rn", "ro", "ru", "rw",
        "sa", "sah", "sc", "scn", "sd", "sg", "si", "sk", "sl", "sm",
        "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw", "ta",
        "te", "tg", "th", "ti", "tk", "tl", "tn", "tr", "ts", "tt",
        "tw", "ug", "uk", "ur", "uz", "vi", "wuu", "xh", "yi", "yo",
        "yue", "zh", "zu",
    ]

    public static let aliases: [String: String] = [
        "arabic": "ar", "bengali": "bn", "cantonese": "yue", "chinese": "zh",
        "czech": "cs", "danish": "da", "dutch": "nl", "english": "en",
        "filipino": "fil", "finnish": "fi", "french": "fr", "german": "de",
        "greek": "el", "hakka": "hak", "hebrew": "he", "hindi": "hi",
        "hungarian": "hu", "indonesian": "id", "italian": "it", "japanese": "ja",
        "kazakh": "kk", "korean": "ko", "malay": "ms", "mandarin": "cmn",
        "minnan": "nan", "mongolian": "mn", "norwegian": "no", "persian": "fa",
        "polish": "pl", "portuguese": "pt", "romanian": "ro", "russian": "ru",
        "spanish": "es", "swahili": "sw", "swedish": "sv", "tagalog": "tl",
        "tamil": "ta", "telugu": "te", "thai": "th", "tibetan": "bo",
        "turkish": "tr", "ukrainian": "uk", "urdu": "ur", "uyghur": "ug",
        "uzbek": "uz", "vietnamese": "vi", "wu": "wuu",
    ]

    public static func normalize(_ raw: String?) throws(BasaltError) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 64 else {
            throw .invalidRequestStructure(details: "qwen audio language must be 1...64 characters")
        }
        let lower = trimmed.lowercased()
        if lower == "auto" { return nil }
        if let mapped = aliases[lower] { return mapped }
        let parts = lower.split(omittingEmptySubsequences: false) { $0 == "-" || $0 == "_" }
        guard (1 ... 3).contains(parts.count) else {
            throw .invalidRequestStructure(details: "qwen audio language '\(trimmed.prefix(32))' has invalid BCP-47 structure")
        }
        for part in parts {
            guard (2 ... 8).contains(part.count), part.unicodeScalars.allSatisfy(isASCIIAlphaNumeric) else {
                throw .invalidRequestStructure(details: "qwen audio language '\(trimmed.prefix(32))' has invalid subtag")
            }
        }
        guard supportedCodes.contains(String(parts[0])) else {
            throw .invalidRequestStructure(details: "qwen audio language '\(trimmed.prefix(32))' outside \(supportedCount)-language catalog")
        }
        return parts.map(String.init).joined(separator: "-")
    }

    private static func isASCIIAlphaNumeric(_ scalar: Unicode.Scalar) -> Bool {
        (scalar >= "a" && scalar <= "z") || (scalar >= "0" && scalar <= "9")
    }
}

public struct QwenAudioTranscriptionOptions: Sendable, Codable, Equatable {
    public static let supportedLanguageCount = QwenAudioLanguageCatalog.supportedCount
    public static let maxGlossaryEntries = 256
    public static let maxGlossaryTermCharacters = 128
    public static let maxGlossaryTotalCharacters = 8_192
    public static let speakerRange = 1 ... 32
    public static let timestampSegmentMsRange = 10 ... 1_000
    public static let defaultTimestampSegmentMs = 80

    public var language: String?
    public var contextGlossary: [String]
    public var diarize: Bool
    public var maxSpeakers: Int
    public var wordTimestamps: Bool
    public var timestampSegmentMs: Int

    enum CodingKeys: String, CodingKey {
        case language, diarize
        case contextGlossary = "context_glossary"
        case maxSpeakers = "max_speakers"
        case wordTimestamps = "word_timestamps"
        case timestampSegmentMs = "timestamp_segment_ms"
    }

    public init(
        language: String? = nil,
        contextGlossary: [String] = [],
        diarize: Bool = false,
        maxSpeakers: Int = 2,
        wordTimestamps: Bool = true,
        timestampSegmentMs: Int = QwenAudioTranscriptionOptions.defaultTimestampSegmentMs
    ) {
        self.language = language
        self.contextGlossary = contextGlossary
        self.diarize = diarize
        self.maxSpeakers = maxSpeakers
        self.wordTimestamps = wordTimestamps
        self.timestampSegmentMs = timestampSegmentMs
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        language = try c.decodeIfPresent(String.self, forKey: .language)
        contextGlossary = try c.decodeIfPresent([String].self, forKey: .contextGlossary) ?? []
        diarize = try c.decodeIfPresent(Bool.self, forKey: .diarize) ?? false
        maxSpeakers = try c.decodeIfPresent(Int.self, forKey: .maxSpeakers) ?? 2
        wordTimestamps = try c.decodeIfPresent(Bool.self, forKey: .wordTimestamps) ?? true
        timestampSegmentMs = try c.decodeIfPresent(Int.self, forKey: .timestampSegmentMs) ?? Self.defaultTimestampSegmentMs
    }

    @discardableResult
    public func validated() throws(BasaltError) -> QwenAudioTranscriptionOptions {
        let normalizedLanguage = try QwenAudioLanguageCatalog.normalize(language)
        let cleanedGlossary = try Self.validateGlossary(contextGlossary)
        guard Self.speakerRange.contains(maxSpeakers) else {
            throw .invalidRequestStructure(details: "qwen audio max_speakers must be in \(Self.speakerRange), got \(maxSpeakers)")
        }
        guard Self.timestampSegmentMsRange.contains(timestampSegmentMs) else {
            throw .invalidRequestStructure(details: "qwen audio timestamp_segment_ms must be in \(Self.timestampSegmentMsRange), got \(timestampSegmentMs)")
        }
        return QwenAudioTranscriptionOptions(
            language: normalizedLanguage, contextGlossary: cleanedGlossary, diarize: diarize,
            maxSpeakers: maxSpeakers, wordTimestamps: wordTimestamps, timestampSegmentMs: timestampSegmentMs
        )
    }

    private static func validateGlossary(_ terms: [String]) throws(BasaltError) -> [String] {
        guard terms.count <= maxGlossaryEntries else {
            throw .invalidRequestStructure(details: "qwen audio context_glossary exceeds \(maxGlossaryEntries) terms")
        }
        var cleaned: [String] = []
        cleaned.reserveCapacity(terms.count)
        var seen: Set<String> = []
        seen.reserveCapacity(terms.count)
        var totalChars = 0
        for rawTerm in terms {
            let term = rawTerm.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !term.isEmpty, term.count <= maxGlossaryTermCharacters,
                  !term.unicodeScalars.contains(where: { $0.properties.generalCategory == .control }) else {
                throw .invalidRequestStructure(details: "qwen audio context_glossary terms must be 1...\(maxGlossaryTermCharacters) printable characters")
            }
            guard seen.insert(term.lowercased()).inserted else {
                throw .invalidRequestStructure(details: "qwen audio context_glossary contains duplicate '\(term.prefix(32))'")
            }
            totalChars += term.count
            guard totalChars <= maxGlossaryTotalCharacters else {
                throw .invalidRequestStructure(details: "qwen audio context_glossary exceeds \(maxGlossaryTotalCharacters) total characters")
            }
            cleaned.append(term)
        }
        return cleaned
    }
}

public enum QwenAudioPayloadAudio: Sendable {
    public static let targetSampleRate = 16_000
    public static let maxAudioDurationSeconds = 180.0
    public static let supportedFormats: Set<String> = ["wav", "pcm", "pcm_16k"]
    private static let maxBase64Bytes = ((AudioClip.maxBytes + 2) / 3) * 4

    public static func decode(
        base64Audio: String,
        format: String?,
        sampleRate: Int?
    ) throws(BasaltError) -> (samples16k: [Float], durationSeconds: Double) {
        let trimmed = base64Audio.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.utf8.count <= maxBase64Bytes else {
            throw .invalidRequestStructure(details: "qwen audio payload must be non-empty base64 within size limits")
        }
        guard let rawBytes = Data(base64Encoded: trimmed), !rawBytes.isEmpty else {
            throw .invalidRequestStructure(details: "qwen audio payload is not valid non-empty base64")
        }
        return try decodeRaw(rawBytes, format: format, sampleRate: sampleRate)
    }

    public static func decodeRaw(
        _ rawBytes: Data,
        format: String?,
        sampleRate: Int?
    ) throws(BasaltError) -> (samples16k: [Float], durationSeconds: Double) {
        guard !rawBytes.isEmpty, rawBytes.count <= AudioClip.maxBytes else {
            throw .invalidRequestStructure(details: "qwen audio bytes must be non-empty and at most \(AudioClip.maxBytes >> 20) MB")
        }
        let fmt = (format ?? "wav").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard supportedFormats.contains(fmt) else {
            throw .invalidRequestStructure(details: "qwen audio format must be wav, pcm, or pcm_16k")
        }
        let (samples, rate) = try decodeContainer(rawBytes: rawBytes, format: fmt, sampleRate: sampleRate)
        try validateDecodedSamples(samples, sampleRate: rate)
        let resampled = AudioChunk(samples: samples, sampleRate: rate).resampled(to: targetSampleRate).samples
        return (resampled, Double(resampled.count) / Double(targetSampleRate))
    }

    private static func decodeContainer(
        rawBytes: Data, format: String, sampleRate: Int?
    ) throws(BasaltError) -> ([Float], Int) {
        if format == "wav" {
            let wav = try WAVEncoder.decode(rawBytes)
            if let sampleRate, sampleRate != wav.sampleRate {
                throw .invalidRequestStructure(details: "qwen audio sample_rate (\(sampleRate)) disagrees with WAV header (\(wav.sampleRate))")
            }
            return (wav.samples, wav.sampleRate)
        }
        if format == "pcm_16k", let sampleRate, sampleRate != targetSampleRate {
            throw .invalidRequestStructure(details: "qwen audio format pcm_16k requires sample_rate \(targetSampleRate), got \(sampleRate)")
        }
        let rate = format == "pcm_16k" ? targetSampleRate : (sampleRate ?? targetSampleRate)
        guard AudioChunk.validSampleRateRange.contains(rate) else {
            throw .invalidRequestStructure(details: "qwen audio sample_rate must be in \(AudioChunk.validSampleRateRange) Hz")
        }
        let chunk = try AudioChunk.decodePCM16LE(rawBytes, sampleRate: rate)
        return (chunk.samples, chunk.sampleRate)
    }

    private static func validateDecodedSamples(_ samples: [Float], sampleRate: Int) throws(BasaltError) {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .invalidRequestStructure(details: "qwen audio sample_rate must be in \(AudioChunk.validSampleRateRange) Hz")
        }
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else {
            throw .invalidRequestStructure(details: "qwen audio decoded to empty or non-finite samples")
        }
        let maxSource = Int(Double(sampleRate) * maxAudioDurationSeconds)
        let maxTarget = Int(Double(targetSampleRate) * maxAudioDurationSeconds)
        guard samples.count <= maxSource,
              let projected = AudioChunk.projectedSampleCount(inputSamples: samples.count, sourceRate: sampleRate, targetRate: targetSampleRate),
              projected > 0, projected <= maxTarget else {
            throw .invalidRequestStructure(details: "qwen audio exceeds maximum duration of \(Int(maxAudioDurationSeconds)) seconds")
        }
    }
}

public struct QwenAudioWordTimestamp: Sendable, Codable, Equatable {
    public let word: String
    public let start: Double
    public let end: Double
    public let startMs: Double
    public let endMs: Double
    public let speaker: String?
    public let confidence: Double?

    enum CodingKeys: String, CodingKey {
        case word, start, end, speaker, confidence
        case startMs = "start_ms", endMs = "end_ms"
    }

    public init(word: String, startMs: Double, endMs: Double, speaker: String? = nil, confidence: Double? = nil) {
        let lo = max(0.0, startMs.isFinite ? startMs : 0.0)
        let hi = max(lo, endMs.isFinite ? endMs : lo)
        (self.word, self.startMs, self.endMs) = (word, lo, hi)
        (self.start, self.end, self.speaker, self.confidence) = (lo / 1_000.0, hi / 1_000.0, speaker, confidence)
    }

    public init(from aligned: Qwen3AlignedWordTimestamp, speaker: String? = nil, confidence: Double? = nil) {
        self.init(word: aligned.word, startMs: aligned.startMs, endMs: aligned.endMs, speaker: speaker, confidence: confidence)
    }
}

public struct QwenAudioAlignedSegment: Sendable, Codable, Equatable {
    public let id: Int
    public let start: Double
    public let end: Double
    public let text: String
    public let speaker: String?
    public let words: [QwenAudioWordTimestamp]

    public init(
        id: Int, start: Double, end: Double, text: String,
        speaker: String? = nil, words: [QwenAudioWordTimestamp] = []
    ) {
        (self.id, self.start, self.end, self.text, self.speaker, self.words) = (id, start, end, text, speaker, words)
    }
}

public struct QwenAudioAlignmentMetadata: Sendable, Equatable {
    public var model: String?
    public var speakerLabels: [String]
    public var maxDurationMs: Double?

    public init(model: String? = nil, speakerLabels: [String] = [], maxDurationMs: Double? = nil) {
        (self.model, self.speakerLabels, self.maxDurationMs) = (model, speakerLabels, maxDurationMs)
    }
}

public struct QwenAudioValidatedAlignmentRequest: Sendable, Equatable {
    public let text: String
    public let words: [String]
    public let samples16k: [Float]
    public let durationSeconds: Double
    public let options: QwenAudioTranscriptionOptions
    public let metadata: QwenAudioAlignmentMetadata

    public var model: String? { metadata.model }
    public var speakerLabels: [String] { metadata.speakerLabels }
    public var maxDurationMs: Double? { metadata.maxDurationMs }

    public var effectiveMaxDurationMs: Double {
        let audioMs = durationSeconds * 1_000.0
        return metadata.maxDurationMs.map { min(audioMs, $0) } ?? audioMs
    }

    public init(
        text: String, words: [String], samples16k: [Float], durationSeconds: Double,
        options: QwenAudioTranscriptionOptions, metadata: QwenAudioAlignmentMetadata = QwenAudioAlignmentMetadata()
    ) {
        (self.text, self.words, self.samples16k, self.durationSeconds, self.options, self.metadata) =
            (text, words, samples16k, durationSeconds, options, metadata)
    }
}

public struct QwenAudioAlignmentRequest: Sendable, Codable, Equatable {
    public static let maxTextCharacters = 65_536
    public static let maxWordCount = 4_096
    public static let optionalKeys: Set<String> = [
        "model", "format", "sample_rate", "words", "speaker_labels", "language",
        "context_glossary", "diarize", "max_speakers", "word_timestamps", "timestamp_segment_ms", "max_duration_ms",
    ]

    public var audio: String
    public var text: String
    public var model, format, language: String?
    public var sampleRate, maxSpeakers, timestampSegmentMs: Int?
    public var words, speakerLabels, contextGlossary: [String]?
    public var diarize, wordTimestamps: Bool?
    public var maxDurationMs: Double?

    enum CodingKeys: String, CodingKey {
        case audio, text, model, format, words, language, diarize
        case sampleRate = "sample_rate", speakerLabels = "speaker_labels"
        case contextGlossary = "context_glossary", maxSpeakers = "max_speakers"
        case wordTimestamps = "word_timestamps", timestampSegmentMs = "timestamp_segment_ms"
        case maxDurationMs = "max_duration_ms"
    }

    public init(audio: String, text: String, _ configure: (inout Self) -> Void = { _ in }) {
        (self.audio, self.text) = (audio, text)
        configure(&self)
    }

    public func transcriptionOptions() -> QwenAudioTranscriptionOptions {
        QwenAudioTranscriptionOptions(
            language: language, contextGlossary: contextGlossary ?? [], diarize: diarize ?? false,
            maxSpeakers: maxSpeakers ?? 2, wordTimestamps: wordTimestamps ?? true,
            timestampSegmentMs: timestampSegmentMs ?? QwenAudioTranscriptionOptions.defaultTimestampSegmentMs
        )
    }

    public func validated() throws(BasaltError) -> QwenAudioValidatedAlignmentRequest {
        let validModel = try Self.validateOptionalModel(model)
        let validOptions = try transcriptionOptions().validated()
        let cleanedText = try Self.validateText(text)
        let resolvedWords = try Self.resolveWords(explicit: words, text: cleanedText)
        let validSpeakers = try Self.validateSpeakerLabels(speakerLabels, maxSpeakers: validOptions.maxSpeakers)
        if let maxDurationMs {
            let maxMs = QwenAudioPayloadAudio.maxAudioDurationSeconds * 1_000.0
            guard maxDurationMs.isFinite, maxDurationMs > 0, maxDurationMs <= maxMs else {
                throw .invalidRequestStructure(details: "qwen audio max_duration_ms must be finite in (0, \(Int(maxMs))]")
            }
        }
        let decoded = try QwenAudioPayloadAudio.decode(base64Audio: audio, format: format, sampleRate: sampleRate)
        return QwenAudioValidatedAlignmentRequest(
            text: cleanedText, words: resolvedWords, samples16k: decoded.samples16k,
            durationSeconds: decoded.durationSeconds, options: validOptions,
            metadata: QwenAudioAlignmentMetadata(model: validModel, speakerLabels: validSpeakers, maxDurationMs: maxDurationMs)
        )
    }
}

extension QwenAudioAlignmentRequest {
    static func validateOptionalModel(_ raw: String?) throws(BasaltError) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 256 else {
            throw .invalidRequestStructure(details: "qwen audio model must be 1...256 non-whitespace characters")
        }
        return trimmed
    }

    static func validateText(_ raw: String) throws(BasaltError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= maxTextCharacters else {
            throw .invalidRequestStructure(details: "qwen audio alignment text must be 1...\(maxTextCharacters) characters")
        }
        return trimmed
    }

    static func resolveWords(explicit: [String]?, text: String) throws(BasaltError) -> [String] {
        let rawWords: [String] = explicit ?? text.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !rawWords.isEmpty, rawWords.count <= maxWordCount else {
            throw .invalidRequestStructure(details: "qwen audio alignment requires 1...\(maxWordCount) words")
        }
        var cleaned: [String] = []
        cleaned.reserveCapacity(rawWords.count)
        for word in rawWords {
            let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.count <= 256 else {
                throw .invalidRequestStructure(details: "qwen audio alignment words must each be 1...256 characters")
            }
            cleaned.append(trimmed)
        }
        return cleaned
    }

    public static func validateSpeakerLabels(_ labels: [String]?, maxSpeakers: Int) throws(BasaltError) -> [String] {
        guard let labels, !labels.isEmpty else { return [] }
        guard labels.count <= maxSpeakers else {
            throw .invalidRequestStructure(details: "qwen audio speaker_labels count (\(labels.count)) exceeds max_speakers (\(maxSpeakers))")
        }
        var cleaned: [String] = []
        cleaned.reserveCapacity(labels.count)
        var seen: Set<String> = []
        for raw in labels {
            let label = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !label.isEmpty, label.count <= 64,
                  !label.unicodeScalars.contains(where: { $0.properties.generalCategory == .control }) else {
                throw .invalidRequestStructure(details: "qwen audio speaker_labels must be 1...64 printable characters")
            }
            guard seen.insert(label).inserted else {
                throw .invalidRequestStructure(details: "qwen audio speaker_labels contains duplicate '\(label)'")
            }
            cleaned.append(label)
        }
        return cleaned
    }
}

public struct QwenAudioAlignmentResponse: Sendable, Codable, Equatable {
    public let object, task, model, text: String
    public let language: String?
    public let duration: Double
    public let timestampSegmentMs: Int
    public let contextGlossary, speakers: [String]
    public let segments: [QwenAudioAlignedSegment]
    public let words: [QwenAudioWordTimestamp]

    enum CodingKeys: String, CodingKey {
        case object, task, model, language, duration, text, speakers, segments, words
        case timestampSegmentMs = "timestamp_segment_ms", contextGlossary = "context_glossary"
    }

    public init(
        model: String, request: QwenAudioValidatedAlignmentRequest, words: [QwenAudioWordTimestamp],
        segments: [QwenAudioAlignedSegment], speakers: [String], text: String? = nil
    ) {
        self.object = "audio.alignment"
        self.task = "align"
        self.model = model
        self.language = request.options.language
        self.duration = request.durationSeconds
        self.text = text ?? (words.isEmpty ? request.text : words.map(\.word).joined(separator: " "))
        self.timestampSegmentMs = request.options.timestampSegmentMs
        self.contextGlossary = request.options.contextGlossary
        self.speakers = speakers
        self.segments = segments
        self.words = words
    }
}

public struct QwenAudioValidatedDecisionRequest: Sendable, Equatable {
    public let model: String?
    public let prompt: String
    public let samples16k: [Float]
    public let durationSeconds: Double
    public let question: QwenAudioJevQuestionKind
    public let decisionPosition: Int?

    public init(
        model: String?, prompt: String, samples16k: [Float], durationSeconds: Double,
        question: QwenAudioJevQuestionKind, decisionPosition: Int? = nil
    ) {
        (self.model, self.prompt, self.samples16k, self.durationSeconds, self.question, self.decisionPosition) =
            (model, prompt, samples16k, durationSeconds, question, decisionPosition)
    }
}

public struct QwenAudioDecisionRequest: Sendable, Codable, Equatable {
    public static let maxPromptCharacters = 16_384
    public static let defaultMaxChoiceOptions = 64
    public static let defaultMaxScoreLevels = 10
    public static let optionalKeys: Set<String> = [
        "model", "format", "sample_rate", "options", "score_levels", "min_score", "max_score", "decision_position",
    ]

    public var audio, prompt: String
    public var mode: QwenAudioJevDecisionMode
    public var model, format: String?
    public var sampleRate, scoreLevels, decisionPosition: Int?
    public var options: [String]?
    public var minScore, maxScore: Double?

    enum CodingKeys: String, CodingKey {
        case audio, prompt, mode, model, format, options
        case sampleRate = "sample_rate", scoreLevels = "score_levels"
        case minScore = "min_score", maxScore = "max_score", decisionPosition = "decision_position"
    }

    public init(audio: String, prompt: String, mode: QwenAudioJevDecisionMode, _ configure: (inout Self) -> Void = { _ in }) {
        (self.audio, self.prompt, self.mode) = (audio, prompt, mode)
        configure(&self)
    }

    public func validated(
        maxChoiceOptions: Int = QwenAudioDecisionRequest.defaultMaxChoiceOptions,
        maxScoreLevels: Int = QwenAudioDecisionRequest.defaultMaxScoreLevels
    ) throws(BasaltError) -> QwenAudioValidatedDecisionRequest {
        let validModel = try QwenAudioAlignmentRequest.validateOptionalModel(model)
        let cleanedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanedPrompt.isEmpty, cleanedPrompt.count <= Self.maxPromptCharacters else {
            throw .invalidRequestStructure(details: "qwen audio decision prompt must be 1...\(Self.maxPromptCharacters) characters")
        }
        if let decisionPosition, decisionPosition < 0 {
            throw .invalidRequestStructure(details: "qwen audio decision_position must be non-negative")
        }
        let question = try buildValidatedQuestion(maxChoiceOptions: maxChoiceOptions, maxScoreLevels: maxScoreLevels)
        let decoded = try QwenAudioPayloadAudio.decode(base64Audio: audio, format: format, sampleRate: sampleRate)
        return QwenAudioValidatedDecisionRequest(
            model: validModel, prompt: cleanedPrompt, samples16k: decoded.samples16k,
            durationSeconds: decoded.durationSeconds, question: question, decisionPosition: decisionPosition
        )
    }

    private func buildValidatedQuestion(maxChoiceOptions: Int, maxScoreLevels: Int) throws(BasaltError) -> QwenAudioJevQuestionKind {
        let question: QwenAudioJevQuestionKind
        switch mode {
        case .choice:
            guard scoreLevels == nil, minScore == nil, maxScore == nil else {
                throw .invalidRequestStructure(details: "qwen audio choice decision rejects score_levels, min_score, max_score")
            }
            guard let options else {
                throw .invalidRequestStructure(details: "qwen audio choice decision requires options (2...\(maxChoiceOptions))")
            }
            question = .choice(options: options)
        case .noul:
            guard options == nil, scoreLevels == nil, minScore == nil, maxScore == nil else {
                throw .invalidRequestStructure(details: "qwen audio noul decision rejects options and score bounds")
            }
            question = .noul
        case .score:
            guard options == nil else {
                throw .invalidRequestStructure(details: "qwen audio score decision rejects choice options")
            }
            let levels = scoreLevels ?? maxScoreLevels
            question = .score(levels: levels, minValue: minScore ?? 1.0, maxValue: maxScore ?? Double(levels))
        }
        var config = QwenAudioJevConfiguration()
        config.maxChoiceOptions = maxChoiceOptions
        config.maxScoreLevels = maxScoreLevels
        try QwenAudioJevDecisionCore.validate(question: question, config: config)
        return question
    }
}

public struct QwenAudioDecisionResponse: Sendable, Codable, Equatable {
    public let object, model: String
    public let duration, probability: Double
    public let mode: QwenAudioJevDecisionMode
    public let selectedIndex: Int?
    public let selectedOption: String?
    public let verdict: Bool?
    public let expectedScore: Double?
    public let probabilities, logits: [Double]
    public let optionProbabilities: [String: Double]
    public let audioFrameCount: Int

    enum CodingKeys: String, CodingKey {
        case object, model, duration, mode, verdict, probability, probabilities, logits
        case selectedIndex = "selected_index", selectedOption = "selected_option"
        case expectedScore = "expected_score", optionProbabilities = "option_probabilities"
        case audioFrameCount = "audio_frame_count"
    }

    public init(model: String, duration: Double, result: QwenAudioJevDecisionResult) {
        self.object = "audio.decision"
        self.model = model
        self.duration = duration
        self.mode = result.mode
        self.selectedIndex = result.selectedIndex
        self.selectedOption = result.selectedOption
        self.verdict = result.verdict
        self.probability = result.probability
        self.expectedScore = result.expectedScore
        self.probabilities = result.probabilities
        self.logits = result.logits
        self.optionProbabilities = result.optionProbabilities
        self.audioFrameCount = result.audioFrameCount
    }
}
