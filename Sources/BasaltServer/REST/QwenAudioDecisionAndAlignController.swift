import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public struct QwenAudioJevRawLogits: Sendable, Equatable {
    public var choiceLogits: [Double]?
    public var noulLogit: Double?
    public var scoreLogits: [Double]?
    public var audioFrameCount: Int

    public init(
        choiceLogits: [Double]? = nil,
        noulLogit: Double? = nil,
        scoreLogits: [Double]? = nil,
        audioFrameCount: Int = 0
    ) {
        self.choiceLogits = choiceLogits
        self.noulLogit = noulLogit
        self.scoreLogits = scoreLogits
        self.audioFrameCount = audioFrameCount
    }
}

public struct QwenAudioAlignmentControl: Sendable {
    public typealias Handler = @Sendable (QwenAudioValidatedAlignmentRequest) async throws(BasaltError) -> QwenAudioAlignmentResponse

    public let align: Handler

    public init(align: @escaping Handler) {
        self.align = align
    }

    public static func fromClassIndexPredictor(
        modelName: String,
        classifyNum: Int? = nil,
        predict: @escaping @Sendable (QwenAudioValidatedAlignmentRequest) async throws(BasaltError) -> [Int]
    ) -> QwenAudioAlignmentControl {
        QwenAudioAlignmentControl { request throws(BasaltError) in
            let indices = try await predict(request)
            let aligned = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(
                classIndices: indices,
                words: request.words,
                segmentTimeMs: Double(request.options.timestampSegmentMs),
                maxDurationMs: request.effectiveMaxDurationMs,
                classifyNum: classifyNum
            )
            return QwenAudio4ASRFormatter.makeAlignmentResponse(
                model: request.model ?? modelName,
                request: request,
                aligned: aligned
            )
        }
    }
}

public struct QwenAudioDecisionControl: Sendable {
    public typealias Handler = @Sendable (QwenAudioValidatedDecisionRequest) async throws(BasaltError) -> QwenAudioDecisionResponse

    public let maxChoiceOptions: Int
    public let maxScoreLevels: Int
    public let decide: Handler

    public init(
        maxChoiceOptions: Int = QwenAudioDecisionRequest.defaultMaxChoiceOptions,
        maxScoreLevels: Int = QwenAudioDecisionRequest.defaultMaxScoreLevels,
        decide: @escaping Handler
    ) {
        self.maxChoiceOptions = maxChoiceOptions
        self.maxScoreLevels = maxScoreLevels
        self.decide = decide
    }

    public static func fromLogitsPredictor(
        modelName: String,
        config: QwenAudioJevConfiguration = QwenAudioJevConfiguration(),
        predict: @escaping @Sendable (QwenAudioValidatedDecisionRequest) async throws(BasaltError) -> QwenAudioJevRawLogits
    ) -> QwenAudioDecisionControl {
        QwenAudioDecisionControl(
            maxChoiceOptions: config.maxChoiceOptions,
            maxScoreLevels: config.maxScoreLevels
        ) { request throws(BasaltError) in
            let raw = try await predict(request)
            let result = try QwenAudioJevDecisionCore.decode(
                question: request.question,
                choiceLogits: raw.choiceLogits,
                noulLogit: raw.noulLogit,
                scoreLogits: raw.scoreLogits,
                config: config,
                audioFrameCount: raw.audioFrameCount
            )
            return QwenAudioDecisionResponse(
                model: request.model ?? modelName,
                duration: request.durationSeconds,
                result: result
            )
        }
    }
}

public struct QwenAudioEnrichedTranscription: Sendable, Codable, Equatable {
    public let task: String
    public let model: String
    public let language: String?
    public let duration: Double
    public let text: String
    public let contextGlossary: [String]
    public let diarize: Bool
    public let speakers: [String]
    public let segments: [QwenAudioAlignedSegment]
    public let words: [QwenAudioWordTimestamp]?

    enum CodingKeys: String, CodingKey {
        case task, model, language, duration, text, diarize, speakers, segments, words
        case contextGlossary = "context_glossary"
    }
}

public enum QwenAudio4ASRFormatter: Sendable {
    public static let defaultPauseTurnThresholdMs = 700.0
    public static let defaultSegmentGapSeconds = 0.8

    public static func parseOptions(from fields: [String: String]) throws(BasaltError) -> QwenAudioTranscriptionOptions {
        let glossary = try parseGlossaryField(fields["context_glossary"])
        let diarize = try parseBoolField(fields["diarize"], name: "diarize", defaultValue: false)
        let maxSpeakers = try parseIntField(fields["max_speakers"], name: "max_speakers", defaultValue: 2)
        let wordTimestamps = try parseBoolField(fields["word_timestamps"], name: "word_timestamps", defaultValue: true)
        let segmentMs = try parseIntField(
            fields["timestamp_segment_ms"],
            name: "timestamp_segment_ms",
            defaultValue: QwenAudioTranscriptionOptions.defaultTimestampSegmentMs
        )
        let rawLang = fields["language"].flatMap { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0 }
        let options = QwenAudioTranscriptionOptions(
            language: rawLang,
            contextGlossary: glossary,
            diarize: diarize,
            maxSpeakers: maxSpeakers,
            wordTimestamps: wordTimestamps,
            timestampSegmentMs: segmentMs
        )
        return try options.validated()
    }

    public static func systemPrompt(for options: QwenAudioTranscriptionOptions) throws(BasaltError) -> String {
        let valid = try options.validated()
        var directives: [String] = []
        if let lang = valid.language {
            directives.append("language: \(lang)")
        }
        if !valid.contextGlossary.isEmpty {
            directives.append("glossary: \(valid.contextGlossary.joined(separator: ", "))")
        }
        if valid.diarize {
            directives.append("diarize: true (max_speakers=\(valid.maxSpeakers))")
        }
        if valid.wordTimestamps {
            directives.append("word_timestamps: \(valid.timestampSegmentMs)ms")
        }
        return directives.joined(separator: "\n")
    }

    public static func applyGlossary(to word: String, glossary: [String]) -> String {
        guard !glossary.isEmpty else { return word }
        let stripped = word.trimmingCharacters(in: .punctuationCharacters)
        guard !stripped.isEmpty else { return word }
        let lowerStripped = stripped.lowercased()
        for canonical in glossary where canonical.lowercased() == lowerStripped {
            if let range = word.range(of: stripped, options: .caseInsensitive) {
                return word.replacingCharacters(in: range, with: canonical)
            }
            return canonical
        }
        return word
    }

    public static func makeAlignmentResponse(
        model: String,
        request: QwenAudioValidatedAlignmentRequest,
        aligned: [Qwen3AlignedWordTimestamp]
    ) -> QwenAudioAlignmentResponse {
        let normalizedAligned = aligned.map { item in
            Qwen3AlignedWordTimestamp(
                word: applyGlossary(to: item.word, glossary: request.options.contextGlossary),
                startMs: item.startMs,
                endMs: item.endMs,
                startClassIndex: item.startClassIndex,
                endClassIndex: item.endClassIndex
            )
        }
        let tagged = assignSpeakers(
            to: normalizedAligned,
            options: request.options,
            speakerLabels: request.speakerLabels
        )
        let segments = groupSegments(words: tagged.words)
        let normalizedText = tagged.words.isEmpty ? request.text : tagged.words.map(\.word).joined(separator: " ")
        return QwenAudioAlignmentResponse(
            model: model,
            request: request,
            words: request.options.wordTimestamps ? tagged.words : [],
            segments: segments,
            speakers: tagged.speakers,
            text: normalizedText
        )
    }

    public static func enrich(
        transcription: Transcription,
        options: QwenAudioTranscriptionOptions,
        model: String,
        duration: Double,
        speakerLabels: [String] = [],
        alignedWords: [Qwen3AlignedWordTimestamp]? = nil
    ) throws(BasaltError) -> QwenAudioEnrichedTranscription {
        let valid = try options.validated()
        let validLabels = try QwenAudioAlignmentRequest.validateSpeakerLabels(
            speakerLabels.isEmpty ? nil : speakerLabels,
            maxSpeakers: valid.maxSpeakers
        )
        let sourceAligned = alignedWords ?? transcription.words.map { item in
            Qwen3AlignedWordTimestamp(
                word: item.word,
                startMs: item.start * 1_000.0,
                endMs: item.end * 1_000.0,
                startClassIndex: 0,
                endClassIndex: 0
            )
        }
        let normalizedAligned = sourceAligned.map { item in
            Qwen3AlignedWordTimestamp(
                word: applyGlossary(to: item.word, glossary: valid.contextGlossary),
                startMs: item.startMs,
                endMs: item.endMs,
                startClassIndex: item.startClassIndex,
                endClassIndex: item.endClassIndex
            )
        }
        let tagged = assignSpeakers(to: normalizedAligned, options: valid, speakerLabels: validLabels)
        let segments = buildEnrichedSegments(
            transcription: transcription,
            words: tagged.words,
            options: valid,
            speakerLabels: validLabels
        )
        let formattedText = normalizedAligned.isEmpty
            ? normalizeTextWithGlossary(transcription.text, glossary: valid.contextGlossary)
            : tagged.words.map(\.word).joined(separator: " ")
        return QwenAudioEnrichedTranscription(
            task: "transcribe",
            model: model,
            language: valid.language ?? transcription.language,
            duration: max(0.0, duration.isFinite ? duration : 0.0),
            text: formattedText,
            contextGlossary: valid.contextGlossary,
            diarize: valid.diarize,
            speakers: tagged.speakers,
            segments: segments,
            words: valid.wordTimestamps ? tagged.words : nil
        )
    }

    public static func encodeJSON(_ value: some Encodable) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        do {
            return try encoder.encode(value)
        } catch {
            throw .inferenceError("qwen audio failed to encode JSON response: \(error.localizedDescription)")
        }
    }
}

extension QwenAudio4ASRFormatter {
    public static func assignSpeakers(
        to aligned: [Qwen3AlignedWordTimestamp],
        options: QwenAudioTranscriptionOptions,
        speakerLabels: [String] = [],
        pauseTurnThresholdMs: Double = QwenAudio4ASRFormatter.defaultPauseTurnThresholdMs
    ) -> (words: [QwenAudioWordTimestamp], speakers: [String]) {
        guard !aligned.isEmpty else { return ([], []) }
        guard options.diarize else {
            return (aligned.map { QwenAudioWordTimestamp(from: $0) }, [])
        }
        let palette = speakerPalette(maxSpeakers: options.maxSpeakers, custom: speakerLabels)
        var words: [QwenAudioWordTimestamp] = []
        words.reserveCapacity(aligned.count)
        var usedSpeakers: [String] = []
        var seen: Set<String> = []
        var speakerIndex = 0
        var previousEndMs = aligned[0].startMs
        for (idx, item) in aligned.enumerated() {
            if idx > 0, palette.count > 1, (item.startMs - previousEndMs) >= pauseTurnThresholdMs {
                speakerIndex = (speakerIndex + 1) % palette.count
            }
            let tag = palette[speakerIndex]
            if seen.insert(tag).inserted { usedSpeakers.append(tag) }
            words.append(QwenAudioWordTimestamp(from: item, speaker: tag))
            previousEndMs = item.endMs
        }
        return (words, usedSpeakers)
    }

    public static func groupSegments(
        words: [QwenAudioWordTimestamp],
        maxGapSeconds: Double = QwenAudio4ASRFormatter.defaultSegmentGapSeconds
    ) -> [QwenAudioAlignedSegment] {
        guard !words.isEmpty else { return [] }
        var segments: [QwenAudioAlignedSegment] = []
        var bucket: [QwenAudioWordTimestamp] = [words[0]]
        for idx in 1 ..< words.count {
            let prev = words[idx - 1]
            let curr = words[idx]
            let speakerChanged = curr.speaker != prev.speaker
            let pauseExceeded = (curr.start - prev.end) >= maxGapSeconds
            if speakerChanged || pauseExceeded {
                segments.append(makeSegment(id: segments.count, words: bucket))
                bucket = [curr]
            } else {
                bucket.append(curr)
            }
        }
        segments.append(makeSegment(id: segments.count, words: bucket))
        return segments
    }

    private static func makeSegment(id: Int, words: [QwenAudioWordTimestamp]) -> QwenAudioAlignedSegment {
        let first = words[0]
        let last = words[words.count - 1]
        return QwenAudioAlignedSegment(
            id: id,
            start: first.start,
            end: last.end,
            text: words.map(\.word).joined(separator: " "),
            speaker: first.speaker,
            words: words
        )
    }

    private static func speakerPalette(maxSpeakers: Int, custom: [String]) -> [String] {
        if !custom.isEmpty { return custom }
        return (0 ..< max(1, maxSpeakers)).map { String(format: "SPEAKER_%02d", $0) }
    }

    private static func buildEnrichedSegments(
        transcription: Transcription,
        words: [QwenAudioWordTimestamp],
        options: QwenAudioTranscriptionOptions,
        speakerLabels: [String]
    ) -> [QwenAudioAlignedSegment] {
        if !words.isEmpty {
            return groupSegments(words: words)
        }
        let palette = options.diarize ? speakerPalette(maxSpeakers: options.maxSpeakers, custom: speakerLabels) : []
        return transcription.segments.enumerated().map { idx, seg in
            let speaker = palette.isEmpty ? nil : palette[idx % palette.count]
            let text = normalizeTextWithGlossary(seg.text, glossary: options.contextGlossary)
            return QwenAudioAlignedSegment(id: idx, start: seg.start, end: seg.end, text: text, speaker: speaker)
        }
    }

    private static func normalizeTextWithGlossary(_ text: String, glossary: [String]) -> String {
        guard !glossary.isEmpty else { return text }
        let tokens = text.split(separator: " ", omittingEmptySubsequences: false)
        return tokens.map { applyGlossary(to: String($0), glossary: glossary) }.joined(separator: " ")
    }

    private static func parseGlossaryField(_ raw: String?) throws(BasaltError) -> [String] {
        guard let raw else { return [] }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if trimmed.hasPrefix("[") {
            do {
                return try JSONDecoder().decode([String].self, from: Data(trimmed.utf8))
            } catch {
                throw .invalidRequestStructure(details: "qwen audio context_glossary JSON array is malformed")
            }
        }
        return trimmed.split { $0 == "," || $0 == "\n" }.map(String.init)
    }

    private static func parseBoolField(_ raw: String?, name: String, defaultValue: Bool) throws(BasaltError) -> Bool {
        guard let raw else { return defaultValue }
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.isEmpty { return defaultValue }
        if lower == "true" || lower == "1" { return true }
        if lower == "false" || lower == "0" { return false }
        throw .invalidRequestStructure(details: "qwen audio field '\(name)' must be true or false")
    }

    private static func parseIntField(_ raw: String?, name: String, defaultValue: Int) throws(BasaltError) -> Int {
        guard let raw else { return defaultValue }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return defaultValue }
        guard let value = Int(trimmed) else {
            throw .invalidRequestStructure(details: "qwen audio field '\(name)' must be an integer")
        }
        return value
    }
}

public struct QwenAudioDecisionAndAlignController: Sendable {
    public static let alignmentsPath = "/v1/audio/alignments"
    public static let decisionsPath = "/v1/audio/decisions"
    public static let bodyLimit = 8 * 1024 * 1024

    public let alignmentControl: QwenAudioAlignmentControl?
    public let decisionControl: QwenAudioDecisionControl?

    public init(
        alignmentControl: QwenAudioAlignmentControl? = nil,
        decisionControl: QwenAudioDecisionControl? = nil
    ) {
        self.alignmentControl = alignmentControl
        self.decisionControl = decisionControl
    }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/audio/alignments", use: align)
        group.post("/audio/decisions", use: decide)
    }

    @Sendable
    public func align(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        switch await Self.collectBody(from: request, path: Self.alignmentsPath) {
        case .success(let collected):
            data = collected
        case .failure(let response):
            return response
        }
        guard let parsed = OrderedJSON.decodeExact(
            QwenAudioAlignmentRequest.self,
            from: data,
            allowingNull: { key, parent in parent.isEmpty && QwenAudioAlignmentRequest.optionalKeys.contains(key) }
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(Self.alignmentsPath) requires JSON with audio, text, and valid optional alignment fields"
                ),
                path: Self.alignmentsPath
            )
        }
        let validated: QwenAudioValidatedAlignmentRequest
        do {
            validated = try parsed.validated()
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.alignmentsPath)
        }
        guard let alignmentControl else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable,
                message: "Qwen3 forced aligner is not configured on this server.",
                path: Self.alignmentsPath
            )
        }
        do {
            let result = try await alignmentControl.align(validated)
            return Self.jsonResponse(result, path: Self.alignmentsPath)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.alignmentsPath)
        }
    }

    @Sendable
    public func decide(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        switch await Self.collectBody(from: request, path: Self.decisionsPath) {
        case .success(let collected):
            data = collected
        case .failure(let response):
            return response
        }
        guard let parsed = OrderedJSON.decodeExact(
            QwenAudioDecisionRequest.self,
            from: data,
            allowingNull: { key, parent in parent.isEmpty && QwenAudioDecisionRequest.optionalKeys.contains(key) }
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(
                    details: "\(Self.decisionsPath) requires JSON with audio, prompt, mode (choice|noul|score), and valid bounds"
                ),
                path: Self.decisionsPath
            )
        }
        let validated: QwenAudioValidatedDecisionRequest
        do {
            validated = try parsed.validated(
                maxChoiceOptions: decisionControl?.maxChoiceOptions ?? QwenAudioDecisionRequest.defaultMaxChoiceOptions,
                maxScoreLevels: decisionControl?.maxScoreLevels ?? QwenAudioDecisionRequest.defaultMaxScoreLevels
            )
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.decisionsPath)
        }
        guard let decisionControl else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable,
                message: "Qwen-Audio-3.1-Jev decision engine is not configured on this server.",
                path: Self.decisionsPath
            )
        }
        do {
            let result = try await decisionControl.decide(validated)
            return Self.jsonResponse(result, path: Self.decisionsPath)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.decisionsPath)
        }
    }
}

private extension QwenAudioDecisionAndAlignController {
    enum BodyOutcome: Sendable {
        case success(Data)
        case failure(Response)
    }

    static func collectBody(from request: Request, path: String) async -> BodyOutcome {
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            return .success(Data(buffer.readableBytesView))
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(
                ProviderErrorResponse.response(
                    status: .contentTooLarge,
                    message: "Audio request body exceeds \(Self.bodyLimit >> 20) MB limit.",
                    path: path
                )
            )
        } catch {
            return .failure(
                ProviderErrorResponse.response(
                    status: .badRequest,
                    message: "Unable to read request body for \(path).",
                    path: path
                )
            )
        }
    }

    static func jsonResponse(_ value: some Encodable, path: String) -> Response {
        do {
            let bytes = try QwenAudio4ASRFormatter.encodeJSON(value)
            var buffer = ByteBuffer()
            buffer.writeBytes(bytes)
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: buffer)
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode Qwen audio response.",
                path: path
            )
        }
    }
}
