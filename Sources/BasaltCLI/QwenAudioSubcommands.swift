import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer
import Foundation
import MLX

public struct QwenAudioHTTPResponse: Sendable, Equatable {
    public let statusCode: Int
    public let body: Data

    public init(statusCode: Int, body: Data) {
        (self.statusCode, self.body) = (statusCode, body)
    }
}

public protocol QwenAudioHTTPTransport: Sendable {
    func post(url: URL, body: Data) async throws -> QwenAudioHTTPResponse
}

public struct URLSessionQwenAudioTransport: QwenAudioHTTPTransport {
    public let timeoutSeconds: TimeInterval

    public init(timeoutSeconds: TimeInterval = 120) {
        self.timeoutSeconds = timeoutSeconds
    }

    static func configuration() -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        return config
    }

    public func post(url: URL, body: Data) async throws -> QwenAudioHTTPResponse {
        var request = URLRequest(url: try QwenAudioCLIHelper.validatedEndpoint(url))
        request.httpMethod = "POST"
        request.timeoutInterval = timeoutSeconds
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        let session = URLSession(configuration: Self.configuration())
        defer { session.finishTasksAndInvalidate() }
        let (data, response) = try await session.data(for: request, delegate: NoRedirects())
        return QwenAudioHTTPResponse(statusCode: (response as? HTTPURLResponse)?.statusCode ?? 0, body: data)
    }
}

public enum QwenAudioTokenCodec: Sendable {
    public static func deterministicWordTokens(_ text: String) -> [Int] {
        let bytes = Array(text.utf8.prefix(16))
        guard !bytes.isEmpty else { return [1] }
        return bytes.map { 1 + (Int($0) % 200) }
    }

    public static func sanitize(_ raw: [Int], vocabSize: Int, forbidden: Set<Int>) throws(BasaltError) -> [Int] {
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "qwen audio tokenizer vocabSize must be positive")
        }
        guard let fallback = firstAllowedToken(vocabSize: vocabSize, forbidden: forbidden) else {
            throw .invalidRequestStructure(details: "qwen audio vocabulary has no available non-special token IDs")
        }
        var result: [Int] = []
        result.reserveCapacity(max(1, raw.count))
        for token in raw {
            let candidate = ((token % vocabSize) + vocabSize) % vocabSize
            result.append(forbidden.contains(candidate) ? fallback : candidate)
        }
        if result.isEmpty { result.append(fallback) }
        return result
    }

    static func firstAllowedToken(vocabSize: Int, forbidden: Set<Int>) -> Int? {
        for candidate in 1 ..< vocabSize where !forbidden.contains(candidate) {
            return candidate
        }
        return forbidden.contains(0) ? nil : 0
    }
}

public actor Qwen3ForcedAlignerSession {
    public nonisolated let modelName: String
    private var model: Qwen3ASRModel?
    private let encodeWord: @Sendable (String) -> [Int]

    public init(
        model: sending Qwen3ASRModel,
        modelName: String = "qwen3-forced-aligner",
        encodeWord: @escaping @Sendable (String) -> [Int] = QwenAudioTokenCodec.deterministicWordTokens
    ) {
        (self.model, self.modelName, self.encodeWord) = (model, modelName, encodeWord)
    }

    public func close() {
        model = nil
        Memory.clearCache()
    }

    public func align(_ request: QwenAudioValidatedAlignmentRequest) throws(BasaltError) -> QwenAudioAlignmentResponse {
        guard let model else { throw .modelNotLoaded }
        defer { Memory.clearCache() }
        let config = model.configuration
        guard config.taskMode == .forcedAlign else {
            throw .invalidRequestStructure(details: "qwen3 forced alignment requires a ForcedAligner model")
        }
        let mel = try QwenAudioJevAudioEncoder.logMelSpectrogram(request.samples16k, numMelBins: config.audioConfig.numMelBins)
        let audioFrameCount = config.audioConfig.outputTokenCount(forMelFrames: mel.dim(1))
        let inputIds = try buildInputIds(words: request.words, audioFrameCount: audioFrameCount, config: config)
        let idArray = MLXArray(inputIds.map(Int32.init)).reshaped(1, inputIds.count)
        let (_, predicted) = try model.predictTimestamps(
            inputIds: idArray, melFeatures: mel.transposed(0, 2, 1),
            words: request.words, maxDurationMs: request.effectiveMaxDurationMs
        )
        let aligned = try rescaleIfNeeded(predicted, words: request.words, request: request, config: config)
        return QwenAudio4ASRFormatter.makeAlignmentResponse(model: request.model ?? modelName, request: request, aligned: aligned)
    }

    public nonisolated func makeControl() -> QwenAudioAlignmentControl {
        QwenAudioAlignmentControl { [self] request throws(BasaltError) in
            try await self.align(request)
        }
    }

    private func buildInputIds(words: [String], audioFrameCount: Int, config: Qwen3ASRConfiguration) throws(BasaltError) -> [Int] {
        var forbidden: Set<Int> = [config.audioTokenId, config.timestampTokenId]
        if let start = config.audioStartTokenId { forbidden.insert(start) }
        if let end = config.audioEndTokenId { forbidden.insert(end) }
        var ids: [Int] = []
        ids.reserveCapacity(audioFrameCount + words.count * 4 + 4)
        if let start = config.audioStartTokenId { ids.append(start) }
        ids.append(contentsOf: repeatElement(config.audioTokenId, count: audioFrameCount))
        if let end = config.audioEndTokenId { ids.append(end) }
        for word in words {
            let safe = try QwenAudioTokenCodec.sanitize(encodeWord(word), vocabSize: config.textConfig.vocabSize, forbidden: forbidden)
            ids.append(contentsOf: safe)
            ids.append(config.timestampTokenId)
            ids.append(config.timestampTokenId)
        }
        guard ids.count <= config.textConfig.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: config.textConfig.maxPositionEmbeddings, requested: ids.count)
        }
        return ids
    }

    private func rescaleIfNeeded(
        _ predicted: [Qwen3AlignedWordTimestamp], words: [String],
        request: QwenAudioValidatedAlignmentRequest, config: Qwen3ASRConfiguration
    ) throws(BasaltError) -> [Qwen3AlignedWordTimestamp] {
        let requestedSegmentMs = Double(request.options.timestampSegmentMs)
        guard abs(requestedSegmentMs - config.timestampSegmentTimeMs) > 1e-6 else { return predicted }
        var indices: [Int] = []
        indices.reserveCapacity(predicted.count * 2)
        for item in predicted {
            indices.append(item.startClassIndex)
            indices.append(item.endClassIndex)
        }
        return try Qwen3ForcedAlignmentCore.decodeWordTimestamps(
            classIndices: indices, words: words, segmentTimeMs: requestedSegmentMs,
            maxDurationMs: request.effectiveMaxDurationMs, classifyNum: config.classifyNum
        )
    }
}

public actor QwenAudioJevSession {
    public nonisolated let modelName: String
    public nonisolated let maxChoiceOptions: Int
    public nonisolated let maxScoreLevels: Int
    private var model: QwenAudioJevModel?
    private let encodePrompt: @Sendable (String) -> [Int]

    public init(
        model: sending QwenAudioJevModel,
        modelName: String = "qwen-audio-3.1-jev",
        encodePrompt: @escaping @Sendable (String) -> [Int] = QwenAudioTokenCodec.deterministicWordTokens
    ) {
        self.maxChoiceOptions = model.configuration.maxChoiceOptions
        self.maxScoreLevels = model.configuration.maxScoreLevels
        (self.model, self.modelName, self.encodePrompt) = (model, modelName, encodePrompt)
    }

    public func close() {
        model = nil
        Memory.clearCache()
    }

    public func decide(_ request: QwenAudioValidatedDecisionRequest) throws(BasaltError) -> QwenAudioDecisionResponse {
        guard let model else { throw .modelNotLoaded }
        defer { Memory.clearCache() }
        let config = model.configuration
        let mel = try QwenAudioJevAudioEncoder.logMelSpectrogram(request.samples16k, numMelBins: config.audioConfig.inputSize)
        let audioFrameCount = try QwenAudioJevDecisionCore.downsampledFrameCount(melFrames: mel.dim(1), config: config.audioConfig)
        let inputIds = try buildInputIds(prompt: request.prompt, audioFrameCount: audioFrameCount, config: config)
        if let pos = request.decisionPosition, pos >= inputIds.count {
            throw .invalidRequestStructure(details: "qwen audio decision_position \(pos) outside 0..<\(inputIds.count)")
        }
        let result = try model.decide(
            inputIds: MLXArray(inputIds.map(Int32.init)).reshaped(1, inputIds.count),
            melFeatures: mel, audioSpanStart: 1, decisionPosition: request.decisionPosition, question: request.question
        )
        return QwenAudioDecisionResponse(model: request.model ?? modelName, duration: request.durationSeconds, result: result)
    }

    public nonisolated func makeControl() -> QwenAudioDecisionControl {
        QwenAudioDecisionControl(maxChoiceOptions: maxChoiceOptions, maxScoreLevels: maxScoreLevels) { [self] request throws(BasaltError) in
            try await self.decide(request)
        }
    }

    private func buildInputIds(prompt: String, audioFrameCount: Int, config: QwenAudioJevConfiguration) throws(BasaltError) -> [Int] {
        let vocab = config.textConfig.vocabSize
        let audioToken = config.audioTokenId ?? 0
        let forbidden: Set<Int> = config.audioTokenId.map { [$0] } ?? []
        guard let prefix = QwenAudioTokenCodec.firstAllowedToken(vocabSize: vocab, forbidden: forbidden) else {
            throw .invalidRequestStructure(details: "qwen_audio_jev vocabulary has no usable prefix token")
        }
        let promptTokens = try QwenAudioTokenCodec.sanitize(encodePrompt(prompt), vocabSize: vocab, forbidden: forbidden)
        var ids: [Int] = [prefix]
        ids.reserveCapacity(1 + audioFrameCount + promptTokens.count)
        ids.append(contentsOf: repeatElement(audioToken, count: audioFrameCount))
        ids.append(contentsOf: promptTokens)
        guard ids.count <= config.textConfig.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: config.textConfig.maxPositionEmbeddings, requested: ids.count)
        }
        return ids
    }
}

public struct QwenAudioCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "audio",
        abstract: "Run Qwen-Audio-4 / Qwen3-ForcedAligner alignment and Qwen-Audio-3.1-Jev audio decisions",
        subcommands: [AudioAlignCommand.self, AudioDecideCommand.self]
    )

    public init() {}
}

public struct AudioAlignCommand: AsyncParsableCommand {
    public static let defaultEndpoint = "http://127.0.0.1:8080"
    public static let configuration = CommandConfiguration(
        commandName: "align",
        abstract: "Force-align reference text against an audio clip with Qwen3-ForcedAligner"
    )

    @Argument(help: "Path to a local WAV or PCM16LE audio file")
    public var audioFile: String
    @Option(name: .long, help: "Reference transcript text to align")
    public var text: String
    @Option(name: .long, help: "Optional model identifier")
    public var model: String?
    @Option(name: .long, help: "Audio format: wav, pcm, or pcm_16k")
    public var format: String = "wav"
    @Option(name: .customLong("sample-rate"), help: "Sample rate in Hz for raw PCM input")
    public var sampleRate: Int?
    @Option(name: .long, help: "Language code from the 153-language catalog or auto")
    public var language: String?
    @Option(name: .long, parsing: .upToNextOption, help: "Context glossary terms for normalization")
    public var glossary: [String] = []
    @Flag(name: .long, help: "Enable multi-speaker diarization tagging")
    public var diarize: Bool = false
    @Option(name: .customLong("max-speakers"), help: "Maximum diarized speakers (1...32)")
    public var maxSpeakers: Int = 2
    @Option(name: .customLong("speaker-label"), parsing: .upToNextOption, help: "Optional speaker role tags")
    public var speakerLabels: [String] = []
    @Option(name: .customLong("segment-ms"), help: "Forced aligner timestamp resolution in ms (10...1000)")
    public var timestampSegmentMs: Int = QwenAudioTranscriptionOptions.defaultTimestampSegmentMs
    @Option(name: .customLong("max-duration-ms"), help: "Optional maximum alignment duration clamp in ms")
    public var maxDurationMs: Double?
    @Option(name: .long, help: "Local Basalt REST base URL (default: http://127.0.0.1:8080)")
    public var endpoint: String?

    public init() {}

    public func validate() throws {
        try QwenAudioCLIHelper.validateAudioPath(audioFile)
        try QwenAudioCLIHelper.validateFormatAndRate(format: format, sampleRate: sampleRate)
        try QwenAudioCLIHelper.validateOptionalModel(model)
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--text cannot be empty")
        }
        let options = QwenAudioTranscriptionOptions(
            language: language, contextGlossary: glossary, diarize: diarize,
            maxSpeakers: maxSpeakers, wordTimestamps: true, timestampSegmentMs: timestampSegmentMs
        )
        do {
            let valid = try options.validated()
            _ = try QwenAudioAlignmentRequest.validateSpeakerLabels(speakerLabels.isEmpty ? nil : speakerLabels, maxSpeakers: valid.maxSpeakers)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if let maxDurationMs {
            let maxMs = QwenAudioPayloadAudio.maxAudioDurationSeconds * 1_000.0
            guard maxDurationMs.isFinite, maxDurationMs > 0, maxDurationMs <= maxMs else {
                throw ValidationError("--max-duration-ms must be finite in (0, \(Int(maxMs))]")
            }
        }
        _ = try QwenAudioCLIHelper.resolveEndpointURL(endpoint ?? Self.defaultEndpoint, path: QwenAudioDecisionAndAlignController.alignmentsPath)
    }

    public func buildRequest(audioData: Data) -> QwenAudioAlignmentRequest {
        QwenAudioAlignmentRequest(audio: audioData.base64EncodedString(), text: text) { req in
            req.model = model
            req.format = format
            req.sampleRate = sampleRate
            req.speakerLabels = speakerLabels.isEmpty ? nil : speakerLabels
            req.language = language
            req.contextGlossary = glossary.isEmpty ? nil : glossary
            req.diarize = diarize
            req.maxSpeakers = maxSpeakers
            req.wordTimestamps = true
            req.timestampSegmentMs = timestampSegmentMs
            req.maxDurationMs = maxDurationMs
        }
    }

    public func loadValidatedRequest() throws(BasaltError) -> (wire: QwenAudioAlignmentRequest, validated: QwenAudioValidatedAlignmentRequest) {
        let wire = buildRequest(audioData: try QwenAudioCLIHelper.readAudioFile(audioFile))
        return (wire, try wire.validated())
    }

    public func execute(using session: Qwen3ForcedAlignerSession) async throws -> String {
        try validate()
        let (_, validated) = try loadValidatedRequest()
        return try QwenAudioCLIHelper.encodePrettyJSON(try await session.align(validated))
    }

    public func execute(transport: any QwenAudioHTTPTransport = URLSessionQwenAudioTransport()) async throws -> String {
        try validate()
        let (wire, _) = try loadValidatedRequest()
        let url = try QwenAudioCLIHelper.resolveEndpointURL(endpoint ?? Self.defaultEndpoint, path: QwenAudioDecisionAndAlignController.alignmentsPath)
        let decoded: QwenAudioAlignmentResponse = try await QwenAudioCLIHelper.postJSON(
            wire, to: url, label: "audio align", transport: transport
        )
        return try QwenAudioCLIHelper.encodePrettyJSON(decoded)
    }

    public mutating func run() async throws {
        do {
            print(try await execute())
        } catch {
            fputs("[audio align] \(SecretRedactor.redact(error.localizedDescription))\n", stderr)
            throw ExitCode.failure
        }
    }
}

public struct AudioDecideCommand: AsyncParsableCommand {
    public static let defaultEndpoint = AudioAlignCommand.defaultEndpoint
    public static let configuration = CommandConfiguration(
        commandName: "decide",
        abstract: "Run single-pass Qwen-Audio-3.1-Jev audio decisions (choice, noul, score)"
    )

    @Argument(help: "Path to a local WAV or PCM16LE audio file")
    public var audioFile: String
    @Option(name: .long, help: "Decision question or rubric prompt")
    public var prompt: String
    @Option(name: .long, help: "Decision mode: choice, noul, or score")
    public var mode: String
    @Option(name: .long, help: "Optional model identifier")
    public var model: String?
    @Option(name: .long, help: "Audio format: wav, pcm, or pcm_16k")
    public var format: String = "wav"
    @Option(name: .customLong("sample-rate"), help: "Sample rate in Hz for raw PCM input")
    public var sampleRate: Int?
    @Option(name: .long, parsing: .upToNextOption, help: "Choice options (2...64 distinct labels, --mode choice only)")
    public var option: [String] = []
    @Option(name: .customLong("score-levels"), help: "Discrete score levels (2...10, --mode score only)")
    public var scoreLevels: Int?
    @Option(name: .customLong("min-score"), help: "Minimum numeric score bound (--mode score only)")
    public var minScore: Double?
    @Option(name: .customLong("max-score"), help: "Maximum numeric score bound (--mode score only)")
    public var maxScore: Double?
    @Option(name: .customLong("decision-position"), help: "Optional explicit decision token index")
    public var decisionPosition: Int?
    @Option(name: .long, help: "Local Basalt REST base URL (default: http://127.0.0.1:8080)")
    public var endpoint: String?

    public init() {}

    public func validate() throws {
        try QwenAudioCLIHelper.validateAudioPath(audioFile)
        try QwenAudioCLIHelper.validateFormatAndRate(format: format, sampleRate: sampleRate)
        try QwenAudioCLIHelper.validateOptionalModel(model)
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--prompt cannot be empty")
        }
        guard let parsedMode = QwenAudioJevDecisionMode(rawValue: mode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) else {
            throw ValidationError("Expected choice, noul, or score for --mode")
        }
        if let decisionPosition, decisionPosition < 0 {
            throw ValidationError("--decision-position must be non-negative")
        }
        try validateQuestionFlags(mode: parsedMode)
        _ = try QwenAudioCLIHelper.resolveEndpointURL(endpoint ?? Self.defaultEndpoint, path: QwenAudioDecisionAndAlignController.decisionsPath)
    }

    public func buildRequest(audioData: Data) throws(BasaltError) -> QwenAudioDecisionRequest {
        guard let parsedMode = QwenAudioJevDecisionMode(rawValue: mode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) else {
            throw .invalidRequestStructure(details: "invalid decision mode")
        }
        return QwenAudioDecisionRequest(audio: audioData.base64EncodedString(), prompt: prompt, mode: parsedMode) { req in
            req.model = model
            req.format = format
            req.sampleRate = sampleRate
            req.options = option.isEmpty ? nil : option
            req.scoreLevels = scoreLevels
            req.minScore = minScore
            req.maxScore = maxScore
            req.decisionPosition = decisionPosition
        }
    }

    public func loadValidatedRequest(
        maxChoiceOptions: Int = QwenAudioDecisionRequest.defaultMaxChoiceOptions,
        maxScoreLevels: Int = QwenAudioDecisionRequest.defaultMaxScoreLevels
    ) throws(BasaltError) -> (wire: QwenAudioDecisionRequest, validated: QwenAudioValidatedDecisionRequest) {
        let wire = try buildRequest(audioData: try QwenAudioCLIHelper.readAudioFile(audioFile))
        let validated = try wire.validated(maxChoiceOptions: maxChoiceOptions, maxScoreLevels: maxScoreLevels)
        return (wire, validated)
    }

    public func execute(using session: QwenAudioJevSession) async throws -> String {
        try validate()
        let (_, validated) = try loadValidatedRequest(maxChoiceOptions: session.maxChoiceOptions, maxScoreLevels: session.maxScoreLevels)
        return try QwenAudioCLIHelper.encodePrettyJSON(try await session.decide(validated))
    }

    public func execute(transport: any QwenAudioHTTPTransport = URLSessionQwenAudioTransport()) async throws -> String {
        try validate()
        let (wire, _) = try loadValidatedRequest()
        let url = try QwenAudioCLIHelper.resolveEndpointURL(endpoint ?? Self.defaultEndpoint, path: QwenAudioDecisionAndAlignController.decisionsPath)
        let decoded: QwenAudioDecisionResponse = try await QwenAudioCLIHelper.postJSON(
            wire, to: url, label: "audio decide", transport: transport
        )
        return try QwenAudioCLIHelper.encodePrettyJSON(decoded)
    }

    public mutating func run() async throws {
        do {
            print(try await execute())
        } catch {
            fputs("[audio decide] \(SecretRedactor.redact(error.localizedDescription))\n", stderr)
            throw ExitCode.failure
        }
    }

    private func validateQuestionFlags(mode parsedMode: QwenAudioJevDecisionMode) throws {
        let question: QwenAudioJevQuestionKind
        switch parsedMode {
        case .choice:
            guard scoreLevels == nil, minScore == nil, maxScore == nil else {
                throw ValidationError("--mode choice does not accept --score-levels, --min-score, or --max-score")
            }
            question = .choice(options: option)
        case .noul:
            guard option.isEmpty, scoreLevels == nil, minScore == nil, maxScore == nil else {
                throw ValidationError("--mode noul does not accept --option or score bounds")
            }
            question = .noul
        case .score:
            guard option.isEmpty else {
                throw ValidationError("--mode score does not accept --option")
            }
            let levels = scoreLevels ?? QwenAudioDecisionRequest.defaultMaxScoreLevels
            question = .score(levels: levels, minValue: minScore ?? 1.0, maxValue: maxScore ?? Double(levels))
        }
        do {
            try QwenAudioJevDecisionCore.validate(question: question, config: QwenAudioJevConfiguration())
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}

enum QwenAudioCLIHelper {
    static func validateAudioPath(_ rawPath: String) throws {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw ValidationError("Audio file path must be non-empty without null bytes")
        }
    }

    static func validateOptionalModel(_ model: String?) throws {
        guard let model else { return }
        guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, model.count <= 256 else {
            throw ValidationError("--model must be 1...256 non-whitespace characters")
        }
    }

    static func validateFormatAndRate(format: String, sampleRate: Int?) throws {
        let lowered = format.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard QwenAudioPayloadAudio.supportedFormats.contains(lowered) else {
            throw ValidationError("--format must be wav, pcm, or pcm_16k")
        }
        if let sampleRate, !AudioChunk.validSampleRateRange.contains(sampleRate) {
            throw ValidationError("--sample-rate must be in \(AudioChunk.validSampleRateRange) Hz")
        }
        if lowered == "pcm_16k", let sampleRate, sampleRate != QwenAudioPayloadAudio.targetSampleRate {
            throw ValidationError("--format pcm_16k requires --sample-rate \(QwenAudioPayloadAudio.targetSampleRate)")
        }
    }

    static func readAudioFile(_ rawPath: String) throws(BasaltError) -> Data {
        let expanded = (rawPath.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).expandingTildeInPath
        return try PosixIO.readRegularFile(path: expanded, maxBytes: AudioClip.maxBytes, allowSymlinks: true)
    }

    static func resolveEndpointURL(_ rawBase: String, path: String) throws -> URL {
        let trimmed = rawBase.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        return try validatedEndpoint(URL(string: normalized + path))
    }

    static func validatedEndpoint(_ url: URL?) throws -> URL {
        guard let url, let components = URLComponents(url: url, resolvingAgainstBaseURL: true),
              let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = components.host, !host.isEmpty,
              components.user == nil, components.password == nil, components.query == nil, components.fragment == nil,
              components.port.map({ (1 ... 65535).contains($0) }) ?? true else {
            throw ValidationError("Expected an HTTP(S) --endpoint without credentials, query, or fragment")
        }
        return url
    }

    static func postJSON<RequestBody: Encodable, ResponseBody: Decodable>(
        _ body: RequestBody, to url: URL, label: String, transport: any QwenAudioHTTPTransport
    ) async throws -> ResponseBody {
        let payload = try QwenAudio4ASRFormatter.encodeJSON(body)
        let http: QwenAudioHTTPResponse
        do {
            http = try await transport.post(url: url, body: payload)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError {
            throw BasaltError.inferenceError("\(label) network error \(error.errorCode)")
        } catch {
            throw BasaltError.inferenceError("\(label) request failed")
        }
        guard (200 ... 299).contains(http.statusCode) else {
            throw BasaltError.inferenceError("\(label) HTTP \(http.statusCode)")
        }
        do {
            return try JSONDecoder().decode(ResponseBody.self, from: http.body)
        } catch {
            throw BasaltError.inferenceError("\(label) invalid JSON response")
        }
    }

    static func encodePrettyJSON(_ value: some Encodable) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return String(decoding: try encoder.encode(value), as: UTF8.self)
    }
}
