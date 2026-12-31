import Foundation

public enum QwenAudio4OpenWeightStatus: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case closedAPIOnly = "closed_api_only"
    case communityProjector = "community_projector"
    case openWeightsMLX = "open_weights_mlx"
}

public enum QwenAudio4Variant: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case live = "qwen_audio_4_live"
    case asr = "qwen_audio_4_asr"
    case tts = "qwen_audio_4_tts"
    case qwen4AuTProjector = "qwen4_aut_audio_projector"
    case qwen4O4Bridge = "qwen4_o4_audio_bridge"

    public static let asrModelTypes: [String] = [
        "qwen_audio_4_asr", "qwen-audio-4-asr", "qwen4_asr", "qwen4-asr",
    ]
    public static let ttsModelTypes: [String] = [
        "qwen_audio_4_tts", "qwen-audio-4-tts", "qwen4_tts", "qwen4-tts",
    ]
    public static let liveModelTypes: [String] = [
        "qwen_audio_4_live", "qwen-audio-4-live", "qwen4_live", "qwen4-live",
    ]
    public static let auTProjectorModelTypes: [String] = [
        "qwen4_audio", "qwen4_omni", "qwen4_aut_audio", "qwen4_aut_audio_projector", "qwen4-omni-input-mmproj",
    ]
    public static let o4BridgeModelTypes: [String] = [
        "qwen4_o4_audio_bridge", "qwen4_o4_audio", "o4_native",
    ]

    public static let audioTowerCompatibleModelTypes: Set<String> = Set(
        asrModelTypes + auTProjectorModelTypes + o4BridgeModelTypes + [
            "qwen_audio_4_encoder", "qwen4_audio_encoder", "qwen4_omni_audio_encoder",
        ]
    )

    public static let goModelTypes: Set<String> = Set(
        asrModelTypes + auTProjectorModelTypes + o4BridgeModelTypes
    )

    public static let experimentalFlags: [String: String] = Dictionary(
        uniqueKeysWithValues: ttsModelTypes.map { ($0, "--experimental-tts-scaffold") }
            + liveModelTypes.map { ($0, "--experimental-duplex-audio") }
    )

    public var openWeightStatus: QwenAudio4OpenWeightStatus {
        switch self {
        case .live, .asr, .tts: .closedAPIOnly
        case .qwen4AuTProjector, .qwen4O4Bridge: .communityProjector
        }
    }

    public func effectiveOpenWeightStatus(hasLocalMLXWeights: Bool) -> QwenAudio4OpenWeightStatus {
        hasLocalMLXWeights ? .openWeightsMLX : openWeightStatus
    }

    public var modelTypeAliases: [String] {
        switch self {
        case .live: Self.liveModelTypes
        case .asr: Self.asrModelTypes
        case .tts: Self.ttsModelTypes
        case .qwen4AuTProjector: Self.auTProjectorModelTypes
        case .qwen4O4Bridge: Self.o4BridgeModelTypes
        }
    }

    public static let aliasTable: [String: QwenAudio4Variant] = Dictionary(
        uniqueKeysWithValues: allCases.flatMap { variant in
            variant.modelTypeAliases.map { ($0.lowercased(), variant) }
        }
    )

    public static func resolve(modelType: String) -> QwenAudio4Variant? {
        aliasTable[modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()]
    }

    public var hfModality: HFSupportedModalities {
        switch self {
        case .asr: .automaticSpeechRecognition
        case .tts: .textToSpeech
        case .live, .qwen4AuTProjector, .qwen4O4Bridge: .audioTextToText
        }
    }

    public static func inferredHFModality(for modelType: String) -> HFSupportedModalities? {
        resolve(modelType: modelType)?.hfModality
    }
}

public enum QwenAudio4LivePhase: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case standby
    case listening
    case speaking
    case duplexListeningWhileSpeaking = "duplex_listening_while_speaking"
    case interjecting
    case resumed
}

public enum QwenAudio4InterjectionReason: String, Sendable, Codable, Equatable, Hashable {
    case toneUrgency = "tone_urgency"
    case pauseOpportunity = "pause_opportunity"
    case bargeIn = "barge_in"
}

public enum QwenAudio4BackgroundJobKind: String, Sendable, Codable, Equatable, Hashable {
    case reasoning
    case toolCall = "tool_call"
}

public struct QwenAudio4BackgroundJob: Sendable, Codable, Equatable, Hashable {
    public let jobID: String
    public let kind: QwenAudio4BackgroundJobKind
    public let payload: String
    public let enqueuedFrame: Int
    public let epoch: UInt64
    public let dispatchID: UInt64

    public init(
        jobID: String, kind: QwenAudio4BackgroundJobKind, payload: String,
        enqueuedFrame: Int, epoch: UInt64, dispatchID: UInt64
    ) {
        self.jobID = jobID
        self.kind = kind
        self.payload = payload
        self.enqueuedFrame = enqueuedFrame
        self.epoch = epoch
        self.dispatchID = dispatchID
    }
}

public struct QwenAudio4BackgroundCompletion: Sendable, Codable, Equatable, Hashable {
    public let jobID: String
    public let summaryText: String
    public let succeeded: Bool
    public let epoch: UInt64
    public let dispatchID: UInt64

    public init(job: QwenAudio4BackgroundJob, summaryText: String, succeeded: Bool) {
        self.jobID = job.jobID
        self.summaryText = summaryText
        self.succeeded = succeeded
        self.epoch = job.epoch
        self.dispatchID = job.dispatchID
    }
}

public struct QwenAudio4SpeechFrame: Sendable, Codable, Equatable {
    public let userVAD: Float
    public let agentSpeaking: Bool
    public let pauseDurationMs: Double
    public let toneUrgency: Float

    public init(userVAD: Float, agentSpeaking: Bool, pauseDurationMs: Double = 0, toneUrgency: Float = 0) {
        self.userVAD = userVAD
        self.agentSpeaking = agentSpeaking
        self.pauseDurationMs = pauseDurationMs
        self.toneUrgency = toneUrgency
    }
}

public struct QwenAudio4LiveConfig: Sendable, Codable, Equatable {
    public static let maxCompletionsRetained = 64

    public var vadSpeechThreshold: Float
    public var interjectionToneThreshold: Float
    public var interjectionPauseMs: Double
    public var bargeInFrames: Int
    public var maxPendingBackgroundJobs: Int

    public init(
        vadSpeechThreshold: Float = 0.5,
        interjectionToneThreshold: Float = 0.65,
        interjectionPauseMs: Double = 180.0,
        bargeInFrames: Int = 3,
        maxPendingBackgroundJobs: Int = 8
    ) {
        self.vadSpeechThreshold = vadSpeechThreshold
        self.interjectionToneThreshold = interjectionToneThreshold
        self.interjectionPauseMs = interjectionPauseMs
        self.bargeInFrames = bargeInFrames
        self.maxPendingBackgroundJobs = maxPendingBackgroundJobs
    }

    public func validated() throws(BasaltError) -> QwenAudio4LiveConfig {
        guard vadSpeechThreshold.isFinite, (0.0 ... 1.0).contains(vadSpeechThreshold) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_live: vadSpeechThreshold must be finite in 0...1")
        }
        guard interjectionToneThreshold.isFinite, (0.0 ... 1.0).contains(interjectionToneThreshold) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_live: interjectionToneThreshold must be finite in 0...1")
        }
        guard interjectionPauseMs.isFinite, interjectionPauseMs > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_live: interjectionPauseMs must be finite and positive")
        }
        guard bargeInFrames >= 1, bargeInFrames <= 64 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_live: bargeInFrames must be in 1...64")
        }
        guard maxPendingBackgroundJobs >= 1, maxPendingBackgroundJobs <= 64 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_live: maxPendingBackgroundJobs must be in 1...64")
        }
        return self
    }
}

public enum QwenAudio4LiveEvent: Sendable, Equatable {
    case enterStandby
    case resume
    case foregroundFrame(QwenAudio4SpeechFrame)
    case enqueueBackgroundJob(jobID: String, kind: QwenAudio4BackgroundJobKind, payload: String)
    case completeBackgroundJob(QwenAudio4BackgroundCompletion)
    case finishInterjection
}

public enum QwenAudio4LiveEffect: Sendable, Equatable {
    case none
    case phaseChanged(from: QwenAudio4LivePhase, to: QwenAudio4LivePhase, epoch: UInt64)
    case triggeredInterjection(reason: QwenAudio4InterjectionReason, epoch: UInt64)
    case dispatchedBackgroundJob(QwenAudio4BackgroundJob)
    case injectedBackgroundResult(jobID: String, summaryText: String, epoch: UInt64)
    case rejectedStaleBackgroundResult(jobID: String, expectedEpoch: UInt64, receivedEpoch: UInt64)
    case rejectedBackgroundJob(jobID: String, reason: String)
}

public struct QwenAudio4LiveDuplexCore: Sendable, Equatable {
    public let config: QwenAudio4LiveConfig
    public private(set) var phase: QwenAudio4LivePhase = .standby
    public private(set) var epoch: UInt64 = 1
    private var lastDispatchID: UInt64 = 0
    public private(set) var frameIndex: Int = 0
    public private(set) var consecutiveOverlapFrames: Int = 0
    public private(set) var pendingJobs: [QwenAudio4BackgroundJob] = []
    public private(set) var injectedCompletions: [QwenAudio4BackgroundCompletion] = []
    public private(set) var rejectedStaleCompletions: Int = 0
    public private(set) var interjectionCount: Int = 0

    public init(config: QwenAudio4LiveConfig = QwenAudio4LiveConfig()) throws(BasaltError) {
        self.config = try config.validated()
    }

    public mutating func reduce(_ event: QwenAudio4LiveEvent) -> QwenAudio4LiveEffect {
        switch event {
        case .enterStandby:
            return handleStandby()
        case .resume:
            return handleResume()
        case .finishInterjection:
            guard phase == .interjecting else { return .none }
            consecutiveOverlapFrames = 0
            return transition(to: .resumed)
        case .foregroundFrame(let frame):
            return handleForegroundFrame(frame)
        case .enqueueBackgroundJob(let jobID, let kind, let payload):
            return handleEnqueueJob(jobID: jobID, kind: kind, payload: payload)
        case .completeBackgroundJob(let completion):
            return handleCompleteJob(completion)
        }
    }

    private mutating func handleStandby() -> QwenAudio4LiveEffect {
        guard phase != .standby else { return .none }
        epoch &+= 1
        pendingJobs.removeAll()
        injectedCompletions.removeAll()
        consecutiveOverlapFrames = 0
        return transition(to: .standby)
    }

    private mutating func handleResume() -> QwenAudio4LiveEffect {
        guard phase == .standby || phase == .interjecting else { return .none }
        consecutiveOverlapFrames = 0
        return transition(to: .resumed)
    }

    private mutating func handleForegroundFrame(_ frame: QwenAudio4SpeechFrame) -> QwenAudio4LiveEffect {
        guard phase != .standby else { return .none }
        let vad = Self.finiteOrZero(frame.userVAD)
        let tone = Self.finiteOrZero(frame.toneUrgency)
        let pause = Self.nonNegativeFinite(frame.pauseDurationMs)
        frameIndex += 1
        let userSpeaking = vad >= config.vadSpeechThreshold
        if userSpeaking && frame.agentSpeaking {
            return handleOverlap(tone: tone)
        }
        consecutiveOverlapFrames = 0
        if userSpeaking {
            return handleUserOnlySpeech(pauseMs: pause, tone: tone)
        }
        if frame.agentSpeaking {
            return transition(to: .speaking)
        }
        return handleSilenceFrame(pauseMs: pause)
    }

    private mutating func handleUserOnlySpeech(pauseMs: Double, tone: Float) -> QwenAudio4LiveEffect {
        if pauseMs >= config.interjectionPauseMs && tone >= config.interjectionToneThreshold {
            return triggerInterjection(reason: .toneUrgency, bumpEpoch: true)
        }
        return transition(to: .listening)
    }

    private mutating func handleSilenceFrame(pauseMs: Double) -> QwenAudio4LiveEffect {
        if pauseMs >= config.interjectionPauseMs && (phase == .listening || phase == .duplexListeningWhileSpeaking) {
            return triggerInterjection(reason: .pauseOpportunity, bumpEpoch: false)
        }
        if phase == .speaking || phase == .duplexListeningWhileSpeaking {
            return transition(to: .listening)
        }
        return .none
    }

    private static func finiteOrZero(_ value: Float) -> Float {
        value.isFinite ? value : 0
    }

    private static func nonNegativeFinite(_ value: Double) -> Double {
        value.isFinite ? max(0, value) : 0
    }

    private mutating func handleOverlap(tone: Float) -> QwenAudio4LiveEffect {
        consecutiveOverlapFrames += 1
        if tone >= config.interjectionToneThreshold {
            return triggerInterjection(reason: .toneUrgency, bumpEpoch: true)
        }
        if consecutiveOverlapFrames >= config.bargeInFrames {
            return triggerInterjection(reason: .bargeIn, bumpEpoch: true)
        }
        return transition(to: .duplexListeningWhileSpeaking)
    }

    private mutating func handleEnqueueJob(
        jobID: String,
        kind: QwenAudio4BackgroundJobKind,
        payload: String
    ) -> QwenAudio4LiveEffect {
        guard phase != .standby else {
            return .rejectedBackgroundJob(jobID: jobID, reason: "session is in standby")
        }
        let cleanID = jobID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanID.isEmpty else {
            return .rejectedBackgroundJob(jobID: jobID, reason: "empty jobID")
        }
        guard !pendingJobs.contains(where: { $0.jobID == cleanID }) else {
            return .rejectedBackgroundJob(jobID: cleanID, reason: "duplicate pending jobID")
        }
        guard pendingJobs.count < config.maxPendingBackgroundJobs else {
            return .rejectedBackgroundJob(jobID: cleanID, reason: "background job queue full")
        }
        guard lastDispatchID < .max else {
            return .rejectedBackgroundJob(jobID: cleanID, reason: "background dispatch IDs exhausted")
        }
        lastDispatchID += 1
        let job = QwenAudio4BackgroundJob(
            jobID: cleanID,
            kind: kind,
            payload: payload,
            enqueuedFrame: frameIndex,
            epoch: epoch,
            dispatchID: lastDispatchID
        )
        pendingJobs.append(job)
        return .dispatchedBackgroundJob(job)
    }

    private mutating func handleCompleteJob(_ completion: QwenAudio4BackgroundCompletion) -> QwenAudio4LiveEffect {
        guard phase != .standby, completion.epoch == epoch,
              let idx = pendingJobs.firstIndex(where: {
                  $0.dispatchID == completion.dispatchID && $0.jobID == completion.jobID && $0.epoch == completion.epoch
              })
        else {
            rejectedStaleCompletions += 1
            return .rejectedStaleBackgroundResult(jobID: completion.jobID, expectedEpoch: epoch, receivedEpoch: completion.epoch)
        }
        pendingJobs.remove(at: idx)
        if injectedCompletions.count >= QwenAudio4LiveConfig.maxCompletionsRetained {
            injectedCompletions.removeFirst()
        }
        injectedCompletions.append(completion)
        return .injectedBackgroundResult(jobID: completion.jobID, summaryText: completion.summaryText, epoch: epoch)
    }

    private mutating func transition(to next: QwenAudio4LivePhase) -> QwenAudio4LiveEffect {
        guard phase != next else { return .none }
        let previous = phase
        phase = next
        return .phaseChanged(from: previous, to: next, epoch: epoch)
    }

    private mutating func triggerInterjection(reason: QwenAudio4InterjectionReason, bumpEpoch: Bool) -> QwenAudio4LiveEffect {
        if bumpEpoch {
            epoch &+= 1
            pendingJobs.removeAll()
        }
        consecutiveOverlapFrames = 0
        interjectionCount += 1
        phase = .interjecting
        return .triggeredInterjection(reason: reason, epoch: epoch)
    }
}

public enum QwenAudio4TTSDeliveryMode: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case naturalDelivery = "natural_delivery"
    case voiceCloseness = "voice_closeness"
}

public typealias QwenAudio4TTSRequestConfig = QwenAudio4TTSConfig

public struct QwenAudio4TTSConfig: Sendable, Codable, Equatable {
    public static let supportedLanguageCount = 138
    public static let supportedDialectCount = 24
    public static let referenceDurationBounds: ClosedRange<Double> = 1.0 ... 30.0
    public static let speechRateBounds: ClosedRange<Double> = 0.5 ... 2.0
    public static let temperatureBounds: ClosedRange<Float> = 0.0 ... 2.0
    public static let pitchSemitoneBounds: ClosedRange<Float> = -12.0 ... 12.0

    public var modelType: String = "qwen_audio_4_tts"
    public var deliveryMode: QwenAudio4TTSDeliveryMode = .naturalDelivery
    public var language: String = "en"
    public var dialect: String? = nil
    public var speechRate: Double = 1.0
    public var referenceAudioDurationSeconds: Double? = nil
    public var sampleRate: Int = SpeechRequest.defaultSampleRate
    public var temperature: Float = 0.7
    public var pitchSemitones: Float = 0.0

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case deliveryMode = "delivery_mode"
        case language
        case dialect
        case speechRate = "speech_rate"
        case referenceAudioDurationSeconds = "reference_audio_duration_seconds"
        case sampleRate = "sample_rate"
        case temperature
        case pitchSemitones = "pitch_semitones"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public func validated() throws(BasaltError) -> QwenAudio4TTSConfig {
        let lowerModel = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard lowerModel.isEmpty || QwenAudio4Variant.ttsModelTypes.contains(lowerModel) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "unsupported qwen_audio_4_tts model_type '\(modelType)'")
        }
        let cleanLang = try Self.validateTag(language, field: "language", maxScalars: 32, allowSpace: false)
        var cleanDialect: String? = nil
        if let dialect {
            cleanDialect = try Self.validateTag(dialect, field: "dialect", maxScalars: 48, allowSpace: true)
        }
        guard speechRate.isFinite, Self.speechRateBounds.contains(speechRate) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: speechRate must be finite in \(Self.speechRateBounds)")
        }
        if let duration = referenceAudioDurationSeconds {
            guard duration.isFinite, Self.referenceDurationBounds.contains(duration) else {
                throw .invalidRequestStructure(details: "qwen_audio_4_tts: referenceAudioDurationSeconds must be finite in \(Self.referenceDurationBounds)")
            }
        }
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: sampleRate \(sampleRate) outside valid range")
        }
        guard temperature.isFinite, Self.temperatureBounds.contains(temperature) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: temperature must be finite in \(Self.temperatureBounds)")
        }
        guard pitchSemitones.isFinite, Self.pitchSemitoneBounds.contains(pitchSemitones) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: pitchSemitones must be finite in \(Self.pitchSemitoneBounds)")
        }
        var copy = self
        copy.modelType = lowerModel.isEmpty ? "qwen_audio_4_tts" : lowerModel
        copy.language = cleanLang
        copy.dialect = cleanDialect
        return copy
    }

    public static func validateReferenceClip(sampleCount: Int, sampleRate: Int) throws(BasaltError) -> Double {
        guard AudioChunk.validSampleRateRange.contains(sampleRate), sampleCount > 0 else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: reference clip requires positive sampleCount and valid sampleRate")
        }
        let duration = Double(sampleCount) / Double(sampleRate)
        guard duration.isFinite, referenceDurationBounds.contains(duration) else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: reference clip duration \(duration)s outside \(referenceDurationBounds)")
        }
        return duration
    }

    private static func validateTag(_ raw: String, field: String, maxScalars: Int, allowSpace: Bool) throws(BasaltError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.unicodeScalars.count >= 2, trimmed.unicodeScalars.count <= maxScalars else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: \(field) must be 2...\(maxScalars) characters")
        }
        let valid = trimmed.unicodeScalars.allSatisfy { s in
            (s.value >= 65 && s.value <= 90)
                || (s.value >= 97 && s.value <= 122)
                || (s.value >= 48 && s.value <= 57)
                || s == "-" || s == "_" || (allowSpace && s == " ")
        }
        guard valid else {
            throw .invalidRequestStructure(details: "qwen_audio_4_tts: \(field) '\(trimmed)' contains invalid characters")
        }
        return trimmed
    }
}
