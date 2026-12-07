import Foundation

public struct DuplexFrameInput: Sendable, Codable, Equatable {
    public var pcmSamples: [Float]
    public var sampleRate: Int
    public var vadOverride: Float?
    public var eotOverride: Float?
    public var speakerPosteriors: [Float]

    public init(
        pcmSamples: [Float],
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        vadOverride: Float? = nil,
        eotOverride: Float? = nil,
        speakerPosteriors: [Float] = []
    ) {
        self.pcmSamples = pcmSamples
        self.sampleRate = max(8_000, sampleRate)
        self.vadOverride = vadOverride
        self.eotOverride = eotOverride
        self.speakerPosteriors = speakerPosteriors
    }
}

public struct DuplexFrameOutput: Sendable, Codable, Equatable {
    public let frameIndex: Int
    public var textToken: Int32?
    public var textPiece: String?
    public let turnDecision: TurnDecision
    public var userAudioCodes: [Int32]
    public var agentAudioCodes: [Int32]
    public var pcmSamples: [Float]
    public let sampleRate: Int
    public let frameLatencyMs: Double

    public init(
        frameIndex: Int,
        turnDecision: TurnDecision,
        pcmSamples: [Float],
        sampleRate: Int,
        frameLatencyMs: Double
    ) {
        self.frameIndex = frameIndex
        self.textToken = nil
        self.textPiece = nil
        self.turnDecision = turnDecision
        self.userAudioCodes = []
        self.agentAudioCodes = []
        self.pcmSamples = pcmSamples
        self.sampleRate = sampleRate
        self.frameLatencyMs = frameLatencyMs
    }
}

public struct DuplexSpeechModelInfo: Sendable, Codable, Equatable {
    public var modelID: String
    public var sampleRate: Int
    public var frameSamples: Int
    public var frameStrideMs: Double
    public var available: Bool

    public init(
        modelID: String,
        sampleRate: Int,
        frameSamples: Int,
        frameStrideMs: Double,
        available: Bool = true
    ) {
        self.modelID = modelID
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
        self.frameStrideMs = frameStrideMs
        self.available = available
    }

    enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case sampleRate = "sample_rate"
        case frameSamples = "frame_samples"
        case frameStrideMs = "frame_stride_ms"
        case available
    }
}

public struct DuplexDelayState: Sendable, Equatable {
    public private(set) var stepIndex: Int = 0
    public private(set) var prevTextToken: Int32
    public private(set) var prevAgentCodes: [Int32]
    public private(set) var generatedTextTokens: [Int32] = []
    public private(set) var bargeInCount: Int = 0
    public var turnCore: VoiceTurnCore
    private let delays: [Int]
    private var delayQueues: [[Int32]]

    public init(
        numCodebooks: Int,
        delays: [Int],
        initialTextToken: Int32 = 1,
        initialAudioToken: Int32 = 0,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig()
    ) {
        let count = max(1, numCodebooks)
        self.prevTextToken = initialTextToken
        self.prevAgentCodes = Array(repeating: initialAudioToken, count: count)
        self.turnCore = VoiceTurnCore(config: turnConfig)
        self.delays = (0 ..< count).map { idx in
            idx < delays.count ? max(0, delays[idx]) : 0
        }
        self.delayQueues = self.delays.map { d in
            Array(repeating: initialAudioToken, count: d)
        }
    }

    public mutating func advance(
        nextText: Int32,
        rawAgentCodes: [Int32],
        vadProbability: Float,
        semanticEOTProbability: Float,
        speakerPosteriors: [Float],
        frameDurationSeconds: Double
    ) -> (delayedAgentCodes: [Int32], decision: TurnDecision) {
        stepIndex += 1
        prevTextToken = nextText
        generatedTextTokens.append(nextText)

        var delayed: [Int32] = []
        delayed.reserveCapacity(delays.count)
        for q in 0 ..< delays.count {
            let emitted = q < rawAgentCodes.count ? rawAgentCodes[q] : 0
            if delays[q] == 0 {
                delayed.append(emitted)
            } else {
                delayQueues[q].append(emitted)
                delayed.append(delayQueues[q].removeFirst())
            }
        }
        prevAgentCodes = rawAgentCodes

        if vadProbability >= turnCore.config.vadSpeechThreshold && stepIndex > 1 {
            bargeInCount += 1
        }
        let decision = turnCore.step(
            vadProbability: vadProbability,
            semanticEOTProbability: semanticEOTProbability,
            speakerPosteriors: speakerPosteriors,
            frameDurationSeconds: frameDurationSeconds
        )
        return (delayed, decision)
    }

    public mutating func reset(initialTextToken: Int32 = 1, initialAudioToken: Int32 = 0) {
        stepIndex = 0
        prevTextToken = initialTextToken
        prevAgentCodes = Array(repeating: initialAudioToken, count: delays.count)
        generatedTextTokens.removeAll()
        bargeInCount = 0
        delayQueues = delays.map { Array(repeating: initialAudioToken, count: $0) }
        turnCore.resetSession()
    }
}

public protocol DuplexSpeechSession: Actor {
    var sampleRate: Int { get async }
    var frameSamples: Int { get async }
    func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput
    func stream(_ input: AsyncThrowingStream<DuplexFrameInput, any Error>) -> AsyncThrowingStream<DuplexFrameOutput, any Error>
    func reset() async
    func close() async
}

public protocol DuplexSpeechProvider: Sendable {
    var info: DuplexSpeechModelInfo { get async }
    func startSession() async throws(BasaltError) -> any DuplexSpeechSession
}
