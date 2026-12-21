import Foundation

public struct PersonaHybridPrompt: Sendable, Codable, Equatable {
    public static let defaultMaxPinnedFrames = 2_048
    public static let absoluteMaxPinnedFrames = 16_384

    public let personaID: String
    public let roleText: String
    public let textPromptTokens: [Int32]
    public let voiceFrames: [[Int32]]
    public let maxPinnedFrames: Int

    public var codebookCount: Int { voiceFrames.first?.count ?? 0 }
    public var totalPinnedSteps: Int { textPromptTokens.count + voiceFrames.count }

    public init(
        personaID: String,
        roleText: String,
        textPromptTokens: [Int32],
        voiceFrames: [[Int32]],
        maxPinnedFrames: Int = PersonaHybridPrompt.defaultMaxPinnedFrames
    ) {
        self.personaID = personaID
        self.roleText = roleText
        self.textPromptTokens = textPromptTokens
        self.voiceFrames = voiceFrames
        self.maxPinnedFrames = maxPinnedFrames
    }

    @discardableResult
    public func validated(
        textVocabSize: Int,
        audioVocabSize: Int,
        numCodebooks: Int
    ) throws(BasaltError) -> PersonaHybridPrompt {
        guard !personaID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "PersonaHybridPrompt requires a non-empty personaID")
        }
        guard maxPinnedFrames >= 1, maxPinnedFrames <= Self.absoluteMaxPinnedFrames else {
            throw .invalidRequestStructure(details: "PersonaHybridPrompt maxPinnedFrames \(maxPinnedFrames) out of bounds")
        }
        guard textVocabSize >= 2, audioVocabSize >= 2, numCodebooks >= 1 else {
            throw .invalidRequestStructure(details: "PersonaHybridPrompt requires valid vocab and codebook sizes")
        }
        guard !textPromptTokens.isEmpty, !voiceFrames.isEmpty else {
            throw .invalidRequestStructure(details: "PersonaHybridPrompt requires non-empty textPromptTokens and voiceFrames")
        }
        guard totalPinnedSteps <= maxPinnedFrames else {
            throw .contextLengthExceeded(maxTokens: maxPinnedFrames, requested: totalPinnedSteps)
        }
        try validateTokenRanges(textVocabSize: textVocabSize, audioVocabSize: audioVocabSize, numCodebooks: numCodebooks)
        return self
    }

    private func validateTokenRanges(
        textVocabSize: Int,
        audioVocabSize: Int,
        numCodebooks: Int
    ) throws(BasaltError) {
        let textLimit = Int32(textVocabSize)
        for token in textPromptTokens {
            guard token >= 0, token < textLimit else {
                throw .invalidRequestStructure(details: "PersonaHybridPrompt text token \(token) out of range")
            }
        }
        let audioLimit = Int32(audioVocabSize)
        for (frameIndex, frame) in voiceFrames.enumerated() {
            guard frame.count == numCodebooks else {
                throw .invalidRequestStructure(details: "PersonaHybridPrompt voiceFrames[\(frameIndex)] width mismatch")
            }
            for code in frame {
                guard code >= 0, code < audioLimit else {
                    throw .invalidRequestStructure(details: "PersonaHybridPrompt audio code \(code) out of range")
                }
            }
        }
    }
}

public struct FullDuplexPersonaConfig: Sendable, Codable, Equatable {
    public var temporalDim: Int
    public var depthDim: Int
    public var numCodebooks: Int
    public var textVocabSize: Int
    public var audioVocabSize: Int
    public var frameDurationMs: Double

    public init(
        temporalDim: Int = 64,
        depthDim: Int = 32,
        numCodebooks: Int = 8,
        textVocabSize: Int = 256,
        audioVocabSize: Int = 128,
        frameDurationMs: Double = 80.0
    ) {
        self.temporalDim = temporalDim
        self.depthDim = depthDim
        self.numCodebooks = numCodebooks
        self.textVocabSize = textVocabSize
        self.audioVocabSize = audioVocabSize
        self.frameDurationMs = frameDurationMs
    }

    @discardableResult
    public func validated(path: String = "full_duplex_persona") throws(BasaltError) -> Self {
        guard temporalDim > 0, depthDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "temporalDim and depthDim must be positive")
        }
        guard numCodebooks >= 1, numCodebooks <= 32 else {
            throw .modelConfigurationInvalid(path: path, reason: "numCodebooks (\(numCodebooks)) must be in 1...32")
        }
        guard textVocabSize >= 2, audioVocabSize >= 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "textVocabSize and audioVocabSize must be >= 2")
        }
        guard frameDurationMs.isFinite, frameDurationMs > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "frameDurationMs must be finite and positive")
        }
        return self
    }
}

public struct QwenOmniThinkerTalkerConfig: Sendable, Codable, Equatable {
    public var thinkerHiddenSize: Int
    public var talkerHiddenSize: Int
    public var textVocabSize: Int
    public var numCodebooks: Int
    public var codebookSize: Int
    public var sampleRate: Int
    public var samplesPerPacket: Int
    public var audioFeatureDim: Int
    public var visionFeatureDim: Int

    public init(
        thinkerHiddenSize: Int = 32,
        talkerHiddenSize: Int = 24,
        textVocabSize: Int = 128,
        numCodebooks: Int = 4,
        codebookSize: Int = 32,
        samplesPerPacket: Int = 240
    ) {
        self.thinkerHiddenSize = thinkerHiddenSize
        self.talkerHiddenSize = talkerHiddenSize
        self.textVocabSize = textVocabSize
        self.numCodebooks = numCodebooks
        self.codebookSize = codebookSize
        self.sampleRate = SpeechRequest.defaultSampleRate
        self.samplesPerPacket = samplesPerPacket
        self.audioFeatureDim = thinkerHiddenSize
        self.visionFeatureDim = thinkerHiddenSize
    }

    @discardableResult
    public func validated(path: String = "qwen_omni") throws(BasaltError) -> Self {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen_omni: sampleRate \(sampleRate) out of range")
        }
        guard thinkerHiddenSize > 0, talkerHiddenSize > 0, textVocabSize >= 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen_omni: hidden sizes and textVocabSize invalid")
        }
        guard numCodebooks >= 1, codebookSize >= 2, samplesPerPacket >= 16 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen_omni: invalid codebook or packet geometry")
        }
        guard audioFeatureDim > 0, visionFeatureDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen_omni: multimodal feature dims must be positive")
        }
        return self
    }
}

public struct QwenOmniStreamPacket: Sendable, Equatable {
    public let packetIndex: Int
    public let textToken: Int32
    public let codecTokens: [Int32]
    public let pcmSamples: [Float]
    public let sampleRate: Int

    public init(packetIndex: Int, textToken: Int32, codecTokens: [Int32], pcmSamples: [Float], sampleRate: Int) {
        self.packetIndex = packetIndex
        self.textToken = textToken
        self.codecTokens = codecTokens
        self.pcmSamples = pcmSamples
        self.sampleRate = sampleRate
    }
}

public struct VoiceChatToolCallRequest: Sendable, Codable, Equatable {
    public let callID: String
    public let toolName: String
    public let argumentsJSON: String
    public let issuedAtFrame: Int
    public let epoch: UInt64

    public init(callID: String, toolName: String, argumentsJSON: String, issuedAtFrame: Int, epoch: UInt64) {
        self.callID = callID
        self.toolName = toolName
        self.argumentsJSON = argumentsJSON
        self.issuedAtFrame = issuedAtFrame
        self.epoch = epoch
    }
}

public struct VoiceChatToolCallResponse: Sendable, Codable, Equatable {
    public let callID: String
    public let injectedTokens: [Int32]
    public let summaryText: String
    public let succeeded: Bool
    public let epoch: UInt64

    public init(callID: String, injectedTokens: [Int32], summaryText: String, succeeded: Bool, epoch: UInt64) {
        self.callID = callID
        self.injectedTokens = injectedTokens
        self.summaryText = summaryText
        self.succeeded = succeeded
        self.epoch = epoch
    }
}

public enum VoiceChatDuplexPhase: Sendable, Codable, Equatable {
    case idle
    case listening
    case speaking
    case backchanneling(sinceFrame: Int)
    case streamingWithPendingTool(VoiceChatToolCallRequest)
    case interrupted(atFrame: Int)
}

public enum VoiceChatDuplexEvent: Sendable, Equatable {
    case userAudioFrame(codes: [Int32], vadProbability: Float, frameDurationMs: Double)
    case launchToolCall(callID: String, toolName: String, argumentsJSON: String, fillerTokens: [Int32])
    case completeToolCall(VoiceChatToolCallResponse)
    case stepDuplexFrame(modelTextToken: Int32, modelAudioCodes: [Int32])
    case resetSession
}

public enum VoiceChatDuplexEffect: Sendable, Equatable {
    case none
    case dispatchAsyncTool(VoiceChatToolCallRequest)
    case emitDuplexFrame(frameIndex: Int, textToken: Int32, audioCodes: [Int32], isFiller: Bool, suppressed: Bool)
    case acknowledgeBackchannel(frameIndex: Int)
    case cancelPendingToolOnBargeIn(frameIndex: Int, cancelledCallID: String?, newEpoch: UInt64)
    case injectToolResult(callID: String, tokens: [Int32])
    case dropStaleToolResult(callID: String, responseEpoch: UInt64, currentEpoch: UInt64)
}

public struct VoiceChatToolCallState: Sendable, Equatable {
    public var phase: VoiceChatDuplexPhase
    public var epoch: UInt64
    public var frameIndex: Int
    public var frameDurationMs: Double
    public var vadThreshold: Float
    public var backchannelFrames: Int
    public var bargeInFrames: Int
    public var consecutiveSpeechFrames: Int
    public var pendingFillerTokens: [Int32]
    public var pendingInjectedTokens: [Int32]
    public var completedToolCallIDs: [String]
    public var droppedStaleToolCount: Int
    public var interruptionCount: Int
    public var backchannelCount: Int
    public var emittedFramesWhileToolPending: Int
    public var silenceAudioCode: Int32
    public var lastUserCodes: [Int32]

    public init(
        vadThreshold: Float = 0.5,
        backchannelFrames: Int = 1,
        bargeInFrames: Int = 3,
        silenceAudioCode: Int32 = 0
    ) {
        self.phase = .idle
        self.epoch = 1
        self.frameIndex = 0
        self.frameDurationMs = VoiceChatToolCallStateMachine.defaultFrameDurationMs
        self.vadThreshold = vadThreshold.isFinite ? min(1, max(0, vadThreshold)) : 0.5
        let clampedBackchannel = min(Int.max - 1, max(1, backchannelFrames))
        self.backchannelFrames = clampedBackchannel
        self.bargeInFrames = max(clampedBackchannel + 1, bargeInFrames)
        self.consecutiveSpeechFrames = 0
        self.pendingFillerTokens = []
        self.pendingInjectedTokens = []
        self.completedToolCallIDs = []
        self.droppedStaleToolCount = 0
        self.interruptionCount = 0
        self.backchannelCount = 0
        self.emittedFramesWhileToolPending = 0
        self.silenceAudioCode = silenceAudioCode
        self.lastUserCodes = []
    }
}

public enum VoiceChatToolCallStateMachine: Sendable {
    public static let defaultFrameDurationMs: Double = 80.0

    public static func reduce(
        _ state: inout VoiceChatToolCallState,
        event: VoiceChatDuplexEvent
    ) -> VoiceChatDuplexEffect {
        switch event {
        case .resetSession:
            state.epoch &+= 1
            state.phase = .idle
            state.consecutiveSpeechFrames = 0
            state.pendingFillerTokens.removeAll()
            state.pendingInjectedTokens.removeAll()
            return .none
        case .userAudioFrame(let codes, let vad, let durationMs):
            return handleUserAudioFrame(&state, codes: codes, vad: vad, durationMs: durationMs)
        case .launchToolCall(let callID, let toolName, let args, let fillerTokens):
            let request = VoiceChatToolCallRequest(
                callID: callID,
                toolName: toolName,
                argumentsJSON: args,
                issuedAtFrame: state.frameIndex,
                epoch: state.epoch
            )
            state.phase = .streamingWithPendingTool(request)
            state.pendingFillerTokens.append(contentsOf: fillerTokens)
            return .dispatchAsyncTool(request)
        case .completeToolCall(let response):
            return handleToolCompletion(&state, response: response)
        case .stepDuplexFrame(let textToken, let audioCodes):
            return handleStepDuplexFrame(&state, textToken: textToken, audioCodes: audioCodes)
        }
    }

    private static func handleUserAudioFrame(
        _ state: inout VoiceChatToolCallState,
        codes: [Int32],
        vad: Float,
        durationMs: Double
    ) -> VoiceChatDuplexEffect {
        state.lastUserCodes = codes
        state.frameDurationMs = durationMs.isFinite && durationMs > 0 ? durationMs : defaultFrameDurationMs
        if vad.isFinite && vad >= state.vadThreshold {
            state.consecutiveSpeechFrames += 1
            return handleOverlap(&state)
        }
        state.consecutiveSpeechFrames = 0
        if case .backchanneling = state.phase {
            state.phase = .speaking
        } else if case .interrupted = state.phase {
            state.phase = .listening
        } else if state.phase == .idle {
            state.phase = .listening
        }
        return .none
    }

    private static func handleOverlap(_ state: inout VoiceChatToolCallState) -> VoiceChatDuplexEffect {
        switch state.phase {
        case .speaking, .backchanneling, .streamingWithPendingTool:
            let pendingCallID: String? = if case .streamingWithPendingTool(let req) = state.phase { req.callID } else { nil }
            if state.consecutiveSpeechFrames >= state.bargeInFrames {
                state.epoch &+= 1
                state.interruptionCount += 1
                state.pendingFillerTokens.removeAll()
                state.pendingInjectedTokens.removeAll()
                state.phase = .interrupted(atFrame: state.frameIndex)
                return .cancelPendingToolOnBargeIn(frameIndex: state.frameIndex, cancelledCallID: pendingCallID, newEpoch: state.epoch)
            }
            if state.consecutiveSpeechFrames == state.backchannelFrames {
                state.backchannelCount += 1
                if case .speaking = state.phase {
                    state.phase = .backchanneling(sinceFrame: state.frameIndex)
                }
                return .acknowledgeBackchannel(frameIndex: state.frameIndex)
            }
            return .none
        case .idle, .listening, .interrupted:
            state.phase = .listening
            return .none
        }
    }

    private static func handleToolCompletion(
        _ state: inout VoiceChatToolCallState,
        response: VoiceChatToolCallResponse
    ) -> VoiceChatDuplexEffect {
        guard case .streamingWithPendingTool(let active) = state.phase,
              active.callID == response.callID,
              response.epoch == state.epoch else {
            state.droppedStaleToolCount += 1
            return .dropStaleToolResult(callID: response.callID, responseEpoch: response.epoch, currentEpoch: state.epoch)
        }
        state.completedToolCallIDs.append(response.callID)
        state.pendingFillerTokens.removeAll()
        state.pendingInjectedTokens.append(contentsOf: response.injectedTokens)
        state.phase = .speaking
        return .injectToolResult(callID: response.callID, tokens: response.injectedTokens)
    }

    private static func handleStepDuplexFrame(
        _ state: inout VoiceChatToolCallState,
        textToken: Int32,
        audioCodes: [Int32]
    ) -> VoiceChatDuplexEffect {
        let emittedIndex = state.frameIndex
        state.frameIndex += 1
        switch state.phase {
        case .interrupted:
            let silence = Array(repeating: state.silenceAudioCode, count: audioCodes.count)
            return .emitDuplexFrame(frameIndex: emittedIndex, textToken: textToken, audioCodes: silence, isFiller: false, suppressed: true)
        case .streamingWithPendingTool:
            state.emittedFramesWhileToolPending += 1
            let token = state.pendingFillerTokens.isEmpty ? textToken : state.pendingFillerTokens.removeFirst()
            return .emitDuplexFrame(frameIndex: emittedIndex, textToken: token, audioCodes: audioCodes, isFiller: true, suppressed: false)
        case .idle, .listening, .speaking, .backchanneling:
            if state.phase == .idle || state.phase == .listening {
                state.phase = .speaking
            }
            let token = state.pendingInjectedTokens.isEmpty ? textToken : state.pendingInjectedTokens.removeFirst()
            return .emitDuplexFrame(frameIndex: emittedIndex, textToken: token, audioCodes: audioCodes, isFiller: false, suppressed: false)
        }
    }
}

public struct FSQReferenceOutput: Sendable, Equatable {
    public let quantized: [Double]
    public let index: Int

    public init(quantized: [Double], index: Int) {
        self.quantized = quantized
        self.index = index
    }
}

public enum ListingB12Reference: Sendable {
    public static let defaultTDTDurations: [Int] = [0, 1, 2, 3, 4]

    public static func ctcForwardLogLikelihood(
        logProbs: [[Double]],
        targets: [Int],
        blank: Int = 0
    ) throws(BasaltError) -> Double {
        try validateCTCInputs(logProbs: logProbs, targets: targets, blank: blank)
        var extended: [Int] = [blank]
        extended.reserveCapacity(targets.count * 2 + 1)
        for target in targets {
            extended.append(target)
            extended.append(blank)
        }
        let timeSteps = logProbs.count
        let extLength = extended.count
        var alpha = Array(repeating: Array(repeating: -Double.infinity, count: extLength), count: timeSteps)
        alpha[0][0] = logProbs[0][extended[0]]
        if extLength > 1 {
            alpha[0][1] = logProbs[0][extended[1]]
        }
        for t in 1 ..< timeSteps {
            for s in 0 ..< extLength {
                var prev = [alpha[t - 1][s]]
                if s >= 1 { prev.append(alpha[t - 1][s - 1]) }
                if s >= 2, extended[s] != blank, extended[s] != extended[s - 2] {
                    prev.append(alpha[t - 1][s - 2])
                }
                alpha[t][s] = logSumExp(prev) + logProbs[t][extended[s]]
            }
        }
        let lastRow = alpha[timeSteps - 1]
        return extLength > 1 ? logSumExp([lastRow[extLength - 1], lastRow[extLength - 2]]) : lastRow[0]
    }

    public static func fsqQuantizeReference(
        values: [Double],
        levels: [Int]
    ) throws(BasaltError) -> FSQReferenceOutput {
        guard !levels.isEmpty, values.count == levels.count else {
            throw .invalidRequestStructure(details: "FSQ expects non-empty matching values and levels")
        }
        var quantized: [Double] = []
        quantized.reserveCapacity(levels.count)
        var index = 0
        var base = 1
        for i in 0 ..< levels.count {
            let level = levels[i]
            let value = values[i]
            guard level >= 2, level <= (1 << 30) else {
                throw .invalidRequestStructure(details: "FSQ level[\(i)] must be in 2...\(1 << 30), got \(level)")
            }
            guard value.isFinite else { throw .nonFiniteLogits }
            let halfW = Double(level - 1) * 0.5
            let scaled = (tanh(value) + 1.0) * halfW
            let digitDouble = min(Double(level - 1), max(0.0, scaled.rounded(.toNearestOrEven)))
            let zQ = digitDouble - halfW
            quantized.append(zQ)
            let digit = Int(digitDouble)
            let (term, o1) = digit.multipliedReportingOverflow(by: base)
            let (nextIdx, o2) = index.addingReportingOverflow(term)
            let (nextBase, o3) = base.multipliedReportingOverflow(by: level)
            guard !o1, !o2, (!o3 || i == levels.count - 1) else {
                throw .invalidRequestStructure(details: "FSQ radix index overflow at dimension \(i)")
            }
            index = nextIdx
            base = nextBase
        }
        return FSQReferenceOutput(quantized: quantized, index: index)
    }

    public static func tdtFrameSkippingDecodeReference(
        tokenLogits: [[Double]],
        durationLogits: [[Double]],
        blank: Int = 0,
        durations: [Int] = ListingB12Reference.defaultTDTDurations
    ) throws(BasaltError) -> [Int] {
        guard tokenLogits.count == durationLogits.count, !durations.isEmpty else {
            throw .invalidRequestStructure(details: "TDT frame count or durations invalid")
        }
        var t = 0
        var transcript: [Int] = []
        while t < tokenLogits.count {
            let tokRow = tokenLogits[t]
            let durRow = durationLogits[t]
            guard !tokRow.isEmpty, durRow.count == durations.count else {
                throw .invalidRequestStructure(details: "TDT logits shape mismatch at frame \(t)")
            }
            let tok = argMax(tokRow)
            let skip = durations[argMax(durRow)]
            if tok != blank {
                transcript.append(tok)
            }
            t += max(1, skip)
        }
        return transcript
    }

    private static func validateCTCInputs(
        logProbs: [[Double]],
        targets: [Int],
        blank: Int
    ) throws(BasaltError) {
        guard let first = logProbs.first, !first.isEmpty else {
            throw .invalidRequestStructure(details: "CTC logProbs must be non-empty")
        }
        let vocabSize = first.count
        guard blank >= 0, blank < vocabSize else {
            throw .invalidRequestStructure(details: "CTC blank id \(blank) out of range")
        }
        for (t, row) in logProbs.enumerated() {
            guard row.count == vocabSize else {
                throw .invalidRequestStructure(details: "CTC row \(t) width mismatch")
            }
            guard row.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        }
        for target in targets {
            guard target >= 0, target < vocabSize, target != blank else {
                throw .invalidRequestStructure(details: "CTC target \(target) invalid")
            }
        }
    }

    private static func logSumExp(_ values: [Double]) -> Double {
        guard let maxVal = values.max(), maxVal.isFinite else { return -Double.infinity }
        var sumExp = 0.0
        for v in values where v.isFinite {
            sumExp += exp(v - maxVal)
        }
        return maxVal + log(sumExp)
    }

    private static func argMax(_ values: [Double]) -> Int {
        var bestIdx = 0
        var bestVal = values[0]
        for idx in 1 ..< values.count where values[idx] > bestVal {
            bestVal = values[idx]
            bestIdx = idx
        }
        return bestIdx
    }
}
