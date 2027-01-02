import Foundation
import BasaltCore

public struct MoshiStrictSpec: Sendable, Codable, Equatable {
    public var hiddenSize: Int
    public var depformerDim: Int
    public var temporalLayers: Int
    public var depformerLayers: Int
    public var numAgentCodebooks: Int
    public var numUserCodebooks: Int
    public var textVocabSize: Int
    public var audioVocabSize: Int
    public var sampleRate: Int
    public var frameSamples: Int
    public var delays: [Int]

    public var totalCodebooks: Int { numAgentCodebooks + numUserCodebooks }

    public init(
        hiddenSize: Int = 32,
        depformerDim: Int = 16,
        temporalLayers: Int = 1,
        depformerLayers: Int = 1,
        numAgentCodebooks: Int = 4,
        numUserCodebooks: Int = 4
    ) {
        self.hiddenSize = max(4, hiddenSize)
        self.depformerDim = max(4, depformerDim)
        self.temporalLayers = max(1, temporalLayers)
        self.depformerLayers = max(1, depformerLayers)
        let agentCount = max(1, numAgentCodebooks)
        let userCount = max(1, numUserCodebooks)
        self.numAgentCodebooks = agentCount
        self.numUserCodebooks = userCount
        self.textVocabSize = 64
        self.audioVocabSize = 65
        self.sampleRate = SpeechRequest.defaultSampleRate
        self.frameSamples = 1_920
        let total = agentCount + userCount
        self.delays = [0] + (0 ..< total).map { $0 == 0 || $0 == agentCount ? 0 : 1 }
    }

    public var expectedShapes: [String: [Int]] {
        var shapes: [String: [Int]] = [
            "text_emb.weight": [textVocabSize, hiddenSize],
            "out_norm.weight": [hiddenSize],
            "text_linear.weight": [textVocabSize, hiddenSize],
            "depformer.depformer_text_emb.weight": [textVocabSize, depformerDim],
        ]
        for q in 0 ..< totalCodebooks {
            shapes["emb.\(q).weight"] = [audioVocabSize, hiddenSize]
        }
        for l in 0 ..< temporalLayers {
            let p = "transformer.\(l)."
            shapes[p + "input_layernorm.weight"] = [hiddenSize]
            shapes[p + "post_attention_layernorm.weight"] = [hiddenSize]
            shapes[p + "self_attn.q_proj.weight"] = [hiddenSize, hiddenSize]
            shapes[p + "self_attn.k_proj.weight"] = [hiddenSize, hiddenSize]
            shapes[p + "self_attn.v_proj.weight"] = [hiddenSize, hiddenSize]
            shapes[p + "self_attn.o_proj.weight"] = [hiddenSize, hiddenSize]
            shapes[p + "mlp.gate_proj.weight"] = [hiddenSize * 2, hiddenSize]
            shapes[p + "mlp.up_proj.weight"] = [hiddenSize * 2, hiddenSize]
            shapes[p + "mlp.down_proj.weight"] = [hiddenSize, hiddenSize * 2]
        }
        for s in 0 ..< numAgentCodebooks {
            shapes["depformer.depformer_in.\(s).weight"] = [depformerDim, hiddenSize]
            shapes["depformer.linears.\(s).weight"] = [audioVocabSize - 1, depformerDim]
            if s + 1 < numAgentCodebooks {
                shapes["depformer.depformer_emb.\(s).weight"] = [audioVocabSize, depformerDim]
            }
        }
        for l in 0 ..< depformerLayers {
            let p = "depformer.layers.\(l)."
            shapes[p + "input_layernorm.weight"] = [depformerDim]
            shapes[p + "self_attn.o_proj.weight"] = [depformerDim, depformerDim]
        }
        return shapes
    }
}

public enum MoshiStrictWeightLoader {
    public static func loadStrict(
        from directory: URL,
        spec: MoshiStrictSpec
    ) throws(BasaltError) -> (weights: [String: SpeechTensor], report: StrictWeightLoadReport) {
        let (raw, sourcePath) = try readMoshiCheckpoint(in: directory)
        let mapped = try sanitize(raw: raw, spec: spec, path: sourcePath)
        try SpeechSafetensorsStore.verifyStrict(
            expectedShapes: spec.expectedShapes,
            mapped: mapped,
            family: "moshi",
            path: sourcePath
        )
        let report = StrictWeightLoadReport(
            family: "moshi",
            sourcePath: sourcePath,
            checkpointKeyCount: raw.count,
            loadedParameterCount: mapped.count
        )
        return (mapped, report)
    }

    private static func readMoshiCheckpoint(in directory: URL) throws(BasaltError) -> ([String: SpeechTensor], String) {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        if SpeechSafetensorsStore.isRegularFile(indexURL) {
            return try SpeechSafetensorsStore.readDirectory(
                at: directory,
                preferredFiles: [],
                allowMultiShardFallback: false,
                family: "moshi"
            )
        }
        for file in ["moshi.safetensors", "model.safetensors"] {
            let candidate = directory.appending(component: file)
            if SpeechSafetensorsStore.isRegularFile(candidate) {
                let tensors = try SpeechSafetensorsStore.readFile(at: candidate, family: "moshi")
                return (tensors, candidate.path)
            }
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "moshi: missing safetensors checkpoint (refusing random initialization)"
        )
    }

    private static func sanitize(
        raw: [String: SpeechTensor],
        spec: MoshiStrictSpec,
        path: String
    ) throws(BasaltError) -> [String: SpeechTensor] {
        var out: [String: SpeechTensor] = [:]
        for key in raw.keys.sorted() {
            if key.hasPrefix("mimi.") { continue }
            guard let tensor = raw[key] else { continue }
            let clean = key.hasPrefix("lm.") ? String(key.dropFirst("lm.".count)) : key
            if clean.hasPrefix("transformer.layers.") {
                try mapTemporalKey(clean, tensor: tensor, hidden: spec.hiddenSize, path: path, into: &out)
            } else {
                try mapTopOrDepformerKey(clean, tensor: tensor, path: path, into: &out)
            }
        }
        return out
    }

    private static func mapTemporalKey(
        _ key: String,
        tensor: SpeechTensor,
        hidden: Int,
        path: String,
        into out: inout [String: SpeechTensor]
    ) throws(BasaltError) {
        let stripped = "transformer." + key.dropFirst("transformer.layers.".count)
        let parts = stripped.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else {
            out[stripped] = tensor
            return
        }
        let prefix = "\(parts[0]).\(parts[1])."
        let tail = String(parts[2])
        if tail == "self_attn.in_proj_weight" || tail == "self_attn.in_proj.weight" {
            try splitRows(tensor, sizes: [hidden, hidden, hidden], keys: [
                prefix + "self_attn.q_proj.weight",
                prefix + "self_attn.k_proj.weight",
                prefix + "self_attn.v_proj.weight",
            ], path: path, into: &out)
        } else if tail == "gating.linear_in.weight" {
            let half = tensor.shape.first.map { $0 / 2 } ?? 0
            try splitRows(tensor, sizes: [half, half], keys: [
                prefix + "mlp.gate_proj.weight",
                prefix + "mlp.up_proj.weight",
            ], path: path, into: &out)
        } else {
            let normalized = tail
                .replacingOccurrences(of: "self_attn.out_proj.", with: "self_attn.o_proj.")
                .replacingOccurrences(of: "gating.linear_out.", with: "mlp.down_proj.")
                .replacingOccurrences(of: "norm1.alpha", with: "input_layernorm.weight")
                .replacingOccurrences(of: "norm2.alpha", with: "post_attention_layernorm.weight")
            out[prefix + normalized] = normalized.hasSuffix(".weight") && tensor.shape.count > 1 && tensor.shape.first == 1
                ? SpeechTensor(shape: [tensor.values.count], values: tensor.values)
                : tensor
        }
    }

    private static func mapTopOrDepformerKey(
        _ key: String,
        tensor: SpeechTensor,
        path: String,
        into out: inout [String: SpeechTensor]
    ) throws(BasaltError) {
        var target = key
        var mapped = tensor
        if target == "out_norm.alpha" {
            target = "out_norm.weight"
            mapped = SpeechTensor(shape: [tensor.values.count], values: tensor.values)
        }
        if target.hasPrefix("depformer_in.") || target.hasPrefix("depformer_emb.")
            || target.hasPrefix("linears.") || target.hasPrefix("depformer_text_emb.") {
            target = "depformer." + target
        }
        target = target
            .replacingOccurrences(of: ".self_attn.out_proj.", with: ".self_attn.o_proj.")
            .replacingOccurrences(of: ".norm1.alpha", with: ".input_layernorm.weight")
        if target.hasSuffix(".input_layernorm.weight") && mapped.shape.count > 1 {
            mapped = SpeechTensor(shape: [mapped.values.count], values: mapped.values)
        }
        guard out[target] == nil else {
            throw .weightsCorrupted(path: path, reason: "moshi: duplicate mapped key '\(target)'")
        }
        out[target] = mapped
    }

    private static func splitRows(
        _ tensor: SpeechTensor,
        sizes: [Int],
        keys: [String],
        path: String,
        into out: inout [String: SpeechTensor]
    ) throws(BasaltError) {
        let totalRows = sizes.reduce(0, +)
        guard tensor.shape.count == 2, tensor.shape[0] == totalRows else {
            throw .weightsCorrupted(path: path, reason: "moshi: packed tensor shape \(tensor.shape) != \(totalRows) rows")
        }
        let cols = tensor.shape[1]
        var rowOffset = 0
        for (size, targetKey) in zip(sizes, keys) {
            guard out[targetKey] == nil else {
                throw .weightsCorrupted(path: path, reason: "moshi: duplicate mapped key '\(targetKey)'")
            }
            let start = rowOffset * cols
            let count = size * cols
            out[targetKey] = SpeechTensor(shape: [size, cols], values: Array(tensor.values[start ..< (start + count)]))
            rowOffset += size
        }
    }
}

public struct PersonaVoicePrompt: Sendable, Codable, Equatable {
    public static let maxPinnedWindowFrames = 2_048

    public let personaID: String
    public let rolePrompt: String
    public let roleTokens: [Int32]
    public let voicePromptCodes: [[Int32]]
    public let pinnedWindowFrames: Int

    public init(
        personaID: String,
        rolePrompt: String,
        roleTokens: [Int32],
        voicePromptCodes: [[Int32]],
        pinnedWindowFrames: Int = PersonaVoicePrompt.maxPinnedWindowFrames
    ) {
        self.personaID = personaID
        self.rolePrompt = rolePrompt
        self.roleTokens = roleTokens
        self.voicePromptCodes = voicePromptCodes
        self.pinnedWindowFrames = min(Self.maxPinnedWindowFrames, max(1, pinnedWindowFrames))
    }
}

public struct DuplexToolInvocation: Sendable, Codable, Equatable {
    public let callID: String
    public let toolName: String
    public let argumentsJSON: String
    public let issuedAtFrame: Int
    public let sessionEpoch: UInt64

    public init(
        callID: String,
        toolName: String,
        argumentsJSON: String,
        issuedAtFrame: Int,
        sessionEpoch: UInt64
    ) {
        self.callID = callID
        self.toolName = toolName
        self.argumentsJSON = argumentsJSON
        self.issuedAtFrame = issuedAtFrame
        self.sessionEpoch = sessionEpoch
    }
}

public struct DuplexToolResult: Sendable, Codable, Equatable {
    public let callID: String
    public let outputText: String
    public let succeeded: Bool
    public let sessionEpoch: UInt64

    public init(callID: String, outputText: String, succeeded: Bool, sessionEpoch: UInt64) {
        self.callID = callID
        self.outputText = outputText
        self.succeeded = succeeded
        self.sessionEpoch = sessionEpoch
    }
}

public enum DuplexTurnPhase: Sendable, Codable, Equatable {
    case idle
    case listening
    case speaking
    case backchanneling(resumeFrame: Int)
    case interrupted(bargeInFrame: Int)
    case awaitingToolCall(DuplexToolInvocation)
}

public enum DuplexProtocolEvent: Sendable, Equatable {
    case audioFrame(userCodes: [Int32], vadProbability: Float, semanticEOT: Float, frameDurationSeconds: Double)
    case modelTokens(textToken: Int32, rawAgentCodes: [Int32])
    case requestToolCall(callID: String, toolName: String, argumentsJSON: String)
    case completeToolCall(DuplexToolResult)
    case applyPersona(PersonaVoicePrompt)
    case resetTurn
}

public enum DuplexProtocolEffect: Sendable, Equatable {
    case none
    case emitAgentFrame(delayedAgentCodes: [Int32], textToken: Int32, suppressedByBargeIn: Bool)
    case dispatchToolCall(DuplexToolInvocation)
    case resumeAfterToolCall(callID: String, injectedText: String)
    case acknowledgeBargeIn(frameIndex: Int, cancelledToolCallID: String?)
    case acknowledgeBackchannel(frameIndex: Int)
}

public struct MoshiPersonaDuplexState: Sendable, Equatable {
    public var phase: DuplexTurnPhase
    public var delayState: DuplexDelayState
    public var persona: PersonaVoicePrompt?
    public var sessionEpoch: UInt64
    public var backchannelThresholdFrames: Int
    public var bargeInThresholdFrames: Int
    public var consecutiveUserSpeechFrames: Int
    public var interruptionCount: Int
    public var backchannelCount: Int
    public var completedToolCalls: [String]
    public var droppedStaleToolCalls: Int
    public var lastDelayedUserCodes: [Int32]
    public var lastVAD: Float
    public var lastEOT: Float
    public var lastFrameDuration: Double

    public var pinnedPrefixFrames: Int {
        guard let persona else { return 0 }
        return min(persona.pinnedWindowFrames, persona.voicePromptCodes.count + persona.roleTokens.count)
    }

    public init(
        numAgentCodebooks: Int = 8,
        numUserCodebooks: Int = 8,
        delays: [Int] = [],
        persona: PersonaVoicePrompt? = nil,
        backchannelThresholdFrames: Int = 1,
        bargeInThresholdFrames: Int = 3
    ) {
        self.phase = .idle
        self.delayState = DuplexDelayState(
            numCodebooks: numAgentCodebooks,
            numUserCodebooks: numUserCodebooks,
            delays: delays
        )
        self.persona = persona
        self.sessionEpoch = 1
        self.backchannelThresholdFrames = max(1, backchannelThresholdFrames)
        self.bargeInThresholdFrames = max(self.backchannelThresholdFrames + 1, bargeInThresholdFrames)
        self.consecutiveUserSpeechFrames = 0
        self.interruptionCount = 0
        self.backchannelCount = 0
        self.completedToolCalls = []
        self.droppedStaleToolCalls = 0
        self.lastDelayedUserCodes = []
        self.lastVAD = 0
        self.lastEOT = 0
        self.lastFrameDuration = 0.08
    }
}

public enum MoshiPersonaDuplexReducer {
    public static func reduce(
        _ state: inout MoshiPersonaDuplexState,
        event: DuplexProtocolEvent
    ) -> DuplexProtocolEffect {
        switch event {
        case .applyPersona(let prompt):
            state.persona = prompt
            return .none
        case .resetTurn:
            state.sessionEpoch &+= 1
            state.consecutiveUserSpeechFrames = 0
            state.phase = .idle
            state.delayState.reset()
            return .none
        case .audioFrame(let userCodes, let vad, let eot, let duration):
            return handleAudioFrame(&state, userCodes: userCodes, vad: vad, eot: eot, duration: duration)
        case .modelTokens(let textToken, let rawAgentCodes):
            return handleModelTokens(&state, textToken: textToken, rawAgentCodes: rawAgentCodes)
        case .requestToolCall(let callID, let toolName, let args):
            if case .awaitingToolCall = state.phase {
                state.sessionEpoch &+= 1
            }
            let call = DuplexToolInvocation(
                callID: callID,
                toolName: toolName,
                argumentsJSON: args,
                issuedAtFrame: state.delayState.stepIndex,
                sessionEpoch: state.sessionEpoch
            )
            state.phase = .awaitingToolCall(call)
            return .dispatchToolCall(call)
        case .completeToolCall(let result):
            return handleToolResult(&state, result: result)
        }
    }

    private static func handleAudioFrame(
        _ state: inout MoshiPersonaDuplexState,
        userCodes: [Int32],
        vad: Float,
        eot: Float,
        duration: Double
    ) -> DuplexProtocolEffect {
        state.lastDelayedUserCodes = state.delayState.delayUserCodes(userCodes)
        state.lastVAD = vad
        state.lastEOT = eot
        state.lastFrameDuration = max(0.001, duration.isFinite ? duration : 0.08)
        let isUserSpeaking = vad >= state.delayState.turnCore.config.vadSpeechThreshold
        if isUserSpeaking {
            state.consecutiveUserSpeechFrames += 1
            return classifyUserOverlap(&state)
        }
        state.consecutiveUserSpeechFrames = 0
        if case .backchanneling = state.phase {
            state.phase = .speaking
        } else if state.phase == .idle {
            state.phase = .listening
        }
        return .none
    }

    private static func classifyUserOverlap(_ state: inout MoshiPersonaDuplexState) -> DuplexProtocolEffect {
        switch state.phase {
        case .speaking, .backchanneling:
            if state.consecutiveUserSpeechFrames >= state.bargeInThresholdFrames {
                state.sessionEpoch &+= 1
                state.interruptionCount += 1
                state.phase = .interrupted(bargeInFrame: state.delayState.stepIndex)
                return .acknowledgeBargeIn(frameIndex: state.delayState.stepIndex, cancelledToolCallID: nil)
            }
            if state.consecutiveUserSpeechFrames == state.backchannelThresholdFrames {
                state.backchannelCount += 1
                state.phase = .backchanneling(resumeFrame: state.delayState.stepIndex)
                return .acknowledgeBackchannel(frameIndex: state.delayState.stepIndex)
            }
            return .none
        case .awaitingToolCall(let pending):
            if state.consecutiveUserSpeechFrames >= state.bargeInThresholdFrames {
                state.sessionEpoch &+= 1
                state.interruptionCount += 1
                state.phase = .interrupted(bargeInFrame: state.delayState.stepIndex)
                return .acknowledgeBargeIn(frameIndex: state.delayState.stepIndex, cancelledToolCallID: pending.callID)
            }
            return .none
        case .idle, .listening, .interrupted:
            state.phase = .listening
            return .none
        }
    }

    private static func handleModelTokens(
        _ state: inout MoshiPersonaDuplexState,
        textToken: Int32,
        rawAgentCodes: [Int32]
    ) -> DuplexProtocolEffect {
        let (delayedAgent, _) = state.delayState.advance(
            nextText: textToken,
            rawAgentCodes: rawAgentCodes,
            vadProbability: state.lastVAD,
            semanticEOTProbability: state.lastEOT,
            speakerPosteriors: [],
            frameDurationSeconds: state.lastFrameDuration
        )
        let suppressed: Bool
        switch state.phase {
        case .interrupted, .awaitingToolCall:
            suppressed = true
        case .idle, .listening:
            state.phase = .speaking
            suppressed = false
        case .speaking, .backchanneling:
            suppressed = false
        }
        let emitted = suppressed ? Array(repeating: state.delayState.audioPaddingId, count: delayedAgent.count) : delayedAgent
        return .emitAgentFrame(delayedAgentCodes: emitted, textToken: textToken, suppressedByBargeIn: suppressed)
    }

    private static func handleToolResult(
        _ state: inout MoshiPersonaDuplexState,
        result: DuplexToolResult
    ) -> DuplexProtocolEffect {
        guard case .awaitingToolCall(let pending) = state.phase,
              pending.callID == result.callID,
              result.sessionEpoch == state.sessionEpoch else {
            state.droppedStaleToolCalls += 1
            return .none
        }
        state.completedToolCalls.append(result.callID)
        state.phase = .speaking
        return .resumeAfterToolCall(callID: result.callID, injectedText: result.outputText)
    }
}

public protocol DuplexToolCallExecutor: Sendable {
    func execute(_ call: DuplexToolInvocation) async throws(BasaltError) -> DuplexToolResult
}

public actor MoshiPersonaDuplexCoordinator {
    private var state: MoshiPersonaDuplexState
    private let toolExecutor: (any DuplexToolCallExecutor)?
    private var closed = false

    public init(
        state: MoshiPersonaDuplexState = MoshiPersonaDuplexState(),
        toolExecutor: (any DuplexToolCallExecutor)? = nil
    ) {
        self.state = state
        self.toolExecutor = toolExecutor
    }

    public var snapshot: MoshiPersonaDuplexState { state }

    public func process(_ event: DuplexProtocolEvent) throws(BasaltError) -> DuplexProtocolEffect {
        guard !closed else { throw .modelNotLoaded }
        return MoshiPersonaDuplexReducer.reduce(&state, event: event)
    }

    public func invokeTool(
        callID: String,
        toolName: String,
        argumentsJSON: String
    ) async throws(BasaltError) -> DuplexProtocolEffect {
        guard !closed else { throw .modelNotLoaded }
        let effect = MoshiPersonaDuplexReducer.reduce(
            &state,
            event: .requestToolCall(callID: callID, toolName: toolName, argumentsJSON: argumentsJSON)
        )
        guard case .dispatchToolCall(let call) = effect, let toolExecutor else {
            return effect
        }
        let result: DuplexToolResult
        do {
            result = try await toolExecutor.execute(call)
        } catch {
            if !closed,
               state.sessionEpoch == call.sessionEpoch,
               case .awaitingToolCall(let pending) = state.phase,
               pending.callID == call.callID {
                _ = MoshiPersonaDuplexReducer.reduce(
                    &state,
                    event: .completeToolCall(
                        DuplexToolResult(
                            callID: call.callID,
                            outputText: "",
                            succeeded: false,
                            sessionEpoch: call.sessionEpoch
                        )
                    )
                )
            }
            throw error
        }
        guard !closed else { throw .modelNotLoaded }
        let fencedResult = (call.sessionEpoch == state.sessionEpoch)
            ? result
            : DuplexToolResult(
                callID: result.callID,
                outputText: result.outputText,
                succeeded: result.succeeded,
                sessionEpoch: call.sessionEpoch
            )
        return MoshiPersonaDuplexReducer.reduce(&state, event: .completeToolCall(fencedResult))
    }

    public func close() {
        withTaskCancellationShield {
            guard !closed else { return }
            closed = true
            _ = MoshiPersonaDuplexReducer.reduce(&state, event: .resetTurn)
        }
    }
}
