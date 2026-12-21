import Foundation
import Testing
import MLX
import MLXNN
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltSpeech

private enum FullDuplexSpeechTestHelpers {
    static func bruteForceCTCLogLikelihood(
        logProbs: [[Double]],
        targets: [Int],
        blank: Int
    ) -> Double {
        let timeSteps = logProbs.count
        let vocabSize = logProbs[0].count
        var totalPaths = 1
        for _ in 0 ..< timeSteps {
            totalPaths *= vocabSize
        }
        var matchingLogs: [Double] = []
        for pathCode in 0 ..< totalPaths {
            var code = pathCode
            var collapsed: [Int] = []
            var prev = -1
            var pathLogProb = 0.0
            for t in 0 ..< timeSteps {
                let sym = code % vocabSize
                code /= vocabSize
                pathLogProb += logProbs[t][sym]
                if sym != prev {
                    if sym != blank { collapsed.append(sym) }
                    prev = sym
                }
            }
            if collapsed == targets { matchingLogs.append(pathLogProb) }
        }
        guard let maxLog = matchingLogs.max() else { return -Double.infinity }
        let sumExp = matchingLogs.reduce(0.0) { $0 + exp($1 - maxLog) }
        return maxLog + log(sumExp)
    }

    static func normalizedLogProbs(frames: Int, vocab: Int, seed: Int) -> [[Double]] {
        (0 ..< frames).map { t in
            let logits = (0 ..< vocab).map { v in
                sin(Double((t + 1) * 13 + (v + 1) * 29 + seed * 7) * 0.37) * 1.4
            }
            let maxLogit = logits.max() ?? 0
            let denom = log(logits.reduce(0.0) { $0 + exp($1 - maxLogit) }) + maxLogit
            return logits.map { $0 - denom }
        }
    }

    static func nearestCodewordIndex(vector: [Float], tableFlat: [Float], count: Int, dim: Int) -> Int {
        var bestIdx = 0
        var bestDist = Float.infinity
        for k in 0 ..< count {
            var dist: Float = 0
            for j in 0 ..< dim {
                let diff = vector[j] - tableFlat[k * dim + j]
                dist += diff * diff
            }
            if dist < bestDist {
                bestDist = dist
                bestIdx = k
            }
        }
        return bestIdx
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        let check = isFinite(array).all()
        eval(check)
        return check.item(Bool.self)
    }

    static func l2Norm(_ array: MLXArray) -> Float {
        let sumSq = (array.asType(.float32) * array.asType(.float32)).sum()
        eval(sumSq)
        return sumSq.item(Float.self).squareRoot()
    }
}

@Suite("PersonaPlex, VoiceChat, Qwen-Omni MLX & Listing B.12 speech stack (#816)", .serialized)
struct FullDuplexPersonaStackTests {
    @Test("Listing B.12 CTC forward log-likelihood matches brute-force sum over all valid alignments including repeated labels")
    func ctcForwardMatchesBruteForceIncludingRepeatedLabels() throws {
        let cases: [(frames: Int, vocab: Int, targets: [Int], seed: Int)] = [
            (4, 3, [1, 2], 1),
            (5, 3, [1, 1], 2),
            (5, 4, [2, 2, 1], 3),
            (4, 3, [], 4),
        ]
        for testCase in cases {
            let logProbs = FullDuplexSpeechTestHelpers.normalizedLogProbs(
                frames: testCase.frames,
                vocab: testCase.vocab,
                seed: testCase.seed
            )
            let dpScore = try ListingB12Reference.ctcForwardLogLikelihood(
                logProbs: logProbs,
                targets: testCase.targets,
                blank: 0
            )
            let bruteScore = FullDuplexSpeechTestHelpers.bruteForceCTCLogLikelihood(
                logProbs: logProbs,
                targets: testCase.targets,
                blank: 0
            )
            #expect(dpScore.isFinite)
            #expect(abs(dpScore - bruteScore) <= 1e-5)
        }
        #expect(throws: BasaltError.self) {
            _ = try ListingB12Reference.ctcForwardLogLikelihood(logProbs: [], targets: [1], blank: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try ListingB12Reference.ctcForwardLogLikelihood(logProbs: [[-0.5, -0.5]], targets: [0], blank: 0)
        }
    }

    @Test("Listing B.12 ResidualVQAudioTokenizer decreases residual norm per stage, matches nearest codeword, and flows STE gradients")
    func residualVQStageNormsNearestLookupAndSTEGradients() throws {
        let rvq = try withRandomState(MLXRandom.RandomState(seed: 101)) {
            try ResidualVQAudioTokenizer(latentDim: 8, numCodebooks: 4, codebookSize: 16, commitmentWeight: 0.25)
        }
        let z = withRandomState(MLXRandom.RandomState(seed: 202)) {
            MLXRandom.normal([2, 3, 8]).asType(.float32) * Float(0.6)
        }
        eval(rvq, z)

        let stageNorms = rvq.stageResidualNorms(z)
        #expect(stageNorms.count == 5)
        #expect(stageNorms[4] < stageNorms[0])

        let (zQ, codes, commitLoss) = rvq(z)
        eval(zQ, codes, commitLoss)
        #expect(zQ.shape == [2, 3, 8])
        #expect(codes.shape == [2, 3, 4])
        #expect(FullDuplexSpeechTestHelpers.allFinite(zQ))
        #expect(commitLoss.item(Float.self) >= 0)

        let cb0Weights = rvq.codebooks[0].weight.asType(.float32)
        eval(cb0Weights)
        let bestIdx = FullDuplexSpeechTestHelpers.nearestCodewordIndex(
            vector: z[0, 0].asArray(Float.self),
            tableFlat: cb0Weights.asArray(Float.self),
            count: 16,
            dim: 8
        )
        #expect(Int(codes[0, 0, 0].item(Int32.self)) == bestIdx)

        let target = MLXArray.zeros(like: z)
        let modelVG = valueAndGrad(model: rvq) { (model: ResidualVQAudioTokenizer, arrays: [MLXArray]) -> [MLXArray] in
            let (quantized, _, commit) = model(arrays[0])
            return [mseLoss(predictions: quantized, targets: arrays[1], reduction: .mean) + commit]
        }
        let (losses, modelGrads) = modelVG(rvq, [z, target])
        eval(losses)
        let flattenedGrads = modelGrads.flattened()
        eval(flattenedGrads.map(\.1))
        #expect(flattenedGrads.contains { FullDuplexSpeechTestHelpers.l2Norm($0.1) > 1e-6 })

        let inputVG = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            let (quantized, _, commit) = rvq(inputs[0])
            return [mseLoss(predictions: quantized, targets: target, reduction: .mean) + commit]
        }
        let (_, inputGrads) = inputVG([z])
        eval(inputGrads)
        #expect(FullDuplexSpeechTestHelpers.allFinite(inputGrads[0]))
        #expect(FullDuplexSpeechTestHelpers.l2Norm(inputGrads[0]) > 1e-5)
    }

    @Test("Listing B.12 FiniteScalarQuantizerMLX matches CPU reference exactly and flows STE gradients through round")
    func finiteScalarQuantizerParityAndSTEGradientFlow() throws {
        let levels = [8, 5, 5, 5]
        let fsq = try withRandomState(MLXRandom.RandomState(seed: 303)) {
            try FiniteScalarQuantizerMLX(inputDim: 12, levels: levels)
        }
        eval(fsq)

        let rawSamples: [[Double]] = [
            [-1.3, 0.25, 0.9, -0.45],
            [0.0, -0.75, 1.8, 0.12],
            [2.4, 0.61, -1.9, 0.85],
        ]
        let projected = MLXArray(rawSamples.flatMap { $0.map(Float.init) }).reshaped(3, 4)
        let (qMLX, idxMLX) = fsq.quantizeLatent(projected)
        eval(qMLX, idxMLX)

        let indices = idxMLX.asArray(Int32.self)
        let qVals = qMLX.asArray(Float.self)
        for row in 0 ..< rawSamples.count {
            let ref = try ListingB12Reference.fsqQuantizeReference(values: rawSamples[row], levels: levels)
            #expect(Int(indices[row]) == ref.index)
            for col in 0 ..< levels.count {
                #expect(abs(Double(qVals[row * levels.count + col]) - ref.quantized[col]) <= 1e-5)
            }
        }

        let h = withRandomState(MLXRandom.RandomState(seed: 404)) { MLXRandom.normal([2, 12]).asType(.float32) }
        let target = MLXArray.zeros(like: h)
        let modelVG = valueAndGrad(model: fsq) { (model: FiniteScalarQuantizerMLX, arrays: [MLXArray]) -> [MLXArray] in
            let (out, _) = model(arrays[0])
            return [mseLoss(predictions: out, targets: arrays[1], reduction: .mean)]
        }
        let (_, grads) = modelVG(fsq, [h, target])
        let flatGrads = grads.flattened()
        eval(flatGrads.map(\.1))
        let projDownGrad = try #require(flatGrads.first(where: { $0.0.contains("proj_down.weight") })?.1)
        let projUpGrad = try #require(flatGrads.first(where: { $0.0.contains("proj_up.weight") })?.1)
        #expect(FullDuplexSpeechTestHelpers.allFinite(projDownGrad))
        #expect(FullDuplexSpeechTestHelpers.allFinite(projUpGrad))
        #expect(FullDuplexSpeechTestHelpers.l2Norm(projDownGrad) > 1e-5)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(projUpGrad) > 1e-5)
    }

    @Test("Listing B.12 TDTFrameSkippingDecoder skips frames by predicted duration and matches CPU reference")
    func tdtFrameSkippingDecoderMatchesReference() throws {
        let durations = [0, 1, 2, 3, 4]
        let tokenRows: [[Double]] = [
            [0.1, 2.5, 0.2, 0.0],
            [0.1, 0.2, 3.0, 0.0],
            [0.1, 0.2, 0.3, 2.8],
            [3.0, 0.1, 0.2, 0.0],
            [0.1, 0.2, 0.3, 4.0],
            [0.1, 3.5, 0.0, 0.0],
        ]
        let durationRows: [[Double]] = [
            [0.0, 0.1, 4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0],
        ]
        let refTokens = try ListingB12Reference.tdtFrameSkippingDecodeReference(
            tokenLogits: tokenRows,
            durationLogits: durationRows,
            blank: 0,
            durations: durations
        )
        #expect(refTokens == [1, 3, 1])

        let decoder = try TDTFrameSkippingDecoder(blankId: 0, durations: durations)
        let tokMLX = MLXArray(tokenRows.flatMap { $0.map(Float.init) }).reshaped(6, 4)
        let durMLX = MLXArray(durationRows.flatMap { $0.map(Float.init) }).reshaped(6, 5)
        #expect(try decoder.decode(tokenLogits: tokMLX, durationLogits: durMLX) == refTokens)

        let encFrames = MLXArray(Array(0 ..< 6).map(Float.init)).reshaped(6, 1)
        let statefulTokens = try decoder.decode(
            encFrames: encFrames,
            initialState: 0,
            predStep: { tok, count in (MLXArray([Float(tok)]), count + 1) },
            joiner: { frame, _ in
                eval(frame)
                let idx = Int(frame[0].item(Float.self))
                return (tokMLX[idx], durMLX[idx])
            }
        )
        #expect(statefulTokens == refTokens)
    }
}

extension FullDuplexPersonaStackTests {
    @Test("PersonaPlex pinned hybrid text+voice prompt shifts step80ms outputs deterministically with stateful continuity")
    func personaPlexHybridPromptShiftsOutputsAndMaintainsContinuity() throws {
        let cfg = FullDuplexPersonaConfig(temporalDim: 16, depthDim: 12, numCodebooks: 4, textVocabSize: 32, audioVocabSize: 24)
        let model = try withRandomState(MLXRandom.RandomState(seed: 505)) { try FullDuplexPersonaModel(config: cfg) }
        eval(model)

        let promptA = PersonaHybridPrompt(
            personaID: "calm",
            roleText: "Calm assistant",
            textPromptTokens: [1, 4, 7],
            voiceFrames: [[2, 3, 4, 5], [6, 7, 8, 9]]
        )
        let promptTextDiff = PersonaHybridPrompt(
            personaID: "energetic",
            roleText: "Energetic assistant",
            textPromptTokens: [9, 12, 15],
            voiceFrames: [[2, 3, 4, 5], [6, 7, 8, 9]]
        )
        let promptVoiceDiff = PersonaHybridPrompt(
            personaID: "deep",
            roleText: "Calm assistant",
            textPromptTokens: [1, 4, 7],
            voiceFrames: [[14, 15, 16, 17], [18, 19, 20, 21]]
        )

        let hA = try model.conditionOnPersona(promptA)
        let hARepeat = try model.conditionOnPersona(promptA)
        let hTextDiff = try model.conditionOnPersona(promptTextDiff)
        let hVoiceDiff = try model.conditionOnPersona(promptVoiceDiff)
        eval(hA, hARepeat, hTextDiff, hVoiceDiff)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(hA - hARepeat) <= 1e-6)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(hA - hTextDiff) > 1e-4)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(hA - hVoiceDiff) > 1e-4)

        let userCodes = MLXArray([Int32(3), Int32(5), Int32(7), Int32(9)]).reshaped(1, 4)
        let zeroAgent = MLXArray([Int32(0), Int32(0), Int32(0), Int32(0)]).reshaped(1, 4)
        let prevText = MLXArray([Int32(1)])
        let stepA1 = try model.step80ms(userCodes: userCodes, prevAgentCodes: zeroAgent, prevTextToken: prevText, temporalHidden: hA)
        let stepText1 = try model.step80ms(userCodes: userCodes, prevAgentCodes: zeroAgent, prevTextToken: prevText, temporalHidden: hTextDiff)
        let stepVoice1 = try model.step80ms(userCodes: userCodes, prevAgentCodes: zeroAgent, prevTextToken: prevText, temporalHidden: hVoiceDiff)
        eval(stepA1.textLogits, stepText1.textLogits, stepVoice1.textLogits, stepA1.agentAudioCodes)
        #expect(stepA1.agentAudioCodes.shape == [1, 4])
        #expect(FullDuplexSpeechTestHelpers.l2Norm(stepA1.textLogits - stepText1.textLogits) > 1e-4)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(stepA1.textLogits - stepVoice1.textLogits) > 1e-4)

        let stepA2 = try model.step80ms(
            userCodes: userCodes,
            prevAgentCodes: stepA1.agentAudioCodes,
            prevTextToken: stepA1.agentTextToken,
            temporalHidden: stepA1.temporalHidden,
            injectedToolToken: MLXArray([Int32(11)])
        )
        eval(stepA2.agentTextToken, stepA2.temporalHidden)
        #expect(stepA2.agentTextToken[0].item(Int32.self) == 11)
        #expect(FullDuplexSpeechTestHelpers.l2Norm(stepA2.temporalHidden - stepA1.temporalHidden) > 1e-4)

        let badEmpty = PersonaHybridPrompt(personaID: "bad", roleText: "bad", textPromptTokens: [1], voiceFrames: [])
        let badCap = PersonaHybridPrompt(personaID: "cap", roleText: "cap", textPromptTokens: [1, 2, 3], voiceFrames: [[1, 2, 3, 4], [1, 2, 3, 4]], maxPinnedFrames: 4)
        #expect(throws: BasaltError.self) { _ = try model.conditionOnPersona(badEmpty) }
        #expect(throws: BasaltError.self) { _ = try model.conditionOnPersona(badCap) }
    }

    @Test("NemotronLabs VoiceChat tool-call state machine streams duplex filler frames during pending tool and injects completed result")
    func voiceChatToolCallStreamingAndResultInjection() {
        var state = VoiceChatToolCallState(vadThreshold: 0.5, backchannelFrames: 1, bargeInFrames: 3, silenceAudioCode: 0)
        let first = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 5, modelAudioCodes: [1, 2, 3, 4]))
        #expect(first == .emitDuplexFrame(frameIndex: 0, textToken: 5, audioCodes: [1, 2, 3, 4], isFiller: false, suppressed: false))

        let launch = VoiceChatToolCallStateMachine.reduce(
            &state,
            event: .launchToolCall(callID: "weather-1", toolName: "get_weather", argumentsJSON: "{}", fillerTokens: [90, 91])
        )
        guard case .dispatchAsyncTool(let req) = launch else {
            Issue.record("Expected dispatchAsyncTool effect")
            return
        }
        #expect(req.callID == "weather-1" && req.epoch == 1)

        let f1 = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 7, modelAudioCodes: [5, 6, 7, 8]))
        #expect(f1 == .emitDuplexFrame(frameIndex: 1, textToken: 90, audioCodes: [5, 6, 7, 8], isFiller: true, suppressed: false))
        let bc = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [1, 1, 1, 1], vadProbability: 0.8, frameDurationMs: 80.0))
        #expect(bc == .acknowledgeBackchannel(frameIndex: 2))
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [0, 0, 0, 0], vadProbability: 0.1, frameDurationMs: 80.0))
        let f2 = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 8, modelAudioCodes: [9, 10, 11, 12]))
        #expect(f2 == .emitDuplexFrame(frameIndex: 2, textToken: 91, audioCodes: [9, 10, 11, 12], isFiller: true, suppressed: false))
        #expect(state.emittedFramesWhileToolPending == 2)

        let response = VoiceChatToolCallResponse(callID: "weather-1", injectedTokens: [42, 43], summaryText: "22C sunny", succeeded: true, epoch: req.epoch)
        #expect(VoiceChatToolCallStateMachine.reduce(&state, event: .completeToolCall(response)) == .injectToolResult(callID: "weather-1", tokens: [42, 43]))
        #expect(state.completedToolCallIDs == ["weather-1"])

        let injected = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 9, modelAudioCodes: [2, 3, 4, 5]))
        #expect(injected == .emitDuplexFrame(frameIndex: 3, textToken: 42, audioCodes: [2, 3, 4, 5], isFiller: false, suppressed: false))
    }

    @Test("NemotronLabs VoiceChat tool-call state machine bumps epoch on barge-in and drops stale tool response")
    func voiceChatToolCallBargeInDropsStaleResponse() {
        var state = VoiceChatToolCallState(vadThreshold: 0.5, backchannelFrames: 1, bargeInFrames: 3, silenceAudioCode: 0)
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 3, modelAudioCodes: [1, 2, 3, 4]))
        let launch = VoiceChatToolCallStateMachine.reduce(
            &state,
            event: .launchToolCall(callID: "calendar-2", toolName: "list_events", argumentsJSON: "{}", fillerTokens: [95])
        )
        guard case .dispatchAsyncTool(let req) = launch else {
            Issue.record("Expected dispatchAsyncTool effect")
            return
        }
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [2, 2, 2, 2], vadProbability: 0.9, frameDurationMs: 80.0))
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [2, 2, 2, 2], vadProbability: 0.9, frameDurationMs: 80.0))
        let bargeIn = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [2, 2, 2, 2], vadProbability: 0.9, frameDurationMs: 80.0))
        #expect(bargeIn == .cancelPendingToolOnBargeIn(frameIndex: 1, cancelledCallID: "calendar-2", newEpoch: 2))

        let suppressed = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 10, modelAudioCodes: [4, 5, 6, 7]))
        #expect(suppressed == .emitDuplexFrame(frameIndex: 1, textToken: 10, audioCodes: [0, 0, 0, 0], isFiller: false, suppressed: true))

        let stale = VoiceChatToolCallResponse(callID: "calendar-2", injectedTokens: [77], summaryText: "stale", succeeded: true, epoch: req.epoch)
        #expect(VoiceChatToolCallStateMachine.reduce(&state, event: .completeToolCall(stale)) == .dropStaleToolResult(callID: "calendar-2", responseEpoch: 1, currentEpoch: 2))
        #expect(state.droppedStaleToolCount == 1)
    }

    @Test("QwenOmniThinkerTalkerMLX interoperates with OmniThinkerTalkerSpec and streams synchronous text, codec codes, and bounded PCM")
    func qwenOmniThinkerTalkerStreamingPackets() throws {
        let spec = OmniThinkerTalkerSpec(
            variant: .qwen3Omni,
            thinkerHiddenSize: 16,
            talkerHiddenSize: 12,
            textVocabSize: 48,
            numCodebooks: 4,
            codebookSize: 20
        )
        let omni = try withRandomState(MLXRandom.RandomState(seed: 606)) {
            try QwenOmniThinkerTalkerMLX(config: spec.toMLXConfig(audioFeatureDim: 10, visionFeatureDim: 8))
        }
        eval(omni)

        var talkerHidden = omni.initialTalkerHidden(batchSize: 1)
        let audioFeat = withRandomState(MLXRandom.RandomState(seed: 707)) { MLXRandom.normal([1, 10]).asType(.float32) }
        let visionFeat = withRandomState(MLXRandom.RandomState(seed: 808)) { MLXRandom.normal([1, 8]).asType(.float32) }
        eval(audioFeat, visionFeat)

        var packets: [QwenOmniStreamPacket] = []
        var nextToken: Int32 = 3
        for stepIdx in 0 ..< 4 {
            let packet = try omni.streamStep(
                packetIndex: stepIdx,
                inputTextToken: nextToken,
                audioFeatures: stepIdx == 0 ? audioFeat : nil,
                visionFeatures: stepIdx == 0 ? visionFeat : nil,
                talkerHidden: &talkerHidden
            )
            packets.append(packet)
            nextToken = packet.textToken
        }

        #expect(packets.count == 4)
        for (idx, packet) in packets.enumerated() {
            #expect(packet.packetIndex == idx)
            #expect(packet.textToken >= 0 && packet.textToken < Int32(spec.textVocabSize))
            #expect(packet.codecTokens.count == spec.numCodebooks)
            #expect(packet.codecTokens.allSatisfy { $0 >= 0 && $0 < Int32(spec.codebookSize) })
            #expect(packet.pcmSamples.count == spec.samplesPerPacket)
            #expect(packet.pcmSamples.allSatisfy { $0.isFinite && abs($0) <= 1.0 })
            #expect(packet.sampleRate == spec.sampleRate)
        }
        let pcmDiff = zip(packets[0].pcmSamples, packets[1].pcmSamples).reduce(Float(0)) { $0 + abs($1.0 - $1.1) }
        #expect(pcmDiff > 1e-4)
    }
}

extension FullDuplexPersonaStackTests {
    @Test("FSQ even levels reach all L bins (L=2 and L=8 digit 7), reject radix overflow, TDT rejects zero vocab, and VoiceChat recovers from interruption on silence")
    func fsqEvenBinsTdtZeroVocabAndVoiceChatSilenceRecovery() throws {
        let lowBin = try ListingB12Reference.fsqQuantizeReference(values: [-3.0], levels: [2])
        let highBin = try ListingB12Reference.fsqQuantizeReference(values: [3.0], levels: [2])
        #expect(lowBin.index == 0)
        #expect(highBin.index == 1)

        let fsqEven = try FiniteScalarQuantizerMLX(inputDim: 4, levels: [8, 5, 5, 5])
        let maxInput = MLXArray([Float(6.0), Float(6.0), Float(6.0), Float(6.0)], [1, 4])
        let (_, maxIdx) = fsqEven.quantizeLatent(maxInput)
        eval(maxIdx)
        let expectedMax = try ListingB12Reference.fsqQuantizeReference(values: [6.0, 6.0, 6.0, 6.0], levels: [8, 5, 5, 5])
        #expect(expectedMax.index == 8 * 5 * 5 * 5 - 1)
        #expect(Int(maxIdx[0].item(Int32.self)) == expectedMax.index)

        #expect(throws: BasaltError.self) {
            _ = try FiniteScalarQuantizerMLX(inputDim: 4, levels: [1000, 1000, 1000, 1000])
        }

        let tdt = try TDTFrameSkippingDecoder(blankId: 0)
        #expect(throws: BasaltError.self) {
            _ = try tdt.decode(
                tokenLogits: MLXArray.zeros([2, 0], dtype: .float32),
                durationLogits: MLXArray.zeros([2, 5], dtype: .float32)
            )
        }

        var state = VoiceChatToolCallState(vadThreshold: 0.5, backchannelFrames: 1, bargeInFrames: 2, silenceAudioCode: 0)
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 1, modelAudioCodes: [1, 2]))
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [3, 4], vadProbability: 0.9, frameDurationMs: 80.0))
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [3, 4], vadProbability: 0.9, frameDurationMs: 80.0))
        if case .interrupted = state.phase {
        } else {
            Issue.record("Expected interrupted phase after barge-in")
        }
        _ = VoiceChatToolCallStateMachine.reduce(&state, event: .userAudioFrame(codes: [0, 0], vadProbability: 0.0, frameDurationMs: 80.0))
        #expect(state.phase == VoiceChatDuplexPhase.listening)
        let resumed = VoiceChatToolCallStateMachine.reduce(&state, event: .stepDuplexFrame(modelTextToken: 5, modelAudioCodes: [7, 8]))
        if case .emitDuplexFrame(_, let tok, _, _, let suppressed) = resumed {
            #expect(tok == 5)
            #expect(suppressed == false)
        } else {
            Issue.record("Expected resumed unsuppressed duplex frame after silence")
        }

        let extremeState = VoiceChatToolCallState(vadThreshold: 0.5, backchannelFrames: Int.max, bargeInFrames: Int.max)
        #expect(extremeState.backchannelFrames == Int.max - 1)
        #expect(extremeState.bargeInFrames == Int.max)
        #expect(throws: BasaltError.self) {
            _ = try ListingB12Reference.fsqQuantizeReference(values: [100.0], levels: [Int.max])
        }
    }
}
