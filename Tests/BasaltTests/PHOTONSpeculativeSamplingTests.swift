import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON speculative drafter stochastic sampling and Philox position reproducibility (#1420, #228)", .serialized)
struct PHOTONSpeculativeSamplingTests {
    private struct TwoTurnSpec {
        let prompt1: [Int]
        let count1: Int
        let prompt2: [Int]
        let count2: Int
        let temperature: Float
        let seed: UInt64
        let basePosition: UInt32
    }

    private static func serialPhiloxDecode(
        model: any LanguageModel,
        spec: TwoTurnSpec
    ) throws -> (turn1: [Int], turn2: [Int]) {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        let sampler = PhiloxGumbelSampler(requestSeed: spec.seed, temperature: spec.temperature, domain: .verify)
        var position = spec.basePosition
        func decodeTurn(input: [Int], count: Int) throws -> [Int] {
            var out: [Int] = []
            var stepTokens = input
            for _ in 0 ..< count {
                let tensor = MLXArray(stepTokens.map(Int32.init)).reshaped(1, stepTokens.count)
                let output = model(LMInput.Text(tokens: tensor), cache: cache, state: state)
                state = output.state
                let sampled = try sampler.sample(logits: output.logits[0, -1, 0...], position: position, domain: .verify)
                eval(cache.flatMap { $0.innerState() } + [sampled])
                let tok = Int(sampled.item(Int32.self))
                out.append(tok)
                position &+= 1
                stepTokens = [tok]
            }
            return out
        }
        let turn1 = try decodeTurn(input: spec.prompt1, count: spec.count1)
        let turn2 = try decodeTurn(input: [turn1[turn1.count - 1]] + spec.prompt2, count: spec.count2)
        return (turn1, turn2)
    }

    private static func serialTurn2AfterGreedyFirstToken(
        model: any LanguageModel,
        spec: TwoTurnSpec,
        usePhilox: Bool
    ) throws -> (tokens: [Int], argmaxTokens: [Int]) {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        let p1Tensor = MLXArray(spec.prompt1.map(Int32.init)).reshaped(1, spec.prompt1.count)
        let pre1 = model(LMInput.Text(tokens: p1Tensor), cache: cache, state: state)
        state = pre1.state
        let anchorTensor = MLX.argMax(pre1.logits[0, -1, 0...], axis: -1)
        eval(cache.flatMap { $0.innerState() } + [anchorTensor])
        let philox = PhiloxGumbelSampler(requestSeed: spec.seed, temperature: spec.temperature, domain: .verify)
        var stepTokens = [Int(anchorTensor.item(Int32.self))] + spec.prompt2
        var emittedOffset = 1
        var out: [Int] = []
        var greedyOut: [Int] = []
        for _ in 0 ..< spec.count2 {
            let tensor = MLXArray(stepTokens.map(Int32.init)).reshaped(1, stepTokens.count)
            let output = model(LMInput.Text(tokens: tensor), cache: cache, state: state)
            state = output.state
            let row = output.logits[0, -1, 0...]
            let argmaxT = MLX.argMax(row, axis: -1)
            let tok: Int
            if usePhilox {
                let pos = spec.basePosition &+ UInt32(truncatingIfNeeded: emittedOffset)
                let sampled = try philox.sample(logits: row, position: pos, domain: .verify)
                eval(cache.flatMap { $0.innerState() } + [argmaxT, sampled])
                tok = Int(sampled.item(Int32.self))
            } else {
                let probs = MLX.softmax(row.asType(.float32) / spec.temperature, axis: -1)
                eval(cache.flatMap { $0.innerState() } + [argmaxT, probs])
                let derived = PHOTONSpeculativeDecodeCore.derivedStochasticSeed(baseSeed: spec.seed, emittedOffset: emittedOffset)
                var rng = SplitMix64(seed: derived)
                tok = DynamicTreeVerifierCore.sample(probabilities: probs.asArray(Float.self), rng: &rng)
            }
            greedyOut.append(Int(argmaxT.item(Int32.self)))
            out.append(tok)
            emittedOffset += 1
            stepTokens = [tok]
        }
        return (out, greedyOut)
    }

    private static func findNonGreedySeed(
        model: any LanguageModel,
        baseSpec: TwoTurnSpec,
        usePhilox: Bool
    ) throws -> (seed: UInt64, tokens: [Int], argmaxTokens: [Int]) {
        for candidate: UInt64 in 1 ... 128 {
            let spec = TwoTurnSpec(
                prompt1: baseSpec.prompt1, count1: baseSpec.count1,
                prompt2: baseSpec.prompt2, count2: baseSpec.count2,
                temperature: baseSpec.temperature, seed: candidate, basePosition: baseSpec.basePosition
            )
            let serial = try serialTurn2AfterGreedyFirstToken(model: model, spec: spec, usePhilox: usePhilox)
            if serial.tokens[0] != serial.argmaxTokens[0] && serial.tokens[1] != serial.argmaxTokens[1] {
                return (candidate, serial.tokens, serial.argmaxTokens)
            }
        }
        throw BasaltError.inferenceError("Failed to find non-greedy seed in 1...128")
    }
}

extension PHOTONSpeculativeSamplingTests {
    @Test("Fixed logits with positive temperature draw differently from argmax and match Philox and SplitMix64 references")
    func fixedLogitsPositiveTemperatureDiffersFromArgmax() throws {
        let fixedLogits: [Float] = [2.0, 1.9, 1.85, 1.8, 1.75, 1.7, 1.65, 1.6]
        let logitsArray = MLXArray(fixedLogits)
        let temperature: Float = 2.0
        let position: UInt32 = 3

        let philoxPick = try #require((UInt64(1) ... 128).compactMap { candidate -> (UInt64, Int)? in
            guard let draw = try? Philox4x32_10.gumbelArgmax(
                logits: fixedLogits, requestSeed: candidate, position: position, domain: .verify, temperature: temperature
            ), draw != 0 else { return nil }
            return (candidate, draw)
        }.first)
        let philoxMode = HybridTreeVerificationMode.philoxStochastic(
            temperature: temperature, seed: philoxPick.0, basePosition: position
        )
        #expect(try HybridTreeVerifier.sampleSingleToken(logits: logitsArray, mode: philoxMode, useMetal: false) == philoxPick.1)
        #expect(try HybridTreeVerifier.sampleSingleToken(logits: logitsArray, mode: philoxMode, useMetal: true) == philoxPick.1)
        #expect(philoxPick.1 != 0)

        let probsTensor = MLX.softmax(logitsArray.asType(.float32) / temperature, axis: -1)
        eval(probsTensor)
        let probs = probsTensor.asArray(Float.self)
        let stochPick = try #require((UInt64(1) ... 128).compactMap { candidate -> (UInt64, Int)? in
            var rng = SplitMix64(seed: candidate)
            let draw = DynamicTreeVerifierCore.sample(probabilities: probs, rng: &rng)
            return draw != 0 ? (candidate, draw) : nil
        }.first)
        let stochDraw = try HybridTreeVerifier.sampleSingleToken(
            logits: logitsArray, mode: .stochastic(temperature: temperature, seed: stochPick.0)
        )
        #expect(stochDraw == stochPick.1)
        #expect(stochDraw != 0)
    }

    @Test("advanceVerificationMode advances Philox basePosition and derives distinct SplitMix64 round seeds")
    func advanceVerificationModeAdvancesPositionAndSeed() {
        let advanced = PHOTONSpeculativeDecodeCore.advanceVerificationMode(
            .philoxStochastic(temperature: 1.2, seed: 42, basePosition: 10),
            emittedOffset: 7
        )
        if case .philoxStochastic(_, _, let advancedPos) = advanced {
            #expect(advancedPos == 17)
        } else {
            Issue.record("Expected philoxStochastic after advanceVerificationMode")
        }
        let s0 = PHOTONSpeculativeDecodeCore.derivedStochasticSeed(baseSeed: 99, emittedOffset: 0)
        let s1 = PHOTONSpeculativeDecodeCore.derivedStochasticSeed(baseSeed: 99, emittedOffset: 1)
        let s2 = PHOTONSpeculativeDecodeCore.derivedStochasticSeed(baseSeed: 99, emittedOffset: 2)
        #expect(s0 == 99)
        #expect(s1 != s0 && s2 != s1 && s2 != s0)
    }
}

extension PHOTONSpeculativeSamplingTests {
    @Test("One-token and two-token Philox continuations apply stochastic sampling at both ends and match serial sampling (#228)")
    func oneAndTwoTokenPhiloxContinuationsMatchSerial() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let baseSpec = TwoTurnSpec(
            prompt1: [3, 7, 11, 15, 19, 23], count1: 1, prompt2: [5, 9, 13, 17], count2: 2,
            temperature: 2.0, seed: 1, basePosition: 4
        )
        let found = try Self.findNonGreedySeed(model: gemma4, baseSpec: baseSpec, usePhilox: true)
        let mode = HybridTreeVerificationMode.philoxStochastic(
            temperature: baseSpec.temperature, seed: found.seed, basePosition: baseSpec.basePosition
        )
        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)

        var session1 = try drafter.beginSession(promptTokens: baseSpec.prompt1, mode: .hierGen)
        let turn1 = try drafter.continueTurn(
            session: &session1, userPromptTokens: baseSpec.prompt2, maxNewTokens: 1, mode: mode
        )
        #expect(turn1.generatedTokens == [found.tokens[0]])
        #expect(turn1.generatedTokens[0] != found.argmaxTokens[0])
        #expect(session1.totalEmittedTokens == 2)

        var session2 = try drafter.beginSession(promptTokens: baseSpec.prompt1, mode: .hierGen)
        let turn2 = try drafter.continueTurn(
            session: &session2, userPromptTokens: baseSpec.prompt2, maxNewTokens: 2, mode: mode
        )
        #expect(turn2.generatedTokens == found.tokens)
        #expect(turn2.generatedTokens[0] != found.argmaxTokens[0])
        #expect(turn2.generatedTokens[1] != found.argmaxTokens[1])
        #expect(session2.totalEmittedTokens == 3)
    }

    @Test("One-token and two-token SplitMix64 stochastic continuations match serial sampling and differ from argmax (#228)")
    func oneAndTwoTokenStochasticContinuationsMatchSerial() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let baseSpec = TwoTurnSpec(
            prompt1: [4, 8, 12, 16, 20, 24], count1: 1, prompt2: [6, 10, 14, 18], count2: 2,
            temperature: 2.0, seed: 1, basePosition: 0
        )
        let found = try Self.findNonGreedySeed(model: gemma4, baseSpec: baseSpec, usePhilox: false)
        let mode = HybridTreeVerificationMode.stochastic(temperature: baseSpec.temperature, seed: found.seed)
        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)

        var session1 = try drafter.beginSession(promptTokens: baseSpec.prompt1, mode: .hierGen)
        let turn1 = try drafter.continueTurn(
            session: &session1, userPromptTokens: baseSpec.prompt2, maxNewTokens: 1, mode: mode
        )
        #expect(turn1.generatedTokens == [found.tokens[0]])
        #expect(turn1.generatedTokens[0] != found.argmaxTokens[0])
        #expect(session1.totalEmittedTokens == 2)

        var session2 = try drafter.beginSession(promptTokens: baseSpec.prompt1, mode: .hierGen)
        let turn2 = try drafter.continueTurn(
            session: &session2, userPromptTokens: baseSpec.prompt2, maxNewTokens: 2, mode: mode
        )
        #expect(turn2.generatedTokens == found.tokens)
        #expect(turn2.generatedTokens[0] != found.argmaxTokens[0])
        #expect(turn2.generatedTokens[1] != found.argmaxTokens[1])
        #expect(session2.totalEmittedTokens == 3)
    }

    @Test("Unsupported stochastic combinations throw BasaltError before mutating target or drafter caches (#228)")
    func unsupportedModesRejectBeforeMutatingCaches() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)
        let prompt1 = [2, 5, 8, 11, 14]
        let prompt2 = [3, 6, 9]
        var session = try drafter.beginSession(promptTokens: prompt1, mode: .hierGen)

        let targetOffsetBefore = session.targetCache[0].offset
        let drafterOffsetBefore = session.drafterCaches[0].offset
        let anchorBefore = session.anchor
        let allTokensBefore = session.allTokens
        let generatedBefore = session.generatedTokens
        let emittedBefore = session.totalEmittedTokens

        let uniform = Array(repeating: Float(1.0 / 256.0), count: 256)
        let unsupportedModes: [HybridTreeVerificationMode] = [
            .stochasticChildProbs(temperature: 0.8, seed: 7, childDraftProbs: [1.0, 0.5]),
            .stochastic(temperature: 0.8, seed: 7, draftProbs: [1: uniform]),
            .philoxStochastic(temperature: -0.5, seed: 7, basePosition: 0),
            .philoxStochastic(temperature: .nan, seed: 7, basePosition: 0),
            .stochastic(temperature: .infinity, seed: 7),
        ]

        for badMode in unsupportedModes {
            #expect(throws: BasaltError.self) {
                _ = try drafter.continueTurn(
                    session: &session, userPromptTokens: prompt2, maxNewTokens: 2, mode: badMode
                )
            }
            #expect(throws: BasaltError.self) {
                _ = try drafter.stepRound(session: &session, remainingNewTokens: 1, mode: badMode)
            }
            #expect(throws: BasaltError.self) {
                _ = try drafter.stepRound(session: &session, remainingNewTokens: 4, mode: badMode)
            }
            #expect(session.targetCache[0].offset == targetOffsetBefore)
            #expect(session.drafterCaches[0].offset == drafterOffsetBefore)
            #expect(session.anchor == anchorBefore)
            #expect(session.allTokens == allTokensBefore)
            #expect(session.generatedTokens == generatedBefore)
            #expect(session.totalEmittedTokens == emittedBefore)
        }
    }
}

extension PHOTONSpeculativeSamplingTests {
    private static func runTwoTurnPhilox(
        drafter: PHOTONSpeculativeDrafter,
        spec: TwoTurnSpec,
        mode: HybridTreeVerificationMode
    ) throws -> (turn1: [Int], turn2: [Int], totalEmitted: Int) {
        var session = try drafter.beginSession(promptTokens: spec.prompt1, mode: .hierGen, verificationMode: mode)
        while session.generatedTokens.count < spec.count1 {
            let remaining = spec.count1 - session.generatedTokens.count
            if try drafter.stepRound(session: &session, remainingNewTokens: remaining, mode: mode) {
                break
            }
        }
        let turn1 = session.generatedTokens
        let turn2Result = try drafter.continueTurn(
            session: &session, userPromptTokens: spec.prompt2, maxNewTokens: spec.count2, mode: mode
        )
        return (turn1, turn2Result.generatedTokens, session.totalEmittedTokens)
    }

    @Test("Multi-round Philox continuation matches serial output across different round sizes K=4 and K=8..16 (#228)")
    func philoxReproducibilityAcrossRoundSizes() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let spec = TwoTurnSpec(
            prompt1: (0 ..< 8).map { ($0 * 7 + 3) % 256 }, count1: 10,
            prompt2: (0 ..< 5).map { ($0 * 11 + 2) % 256 }, count2: 8,
            temperature: 1.5, seed: 2026, basePosition: 10
        )
        let mode = HybridTreeVerificationMode.philoxStochastic(
            temperature: spec.temperature, seed: spec.seed, basePosition: spec.basePosition
        )
        let serial = try Self.serialPhiloxDecode(model: gemma4, spec: spec)
        let greedySpec = TwoTurnSpec(
            prompt1: spec.prompt1, count1: spec.count1, prompt2: spec.prompt2, count2: spec.count2,
            temperature: 0, seed: spec.seed, basePosition: spec.basePosition
        )
        let greedy = try Self.serialPhiloxDecode(model: gemma4, spec: greedySpec)
        #expect(serial.turn1 != greedy.turn1)

        let drafterK4 = try PHOTONSpeculativeDrafter(
            drafter: photon, target: gemma4,
            config: PHOTONSpeculativeConfig(minDraftLength: 4, maxDraftLength: 4, initialDraftLength: 4, decodingMode: .hierGen)
        )
        let runK4 = try Self.runTwoTurnPhilox(drafter: drafterK4, spec: spec, mode: mode)
        #expect(runK4.turn1 == serial.turn1)
        #expect(runK4.turn2 == serial.turn2)
        #expect(runK4.totalEmitted == spec.count1 + spec.count2)

        let drafterK8 = try PHOTONSpeculativeDrafter(
            drafter: photon, target: gemma4,
            config: PHOTONSpeculativeConfig(minDraftLength: 8, maxDraftLength: 16, initialDraftLength: 8, decodingMode: .hierGen)
        )
        let runK8 = try Self.runTwoTurnPhilox(drafter: drafterK8, spec: spec, mode: mode)
        #expect(runK8.turn1 == serial.turn1)
        #expect(runK8.turn2 == serial.turn2)
        #expect(runK8.totalEmitted == spec.count1 + spec.count2)
    }

    @Test("Rejected and partial draft proposals advance Philox basePosition by committed output length and match serial output (#228)")
    func philoxReproducibilityAcrossRejectedAndPartialProposal() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let spec = TwoTurnSpec(
            prompt1: (0 ..< 8).map { ($0 * 7 + 3) % 256 }, count1: 10,
            prompt2: (0 ..< 5).map { ($0 * 11 + 2) % 256 }, count2: 8,
            temperature: 1.5, seed: 2026, basePosition: 10
        )
        let mode = HybridTreeVerificationMode.philoxStochastic(
            temperature: spec.temperature, seed: spec.seed, basePosition: spec.basePosition
        )
        let serial = try Self.serialPhiloxDecode(model: gemma4, spec: spec)
        let drafter = try PHOTONSpeculativeDrafter(
            drafter: photon, target: gemma4,
            config: PHOTONSpeculativeConfig(minDraftLength: 4, maxDraftLength: 4, initialDraftLength: 4, decodingMode: .hierGen)
        )

        var session = try drafter.beginSession(promptTokens: spec.prompt1, mode: .hierGen, verificationMode: mode)
        #expect(session.totalEmittedTokens == 1)
        #expect(session.generatedTokens == [serial.turn1[0]])

        let (draft1, snaps1) = drafter.draftBlock(
            anchorToken: session.anchor, count: 4, caches: session.drafterCaches, mode: .hierGen
        )
        var rejectedDraft = draft1
        rejectedDraft[0] = (serial.turn1[1] + 1) % 256
        _ = try drafter.verifyAndCommit(
            session: &session, draftTokens: rejectedDraft, stepSnapshots: snaps1, eosTokenId: nil, mode: mode
        )
        #expect(session.budgetState.totalAccepted == 0)
        #expect(session.totalEmittedTokens == 2)
        #expect(session.generatedTokens == Array(serial.turn1.prefix(2)))

        let (draft2, snaps2) = drafter.draftBlock(
            anchorToken: session.anchor, count: 4, caches: session.drafterCaches, mode: .hierGen
        )
        var partialDraft = draft2
        partialDraft[0] = serial.turn1[2]
        partialDraft[1] = serial.turn1[3]
        partialDraft[2] = (serial.turn1[4] + 1) % 256
        _ = try drafter.verifyAndCommit(
            session: &session, draftTokens: partialDraft, stepSnapshots: snaps2, eosTokenId: nil, mode: mode
        )
        #expect(session.budgetState.totalAccepted == 2)
        #expect(session.totalEmittedTokens == 5)
        #expect(session.generatedTokens == Array(serial.turn1.prefix(5)))

        while session.generatedTokens.count < spec.count1 {
            let remaining = spec.count1 - session.generatedTokens.count
            if try drafter.stepRound(session: &session, remainingNewTokens: remaining, mode: mode) {
                break
            }
        }
        #expect(session.generatedTokens == serial.turn1)
        let turn2 = try drafter.continueTurn(
            session: &session, userPromptTokens: spec.prompt2, maxNewTokens: spec.count2, mode: mode
        )
        #expect(turn2.generatedTokens == serial.turn2)
        #expect(session.totalEmittedTokens == spec.count1 + spec.count2)
    }
}
