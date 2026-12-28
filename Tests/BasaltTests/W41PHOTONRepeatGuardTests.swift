import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("W41 PHOTON P193-C Surgical Repeat-Guard Core & Runtime Parity (#1492, #228)")
struct W41PHOTONRepeatGuardTests {
    private static func makeRowLogits(
        vocabSize: Int = 180,
        entries: [(Int, Float)],
        fill: Float = -10.0,
        dtype: DType = .float32
    ) -> MLXArray {
        var values = Array(repeating: fill, count: vocabSize)
        for (tokenID, score) in entries {
            values[tokenID] = score
        }
        return MLXArray(values).reshaped(1, vocabSize).asType(dtype)
    }

    private static func oracleP193Eligible(history: [Int], candidate: Int) -> Bool {
        guard history.count >= 5 else { return false }
        let ids = history + [candidate]
        var trigrams: [(Int, Int, Int)] = []
        trigrams.reserveCapacity(ids.count - 2)
        for idx in 0 ..< (ids.count - 2) {
            trigrams.append((ids[idx], ids[idx + 1], ids[idx + 2]))
        }
        let current = trigrams[trigrams.count - 1]
        let prev1 = trigrams[trigrams.count - 2]
        let prev2 = trigrams[trigrams.count - 3]
        let priorCount = trigrams.dropLast(1).reduce(0) { $0 + ($1 == current ? 1 : 0) }
        let prev1Seen = trigrams.dropLast(2).contains { $0 == prev1 }
        let prev2Seen = trigrams.dropLast(3).contains { $0 == prev2 }
        return priorCount >= 2 && prev1Seen && prev2Seen
    }

    private static func makePHOTONModel(extra: String = "") throws -> PHOTONModel {
        let model = try TinyModel.make(.photon, adding: extra)
        return try #require(model as? PHOTONModel)
    }

    @Test("P193-C trigger condition matches guard193 reference across period-1, period-2, isolated repeats, and 500 pseudo-random steps")
    func p193OracleTriggerParity() {
        let config = PHOTONRepeatGuardConfig.p193C()

        var stutter = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        var stutterTriggers: [Bool] = []
        for token in [9, 9, 9, 9, 9, 9] {
            stutterTriggers.append(stutter.wouldTrigger(candidateTokenID: token))
            stutter.recordEmitted(token)
        }
        #expect(stutterTriggers == [false, false, false, false, false, true])

        var period2 = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        var period2Triggers: [Bool] = []
        for token in [8, 9, 8, 9, 8, 9, 8, 9] {
            period2Triggers.append(period2.wouldTrigger(candidateTokenID: token))
            period2.recordEmitted(token)
        }
        #expect(period2Triggers == [false, false, false, false, false, false, true, true])

        var isolated = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        for token in [1, 2, 3, 1, 2, 3, 4, 5, 1, 2] {
            isolated.recordEmitted(token)
        }
        #expect(!isolated.wouldTrigger(candidateTokenID: 3))

        var seed: UInt64 = 1492
        for alphabet in 2 ... 6 {
            var state = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
            var history: [Int] = []
            for _ in 0 ..< 100 {
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                let token = 120 + Int((seed >> 33) % UInt64(alphabet))
                let expected = Self.oracleP193Eligible(history: history, candidate: token)
                #expect(state.wouldTrigger(candidateTokenID: token) == expected)
                state.recordEmitted(token)
                history.append(token)
            }
        }
    }

    @Test("Synthetic repeating 3-gram trajectory breaks cyclic loop and records exact telemetry")
    func syntheticRepeatingTrigramBreaksLoopWithExactTelemetry() {
        let config = PHOTONRepeatGuardConfig.p193C()
        var state = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        var emitted: [Int] = []
        for _ in 0 ..< 8 {
            let decision = state.step(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.0)
            emitted.append(decision.selectedTokenID)
        }
        #expect(emitted == [70, 70, 70, 70, 70, 71, 70, 70])
        #expect(state.telemetry == PHOTONRepeatGuardTelemetry(
            steps: 8,
            triggers: 1,
            switches: 1,
            skippedTopSpecial: 0,
            skippedRunnerSpecial: 0,
            runnerStops: 0
        ))

        var cyclic = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        let cycle = [120, 121, 122]
        var cyclicOut: [Int] = []
        for step in 0 ..< 12 {
            let top1 = cycle[step % cycle.count]
            let decision = cyclic.step(top1ID: top1, top1Logit: 4.0, top2ID: 135, top2Logit: 2.5)
            cyclicOut.append(decision.selectedTokenID)
        }
        #expect(cyclicOut == [120, 121, 122, 120, 121, 122, 120, 121, 135, 120, 121, 122])
        #expect(cyclic.telemetry.triggers == 1)
        #expect(cyclic.telemetry.switches == 1)
        #expect(cyclic.telemetry.runnerStops == 0)
    }
}

extension W41PHOTONRepeatGuardTests {
    @Test("Protected special tokens are never suppressed as top1, non-stop controls are never chosen as runner-up, and natural tool stops 1, 49, 50, 106 count in runnerStops")
    func specialTokenProtectionAndStopVsControlTokens() {
        let toolConfig = PHOTONRepeatGuardConfig.p193C().forTurn(withTools: true)
        for specialID in [1, 48, 49, 50, 51, 100, 101, 105, 106] {
            var state = PHOTONRepeatGuardState(config: toolConfig, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state.recordEmitted(specialID) }
            let decision = state.evaluate(top1ID: specialID, top1Logit: 4.0, top2ID: 127, top2Logit: 2.0)
            #expect(decision == .skipTopSpecial(tokenID: specialID))
            #expect(state.telemetry.triggers == 1 && state.telemetry.skippedTopSpecial == 1 && state.telemetry.switches == 0)
        }

        for stopID in [1, 49, 50, 106] {
            var state = PHOTONRepeatGuardState(config: toolConfig, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state.recordEmitted(129) }
            let decision = state.evaluate(top1ID: 129, top1Logit: 4.0, top2ID: stopID, top2Logit: 2.0)
            #expect(decision == .switchToRunnerUp(from: 129, to: stopID))
            #expect(state.telemetry.triggers == 1 && state.telemetry.switches == 1 && state.telemetry.runnerStops == 1)
            #expect(state.telemetry.skippedRunnerSpecial == 0)
        }

        for controlID in [0, 2, 3, 4, 46, 47, 48, 51, 52, 98, 100, 101, 105] {
            var state = PHOTONRepeatGuardState(config: toolConfig, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state.recordEmitted(129) }
            let decision = state.evaluate(top1ID: 129, top1Logit: 4.0, top2ID: controlID, top2Logit: 2.0)
            #expect(decision == .skipRunnerSpecial(top: 129, runnerUp: controlID))
            #expect(state.telemetry.triggers == 1 && state.telemetry.skippedRunnerSpecial == 1 && state.telemetry.switches == 0)
            #expect(state.telemetry.runnerStops == 0)
        }

        let baseTurnConfig = PHOTONRepeatGuardConfig.p193C()
        for id in [49, 50] {
            var baseState = PHOTONRepeatGuardState(config: baseTurnConfig, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { baseState.recordEmitted(129) }
            let decision = baseState.evaluate(top1ID: 129, top1Logit: 4.0, top2ID: id, top2Logit: 2.0)
            #expect(decision == .skipRunnerSpecial(top: 129, runnerUp: id))
            #expect(baseState.telemetry.skippedRunnerSpecial == 1 && baseState.telemetry.runnerStops == 0)
        }
    }

    @Test("Guard defaults off, enforces P193-B prompt-only SCB opt-in, and resets cleanly across turns without leakage")
    func defaultOffSCBPolicyGateAndMultiTurnReset() {
        let defaultConfig = PHOTONRepeatGuardConfig()
        #expect(!defaultConfig.enabled && defaultConfig.requiresPromptOnlySCB)
        #expect(!defaultConfig.isActive(scbVisibilityMode: .promptOnlyClamped))

        let enabledConfig = PHOTONRepeatGuardConfig.p193C()
        #expect(!enabledConfig.isActive(scbVisibilityMode: nil))
        #expect(!enabledConfig.isActive(scbVisibilityMode: .unrestrictedStock))
        #expect(!enabledConfig.isActive(scbVisibilityMode: .adaptiveLoopClamped(lagThreshold: 0.35)))
        #expect(enabledConfig.isActive(scbVisibilityMode: .promptOnlyClamped))

        var stockState = PHOTONRepeatGuardState(config: enabledConfig, scbVisibilityMode: .unrestrictedStock)
        for _ in 0 ..< 5 { stockState.recordEmitted(70) }
        #expect(stockState.evaluate(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.0) == .keep(tokenID: 70))
        #expect(stockState.telemetry == PHOTONRepeatGuardTelemetry())

        var turnState = PHOTONRepeatGuardState(
            config: PHOTONRepeatGuardConfig.p193C(windowSize: 8),
            scbVisibilityMode: .promptOnlyClamped
        )
        for _ in 0 ..< 5 { turnState.recordEmitted(70) }
        #expect(turnState.step(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.0) == .switchToRunnerUp(from: 70, to: 71))
        #expect(turnState.committedTokenCount == 6)

        turnState.reset()
        #expect(turnState.committedTokens.isEmpty && turnState.telemetry == PHOTONRepeatGuardTelemetry())
        for step in 0 ..< 5 {
            let decision = turnState.step(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.0)
            #expect(decision == .keep(tokenID: 70), "Turn 1 history leaked into Turn 2 at step \(step)")
        }
        #expect(turnState.step(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.0) == .switchToRunnerUp(from: 70, to: 71))
        #expect(turnState.telemetry.switches == 1)
    }

    @Test("Sliding ring buffer window evicts expired trigrams and marginThreshold gates intervention")
    func slidingWindowEvictionAndMarginThreshold() {
        let windowedConfig = PHOTONRepeatGuardConfig.p193C(windowSize: 6)
        var windowed = PHOTONRepeatGuardState(config: windowedConfig, scbVisibilityMode: .promptOnlyClamped)
        for token in [70, 70, 70, 70, 70, 80, 81, 82, 70, 70] {
            windowed.recordEmitted(token)
        }
        #expect(windowed.committedTokens == [70, 80, 81, 82, 70, 70])
        #expect(!windowed.wouldTrigger(candidateTokenID: 70))

        let marginConfig = PHOTONRepeatGuardConfig.p193C(marginThreshold: 1.5)
        var marginState = PHOTONRepeatGuardState(config: marginConfig, scbVisibilityMode: .promptOnlyClamped)
        for _ in 0 ..< 5 { marginState.recordEmitted(70) }
        #expect(marginState.evaluate(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 2.0) == .keep(tokenID: 70))
        #expect(marginState.evaluate(top1ID: 70, top1Logit: 5.0, top2ID: 71, top2Logit: 3.6) == .switchToRunnerUp(from: 70, to: 71))
    }
}

extension W41PHOTONRepeatGuardTests {
    @Test("Non-finite NaN and Inf logits fail closed in both pure core and MLX runtime without crash")
    func nonFiniteLogitsFailClosed() {
        let config = PHOTONRepeatGuardConfig.p193C()
        let badCases: [(Float, Float)] = [(5.0, .nan), (5.0, -.infinity), (5.0, .infinity), (.nan, 3.0), (.infinity, 3.0)]
        for (l1, l2) in badCases {
            var state = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state.recordEmitted(70) }
            #expect(state.evaluate(top1ID: 70, top1Logit: l1, top2ID: 71, top2Logit: l2) == .keep(tokenID: 70))
            #expect(state.telemetry.switches == 0)
        }

        var nanState = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        for _ in 0 ..< 5 { nanState.recordEmitted(70) }
        let nanRow = Self.makeRowLogits(entries: [(70, 5.0), (71, .nan), (72, 2.0)])
        let nanExpectedTop1 = argMax(nanRow, axis: -1).item(Int.self)
        let (nanOut, nanDecision) = PHOTONRepeatGuardRuntime.apply(logits: nanRow, state: &nanState)
        #expect(nanDecision == .keep(tokenID: nanExpectedTop1) && !nanDecision.didSwitch && nanState.telemetry.switches == 0)
        #expect(nanOut.shape == nanRow.shape && nanOut.dtype == nanRow.dtype)

        var posInfState = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        for _ in 0 ..< 5 { posInfState.recordEmitted(70) }
        let posInfRow = Self.makeRowLogits(entries: [(70, .infinity), (71, 2.0)])
        let (posInfOut, posInfDecision) = PHOTONRepeatGuardRuntime.apply(logits: posInfRow, state: &posInfState)
        #expect(posInfDecision == .keep(tokenID: 70) && posInfState.telemetry.switches == 0)
        #expect(argMax(posInfOut, axis: -1).item(Int.self) == 70)

        var negInfState = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
        for _ in 0 ..< 5 { negInfState.recordEmitted(70) }
        let allNegInf = Self.makeRowLogits(entries: [(70, 5.0)], fill: -.infinity)
        let (negInfOut, negInfDecision) = PHOTONRepeatGuardRuntime.apply(logits: allNegInf, state: &negInfState)
        #expect(negInfDecision == .keep(tokenID: 70) && negInfState.telemetry.switches == 0)
        #expect(argMax(negInfOut, axis: -1).item(Int.self) == 70)
    }

    @Test("MLX runtime preserves shape, FP32/BF16/FP16 dtypes, prefix rows, and lowest-ID tie-breaking")
    func runtimeShapeDTypePrefixAndTieBreaking() {
        let config = PHOTONRepeatGuardConfig.p193C()
        for dtype in [DType.float32, .bfloat16, .float16] {
            var state = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state.recordEmitted(129) }
            let row = Self.makeRowLogits(entries: [(129, 3.0), (159, 2.0), (158, 2.0)], fill: 0.0, dtype: dtype)
            let (out2D, decision2D) = PHOTONRepeatGuardRuntime.apply(logits: row, state: &state)
            #expect(decision2D == .switchToRunnerUp(from: 129, to: 158))
            #expect(out2D.shape == [1, 180] && out2D.dtype == dtype)
            #expect(argMax(out2D, axis: -1).item(Int.self) == 158)
            #expect(out2D[0, 129].asType(.float32).item(Float.self) == -.infinity)
            #expect(out2D[0, 158].asType(.float32).item(Float.self) == 2.0)

            var state3D = PHOTONRepeatGuardState(config: config, scbVisibilityMode: .promptOnlyClamped)
            for _ in 0 ..< 5 { state3D.recordEmitted(129) }
            let prefix = Self.makeRowLogits(entries: [(129, 9.0)], fill: 0.0, dtype: dtype).reshaped(1, 1, 180)
            let step3D = concatenated([prefix, row.reshaped(1, 1, 180)], axis: 1)
            let (out3D, decision3D) = PHOTONRepeatGuardRuntime.apply(logits: step3D, state: &state3D)
            #expect(decision3D == .switchToRunnerUp(from: 129, to: 158))
            #expect(out3D.shape == [1, 2, 180] && out3D.dtype == dtype)
            #expect(argMax(out3D[0, 0, 0...], axis: -1).item(Int.self) == 129)
            #expect(argMax(out3D[0, 1, 0...], axis: -1).item(Int.self) == 158)
        }
    }

    @Test("PHOTONConfiguration JSON decoding remains backward compatible when repeat_guard is omitted and round-trips when present")
    func configurationJSONBackwardCompatibilityAndValidation() throws {
        let legacyJSON = """
            {"model_type":"photon","vocab_size":256,"levels":2,"chunk_factors":[2,2],"conditioning_lengths":[2,2],"hidden_dim":64,"intermediate_dim":128,"num_layers":2,"num_heads":4,"num_kv_heads":2,"head_dim":16}
            """
        let legacy = try JSONDecoder().decode(PHOTONConfiguration.self, from: Data(legacyJSON.utf8)).validated()
        #expect(legacy.repeatGuard == nil)

        var configured = legacy
        configured.repeatGuard = PHOTONRepeatGuardConfig.p193C(windowSize: 64, marginThreshold: 2.5)
        let encoded = try JSONEncoder().encode(configured)
        let decoded = try JSONDecoder().decode(PHOTONConfiguration.self, from: encoded).validated()
        #expect(decoded == configured)
        #expect(decoded.repeatGuard?.enabled == true && decoded.repeatGuard?.requiresPromptOnlySCB == true)
        #expect(decoded.repeatGuard?.windowSize == 64 && decoded.repeatGuard?.marginThreshold == 2.5)

        #expect(throws: BasaltError.self) { _ = try PHOTONRepeatGuardConfig(enabled: true, ngramSize: 0).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONRepeatGuardConfig(enabled: true, ngramSize: 3, windowSize: 2).validated() }
    }
}

extension W41PHOTONRepeatGuardTests {
    @Test("TinyModel(.photon) disabled guard produces bit-identical logits and greedy tokens to stock model (#228)")
    func tinyModelPhotonDisabledBitExactParity() throws {
        let stockModel = try Self.makePHOTONModel()
        let disabledModel = try Self.makePHOTONModel(extra: "\"repeat_guard\":{\"enabled\":false},")
        let stockCaches = try stockModel.newCache(parameters: nil)
        let disabledCaches = try disabledModel.newCache(parameters: nil)
        var disabledState = PHOTONRepeatGuardRuntime.makeState(for: disabledModel, caches: disabledCaches)
        #expect(!disabledState.isActive)

        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        var stockLogits = stockModel(prompt, cache: stockCaches)
        var disabledLogits = disabledModel(prompt, cache: disabledCaches)
        var stockTokens: [Int] = []
        var disabledTokens: [Int] = []
        for _ in 0 ..< 6 {
            let (guarded, decision) = PHOTONRepeatGuardRuntime.apply(
                logits: disabledLogits,
                model: disabledModel,
                caches: disabledCaches,
                state: &disabledState
            )
            eval(stockLogits, guarded)
            #expect((stockLogits .== guarded).all().item(Bool.self))
            let stockNext = argMax(stockLogits[0, -1, 0...], axis: -1).item(Int.self)
            let disabledNext = argMax(guarded[0, -1, 0...], axis: -1).item(Int.self)
            #expect(stockNext == disabledNext && decision == .keep(tokenID: stockNext))
            stockTokens.append(stockNext)
            disabledTokens.append(disabledNext)
            let stepInput = MLXArray([Int32(stockNext)]).reshaped(1, 1)
            stockLogits = stockModel(stepInput, cache: stockCaches)
            disabledLogits = disabledModel(stepInput, cache: disabledCaches)
        }
        #expect(stockTokens == disabledTokens && disabledState.telemetry == PHOTONRepeatGuardTelemetry())
    }

    @Test("TinyModel(.photon) enforces P193-B prompt-only SCB opt-in, preserves non-top1 logits bit-identically, and breaks repeating loops deterministically (#228)")
    func tinyModelPhotonSCBGateAndDeterministicLoopBreak() throws {
        let model = try Self.makePHOTONModel(extra: "\"repeat_guard\":{\"enabled\":true,\"requires_prompt_only_scb\":true},")
        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)

        let stockCaches = try model.newCache(parameters: nil)
        var stockState = PHOTONRepeatGuardRuntime.makeState(for: model, caches: stockCaches)
        #expect(!stockState.isActive)
        let rawStep = model(prompt, cache: stockCaches)[0..., 3 ..< 4, 0...]
        for _ in 0 ..< 5 { stockState.recordEmitted(120) }
        let bias = Self.makeRowLogits(vocabSize: 256, entries: [(120, 60.0), (121, 30.0)], fill: 0.0).reshaped(1, 1, 256)
        let (ungatedOut, ungatedDecision) = PHOTONRepeatGuardRuntime.apply(
            logits: rawStep + bias,
            model: model,
            caches: stockCaches,
            state: &stockState
        )
        #expect(ungatedDecision == .keep(tokenID: 120) && argMax(ungatedOut[0, -1, 0...], axis: -1).item(Int.self) == 120)

        try model.configureSCBKeyVisibilityMode(.promptOnlyClamped)
        let clampedCaches = try model.newCache(parameters: nil)
        var activeState = PHOTONRepeatGuardRuntime.makeState(for: model, caches: clampedCaches)
        #expect(activeState.isActive)
        var stepLogits = model(prompt, cache: clampedCaches)[0..., 3 ..< 4, 0...]
        var emitted: [Int] = []
        for _ in 0 ..< 7 {
            let biased = stepLogits + bias
            let (outLogits, decision) = PHOTONRepeatGuardRuntime.apply(
                logits: biased,
                model: model,
                caches: clampedCaches,
                state: &activeState
            )
            if case .switchToRunnerUp(let fromToken, let toToken) = decision {
                #expect(fromToken == 120 && toToken == 121)
                #expect(outLogits.shape == biased.shape && outLogits.dtype == biased.dtype)
                let vocabIndices = MLXArray((0 ..< 256).map(Int32.init)).reshaped(1, 1, 256)
                let otherUnchanged = ((outLogits .== biased) .|| (vocabIndices .== Int32(fromToken))).all().item(Bool.self)
                #expect(otherUnchanged)
                #expect(outLogits[0, 0, fromToken].asType(.float32).item(Float.self) == -.infinity)
            }
            let nextToken = argMax(outLogits[0, -1, 0...], axis: -1).item(Int.self)
            emitted.append(nextToken)
            stepLogits = model(MLXArray([Int32(nextToken)]).reshaped(1, 1), cache: clampedCaches)
        }
        #expect(emitted == [120, 120, 120, 120, 120, 121, 120])
        #expect(activeState.telemetry.triggers == 1 && activeState.telemetry.switches == 1)
    }
}
