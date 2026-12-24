import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 LaLanD and PRIME Core Tests")
struct Frontier2027M8LaLanDPRIMECoreTests {
    @Test("LaLanDConfig rejects oversized context, invalid steps, vocab mismatch, and bad minMaskFraction")
    func laLanDConfigValidation() throws {
        let valid = try LaLanDConfig(contextLength: 65_536, totalSteps: 4, maskTokenID: 255, vocabSize: 256).validated()
        #expect(valid.contextLength == LaLanDConfig.maxContextLength)
        #expect(throws: LaLanDPRIMEError.invalidContextLength(65_537, max: 65_536)) {
            _ = try LaLanDConfig(contextLength: 65_537, totalSteps: 4, maskTokenID: 1, vocabSize: 16).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDConfig(contextLength: 0, totalSteps: 4, maskTokenID: 1, vocabSize: 16).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDConfig(contextLength: 16, totalSteps: 0, maskTokenID: 1, vocabSize: 16).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDConfig(contextLength: 16, totalSteps: 4, maskTokenID: 16, vocabSize: 16).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDConfig(contextLength: 16, totalSteps: 4, maskTokenID: 1, vocabSize: 16, minMaskFraction: .nan).validated()
        }
    }

    @Test("LaLanDScheduleCore is monotone, final step unmasks all remaining masks, and ties break by lowest index")
    func laLanDScheduleAndTieBreak() throws {
        let s0 = try LaLanDScheduleCore.noiseSchedule(step: 0, totalSteps: 4)
        let s2 = try LaLanDScheduleCore.noiseSchedule(step: 2, totalSteps: 4)
        let s4 = try LaLanDScheduleCore.noiseSchedule(step: 4, totalSteps: 4)
        #expect(s0 == 0.0 && s4 == 1.0 && s2 > s0 && s2 < s4)
        let finalPlan = try LaLanDScheduleCore.planStep(step: 1, totalSteps: 4, remainingMasks: 7)
        #expect(finalPlan.nextNoiseLevel == 0.0 && finalPlan.transferCount == 7)
        let emptyPlan = try LaLanDScheduleCore.planStep(step: 1, totalSteps: 4, remainingMasks: 0)
        #expect(emptyPlan.transferCount == 0)
        let picked = try LaLanDScheduleCore.selectUnmaskPositions(
            confidences: [0.9, 0.5, 0.5, 0.8, 0.5],
            maskedMask: [false, true, true, true, true],
            count: 3
        )
        #expect(picked == [3, 1, 2])
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDScheduleCore.selectUnmaskPositions(confidences: [.nan, 0.5], maskedMask: [true, true], count: 1)
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDScheduleCore.selectUnmaskPositions(confidences: [0.5], maskedMask: [true, false], count: 1)
        }
    }

    @Test("Bidirectional linear recurrence FP64 reference matches exact math and rejects invalid inputs")
    func bidirectionalReferenceAndErrors() throws {
        let values: [Double] = [1.0, 2.0, 3.0, 4.0]
        let fDec: [Double] = [0.5, 0.25, 0.5, 0.5]
        let bDec: [Double] = [0.5, 0.5, 0.25, 0.5]
        let out = try LaLanDScheduleCore.bidirectionalLinearRecurrenceReference(
            values: values, width: 2, forwardDecay: fDec, backwardDecay: bDec, fuseAlpha: 0.5
        )
        let expected: [Double] = [
            0.5 * 1.0 + 0.5 * (1.0 + 0.5 * 3.0),
            0.5 * 2.0 + 0.5 * (2.0 + 0.5 * 4.0),
            0.5 * (3.0 + 0.5 * 1.0) + 0.5 * 3.0,
            0.5 * (4.0 + 0.5 * 2.0) + 0.5 * 4.0,
        ]
        for idx in out.indices {
            #expect(abs(out[idx] - expected[idx]) < 1e-12)
        }
        let oversized = Array(repeating: 0.0, count: 65_537)
        #expect(throws: LaLanDPRIMEError.invalidContextLength(65_537, max: 65_536)) {
            _ = try LaLanDScheduleCore.bidirectionalLinearRecurrenceReference(
                values: oversized, width: 1, forwardDecay: oversized, backwardDecay: oversized
            )
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDScheduleCore.bidirectionalLinearRecurrenceReference(
                values: [1.0, 2.0], width: 1, forwardDecay: [1.2, 0.5], backwardDecay: [0.5, 0.5]
            )
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDScheduleCore.bidirectionalLinearRecurrenceReference(
                values: [1.0, .infinity], width: 1, forwardDecay: [0.5, 0.5], backwardDecay: [0.5, 0.5]
            )
        }
    }

    @Test("PRIMEStabilizerCore validates beta, decayFloor, non-finite inputs, and computes temporal metrics")
    func primeCoreValidationAndMetrics() throws {
        let cfg = try PRIMEScheduleConfig(totalSteps: 10, betaStart: 1e-4, betaEnd: 0.02).validated()
        let p0 = try PRIMEStabilizerCore.diffusionNoiseParams(step: 0, config: cfg)
        let p9 = try PRIMEStabilizerCore.diffusionNoiseParams(step: 9, config: cfg)
        #expect(p9.alphaBar < p0.alphaBar)
        #expect(abs((p9.signalScale * p9.signalScale + p9.noiseScale * p9.noiseScale) - 1.0) < 1e-12)
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEScheduleConfig(totalSteps: 10, betaStart: 0.0, betaEnd: 0.02).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEScheduleConfig(totalSteps: 10, betaStart: 0.05, betaEnd: 0.02).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEScheduleConfig(totalSteps: 10, betaStart: 1e-4, betaEnd: 1.0).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEScheduleConfig(totalSteps: 10, decayLogitFloor: -1.0, decayLogitCeiling: -2.0).validated()
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEScheduleConfig(totalSteps: 10, decayLogitFloor: -2.0, decayLogitCeiling: 0.5).validated()
        }
        let clamped = try PRIMEStabilizerCore.clampDecayLogits([-12.0, -3.0, 0.0], floor: -8.0, ceiling: -1e-4)
        #expect(clamped.clampedCount == 2 && clamped.clamped == [-8.0, -3.0, -1e-4])
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEStabilizerCore.clampDecayLogits([.nan, -1.0], floor: -8.0, ceiling: -1e-4)
        }
        let metrics = try PRIMEStabilizerCore.evaluateTemporalRegularization(
            stepNorms: [2.0, 2.5, 2.0], clampedFraction: 0.25, maxStepDeltaNorm: 0.6
        )
        #expect(metrics.isBounded && abs(metrics.maxStepDeltaNorm - 0.5) < 1e-12 && abs(metrics.spectralDecayRatio - 1.0) < 1e-12)
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEStabilizerCore.evaluateTemporalRegularization(stepNorms: [], clampedFraction: 0.0, maxStepDeltaNorm: 1.0)
        }
    }
}

@Suite("Frontier 2027 M8 LaLanD and PRIME MLX Tests", .serialized)
struct Frontier2027M8LaLanDPRIMEMLXTests {
    @Test("bidirectionalLinearScan matches FP64 reference across FP32, FP16, and BF16 while preserving dtype")
    func bidirectionalLinearScanParity() throws {
        let (batch, seqLen, width) = (1, 6, 4)
        let values = (0 ..< (seqLen * width)).map { Double(sin(Double($0) * 0.7)) * 0.5 }
        let fDec = (0 ..< (seqLen * width)).map { 0.2 + 0.6 * Double(($0 % 5)) / 4.0 }
        let bDec = (0 ..< (seqLen * width)).map { 0.1 + 0.7 * Double((($0 + 2) % 5)) / 4.0 }
        let ref = try LaLanDScheduleCore.bidirectionalLinearRecurrenceReference(
            values: values, width: width, forwardDecay: fDec, backwardDecay: bDec, fuseAlpha: 0.4
        )
        let seq32 = MLXArray(values.map(Float.init), [batch, seqLen, width])
        let f32 = MLXArray(fDec.map(Float.init), [batch, seqLen, width])
        let b32 = MLXArray(bDec.map(Float.init), [batch, seqLen, width])
        let cases: [(DType, Float)] = [(.float32, 1e-5), (.float16, 1e-2), (.bfloat16, 1e-2)]
        for (dtype, tolerance) in cases {
            let out = try LaLanDBiRWKV7MLX.bidirectionalLinearScan(
                seq32.asType(dtype), forwardDecay: f32.asType(dtype), backwardDecay: b32.asType(dtype), fuseAlpha: 0.4
            )
            #expect(out.dtype == dtype)
            let out32 = out.asType(.float32)
            eval(out32)
            let actual = out32.asArray(Float.self)
            let maxErr = zip(actual, ref).map { abs($0.0 - Float($0.1)) }.max() ?? 0
            #expect(maxErr < tolerance)
        }
        let tooLong = MLXArray.zeros([1, 65_537, 1], dtype: .float32)
        #expect(throws: LaLanDPRIMEError.invalidContextLength(65_537, max: 65_536)) {
            _ = try LaLanDBiRWKV7MLX.bidirectionalLinearScan(tooLong, forwardDecay: tooLong, backwardDecay: tooLong)
        }
        let badDecay = MLXArray(Array(repeating: Float(1.5), count: seqLen * width), [batch, seqLen, width])
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDBiRWKV7MLX.bidirectionalLinearScan(seq32, forwardDecay: badDecay, backwardDecay: b32)
        }
        let nanSeq = MLXArray([Float.nan, 0.0], [1, 2, 1])
        let halfDec = MLXArray([Float(0.5), 0.5], [1, 2, 1])
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDBiRWKV7MLX.bidirectionalLinearScan(nanSeq, forwardDecay: halfDec, backwardDecay: halfDec)
        }
    }

    @Test("LaLanDBiRWKV7MLX matches TinyModel RWKV7 forward, backward, and fused logits with genuine bidirectional coupling")
    func rwkv7BidirectionalParity() throws {
        let model = try #require(try TinyModel.make(.rwkv7) as? RWKV7Model)
        model.train(false)
        let tokens = MLXArray([Int32(3), 11, 27, 45, 62, 9])[.newAxis]
        let altered = MLXArray([Int32(3), 11, 27, 45, 62, 120])[.newAxis]
        let fwdRef = model(tokens, cache: nil)
        let bwdRef = flipped(model(flipped(tokens, axis: 1), cache: nil), axis: 1)
        let fusedRef = (fwdRef.asType(.float32) * 0.5 + bwdRef.asType(.float32) * 0.5).asType(fwdRef.dtype)
        let fwdCand = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: tokens, fuseAlpha: 1.0)
        let bwdCand = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: tokens, fuseAlpha: 0.0)
        let fusedCand = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: tokens, fuseAlpha: 0.5)
        let alteredCand = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: altered, fuseAlpha: 0.5)
        let candIDs = fusedCand.argMax(axis: -1).asType(.int32)
        let refIDs = fusedRef.argMax(axis: -1).asType(.int32)
        eval(fwdRef, bwdRef, fusedRef, fwdCand, bwdCand, fusedCand, alteredCand, candIDs, refIDs)
        #expect(abs(fwdCand.asType(.float32) - fwdRef.asType(.float32)).max().item(Float.self) < 1e-5)
        #expect(abs(bwdCand.asType(.float32) - bwdRef.asType(.float32)).max().item(Float.self) < 1e-5)
        #expect(abs(fusedCand.asType(.float32) - fusedRef.asType(.float32)).max().item(Float.self) < 1e-5)
        #expect(candIDs.asArray(Int32.self) == refIDs.asArray(Int32.self))
        let pos0Diff = abs(alteredCand[0, 0, 0...].asType(.float32) - fusedCand[0, 0, 0...].asType(.float32)).max().item(Float.self)
        #expect(pos0Diff > 1e-5)
        #expect(throws: LaLanDPRIMEError.vocabularyMismatch(expected: 128, actual: 256)) {
            _ = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: tokens, expectedVocabSize: 128)
        }
        let badToken = MLXArray([Int32(0), 256])[.newAxis]
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: model, tokens: badToken)
        }
    }

    @Test("LaLanDBiRWKV7MLX multi-step D3PM denoising suppresses maskTokenID, hits zero masks, and keeps prompt immutable")
    func rwkv7MultiStepDenoising() throws {
        let model = try #require(try TinyModel.make(.rwkv7) as? RWKV7Model)
        model.train(false)
        let maskID = 255
        let prompt: [Int32] = [12, 255, 34]
        let initial = prompt + Array(repeating: Int32(maskID), count: 5)
        var current = MLXArray(initial)[.newAxis]
        let config = LaLanDConfig(contextLength: 64, totalSteps: 3, maskTokenID: maskID, vocabSize: model.vocabularySize)
        var finalRemaining = -1
        for step in (1 ... 3).reversed() {
            let result = try LaLanDBiRWKV7MLX.denoiseStep(
                model: model, tokens: current, promptLength: prompt.count, step: step, config: config
            )
            let maskLogits = result.logits[0..., 0..., maskID].asType(.float32)
            eval(maskLogits, result.tokens)
            #expect(maskLogits.asArray(Float.self).allSatisfy { $0 == -.infinity })
            let outTokens = result.tokens.asArray(Int32.self)
            #expect(Array(outTokens[0 ..< prompt.count]) == prompt)
            current = result.tokens
            finalRemaining = result.remainingMaskCounts[0]
        }
        #expect(finalRemaining == 0)
        let finalGenerated = Array(current.asArray(Int32.self)[prompt.count...])
        #expect(finalGenerated.allSatisfy { $0 != Int32(maskID) })
        let wrongVocab = LaLanDConfig(contextLength: 64, totalSteps: 3, maskTokenID: 10, vocabSize: 128)
        #expect(throws: LaLanDPRIMEError.vocabularyMismatch(expected: 128, actual: 256)) {
            _ = try LaLanDBiRWKV7MLX.denoiseStep(model: model, tokens: current, promptLength: 2, step: 1, config: wrongVocab)
        }
        #expect(throws: LaLanDPRIMEError.invalidPromptLength(9, seqLen: 8)) {
            _ = try LaLanDBiRWKV7MLX.denoiseStep(model: model, tokens: current, promptLength: 9, step: 1, config: config)
        }
    }

    @Test("PRIMEMamba2MLX noise injection is deterministic with explicit key, respects epsilon bound, and clamps decay logits")
    func primeNoiseAndDecayParity() throws {
        let cfg = PRIMEScheduleConfig(totalSteps: 10, betaStart: 1e-4, betaEnd: 0.02, decayLogitFloor: -6.0, decayLogitCeiling: -1e-3, maxNoiseNorm: 0.15)
        let state = MLXRandom.normal([2, 8], key: MLXRandom.key(7)).asType(.float32)
        let r1 = try PRIMEMamba2MLX.injectScheduledNoise(state, step: 5, config: cfg, seed: 42)
        let r2 = try PRIMEMamba2MLX.injectScheduledNoise(state, step: 5, config: cfg, seed: 42)
        let r3 = try PRIMEMamba2MLX.injectScheduledNoise(state, step: 5, config: cfg, seed: 43)
        eval(r1.noisyState, r2.noisyState, r3.noisyState)
        #expect(r1.noisyState.asArray(Float.self) == r2.noisyState.asArray(Float.self))
        #expect(r1.noisyState.asArray(Float.self) != r3.noisyState.asArray(Float.self))
        #expect(r1.deltaNorm <= Float(cfg.maxNoiseNorm) && r1.deltaNorm.isFinite)
        let decayVals: [Double] = [-10.0, -6.0, -1.5, -1e-4, 2.0, -0.25]
        let refClamp = try PRIMEStabilizerCore.clampDecayLogits(decayVals, floor: cfg.decayLogitFloor, ceiling: cfg.decayLogitCeiling)
        let decayArr = MLXArray(decayVals.map(Float.init), [2, 3])
        let (stabilized, fraction) = try PRIMEMamba2MLX.stabilizeStateDecay(decayArr, config: cfg)
        #expect(stabilized.dtype == .float32)
        let maxDiff = zip(stabilized.asArray(Float.self), refClamp.clamped).map { abs($0.0 - Float($0.1)) }.max() ?? 0
        #expect(maxDiff < 1e-6)
        #expect(abs(fraction - Double(refClamp.clampedCount) / Double(decayVals.count)) < 1e-6)
        for dtype: DType in [.float16, .bfloat16] {
            let typedDecay = try PRIMEMamba2MLX.stabilizeStateDecay(decayArr.asType(dtype), config: cfg)
            #expect(typedDecay.stabilized.dtype == dtype)
            let typedNoise = try PRIMEMamba2MLX.injectScheduledNoise(state.asType(dtype), step: 5, config: cfg, seed: 42)
            #expect(typedNoise.noisyState.dtype == dtype && typedNoise.noiseDelta.dtype == dtype)
            #expect(typedNoise.deltaNorm <= Float(cfg.maxNoiseNorm) && typedNoise.deltaNorm.isFinite)
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEMamba2MLX.stabilizeStateDecay(MLXArray([Float.nan, -1.0]), config: cfg)
        }
        #expect(throws: LaLanDPRIMEError.self) {
            _ = try PRIMEMamba2MLX.injectScheduledNoise(MLXArray([Float.infinity, 0.0]), step: 1, config: cfg, seed: 1)
        }
    }

    @Test("PRIMEMamba2MLX evaluates Mamba3SISO and NemotronH including wrapped NemotronMambaCache cleanly")
    func primeEvaluationOnTinySSMModels() throws {
        let prompt = MLXArray([Int32(2), 6, 10, 14, 18])[.newAxis]
        let step = MLXArray([Int32(22)])[.newAxis]
        let mamba = try #require(try TinyModel.make(.mamba3Siso) as? Mamba3Model)
        mamba.train(false)
        let mPrev = mamba.newCache(parameters: nil)
        let mCurr = mamba.newCache(parameters: nil)
        eval(mamba(prompt, cache: mPrev), mamba(prompt, cache: mCurr))
        eval(mamba(step, cache: mCurr))
        let mReport = try PRIMEMamba2MLX.evaluateStabilization(
            caches: mCurr, previousCaches: mPrev, stepNorms: [1.0, 1.05, 1.02], clampedFraction: 0.1, maxStepDeltaNorm: 0.2
        )
        #expect(mReport.temporalMetrics.isBounded && mReport.ssmHealth.totalNonFiniteCount == 0 && !mReport.layerSnapshots.isEmpty)
        let nemotron = try #require(try TinyModel.make(.nemotronH) as? NemotronHModel)
        nemotron.train(false)
        let nPrevRaw = try nemotron.newCache(parameters: nil)
        let nCurrRaw = try nemotron.newCache(parameters: nil)
        eval(nemotron(prompt, cache: nPrevRaw), nemotron(prompt, cache: nCurrRaw))
        eval(nemotron(step, cache: nCurrRaw))
        let nPrevWrapped: [any KVCache] = nPrevRaw.map { cache in
            (cache as? MambaCache).map { NemotronMambaCache(wrapping: $0) } ?? cache
        }
        let nCurrWrapped: [any KVCache] = nCurrRaw.map { cache in
            (cache as? MambaCache).map { NemotronMambaCache(wrapping: $0) } ?? cache
        }
        let nReport = try PRIMEMamba2MLX.evaluateStabilization(
            caches: nCurrWrapped, previousCaches: nPrevWrapped, stepNorms: [1.2, 1.18, 1.19], clampedFraction: 0.0, maxStepDeltaNorm: 0.1
        )
        #expect(nReport.temporalMetrics.isBounded && nReport.ssmHealth.totalNonFiniteCount == 0 && !nReport.layerSnapshots.isEmpty)
        #expect(nReport.layerSnapshots.allSatisfy { $0.baseHealth.frobeniusNorm.isFinite })
        #expect(nReport.layerSnapshots.contains { $0.baseHealth.cacheKind == "mamba" })
        let rwkv = try #require(try TinyModel.make(.rwkv7) as? RWKV7Model)
        rwkv.train(false)
        let wrapped = MLXArray([Int64(4_294_967_297), Int64(1)], [1, 2])
        let negative = MLXArray([Int64(-1), Int64(1)], [1, 2])
        let fractional = MLXArray([Float(1.5), Float(2.0)], [1, 2])
        let lcfg = LaLanDConfig(contextLength: 16, totalSteps: 4, maskTokenID: rwkv.vocabularySize - 1, vocabSize: rwkv.vocabularySize)
        for badTokens in [wrapped, negative, fractional] {
            #expect(throws: LaLanDPRIMEError.self) { _ = try LaLanDBiRWKV7MLX.bidirectionalLogits(model: rwkv, tokens: badTokens) }
            #expect(throws: LaLanDPRIMEError.self) { _ = try LaLanDBiRWKV7MLX.denoiseStep(model: rwkv, tokens: badTokens, promptLength: 1, step: 1, config: lcfg) }
        }
        let extremePrime = PRIMEScheduleConfig(totalSteps: Int.max)
        #expect(throws: LaLanDPRIMEError.self) { _ = try PRIMEStabilizerCore.diffusionNoiseParams(step: Int.max - 1, config: extremePrime) }
    }
}
