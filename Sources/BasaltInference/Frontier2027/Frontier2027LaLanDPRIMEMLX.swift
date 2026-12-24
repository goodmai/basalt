import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LaLanDStepResult {
    public let tokens: MLXArray
    public let logits: MLXArray
    public let plan: LaLanDStepPlan
    public let unmaskedPositions: [[Int]]
    public let remainingMaskCounts: [Int]
}

public enum LaLanDBiRWKV7MLX {
    public static func bidirectionalLinearScan(
        _ sequence: MLXArray,
        forwardDecay: MLXArray,
        backwardDecay: MLXArray,
        fuseAlpha: Float = 0.5
    ) throws(LaLanDPRIMEError) -> MLXArray {
        guard sequence.ndim == 3, sequence.dim(0) >= 1, sequence.dim(1) >= 1, sequence.dim(2) >= 1 else {
            throw .shapeMismatch(expected: [1, 1, 1], actual: sequence.shape)
        }
        let (batch, seqLen, width) = (sequence.dim(0), sequence.dim(1), sequence.dim(2))
        guard seqLen <= LaLanDConfig.maxContextLength else {
            throw .invalidContextLength(seqLen, max: LaLanDConfig.maxContextLength)
        }
        guard forwardDecay.shape == sequence.shape else {
            throw .shapeMismatch(expected: sequence.shape, actual: forwardDecay.shape)
        }
        guard backwardDecay.shape == sequence.shape else {
            throw .shapeMismatch(expected: sequence.shape, actual: backwardDecay.shape)
        }
        guard fuseAlpha.isFinite, (0.0 ... 1.0).contains(fuseAlpha) else {
            throw .invalidScheduleParameter(name: "fuseAlpha", value: Double(fuseAlpha))
        }
        try validateFiniteTensor(sequence, label: "sequence")
        try validateFiniteUnitTensor(forwardDecay, label: "forwardDecay")
        try validateFiniteUnitTensor(backwardDecay, label: "backwardDecay")
        return executeScan(
            ScanRequest(
                sequence: sequence,
                forwardDecay: forwardDecay,
                backwardDecay: backwardDecay,
                batch: batch,
                seqLen: seqLen,
                width: width,
                fuseAlpha: fuseAlpha
            )
        )
    }

    public static func bidirectionalLogits(
        model: RWKV7Model,
        tokens: MLXArray,
        fuseAlpha: Float = 0.5,
        expectedVocabSize: Int? = nil
    ) throws(LaLanDPRIMEError) -> MLXArray {
        if let expectedVocabSize, expectedVocabSize != model.vocabularySize {
            throw .vocabularyMismatch(expected: expectedVocabSize, actual: model.vocabularySize)
        }
        guard tokens.ndim == 2, tokens.dim(0) >= 1, tokens.dim(1) >= 1 else {
            throw .shapeMismatch(expected: [1, 1], actual: tokens.shape)
        }
        let seqLen = tokens.dim(1)
        guard seqLen <= LaLanDConfig.maxContextLength else {
            throw .invalidContextLength(seqLen, max: LaLanDConfig.maxContextLength)
        }
        guard fuseAlpha.isFinite, (0.0 ... 1.0).contains(fuseAlpha) else {
            throw .invalidScheduleParameter(name: "fuseAlpha", value: Double(fuseAlpha))
        }
        let tokens32 = try validateTokens(tokens, vocabSize: model.vocabularySize)
        return computeBidirectionalLogits(model: model, validatedTokens: tokens32, fuseAlpha: fuseAlpha)
    }

    private static func computeBidirectionalLogits(model: RWKV7Model, validatedTokens tokens32: MLXArray, fuseAlpha: Float) -> MLXArray {
        let fwd = model(tokens32, cache: nil)
        let revTokens = flipped(tokens32, axis: 1)
        let bwd = flipped(model(revTokens, cache: nil), axis: 1)
        let alpha = MLXArray(fuseAlpha, dtype: .float32)
        let oneMinus = MLXArray(Float(1.0) - fuseAlpha, dtype: .float32)
        return (fwd.asType(.float32) * alpha + bwd.asType(.float32) * oneMinus).asType(fwd.dtype)
    }

    public static func denoiseStep(
        model: RWKV7Model,
        tokens: MLXArray,
        promptLength: Int,
        step: Int,
        config: LaLanDConfig
    ) throws(LaLanDPRIMEError) -> LaLanDStepResult {
        let cfg = try config.validated()
        try validateDenoiseInputs(model: model, tokens: tokens, promptLength: promptLength, step: step, config: cfg)
        let tokens32 = try validateTokens(tokens, vocabSize: cfg.vocabSize)
        let rawLogits = computeBidirectionalLogits(model: model, validatedTokens: tokens32, fuseAlpha: 0.5)
        guard rawLogits.ndim == 3, rawLogits.dim(2) == cfg.vocabSize else {
            throw .shapeMismatch(expected: [tokens.dim(0), tokens.dim(1), cfg.vocabSize], actual: rawLogits.shape)
        }
        try validateFiniteTensor(rawLogits, label: "logits")
        let vocabRange = MLXArray(Int32(0) ..< Int32(cfg.vocabSize)).reshaped(1, 1, cfg.vocabSize)
        let isMaskVocab = vocabRange .== MLXArray(Int32(cfg.maskTokenID))
        let maskedLogits32 = MLX.where(isMaskVocab, MLXArray(-Float.infinity, dtype: .float32), rawLogits.asType(.float32))
        let probs = softmax(maskedLogits32, axis: -1)
        let bestConf = probs.max(axis: -1)
        let bestIDs = maskedLogits32.argMax(axis: -1).asType(.int32)
        eval(tokens32, maskedLogits32, bestConf, bestIDs)
        let updated = try unmaskRows(
            UnmaskBatch(
                tokens: tokens32.asArray(Int32.self),
                confidences: bestConf.asArray(Float.self),
                candidates: bestIDs.asArray(Int32.self),
                batch: tokens.dim(0),
                seqLen: tokens.dim(1),
                promptLength: promptLength,
                step: step,
                config: cfg
            )
        )
        return LaLanDStepResult(
            tokens: MLXArray(updated.tokens, [tokens.dim(0), tokens.dim(1)]),
            logits: maskedLogits32.asType(rawLogits.dtype),
            plan: updated.plan,
            unmaskedPositions: updated.picked,
            remainingMaskCounts: updated.remaining
        )
    }
}

extension LaLanDBiRWKV7MLX {
    private struct ScanRequest {
        let sequence: MLXArray
        let forwardDecay: MLXArray
        let backwardDecay: MLXArray
        let batch: Int
        let seqLen: Int
        let width: Int
        let fuseAlpha: Float
    }

    private struct UnmaskBatch {
        let tokens: [Int32]
        let confidences: [Float]
        let candidates: [Int32]
        let batch: Int
        let seqLen: Int
        let promptLength: Int
        let step: Int
        let config: LaLanDConfig
    }

    private static func executeScan(_ request: ScanRequest) -> MLXArray {
        let seqF = request.sequence.asType(.float32)
        let fDec = request.forwardDecay.asType(.float32)
        let bDec = request.backwardDecay.asType(.float32)
        var fwdState = MLXArray.zeros([request.batch, request.width], dtype: .float32)
        var fwdOut: [MLXArray] = []
        fwdOut.reserveCapacity(request.seqLen)
        for step in 0 ..< request.seqLen {
            fwdState = fDec[0..., step, 0...] * fwdState + seqF[0..., step, 0...]
            fwdOut.append(fwdState)
        }
        var bwdState = MLXArray.zeros([request.batch, request.width], dtype: .float32)
        var bwdOut = Array(repeating: bwdState, count: request.seqLen)
        for step in (0 ..< request.seqLen).reversed() {
            bwdState = bDec[0..., step, 0...] * bwdState + seqF[0..., step, 0...]
            bwdOut[step] = bwdState
        }
        let alpha = MLXArray(request.fuseAlpha, dtype: .float32)
        let oneMinus = MLXArray(Float(1.0) - request.fuseAlpha, dtype: .float32)
        let combined = MLX.stacked(fwdOut, axis: 1) * alpha + MLX.stacked(bwdOut, axis: 1) * oneMinus
        return combined.asType(request.sequence.dtype)
    }

    private static func validateDenoiseInputs(
        model: RWKV7Model,
        tokens: MLXArray,
        promptLength: Int,
        step: Int,
        config: LaLanDConfig
    ) throws(LaLanDPRIMEError) {
        guard config.vocabSize == model.vocabularySize else {
            throw .vocabularyMismatch(expected: config.vocabSize, actual: model.vocabularySize)
        }
        guard tokens.ndim == 2, tokens.dim(0) >= 1, tokens.dim(1) >= 1 else {
            throw .shapeMismatch(expected: [1, 1], actual: tokens.shape)
        }
        let seqLen = tokens.dim(1)
        guard seqLen <= config.contextLength else {
            throw .invalidContextLength(seqLen, max: config.contextLength)
        }
        guard promptLength >= 0, promptLength <= seqLen else {
            throw .invalidPromptLength(promptLength, seqLen: seqLen)
        }
        guard step >= 1, step <= config.totalSteps else {
            throw .invalidDiffusionStep(step: step, totalSteps: config.totalSteps)
        }
    }

    private static func unmaskRows(
        _ request: UnmaskBatch
    ) throws(LaLanDPRIMEError) -> (tokens: [Int32], plan: LaLanDStepPlan, picked: [[Int]], remaining: [Int]) {
        let cfg = request.config
        var nextTokens = request.tokens
        var allPicked: [[Int]] = []
        var remaining: [Int] = []
        allPicked.reserveCapacity(request.batch)
        remaining.reserveCapacity(request.batch)
        var maxRemaining = 0
        for row in 0 ..< request.batch {
            let base = row * request.seqLen
            var maskedMask = Array(repeating: false, count: request.seqLen)
            var rowConf = Array(repeating: 0.0, count: request.seqLen)
            var rowMaskCount = 0
            for pos in 0 ..< request.seqLen {
                rowConf[pos] = Double(request.confidences[base + pos])
                if pos >= request.promptLength, request.tokens[base + pos] == Int32(cfg.maskTokenID) {
                    maskedMask[pos] = true
                    rowMaskCount += 1
                }
            }
            maxRemaining = max(maxRemaining, rowMaskCount)
            let rowPlan = try LaLanDScheduleCore.planStep(
                step: request.step, totalSteps: cfg.totalSteps, remainingMasks: rowMaskCount, minFraction: cfg.minMaskFraction
            )
            let picked = try LaLanDScheduleCore.selectUnmaskPositions(
                confidences: rowConf, maskedMask: maskedMask, count: rowPlan.transferCount
            )
            for pos in picked {
                nextTokens[base + pos] = request.candidates[base + pos]
            }
            allPicked.append(picked)
            remaining.append(rowMaskCount - picked.count)
        }
        let summaryPlan = try LaLanDScheduleCore.planStep(
            step: request.step, totalSteps: cfg.totalSteps, remainingMasks: maxRemaining, minFraction: cfg.minMaskFraction
        )
        return (nextTokens, summaryPlan, allPicked, remaining)
    }

    private static func validateTokens(_ tokens: MLXArray, vocabSize: Int) throws(LaLanDPRIMEError) -> MLXArray {
        guard vocabSize > 0, vocabSize <= Int(Int32.max) else {
            throw .invalidTokenID(name: "tokens", value: -1, vocabSize: vocabSize)
        }
        switch tokens.dtype {
        case .uint8, .uint16, .uint32, .uint64:
            let wide = tokens.asType(.uint64)
            let bad = (wide .>= UInt64(vocabSize)).any()
            eval(bad)
            if bad.item(Bool.self) {
                let raw = wide.asArray(UInt64.self).first { $0 >= UInt64(vocabSize) } ?? UInt64(vocabSize)
                throw .invalidTokenID(name: "tokens", value: Int(min(raw, UInt64(Int.max))), vocabSize: vocabSize)
            }
            return tokens.asType(.int32)
        case .int8, .int16, .int32, .int64:
            let wide = tokens.asType(.int64)
            let bad = ((wide .< Int64(0)) .|| (wide .>= Int64(vocabSize))).any()
            eval(bad)
            if bad.item(Bool.self) {
                let raw = wide.asArray(Int64.self).first { $0 < 0 || $0 >= Int64(vocabSize) } ?? -1
                throw .invalidTokenID(name: "tokens", value: Int(clamping: raw), vocabSize: vocabSize)
            }
            return tokens.asType(.int32)
        default:
            throw .invalidTokenID(name: "tokens", value: -1, vocabSize: vocabSize)
        }
    }
}

public struct PRIMEInjectionResult {
    public let noisyState: MLXArray
    public let noiseDelta: MLXArray
    public let deltaNorm: Float
    public let params: PRIMEDiffusionNoiseParams
}

public struct PRIMEStabilizationReport: Sendable, Codable, Equatable {
    public let temporalMetrics: PRIMETemporalMetrics
    public let ssmHealth: RecurrentStateHealthSnapshot
    public let layerSnapshots: [SSMHealthLayerSnapshot]
}

public enum PRIMEMamba2MLX {
    public static func injectScheduledNoise(
        _ state: MLXArray,
        step: Int,
        config: PRIMEScheduleConfig,
        seed: UInt64
    ) throws(LaLanDPRIMEError) -> PRIMEInjectionResult {
        guard state.size > 0 else { throw .emptyInput(label: "state") }
        let cfg = try config.validated()
        let params = try PRIMEStabilizerCore.diffusionNoiseParams(step: step, config: cfg)
        try validateFiniteTensor(state, label: "state")
        let key = MLXRandom.key(seed)
        let eps = MLXRandom.normal(state.shape, type: Float.self, key: key)
        let state32 = state.asType(.float32)
        let signal = MLXArray(Float(params.signalScale), dtype: .float32)
        let noise = MLXArray(Float(params.noiseScale), dtype: .float32)
        let rawDelta = state32 * signal + eps * noise - state32
        try validateFiniteTensor(rawDelta, label: "rawDelta")
        let cap = Float(cfg.maxNoiseNorm)
        let delta: MLXArray
        if cap == 0 {
            delta = MLXArray.zeros(like: state32)
        } else {
            let maxAbs = MLX.max(MLX.abs(rawDelta))
            let safeScale = MLX.maximum(maxAbs, MLXArray(Float(1e-12), dtype: .float32))
            let rawNorm = MLXLinalg.norm((rawDelta / safeScale).reshaped([-1])) * safeScale
            let safeCap = cap * (Float(1.0) - Float(1e-6))
            let denom = MLX.maximum(rawNorm, MLXArray(Float(1e-12), dtype: .float32))
            let scale = MLX.minimum(MLXArray(Float(1.0), dtype: .float32), MLXArray(safeCap, dtype: .float32) / denom)
            delta = rawDelta * scale
        }
        let noisy32 = state32 + delta
        let finalNorm = MLXLinalg.norm(delta.reshaped([-1]))
        eval(noisy32, delta, finalNorm)
        try validateFiniteTensor(noisy32, label: "noisyState")
        let noisyOut = noisy32.asType(state.dtype)
        try validateFiniteTensor(noisyOut, label: "noisyStateCast")
        let normScalar = finalNorm.item(Float.self)
        guard normScalar.isFinite else { throw .nonFiniteValue(label: "deltaNorm") }
        return PRIMEInjectionResult(
            noisyState: noisyOut,
            noiseDelta: delta.asType(state.dtype),
            deltaNorm: normScalar,
            params: params
        )
    }

    public static func stabilizeStateDecay(
        _ decayLogits: MLXArray,
        config: PRIMEScheduleConfig
    ) throws(LaLanDPRIMEError) -> (stabilized: MLXArray, clampedFraction: Double) {
        let cfg = try config.validated()
        guard decayLogits.size > 0 else { throw .emptyInput(label: "decayLogits") }
        try validateFiniteTensor(decayLogits, label: "decayLogits")
        let f32 = decayLogits.asType(.float32)
        let clamped = MLX.clip(
            f32,
            min: MLXArray(Float(cfg.decayLogitFloor), dtype: .float32),
            max: MLXArray(Float(cfg.decayLogitCeiling), dtype: .float32)
        )
        let fraction = (clamped .!= f32).asType(.float32).mean()
        eval(clamped, fraction)
        return (clamped.asType(decayLogits.dtype), Double(fraction.item(Float.self)))
    }

    public static func evaluateStabilization(
        caches: [any KVCache],
        previousCaches: [any KVCache]? = nil,
        stepNorms: [Double],
        clampedFraction: Double,
        maxStepDeltaNorm: Double,
        arraysCacheSlotCount: Int = 4
    ) throws(LaLanDPRIMEError) -> PRIMEStabilizationReport {
        let metrics = try PRIMEStabilizerCore.evaluateTemporalRegularization(
            stepNorms: stepNorms,
            clampedFraction: clampedFraction,
            maxStepDeltaNorm: maxStepDeltaNorm
        )
        let unwrapped = caches.map { ($0 as? NemotronMambaCache)?.inner ?? $0 }
        let unwrappedPrev = previousCaches?.map { ($0 as? NemotronMambaCache)?.inner ?? $0 }
        do {
            let audit = try SSMHealthMLX.inspectCaches(
                unwrapped,
                previousCaches: unwrappedPrev,
                arraysCacheSlotCount: arraysCacheSlotCount
            )
            return PRIMEStabilizationReport(
                temporalMetrics: metrics,
                ssmHealth: audit.snapshot,
                layerSnapshots: audit.layers
            )
        } catch {
            throw .diagnosticsFailure(error)
        }
    }
}

private func validateFiniteTensor(_ array: MLXArray, label: String) throws(LaLanDPRIMEError) {
    let finite = MLX.all(MLX.isFinite(array))
    eval(finite)
    guard finite.item(Bool.self) else {
        throw .nonFiniteValue(label: label)
    }
}

private func validateFiniteUnitTensor(_ array: MLXArray, label: String) throws(LaLanDPRIMEError) {
    try validateFiniteTensor(array, label: label)
    let f32 = array.asType(.float32)
    let inBounds = MLX.all((f32 .>= MLXArray(Float(0.0), dtype: .float32)) .&& (f32 .<= MLXArray(Float(1.0), dtype: .float32)))
    eval(inBounds)
    guard inBounds.item(Bool.self) else {
        let values = f32.asArray(Float.self)
        let offending = values.first { $0 < 0.0 || $0 > 1.0 } ?? Float.nan
        throw .invalidScheduleParameter(name: label, value: Double(offending))
    }
}
