import BasaltCore
import MLX
import MLXLMCommon

public enum PHOTONRepeatGuardRuntime {
    public static func makeState(
        for model: PHOTONModel,
        caches: [any KVCache]? = nil
    ) -> PHOTONRepeatGuardState {
        let config = model.configuration.repeatGuard ?? .disabled
        let firstCache = caches?.first as? PHOTONLevelCache
        let mode = firstCache?.scbPolicyState.visibilityMode ?? model.scbKeyVisibilityMode
        return PHOTONRepeatGuardState(config: config, scbVisibilityMode: mode)
    }

    public static func apply(
        logits: MLXArray,
        model: PHOTONModel,
        caches: [any KVCache]? = nil,
        state: inout PHOTONRepeatGuardState,
        recordSelectedToken: Bool = true
    ) -> (logits: MLXArray, decision: PHOTONRepeatGuardDecision) {
        let firstCache = caches?.first as? PHOTONLevelCache
        state.scbVisibilityMode = firstCache?.scbPolicyState.visibilityMode ?? model.scbKeyVisibilityMode
        return apply(logits: logits, state: &state, recordSelectedToken: recordSelectedToken)
    }

    public static func apply(
        logits: MLXArray,
        state: inout PHOTONRepeatGuardState,
        recordSelectedToken: Bool = true
    ) -> (logits: MLXArray, decision: PHOTONRepeatGuardDecision) {
        guard let lastRow = extractLastStepRow(logits) else {
            return (logits, .keep(tokenID: -1))
        }
        let rowFP32 = lastRow.asType(.float32)
        guard state.isActive else {
            let top1ID = argMax(rowFP32, axis: -1).item(Int.self)
            return (logits, .keep(tokenID: top1ID))
        }
        let top1 = extractTop1(from: rowFP32)
        let decision = resolveDecision(
            rowFP32: rowFP32,
            vocabSize: lastRow.dim(-1),
            top1: top1,
            state: &state
        )
        if recordSelectedToken {
            state.recordEmitted(decision.selectedTokenID)
        }
        if case .switchToRunnerUp(let fromToken, _) = decision {
            return (maskToken(fromToken, inFinalStepOf: logits), decision)
        }
        return (logits, decision)
    }

    private struct Top1Selection {
        let id: Int
        let logit: Float
        let index2D: MLXArray
        let hasNaN: Bool
    }

    private static func resolveDecision(
        rowFP32: MLXArray,
        vocabSize: Int,
        top1: Top1Selection,
        state: inout PHOTONRepeatGuardState
    ) -> PHOTONRepeatGuardDecision {
        if top1.hasNaN || !top1.logit.isFinite {
            return state.evaluate(top1ID: top1.id, top1Logit: .nan, top2ID: top1.id, top2Logit: .nan)
        }
        guard state.wouldTrigger(candidateTokenID: top1.id) else {
            return state.evaluate(top1ID: top1.id, top1Logit: top1.logit, top2ID: top1.id, top2Logit: top1.logit)
        }
        if state.isProtectedOrStop(top1.id) || vocabSize < 2 {
            return state.evaluate(top1ID: top1.id, top1Logit: top1.logit, top2ID: top1.id, top2Logit: -Float.infinity)
        }
        let runner = extractRunnerUp(from: rowFP32, masking: top1.index2D)
        return state.evaluate(top1ID: top1.id, top1Logit: top1.logit, top2ID: runner.id, top2Logit: runner.logit)
    }

    private static func extractLastStepRow(_ logits: MLXArray) -> MLXArray? {
        guard logits.dtype.isFloatingPoint else { return nil }
        guard logits.ndim == 2 || logits.ndim == 3 else { return nil }
        guard logits.dim(0) == 1, logits.dim(-1) >= 1 else { return nil }
        if logits.ndim == 2 {
            return logits
        }
        let seqLen = logits.dim(1)
        guard seqLen >= 1 else { return nil }
        return logits[0..., (seqLen - 1) ..< seqLen, 0...].reshaped(1, logits.dim(-1))
    }

    private static func extractTop1(from rowFP32: MLXArray) -> Top1Selection {
        let hasNaNArray = isNaN(rowFP32).any()
        let top1Idx = argMax(rowFP32, axis: -1)
        let top1Idx2D = top1Idx.reshaped(1, 1).asType(.int32)
        let top1Val = takeAlong(rowFP32, top1Idx2D, axis: -1)
        eval(hasNaNArray, top1Idx, top1Val)
        return Top1Selection(
            id: top1Idx.item(Int.self),
            logit: top1Val.item(Float.self),
            index2D: top1Idx2D,
            hasNaN: hasNaNArray.item(Bool.self)
        )
    }

    private static func extractRunnerUp(from rowFP32: MLXArray, masking top1Idx2D: MLXArray) -> (id: Int, logit: Float) {
        let negInf = MLXArray(-Float.infinity, dtype: .float32).reshaped(1, 1)
        let masked = putAlong(rowFP32, top1Idx2D, values: negInf, axis: -1)
        let top2Idx = argMax(masked, axis: -1)
        let top2Idx2D = top2Idx.reshaped(1, 1).asType(.int32)
        let top2Val = takeAlong(masked, top2Idx2D, axis: -1)
        eval(top2Idx, top2Val)
        return (id: top2Idx.item(Int.self), logit: top2Val.item(Float.self))
    }

    private static func maskToken(_ tokenID: Int, inFinalStepOf logits: MLXArray) -> MLXArray {
        let fillScalar = MLXArray(-Float.infinity, dtype: logits.dtype)
        if logits.ndim == 2 {
            let idx = MLXArray([Int32(tokenID)]).reshaped(1, 1)
            return putAlong(logits, idx, values: fillScalar.reshaped(1, 1), axis: -1)
        }
        let seqLen = logits.dim(1)
        let idx = MLXArray([Int32(tokenID)]).reshaped(1, 1, 1)
        let fill = fillScalar.reshaped(1, 1, 1)
        if seqLen == 1 {
            return putAlong(logits, idx, values: fill, axis: -1)
        }
        let prefix = logits[0..., ..<(seqLen - 1), 0...]
        let last = logits[0..., (seqLen - 1) ..< seqLen, 0...]
        let maskedLast = putAlong(last, idx, values: fill, axis: -1)
        return concatenated([prefix, maskedLast], axis: 1)
    }
}
