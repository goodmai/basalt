import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct PHOTONTurboLossBreakdown: Sendable, Equatable {
    public let stage: PHOTONTurboStage
    public let totalLoss: Float
    public let crossEntropyLoss: Float
    public let jepaLoss: Float
    public let recursiveLoss: Float
    public let activeTokenFraction: Float
    public let matchedTrunkChunks: Int
}

public struct PHOTONTurboStepTargets {
    public var mask: MLXArray?
    public var teacherTrunkLatents: MLXArray?
    public var teacherLogits: MLXArray?
    public var teacherEntropy: MLXArray?

    public init(
        mask: MLXArray? = nil,
        teacherTrunkLatents: MLXArray? = nil,
        teacherLogits: MLXArray? = nil,
        teacherEntropy: MLXArray? = nil
    ) {
        self.mask = mask
        self.teacherTrunkLatents = teacherTrunkLatents
        self.teacherLogits = teacherLogits
        self.teacherEntropy = teacherEntropy
    }
}

extension PHOTONUpcycler {
    public static func applyTurboFreezeMask(
        to model: PHOTONModel,
        plan: PHOTONTurboStepPlan
    ) {
        model.freeze(recursive: true)
        if !plan.codecFrozen {
            model.encoderEmbedTokens.unfreeze(recursive: true)
            if !model.configuration.tieWordEmbeddings || !plan.lmHeadFrozen {
                model.decoderEmbedTokens.unfreeze(recursive: true)
            }
            let topIdx = model.levels.count - 1
            for (idx, level) in model.levels.enumerated() {
                level.chunker.unfreeze(recursive: true)
                level.converter.unfreeze(recursive: true)
                level.decoder.unfreeze(recursive: true)
                level.unfreeze(recursive: false, keys: ["start_latent"])
                if idx < topIdx {
                    level.encoder.unfreeze(recursive: true)
                }
            }
        }
        if !plan.trunkFrozen, let topLevel = model.levels.last {
            topLevel.encoder.unfreeze(recursive: true)
        }
        if !plan.lmHeadFrozen {
            model.lmHead?.unfreeze(recursive: true)
            if model.configuration.tieWordEmbeddings {
                model.decoderEmbedTokens.unfreeze(recursive: true)
            }
        }
    }

    public static func tokenEntropy(logits: MLXArray) -> MLXArray {
        let f32 = logits.asType(.float32)
        let logProbs = logSoftmax(f32, axis: -1)
        let probs = exp(logProbs)
        return -sum(probs * logProbs, axis: -1)
    }

    public static func jepaLatentAlignmentLoss(
        predictedLatents: MLXArray,
        targetLatents: MLXArray,
        cosineWeight: Float = 0.5,
        mseWeight: Float = 0.5
    ) throws(BasaltError) -> MLXArray {
        guard predictedLatents.ndim == 3,
              targetLatents.ndim == 3,
              predictedLatents.shape == targetLatents.shape,
              predictedLatents.dim(0) > 0,
              predictedLatents.dim(1) > 0,
              predictedLatents.dim(2) > 0
        else {
            throw .invalidRequestStructure(
                details: "JEPA latent alignment requires matching [batch, chunks >= 1, hiddenDim >= 1] tensors"
            )
        }
        guard cosineWeight.isFinite, cosineWeight >= 0, mseWeight.isFinite, mseWeight >= 0 else {
            throw .modelConfigurationInvalid(
                path: PHOTONConfiguration.modelType,
                reason: "JEPA alignment weights must be finite and >= 0"
            )
        }
        return jepaLossUnchecked(
            predictedLatents: predictedLatents,
            targetLatents: targetLatents,
            cosineWeight: cosineWeight,
            mseWeight: mseWeight
        )
    }

    public static func rho1TokenMask(
        scores: MLXArray,
        keepFraction: Float,
        boundaryStride: Int = 0,
        validMask: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard scores.ndim == 2, scores.dim(0) >= 1, scores.dim(1) >= 1 else {
            throw .invalidRequestStructure(details: "Rho-1 token mask requires [batch >= 1, tokens >= 1] scores")
        }
        guard keepFraction.isFinite, (0 ... 1).contains(keepFraction) else {
            throw .modelConfigurationInvalid(
                path: PHOTONConfiguration.modelType,
                reason: "rho1KeepFraction must be finite and in 0...1"
            )
        }
        var eligibleCount: Int?
        if let validMask {
            guard validMask.shape == scores.shape else {
                throw .invalidRequestStructure(details: "Rho-1 validMask shape must match scores shape")
            }
            eval(validMask)
            eligibleCount = Int(validMask.asType(.bool).sum().item(Int32.self))
        }
        return rho1MaskUnchecked(
            scores: scores,
            keepFraction: keepFraction,
            boundaryStride: boundaryStride,
            validMask: validMask,
            eligibleCount: eligibleCount
        )
    }

    public static func rho1SelectiveCrossEntropyLoss(
        logits: MLXArray,
        targets: MLXArray,
        teacherLogits: MLXArray? = nil,
        teacherEntropy: MLXArray? = nil,
        keepFraction: Float = 0.5,
        boundaryStride: Int = 0
    ) throws(BasaltError) -> MLXArray {
        try validateRho1Inputs(
            logits: logits,
            targets: targets,
            teacherLogits: teacherLogits,
            teacherEntropy: teacherEntropy,
            keepFraction: keepFraction
        )
        let extra = PHOTONTurboStepTargets(teacherLogits: teacherLogits, teacherEntropy: teacherEntropy)
        let result = maskedRho1CrossEntropy(
            logits: logits,
            targets: targets,
            extra: extra,
            keepFraction: keepFraction,
            boundaryStride: boundaryStride,
            eligibleCount: nil
        )
        return result.loss
    }
}

extension PHOTONUpcycler {
    public static func evaluateTurboStep(
        model: PHOTONModel,
        tokens: MLXArray,
        plan: PHOTONTurboStepPlan,
        targets: PHOTONTurboStepTargets = PHOTONTurboStepTargets()
    ) throws(BasaltError) -> PHOTONTurboLossBreakdown {
        let batchTokens = try validatedTurboBatch(tokens)
        try validateTurboPlan(plan, model: model)
        let prepared = try prepareTurboTargets(targets, batchTokens: batchTokens, plan: plan, model: model)
        if plan.stage == .stage0TeacherCache {
            return PHOTONTurboLossBreakdown(
                stage: .stage0TeacherCache,
                totalLoss: 0,
                crossEntropyLoss: 0,
                jepaLoss: 0,
                recursiveLoss: 0,
                activeTokenFraction: 0,
                matchedTrunkChunks: prepared.trunkChunks
            )
        }
        let out = computeTurboLossArrays(model: model, tokens: batchTokens, plan: plan, prepared: prepared)
        eval(out.total, out.ce, out.jepa, out.rec, out.activeFraction)
        return try buildTurboBreakdown(stage: plan.stage, out: out, trunkChunks: prepared.trunkChunks)
    }

    public static func trainTurboStageStep(
        model: PHOTONModel,
        optimizer: some Optimizer,
        tokens: MLXArray,
        plan: PHOTONTurboStepPlan,
        targets: PHOTONTurboStepTargets = PHOTONTurboStepTargets()
    ) throws(BasaltError) -> PHOTONTurboLossBreakdown {
        guard plan.stage != .stage0TeacherCache else {
            throw .invalidRequestStructure(details: "Stage 0 teacher cache is offline and cannot run gradient steps")
        }
        let batchTokens = try validatedTurboBatch(tokens)
        try validateTurboPlan(plan, model: model)
        let prepared = try prepareTurboTargets(targets, batchTokens: batchTokens, plan: plan, model: model)
        applyTurboFreezeMask(to: model, plan: plan)
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        eval(model)
        let lossGrad = valueAndGrad(model: model) { (mod: PHOTONModel, arrays: [MLXArray]) -> [MLXArray] in
            let rebound = prepared.rebound(from: arrays)
            let computed = computeTurboLossArrays(model: mod, tokens: arrays[0], plan: plan, prepared: rebound)
            return [computed.total]
        }
        let (values, grads) = lossGrad(model, prepared.packedArrays(batchTokens: batchTokens))
        optimizer.update(model: model, gradients: grads)
        eval(values[0], model, optimizer)
        let updated = computeTurboLossArrays(model: model, tokens: batchTokens, plan: plan, prepared: prepared)
        eval(updated.total, updated.ce, updated.jepa, updated.rec, updated.activeFraction)
        return try buildTurboBreakdown(stage: plan.stage, out: updated, trunkChunks: prepared.trunkChunks)
    }
}

extension PHOTONUpcycler {
    private struct PreparedTurboTargets {
        let validMask: MLXArray?
        let eligibleCount: Int?
        let teacherTrunkLatents: MLXArray?
        let teacherLogits: MLXArray?
        let teacherEntropy: MLXArray?
        let trunkChunks: Int

        func packedArrays(batchTokens: MLXArray) -> [MLXArray] {
            var list: [MLXArray] = [batchTokens]
            if let validMask { list.append(validMask) }
            if let teacherTrunkLatents { list.append(teacherTrunkLatents) }
            if let teacherLogits { list.append(teacherLogits) }
            if let teacherEntropy { list.append(teacherEntropy) }
            return list
        }

        func rebound(from arrays: [MLXArray]) -> PreparedTurboTargets {
            var cursor = 1
            let maskOut = takeSlot(present: validMask != nil, arrays: arrays, cursor: &cursor)
            let trunkOut = takeSlot(present: teacherTrunkLatents != nil, arrays: arrays, cursor: &cursor)
            let logitsOut = takeSlot(present: teacherLogits != nil, arrays: arrays, cursor: &cursor)
            let entropyOut = takeSlot(present: teacherEntropy != nil, arrays: arrays, cursor: &cursor)
            return PreparedTurboTargets(
                validMask: maskOut,
                eligibleCount: eligibleCount,
                teacherTrunkLatents: trunkOut,
                teacherLogits: logitsOut,
                teacherEntropy: entropyOut,
                trunkChunks: trunkChunks
            )
        }

        private func takeSlot(present: Bool, arrays: [MLXArray], cursor: inout Int) -> MLXArray? {
            guard present else { return nil }
            defer { cursor += 1 }
            return arrays[cursor]
        }
    }

    private struct TurboLossArrays {
        let total: MLXArray
        let ce: MLXArray
        let jepa: MLXArray
        let rec: MLXArray
        let activeFraction: MLXArray
    }

    private static func jepaLossUnchecked(
        predictedLatents: MLXArray,
        targetLatents: MLXArray,
        cosineWeight: Float,
        mseWeight: Float
    ) -> MLXArray {
        let p = predictedLatents.asType(.float32)
        let t = stopGradient(targetLatents.asType(.float32))
        let cosLoss = cosineDistance(p, t)
        let pRms = sqrt(MLX.maximum(mean(square(p), axis: -1, keepDims: true), Float(1e-12)))
        let tRms = sqrt(MLX.maximum(mean(square(t), axis: -1, keepDims: true), Float(1e-12)))
        let normMSE = mseLoss(predictions: p / pRms, targets: t / tRms, reduction: .mean)
        return cosineWeight * cosLoss + mseWeight * normMSE
    }
}

extension PHOTONUpcycler {
    private static func rho1MaskUnchecked(
        scores: MLXArray,
        keepFraction: Float,
        boundaryStride: Int,
        validMask: MLXArray?,
        eligibleCount: Int?
    ) -> MLXArray {
        let batch = scores.dim(0)
        let seq = scores.dim(1)
        let total = batch * seq
        let validBool = validMask?.asType(.bool)
        let safe = MLX.where(isFinite(scores.asType(.float32)), scores.asType(.float32), MLXArray(-Float.infinity))
        let eligibleScores = validBool.map { MLX.where($0, safe, MLXArray(-Float.infinity)) } ?? safe
        let effectiveTotal = Swift.max(0, Swift.min(total, eligibleCount ?? total))
        let k = keepFraction >= 1 ? effectiveTotal : Int((Float(effectiveTotal) * keepFraction).rounded(.up))
        var mask: MLXArray
        if k <= 0 {
            mask = MLXArray.zeros([batch, seq], dtype: .float32)
        } else if k >= total {
            mask = MLXArray.ones([batch, seq], dtype: .float32)
        } else {
            let flat = stopGradient(eligibleScores).reshaped(-1)
            let topIdx = stopGradient(argPartition(-flat, kth: k - 1, axis: -1)[..<k]).asType(.int32)
            let zeros = MLXArray.zeros([total], dtype: .float32)
            let ones = MLXArray.ones([k], dtype: .float32)
            mask = putAlong(zeros, topIdx, values: ones).reshaped(batch, seq)
        }
        if boundaryStride > 0 {
            let positions = MLXArray.arange(seq, dtype: .int32).reshaped(1, seq)
            let boundary = broadcast(((positions % Int32(boundaryStride)) .== Int32(0)).asType(.float32), to: [batch, seq])
            mask = MLX.maximum(mask, boundary)
        }
        if let validBool {
            mask = mask * validBool.asType(.float32)
        }
        return stopGradient(mask)
    }

    private static func maskedRho1CrossEntropy(
        logits: MLXArray,
        targets: MLXArray,
        extra: PHOTONTurboStepTargets,
        keepFraction: Float,
        boundaryStride: Int,
        eligibleCount: Int?
    ) -> (loss: MLXArray, activeFraction: MLXArray) {
        let perTokenCE = crossEntropy(logits: logits.asType(.float32), targets: targets, reduction: .none)
        let selectionScores: MLXArray
        if let tLogits = extra.teacherLogits {
            let teacherCE = crossEntropy(logits: tLogits.asType(.float32), targets: targets, reduction: .none)
            selectionScores = stopGradient(perTokenCE) - stopGradient(teacherCE)
        } else if let tEntropy = extra.teacherEntropy {
            selectionScores = stopGradient(tEntropy.asType(.float32))
        } else {
            selectionScores = stopGradient(perTokenCE)
        }
        let mask = rho1MaskUnchecked(
            scores: selectionScores,
            keepFraction: keepFraction,
            boundaryStride: boundaryStride,
            validMask: extra.mask,
            eligibleCount: eligibleCount
        )
        let activeSum = mask.sum()
        let loss = (perTokenCE * mask).sum() / MLX.maximum(activeSum, Float(1))
        return (loss: loss, activeFraction: mask.mean())
    }

    private static func computeTurboLossArrays(
        model: PHOTONModel,
        tokens: MLXArray,
        plan: PHOTONTurboStepPlan,
        prepared: PreparedTurboTargets
    ) -> TurboLossArrays {
        let encoderStates = encodeAllLevels(model: model, tokens: tokens)
        if plan.stage == .stage2LatentJEPA {
            let trunk = encoderStates[model.configuration.levels]
            let jepa = jepaLossUnchecked(
                predictedLatents: trunk,
                targetLatents: prepared.teacherTrunkLatents!,
                cosineWeight: 0.5,
                mseWeight: 0.5
            )
            return TurboLossArrays(
                total: plan.jepaWeight * jepa,
                ce: MLXArray(Float(0)),
                jepa: jepa,
                rec: MLXArray(Float(0)),
                activeFraction: MLXArray(Float(1))
            )
        }
        let decoded = decodeAllLevelsForLoss(
            model: model, tokens: tokens, encoderStates: encoderStates, dtype: encoderStates[0].dtype
        )
        let seqLen = tokens.dim(1)
        let logits = model.projectLogits(decoded.tokenHidden[0..., 1 ..< seqLen, 0...]).asType(.float32)
        let targetTokens = tokens[0..., 1 ..< seqLen]
        let metaFactor = PHOTONChunkScheduleCore.metaContextFactor(model.configuration)
        let ceOut = maskedRho1CrossEntropy(
            logits: logits,
            targets: targetTokens,
            extra: PHOTONTurboStepTargets(
                mask: prepared.validMask,
                teacherLogits: prepared.teacherLogits,
                teacherEntropy: prepared.teacherEntropy
            ),
            keepFraction: plan.rho1KeepFraction,
            boundaryStride: plan.boundaryProtected ? metaFactor : 0,
            eligibleCount: prepared.eligibleCount
        )
        let rec = decoded.recLosses.isEmpty
            ? MLXArray(Float(0))
            : (decoded.recLosses.reduce(MLXArray(Float(0)), +) / Float(decoded.recLosses.count))
        let total = plan.klWeight * ceOut.loss + plan.recursiveConsistencyWeight * rec
        return TurboLossArrays(
            total: total, ce: ceOut.loss, jepa: MLXArray(Float(0)), rec: rec, activeFraction: ceOut.activeFraction
        )
    }
}

extension PHOTONUpcycler {
    private static func validatedTurboBatch(_ tokens: MLXArray) throws(BasaltError) -> MLXArray {
        guard tokens.ndim == 1 || tokens.ndim == 2 else {
            throw .invalidRequestStructure(details: "PHOTON turbo step requires 1D or 2D token array")
        }
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(0) >= 1, batch.dim(1) >= 2 else {
            throw .invalidRequestStructure(details: "PHOTON turbo step requires [batch >= 1, seqLen >= 2] tokens")
        }
        return batch
    }

    private static func validateTurboPlan(_ plan: PHOTONTurboStepPlan, model: PHOTONModel) throws(BasaltError) {
        let weights = [plan.klWeight, plan.jepaWeight, plan.recursiveConsistencyWeight, plan.learningRateScale]
        guard weights.allSatisfy({ $0.isFinite && $0 >= 0 }),
              plan.rho1KeepFraction.isFinite,
              (0 ... 1).contains(plan.rho1KeepFraction)
        else {
            throw .modelConfigurationInvalid(
                path: model.configuration.modelType,
                reason: "PHOTON turbo step plan contains invalid or non-finite weights"
            )
        }
    }

    private static func validateRho1Inputs(
        logits: MLXArray,
        targets: MLXArray,
        teacherLogits: MLXArray?,
        teacherEntropy: MLXArray?,
        keepFraction: Float
    ) throws(BasaltError) {
        guard logits.ndim == 3, targets.ndim == 2,
              logits.dim(0) >= 1, logits.dim(1) >= 1, logits.dim(2) >= 1,
              targets.shape == [logits.dim(0), logits.dim(1)]
        else {
            throw .invalidRequestStructure(
                details: "Rho-1 selective loss requires logits [B, T, V] and targets [B, T]"
            )
        }
        guard keepFraction.isFinite, (0 ... 1).contains(keepFraction) else {
            throw .modelConfigurationInvalid(
                path: PHOTONConfiguration.modelType,
                reason: "rho1KeepFraction must be finite and in 0...1"
            )
        }
        if let teacherLogits, teacherLogits.shape != logits.shape {
            throw .invalidRequestStructure(details: "teacherLogits shape must match logits [B, T, V]")
        }
        if let teacherEntropy, teacherEntropy.shape != targets.shape {
            throw .invalidRequestStructure(details: "teacherEntropy shape must match targets [B, T]")
        }
    }
}

extension PHOTONUpcycler {
    private static func prepareTurboTargets(
        _ targets: PHOTONTurboStepTargets,
        batchTokens: MLXArray,
        plan: PHOTONTurboStepPlan,
        model: PHOTONModel
    ) throws(BasaltError) -> PreparedTurboTargets {
        let batch = batchTokens.dim(0)
        let seqLen = batchTokens.dim(1)
        let predLen = seqLen - 1
        let cfg = model.configuration
        let trunkChunks = PHOTONChunkScheduleCore.unitCount(cfg, sequenceLength: seqLen, level: cfg.levels)
        let validMask = try alignTokenMask(targets.mask, batch: batch, seqLen: seqLen, predLen: predLen)
        let eligibleCount: Int? = validMask.map { mask in
            eval(mask)
            return Int(mask.asType(.bool).sum().item(Int32.self))
        }
        var trunkLatents: MLXArray?
        if plan.stage == .stage2LatentJEPA {
            guard trunkChunks > 0, let rawLatents = targets.teacherTrunkLatents else {
                throw .invalidRequestStructure(details: "Stage 2 latent JEPA requires teacherTrunkLatents and >= 1 trunk chunk")
            }
            guard rawLatents.shape == [batch, trunkChunks, cfg.hiddenDim] else {
                throw .invalidRequestStructure(
                    details: "teacherTrunkLatents shape \(rawLatents.shape) must match [\(batch), \(trunkChunks), \(cfg.hiddenDim)]"
                )
            }
            trunkLatents = rawLatents
        }
        let alignedLogits = try alignTeacherLogits(
            targets.teacherLogits, batch: batch, seqLen: seqLen, predLen: predLen, vocabSize: cfg.vocabSize
        )
        let alignedEntropy = try alignTeacherEntropy(
            targets.teacherEntropy, batch: batch, seqLen: seqLen, predLen: predLen
        )
        return PreparedTurboTargets(
            validMask: validMask,
            eligibleCount: eligibleCount,
            teacherTrunkLatents: trunkLatents,
            teacherLogits: alignedLogits,
            teacherEntropy: alignedEntropy,
            trunkChunks: trunkChunks
        )
    }

    private static func alignTokenMask(
        _ mask: MLXArray?,
        batch: Int,
        seqLen: Int,
        predLen: Int
    ) throws(BasaltError) -> MLXArray? {
        guard let mask else { return nil }
        guard mask.ndim == 2, mask.dim(0) == batch, mask.dim(1) == seqLen || mask.dim(1) == predLen else {
            throw .invalidRequestStructure(details: "mask shape must be [\(batch), \(seqLen)] or [\(batch), \(predLen)]")
        }
        return mask.dim(1) == seqLen ? mask[0..., 1 ..< seqLen] : mask
    }

    private static func alignTeacherLogits(
        _ logits: MLXArray?,
        batch: Int,
        seqLen: Int,
        predLen: Int,
        vocabSize: Int
    ) throws(BasaltError) -> MLXArray? {
        guard let logits else { return nil }
        guard logits.ndim == 3,
              logits.dim(0) == batch,
              logits.dim(1) == seqLen || logits.dim(1) == predLen,
              logits.dim(2) == vocabSize
        else {
            throw .invalidRequestStructure(
                details: "teacherLogits shape must be [\(batch), \(seqLen) or \(predLen), \(vocabSize)]"
            )
        }
        return logits.dim(1) == seqLen ? logits[0..., ..<predLen, 0...] : logits
    }

    private static func alignTeacherEntropy(
        _ entropy: MLXArray?,
        batch: Int,
        seqLen: Int,
        predLen: Int
    ) throws(BasaltError) -> MLXArray? {
        guard let entropy else { return nil }
        guard entropy.ndim == 2, entropy.dim(0) == batch, entropy.dim(1) == seqLen || entropy.dim(1) == predLen else {
            throw .invalidRequestStructure(
                details: "teacherEntropy shape must be [\(batch), \(seqLen) or \(predLen)]"
            )
        }
        return entropy.dim(1) == seqLen ? entropy[0..., ..<predLen] : entropy
    }

    private static func buildTurboBreakdown(
        stage: PHOTONTurboStage,
        out: TurboLossArrays,
        trunkChunks: Int
    ) throws(BasaltError) -> PHOTONTurboLossBreakdown {
        let totalVal = out.total.item(Float.self)
        let ceVal = out.ce.item(Float.self)
        let jepaVal = out.jepa.item(Float.self)
        let recVal = out.rec.item(Float.self)
        let activeVal = out.activeFraction.item(Float.self)
        guard totalVal.isFinite, ceVal.isFinite, jepaVal.isFinite, recVal.isFinite, activeVal.isFinite else {
            throw .nonFiniteLogits
        }
        return PHOTONTurboLossBreakdown(
            stage: stage,
            totalLoss: totalVal,
            crossEntropyLoss: ceVal,
            jepaLoss: jepaVal,
            recursiveLoss: recVal,
            activeTokenFraction: activeVal,
            matchedTrunkChunks: trunkChunks
        )
    }
}
