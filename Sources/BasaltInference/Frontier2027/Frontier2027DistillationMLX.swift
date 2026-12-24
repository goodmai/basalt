import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Frontier2027DistillationBatch {
    public let inputs: MLXArray
    public let teacherLogits: MLXArray
    public let rawWeights: MLXArray
    public let padTokenId: Int32
    public let alignment: Int?

    public init(
        inputs: MLXArray,
        teacherLogits: MLXArray,
        rawWeights: MLXArray,
        padTokenId: Int32 = 0,
        alignment: Int? = nil
    ) {
        self.inputs = inputs
        self.teacherLogits = teacherLogits
        self.rawWeights = rawWeights
        self.padTokenId = padTokenId
        self.alignment = alignment
    }
}

public struct Frontier2027DistillationBatchResult {
    public let loss: MLXArray
    public let numerator: MLXArray
    public let denominator: MLXArray
    public let tokenKL: MLXArray
}

public struct Frontier2027DistillationStepResult {
    public let loss: MLXArray
    public let numerator: MLXArray
    public let denominator: MLXArray
    public let lossValue: Float
    public let hasFiniteGradients: Bool
    public let paddedWidth: Int
    public let gradientCount: Int
}

public enum Frontier2027DistillationMLX {
    public static func logSoftmaxFP32(_ logits: MLXArray) -> MLXArray {
        let f32 = logits.asType(.float32)
        let lse = MLX.logSumExp(f32, axis: -1, keepDims: true)
        let negInf = MLXArray(-Float.infinity)
        return MLX.where(MLX.isFinite(lse), f32 - lse, negInf)
    }

    public static func tokenKLDivergence(logP: MLXArray, logQ: MLXArray) -> MLXArray {
        let lp = logP.asType(.float32)
        let lq = logQ.asType(.float32)
        let p = MLX.exp(lp)
        let zero = MLXArray(Float(0))
        let neitherNaN = MLX.logicalNot(MLX.isNaN(lp)) .&& MLX.logicalNot(MLX.isNaN(lq))
        let pIsZero = (p .== zero) .&& neitherNaN
        let safeP = MLX.where(pIsZero, zero, p)
        let safeDiff = MLX.where(pIsZero, zero, lp - lq)
        let terms = MLX.where(pIsZero, zero, safeP * safeDiff)
        return terms.sum(axis: -1)
    }

    public static func tokenKLFromLogits(teacherLogits: MLXArray, studentLogits: MLXArray) -> MLXArray {
        tokenKLDivergence(
            logP: logSoftmaxFP32(teacherLogits),
            logQ: logSoftmaxFP32(studentLogits)
        )
    }

    public static func decomposeWeights(_ rawWeights: MLXArray) -> (ceWeights: MLXArray, klWeights: MLXArray) {
        let raw = rawWeights.asType(.float32)
        let zero = MLXArray(Float(0))
        let ceWeights = MLX.where(raw .> zero, raw, zero)
        let klWeights = MLX.abs(raw)
        return (ceWeights, klWeights)
    }

    public static func apaKDWeights(
        rawWeights: MLXArray,
        divergenceScores: MLXArray,
        config: ApaKDConfig
    ) -> (ceWeights: MLXArray, klWeights: MLXArray) {
        let raw = rawWeights.asType(.float32)
        let div = divergenceScores.asType(.float32)
        let zero = MLXArray(Float(0))
        let one = MLXArray(Float(1))
        let isCleanBase = (raw .> zero) .&& (raw .<= MLXArray(Float(config.cleanBaseMaxWeight)))
        let isPreserve = isCleanBase .&& (div .< MLXArray(Float(config.tauPreserve)))
        let isAbstain = isCleanBase .&& (div .> MLXArray(Float(config.tauAbstain)))
        let preserveScale = MLXArray(Float(config.preserveScale))
        let abstainFloor = MLXArray(Float(config.abstainFloor))
        let mult = MLX.where(MLX.isNaN(div), MLXArray(Float.nan), MLX.where(isPreserve, preserveScale, MLX.where(isAbstain, abstainFloor, one)))
        let base = decomposeWeights(raw)
        return (base.ceWeights, base.klWeights * mult)
    }

    public static func maskedWeightedMean(
        tokenKL: MLXArray,
        weights: MLXArray
    ) -> (loss: MLXArray, numerator: MLXArray, denominator: MLXArray) {
        let kl = tokenKL.asType(.float32)
        let w = weights.asType(.float32)
        let zero = MLXArray(Float(0))
        let hasNaNW = MLX.any(MLX.isNaN(w))
        let active = w .> zero
        let safeW = MLX.where(active, w, zero)
        let maskedKL = MLX.where(active, kl, zero)
        let numerator = (safeW * maskedKL).sum()
        let denominator = safeW.sum()
        let hasActive = denominator .> zero
        let safeDenominator = MLX.where(hasActive, denominator, MLXArray(Float(1)))
        let baseLoss = MLX.where(hasActive, numerator / safeDenominator, zero)
        let loss = MLX.where(hasNaNW, MLXArray(Float.nan), baseLoss)
        return (loss, numerator, denominator)
    }

    public static func impactImportanceRatio(
        logP: MLXArray,
        logPOld: MLXArray,
        logRatioClip: Float = 20.0
    ) -> MLXArray {
        let lp = logP.asType(.float32)
        let lpo = logPOld.asType(.float32)
        let bound: Float = logRatioClip.isFinite ? Swift.min(Swift.max(logRatioClip, Float(0)), Float(88.0)) : Float.nan
        let negInf = MLXArray(-Float.infinity)
        let posInf = MLXArray(Float.infinity)
        let bothSameInf = ((lp .== negInf) .&& (lpo .== negInf)) .|| ((lp .== posInf) .&& (lpo .== posInf))
        let rawDiff = MLX.where(bothSameInf, MLXArray(Float(0)), lp - lpo)
        let clamped = MLX.clip(rawDiff, min: -bound, max: bound)
        return MLX.where(MLX.isNaN(rawDiff) .|| MLXArray(bound.isNaN), MLXArray(Float.nan), MLX.exp(clamped))
    }

    public static func distillationBatchLoss(
        studentLogits: MLXArray,
        teacherLogits: MLXArray,
        rawWeights: MLXArray
    ) -> Frontier2027DistillationBatchResult {
        let tokenKL = tokenKLFromLogits(teacherLogits: teacherLogits, studentLogits: studentLogits)
        let klWeights = decomposeWeights(rawWeights).klWeights
        let reduced = maskedWeightedMean(tokenKL: tokenKL, weights: klWeights)
        return Frontier2027DistillationBatchResult(
            loss: reduced.loss,
            numerator: reduced.numerator,
            denominator: reduced.denominator,
            tokenKL: tokenKL
        )
    }
}

extension Frontier2027DistillationMLX {
    public static let maxAlignedSequenceWidth = 1_048_576

    public static func alignedSequenceWidth(length: Int, alignment: Int) throws(DistillationMathError) -> Int {
        guard length > 0 else {
            throw .invalidHyperparameter(name: "length", reason: "must be positive")
        }
        guard alignment >= 1 else {
            throw .invalidHyperparameter(name: "alignment", reason: "must be >= 1")
        }
        let step = try lcm(8, alignment)
        let target = Swift.max(length, step)
        let remainder = target % step
        let width: Int
        if remainder == 0 {
            width = target
        } else {
            let (rounded, overflow) = target.addingReportingOverflow(step - remainder)
            guard !overflow else {
                throw .shapeMismatch(expected: "non-overflowing aligned width", actual: "length=\(length), alignment=\(alignment)")
            }
            width = rounded
        }
        guard width <= maxAlignedSequenceWidth else {
            throw .shapeMismatch(expected: "aligned width <= \(maxAlignedSequenceWidth)", actual: "\(width)")
        }
        return width
    }

    public static func padSequences(
        _ tokens: MLXArray,
        alignment: Int,
        padTokenId: Int32 = 0
    ) throws(DistillationMathError) -> (padded: MLXArray, validMask: MLXArray, originalLength: Int) {
        let input2D = (tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens).asType(.int32)
        let batchSize = input2D.dim(0)
        let seqLen = input2D.dim(1)
        let width = try alignedSequenceWidth(length: seqLen, alignment: alignment)
        let padCount = width - seqLen
        let validPrefix = MLXArray.ones([batchSize, seqLen], dtype: .float32)
        if padCount == 0 {
            return (input2D, validPrefix, seqLen)
        }
        let padTokens = MLXArray.full([batchSize, padCount], values: MLXArray(padTokenId), dtype: .int32)
        let padMask = MLXArray.zeros([batchSize, padCount], dtype: .float32)
        return (
            MLX.concatenated([input2D, padTokens], axis: 1),
            MLX.concatenated([validPrefix, padMask], axis: 1),
            seqLen
        )
    }

    public static func validateLogitShapes(
        studentLogits: MLXArray,
        teacherLogits: MLXArray
    ) throws(DistillationMathError) {
        guard studentLogits.ndim == 3, teacherLogits.ndim == 3 else {
            throw .shapeMismatch(expected: "3D [B, S, V] logits", actual: "student=\(studentLogits.shape), teacher=\(teacherLogits.shape)")
        }
        let studentVocab = studentLogits.dim(2)
        let teacherVocab = teacherLogits.dim(2)
        guard studentVocab > 0, teacherVocab > 0,
              studentLogits.dim(0) == teacherLogits.dim(0),
              studentLogits.dim(1) == teacherLogits.dim(1),
              studentVocab == teacherVocab
        else {
            throw .shapeMismatch(expected: "matching [B, S, V>0] logits", actual: "student=\(studentLogits.shape), teacher=\(teacherLogits.shape)")
        }
    }

    public static func distillationStep(
        model: any LanguageModel,
        batch: Frontier2027DistillationBatch
    ) throws(DistillationMathError) -> Frontier2027DistillationStepResult {
        let (_, seqLen, teacherVocab) = try validateBatch(batch)
        let resolvedAlignment = batch.alignment ?? (model as? PHOTONModel)?.compressionRatio ?? 1
        let padded = try padSequences(batch.inputs, alignment: resolvedAlignment, padTokenId: batch.padTokenId)
        let module = model as Module
        try validateStudentVocab(model: model, module: module, sampleInputs: padded.padded[0 ..< 1, 0...], teacherVocab: teacherVocab)
        return ChunkedVarlenTrainingSupport.withTrainingMode(module, isTraining: true) {
            eval(module)
            let stepFn = valueAndGrad(model: module) { _, arrays in
                let fullLogits = forwardLogits(model: model, inputs: arrays[0])
                let width = arrays[0].dim(1)
                let logits = width > seqLen ? fullLogits[0..., 0 ..< seqLen, 0...] : fullLogits
                let result = distillationBatchLoss(
                    studentLogits: logits,
                    teacherLogits: arrays[1],
                    rawWeights: arrays[2]
                )
                return [result.loss, stopGradient(result.numerator), stopGradient(result.denominator)]
            }
            let (values, gradients) = stepFn(module, [padded.padded, stopGradient(batch.teacherLogits), batch.rawWeights])
            let flatGrads = gradients.flattened()
            eval([values[0], values[1], values[2]] + flatGrads.map(\.1))
            let allFinite: Bool
            if flatGrads.isEmpty {
                allFinite = true
            } else {
                var flags = MLX.all(MLX.isFinite(flatGrads[0].1))
                for idx in 1 ..< flatGrads.count {
                    flags = flags .&& MLX.all(MLX.isFinite(flatGrads[idx].1))
                }
                eval(flags)
                allFinite = flags.item(Bool.self)
            }
            return Frontier2027DistillationStepResult(
                loss: values[0],
                numerator: values[1],
                denominator: values[2],
                lossValue: values[0].item(Float.self),
                hasFiniteGradients: allFinite,
                paddedWidth: padded.padded.dim(1),
                gradientCount: flatGrads.count
            )
        }
    }
}

extension Frontier2027DistillationMLX {
    private static func validateStudentVocab(
        model: any LanguageModel,
        module: Module,
        sampleInputs: MLXArray,
        teacherVocab: Int
    ) throws(DistillationMathError) {
        if let photon = model as? PHOTONModel {
            guard photon.vocabularySize == teacherVocab else {
                throw .shapeMismatch(expected: "teacher vocab \(photon.vocabularySize)", actual: "teacher vocab \(teacherVocab)")
            }
            return
        }
        let studentLogits = ChunkedVarlenTrainingSupport.withTrainingMode(module, isTraining: false) {
            forwardLogits(model: model, inputs: sampleInputs)
        }
        guard studentLogits.ndim == 3, studentLogits.dim(2) == teacherVocab else {
            throw .shapeMismatch(expected: "teacher vocab matching student \(studentLogits.shape)", actual: "teacher vocab \(teacherVocab)")
        }
    }

    private static func validateBatch(
        _ batch: Frontier2027DistillationBatch
    ) throws(DistillationMathError) -> (batchSize: Int, seqLen: Int, teacherVocab: Int) {
        guard batch.inputs.ndim == 2 else {
            throw .shapeMismatch(expected: "2D [B, S] inputs", actual: "\(batch.inputs.shape)")
        }
        let batchSize = batch.inputs.dim(0)
        let seqLen = batch.inputs.dim(1)
        guard batchSize > 0, seqLen > 0 else {
            throw .emptyInput(context: "distillation batch inputs")
        }
        guard batch.teacherLogits.ndim == 3,
              batch.teacherLogits.dim(0) == batchSize,
              batch.teacherLogits.dim(1) == seqLen,
              batch.teacherLogits.dim(2) > 0
        else {
            throw .shapeMismatch(expected: "3D [\(batchSize), \(seqLen), V>0] teacherLogits", actual: "\(batch.teacherLogits.shape)")
        }
        guard batch.rawWeights.ndim == 2,
              batch.rawWeights.dim(0) == batchSize,
              batch.rawWeights.dim(1) == seqLen
        else {
            throw .shapeMismatch(expected: "2D [\(batchSize), \(seqLen)] rawWeights", actual: "\(batch.rawWeights.shape)")
        }
        return (batchSize, seqLen, batch.teacherLogits.dim(2))
    }

    private static func forwardLogits(model: any LanguageModel, inputs: MLXArray) -> MLXArray {
        if let photon = model as? PHOTONModel {
            return photon.forward(inputs, cache: nil, mode: .hierGen)
        }
        return model(inputs, cache: nil)
    }

    private static func lcm(_ lhs: Int, _ rhs: Int) throws(DistillationMathError) -> Int {
        var a = lhs
        var b = rhs
        while b != 0 {
            let next = a % b
            a = b
            b = next
        }
        let (product, overflow) = (lhs / Swift.max(a, 1)).multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .shapeMismatch(expected: "non-overflowing aligned width", actual: "lcm(\(lhs), \(rhs))")
        }
        return product
    }
}
