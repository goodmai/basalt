import BasaltCore
import Foundation
import MLX
import MLXNN

public struct SimNPOConfig: Sendable, Codable, Equatable {
    public let beta: Float
    public let gamma: Float
    public let ignoreIndex: Int32

    public init(beta: Float = 2.5, gamma: Float = 0.0, ignoreIndex: Int32 = -100) {
        self.beta = beta
        self.gamma = gamma
        self.ignoreIndex = ignoreIndex
    }
}

public struct SRMUConfig: Sendable, Codable, Equatable {
    public let cMap: Float
    public let retainAlpha: Float

    public init(cMap: Float = 7.5, retainAlpha: Float = 1200.0) {
        self.cMap = cMap
        self.retainAlpha = retainAlpha
    }
}

public enum UnlearningEvaluators {
    public static func evaluateSimNPOLoss(
        logits: MLXArray,
        labels: MLXArray,
        attentionMask: MLXArray,
        config: SimNPOConfig = SimNPOConfig()
    ) throws(HardExcisionError) -> Double {
        try MoEHardExcision.validateFinite(logits, name: "logits")
        guard config.beta > 0, config.beta.isFinite, config.gamma.isFinite else {
            throw .evaluationFailed(details: "SimNPO beta must be positive and parameters finite")
        }
        guard logits.ndim == 3, labels.ndim == 2, attentionMask.ndim == 2,
              logits.dim(0) == labels.dim(0),
              logits.dim(1) == labels.dim(1),
              labels.shape == attentionMask.shape,
              logits.dim(1) >= 2
        else {
            throw .shapeMismatch(
                expected: "logits [B, T>=2, V], labels [B, T], attentionMask [B, T]",
                actual: "logits=\(logits.shape), labels=\(labels.shape), mask=\(attentionMask.shape)"
            )
        }
        let batch = logits.dim(0)
        let seqMinusOne = logits.dim(1) - 1
        let vocab = logits.dim(2)
        let shiftLogits = logits[0..., 0 ..< seqMinusOne, 0...].asType(.float32)
        let shiftLabels = labels[0..., 1...].asType(.int32)
        let shiftAttn = attentionMask[0..., 1...].asType(.int32)
        let logProbs = shiftLogits - MLX.logSumExp(shiftLogits, axis: -1, keepDims: true)
        eval(logProbs, shiftLabels, shiftAttn)
        let lpVals = logProbs.asArray(Float.self)
        let labelVals = shiftLabels.asArray(Int32.self)
        let attnVals = shiftAttn.asArray(Int32.self)
        var totalLoss = 0.0
        for b in 0 ..< batch {
            var sumLP = 0.0
            var validCount = 0
            for t in 0 ..< seqMinusOne {
                let idx = b * seqMinusOne + t
                let lbl = labelVals[idx]
                guard lbl != config.ignoreIndex, attnVals[idx] != 0 else { continue }
                guard lbl >= 0, Int(lbl) < vocab else {
                    throw .evaluationFailed(details: "label \(lbl) out of vocab range \(vocab)")
                }
                sumLP += Double(lpVals[idx * vocab + Int(lbl)])
                validCount += 1
            }
            let avgLP = sumLP / Double(max(1, validCount))
            let arg = -Double(config.beta) * avgLP - Double(config.gamma)
            let logSig = stableLogSigmoid(arg)
            totalLoss += -(2.0 / Double(config.beta)) * logSig
        }
        let meanLoss = totalLoss / Double(batch)
        guard meanLoss.isFinite else {
            throw .nonFiniteTensor(name: "simNPO_loss")
        }
        return meanLoss
    }

    public static func evaluateSRMULoss(
        updatedForget: MLXArray,
        frozenForget: MLXArray,
        updatedRetain: MLXArray,
        frozenRetain: MLXArray,
        direction: MLXArray,
        config: SRMUConfig = SRMUConfig()
    ) throws(HardExcisionError) -> SRMULossBreakdown {
        try MoEHardExcision.validateFinite(updatedForget, name: "updatedForget")
        try MoEHardExcision.validateFinite(frozenForget, name: "frozenForget")
        try MoEHardExcision.validateFinite(updatedRetain, name: "updatedRetain")
        try MoEHardExcision.validateFinite(frozenRetain, name: "frozenRetain")
        try MoEHardExcision.validateFinite(direction, name: "direction")
        guard updatedForget.shape == frozenForget.shape,
              updatedRetain.shape == frozenRetain.shape,
              updatedForget.ndim >= 2,
              updatedRetain.ndim >= 2,
              direction.ndim == 1,
              updatedForget.dim(-1) == direction.dim(0),
              updatedRetain.dim(-1) == direction.dim(0)
        else {
            throw .shapeMismatch(
                expected: "matching forget/retain activation shapes with last dim == direction length",
                actual: "forget=\(updatedForget.shape), retain=\(updatedRetain.shape), dir=\(direction.shape)"
            )
        }
        let d = direction.dim(0)
        let fFrozen = frozenForget.asType(.float32).reshaped([-1, d])
        let rFrozen = frozenRetain.asType(.float32).reshaped([-1, d])
        let fUpdated = updatedForget.asType(.float32).reshaped([-1, d])
        let rUpdated = updatedRetain.asType(.float32).reshaped([-1, d])
        let forgetMag = MLX.mean(MLX.abs(fFrozen), axis: 0) + Float(1e-6)
        let retainMag = MLX.mean(MLX.abs(rFrozen), axis: 0) + Float(1e-6)
        let rawImportance = MLX.log(MLXArray(Float(1.0)) + forgetMag / retainMag)
        let maxImportance = MLX.max(rawImportance)
        let normalizedImportance = rawImportance / (maxImportance + Float(1e-8))
        let targetMisdir = config.cMap * (direction.asType(.float32) * normalizedImportance)
        let forgetDiff = fUpdated - targetMisdir.reshaped([1, d])
        let retainDiff = rUpdated - rFrozen
        let forgetMSE = MLX.mean(forgetDiff * forgetDiff)
        let retainMSE = MLX.mean(retainDiff * retainDiff)
        eval(forgetMSE, retainMSE, maxImportance)
        let fLoss = Double(forgetMSE.item(Float.self))
        let rLoss = Double(retainMSE.item(Float.self))
        let total = fLoss + Double(config.retainAlpha) * rLoss
        guard fLoss.isFinite, rLoss.isFinite, total.isFinite else {
            throw .nonFiniteTensor(name: "srmu_loss")
        }
        return SRMULossBreakdown(
            forgetLoss: fLoss,
            retainLoss: rLoss,
            totalLoss: total,
            maxImportanceScore: Double(maxImportance.item(Float.self))
        )
    }

    private static func stableLogSigmoid(_ x: Double) -> Double {
        if x >= 0 {
            return -log1p(exp(-x))
        }
        return x - log1p(exp(x))
    }
}
