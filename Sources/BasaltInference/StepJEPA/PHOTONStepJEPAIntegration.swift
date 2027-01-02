import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct PHOTONStepJEPAMetrics: Sendable, Equatable {
    public let totalLoss: Float
    public let jepaTransitionLoss: Float
    public let sigRegLoss: Float
    public let meanStepCosine: Float
    public let levelCount: Int
    public let stepCount: Int
}

public enum PHOTONStepJEPA {
    public static func computeTransitionArrays(
        model: PHOTONModel,
        components: StepJEPAComponents,
        tokens: MLXArray,
        jepaWeight: Float = 1.0,
        sigRegWeight: Float = 0.04
    ) -> (total: MLXArray, jepa: MLXArray, sigReg: MLXArray, meanCos: MLXArray, levelCount: Int, stepCount: Int) {
        let encoderStates = PHOTONUpcycler.encodeAllLevels(model: model, tokens: tokens)
        var jepaTerms: [MLXArray] = []
        var sigTerms: [MLXArray] = []
        var cosTerms: [MLXArray] = []
        var levelCount = 0
        var stepCount = 0
        let lossHelper = LeJEPALoss(baseLambda: sigRegWeight, sliceCount: 128, viewsPerScene: 1)

        for lvl in 1 ..< encoderStates.count {
            let states = encoderStates[lvl]
            let nSteps = states.dim(1)
            guard nSteps >= 2 else { continue }
            levelCount += 1
            stepCount += (nSteps - 1)
            let curr = states[0..., 0 ..< (nSteps - 1), 0...]
            let target = stopGradient(states[0..., 1 ..< nSteps, 0...])
            let pred = components.predictNext(curr)
            let smooth = smoothL1Loss(pred, target)
            let cosSim = cosineSimilarity(pred, target).mean()
            jepaTerms.append(smooth + (Float(1.0) - cosSim))
            cosTerms.append(cosSim)
            let flatPred = pred.reshaped(-1, pred.dim(-1)).asType(.float32)
            let proj = LeJEPALoss.servedSpace(flatPred)
            sigTerms.append(lossHelper.sigRegLoss(proj, seed: UInt64(lvl + 42)))
        }

        let zero = MLXArray(Float(0))
        let jepaMean = jepaTerms.isEmpty ? zero : jepaTerms.reduce(zero, +) / Float(jepaTerms.count)
        let sigMean = sigTerms.isEmpty ? zero : sigTerms.reduce(zero, +) / Float(sigTerms.count)
        let cosMean = cosTerms.isEmpty ? zero : cosTerms.reduce(zero, +) / Float(cosTerms.count)
        let total = MLXArray(jepaWeight) * jepaMean + MLXArray(sigRegWeight) * sigMean
        return (total, jepaMean, sigMean, cosMean, levelCount, stepCount)
    }

    static func smoothL1Loss(_ predicted: MLXArray, _ target: MLXArray, beta: Float = 1.0) -> MLXArray {
        let diff = abs((predicted - target).asType(.float32))
        let quad = Float(0.5) * diff * diff / beta
        let lin = diff - Float(0.5) * beta
        return which(diff .< beta, quad, lin).mean()
    }

    static func cosineSimilarity(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let fa = a.asType(.float32)
        let fb = b.asType(.float32)
        let floorSq = MLXArray(Float(1e-16))
        let normA = sqrt(maximum((fa * fa).sum(axis: -1), floorSq))
        let normB = sqrt(maximum((fb * fb).sum(axis: -1), floorSq))
        return (fa * fb).sum(axis: -1) / (normA * normB)
    }
}

extension PHOTONUpcycler {
    public static func evaluateStepJEPALoss(
        model: PHOTONModel,
        components: StepJEPAComponents,
        tokens: MLXArray,
        jepaWeight: Float = 1.0,
        sigRegWeight: Float = 0.04
    ) -> PHOTONStepJEPAMetrics {
        let out = PHOTONStepJEPA.computeTransitionArrays(
            model: model,
            components: components,
            tokens: tokens,
            jepaWeight: jepaWeight,
            sigRegWeight: sigRegWeight
        )
        eval(out.total, out.jepa, out.sigReg, out.meanCos)
        return PHOTONStepJEPAMetrics(
            totalLoss: out.total.item(Float.self),
            jepaTransitionLoss: out.jepa.item(Float.self),
            sigRegLoss: out.sigReg.item(Float.self),
            meanStepCosine: out.meanCos.item(Float.self),
            levelCount: out.levelCount,
            stepCount: out.stepCount
        )
    }
}
