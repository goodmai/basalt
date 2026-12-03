import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum SolverTeacherMode: String, Sendable, Equatable, CaseIterable {
    case oracle
    case none
}

public struct PhaseTwoTrainConfig: Sendable, Equatable {
    public var teacherMode: SolverTeacherMode = .oracle
    public var learningRate: Float = 3e-4
    public var maxGradNorm: Float = 1.0
    public var lambdaV: Float = 1.0
    public var lambdaD: Float = 0.5
    public var lambdaPi: Float = 1.0
    public var lambdaSub: Float = 0.5
    public var hindsightProbability: Float = 0.5
    public var dCap: Float = 32.0
    public var loadBiasStepRate: Float = 0.05

    public init(teacherMode: SolverTeacherMode = .oracle) {
        self.teacherMode = teacherMode
    }
}

public struct PhaseTwoTargets {
    public let value: MLXArray
    public let dWin: MLXArray
    public let dLoss: MLXArray

    public init(value: MLXArray, dWin: MLXArray, dLoss: MLXArray) {
        self.value = value
        self.dWin = dWin
        self.dLoss = dLoss
    }
}

public struct PhaseTwoMasks {
    public let hindsightActive: MLXArray
    public let shiftMask: MLXArray
    public let motivation: MLXArray

    public init(hindsightActive: MLXArray, shiftMask: MLXArray, motivation: MLXArray) {
        self.hindsightActive = hindsightActive
        self.shiftMask = shiftMask
        self.motivation = motivation
    }
}

public struct PhaseTwoObservations {
    public let obsTokens: MLXArray
    public let hindsightTokens: MLXArray
    public let goalTokens: MLXArray

    public init(obsTokens: MLXArray, hindsightTokens: MLXArray, goalTokens: MLXArray) {
        self.obsTokens = obsTokens
        self.hindsightTokens = hindsightTokens
        self.goalTokens = goalTokens
    }
}

public struct PhaseTwoBatch {
    public let obsTokens: MLXArray
    public let hindsightTokens: MLXArray
    public let goalTokens: MLXArray
    public let legalMaskTensor: MLXArray
    public let policyTargets: MLXArray
    public let targetValue: MLXArray
    public let targetDWin: MLXArray
    public let targetDLoss: MLXArray
    public let hindsightActive: MLXArray
    public let shiftMask: MLXArray
    public let motivation: MLXArray

    public init(
        observations: PhaseTwoObservations,
        legalMaskTensor: MLXArray,
        policyTargets: MLXArray,
        targets: PhaseTwoTargets,
        masks: PhaseTwoMasks
    ) {
        self.obsTokens = observations.obsTokens
        self.hindsightTokens = observations.hindsightTokens
        self.goalTokens = observations.goalTokens
        self.legalMaskTensor = legalMaskTensor
        self.policyTargets = policyTargets
        self.targetValue = targets.value
        self.targetDWin = targets.dWin
        self.targetDLoss = targets.dLoss
        self.hindsightActive = masks.hindsightActive
        self.shiftMask = masks.shiftMask
        self.motivation = masks.motivation
    }
}

public struct PhaseTwoStepReport: Sendable, Equatable {
    public let totalLoss: Float
    public let valueLoss: Float
    public let distanceLoss: Float
    public let policyLoss: Float
    public let subgoalLoss: Float
    public let usageFractions: [Float]
}

public enum SolverPhaseTwoTrainer {
    public static func huberLoss(_ diff: MLXArray, delta: Float = 1.0) -> MLXArray {
        let absD = MLX.abs(diff)
        let dArr = MLXArray(delta)
        let quad = MLXArray(Float(0.5)) * absD * absD
        let lin = dArr * (absD - MLXArray(Float(0.5)) * dArr)
        return MLX.where(absD .<= dArr, quad, lin)
    }

    public static func maskedPolicyCrossEntropy(logits: MLXArray, legalBoolMask: MLXArray, targets: MLXArray) -> MLXArray {
        let masked = MLX.where(legalBoolMask, logits.asType(.float32), MLXArray(-Float.infinity, dtype: .float32))
        let maxL = stopGradient(MLX.max(MLX.where(legalBoolMask, masked, MLXArray(-1e9, dtype: .float32)), axis: -1, keepDims: true))
        let shifted = MLX.where(legalBoolMask, masked - maxL, MLXArray(-1e9, dtype: .float32))
        let sumExp = MLX.sum(MLX.where(legalBoolMask, MLX.exp(shifted), MLXArray(Float(0))), axis: -1, keepDims: true)
        let logZ = maxL + MLX.log(MLX.maximum(sumExp, MLXArray(Float(1e-12))))
        let logProbs = MLX.where(legalBoolMask, masked - logZ, MLXArray(Float(0)))
        let terms = MLX.where(legalBoolMask, targets.asType(.float32) * logProbs, MLXArray(Float(0)))
        return MLX.mean(-MLX.sum(terms, axis: -1))
    }

    public static func trainStep(
        model: SolverSystemTwoModel,
        optimizer: AdamW,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        batch: PhaseTwoBatch,
        config: PhaseTwoTrainConfig
    ) -> PhaseTwoStepReport {
        model.freezePhaseOneBackbone(unfreezeCrossSynth: true)
        let twoPlayer = model.phase1.config.isTwoPlayer
        let zCondPre = stopGradient(model.phase1.emaCondEncoder(batch.obsTokens))
        let zFuturePre = stopGradient(model.phase1.emaCondEncoder(batch.hindsightTokens))
        let hGoalPre = stopGradient(model.phase1.goalEncoder.encodeGoalTokens(batch.goalTokens))
        let z0GoalPre = SolverMath.rmsNorm0(MLX.mean(hGoalPre, axis: 1))
        let zGoalBroadcastPre = broadcast(z0GoalPre, to: [zCondPre.dim(0), zCondPre.dim(1)])
        eval(zCondPre, zFuturePre, zGoalBroadcastPre)
        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let zCond = arrays[0]
            let zFuture = arrays[1]
            let zGoalBroadcast = arrays[2]
            let zGoalCond = m.projectGoalToConditionSpace(zGoalBroadcast)
            let hsMask = batch.hindsightActive.expandedDimensions(axis: -1)
            let zSubIn = MLX.where(hsMask, zFuture, zGoalCond)
            let out = m.forwardStep(
                input: SystemTwoInput(zCond: zCond, zSub: zSubIn, z0Goal: zGoalBroadcast, motivation: batch.motivation),
                bankS: bankS, bankO: bankO, subgoalActive: true)

            let vLoss = MLX.mean((out.value - batch.targetValue).square())
            let wLoss = MLX.mean(huberLoss(out.dWin - batch.targetDWin))
            let lLoss = twoPlayer ? MLX.mean(huberLoss(out.dLoss - batch.targetDLoss)) : MLXArray(Float(0))
            let dLoss = wLoss + lLoss
            let logits = m.phase1.actionClassifier(out.operatorVector)
            let piLoss = maskedPolicyCrossEntropy(logits: logits, legalBoolMask: batch.legalMaskTensor, targets: batch.policyTargets)
            let subCos = MLXArray(Float(1)) - MLX.sum(SolverMath.l2Normalize(out.updatedSubgoal) * SolverMath.l2Normalize(zFuture), axis: -1)
            let sDenom = MLX.maximum(MLX.sum(batch.shiftMask), MLXArray(Float(1)))
            let subLoss = MLX.sum(subCos * batch.shiftMask) / sDenom
            let total = MLXArray(config.lambdaV) * vLoss + MLXArray(config.lambdaD) * dLoss
                + MLXArray(config.lambdaPi) * piLoss + MLXArray(config.lambdaSub) * subLoss
            return [total, vLoss, dLoss, piLoss, subLoss, out.router.selectedIndices]
        }

        let (values, grads) = vg(model, [zCondPre, zFuturePre, zGoalBroadcastPre])
        let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
        optimizer.update(model: model, gradients: clipped)
        eval(values, model.parameters())
        let usage = model.router.computeUsageFractions(selectedIndices: values[5])
        model.router.updateLoadBias(usageFractions: usage, stepRate: config.loadBiasStepRate)

        return PhaseTwoStepReport(
            totalLoss: values[0].item(Float.self),
            valueLoss: values[1].item(Float.self),
            distanceLoss: values[2].item(Float.self),
            policyLoss: values[3].item(Float.self),
            subgoalLoss: values[4].item(Float.self),
            usageFractions: usage)
    }
}
