import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct MoELayerWeights {
    public let gate: MLXArray
    public let up: MLXArray
    public let down: MLXArray

    public init(gate: MLXArray, up: MLXArray, down: MLXArray) {
        self.gate = gate
        self.up = up
        self.down = down
    }
}

public struct EWUSolverConfig: Sendable, Equatable {
    public let ridgeLambda: Float
    public let passes: Int

    public init(ridgeLambda: Float = 1e-2, passes: Int = 2) {
        self.ridgeLambda = ridgeLambda
        self.passes = passes
    }
}

public struct OptEPEWUConfig: Sendable, Equatable {
    public let topK: Int
    public let removeCount: Int
    public let scaleRule: TrainedScaleRuleMode
    public let ewu: EWUSolverConfig
    public let steps: Int
    public let learningRate: Double

    public init(
        topK: Int,
        removeCount: Int,
        scaleRule: TrainedScaleRuleMode = .preserveRenorm,
        ewu: EWUSolverConfig = EWUSolverConfig(),
        steps: Int = 25,
        learningRate: Double = 0.25
    ) {
        self.topK = topK
        self.removeCount = removeCount
        self.scaleRule = scaleRule
        self.ewu = ewu
        self.steps = steps
        self.learningRate = learningRate
    }
}

public struct OptEPEWUResult {
    public let plan: OptEPSelectionPlan
    public let updatedDownWeights: MLXArray
    public let upscalingFactors: [Double]
    public let mseBeforeEWU: Double
    public let mseAfterEWU: Double
}

public enum MoEHardExcision {
    public static func computeREAPSaliency(
        routerLogits: MLXArray,
        expertOutputs: MLXArray,
        topK: Int,
        scaleRule: TrainedScaleRuleMode = .preserveRenorm,
        spec: FirstOrderSaliencySpec = .reap
    ) throws(HardExcisionError) -> [Double] {
        try validateFinite(routerLogits, name: "routerLogits")
        try validateFinite(expertOutputs, name: "expertOutputs")
        guard routerLogits.ndim == 2, expertOutputs.ndim == 3,
              routerLogits.dim(0) == expertOutputs.dim(0),
              routerLogits.dim(1) == expertOutputs.dim(1)
        else {
            throw .shapeMismatch(
                expected: "routerLogits [M, E] and expertOutputs [M, E, D]",
                actual: "logits=\(routerLogits.shape), outputs=\(expertOutputs.shape)"
            )
        }
        let experts = routerLogits.dim(1)
        guard topK > 0, topK <= experts else {
            throw .invalidExpertCount(total: experts, remove: 0, topK: topK)
        }
        let (gateMatrix, normMatrix) = try buildCalibrationMatrices(
            routerLogits: routerLogits,
            expertOutputs: expertOutputs.asType(.float32),
            topK: topK,
            scaleRule: scaleRule
        )
        return try HardExcisionSelectionPlanner.computeFirstOrderSaliency(
            gateWeights: gateMatrix,
            expertNorms: normMatrix,
            spec: spec
        )
    }

    public static func computeOptEPAndEWU(
        inputs: MLXArray,
        routerLogits: MLXArray,
        weights: MoELayerWeights,
        config: OptEPEWUConfig
    ) throws(HardExcisionError) -> OptEPEWUResult {
        try validateMoECalibrationShapes(inputs: inputs, routerLogits: routerLogits, weights: weights)
        let xF32 = inputs.asType(.float32)
        let hiddenAll = computeSwiGLUHiddens(inputs: xF32, gate: weights.gate.asType(.float32), up: weights.up.asType(.float32))
        let downF32 = weights.down.asType(.float32)
        let outputsAll = computeExpertOutputs(hiddens: hiddenAll, down: downF32)
        eval(hiddenAll, outputsAll)
        let (fullGateMatrix, normMatrix) = try buildCalibrationMatrices(
            routerLogits: routerLogits,
            expertOutputs: outputsAll,
            topK: config.topK,
            scaleRule: config.scaleRule
        )
        let plan = try HardExcisionSelectionPlanner.computeOptEPSelection(
            gateWeights: fullGateMatrix,
            expertNorms: normMatrix,
            removeCount: config.removeCount,
            topK: config.topK,
            steps: config.steps,
            learningRate: config.learningRate
        )
        let fullOutput = combineOutputs(outputs: outputsAll, gateMatrix: fullGateMatrix)
        let prunedGateMatrix = try buildRetainedGateMatrix(
            routerLogits: routerLogits,
            retainedIndices: plan.retainedIndices,
            topK: config.topK,
            scaleRule: config.scaleRule
        )
        let retainedIdxArray = MLXArray(plan.retainedIndices.map(Int32.init))
        let retainedHiddens = hiddenAll[0..., retainedIdxArray, 0...]
        let retainedDown = downF32[retainedIdxArray]
        let prunedBefore = combineOutputs(
            outputs: computeExpertOutputs(hiddens: retainedHiddens, down: retainedDown),
            gateMatrix: prunedGateMatrix
        )
        let mseBefore = meanSquaredError(fullOutput, prunedBefore)
        let (updatedDown, upscales) = runEWUCoordinateSolve(
            targetOutput: fullOutput,
            retainedHiddens: retainedHiddens,
            retainedDown: retainedDown,
            gateMatrix: prunedGateMatrix,
            config: config
        )
        let prunedAfter = combineOutputs(
            outputs: computeExpertOutputs(hiddens: retainedHiddens, down: updatedDown),
            gateMatrix: prunedGateMatrix
        )
        let mseAfter = meanSquaredError(fullOutput, prunedAfter)
        eval(updatedDown)
        return OptEPEWUResult(
            plan: plan,
            updatedDownWeights: updatedDown.asType(weights.down.dtype),
            upscalingFactors: upscales,
            mseBeforeEWU: mseBefore,
            mseAfterEWU: mseAfter
        )
    }

    public static func exciseExperts(
        in model: Module,
        excisedIndices: [Int],
        topK: Int,
        scaleRule: TrainedScaleRuleMode = .preserveRenorm,
        ewuDownProjections: [String: MLXArray]? = nil
    ) throws(HardExcisionError) -> HardExcisionCompactionReport {
        let beforeFootprint = collectParameterFootprint(in: model)
        let switchPaths = collectSwitchLinearPaths(in: model)
        guard let firstPath = switchPaths.first,
              let firstSwitch = resolveModule(at: firstPath, in: model) as? SwitchLinear
        else {
            throw .evaluationFailed(details: "no SwitchLinear MoE layers found in model")
        }
        let firstWeight = try switchWeightAndBias(of: firstSwitch).weight
        let totalExperts = firstWeight.dim(0)
        let manifest = try HardExcisionConfigManifest(
            originalNumExperts: totalExperts,
            numExpertsPerToken: topK,
            excisedExpertIndices: excisedIndices,
            scaleRule: scaleRule
        )
        let (compactedBlocks, appliedEWU) = try compactAllMoELayers(
            in: model,
            switchPaths: switchPaths,
            totalExperts: totalExperts,
            retainedIndices: manifest.retainedExpertIndices,
            ewuDownProjections: ewuDownProjections
        )
        try settleCompactedModel(model)
        let afterFootprint = collectParameterFootprint(in: model)
        return HardExcisionCompactionReport(
            manifest: manifest,
            layersCompacted: compactedBlocks,
            before: beforeFootprint,
            after: afterFootprint,
            ewuApplied: appliedEWU
        )
    }

    public static func collectParameterFootprint(in model: Module) -> ParameterFootprint {
        var totalParams = 0
        var totalBytes: Int64 = 0
        for (_, array) in model.parameters().flattened() {
            totalParams += array.size
            totalBytes += Int64(array.nbytes)
        }
        return ParameterFootprint(parameters: totalParams, bytes: totalBytes)
    }

    public static func validateFinite(_ array: MLXArray, name: String) throws(HardExcisionError) {
        guard array.size > 0 else {
            throw .shapeMismatch(expected: "non-empty tensor \(name)", actual: "\(array.shape)")
        }
        let allFinite: Bool
        if array.dtype == .float64 {
            allFinite = Device.withDefaultDevice(.cpu) {
                let check = MLX.all(MLX.isFinite(array))
                eval(check)
                return check.item(Bool.self)
            }
        } else {
            let check = MLX.all(MLX.isFinite(array))
            eval(check)
            allFinite = check.item(Bool.self)
        }
        guard allFinite else {
            throw .nonFiniteTensor(name: name)
        }
    }
}
