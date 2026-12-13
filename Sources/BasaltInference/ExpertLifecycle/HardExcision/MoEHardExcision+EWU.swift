import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MoEHardExcision {
    static func validateMoECalibrationShapes(
        inputs: MLXArray,
        routerLogits: MLXArray,
        weights: MoELayerWeights
    ) throws(HardExcisionError) {
        try validateFinite(inputs, name: "inputs")
        try validateFinite(routerLogits, name: "routerLogits")
        try validateFinite(weights.gate, name: "gateWeights")
        try validateFinite(weights.up, name: "upWeights")
        try validateFinite(weights.down, name: "downWeights")
        guard inputs.ndim == 2, routerLogits.ndim == 2,
              weights.gate.ndim == 3, weights.up.ndim == 3, weights.down.ndim == 3,
              inputs.dim(0) == routerLogits.dim(0),
              routerLogits.dim(1) == weights.gate.dim(0),
              weights.gate.shape == weights.up.shape,
              weights.down.dim(0) == weights.gate.dim(0),
              weights.down.dim(1) == inputs.dim(1),
              weights.down.dim(2) == weights.gate.dim(1)
        else {
            throw .shapeMismatch(
                expected: "inputs [M,D], logits [M,E], gate/up [E,H,D], down [E,D,H]",
                actual: "inputs=\(inputs.shape), logits=\(routerLogits.shape), down=\(weights.down.shape)"
            )
        }
    }

    static func computeSwiGLUHiddens(inputs: MLXArray, gate: MLXArray, up: MLXArray) -> MLXArray {
        let experts = gate.dim(0)
        let slices = (0 ..< experts).map { e -> MLXArray in
            let g = MLX.matmul(inputs, gate[e].T)
            let u = MLX.matmul(inputs, up[e].T)
            return MLXNN.silu(g) * u
        }
        return MLX.stacked(slices, axis: 1)
    }

    static func computeExpertOutputs(hiddens: MLXArray, down: MLXArray) -> MLXArray {
        let experts = down.dim(0)
        let slices = (0 ..< experts).map { e -> MLXArray in
            MLX.matmul(hiddens[0..., e, 0...], down[e].T)
        }
        return MLX.stacked(slices, axis: 1)
    }

    static func buildCalibrationMatrices(
        routerLogits: MLXArray,
        expertOutputs: MLXArray,
        topK: Int,
        scaleRule: TrainedScaleRuleMode
    ) throws(HardExcisionError) -> (gates: [[Double]], norms: [[Double]]) {
        let tokens = routerLogits.dim(0)
        let experts = routerLogits.dim(1)
        let logitsF32 = routerLogits.asType(.float32)
        let normsF32 = MLX.sqrt(MLX.sum(expertOutputs * expertOutputs, axis: -1))
        eval(logitsF32, normsF32)
        let logitVals = logitsF32.asArray(Float.self)
        let normVals = normsF32.asArray(Float.self)
        let allIndices = Array(0 ..< experts)
        var gateMatrix: [[Double]] = []
        var normMatrix: [[Double]] = []
        gateMatrix.reserveCapacity(tokens)
        normMatrix.reserveCapacity(tokens)
        for t in 0 ..< tokens {
            let off = t * experts
            let rowLogits = (0 ..< experts).map { Double(logitVals[off + $0]) }
            let rerouted = try HardExcisionSelectionPlanner.rerouteScores(
                logits: rowLogits, retainedIndices: allIndices, topK: topK, scaleRule: scaleRule
            )
            var active = Array(repeating: 0.0, count: experts)
            for (pos, globalIdx) in rerouted.globalIndices.enumerated() {
                active[globalIdx] = rerouted.weights[pos]
            }
            gateMatrix.append(active)
            normMatrix.append((0 ..< experts).map { Double(normVals[off + $0]) })
        }
        return (gateMatrix, normMatrix)
    }

    static func buildRetainedGateMatrix(
        routerLogits: MLXArray,
        retainedIndices: [Int],
        topK: Int,
        scaleRule: TrainedScaleRuleMode
    ) throws(HardExcisionError) -> [[Double]] {
        let tokens = routerLogits.dim(0)
        let experts = routerLogits.dim(1)
        let logitsF32 = routerLogits.asType(.float32)
        eval(logitsF32)
        let logitVals = logitsF32.asArray(Float.self)
        var result: [[Double]] = []
        result.reserveCapacity(tokens)
        for t in 0 ..< tokens {
            let off = t * experts
            let rowLogits = (0 ..< experts).map { Double(logitVals[off + $0]) }
            let rerouted = try HardExcisionSelectionPlanner.rerouteScores(
                logits: rowLogits, retainedIndices: retainedIndices, topK: topK, scaleRule: scaleRule
            )
            var row = Array(repeating: 0.0, count: retainedIndices.count)
            for (pos, localIdx) in rerouted.localIndices.enumerated() {
                row[localIdx] = rerouted.weights[pos]
            }
            result.append(row)
        }
        return result
    }
}

extension MoEHardExcision {
    static func combineOutputs(outputs: MLXArray, gateMatrix: [[Double]]) -> MLXArray {
        let flat = gateMatrix.flatMap { $0.map(Float.init) }
        let gates = MLXArray(flat, [gateMatrix.count, gateMatrix[0].count, 1])
        return MLX.sum(outputs * gates, axis: 1)
    }

    static func runEWUCoordinateSolve(
        targetOutput: MLXArray,
        retainedHiddens: MLXArray,
        retainedDown: MLXArray,
        gateMatrix: [[Double]],
        config: OptEPEWUConfig
    ) -> (MLXArray, [Double]) {
        let tokens = targetOutput.dim(0)
        let retainedCount = retainedDown.dim(0)
        let hiddenDim = retainedDown.dim(2)
        let flatGates = gateMatrix.flatMap { $0.map(Float.init) }
        let gatesArr = MLXArray(flatGates, [tokens, retainedCount, 1])
        var expertDowns = (0 ..< retainedCount).map { retainedDown[$0] }
        let ridge = max(config.ewu.ridgeLambda, 1e-6) * 2.0 * Float(tokens)
        let eye = MLXArray.eye(hiddenDim, dtype: .float32) * ridge
        let passes = max(1, config.ewu.passes)
        for _ in 0 ..< passes {
            for e in 0 ..< retainedCount {
                let weightedH = retainedHiddens[0..., e, 0...] * gatesArr[0..., e, 0...]
                let currentOut = combineOutputs(
                    outputs: computeExpertOutputs(hiddens: retainedHiddens, down: MLX.stacked(expertDowns, axis: 0)),
                    gateMatrix: gateMatrix
                )
                let residual = targetOutput - currentOut
                let gram = MLX.matmul(weightedH.T, weightedH) + eye
                let rhs = MLX.matmul(weightedH.T, residual)
                let deltaT = MLXLinalg.solve(gram, rhs, stream: .cpu)
                expertDowns[e] = expertDowns[e] + deltaT.T
            }
        }
        var upscales: [Double] = []
        upscales.reserveCapacity(retainedCount)
        for e in 0 ..< retainedCount {
            let origNorm = MLX.sqrt(MLX.sum(retainedDown[e] * retainedDown[e]))
            let newNorm = MLX.sqrt(MLX.sum(expertDowns[e] * expertDowns[e]))
            eval(origNorm, newNorm)
            let denom = max(Double(origNorm.item(Float.self)), 1e-12)
            upscales.append(Double(newNorm.item(Float.self)) / denom)
        }
        return (MLX.stacked(expertDowns, axis: 0), upscales)
    }

    static func meanSquaredError(_ lhs: MLXArray, _ rhs: MLXArray) -> Double {
        let diff = lhs - rhs
        let mse = MLX.mean(diff * diff)
        eval(mse)
        return Double(mse.item(Float.self))
    }
}
