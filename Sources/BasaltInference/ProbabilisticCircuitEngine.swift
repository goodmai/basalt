import BasaltCore
import Foundation
import MLX

public struct CircuitBatchOutput: Sendable, Codable, Equatable {
    public var logPartitionFunction: Float
    public var logUnnormalized: [Float]
    public var logMarginals: [Float]

    public init(logPartitionFunction: Float, logUnnormalized: [Float], logMarginals: [Float]) {
        self.logPartitionFunction = logPartitionFunction
        self.logUnnormalized = logUnnormalized
        self.logMarginals = logMarginals
    }
}

public enum ProbabilisticCircuitEngine {
    public static func evaluateBatch(
        _ circuit: ValidatedProbabilisticCircuit,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue] = [:]
    ) throws(BasaltError) -> CircuitBatchOutput {
        guard !evidenceBatch.isEmpty else {
            throw .invalidRequestStructure(details: "circuit: evidenceBatch must not be empty")
        }
        var severed: Set<Int> = []
        if !interventions.isEmpty {
            guard let causal = circuit.causal else {
                throw .invalidRequestStructure(details: "circuit: interventions require a causal overlay")
            }
            try ProbabilisticCircuitEvaluator.validateAssignmentMap(interventions, against: circuit.variableDomains, label: "interventions")
            for variable in interventions.keys {
                if let indices = causal.mechanismNodeIndices[variable] {
                    severed.formUnion(indices)
                }
            }
        }
        for row in evidenceBatch {
            try ProbabilisticCircuitEvaluator.validateAssignmentMap(row, against: circuit.variableDomains, label: "evidence")
        }
        let batchRoot = buildBatchGraph(
            circuit, evidenceBatch: evidenceBatch, interventions: interventions, severed: severed
        )
        let logZRoot = buildBatchGraph(
            circuit, evidenceBatch: [[:]], interventions: interventions, severed: severed
        )
        eval(batchRoot, logZRoot)
        let logZ = logZRoot.asArray(Float.self)[0]
        let unnorm = batchRoot.asArray(Float.self)
        let marginals = unnorm.map { $0 == -.infinity ? -.infinity : ($0 - logZ) }
        return CircuitBatchOutput(logPartitionFunction: logZ, logUnnormalized: unnorm, logMarginals: marginals)
    }

    private static func buildBatchGraph(
        _ circuit: ValidatedProbabilisticCircuit,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue],
        severed: Set<Int>
    ) -> MLXArray {
        let batchSize = evidenceBatch.count
        var nodeArrays: [MLXArray] = []
        nodeArrays.reserveCapacity(circuit.nodes.count)
        for idx in 0..<circuit.nodes.count {
            let node = circuit.nodes[idx]
            let isSevered = severed.contains(idx)
            let arr = evaluateNodeMLX(
                node, isSevered: isSevered, batchSize: batchSize,
                nodeArrays: nodeArrays, evidenceBatch: evidenceBatch, interventions: interventions
            )
            nodeArrays.append(arr)
        }
        return nodeArrays[circuit.rootIndex]
    }

    private static func evaluateNodeMLX(
        _ node: ValidatedCircuitNode,
        isSevered: Bool,
        batchSize: Int,
        nodeArrays: [MLXArray],
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue]
    ) -> MLXArray {
        switch node.kind {
        case .categoricalLeaf(let variable, let logProbs):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                if case .discrete(let k) = val { return Float(logProbs[k]) }
                return -.infinity
            }
        case .gaussianLeaf(let variable, let mean, let variance):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                Float(ProbabilisticCircuitEvaluator.gaussianLogDensity(
                    x: ProbabilisticCircuitEvaluator.continuousValue(val), mean: mean, variance: variance
                ))
            }
        case .geometricLeaf(let variable, let p):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                if case .discrete(let k) = val {
                    return Float(ProbabilisticCircuitEvaluator.geometricLogProbability(k: k, p: p))
                }
                return -.infinity
            }
        case .product(let children):
            var acc = nodeArrays[children[0]]
            for i in 1..<children.count { acc = acc + nodeArrays[children[i]] }
            return acc
        case .sum(let children, let logWeights):
            let stacked = MLX.stacked(children.map { nodeArrays[$0] }, axis: 1)
            if isSevered { return safeLogSumExp(stacked) }
            let w = MLXArray(logWeights.map(Float.init), [1, children.count])
            return safeLogSumExp(stacked + w)
        case .monarchSum(let monarch):
            let stacked = MLX.stacked(monarch.children.map { nodeArrays[$0] }, axis: 1)
            if isSevered { return safeLogSumExp(stacked) }
            return evaluateMonarchMLX(monarch, childMat: stacked, batchSize: batchSize)
        }
    }

    private static func leafArray(
        variable: CircuitVariableID,
        isSevered: Bool,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue],
        score: (CircuitValue) -> Float
    ) -> MLXArray {
        var vals: [Float] = []
        vals.reserveCapacity(evidenceBatch.count)
        let forced = interventions[variable]
        for row in evidenceBatch {
            let observed = row[variable]
            if isSevered, let forced {
                vals.append((observed != nil && observed != forced) ? -.infinity : 0.0)
            } else if let forced {
                vals.append((observed != nil && observed != forced) ? -.infinity : score(forced))
            } else if let observed {
                vals.append(score(observed))
            } else {
                vals.append(0.0)
            }
        }
        return MLXArray(vals, [evidenceBatch.count])
    }

    private static func safeLogSumExp(_ matrix: MLXArray) -> MLXArray {
        let negInf = MLXArray(-Float.infinity)
        let zero = MLXArray(Float(0.0))
        let tiny = MLXArray(Float.leastNormalMagnitude)
        let rowMax = MLX.max(matrix, axis: -1, keepDims: true)
        let finiteMax = MLX.where(rowMax .== negInf, zero, rowMax)
        let expSum = MLX.sum(MLX.exp(matrix - finiteMax), axis: -1)
        let computed = finiteMax.squeezed(axis: -1) + MLX.log(MLX.maximum(expSum, tiny))
        return MLX.where(expSum .> zero, computed, negInf)
    }

    private static func evaluateMonarchMLX(
        _ monarch: ValidatedMonarchSum,
        childMat: MLXArray,
        batchSize: Int
    ) -> MLXArray {
        let b1 = monarch.blockDim1
        let b2 = monarch.blockDim2
        let negInf = MLXArray(-Float.infinity)
        let zero = MLXArray(Float(0.0))
        let tiny = MLXArray(Float.leastNormalMagnitude)
        let rowMax = MLX.max(childMat, axis: -1, keepDims: true)
        let finiteMax = MLX.where(rowMax .== negInf, zero, rowMax)
        let expVals = MLX.exp(childMat - finiteMax).reshaped([batchSize, b2, b1, 1])
        let right = MLXArray(monarch.rightBlocks.map(Float.init), [1, b2, b1, b1])
        let stage1 = MLX.matmul(right, expVals).squeezed(axis: -1).transposed(0, 2, 1)
        let left = MLXArray(monarch.leftBlocks.map(Float.init), [1, b1, b2, b2])
        let stage2 = MLX.matmul(left, stage1.reshaped([batchSize, b1, b2, 1])).squeezed(axis: -1)
        let alpha = MLXArray(monarch.outputWeights.map(Float.init), [1, b1, b2])
        let sumVal = MLX.sum(stage2 * alpha, axes: [1, 2])
        let computed = finiteMax.squeezed(axis: -1) + MLX.log(MLX.maximum(sumVal, tiny)) - MLXArray(Float(monarch.logTotalWeight))
        return MLX.where(sumVal .> zero, computed, negInf)
    }
}
