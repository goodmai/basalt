import BasaltCore
import Foundation
import MLX

public enum ComplexMPNNMLX {
    public static func messagePass(
        nodeFeatures: MLXArray,
        edges: [ComplexEdge],
        weight: MLXArray,
        bias: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard nodeFeatures.ndim == 2, nodeFeatures.dim(0) > 0, nodeFeatures.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "complex-mpnn: nodeFeatures must be non-empty 2D [N, inDim]")
        }
        let nodeCount = nodeFeatures.dim(0)
        let inDim = nodeFeatures.dim(1)
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) == inDim else {
            throw .invalidRequestStructure(details: "complex-mpnn: weight must be 2D [outDim, \(inDim)]")
        }
        let outDim = weight.dim(0)
        let bias32 = try validateBias(bias, outDim: outDim)
        try ComplexMPNNCore.validateEdgeIndices(edges, nodeCount: nodeCount)
        let features32 = nodeFeatures.asType(.float32)
        let weight32 = weight.asType(.float32)
        try verifyFinite(features32, label: "complex-mpnn nodeFeatures")
        try verifyFinite(weight32, label: "complex-mpnn weight")
        let aggregated = aggregateMessages(features32: features32, edges: edges, nodeCount: nodeCount, inDim: inDim)
        var output = MLX.matmul(aggregated, weight32.T)
        if let bias32 {
            output = output + bias32
        }
        try verifyFinite(output, label: "complex-mpnn output")
        return output
    }

    private static func validateBias(_ bias: MLXArray?, outDim: Int) throws(BasaltError) -> MLXArray? {
        guard let bias else { return nil }
        guard bias.ndim == 1, bias.dim(0) == outDim else {
            throw .invalidRequestStructure(details: "complex-mpnn: bias must be 1D [\(outDim)]")
        }
        let b32 = bias.asType(.float32)
        try verifyFinite(b32, label: "complex-mpnn bias")
        return b32
    }

    private static func aggregateMessages(
        features32: MLXArray,
        edges: [ComplexEdge],
        nodeCount: Int,
        inDim: Int
    ) -> MLXArray {
        guard !edges.isEmpty else {
            return MLXArray.zeros([nodeCount, inDim], dtype: .float32)
        }
        var srcIDs: [Int32] = []
        var dstIDs: [Int32] = []
        var distWeights: [Float] = []
        srcIDs.reserveCapacity(edges.count)
        dstIDs.reserveCapacity(edges.count)
        distWeights.reserveCapacity(edges.count)
        for edge in edges {
            srcIDs.append(Int32(edge.source))
            dstIDs.append(Int32(edge.target))
            distWeights.append(Float(1.0 / (1.0 + edge.distance)))
        }
        let srcIdx = MLXArray(srcIDs)
        let dstIdx = MLXArray(dstIDs)
        let weightCol = MLXArray(distWeights, [edges.count, 1])
        let messages = features32.take(srcIdx, axis: 0) * weightCol
        let summed = MLXArray.zeros([nodeCount, inDim], dtype: .float32).at[dstIdx].add(messages)
        let ones = MLXArray.ones([edges.count], dtype: .float32)
        let counts = MLXArray.zeros([nodeCount], dtype: .float32).at[dstIdx].add(ones)
        let safeCounts = MLX.maximum(counts, MLXArray(Float(1.0), dtype: .float32)).expandedDimensions(axis: 1)
        return summed / safeCounts
    }
}

public enum FieldForgeMLX {
    public static func flowStep(
        positions: MLXArray,
        velocities: MLXArray,
        dt: Float,
        lattice: Lattice3x3
    ) throws(BasaltError) -> MLXArray {
        _ = try FieldForgeCore.latticeVolume(lattice)
        guard dt.isFinite, dt >= 0.0 else {
            throw .invalidRequestStructure(details: "field-forge: dt must be finite and non-negative")
        }
        guard positions.ndim == 2, positions.dim(0) > 0, positions.dim(1) == 3, velocities.shape == positions.shape else {
            throw .invalidRequestStructure(details: "field-forge: positions and velocities must share non-empty [N, 3] shape")
        }
        let p32 = positions.asType(.float32)
        let v32 = velocities.asType(.float32)
        try verifyFinite(p32, label: "field-forge positions")
        try verifyFinite(v32, label: "field-forge velocities")
        let next = p32 + dt * v32
        try verifyFinite(next, label: "field-forge stepped positions")
        let shifted = next - MLX.floor(next)
        let zero = MLXArray(Float(0.0), dtype: .float32)
        return MLX.where((shifted .>= Float(1.0)) .|| (shifted .<= Float(0.0)), zero, shifted)
    }
}

public enum SARPMLX {
    public static func differentiableAmortizedLoss(
        policyLogProbs: MLXArray,
        searchScores: MLXArray,
        config: SARPConfig = .standard
    ) -> MLXArray {
        let lp32 = policyLogProbs.asType(.float32)
        let scores = stopGradient(searchScores.asType(.float32))
        let count = scores.size
        let zero = MLXArray(Float(0.0), dtype: .float32)
        let one = MLXArray(Float(1.0), dtype: .float32)
        let normAdv: MLXArray
        if count <= 1 {
            normAdv = MLXArray.zeros(scores.shape, dtype: .float32)
        } else {
            let ref = Float(0.5) * MLX.min(scores) + Float(0.5) * MLX.max(scores)
            let meanScore = ref + MLX.mean(scores - ref)
            let centered = scores - meanScore
            let maxDev = MLX.max(MLX.abs(centered))
            let safeMaxDev = MLX.where(maxDev .> Float(0.0), maxDev, one)
            let scaled = centered / safeMaxDev
            let std = maxDev * MLX.sqrt(MLX.mean(scaled * scaled))
            let active = (maxDev .> Float(0.0)) .&& (std .>= Float(config.stdFloor))
            let safeStd = MLX.where(active, std, one)
            normAdv = stopGradient(MLX.where(active, centered / safeStd, zero))
        }
        let pgLoss = MLX.mean(-lp32 * normAdv)
        if config.entropyWeight > 0.0 {
            return pgLoss + Float(config.entropyWeight) * MLX.mean(lp32)
        }
        return pgLoss
    }

    public static func amortizedLoss(
        policyLogProbs: MLXArray,
        searchScores: MLXArray,
        config: SARPConfig = .standard
    ) throws(BasaltError) -> (loss: MLXArray, collapsedVariance: Bool) {
        guard policyLogProbs.ndim == 1, policyLogProbs.dim(0) > 0, searchScores.shape == policyLogProbs.shape else {
            throw .invalidRequestStructure(details: "sarp: policyLogProbs and searchScores must share non-empty 1D shape")
        }
        let lp32 = policyLogProbs.asType(.float32)
        let scores32 = searchScores.asType(.float32)
        try verifyFinite(lp32, label: "sarp policyLogProbs")
        try verifyFinite(scores32, label: "sarp searchScores")
        let hostScores = Stream.withNewDefaultStream(device: .cpu) {
            let f64 = searchScores.asType(.float64, stream: .cpu)
            eval(f64)
            return f64.asArray(Double.self)
        }
        let norm = try SARPCore.normalizeAdvantages(searchScores: hostScores, stdFloor: config.stdFloor)
        var advFloats: [Float] = []
        advFloats.reserveCapacity(norm.normalized.count)
        for value in norm.normalized {
            let f = Float(value)
            guard f.isFinite else {
                throw .invalidRequestStructure(details: "sarp: normalized advantage overflows float32")
            }
            advFloats.append(f)
        }
        let normAdv = stopGradient(MLXArray(advFloats, [advFloats.count]))
        var loss = MLX.mean(-lp32 * normAdv)
        if config.entropyWeight > 0.0 {
            loss = loss + Float(config.entropyWeight) * MLX.mean(lp32)
        }
        return (loss, norm.collapsedVariance)
    }
}

private func verifyFinite(_ tensor: MLXArray, label: String) throws(BasaltError) {
    let finite = MLX.all(MLX.isFinite(tensor))
    eval(finite)
    guard finite.item(Bool.self) else {
        throw .invalidRequestStructure(details: "\(label) contains non-finite values")
    }
}
