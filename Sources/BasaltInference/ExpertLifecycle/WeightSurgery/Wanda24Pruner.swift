import BasaltCore
import Foundation
import MLX

public struct Wanda24Metadata: Sendable, Codable, Equatable {
    public let rows: Int
    public let cols: Int
    public let blocksPerRow: Int
    public let packedPairIndices: [UInt8]

    public var densityRatio: Float { 0.5 }
    public var prunedFraction: Float { 0.5 }

    public init(rows: Int, cols: Int, blocksPerRow: Int, packedPairIndices: [UInt8]) {
        self.rows = rows
        self.cols = cols
        self.blocksPerRow = blocksPerRow
        self.packedPairIndices = packedPairIndices
    }

    public func decodeBlockIndices(row: Int, block: Int) -> (Int, Int) {
        let linearBlock = row * blocksPerRow + block
        let byte = packedPairIndices[linearBlock >> 1]
        let nibble = (linearBlock & 1) == 0 ? (byte & 0x0F) : ((byte >> 4) & 0x0F)
        let first = Int(nibble & 0x03)
        let second = Int((nibble >> 2) & 0x03)
        return (first, second)
    }
}

public struct Wanda24PruneResult {
    public let prunedWeight: MLXArray
    public let mask: MLXArray
    public let compactedValues: MLXArray
    public let metadata: Wanda24Metadata

    public init(
        prunedWeight: MLXArray,
        mask: MLXArray,
        compactedValues: MLXArray,
        metadata: Wanda24Metadata
    ) {
        self.prunedWeight = prunedWeight
        self.mask = mask
        self.compactedValues = compactedValues
        self.metadata = metadata
    }

    public func expandToDense() -> MLXArray {
        let compactFloat = compactedValues.asType(.float32)
        eval(compactFloat)
        let compactHost = compactFloat.asArray(Float.self)
        let rows = metadata.rows
        let cols = metadata.cols
        let blocksPerRow = metadata.blocksPerRow
        var dense = [Float](repeating: 0, count: rows * cols)
        for row in 0 ..< rows {
            for block in 0 ..< blocksPerRow {
                let (i0, i1) = metadata.decodeBlockIndices(row: row, block: block)
                let compactBase = (row * blocksPerRow + block) * 2
                let denseBase = row * cols + block * 4
                dense[denseBase + i0] = compactHost[compactBase]
                dense[denseBase + i1] = compactHost[compactBase + 1]
            }
        }
        return MLXArray(dense, [rows, cols]).asType(prunedWeight.dtype)
    }
}

public struct Wanda24QuantSpec: Sendable, Equatable {
    public var groupSize: Int
    public var bits: Int
    public var mode: QuantizationMode

    public init(groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
    }
}

public struct Wanda24QuantizedParityResult {
    public let prunedResult: Wanda24PruneResult
    public let requantizedWeight: MLXArray
    public let requantizedScales: MLXArray
    public let requantizedBiases: MLXArray?
    public let requantizedGlobalScale: MLXArray?
    public let dequantizedPrunedWeight: MLXArray
    public let denseVsDequantMaxAbsError: Float
    public let denseVsDequantRelativeFrobeniusError: Float
}

public enum Wanda24Pruner {
    public static func pruneDense(
        weight: MLXArray,
        activations: MLXArray
    ) throws(WeightSurgeryError) -> Wanda24PruneResult {
        guard weight.ndim == 2 else {
            throw .invalidMatrixShape(rows: weight.ndim > 0 ? weight.dim(0) : 0, cols: 0)
        }
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        guard rows > 0, cols > 0 else {
            throw .invalidMatrixShape(rows: rows, cols: cols)
        }
        guard cols % 4 == 0 else {
            throw .columnsNotDivisibleByFour(cols: cols)
        }
        guard activations.ndim == 2, activations.dim(0) > 0, activations.dim(1) == cols else {
            throw .activationDimensionMismatch(
                expected: cols,
                actual: activations.ndim == 2 ? activations.dim(1) : 0
            )
        }

        let wFloat = weight.asType(.float32)
        let xFloat = activations.asType(.float32)
        let colNorms = MLX.sqrt(MLX.sum(MLX.square(xFloat), axis: 0))
        let scores = MLX.abs(wFloat) * colNorms.reshaped([1, cols])
        eval(wFloat, scores)

        let weightHost = wFloat.asArray(Float.self)
        let scoreHost = scores.asArray(Float.self)
        let built = buildMaskAndCompaction(
            weightHost: weightHost,
            scoreHost: scoreHost,
            rows: rows,
            cols: cols
        )

        let maskArray = MLXArray(built.maskHost, [rows, cols])
        let prunedWeight = MLX.where(maskArray, weight, MLXArray(0, dtype: weight.dtype))
        let compactedValues = MLXArray(built.compactHost, [rows, cols / 2]).asType(weight.dtype)
        eval(prunedWeight, maskArray, compactedValues)

        return Wanda24PruneResult(
            prunedWeight: prunedWeight,
            mask: maskArray,
            compactedValues: compactedValues,
            metadata: built.metadata
        )
    }

    public static func pruneQuantized(
        packedWeight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        globalScale: MLXArray? = nil,
        spec: Wanda24QuantSpec,
        activations: MLXArray
    ) throws(WeightSurgeryError) -> Wanda24QuantizedParityResult {
        try validateQuantSpec(spec)
        let deqInput = MLX.dequantized(
            packedWeight,
            scales: scales,
            biases: biases,
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: spec.mode,
            globalScale: globalScale,
            dtype: .float32
        )
        let pruned = try pruneDense(weight: deqInput, activations: activations)
        let requant = requantizeAndDequantize(weight: pruned.prunedWeight, spec: spec)
        let diff = pruned.prunedWeight.asType(.float32) - requant.dequantized
        let maxAbs = MLX.max(MLX.abs(diff))
        let diffFrob = MLX.sqrt(MLX.sum(MLX.square(diff)))
        let baseFrob = MLX.maximum(MLX.sqrt(MLX.sum(MLX.square(pruned.prunedWeight.asType(.float32)))), Float(1e-12))
        let relFrob = diffFrob / baseFrob
        eval(requant.weight, requant.scales, requant.dequantized, maxAbs, relFrob)
        if let rqBiases = requant.biases { eval(rqBiases) }
        if let rqGlobal = requant.globalScale { eval(rqGlobal) }
        return Wanda24QuantizedParityResult(
            prunedResult: pruned,
            requantizedWeight: requant.weight,
            requantizedScales: requant.scales,
            requantizedBiases: requant.biases,
            requantizedGlobalScale: requant.globalScale,
            dequantizedPrunedWeight: requant.dequantized,
            denseVsDequantMaxAbsError: maxAbs.item(Float.self),
            denseVsDequantRelativeFrobeniusError: relFrob.item(Float.self)
        )
    }

}

extension Wanda24Pruner {
    private struct RequantizedOutput {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let globalScale: MLXArray?
        let dequantized: MLXArray
    }

    private static func requantizeAndDequantize(
        weight: MLXArray,
        spec: Wanda24QuantSpec
    ) -> RequantizedOutput {
        let qInputDType: DType = spec.mode == .affine ? .float32 : .bfloat16
        let rqWeight: MLXArray
        let rqScales: MLXArray
        let rqBiases: MLXArray?
        let rqGlobal: MLXArray?
        if spec.mode == .nvfp4 {
            let (wq, sc, gs) = WeightConverter.quantizedNVFP4(weight.asType(qInputDType))
            rqWeight = wq
            rqScales = sc
            rqBiases = nil
            rqGlobal = gs
        } else {
            let (wq, sc, bi) = MLX.quantized(
                weight.asType(qInputDType),
                groupSize: spec.groupSize,
                bits: spec.bits,
                mode: spec.mode,
                globalScale: nil
            )
            rqWeight = wq
            rqScales = sc
            rqBiases = bi
            rqGlobal = nil
        }
        let deq = MLX.dequantized(
            rqWeight,
            scales: rqScales,
            biases: rqBiases,
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: spec.mode,
            globalScale: rqGlobal,
            dtype: .float32
        )
        return RequantizedOutput(
            weight: rqWeight,
            scales: rqScales,
            biases: rqBiases,
            globalScale: rqGlobal,
            dequantized: deq
        )
    }

    private static func validateQuantSpec(_ spec: Wanda24QuantSpec) throws(WeightSurgeryError) {
        switch spec.mode {
        case .affine:
            guard [2, 3, 4, 6, 8].contains(spec.bits), [32, 64, 128].contains(spec.groupSize) else {
                throw .invalidQuantizationSpec(bits: spec.bits, groupSize: spec.groupSize)
            }
        case .mxfp4:
            guard spec.bits == 4, spec.groupSize == 32 else {
                throw .invalidQuantizationSpec(bits: spec.bits, groupSize: spec.groupSize)
            }
        case .nvfp4:
            guard spec.bits == 4, spec.groupSize == 16 else {
                throw .invalidQuantizationSpec(bits: spec.bits, groupSize: spec.groupSize)
            }
        case .mxfp8:
            guard spec.bits == 8, spec.groupSize == 32 else {
                throw .invalidQuantizationSpec(bits: spec.bits, groupSize: spec.groupSize)
            }
        }
    }

    private static func buildMaskAndCompaction(
        weightHost: [Float],
        scoreHost: [Float],
        rows: Int,
        cols: Int
    ) -> (maskHost: [Bool], compactHost: [Float], metadata: Wanda24Metadata) {
        let blocksPerRow = cols / 4
        let totalBlocks = rows * blocksPerRow
        var maskHost = [Bool](repeating: false, count: rows * cols)
        var compactHost = [Float](repeating: 0, count: totalBlocks * 2)
        var packed = [UInt8](repeating: 0, count: (totalBlocks + 1) / 2)

        for row in 0 ..< rows {
            for block in 0 ..< blocksPerRow {
                let base = row * cols + block * 4
                let (i0, i1) = topTwoIndicesInBlock(scoreHost: scoreHost, base: base)
                maskHost[base + i0] = true
                maskHost[base + i1] = true
                let linearBlock = row * blocksPerRow + block
                compactHost[linearBlock * 2] = weightHost[base + i0]
                compactHost[linearBlock * 2 + 1] = weightHost[base + i1]
                let nibble = UInt8((i0 & 0x03) | ((i1 & 0x03) << 2))
                if (linearBlock & 1) == 0 {
                    packed[linearBlock >> 1] |= nibble
                } else {
                    packed[linearBlock >> 1] |= (nibble << 4)
                }
            }
        }
        let metadata = Wanda24Metadata(
            rows: rows,
            cols: cols,
            blocksPerRow: blocksPerRow,
            packedPairIndices: packed
        )
        return (maskHost, compactHost, metadata)
    }

    private static func topTwoIndicesInBlock(scoreHost: [Float], base: Int) -> (Int, Int) {
        var bestIdx = 0
        var bestVal = sanitizeScore(scoreHost[base])
        var secondIdx = 1
        var secondVal = sanitizeScore(scoreHost[base + 1])
        if secondVal > bestVal {
            swap(&bestIdx, &secondIdx)
            swap(&bestVal, &secondVal)
        }
        for offset in 2 ..< 4 {
            let val = sanitizeScore(scoreHost[base + offset])
            if val > bestVal {
                secondIdx = bestIdx
                secondVal = bestVal
                bestIdx = offset
                bestVal = val
            } else if val > secondVal {
                secondIdx = offset
                secondVal = val
            }
        }
        return bestIdx < secondIdx ? (bestIdx, secondIdx) : (secondIdx, bestIdx)
    }

    private static func sanitizeScore(_ value: Float) -> Float {
        value.isFinite ? value : -Float.infinity
    }
}
