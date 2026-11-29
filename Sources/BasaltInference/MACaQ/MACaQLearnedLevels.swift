import BasaltCore
import Foundation
import MLX

extension LearnedLevelsMetal {
    public static func fitLevels(
        _ weight: MLXArray,
        groupSize: Int = 64,
        maxSamples: Int = 65_536,
        seed: UInt64 = 0
    ) -> MLXArray {
        let groups = weight.asType(.float32).reshaped(-1, groupSize)
        let gMin = groups.min(axis: -1, keepDims: true)
        let gMax = groups.max(axis: -1, keepDims: true)
        let halfSpan = maximum((gMax - gMin) * Float(0.5), MLXArray(Float(1e-6)))
        let mid = (gMax + gMin) * Float(0.5)
        let flat = ((groups - mid) / halfSpan).reshaped(-1)
        let total = flat.dim(0)
        guard total >= levelCount else {
            return uniformLevels()
        }
        let samples: MLXArray
        if total > maxSamples {
            var rng = SplitMix64(seed: seed)
            let picks = EMeansCore.sampleUniqueIndices(count: total, k: maxSamples, rng: &rng)
            samples = flat.take(MLXArray(picks), axis: 0).reshaped(maxSamples, 1)
        } else {
            samples = flat.reshaped(total, 1)
        }
        eval(samples)
        var config = EMeansConfig(clusters: levelCount, epochs: 2.5, finalizer: .lastEpochMean, seed: seed)
        config.revivalInterval = 0
        guard let result = try? EMeans.fit(samples, config: config) else {
            return uniformLevels()
        }
        let values = result.centroids.reshaped(levelCount).asArray(Float.self).sorted()
        guard values.count == levelCount, values.allSatisfy(\.isFinite), (values.last! - values.first!) > 1e-5 else {
            return uniformLevels()
        }
        return MLXArray(values).asType(.bfloat16)
    }

    package static func quantizeWithFlipRefine(
        frame: (weight: MLXArray, hessian: MLXArray),
        groupSize: Int,
        maxIters: Int,
        seed: UInt64 = 0
    ) -> (packed: MACaQPackedWeights, res: MACaQFlipResult) {
        let levels = fitLevels(frame.weight, groupSize: groupSize, seed: seed)
        let q = quantized(frame.weight, levels: levels, groupSize: groupSize)
        let scaleElem = repeated(q.scales.asType(.float32), count: groupSize, axis: -1)
        let biasElem = q.biases.map { repeated($0.asType(.float32), count: groupSize, axis: -1) }
        let shifts = MLXArray((0 ..< 8).map { UInt32(4 * $0) }).reshaped(1, 1, 8)
        let initCodes = ((q.codes.expandedDimensions(axis: -1) >> shifts) & UInt32(15))
            .reshaped(frame.weight.shape)
            .asType(.int32)
        var grid = MACaQGridState(
            codes: initCodes,
            scaleElem: scaleElem,
            biasElem: biasElem,
            levelTable: levels.asType(.float32),
            maxLevel: Int32(levelCount - 1))
        let res = MACaQMath.flipRefine(
            state: &grid,
            targetWeight: frame.weight,
            hessian: frame.hessian,
            maxIterations: maxIters)
        let ok = res.lossAfter.isFinite && res.lossAfter <= res.lossBefore * 1.00001 + 1e-10
        let finalCodes = ok ? PVCodeGrid.packCodes(grid.codes.asType(.uint8), bits: 4) : q.codes
        let packed = MACaQPackedWeights(weight: finalCodes, scales: q.scales, biases: q.biases, levels: levels)
        return (packed, res)
    }

    private static func uniformLevels() -> MLXArray {
        let values = (0 ..< levelCount).map { i in -1.0 + 2.0 * Float(i) / Float(levelCount - 1) }
        return MLXArray(values).asType(.bfloat16)
    }
}
