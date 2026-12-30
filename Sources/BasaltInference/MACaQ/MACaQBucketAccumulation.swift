import MLX

package enum MACaQBucketAccumulation {
    package static let defaultChunkSize = 8192
    package static let maxOneHotBuckets = 512
    package static let minChunkedVectors = 4096

    package static func accumulatePairs(
        codesFlat: MLXArray,
        bucketCount: Int,
        numerValues: MLXArray,
        denomValues: MLXArray,
        chunkSize: Int = defaultChunkSize
    ) -> (numer: MLXArray, denom: MLXArray) {
        let total = codesFlat.dim(0)
        let dim = numerValues.dim(-1)
        guard total > 0 else {
            return (
                MLXArray.zeros([bucketCount, dim], dtype: .float32),
                MLXArray.zeros([bucketCount, dim], dtype: .float32)
            )
        }
        guard bucketCount <= maxOneHotBuckets, total >= minChunkedVectors, chunkSize > 0 else {
            let numer = MLXArray.zeros([bucketCount, dim], dtype: .float32).at[codesFlat].add(numerValues)
            let denom = MLXArray.zeros([bucketCount, dim], dtype: .float32).at[codesFlat].add(denomValues)
            return (numer, denom)
        }
        let bins = MLXArray(Int32(0) ..< Int32(bucketCount)).reshaped(bucketCount, 1)
        var acc = MLXArray.zeros([bucketCount, dim * 2], dtype: .float32)
        var step = 0
        for start in stride(from: 0, to: total, by: chunkSize) {
            let end = min(total, start + chunkSize)
            let oneHot = (codesFlat[start ..< end].reshaped(1, end - start) .== bins).asType(.float32)
            let packed = concatenated([numerValues[start ..< end], denomValues[start ..< end]], axis: -1)
            acc = acc + matmul(oneHot, packed)
            step += 1
            if step.isMultiple(of: 8) { eval(acc) }
        }
        eval(acc)
        return (acc[0..., 0 ..< dim], acc[0..., dim ..< (dim * 2)])
    }
}
