import BasaltCore
import Foundation
import MLX
import MLXNN

public final class T5RelativePositionBias: Module {
    public let configuration: T5RelativePositionConfiguration
    @ModuleInfo(key: "relative_attention_bias") public var embedding: Embedding

    public init(configuration: T5RelativePositionConfiguration) throws(BasaltError) {
        let validated = try configuration.validated()
        self.configuration = validated
        self._embedding.wrappedValue = Embedding(
            embeddingCount: validated.numBuckets,
            dimensions: validated.numHeads
        )
        super.init()
    }

    public convenience init(
        numHeads: Int,
        numBuckets: Int = 32,
        maxDistance: Int = 128,
        bidirectional: Bool = true
    ) throws(BasaltError) {
        try self.init(
            configuration: T5RelativePositionConfiguration(
                numHeads: numHeads,
                numBuckets: numBuckets,
                maxDistance: maxDistance,
                bidirectional: bidirectional
            )
        )
    }

    public func callAsFunction(
        queryLength: Int,
        keyLength: Int,
        queryOffset: Int = 0
    ) -> MLXArray {
        guard queryLength > 0, keyLength > 0 else {
            let outputDType = embedding(MLXArray([Int32(0)])).dtype
            return MLXArray.zeros(
                [1, configuration.numHeads, max(0, queryLength), max(0, keyLength)],
                dtype: outputDType
            )
        }
        let buckets = T5RelativePositionCore.bucketGrid(
            queryLength: queryLength,
            keyLength: keyLength,
            queryOffset: queryOffset,
            configuration: configuration
        )
        let bucketTensor = MLXArray(buckets, [queryLength, keyLength])
        return embedding(bucketTensor)
            .transposed(2, 0, 1)
            .expandedDimensions(axis: 0)
    }
}
