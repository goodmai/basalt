import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum RaffelReference {
    static func bucket(
        relativePosition: Int,
        bidirectional: Bool,
        numBuckets: Int,
        maxDistance: Int
    ) -> Int {
        var offset = 0
        var buckets = numBuckets
        let distance: Int
        if bidirectional {
            buckets /= 2
            if relativePosition > 0 { offset = buckets }
            distance = Swift.abs(relativePosition)
        } else {
            distance = -min(relativePosition, 0)
        }
        let maxExact = buckets / 2
        if distance < maxExact { return offset + distance }
        let logVal = Foundation.log(Double(distance) / Double(maxExact))
            / Foundation.log(Double(maxDistance) / Double(maxExact))
            * Double(buckets - maxExact)
        return offset + min(buckets - 1, maxExact + Int(logVal))
    }

    static func deterministicWeight(numBuckets: Int, numHeads: Int) -> MLXArray {
        var values = [Float](repeating: 0, count: numBuckets * numHeads)
        for bucket in 0 ..< numBuckets {
            for head in 0 ..< numHeads {
                values[bucket * numHeads + head] = Float(bucket) * 0.25 + Float(head) * 10.0 + 0.125
            }
        }
        return MLXArray(values, [numBuckets, numHeads])
    }
}

@Suite("T5 relative position logarithmic bucketing and cached decode parity (#816)", .serialized)
struct T5RelativePositionBiasTests {
    @Test("Bidirectional bucket indices match Raffel et al. exact, logarithmic, and clamped regimes")
    func bidirectionalBucketingMatchesRaffelFormula() {
        let milestones: [(Int, Int)] = [
            (0, 0), (-1, 1), (-7, 7), (-8, 8), (-16, 10), (-32, 12), (-64, 14),
            (-127, 15), (-128, 15), (-500, 15), (Int.min, 15),
            (1, 17), (7, 23), (8, 24), (16, 26), (32, 28), (64, 30),
            (127, 31), (128, 31), (500, 31), (Int.max, 31),
        ]
        for (rel, expected) in milestones {
            #expect(T5RelativePositionCore.bucketIndex(relativePosition: rel) == expected)
        }
        for rel in -256 ... 256 {
            let actual = T5RelativePositionCore.bucketIndex(
                relativePosition: rel,
                bidirectional: true,
                numBuckets: 32,
                maxDistance: 128
            )
            let expected = RaffelReference.bucket(
                relativePosition: rel,
                bidirectional: true,
                numBuckets: 32,
                maxDistance: 128
            )
            #expect(actual == expected)
        }
    }

    @Test("Unidirectional bucket indices clamp future keys to zero and map past distances logarithmically")
    func unidirectionalBucketingMatchesRaffelFormula() {
        let milestones: [(Int, Int)] = [
            (0, 0), (1, 0), (7, 0), (64, 0), (500, 0), (Int.max, 0),
            (-1, 1), (-15, 15), (-16, 16), (-32, 21), (-64, 26),
            (-127, 31), (-128, 31), (-500, 31), (Int.min, 31),
        ]
        for (rel, expected) in milestones {
            let actual = T5RelativePositionCore.bucketIndex(relativePosition: rel, bidirectional: false)
            #expect(actual == expected)
        }
        for rel in -256 ... 256 {
            let actual = T5RelativePositionCore.bucketIndex(
                relativePosition: rel,
                bidirectional: false,
                numBuckets: 32,
                maxDistance: 128
            )
            let expected = RaffelReference.bucket(
                relativePosition: rel,
                bidirectional: false,
                numBuckets: 32,
                maxDistance: 128
            )
            #expect(actual == expected)
        }
    }

    @Test("Configuration validation rejects invalid heads, buckets, and max distance while preserving JSON round-trip")
    func configurationValidationAndCodableRoundTrip() throws {
        let invalidConfigs = [
            T5RelativePositionConfiguration(numHeads: 0),
            T5RelativePositionConfiguration(numHeads: -2),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 0, bidirectional: true),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 2, bidirectional: true),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 31, bidirectional: true),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 1, bidirectional: false),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 32, maxDistance: 8, bidirectional: true),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 32, maxDistance: 16, bidirectional: false),
            T5RelativePositionConfiguration(numHeads: 4, numBuckets: 32, maxDistance: 0, bidirectional: false),
        ]
        for config in invalidConfigs {
            #expect(throws: BasaltError.self) { _ = try config.validated() }
            #expect(throws: BasaltError.self) { _ = try T5RelativePositionBias(configuration: config) }
        }

        let minBidir = try T5RelativePositionConfiguration(numHeads: 2, numBuckets: 4, maxDistance: 2, bidirectional: true).validated()
        let minUnidir = try T5RelativePositionConfiguration(numHeads: 2, numBuckets: 2, maxDistance: 2, bidirectional: false).validated()
        #expect(minBidir.numBuckets == 4 && minUnidir.numBuckets == 2)

        let decodedDefault = try JSONDecoder().decode(T5RelativePositionConfiguration.self, from: Data(#"{"num_heads": 8}"#.utf8))
        #expect(decodedDefault == T5RelativePositionConfiguration(numHeads: 8, numBuckets: 32, maxDistance: 128, bidirectional: true))

        let custom = T5RelativePositionConfiguration(numHeads: 6, numBuckets: 16, maxDistance: 64, bidirectional: false)
        let roundTripped = try JSONDecoder().decode(T5RelativePositionConfiguration.self, from: JSONEncoder().encode(custom))
        #expect(roundTripped == custom)
    }

    @Test("Bidirectional encoder module returns [1, H, Lq, Lk] matching exact embedding lookup")
    func bidirectionalEncoderBiasMatchesEmbeddingLookup() throws {
        let config = T5RelativePositionConfiguration(numHeads: 4, numBuckets: 32, maxDistance: 128, bidirectional: true)
        let module = try T5RelativePositionBias(configuration: config)
        let weights = RaffelReference.deterministicWeight(numBuckets: 32, numHeads: 4)
        try module.update(
            parameters: ModuleParameters.unflattened(["relative_attention_bias.weight": weights]),
            verify: .all
        )

        let bias = module(queryLength: 20, keyLength: 20)
        #expect(bias.shape == [1, 4, 20, 20])
        let actual = bias.asType(.float32).asArray(Float.self)
        let table = weights.asType(.float32).asArray(Float.self)

        var maxAbs: Float = 0
        for head in 0 ..< 4 {
            for q in 0 ..< 20 {
                for k in 0 ..< 20 {
                    let bucket = T5RelativePositionCore.bucketIndex(relativePosition: k - q, bidirectional: true)
                    maxAbs = max(maxAbs, Swift.abs(actual[(head * 20 + q) * 20 + k] - table[bucket * 4 + head]))
                }
            }
        }
        #expect(maxAbs == 0)
        #expect(module(queryLength: 5, keyLength: 12, queryOffset: 0).shape == [1, 4, 5, 12])
        #expect(module(queryLength: 0, keyLength: 8, queryOffset: 0).shape == [1, 4, 0, 8])
    }

    @Test("Unidirectional prefill and cached decode steps match full-sequence bias slices with zero error")
    func unidirectionalPrefillAndCachedStepsMatchFullSequenceSlices() throws {
        let numHeads = 6
        let seqLen = 140
        let prefillLen = 24
        let module = try T5RelativePositionBias(numHeads: numHeads, numBuckets: 32, maxDistance: 128, bidirectional: false)
        let weights = RaffelReference.deterministicWeight(numBuckets: 32, numHeads: numHeads)
        try module.update(
            parameters: ModuleParameters.unflattened(["relative_attention_bias.weight": weights]),
            verify: .all
        )

        let full = module(queryLength: seqLen, keyLength: seqLen, queryOffset: 0)
        #expect(full.shape == [1, numHeads, seqLen, seqLen])

        let prefill = module(queryLength: prefillLen, keyLength: prefillLen, queryOffset: 0)
        #expect(prefill.shape == [1, numHeads, prefillLen, prefillLen])
        #expect(MLX.abs(prefill - full[0..., 0..., 0 ..< prefillLen, 0 ..< prefillLen]).max().item(Float.self) == 0)

        for offset in [24, 25, 40, 127, 139] {
            let keyLen = offset + 1
            let step = module(queryLength: 1, keyLength: keyLen, queryOffset: offset)
            #expect(step.shape == [1, numHeads, 1, keyLen])
            let expectedSlice = full[0..., 0..., offset ..< (offset + 1), 0 ..< keyLen]
            #expect(MLX.abs(step - expectedSlice).max().item(Float.self) == 0)
        }

        let chunk = module(queryLength: 8, keyLength: 136, queryOffset: 128)
        #expect(chunk.shape == [1, numHeads, 8, 136])
        #expect(MLX.abs(chunk - full[0..., 0..., 128 ..< 136, 0 ..< 136]).max().item(Float.self) == 0)
    }

    @Test("Bucket grid matches per-entry bucketIndex for arbitrary offsets and empty dimensions")
    func bucketGridMatchesBucketIndexAndHandlesEmptyDimensions() {
        #expect(T5RelativePositionCore.bucketGrid(queryLength: 0, keyLength: 5).isEmpty)
        #expect(T5RelativePositionCore.bucketGrid(queryLength: 5, keyLength: 0).isEmpty)

        let config = T5RelativePositionConfiguration(numHeads: 4, numBuckets: 32, maxDistance: 128, bidirectional: false)
        let grid = T5RelativePositionCore.bucketGrid(queryLength: 4, keyLength: 10, queryOffset: 12, configuration: config)
        #expect(grid.count == 40)
        for q in 0 ..< 4 {
            for k in 0 ..< 10 {
                let expected = Int32(T5RelativePositionCore.bucketIndex(relativePosition: k - (12 + q), bidirectional: false))
                #expect(grid[q * 10 + k] == expected)
            }
        }
    }
}
