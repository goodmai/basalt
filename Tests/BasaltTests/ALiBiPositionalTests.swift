import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("ALiBi linear attention bias slope schedule and cached decode parity (#816)", .serialized)
struct ALiBiPositionalTests {
    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func seededAttention(
        hiddenSize: Int,
        numHeads: Int,
        seed: UInt64
    ) throws -> ALiBiCausalAttention {
        let attention = try ALiBiCausalAttention(hiddenSize: hiddenSize, numHeads: numHeads)
        let dim = attention.numHeads * attention.headDim
        let scale: Float = 0.1
        try attention.update(
            parameters: ModuleParameters.unflattened([
                "q_proj.weight": MLXRandom.normal([dim, hiddenSize], key: MLXRandom.key(seed)) * scale,
                "k_proj.weight": MLXRandom.normal([dim, hiddenSize], key: MLXRandom.key(seed + 1)) * scale,
                "v_proj.weight": MLXRandom.normal([dim, hiddenSize], key: MLXRandom.key(seed + 2)) * scale,
                "o_proj.weight": MLXRandom.normal([hiddenSize, dim], key: MLXRandom.key(seed + 3)) * scale,
            ]),
            verify: [.all]
        )
        attention.train(false)
        return attention
    }

    @Test("Power-of-two head counts produce exact geometric ALiBi slopes for 8 and 16 heads")
    func powerOfTwoSlopesMatchReference() throws {
        let expected8: [Float] = [
            0.5, 0.25, 0.125, 0.0625,
            0.03125, 0.015625, 0.0078125, 0.00390625,
        ]
        let slopes8 = try ALiBiConfiguration(numHeads: 8).slopes()
        #expect(slopes8.count == 8)
        for (got, expected) in zip(slopes8, expected8) {
            #expect(abs(got - expected) < 1e-7)
        }

        let expected16: [Float] = [
            0.70710677, 0.5, 0.35355338, 0.25,
            0.1767767, 0.125, 0.08838835, 0.0625,
            0.044194173, 0.03125, 0.022097087, 0.015625,
            0.011048543, 0.0078125, 0.0055242717, 0.00390625,
        ]
        let slopes16 = ALiBiCore.slopes(numHeads: 16)
        #expect(slopes16.count == 16)
        for (got, expected) in zip(slopes16, expected16) {
            #expect(abs(got - expected) < 1e-6)
        }

        let slopes1 = ALiBiCore.slopes(numHeads: 1)
        #expect(slopes1.count == 1)
        #expect(abs(slopes1[0] - 0.00390625) < 1e-7)
    }

    @Test("Non-power-of-two head counts interpolate from closest power-of-two schedule for 6 and 12 heads")
    func nonPowerOfTwoSlopesMatchReference() {
        let expected6: [Float] = [
            0.25, 0.0625, 0.015625, 0.00390625,
            0.5, 0.125,
        ]
        let slopes6 = ALiBiCore.slopes(numHeads: 6)
        #expect(slopes6.count == 6)
        for (got, expected) in zip(slopes6, expected6) {
            #expect(abs(got - expected) < 1e-7)
        }

        let expected12: [Float] = [
            0.5, 0.25, 0.125, 0.0625,
            0.03125, 0.015625, 0.0078125, 0.00390625,
            0.70710677, 0.35355338, 0.1767767, 0.08838835,
        ]
        let slopes12 = ALiBiConfiguration.slopes(numHeads: 12)
        #expect(slopes12.count == 12)
        for (got, expected) in zip(slopes12, expected12) {
            #expect(abs(got - expected) < 1e-6)
        }
    }

    @Test("ALiBiConfiguration and ALiBiCausalAttention refuse invalid head counts and round-trip JSON")
    func invalidHeadCountsRefusedAndCodableRoundTrip() throws {
        #expect(throws: BasaltError.self) {
            try ALiBiConfiguration(numHeads: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            try ALiBiConfiguration(numHeads: -4).validated()
        }
        #expect(throws: BasaltError.self) {
            try ALiBiConfiguration(numHeads: ALiBiConfiguration.maxSupportedHeads + 1).validated()
        }
        #expect(ALiBiCore.slopes(numHeads: 0).isEmpty)
        #expect(ALiBiCore.slopes(numHeads: -2).isEmpty)
        #expect(throws: BasaltError.self) {
            _ = try ALiBiCausalAttention(hiddenSize: 64, numHeads: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try ALiBiCausalAttention(hiddenSize: 64, numHeads: 6)
        }

        let config = try ALiBiConfiguration(numHeads: 12).validated()
        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(ALiBiConfiguration.self, from: encoded)
        #expect(decoded == config)
    }

    @Test("Pure relative distance matrix and MLX causal bias mask future keys with negative infinity")
    func causalBiasMasksFutureKeysWithNegativeInfinity() {
        let prefillDistances = ALiBiCore.relativeDistanceMatrix(queryLength: 4, keyLength: 4, offset: 0)
        #expect(prefillDistances == [
            [0, 1, 2, 3],
            [-1, 0, 1, 2],
            [-2, -1, 0, 1],
            [-3, -2, -1, 0],
        ])

        let cachedDistances = ALiBiCore.relativeDistanceMatrix(queryLength: 2, keyLength: 5, offset: 3)
        #expect(cachedDistances == [
            [-3, -2, -1, 0, 1],
            [-4, -3, -2, -1, 0],
        ])

        let slopes = ALiBiCore.slopes(numHeads: 6)
        let prefillBias = ALiBiAttentionBias.causalBias(numHeads: 6, queryLength: 4, keyLength: 4, offset: 0)
        eval(prefillBias)
        #expect(prefillBias.shape == [1, 6, 4, 4])
        let prefillValues = prefillBias.asArray(Float.self)
        for head in 0 ..< 6 {
            for query in 0 ..< 4 {
                for key in 0 ..< 4 {
                    let value = prefillValues[(head * 4 + query) * 4 + key]
                    if key > query {
                        #expect(value == -.infinity)
                    } else {
                        let expected = slopes[head] * Float(key - query)
                        #expect(abs(value - expected) < 1e-6)
                    }
                }
            }
        }

        let cachedBias = ALiBiAttentionBias.causalBias(numHeads: 6, queryLength: 2, keyLength: 5, offset: 3)
        eval(cachedBias)
        #expect(cachedBias.shape == [1, 6, 2, 5])
        let cachedValues = cachedBias.asArray(Float.self)
        for head in 0 ..< 6 {
            let row0Base = head * 10
            #expect(cachedValues[row0Base + 4] == -.infinity)
            #expect(abs(cachedValues[row0Base + 3]) < 1e-7)
            #expect(abs(cachedValues[row0Base] - (-3.0 * slopes[head])) < 1e-6)
            let row1Base = row0Base + 5
            #expect(abs(cachedValues[row1Base + 4]) < 1e-7)
            #expect(abs(cachedValues[row1Base] - (-4.0 * slopes[head])) < 1e-6)
        }
    }

    @Test("ALiBiCausalAttention full-sequence output matches prefill plus cached incremental decode steps",
          arguments: [6, 8])
    func fullSequenceMatchesPrefillPlusCachedSteps(numHeads: Int) throws {
        let headDim = 16
        let hiddenSize = numHeads * headDim
        let attention = try Self.seededAttention(
            hiddenSize: hiddenSize,
            numHeads: numHeads,
            seed: 8160 + UInt64(numHeads) * 10
        )
        let input = MLXRandom.normal([2, 10, hiddenSize], key: MLXRandom.key(8200 + UInt64(numHeads))) * Float(0.25)

        let fullOut = attention(input, cache: nil)
        let cache = KVCacheSimple()
        let prefillOut = attention(input[0..., 0 ..< 6, 0...], cache: cache)
        let chunkOut = attention(input[0..., 6 ..< 8, 0...], cache: cache)
        let step1Out = attention(input[0..., 8 ..< 9, 0...], cache: cache)
        let step2Out = attention(input[0..., 9 ..< 10, 0...], cache: cache)
        let streamedOut = concatenated([prefillOut, chunkOut, step1Out, step2Out], axis: 1)
        eval(fullOut, streamedOut)

        #expect(fullOut.shape == [2, 10, hiddenSize])
        #expect(streamedOut.shape == [2, 10, hiddenSize])
        #expect(cache.offset == 10)
        #expect(Self.maxAbsDiff(fullOut, streamedOut) < 1e-4)
    }

    @Test("ALiBiCausalAttention masks future keys so mutating suffix tokens leaves prefix outputs invariant")
    func futureTokensDoNotLeakIntoPrefixOutputs() throws {
        let attention = try Self.seededAttention(hiddenSize: 96, numHeads: 6, seed: 8300)
        let prefix = MLXRandom.normal([1, 4, 96], key: MLXRandom.key(8310)) * Float(0.25)
        let suffixA = MLXRandom.normal([1, 4, 96], key: MLXRandom.key(8311)) * Float(0.25)
        let suffixB = MLXRandom.normal([1, 4, 96], key: MLXRandom.key(8312)) * Float(0.25)
        let seqA = concatenated([prefix, suffixA], axis: 1)
        let seqB = concatenated([prefix, suffixB], axis: 1)

        let outA = attention(seqA, cache: nil)
        let outB = attention(seqB, cache: nil)
        eval(outA, outB)

        let prefixDiff = Self.maxAbsDiff(outA[0..., 0 ..< 4, 0...], outB[0..., 0 ..< 4, 0...])
        let suffixDiff = Self.maxAbsDiff(outA[0..., 4 ..< 8, 0...], outB[0..., 4 ..< 8, 0...])
        #expect(prefixDiff < 1e-5)
        #expect(suffixDiff > 1e-3)
    }
}
