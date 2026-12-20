import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Bahdanau additive attention alignment normalization, masking and CPU parity (#816)", .serialized)
struct BahdanauAdditiveAttentionTests {
    @Test("MLX Bahdanau additive attention matches BahdanauReference CPU implementation within 1e-4 unmasked and masked")
    func cpuReferenceParity() throws {
        let config = AdditiveAttentionConfiguration(queryDim: 5, keyDim: 7, attentionDim: 8)
        let shape = BahdanauReferenceShape(batch: 2, queryLength: 4, keyLength: 6, valueDim: 6)
        let fixture = try makeFixture(config: config, shape: shape, seed: 81601)

        let maskBools: [Bool] = [
            true, true, true, true, false, false,
            true, false, true, true, false, true,
        ]
        let maskArray = MLXArray(maskBools, [shape.batch, shape.keyLength])

        for useMask in [false, true] {
            let cpu = try BahdanauReference.scoreAndContext(
                config: config,
                shape: shape,
                inputs: BahdanauReferenceInputs(
                    queries: fixture.queriesHost,
                    keys: fixture.keysHost,
                    values: fixture.valuesHost,
                    keyMask: useMask ? maskBools : nil
                ),
                weights: fixture.weights
            )

            let out = fixture.module(
                queries: fixture.queries,
                keys: fixture.keys,
                values: fixture.values,
                keyMask: useMask ? maskArray : nil
            )
            eval(out.context, out.weights)

            #expect(out.context.shape == [shape.batch, shape.queryLength, shape.valueDim])
            #expect(out.weights.shape == [shape.batch, shape.queryLength, shape.keyLength])

            let weightsErr = maxAbsDiff(out.weights.asArray(Float.self), cpu.weights)
            let contextErr = maxAbsDiff(out.context.asArray(Float.self), cpu.context)
            #expect(weightsErr < 1e-4)
            #expect(contextErr < 1e-4)
        }
    }

    @Test("Alignment weights sum to 1.0 and masked positions receive exact 0.0 weight for boolean and binary masks")
    func alignmentNormalizationAndExactZeroMasking() throws {
        let config = AdditiveAttentionConfiguration(queryDim: 4, keyDim: 6, attentionDim: 5)
        let shape = BahdanauReferenceShape(batch: 2, queryLength: 3, keyLength: 5, valueDim: 4)
        let fixture = try makeFixture(config: config, shape: shape, seed: 81602)

        let maskBools: [Bool] = [
            true, true, true, false, false,
            false, true, false, true, true,
        ]
        let boolMask = MLXArray(maskBools, [shape.batch, shape.keyLength])
        let intMask = MLXArray(maskBools.map { $0 ? Int32(1) : Int32(0) }, [shape.batch, shape.keyLength])
        let floatMask = MLXArray(maskBools.map { $0 ? Float(1.0) : Float(0.0) }, [shape.batch, shape.keyLength])

        for mask in [boolMask, intMask, floatMask] {
            let out = fixture.module(
                queries: fixture.queries,
                keys: fixture.keys,
                values: fixture.values,
                keyMask: mask
            )
            eval(out.context, out.weights)
            let weights = out.weights.asArray(Float.self)
            assertNormalizedAndMasked(weights: weights, mask: maskBools, shape: shape)
        }

        let allMaskedBools = [Bool](repeating: false, count: shape.batch * shape.keyLength)
        let allMaskedOut = fixture.module(
            queries: fixture.queries,
            keys: fixture.keys,
            values: fixture.values,
            keyMask: MLXArray(allMaskedBools, [shape.batch, shape.keyLength])
        )
        eval(allMaskedOut.context, allMaskedOut.weights)
        #expect(allMaskedOut.weights.asArray(Float.self).allSatisfy { $0 == 0.0 })
        #expect(allMaskedOut.context.asArray(Float.self).allSatisfy { $0 == 0.0 })
    }

    @Test("Precomputed-key single-step decoding matches full batch-query forward within 1e-5")
    func precomputedKeySingleStepDecodingParity() throws {
        let config = AdditiveAttentionConfiguration(queryDim: 6, keyDim: 8, attentionDim: 10)
        let shape = BahdanauReferenceShape(batch: 2, queryLength: 5, keyLength: 7, valueDim: 9)
        let fixture = try makeFixture(config: config, shape: shape, seed: 81603)

        let maskBools: [Bool] = [
            true, true, true, true, true, false, false,
            true, true, true, false, true, true, false,
        ]
        let maskArray = MLXArray(maskBools, [shape.batch, shape.keyLength])
        let cachedKeys = fixture.module.precomputeKeys(fixture.keys)
        eval(cachedKeys)
        #expect(cachedKeys.shape == [shape.batch, shape.keyLength, config.attentionDim])

        for useMask in [false, true] {
            let activeMask: MLXArray? = useMask ? maskArray : nil
            let full = fixture.module(
                queries: fixture.queries,
                keys: fixture.keys,
                values: fixture.values,
                keyMask: activeMask
            )
            eval(full.context, full.weights)

            for step in 0 ..< shape.queryLength {
                let qStep = fixture.queries[0..., step ..< (step + 1), 0...]
                let decoded = fixture.module(
                    queries: qStep,
                    values: fixture.values,
                    keyMask: activeMask,
                    precomputedKeys: cachedKeys
                )
                eval(decoded.context, decoded.weights)

                #expect(decoded.context.shape == [shape.batch, 1, shape.valueDim])
                #expect(decoded.weights.shape == [shape.batch, 1, shape.keyLength])

                let expectedCtx = full.context[0..., step ..< (step + 1), 0...]
                let expectedW = full.weights[0..., step ..< (step + 1), 0...]
                eval(expectedCtx, expectedW)

                let ctxDiff = maxAbsDiff(decoded.context.asArray(Float.self), expectedCtx.asArray(Float.self))
                let wDiff = maxAbsDiff(decoded.weights.asArray(Float.self), expectedW.asArray(Float.self))
                #expect(ctxDiff < 1e-5)
                #expect(wDiff < 1e-5)
            }
        }
    }

    @Test(
        "Invalid additive attention configurations are refused across validated, module init, and CPU reference",
        arguments: [
            AdditiveAttentionConfiguration(queryDim: 0, keyDim: 4, attentionDim: 4),
            AdditiveAttentionConfiguration(queryDim: -2, keyDim: 4, attentionDim: 4),
            AdditiveAttentionConfiguration(queryDim: 4, keyDim: 0, attentionDim: 4),
            AdditiveAttentionConfiguration(queryDim: 4, keyDim: -3, attentionDim: 4),
            AdditiveAttentionConfiguration(queryDim: 4, keyDim: 4, attentionDim: 0),
            AdditiveAttentionConfiguration(queryDim: 4, keyDim: 4, attentionDim: -5),
        ]
    )
    func invalidConfigRefusal(invalid: AdditiveAttentionConfiguration) throws {
        #expect(throws: BasaltError.self) {
            try invalid.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try BahdanauAdditiveAttention(config: invalid)
        }
        #expect(throws: BasaltError.self) {
            _ = try BahdanauReference.scoreAndContext(
                config: invalid,
                shape: BahdanauReferenceShape(batch: 1, queryLength: 1, keyLength: 1, valueDim: 1),
                inputs: BahdanauReferenceInputs(queries: [1], keys: [1], values: [1]),
                weights: BahdanauReferenceWeights(queryWeight: [1], keyWeight: [1], scoreWeight: [1])
            )
        }
    }
}

extension BahdanauAdditiveAttentionTests {
    @Test("Configuration Codable round-trip and CPU reference input dimension guards")
    func configurationCodableAndReferenceDimensionGuards() throws {
        let valid = AdditiveAttentionConfiguration(queryDim: 2, keyDim: 2, attentionDim: 2)
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(AdditiveAttentionConfiguration.self, from: encoded)
        #expect(decoded == valid)
        #expect(try decoded.validated() == valid)

        let goodShape = BahdanauReferenceShape(batch: 1, queryLength: 1, keyLength: 1, valueDim: 1)
        let goodInputs = BahdanauReferenceInputs(queries: [1, 2], keys: [1, 2], values: [1])
        let goodWeights = BahdanauReferenceWeights(queryWeight: [1, 0, 0, 1], keyWeight: [1, 0, 0, 1], scoreWeight: [1, 1])

        #expect(throws: BasaltError.self) {
            _ = try BahdanauReference.scoreAndContext(
                config: valid,
                shape: BahdanauReferenceShape(batch: 0, queryLength: 1, keyLength: 1, valueDim: 1),
                inputs: goodInputs,
                weights: goodWeights
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BahdanauReference.scoreAndContext(
                config: valid,
                shape: goodShape,
                inputs: BahdanauReferenceInputs(queries: [1], keys: [1, 2], values: [1]),
                weights: goodWeights
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BahdanauReference.scoreAndContext(
                config: valid,
                shape: goodShape,
                inputs: BahdanauReferenceInputs(queries: [1, 2], keys: [1, 2], values: [1], keyMask: [true, false]),
                weights: goodWeights
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BahdanauReference.scoreAndContext(
                config: valid,
                shape: goodShape,
                inputs: goodInputs,
                weights: BahdanauReferenceWeights(queryWeight: [1, 0, 0, 1], keyWeight: [1, 0, 0, 1], scoreWeight: [1])
            )
        }
    }
}

extension BahdanauAdditiveAttentionTests {
    private struct Fixture {
        let module: BahdanauAdditiveAttention
        let queriesHost: [Float]
        let keysHost: [Float]
        let valuesHost: [Float]
        let weights: BahdanauReferenceWeights
        let queries: MLXArray
        let keys: MLXArray
        let values: MLXArray
    }

    private func makeFixture(
        config: AdditiveAttentionConfiguration,
        shape: BahdanauReferenceShape,
        seed: UInt64
    ) throws -> Fixture {
        var rng = SplitMix64(seed: seed)
        let qHost = randomFloats(count: shape.batch * shape.queryLength * config.queryDim, rng: &rng)
        let kHost = randomFloats(count: shape.batch * shape.keyLength * config.keyDim, rng: &rng)
        let vHost = randomFloats(count: shape.batch * shape.keyLength * shape.valueDim, rng: &rng)
        let wqHost = randomFloats(count: config.attentionDim * config.queryDim, rng: &rng)
        let wkHost = randomFloats(count: config.attentionDim * config.keyDim, rng: &rng)
        let scoreHost = randomFloats(count: config.attentionDim, rng: &rng)

        let module = try BahdanauAdditiveAttention(config: config)
        let params: [String: MLXArray] = [
            "query_proj.weight": MLXArray(wqHost, [config.attentionDim, config.queryDim]),
            "key_proj.weight": MLXArray(wkHost, [config.attentionDim, config.keyDim]),
            "score_proj.weight": MLXArray(scoreHost, [1, config.attentionDim]),
        ]
        try module.update(parameters: ModuleParameters.unflattened(params), verify: .all)

        return Fixture(
            module: module,
            queriesHost: qHost,
            keysHost: kHost,
            valuesHost: vHost,
            weights: BahdanauReferenceWeights(
                queryWeight: wqHost,
                keyWeight: wkHost,
                scoreWeight: scoreHost
            ),
            queries: MLXArray(qHost, [shape.batch, shape.queryLength, config.queryDim]),
            keys: MLXArray(kHost, [shape.batch, shape.keyLength, config.keyDim]),
            values: MLXArray(vHost, [shape.batch, shape.keyLength, shape.valueDim])
        )
    }

    private func randomFloats(count: Int, rng: inout SplitMix64) -> [Float] {
        var result: [Float] = []
        result.reserveCapacity(count)
        for _ in 0 ..< count {
            let unit = Float(rng.next() & 0xFFFF) / 32768.0 - 1.0
            result.append(unit * 0.6)
        }
        return result
    }

    private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var maxDiff: Float = 0.0
        for i in 0 ..< lhs.count {
            let diff = abs(lhs[i] - rhs[i])
            if diff > maxDiff { maxDiff = diff }
        }
        return maxDiff
    }

    private func assertNormalizedAndMasked(
        weights: [Float],
        mask: [Bool],
        shape: BahdanauReferenceShape
    ) {
        for b in 0 ..< shape.batch {
            let maskBase = b * shape.keyLength
            for q in 0 ..< shape.queryLength {
                let rowBase = (b * shape.queryLength + q) * shape.keyLength
                var rowSum: Float = 0.0
                for k in 0 ..< shape.keyLength {
                    let w = weights[rowBase + k]
                    #expect(w.isFinite && w >= 0.0)
                    if !mask[maskBase + k] {
                        #expect(w == 0.0)
                    }
                    rowSum += w
                }
                #expect(abs(rowSum - 1.0) < 1e-5)
            }
        }
    }
}
