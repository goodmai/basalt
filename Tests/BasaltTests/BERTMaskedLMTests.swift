import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("BERT masked language model head, 80/10/10 masking, and MLM loss parity (#816)", .serialized)
struct BERTMaskedLMTests {
    @Test("MaskedLMConfiguration rejects invalid dimensions, probabilities, epsilon, and overlapping ignoreIndex")
    func configurationRejectsInvalidFields() throws {
        let valid = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 4).validated()
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(MaskedLMConfiguration.self, from: encoded)
        #expect(decoded == valid)

        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 0, hiddenSize: 16, maskTokenID: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 0, maskTokenID: 4).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 64).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 4) {
                $0.maskProbability = 0.0
            }.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 4) {
                $0.replaceMaskRatio = 0.85
                $0.randomTokenRatio = 0.20
            }.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 4) {
                $0.layerNormEps = 0.0
            }.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MaskedLMConfiguration(vocabSize: 64, hiddenSize: 16, maskTokenID: 4) {
                $0.ignoreIndex = 5
            }.validated()
        }
    }

    @Test("MaskedLMMasker preserves special tokens, is deterministic by seed, and follows 80/10/10 proportions")
    func maskerDeterminismSpecialTokensAndProportions() throws {
        let specialTokens: Set<Int32> = [0, 1, 2, 4]
        let config = MaskedLMConfiguration(vocabSize: 5000, hiddenSize: 16, maskTokenID: 4)
        let sequences = Self.syntheticCorpus(rows: 64, bodyLength: 128)
        let batchA = try MaskedLMMasker.mask(
            sequences: sequences,
            specialTokenIDs: specialTokens,
            config: config,
            seed: 42
        )
        let batchB = try MaskedLMMasker.mask(
            sequences: sequences,
            specialTokenIDs: specialTokens,
            config: config,
            seed: 42
        )
        let batchC = try MaskedLMMasker.mask(
            sequences: sequences,
            specialTokenIDs: specialTokens,
            config: config,
            seed: 99
        )
        #expect(batchA == batchB)
        #expect(batchA != batchC)

        let tally = Self.tallyMaskBatch(
            sequences: sequences,
            batch: batchA,
            specialTokens: specialTokens,
            config: config
        )
        #expect(tally.specialUntouched)
        #expect(tally.unmaskedUntouched)
        #expect(tally.labelsMatchOriginal)
        #expect(tally.randomNonSpecial)
        #expect(tally.observedMasked == batchA.maskedCount)

        let maskRate = Double(tally.observedMasked) / Double(64 * 128)
        let maskShare = Double(tally.maskReplaced) / Double(tally.observedMasked)
        let randomShare = Double(tally.randomReplaced) / Double(tally.observedMasked)
        let unchangedShare = Double(tally.keptUnchanged) / Double(tally.observedMasked)
        #expect(abs(maskRate - 0.15) < 0.025)
        #expect(abs(maskShare - 0.80) < 0.04)
        #expect(abs(randomShare - 0.10) < 0.03)
        #expect(abs(unchangedShare - 0.10) < 0.03)
    }

    @Test("BERTMLMPredictionHead tied and untied projections produce identical logits for shared weights")
    func tiedAndUntiedHeadEquivalence() throws {
        let vocabSize = 24
        let hiddenSize = 12
        let pair = try Self.makeSharedHeadPair(vocabSize: vocabSize, hiddenSize: hiddenSize)
        let hidden = MLXArray(
            Self.deterministicFloatValues(count: 2 * 5 * hiddenSize, seed: 107, scale: 0.5),
            [2, 5, hiddenSize]
        )
        let untiedLogits = try pair.untied(hidden)
        let tiedLogits = try pair.tied(hidden, embeddingWeight: pair.embeddingWeight)
        eval(untiedLogits, tiedLogits)

        #expect(untiedLogits.shape == [2, 5, vocabSize])
        #expect(tiedLogits.shape == [2, 5, vocabSize])
        let untiedValues = untiedLogits.asArray(Float.self)
        let tiedValues = tiedLogits.asArray(Float.self)
        let allUntiedFinite = untiedValues.allSatisfy(\.isFinite)
        let allTiedFinite = tiedValues.allSatisfy(\.isFinite)
        #expect(allUntiedFinite)
        #expect(allTiedFinite)
        let maxDiff = zip(untiedValues, tiedValues).reduce(Float(0)) { best, pair in
            max(best, abs(pair.0 - pair.1))
        }
        #expect(maxDiff < 1e-5)
        #expect(throws: BasaltError.self) {
            _ = try pair.tied(hidden, embeddingWeight: nil)
        }
        #expect(throws: BasaltError.self) {
            _ = try pair.tied(hidden, embeddingWeight: MLXArray.zeros([vocabSize + 1, hiddenSize]))
        }
    }

    @Test("BERTMaskedLMTrainer maskedLanguageModelLoss matches Double CPU reference and ignores unmasked positions")
    func maskedCrossEntropyParityWithReference() throws {
        let batch = 2
        let seqLen = 6
        let vocabSize = 16
        let rawLogits = Self.deterministicFloatValues(count: batch * seqLen * vocabSize, seed: 201, scale: 3.0)
        let labelsFlat: [Int32] = [-100, 3, -100, 11, 0, -100, 7, -100, 15, -100, -100, 2]
        let logitsTensor = MLXArray(rawLogits, [batch, seqLen, vocabSize])
        let labelsTensor = MLXArray(labelsFlat, [batch, seqLen])

        let (mlxLoss, maskedCount) = try BERTMaskedLMTrainer.maskedLanguageModelLoss(
            logits: logitsTensor,
            labels: labelsTensor,
            ignoreIndex: -100
        )
        eval(mlxLoss)
        let lossScalar = Double(mlxLoss.item(Float.self))
        #expect(maskedCount == 6)
        #expect(lossScalar.isFinite)

        let rows = (0 ..< (batch * seqLen)).map { pos in
            rawLogits[(pos * vocabSize) ..< ((pos + 1) * vocabSize)].map(Double.init)
        }
        let cpuReference = try MaskedLMCore.maskedCrossEntropyReference(
            logits: rows,
            labels: labelsFlat,
            ignoreIndex: -100
        )
        #expect(abs(lossScalar - cpuReference) < 1e-5)

        var perturbed = rawLogits
        for pos in 0 ..< (batch * seqLen) where labelsFlat[pos] == -100 {
            for v in 0 ..< vocabSize {
                perturbed[pos * vocabSize + v] += 17.5
            }
        }
        let (perturbedLoss, perturbedCount) = try BERTMaskedLMTrainer.maskedLanguageModelLoss(
            logits: MLXArray(perturbed, [batch, seqLen, vocabSize]),
            labels: labelsTensor,
            ignoreIndex: -100
        )
        eval(perturbedLoss)
        #expect(perturbedCount == maskedCount)
        #expect(abs(Double(perturbedLoss.item(Float.self)) - lossScalar) < 1e-6)
    }
}

extension BERTMaskedLMTests {
    @Test("All-ignored labels return finite zero loss with no NaN across CPU reference, MLX loss, and trainingStep")
    func allIgnoredLabelsReturnFiniteZero() throws {
        let vocabSize = 12
        let hiddenSize = 8
        let logits = MLXArray(
            Self.deterministicFloatValues(count: 2 * 4 * vocabSize, seed: 301, scale: 2.0),
            [2, 4, vocabSize]
        )
        let ignoredLabels = MLXArray([Int32](repeating: -100, count: 8), [2, 4])
        let (mlxLoss, count) = try BERTMaskedLMTrainer.maskedLanguageModelLoss(
            logits: logits,
            labels: ignoredLabels,
            ignoreIndex: -100
        )
        eval(mlxLoss)
        let scalar = mlxLoss.item(Float.self)
        #expect(count == 0)
        #expect(scalar.isFinite)
        #expect(scalar == 0.0)

        let cpuRows = (0 ..< 8).map { _ in [Double](repeating: 1.5, count: vocabSize) }
        let cpuLoss = try MaskedLMCore.maskedCrossEntropyReference(
            logits: cpuRows,
            labels: [Int32](repeating: -100, count: 8),
            ignoreIndex: -100
        )
        #expect(cpuLoss.isFinite)
        #expect(cpuLoss == 0.0)

        let config = MaskedLMConfiguration(
            vocabSize: vocabSize,
            hiddenSize: hiddenSize,
            maskTokenID: 4,
            tieWordEmbeddings: false
        )
        let head = try BERTMLMPredictionHead(configuration: config)
        let hidden = MLXArray(
            Self.deterministicFloatValues(count: 2 * 4 * hiddenSize, seed: 302, scale: 0.4),
            [2, 4, hiddenSize]
        )
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        let stepLoss = try BERTMaskedLMTrainer.trainingStep(
            head: head,
            hiddenStates: hidden,
            labels: ignoredLabels,
            optimizer: optimizer,
            ignoreIndex: -100
        )
        #expect(stepLoss.isFinite)
        #expect(stepLoss == 0.0)
    }

    @Test("BERTMaskedLMTrainer valueAndGrad optimization strictly decreases MLM loss for untied head")
    func trainingStepDecreasesLossForUntiedHead() throws {
        let fixture = try Self.makeSyntheticTrainingBatch(tieWordEmbeddings: false)
        let head = try BERTMLMPredictionHead(configuration: fixture.config)
        head.train(false)
        let losses = try Self.runOptimizationSteps(
            head: head,
            hidden: fixture.hidden,
            labels: fixture.labels,
            embeddingWeight: nil,
            steps: 25
        )
        let allFinite = losses.allSatisfy(\.isFinite)
        #expect(allFinite)
        #expect(!head.training)
        let firstLoss = try #require(losses.first)
        let lastLoss = try #require(losses.last)
        #expect(lastLoss < firstLoss * 0.4)
    }

    @Test("BERTMaskedLMTrainer valueAndGrad optimization strictly decreases MLM loss for tied head")
    func trainingStepDecreasesLossForTiedHead() throws {
        let fixture = try Self.makeSyntheticTrainingBatch(tieWordEmbeddings: true)
        let head = try BERTMLMPredictionHead(configuration: fixture.config)
        let embeddingWeight = MLXArray(
            Self.deterministicFloatValues(
                count: fixture.config.vocabSize * fixture.config.hiddenSize,
                seed: 402,
                scale: 0.4
            ),
            [fixture.config.vocabSize, fixture.config.hiddenSize]
        )
        let losses = try Self.runOptimizationSteps(
            head: head,
            hidden: fixture.hidden,
            labels: fixture.labels,
            embeddingWeight: embeddingWeight,
            steps: 25
        )
        let allFinite = losses.allSatisfy(\.isFinite)
        #expect(allFinite)
        let firstLoss = try #require(losses.first)
        let lastLoss = try #require(losses.last)
        #expect(lastLoss < firstLoss * 0.4)
    }
}

private struct MaskTally {
    var maskReplaced = 0
    var randomReplaced = 0
    var keptUnchanged = 0
    var observedMasked = 0
    var specialUntouched = true
    var unmaskedUntouched = true
    var labelsMatchOriginal = true
    var randomNonSpecial = true
}

private extension BERTMaskedLMTests {
    static func syntheticCorpus(rows: Int, bodyLength: Int) -> [[Int32]] {
        var sequences: [[Int32]] = []
        sequences.reserveCapacity(rows)
        for row in 0 ..< rows {
            var seq: [Int32] = [1]
            for col in 0 ..< bodyLength {
                seq.append(Int32(10 + ((row * 131 + col * 17) % 4900)))
            }
            seq.append(2)
            seq.append(0)
            sequences.append(seq)
        }
        return sequences
    }

    static func tallyMaskBatch(
        sequences: [[Int32]],
        batch: MaskedLMBatch,
        specialTokens: Set<Int32>,
        config: MaskedLMConfiguration
    ) -> MaskTally {
        var tally = MaskTally()
        for row in sequences.indices {
            for col in sequences[row].indices {
                let original = sequences[row][col]
                let masked = batch.maskedTokenIDs[row][col]
                let label = batch.labels[row][col]
                if specialTokens.contains(original) {
                    if masked != original || label != config.ignoreIndex { tally.specialUntouched = false }
                    continue
                }
                if label == config.ignoreIndex {
                    if masked != original { tally.unmaskedUntouched = false }
                    continue
                }
                if label != original { tally.labelsMatchOriginal = false }
                tally.observedMasked += 1
                if masked == config.maskTokenID {
                    tally.maskReplaced += 1
                } else if masked == original {
                    tally.keptUnchanged += 1
                } else {
                    tally.randomReplaced += 1
                    if specialTokens.contains(masked) { tally.randomNonSpecial = false }
                }
            }
        }
        return tally
    }

    static func makeSharedHeadPair(
        vocabSize: Int,
        hiddenSize: Int
    ) throws -> (untied: BERTMLMPredictionHead, tied: BERTMLMPredictionHead, embeddingWeight: MLXArray) {
        let untied = try BERTMLMPredictionHead(
            configuration: MaskedLMConfiguration(
                vocabSize: vocabSize,
                hiddenSize: hiddenSize,
                maskTokenID: 4,
                tieWordEmbeddings: false
            )
        )
        let tied = try BERTMLMPredictionHead(
            configuration: MaskedLMConfiguration(
                vocabSize: vocabSize,
                hiddenSize: hiddenSize,
                maskTokenID: 4,
                tieWordEmbeddings: true
            )
        )
        let denseW = deterministicFloatValues(count: hiddenSize * hiddenSize, seed: 101, scale: 0.2)
        let denseB = deterministicFloatValues(count: hiddenSize, seed: 102, scale: 0.1)
        let lnW = deterministicFloatValues(count: hiddenSize, seed: 103, scale: 0.5, offset: 1.0)
        let lnB = deterministicFloatValues(count: hiddenSize, seed: 104, scale: 0.05)
        let decW = deterministicFloatValues(count: vocabSize * hiddenSize, seed: 105, scale: 0.2)
        let decB = deterministicFloatValues(count: vocabSize, seed: 106, scale: 0.1)

        try untied.update(
            parameters: ModuleParameters.unflattened([
                "dense.weight": MLXArray(denseW, [hiddenSize, hiddenSize]),
                "dense.bias": MLXArray(denseB, [hiddenSize]),
                "layer_norm.weight": MLXArray(lnW, [hiddenSize]),
                "layer_norm.bias": MLXArray(lnB, [hiddenSize]),
                "decoder.weight": MLXArray(decW, [vocabSize, hiddenSize]),
                "decoder.bias": MLXArray(decB, [vocabSize]),
            ]),
            verify: .all
        )
        try tied.update(
            parameters: ModuleParameters.unflattened([
                "dense.weight": MLXArray(denseW, [hiddenSize, hiddenSize]),
                "dense.bias": MLXArray(denseB, [hiddenSize]),
                "layer_norm.weight": MLXArray(lnW, [hiddenSize]),
                "layer_norm.bias": MLXArray(lnB, [hiddenSize]),
                "decoder_bias": MLXArray(decB, [vocabSize]),
            ]),
            verify: .all
        )
        return (untied, tied, MLXArray(decW, [vocabSize, hiddenSize]))
    }
}

private extension BERTMaskedLMTests {
    static func makeSyntheticTrainingBatch(
        tieWordEmbeddings: Bool
    ) throws -> (config: MaskedLMConfiguration, hidden: MLXArray, labels: MLXArray) {
        let config = MaskedLMConfiguration(
            vocabSize: 20,
            hiddenSize: 16,
            maskTokenID: 4,
            tieWordEmbeddings: tieWordEmbeddings
        ) {
            $0.maskProbability = 0.50
        }
        let sequences: [[Int32]] = [
            [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 2],
            [1, 15, 16, 17, 18, 19, 5, 6, 7, 8, 9, 2],
        ]
        let masked = try MaskedLMMasker.mask(
            sequences: sequences,
            specialTokenIDs: [0, 1, 2, 4],
            config: config,
            seed: 7
        )
        #expect(masked.maskedCount > 0)
        let labels = MLXArray(masked.labels.flatMap { $0 }, [2, 12])
        let hidden = MLXArray(
            deterministicFloatValues(count: 2 * 12 * config.hiddenSize, seed: 401, scale: 0.7),
            [2, 12, config.hiddenSize]
        )
        return (config, hidden, labels)
    }

    static func runOptimizationSteps(
        head: BERTMLMPredictionHead,
        hidden: MLXArray,
        labels: MLXArray,
        embeddingWeight: MLXArray?,
        steps: Int
    ) throws -> [Float] {
        let optimizer = AdamW(learningRate: 5e-2, weightDecay: 0.0)
        var losses: [Float] = []
        losses.reserveCapacity(steps)
        for _ in 0 ..< steps {
            let loss = try BERTMaskedLMTrainer.trainingStep(
                head: head,
                hiddenStates: hidden,
                labels: labels,
                embeddingWeight: embeddingWeight,
                optimizer: optimizer,
                ignoreIndex: head.configuration.ignoreIndex
            )
            losses.append(loss)
        }
        return losses
    }

    static func deterministicFloatValues(
        count: Int,
        seed: UInt64,
        scale: Float,
        offset: Float = 0.0
    ) -> [Float] {
        var rng = SplitMix64(seed: seed)
        var values: [Float] = []
        values.reserveCapacity(count)
        for _ in 0 ..< count {
            let unit = Double(rng.next() >> 11) * (1.0 / Double(1 << 53))
            values.append(Float((unit * 2.0 - 1.0)) * scale + offset)
        }
        return values
    }
}

extension BERTMaskedLMTests {
    @Test("BERTMaskedLMTrainer respects custom head ignoreIndex by default and leaves weights untouched on NaN loss")
    func customIgnoreIndexAndNaNNoMutation() throws {
        let config = try MaskedLMConfiguration(
            vocabSize: 16,
            hiddenSize: 8,
            maskTokenID: 1,
            tieWordEmbeddings: false
        ) {
            $0.ignoreIndex = -1
        }.validated()
        let head = try BERTMLMPredictionHead(configuration: config)
        let labels = MLXArray([Int32(-1), 2, -1, 4], [1, 4])
        let cleanHidden = MLXRandom.normal([1, 4, 8], dtype: .float32, key: MLXRandom.key(881))
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        let cleanLoss = try BERTMaskedLMTrainer.trainingStep(
            head: head,
            hiddenStates: cleanHidden,
            labels: labels,
            optimizer: optimizer
        )
        #expect(cleanLoss.isFinite)

        let before = head.dense.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        let nanHidden = MLXArray.full([1, 4, 8], values: MLXArray(Float.nan, dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try BERTMaskedLMTrainer.trainingStep(
                head: head,
                hiddenStates: nanHidden,
                labels: labels,
                optimizer: optimizer
            )
        }
        eval(head.dense.weight)
        let after = head.dense.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        #expect(after == before)

        let fractionalLabels = MLXArray([Float(1.75), -1.0, 2.0, -1.0], [1, 4])
        let oversizedInt64 = MLXArray([Int64(Int32.max) + 1, -1, 2, -1], [1, 4])
        #expect(throws: BasaltError.self) {
            _ = try BERTMaskedLMTrainer.trainingStep(head: head, hiddenStates: cleanHidden, labels: fractionalLabels, optimizer: optimizer)
        }
        #expect(throws: BasaltError.self) {
            _ = try BERTMaskedLMTrainer.trainingStep(head: head, hiddenStates: cleanHidden, labels: oversizedInt64, optimizer: optimizer)
        }
        eval(head.dense.weight)
        let afterInvalidLabels = head.dense.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        #expect(afterInvalidLabels == before)
    }
}
