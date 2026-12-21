import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Self-supervised speech encoders wav2vec 2.0, HuBERT, and WavLM (#816)", .serialized)
struct SelfSupervisedSpeechEncoderTests {
    static func snapshotBitPatterns(_ module: Module) -> [String: [UInt32]] {
        eval(module)
        var snapshot: [String: [UInt32]] = [:]
        for (key, value) in module.parameters().flattened() {
            let materialized = value.asType(.float32)
            eval(materialized)
            snapshot[key] = materialized.asArray(Float.self).map(\.bitPattern)
        }
        return snapshot
    }

    static func syntheticWaveforms(batch: Int, samples: Int, seed: UInt64) -> [[Float]] {
        var rng = SplitMix64(seed: seed)
        var rows: [[Float]] = []
        rows.reserveCapacity(batch)
        for b in 0 ..< batch {
            var row: [Float] = []
            row.reserveCapacity(samples)
            let freq = 2.0 * Double.pi * Double(b + 2) / Double(samples)
            for idx in 0 ..< samples {
                let jitter = (Double(rng.next() % 10_000) / 10_000.0 - 0.5) * 0.1
                row.append(Float(0.5 * sin(freq * Double(idx)) + jitter))
            }
            rows.append(row)
        }
        return rows
    }

    @Test("Canonical 7-stage Conv1d cascade computes exact 320x downsampling frame lengths and rejects invalid shapes")
    func canonicalConv1dFrameLengthCascade() throws {
        let kernels = SelfSupervisedSpeechConfig.canonicalConvKernels
        let strides = SelfSupervisedSpeechConfig.canonicalConvStrides
        #expect(try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 400, kernels: kernels, strides: strides) == 1)
        #expect(try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 720, kernels: kernels, strides: strides) == 2)
        #expect(try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 16_000, kernels: kernels, strides: strides) == 49)
        #expect(try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 16_080, kernels: kernels, strides: strides) == 50)
        #expect(try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 32_080, kernels: kernels, strides: strides) == 100)

        #expect(throws: BasaltError.self) {
            _ = try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 399, kernels: kernels, strides: strides)
        }
        #expect(throws: BasaltError.self) {
            _ = try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 0, kernels: kernels, strides: strides)
        }
        #expect(throws: BasaltError.self) {
            _ = try SelfSupervisedSpeechCore.outputFrameLength(inputSamples: 1000, kernels: [10], strides: [5, 2])
        }
    }

    @Test("Span masking is deterministic, WavLM utterance mixing hits target SNR energy, and diversity loss bounds hold")
    func valueCoreMaskMixingAndDiversityReference() throws {
        let maskA = try SelfSupervisedSpeechCore.generateSpanMask(frameCount: 40, maskProb: 0.25, spanLength: 4, seed: 42)
        let maskB = try SelfSupervisedSpeechCore.generateSpanMask(frameCount: 40, maskProb: 0.25, spanLength: 4, seed: 42)
        #expect(maskA == maskB)
        #expect(maskA.contains(true) && maskA.contains(false))
        #expect(try SelfSupervisedSpeechCore.generateSpanMask(frameCount: 8, maskProb: 0, spanLength: 2, seed: 1) == Array(repeating: false, count: 8))
        #expect(try SelfSupervisedSpeechCore.generateSpanMask(frameCount: 8, maskProb: 1, spanLength: 2, seed: 1) == Array(repeating: true, count: 8))

        let primary = (0 ..< 64).map { Float(sin(Double($0) * 0.25)) }
        let secondary = (0 ..< 32).map { Float(cos(Double($0) * 0.37)) }
        let targetSNR: Float = 6.0
        let offset = 16
        let mixed = try SelfSupervisedSpeechCore.mixUtteranceNoise(
            primary: primary,
            secondary: secondary,
            snrDB: targetSNR,
            startOffset: offset
        )
        #expect(mixed.count == primary.count)
        for idx in 0 ..< offset {
            #expect(mixed[idx] == primary[idx])
        }
        var signalEnergy = 0.0
        var noiseEnergy = 0.0
        for idx in 0 ..< secondary.count {
            let p = Double(primary[offset + idx])
            let n = Double(mixed[offset + idx]) - p
            signalEnergy += p * p
            noiseEnergy += n * n
        }
        let measuredSNR = 10.0 * log10(signalEnergy / noiseEnergy)
        #expect(abs(measuredSNR - Double(targetSNR)) < 1e-4)

        let uniform = try SelfSupervisedSpeechCore.codebookDiversityLossReference(
            probabilities: [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]
        )
        #expect(abs(uniform.loss) < 1e-12 && abs(uniform.perplexity - 8.0) < 1e-12)
        let collapsed = try SelfSupervisedSpeechCore.codebookDiversityLossReference(
            probabilities: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
        #expect(abs(collapsed.loss - 0.75) < 1e-12 && abs(collapsed.perplexity - 2.0) < 1e-12)
    }

    @Test("Invalid SelfSupervisedSpeechConfig configurations throw BasaltError")
    func invalidConfigsRejected() throws {
        var badHeads = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        badHeads.numHeads = 3
        #expect(throws: BasaltError.self) { _ = try badHeads.validated() }

        var badGroups = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        badGroups.numCodebookGroups = 3
        #expect(throws: BasaltError.self) { _ = try badGroups.validated() }

        var badTemp = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        badTemp.contrastiveTemperature = 0
        #expect(throws: BasaltError.self) { _ = try badTemp.validated() }

        var badProb = SelfSupervisedSpeechConfig.tiny(variant: .hubert)
        badProb.maskProb = 1.5
        #expect(throws: BasaltError.self) { _ = try badProb.validated() }

        var badStages = SelfSupervisedSpeechConfig.tiny(variant: .wavLM)
        badStages.convStrides = [2]
        #expect(throws: BasaltError.self) { _ = try badStages.validated() }
    }
}

extension SelfSupervisedSpeechEncoderTests {
    @Test("wav2vec 2.0 forward shapes, Gumbel STE gradient flow, and InfoNCE plus diversity loss parity")
    func wav2Vec2ForwardSTEAndLossParity() throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        let model = try SelfSupervisedSpeechModel(config: config, seed: 101)
        let sampleLen = 64
        let expectedFrames = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: sampleLen,
            kernels: config.convKernels,
            strides: config.convStrides
        )
        let waves = Self.syntheticWaveforms(batch: 2, samples: sampleLen, seed: 202)
        let waveform = MLXArray(waves.flatMap { $0 }, [2, sampleLen])
        let encoded = model.encode(waveform: waveform)
        eval(encoded.context, encoded.convFeatures)
        #expect(encoded.convFeatures.shape == [2, expectedFrames, config.convChannels])
        #expect(encoded.context.shape == [2, expectedFrames, config.hiddenSize])

        let quantizer = try #require(model.quantizer)
        let fixedNoise = MLXRandom.gumbel(
            [2, expectedFrames, config.numCodebookGroups, config.numCodebookEntries],
            dtype: .float32,
            key: MLXRandom.key(303)
        )
        let steGradFn = valueAndGrad(model: quantizer) { q, arrays in
            let out = q(arrays[0], temperature: config.gumbelTemperature, gumbelNoise: arrays[1], useHard: true)
            let target = MLXArray.ones(out.quantized.shape, dtype: .float32)
            return [mean(square(out.quantized - target)) + out.diversityLoss, out.diversityLoss, out.groupProbabilities]
        }
        let (steVals, steGrads) = steGradFn(quantizer, [encoded.convFeatures, fixedNoise])
        eval(steVals, steGrads)
        let flatGrads = steGrads.flattened()
        let weightProjGrad = try #require(flatGrads.first { $0.0.contains("weight_proj.weight") }?.1)
        let codebookGrad = try #require(flatGrads.first { $0.0.contains("codebook") }?.1)
        #expect(sum(square(weightProjGrad)).item(Float.self) > 0)
        #expect(sum(square(codebookGrad)).item(Float.self) > 0)

        let groupProbsFlat = steVals[2].asType(.float32).asArray(Float.self)
        let groupProbs: [[Double]] = (0 ..< config.numCodebookGroups).map { g in
            let start = g * config.numCodebookEntries
            return (0 ..< config.numCodebookEntries).map { Double(groupProbsFlat[start + $0]) }
        }
        let divRef = try SelfSupervisedSpeechCore.codebookDiversityLossReference(probabilities: groupProbs)
        #expect(abs(Double(steVals[1].item(Float.self)) - divRef.loss) < 1e-5)

        let predVec: [Double] = [0.6, -0.3, 0.8, 0.1]
        let posVec: [Double] = [0.5, -0.2, 0.9, 0.2]
        let negVecs: [[Double]] = [[-0.5, 0.4, -0.7, 0.3], [0.0, 0.0, 0.0, 0.0], [0.2, 0.9, -0.1, -0.6]]
        let infoRef = try SelfSupervisedSpeechCore.contrastiveInfoNCEReference(
            predicted: predVec,
            positive: posVec,
            negatives: negVecs,
            temperature: 0.1
        )
        let infoMLX = SelfSupervisedSpeechModel.contrastiveInfoNCELoss(
            predicted: MLXArray(predVec.map(Float.init), [1, 4]),
            positive: MLXArray(posVec.map(Float.init), [1, 4]),
            negatives: MLXArray(negVecs.flatMap { $0.map(Float.init) }, [1, 3, 4]),
            temperature: 0.1
        )
        eval(infoMLX)
        #expect(abs(Double(infoMLX.item(Float.self)) - infoRef) < 1e-4)
    }

    @Test("wav2vec 2.0 valueAndGrad training decreases total contrastive plus diversity loss")
    func wav2Vec2TrainingDecreasesLoss() throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        let model = try SelfSupervisedSpeechModel(config: config, seed: 109)
        let trainer = try SelfSupervisedSpeechTrainer(config: config)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        let waves = Self.syntheticWaveforms(batch: 2, samples: 64, seed: 209)
        let waveform = MLXArray(waves.flatMap { $0 }, [2, 64])
        var firstLoss: Float = 0
        var lastLoss: Float = 0
        for step in 0 ..< 12 {
            let result = try trainer.trainingStep(model: model, waveform: waveform, seed: 777, optimizer: optimizer)
            #expect(result.totalLoss.isFinite && result.maskedFrameCount > 0)
            if step == 0 { firstLoss = result.totalLoss }
            lastLoss = result.totalLoss
        }
        #expect(lastLoss < firstLoss)
    }

    @Test("HuBERT masked cluster cross-entropy ignores unmasked frames and validates cluster ID bounds before narrowing")
    func hubertMaskedCEIgnoresUnmaskedAndValidatesBounds() throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: .hubert)
        let model = try SelfSupervisedSpeechModel(config: config, seed: 404)
        let frames = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: 64,
            kernels: config.convKernels,
            strides: config.convStrides
        )
        let waves = Self.syntheticWaveforms(batch: 2, samples: 64, seed: 505)
        let waveform = MLXArray(waves.flatMap { $0 }, [2, 64])
        let explicitMask: [[Bool]] = (0 ..< 2).map { _ in (0 ..< frames).map { $0 % 3 == 0 } }
        let targetsA: [[Int]] = (0 ..< 2).map { b in (0 ..< frames).map { ($0 + b) % config.numClusterTargets } }
        let targetsB: [[Int]] = (0 ..< 2).map { b in
            (0 ..< frames).map { idx in explicitMask[b][idx] ? targetsA[b][idx] : (targetsA[b][idx] + 5) % config.numClusterTargets }
        }
        let maskMLX = MLXArray(explicitMask.flatMap { $0 }, [2, frames])
        let lossA = model.maskedClusterObjective(
            waveform: waveform,
            frameMask: maskMLX,
            clusterTargets: MLXArray(targetsA.flatMap { $0.map(Int32.init) }, [2, frames])
        )[0]
        let lossB = model.maskedClusterObjective(
            waveform: waveform,
            frameMask: maskMLX,
            clusterTargets: MLXArray(targetsB.flatMap { $0.map(Int32.init) }, [2, frames])
        )[0]
        eval(lossA, lossB)
        #expect(abs(lossA.item(Float.self) - lossB.item(Float.self)) < 1e-6)

        let trainer = try SelfSupervisedSpeechTrainer(config: config)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        var oobTargets = targetsA
        oobTargets[0][0] = config.numClusterTargets
        #expect(throws: BasaltError.self) {
            _ = try trainer.trainingStep(model: model, waveform: waveform, clusterTargets: oobTargets, frameMasks: explicitMask, optimizer: optimizer)
        }
        var negTargets = targetsA
        negTargets[0][1] = -1
        #expect(throws: BasaltError.self) {
            _ = try trainer.trainingStep(model: model, waveform: waveform, clusterTargets: negTargets, frameMasks: explicitMask, optimizer: optimizer)
        }
    }
}

extension SelfSupervisedSpeechEncoderTests {
    @Test("HuBERT valueAndGrad training decreases masked cluster cross-entropy loss")
    func hubertTrainingDecreasesLoss() throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: .hubert)
        let model = try SelfSupervisedSpeechModel(config: config, seed: 414)
        let frames = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: 64,
            kernels: config.convKernels,
            strides: config.convStrides
        )
        let waves = Self.syntheticWaveforms(batch: 2, samples: 64, seed: 515)
        let waveform = MLXArray(waves.flatMap { $0 }, [2, 64])
        let explicitMask: [[Bool]] = (0 ..< 2).map { _ in (0 ..< frames).map { $0 % 3 == 0 } }
        let targets: [[Int]] = (0 ..< 2).map { b in (0 ..< frames).map { ($0 + b) % config.numClusterTargets } }
        let trainer = try SelfSupervisedSpeechTrainer(config: config)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        var firstLoss: Float = 0
        var lastLoss: Float = 0
        for step in 0 ..< 12 {
            let result = try trainer.trainingStep(
                model: model,
                waveform: waveform,
                clusterTargets: targets,
                frameMasks: explicitMask,
                seed: 606,
                optimizer: optimizer
            )
            #expect(result.totalLoss.isFinite)
            if step == 0 { firstLoss = result.totalLoss }
            lastLoss = result.totalLoss
        }
        #expect(lastLoss < firstLoss)
    }

    @Test("WavLM gated relative position bias alters attention logits and utterance-mixed denoising training decreases loss")
    func wavLMGatedAttentionAndDenoisingTraining() throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: .wavLM)
        let attention = try WavLMGatedRelPosAttention(
            hiddenSize: config.hiddenSize,
            numHeads: config.numHeads,
            numBuckets: config.gatedRelPosBuckets
        )
        let probe = MLXRandom.normal([2, 10, config.hiddenSize], key: MLXRandom.key(808)).asType(.float32)
        let gatedLogits = attention.attentionLogits(probe, applyGatedRelPosBias: true)
        let ungatedLogits = attention.attentionLogits(probe, applyGatedRelPosBias: false)
        let maxDiff = MLX.max(MLX.abs(gatedLogits - ungatedLogits))
        eval(maxDiff)
        #expect(maxDiff.item(Float.self) > 1e-4)

        let model = try SelfSupervisedSpeechModel(config: config, seed: 909)
        let trainer = try SelfSupervisedSpeechTrainer(config: config)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        let frames = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: 64,
            kernels: config.convKernels,
            strides: config.convStrides
        )
        let clean = Self.syntheticWaveforms(batch: 2, samples: 64, seed: 1001)
        let noise = Self.syntheticWaveforms(batch: 2, samples: 32, seed: 1002)
        let targets: [[Int]] = (0 ..< 2).map { b in (0 ..< frames).map { ($0 * 2 + b) % config.numClusterTargets } }
        let batch = WavLMDenoisingBatch(
            cleanWaveforms: clean,
            noiseWaveforms: noise,
            clusterTargets: targets,
            snrDB: 5.0,
            startOffset: 8,
            seed: 1003
        )
        var firstLoss: Float = 0
        var lastLoss: Float = 0
        for step in 0 ..< 12 {
            let result = try trainer.wavLMDenoisingStep(model: model, batch: batch, optimizer: optimizer)
            #expect(result.totalLoss.isFinite && result.maskedFrameCount > 0)
            if step == 0 { firstLoss = result.totalLoss }
            lastLoss = result.totalLoss
        }
        #expect(lastLoss < firstLoss)
    }

    @Test("NaN waveform input throws without mutating model parameters across all variants",
          arguments: SelfSupervisedSpeechVariant.allCases)
    func nanWaveformDoesNotMutateParameters(variant: SelfSupervisedSpeechVariant) throws {
        let config = SelfSupervisedSpeechConfig.tiny(variant: variant)
        let model = try SelfSupervisedSpeechModel(config: config, seed: 1200)
        let trainer = try SelfSupervisedSpeechTrainer(config: config)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        let frames = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: 64,
            kernels: config.convKernels,
            strides: config.convStrides
        )
        var waves = Self.syntheticWaveforms(batch: 2, samples: 64, seed: 1201)
        waves[0][7] = .nan
        let badWaveform = MLXArray(waves.flatMap { $0 }, [2, 64])
        let targets: [[Int]]? = variant == .wav2Vec2
            ? nil
            : (0 ..< 2).map { _ in Array(repeating: 0, count: frames) }

        let before = Self.snapshotBitPatterns(model)
        #expect(throws: BasaltError.self) {
            _ = try trainer.trainingStep(
                model: model,
                waveform: badWaveform,
                clusterTargets: targets,
                seed: 1202,
                optimizer: optimizer
            )
        }
        let after = Self.snapshotBitPatterns(model)
        #expect(before == after)
    }

    @Test("Span mask handles Int.max spanLength without overflow and trainer rejects extreme numNegatives")
    func spanMaskAndNegativeIndexOverflowGuards() throws {
        let mask = try SelfSupervisedSpeechCore.generateSpanMask(
            frameCount: 2,
            maskProb: 0.5,
            spanLength: Int.max,
            seed: 0
        )
        #expect(mask.count == 2)
        #expect(mask.contains(true))

        var hugeNeg = SelfSupervisedSpeechConfig.tiny(variant: .wav2Vec2)
        hugeNeg.numNegatives = Int.max
        #expect(throws: BasaltError.self) {
            _ = try hugeNeg.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try SelfSupervisedSpeechTrainer(config: hugeNeg)
        }
    }
}
