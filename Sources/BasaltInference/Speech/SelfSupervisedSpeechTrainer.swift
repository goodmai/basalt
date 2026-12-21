import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct SelfSupervisedSpeechStepResult: Sendable, Equatable {
    public let totalLoss: Float
    public let primaryLoss: Float
    public let diversityLoss: Float
    public let perplexity: Float
    public let maskedFrameCount: Int
}

public struct WavLMDenoisingBatch: Sendable {
    public let cleanWaveforms: [[Float]]
    public let noiseWaveforms: [[Float]]
    public let clusterTargets: [[Int]]
    public let snrDB: Float
    public let startOffset: Int
    public let seed: UInt64

    public init(
        cleanWaveforms: [[Float]],
        noiseWaveforms: [[Float]],
        clusterTargets: [[Int]],
        snrDB: Float,
        startOffset: Int = 0,
        seed: UInt64 = 816
    ) {
        self.cleanWaveforms = cleanWaveforms
        self.noiseWaveforms = noiseWaveforms
        self.clusterTargets = clusterTargets
        self.snrDB = snrDB
        self.startOffset = startOffset
        self.seed = seed
    }
}

public struct SelfSupervisedSpeechTrainer: Sendable {
    public let config: SelfSupervisedSpeechConfig
    public let maxGradNorm: Float

    public init(config: SelfSupervisedSpeechConfig, maxGradNorm: Float = 5.0) throws(BasaltError) {
        let valid = try config.validated()
        guard maxGradNorm.isFinite, maxGradNorm > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: maxGradNorm must be finite and positive")
        }
        self.config = valid
        self.maxGradNorm = maxGradNorm
    }

    public func trainingStep(
        model: SelfSupervisedSpeechModel,
        waveform: MLXArray,
        clusterTargets: [[Int]]? = nil,
        frameMasks: [[Bool]]? = nil,
        seed: UInt64 = 816,
        optimizer: some Optimizer
    ) throws(BasaltError) -> SelfSupervisedSpeechStepResult {
        guard model.config == config else {
            throw .invalidRequestStructure(details: "self-supervised speech: model config does not match trainer config")
        }
        let (wf32, batchSize, frameCount) = try validatedWaveform(waveform)
        let (maskArray, maskedCount) = try resolveMasks(
            explicitMasks: frameMasks,
            batchSize: batchSize,
            frameCount: frameCount,
            seed: seed
        )
        let (values, grads) = try evaluateObjective(
            model: model,
            waveform: wf32,
            maskArray: maskArray,
            clusterTargets: clusterTargets,
            seed: seed
        )
        eval(values, grads)
        let totalLoss = values[0].item(Float.self)
        let primaryLoss = values[1].item(Float.self)
        let diversityLoss = values[2].item(Float.self)
        let perplexity = values[3].item(Float.self)
        guard totalLoss.isFinite, primaryLoss.isFinite, diversityLoss.isFinite, perplexity.isFinite else {
            throw .nonFiniteLogits
        }
        let (clippedGrads, gradNorm) = clipGradNorm(gradients: grads, maxNorm: maxGradNorm)
        eval(gradNorm)
        guard gradNorm.item(Float.self).isFinite else {
            throw .nonFiniteLogits
        }
        optimizer.update(model: model, gradients: clippedGrads)
        eval(model, optimizer)
        return SelfSupervisedSpeechStepResult(
            totalLoss: totalLoss,
            primaryLoss: primaryLoss,
            diversityLoss: diversityLoss,
            perplexity: perplexity,
            maskedFrameCount: maskedCount
        )
    }

    public func wavLMDenoisingStep(
        model: SelfSupervisedSpeechModel,
        batch: WavLMDenoisingBatch,
        optimizer: some Optimizer
    ) throws(BasaltError) -> SelfSupervisedSpeechStepResult {
        guard config.variant == .wavLM else {
            throw .invalidRequestStructure(details: "self-supervised speech: wavLMDenoisingStep requires .wavLM variant")
        }
        guard !batch.cleanWaveforms.isEmpty, batch.cleanWaveforms.count == batch.noiseWaveforms.count else {
            throw .invalidRequestStructure(details: "self-supervised speech: clean and noise batch sizes must match")
        }
        let sampleLen = batch.cleanWaveforms[0].count
        guard sampleLen > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: clean waveforms must be non-empty")
        }
        var flatMixed: [Float] = []
        flatMixed.reserveCapacity(batch.cleanWaveforms.count * sampleLen)
        for (clean, noise) in zip(batch.cleanWaveforms, batch.noiseWaveforms) {
            guard clean.count == sampleLen else {
                throw .invalidRequestStructure(details: "self-supervised speech: all waveforms in batch must share length")
            }
            let mixed = try SelfSupervisedSpeechCore.mixUtteranceNoise(
                primary: clean,
                secondary: noise,
                snrDB: batch.snrDB,
                startOffset: batch.startOffset
            )
            flatMixed.append(contentsOf: mixed)
        }
        let noisyTensor = MLXArray(flatMixed, [batch.cleanWaveforms.count, sampleLen])
        return try trainingStep(
            model: model,
            waveform: noisyTensor,
            clusterTargets: batch.clusterTargets,
            seed: batch.seed,
            optimizer: optimizer
        )
    }
}

private extension SelfSupervisedSpeechTrainer {
    func evaluateObjective(
        model: SelfSupervisedSpeechModel,
        waveform: MLXArray,
        maskArray: MLXArray,
        clusterTargets: [[Int]]?,
        seed: UInt64
    ) throws(BasaltError) -> ([MLXArray], ModuleParameters) {
        let batchSize = maskArray.dim(0)
        let frameCount = maskArray.dim(1)
        switch config.variant {
        case .wav2Vec2:
            let negIdx = try buildNegativeIndices(batchSize: batchSize, frameCount: frameCount, seed: seed ^ 0xA5A5_5A5A)
            let gumbelNoise = MLXRandom.gumbel(
                [batchSize, frameCount, config.numCodebookGroups, config.numCodebookEntries],
                dtype: .float32,
                key: MLXRandom.key(seed ^ 0x51A7_9E37)
            )
            let stepFn = valueAndGrad(model: model) { mod, arrays in
                mod.wav2Vec2Objective(
                    waveform: arrays[0],
                    frameMask: arrays[1],
                    negativeIndices: arrays[2],
                    gumbelNoise: arrays[3]
                )
            }
            return stepFn(model, [waveform, maskArray, negIdx, gumbelNoise])
        case .hubert, .wavLM:
            let targets = try validatedClusterTargets(clusterTargets, batchSize: batchSize, frameCount: frameCount)
            let stepFn = valueAndGrad(model: model) { mod, arrays in
                mod.maskedClusterObjective(
                    waveform: arrays[0],
                    frameMask: arrays[1],
                    clusterTargets: arrays[2]
                )
            }
            return stepFn(model, [waveform, maskArray, targets])
        }
    }
}

private extension SelfSupervisedSpeechTrainer {
    func validatedWaveform(
        _ waveform: MLXArray
    ) throws(BasaltError) -> (MLXArray, Int, Int) {
        guard waveform.ndim == 2, waveform.dim(0) > 0, waveform.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: expected waveform shape [B, T_samples], got \(waveform.shape)"
            )
        }
        let wf32 = waveform.asType(.float32)
        let finite = MLX.all(MLX.isFinite(wf32))
        eval(finite)
        guard finite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "self-supervised speech: waveform contains non-finite values")
        }
        let frameCount = try SelfSupervisedSpeechCore.outputFrameLength(
            inputSamples: wf32.dim(1),
            kernels: config.convKernels,
            strides: config.convStrides
        )
        return (wf32, wf32.dim(0), frameCount)
    }

    func resolveMasks(
        explicitMasks: [[Bool]]?,
        batchSize: Int,
        frameCount: Int,
        seed: UInt64
    ) throws(BasaltError) -> (MLXArray, Int) {
        let rows: [[Bool]]
        if let explicitMasks {
            guard explicitMasks.count == batchSize else {
                throw .invalidRequestStructure(details: "self-supervised speech: frameMasks batch size mismatch")
            }
            for row in explicitMasks {
                guard row.count == frameCount else {
                    throw .invalidRequestStructure(details: "self-supervised speech: frameMasks frame count mismatch")
                }
            }
            rows = explicitMasks
        } else {
            var generated: [[Bool]] = []
            generated.reserveCapacity(batchSize)
            for batchIdx in 0 ..< batchSize {
                let row = try SelfSupervisedSpeechCore.generateSpanMask(
                    frameCount: frameCount,
                    maskProb: config.maskProb,
                    spanLength: config.maskSpanLength,
                    seed: seed &+ UInt64(batchIdx) &* 0x9E37_79B9_7F4A_7C15
                )
                generated.append(row)
            }
            rows = generated
        }
        var flat: [Bool] = []
        flat.reserveCapacity(batchSize * frameCount)
        var maskedCount = 0
        for row in rows {
            for value in row {
                flat.append(value)
                if value { maskedCount += 1 }
            }
        }
        return (MLXArray(flat, [batchSize, frameCount]), maskedCount)
    }

    func validatedClusterTargets(
        _ clusterTargets: [[Int]]?,
        batchSize: Int,
        frameCount: Int
    ) throws(BasaltError) -> MLXArray {
        guard let clusterTargets, clusterTargets.count == batchSize else {
            throw .invalidRequestStructure(details: "self-supervised speech: clusterTargets required with shape [B, T]")
        }
        var flat: [Int32] = []
        flat.reserveCapacity(batchSize * frameCount)
        for row in clusterTargets {
            guard row.count == frameCount else {
                throw .invalidRequestStructure(
                    details: "self-supervised speech: clusterTargets frame count \(row.count) != \(frameCount)"
                )
            }
            for clusterID in row {
                guard clusterID >= 0, clusterID < config.numClusterTargets, clusterID <= Int(Int32.max) else {
                    throw .invalidRequestStructure(
                        details: "self-supervised speech: cluster ID \(clusterID) out of bounds 0..<\(config.numClusterTargets)"
                    )
                }
                flat.append(Int32(clusterID))
            }
        }
        return MLXArray(flat, [batchSize, frameCount])
    }

    func buildNegativeIndices(
        batchSize: Int,
        frameCount: Int,
        seed: UInt64
    ) throws(BasaltError) -> MLXArray {
        let negCount = config.numNegatives
        let (bf, o1) = batchSize.multipliedReportingOverflow(by: frameCount)
        let (totalElements, o2) = bf.multipliedReportingOverflow(by: negCount)
        guard !o1, !o2, totalElements <= 16_777_216 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: negative index buffer \(batchSize)x\(frameCount)x\(negCount) exceeds 16777216 elements"
            )
        }
        var flat: [Int32] = []
        flat.reserveCapacity(totalElements)
        var rng = SplitMix64(seed: seed)
        for _ in 0 ..< batchSize {
            for frame in 0 ..< frameCount {
                for _ in 0 ..< negCount {
                    if frameCount <= 1 {
                        flat.append(0)
                    } else {
                        var candidate = Int(rng.next() % UInt64(frameCount - 1))
                        if candidate >= frame { candidate += 1 }
                        flat.append(Int32(candidate))
                    }
                }
            }
        }
        return MLXArray(flat, [batchSize, frameCount, negCount])
    }
}
