import Foundation

public enum SelfSupervisedSpeechVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case wav2Vec2
    case hubert
    case wavLM
}

public struct SelfSupervisedSpeechConfig: Sendable, Codable, Equatable {
    public static let canonicalConvKernels: [Int] = [10, 3, 3, 3, 3, 2, 2]
    public static let canonicalConvStrides: [Int] = [5, 2, 2, 2, 2, 2, 2]
    public static let maxNegatives = 4096

    public var variant: SelfSupervisedSpeechVariant
    public var convChannels: Int
    public var convKernels: [Int]
    public var convStrides: [Int]
    public var hiddenSize: Int
    public var numLayers: Int
    public var numHeads: Int
    public var numCodebookGroups: Int
    public var numCodebookEntries: Int
    public var numClusterTargets: Int
    public var gumbelTemperature: Float
    public var diversityWeight: Float
    public var maskProb: Float
    public var maskSpanLength: Int
    public var numNegatives: Int
    public var contrastiveTemperature: Float
    public var gatedRelPosBuckets: Int

    public init(
        variant: SelfSupervisedSpeechVariant = .wav2Vec2,
        convChannels: Int = 512,
        hiddenSize: Int = 768,
        numLayers: Int = 12,
        numHeads: Int = 12
    ) {
        self.variant = variant
        self.convChannels = convChannels
        self.convKernels = Self.canonicalConvKernels
        self.convStrides = Self.canonicalConvStrides
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.numCodebookGroups = 2
        self.numCodebookEntries = 320
        self.numClusterTargets = 100
        self.gumbelTemperature = 2.0
        self.diversityWeight = 0.1
        self.maskProb = 0.065
        self.maskSpanLength = 10
        self.numNegatives = 100
        self.contrastiveTemperature = 0.1
        self.gatedRelPosBuckets = 320
    }

    public static func tiny(variant: SelfSupervisedSpeechVariant) -> SelfSupervisedSpeechConfig {
        var config = SelfSupervisedSpeechConfig(
            variant: variant,
            convChannels: 16,
            hiddenSize: 16,
            numLayers: 2,
            numHeads: 2
        )
        config.convKernels = [4, 3]
        config.convStrides = [2, 2]
        config.numCodebookGroups = 2
        config.numCodebookEntries = 8
        config.numClusterTargets = 12
        config.gumbelTemperature = 1.0
        config.diversityWeight = 0.1
        config.maskProb = 0.35
        config.maskSpanLength = 2
        config.numNegatives = 4
        config.contrastiveTemperature = 0.1
        config.gatedRelPosBuckets = 8
        return config
    }

    public func validated() throws(BasaltError) -> SelfSupervisedSpeechConfig {
        try validateArchitecture()
        try validateConvStages()
        try validateObjectives()
        return self
    }

    private func validateArchitecture() throws(BasaltError) {
        guard convChannels > 0, hiddenSize > 0, numLayers > 0, numHeads > 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: convChannels, hiddenSize, numLayers, and numHeads must be positive"
            )
        }
        guard hiddenSize % numHeads == 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: hiddenSize \(hiddenSize) must be divisible by numHeads \(numHeads)"
            )
        }
        guard gatedRelPosBuckets > 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: gatedRelPosBuckets must be positive"
            )
        }
    }

    private func validateConvStages() throws(BasaltError) {
        guard !convKernels.isEmpty, convKernels.count == convStrides.count else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: convKernels and convStrides must be non-empty and match in length"
            )
        }
        var totalStride = 1
        for (kernel, stride) in zip(convKernels, convStrides) {
            guard kernel > 0, stride > 0 else {
                throw .invalidRequestStructure(
                    details: "self-supervised speech: conv kernel \(kernel) and stride \(stride) must be positive"
                )
            }
            let (product, overflow) = totalStride.multipliedReportingOverflow(by: stride)
            guard !overflow else {
                throw .invalidRequestStructure(
                    details: "self-supervised speech: total convolutional stride overflows Int"
                )
            }
            totalStride = product
        }
    }

    private func validateObjectives() throws(BasaltError) {
        guard numCodebookGroups > 0, numCodebookEntries >= 2 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: numCodebookGroups must be > 0 and numCodebookEntries >= 2"
            )
        }
        guard hiddenSize % numCodebookGroups == 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: hiddenSize \(hiddenSize) must be divisible by numCodebookGroups \(numCodebookGroups)"
            )
        }
        let (_, gvOverflow) = numCodebookGroups.multipliedReportingOverflow(by: numCodebookEntries)
        guard !gvOverflow else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: numCodebookGroups * numCodebookEntries overflows Int"
            )
        }
        guard numClusterTargets >= 2, numClusterTargets <= Int(Int32.max) else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: numClusterTargets must be in 2...\(Int32.max)"
            )
        }
        guard gumbelTemperature.isFinite, gumbelTemperature > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: gumbelTemperature must be finite and positive")
        }
        guard diversityWeight.isFinite, diversityWeight >= 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: diversityWeight must be finite and non-negative")
        }
        guard maskProb.isFinite, maskProb >= 0, maskProb <= 1, maskSpanLength > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: maskProb must be in 0...1 and maskSpanLength > 0")
        }
        guard numNegatives > 0, numNegatives <= Self.maxNegatives, contrastiveTemperature.isFinite, contrastiveTemperature > 0 else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: numNegatives must be in 1...\(Self.maxNegatives) and contrastiveTemperature finite and > 0"
            )
        }
    }
}

public enum SelfSupervisedSpeechCore: Sendable {
    public static let maxFrameCount = 1_048_576
    public static func outputFrameLength(
        inputSamples: Int,
        kernels: [Int],
        strides: [Int]
    ) throws(BasaltError) -> Int {
        guard inputSamples > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: inputSamples must be positive")
        }
        guard !kernels.isEmpty, kernels.count == strides.count else {
            throw .invalidRequestStructure(details: "self-supervised speech: kernels and strides must be non-empty and equal length")
        }
        var length = inputSamples
        for (kernel, stride) in zip(kernels, strides) {
            guard kernel > 0, stride > 0 else {
                throw .invalidRequestStructure(details: "self-supervised speech: kernel and stride must be positive")
            }
            guard length >= kernel else {
                throw .invalidRequestStructure(
                    details: "self-supervised speech: length \(length) is smaller than conv kernel \(kernel)"
                )
            }
            let (diff, subOverflow) = length.subtractingReportingOverflow(kernel)
            let (next, addOverflow) = (diff / stride).addingReportingOverflow(1)
            guard !subOverflow, !addOverflow, next > 0 else {
                throw .invalidRequestStructure(details: "self-supervised speech: frame length arithmetic overflowed")
            }
            length = next
        }
        return length
    }

    public static func generateSpanMask(
        frameCount: Int,
        maskProb: Float,
        spanLength: Int,
        seed: UInt64
    ) throws(BasaltError) -> [Bool] {
        guard frameCount > 0, frameCount <= Self.maxFrameCount else {
            throw .invalidRequestStructure(details: "self-supervised speech: frameCount must be in 1...\(Self.maxFrameCount)")
        }
        guard maskProb.isFinite, maskProb >= 0, maskProb <= 1 else {
            throw .invalidRequestStructure(details: "self-supervised speech: maskProb must be in 0...1")
        }
        guard spanLength > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: spanLength must be positive")
        }
        if maskProb == 0 {
            return Array(repeating: false, count: frameCount)
        }
        if maskProb == 1 {
            return Array(repeating: true, count: frameCount)
        }
        let rawSpans = (Double(frameCount) * Double(maskProb) / Double(spanLength)).rounded(.toNearestOrAwayFromZero)
        let spanCount = min(frameCount, max(1, Int(rawSpans)))
        var candidates = Array(0 ..< frameCount)
        var rng = SplitMix64(seed: seed)
        for index in 0 ..< spanCount {
            let remaining = frameCount - index
            let pick = index + Int(rng.next() % UInt64(remaining))
            candidates.swapAt(index, pick)
        }
        var mask = Array(repeating: false, count: frameCount)
        for index in 0 ..< spanCount {
            let start = candidates[index]
            let end = start + min(spanLength, frameCount - start)
            for pos in start ..< end {
                mask[pos] = true
            }
        }
        return mask
    }

    public static func mixUtteranceNoise(
        primary: [Float],
        secondary: [Float],
        snrDB: Float,
        startOffset: Int
    ) throws(BasaltError) -> [Float] {
        guard !primary.isEmpty, !secondary.isEmpty else {
            throw .invalidRequestStructure(details: "self-supervised speech: primary and secondary waveforms must be non-empty")
        }
        guard snrDB.isFinite else {
            throw .invalidRequestStructure(details: "self-supervised speech: snrDB must be finite")
        }
        guard startOffset >= 0, startOffset < primary.count else {
            throw .invalidRequestStructure(
                details: "self-supervised speech: startOffset \(startOffset) out of bounds for length \(primary.count)"
            )
        }
        guard primary.allSatisfy(\.isFinite), secondary.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "self-supervised speech: waveforms must contain only finite samples")
        }
        let mixLength = min(secondary.count, primary.count - startOffset)
        var primaryEnergy = 0.0
        var secondaryEnergy = 0.0
        for idx in 0 ..< mixLength {
            let p = Double(primary[startOffset + idx])
            let s = Double(secondary[idx])
            primaryEnergy += p * p
            secondaryEnergy += s * s
        }
        let scale: Double
        if primaryEnergy > 0, secondaryEnergy > 0 {
            let noiseRatio = pow(10.0, -Double(snrDB) / 10.0)
            scale = sqrt((primaryEnergy * noiseRatio) / secondaryEnergy)
        } else {
            scale = 0.0
        }
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "self-supervised speech: computed mixing scale is non-finite")
        }
        var mixed = primary
        for idx in 0 ..< mixLength {
            let combined = Float(Double(primary[startOffset + idx]) + scale * Double(secondary[idx]))
            guard combined.isFinite else {
                throw .invalidRequestStructure(details: "self-supervised speech: mixed waveform overflowed Float")
            }
            mixed[startOffset + idx] = combined
        }
        return mixed
    }
}

public extension SelfSupervisedSpeechCore {
    static func codebookDiversityLossReference(
        probabilities: [[Double]]
    ) throws(BasaltError) -> (loss: Double, perplexity: Double) {
        guard !probabilities.isEmpty else {
            throw .invalidRequestStructure(details: "self-supervised speech: probabilities must have at least one group")
        }
        let entries = probabilities[0].count
        guard entries > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: codebook group must be non-empty")
        }
        let groups = probabilities.count
        var perplexitySum = 0.0
        for group in probabilities {
            guard group.count == entries else {
                throw .invalidRequestStructure(details: "self-supervised speech: all codebook groups must share entry count")
            }
            var probSum = 0.0
            for prob in group {
                guard prob.isFinite, prob >= 0 else {
                    throw .invalidRequestStructure(details: "self-supervised speech: probabilities must be finite and non-negative")
                }
                probSum += prob
            }
            guard probSum > 0, abs(probSum - 1.0) <= 1e-3 else {
                throw .invalidRequestStructure(details: "self-supervised speech: each group must sum to 1.0")
            }
            var entropy = 0.0
            for prob in group {
                let p = prob / probSum
                if p > 0 {
                    entropy -= p * log(p)
                }
            }
            perplexitySum += exp(entropy)
        }
        let maxPerplexity = Double(groups * entries)
        let loss = (maxPerplexity - perplexitySum) / maxPerplexity
        return (loss: loss, perplexity: perplexitySum)
    }

    static func contrastiveInfoNCEReference(
        predicted: [Double],
        positive: [Double],
        negatives: [[Double]],
        temperature: Double
    ) throws(BasaltError) -> Double {
        guard !predicted.isEmpty, positive.count == predicted.count, !negatives.isEmpty else {
            throw .invalidRequestStructure(details: "self-supervised speech: invalid vector dimensions for InfoNCE")
        }
        guard temperature.isFinite, temperature > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: temperature must be finite and positive")
        }
        let posSim = try cosineSimilarityReference(predicted, positive)
        var logits: [Double] = [posSim / temperature]
        logits.reserveCapacity(negatives.count + 1)
        for neg in negatives {
            guard neg.count == predicted.count else {
                throw .invalidRequestStructure(details: "self-supervised speech: negative vector dimension mismatch")
            }
            let negSim = try cosineSimilarityReference(predicted, neg)
            logits.append(negSim / temperature)
        }
        let maxLogit = logits.max() ?? 0.0
        var sumExp = 0.0
        for logit in logits {
            sumExp += exp(logit - maxLogit)
        }
        return (maxLogit + log(sumExp)) - logits[0]
    }

    private static func cosineSimilarityReference(
        _ lhs: [Double],
        _ rhs: [Double]
    ) throws(BasaltError) -> Double {
        var dot = 0.0
        var lhsNormSq = 0.0
        var rhsNormSq = 0.0
        for (a, b) in zip(lhs, rhs) {
            guard a.isFinite, b.isFinite else {
                throw .invalidRequestStructure(details: "self-supervised speech: vectors must be finite")
            }
            dot += a * b
            lhsNormSq += a * a
            rhsNormSq += b * b
        }
        let denom = sqrt(max(lhsNormSq, 1e-12)) * sqrt(max(rhsNormSq, 1e-12))
        return dot / denom
    }
}
