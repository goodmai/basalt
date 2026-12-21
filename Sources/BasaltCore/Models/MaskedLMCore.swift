import Foundation

public struct MaskedLMConfiguration: Sendable, Codable, Equatable {
    public var vocabSize: Int
    public var hiddenSize: Int
    public var maskTokenID: Int32
    public var maskProbability: Double = 0.15
    public var replaceMaskRatio: Double = 0.80
    public var randomTokenRatio: Double = 0.10
    public var layerNormEps: Float = 1e-12
    public var ignoreIndex: Int32 = -100
    public var tieWordEmbeddings: Bool = true

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case maskTokenID = "mask_token_id"
        case maskProbability = "mask_probability"
        case replaceMaskRatio = "replace_mask_ratio"
        case randomTokenRatio = "random_token_ratio"
        case layerNormEps = "layer_norm_eps"
        case ignoreIndex = "ignore_index"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(
        vocabSize: Int,
        hiddenSize: Int,
        maskTokenID: Int32,
        tieWordEmbeddings: Bool = true,
        configure: (inout Self) -> Void = { _ in }
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.maskTokenID = maskTokenID
        self.tieWordEmbeddings = tieWordEmbeddings
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.vocabSize = try container.decode(Int.self, forKey: .vocabSize)
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.maskTokenID = try container.decode(Int32.self, forKey: .maskTokenID)
        self.maskProbability = try container.decodeIfPresent(Double.self, forKey: .maskProbability) ?? 0.15
        self.replaceMaskRatio = try container.decodeIfPresent(Double.self, forKey: .replaceMaskRatio) ?? 0.80
        self.randomTokenRatio = try container.decodeIfPresent(Double.self, forKey: .randomTokenRatio) ?? 0.10
        self.layerNormEps = try container.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-12
        self.ignoreIndex = try container.decodeIfPresent(Int32.self, forKey: .ignoreIndex) ?? -100
        self.tieWordEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
    }

    public func validated() throws(BasaltError) -> Self {
        guard vocabSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "vocab_size must be positive, got \(vocabSize)"
            )
        }
        guard hiddenSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "hidden_size must be positive, got \(hiddenSize)"
            )
        }
        guard maskTokenID >= 0, Int(maskTokenID) < vocabSize else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "mask_token_id (\(maskTokenID)) must be in [0, \(vocabSize))"
            )
        }
        guard layerNormEps.isFinite, layerNormEps > 0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "layer_norm_eps must be finite and positive, got \(layerNormEps)"
            )
        }
        guard ignoreIndex < 0 || Int(ignoreIndex) >= vocabSize else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "ignore_index (\(ignoreIndex)) must not overlap vocabulary range [0, \(vocabSize))"
            )
        }
        try validateMaskingRatios()
        return self
    }

    private func validateMaskingRatios() throws(BasaltError) {
        guard maskProbability.isFinite, maskProbability > 0.0, maskProbability <= 1.0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "mask_probability must be in (0, 1], got \(maskProbability)"
            )
        }
        guard replaceMaskRatio.isFinite, replaceMaskRatio >= 0.0, replaceMaskRatio <= 1.0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "replace_mask_ratio must be in [0, 1], got \(replaceMaskRatio)"
            )
        }
        guard randomTokenRatio.isFinite, randomTokenRatio >= 0.0, randomTokenRatio <= 1.0 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "random_token_ratio must be in [0, 1], got \(randomTokenRatio)"
            )
        }
        guard replaceMaskRatio + randomTokenRatio <= 1.0 + 1e-12 else {
            throw .modelConfigurationInvalid(
                path: "masked_lm",
                reason: "replace_mask_ratio + random_token_ratio must be <= 1.0"
            )
        }
    }
}

public struct MaskedLMBatch: Sendable, Codable, Equatable {
    public let maskedTokenIDs: [[Int32]]
    public let labels: [[Int32]]
    public let maskedCount: Int

    public init(maskedTokenIDs: [[Int32]], labels: [[Int32]], maskedCount: Int) {
        self.maskedTokenIDs = maskedTokenIDs
        self.labels = labels
        self.maskedCount = maskedCount
    }
}

public enum MaskedLMMasker: Sendable {
    private struct RandomVocabSampler {
        let vocabSize: Int
        let excluded: Set<Int32>
        let allowedPool: [Int32]?

        init(vocabSize: Int, excluded: Set<Int32>) {
            self.vocabSize = vocabSize
            self.excluded = excluded
            if excluded.count * 2 >= vocabSize {
                var pool: [Int32] = []
                pool.reserveCapacity(max(0, vocabSize - excluded.count))
                for rawID in 0 ..< vocabSize {
                    let tokenID = Int32(rawID)
                    if !excluded.contains(tokenID) {
                        pool.append(tokenID)
                    }
                }
                self.allowedPool = pool
            } else {
                self.allowedPool = nil
            }
        }

        func sample(using rng: inout SplitMix64) throws(BasaltError) -> Int32 {
            if let allowedPool {
                guard !allowedPool.isEmpty else {
                    throw .modelConfigurationInvalid(
                        path: "masked_lm",
                        reason: "no non-special vocabulary tokens available for random replacement"
                    )
                }
                let index = Int.random(in: 0 ..< allowedPool.count, using: &rng)
                return allowedPool[index]
            }
            while true {
                let candidate = Int32(Int.random(in: 0 ..< vocabSize, using: &rng))
                if !excluded.contains(candidate) {
                    return candidate
                }
            }
        }
    }

    public static func mask(
        sequences: [[Int32]],
        specialTokenIDs: Set<Int32> = [],
        config: MaskedLMConfiguration,
        seed: UInt64 = 0
    ) throws(BasaltError) -> MaskedLMBatch {
        let validated = try config.validated()
        try validateSequences(sequences, vocabSize: validated.vocabSize)
        var excludedForRandom: Set<Int32> = [validated.maskTokenID]
        for tokenID in specialTokenIDs where tokenID >= 0 && Int(tokenID) < validated.vocabSize {
            excludedForRandom.insert(tokenID)
        }
        let sampler = RandomVocabSampler(vocabSize: validated.vocabSize, excluded: excludedForRandom)
        var rng = SplitMix64(seed: seed)
        var allMasked: [[Int32]] = []
        var allLabels: [[Int32]] = []
        allMasked.reserveCapacity(sequences.count)
        allLabels.reserveCapacity(sequences.count)
        var totalMasked = 0
        for sequence in sequences {
            let masked = try maskSequence(
                sequence,
                specialTokenIDs: specialTokenIDs,
                sampler: sampler,
                config: validated,
                rng: &rng
            )
            allMasked.append(masked.tokens)
            allLabels.append(masked.labels)
            totalMasked += masked.maskedCount
        }
        return MaskedLMBatch(
            maskedTokenIDs: allMasked,
            labels: allLabels,
            maskedCount: totalMasked
        )
    }

    private static func validateSequences(
        _ sequences: [[Int32]],
        vocabSize: Int
    ) throws(BasaltError) {
        let upperBound = Int32(vocabSize)
        for sequence in sequences {
            for tokenID in sequence {
                guard tokenID >= 0, tokenID < upperBound else {
                    throw .invalidRequestStructure(
                        details: "masked_lm: token id \(tokenID) outside [0, \(vocabSize))"
                    )
                }
            }
        }
    }

    private static func maskSequence(
        _ sequence: [Int32],
        specialTokenIDs: Set<Int32>,
        sampler: RandomVocabSampler,
        config: MaskedLMConfiguration,
        rng: inout SplitMix64
    ) throws(BasaltError) -> (tokens: [Int32], labels: [Int32], maskedCount: Int) {
        var tokens = sequence
        var labels = [Int32](repeating: config.ignoreIndex, count: sequence.count)
        var maskedCount = 0
        let randomThreshold = config.replaceMaskRatio + config.randomTokenRatio
        for index in sequence.indices {
            let original = sequence[index]
            if specialTokenIDs.contains(original) {
                continue
            }
            guard nextUnitDouble(&rng) < config.maskProbability else {
                continue
            }
            labels[index] = original
            maskedCount += 1
            let action = nextUnitDouble(&rng)
            if action < config.replaceMaskRatio {
                tokens[index] = config.maskTokenID
            } else if action < randomThreshold {
                tokens[index] = try sampler.sample(using: &rng)
            }
        }
        return (tokens, labels, maskedCount)
    }

    private static func nextUnitDouble(_ rng: inout SplitMix64) -> Double {
        Double(rng.next() >> 11) * (1.0 / Double(1 << 53))
    }
}

public enum MaskedLMCore: Sendable {
    public static func maskedCrossEntropyReference(
        logits: [[Double]],
        labels: [Int32],
        ignoreIndex: Int32 = -100
    ) throws(BasaltError) -> Double {
        guard logits.count == labels.count else {
            throw .invalidRequestStructure(
                details: "masked_lm: logits count (\(logits.count)) must match labels count (\(labels.count))"
            )
        }
        guard let firstRow = logits.first else {
            return 0.0
        }
        let vocabSize = firstRow.count
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "masked_lm: vocab size must be positive")
        }
        var totalLoss = 0.0
        var maskedCount = 0
        for index in logits.indices {
            let row = logits[index]
            guard row.count == vocabSize else {
                throw .invalidRequestStructure(
                    details: "masked_lm: logit row \(index) width \(row.count) != \(vocabSize)"
                )
            }
            let label = labels[index]
            if label == ignoreIndex {
                continue
            }
            guard label >= 0, Int(label) < vocabSize else {
                throw .invalidRequestStructure(
                    details: "masked_lm: label \(label) outside vocabulary [0, \(vocabSize))"
                )
            }
            totalLoss += try rowCrossEntropy(row: row, target: Int(label))
            maskedCount += 1
        }
        guard maskedCount > 0 else {
            return 0.0
        }
        return totalLoss / Double(maskedCount)
    }

    private static func rowCrossEntropy(
        row: [Double],
        target: Int
    ) throws(BasaltError) -> Double {
        var maxLogit = -Double.infinity
        for value in row {
            guard value.isFinite else {
                throw .nonFiniteLogits
            }
            if value > maxLogit {
                maxLogit = value
            }
        }
        var sumExp = 0.0
        for value in row {
            sumExp += Foundation.exp(value - maxLogit)
        }
        let logZ = maxLogit + Foundation.log(sumExp)
        return logZ - row[target]
    }
}
