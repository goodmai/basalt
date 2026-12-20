import Foundation

public struct AdditiveAttentionConfiguration: Sendable, Codable, Equatable {
    public let queryDim: Int
    public let keyDim: Int
    public let attentionDim: Int

    public init(queryDim: Int, keyDim: Int, attentionDim: Int) {
        self.queryDim = queryDim
        self.keyDim = keyDim
        self.attentionDim = attentionDim
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard queryDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "AdditiveAttentionConfiguration",
                reason: "queryDim must be positive, got \(queryDim)"
            )
        }
        guard keyDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "AdditiveAttentionConfiguration",
                reason: "keyDim must be positive, got \(keyDim)"
            )
        }
        guard attentionDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "AdditiveAttentionConfiguration",
                reason: "attentionDim must be positive, got \(attentionDim)"
            )
        }
        return self
    }
}

public struct BahdanauReferenceShape: Sendable, Equatable {
    public let batch: Int
    public let queryLength: Int
    public let keyLength: Int
    public let valueDim: Int

    public init(batch: Int, queryLength: Int, keyLength: Int, valueDim: Int) {
        self.batch = batch
        self.queryLength = queryLength
        self.keyLength = keyLength
        self.valueDim = valueDim
    }
}

public struct BahdanauReferenceInputs: Sendable, Equatable {
    public let queries: [Float]
    public let keys: [Float]
    public let values: [Float]
    public let keyMask: [Bool]?

    public init(
        queries: [Float],
        keys: [Float],
        values: [Float],
        keyMask: [Bool]? = nil
    ) {
        self.queries = queries
        self.keys = keys
        self.values = values
        self.keyMask = keyMask
    }
}

public struct BahdanauReferenceWeights: Sendable, Equatable {
    public let queryWeight: [Float]
    public let keyWeight: [Float]
    public let scoreWeight: [Float]

    public init(queryWeight: [Float], keyWeight: [Float], scoreWeight: [Float]) {
        self.queryWeight = queryWeight
        self.keyWeight = keyWeight
        self.scoreWeight = scoreWeight
    }
}

public struct BahdanauReferenceResult: Sendable, Equatable {
    public let scores: [Float]
    public let weights: [Float]
    public let context: [Float]

    public init(scores: [Float], weights: [Float], context: [Float]) {
        self.scores = scores
        self.weights = weights
        self.context = context
    }
}

public enum BahdanauReference: Sendable {
    public static func scoreAndContext(
        config: AdditiveAttentionConfiguration,
        shape: BahdanauReferenceShape,
        inputs: BahdanauReferenceInputs,
        weights: BahdanauReferenceWeights
    ) throws(BasaltError) -> BahdanauReferenceResult {
        try config.validated()
        try validateDimensions(config: config, shape: shape, inputs: inputs, weights: weights)

        let projQ = projectLinear(
            input: inputs.queries,
            weight: weights.queryWeight,
            rows: shape.batch * shape.queryLength,
            inDim: config.queryDim,
            outDim: config.attentionDim
        )
        let projK = projectLinear(
            input: inputs.keys,
            weight: weights.keyWeight,
            rows: shape.batch * shape.keyLength,
            inDim: config.keyDim,
            outDim: config.attentionDim
        )
        let scores = computeEnergies(
            projQ: projQ,
            projK: projK,
            scoreWeight: weights.scoreWeight,
            shape: shape,
            attentionDim: config.attentionDim
        )
        let alignments = computeMaskedSoftmax(
            scores: scores,
            keyMask: inputs.keyMask,
            shape: shape
        )
        let context = computeContext(
            weights: alignments,
            values: inputs.values,
            shape: shape
        )

        var scoresF32: [Float] = []
        scoresF32.reserveCapacity(scores.count)
        for v in scores { scoresF32.append(Float(v)) }

        var weightsF32: [Float] = []
        weightsF32.reserveCapacity(alignments.count)
        for v in alignments { weightsF32.append(Float(v)) }

        var contextF32: [Float] = []
        contextF32.reserveCapacity(context.count)
        for v in context { contextF32.append(Float(v)) }

        return BahdanauReferenceResult(
            scores: scoresF32,
            weights: weightsF32,
            context: contextF32
        )
    }
}

extension BahdanauReference {
    private static func validateDimensions(
        config: AdditiveAttentionConfiguration,
        shape: BahdanauReferenceShape,
        inputs: BahdanauReferenceInputs,
        weights: BahdanauReferenceWeights
    ) throws(BasaltError) {
        guard shape.batch > 0, shape.queryLength > 0, shape.keyLength > 0, shape.valueDim > 0 else {
            throw .invalidRequestStructure(
                details: "BahdanauReference requires positive batch, queryLength, keyLength, and valueDim"
            )
        }
        let expectedQueries = shape.batch * shape.queryLength * config.queryDim
        let expectedKeys = shape.batch * shape.keyLength * config.keyDim
        let expectedValues = shape.batch * shape.keyLength * shape.valueDim
        guard inputs.queries.count == expectedQueries else {
            throw .invalidRequestStructure(
                details: "queries count \(inputs.queries.count) does not match expected \(expectedQueries)"
            )
        }
        guard inputs.keys.count == expectedKeys else {
            throw .invalidRequestStructure(
                details: "keys count \(inputs.keys.count) does not match expected \(expectedKeys)"
            )
        }
        guard inputs.values.count == expectedValues else {
            throw .invalidRequestStructure(
                details: "values count \(inputs.values.count) does not match expected \(expectedValues)"
            )
        }
        try validateWeightsAndMask(config: config, shape: shape, inputs: inputs, weights: weights)
    }

    private static func validateWeightsAndMask(
        config: AdditiveAttentionConfiguration,
        shape: BahdanauReferenceShape,
        inputs: BahdanauReferenceInputs,
        weights: BahdanauReferenceWeights
    ) throws(BasaltError) {
        let expectedWQ = config.attentionDim * config.queryDim
        let expectedWK = config.attentionDim * config.keyDim
        guard weights.queryWeight.count == expectedWQ else {
            throw .invalidRequestStructure(
                details: "queryWeight count \(weights.queryWeight.count) does not match expected \(expectedWQ)"
            )
        }
        guard weights.keyWeight.count == expectedWK else {
            throw .invalidRequestStructure(
                details: "keyWeight count \(weights.keyWeight.count) does not match expected \(expectedWK)"
            )
        }
        guard weights.scoreWeight.count == config.attentionDim else {
            throw .invalidRequestStructure(
                details: "scoreWeight count \(weights.scoreWeight.count) does not match attentionDim \(config.attentionDim)"
            )
        }
        if let mask = inputs.keyMask {
            let expectedMask = shape.batch * shape.keyLength
            guard mask.count == expectedMask else {
                throw .invalidRequestStructure(
                    details: "keyMask count \(mask.count) does not match expected \(expectedMask)"
                )
            }
        }
    }
}

extension BahdanauReference {
    private static func projectLinear(
        input: [Float],
        weight: [Float],
        rows: Int,
        inDim: Int,
        outDim: Int
    ) -> [Double] {
        var output = [Double](repeating: 0.0, count: rows * outDim)
        for r in 0 ..< rows {
            let inBase = r * inDim
            let outBase = r * outDim
            for o in 0 ..< outDim {
                let wBase = o * inDim
                var acc = 0.0
                for d in 0 ..< inDim {
                    acc += Double(input[inBase + d]) * Double(weight[wBase + d])
                }
                output[outBase + o] = acc
            }
        }
        return output
    }

    private static func computeEnergies(
        projQ: [Double],
        projK: [Double],
        scoreWeight: [Float],
        shape: BahdanauReferenceShape,
        attentionDim: Int
    ) -> [Double] {
        var scores = [Double](repeating: 0.0, count: shape.batch * shape.queryLength * shape.keyLength)
        for b in 0 ..< shape.batch {
            for q in 0 ..< shape.queryLength {
                let qBase = (b * shape.queryLength + q) * attentionDim
                let scoreBase = (b * shape.queryLength + q) * shape.keyLength
                for k in 0 ..< shape.keyLength {
                    let kBase = (b * shape.keyLength + k) * attentionDim
                    var acc = 0.0
                    for a in 0 ..< attentionDim {
                        acc += Double(scoreWeight[a]) * Foundation.tanh(projQ[qBase + a] + projK[kBase + a])
                    }
                    scores[scoreBase + k] = acc
                }
            }
        }
        return scores
    }

    private static func computeMaskedSoftmax(
        scores: [Double],
        keyMask: [Bool]?,
        shape: BahdanauReferenceShape
    ) -> [Double] {
        var weights = [Double](repeating: 0.0, count: scores.count)
        for b in 0 ..< shape.batch {
            let maskBase = b * shape.keyLength
            for q in 0 ..< shape.queryLength {
                let rowBase = (b * shape.queryLength + q) * shape.keyLength
                applyMaskedSoftmaxRow(
                    scores: scores,
                    keyMask: keyMask,
                    rowBase: rowBase,
                    maskBase: maskBase,
                    keyLength: shape.keyLength,
                    into: &weights
                )
            }
        }
        return weights
    }

    private static func applyMaskedSoftmaxRow(
        scores: [Double],
        keyMask: [Bool]?,
        rowBase: Int,
        maskBase: Int,
        keyLength: Int,
        into weights: inout [Double]
    ) {
        var maxScore = -Double.infinity
        var anyValid = false
        for k in 0 ..< keyLength {
            let valid = keyMask?[maskBase + k] ?? true
            if valid {
                anyValid = true
                let s = scores[rowBase + k]
                if s > maxScore { maxScore = s }
            }
        }
        guard anyValid else { return }

        var sumExp = 0.0
        for k in 0 ..< keyLength {
            let valid = keyMask?[maskBase + k] ?? true
            if valid {
                let e = Foundation.exp(scores[rowBase + k] - maxScore)
                weights[rowBase + k] = e
                sumExp += e
            } else {
                weights[rowBase + k] = 0.0
            }
        }
        guard sumExp > 0.0 else { return }
        let invSum = 1.0 / sumExp
        for k in 0 ..< keyLength {
            weights[rowBase + k] *= invSum
        }
    }

    private static func computeContext(
        weights: [Double],
        values: [Float],
        shape: BahdanauReferenceShape
    ) -> [Double] {
        var context = [Double](repeating: 0.0, count: shape.batch * shape.queryLength * shape.valueDim)
        for b in 0 ..< shape.batch {
            for q in 0 ..< shape.queryLength {
                let weightBase = (b * shape.queryLength + q) * shape.keyLength
                let ctxBase = (b * shape.queryLength + q) * shape.valueDim
                for k in 0 ..< shape.keyLength {
                    let w = weights[weightBase + k]
                    if w == 0.0 { continue }
                    let vBase = (b * shape.keyLength + k) * shape.valueDim
                    for d in 0 ..< shape.valueDim {
                        context[ctxBase + d] += w * Double(values[vBase + d])
                    }
                }
            }
        }
        return context
    }
}
