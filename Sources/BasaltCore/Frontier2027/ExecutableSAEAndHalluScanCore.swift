import Foundation

public struct ExecutableSAEConfusion: Sendable, Codable, Equatable {
    public var tp: Int64
    public var fp: Int64
    public var tn: Int64
    public var fn: Int64

    public init(tp: Int64 = 0, fp: Int64 = 0, tn: Int64 = 0, fn: Int64 = 0) {
        self.tp = tp
        self.fp = fp
        self.tn = tn
        self.fn = fn
    }

    public static func saturatingAdd(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        if overflow {
            return rhs >= 0 ? Int64.max : Int64.min
        }
        return sum
    }

    public mutating func record(featureFired: Bool, ruleFired: Bool) {
        switch (featureFired, ruleFired) {
        case (true, true): tp = Self.saturatingAdd(tp, 1)
        case (true, false): fp = Self.saturatingAdd(fp, 1)
        case (false, false): tn = Self.saturatingAdd(tn, 1)
        case (false, true): fn = Self.saturatingAdd(fn, 1)
        }
    }

    public var total: Int64 {
        Self.saturatingAdd(Self.saturatingAdd(tp, fp), Self.saturatingAdd(tn, fn))
    }

    public func isValid() -> Bool {
        tp >= 0 && fp >= 0 && tn >= 0 && fn >= 0
    }
}

public struct ExecutableSAEAnnotationMetrics: Sendable, Codable, Equatable {
    public let confusion: ExecutableSAEConfusion
    public let expectedPrevalence: Double
    public let precision: Double
    public let recall: Double
    public let f1: Double
    public let specificity: Double
    public let falsePositiveRate: Double
    public let matthewsCorrelation: Double
    public let prevalenceAdjustedPrecision: Double
    public let prevalenceAdjustedF1: Double

    public func encodeJSON() throws(BasaltError) -> Data {
        try VerifyJSONCodec.encode(self)
    }

    public static func decodeJSON(_ data: Data) throws(BasaltError) -> ExecutableSAEAnnotationMetrics {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "sae-annotation")
        do {
            return try VerifyJSONCodec.makeDecoder().decode(ExecutableSAEAnnotationMetrics.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "sae-annotation: invalid metrics JSON: \(error.localizedDescription)")
        }
    }
}

public enum ExecutableSAEAnnotationEvaluator: Sendable {
    public static func evaluate(
        featureFired: [Bool],
        ruleFired: [Bool],
        expectedPrevalence: Double
    ) throws(BasaltError) -> ExecutableSAEAnnotationMetrics {
        guard featureFired.count == ruleFired.count else {
            throw .invalidRequestStructure(details: "sae-annotation: featureFired count \(featureFired.count) != ruleFired count \(ruleFired.count)")
        }
        var confusion = ExecutableSAEConfusion()
        for idx in featureFired.indices {
            confusion.record(featureFired: featureFired[idx], ruleFired: ruleFired[idx])
        }
        return try evaluate(counts: confusion, expectedPrevalence: expectedPrevalence)
    }

    public static func evaluate(
        counts: ExecutableSAEConfusion,
        expectedPrevalence: Double
    ) throws(BasaltError) -> ExecutableSAEAnnotationMetrics {
        guard expectedPrevalence.isFinite, expectedPrevalence > 0.0, expectedPrevalence < 1.0 else {
            throw .invalidRequestStructure(details: "sae-annotation: expectedPrevalence must be finite and in (0, 1)")
        }
        guard counts.isValid() else {
            throw .invalidRequestStructure(details: "sae-annotation: confusion counts must be non-negative")
        }
        let tp = Double(counts.tp)
        let fp = Double(counts.fp)
        let tn = Double(counts.tn)
        let fn = Double(counts.fn)
        let total = tp + fp + tn + fn
        guard total > 0.0 else {
            return zeroMetrics(confusion: counts, expectedPrevalence: expectedPrevalence)
        }
        let precision = safeRatio(tp, tp + fp)
        let recall = safeRatio(tp, tp + fn)
        let f1 = safeRatio(2.0 * precision * recall, precision + recall)
        let specificity = safeRatio(tn, tn + fp)
        let fpr = safeRatio(fp, tn + fp)
        let mcc = computeMCC(tp: tp, fp: fp, tn: tn, fn: fn)
        let adjDenom = recall * expectedPrevalence + fpr * (1.0 - expectedPrevalence)
        let adjPrecision = safeRatio(recall * expectedPrevalence, adjDenom)
        let adjF1 = safeRatio(2.0 * adjPrecision * recall, adjPrecision + recall)
        return ExecutableSAEAnnotationMetrics(
            confusion: counts,
            expectedPrevalence: expectedPrevalence,
            precision: precision,
            recall: recall,
            f1: f1,
            specificity: specificity,
            falsePositiveRate: fpr,
            matthewsCorrelation: mcc,
            prevalenceAdjustedPrecision: adjPrecision,
            prevalenceAdjustedF1: adjF1
        )
    }

    private static func zeroMetrics(
        confusion: ExecutableSAEConfusion,
        expectedPrevalence: Double
    ) -> ExecutableSAEAnnotationMetrics {
        ExecutableSAEAnnotationMetrics(
            confusion: confusion,
            expectedPrevalence: expectedPrevalence,
            precision: 0.0,
            recall: 0.0,
            f1: 0.0,
            specificity: 0.0,
            falsePositiveRate: 0.0,
            matthewsCorrelation: 0.0,
            prevalenceAdjustedPrecision: 0.0,
            prevalenceAdjustedF1: 0.0
        )
    }

    private static func safeRatio(_ numerator: Double, _ denominator: Double) -> Double {
        guard denominator > 0.0, numerator.isFinite, denominator.isFinite else { return 0.0 }
        let ratio = numerator / denominator
        return ratio.isFinite ? ratio : 0.0
    }

    private static func computeMCC(tp: Double, fp: Double, tn: Double, fn: Double) -> Double {
        let a = tp + fp
        let b = tp + fn
        let c = tn + fp
        let d = tn + fn
        guard a > 0.0, b > 0.0, c > 0.0, d > 0.0 else { return 0.0 }
        let denom = a.squareRoot() * b.squareRoot() * c.squareRoot() * d.squareRoot()
        guard denom > 0.0, denom.isFinite else { return 0.0 }
        let mcc = (tp * tn - fp * fn) / denom
        return mcc.isFinite ? mcc : 0.0
    }
}

public struct SAELockSpec: Sendable, Codable, Equatable {
    public let saeDim: Int
    public let lockedFeatureIDs: [Int]
    public let basisTolerance: Float

    public init(saeDim: Int, lockedFeatureIDs: [Int], basisTolerance: Float = 1e-5) throws(BasaltError) {
        guard saeDim > 0 else {
            throw .invalidRequestStructure(details: "sae-lock: saeDim must be positive")
        }
        guard !lockedFeatureIDs.isEmpty else {
            throw .invalidRequestStructure(details: "sae-lock: lockedFeatureIDs must not be empty")
        }
        guard basisTolerance.isFinite, basisTolerance > 0 else {
            throw .invalidRequestStructure(details: "sae-lock: basisTolerance must be finite and positive")
        }
        var seen = Set<Int>()
        seen.reserveCapacity(lockedFeatureIDs.count)
        for featureID in lockedFeatureIDs {
            guard featureID >= 0, featureID < saeDim else {
                throw .invalidRequestStructure(details: "sae-lock: feature ID \(featureID) out of range 0..<\(saeDim)")
            }
            guard seen.insert(featureID).inserted else {
                throw .invalidRequestStructure(details: "sae-lock: duplicate feature ID \(featureID)")
            }
        }
        self.saeDim = saeDim
        self.lockedFeatureIDs = lockedFeatureIDs
        self.basisTolerance = basisTolerance
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let saeDim = try c.decode(Int.self, forKey: .saeDim)
        let lockedFeatureIDs = try c.decode([Int].self, forKey: .lockedFeatureIDs)
        let basisTolerance = try c.decodeIfPresent(Float.self, forKey: .basisTolerance) ?? 1e-5
        try self.init(saeDim: saeDim, lockedFeatureIDs: lockedFeatureIDs, basisTolerance: basisTolerance)
    }
}

public struct SAELockedProjectionResult: Sendable, Equatable {
    public let projectedRows: [[Float]]
    public let leakedNorm: Float
    public let retainedEnergyRatio: Float
    public let isLockedZero: Bool
}

public enum SAELockedProjectionMath: Sendable {
    public static func buildBasis(
        decoderColumns: [[Float]],
        spec: SAELockSpec
    ) throws(BasaltError) -> CognitiveNullspace {
        guard decoderColumns.count == spec.saeDim else {
            throw .invalidRequestStructure(details: "sae-lock: expected \(spec.saeDim) decoder columns, got \(decoderColumns.count)")
        }
        guard let first = decoderColumns.first, !first.isEmpty else {
            throw .invalidRequestStructure(details: "sae-lock: decoder columns must be non-empty")
        }
        let dim = first.count
        for column in decoderColumns {
            guard column.count == dim, column.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "sae-lock: every decoder column must have \(dim) finite entries")
            }
        }
        var liveColumns: [[Float]] = []
        liveColumns.reserveCapacity(spec.lockedFeatureIDs.count)
        for featureID in spec.lockedFeatureIDs {
            let column = decoderColumns[featureID]
            if vectorNormSq(column) > 1e-12 {
                liveColumns.append(column)
            }
        }
        guard !liveColumns.isEmpty else {
            return try CognitiveNullspace(dimension: dim, basis: [])
        }
        return try CognitiveNullspace.from(anchors: liveColumns, tolerance: spec.basisTolerance)
    }

    public static func projectGradient(
        rows: [[Float]],
        basis: CognitiveNullspace
    ) throws(BasaltError) -> SAELockedProjectionResult {
        guard !rows.isEmpty else {
            throw .invalidRequestStructure(details: "sae-lock: gradient rows must not be empty")
        }
        let dim = basis.dimension
        for row in rows {
            guard row.count == dim, row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "sae-lock: gradient row must have \(dim) finite entries")
            }
        }
        let zeroRows = Array(repeating: Array(repeating: Float(0), count: dim), count: rows.count)
        guard !basis.basis.isEmpty else {
            return SAELockedProjectionResult(projectedRows: zeroRows, leakedNorm: 0, retainedEnergyRatio: 0, isLockedZero: true)
        }
        var inputSq = 0.0
        for row in rows { inputSq += vectorNormSq(row) }
        guard inputSq > 0.0 else {
            return SAELockedProjectionResult(projectedRows: zeroRows, leakedNorm: 0, retainedEnergyRatio: 0, isLockedZero: false)
        }
        var projected: [[Float]] = []
        projected.reserveCapacity(rows.count)
        var projSq = 0.0
        var leakSq = 0.0
        for row in rows {
            let outRow = projectRowOntoBasis(row, basis: basis.basis)
            projSq += vectorNormSq(outRow)
            let leaked = try basis.project(outRow)
            leakSq += vectorNormSq(leaked)
            projected.append(outRow)
        }
        let ratio = min(1.0, max(0.0, projSq / inputSq))
        return SAELockedProjectionResult(
            projectedRows: projected,
            leakedNorm: Float(leakSq.squareRoot()),
            retainedEnergyRatio: Float(ratio),
            isLockedZero: false
        )
    }

    private static func projectRowOntoBasis(_ row: [Float], basis: [[Float]]) -> [Float] {
        let dim = row.count
        var out = Array(repeating: 0.0, count: dim)
        for _ in 0 ..< 2 {
            for vec in basis {
                var dot = 0.0
                for idx in 0 ..< dim { dot += (Double(row[idx]) - out[idx]) * Double(vec[idx]) }
                for idx in 0 ..< dim { out[idx] += dot * Double(vec[idx]) }
            }
        }
        return out.map(Float.init)
    }

    private static func vectorNormSq(_ values: [Float]) -> Double {
        var sum = 0.0
        for value in values {
            let d = Double(value)
            sum += d * d
        }
        return sum
    }
}

public struct LinearProbeWeights: Sendable, Codable, Equatable {
    public let weights: [Float]
    public let bias: Float

    public var inputDim: Int { weights.count }

    public init(weights: [Float], bias: Float) throws(BasaltError) {
        guard !weights.isEmpty, weights.allSatisfy(\.isFinite), bias.isFinite else {
            throw .invalidRequestStructure(details: "hallu-scan: probe weights must be non-empty and finite with finite bias")
        }
        self.weights = weights
        self.bias = bias
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let weights = try c.decode([Float].self, forKey: .weights)
        let bias = try c.decode(Float.self, forKey: .bias)
        try self.init(weights: weights, bias: bias)
    }

    public func score(activation: [Float]) throws(BasaltError) -> Double {
        guard activation.count == weights.count, activation.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "hallu-scan: activation must have \(weights.count) finite entries")
        }
        var dot = Double(bias)
        for idx in weights.indices {
            dot += Double(weights[idx]) * Double(activation[idx])
        }
        guard dot.isFinite else { throw .nonFiniteLogits }
        return Self.stableSigmoid(dot)
    }

    public static func stableSigmoid(_ logit: Double) -> Double {
        if logit.isNaN { return .nan }
        if logit >= 0.0 {
            let z = exp(-logit)
            return 1.0 / (1.0 + z)
        }
        let z = exp(logit)
        return z / (1.0 + z)
    }
}

public struct HalluProbeEnsembleConfig: Sendable, Codable, Equatable {
    public static let maxWindowSize = 65_536

    public let probeWeights: [Double]
    public let windowSize: Int
    public let alertThreshold: Double

    public init(probeWeights: [Double], windowSize: Int, alertThreshold: Double = 0.5) throws(BasaltError) {
        guard !probeWeights.isEmpty else {
            throw .invalidRequestStructure(details: "hallu-scan: probeWeights must not be empty")
        }
        var sum = 0.0
        for weight in probeWeights {
            guard weight.isFinite, weight >= 0.0 else {
                throw .invalidRequestStructure(details: "hallu-scan: ensemble weights must be finite and non-negative")
            }
            sum += weight
        }
        guard sum > 0.0, sum.isFinite else {
            throw .invalidRequestStructure(details: "hallu-scan: ensemble weights must sum to a positive finite value")
        }
        guard (1 ... Self.maxWindowSize).contains(windowSize) else {
            throw .invalidRequestStructure(details: "hallu-scan: windowSize must be in 1...\(Self.maxWindowSize)")
        }
        guard alertThreshold.isFinite, alertThreshold >= 0.0, alertThreshold <= 1.0 else {
            throw .invalidRequestStructure(details: "hallu-scan: alertThreshold must be finite and in [0, 1]")
        }
        self.probeWeights = probeWeights
        self.windowSize = windowSize
        self.alertThreshold = alertThreshold
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let probeWeights = try c.decode([Double].self, forKey: .probeWeights)
        let windowSize = try c.decode(Int.self, forKey: .windowSize)
        let alertThreshold = try c.decodeIfPresent(Double.self, forKey: .alertThreshold) ?? 0.5
        try self.init(probeWeights: probeWeights, windowSize: windowSize, alertThreshold: alertThreshold)
    }
}

public struct HalluScanReading: Sendable, Codable, Equatable {
    public let stepIndex: Int
    public let ensembleProbability: Double
    public let rollingMeanProbability: Double
    public let isAlert: Bool
}

public struct HalluScanState: Sendable, Equatable {
    public let config: HalluProbeEnsembleConfig
    private let weightSum: Double
    private var ring: [Double]
    private var head: Int = 0
    public private(set) var count: Int = 0
    public private(set) var stepCount: Int = 0

    public init(config: HalluProbeEnsembleConfig) {
        self.config = config
        self.weightSum = config.probeWeights.reduce(0.0, +)
        self.ring = Array(repeating: 0.0, count: config.windowSize)
    }

    public var windowValues: [Double] {
        guard count > 0 else { return [] }
        var values: [Double] = []
        values.reserveCapacity(count)
        let start = count < config.windowSize ? 0 : head
        for offset in 0 ..< count {
            values.append(ring[(start + offset) % config.windowSize])
        }
        return values
    }

    public mutating func step(logits: [Double]) throws(BasaltError) -> HalluScanReading {
        guard logits.count == config.probeWeights.count else {
            throw .invalidRequestStructure(details: "hallu-scan: expected \(config.probeWeights.count) logits, got \(logits.count)")
        }
        var probs: [Double] = []
        probs.reserveCapacity(logits.count)
        for logit in logits {
            guard logit.isFinite else { throw .nonFiniteLogits }
            probs.append(LinearProbeWeights.stableSigmoid(logit))
        }
        return try step(probeProbabilities: probs)
    }

    public mutating func step(probeProbabilities: [Double]) throws(BasaltError) -> HalluScanReading {
        guard probeProbabilities.count == config.probeWeights.count else {
            throw .invalidRequestStructure(details: "hallu-scan: expected \(config.probeWeights.count) probabilities, got \(probeProbabilities.count)")
        }
        var weighted = 0.0
        for idx in probeProbabilities.indices {
            let p = probeProbabilities[idx]
            guard p.isFinite, p >= 0.0, p <= 1.0 else {
                throw .invalidRequestStructure(details: "hallu-scan: probe probability must be finite and in [0, 1]")
            }
            weighted += p * config.probeWeights[idx]
        }
        let ensembleProb = weighted / weightSum
        ring[head] = ensembleProb
        head = (head + 1) % config.windowSize
        count = min(count + 1, config.windowSize)
        let currentStep = stepCount
        stepCount += 1
        var windowSum = 0.0
        for idx in 0 ..< count { windowSum += ring[idx] }
        let rollingMean = windowSum / Double(count)
        return HalluScanReading(
            stepIndex: currentStep,
            ensembleProbability: ensembleProb,
            rollingMeanProbability: rollingMean,
            isAlert: rollingMean >= config.alertThreshold
        )
    }

    public mutating func reset() {
        ring = Array(repeating: 0.0, count: config.windowSize)
        head = 0
        count = 0
        stepCount = 0
    }
}
