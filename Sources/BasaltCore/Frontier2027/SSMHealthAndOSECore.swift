import Foundation

public struct SSMHealthWriteCounts: Sendable, Codable, Equatable {
    public let nonzeroWriteCount: Int
    public let swampedWriteCount: Int
    public let subnormalFlushCount: Int
    public let overflowRiskCount: Int

    public init(nonzeroWriteCount: Int, swampedWriteCount: Int, subnormalFlushCount: Int, overflowRiskCount: Int) {
        self.nonzeroWriteCount = nonzeroWriteCount
        self.swampedWriteCount = swampedWriteCount
        self.subnormalFlushCount = subnormalFlushCount
        self.overflowRiskCount = overflowRiskCount
    }
}

public struct SSMHealthRangeMetrics: Sendable, Codable, Equatable {
    public let maxStateAbs: Double
    public let maxULP: Double
    public let log2DynamicRange: Double

    public init(maxStateAbs: Double, maxULP: Double, log2DynamicRange: Double) {
        self.maxStateAbs = maxStateAbs
        self.maxULP = maxULP
        self.log2DynamicRange = log2DynamicRange
    }
}

public struct SSMHealthAuditReport: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let elementCount: Int
    public let counts: SSMHealthWriteCounts
    public let metrics: SSMHealthRangeMetrics

    public var nonzeroWriteCount: Int { counts.nonzeroWriteCount }
    public var swampedWriteCount: Int { counts.swampedWriteCount }
    public var swampedWriteFraction: Double {
        counts.nonzeroWriteCount == 0 ? 0.0 : Double(counts.swampedWriteCount) / Double(counts.nonzeroWriteCount)
    }
    public var subnormalFlushCount: Int { counts.subnormalFlushCount }
    public var overflowRiskCount: Int { counts.overflowRiskCount }
    public var maxStateAbs: Double { metrics.maxStateAbs }
    public var maxULP: Double { metrics.maxULP }
    public var log2DynamicRange: Double { metrics.log2DynamicRange }

    public init(layerIndex: Int, elementCount: Int, counts: SSMHealthWriteCounts, metrics: SSMHealthRangeMetrics) {
        self.layerIndex = layerIndex
        self.elementCount = elementCount
        self.counts = counts
        self.metrics = metrics
    }
}

public enum SSMHealthAuditor {
    public static let fp16MaxFinite: Double = 65_504.0
    public static let fp16MinNormal: Double = Double(sign: .plus, exponent: -14, significand: 1.0)
    public static let fp16MinSubnormal: Double = Double(sign: .plus, exponent: -24, significand: 1.0)
    public static let fp16SubnormalHalf: Double = Double(sign: .plus, exponent: -25, significand: 1.0)

    private struct Accumulator {
        var nonzeroWrites = 0
        var swampedWrites = 0
        var subnormalFlushes = 0
        var overflowRisks = 0
        var maxStateAbs = 0.0
        var minPositiveAbs = Double.infinity
        var maxULP = 0.0

        mutating func recordState(_ state: Double) {
            guard state.isFinite else { return }
            let mag = abs(state)
            if mag > maxStateAbs { maxStateAbs = mag }
            if mag > 0.0 && mag < minPositiveAbs { minPositiveAbs = mag }
            let ulp = SSMHealthAuditor.fp16ULP(of: state)
            if ulp.isFinite && ulp > maxULP { maxULP = ulp }
        }

        mutating func recordDelta(state: Double, delta: Double) {
            if !state.isFinite || !delta.isFinite || abs(state) > SSMHealthAuditor.fp16MaxFinite || abs(state + delta) > SSMHealthAuditor.fp16MaxFinite {
                overflowRisks += 1
            }
            guard delta != 0.0 else { return }
            nonzeroWrites += 1
            if delta.isFinite && abs(delta) <= SSMHealthAuditor.fp16SubnormalHalf {
                subnormalFlushes += 1
            }
            if SSMHealthAuditor.isFP16UpdateSwamped(state: state, delta: delta) {
                swampedWrites += 1
            }
        }

        func buildReport(layerIndex: Int, elementCount: Int) -> SSMHealthAuditReport {
            let hasRange = maxStateAbs > 0.0 && minPositiveAbs.isFinite && minPositiveAbs > 0.0
            let dynamicRange = hasRange ? (log2(maxStateAbs) - log2(minPositiveAbs)) : 0.0
            return SSMHealthAuditReport(
                layerIndex: max(0, layerIndex),
                elementCount: elementCount,
                counts: SSMHealthWriteCounts(
                    nonzeroWriteCount: nonzeroWrites, swampedWriteCount: swampedWrites,
                    subnormalFlushCount: subnormalFlushes, overflowRiskCount: overflowRisks
                ),
                metrics: SSMHealthRangeMetrics(maxStateAbs: maxStateAbs, maxULP: maxULP, log2DynamicRange: dynamicRange)
            )
        }
    }

    public static func fp16ULP(of value: Double) -> Double {
        if value.isNaN { return .nan }
        let magnitude = abs(value)
        if !magnitude.isFinite || magnitude > fp16MaxFinite { return .infinity }
        if magnitude == 0.0 || magnitude < fp16MinNormal {
            return fp16MinSubnormal
        }
        return Double(sign: .plus, exponent: magnitude.exponent - 10, significand: 1.0)
    }

    public static func isFP16UpdateSwamped(state: Double, delta: Double) -> Bool {
        if delta == 0.0 || !state.isFinite || !delta.isFinite {
            return false
        }
        let before = Float16(state)
        guard before.isFinite else { return false }
        let after = Float16(Double(before) + delta)
        return after == before
    }

    public static func audit(
        states: [Double],
        deltas: [Double],
        layerIndex: Int = 0
    ) throws(DiagnosticsProbeMathError) -> SSMHealthAuditReport {
        guard !states.isEmpty else { throw .emptyDistribution }
        guard states.count == deltas.count else {
            throw .lengthMismatch(expected: states.count, actual: deltas.count)
        }
        var acc = Accumulator()
        for idx in states.indices {
            acc.recordState(states[idx])
            acc.recordDelta(state: states[idx], delta: deltas[idx])
        }
        return acc.buildReport(layerIndex: layerIndex, elementCount: states.count)
    }
}

public struct OSEExplorationPlan: Sendable, Equatable {
    public let sequenceLength: Int
    public let candidateCount: Int
    public let permutations: [[Int]]

    public init(sequenceLength: Int, candidateCount: Int, permutations: [[Int]]) {
        self.sequenceLength = sequenceLength
        self.candidateCount = candidateCount
        self.permutations = permutations
    }
}

public struct OSESelectedOrder: Sendable, Equatable {
    public let index: Int
    public let order: [Int]
    public let score: Double

    public init(index: Int, order: [Int], score: Double) {
        self.index = index
        self.order = order
        self.score = score
    }
}

public enum OSEOrderPlanner {
    public static func planPermutations(
        sequenceLength: Int,
        candidateCount: Int,
        seed: UInt64
    ) throws(DiagnosticsProbeMathError) -> OSEExplorationPlan {
        guard sequenceLength > 0, candidateCount > 0 else {
            throw .invalidPermutation(reason: "sequenceLength and candidateCount must be positive")
        }
        var rng = SplitMix64Generator(seed: seed)
        var candidates: [[Int]] = []
        candidates.reserveCapacity(candidateCount)
        candidates.append(Array(0 ..< sequenceLength))
        if candidateCount > 1 {
            for _ in 1 ..< candidateCount {
                var order = Array(0 ..< sequenceLength)
                var i = sequenceLength - 1
                while i > 0 {
                    let j = Int(rng.nextUInt64() % UInt64(i + 1))
                    if i != j { order.swapAt(i, j) }
                    i -= 1
                }
                candidates.append(order)
            }
        }
        return OSEExplorationPlan(
            sequenceLength: sequenceLength,
            candidateCount: candidateCount,
            permutations: candidates
        )
    }

    public static func validatePermutation(_ order: [Int], expectedLength: Int) throws(DiagnosticsProbeMathError) {
        guard expectedLength > 0, order.count == expectedLength else {
            throw .invalidPermutation(reason: "permutation length must match expected length \(expectedLength)")
        }
        var seen = Array(repeating: false, count: expectedLength)
        for pos in order {
            guard pos >= 0, pos < expectedLength, !seen[pos] else {
                throw .invalidPermutation(reason: "order is not a bijection over 0..<\(expectedLength)")
            }
            seen[pos] = true
        }
    }

    public static func selectBestOrder(
        candidates: [[Int]],
        scores: [Double]
    ) throws(DiagnosticsProbeMathError) -> OSESelectedOrder {
        guard !candidates.isEmpty else { throw .emptyDistribution }
        guard candidates.count == scores.count else {
            throw .lengthMismatch(expected: candidates.count, actual: scores.count)
        }
        let expectedLen = candidates[0].count
        var bestIdx = 0
        var bestScore = -Double.infinity
        for idx in candidates.indices {
            try validatePermutation(candidates[idx], expectedLength: expectedLen)
            let score = scores[idx]
            guard score.isFinite else {
                throw .nonFiniteValue(label: "oseScore")
            }
            if idx == 0 || score > bestScore {
                bestIdx = idx
                bestScore = score
            }
        }
        return OSESelectedOrder(index: bestIdx, order: candidates[bestIdx], score: bestScore)
    }

    public static func unmaskSchedule(
        order: [Int],
        maskedMask: [Bool],
        maxPositions: Int
    ) throws(DiagnosticsProbeMathError) -> [Int] {
        guard maxPositions >= 0 else {
            throw .invalidThreshold(label: "maxPositions", value: Double(maxPositions))
        }
        try validatePermutation(order, expectedLength: maskedMask.count)
        guard maxPositions > 0 else { return [] }
        var picked: [Int] = []
        picked.reserveCapacity(min(maxPositions, maskedMask.count))
        for pos in order where maskedMask[pos] {
            picked.append(pos)
            if picked.count == maxPositions { break }
        }
        return picked
    }
}
