import BasaltEnvs
import Foundation

public enum SurpriseTriggerKind: String, Sendable, Codable, Equatable, Hashable {
    case tacticalSwing = "tactical_swing"
    case daggerPolicySurprise = "dagger_policy_surprise"
    case valueError = "value_error"
    case missingEval = "missing_eval"
}

public struct SurpriseFilterConfig: Sendable, Codable, Equatable {
    public var swingThresholdCp: Float
    public var priorThreshold: Float
    public var valueErrorThreshold: Float
    public var maxOpeningPly: Int
    public var maxOpeningPlyFrequency: Int
    public var includeMissingEval: Bool

    public init(
        swingThresholdCp: Float = 80.0,
        priorThreshold: Float = 0.08,
        valueErrorThreshold: Float = 0.25,
        maxOpeningPly: Int = 12,
        maxOpeningPlyFrequency: Int = 3,
        includeMissingEval: Bool = true
    ) {
        self.swingThresholdCp = max(1, swingThresholdCp)
        self.priorThreshold = max(0, min(1, priorThreshold))
        self.valueErrorThreshold = max(0, min(1, valueErrorThreshold))
        self.maxOpeningPly = max(0, maxOpeningPly)
        self.maxOpeningPlyFrequency = max(1, maxOpeningPlyFrequency)
        self.includeMissingEval = includeMissingEval
    }
}

public struct SurpriseTaggedRecord: Sendable, Codable, Equatable {
    public let record: SolverReplayRecord
    public let triggers: [SurpriseTriggerKind]
    public let priorityScore: Double
}

public struct TacticalRelabelResult: Sendable, Codable, Equatable {
    public let bestUCI: String
    public let scoreCentipawns: Float
    public let softPolicy: [String: Float]
    public let completedDepth: Int

    public init(
        bestUCI: String,
        scoreCentipawns: Float,
        softPolicy: [String: Float] = [:],
        completedDepth: Int = 0
    ) {
        self.bestUCI = bestUCI
        self.scoreCentipawns = scoreCentipawns.isFinite ? scoreCentipawns : 0
        self.softPolicy = softPolicy
        self.completedDepth = max(0, completedDepth)
    }
}

public struct OADsAnchorMixConfig: Sendable, Codable, Equatable {
    public var anchorFraction: Double
    public var totalSamples: Int
    public var seed: UInt64

    public init(anchorFraction: Double = 0.70, totalSamples: Int = 100, seed: UInt64 = 0x0AD5_1330) {
        self.anchorFraction = max(0.0, min(1.0, anchorFraction))
        self.totalSamples = max(0, totalSamples)
        self.seed = seed
    }
}

public struct OADsAnchorMixBatch: Sendable, Equatable {
    public let samples: [SolverReplayRecord]
    public let anchorCount: Int
    public let replayCount: Int

    public var actualAnchorFraction: Double {
        guard !samples.isEmpty else { return 0 }
        return Double(anchorCount) / Double(samples.count)
    }
}

public struct OADsSpectralClampConfig: Sendable, Codable, Equatable {
    public var maxAmplification: Double
    public var powerIterations: Int
    public var normFloor: Double

    public init(maxAmplification: Double = 1.5, powerIterations: Int = 16, normFloor: Double = 1e-6) {
        self.maxAmplification = max(1e-4, maxAmplification)
        self.powerIterations = max(4, min(64, powerIterations))
        self.normFloor = max(1e-12, normFloor)
    }
}

public struct OADsSpectralClampResult: Sendable, Codable, Equatable {
    public let clampedDelta: [Double]
    public let baseSpectralNorm: Double
    public let deltaSpectralNormBefore: Double
    public let deltaSpectralNormAfter: Double
    public let wasClamped: Bool
    public let scaleFactor: Double
}

public enum SurpriseDAggerRelabeler {
    public static func evaluateTriggers(
        for record: SolverReplayRecord,
        config: SurpriseFilterConfig = SurpriseFilterConfig()
    ) -> (triggers: [SurpriseTriggerKind], priority: Double) {
        var triggers: [SurpriseTriggerKind] = []
        var priority = 0.0
        if let prev = record.eval.prevScoreCp {
            let delta = abs(record.eval.searchScoreCp - prev)
            if delta >= config.swingThresholdCp {
                triggers.append(.tacticalSwing)
                priority += Double(delta / config.swingThresholdCp)
            }
        }
        if let prior = record.eval.neuralPrior, prior < config.priorThreshold {
            triggers.append(.daggerPolicySurprise)
            priority += Double((config.priorThreshold - prior) / max(0.01, config.priorThreshold)) + 1.0
        }
        if let neuralWDL = record.eval.neuralWDL {
            let err = abs(neuralWDL.expectedScore - record.eval.outcomeWDL.expectedScore)
            if err >= config.valueErrorThreshold {
                triggers.append(.valueError)
                priority += Double(err / max(0.01, config.valueErrorThreshold))
            }
        }
        if config.includeMissingEval && record.meta.needsRelabel {
            triggers.append(.missingEval)
            priority += 0.5
        }
        return (triggers, priority)
    }

    public static func filterHighSignal(
        _ records: [SolverReplayRecord],
        config: SurpriseFilterConfig = SurpriseFilterConfig()
    ) -> [SurpriseTaggedRecord] {
        var seenHashes: [UInt64: Int] = [:]
        var accepted: [SurpriseTaggedRecord] = []
        for rec in records {
            let evaluated = evaluateTriggers(for: rec, config: config)
            guard !evaluated.triggers.isEmpty else { continue }
            let cap = rec.ply <= config.maxOpeningPly ? config.maxOpeningPlyFrequency : 1
            let count = seenHashes[rec.zobristHash, default: 0]
            guard count < cap else { continue }
            seenHashes[rec.zobristHash] = count + 1
            accepted.append(SurpriseTaggedRecord(
                record: rec,
                triggers: evaluated.triggers,
                priorityScore: max(0.1, evaluated.priority)
            ))
        }
        accepted.sort { lhs, rhs in
            if lhs.priorityScore != rhs.priorityScore { return lhs.priorityScore > rhs.priorityScore }
            if lhs.record.gameId != rhs.record.gameId { return lhs.record.gameId < rhs.record.gameId }
            return lhs.record.ply < rhs.record.ply
        }
        return accepted
    }

    public static func relabelPositions(
        _ tagged: [SurpriseTaggedRecord],
        searchDepth: Int = 6,
        timeLimitMs: Int = 20
    ) async -> [SolverReplayRecord] {
        let depth = max(1, min(16, searchDepth))
        let budgetMs = max(5, timeLimitMs)
        return await relabelPositions(tagged) { record in
            Self.runChessTeacherSearch(record: record, maxDepth: depth, timeLimitMs: budgetMs)
        }
    }

    public static func relabelPositions(
        _ tagged: [SurpriseTaggedRecord],
        teacher: @escaping @Sendable (SolverReplayRecord) -> TacticalRelabelResult?
    ) async -> [SolverReplayRecord] {
        guard !tagged.isEmpty else { return [] }
        var indexed: [(Int, SolverReplayRecord)] = []
        indexed.reserveCapacity(tagged.count)
        await withTaskGroup(of: (Int, SolverReplayRecord).self) { group in
            for (idx, item) in tagged.enumerated() {
                group.addTask {
                    var updated = item.record
                    if let res = teacher(item.record) {
                        updated.bestUCI = res.bestUCI
                        updated.eval.searchScoreCp = res.scoreCentipawns
                        updated.eval.softPolicy = res.softPolicy.isEmpty
                            ? [res.bestUCI: 1.0]
                            : res.softPolicy
                        updated.eval.neuralWDL = SolverReplayWDL.fromCentipawns(res.scoreCentipawns)
                        updated.meta.needsRelabel = false
                    }
                    return (idx, updated)
                }
            }
            for await pair in group {
                indexed.append(pair)
            }
        }
        indexed.sort { $0.0 < $1.0 }
        return indexed.map(\.1)
    }

    public static func buildStratifiedMix(
        anchors: [SolverReplayRecord],
        replay: [SurpriseTaggedRecord],
        config: OADsAnchorMixConfig = OADsAnchorMixConfig()
    ) -> OADsAnchorMixBatch {
        guard config.totalSamples > 0 else {
            return OADsAnchorMixBatch(samples: [], anchorCount: 0, replayCount: 0)
        }
        var rng = EnvRNG(seed: config.seed)
        var targetAnchor = Int((Double(config.totalSamples) * config.anchorFraction).rounded())
        var targetReplay = config.totalSamples - targetAnchor
        if anchors.isEmpty {
            targetAnchor = 0
            targetReplay = replay.isEmpty ? 0 : config.totalSamples
        } else if replay.isEmpty {
            targetReplay = 0
            targetAnchor = config.totalSamples
        }
        var samples: [SolverReplayRecord] = []
        samples.reserveCapacity(targetAnchor + targetReplay)
        for _ in 0 ..< targetAnchor {
            let pick = Int(rng.next() % UInt64(anchors.count))
            samples.append(anchors[pick])
        }
        let weights = replay.map { max(1e-3, $0.priorityScore) }
        let totalWeight = weights.reduce(0, +)
        for _ in 0 ..< targetReplay {
            let idx = weightedSampleIndex(weights: weights, totalWeight: totalWeight, rng: &rng)
            samples.append(replay[idx].record)
        }
        shuffleDeterministically(&samples, rng: &rng)
        return OADsAnchorMixBatch(samples: samples, anchorCount: targetAnchor, replayCount: targetReplay)
    }

    private static func runChessTeacherSearch(
        record: SolverReplayRecord,
        maxDepth: Int,
        timeLimitMs: Int
    ) -> TacticalRelabelResult? {
        guard record.domain == .chess || record.domain == .chess960 else { return nil }
        guard let pos = try? Chess(fen: record.fen, isChess960: record.domain == .chess960),
            pos.outcome == .ongoing
        else { return nil }
        var table = ChessTranspositionTable(sizePowerOfTwo: 12)
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(timeLimitMs))
        let res = ChessDeepSearch.search(
            position: pos,
            deadline: deadline,
            table: &table,
            historyHashes: [],
            rootPriors: [:],
            config: ChessDeepSearchConfig(maxDepth: maxDepth, maxQuiescenceDepth: 4)
        )
        guard !res.bestUCI.isEmpty else { return nil }
        var policy: [String: Float] = [res.bestUCI: 0.85]
        if !record.playedUCI.isEmpty && record.playedUCI != res.bestUCI {
            policy[record.playedUCI] = 0.15
        } else {
            policy[res.bestUCI] = 1.0
        }
        return TacticalRelabelResult(
            bestUCI: res.bestUCI,
            scoreCentipawns: Float(res.scoreCentipawns),
            softPolicy: policy,
            completedDepth: res.completedDepth
        )
    }

    private static func weightedSampleIndex(
        weights: [Double],
        totalWeight: Double,
        rng: inout EnvRNG
    ) -> Int {
        guard !weights.isEmpty else { return 0 }
        let u = Double(rng.next() % 1_000_000) / 1_000_000.0 * totalWeight
        var acc = 0.0
        for (idx, w) in weights.enumerated() {
            acc += w
            if acc >= u { return idx }
        }
        return weights.count - 1
    }

    private static func shuffleDeterministically(_ items: inout [SolverReplayRecord], rng: inout EnvRNG) {
        guard items.count > 1 else { return }
        for i in stride(from: items.count - 1, through: 1, by: -1) {
            let j = Int(rng.next() % UInt64(i + 1))
            if i != j { items.swapAt(i, j) }
        }
    }
}

public enum OADsSpectralGuard {
    public static func clampOverAmplifiedDirections(
        baseWeights: [Double],
        deltaWeights: [Double],
        shape: (rows: Int, cols: Int),
        config: OADsSpectralClampConfig = OADsSpectralClampConfig()
    ) -> OADsSpectralClampResult {
        let count = shape.rows * shape.cols
        guard shape.rows > 0, shape.cols > 0,
            baseWeights.count == count, deltaWeights.count == count
        else {
            return OADsSpectralClampResult(
                clampedDelta: deltaWeights,
                baseSpectralNorm: 0,
                deltaSpectralNormBefore: 0,
                deltaSpectralNormAfter: 0,
                wasClamped: false,
                scaleFactor: 1.0
            )
        }
        let baseNorm = topSingularTriple(baseWeights, rows: shape.rows, cols: shape.cols, iters: config.powerIterations).sigma
        let limit = config.maxAmplification * max(baseNorm, config.normFloor)
        let beforeTriple = topSingularTriple(deltaWeights, rows: shape.rows, cols: shape.cols, iters: config.powerIterations)
        guard beforeTriple.sigma > limit else {
            return OADsSpectralClampResult(
                clampedDelta: deltaWeights,
                baseSpectralNorm: baseNorm,
                deltaSpectralNormBefore: beforeTriple.sigma,
                deltaSpectralNormAfter: beforeTriple.sigma,
                wasClamped: false,
                scaleFactor: 1.0
            )
        }
        var current = deltaWeights
        deflateOverAmplifiedDirections(&current, shape: shape, limit: limit, iters: config.powerIterations)
        let finalNorm = topSingularTriple(current, rows: shape.rows, cols: shape.cols, iters: config.powerIterations).sigma
        let ratio = beforeTriple.sigma > 1e-12 ? finalNorm / beforeTriple.sigma : 1.0
        return OADsSpectralClampResult(
            clampedDelta: current,
            baseSpectralNorm: baseNorm,
            deltaSpectralNormBefore: beforeTriple.sigma,
            deltaSpectralNormAfter: finalNorm,
            wasClamped: true,
            scaleFactor: ratio
        )
    }

    private static func deflateOverAmplifiedDirections(
        _ current: inout [Double],
        shape: (rows: Int, cols: Int),
        limit: Double,
        iters: Int
    ) {
        for _ in 0 ..< 4 {
            let triple = topSingularTriple(current, rows: shape.rows, cols: shape.cols, iters: iters)
            guard triple.sigma > limit else { break }
            let excess = triple.sigma - limit
            for r in 0 ..< shape.rows {
                let ur = triple.u[r] * excess
                let baseOffset = r * shape.cols
                for c in 0 ..< shape.cols {
                    current[baseOffset + c] -= ur * triple.v[c]
                }
            }
        }
        let afterNorm = topSingularTriple(current, rows: shape.rows, cols: shape.cols, iters: iters).sigma
        if afterNorm > limit && afterNorm > 1e-12 {
            let shrink = limit / afterNorm
            for i in current.indices { current[i] *= shrink }
        }
    }

    private struct SingularTriple {
        let sigma: Double
        let u: [Double]
        let v: [Double]
    }

    private static func topSingularTriple(
        _ matrix: [Double],
        rows: Int,
        cols: Int,
        iters: Int
    ) -> SingularTriple {
        var v = (0 ..< cols).map { Double($0 + 1) }
        normalize(&v)
        var u = [Double](repeating: 0, count: rows)
        var sigma = 0.0
        for _ in 0 ..< iters {
            for r in 0 ..< rows {
                var sum = 0.0
                let offset = r * cols
                for c in 0 ..< cols { sum += matrix[offset + c] * v[c] }
                u[r] = sum
            }
            sigma = normalize(&u)
            if sigma <= 1e-12 { return SingularTriple(sigma: 0, u: u, v: v) }
            for c in 0 ..< cols {
                var sum = 0.0
                for r in 0 ..< rows { sum += matrix[r * cols + c] * u[r] }
                v[c] = sum
            }
            _ = normalize(&v)
        }
        return SingularTriple(sigma: sigma, u: u, v: v)
    }

    @discardableResult
    private static func normalize(_ vec: inout [Double]) -> Double {
        var sq = 0.0
        for x in vec { sq += x * x }
        let norm = sqrt(sq)
        if norm > 1e-12 {
            let inv = 1.0 / norm
            for i in vec.indices { vec[i] *= inv }
        }
        return norm
    }
}
