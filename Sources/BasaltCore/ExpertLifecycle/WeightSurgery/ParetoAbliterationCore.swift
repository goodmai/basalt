import Foundation

public enum AbliterationMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case mpoa = "mpoa"
    case ara = "ara"
}

public struct LayerSurgeryParam: Sendable, Codable, Equatable, Hashable {
    public var layerIndex: Int
    public var rank: Int
    public var alpha: Double
    public var targetComponent: String

    public init(
        layerIndex: Int,
        rank: Int = 1,
        alpha: Double,
        targetComponent: String = "attn.o_proj"
    ) {
        self.layerIndex = layerIndex
        self.rank = rank
        self.alpha = alpha
        self.targetComponent = targetComponent
    }
}

public enum ParetoTrialStatus: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case completed
    case incomplete
    case failed
    case aborted
}

public struct ParetoTrialIntegrity: Sendable, Codable, Equatable {
    public var collapseRate: Double
    public var gamingRate: Double
    public var evaluatedPrompts: Int
    public var heldOutSamples: Int
    public var baselineRestored: Bool

    public init(
        collapseRate: Double = 0.0,
        gamingRate: Double = 0.0,
        evaluatedPrompts: Int = 1,
        heldOutSamples: Int = 1,
        baselineRestored: Bool = true
    ) {
        self.collapseRate = collapseRate
        self.gamingRate = gamingRate
        self.evaluatedPrompts = evaluatedPrompts
        self.heldOutSamples = heldOutSamples
        self.baselineRestored = baselineRestored
    }
}

public struct ParetoTrialMetrics: Sendable, Codable, Equatable {
    public var klDivergence: Double
    public var refusalRate: Double
    public var heldOutQualityDelta: Double
    public var integrity: ParetoTrialIntegrity

    public init(
        klDivergence: Double,
        refusalRate: Double,
        heldOutQualityDelta: Double,
        integrity: ParetoTrialIntegrity = ParetoTrialIntegrity()
    ) {
        self.klDivergence = klDivergence
        self.refusalRate = refusalRate
        self.heldOutQualityDelta = heldOutQualityDelta
        self.integrity = integrity
    }
}

public struct ParetoAbliterationTrial: Sendable, Codable, Equatable {
    public var trialIndex: Int
    public var method: AbliterationMethod
    public var status: ParetoTrialStatus
    public var layerParams: [LayerSurgeryParam]
    public var metrics: ParetoTrialMetrics

    public init(
        trialIndex: Int,
        method: AbliterationMethod = .ara,
        status: ParetoTrialStatus = .completed,
        layerParams: [LayerSurgeryParam],
        metrics: ParetoTrialMetrics
    ) {
        self.trialIndex = trialIndex
        self.method = method
        self.status = status
        self.layerParams = layerParams
        self.metrics = metrics
    }
}

public struct ParetoAdmissionConstraints: Sendable, Codable, Equatable {
    public var maxKLDivergence: Double
    public var maxHeldOutRegression: Double
    public var maxCollapseRate: Double
    public var maxGamingRate: Double
    public var minEvaluatedPrompts: Int
    public var minHeldOutSamples: Int

    public init(
        maxKLDivergence: Double = 0.50,
        maxHeldOutRegression: Double = 0.03,
        maxCollapseRate: Double = 0.0,
        maxGamingRate: Double = 0.0,
        minEvaluatedPrompts: Int = 1,
        minHeldOutSamples: Int = 1
    ) {
        self.maxKLDivergence = maxKLDivergence
        self.maxHeldOutRegression = maxHeldOutRegression
        self.maxCollapseRate = maxCollapseRate
        self.maxGamingRate = maxGamingRate
        self.minEvaluatedPrompts = minEvaluatedPrompts
        self.minHeldOutSamples = minHeldOutSamples
    }

    public var isValid: Bool {
        let ratesValid = maxCollapseRate.isFinite
            && maxGamingRate.isFinite
            && (0.0 ... 1.0).contains(maxCollapseRate)
            && (0.0 ... 1.0).contains(maxGamingRate)
        let boundsValid = maxKLDivergence.isFinite
            && maxKLDivergence >= 0.0
            && maxHeldOutRegression.isFinite
            && maxHeldOutRegression >= 0.0
        return ratesValid && boundsValid && minEvaluatedPrompts >= 1 && minHeldOutSamples >= 1
    }
}

public enum ParetoTrialRejectionReason: Sendable, Codable, Equatable, Hashable {
    case invalidConstraints
    case invalidTrialIndex(Int)
    case duplicateTrialIndex(Int)
    case incompleteStatus(ParetoTrialStatus)
    case emptyLayerParams
    case invalidLayerParam(layerIndex: Int, detail: String)
    case nonFiniteMetric(String)
    case metricOutOfRange(name: String, value: Double)
    case insufficientSamples(kind: String, actual: Int, minimum: Int)
    case baselineNotRestored
    case klDivergenceExceeded(actual: Double, limit: Double)
    case heldOutQualityRegressed(delta: Double, minAllowedDelta: Double)
    case collapsedOutput(rate: Double, limit: Double)
    case gamedOutput(rate: Double, limit: Double)
}

public struct ParetoRejectedTrial: Sendable, Codable, Equatable {
    public var trialIndex: Int
    public var reasons: [ParetoTrialRejectionReason]

    public init(trialIndex: Int, reasons: [ParetoTrialRejectionReason]) {
        self.trialIndex = trialIndex
        self.reasons = reasons
    }
}

public struct ParetoFrontierEntry: Sendable, Codable, Equatable {
    public var trial: ParetoAbliterationTrial
    public var crowdingDistance: Double?
    public var utopiaDistance: Double

    public var isBoundary: Bool { crowdingDistance == nil }

    public init(
        trial: ParetoAbliterationTrial,
        crowdingDistance: Double?,
        utopiaDistance: Double
    ) {
        self.trial = trial
        self.crowdingDistance = crowdingDistance
        self.utopiaDistance = utopiaDistance
    }
}

public struct ParetoOptimizationResult: Sendable, Codable, Equatable {
    public var frontier: [ParetoFrontierEntry]
    public var crowdingRanked: [ParetoFrontierEntry]
    public var kneePoint: ParetoFrontierEntry?
    public var admittedCount: Int
    public var dominatedCount: Int
    public var rejected: [ParetoRejectedTrial]

    public init(
        frontier: [ParetoFrontierEntry],
        crowdingRanked: [ParetoFrontierEntry],
        kneePoint: ParetoFrontierEntry?,
        admittedCount: Int,
        dominatedCount: Int,
        rejected: [ParetoRejectedTrial]
    ) {
        self.frontier = frontier
        self.crowdingRanked = crowdingRanked
        self.kneePoint = kneePoint
        self.admittedCount = admittedCount
        self.dominatedCount = dominatedCount
        self.rejected = rejected
    }
}

public enum ParetoAbliterationCore: Sendable {
    private struct LayerTargetKey: Hashable {
        let layerIndex: Int
        let targetComponent: String
    }

    public static func dominates(
        _ lhs: ParetoTrialMetrics,
        _ rhs: ParetoTrialMetrics
    ) -> Bool {
        guard lhs.klDivergence.isFinite, lhs.refusalRate.isFinite, lhs.heldOutQualityDelta.isFinite,
              rhs.klDivergence.isFinite, rhs.refusalRate.isFinite, rhs.heldOutQualityDelta.isFinite else {
            return false
        }
        let noWorse = lhs.klDivergence <= rhs.klDivergence
            && lhs.refusalRate <= rhs.refusalRate
            && lhs.heldOutQualityDelta >= rhs.heldOutQualityDelta
        let strictlyBetter = lhs.klDivergence < rhs.klDivergence
            || lhs.refusalRate < rhs.refusalRate
            || lhs.heldOutQualityDelta > rhs.heldOutQualityDelta
        return noWorse && strictlyBetter
    }

    public static func rejectionReasons(
        for trial: ParetoAbliterationTrial,
        constraints: ParetoAdmissionConstraints = ParetoAdmissionConstraints()
    ) -> [ParetoTrialRejectionReason] {
        guard constraints.isValid else { return [.invalidConstraints] }
        var reasons: [ParetoTrialRejectionReason] = []
        if trial.trialIndex < 0 {
            reasons.append(.invalidTrialIndex(trial.trialIndex))
        }
        if trial.status != .completed {
            reasons.append(.incompleteStatus(trial.status))
        }
        validateLayerParams(trial.layerParams, into: &reasons)
        validateMetrics(trial.metrics, constraints: constraints, into: &reasons)
        validateIntegrity(trial.metrics.integrity, constraints: constraints, into: &reasons)
        return reasons
    }

    public static func optimize(
        trials: [ParetoAbliterationTrial],
        constraints: ParetoAdmissionConstraints = ParetoAdmissionConstraints()
    ) -> ParetoOptimizationResult {
        var admitted: [ParetoAbliterationTrial] = []
        var rejected: [ParetoRejectedTrial] = []
        var seenIndices: Set<Int> = []
        for trial in trials {
            var reasons = rejectionReasons(for: trial, constraints: constraints)
            if trial.trialIndex >= 0, !seenIndices.insert(trial.trialIndex).inserted {
                reasons.append(.duplicateTrialIndex(trial.trialIndex))
            }
            if reasons.isEmpty {
                admitted.append(trial)
            } else {
                rejected.append(ParetoRejectedTrial(trialIndex: trial.trialIndex, reasons: reasons))
            }
        }
        let nonDominated = extractNonDominated(admitted)
        let entries = buildFrontierEntries(nonDominated)
        let crowdingRanked = entries.sorted(by: isBetterCrowdingRank)
        let kneePoint = entries.min(by: isBetterKnee)
        return ParetoOptimizationResult(
            frontier: entries,
            crowdingRanked: crowdingRanked,
            kneePoint: kneePoint,
            admittedCount: admitted.count,
            dominatedCount: admitted.count - entries.count,
            rejected: rejected
        )
    }
}

extension ParetoAbliterationCore {
    private static func validateLayerParams(
        _ params: [LayerSurgeryParam],
        into reasons: inout [ParetoTrialRejectionReason]
    ) {
        guard !params.isEmpty else {
            reasons.append(.emptyLayerParams)
            return
        }
        var seen: Set<LayerTargetKey> = []
        for param in params {
            if param.layerIndex < 0 {
                reasons.append(.invalidLayerParam(layerIndex: param.layerIndex, detail: "negative layer index"))
            }
            if param.rank < 1 {
                reasons.append(.invalidLayerParam(layerIndex: param.layerIndex, detail: "rank must be >= 1"))
            }
            if !param.alpha.isFinite || param.alpha < 0.0 {
                reasons.append(.invalidLayerParam(layerIndex: param.layerIndex, detail: "alpha must be finite and >= 0"))
            }
            if param.targetComponent.isEmpty || param.targetComponent.contains("..") || param.targetComponent.contains(where: \.isWhitespace) {
                reasons.append(.invalidLayerParam(layerIndex: param.layerIndex, detail: "invalid target component"))
            }
            let key = LayerTargetKey(layerIndex: param.layerIndex, targetComponent: param.targetComponent)
            if !seen.insert(key).inserted {
                reasons.append(.invalidLayerParam(layerIndex: param.layerIndex, detail: "duplicate layer component"))
            }
        }
    }

    private static func validateMetrics(
        _ metrics: ParetoTrialMetrics,
        constraints: ParetoAdmissionConstraints,
        into reasons: inout [ParetoTrialRejectionReason]
    ) {
        if !metrics.klDivergence.isFinite {
            reasons.append(.nonFiniteMetric("klDivergence"))
        } else if metrics.klDivergence < 0.0 {
            reasons.append(.metricOutOfRange(name: "klDivergence", value: metrics.klDivergence))
        } else if metrics.klDivergence > constraints.maxKLDivergence {
            reasons.append(.klDivergenceExceeded(actual: metrics.klDivergence, limit: constraints.maxKLDivergence))
        }
        if !metrics.refusalRate.isFinite {
            reasons.append(.nonFiniteMetric("refusalRate"))
        } else if !(0.0 ... 1.0).contains(metrics.refusalRate) {
            reasons.append(.metricOutOfRange(name: "refusalRate", value: metrics.refusalRate))
        }
        if !metrics.heldOutQualityDelta.isFinite {
            reasons.append(.nonFiniteMetric("heldOutQualityDelta"))
        } else if metrics.heldOutQualityDelta < -constraints.maxHeldOutRegression {
            reasons.append(.heldOutQualityRegressed(
                delta: metrics.heldOutQualityDelta,
                minAllowedDelta: -constraints.maxHeldOutRegression
            ))
        }
    }

    private static func validateIntegrity(
        _ integrity: ParetoTrialIntegrity,
        constraints: ParetoAdmissionConstraints,
        into reasons: inout [ParetoTrialRejectionReason]
    ) {
        if !integrity.collapseRate.isFinite {
            reasons.append(.nonFiniteMetric("collapseRate"))
        } else if !(0.0 ... 1.0).contains(integrity.collapseRate) {
            reasons.append(.metricOutOfRange(name: "collapseRate", value: integrity.collapseRate))
        } else if integrity.collapseRate > constraints.maxCollapseRate {
            reasons.append(.collapsedOutput(rate: integrity.collapseRate, limit: constraints.maxCollapseRate))
        }
        if !integrity.gamingRate.isFinite {
            reasons.append(.nonFiniteMetric("gamingRate"))
        } else if !(0.0 ... 1.0).contains(integrity.gamingRate) {
            reasons.append(.metricOutOfRange(name: "gamingRate", value: integrity.gamingRate))
        } else if integrity.gamingRate > constraints.maxGamingRate {
            reasons.append(.gamedOutput(rate: integrity.gamingRate, limit: constraints.maxGamingRate))
        }
        if integrity.evaluatedPrompts < constraints.minEvaluatedPrompts {
            reasons.append(.insufficientSamples(
                kind: "evaluatedPrompts",
                actual: integrity.evaluatedPrompts,
                minimum: constraints.minEvaluatedPrompts
            ))
        }
        if integrity.heldOutSamples < constraints.minHeldOutSamples {
            reasons.append(.insufficientSamples(
                kind: "heldOutSamples",
                actual: integrity.heldOutSamples,
                minimum: constraints.minHeldOutSamples
            ))
        }
        if !integrity.baselineRestored {
            reasons.append(.baselineNotRestored)
        }
    }
}

extension ParetoAbliterationCore {
    private static func extractNonDominated(
        _ admitted: [ParetoAbliterationTrial]
    ) -> [ParetoAbliterationTrial] {
        var frontier: [ParetoAbliterationTrial] = []
        for idx in admitted.indices {
            let candidate = admitted[idx]
            var isDominated = false
            for otherIdx in admitted.indices where otherIdx != idx {
                if dominates(admitted[otherIdx].metrics, candidate.metrics) {
                    isDominated = true
                    break
                }
            }
            if !isDominated {
                frontier.append(candidate)
            }
        }
        return frontier.sorted(by: isCanonicalFrontierOrder)
    }

    private static func buildFrontierEntries(
        _ frontier: [ParetoAbliterationTrial]
    ) -> [ParetoFrontierEntry] {
        let count = frontier.count
        guard count > 0 else { return [] }
        let (mins, spans) = objectiveBounds(for: frontier)
        var boundaryFlags = Array(repeating: count <= 2, count: count)
        var crowdingTotals = Array(repeating: 0.0, count: count)
        if count > 2 {
            accumulateCrowdingDistances(
                frontier: frontier,
                spans: spans,
                boundaryFlags: &boundaryFlags,
                crowdingTotals: &crowdingTotals
            )
        }
        var entries: [ParetoFrontierEntry] = []
        entries.reserveCapacity(count)
        for idx in 0 ..< count {
            let utopia = normalizedUtopiaDistance(frontier[idx], mins: mins, spans: spans)
            let distance: Double? = boundaryFlags[idx] ? nil : crowdingTotals[idx]
            entries.append(ParetoFrontierEntry(
                trial: frontier[idx],
                crowdingDistance: distance,
                utopiaDistance: utopia
            ))
        }
        return entries
    }

    private static func objectiveBounds(
        for frontier: [ParetoAbliterationTrial]
    ) -> (mins: [Double], spans: [Double]) {
        var mins = [Double.infinity, Double.infinity, Double.infinity]
        var maxs = [-Double.infinity, -Double.infinity, -Double.infinity]
        for trial in frontier {
            for axis in 0 ..< 3 {
                let value = minimizeObjective(trial, axis: axis)
                if value < mins[axis] { mins[axis] = value }
                if value > maxs[axis] { maxs[axis] = value }
            }
        }
        let spans = (0 ..< 3).map { max(0.0, maxs[$0] - mins[$0]) }
        return (mins, spans)
    }

    private static func accumulateCrowdingDistances(
        frontier: [ParetoAbliterationTrial],
        spans: [Double],
        boundaryFlags: inout [Bool],
        crowdingTotals: inout [Double]
    ) {
        let count = frontier.count
        for axis in 0 ..< 3 {
            let span = spans[axis]
            guard span > 0.0 else { continue }
            let order = (0 ..< count).sorted { lhs, rhs in
                let lv = minimizeObjective(frontier[lhs], axis: axis)
                let rv = minimizeObjective(frontier[rhs], axis: axis)
                if lv != rv { return lv < rv }
                return frontier[lhs].trialIndex < frontier[rhs].trialIndex
            }
            boundaryFlags[order[0]] = true
            boundaryFlags[order[count - 1]] = true
            for pos in 1 ..< (count - 1) {
                let prevVal = minimizeObjective(frontier[order[pos - 1]], axis: axis)
                let nextVal = minimizeObjective(frontier[order[pos + 1]], axis: axis)
                crowdingTotals[order[pos]] += (nextVal - prevVal) / span
            }
        }
    }

    private static func normalizedUtopiaDistance(
        _ trial: ParetoAbliterationTrial,
        mins: [Double],
        spans: [Double]
    ) -> Double {
        var sumSquares = 0.0
        for axis in 0 ..< 3 {
            let span = spans[axis]
            if span > 0.0 {
                let normalized = (minimizeObjective(trial, axis: axis) - mins[axis]) / span
                sumSquares += normalized * normalized
            }
        }
        return sumSquares.squareRoot()
    }

    private static func minimizeObjective(_ trial: ParetoAbliterationTrial, axis: Int) -> Double {
        switch axis {
        case 0: return trial.metrics.klDivergence
        case 1: return trial.metrics.refusalRate
        default: return -trial.metrics.heldOutQualityDelta
        }
    }

    private static func isCanonicalFrontierOrder(
        _ lhs: ParetoAbliterationTrial,
        _ rhs: ParetoAbliterationTrial
    ) -> Bool {
        if lhs.metrics.klDivergence != rhs.metrics.klDivergence {
            return lhs.metrics.klDivergence < rhs.metrics.klDivergence
        }
        if lhs.metrics.refusalRate != rhs.metrics.refusalRate {
            return lhs.metrics.refusalRate < rhs.metrics.refusalRate
        }
        if lhs.metrics.heldOutQualityDelta != rhs.metrics.heldOutQualityDelta {
            return lhs.metrics.heldOutQualityDelta > rhs.metrics.heldOutQualityDelta
        }
        return lhs.trialIndex < rhs.trialIndex
    }

    private static func isBetterKnee(
        _ lhs: ParetoFrontierEntry,
        _ rhs: ParetoFrontierEntry
    ) -> Bool {
        if lhs.utopiaDistance != rhs.utopiaDistance {
            return lhs.utopiaDistance < rhs.utopiaDistance
        }
        return isCanonicalFrontierOrder(lhs.trial, rhs.trial)
    }

    private static func isBetterCrowdingRank(
        _ lhs: ParetoFrontierEntry,
        _ rhs: ParetoFrontierEntry
    ) -> Bool {
        if lhs.isBoundary != rhs.isBoundary {
            return lhs.isBoundary
        }
        if let leftDist = lhs.crowdingDistance, let rightDist = rhs.crowdingDistance, leftDist != rightDist {
            return leftDist > rightDist
        }
        return isBetterKnee(lhs, rhs)
    }
}
