import Foundation

public enum HardExcisionSelectionPlanner {
    public static func validateExcision(
        totalExperts: Int,
        removeIndices: [Int],
        topK: Int
    ) throws(HardExcisionError) -> (excised: [Int], retained: [Int]) {
        guard totalExperts > 0, topK > 0 else {
            throw .invalidExpertCount(total: totalExperts, remove: removeIndices.count, topK: topK)
        }
        var seen = Set<Int>()
        for index in removeIndices {
            guard index >= 0 && index < totalExperts else {
                throw .expertIndexOutOfBounds(index: index, total: totalExperts)
            }
            if !seen.insert(index).inserted {
                throw .duplicateExpertIndex(index: index)
            }
        }
        let retainedCount = totalExperts - seen.count
        guard retainedCount >= topK, !seen.isEmpty else {
            throw .invalidExpertCount(total: totalExperts, remove: seen.count, topK: topK)
        }
        let excised = seen.sorted()
        let retained = (0 ..< totalExperts).filter { !seen.contains($0) }
        return (excised, retained)
    }

    public static func computeFirstOrderSaliency(
        gateWeights: [[Double]],
        expertNorms: [[Double]],
        spec: FirstOrderSaliencySpec = .reap
    ) throws(HardExcisionError) -> [Double] {
        guard !gateWeights.isEmpty, gateWeights.count == expertNorms.count else {
            throw .shapeMismatch(
                expected: "non-empty gateWeights matching expertNorms token count",
                actual: "gates=\(gateWeights.count), norms=\(expertNorms.count)"
            )
        }
        let numExperts = gateWeights[0].count
        guard numExperts > 0 else {
            throw .shapeMismatch(expected: "numExperts > 0", actual: "0")
        }
        var rawSum = Array(repeating: 0.0, count: numExperts)
        var routedCount = Array(repeating: 0, count: numExperts)
        for t in gateWeights.indices {
            let gRow = gateWeights[t]
            let nRow = expertNorms[t]
            guard gRow.count == numExperts, nRow.count == numExperts else {
                throw .shapeMismatch(
                    expected: "width \(numExperts)",
                    actual: "gates=\(gRow.count), norms=\(nRow.count)"
                )
            }
            for e in 0 ..< numExperts {
                let g = gRow[e]
                let norm = nRow[e]
                guard g.isFinite, norm.isFinite else {
                    throw .nonFiniteTensor(name: "saliency_input[\(t),\(e)]")
                }
                guard g > 0 else { continue }
                routedCount[e] += 1
                let gTerm = powInt(max(g, 0.0), spec.gateExponent)
                let nTerm = powInt(max(norm, 0.0), spec.normExponent)
                rawSum[e] += gTerm * nTerm
            }
        }
        return (0 ..< numExperts).map { e in
            let denom = powInt(Double(max(1, routedCount[e])), spec.frequencyExponent)
            return rawSum[e] / denom
        }
    }

    public static func selectExcisedIndices(
        saliency: [Double],
        removeCount: Int,
        topK: Int
    ) throws(HardExcisionError) -> (excised: [Int], retained: [Int]) {
        let total = saliency.count
        guard total > 0, removeCount > 0, total - removeCount >= topK else {
            throw .invalidExpertCount(total: total, remove: removeCount, topK: topK)
        }
        guard saliency.allSatisfy(\.isFinite) else {
            throw .nonFiniteTensor(name: "saliency")
        }
        let ordered = saliency.indices.sorted { lhs, rhs in
            if saliency[lhs] != saliency[rhs] {
                return saliency[lhs] < saliency[rhs]
            }
            return lhs < rhs
        }
        let excised = Array(ordered.prefix(removeCount)).sorted()
        return try validateExcision(totalExperts: total, removeIndices: excised, topK: topK)
    }

    public static func computeOptEPSelection(
        gateWeights: [[Double]],
        expertNorms: [[Double]],
        removeCount: Int,
        topK: Int,
        steps: Int = 25,
        learningRate: Double = 0.25
    ) throws(HardExcisionError) -> OptEPSelectionPlan {
        let saliency = try computeFirstOrderSaliency(gateWeights: gateWeights, expertNorms: expertNorms, spec: .reap)
        let total = saliency.count
        let retainCount = total - removeCount
        guard removeCount > 0, retainCount >= topK, steps > 0, learningRate > 0, learningRate.isFinite else {
            throw .invalidExpertCount(total: total, remove: removeCount, topK: topK)
        }
        let rarityWeights = computeRarityWeights(gateWeights: gateWeights, numExperts: total)
        let weightedImportance = computeWeightedImportance(
            gateWeights: gateWeights,
            expertNorms: expertNorms,
            rarityWeights: rarityWeights,
            numExperts: total
        )
        let peak = max(weightedImportance.max() ?? 1.0, 1e-12)
        let normalized = weightedImportance.map { $0 / peak }
        var z = Array(repeating: Double(retainCount) / Double(total), count: total)
        var history: [Double] = []
        history.reserveCapacity(steps)
        for _ in 0 ..< steps {
            let objective = zip(z, normalized).reduce(0.0) { $0 + $1.0 * $1.1 }
            history.append(objective)
            for e in 0 ..< total {
                let grad = normalized[e] + 0.05 * (2.0 * z[e] - 1.0)
                z[e] += learningRate * grad
            }
            z = projectCappedSimplex(z, targetSum: Double(retainCount))
        }
        let ordered = (0 ..< total).sorted { lhs, rhs in
            if z[lhs] != z[rhs] { return z[lhs] < z[rhs] }
            if saliency[lhs] != saliency[rhs] { return saliency[lhs] < saliency[rhs] }
            return lhs < rhs
        }
        let excised = Array(ordered.prefix(removeCount)).sorted()
        let validated = try validateExcision(totalExperts: total, removeIndices: excised, topK: topK)
        return OptEPSelectionPlan(
            continuousMask: z,
            excisedIndices: validated.excised,
            retainedIndices: validated.retained,
            objectiveHistory: history
        )
    }

    public static func rerouteScores(
        logits: [Double],
        retainedIndices: [Int],
        topK: Int,
        scaleRule: TrainedScaleRuleMode,
        routedScale: Double = 1.0
    ) throws(HardExcisionError) -> ReroutedExpertWeights {
        guard !logits.isEmpty, logits.allSatisfy(\.isFinite), routedScale.isFinite else {
            throw .nonFiniteTensor(name: "router_logits")
        }
        guard topK > 0, retainedIndices.count >= topK else {
            throw .invalidExpertCount(total: logits.count, remove: logits.count - retainedIndices.count, topK: topK)
        }
        for idx in retainedIndices where idx < 0 || idx >= logits.count {
            throw .expertIndexOutOfBounds(index: idx, total: logits.count)
        }
        let maxLogit = logits.max() ?? 0.0
        let exps = logits.map { exp($0 - maxLogit) }
        let expSum = max(exps.reduce(0.0, +), 1e-20)
        let fullProbs = exps.map { $0 / expSum }
        let rankedLocal = retainedIndices.indices.sorted { lhs, rhs in
            let pL = fullProbs[retainedIndices[lhs]]
            let pR = fullProbs[retainedIndices[rhs]]
            if pL != pR { return pL > pR }
            return retainedIndices[lhs] < retainedIndices[rhs]
        }
        let chosenLocal = Array(rankedLocal.prefix(topK))
        let chosenGlobal = chosenLocal.map { retainedIndices[$0] }
        let rawTop = chosenGlobal.map { fullProbs[$0] }
        let weights: [Double]
        switch scaleRule {
        case .preserveRenorm:
            let denom = max(rawTop.reduce(0.0, +), 1e-20)
            weights = rawTop.map { routedScale * ($0 / denom) }
        case .keepRaw:
            weights = rawTop
        }
        return ReroutedExpertWeights(weights: weights, localIndices: chosenLocal, globalIndices: chosenGlobal)
    }
}

extension HardExcisionSelectionPlanner {
    private static func powInt(_ base: Double, _ exp: Int) -> Double {
        switch exp {
        case 0: return 1.0
        case 1: return base
        case 2: return base * base
        default: return Foundation.pow(base, Double(exp))
        }
    }

    private static func computeRarityWeights(gateWeights: [[Double]], numExperts: Int) -> [Double] {
        var counts = Array(repeating: 0.0, count: numExperts)
        for row in gateWeights {
            for e in 0 ..< numExperts where row[e] > 0 {
                counts[e] += 1.0
            }
        }
        let invFreq = counts.map { 1.0 / max($0, 1.0) }
        return gateWeights.map { row in
            var w = 0.0
            for e in 0 ..< numExperts where row[e] > 0 {
                w = max(w, invFreq[e])
            }
            return max(w, 1e-6)
        }
    }

    private static func computeWeightedImportance(
        gateWeights: [[Double]],
        expertNorms: [[Double]],
        rarityWeights: [Double],
        numExperts: Int
    ) -> [Double] {
        var scores = Array(repeating: 0.0, count: numExperts)
        for t in gateWeights.indices {
            let rw = rarityWeights[t]
            for e in 0 ..< numExperts where gateWeights[t][e] > 0 {
                scores[e] += rw * gateWeights[t][e] * max(expertNorms[t][e], 0.0)
            }
        }
        return scores
    }

    private static func projectCappedSimplex(_ values: [Double], targetSum: Double) -> [Double] {
        let minVal = (values.min() ?? 0.0) - 1.0
        let maxVal = (values.max() ?? 1.0)
        var lo = minVal
        var hi = maxVal
        for _ in 0 ..< 48 {
            let mid = 0.5 * (lo + hi)
            let total = values.reduce(0.0) { $0 + min(1.0, max(0.0, $1 - mid)) }
            if total > targetSum {
                lo = mid
            } else {
                hi = mid
            }
        }
        let tau = 0.5 * (lo + hi)
        return values.map { min(1.0, max(0.0, $0 - tau)) }
    }
}
