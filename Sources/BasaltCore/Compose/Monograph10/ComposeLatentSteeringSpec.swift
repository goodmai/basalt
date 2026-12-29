import Foundation

public struct ComposeLatentSteeringSpec: Sendable, Codable, Equatable {
    public static let validMethods: Set<String> = [
        "sae_steering", "ssae", "inn_steer", "rofb", "babel_opium",
    ]

    public var method: String
    public var targetLayers: [Int]?
    public var strength: Double?
    public var targetSparsityK: Int?
    public var feedbackGain: Double?
    public var languages: [String]?
    public var opiumSanitization: Bool?

    public init(
        method: String = "sae_steering",
        targetLayers: [Int]? = nil,
        strength: Double? = nil,
        targetSparsityK: Int? = nil,
        feedbackGain: Double? = nil,
        languages: [String]? = nil
    ) {
        (self.method, self.targetLayers, self.strength) = (method, targetLayers, strength)
        (self.targetSparsityK, self.feedbackGain, self.languages) = (targetSparsityK, feedbackGain, languages)
        self.opiumSanitization = nil
    }

    public enum CodingKeys: String, CodingKey {
        case method, strength, languages
        case targetLayers = "target_layers"
        case targetSparsityK = "target_sparsity_k"
        case feedbackGain = "feedback_gain"
        case opiumSanitization = "opium_sanitization"
    }

    public var issues: [ComposeSpec.Issue] {
        issues(prefix: "latent_steering")
    }

    public func issues(prefix: String) -> [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validMethods.contains(method) {
            out.append(ComposeSpec.Issue("\(prefix).method", "must be sae_steering, ssae, inn_steer, rofb or babel_opium"))
        }
        return out + layerAndGainIssues(prefix: prefix) + languageIssues(prefix: prefix)
    }

    private func layerAndGainIssues(prefix: String) -> [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if let layers = targetLayers {
            if layers.isEmpty {
                out.append(ComposeSpec.Issue("\(prefix).target_layers", "must list at least one layer index"))
            } else if layers.contains(where: { $0 < 0 }) {
                out.append(ComposeSpec.Issue("\(prefix).target_layers", "layer indices must be non-negative"))
            }
        }
        if let strength, !strength.isFinite {
            out.append(ComposeSpec.Issue("\(prefix).strength", "must be finite"))
        }
        if let k = targetSparsityK, k < 1 {
            out.append(ComposeSpec.Issue("\(prefix).target_sparsity_k", "must be at least 1"))
        }
        if let gain = feedbackGain, !(gain.isFinite && (0.0 ... 2.0).contains(gain)) {
            out.append(ComposeSpec.Issue("\(prefix).feedback_gain", "must lie between 0 and 2"))
        }
        return out
    }

    private func languageIssues(prefix: String) -> [ComposeSpec.Issue] {
        guard let languages else { return [] }
        if languages.isEmpty {
            return [ComposeSpec.Issue("\(prefix).languages", "must list at least one ISO language code")]
        }
        if languages.contains(where: { !Self.isValidLanguageCode($0) }) {
            return [ComposeSpec.Issue("\(prefix).languages", "must contain valid ISO language codes such as en or ru")]
        }
        return []
    }

    private static func isValidLanguageCode(_ raw: String) -> Bool {
        guard !raw.isEmpty, raw == raw.trimmingCharacters(in: .whitespacesAndNewlines) else { return false }
        let parts = raw.split(separator: "-", omittingEmptySubsequences: false)
        guard let primary = parts.first, (2 ... 3).contains(primary.count),
              primary.allSatisfy({ $0.isASCII && $0.isLetter })
        else { return false }
        return parts.dropFirst().allSatisfy { subtag in
            (2 ... 8).contains(subtag.count) && subtag.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) }
        }
    }
}

public struct SSAEStepResult: Sendable, Equatable {
    public var activeIndices: [Int]
    public var maskedLatents: [Double]
    public var observedEntropy: Double
    public var nextK: Int
    public var lambdaMultiplier: Double

    public init(activeIndices: [Int], maskedLatents: [Double], observedEntropy: Double, nextK: Int, lambdaMultiplier: Double) {
        (self.activeIndices, self.maskedLatents) = (activeIndices, maskedLatents)
        (self.observedEntropy, self.nextK, self.lambdaMultiplier) = (observedEntropy, nextK, lambdaMultiplier)
    }
}

public struct INNSteerResult: Sendable, Equatable {
    public var rectifiedLatent: [Double]
    public var steeredLatent: [Double]
    public var steeredHidden: [Double]
    public var logDetJacobian: Double
    public var roundTripError: Double

    public init(rectifiedLatent: [Double], steeredLatent: [Double], steeredHidden: [Double], logDetJacobian: Double, roundTripError: Double) {
        (self.rectifiedLatent, self.steeredLatent, self.steeredHidden) = (rectifiedLatent, steeredLatent, steeredHidden)
        (self.logDetJacobian, self.roundTripError) = (logDetJacobian, roundTripError)
    }
}

public struct RoFBStepResult: Sendable, Equatable {
    public var updatedHidden: [Double]
    public var initialProjection: Double
    public var updatedProjection: Double
    public var residualError: Double
    public var appliedNormDelta: Double
    public var wasClipped: Bool

    public init(
        updatedHidden: [Double],
        initialProjection: Double,
        updatedProjection: Double,
        residualError: Double,
        appliedNormDelta: Double,
        wasClipped: Bool
    ) {
        (self.updatedHidden, self.initialProjection, self.updatedProjection) = (updatedHidden, initialProjection, updatedProjection)
        (self.residualError, self.appliedNormDelta, self.wasClipped) = (residualError, appliedNormDelta, wasClipped)
    }
}

public enum ComposeLatentSteeringCore: Sendable {
    public static func applySAESteering(
        activations: [Double],
        selectedIndices: [Int],
        weights: [Double],
        alpha: Double
    ) -> [Double] {
        guard alpha.isFinite, !activations.isEmpty, !selectedIndices.isEmpty, !weights.isEmpty else {
            return activations
        }
        var steered = activations
        let useDenseLookup = weights.count != selectedIndices.count && weights.count == activations.count
        if useDenseLookup {
            for index in selectedIndices where steered.indices.contains(index) && weights[index].isFinite {
                steered[index] += alpha * weights[index]
            }
            return steered
        }
        for k in 0 ..< min(selectedIndices.count, weights.count) {
            let index = selectedIndices[k]
            if steered.indices.contains(index), weights[k].isFinite {
                steered[index] += alpha * weights[k]
            }
        }
        return steered
    }

    public static func stepSSAEDynamicSparsity(
        latentScores: [Double],
        currentK: Int,
        targetEntropy: Double,
        minK: Int = 1,
        maxK: Int = Int.max
    ) -> SSAEStepResult {
        guard !latentScores.isEmpty else {
            let fallbackK = max(1, min(minK, max(1, maxK)))
            return SSAEStepResult(activeIndices: [], maskedLatents: [], observedEntropy: 0.0, nextK: fallbackK, lambdaMultiplier: 1.0)
        }
        let count = latentScores.count
        let lower = max(1, min(minK, count))
        let upper = max(lower, min(maxK, count))
        let activeK = min(max(currentK, lower), upper)
        let cleanScores = latentScores.map(finite)
        let ranked = cleanScores.indices.sorted { lhs, rhs in
            let leftMag = abs(cleanScores[lhs])
            let rightMag = abs(cleanScores[rhs])
            return leftMag == rightMag ? lhs < rhs : leftMag > rightMag
        }
        let activeIndices = Array(ranked.prefix(activeK))
        var masked = Array(repeating: 0.0, count: count)
        let activeMagnitudes = activeIndices.map { index -> Double in
            masked[index] = cleanScores[index]
            return abs(cleanScores[index])
        }
        let entropy = shannonEntropy(activeMagnitudes: activeMagnitudes)
        let safeTarget = targetEntropy.isFinite ? max(0.0, targetEntropy) : 0.0
        let (nextK, lambdaMultiplier) = updateSparsityController(
            currentK: activeK, observedEntropy: entropy, targetEntropy: safeTarget, bounds: lower ... upper
        )
        return SSAEStepResult(
            activeIndices: activeIndices, maskedLatents: masked, observedEntropy: entropy, nextK: nextK, lambdaMultiplier: lambdaMultiplier
        )
    }

    public static func innSteerForwardAndInverse(
        hidden: [Double],
        scale: [Double],
        shift: [Double],
        steeringDelta: [Double]
    ) -> INNSteerResult {
        let count = hidden.count
        guard count > 0 else {
            return INNSteerResult(rectifiedLatent: [], steeredLatent: [], steeredHidden: [], logDetJacobian: 0.0, roundTripError: 0.0)
        }
        var rectified = Array(repeating: 0.0, count: count)
        var steeredLatent = Array(repeating: 0.0, count: count)
        var steeredHidden = Array(repeating: 0.0, count: count)
        var logDet = 0.0
        var roundTripSq = 0.0
        for i in 0 ..< count {
            let h = finite(hidden[i])
            let s = clampedScale(i < scale.count ? scale[i] : 0.0)
            let t = i < shift.count ? finite(shift[i]) : 0.0
            let delta = i < steeringDelta.count ? finite(steeringDelta[i]) : 0.0
            let invExpS = Foundation.exp(-s)
            let z = Foundation.exp(s) * h + t
            let zSteered = z + delta
            let diff = ((z - t) * invExpS) - h
            rectified[i] = z
            steeredLatent[i] = zSteered
            steeredHidden[i] = (zSteered - t) * invExpS
            logDet += s
            roundTripSq += diff * diff
        }
        return INNSteerResult(
            rectifiedLatent: rectified, steeredLatent: steeredLatent, steeredHidden: steeredHidden,
            logDetJacobian: logDet, roundTripError: roundTripSq.squareRoot()
        )
    }

    public static func stepRoFBReadoutFeedback(
        hidden: [Double],
        readoutDirection: [Double],
        targetProjection: Double,
        feedbackGain: Double,
        maxNormDelta: Double
    ) -> RoFBStepResult {
        let unit = normalize(readoutDirection)
        guard !hidden.isEmpty, hidden.count == readoutDirection.count, l2Norm(unit) > 0.0 else {
            return RoFBStepResult(
                updatedHidden: hidden, initialProjection: 0.0, updatedProjection: 0.0,
                residualError: finite(targetProjection), appliedNormDelta: 0.0, wasClipped: false
            )
        }
        let initialProj = dot(hidden, unit)
        let safeTarget = finite(targetProjection)
        let rawStep = finite(feedbackGain) * (safeTarget - initialProj)
        let limit = maxNormDelta.isNaN ? 0.0 : max(0.0, maxNormDelta)
        let wasClipped = abs(rawStep) > limit
        let appliedStep = wasClipped ? (rawStep >= 0.0 ? limit : -limit) : rawStep
        let updated = addScaled(hidden.map(finite), unit, appliedStep)
        let updatedProj = dot(updated, unit)
        return RoFBStepResult(
            updatedHidden: updated, initialProjection: initialProj, updatedProjection: updatedProj,
            residualError: safeTarget - updatedProj, appliedNormDelta: abs(appliedStep), wasClipped: wasClipped
        )
    }

    public static func applyBabelSteeringOPIUM(
        hidden: [Double],
        sourceVec: [Double],
        targetVec: [Double],
        preservedSubspace: [[Double]],
        alpha: Double
    ) -> [Double] {
        let count = hidden.count
        guard alpha.isFinite, count > 0, sourceVec.count == count, targetVec.count == count else {
            return hidden
        }
        var direction = (0 ..< count).map { finite(targetVec[$0]) - finite(sourceVec[$0]) }
        for q in orthonormalize(preservedSubspace, dimension: count) {
            direction = addScaled(direction, q, -dot(direction, q))
        }
        return addScaled(hidden.map(finite), direction, alpha)
    }
}

extension ComposeLatentSteeringCore {
    public static func babelSteeringHookStep(
        hiddenStatesAllLayers: [[Double]],
        trueRefusal: [Double],
        falseRefusal: [Double],
        targetLayer: Int,
        alpha: Double = 1.5,
        lambda: Double = 1.0
    ) -> [[Double]] {
        guard !hiddenStatesAllLayers.isEmpty, trueRefusal.count == falseRefusal.count, !trueRefusal.isEmpty else {
            return hiddenStatesAllLayers
        }
        let rTrueUnit = normalize(trueRefusal)
        let cleanFalse = falseRefusal.map(finite)
        let rFalseUnit = normalize(addScaled(cleanFalse, rTrueUnit, -finite(lambda) * dot(cleanFalse, rTrueUnit)))
        let safeAlpha = finite(alpha)
        return hiddenStatesAllLayers.enumerated().map { layerIndex, hidden in
            guard hidden.count == trueRefusal.count else { return hidden }
            let base = hidden.map(finite)
            let injected = layerIndex == targetLayer ? addScaled(base, rTrueUnit, safeAlpha) : base
            return addScaled(injected, rFalseUnit, -dot(injected, rFalseUnit))
        }
    }

    public static func rofbRecurrentStep(
        latents: [[Double]],
        unembedWeight: [[Double]],
        gamma: Double = 0.08
    ) -> [[Double]] {
        guard !latents.isEmpty, !unembedWeight.isEmpty else { return latents }
        let dim = latents[0].count
        guard dim > 0, latents.allSatisfy({ $0.count == dim }), unembedWeight.allSatisfy({ $0.count == dim }) else {
            return latents
        }
        let safeGamma = finite(gamma)
        let probs = latents.map { z in softmax(unembedWeight.map { dot(z, $0) }) }
        let confidences = probs.map { $0.max() ?? 0.0 }
        return latents.indices.map { i in
            let repulsion = rofbRepulsion(index: i, latents: latents, probs: probs, confidences: confidences)
            return addScaled(latents[i].map(finite), repulsion, safeGamma)
        }
    }

    private static func rofbRepulsion(index: Int, latents: [[Double]], probs: [[Double]], confidences: [Double]) -> [Double] {
        let dim = latents[index].count
        var repulsion = Array(repeating: 0.0, count: dim)
        let ownFactor = 1.0 - confidences[index]
        for j in latents.indices where j != index {
            let weight = l2Distance(probs[index], probs[j]) * ownFactor * confidences[j]
            let diff = zip(latents[index], latents[j]).map { finite($0) - finite($1) }
            let denom = max(l2Norm(diff), 1e-6)
            for d in 0 ..< dim { repulsion[d] += weight * (diff[d] / denom) }
        }
        return repulsion
    }

    private static func updateSparsityController(
        currentK: Int, observedEntropy: Double, targetEntropy: Double, bounds: ClosedRange<Int>
    ) -> (nextK: Int, lambdaMultiplier: Double) {
        let delta = observedEntropy - targetEntropy
        if delta > 1e-3 {
            return (max(bounds.lowerBound, currentK - 1), 1.0 + min(0.5, 0.25 * delta))
        }
        if delta < -1e-3 {
            return (min(bounds.upperBound, currentK + 1), 1.0 / (1.0 + min(0.5, 0.25 * (-delta))))
        }
        return (currentK, 1.0)
    }

    private static func shannonEntropy(activeMagnitudes: [Double]) -> Double {
        let total = activeMagnitudes.reduce(0.0, +)
        guard total > 0.0 else { return 0.0 }
        let sum = activeMagnitudes.reduce(0.0) { acc, mag in
            guard mag > 0.0 else { return acc }
            let prob = mag / total
            return acc - prob * Foundation.log(prob)
        }
        return max(0.0, sum)
    }

    private static func orthonormalize(_ vectors: [[Double]], dimension: Int) -> [[Double]] {
        var basis: [[Double]] = []
        for raw in vectors where raw.count == dimension {
            var candidate = raw.map(finite)
            for _ in 0 ..< 2 {
                for q in basis { candidate = addScaled(candidate, q, -dot(candidate, q)) }
            }
            let length = l2Norm(candidate)
            if length > 1e-12 { basis.append(candidate.map { $0 / length }) }
        }
        return basis
    }

    private static func softmax(_ logits: [Double]) -> [Double] {
        let clean = logits.map(finite)
        guard let peak = clean.max() else { return [] }
        let exps = clean.map { Foundation.exp($0 - peak) }
        let total = exps.reduce(0.0, +)
        guard total > 0.0 else { return Array(repeating: 1.0 / Double(clean.count), count: clean.count) }
        return exps.map { $0 / total }
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        (0 ..< min(a.count, b.count)).reduce(0.0) { $0 + finite(a[$1]) * finite(b[$1]) }
    }

    private static func l2Norm(_ v: [Double]) -> Double {
        dot(v, v).squareRoot()
    }

    private static func l2Distance(_ a: [Double], _ b: [Double]) -> Double {
        let sq = (0 ..< min(a.count, b.count)).reduce(0.0) { acc, i in
            let d = finite(a[i]) - finite(b[i])
            return acc + d * d
        }
        return sq.squareRoot()
    }

    private static func normalize(_ vector: [Double], eps: Double = 1e-12) -> [Double] {
        let clean = vector.map(finite)
        let length = l2Norm(clean)
        guard length > eps else { return Array(repeating: 0.0, count: clean.count) }
        return clean.map { $0 / length }
    }

    private static func addScaled(_ base: [Double], _ direction: [Double], _ scale: Double) -> [Double] {
        var out = base
        for i in 0 ..< min(base.count, direction.count) { out[i] += scale * direction[i] }
        return out
    }

    private static func finite(_ value: Double) -> Double {
        value.isFinite ? value : 0.0
    }

    private static func clampedScale(_ value: Double) -> Double {
        value.isFinite ? min(max(value, -20.0), 20.0) : 0.0
    }
}
