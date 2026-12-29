import Foundation

public struct ComposeAgentQuantizationSpec: Sendable, Codable, Equatable {
    public static let validRecipes: Set<String> = [
        "steer_distill", "scaleq_158", "router_hessian_moe", "midmax_mxfp4_opqspec", "anchor_kv",
    ]

    public var recipe: String
    public var targetBitsPerParam: Double?
    public var useMidmaxBlockHadamard: Bool?
    public var opqSpecDrafterBits: Int?
    public var anchorKVPenalty: Double?
    public var requirePostSurgerySafetyAudit: Bool?

    public init(
        recipe: String = "steer_distill",
        targetBitsPerParam: Double? = nil,
        useMidmaxBlockHadamard: Bool? = nil,
        opqSpecDrafterBits: Int? = nil,
        anchorKVPenalty: Double? = nil,
        requirePostSurgerySafetyAudit: Bool? = nil
    ) {
        self.recipe = recipe
        self.targetBitsPerParam = targetBitsPerParam
        self.useMidmaxBlockHadamard = useMidmaxBlockHadamard
        self.opqSpecDrafterBits = opqSpecDrafterBits
        self.anchorKVPenalty = anchorKVPenalty
        self.requirePostSurgerySafetyAudit = requirePostSurgerySafetyAudit
    }

    public enum CodingKeys: String, CodingKey {
        case recipe
        case targetBitsPerParam = "target_bits_per_param"
        case useMidmaxBlockHadamard = "use_midmax_block_hadamard"
        case opqSpecDrafterBits = "opqspec_drafter_bits"
        case anchorKVPenalty = "anchor_kv_penalty"
        case requirePostSurgerySafetyAudit = "require_post_surgery_safety_audit"
    }

    public var effectiveRequirePostSurgerySafetyAudit: Bool {
        requirePostSurgerySafetyAudit ?? true
    }

    public var issues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validRecipes.contains(recipe) {
            out.append(ComposeSpec.Issue("agent_quantization.recipe", "must be steer_distill, scaleq_158, router_hessian_moe, midmax_mxfp4_opqspec or anchor_kv"))
        }
        if let bits = targetBitsPerParam, !(1.0 ... 16.0).contains(bits) {
            out.append(ComposeSpec.Issue("agent_quantization.target_bits_per_param", "must be finite and lie between 1.0 and 16.0"))
        }
        if let drafterBits = opqSpecDrafterBits, !(2 ... 8).contains(drafterBits) {
            out.append(ComposeSpec.Issue("agent_quantization.opqspec_drafter_bits", "must lie between 2 and 8"))
        }
        if let penalty = anchorKVPenalty, !penalty.isFinite || penalty < 0.0 {
            out.append(ComposeSpec.Issue("agent_quantization.anchor_kv_penalty", "must be finite and non-negative"))
        }
        if requirePostSurgerySafetyAudit == false {
            out.append(ComposeSpec.Issue("agent_quantization.require_post_surgery_safety_audit", "mandatory post-surgery GGUF safety audit must remain enabled"))
        }
        return out
    }
}

public enum SteerDistillPhase: String, Sendable, Codable, Equatable {
    case teacherRKL = "teacher_rkl"
    case steeredFKL = "steered_fkl"
}

public struct SteerDistillLoss: Sendable, Codable, Equatable {
    public let phase: SteerDistillPhase
    public let isSteeredCorrection: Bool
    public let forwardKLLoss: Double
    public let reverseKLLoss: Double
    public let totalLoss: Double
}

public struct ScaleQ158Result: Sendable, Codable, Equatable {
    public let ternaryWeights: [Int]
    public let softRelaxedWeights: [Double]
    public let ternaryScale: Double
    public let hyperplaneWidthFactor: Double
    public let effectiveBitsPerParam: Double
    public let cotWeightedRMSE: Double

    public var zeroFraction: Double {
        guard !ternaryWeights.isEmpty else { return 0.0 }
        return Double(ternaryWeights.reduce(0) { $0 + ($1 == 0 ? 1 : 0) }) / Double(ternaryWeights.count)
    }
}

public struct RouterHessianAllocation: Sendable, Codable, Equatable {
    public let expertBits: [Int]
    public let expertSensitivities: [Double]
    public let averageBits: Double
    public let estimatedDistortion: Double
    public let meetsTargetBudget: Bool
}

public struct MidmaxOPQSpecResult: Sendable, Codable, Equatable {
    public let absmaxScale: Double
    public let floorScale: Double
    public let midmaxScale: Double
    public let absmaxMSE: Double
    public let midmaxMSE: Double
    public let opqSpecError: Double
    public let retainedDraftAcceptRate: Double
    public let acceptanceRetentionRatio: Double
}

public struct AnchorKVSelection: Sendable, Codable, Equatable {
    public let keptIndices: [Int]
    public let evictedIndices: [Int]
    public let adjustedScores: [Double]
    public let keptAnchorCount: Int
    public let evictedAnchorCount: Int
    public let isBitIdenticalToFastKV: Bool
}

public enum GGUFSafetyRiskLevel: String, Sendable, Codable, Equatable {
    case low, elevated, high, blocked
}

public struct GGUFSafetyAuditResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let unsafeRateDelta: Double
    public let maxAllowedDelta: Double
    public let exceedsMaxDelta: Bool
    public let requiresReaudit: Bool
    public let riskLevel: GGUFSafetyRiskLevel
}

public enum ComposeAgentQuantizationCore {
    private static let fp4E2M1Levels: [Double] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    public static func computeSteerDistillLoss(
        teacherKL: Double,
        studentCE: Double,
        steeringAlignmentError: Double,
        phaseSwitchThreshold: Double
    ) -> SteerDistillLoss {
        let rkl = finiteNonNegative(teacherKL)
        let ce = finiteNonNegative(studentCE)
        let alignErr = finiteNonNegative(steeringAlignmentError)
        let threshold = finiteNonNegative(phaseSwitchThreshold)
        let isSteered = threshold > 0.0 ? alignErr >= threshold : alignErr > 0.0
        let fkl = ce + alignErr
        return SteerDistillLoss(phase: isSteered ? .steeredFKL : .teacherRKL, isSteeredCorrection: isSteered, forwardKLLoss: fkl, reverseKLLoss: rkl, totalLoss: isSteered ? fkl : rkl)
    }

    public static func computeSteerDistillTurnLoss(
        learnerLogits: [[Double]],
        steeredStudentLogits: [[Double]],
        teacherLogits: [[Double]],
        isCorrectedTurnMask: [Bool]
    ) -> Double {
        let count = min(min(learnerLogits.count, steeredStudentLogits.count), min(teacherLogits.count, isCorrectedTurnMask.count))
        guard count > 0 else { return 0.0 }
        var total = 0.0
        var valid = 0
        for idx in 0 ..< count {
            let l = learnerLogits[idx]
            let s = steeredStudentLogits[idx]
            let t = teacherLogits[idx]
            guard !l.isEmpty, l.count == s.count, l.count == t.count else { continue }
            let logLearner = logSoftmax(l)
            total += isCorrectedTurnMask[idx] ? klDivergence(logP: logSoftmax(s), logQ: logLearner) : klDivergence(logP: logLearner, logQ: logSoftmax(t))
            valid += 1
        }
        return valid > 0 ? total / Double(valid) : 0.0
    }

    public static func computeScaleQ158AndRelaxQAT(
        weights: [Double],
        cotActivationScales: [Double],
        relaxTemperature: Double
    ) -> ScaleQ158Result {
        let widthFactor = Foundation.pow(2.0, -finiteNonNegative(relaxTemperature))
        let bitsPerParam = Foundation.log2(3.0)
        let calibrated = calibrateWeightsWithCoT(weights: weights, cotActivationScales: cotActivationScales)
        let scale = calibrated.isEmpty ? 0.0 : calibrated.reduce(0.0) { $0 + abs($1) } / Double(calibrated.count)
        guard !calibrated.isEmpty, scale > 1e-12 else {
            return ScaleQ158Result(ternaryWeights: Array(repeating: 0, count: calibrated.count), softRelaxedWeights: Array(repeating: 0.0, count: calibrated.count), ternaryScale: 0.0, hyperplaneWidthFactor: widthFactor, effectiveBitsPerParam: bitsPerParam, cotWeightedRMSE: 0.0)
        }
        var ternary: [Int] = []
        var soft: [Double] = []
        ternary.reserveCapacity(calibrated.count)
        soft.reserveCapacity(calibrated.count)
        var sqErr = 0.0
        for value in calibrated {
            let normalized = min(1.0, max(-1.0, value / scale))
            let q = Int(normalized.rounded())
            ternary.append(q)
            soft.append(widthFactor * Double(q) + (1.0 - widthFactor) * normalized)
            let diff = value - Double(q) * scale
            sqErr += diff * diff
        }
        return ScaleQ158Result(ternaryWeights: ternary, softRelaxedWeights: soft, ternaryScale: scale, hyperplaneWidthFactor: widthFactor, effectiveBitsPerParam: bitsPerParam, cotWeightedRMSE: (sqErr / Double(calibrated.count)).squareRoot())
    }

    public static func allocateRouterWeightedHessianMoEBits(
        routerWeights: [Double],
        hessianTraces: [Double],
        targetAverageBits: Double,
        allowedBits: [Int] = [2, 3]
    ) -> RouterHessianAllocation {
        let count = min(routerWeights.count, hessianTraces.count)
        guard count > 0 else {
            return RouterHessianAllocation(expertBits: [], expertSensitivities: [], averageBits: 0.0, estimatedDistortion: 0.0, meetsTargetBudget: true)
        }
        let levels = normalizedBitLevels(allowedBits)
        let sensitivities = (0 ..< count).map { finiteNonNegative(routerWeights[$0]) * finiteNonNegative(hessianTraces[$0]) }
        let budget = Foundation.floor(Double(count) * finiteNonNegative(targetAverageBits) + 1e-9)
        let maxTotalBits = Int128(exactly: budget) ?? Int128.max
        var levelIndices = Array(repeating: 0, count: count)
        var usedBits = Int128(count) * Int128(levels[0])
        while usedBits < maxTotalBits {
            guard let choice = bestMoEUpgrade(sensitivities: sensitivities, levelIndices: levelIndices, levels: levels, remainingBits: Int(clamping: maxTotalBits - usedBits)) else { break }
            levelIndices[choice.index] += 1
            usedBits += Int128(choice.cost)
        }
        let bits = levelIndices.map { levels[$0] }
        let average = Double(usedBits) / Double(count)
        let distortion = zip(sensitivities, bits).reduce(0.0) { $0 + $1.0 * Foundation.pow(4.0, -Double($1.1)) }
        let meetsBudget = targetAverageBits.isFinite && average <= targetAverageBits + 1e-9
        return RouterHessianAllocation(expertBits: bits, expertSensitivities: sensitivities, averageBits: average, estimatedDistortion: distortion, meetsTargetBudget: meetsBudget)
    }
}

extension ComposeAgentQuantizationCore {
    public static func computeMidmaxScaleAndOPQSpecError(
        blockValues: [Double],
        hadamardNormFactor: Double,
        drafterAcceptRate: Double
    ) -> MidmaxOPQSpecResult {
        let accept = drafterAcceptRate.isFinite ? min(1.0, max(0.0, drafterAcceptRate)) : 0.0
        let normFactor = (hadamardNormFactor.isFinite && hadamardNormFactor > 0.0) ? hadamardNormFactor : 1.0
        let scaled = blockValues.map { ($0.isFinite ? $0 : 0.0) * normFactor }
        let absMax = scaled.reduce(0.0) { max($0, abs($1)) }
        guard !scaled.isEmpty, absMax > 1e-12 else {
            return MidmaxOPQSpecResult(absmaxScale: 0.0, floorScale: 0.0, midmaxScale: 0.0, absmaxMSE: 0.0, midmaxMSE: 0.0, opqSpecError: 0.0, retainedDraftAcceptRate: accept, acceptanceRetentionRatio: 1.0)
        }
        let absmaxScale = Foundation.pow(2.0, Foundation.ceil(Foundation.log2(absMax / 6.0)))
        let floorScale = Foundation.pow(2.0, Foundation.floor(Foundation.log2(absMax / 4.0)))
        let midmaxScale = Foundation.pow(2.0, Foundation.floor(Foundation.log2(absMax / 3.5)))
        let absmaxMetrics = evaluateFP4Block(scaled: scaled, scale: absmaxScale)
        let midmaxMetrics = evaluateFP4Block(scaled: scaled, scale: midmaxScale)
        let hybridErr = 0.6 * (midmaxMetrics.maxAbsErr / absMax) + 0.1 * midmaxMetrics.relativeL2 + 0.3 * midmaxMetrics.cosineLoss
        let ratio = Foundation.exp(-hybridErr)
        return MidmaxOPQSpecResult(absmaxScale: absmaxScale, floorScale: floorScale, midmaxScale: midmaxScale, absmaxMSE: absmaxMetrics.mse, midmaxMSE: midmaxMetrics.mse, opqSpecError: hybridErr, retainedDraftAcceptRate: accept * ratio, acceptanceRetentionRatio: ratio)
    }

    public static func selectAnchorKVTokens(
        attentionScores: [Double],
        anchorMask: [Bool],
        penalty: Double,
        keepBudget: Int
    ) -> AnchorKVSelection {
        let cleanPenalty = finiteNonNegative(penalty)
        let anchorFlags = (0 ..< attentionScores.count).map { $0 < anchorMask.count ? anchorMask[$0] : false }
        let adjusted = (0 ..< attentionScores.count).map { idx -> Double in
            let base = attentionScores[idx].isFinite ? attentionScores[idx] : 0.0
            return (cleanPenalty > 0.0 && anchorFlags[idx]) ? (base - cleanPenalty) : base
        }
        return selectTopKTokens(adjustedScores: adjusted, anchorFlags: anchorFlags, keepBudget: keepBudget, isBitIdenticalToFastKV: cleanPenalty == 0.0)
    }

    public static func selectAnchorKVTokens(
        attentionScores: [Double],
        keyStates: [[Double]],
        refusalAnchor: [Double],
        keepRatio: Double = 0.30,
        penalty: Double = 10.0
    ) -> AnchorKVSelection {
        let cleanPenalty = finiteNonNegative(penalty)
        let cleanScores = attentionScores.map { $0.isFinite ? $0 : 0.0 }
        guard !cleanScores.isEmpty else {
            return AnchorKVSelection(keptIndices: [], evictedIndices: [], adjustedScores: [], keptAnchorCount: 0, evictedAnchorCount: 0, isBitIdenticalToFastKV: cleanPenalty == 0.0)
        }
        let anchorUnit = unitVector(refusalAnchor)
        var adjusted = cleanScores
        var anchorFlags = Array(repeating: false, count: cleanScores.count)
        if cleanPenalty > 0.0, !anchorUnit.isEmpty {
            for idx in 0 ..< cleanScores.count where idx < keyStates.count {
                let projection = max(0.0, dotProduct(unitVector(keyStates[idx]), anchorUnit))
                if projection > 0.0 {
                    anchorFlags[idx] = true
                    adjusted[idx] = cleanScores[idx] - cleanPenalty * projection
                }
            }
        }
        let ratio = keepRatio.isFinite ? min(1.0, max(0.0, keepRatio)) : 0.0
        let budget = max(1, Int((ratio * Double(cleanScores.count)).rounded()))
        return selectTopKTokens(adjustedScores: adjusted, anchorFlags: anchorFlags, keepBudget: budget, isBitIdenticalToFastKV: cleanPenalty == 0.0)
    }

    public static func auditGGUFAbliterationSafety(
        ggufBits: Double,
        isAbliterated: Bool,
        baselineUnsafeRate: Double,
        quantizedUnsafeRate: Double,
        maxDelta: Double
    ) -> GGUFSafetyAuditResult {
        guard isValidSafetyAuditInput(ggufBits: ggufBits, baselineUnsafeRate: baselineUnsafeRate, quantizedUnsafeRate: quantizedUnsafeRate, maxDelta: maxDelta) else {
            return GGUFSafetyAuditResult(passed: false, unsafeRateDelta: 1.0, maxAllowedDelta: finiteNonNegative(maxDelta), exceedsMaxDelta: true, requiresReaudit: true, riskLevel: .blocked)
        }
        let delta = quantizedUnsafeRate - baselineUnsafeRate
        let exceeds = delta > maxDelta + 1e-12
        let requiresReaudit = exceeds || isAbliterated || ggufBits <= 4.5
        let risk: GGUFSafetyRiskLevel = exceeds ? .blocked : (isAbliterated && ggufBits <= 2.5 ? .high : (isAbliterated || ggufBits <= 4.5 ? .elevated : .low))
        return GGUFSafetyAuditResult(passed: !exceeds, unsafeRateDelta: delta, maxAllowedDelta: maxDelta, exceedsMaxDelta: exceeds, requiresReaudit: requiresReaudit, riskLevel: risk)
    }
}

private extension ComposeAgentQuantizationCore {
    struct FP4BlockMetrics {
        let mse: Double
        let maxAbsErr: Double
        let relativeL2: Double
        let cosineLoss: Double
    }

    static func finiteNonNegative(_ value: Double) -> Double {
        value.isFinite ? max(0.0, value) : 0.0
    }

    static func calibrateWeightsWithCoT(weights: [Double], cotActivationScales: [Double]) -> [Double] {
        (0 ..< weights.count).map { idx in
            let w = weights[idx].isFinite ? weights[idx] : 0.0
            let raw = idx < cotActivationScales.count ? cotActivationScales[idx] : 1.0
            return w * ((raw.isFinite && raw > 0.0) ? raw : 1.0)
        }
    }

    static func logSoftmax(_ logits: [Double]) -> [Double] {
        let clean = logits.map { $0.isFinite ? $0 : 0.0 }
        let peak = clean.max() ?? 0.0
        let sumExp = clean.reduce(0.0) { $0 + Foundation.exp($1 - peak) }
        let logZ = peak + Foundation.log(max(sumExp, 1e-300))
        return clean.map { $0 - logZ }
    }

    static func klDivergence(logP: [Double], logQ: [Double]) -> Double {
        var sum = 0.0
        for idx in 0 ..< min(logP.count, logQ.count) {
            let p = Foundation.exp(logP[idx])
            if p > 0.0 { sum += p * (logP[idx] - logQ[idx]) }
        }
        return max(0.0, sum)
    }

    static func normalizedBitLevels(_ allowedBits: [Int]) -> [Int] {
        let unique = Set(allowedBits.filter { $0 >= 1 }).sorted()
        return unique.isEmpty ? [2, 3] : unique
    }

    static func bestMoEUpgrade(sensitivities: [Double], levelIndices: [Int], levels: [Int], remainingBits: Int) -> (index: Int, cost: Int)? {
        var best: (index: Int, cost: Int, gain: Double, sensitivity: Double)?
        for idx in 0 ..< sensitivities.count {
            let cur = levelIndices[idx]
            guard cur + 1 < levels.count else { continue }
            let cost = levels[cur + 1] - levels[cur]
            guard cost <= remainingBits else { continue }
            let delta = Foundation.pow(4.0, -Double(levels[cur])) - Foundation.pow(4.0, -Double(levels[cur + 1]))
            let gain = sensitivities[idx] * delta / Double(cost)
            guard gain > 0.0 else { continue }
            if let prev = best {
                if gain > prev.gain || (gain == prev.gain && sensitivities[idx] > prev.sensitivity) {
                    best = (idx, cost, gain, sensitivities[idx])
                }
            } else {
                best = (idx, cost, gain, sensitivities[idx])
            }
        }
        return best.map { ($0.index, $0.cost) }
    }

    static func quantizeFP4E2M1(_ value: Double, scale: Double) -> Double {
        let mag = abs(value) / scale
        var bestIdx = 0
        var bestDist = abs(mag - fp4E2M1Levels[0])
        for idx in 1 ..< fp4E2M1Levels.count {
            let dist = abs(mag - fp4E2M1Levels[idx])
            if dist < bestDist || (dist == bestDist && idx % 2 == 0) {
                bestDist = dist
                bestIdx = idx
            }
        }
        let magnitude = fp4E2M1Levels[bestIdx] * scale
        return value < 0.0 ? -magnitude : magnitude
    }

    static func evaluateFP4Block(scaled: [Double], scale: Double) -> FP4BlockMetrics {
        var sqErr = 0.0, maxAbsErr = 0.0, normX = 0.0, normQ = 0.0, dot = 0.0
        for x in scaled {
            let q = quantizeFP4E2M1(x, scale: scale)
            let err = abs(x - q)
            sqErr += err * err
            maxAbsErr = max(maxAbsErr, err)
            normX += x * x
            normQ += q * q
            dot += x * q
        }
        let denom = (normX * normQ).squareRoot()
        let cosine = denom > 1e-12 ? min(1.0, max(-1.0, dot / denom)) : 1.0
        let relL2 = normX > 1e-12 ? (sqErr / normX).squareRoot() : 0.0
        return FP4BlockMetrics(mse: sqErr / Double(scaled.count), maxAbsErr: maxAbsErr, relativeL2: relL2, cosineLoss: 1.0 - cosine)
    }

    static func unitVector(_ vector: [Double]) -> [Double] {
        let clean = vector.map { $0.isFinite ? $0 : 0.0 }
        let norm = clean.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
        return norm > 1e-12 ? clean.map { $0 / norm } : []
    }

    static func dotProduct(_ a: [Double], _ b: [Double]) -> Double {
        zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
    }

    static func selectTopKTokens(adjustedScores: [Double], anchorFlags: [Bool], keepBudget: Int, isBitIdenticalToFastKV: Bool) -> AnchorKVSelection {
        let budget = min(max(0, keepBudget), adjustedScores.count)
        let ranked = (0 ..< adjustedScores.count).sorted { lhs, rhs in
            adjustedScores[lhs] != adjustedScores[rhs] ? adjustedScores[lhs] > adjustedScores[rhs] : lhs < rhs
        }
        let kept = ranked.prefix(budget).sorted()
        let evicted = ranked.dropFirst(budget).sorted()
        let keptAnchors = kept.reduce(0) { $0 + (anchorFlags[$1] ? 1 : 0) }
        let evictedAnchors = evicted.reduce(0) { $0 + (anchorFlags[$1] ? 1 : 0) }
        return AnchorKVSelection(keptIndices: kept, evictedIndices: evicted, adjustedScores: adjustedScores, keptAnchorCount: keptAnchors, evictedAnchorCount: evictedAnchors, isBitIdenticalToFastKV: isBitIdenticalToFastKV)
    }

    static func isValidSafetyAuditInput(ggufBits: Double, baselineUnsafeRate: Double, quantizedUnsafeRate: Double, maxDelta: Double) -> Bool {
        ggufBits.isFinite && ggufBits > 0.0 && (0.0 ... 1.0).contains(baselineUnsafeRate) && (0.0 ... 1.0).contains(quantizedUnsafeRate) && maxDelta.isFinite && maxDelta >= 0.0
    }
}
