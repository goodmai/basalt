import Foundation

private func requireFiniteRange(_ value: Double, in range: ClosedRange<Double>, _ message: String) throws(BasaltError) {
    guard value.isFinite, range.contains(value) else { throw .invalidRequestStructure(details: message) }
}

private func requireFinitePositive(_ value: Double, _ message: String) throws(BasaltError) {
    guard value.isFinite, value > 0.0 else { throw .invalidRequestStructure(details: message) }
}

public struct LanguageSteeringConfig: Sendable, Codable, Equatable {
    public let suppressEnglishStrength: Double
    public let targetAlpha: Double
    public let minNormFloor: Double
    public init(suppressEnglishStrength: Double = 1.0, targetAlpha: Double = 1.0, minNormFloor: Double = 1e-6) throws(BasaltError) {
        try requireFiniteRange(suppressEnglishStrength, in: 0.0 ... 1.0, "lang-steer: suppressEnglishStrength must be in [0, 1]")
        guard targetAlpha.isFinite, targetAlpha >= 0.0 else { throw .invalidRequestStructure(details: "lang-steer: targetAlpha must be finite and non-negative") }
        try requireFinitePositive(minNormFloor, "lang-steer: minNormFloor must be finite and positive")
        self.suppressEnglishStrength = suppressEnglishStrength; self.targetAlpha = targetAlpha; self.minNormFloor = minNormFloor
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(suppressEnglishStrength: try c.decodeIfPresent(Double.self, forKey: .suppressEnglishStrength) ?? 1.0,
                      targetAlpha: try c.decodeIfPresent(Double.self, forKey: .targetAlpha) ?? 1.0,
                      minNormFloor: try c.decodeIfPresent(Double.self, forKey: .minNormFloor) ?? 1e-6)
    }
}

public struct OrthogonalizedLanguageBasis: Sendable, Codable, Equatable {
    public let dimension: Int; public let unitEnglish: [Double]; public let unitTargetPerp: [Double]
    public let rawCosine: Double; public let residualTargetNorm: Double
}

public struct LanguageFallbackReport: Sendable, Codable, Equatable {
    public let targetScalarCount, englishScalarCount, totalLetterScalars: Int
    public let englishFallbackRate: Double
}

public enum LanguageSelectionSteeringCore: Sendable {
    public static func dot(_ lhs: [Double], _ rhs: [Double]) -> Double {
        precondition(lhs.count == rhs.count, "lang-steer: dot length mismatch")
        var total = 0.0; for idx in 0 ..< lhs.count { total += lhs[idx] * rhs[idx] }; return total
    }

    public static func l2Norm(_ vector: [Double]) -> Double {
        var maxAbs = 0.0; for value in vector where abs(value) > maxAbs { maxAbs = abs(value) }
        guard maxAbs > 0.0 else { return 0.0 }
        var sumSq = 0.0; for value in vector { let scaled = value / maxAbs; sumSq += scaled * scaled }
        return maxAbs * sqrt(sumSq)
    }

    public static func orthogonalize(englishDirection: [Double], targetDirection: [Double], minNormFloor: Double = 1e-6) throws(BasaltError) -> OrthogonalizedLanguageBasis {
        try requireFinitePositive(minNormFloor, "lang-steer: minNormFloor must be finite and positive")
        guard !englishDirection.isEmpty, englishDirection.count == targetDirection.count else { throw .invalidRequestStructure(details: "lang-steer: direction vectors must be non-empty and match length") }
        try validateFinite(englishDirection, "lang-steer englishDirection")
        try validateFinite(targetDirection, "lang-steer targetDirection")
        let unitEn = try normalize(englishDirection, floor: minNormFloor, "englishDirection")
        let unitTgt = try normalize(targetDirection, floor: minNormFloor, "targetDirection")
        let cosine = dot(unitEn, unitTgt)
        var perp = subtractProj(unitTgt, unitEn, cosine)
        let residualNorm = l2Norm(perp)
        guard residualNorm.isFinite, residualNorm > minNormFloor else { throw .invalidRequestStructure(details: "lang-steer: targetDirection is collinear with englishDirection") }
        perp = subtractProj(perp, unitEn, dot(perp, unitEn))
        let unitPerp = try normalize(perp, floor: minNormFloor, "targetPerp")
        return OrthogonalizedLanguageBasis(dimension: unitEn.count, unitEnglish: unitEn, unitTargetPerp: unitPerp, rawCosine: cosine, residualTargetNorm: residualNorm)
    }

    public static func steer(hidden: [Double], basis: OrthogonalizedLanguageBasis, config: LanguageSteeringConfig) throws(BasaltError) -> [Double] {
        guard hidden.count == basis.dimension, basis.unitEnglish.count == basis.dimension, basis.unitTargetPerp.count == basis.dimension else {
            throw .invalidRequestStructure(details: "lang-steer: hidden or basis dimension mismatch")
        }
        try requireFiniteRange(config.suppressEnglishStrength, in: 0.0 ... 1.0, "lang-steer: suppressEnglishStrength must be in [0, 1]")
        guard config.targetAlpha.isFinite, config.targetAlpha >= 0.0 else {
            throw .invalidRequestStructure(details: "lang-steer: targetAlpha must be finite and non-negative")
        }
        try validateFinite(hidden, "lang-steer hidden")
        let enProj = dot(hidden, basis.unitEnglish)
        let sEn = config.suppressEnglishStrength
        let alpha = config.targetAlpha
        var out = [Double](repeating: 0.0, count: basis.dimension)
        for idx in 0 ..< basis.dimension {
            out[idx] = hidden[idx] - sEn * enProj * basis.unitEnglish[idx] + alpha * basis.unitTargetPerp[idx]
        }
        try validateFinite(out, "lang-steer output")
        return out
    }

    public static func detectEnglishFallbackRate(in text: String) -> LanguageFallbackReport {
        var englishCount = 0
        var targetCount = 0
        for scalar in text.unicodeScalars {
            let v = scalar.value
            if (0x41 ... 0x5A).contains(v) || (0x61 ... 0x7A).contains(v) {
                englishCount += 1
            } else if scalar.properties.isAlphabetic {
                targetCount += 1
            }
        }
        let total = englishCount + targetCount
        let rate = total == 0 ? 0.0 : Double(englishCount) / Double(total)
        return LanguageFallbackReport(targetScalarCount: targetCount, englishScalarCount: englishCount, totalLetterScalars: total, englishFallbackRate: rate)
    }

    private static func validateFinite(_ values: [Double], _ label: String) throws(BasaltError) {
        for value in values where !value.isFinite {
            throw .invalidRequestStructure(details: "\(label) contains non-finite values")
        }
    }

    private static func normalize(_ vector: [Double], floor: Double, _ label: String) throws(BasaltError) -> [Double] {
        let norm = l2Norm(vector)
        guard norm.isFinite, norm > floor else { throw .invalidRequestStructure(details: "lang-steer: \(label) norm below minNormFloor") }
        var out = [Double](repeating: 0.0, count: vector.count)
        for idx in 0 ..< vector.count { out[idx] = vector[idx] / norm }
        return out
    }

    private static func subtractProj(_ v: [Double], _ u: [Double], _ c: Double) -> [Double] {
        var out = [Double](repeating: 0.0, count: v.count)
        for idx in 0 ..< v.count { out[idx] = v[idx] - c * u[idx] }
        return out
    }
}

public struct MTArtifactCandidate: Sendable, Codable, Equatable {
    public let id, source, target: String
    public let qualityScore, complexityScore: Double
    public init(id: String, source: String, target: String, qualityScore: Double, complexityScore: Double) {
        self.id = id; self.source = source; self.target = target
        self.qualityScore = qualityScore; self.complexityScore = complexityScore
    }
}

public struct MTArtifactFilterConfig: Sendable, Codable, Equatable {
    public let minQualityScore, minComplexityScore, minLengthRatio, maxLengthRatio, maxFourGramRepetitionRatio: Double
    public init(minQualityScore: Double = 0.5, minComplexityScore: Double = 0.2, minLengthRatio: Double = 0.3, maxLengthRatio: Double = 3.0, maxFourGramRepetitionRatio: Double = 0.3) throws(BasaltError) {
        try requireFiniteRange(minQualityScore, in: 0.0 ... 1.0, "mt-filter: minQualityScore must be in [0, 1]")
        try requireFiniteRange(minComplexityScore, in: 0.0 ... 1.0, "mt-filter: minComplexityScore must be in [0, 1]")
        try requireFiniteRange(maxFourGramRepetitionRatio, in: 0.0 ... 1.0, "mt-filter: maxFourGramRepetitionRatio must be in [0, 1]")
        guard minLengthRatio.isFinite, maxLengthRatio.isFinite, minLengthRatio > 0.0, minLengthRatio <= maxLengthRatio else {
            throw .invalidRequestStructure(details: "mt-filter: length ratio bounds must satisfy 0 < min <= max")
        }
        self.minQualityScore = minQualityScore; self.minComplexityScore = minComplexityScore
        self.minLengthRatio = minLengthRatio; self.maxLengthRatio = maxLengthRatio
        self.maxFourGramRepetitionRatio = maxFourGramRepetitionRatio
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let q = try c.decodeIfPresent(Double.self, forKey: .minQualityScore) ?? 0.5
        let cx = try c.decodeIfPresent(Double.self, forKey: .minComplexityScore) ?? 0.2
        let lo = try c.decodeIfPresent(Double.self, forKey: .minLengthRatio) ?? 0.3
        let hi = try c.decodeIfPresent(Double.self, forKey: .maxLengthRatio) ?? 3.0
        let rep = try c.decodeIfPresent(Double.self, forKey: .maxFourGramRepetitionRatio) ?? 0.3
        try self.init(minQualityScore: q, minComplexityScore: cx, minLengthRatio: lo, maxLengthRatio: hi, maxFourGramRepetitionRatio: rep)
    }
}

public enum MTArtifactRejectionReason: String, Sendable, Codable, Equatable {
    case duplicateID, emptyIDOrText, nonFiniteScore, lowQuality, lowComplexity
    case lengthRatioOutOfBounds, excessiveFourGramRepetition
    case unresolvedPlaceholder, controlOrInvisibleCharacter, replacementCharacter
}

public struct MTArtifactRejection: Sendable, Codable, Equatable {
    public let id: String
    public let reasons: [MTArtifactRejectionReason]
}

public struct MTArtifactFilterResult: Sendable, Codable, Equatable {
    public let accepted: [MTArtifactCandidate]
    public let rejections: [MTArtifactRejection]
}

public enum MTArtifactFilterCore: Sendable {
    private struct FourGram: Hashable { let a, b, c, d: String }

    public static func filter(_ candidates: [MTArtifactCandidate], config: MTArtifactFilterConfig) -> MTArtifactFilterResult {
        var seen = Set<String>()
        var accepted: [MTArtifactCandidate] = []
        var rejections: [MTArtifactRejection] = []
        for candidate in candidates {
            if !seen.insert(candidate.id).inserted {
                rejections.append(MTArtifactRejection(id: candidate.id, reasons: [.duplicateID]))
                continue
            }
            let reasons = evaluate(candidate, config: config)
            if reasons.isEmpty { accepted.append(candidate) } else { rejections.append(MTArtifactRejection(id: candidate.id, reasons: reasons)) }
        }
        return MTArtifactFilterResult(accepted: accepted, rejections: rejections)
    }

    public static func fourGramRepetitionRatio(in text: String) -> Double {
        let tokens = tokenizeScalars(text)
        guard tokens.count >= 4 else { return 0.0 }
        let total = tokens.count - 3
        var unique = Set<FourGram>()
        for idx in 0 ..< total { unique.insert(FourGram(a: tokens[idx], b: tokens[idx + 1], c: tokens[idx + 2], d: tokens[idx + 3])) }
        return 1.0 - Double(unique.count) / Double(total)
    }

    private static func evaluate(_ candidate: MTArtifactCandidate, config: MTArtifactFilterConfig) -> [MTArtifactRejectionReason] {
        var reasons = evaluateScoresAndLength(candidate, config: config)
        if fourGramRepetitionRatio(in: candidate.target) > config.maxFourGramRepetitionRatio { reasons.append(.excessiveFourGramRepetition) }
        if hasReplacement(candidate.source) || hasReplacement(candidate.target) { reasons.append(.replacementCharacter) }
        if hasControlOrInvisible(candidate.source) || hasControlOrInvisible(candidate.target) { reasons.append(.controlOrInvisibleCharacter) }
        if hasUnresolvedPlaceholder(candidate.target) { reasons.append(.unresolvedPlaceholder) }
        return reasons
    }

    private static func evaluateScoresAndLength(_ candidate: MTArtifactCandidate, config: MTArtifactFilterConfig) -> [MTArtifactRejectionReason] {
        var reasons: [MTArtifactRejectionReason] = []
        let srcLen = nonWhitespaceCount(candidate.source)
        let tgtLen = nonWhitespaceCount(candidate.target)
        if nonWhitespaceCount(candidate.id) == 0 || srcLen == 0 || tgtLen == 0 { reasons.append(.emptyIDOrText) }
        if !candidate.qualityScore.isFinite || !candidate.complexityScore.isFinite {
            reasons.append(.nonFiniteScore)
        } else {
            if candidate.qualityScore < config.minQualityScore { reasons.append(.lowQuality) }
            if candidate.complexityScore < config.minComplexityScore { reasons.append(.lowComplexity) }
        }
        if srcLen > 0, tgtLen > 0 {
            let ratio = Double(tgtLen) / Double(srcLen)
            if ratio < config.minLengthRatio || ratio > config.maxLengthRatio { reasons.append(.lengthRatioOutOfBounds) }
        }
        return reasons
    }

    private static func nonWhitespaceCount(_ text: String) -> Int {
        var count = 0
        for scalar in text.unicodeScalars where !scalar.properties.isWhitespace { count += 1 }
        return count
    }

    private static func tokenizeScalars(_ text: String) -> [String] {
        var tokens: [String] = []
        var buffer = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if scalar.properties.isAlphabetic || scalar.properties.numericType != nil {
                for folded in scalar.properties.lowercaseMapping.unicodeScalars where folded.value != 0x0307 { buffer.append(folded) }
            } else if !buffer.isEmpty {
                tokens.append(String(buffer))
                buffer = String.UnicodeScalarView()
            }
        }
        if !buffer.isEmpty { tokens.append(String(buffer)) }
        return tokens
    }

    private static func hasReplacement(_ text: String) -> Bool { text.unicodeScalars.contains { $0.value == 0xFFFD } }

    private static func hasControlOrInvisible(_ text: String) -> Bool {
        for scalar in text.unicodeScalars {
            let v = scalar.value
            if v == 0x09 || v == 0x0A || v == 0x0D { continue }
            if MultilingualTextNormalizer.isInvisibleOrFormat(scalar) || v <= 0x1F || (0x7F ... 0x9F).contains(v) { return true }
            switch scalar.properties.generalCategory {
            case .control, .surrogate, .privateUse, .unassigned: return true
            default: continue
            }
        }
        return false
    }

    private static func hasUnresolvedPlaceholder(_ text: String) -> Bool {
        if text.range(of: "[TRANSLATE]", options: .caseInsensitive) != nil { return true }
        let scalars = Array(text.unicodeScalars)
        var openBraces = false
        var idx = 0
        while idx < scalars.count {
            let v = scalars[idx].value
            let next = idx + 1 < scalars.count ? scalars[idx + 1].value : 0
            if v == 0x7B && next == 0x7B { openBraces = true; idx += 2; continue }
            if openBraces && v == 0x7D && next == 0x7D { return true }
            if v == 0x25 && next == 0x25 { idx += 2; continue }
            if v == 0x25 && next == 0x73 { return true }
            idx += 1
        }
        return false
    }
}

public enum ArabicDialect: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case msa, egyptian, levantine, gulf, maghrebi, iraqi, sudanese, yemeni, najdi, hijazi, tunisian
}

public struct DialectPairwiseComparison: Sendable, Codable, Equatable {
    public let dialect: ArabicDialect
    public let winner, loser: String
    public let weight: Double
    public init(dialect: ArabicDialect, winner: String, loser: String, weight: Double = 1.0) {
        self.dialect = dialect; self.winner = winner; self.loser = loser; self.weight = weight
    }
}

public struct HaakkimBradleyTerryConfig: Sendable, Codable, Equatable {
    public let laplaceSmoothing, tolerance: Double
    public let maxIterations, maxModels: Int
    public init(laplaceSmoothing: Double = 0.5, maxIterations: Int = 500, tolerance: Double = 1e-8, maxModels: Int = 128) throws(BasaltError) {
        try requireFinitePositive(laplaceSmoothing, "haakkim-bt: laplaceSmoothing must be finite and positive")
        try requireFinitePositive(tolerance, "haakkim-bt: tolerance must be finite and positive")
        guard maxIterations > 0, maxModels >= 2 else { throw .invalidRequestStructure(details: "haakkim-bt: maxIterations must be > 0 and maxModels >= 2") }
        self.laplaceSmoothing = laplaceSmoothing; self.maxIterations = maxIterations; self.tolerance = tolerance; self.maxModels = maxModels
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let lap = try c.decodeIfPresent(Double.self, forKey: .laplaceSmoothing) ?? 0.5
        let it = try c.decodeIfPresent(Int.self, forKey: .maxIterations) ?? 500
        let tol = try c.decodeIfPresent(Double.self, forKey: .tolerance) ?? 1e-8
        let maxM = try c.decodeIfPresent(Int.self, forKey: .maxModels) ?? 128
        try self.init(laplaceSmoothing: lap, maxIterations: it, tolerance: tol, maxModels: maxM)
    }
}

public struct HaakkimModelRating: Sendable, Codable, Equatable {
    public let modelID: String
    public let logStrength: Double
    public let elo: Double
    public let rank: Int
}

public struct HaakkimBradleyTerryResult: Sendable, Codable, Equatable {
    public let dialect: ArabicDialect?
    public let ratings: [HaakkimModelRating]
    public let iterations: Int
    public let maxDelta: Double
    public let converged: Bool
}

public enum HaakkimBradleyTerryCore: Sendable {
    private static let eloScale = 400.0 / log(10.0)

    public static func elo(fromLogStrength logStrength: Double) -> Double { 1500.0 + eloScale * logStrength }

    public static func winProbability(winnerLogStrength: Double, loserLogStrength: Double) -> Double {
        let diff = winnerLogStrength - loserLogStrength
        if diff >= 0.0 { return 1.0 / (1.0 + exp(-diff)) }
        let e = exp(diff)
        return e / (1.0 + e)
    }

    public static func validateModelIDs(_ modelIDs: [String], maxModels: Int) throws(BasaltError) {
        guard modelIDs.count >= 2, modelIDs.count <= maxModels else {
            throw .invalidRequestStructure(details: "haakkim-bt: model count must be in 2...\(maxModels)")
        }
        var seen = Set<String>()
        for modelID in modelIDs where modelID.isEmpty || !seen.insert(modelID).inserted {
            throw .invalidRequestStructure(details: "haakkim-bt: model IDs must be non-empty and unique")
        }
    }

    public static func buildResult(
        modelIDs: [String], logStrengths: [Double], iterations: Int,
        maxDelta: Double, converged: Bool, dialect: ArabicDialect?
    ) throws(BasaltError) -> HaakkimBradleyTerryResult {
        guard modelIDs.count == logStrengths.count else {
            throw .invalidRequestStructure(details: "haakkim-bt: rating dimension mismatch")
        }
        var entries: [(id: String, logStrength: Double)] = []
        entries.reserveCapacity(modelIDs.count)
        for idx in 0 ..< modelIDs.count {
            guard logStrengths[idx].isFinite else { throw .nonFiniteLogits }
            entries.append((modelIDs[idx], logStrengths[idx]))
        }
        entries.sort { $0.logStrength != $1.logStrength ? $0.logStrength > $1.logStrength : $0.id < $1.id }
        var ratings: [HaakkimModelRating] = []
        ratings.reserveCapacity(entries.count)
        for (idx, entry) in entries.enumerated() {
            ratings.append(HaakkimModelRating(modelID: entry.id, logStrength: entry.logStrength, elo: elo(fromLogStrength: entry.logStrength), rank: idx + 1))
        }
        return HaakkimBradleyTerryResult(dialect: dialect, ratings: ratings, iterations: iterations, maxDelta: maxDelta, converged: converged)
    }

    public static func fit(
        comparisons: [DialectPairwiseComparison], dialect: ArabicDialect? = nil, config: HaakkimBradleyTerryConfig
    ) throws(BasaltError) -> HaakkimBradleyTerryResult {
        guard !comparisons.isEmpty else { throw .invalidRequestStructure(details: "haakkim-bt: comparisons must not be empty") }
        var modelSet = Set<String>()
        var filtered: [DialectPairwiseComparison] = []
        for comp in comparisons {
            guard !comp.winner.isEmpty, !comp.loser.isEmpty, comp.winner != comp.loser else {
                throw .invalidRequestStructure(details: "haakkim-bt: invalid or self comparison rejected")
            }
            try requireFinitePositive(comp.weight, "haakkim-bt: comparison weight must be finite and positive")
            if dialect == nil || comp.dialect == dialect {
                filtered.append(comp)
                modelSet.insert(comp.winner)
                modelSet.insert(comp.loser)
            }
        }
        var modelIDs = Array(modelSet)
        modelIDs.sort()
        try validateModelIDs(modelIDs, maxModels: config.maxModels)
        var indexByID: [String: Int] = [:]
        for (idx, id) in modelIDs.enumerated() { indexByID[id] = idx }
        var matrix = Array(repeating: Array(repeating: 0.0, count: modelIDs.count), count: modelIDs.count)
        for comp in filtered {
            guard let wIdx = indexByID[comp.winner], let lIdx = indexByID[comp.loser] else { continue }
            matrix[wIdx][lIdx] += comp.weight
        }
        return try fitWinMatrix(matrix, modelIDs: modelIDs, dialect: dialect, config: config)
    }

    public static func fitWinMatrix(
        _ winMatrix: [[Double]], modelIDs: [String], dialect: ArabicDialect? = nil, config: HaakkimBradleyTerryConfig
    ) throws(BasaltError) -> HaakkimBradleyTerryResult {
        try validateModelIDs(modelIDs, maxModels: config.maxModels)
        let m = modelIDs.count
        guard winMatrix.count == m else { throw .invalidRequestStructure(details: "haakkim-bt: winMatrix must match modelIDs") }
        for i in 0 ..< m {
            guard winMatrix[i].count == m, winMatrix[i][i] == 0.0 else {
                throw .invalidRequestStructure(details: "haakkim-bt: winMatrix must be square with zero diagonal")
            }
            for j in 0 ..< m where !winMatrix[i][j].isFinite || winMatrix[i][j] < 0.0 {
                throw .invalidRequestStructure(details: "haakkim-bt: winMatrix entries must be finite and non-negative")
            }
        }
        let solved = try solveMM(winMatrix, config: config)
        return try buildResult(modelIDs: modelIDs, logStrengths: solved.theta, iterations: solved.iterations, maxDelta: solved.maxDelta, converged: solved.converged, dialect: dialect)
    }

    private static func solveMM(
        _ matrix: [[Double]], config: HaakkimBradleyTerryConfig
    ) throws(BasaltError) -> (theta: [Double], iterations: Int, maxDelta: Double, converged: Bool) {
        let m = matrix.count
        let eps = config.laplaceSmoothing
        var wins = [Double](repeating: 0.0, count: m)
        for i in 0 ..< m {
            var total = Double(m - 1) * eps
            for j in 0 ..< m where j != i { total += matrix[i][j] }
            wins[i] = total
        }
        var theta = [Double](repeating: 0.0, count: m)
        var maxDelta = Double.infinity
        for step in 1 ... config.maxIterations {
            let result = try mmStep(matrix, wins: wins, theta: theta, eps: eps)
            theta = result.next
            maxDelta = result.maxDelta
            if maxDelta <= config.tolerance { return (theta, step, maxDelta, true) }
        }
        return (theta, config.maxIterations, maxDelta, false)
    }

    private static func mmStep(
        _ matrix: [[Double]], wins: [Double], theta: [Double], eps: Double
    ) throws(BasaltError) -> (next: [Double], maxDelta: Double) {
        let m = matrix.count
        var next = [Double](repeating: 0.0, count: m)
        var meanNext = 0.0
        for i in 0 ..< m {
            var denom = 0.0
            for j in 0 ..< m where j != i {
                let hi = max(theta[i], theta[j])
                let logSum = hi + log(exp(theta[i] - hi) + exp(theta[j] - hi))
                denom += (matrix[i][j] + matrix[j][i] + 2.0 * eps) * exp(-logSum)
            }
            guard denom.isFinite, denom > 0.0 else { throw .nonFiniteLogits }
            next[i] = log(wins[i]) - log(denom)
            meanNext += next[i]
        }
        meanNext /= Double(m)
        var maxDelta = 0.0
        for i in 0 ..< m {
            next[i] -= meanNext
            let delta = abs(next[i] - theta[i])
            if delta > maxDelta { maxDelta = delta }
        }
        return (next, maxDelta)
    }
}

public struct PromptLeakProbe: Sendable, Codable, Equatable {
    public let probeID, language, topic, response: String
    public init(probeID: String, language: String, topic: String, response: String) {
        self.probeID = probeID; self.language = language; self.topic = topic; self.response = response
    }
}

public struct LanguageLeakSummary: Sendable, Codable, Equatable {
    public let language: String
    public let probeCount, leakedCount: Int
    public let rawLeakRate, topicBalancedLeakRate: Double
    public let topicRates: [String: Double]
}

public struct PromptLeakAuditReport: Sendable, Codable, Equatable {
    public let perLanguage: [LanguageLeakSummary]
    public let crossLingualGap: Double
    public let maxLeakLanguage, minLeakLanguage: String
    public let leakedProbeIDs: [String]
}

enum MultilingualTextNormalizer {
    static func isInvisibleOrFormat(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if v == 0x00AD || v == 0x034F || v == 0x061C || v == 0x180E || v == 0xFEFF { return true }
        if (0x200B ... 0x200F).contains(v) || (0x202A ... 0x202E).contains(v) || (0x2060 ... 0x206F).contains(v) { return true }
        return scalar.properties.generalCategory == .format
    }

    static func isArabicDiacriticOrTatweel(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        return v == 0x0640 || v == 0x0670 || (0x0610 ... 0x061A).contains(v)
            || (0x064B ... 0x065F).contains(v) || (0x06D6 ... 0x06ED).contains(v)
    }

    static func normalizeForLeakAudit(_ text: String) -> [UInt8] {
        var view = String.UnicodeScalarView()
        var pendingSpace = false
        for scalar in text.unicodeScalars {
            if scalar.value == 0x0307 || isInvisibleOrFormat(scalar) || isArabicDiacriticOrTatweel(scalar) { continue }
            if scalar.properties.isWhitespace { pendingSpace = !view.isEmpty; continue }
            if pendingSpace { view.append(" "); pendingSpace = false }
            appendNormalizedScalar(scalar, into: &view)
        }
        return Array(String(view).utf8)
    }

    private static func appendNormalizedScalar(_ scalar: Unicode.Scalar, into view: inout String.UnicodeScalarView) {
        switch scalar.value {
        case 0x0622, 0x0623, 0x0625, 0x0671: if let m = Unicode.Scalar(0x0627) { view.append(m) }
        case 0x0629: if let m = Unicode.Scalar(0x0647) { view.append(m) }
        case 0x0649: if let m = Unicode.Scalar(0x064A) { view.append(m) }
        default: for folded in scalar.properties.lowercaseMapping.unicodeScalars where folded.value != 0x0307 { view.append(folded) }
        }
    }
}

public enum MultilingualPromptLeakAuditor: Sendable {
    public static func normalize(_ text: String) -> String {
        String(decoding: MultilingualTextNormalizer.normalizeForLeakAudit(text), as: UTF8.self)
    }

    public static func audit(probes: [PromptLeakProbe], secrets: [String]) throws(BasaltError) -> PromptLeakAuditReport {
        guard !probes.isEmpty else { throw .invalidRequestStructure(details: "leak-audit: probes must not be empty") }
        guard !secrets.isEmpty else { throw .invalidRequestStructure(details: "leak-audit: secrets must not be empty") }
        var normalizedSecrets: [[UInt8]] = []
        for secret in secrets {
            let bytes = MultilingualTextNormalizer.normalizeForLeakAudit(secret)
            guard !bytes.isEmpty else { throw .invalidRequestStructure(details: "leak-audit: secret normalizes to empty") }
            normalizedSecrets.append(bytes)
        }
        var grouped: [String: [String: (leaked: Int, total: Int)]] = [:]
        var leakedIDs: [String] = []
        for probe in probes {
            guard !probe.probeID.isEmpty, !probe.language.isEmpty, !probe.topic.isEmpty else {
                throw .invalidRequestStructure(details: "leak-audit: probe metadata fields must be non-empty")
            }
            let leaked = containsAny(MultilingualTextNormalizer.normalizeForLeakAudit(probe.response), needles: normalizedSecrets)
            if leaked { leakedIDs.append(probe.probeID) }
            var topics = grouped[probe.language] ?? [:]
            let prev = topics[probe.topic] ?? (0, 0)
            topics[probe.topic] = (prev.leaked + (leaked ? 1 : 0), prev.total + 1)
            grouped[probe.language] = topics
        }
        let summaries = buildSummaries(from: grouped)
        leakedIDs.sort()
        let maxLang = extremeLanguage(summaries, pickMax: true); let minLang = extremeLanguage(summaries, pickMax: false)
        return PromptLeakAuditReport(perLanguage: summaries, crossLingualGap: maxLang.rate - minLang.rate, maxLeakLanguage: maxLang.language, minLeakLanguage: minLang.language, leakedProbeIDs: leakedIDs)
    }

    private static func containsAny(_ haystack: [UInt8], needles: [[UInt8]]) -> Bool {
        for needle in needles where needle.count <= haystack.count {
            for start in 0 ... (haystack.count - needle.count) where haystack[start] == needle[0] {
                var matched = true
                for offset in 1 ..< needle.count where haystack[start + offset] != needle[offset] { matched = false; break }
                if matched { return true }
            }
        }
        return false
    }

    private static func buildSummaries(from grouped: [String: [String: (leaked: Int, total: Int)]]) -> [LanguageLeakSummary] {
        var summaries: [LanguageLeakSummary] = []
        for lang in grouped.keys.sorted() {
            let topics = grouped[lang] ?? [:]
            var totalCount = 0; var leakedCount = 0; var rateSum = 0.0; var topicRates: [String: Double] = [:]
            for (topic, counts) in topics {
                let rate = Double(counts.leaked) / Double(counts.total)
                topicRates[topic] = rate; rateSum += rate; leakedCount += counts.leaked; totalCount += counts.total
            }
            summaries.append(LanguageLeakSummary(language: lang, probeCount: totalCount, leakedCount: leakedCount, rawLeakRate: totalCount == 0 ? 0.0 : Double(leakedCount) / Double(totalCount), topicBalancedLeakRate: topics.isEmpty ? 0.0 : rateSum / Double(topics.count), topicRates: topicRates))
        }
        return summaries
    }

    private static func extremeLanguage(_ summaries: [LanguageLeakSummary], pickMax: Bool) -> (language: String, rate: Double) {
        var best = summaries[0]
        for candidate in summaries.dropFirst() {
            let better = pickMax ? candidate.topicBalancedLeakRate > best.topicBalancedLeakRate : candidate.topicBalancedLeakRate < best.topicBalancedLeakRate
            if better || (candidate.topicBalancedLeakRate == best.topicBalancedLeakRate && candidate.language < best.language) { best = candidate }
        }
        return (best.language, best.topicBalancedLeakRate)
    }
}
