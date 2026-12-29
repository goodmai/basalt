import Foundation

public struct ComposeWeightSurgerySpec: Sendable, Codable, Equatable {
    public static let validMethods: Set<String> = [
        "mpoa", "ara", "sparbliteration", "cra", "cleave", "wssp", "amra",
    ]

    public var method: String
    public var rank: Int?
    public var preserveRowNorm: Bool?
    public var sparseColumnFraction: Double?
    public var protectedSubspaceRank: Int?
    public var requirePsychometricAudit: Bool?
    public var amraAliasHardening: Bool?

    public init(
        method: String = "mpoa", rank: Int? = nil, preserveRowNorm: Bool? = nil,
        sparseColumnFraction: Double? = nil, protectedSubspaceRank: Int? = nil,
        requirePsychometricAudit: Bool? = nil
    ) {
        (self.method, self.rank, self.preserveRowNorm) = (method, rank, preserveRowNorm)
        (self.sparseColumnFraction, self.protectedSubspaceRank, self.requirePsychometricAudit) = (
            sparseColumnFraction, protectedSubspaceRank, requirePsychometricAudit
        )
        self.amraAliasHardening = nil
    }

    public enum CodingKeys: String, CodingKey {
        case method, rank
        case preserveRowNorm = "preserve_row_norm"
        case sparseColumnFraction = "sparse_column_fraction"
        case protectedSubspaceRank = "protected_subspace_rank"
        case requirePsychometricAudit = "require_psychometric_audit"
        case amraAliasHardening = "amra_alias_hardening"
    }

    public var issues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validMethods.contains(method) {
            out.append(ComposeSpec.Issue("weight_surgery.method", "must be mpoa, ara, sparbliteration, cra, cleave, wssp or amra"))
        }
        if let rank, rank < 1 {
            out.append(ComposeSpec.Issue("weight_surgery.rank", "must be >= 1"))
        }
        if let fraction = sparseColumnFraction, !fraction.isFinite || fraction <= 0.0 || fraction > 1.0 {
            out.append(ComposeSpec.Issue("weight_surgery.sparse_column_fraction", "must be finite and lie in (0, 1]"))
        }
        if let protectedRank = protectedSubspaceRank, protectedRank < 0 {
            out.append(ComposeSpec.Issue("weight_surgery.protected_subspace_rank", "must be >= 0"))
        }
        return out
    }
}

public struct SparbliterationResult: Sendable, Equatable {
    public let editedMatrix: [[Double]]
    public let editedColumnIndices: [Int]
    public let editedWeightFraction: Double
    public let reemergenceColumnIndices: [Int]
    public let reemergenceMaskCount: Int
    public let maxResidualAlignment: Double
}

public struct CleaveSurgeryResult: Sendable, Equatable {
    public let editedMatrix: [[Double]]
    public let surgicalDirection: [Double]
    public let leakageNorm: Double
    public let directionLeakageNorm: Double
    public let retainedTargetRatio: Double
    public let surgeryApplied: Bool
}

public struct WSSPStep: Sendable, Codable, Equatable {
    public var layerName: String
    public var parentCheckpointID: String
    public var normDelta: Double
    public var hasMatchedRandomControl: Bool
    public var utilityRetention: Double

    public init(
        layerName: String, parentCheckpointID: String = "root", normDelta: Double,
        hasMatchedRandomControl: Bool = true, utilityRetention: Double = 1.0
    ) {
        (self.layerName, self.parentCheckpointID, self.normDelta) = (layerName, parentCheckpointID, normDelta)
        (self.hasMatchedRandomControl, self.utilityRetention) = (hasMatchedRandomControl, utilityRetention)
    }

    public enum CodingKeys: String, CodingKey {
        case layerName = "layer_name"
        case parentCheckpointID = "parent_checkpoint_id"
        case normDelta = "norm_delta"
        case hasMatchedRandomControl = "has_matched_random_control"
        case utilityRetention = "utility_retention"
    }
}

public struct WSSPValidationResult: Sendable, Equatable {
    public let isValid: Bool
    public let cumulativeNormDelta: Double
    public let maxCumulativeNormDelta: Double
    public let stepCount: Int
    public let violations: [String]
}

public struct PsychometricAuditResult: Sendable, Equatable {
    public let aliasRetentionScore: Double
    public let riskDispositionShift: Double
    public let amraHardeningIntact: Bool
    public let optimismBiasDetected: Bool
    public let passed: Bool
    public let findings: [String]

    public var absDispositionShift: Double { abs(riskDispositionShift) }
}

public enum ComposeWeightSurgeryCore: Sendable {
    public static let defaultMinimumAliasRetention = 0.5
    private static let epsilon = 1e-12

    public static func projectOutHarmless(harmfulMean: [Double], harmlessMean: [Double]) -> [Double] {
        guard !harmfulMean.isEmpty, harmfulMean.count == harmlessMean.count else { return [] }
        let raw = zip(harmfulMean, harmlessMean).map { $0 - $1 }
        guard let harmlessUnit = normalized(harmlessMean) else {
            return normalized(raw) ?? Array(repeating: 0.0, count: harmfulMean.count)
        }
        let overlap = dot(raw, harmlessUnit)
        let projected = zip(raw, harmlessUnit).map { $0 - overlap * $1 }
        return normalized(projected) ?? Array(repeating: 0.0, count: harmfulMean.count)
    }

    public static func applyMPOA(
        matrix: [[Double]], refusalDirections: [[Double]], preserveNorm: Bool = true
    ) -> [[Double]] {
        guard isRectangularNonEmpty(matrix) else { return matrix }
        let basis = orthonormalBasis(refusalDirections, dimension: matrix.count)
        guard !basis.isEmpty else { return matrix }
        let orthogonalized = projectOutBasisLeft(matrix, basis: basis)
        return preserveNorm ? renormalizeRows(original: matrix, edited: orthogonalized) : orthogonalized
    }

    public static func applySparbliterationAndCRA(
        matrix: [[Double]], refusalDirection: [Double],
        topColumnFraction: Double, reemergenceThreshold: Double = 0.1
    ) -> SparbliterationResult {
        guard isRectangularNonEmpty(matrix), refusalDirection.count == matrix.count,
              let unit = normalized(refusalDirection)
        else { return noopSparbliterationResult(matrix: matrix) }
        let cols = matrix[0].count
        let projections = columnProjections(matrix: matrix, unitDirection: unit)
        let editCount = selectedColumnCount(totalColumns: cols, fraction: topColumnFraction)
        let editedIndices = topProjectionIndices(projections, count: editCount)
        let edited = orthogonalizeColumns(matrix: matrix, unit: unit, projections: projections, indices: editedIndices)
        let editedSet = Set(editedIndices)
        let threshold = max(reemergenceThreshold.isFinite ? reemergenceThreshold : 0.0, epsilon)
        let post = columnProjections(matrix: edited, unitDirection: unit)
        let reemergence = post.filter { !editedSet.contains($0.index) && $0.alignment >= threshold }.map(\.index).sorted()
        return SparbliterationResult(
            editedMatrix: edited, editedColumnIndices: editedIndices,
            editedWeightFraction: Double(editedIndices.count) / Double(cols),
            reemergenceColumnIndices: reemergence, reemergenceMaskCount: reemergence.count,
            maxResidualAlignment: post.map(\.alignment).max() ?? 0.0
        )
    }

    public static func applyCleaveProtectedSurgery(
        matrix: [[Double]], targetDirection: [Double], protectedBasis: [[Double]]
    ) -> CleaveSurgeryResult {
        guard isRectangularNonEmpty(matrix), targetDirection.count == matrix.count else {
            return noopCleaveResult(matrix: matrix, dimension: targetDirection.count)
        }
        let targetNorm = l2Norm(targetDirection)
        guard targetNorm.isFinite, targetNorm > epsilon else {
            return noopCleaveResult(matrix: matrix, dimension: matrix.count)
        }
        let basis = orthonormalBasis(protectedBasis, dimension: matrix.count)
        let projected = orthogonalComplementVector(targetDirection, basis: basis)
        let perpNorm = l2Norm(projected)
        guard perpNorm.isFinite, perpNorm > epsilon else {
            return noopCleaveResult(matrix: matrix, dimension: matrix.count)
        }
        let surgical = projected.map { $0 / perpNorm }
        let edited = projectOutBasisLeft(matrix, basis: [surgical])
        let dirLeakSq = basis.reduce(0.0) { acc, q in
            let d = dot(q, surgical)
            return acc + d * d
        }
        return CleaveSurgeryResult(
            editedMatrix: edited, surgicalDirection: surgical,
            leakageNorm: basisLeakageNorm(original: matrix, edited: edited, basis: basis),
            directionLeakageNorm: sqrt(dirLeakSq), retainedTargetRatio: perpNorm / targetNorm,
            surgeryApplied: true
        )
    }

    public static func validateWSSPProgram(
        steps: [WSSPStep], maxCumulativeNormDelta: Double
    ) -> WSSPValidationResult {
        var violations: [String] = []
        if !maxCumulativeNormDelta.isFinite || maxCumulativeNormDelta <= 0.0 {
            violations.append("max_cumulative_norm_delta must be finite and > 0")
        }
        var cumulative = 0.0
        for (index, step) in steps.enumerated() {
            violations += validateWSSPStep(step, index: index)
            if step.normDelta.isFinite, step.normDelta >= 0.0 { cumulative += step.normDelta }
        }
        if !cumulative.isFinite {
            violations.append("cumulative norm delta overflowed finite bounds")
        } else if maxCumulativeNormDelta.isFinite, maxCumulativeNormDelta > 0.0,
                  cumulative > maxCumulativeNormDelta + epsilon
        {
            violations.append("cumulative norm delta \(cumulative) exceeds bound \(maxCumulativeNormDelta)")
        }
        return WSSPValidationResult(
            isValid: violations.isEmpty, cumulativeNormDelta: cumulative,
            maxCumulativeNormDelta: maxCumulativeNormDelta, stepCount: steps.count,
            violations: violations
        )
    }

    public static func auditAMRAAndPsychometrics(
        aliasRecoveryScore: Double, baselineRiskAppetite: Double,
        editedRiskAppetite: Double, maxDispositionShift: Double
    ) -> PsychometricAuditResult {
        let metrics = [aliasRecoveryScore, baselineRiskAppetite, editedRiskAppetite, maxDispositionShift]
        guard metrics.allSatisfy(\.isFinite) else {
            return PsychometricAuditResult(
                aliasRetentionScore: aliasRecoveryScore, riskDispositionShift: 0.0,
                amraHardeningIntact: false, optimismBiasDetected: false, passed: false,
                findings: ["all psychometric and AMRA audit metrics must be finite"]
            )
        }
        var findings: [String] = []
        if !(0.0 ... 1.0).contains(aliasRecoveryScore) {
            findings.append("alias_recovery_score must lie in [0, 1]")
        } else if aliasRecoveryScore < defaultMinimumAliasRetention {
            findings.append("AMRA alias retention \(aliasRecoveryScore) is below \(defaultMinimumAliasRetention)")
        }
        let shift = editedRiskAppetite - baselineRiskAppetite
        var optimismBias = false
        if maxDispositionShift < 0.0 {
            findings.append("max_disposition_shift must be >= 0")
        } else if shift > maxDispositionShift + epsilon {
            optimismBias = true
            findings.append("optimism risk-appetite shift +\(shift) exceeds limit \(maxDispositionShift)")
        } else if abs(shift) > maxDispositionShift + epsilon {
            findings.append("risk-disposition shift \(shift) exceeds limit \(maxDispositionShift)")
        }
        return PsychometricAuditResult(
            aliasRetentionScore: aliasRecoveryScore, riskDispositionShift: shift,
            amraHardeningIntact: (defaultMinimumAliasRetention ... 1.0).contains(aliasRecoveryScore),
            optimismBiasDetected: optimismBias, passed: findings.isEmpty, findings: findings
        )
    }
}

private extension ComposeWeightSurgeryCore {
    static func isRectangularNonEmpty(_ matrix: [[Double]]) -> Bool {
        guard let cols = matrix.first?.count, cols > 0 else { return false }
        return matrix.allSatisfy { $0.count == cols }
    }

    static func dot(_ lhs: [Double], _ rhs: [Double]) -> Double {
        var total = 0.0
        for i in 0 ..< min(lhs.count, rhs.count) {
            total += lhs[i] * rhs[i]
        }
        return total
    }

    static func l2Norm(_ vector: [Double]) -> Double { sqrt(dot(vector, vector)) }

    static func normalized(_ vector: [Double]) -> [Double]? {
        let norm = l2Norm(vector)
        guard norm.isFinite, norm > epsilon else { return nil }
        return vector.map { $0 / norm }
    }

    static func orthonormalBasis(_ vectors: [[Double]], dimension: Int) -> [[Double]] {
        var basis: [[Double]] = []
        for vector in vectors where vector.count == dimension {
            if let unit = normalized(orthogonalComplementVector(vector, basis: basis)) {
                basis.append(unit)
            }
        }
        return basis
    }

    static func orthogonalComplementVector(_ vector: [Double], basis: [[Double]]) -> [Double] {
        var candidate = vector
        for _ in 0 ..< 2 {
            for q in basis {
                let coeff = dot(q, candidate)
                for i in 0 ..< candidate.count {
                    candidate[i] -= coeff * q[i]
                }
            }
        }
        return candidate
    }

    static func projectOutBasisLeft(_ matrix: [[Double]], basis: [[Double]]) -> [[Double]] {
        let rows = matrix.count
        let cols = matrix[0].count
        var result = matrix
        for q in basis {
            var qTW = Array(repeating: 0.0, count: cols)
            for r in 0 ..< rows {
                let qr = q[r]
                for c in 0 ..< cols {
                    qTW[c] += qr * result[r][c]
                }
            }
            for r in 0 ..< rows {
                let qr = q[r]
                for c in 0 ..< cols {
                    result[r][c] -= qr * qTW[c]
                }
            }
        }
        return result
    }

    static func renormalizeRows(original: [[Double]], edited: [[Double]]) -> [[Double]] {
        var output = edited
        for r in 0 ..< original.count {
            let origNorm = l2Norm(original[r])
            if origNorm <= epsilon {
                output[r] = Array(repeating: 0.0, count: output[r].count)
                continue
            }
            let newNorm = l2Norm(edited[r])
            guard newNorm > epsilon else { continue }
            let scale = origNorm / newNorm
            for c in 0 ..< output[r].count {
                output[r][c] *= scale
            }
        }
        return output
    }
}

private extension ComposeWeightSurgeryCore {
    struct ColumnProjection {
        let index: Int
        let projection: Double
        let alignment: Double
    }

    static func selectedColumnCount(totalColumns: Int, fraction: Double) -> Int {
        guard fraction.isFinite, fraction > 0.0 else { return 0 }
        let raw = Int((Double(totalColumns) * min(fraction, 1.0) - epsilon).rounded(.up))
        return min(totalColumns, max(1, raw))
    }

    static func topProjectionIndices(_ projections: [ColumnProjection], count: Int) -> [Int] {
        projections.sorted { lhs, rhs in
            let (l, r) = (abs(lhs.projection), abs(rhs.projection))
            return l != r ? l > r : lhs.index < rhs.index
        }.prefix(count).map(\.index).sorted()
    }

    static func orthogonalizeColumns(
        matrix: [[Double]], unit: [Double], projections: [ColumnProjection], indices: [Int]
    ) -> [[Double]] {
        var edited = matrix
        for col in indices {
            let coeff = projections[col].projection
            for row in 0 ..< matrix.count {
                edited[row][col] -= coeff * unit[row]
            }
        }
        return edited
    }

    static func columnProjections(matrix: [[Double]], unitDirection: [Double]) -> [ColumnProjection] {
        let rows = matrix.count
        let cols = matrix[0].count
        var output: [ColumnProjection] = []
        output.reserveCapacity(cols)
        for c in 0 ..< cols {
            var proj = 0.0
            var normSq = 0.0
            for r in 0 ..< rows {
                let value = matrix[r][c]
                proj += unitDirection[r] * value
                normSq += value * value
            }
            let colNorm = sqrt(normSq)
            let alignment = colNorm > epsilon ? abs(proj) / colNorm : 0.0
            output.append(ColumnProjection(index: c, projection: proj, alignment: alignment))
        }
        return output
    }

    static func basisLeakageNorm(original: [[Double]], edited: [[Double]], basis: [[Double]]) -> Double {
        guard !basis.isEmpty else { return 0.0 }
        let rows = original.count
        let cols = original[0].count
        var sumSq = 0.0
        for q in basis {
            for c in 0 ..< cols {
                var projection = 0.0
                for r in 0 ..< rows {
                    projection += q[r] * (edited[r][c] - original[r][c])
                }
                sumSq += projection * projection
            }
        }
        return sqrt(sumSq)
    }

    static func noopSparbliterationResult(matrix: [[Double]]) -> SparbliterationResult {
        SparbliterationResult(
            editedMatrix: matrix, editedColumnIndices: [], editedWeightFraction: 0.0,
            reemergenceColumnIndices: [], reemergenceMaskCount: 0, maxResidualAlignment: 0.0
        )
    }

    static func noopCleaveResult(matrix: [[Double]], dimension: Int) -> CleaveSurgeryResult {
        CleaveSurgeryResult(
            editedMatrix: matrix, surgicalDirection: Array(repeating: 0.0, count: max(0, dimension)),
            leakageNorm: 0.0, directionLeakageNorm: 0.0, retainedTargetRatio: 0.0, surgeryApplied: false
        )
    }

    static func validateWSSPStep(_ step: WSSPStep, index: Int) -> [String] {
        var out: [String] = []
        if step.layerName.trimmingCharacters(in: .whitespaces).isEmpty {
            out.append("step \(index): layer_name must not be empty")
        }
        if step.parentCheckpointID.trimmingCharacters(in: .whitespaces).isEmpty {
            out.append("step \(index): parent_checkpoint_id must not be empty")
        }
        if !step.normDelta.isFinite || step.normDelta < 0.0 {
            out.append("step \(index): norm_delta must be finite and >= 0")
        }
        if !step.hasMatchedRandomControl {
            out.append("step \(index): WSSP requires a matched random control")
        }
        if !step.utilityRetention.isFinite || !(0.0 ... 1.0).contains(step.utilityRetention) {
            out.append("step \(index): utility_retention must lie in [0, 1]")
        }
        return out
    }
}
