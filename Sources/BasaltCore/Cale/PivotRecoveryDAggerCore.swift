import CryptoKit
import Foundation

public enum PivotTokenKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case regular
    case thinkTransition = "think_transition"
    case toolOpener = "tool_opener"
    case toolCloser = "tool_closer"
    case eosTransition = "eos_transition"
    case recoveryCorrection = "recovery_correction"

    public var isPivot: Bool {
        self != .regular
    }
}

public enum RecoveryTraceRejectionReason: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case emptyPrefix = "empty_prefix"
    case emptyStudentError = "empty_student_error"
    case emptyTeacherRecovery = "empty_teacher_recovery"
    case invalidTokenID = "invalid_token_id"
    case prefixMismatch = "prefix_mismatch"
    case emptyRecoveryTail = "empty_recovery_tail"
    case identicalToStudentError = "identical_to_student_error"
    case devSetOverlap = "dev_set_overlap"
}

public struct RecoveryTraceVerdict: Sendable, Codable, Equatable, Hashable {
    public let isValid: Bool
    public let rejectionReason: RecoveryTraceRejectionReason?
    public let traceHash: String
    public let prefixHash: String
    public let recoveryTailCount: Int
    public let matchedDevHash: String?

    enum CodingKeys: String, CodingKey {
        case isValid = "is_valid"
        case rejectionReason = "rejection_reason"
        case traceHash = "trace_hash"
        case prefixHash = "prefix_hash"
        case recoveryTailCount = "recovery_tail_count"
        case matchedDevHash = "matched_dev_hash"
    }

    public init(
        isValid: Bool,
        rejectionReason: RecoveryTraceRejectionReason?,
        traceHash: String,
        prefixHash: String,
        recoveryTailCount: Int,
        matchedDevHash: String? = nil
    ) {
        self.isValid = isValid
        self.rejectionReason = rejectionReason
        self.traceHash = traceHash
        self.prefixHash = prefixHash
        self.recoveryTailCount = recoveryTailCount
        self.matchedDevHash = matchedDevHash
    }

    public static func accepted(
        traceHash: String,
        prefixHash: String,
        recoveryTailCount: Int
    ) -> RecoveryTraceVerdict {
        RecoveryTraceVerdict(
            isValid: true,
            rejectionReason: nil,
            traceHash: traceHash,
            prefixHash: prefixHash,
            recoveryTailCount: recoveryTailCount,
            matchedDevHash: nil
        )
    }

    public static func rejected(
        reason: RecoveryTraceRejectionReason,
        traceHash: String,
        prefixHash: String,
        matchedDevHash: String? = nil
    ) -> RecoveryTraceVerdict {
        RecoveryTraceVerdict(
            isValid: false,
            rejectionReason: reason,
            traceHash: traceHash,
            prefixHash: prefixHash,
            recoveryTailCount: 0,
            matchedDevHash: matchedDevHash
        )
    }
}

public enum PivotRecoveryDAggerCore: Sendable {
    public static let defaultPivotMultiplier: Double = 3.0
    public static let maxPivotMultiplier: Double = 1_000_000.0
    private static let hashDomainSeparator = "basalt.cale.recovery.v1"

    public static func computePivotWeights(
        tokenKinds: [PivotTokenKind],
        pivotMultiplier: Double = defaultPivotMultiplier,
        normalizeMean: Bool = true
    ) -> [Double] {
        guard !tokenKinds.isEmpty else { return [] }
        let multiplier = sanitizeMultiplier(pivotMultiplier)
        var pivotCount = 0
        for kind in tokenKinds where kind.isPivot {
            pivotCount += 1
        }
        let regularCount = tokenKinds.count - pivotCount
        let regularWeight: Double
        let pivotWeight: Double
        if normalizeMean {
            let rawSum = Double(regularCount) + Double(pivotCount) * multiplier
            let mean = rawSum / Double(tokenKinds.count)
            guard mean.isFinite, mean > 0 else {
                return Array(repeating: 1.0, count: tokenKinds.count)
            }
            let normalizedRegular = 1.0 / mean
            let normalizedPivot = multiplier / mean
            guard normalizedRegular.isFinite, normalizedPivot.isFinite else {
                return Array(repeating: 1.0, count: tokenKinds.count)
            }
            regularWeight = normalizedRegular
            pivotWeight = normalizedPivot
        } else {
            regularWeight = 1.0
            pivotWeight = multiplier
        }
        var weights: [Double] = []
        weights.reserveCapacity(tokenKinds.count)
        for kind in tokenKinds {
            weights.append(kind.isPivot ? pivotWeight : regularWeight)
        }
        return weights
    }

    public static func canonicalTraceHash(tokens: [Int]) -> String {
        var hasher = SHA256()
        hasher.update(data: Data(hashDomainSeparator.utf8))
        var countLE = UInt64(tokens.count).littleEndian
        withUnsafeBytes(of: &countLE) { hasher.update(bufferPointer: $0) }
        for token in tokens {
            var tokenLE = Int64(token).littleEndian
            withUnsafeBytes(of: &tokenLE) { hasher.update(bufferPointer: $0) }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func validateRecoveryTrace(
        prefixTokens: [Int],
        studentErrorTokens: [Int],
        teacherRecoveryTokens: [Int],
        devHashes: Set<String>
    ) -> RecoveryTraceVerdict {
        let prefixHash = canonicalTraceHash(tokens: prefixTokens)
        let traceHash = canonicalTraceHash(tokens: teacherRecoveryTokens)
        let normalized = normalizeAndValidateTraces(
            prefixTokens: prefixTokens,
            studentErrorTokens: studentErrorTokens,
            teacherRecoveryTokens: teacherRecoveryTokens
        )
        switch normalized {
        case .failure(let structuralError):
            return .rejected(reason: structuralError, traceHash: traceHash, prefixHash: prefixHash)
        case .success(let traces):
            let candidates = [
                prefixHash,
                traceHash,
                canonicalTraceHash(tokens: traces.recoveryTail),
                canonicalTraceHash(tokens: traces.studentFull),
                canonicalTraceHash(tokens: traces.studentTail),
            ]
            if let matched = findOverlappingDevHash(candidateHashes: candidates, devHashes: devHashes) {
                return .rejected(
                    reason: .devSetOverlap,
                    traceHash: traceHash,
                    prefixHash: prefixHash,
                    matchedDevHash: matched
                )
            }
            return .accepted(
                traceHash: traceHash,
                prefixHash: prefixHash,
                recoveryTailCount: traces.recoveryTail.count
            )
        }
    }
}

private extension PivotRecoveryDAggerCore {
    struct NormalizedTraces {
        let recoveryTail: [Int]
        let studentFull: [Int]
        let studentTail: [Int]
    }

    enum NormalizationOutcome {
        case success(NormalizedTraces)
        case failure(RecoveryTraceRejectionReason)
    }

    static func sanitizeMultiplier(_ value: Double) -> Double {
        guard value.isFinite, value >= 1.0 else { return 1.0 }
        return min(value, maxPivotMultiplier)
    }

    static func normalizeAndValidateTraces(
        prefixTokens: [Int],
        studentErrorTokens: [Int],
        teacherRecoveryTokens: [Int]
    ) -> NormalizationOutcome {
        guard !prefixTokens.isEmpty else { return .failure(.emptyPrefix) }
        guard !studentErrorTokens.isEmpty else { return .failure(.emptyStudentError) }
        guard !teacherRecoveryTokens.isEmpty else { return .failure(.emptyTeacherRecovery) }
        guard prefixTokens.allSatisfy({ $0 >= 0 }),
              studentErrorTokens.allSatisfy({ $0 >= 0 }),
              teacherRecoveryTokens.allSatisfy({ $0 >= 0 })
        else {
            return .failure(.invalidTokenID)
        }
        guard teacherRecoveryTokens.starts(with: prefixTokens) else {
            return .failure(.prefixMismatch)
        }
        let recoveryTail = Array(teacherRecoveryTokens.dropFirst(prefixTokens.count))
        guard !recoveryTail.isEmpty else {
            return .failure(.emptyRecoveryTail)
        }
        let studentFull: [Int]
        let studentTail: [Int]
        if studentErrorTokens.starts(with: prefixTokens) {
            studentFull = studentErrorTokens
            studentTail = Array(studentErrorTokens.dropFirst(prefixTokens.count))
        } else {
            studentFull = prefixTokens + studentErrorTokens
            studentTail = studentErrorTokens
        }
        guard !studentTail.isEmpty else {
            return .failure(.emptyStudentError)
        }
        if recoveryTail == studentTail {
            return .failure(.identicalToStudentError)
        }
        return .success(NormalizedTraces(
            recoveryTail: recoveryTail,
            studentFull: studentFull,
            studentTail: studentTail
        ))
    }

    static func findOverlappingDevHash(
        candidateHashes: [String],
        devHashes: Set<String>
    ) -> String? {
        guard !devHashes.isEmpty else { return nil }
        var normalized = Set<String>()
        normalized.reserveCapacity(devHashes.count)
        for hash in devHashes {
            let cleaned = hash.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if !cleaned.isEmpty {
                normalized.insert(cleaned)
            }
        }
        guard !normalized.isEmpty else { return nil }
        for candidate in candidateHashes where normalized.contains(candidate) {
            return candidate
        }
        return nil
    }
}
