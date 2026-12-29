import Foundation

public enum BudgetPosture: String, Sendable, Codable, Equatable, CaseIterable {
    case relaxed
    case restoring
    case tight
    case critical

    public init(directive: MemoryDirective) {
        switch directive {
        case .relaxed:
            self = .relaxed
        case .restoring:
            self = .restoring
        case .tight:
            self = .tight
        case .critical:
            self = .critical
        }
    }

    public init?(parsing raw: String) {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let parsed = Self(rawValue: normalized) else { return nil }
        self = parsed
    }
}

public struct RelaxedBudgetAuditCore: Sendable, Codable, Equatable {
    public static let tightMarginBytes: Int64 = 3 << 29
    public static let criticalMarginBytes: Int64 = 512 << 20
    public static let longPrefillRelaxedMarginBytes: Int64 = 2 << 30

    public let effectiveDirective: MemoryDirective
    public let workingSetBytes: Int64
    public let activeMemoryBytes: Int64
    public let effectivePromptBudgetBytes: Int64
    public let fullPromptBudgetBytes: Int64
    public let wiresWorkingSet: Bool
    public let headroomBytes: Int64
    public let observedCapMatchesRequested: Bool
    public let posture: BudgetPosture
    public let preservesLongPrefillTail: Bool

    public var isRelaxed: Bool { posture == .relaxed }
    public var isRestoring: Bool { posture == .restoring }
    public var isTight: Bool { posture == .tight }
    public var isCritical: Bool { posture == .critical }

    public init(
        effectiveDirective: MemoryDirective,
        workingSetBytes: Int64,
        activeMemoryBytes: Int64,
        effectivePromptBudgetBytes: Int64,
        fullPromptBudgetBytes: Int64,
        wiresWorkingSet: Bool = false
    ) {
        let safeWorking = max(0, workingSetBytes)
        let safeActive = max(0, activeMemoryBytes)
        let headroom = safeWorking > safeActive ? safeWorking - safeActive : 0
        let safeEffective = max(0, effectivePromptBudgetBytes)
        let safeFull = max(0, fullPromptBudgetBytes)
        let capMatches = safeFull > 0 && safeEffective == safeFull

        let resolved: BudgetPosture
        if effectiveDirective == .critical || safeEffective <= 0 {
            resolved = .critical
        } else if effectiveDirective == .tight || wiresWorkingSet || headroom < Self.tightMarginBytes {
            resolved = .tight
        } else if effectiveDirective == .restoring {
            resolved = .restoring
        } else {
            resolved = capMatches ? .relaxed : .tight
        }

        self.effectiveDirective = effectiveDirective
        self.workingSetBytes = safeWorking
        self.activeMemoryBytes = safeActive
        self.effectivePromptBudgetBytes = safeEffective
        self.fullPromptBudgetBytes = safeFull
        self.wiresWorkingSet = wiresWorkingSet
        self.headroomBytes = headroom
        self.observedCapMatchesRequested = capMatches
        self.posture = resolved
        self.preservesLongPrefillTail = effectiveDirective < .tight
            && headroom >= Self.longPrefillRelaxedMarginBytes
            && safeEffective > 0
    }

    public static func isMatchedRelaxedAB(_ lhs: Self, _ rhs: Self) -> Bool {
        lhs.isRelaxed
            && rhs.isRelaxed
            && lhs.observedCapMatchesRequested
            && rhs.observedCapMatchesRequested
            && lhs.effectivePromptBudgetBytes == rhs.effectivePromptBudgetBytes
            && lhs.fullPromptBudgetBytes == rhs.fullPromptBudgetBytes
            && lhs.preservesLongPrefillTail
            && rhs.preservesLongPrefillTail
    }

    public static func isMatchedRelaxedAB(
        baseline: RelaxedBudgetTurnPair,
        candidate: RelaxedBudgetTurnPair
    ) -> Bool {
        baseline.isRelaxedWithMatchedCap
            && candidate.isRelaxedWithMatchedCap
            && isMatchedRelaxedAB(baseline.edit, candidate.edit)
            && isMatchedRelaxedAB(baseline.repeated, candidate.repeated)
    }
}

public struct RelaxedBudgetTurnPair: Sendable, Codable, Equatable {
    public let edit: RelaxedBudgetAuditCore
    public let repeated: RelaxedBudgetAuditCore

    public init(edit: RelaxedBudgetAuditCore, repeated: RelaxedBudgetAuditCore) {
        self.edit = edit
        self.repeated = repeated
    }

    public var isRelaxedWithMatchedCap: Bool {
        RelaxedBudgetAuditCore.isMatchedRelaxedAB(edit, repeated)
    }
}

extension MemoryCoordinator {
    public var isRelaxed: Bool {
        state.directive == .relaxed
    }

    public var budgetPosture: BudgetPosture {
        BudgetPosture(directive: state.directive)
    }
}
