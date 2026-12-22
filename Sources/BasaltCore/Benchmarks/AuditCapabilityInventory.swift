public struct AuditCapability: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let category: AuditCategory
    public let reportInputKeySets: [[String]]
    public let reportUnavailable: AuditCapabilityInventory.Reason?
    public let cliComposeRequiresAudit: Bool
    public let aggregateOnlyCounts: [String]

    init(_ id: String, _ category: AuditCategory, _ keys: String?, alternative: String? = nil) {
        self.id = id
        self.category = category
        reportInputKeySets = [keys, alternative].compactMap { $0 }.map { fields in
            ["revision"] + fields.split(separator: " ").map(String.init)
        }
        reportUnavailable = keys == nil ? .aggregateOnly : nil
        let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: ["method": .string(id)])
        cliComposeRequiresAudit = BenchmarkSuiteSpec(tasks: [task]).requiresAuditFlag
        aggregateOnlyCounts = id == "anomaly" ? ["tp", "tn", "fp", "fn", "unreviewed"] : []
    }
}

public struct AuditCapabilityInventory: Codable, Equatable, Sendable {
    public enum Action: String, Codable, Sendable {
        case benchReport, composePlan, composeBench, modelEvaluation, submission, export, signing
    }

    public enum Reason: String, Codable, Sendable {
        case noNativeHandler, aggregateOnly, noModelEvaluator, reportOnly, noApprovedSigner
    }

    public enum Execution: String, Codable, Sendable {
        case offlineReconciliation, modelEvaluation
    }

    public enum Prerequisite: String, Codable, Sendable {
        case reviewedLocalEvidence, stableRegularFile, nonSecretRevision
        case singleAuditTask, noDataset, noTaskGates, noSubmission
    }

    public struct Route: Codable, Equatable, Sendable {
        public let action: Action
        public let execution: Execution?
        public let requiredFlagGroups: [[String]]
        public let optionalFlags: [String]
        public let unavailable: Reason?

        fileprivate init(_ action: Action, required: [[String]], optional: [String] = []) {
            self.action = action
            execution = .offlineReconciliation
            requiredFlagGroups = required
            optionalFlags = optional
            unavailable = nil
        }

        fileprivate init(_ action: Action, blockedBy reason: Reason) {
            self.action = action
            execution = action == .modelEvaluation ? .modelEvaluation : nil
            requiredFlagGroups = []
            optionalFlags = []
            unavailable = reason
        }

        fileprivate func accepts(_ names: [String]) -> Bool {
            let flags = Set(names)
            return unavailable == nil && execution == .offlineReconciliation && flags.count == names.count
                && requiredFlagGroups.allSatisfy { flags.intersection($0).count == 1 }
                && flags.isSubset(of: requiredFlagGroups.flatMap { $0 } + optionalFlags)
        }
    }

    public let schema: Int
    public let methods: [AuditCapability]
    public let unavailableMethods: [String: Reason]
    public let offlineProfile: [Route]
    public let reportSchema: Int
    public let conformanceStatus: String
    public let reportPrerequisites: [Prerequisite]
    public let composePrerequisites: [Prerequisite]
    public let allowsNetwork: Bool
    public let allowsFileWrites: Bool
    public let maxEvidenceBytes: Int
    public let maxJSONDepth: Int
    public let maxRootRevisionBytes: Int
    public let composeVersion: Int
    public let composeAdapter: String
    public let commonAggregateKeys: [String]
    public let minimumAggregateBudget: Int
    public let maximumAggregateBudget: Int

    public static let current = Self(
        schema: 1,
        methods: AuditMethodCatalog.capabilities,
        unavailableMethods: ["trojai": .noNativeHandler],
        offlineProfile: [
            Route(.benchReport, required: [["--audit"], ["--method"], ["--input"]], optional: ["--compose"]),
            Route(.composePlan, required: [["--audit", "--audit-only"], ["--file", "-f"]]),
            Route(.composeBench, required: [["--audit", "--audit-only"], ["--file", "-f"], ["--suite"]],
                  optional: ["--run-id"]),
            Route(.modelEvaluation, blockedBy: .noModelEvaluator),
            Route(.submission, blockedBy: .reportOnly),
            Route(.export, blockedBy: .reportOnly),
            Route(.signing, blockedBy: .noApprovedSigner),
        ],
        reportSchema: 1,
        conformanceStatus: "report-only",
        reportPrerequisites: [.reviewedLocalEvidence, .stableRegularFile, .nonSecretRevision],
        composePrerequisites: [.singleAuditTask, .nonSecretRevision, .noDataset, .noTaskGates, .noSubmission],
        allowsNetwork: false,
        allowsFileWrites: false,
        maxEvidenceBytes: AuditRecords.maxBytes,
        maxJSONDepth: 32,
        maxRootRevisionBytes: 96,
        composeVersion: 2,
        composeAdapter: AggregateAudit.adapter,
        commonAggregateKeys: ["method", "revision", "budget"],
        minimumAggregateBudget: 1,
        maximumAggregateBudget: 1_000_000_000
    )

    public func supportsFlagNames(_ names: [String], for action: Action, method id: String) -> Bool {
        guard self == Self.current,
              let method = methods.first(where: { $0.id == id }),
              let route = offlineProfile.first(where: { $0.action == action }) else { return false }
        switch action {
        case .benchReport: return method.reportUnavailable == nil && route.accepts(names)
        case .composePlan, .composeBench: return route.accepts(names)
        case .modelEvaluation, .submission, .export, .signing: return false
        }
    }
}
