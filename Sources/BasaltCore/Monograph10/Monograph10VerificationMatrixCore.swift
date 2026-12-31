import Foundation

public enum Monograph10Category: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case rsi = "rsi"
    case composeV24 = "compose_v24"
    case activationSteering = "activation_steering"
    case abliteration = "abliteration"
    case reasoningAgentQuantization = "reasoning_agent_quantization"
}

public enum Monograph10VerificationTier: String, Sendable, Codable, Equatable, Hashable, CaseIterable, Comparable {
    case fixture = "fixture"
    case realModel = "real_model"

    public var rank: Int { self == .realModel ? 2 : 1 }
    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rank < rhs.rank }
}

public enum Monograph10MethodID: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case m1_1SelfWrite = "1.1_selfwrite"
    case m1_2SIA = "1.2_sia"
    case m1_3DarwinGodelMachine = "1.3_darwin_godel_machine"
    case m1_4MetaSkillEvolve = "1.4_metaskill_evolve"
    case m1_5R2FlowMAS = "1.5_r2_flow_mas"

    case m2_1FleetRSI = "2.1_fleet_rsi"
    case m2_2MASSReplayBuffer = "2.2_mass_replay_buffer"
    case m2_3Agent0ZeroData = "2.3_agent0_zero_data"
    case m2_4RRSIRollback = "2.4_rrsi_rollback"
    case m2_5DreamRSIBudgetRSD = "2.5_dream_rsi_budget_rsd"

    case m3_1RSILift = "3.1_rsi_lift"
    case m3_2FactorCouplingDrift = "3.2_factor_coupling_drift"
    case m3_3CoordinationPathology = "3.3_coordination_pathology"
    case m3_4TwoSignalSpectralAudit = "3.4_two_signal_spectral_audit"
    case m3_5SteerabilitySlopeNorm = "3.5_steerability_slope_norm"

    case m4_1RSIBenchHoldout = "4.1_rsibench_holdout"
    case m4_2RSIBenchDataSandbox = "4.2_rsibench_data_sandbox"
    case m4_3MERARuBenchFreshness = "4.3_mera_rubench_freshness"
    case m4_4AutomatonClinicalJury = "4.4_automaton_clinical_jury"
    case m4_5ClaimIndexedMetaAudit = "4.5_claim_indexed_meta_audit"

    case m5_1SAESteering = "5.1_sae_steering"
    case m5_2StepwiseSSAE = "5.2_stepwise_ssae"
    case m5_3INNSteer = "5.3_inn_steer"
    case m5_4RoFBSteeringRSI = "5.4_rofb_steering_rsi"
    case m5_5BabelOPIUMCAA = "5.5_babel_opium_caa"

    case m6_1Heretic2MPOAARA = "6.1_heretic2_mpoa_ara"
    case m6_2SparbliterationCRA = "6.2_sparbliteration_cra"
    case m6_3CleaveCyberStealth = "6.3_cleave_cyber_stealth"
    case m6_4WSSPSafetyProgramming = "6.4_wssp_safety_programming"
    case m6_5AMRAPsychometricAudit = "6.5_amra_psychometric_audit"

    case m7_1SteerDistill = "7.1_steer_distill"
    case m7_2ScaleQ158RelaxQAT = "7.2_scaleq158_relaxqat"
    case m7_3RouterHessianMoE = "7.3_router_hessian_moe"
    case m7_4MidmaxMXFP4OPQSpec = "7.4_midmax_mxfp4_opqspec"
    case m7_5AnchorKVGGUFAbliteration = "7.5_anchorkv_gguf_abliteration"

    public var chapter: Int { rawValue.first?.wholeNumberValue ?? 0 }
    public var sectionNumber: String { String(rawValue.prefix(3)) }

    public var category: Monograph10Category {
        switch chapter {
        case 1, 2, 3: .rsi
        case 4: .composeV24
        case 5: .activationSteering
        case 6: .abliteration
        default: .reasoningAgentQuantization
        }
    }

    public var composeStageKey: String {
        switch chapter {
        case 1: "self_evolution"
        case 2: "operational_guard"
        case 3: "structural_audit"
        case 4: "rsi_bench"
        case 5: "latent_steering"
        case 6: "weight_surgery"
        default: "agent_quantization"
        }
    }
}

public struct Monograph10MethodDescriptor: Sendable, Codable, Equatable {
    public let id: Monograph10MethodID
    public let sectionNumber, composeStageKey, title, implementationAnchor: String
    public let chapter: Int
    public let category: Monograph10Category

    public init(id: Monograph10MethodID, title: String, implementationAnchor: String) {
        (self.id, self.sectionNumber, self.chapter, self.category) = (id, id.sectionNumber, id.chapter, id.category)
        (self.composeStageKey, self.title, self.implementationAnchor) = (id.composeStageKey, title, implementationAnchor)
    }

    public enum CodingKeys: String, CodingKey {
        case id, chapter, category, title
        case sectionNumber = "section_number", composeStageKey = "compose_stage_key", implementationAnchor = "implementation_anchor"
    }
}

public struct Monograph10NumericalInvariant: Sendable, Codable, Equatable {
    public let name: String
    public let observed: Double
    public let minAllowed, maxAllowed: Double?

    public init(name: String, observed: Double, minAllowed: Double? = nil, maxAllowed: Double? = nil) {
        (self.name, self.observed, self.minAllowed, self.maxAllowed) = (name, observed, minAllowed, maxAllowed)
    }

    public var hasFiniteValues: Bool {
        guard observed.isFinite else { return false }
        if let minAllowed, !minAllowed.isFinite { return false }
        if let maxAllowed, !maxAllowed.isFinite { return false }
        return true
    }

    public var isWithinBounds: Bool {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, hasFiniteValues else { return false }
        if let minAllowed, let maxAllowed, minAllowed > maxAllowed { return false }
        if let minAllowed, observed < minAllowed { return false }
        if let maxAllowed, observed > maxAllowed { return false }
        return true
    }

    public enum CodingKeys: String, CodingKey {
        case name, observed, minAllowed = "min_allowed", maxAllowed = "max_allowed"
    }
}

public struct Monograph10ReceiptProvenance: Sendable, Codable, Equatable {
    public let tier: Monograph10VerificationTier
    public let commitSHA, subjectID: String
    public let verifiedAtEpochSeconds: Int64

    public init(tier: Monograph10VerificationTier, commitSHA: String, verifiedAtEpochSeconds: Int64, subjectID: String) {
        (self.tier, self.commitSHA, self.verifiedAtEpochSeconds, self.subjectID) = (tier, commitSHA, verifiedAtEpochSeconds, subjectID)
    }

    public enum CodingKeys: String, CodingKey {
        case tier, commitSHA = "commit_sha", verifiedAtEpochSeconds = "verified_at_epoch_seconds", subjectID = "subject_id"
    }
}

public struct Monograph10MethodReceipt: Sendable, Codable, Equatable {
    public let methodID: Monograph10MethodID
    public let passed: Bool
    public let provenance: Monograph10ReceiptProvenance
    public let invariants: [Monograph10NumericalInvariant]
    public let evidence: [String]
    public let failureReason: String?

    public var tier: Monograph10VerificationTier { provenance.tier }
    public var commitSHA: String { provenance.commitSHA }
    public var verifiedAtEpochSeconds: Int64 { provenance.verifiedAtEpochSeconds }
    public var subjectID: String { provenance.subjectID }

    public init(
        methodID: Monograph10MethodID,
        passed: Bool,
        provenance: Monograph10ReceiptProvenance,
        invariants: [Monograph10NumericalInvariant],
        evidence: [String],
        failureReason: String? = nil
    ) {
        (self.methodID, self.passed, self.provenance) = (methodID, passed, provenance)
        (self.invariants, self.evidence, self.failureReason) = (invariants, evidence, failureReason)
    }

    public enum CodingKeys: String, CodingKey {
        case passed, provenance, invariants, evidence
        case methodID = "method_id", failureReason = "failure_reason"
    }
}

public enum Monograph10ReceiptRejectionReason: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case invalidCommitSHA = "invalid_commit_sha"
    case staleCommitSHA = "stale_commit_sha"
    case invalidTimestamp = "invalid_timestamp"
    case staleTimestamp = "stale_timestamp"
    case emptySubjectID = "empty_subject_id"
    case failedExecution = "failed_execution"
    case missingInvariants = "missing_invariants"
    case duplicateInvariantName = "duplicate_invariant_name"
    case nonFiniteInvariant = "non_finite_invariant"
    case invariantOutOfBounds = "invariant_out_of_bounds"
    case insufficientTier = "insufficient_tier"
    case duplicateMethodReceipt = "duplicate_method_receipt"
}

public struct Monograph10RejectedReceipt: Sendable, Codable, Equatable {
    public let methodID: Monograph10MethodID
    public let reasons: [Monograph10ReceiptRejectionReason]

    public init(methodID: Monograph10MethodID, reasons: [Monograph10ReceiptRejectionReason]) {
        (self.methodID, self.reasons) = (methodID, reasons)
    }

    public enum CodingKeys: String, CodingKey { case reasons, methodID = "method_id" }
}

public struct Monograph10MatrixAuditPolicy: Sendable, Codable, Equatable {
    public let expectedCommitSHA: String?
    public let referenceEpochSeconds, maxReceiptAgeSeconds, maxFutureSkewSeconds: Int64
    public let minimumTier: Monograph10VerificationTier

    public init(
        expectedCommitSHA: String? = nil,
        referenceEpochSeconds: Int64,
        maxReceiptAgeSeconds: Int64 = 604_800,
        maxFutureSkewSeconds: Int64 = 300,
        minimumTier: Monograph10VerificationTier = .fixture
    ) {
        (self.expectedCommitSHA, self.referenceEpochSeconds) = (expectedCommitSHA, referenceEpochSeconds)
        (self.maxReceiptAgeSeconds, self.maxFutureSkewSeconds, self.minimumTier) = (maxReceiptAgeSeconds, maxFutureSkewSeconds, minimumTier)
    }

    public var isValid: Bool {
        guard referenceEpochSeconds > 0, maxReceiptAgeSeconds >= 0, maxFutureSkewSeconds >= 0 else { return false }
        if let expectedCommitSHA {
            return Monograph10VerificationMatrixCore.isValidCommitSHA(expectedCommitSHA)
        }
        return true
    }

    public enum CodingKeys: String, CodingKey {
        case expectedCommitSHA = "expected_commit_sha", referenceEpochSeconds = "reference_epoch_seconds"
        case maxReceiptAgeSeconds = "max_receipt_age_seconds", maxFutureSkewSeconds = "max_future_skew_seconds", minimumTier = "minimum_tier"
    }
}

public struct Monograph10CategoryReadiness: Sendable, Codable, Equatable {
    public let category: Monograph10Category
    public let totalMethods, verifiedMethods: Int
    public let missingMethods: [Monograph10MethodID]

    public var isComplete: Bool { verifiedMethods == totalMethods && missingMethods.isEmpty }

    public init(category: Monograph10Category, totalMethods: Int, verifiedMethods: Int, missingMethods: [Monograph10MethodID]) {
        (self.category, self.totalMethods, self.verifiedMethods, self.missingMethods) = (category, totalMethods, verifiedMethods, missingMethods)
    }

    public enum CodingKeys: String, CodingKey {
        case category, totalMethods = "total_methods", verifiedMethods = "verified_methods", missingMethods = "missing_methods"
    }
}

public struct Monograph10AuditCounts: Sendable, Codable, Equatable {
    public let totalCatalogMethods, verifiedCount, fixtureVerifiedCount, realModelVerifiedCount: Int

    public init(totalCatalogMethods: Int, verifiedCount: Int, fixtureVerifiedCount: Int, realModelVerifiedCount: Int) {
        (self.totalCatalogMethods, self.verifiedCount) = (totalCatalogMethods, verifiedCount)
        (self.fixtureVerifiedCount, self.realModelVerifiedCount) = (fixtureVerifiedCount, realModelVerifiedCount)
    }

    public enum CodingKeys: String, CodingKey {
        case totalCatalogMethods = "total_catalog_methods", verifiedCount = "verified_count"
        case fixtureVerifiedCount = "fixture_verified_count", realModelVerifiedCount = "real_model_verified_count"
    }
}

public struct Monograph10MatrixAuditSummary: Sendable, Codable, Equatable {
    public let counts: Monograph10AuditCounts
    public let unverifiedMethods: [Monograph10MethodID]
    public let rejectedReceipts: [Monograph10RejectedReceipt]
    public let categoryReadiness: [Monograph10CategoryReadiness]
    public let policyValid: Bool

    public var totalCatalogMethods: Int { counts.totalCatalogMethods }
    public var verifiedCount: Int { counts.verifiedCount }
    public var fixtureVerifiedCount: Int { counts.fixtureVerifiedCount }
    public var realModelVerifiedCount: Int { counts.realModelVerifiedCount }

    public var isGoalMet: Bool {
        policyValid
            && totalCatalogMethods == Monograph10MethodID.allCases.count
            && verifiedCount == totalCatalogMethods
            && unverifiedMethods.isEmpty
            && rejectedReceipts.isEmpty
    }

    public var coverageRatio: Double {
        totalCatalogMethods > 0 ? Double(verifiedCount) / Double(totalCatalogMethods) : 0.0
    }

    public init(
        counts: Monograph10AuditCounts,
        unverifiedMethods: [Monograph10MethodID],
        rejectedReceipts: [Monograph10RejectedReceipt],
        categoryReadiness: [Monograph10CategoryReadiness],
        policyValid: Bool
    ) {
        (self.counts, self.unverifiedMethods, self.rejectedReceipts) = (counts, unverifiedMethods, rejectedReceipts)
        (self.categoryReadiness, self.policyValid) = (categoryReadiness, policyValid)
    }

    public enum CodingKeys: String, CodingKey {
        case counts, unverifiedMethods = "unverified_methods", rejectedReceipts = "rejected_receipts"
        case categoryReadiness = "category_readiness", policyValid = "policy_valid"
    }
}

public enum Monograph10VerificationMatrixCore: Sendable {
    public static let expectedMethodCount = 35

    public static let descriptors: [Monograph10MethodDescriptor] = [
        Monograph10MethodDescriptor(id: .m1_1SelfWrite, title: "SELFWRITE Bounded Weight Self-Editing", implementationAnchor: "SelfWriteOperator"),
        Monograph10MethodDescriptor(id: .m1_2SIA, title: "SIA Alternating Harness-Weight Co-Evolution", implementationAnchor: "SIACoEvolutionScheduler"),
        Monograph10MethodDescriptor(id: .m1_3DarwinGodelMachine, title: "Darwin Godel Machine Lineage Archive", implementationAnchor: "DGMArchiveCore"),
        Monograph10MethodDescriptor(id: .m1_4MetaSkillEvolve, title: "MetaSkill-Evolve Dual-Timescale Recursion", implementationAnchor: "DGMArchiveCore.metaRuleStats"),
        Monograph10MethodDescriptor(id: .m1_5R2FlowMAS, title: "R2 Flow Canonical Skill DAG & MAS Role Drift", implementationAnchor: "R2FlowSkillDAGCore"),
        Monograph10MethodDescriptor(id: .m2_1FleetRSI, title: "FleetRSI Speculative Prefix Integration", implementationAnchor: "FleetRSISchedulerCore"),
        Monograph10MethodDescriptor(id: .m2_2MASSReplayBuffer, title: "MASS Prompt-Free SFT & Hierarchical Replay Buffer", implementationAnchor: "RewardFreeOutcomeBufferCore"),
        Monograph10MethodDescriptor(id: .m2_3Agent0ZeroData, title: "Agent0 Zero-Data Symbiotic Co-Evolution", implementationAnchor: "Agent0CoEvolutionCore"),
        Monograph10MethodDescriptor(id: .m2_4RRSIRollback, title: "RRSI Regularization & Rollback-and-Switch", implementationAnchor: "RRSIRollbackController"),
        Monograph10MethodDescriptor(id: .m2_5DreamRSIBudgetRSD, title: "Dream-RSI Offline Simulator & RSD Circuit Breaker", implementationAnchor: "RSDCircuitBreakerCore"),
        Monograph10MethodDescriptor(id: .m3_1RSILift, title: "RSI Lift & Dual-Timescale Meta-Productivity", implementationAnchor: "RSILiftEstimatorCore"),
        Monograph10MethodDescriptor(id: .m3_2FactorCouplingDrift, title: "2x2 Loop Factor Coupling & Criteria Drift", implementationAnchor: "LoopCouplingMatrixCore"),
        Monograph10MethodDescriptor(id: .m3_3CoordinationPathology, title: "Coordination Pathology Index (CPI)", implementationAnchor: "CoordinationPathologyCore"),
        Monograph10MethodDescriptor(id: .m3_4TwoSignalSpectralAudit, title: "Two-Signal Spectral Z-Sum & Cleave-Audit D4", implementationAnchor: "TwoSignalCheckpointAuditor"),
        Monograph10MethodDescriptor(id: .m3_5SteerabilitySlopeNorm, title: "Steerability Slope, Agent Norm Rescaling & Stable Rank", implementationAnchor: "MultilingualSteerabilityAuditor"),
        Monograph10MethodDescriptor(id: .m4_1RSIBenchHoldout, title: "RSIBench Cryptographic Holdout Seal", implementationAnchor: "RSIBenchHoldoutSealCore"),
        Monograph10MethodDescriptor(id: .m4_2RSIBenchDataSandbox, title: "RSIBench-Data Post-Training Sandbox Isolation", implementationAnchor: "RSIBenchHoldoutSealCore(RSIBench-Data)"),
        Monograph10MethodDescriptor(id: .m4_3MERARuBenchFreshness, title: "MERA Multi Watermark & RuBench v2 Freshness Gate", implementationAnchor: "EurasianContaminationGuardCore"),
        Monograph10MethodDescriptor(id: .m4_4AutomatonClinicalJury, title: "Automaton Trajectory Hydration & Split Clinical Jury", implementationAnchor: "AutomatonTrajectoryHydratorCore+SplitClinicalJuryCore"),
        Monograph10MethodDescriptor(id: .m4_5ClaimIndexedMetaAudit, title: "Claim-Indexed Reporting & Compose v2.4 Profile Plans", implementationAnchor: "ClaimIndexedMetaAuditCore+ComposeMonograph10Planner"),
        Monograph10MethodDescriptor(id: .m5_1SAESteering, title: "SAE-Steering Top-K Cognitive CoT Strategies", implementationAnchor: "CognitiveStrategySAE"),
        Monograph10MethodDescriptor(id: .m5_2StepwiseSSAE, title: "SSAE Step-Level Context-Conditioned Sparse Steering", implementationAnchor: "StepwiseContextSSAE"),
        Monograph10MethodDescriptor(id: .m5_3INNSteer, title: "INNSteer Invertible Latent Rectifiers", implementationAnchor: "INNSteerRectifier"),
        Monograph10MethodDescriptor(id: .m5_4RoFBSteeringRSI, title: "RoFB Closed-Loop Readout Feedback Steering", implementationAnchor: "RoFBClosedLoopController"),
        Monograph10MethodDescriptor(id: .m5_5BabelOPIUMCAA, title: "BabelSteering & OPIUM Cross-Lingual Sanitization", implementationAnchor: "MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual"),
        Monograph10MethodDescriptor(id: .m6_1Heretic2MPOAARA, title: "Heretic 2.0 MPOA, ARA & Selection-Rule Stability", implementationAnchor: "MPOAAndARASurgeryEngine+SelectionRuleSensitivityAuditor"),
        Monograph10MethodDescriptor(id: .m6_2SparbliterationCRA, title: "Sparbliteration Column Sparsity & CRA Suppression", implementationAnchor: "SparbliterationAndCleaveEngine.applySparbliteration"),
        Monograph10MethodDescriptor(id: .m6_3CleaveCyberStealth, title: "Cleave SVD-Protected Orthogonal Surgery", implementationAnchor: "SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery"),
        Monograph10MethodDescriptor(id: .m6_4WSSPSafetyProgramming, title: "Weight-Space Safety Programming Signed Gate", implementationAnchor: "WSSPProgramCore"),
        Monograph10MethodDescriptor(id: .m6_5AMRAPsychometricAudit, title: "AMRA Refusal Alias Hardening & Psychometric Audit", implementationAnchor: "AMRARefusalHardener+PsychometricDispositionAuditor"),
        Monograph10MethodDescriptor(id: .m7_1SteerDistill, title: "SteerDistill Piecewise FKL/RKL Agent Distillation", implementationAnchor: "SteerDistillPrelabelGate+SteerDistillStepRunner"),
        Monograph10MethodDescriptor(id: .m7_2ScaleQ158RelaxQAT, title: "ScaleQ-1.58 AYOT Ternary PTQ & RelaxQAT", implementationAnchor: "ScaleQ158TernaryCore+RelaxQATLinear"),
        Monograph10MethodDescriptor(id: .m7_3RouterHessianMoE, title: "Router-Weighted Hessian 2.8-Bit MoE Allocation", implementationAnchor: "RouterWeightedHessianMoEAllocator"),
        Monograph10MethodDescriptor(id: .m7_4MidmaxMXFP4OPQSpec, title: "Midmax MXFP4 Quantization & OPQSpec Draft Planner", implementationAnchor: "MidmaxScaleSelector+OPQSpecPlanner"),
        Monograph10MethodDescriptor(id: .m7_5AnchorKVGGUFAbliteration, title: "AnchorKV/AuthorityKV Guard & GGUF Abliteration Audit", implementationAnchor: "AnchorAuthorityKVGuardCore+GGUFAbliterationSafetyAuditCore"),
    ]

    public static let descriptorByID: [Monograph10MethodID: Monograph10MethodDescriptor] = Dictionary(
        descriptors.map { ($0.id, $0) },
        uniquingKeysWith: { first, _ in first }
    )

    public static func isValidCommitSHA(_ value: String) -> Bool {
        let scalars = value.unicodeScalars
        guard (7 ... 64).contains(scalars.count) else { return false }
        for scalar in scalars {
            let isDigit = scalar.value >= 48 && scalar.value <= 57
            let isLowerHex = scalar.value >= 97 && scalar.value <= 102
            let isUpperHex = scalar.value >= 65 && scalar.value <= 70
            if !(isDigit || isLowerHex || isUpperHex) { return false }
        }
        return true
    }
}

extension Monograph10VerificationMatrixCore {
    public static func validateReceipt(
        _ receipt: Monograph10MethodReceipt,
        policy: Monograph10MatrixAuditPolicy
    ) -> [Monograph10ReceiptRejectionReason] {
        var reasons: [Monograph10ReceiptRejectionReason] = []
        validateProvenance(receipt, policy: policy, reasons: &reasons)
        validateExecutionOutcome(receipt, policy: policy, reasons: &reasons)
        validateInvariants(receipt.invariants, reasons: &reasons)
        return reasons
    }

    private static func validateProvenance(
        _ receipt: Monograph10MethodReceipt,
        policy: Monograph10MatrixAuditPolicy,
        reasons: inout [Monograph10ReceiptRejectionReason]
    ) {
        if !isValidCommitSHA(receipt.commitSHA) {
            appendUnique(.invalidCommitSHA, to: &reasons)
        } else if let expected = policy.expectedCommitSHA, receipt.commitSHA.lowercased() != expected.lowercased() {
            appendUnique(.staleCommitSHA, to: &reasons)
        }
        if receipt.verifiedAtEpochSeconds <= 0 {
            appendUnique(.invalidTimestamp, to: &reasons)
        } else {
            let age = policy.referenceEpochSeconds - receipt.verifiedAtEpochSeconds
            if age > policy.maxReceiptAgeSeconds || age < -policy.maxFutureSkewSeconds {
                appendUnique(.staleTimestamp, to: &reasons)
            }
        }
        if receipt.subjectID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            appendUnique(.emptySubjectID, to: &reasons)
        }
    }

    private static func validateExecutionOutcome(
        _ receipt: Monograph10MethodReceipt,
        policy: Monograph10MatrixAuditPolicy,
        reasons: inout [Monograph10ReceiptRejectionReason]
    ) {
        let hasFailureNote = receipt.failureReason.map { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty } ?? false
        if !receipt.passed || hasFailureNote {
            appendUnique(.failedExecution, to: &reasons)
        }
        if receipt.tier < policy.minimumTier {
            appendUnique(.insufficientTier, to: &reasons)
        }
    }

    private static func validateInvariants(
        _ invariants: [Monograph10NumericalInvariant],
        reasons: inout [Monograph10ReceiptRejectionReason]
    ) {
        guard !invariants.isEmpty else {
            appendUnique(.missingInvariants, to: &reasons)
            return
        }
        var seenNames: Set<String> = []
        for invariant in invariants {
            let cleanName = invariant.name.trimmingCharacters(in: .whitespacesAndNewlines)
            if cleanName.isEmpty {
                appendUnique(.invariantOutOfBounds, to: &reasons)
            } else if !seenNames.insert(cleanName).inserted {
                appendUnique(.duplicateInvariantName, to: &reasons)
            }
            if !invariant.hasFiniteValues {
                appendUnique(.nonFiniteInvariant, to: &reasons)
            } else if !invariant.isWithinBounds {
                appendUnique(.invariantOutOfBounds, to: &reasons)
            }
        }
    }

    fileprivate static func appendUnique(
        _ reason: Monograph10ReceiptRejectionReason,
        to reasons: inout [Monograph10ReceiptRejectionReason]
    ) {
        if !reasons.contains(reason) { reasons.append(reason) }
    }
}

extension Monograph10VerificationMatrixCore {
    public static func audit(
        receipts: [Monograph10MethodReceipt],
        policy: Monograph10MatrixAuditPolicy
    ) -> Monograph10MatrixAuditSummary {
        let allMethods = Monograph10MethodID.allCases
        guard policy.isValid else { return invalidPolicySummary(allMethods: allMethods) }
        var grouped: [Monograph10MethodID: [Monograph10MethodReceipt]] = [:]
        for receipt in receipts { grouped[receipt.methodID, default: []].append(receipt) }
        var verifiedByMethod: [Monograph10MethodID: Monograph10VerificationTier] = [:]
        var rejected: [Monograph10RejectedReceipt] = []
        for method in allMethods {
            guard let items = grouped[method], !items.isEmpty else { continue }
            if items.count > 1 {
                var reasons: [Monograph10ReceiptRejectionReason] = [.duplicateMethodReceipt]
                for item in items {
                    for reason in validateReceipt(item, policy: policy) { appendUnique(reason, to: &reasons) }
                }
                rejected.append(Monograph10RejectedReceipt(methodID: method, reasons: reasons))
                continue
            }
            let reasons = validateReceipt(items[0], policy: policy)
            if reasons.isEmpty { verifiedByMethod[method] = items[0].tier }
            else { rejected.append(Monograph10RejectedReceipt(methodID: method, reasons: reasons)) }
        }
        return buildSummary(allMethods: allMethods, verifiedByMethod: verifiedByMethod, rejected: rejected)
    }

    private static func buildSummary(
        allMethods: [Monograph10MethodID],
        verifiedByMethod: [Monograph10MethodID: Monograph10VerificationTier],
        rejected: [Monograph10RejectedReceipt]
    ) -> Monograph10MatrixAuditSummary {
        var fixtureCount = 0
        var realModelCount = 0
        var unverified: [Monograph10MethodID] = []
        for method in allMethods {
            if let tier = verifiedByMethod[method] {
                if tier == .realModel { realModelCount += 1 } else { fixtureCount += 1 }
            } else {
                unverified.append(method)
            }
        }
        let readiness = Monograph10Category.allCases.map { category -> Monograph10CategoryReadiness in
            let inCategory = allMethods.filter { $0.category == category }
            let missing = inCategory.filter { verifiedByMethod[$0] == nil }
            return Monograph10CategoryReadiness(category: category, totalMethods: inCategory.count, verifiedMethods: inCategory.count - missing.count, missingMethods: missing)
        }
        let counts = Monograph10AuditCounts(totalCatalogMethods: allMethods.count, verifiedCount: verifiedByMethod.count, fixtureVerifiedCount: fixtureCount, realModelVerifiedCount: realModelCount)
        return Monograph10MatrixAuditSummary(counts: counts, unverifiedMethods: unverified, rejectedReceipts: rejected, categoryReadiness: readiness, policyValid: true)
    }

    private static func invalidPolicySummary(allMethods: [Monograph10MethodID]) -> Monograph10MatrixAuditSummary {
        let readiness = Monograph10Category.allCases.map { category -> Monograph10CategoryReadiness in
            let inCategory = allMethods.filter { $0.category == category }
            return Monograph10CategoryReadiness(category: category, totalMethods: inCategory.count, verifiedMethods: 0, missingMethods: inCategory)
        }
        let counts = Monograph10AuditCounts(totalCatalogMethods: allMethods.count, verifiedCount: 0, fixtureVerifiedCount: 0, realModelVerifiedCount: 0)
        return Monograph10MatrixAuditSummary(counts: counts, unverifiedMethods: allMethods, rejectedReceipts: [], categoryReadiness: readiness, policyValid: false)
    }
}
