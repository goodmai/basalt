import Foundation

public struct MicroJevLiveScoreRequest: Sendable, Codable, Equatable {
    public let input: String
    public let profile: MicroJevProfile
    public let calibration: MicroJevCalibration
    public let threshold: Double
    public let latencyBudgetMs: Double

    enum CodingKeys: String, CodingKey {
        case input
        case profile
        case calibration
        case threshold
        case latencyBudgetMs = "latency_budget_ms"
    }

    public init(
        input: String,
        profile: MicroJevProfile,
        calibration: MicroJevCalibration = .identity,
        threshold: Double? = nil,
        latencyBudgetMs: Double = MicroJevClassifierCore.defaultLatencyBudgetMs
    ) {
        self.input = input
        self.profile = profile
        self.calibration = calibration
        self.threshold = threshold ?? profile.defaultThreshold
        self.latencyBudgetMs = latencyBudgetMs
    }
}

public struct MicroJevLiveScoreTiming: Sendable, Equatable {
    public let elapsedMs: Double
    public let latencyBudgetMs: Double
    public let withinLatencyBudget: Bool

    public init(elapsedMs: Double, latencyBudgetMs: Double, withinLatencyBudget: Bool) {
        self.elapsedMs = elapsedMs
        self.latencyBudgetMs = latencyBudgetMs
        self.withinLatencyBudget = withinLatencyBudget
    }
}

public struct MicroJevLiveScoreReport: Sendable, Codable, Equatable {
    public let decision: MicroJevDecision
    public let elapsedMs: Double
    public let latencyBudgetMs: Double
    public let withinLatencyBudget: Bool
    public let runtimeError: String?
    public let scoringPath: String
    public let modelId: String?

    enum CodingKeys: String, CodingKey {
        case decision
        case elapsedMs = "elapsed_ms"
        case latencyBudgetMs = "latency_budget_ms"
        case withinLatencyBudget = "within_latency_budget"
        case runtimeError = "runtime_error"
        case scoringPath = "scoring_path"
        case modelId = "model_id"
    }

    public init(
        decision: MicroJevDecision,
        timing: MicroJevLiveScoreTiming,
        runtimeError: String? = nil,
        scoringPath: String = "letter_readout",
        modelId: String? = nil
    ) {
        self.decision = decision
        self.elapsedMs = timing.elapsedMs
        self.latencyBudgetMs = timing.latencyBudgetMs
        self.withinLatencyBudget = timing.withinLatencyBudget
        self.runtimeError = runtimeError
        self.scoringPath = scoringPath
        self.modelId = modelId
    }
}

public struct CaleCarveReloadVerification: Sendable, Codable, Equatable {
    public let passed: Bool
    public let format: String
    public let reloadedLayerCount: Int
    public let verifiedBucketCount: Int
    public let shardSHA256: String
    public let maxForwardAbsError: Double?
    public let failureReason: String?

    enum CodingKeys: String, CodingKey {
        case passed
        case format
        case reloadedLayerCount = "reloaded_layer_count"
        case verifiedBucketCount = "verified_bucket_count"
        case shardSHA256 = "shard_sha256"
        case maxForwardAbsError = "max_forward_abs_error"
        case failureReason = "failure_reason"
    }

    public init(
        format: String,
        reloadedLayerCount: Int,
        verifiedBucketCount: Int,
        shardSHA256: String,
        maxForwardAbsError: Double? = nil,
        failureReason: String? = nil
    ) {
        self.passed = failureReason == nil
        self.format = format
        self.reloadedLayerCount = reloadedLayerCount
        self.verifiedBucketCount = verifiedBucketCount
        self.shardSHA256 = shardSHA256
        self.maxForwardAbsError = maxForwardAbsError
        self.failureReason = failureReason
    }
}

public struct CaleSurgeryCarveRequest: Sendable, Codable, Equatable {
    public let specPath: String
    public let mode: String?
    public let auditOnly: Bool
    public let outDir: String?
    public let verifyReload: Bool

    enum CodingKeys: String, CodingKey {
        case specPath = "spec_path"
        case mode
        case auditOnly = "audit_only"
        case outDir = "out_dir"
        case verifyReload = "verify_reload"
    }

    public init(
        specPath: String,
        mode: String? = nil,
        auditOnly: Bool = false,
        outDir: String? = nil,
        verifyReload: Bool = true
    ) {
        self.specPath = specPath
        self.mode = mode
        self.auditOnly = auditOnly
        self.outDir = outDir
        self.verifyReload = verifyReload
    }
}

public struct CaleSurgeryCarveArtifactSummary: Sendable, Equatable {
    public let outputDirectory: String?
    public let safetensorsPath: String?
    public let manifestPath: String?
    public let packedTensorCount: Int
    public let safetensorsBytes: Int64

    public init(
        outputDirectory: String? = nil,
        safetensorsPath: String? = nil,
        manifestPath: String? = nil,
        packedTensorCount: Int = 0,
        safetensorsBytes: Int64 = 0
    ) {
        self.outputDirectory = outputDirectory
        self.safetensorsPath = safetensorsPath
        self.manifestPath = manifestPath
        self.packedTensorCount = packedTensorCount
        self.safetensorsBytes = safetensorsBytes
    }
}

public struct CaleSurgeryCarveOutputSummary: Sendable, Equatable {
    public let maskSHA256: String?
    public let deletedPct: Double?
    public let outputDirectory: String?
    public let safetensorsPath: String?
    public let manifestPath: String?
    public let packedTensorCount: Int
    public let safetensorsBytes: Int64
    public let gramVaultVerified: Bool
    public let reloadVerification: CaleCarveReloadVerification?

    public init(
        maskSHA256: String? = nil,
        deletedPct: Double? = nil,
        artifacts: CaleSurgeryCarveArtifactSummary = CaleSurgeryCarveArtifactSummary(),
        gramVaultVerified: Bool = false,
        reloadVerification: CaleCarveReloadVerification? = nil
    ) {
        self.maskSHA256 = maskSHA256
        self.deletedPct = deletedPct
        self.outputDirectory = artifacts.outputDirectory
        self.safetensorsPath = artifacts.safetensorsPath
        self.manifestPath = artifacts.manifestPath
        self.packedTensorCount = artifacts.packedTensorCount
        self.safetensorsBytes = artifacts.safetensorsBytes
        self.gramVaultVerified = gramVaultVerified
        self.reloadVerification = reloadVerification
    }
}

public struct CaleSurgeryCarveResponse: Sendable, Codable, Equatable {
    public let alias: String
    public let mode: String
    public let auditOnly: Bool
    public let auditReport: CaleOverlapAuditReport
    public let maskSHA256: String?
    public let deletedPct: Double?
    public let outputDirectory: String?
    public let safetensorsPath: String?
    public let manifestPath: String?
    public let packedTensorCount: Int
    public let safetensorsBytes: Int64
    public let gramVaultVerified: Bool
    public let reloadVerification: CaleCarveReloadVerification?

    enum CodingKeys: String, CodingKey {
        case alias
        case mode
        case auditOnly = "audit_only"
        case auditReport = "audit_report"
        case maskSHA256 = "mask_sha256"
        case deletedPct = "deleted_pct"
        case outputDirectory = "output_directory"
        case safetensorsPath = "safetensors_path"
        case manifestPath = "manifest_path"
        case packedTensorCount = "packed_tensor_count"
        case safetensorsBytes = "safetensors_bytes"
        case gramVaultVerified = "gram_vault_verified"
        case reloadVerification = "reload_verification"
    }

    public init(
        alias: String,
        mode: String,
        auditOnly: Bool,
        auditReport: CaleOverlapAuditReport,
        output: CaleSurgeryCarveOutputSummary = CaleSurgeryCarveOutputSummary()
    ) {
        self.alias = alias
        self.mode = mode
        self.auditOnly = auditOnly
        self.auditReport = auditReport
        self.maskSHA256 = output.maskSHA256
        self.deletedPct = output.deletedPct
        self.outputDirectory = output.outputDirectory
        self.safetensorsPath = output.safetensorsPath
        self.manifestPath = output.manifestPath
        self.packedTensorCount = output.packedTensorCount
        self.safetensorsBytes = output.safetensorsBytes
        self.gramVaultVerified = output.gramVaultVerified
        self.reloadVerification = output.reloadVerification
    }
}
