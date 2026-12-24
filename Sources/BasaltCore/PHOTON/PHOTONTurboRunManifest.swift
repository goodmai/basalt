import Foundation

public enum PHOTONTurboWorkerRole: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case trainer = "trainer"
    case teacherEvalWorker = "teacher-eval-worker"
}

public enum PHOTONTurboFP8Backend: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case transformerEngine = "transformer_engine"
    case bf16Fallback = "bf16_fallback"
    case disabled = "disabled"
}

public enum PHOTONTurboExecutionMode: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case synthetic = "synthetic"
    case real = "real"
    case production = "production"
}

public enum PHOTONTurboLossBackend: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case tritonTiled = "triton_tiled"
    case tritonGemm = "triton_gemm"
    case pytorchTiled = "pytorch_tiled"
    case pythonReference = "python_reference"
}

public struct PHOTONTurboRunManifest: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1
    public static let allowedSyncSchemes: Set<String> = ["file", "https", "http"]
    public static let loopbackHosts: Set<String> = ["localhost", "127.0.0.1", "::1", "[::1]"]

    public let schemaVersion: Int
    public let runID: String
    public let role: PHOTONTurboWorkerRole
    public let executionMode: PHOTONTurboExecutionMode
    public let synthetic: Bool
    public let stage: PHOTONTurboStage
    public let completedStages: [PHOTONTurboStage]
    public let globalStep: Int
    public let dilocoInnerSteps: Int
    public let dilocoSyncCount: Int
    public let dilocoSyncURI: String?
    public let fp8Requested: Bool
    public let fp8Backend: PHOTONTurboFP8Backend
    public let lossBackend: PHOTONTurboLossBackend
    public let ceLoss: Double
    public let klLoss: Double
    public let jepaLoss: Double
    public let totalLoss: Double
    public let rho1KeepFraction: Double
    public let boundaryProtected: Bool
    public let softcap: Double
    public let topK: Int
    public let parityMaxAbsDiff: Double?
    public let heartbeatStep: Int
    public let timestampUTC: String

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case runID = "run_id"
        case role
        case executionMode = "execution_mode"
        case synthetic
        case stage
        case completedStages = "completed_stages"
        case globalStep = "global_step"
        case dilocoInnerSteps = "diloco_inner_steps"
        case dilocoSyncCount = "diloco_sync_count"
        case dilocoSyncURI = "diloco_sync_uri"
        case fp8Requested = "fp8_requested"
        case fp8Backend = "fp8_backend"
        case lossBackend = "loss_backend"
        case ceLoss = "ce_loss"
        case klLoss = "kl_loss"
        case jepaLoss = "jepa_loss"
        case totalLoss = "total_loss"
        case rho1KeepFraction = "rho1_keep_fraction"
        case boundaryProtected = "boundary_protected"
        case softcap
        case topK = "top_k"
        case parityMaxAbsDiff = "parity_max_abs_diff"
        case heartbeatStep = "heartbeat_step"
        case timestampUTC = "timestamp_utc"
    }

    public func validated(path: String = "turbo_run_manifest.json") throws(BasaltError) -> Self {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Unsupported turbo_run_manifest schema_version \(schemaVersion); expected \(Self.currentSchemaVersion)"
            )
        }
        guard !runID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "run_id must not be empty")
        }
        guard !timestampUTC.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "timestamp_utc must not be empty")
        }
        try validateCounters(path: path)
        try validateMetrics(path: path)
        guard (executionMode == .synthetic) == synthetic else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "execution_mode (\(executionMode.rawValue)) contradicts synthetic=\(synthetic)"
            )
        }
        guard Set(completedStages).count == completedStages.count,
              completedStages.contains(stage) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "completed_stages must contain unique stages including current stage \(stage.rawValue)"
            )
        }
        if synthetic, fp8Backend == .transformerEngine {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "synthetic manifest must not claim transformer_engine FP8 execution"
            )
        }
        if let uri = dilocoSyncURI {
            try Self.validateSyncURI(uri, path: path)
            if synthetic {
                try Self.validateSyntheticSyncURI(uri, path: path)
            }
        }
        return self
    }

    private static func validateSyntheticSyncURI(_ uri: String, path: String) throws(BasaltError) {
        guard let components = URLComponents(string: uri),
              let scheme = components.scheme?.lowercased() else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid diloco_sync_uri in synthetic manifest")
        }
        let host = components.host?.lowercased() ?? ""
        let bracketed = host.hasPrefix("[") ? host : "[\(host)]"
        let isLoopback = loopbackHosts.contains(host) || loopbackHosts.contains(bracketed)
        guard scheme == "file" || (scheme == "http" && isLoopback) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "synthetic manifest only permits file:// or loopback http:// diloco_sync_uri"
            )
        }
    }

    private func validateCounters(path: String) throws(BasaltError) {
        let nonNegative: [(String, Int)] = [
            ("global_step", globalStep),
            ("diloco_inner_steps", dilocoInnerSteps),
            ("diloco_sync_count", dilocoSyncCount),
            ("heartbeat_step", heartbeatStep),
        ]
        for (field, value) in nonNegative where value < 0 {
            throw .modelConfigurationInvalid(path: path, reason: "\(field) must be >= 0, got \(value)")
        }
        guard topK > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "top_k must be > 0, got \(topK)")
        }
    }

    private func validateMetrics(path: String) throws(BasaltError) {
        let losses: [(String, Double)] = [
            ("ce_loss", ceLoss),
            ("kl_loss", klLoss),
            ("jepa_loss", jepaLoss),
            ("total_loss", totalLoss),
        ]
        for (field, value) in losses where !value.isFinite {
            throw .modelConfigurationInvalid(path: path, reason: "\(field) must be finite, got \(value)")
        }
        guard rho1KeepFraction.isFinite, (0.0 ... 1.0).contains(rho1KeepFraction) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "rho1_keep_fraction must be finite and in 0...1, got \(rho1KeepFraction)"
            )
        }
        guard softcap.isFinite, softcap >= 0.0 else {
            throw .modelConfigurationInvalid(path: path, reason: "softcap must be finite and >= 0, got \(softcap)")
        }
        if let parity = parityMaxAbsDiff {
            guard parity.isFinite, parity >= 0.0 else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "parity_max_abs_diff must be finite and >= 0, got \(parity)"
                )
            }
        }
    }

    public static func validateSyncURI(_ uri: String, path: String = "turbo_run_manifest.json") throws(BasaltError) {
        let lowered = uri.lowercased()
        guard !uri.isEmpty, uri == uri.trimmingCharacters(in: .whitespacesAndNewlines),
              !uri.contains("\\"), !lowered.contains("%00"), !lowered.contains("%2e%2e"),
              !uri.unicodeScalars.contains(where: { $0.value < 0x20 || CharacterSet.whitespacesAndNewlines.contains($0) })
        else {
            throw .modelConfigurationInvalid(path: path, reason: "diloco_sync_uri contains invalid characters or escape sequences")
        }
        guard let components = URLComponents(string: uri),
              let scheme = components.scheme?.lowercased(),
              allowedSyncSchemes.contains(scheme),
              components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil
        else {
            throw .modelConfigurationInvalid(path: path, reason: "diloco_sync_uri must use file, https, or loopback http without userinfo/query/fragment")
        }
        if scheme == "file" {
            let host = components.host?.lowercased() ?? ""
            guard host.isEmpty || host == "localhost",
                  components.path.hasPrefix("/"),
                  !components.path.contains("\0"),
                  !components.path.split(separator: "/").contains("..")
            else {
                throw .modelConfigurationInvalid(path: path, reason: "file diloco_sync_uri must use localhost/empty host and clean absolute path")
            }
            return
        }
        guard let host = components.host?.lowercased(), !host.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "\(scheme) diloco_sync_uri must include a hostname")
        }
        if scheme == "http", !loopbackHosts.contains(host) {
            throw .modelConfigurationInvalid(path: path, reason: "http diloco_sync_uri must target a loopback host")
        }
    }
}
