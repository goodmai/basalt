import Foundation

public enum DistillationConnectorKind: String, Sendable, Codable, CaseIterable, Equatable, Identifiable {
    case local
    case colab
    case diloco

    public var id: String { rawValue }
    public var isRemote: Bool { self != .local }
}

public struct DistillationConnectorStatus: Sendable, Codable, Equatable, Identifiable {
    public var connectorID: String
    public var kind: DistillationConnectorKind
    public var available: Bool
    public var unavailableReason: String?
    public var redactedEndpoint: String?

    public var id: String { connectorID }

    public init(
        connectorID: String,
        kind: DistillationConnectorKind,
        available: Bool,
        unavailableReason: String? = nil,
        redactedEndpoint: String? = nil
    ) {
        self.connectorID = connectorID
        self.kind = kind
        self.available = available
        self.unavailableReason = unavailableReason
        self.redactedEndpoint = redactedEndpoint.map(DistillationEndpointRedactor.redact)
    }

    public static func libraryOnlyStatuses(localAvailable: Bool = true) -> [DistillationConnectorStatus] {
        [
            DistillationConnectorStatus(
                connectorID: "local-studio",
                kind: .local,
                available: localAvailable,
                unavailableReason: localAvailable ? nil : "distillation_host_not_configured",
                redactedEndpoint: "local"
            ),
            DistillationConnectorStatus(
                connectorID: "colab-handoff",
                kind: .colab,
                available: false,
                unavailableReason: "remote_connector_unavailable",
                redactedEndpoint: nil
            ),
            DistillationConnectorStatus(
                connectorID: "diloco-handoff",
                kind: .diloco,
                available: false,
                unavailableReason: "remote_connector_unavailable",
                redactedEndpoint: nil
            ),
        ]
    }
}

public struct DistillationConnectorRef: Sendable, Codable, Equatable {
    public var connectorID: String
    public var connectorKind: DistillationConnectorKind

    public init(connectorID: String, connectorKind: DistillationConnectorKind) {
        self.connectorID = connectorID
        self.connectorKind = connectorKind
    }
}

public struct DistillationConnectorListResponse: Sendable, Codable, Equatable {
    public var connectors: [DistillationConnectorStatus]

    public init(connectors: [DistillationConnectorStatus]) {
        self.connectors = connectors
    }
}

public enum DistillationEndpointRedactor {
    public static func redact(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed == "local" { return "local" }
        let secretFree = SecretRedactor.redact(trimmed)
        guard secretFree == trimmed else { return "[redacted-endpoint]" }
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix("file://") {
            return "[redacted-local-path]"
        }
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              scheme == "https" || scheme == "http",
              let host = components.host, !host.isEmpty else {
            return "[redacted-endpoint]"
        }
        let lowerHost = host.lowercased()
        let portSuffix = components.port.map { ":\($0)" } ?? ""
        return "\(scheme)://\(lowerHost)\(portSuffix)"
    }

    public static func canonical(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed == "local" { return "local" }
        let origin = redact(trimmed)
        guard origin.hasPrefix("http://") || origin.hasPrefix("https://"),
              let components = URLComponents(string: trimmed) else {
            return origin
        }
        let path = normalizePercentEncodedPath(components.percentEncodedPath) ?? components.percentEncodedPath
        return "\(origin)\(path)"
    }

    public static func isAllowedRemoteDestination(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard redact(trimmed).hasPrefix("https://"), !containsSecretOrLocalPath(trimmed),
              !trimmed.contains("?"), !trimmed.contains("#"), !trimmed.contains("\\"),
              let c = URLComponents(string: trimmed), c.scheme?.lowercased() == "https",
              let host = c.host, !host.isEmpty,
              c.query == nil, c.percentEncodedQuery == nil, c.fragment == nil, c.percentEncodedFragment == nil,
              c.user == nil, c.password == nil, c.percentEncodedUser == nil, c.percentEncodedPassword == nil else {
            return false
        }
        let authority = trimmed.dropFirst("https://".count).prefix { $0 != "/" }
        let rawPath = trimmed.dropFirst("https://".count).drop { $0 != "/" }
        return !authority.contains("@") && normalizePercentEncodedPath(String(rawPath)) != nil
    }

    private static func normalizePercentEncodedPath(_ raw: String) -> String? {
        if raw.isEmpty { return "" }
        let bytes = Array(raw.utf8), hex = Array("0123456789ABCDEF".utf8)
        var out: [UInt8] = [], index = 0
        out.reserveCapacity(bytes.count)
        while index < bytes.count {
            let b = bytes[index]
            guard b == 37 else { out.append(b); index += 1; continue }
            guard index + 2 < bytes.count, let hi = hexValue(bytes[index + 1]), let lo = hexValue(bytes[index + 2]) else { return nil }
            let decoded = (hi << 4) | lo
            let unreserved = (48...57).contains(decoded) || (65...90).contains(decoded) || (97...122).contains(decoded)
                || decoded == 45 || decoded == 46 || decoded == 95 || decoded == 126
            if unreserved { out.append(decoded) } else { out.append(contentsOf: [37, hex[Int(hi)], hex[Int(lo)]]) }
            index += 3
        }
        return String(decoding: out, as: UTF8.self)
    }

    private static func hexValue(_ byte: UInt8) -> UInt8? {
        if (48...57).contains(byte) { return byte - 48 }
        if (65...70).contains(byte) { return byte - 55 }
        return (97...102).contains(byte) ? byte - 87 : nil
    }

    public static func isHexSHA256(_ value: String) -> Bool {
        guard value.utf8.count == 64 else { return false }
        return value.utf8.allSatisfy { byte in
            (48...57).contains(byte) || (97...102).contains(byte)
        }
    }

    public static func containsSecretOrLocalPath(_ value: String) -> Bool {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if SecretRedactor.redact(trimmed) != trimmed { return true }
        let parts = trimmed.split { $0 == "/" || $0 == "?" || $0 == "&" || $0 == "=" || $0.isWhitespace }
        if BenchmarkSecretGuard.rawTokenPrefixes.contains(where: { p in trimmed.hasPrefix(p) || parts.contains { $0.hasPrefix(p) } }) { return true }
        return (["Users", "private", "var", "etc", "tmp"].map { "/\($0)/" } + ["file://", "~/"]).contains { trimmed.contains($0) }
    }

    public static func redactLogText(_ value: String, maxBytes: Int = 240) -> String {
        guard maxBytes > 0 else { return "" }
        let cleaned = SecretRedactor.redact(value).replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let withoutPaths = stripLocalPaths(cleaned)
        if withoutPaths.utf8.count <= maxBytes { return withoutPaths }
        var out = "", used = 0
        for character in withoutPaths {
            if used + character.utf8.count > maxBytes { break }
            out.append(character); used += character.utf8.count
        }
        return out
    }

    private static func stripLocalPaths(_ text: String) -> String {
        let tokens = text.split(separator: " ", omittingEmptySubsequences: false)
        var result: [String] = []
        result.reserveCapacity(tokens.count)
        for token in tokens {
            let item = String(token)
            if item.hasPrefix("/") || item.hasPrefix("~/") || item.hasPrefix("file://") {
                result.append("[path]")
            } else {
                result.append(item)
            }
        }
        return result.joined(separator: " ")
    }
}

public enum DistillationStepLocation: String, Sendable, Codable, Equatable {
    case local
    case remote
}

public struct DistillationExecutionStep: Sendable, Codable, Equatable, Identifiable {
    public var name: String
    public var location: DistillationStepLocation
    public var detail: String

    public var id: String { "\(location.rawValue):\(name)" }

    public init(name: String, location: DistillationStepLocation, detail: String) {
        self.name = name
        self.location = location
        self.detail = DistillationEndpointRedactor.redactLogText(detail, maxBytes: 160)
    }

    public static func defaultPlan(for kind: DistillationConnectorKind) -> [DistillationExecutionStep] {
        let trainLocation: DistillationStepLocation = kind.isRemote ? .remote : .local
        return [
            DistillationExecutionStep(name: "validate_recipe", location: .local, detail: "Verify teacher, student, tokenizer and mix manifest"),
            DistillationExecutionStep(name: "train_distillation", location: trainLocation, detail: kind.isRemote ? "Run explicit remote handoff training" : "Run local distillation steps"),
            DistillationExecutionStep(name: "pull_and_verify", location: .local, detail: "Stage checkpoint with SHA-256 and local load verification"),
            DistillationExecutionStep(name: "publish_checkpoint", location: .local, detail: "Explicit publish after local load passes"),
        ]
    }
}

public struct DistillationSchedule: Sendable, Codable, Equatable {
    public static let stepsRange = 1...100_000
    public static let batchSizeRange = 1...256
    public static let learningRateRange: ClosedRange<Double> = 1e-7...1e-1

    public var steps: Int
    public var batchSize: Int
    public var learningRate: Double
    public var dilocoInnerSteps: Int?
    public var objective: DistillationObjective

    public init(
        steps: Int = 64,
        batchSize: Int = 4,
        learningRate: Double = 1e-4,
        dilocoInnerSteps: Int? = nil,
        objective: DistillationObjective = DistillationObjective()
    ) {
        self.steps = steps
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.dilocoInnerSteps = dilocoInnerSteps
        self.objective = objective
    }

    public func validate() throws(DistillationRunError) {
        guard Self.stepsRange.contains(steps) else {
            throw .invalidRequest("steps_out_of_range")
        }
        guard Self.batchSizeRange.contains(batchSize) else {
            throw .invalidRequest("batch_size_out_of_range")
        }
        guard learningRate.isFinite, Self.learningRateRange.contains(learningRate) else {
            throw .invalidRequest("learning_rate_out_of_range")
        }
        if let inner = dilocoInnerSteps, !ColabDiLoCoConfig.innerStepsRange.contains(inner) {
            throw .invalidRequest("diloco_inner_steps_out_of_range")
        }
        do {
            try objective.validate()
        } catch {
            throw .invalidRequest("invalid_distillation_objective")
        }
    }
}

public struct DistillationResourceEnvelope: Sendable, Codable, Equatable {
    public static let maxVRAMGiB: Double = 2048.0
    public static let maxTransferBytes: Int64 = 512 * 1024 * 1024 * 1024
    public static let maxDurationSeconds = 7 * 24 * 3600

    public var estimatedVRAMGiB: Double
    public var estimatedTransferBytes: Int64
    public var estimatedDurationSeconds: Int
    public var accelerator: String?

    public init(
        estimatedVRAMGiB: Double = 16.0,
        estimatedTransferBytes: Int64 = 0,
        estimatedDurationSeconds: Int = 600,
        accelerator: String? = nil
    ) {
        self.estimatedVRAMGiB = estimatedVRAMGiB
        self.estimatedTransferBytes = estimatedTransferBytes
        self.estimatedDurationSeconds = estimatedDurationSeconds
        self.accelerator = accelerator
    }

    public func validate() throws(DistillationRunError) {
        guard estimatedVRAMGiB.isFinite, estimatedVRAMGiB > 0, estimatedVRAMGiB <= Self.maxVRAMGiB else {
            throw .invalidRequest("invalid_vram_estimate")
        }
        guard estimatedTransferBytes >= 0, estimatedTransferBytes <= Self.maxTransferBytes else {
            throw .invalidRequest("invalid_transfer_bytes")
        }
        guard (1...Self.maxDurationSeconds).contains(estimatedDurationSeconds) else {
            throw .invalidRequest("invalid_duration_estimate")
        }
        if let accelerator, !accelerator.isEmpty {
            guard accelerator.utf8.count <= 32, !BenchmarkSecretGuard.looksLikeSecret(accelerator),
                  !DistillationEndpointRedactor.containsSecretOrLocalPath(accelerator) else {
                throw .invalidRequest("invalid_accelerator")
            }
        }
    }
}

public struct DistillationModelBinding: Sendable, Codable, Equatable {
    public var teacherID: String
    public var teacherRevision: String
    public var studentID: String
    public var studentRevision: String
    public var tokenizerCompatibilityDigest: String

    public init(
        teacherID: String,
        teacherRevision: String,
        studentID: String,
        studentRevision: String,
        tokenizerCompatibilityDigest: String
    ) {
        self.teacherID = teacherID
        self.teacherRevision = teacherRevision
        self.studentID = studentID
        self.studentRevision = studentRevision
        self.tokenizerCompatibilityDigest = tokenizerCompatibilityDigest
    }

    public func validate() throws(DistillationRunError) {
        guard StudioAdmission.validModel(teacherID), StudioAdmission.validRevision(teacherRevision) else {
            throw .incompatibleRecipe("invalid_teacher_identity")
        }
        guard StudioAdmission.validModel(studentID), StudioAdmission.validRevision(studentRevision) else {
            throw .incompatibleRecipe("invalid_student_identity")
        }
        guard DistillationEndpointRedactor.isHexSHA256(tokenizerCompatibilityDigest) else {
            throw .incompatibleRecipe("invalid_tokenizer_digest")
        }
    }
}

public struct DistillationCorpusBinding: Sendable, Codable, Equatable {
    public var corpusMixID: String
    public var corpusMixManifestSHA256: String
    public var selectedRowsFingerprintSHA256: String
    public var localCorpusContentSHA256: String?

    public init(
        corpusMixID: String,
        corpusMixManifestSHA256: String,
        selectedRowsFingerprintSHA256: String,
        localCorpusContentSHA256: String? = nil
    ) {
        self.corpusMixID = corpusMixID
        self.corpusMixManifestSHA256 = corpusMixManifestSHA256
        self.selectedRowsFingerprintSHA256 = selectedRowsFingerprintSHA256
        self.localCorpusContentSHA256 = localCorpusContentSHA256
    }

    public func validate() throws(DistillationRunError) {
        guard StudioAdmission.validRevision(corpusMixID) else {
            throw .invalidRequest("invalid_corpus_mix_id")
        }
        guard DistillationEndpointRedactor.isHexSHA256(corpusMixManifestSHA256) else {
            throw .invalidRequest("invalid_corpus_manifest_sha256")
        }
        guard DistillationEndpointRedactor.isHexSHA256(selectedRowsFingerprintSHA256) else {
            throw .invalidRequest("invalid_selected_rows_fingerprint_sha256")
        }
        if let localSHA = localCorpusContentSHA256, !DistillationEndpointRedactor.isHexSHA256(localSHA) {
            throw .invalidRequest("invalid_local_corpus_content_sha256")
        }
    }
}

public struct DistillationHandoffBinding: Sendable, Codable, Equatable {
    public var connectorID: String
    public var connectorKind: DistillationConnectorKind
    public var transferManifestDigest: String
    public var destinationEndpoint: String

    public init(
        connectorID: String,
        connectorKind: DistillationConnectorKind,
        transferManifestDigest: String,
        destinationEndpoint: String
    ) {
        self.connectorID = connectorID
        self.connectorKind = connectorKind
        self.transferManifestDigest = transferManifestDigest
        self.destinationEndpoint = destinationEndpoint
    }

    public func validate() throws(DistillationRunError) {
        guard StudioAdmission.validRevision(connectorID) else {
            throw .invalidRequest("invalid_connector_id")
        }
        guard DistillationEndpointRedactor.isHexSHA256(transferManifestDigest) else {
            throw .invalidRequest("invalid_transfer_manifest_digest")
        }
        let redacted = DistillationEndpointRedactor.redact(destinationEndpoint)
        if connectorKind == .local {
            guard redacted == "local" else { throw .invalidRequest("local_destination_must_be_local") }
        } else {
            guard DistillationEndpointRedactor.isAllowedRemoteDestination(destinationEndpoint) else {
                throw .invalidRequest("remote_destination_must_be_https_redacted")
            }
        }
    }
}

public struct DistillationRunSpec: Sendable, Codable, Equatable {
    public var models: DistillationModelBinding
    public var schedule: DistillationSchedule
    public var corpus: DistillationCorpusBinding
    public var resourceEnvelope: DistillationResourceEnvelope
    public var handoff: DistillationHandoffBinding

    public var teacherID: String { models.teacherID }
    public var teacherRevision: String { models.teacherRevision }
    public var studentID: String { models.studentID }
    public var studentRevision: String { models.studentRevision }
    public var tokenizerCompatibilityDigest: String { models.tokenizerCompatibilityDigest }
    public var corpusMixID: String { corpus.corpusMixID }
    public var corpusMixManifestSHA256: String { corpus.corpusMixManifestSHA256 }
    public var selectedRowsFingerprintSHA256: String { corpus.selectedRowsFingerprintSHA256 }
    public var localCorpusContentSHA256: String? { corpus.localCorpusContentSHA256 }
    public var connectorID: String { handoff.connectorID }
    public var connectorKind: DistillationConnectorKind { handoff.connectorKind }
    public var transferManifestDigest: String { handoff.transferManifestDigest }
    public var destinationEndpoint: String { handoff.destinationEndpoint }

    public init(
        models: DistillationModelBinding,
        schedule: DistillationSchedule,
        corpus: DistillationCorpusBinding,
        resourceEnvelope: DistillationResourceEnvelope,
        handoff: DistillationHandoffBinding
    ) {
        self.models = models
        self.schedule = schedule
        self.corpus = corpus
        self.resourceEnvelope = resourceEnvelope
        self.handoff = handoff
    }

    private enum CodingKeys: String, CodingKey {
        case teacherID, teacherRevision, studentID, studentRevision, tokenizerCompatibilityDigest
        case schedule, corpusMixID, corpusMixManifestSHA256, selectedRowsFingerprintSHA256, localCorpusContentSHA256
        case resourceEnvelope, connectorID, connectorKind, transferManifestDigest, destinationEndpoint
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.models = DistillationModelBinding(
            teacherID: try container.decode(String.self, forKey: .teacherID),
            teacherRevision: try container.decode(String.self, forKey: .teacherRevision),
            studentID: try container.decode(String.self, forKey: .studentID),
            studentRevision: try container.decode(String.self, forKey: .studentRevision),
            tokenizerCompatibilityDigest: try container.decode(String.self, forKey: .tokenizerCompatibilityDigest)
        )
        self.schedule = try container.decode(DistillationSchedule.self, forKey: .schedule)
        self.corpus = DistillationCorpusBinding(
            corpusMixID: try container.decode(String.self, forKey: .corpusMixID),
            corpusMixManifestSHA256: try container.decode(String.self, forKey: .corpusMixManifestSHA256),
            selectedRowsFingerprintSHA256: try container.decode(String.self, forKey: .selectedRowsFingerprintSHA256),
            localCorpusContentSHA256: try container.decodeIfPresent(String.self, forKey: .localCorpusContentSHA256)
        )
        self.resourceEnvelope = try container.decode(DistillationResourceEnvelope.self, forKey: .resourceEnvelope)
        self.handoff = DistillationHandoffBinding(
            connectorID: try container.decode(String.self, forKey: .connectorID),
            connectorKind: try container.decode(DistillationConnectorKind.self, forKey: .connectorKind),
            transferManifestDigest: try container.decode(String.self, forKey: .transferManifestDigest),
            destinationEndpoint: try container.decode(String.self, forKey: .destinationEndpoint)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(models.teacherID, forKey: .teacherID)
        try container.encode(models.teacherRevision, forKey: .teacherRevision)
        try container.encode(models.studentID, forKey: .studentID)
        try container.encode(models.studentRevision, forKey: .studentRevision)
        try container.encode(models.tokenizerCompatibilityDigest, forKey: .tokenizerCompatibilityDigest)
        try container.encode(schedule, forKey: .schedule)
        try container.encode(corpus.corpusMixID, forKey: .corpusMixID)
        try container.encode(corpus.corpusMixManifestSHA256, forKey: .corpusMixManifestSHA256)
        try container.encode(corpus.selectedRowsFingerprintSHA256, forKey: .selectedRowsFingerprintSHA256)
        try container.encodeIfPresent(corpus.localCorpusContentSHA256, forKey: .localCorpusContentSHA256)
        try container.encode(resourceEnvelope, forKey: .resourceEnvelope)
        try container.encode(handoff.connectorID, forKey: .connectorID)
        try container.encode(handoff.connectorKind, forKey: .connectorKind)
        try container.encode(handoff.transferManifestDigest, forKey: .transferManifestDigest)
        try container.encode(handoff.destinationEndpoint, forKey: .destinationEndpoint)
    }

    public func validate() throws(DistillationRunError) {
        try models.validate()
        try schedule.validate()
        try corpus.validate()
        try resourceEnvelope.validate()
        try handoff.validate()
    }

    public func canonicalLaunchConfirmDigest() throws(DistillationRunError) -> String {
        try validate()
        let canonical = CanonicalLaunchPayload(spec: self)
        do {
            return try CanonicalManifestDigest.sha256Hex(of: canonical)
        } catch {
            throw .invalidRequest("canonical_digest_failed")
        }
    }
}

private struct CanonicalLaunchPayload: Encodable {
    let teacherID: String
    let teacherRevision: String
    let studentID: String
    let studentRevision: String
    let tokenizerCompatibilityDigest: String
    let schedule: DistillationSchedule
    let corpusMixID: String
    let corpusMixManifestSHA256: String
    let selectedRowsFingerprintSHA256: String
    let localCorpusContentSHA256: String?
    let resourceEnvelope: DistillationResourceEnvelope
    let connectorID: String
    let connectorKind: DistillationConnectorKind
    let transferManifestDigest: String
    let destinationEndpoint: String

    init(spec: DistillationRunSpec) {
        teacherID = spec.teacherID
        teacherRevision = spec.teacherRevision
        studentID = spec.studentID
        studentRevision = spec.studentRevision
        tokenizerCompatibilityDigest = spec.tokenizerCompatibilityDigest
        schedule = spec.schedule
        corpusMixID = spec.corpusMixID
        corpusMixManifestSHA256 = spec.corpusMixManifestSHA256
        selectedRowsFingerprintSHA256 = spec.selectedRowsFingerprintSHA256
        localCorpusContentSHA256 = spec.localCorpusContentSHA256
        resourceEnvelope = spec.resourceEnvelope
        connectorID = spec.connectorID
        connectorKind = spec.connectorKind
        transferManifestDigest = spec.transferManifestDigest
        destinationEndpoint = DistillationEndpointRedactor.canonical(spec.destinationEndpoint)
    }
}

public struct DistillationValidationPreview: Sendable, Codable, Equatable {
    public var spec: DistillationRunSpec
    public var launchConfirmDigest: String
    public var estimatedTransferBytes: Int64
    public var redactedDestination: String
    public var executionSteps: [DistillationExecutionStep]
    public var warnings: [String]

    public init(
        spec: DistillationRunSpec,
        launchConfirmDigest: String,
        estimatedTransferBytes: Int64,
        redactedDestination: String,
        executionSteps: [DistillationExecutionStep],
        warnings: [String] = []
    ) {
        self.spec = spec
        self.launchConfirmDigest = launchConfirmDigest
        self.estimatedTransferBytes = estimatedTransferBytes
        self.redactedDestination = redactedDestination
        self.executionSteps = executionSteps
        self.warnings = warnings
    }

    public static func make(
        spec: DistillationRunSpec,
        executionSteps: [DistillationExecutionStep]? = nil,
        warnings: [String] = []
    ) throws(DistillationRunError) -> DistillationValidationPreview {
        let digest = try spec.canonicalLaunchConfirmDigest()
        let redacted = DistillationEndpointRedactor.redact(spec.destinationEndpoint)
        return DistillationValidationPreview(
            spec: spec,
            launchConfirmDigest: digest,
            estimatedTransferBytes: spec.resourceEnvelope.estimatedTransferBytes,
            redactedDestination: redacted,
            executionSteps: executionSteps ?? DistillationExecutionStep.defaultPlan(for: spec.connectorKind),
            warnings: warnings.map { DistillationEndpointRedactor.redactLogText($0, maxBytes: 160) }
        )
    }
}
