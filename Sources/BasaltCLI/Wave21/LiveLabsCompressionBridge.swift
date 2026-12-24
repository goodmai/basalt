import BasaltCore
import Foundation

enum LabsCompressionBridgeError: Error, Equatable, Sendable {
    case invalidPrincipal
    case modelNotLoaded
    case staleModelState
    case modelMismatch
    case hostNotWired
    case invalidIdentifier(String)
    case invalidMeasurement(String)
    case invalidArtifactManifest(String)
    case distillationNotCompleted(DistillationRunPhase)
    case distillationHostError(String)
    case localLoadVerificationFailed
    case receiptConflict
    case hostRejectedReceipt
}

struct LabsCompressionComparisonInput: Equatable, Sendable {
    let evidenceID: String
    let baselineLabel: String
    let variantLabel: String
    let baselineBitsPerWeight: Double
    let candidateBitsPerWeight: Double
    let baselineBytes: Int64
    let candidateBytes: Int64
    let baselineQualityMetric: Double
    let candidateQualityMetric: Double
    let expectedModelID: String
    let expectedModelGeneration: UInt64
}

struct LabsDistillationVerificationRequest: Equatable, Sendable {
    let runID: String
    let connectorID: String
    let stagedFileURL: URL
    let expectedModelID: String
    let expectedModelGeneration: UInt64

    init(
        runID: String,
        connectorID: String = LiveDistillationRunHost.localConnectorID,
        stagedFileURL: URL,
        expectedModelID: String,
        expectedModelGeneration: UInt64
    ) {
        self.runID = runID
        self.connectorID = connectorID
        self.stagedFileURL = stagedFileURL
        self.expectedModelID = expectedModelID
        self.expectedModelGeneration = expectedModelGeneration
    }
}

enum LabsCompressionReceiptOutcome: Equatable, Sendable {
    case recorded(receiptID: String, kind: LabsReceiptKind, qualityMetricScore: Double?)
    case duplicateNoOp(receiptID: String, kind: LabsReceiptKind)
}

enum LiveLabsCompressionBridgeCore {
    static let maxTrackedReceipts = LabsServerReceiptLedger.defaultMaxEntriesPerKind
    static let maxIdentifierBytes = 128

    struct ModelState: Equatable, Sendable {
        let modelID: String
        let generation: UInt64
        let loaded: Bool
    }

    struct ValidatedComparison: Equatable, Sendable {
        let evidenceID: String
        let expectedModelID: String
        let expectedModelGeneration: UInt64
        let compressionRatio: Double
        let payloadDigest: String
    }

    struct ValidatedDistillation: Equatable, Sendable {
        let sha256: String
        let byteCount: Int64
        let qualityScore: Double?
    }

    struct ReceiptKey: Hashable, Sendable {
        let kind: LabsReceiptKind
        let id: String
    }

    struct ReceiptFingerprint: Equatable, Sendable {
        let principalID: String
        let modelID: String
        let modelGeneration: UInt64
        let payloadDigest: String
    }

    static func normalizedPrincipal(_ candidate: String, masterPrincipalID: String?) -> String? {
        guard let master = masterPrincipalID?.trimmingCharacters(in: .whitespacesAndNewlines),
              !master.isEmpty else {
            return nil
        }
        let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == master else { return nil }
        return master
    }

    static func isValidModelID(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return !trimmed.isEmpty
            && trimmed.utf8.count <= maxIdentifierBytes
            && !trimmed.utf8.contains(0)
            && !DistillationEndpointRedactor.containsSecretOrLocalPath(trimmed)
    }

    static func validateIdentifier(_ raw: String, code: String) throws(LabsCompressionBridgeError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              trimmed.utf8.count <= maxIdentifierBytes,
              !trimmed.utf8.contains(0),
              !DistillationEndpointRedactor.containsSecretOrLocalPath(trimmed) else {
            throw .invalidIdentifier(code)
        }
        return trimmed
    }

    static func validateStagedFileURL(_ url: URL) throws(LabsCompressionBridgeError) {
        guard url.isFileURL,
              !url.path.utf8.contains(0),
              !url.pathComponents.contains("..") else {
            throw .invalidArtifactManifest("invalid_staged_file_url")
        }
    }

    static func validateComparison(
        _ input: LabsCompressionComparisonInput
    ) throws(LabsCompressionBridgeError) -> ValidatedComparison {
        let evidenceID = try validateIdentifier(input.evidenceID, code: "invalid_evidence_id")
        let baselineLabel = try validateIdentifier(input.baselineLabel, code: "invalid_baseline_label")
        let variantLabel = try validateIdentifier(input.variantLabel, code: "invalid_variant_label")
        guard baselineLabel != variantLabel else {
            throw .invalidMeasurement("identical_comparison_labels")
        }
        guard isValidModelID(input.expectedModelID) else {
            throw .invalidIdentifier("invalid_model_id")
        }
        try validatePositiveFinite(input.baselineBitsPerWeight, code: "invalid_baseline_bpw")
        try validatePositiveFinite(input.candidateBitsPerWeight, code: "invalid_candidate_bpw")
        guard input.baselineBytes > 0, input.candidateBytes > 0 else {
            throw .invalidMeasurement("non_positive_byte_count")
        }
        try validateNonNegativeFinite(input.baselineQualityMetric, code: "invalid_baseline_quality")
        try validateNonNegativeFinite(input.candidateQualityMetric, code: "invalid_candidate_quality")
        let ratio = Double(input.baselineBytes) / Double(input.candidateBytes)
        try validatePositiveFinite(ratio, code: "invalid_compression_ratio")
        let digest = comparisonDigest(
            baselineLabel: baselineLabel,
            variantLabel: variantLabel,
            input: input
        )
        return ValidatedComparison(
            evidenceID: evidenceID,
            expectedModelID: input.expectedModelID.trimmingCharacters(in: .whitespacesAndNewlines),
            expectedModelGeneration: input.expectedModelGeneration,
            compressionRatio: ratio,
            payloadDigest: digest
        )
    }

    static func validateDistillationAck(
        _ ack: DistillationProviderAck,
        expectedRunID: String
    ) throws(LabsCompressionBridgeError) -> ValidatedDistillation {
        guard ack.providerRunID == expectedRunID else {
            throw .invalidArtifactManifest("provider_run_id_mismatch")
        }
        guard ack.phase == .completed else {
            throw .distillationNotCompleted(ack.phase)
        }
        guard let byteCount = ack.expectedByteCount, byteCount > 0 else {
            throw .invalidArtifactManifest("non_positive_byte_count")
        }
        guard let rawSHA = ack.expectedSHA256 else {
            throw .invalidArtifactManifest("missing_sha256")
        }
        let sha = rawSHA.trimmingCharacters(in: .whitespacesAndNewlines)
        guard DistillationEndpointRedactor.isHexSHA256(sha) else {
            throw .invalidArtifactManifest("invalid_sha256")
        }
        var qualityScore: Double?
        if let loss = ack.progress?.loss {
            try validateNonNegativeFinite(loss, code: "invalid_final_loss")
            qualityScore = loss == 0 ? 0 : loss
        }
        return ValidatedDistillation(sha256: sha, byteCount: byteCount, qualityScore: qualityScore)
    }

    private static func validatePositiveFinite(_ value: Double, code: String) throws(LabsCompressionBridgeError) {
        guard value.isFinite, value > 0 else {
            throw .invalidMeasurement(code)
        }
    }

    private static func validateNonNegativeFinite(_ value: Double, code: String) throws(LabsCompressionBridgeError) {
        guard value.isFinite, value >= 0 else {
            throw .invalidMeasurement(code)
        }
    }

    private static func comparisonDigest(
        baselineLabel: String,
        variantLabel: String,
        input: LabsCompressionComparisonInput
    ) -> String {
        let canonical = [
            baselineLabel,
            variantLabel,
            String(canonicalBits(input.baselineBitsPerWeight)),
            String(canonicalBits(input.candidateBitsPerWeight)),
            String(input.baselineBytes),
            String(input.candidateBytes),
            String(canonicalBits(input.baselineQualityMetric)),
            String(canonicalBits(input.candidateQualityMetric)),
        ].joined(separator: "\n")
        return CanonicalManifestDigest.sha256Hex(of: Data(canonical.utf8))
    }

    private static func canonicalBits(_ value: Double) -> UInt64 {
        (value == 0 ? 0 : value).bitPattern
    }
}

actor LiveLabsCompressionBridge {
    typealias RawModelState = (modelID: String, generation: UInt64, loaded: Bool)
    typealias ModelStateProvider = @Sendable () async -> RawModelState?

    private typealias ReceiptKey = LiveLabsCompressionBridgeCore.ReceiptKey
    private typealias ReceiptFingerprint = LiveLabsCompressionBridgeCore.ReceiptFingerprint

    private let campaignHost: LiveLabsCampaignHost
    private let distillationHost: any DistillationRunHost
    private let masterPrincipalID: String?
    private let modelStateProvider: ModelStateProvider
    private let maxTrackedReceipts: Int

    private struct KindBucket {
        var entries: [ReceiptKey: ReceiptFingerprint] = [:]
        var order: [ReceiptKey] = []
    }

    private var buckets: [LabsReceiptKind: KindBucket] = [:]
    private var inFlight: Set<ReceiptKey> = []

    init(
        campaignHost: LiveLabsCampaignHost,
        distillationHost: any DistillationRunHost,
        masterPrincipalID: String?,
        modelStateProvider: @escaping ModelStateProvider,
        maxTrackedReceipts: Int = LiveLabsCompressionBridgeCore.maxTrackedReceipts
    ) {
        self.campaignHost = campaignHost
        self.distillationHost = distillationHost
        let trimmed = masterPrincipalID?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.masterPrincipalID = (trimmed?.isEmpty == false) ? trimmed : nil
        self.modelStateProvider = modelStateProvider
        self.maxTrackedReceipts = max(1, maxTrackedReceipts)
    }

    func compressionTrackAvailability(principalID: String) async -> LabsCampaignTrackAvailability {
        guard let owner = LiveLabsCompressionBridgeCore.normalizedPrincipal(principalID, masterPrincipalID: masterPrincipalID) else {
            let reason = principalID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "empty_principal_id"
                : "principal_mismatch"
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: reason)
        }
        guard let pre = await modelStateProvider() else {
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "stale_model_state")
        }
        guard pre.loaded else {
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "model_not_loaded")
        }
        let tracks = await campaignHost.trackAvailability(principalID: owner)
        guard let post = await modelStateProvider() else {
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "stale_model_state")
        }
        guard post.loaded else {
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "model_not_loaded")
        }
        guard post.modelID == pre.modelID, post.generation == pre.generation else {
            return LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "stale_model_state")
        }
        return tracks.first { $0.trackID == .compressionAlchemy }
            ?? LabsCampaignTrackAvailability(trackID: .compressionAlchemy, available: false, unavailableReason: "model_track_host_not_wired")
    }

    func recordCompressionComparison(
        _ input: LabsCompressionComparisonInput,
        principalID: String
    ) async throws(LabsCompressionBridgeError) -> LabsCompressionReceiptOutcome {
        let owner = try requirePrincipal(principalID)
        let validated = try LiveLabsCompressionBridgeCore.validateComparison(input)
        let preModel = try await requireActiveModel(
            expectedModelID: validated.expectedModelID,
            expectedGeneration: validated.expectedModelGeneration
        )
        try await ensureCompressionTrackAvailable(owner: owner)
        let postModel = try await requireActiveModel(
            expectedModelID: preModel.modelID,
            expectedGeneration: preModel.generation
        )
        let key = ReceiptKey(kind: .compressionMeasurement, id: validated.evidenceID)
        let fingerprint = ReceiptFingerprint(
            principalID: owner,
            modelID: postModel.modelID,
            modelGeneration: postModel.generation,
            payloadDigest: validated.payloadDigest
        )
        if let duplicate = try checkExisting(key: key, fingerprint: fingerprint) {
            return duplicate
        }
        inFlight.insert(key)
        defer { inFlight.remove(key) }
        let accepted = await campaignHost.recordCompletedDiagnostic(
            LiveLabsCampaignHost.DiagnosticCompletion(
                evidenceID: validated.evidenceID,
                expectedModelID: postModel.modelID,
                kind: .compressionMeasurement,
                expectedModelGeneration: postModel.generation,
                phase: .succeeded,
                qualityMetricScore: validated.compressionRatio,
                principalID: owner
            )
        )
        guard accepted else { throw .hostRejectedReceipt }
        storeRecorded(key: key, fingerprint: fingerprint)
        return .recorded(
            receiptID: validated.evidenceID,
            kind: .compressionMeasurement,
            qualityMetricScore: validated.compressionRatio
        )
    }

    func recordVerifiedDistillation(
        _ request: LabsDistillationVerificationRequest,
        principalID: String
    ) async throws(LabsCompressionBridgeError) -> LabsCompressionReceiptOutcome {
        let owner = try requirePrincipal(principalID)
        let runID = try LiveLabsCompressionBridgeCore.validateIdentifier(request.runID, code: "invalid_run_id")
        let connectorID = try LiveLabsCompressionBridgeCore.validateIdentifier(request.connectorID, code: "invalid_connector_id")
        let expectedModelID = try LiveLabsCompressionBridgeCore.validateIdentifier(request.expectedModelID, code: "invalid_model_id")
        try LiveLabsCompressionBridgeCore.validateStagedFileURL(request.stagedFileURL)
        let preModel = try await requireActiveModel(
            expectedModelID: expectedModelID,
            expectedGeneration: request.expectedModelGeneration
        )
        try await ensureCompressionTrackAvailable(owner: owner)
        _ = try await requireActiveModel(expectedModelID: preModel.modelID, expectedGeneration: preModel.generation)
        let ack = try await pollDistillation(runID: runID, connectorID: connectorID)
        let postPoll = try await requireActiveModel(expectedModelID: preModel.modelID, expectedGeneration: preModel.generation)
        let validated = try LiveLabsCompressionBridgeCore.validateDistillationAck(ack, expectedRunID: runID)
        let key = ReceiptKey(kind: .trainingJob, id: runID)
        let fingerprint = ReceiptFingerprint(
            principalID: owner,
            modelID: postPoll.modelID,
            modelGeneration: postPoll.generation,
            payloadDigest: validated.sha256
        )
        if let duplicate = try checkExisting(key: key, fingerprint: fingerprint) {
            return duplicate
        }
        inFlight.insert(key)
        defer { inFlight.remove(key) }
        try await verifyDistillationArtifactLoad(stagedFileURL: request.stagedFileURL, sha256: validated.sha256)
        let postVerify = try await requireActiveModel(expectedModelID: preModel.modelID, expectedGeneration: preModel.generation)
        let finalFingerprint = ReceiptFingerprint(
            principalID: owner,
            modelID: postVerify.modelID,
            modelGeneration: postVerify.generation,
            payloadDigest: validated.sha256
        )
        if let existing = buckets[key.kind]?.entries[key] {
            guard existing == finalFingerprint else { throw .receiptConflict }
            return .duplicateNoOp(receiptID: key.id, kind: key.kind)
        }
        let accepted = await campaignHost.recordCompletedTrainingJob(
            LiveLabsCampaignHost.TrainingJobCompletion(
                jobID: runID,
                artifactSHA256: validated.sha256,
                expectedModelID: postVerify.modelID,
                expectedModelGeneration: postVerify.generation,
                phase: .succeeded,
                qualityMetricScore: validated.qualityScore,
                principalID: owner
            )
        )
        guard accepted else { throw .hostRejectedReceipt }
        storeRecorded(key: key, fingerprint: finalFingerprint)
        return .recorded(receiptID: runID, kind: .trainingJob, qualityMetricScore: validated.qualityScore)
    }
}

private extension LiveLabsCompressionBridge {
    func requirePrincipal(_ candidate: String) throws(LabsCompressionBridgeError) -> String {
        guard let owner = LiveLabsCompressionBridgeCore.normalizedPrincipal(candidate, masterPrincipalID: masterPrincipalID) else {
            throw .invalidPrincipal
        }
        return owner
    }

    func requireActiveModel(
        expectedModelID: String,
        expectedGeneration: UInt64
    ) async throws(LabsCompressionBridgeError) -> LiveLabsCompressionBridgeCore.ModelState {
        guard let raw = await modelStateProvider() else {
            throw .staleModelState
        }
        guard raw.loaded else {
            throw .modelNotLoaded
        }
        guard LiveLabsCompressionBridgeCore.isValidModelID(raw.modelID), raw.modelID == expectedModelID else {
            throw .modelMismatch
        }
        guard raw.generation == expectedGeneration else {
            throw .staleModelState
        }
        return LiveLabsCompressionBridgeCore.ModelState(
            modelID: raw.modelID,
            generation: raw.generation,
            loaded: raw.loaded
        )
    }

    func ensureCompressionTrackAvailable(owner: String) async throws(LabsCompressionBridgeError) {
        let tracks = await campaignHost.trackAvailability(principalID: owner)
        guard let track = tracks.first(where: { $0.trackID == .compressionAlchemy }) else {
            throw .hostNotWired
        }
        guard track.available else {
            throw track.unavailableReason == "model_not_loaded" ? .modelNotLoaded : .hostNotWired
        }
    }

    func pollDistillation(
        runID: String,
        connectorID: String
    ) async throws(LabsCompressionBridgeError) -> DistillationProviderAck {
        do throws(DistillationRunError) {
            return try await distillationHost.pollRun(providerRunID: runID, connectorID: connectorID)
        } catch let failure {
            throw .distillationHostError(failure.errorCode)
        }
    }

    func verifyDistillationArtifactLoad(
        stagedFileURL: URL,
        sha256: String
    ) async throws(LabsCompressionBridgeError) {
        let passed: Bool
        do throws(DistillationRunError) {
            passed = try await distillationHost.verifyLocalLoad(stagedFileURL: stagedFileURL, expectedSHA256: sha256)
        } catch let failure {
            throw .distillationHostError(failure.errorCode)
        }
        guard passed else {
            throw .localLoadVerificationFailed
        }
    }

    private func checkExisting(
        key: ReceiptKey,
        fingerprint: ReceiptFingerprint
    ) throws(LabsCompressionBridgeError) -> LabsCompressionReceiptOutcome? {
        if let existing = buckets[key.kind]?.entries[key] {
            guard existing == fingerprint else {
                throw .receiptConflict
            }
            return .duplicateNoOp(receiptID: key.id, kind: key.kind)
        }
        if inFlight.contains(key) {
            throw .receiptConflict
        }
        return nil
    }

    private func storeRecorded(key: ReceiptKey, fingerprint: ReceiptFingerprint) {
        var bucket = buckets[key.kind] ?? KindBucket()
        if bucket.entries[key] == nil {
            bucket.order.append(key)
            if bucket.order.count > maxTrackedReceipts {
                bucket.entries.removeValue(forKey: bucket.order.removeFirst())
            }
        }
        bucket.entries[key] = fingerprint
        buckets[key.kind] = bucket
    }
}
