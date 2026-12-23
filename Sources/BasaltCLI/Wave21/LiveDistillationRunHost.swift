import BasaltCore
import Darwin
import Foundation

private enum LocalDistillIO {
    static let maxCorpusBytes = DistillationArtifactStager.maxArtifactBytes

    static func corpusRelativePath(for mixID: String) throws(DistillationRunError) -> String {
        guard !mixID.isEmpty, !mixID.hasPrefix("."), !mixID.contains("/"), !mixID.contains("\\"),
              !mixID.contains(".."), !mixID.contains(":"), !mixID.contains("\0") else {
            throw .pathViolation("invalid_corpus_reference")
        }
        let candidate = mixID.hasSuffix(".jsonl") ? mixID : "\(mixID).jsonl"
        let parts = try DistillationArtifactStager.validateRelativePath(candidate)
        guard parts.count == 1 else { throw .pathViolation("invalid_corpus_reference") }
        return parts[0]
    }

    static func readContainedCorpusByteCount(
        mixID: String,
        in root: URL,
        expectedSHA256: String?,
        validateJSONL: Bool
    ) throws(DistillationRunError) -> Int {
        let filename = try corpusRelativePath(for: mixID)
        let dirFD = try openRootDirectory(root, errorReason: "corpus_root_unavailable_or_symlink")
        let data = try readRegularFileAt(directory: dirFD, name: filename, maxBytes: maxCorpusBytes)
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        if let expectedSHA256, actualSHA != expectedSHA256 {
            throw .corpusDrift("local_corpus_file_sha256_drift")
        }
        if validateJSONL {
            try validateJSONLRows(data)
        }
        return data.count
    }

    private static func openRootDirectory(_ root: URL, errorReason: String) throws(DistillationRunError) -> PosixFileDescriptor {
        guard root.isFileURL, !root.path.utf8.contains(0), !root.pathComponents.contains("..") else {
            throw .pathViolation(errorReason)
        }
        let fd = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { throw .pathViolation(errorReason) }
        return PosixFileDescriptor(rawValue: fd)
    }

    private static func readRegularFileAt(
        directory: borrowing PosixFileDescriptor,
        name: String,
        maxBytes: Int
    ) throws(DistillationRunError) -> Data {
        let fileFD: PosixFileDescriptor
        do {
            fileFD = try PosixIO.openAt(directory: directory, name: name, flags: O_RDONLY | O_NONBLOCK)
        } catch {
            throw .pathViolation("symlink_or_unreadable_file")
        }
        let info: Darwin.stat
        do { info = try fileFD.stat() } catch { throw .integrityMismatch("file_stat_failed") }
        guard (info.st_mode & S_IFMT) == S_IFREG else { throw .pathViolation("file_must_be_regular") }
        guard info.st_nlink == 1 else { throw .pathViolation("file_hardlink_rejected") }
        guard info.st_size >= 0, info.st_size <= Int64(maxBytes) else { throw .integrityMismatch("file_exceeds_size_limit") }
        do { return try fileFD.readAll(maxBytes: maxBytes, path: name) } catch { throw .integrityMismatch("file_read_failed") }
    }

    private static func validateJSONLRows(_ data: Data) throws(DistillationRunError) {
        guard !data.isEmpty else { throw .corpusDrift("corpus_empty") }
        guard String(data: data, encoding: .utf8) != nil else { throw .corpusDrift("corpus_not_valid_utf8") }
        var rowCount = 0
        for rawLine in data.split(separator: 0x0A, omittingEmptySubsequences: true) {
            let trimmed = rawLine.drop(while: { $0 == 0x20 || $0 == 0x09 || $0 == 0x0D })
            guard !trimmed.isEmpty else { continue }
            guard let object = try? JSONSerialization.jsonObject(with: Data(trimmed)), object is [String: Any] else {
                throw .corpusDrift("invalid_corpus_jsonl")
            }
            rowCount += 1
        }
        guard rowCount > 0 else { throw .corpusDrift("corpus_empty") }
    }
}

struct LiveDistillationRunHost: DistillationRunHost {
    static let localConnectorID = "local-studio"
    static let trainerUnavailableReason = "distillation_trainer_not_wired"

    private let orchestrator: any ModelOrchestrating
    private let corporaRoot: URL

    init(
        orchestrator: any ModelOrchestrating,
        corporaRoot: URL = FileManager.default.homeDirectoryForCurrentUser.appending(component: ".basalt/corpora")
    ) {
        self.orchestrator = orchestrator
        self.corporaRoot = corporaRoot
    }

    func connectorStatuses() async -> [DistillationConnectorStatus] {
        [
            DistillationConnectorStatus(
                connectorID: Self.localConnectorID,
                kind: .local,
                available: false,
                unavailableReason: Self.trainerUnavailableReason,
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

    func validateCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        try requireLocalSpec(spec)
        _ = try LocalDistillIO.corpusRelativePath(for: spec.corpusMixID)
        try spec.validate()
        let plan = DistillationExecutionStep.defaultPlan(for: .local)
        guard await orchestrator.isLoaded else {
            return DistillationHostCompatibility(
                compatible: false,
                reason: "model_not_loaded",
                tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
                estimatedTransferBytes: 0,
                executionSteps: plan
            )
        }
        let byteCount = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: nil,
            validateJSONL: false
        )
        return DistillationHostCompatibility(
            compatible: false,
            reason: Self.trainerUnavailableReason,
            tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
            estimatedTransferBytes: Int64(byteCount),
            executionSteps: plan
        )
    }

    func verifyCorpusIntegrity(for spec: DistillationRunSpec) async throws(DistillationRunError) {
        try requireLocalSpec(spec)
        _ = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: spec.localCorpusContentSHA256,
            validateJSONL: true
        )
    }

    func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        _ = request
        _ = preview
        throw .hostUnavailable
    }

    func pollRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        _ = providerRunID
        _ = connectorID
        throw .hostUnavailable
    }

    func cancelRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        _ = providerRunID
        _ = connectorID
        throw .hostUnavailable
    }

    func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource {
        _ = providerRunID
        _ = connectorID
        _ = stagingRoot
        throw .hostUnavailable
    }

    func verifyLocalLoad(stagedFileURL: URL, expectedSHA256: String) async throws(DistillationRunError) -> Bool {
        _ = stagedFileURL
        _ = expectedSHA256
        return false
    }

    private func requireLocalSpec(_ spec: DistillationRunSpec) throws(DistillationRunError) {
        guard spec.connectorKind == .local, spec.connectorID == Self.localConnectorID else {
            throw .hostUnavailable
        }
    }
}
