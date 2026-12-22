import CryptoKit
import Darwin
import Foundation

public struct DistillationProgressSummary: Sendable, Codable, Equatable {
    public var step: Int
    public var totalSteps: Int
    public var loss: Double?
    public var redactedMessage: String?
    public var updatedAtMs: Int64

    public init(
        step: Int = 0,
        totalSteps: Int = 0,
        loss: Double? = nil,
        redactedMessage: String? = nil,
        updatedAtMs: Int64 = 0
    ) {
        self.step = max(0, step)
        self.totalSteps = max(0, totalSteps)
        self.loss = (loss?.isFinite == true) ? loss : nil
        self.redactedMessage = redactedMessage.map { DistillationEndpointRedactor.redactLogText($0, maxBytes: 180) }
        self.updatedAtMs = updatedAtMs
    }
}

public struct DistillationStagedArtifact: Sendable, Codable, Equatable {
    public var relativePath: String
    public var verifiedReceipt: VerifiedStagedCheckpointReceipt
    public var publishConfirmToken: String

    public var byteCount: Int64 { verifiedReceipt.byteCount }
    public var sha256: String { verifiedReceipt.stagedSHA256 }
    public var localLoadVerified: Bool { verifiedReceipt.localLoadPassed }

    public init(
        relativePath: String,
        verifiedReceipt: VerifiedStagedCheckpointReceipt,
        publishConfirmToken: String
    ) {
        self.relativePath = relativePath
        self.verifiedReceipt = verifiedReceipt
        self.publishConfirmToken = publishConfirmToken
    }
}

public struct DistillationRunIdentity: Sendable, Codable, Equatable {
    public var runID: String
    public var providerRunID: String?
    public var requestID: String
    public var launchConfirmDigest: String
    public var connector: DistillationConnectorRef
    public var owner: DistillationRunOwner

    public var connectorID: String { connector.connectorID }
    public var connectorKind: DistillationConnectorKind { connector.connectorKind }

    public init(
        runID: String,
        providerRunID: String?,
        requestID: String,
        launchConfirmDigest: String,
        connector: DistillationConnectorRef,
        owner: DistillationRunOwner
    ) {
        self.runID = runID
        self.providerRunID = providerRunID
        self.requestID = requestID
        self.launchConfirmDigest = launchConfirmDigest
        self.connector = connector
        self.owner = owner
    }
}

public struct DistillationCheckpointState: Sendable, Codable, Equatable {
    public var expectedByteCount: Int64?
    public var expectedSHA256: String?
    public var pullConfirmToken: String?
    public var stagedArtifact: DistillationStagedArtifact?
    public var publishedCheckpointSHA256: String?
    public var priorCheckpointSHA256: String?

    public var hasValidExpectedManifest: Bool {
        guard let bytes = expectedByteCount, bytes > 0,
              let sha = expectedSHA256, DistillationEndpointRedactor.isHexSHA256(sha) else {
            return false
        }
        return true
    }

    public init(
        expectedByteCount: Int64? = nil,
        expectedSHA256: String? = nil,
        pullConfirmToken: String? = nil,
        stagedArtifact: DistillationStagedArtifact? = nil,
        publishedCheckpointSHA256: String? = nil,
        priorCheckpointSHA256: String? = nil
    ) {
        self.expectedByteCount = expectedByteCount
        self.expectedSHA256 = expectedSHA256
        self.pullConfirmToken = pullConfirmToken
        self.stagedArtifact = stagedArtifact
        self.publishedCheckpointSHA256 = publishedCheckpointSHA256
        self.priorCheckpointSHA256 = priorCheckpointSHA256
    }
}

public struct DistillationReceiptMetadata: Sendable, Codable, Equatable {
    public var sequence: UInt64
    public var providerSequence: UInt64?
    public var publicationOrder: UInt64
    public var updatedAtMs: Int64
    public var errorCode: String?

    public init(
        sequence: UInt64 = 1,
        providerSequence: UInt64? = nil,
        publicationOrder: UInt64 = 0,
        updatedAtMs: Int64 = 0,
        errorCode: String? = nil
    ) {
        self.sequence = sequence
        self.providerSequence = providerSequence
        self.publicationOrder = publicationOrder
        self.updatedAtMs = updatedAtMs
        self.errorCode = errorCode
    }
}

public struct DistillationRunReceipt: Sendable, Codable, Equatable {
    public var identity: DistillationRunIdentity
    public var redactedDestination: String
    public var phase: DistillationRunPhase
    public var progress: DistillationProgressSummary
    public var checkpoints: DistillationCheckpointState
    public var metadata: DistillationReceiptMetadata

    public var runID: String { identity.runID }
    public var providerRunID: String? { identity.providerRunID }
    public var requestID: String { identity.requestID }
    public var launchConfirmDigest: String { identity.launchConfirmDigest }
    public var connectorID: String { identity.connectorID }
    public var connectorKind: DistillationConnectorKind { identity.connectorKind }
    public var owner: DistillationRunOwner { identity.owner }
    public var expectedByteCount: Int64? { checkpoints.expectedByteCount }
    public var expectedSHA256: String? { checkpoints.expectedSHA256 }
    public var pullConfirmToken: String? { checkpoints.pullConfirmToken }
    public var stagedArtifact: DistillationStagedArtifact? { checkpoints.stagedArtifact }
    public var publishedCheckpointSHA256: String? { checkpoints.publishedCheckpointSHA256 }
    public var priorCheckpointSHA256: String? { checkpoints.priorCheckpointSHA256 }
    public var sequence: UInt64 { metadata.sequence }
    public var updatedAtMs: Int64 { metadata.updatedAtMs }
    public var errorCode: String? { metadata.errorCode }
    public var needsManifestReconciliation: Bool {
        phase == .completed && !checkpoints.hasValidExpectedManifest
    }
    public var isTerminalForPolling: Bool {
        phase.isTerminal && !needsManifestReconciliation
    }
    public var artifactReadiness: DistillationArtifactReadiness {
        if publishedCheckpointSHA256 != nil { return .published }
        if stagedArtifact != nil { return .staged }
        if phase == .completed && checkpoints.hasValidExpectedManifest { return .readyToPull }
        return .awaitingManifest
    }

    public init(
        identity: DistillationRunIdentity,
        redactedDestination: String,
        phase: DistillationRunPhase,
        progress: DistillationProgressSummary,
        checkpoints: DistillationCheckpointState = DistillationCheckpointState(),
        metadata: DistillationReceiptMetadata = DistillationReceiptMetadata()
    ) {
        self.identity = identity
        self.redactedDestination = DistillationEndpointRedactor.redact(redactedDestination)
        self.phase = phase
        self.progress = progress
        self.checkpoints = checkpoints
        self.metadata = metadata
    }
}

public enum DistillationPullSource: Sendable, Equatable {
    case file(relativePath: String)
    case data(relativePath: String, bytes: Data)
}

public enum DistillationArtifactStager {
    public static let maxArtifactBytes: Int = 64 * 1024 * 1024
    private static let dirFlags = O_RDONLY | O_DIRECTORY | O_NONBLOCK

    public static func validateRelativePath(_ raw: String) throws(DistillationRunError) -> [String] {
        guard !raw.isEmpty, raw.utf8.count <= 255, !raw.contains("\0"), !raw.hasPrefix("/") else {
            throw .pathViolation("invalid_relative_path")
        }
        let parts = raw.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard !parts.isEmpty else { throw .pathViolation("empty_relative_path") }
        for part in parts {
            guard !part.isEmpty, part != ".", part != "..", !part.contains("\\"),
                  part.utf8.allSatisfy({ (33...126).contains($0) && $0 != 58 }) else {
                throw .pathViolation("unsafe_path_component")
            }
        }
        return parts
    }

    public static func verifyLocalFileSHA256(
        relativePath: String,
        in root: URL,
        expectedSHA256: String
    ) throws(DistillationRunError) {
        guard DistillationEndpointRedactor.isHexSHA256(expectedSHA256) else {
            throw .corpusDrift("invalid_expected_corpus_sha256")
        }
        let components = try validateRelativePath(relativePath)
        let data = try readContainedFile(components: components, in: root, maxBytes: maxArtifactBytes)
        let actual = CanonicalManifestDigest.sha256Hex(of: data)
        guard actual == expectedSHA256 else {
            throw .corpusDrift("local_corpus_file_sha256_drift")
        }
    }

    public static func verifyStagedBytes(
        relativePath: String,
        in stagingRoot: URL,
        expectedByteCount: Int64,
        expectedSHA256: String
    ) throws(DistillationRunError) {
        let components = try validateRelativePath(relativePath)
        let data = try readContainedFile(components: components, in: stagingRoot, maxBytes: maxArtifactBytes)
        try verifyPayload(data, expectedByteCount: expectedByteCount, expectedSHA256: expectedSHA256)
    }

    public static func verifyAndStage(
        source: DistillationPullSource,
        in stagingRoot: URL,
        expectedByteCount: Int64,
        expectedSHA256: String,
        isolationPrefix: String? = nil
    ) throws(DistillationRunError) -> (relativePath: String, stagedURL: URL, byteCount: Int64, sha256: String) {
        guard expectedByteCount > 0, expectedByteCount <= Int64(maxArtifactBytes) else {
            throw .integrityMismatch("artifact_byte_count_out_of_bounds")
        }
        guard DistillationEndpointRedactor.isHexSHA256(expectedSHA256) else {
            throw .integrityMismatch("invalid_expected_sha256")
        }
        switch source {
        case .file(let relativePath):
            let components = try validateRelativePath(relativePath)
            let data = try readContainedFile(components: components, in: stagingRoot, maxBytes: maxArtifactBytes)
            try verifyPayload(data, expectedByteCount: expectedByteCount, expectedSHA256: expectedSHA256)
            if let isolationPrefix {
                return try stageVerifiedBytes(
                    data,
                    relativePath: "\(isolationPrefix)/\(relativePath)",
                    in: stagingRoot,
                    expectedByteCount: expectedByteCount,
                    expectedSHA256: expectedSHA256
                )
            }
            return (relativePath, append(components, to: stagingRoot), Int64(data.count), expectedSHA256)
        case .data(let relativePath, let bytes):
            let targetRelative = isolationPrefix.map { "\($0)/\(relativePath)" } ?? relativePath
            try verifyPayload(bytes, expectedByteCount: expectedByteCount, expectedSHA256: expectedSHA256)
            return try stageVerifiedBytes(
                bytes,
                relativePath: targetRelative,
                in: stagingRoot,
                expectedByteCount: expectedByteCount,
                expectedSHA256: expectedSHA256
            )
        }
    }

    public static func cleanupStagedFile(relativePath: String, in stagingRoot: URL) {
        guard let components = try? validateRelativePath(relativePath),
              let rootFD = try? openRootDirectory(stagingRoot) else { return }
        var current = rootFD
        for index in 0..<(components.count - 1) {
            guard let next = try? PosixIO.openAt(directory: current, name: components[index], flags: dirFlags) else {
                return
            }
            current = next
        }
        if let leaf = components.last {
            _ = Darwin.unlinkat(current.rawValue, leaf, 0)
        }
    }
}

private extension DistillationArtifactStager {
    static func stageVerifiedBytes(
        _ bytes: Data,
        relativePath: String,
        in stagingRoot: URL,
        expectedByteCount: Int64,
        expectedSHA256: String
    ) throws(DistillationRunError) -> (relativePath: String, stagedURL: URL, byteCount: Int64, sha256: String) {
        let components = try validateRelativePath(relativePath)
        try writeContainedFile(bytes, components: components, in: stagingRoot)
        let verified = try readContainedFile(components: components, in: stagingRoot, maxBytes: maxArtifactBytes)
        try verifyPayload(verified, expectedByteCount: expectedByteCount, expectedSHA256: expectedSHA256)
        return (relativePath, append(components, to: stagingRoot), Int64(verified.count), expectedSHA256)
    }

    static func verifyPayload(
        _ data: Data,
        expectedByteCount: Int64,
        expectedSHA256: String
    ) throws(DistillationRunError) {
        guard Int64(data.count) == expectedByteCount else {
            throw .integrityMismatch("byte_count_mismatch")
        }
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        guard actualSHA == expectedSHA256 else {
            throw .integrityMismatch("sha256_mismatch")
        }
    }

    static func openRootDirectory(_ root: URL) throws(DistillationRunError) -> PosixFileDescriptor {
        let fd = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else {
            throw .pathViolation("staging_root_unavailable_or_symlink")
        }
        return PosixFileDescriptor(rawValue: fd)
    }

    static func readContainedFile(
        components: [String],
        in stagingRoot: URL,
        maxBytes: Int
    ) throws(DistillationRunError) -> Data {
        var dir = try openRootDirectory(stagingRoot)
        for index in 0..<(components.count - 1) {
            do {
                dir = try PosixIO.openAt(directory: dir, name: components[index], flags: dirFlags)
            } catch {
                throw .pathViolation("symlink_or_missing_parent_directory")
            }
        }
        guard let leaf = components.last else { throw .pathViolation("missing_leaf_name") }
        let fileFD: PosixFileDescriptor
        do {
            fileFD = try PosixIO.openAt(directory: dir, name: leaf, flags: O_RDONLY | O_NONBLOCK)
        } catch {
            throw .pathViolation("symlink_or_unreadable_artifact")
        }
        let info: Darwin.stat
        do {
            info = try fileFD.stat()
        } catch {
            throw .integrityMismatch("artifact_stat_failed")
        }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw .pathViolation("artifact_must_be_regular_file")
        }
        do {
            return try fileFD.readAll(maxBytes: maxBytes, path: leaf)
        } catch {
            throw .integrityMismatch("artifact_read_failed")
        }
    }

    static func writeContainedFile(
        _ bytes: Data,
        components: [String],
        in stagingRoot: URL
    ) throws(DistillationRunError) {
        var dir = try openRootDirectory(stagingRoot)
        for index in 0..<(components.count - 1) {
            let segment = components[index]
            if Darwin.mkdirat(dir.rawValue, segment, 0o700) != 0, errno != EEXIST {
                throw .pathViolation("cannot_create_staging_subdir")
            }
            do {
                dir = try PosixIO.openAt(directory: dir, name: segment, flags: dirFlags)
            } catch {
                throw .pathViolation("symlink_in_staging_subdir")
            }
        }
        guard let leaf = components.last else { throw .pathViolation("missing_leaf_name") }
        let tempName = ".distill-\(UUID().uuidString)"
        let tempFD: PosixFileDescriptor
        do {
            tempFD = try PosixIO.openAt(
                directory: dir,
                name: tempName,
                flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK,
                mode: 0o600
            )
        } catch {
            throw .pathViolation("cannot_create_staging_file")
        }
        do {
            try tempFD.writeAll(bytes, path: tempName)
        } catch {
            tempFD.close()
            _ = Darwin.unlinkat(dir.rawValue, tempName, 0)
            throw .integrityMismatch("staging_write_failed")
        }
        guard Darwin.fsync(tempFD.rawValue) == 0 else {
            tempFD.close()
            _ = Darwin.unlinkat(dir.rawValue, tempName, 0)
            throw .integrityMismatch("staging_fsync_failed")
        }
        tempFD.close()
        guard Darwin.linkat(dir.rawValue, tempName, dir.rawValue, leaf, 0) == 0 else {
            _ = Darwin.unlinkat(dir.rawValue, tempName, 0)
            throw .conflict("staging_target_already_exists")
        }
        _ = Darwin.unlinkat(dir.rawValue, tempName, 0)
        _ = Darwin.fsync(dir.rawValue)
    }

    static func append(_ components: [String], to root: URL) -> URL {
        var url = root
        for part in components {
            url = url.appending(component: part)
        }
        return url
    }
}

private struct SealedDistillationReceipt: Codable, Sendable {
    let version: Int
    let payload: Data
    let macHex: String
}

public struct DistillationReceiptStore: Sendable {
    public let directory: URL
    private let explicitAuthKey: Data?
    private static let keyFileName = ".receipt-store.key"
    private static let keyByteCount = 32
    private static let currentEnvelopeVersion = 1

    public init(directory: URL, authKey: Data? = nil) {
        self.directory = directory
        self.explicitAuthKey = authKey
    }

    public static func generateAuthKey() -> Data {
        SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
    }

    public func save(_ receipt: DistillationRunReceipt) throws(DistillationRunError) {
        guard DistillationLaunchRequest.isValidRequestID(receipt.runID) else {
            throw .invalidRequest("invalid_receipt_run_id")
        }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let key = try loadOrCreateKey()
            let payload = try CanonicalManifestDigest.canonicalJSONData(receipt)
            let mac = HMAC<SHA256>.authenticationCode(for: payload, using: key)
            let macHex = mac.map { String(format: "%02x", $0) }.joined()
            let envelope = SealedDistillationReceipt(
                version: Self.currentEnvelopeVersion,
                payload: payload,
                macHex: macHex
            )
            let data = try CanonicalManifestDigest.canonicalJSONData(envelope)
            let fileURL = directory.appending(component: "\(receipt.runID).json")
            try PosixIO.writeAtomic(data: data, to: fileURL, mode: 0o600)
        } catch {
            throw .conflict("receipt_persist_failed")
        }
    }

    public func load(runID: String) -> DistillationRunReceipt? {
        guard DistillationLaunchRequest.isValidRequestID(runID),
              let key = loadExistingKey() else {
            return nil
        }
        let fileURL = directory.appending(component: "\(runID).json")
        guard let data = try? PosixIO.readRegularFile(path: fileURL.path, maxBytes: 256 * 1024),
              let envelope = try? JSONDecoder().decode(SealedDistillationReceipt.self, from: data),
              envelope.version == Self.currentEnvelopeVersion,
              let macBytes = Self.decodeHex(envelope.macHex),
              macBytes.count == Self.keyByteCount,
              HMAC<SHA256>.isValidAuthenticationCode(macBytes, authenticating: envelope.payload, using: key),
              let receipt = try? JSONDecoder().decode(DistillationRunReceipt.self, from: envelope.payload),
              receipt.runID == runID,
              (try? receipt.owner.validate()) != nil else {
            return nil
        }
        return receipt
    }

    public func loadAll() -> [DistillationRunReceipt] {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return []
        }
        var receipts: [DistillationRunReceipt] = []
        for name in names.sorted() where name.hasSuffix(".json") {
            let runID = String(name.dropLast(5))
            if let receipt = load(runID: runID) {
                receipts.append(receipt)
            }
        }
        return receipts
    }

    private func loadExistingKey() -> SymmetricKey? {
        if let explicitAuthKey {
            guard explicitAuthKey.count == Self.keyByteCount else { return nil }
            return SymmetricKey(data: explicitAuthKey)
        }
        let keyURL = directory.appending(component: Self.keyFileName)
        guard let keyData = try? PosixIO.readRegularFile(path: keyURL.path, maxBytes: 64),
              keyData.count == Self.keyByteCount else {
            return nil
        }
        return SymmetricKey(data: keyData)
    }

    private func loadOrCreateKey() throws -> SymmetricKey {
        if let existing = loadExistingKey() {
            return existing
        }
        if explicitAuthKey != nil {
            throw DistillationRunError.conflict("receipt_persist_failed")
        }
        let generated = Self.generateAuthKey()
        let keyURL = directory.appending(component: Self.keyFileName)
        try PosixIO.writeAtomic(data: generated, to: keyURL, mode: 0o600)
        return SymmetricKey(data: generated)
    }

    private static func decodeHex(_ hex: String) -> Data? {
        let bytes = Array(hex.utf8)
        guard bytes.count.isMultiple(of: 2) else { return nil }
        var out = Data()
        out.reserveCapacity(bytes.count / 2)
        var index = 0
        while index < bytes.count {
            guard let hi = hexValue(bytes[index]),
                  let lo = hexValue(bytes[index + 1]) else {
                return nil
            }
            out.append((hi << 4) | lo)
            index += 2
        }
        return out
    }

    private static func hexValue(_ byte: UInt8) -> UInt8? {
        switch byte {
        case 48...57: byte - 48
        case 65...70: byte - 55
        case 97...102: byte - 87
        default: nil
        }
    }
}
