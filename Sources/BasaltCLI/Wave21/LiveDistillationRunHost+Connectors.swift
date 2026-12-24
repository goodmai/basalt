import BasaltCore
import Darwin
import Foundation

struct LocalDistillationRunResult: Sendable, Equatable {
    let artifactFileURL: URL
    let artifactFileName: String?
    let finalLoss: Double?
    let stepsCompleted: Int
    let totalSteps: Int
    let message: String?

    init(
        artifactFileURL: URL,
        artifactFileName: String? = nil,
        finalLoss: Double? = nil,
        stepsCompleted: Int,
        totalSteps: Int,
        message: String? = nil
    ) {
        self.artifactFileURL = artifactFileURL
        self.artifactFileName = artifactFileName
        self.finalLoss = finalLoss
        self.stepsCompleted = stepsCompleted
        self.totalSteps = totalSteps
        self.message = message
    }
}

typealias LocalDistillationProgressHandler = @Sendable (DistillationProgressSummary) async -> Void

typealias LocalDistillationExecutor = @Sendable (
    DistillationLaunchRequest,
    DistillationValidationPreview,
    @escaping LocalDistillationProgressHandler
) async throws(DistillationRunError) -> LocalDistillationRunResult

typealias RemoteConnectorProbe = @Sendable (DistillationConnectorKind, URL) async -> Bool

struct DistillationCheckpointManifest: Sendable, Codable, Equatable {
    static let expectedFormat = "basalt-distill-manifest-v1"
    static let expectedVersion = 1

    let version: Int
    let format: String
    let runID: String
    let weightsSHA256: String
    let byteCount: Int64
    let stepsCompleted: Int
    let totalSteps: Int

    var isValid: Bool {
        version == Self.expectedVersion
            && format == Self.expectedFormat
            && DistillationLaunchRequest.isValidRequestID(runID)
            && DistillationEndpointRedactor.isHexSHA256(weightsSHA256)
            && byteCount > 0
            && totalSteps >= 1
            && stepsCompleted >= 1
            && stepsCompleted <= totalSteps
    }
}

enum LocalDistillIO {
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

    static func safeArtifactLeafName(_ raw: String) throws(DistillationRunError) -> String {
        let parts = try DistillationArtifactStager.validateRelativePath(raw)
        guard parts.count == 1 else { throw .pathViolation("invalid_artifact_filename") }
        return parts[0]
    }

    static func readContainedCorpus(
        mixID: String,
        in root: URL,
        expectedSHA256: String?,
        validateJSONL: Bool
    ) throws(DistillationRunError) -> (data: Data, sha256: String) {
        let filename = try corpusRelativePath(for: mixID)
        let data = try readContainedFile(
            relativePath: filename,
            in: root,
            maxBytes: maxCorpusBytes,
            rootErrorReason: "corpus_root_unavailable_or_symlink"
        )
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        if let expectedSHA256, actualSHA != expectedSHA256 {
            throw .corpusDrift("local_corpus_file_sha256_drift")
        }
        if validateJSONL {
            try validateJSONLRows(data)
        }
        return (data, actualSHA)
    }

    static func readContainedCorpusByteCount(
        mixID: String,
        in root: URL,
        expectedSHA256: String?,
        validateJSONL: Bool
    ) throws(DistillationRunError) -> Int {
        try readContainedCorpus(
            mixID: mixID,
            in: root,
            expectedSHA256: expectedSHA256,
            validateJSONL: validateJSONL
        ).data.count
    }

    static func readRegularFileNoFollow(at url: URL, maxBytes: Int) throws(DistillationRunError) -> Data {
        guard url.isFileURL, !url.path.utf8.contains(0), !url.pathComponents.contains("..") else {
            throw .pathViolation("invalid_file_url")
        }
        let parent = url.deletingLastPathComponent()
        let leaf = url.lastPathComponent
        guard !leaf.isEmpty, leaf != ".", leaf != ".." else {
            throw .pathViolation("invalid_file_url")
        }
        return try readContainedFile(
            relativePath: leaf,
            in: parent,
            maxBytes: maxBytes,
            rootErrorReason: "parent_directory_unavailable_or_symlink"
        )
    }

    static func readContainedFile(
        relativePath: String,
        in root: URL,
        maxBytes: Int,
        rootErrorReason: String
    ) throws(DistillationRunError) -> Data {
        let components = try DistillationArtifactStager.validateRelativePath(relativePath)
        var dirFD = try openRootDirectory(root, errorReason: rootErrorReason)
        for index in 0 ..< (components.count - 1) {
            do {
                dirFD = try PosixIO.openAt(
                    directory: dirFD,
                    name: components[index],
                    flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK
                )
            } catch {
                throw .pathViolation("symlink_or_missing_parent_directory")
            }
        }
        guard let leaf = components.last else { throw .pathViolation("missing_leaf_name") }
        return try readRegularFileAt(directory: dirFD, name: leaf, maxBytes: maxBytes)
    }

    static func verifyPayloadFormat(data: Data, fileExtension: String, expectedRunID: String? = nil) -> Bool {
        guard !data.isEmpty else { return false }
        switch fileExtension.lowercased() {
        case "safetensors":
            return isValidSafetensors(data)
        case "json":
            guard let manifest = try? JSONDecoder().decode(DistillationCheckpointManifest.self, from: data) else {
                return false
            }
            if let expectedRunID, manifest.runID != expectedRunID {
                return false
            }
            return manifest.isValid
        default:
            return false
        }
    }

    private static func isValidSafetensors(_ data: Data) -> Bool {
        guard data.count >= 8 else { return false }
        let prefix = Data(data.prefix(8))
        guard let headerLength = ModelInspector.safetensorsHeaderLength(prefix, fileSize: Int64(data.count)),
              data.count >= 8 + headerLength else {
            return false
        }
        let headerData = Data(data.dropFirst(8).prefix(headerLength))
        if case .success = ModelInspector.parseSafetensorsHeader(headerData, fileSize: Int64(data.count)) {
            return true
        }
        return false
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

    private static func exceedsJSONDepth(_ data: ArraySlice<UInt8>, maxDepth: Int = 32) -> Bool {
        var depth = 0
        var inString = false
        var escaped = false
        for byte in data {
            if inString {
                if escaped { escaped = false }
                else if byte == 0x5C { escaped = true }
                else if byte == 0x22 { inString = false }
                continue
            }
            if byte == 0x22 { inString = true }
            else if byte == 0x7B || byte == 0x5B {
                depth += 1
                if depth > maxDepth { return true }
            } else if byte == 0x7D || byte == 0x5D {
                depth = max(0, depth - 1)
            }
        }
        return false
    }

    private static func validateJSONLRows(_ data: Data) throws(DistillationRunError) {
        guard !data.isEmpty else { throw .corpusDrift("corpus_empty") }
        guard String(data: data, encoding: .utf8) != nil else { throw .corpusDrift("corpus_not_valid_utf8") }
        var rowCount = 0
        for rawLine in data.split(separator: 0x0A, omittingEmptySubsequences: true) {
            let trimmed = rawLine.drop(while: { $0 == 0x20 || $0 == 0x09 || $0 == 0x0D })
            guard !trimmed.isEmpty else { continue }
            guard !exceedsJSONDepth(Array(trimmed)[...]) else {
                throw .corpusDrift("invalid_corpus_jsonl")
            }
            guard let object = try? JSONSerialization.jsonObject(with: Data(trimmed)), object is [String: Any] else {
                throw .corpusDrift("invalid_corpus_jsonl")
            }
            rowCount += 1
        }
        guard rowCount > 0 else { throw .corpusDrift("corpus_empty") }
    }
}

struct DistillationConnectorsFile: Sendable, Codable, Equatable {
    var colab: ColabHandoffConfig?
    var diloco: DiLoCoHandoffConfig?
}

struct ColabHandoffConfig: Sendable, Codable, Equatable {
    var enabled: Bool
    var endpointURL: String
    var allowedHosts: [String]
    var allowInsecureLoopbackHTTP: Bool?
    var hmacSecretEnvName: String?
    var trainerConfigPath: String
    var telemetrySpoolPath: String?
}

struct DiLoCoHandoffConfig: Sendable, Codable, Equatable {
    var enabled: Bool
    var endpointURL: String
    var allowedHosts: [String]
    var allowInsecureLoopbackHTTP: Bool?
    var hmacSecretEnvName: String?
    var peerManifestPath: String
}

struct ColabTrainerContract: Sendable, Codable, Equatable {
    struct Transport: Sendable, Codable, Equatable {
        var endpointURL: String?
        var allowedHosts: [String]
        var hmacSecretEnvName: String
        var allowInsecureLoopbackHTTP: Bool?
    }

    struct Paths: Sendable, Codable, Equatable {
        var checkpointDirectory: String
        var spoolPath: String
    }

    var runID: String
    var mode: String
    var totalSteps: Int
    var checkpointInterval: Int
    var telemetryInterval: Int
    var learningRate: Double
    var batchSize: Int
    var seqLength: Int
    var transport: Transport
    var paths: Paths
}

struct DiLoCoPeerManifest: Sendable, Codable, Equatable {
    struct Peer: Sendable, Codable, Equatable {
        var peerID: String
        var endpointURL: String
        var weight: Double?
    }

    var version: Int
    var innerSteps: Int
    var peers: [Peer]
}

struct ResolvedRemoteConnector: Sendable, Equatable {
    let connectorID: String
    let kind: DistillationConnectorKind
    let endpointURL: URL
    let redactedEndpoint: String
    let allowedHosts: Set<String>
    let allowInsecureLoopbackHTTP: Bool
}

enum RemoteEndpointValidator {
    private static let allowedColabPrefix = "/content/swift_trainer/"
    private static let allowedTrainerModes: Set<String> = ["train", "finetune", "telemetry", "bench"]

    static func validateEndpoint(
        _ raw: String,
        allowedHosts: [String],
        allowLoopbackHTTP: Bool
    ) -> (url: URL, redacted: String, hosts: Set<String>)? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedHosts = normalizeAllowedHosts(allowedHosts)
        guard !trimmed.isEmpty, !normalizedHosts.isEmpty,
              !trimmed.contains(where: \.isWhitespace),
              !trimmed.contains("?"), !trimmed.contains("#"), !trimmed.contains("\\"),
              !DistillationEndpointRedactor.containsSecretOrLocalPath(trimmed),
              let components = URLComponents(string: trimmed),
              hasCleanURLAuthority(components, raw: trimmed),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.lowercased(),
              normalizedHosts.contains(host),
              hasCleanPath(components.percentEncodedPath),
              let url = components.url else {
            return nil
        }
        guard scheme == "https" || (scheme == "http" && allowLoopbackHTTP && isLoopbackHost(host)) else {
            return nil
        }
        let redacted = DistillationEndpointRedactor.redact(trimmed)
        guard redacted.hasPrefix("https://") || redacted.hasPrefix("http://") else {
            return nil
        }
        return (url, redacted, normalizedHosts)
    }

    static func normalizeRelativePath(_ raw: String) -> String? {
        guard !raw.isEmpty, !raw.contains("\0"), !raw.contains("\\"), !raw.contains(where: \.isWhitespace) else {
            return nil
        }
        let stripped = raw.hasPrefix("./") ? String(raw.dropFirst(2)) : raw
        guard (try? DistillationArtifactStager.validateRelativePath(stripped)) != nil else {
            return nil
        }
        return stripped
    }

    static func isSafeTrainerPath(_ raw: String) -> Bool {
        if raw.hasPrefix(allowedColabPrefix) {
            let suffix = String(raw.dropFirst(allowedColabPrefix.count))
            return normalizeRelativePath(suffix) != nil
        }
        return normalizeRelativePath(raw) != nil
    }

    static func isValidEnvName(_ name: String) -> Bool {
        let bytes = Array(name.utf8)
        guard (1 ... 64).contains(bytes.count),
              !BenchmarkSecretGuard.looksLikeSecret(name),
              !DistillationEndpointRedactor.containsSecretOrLocalPath(name) else {
            return false
        }
        let first = bytes[0]
        guard isASCIILetter(first) || first == 95 else { return false }
        return bytes.allSatisfy { isASCIILetter($0) || (48 ... 57).contains($0) || $0 == 95 }
    }

    static func isValidColabTrainer(_ trainer: ColabTrainerContract) -> Bool {
        guard !trainer.runID.isEmpty, trainer.runID.utf8.count <= 96,
              allowedTrainerModes.contains(trainer.mode),
              trainer.runID.utf8.allSatisfy({ isASCIILetter($0) || (48 ... 57).contains($0) || $0 == 45 || $0 == 95 }),
              (1 ... 10_000_000).contains(trainer.totalSteps),
              (1 ... trainer.totalSteps).contains(trainer.checkpointInterval),
              (1 ... trainer.totalSteps).contains(trainer.telemetryInterval),
              trainer.learningRate.isFinite, trainer.learningRate > 0, trainer.learningRate <= 1,
              (1 ... 4_096).contains(trainer.batchSize), (1 ... 1_048_576).contains(trainer.seqLength),
              isValidEnvName(trainer.transport.hmacSecretEnvName),
              isSafeTrainerPath(trainer.paths.checkpointDirectory),
              isSafeTrainerPath(trainer.paths.spoolPath),
              !normalizeAllowedHosts(trainer.transport.allowedHosts).isEmpty else {
            return false
        }
        if let endpoint = trainer.transport.endpointURL {
            return validateEndpoint(
                endpoint,
                allowedHosts: trainer.transport.allowedHosts,
                allowLoopbackHTTP: trainer.transport.allowInsecureLoopbackHTTP ?? false
            ) != nil
        }
        return true
    }

    static func isLoopbackHost(_ host: String) -> Bool {
        host == "127.0.0.1" || host == "localhost" || host == "::1"
    }

    private static func normalizeAllowedHosts(_ hosts: [String]) -> Set<String> {
        var result: Set<String> = []
        for raw in hosts {
            let host = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !host.isEmpty, host.utf8.count <= 253,
                  host.utf8.allSatisfy({ isASCIILetter($0) || (48 ... 57).contains($0) || $0 == 45 || $0 == 46 || $0 == 58 }) else {
                return []
            }
            result.insert(host)
        }
        return result
    }

    private static func hasCleanURLAuthority(_ c: URLComponents, raw: String) -> Bool {
        guard let schemeEnd = raw.range(of: "://")?.upperBound else { return false }
        let authority = raw[schemeEnd...].prefix { $0 != "/" }
        return !authority.contains("@")
            && c.user == nil && c.password == nil
            && c.percentEncodedUser == nil && c.percentEncodedPassword == nil
            && c.query == nil && c.percentEncodedQuery == nil
            && c.fragment == nil && c.percentEncodedFragment == nil
    }

    private static func hasCleanPath(_ percentEncodedPath: String) -> Bool {
        guard let decoded = percentEncodedPath.removingPercentEncoding else { return false }
        let rawParts = percentEncodedPath.split(separator: "/", omittingEmptySubsequences: true)
        let decodedParts = decoded.split(separator: "/", omittingEmptySubsequences: true)
        return !rawParts.contains("..") && !decodedParts.contains("..") && !decoded.contains("\\")
    }

    private static func isASCIILetter(_ byte: UInt8) -> Bool {
        (65 ... 90).contains(byte) || (97 ... 122).contains(byte)
    }
}

enum RemoteConnectorLoader {
    static let maxConfigBytes = 256 * 1024
    static let colabConnectorID = "colab-handoff"
    static let dilocoConnectorID = "diloco-handoff"
    static let remoteUnavailableReason = "remote_connector_unavailable"

    static func defaultConfigURL(corporaRoot: URL) -> URL {
        corporaRoot.deletingLastPathComponent().appending(component: "distillation_connectors.json")
    }

    static func load(from configURL: URL) -> [DistillationConnectorKind: ResolvedRemoteConnector] {
        guard let data = try? LocalDistillIO.readRegularFileNoFollow(at: configURL, maxBytes: maxConfigBytes),
              let file = try? JSONDecoder().decode(DistillationConnectorsFile.self, from: data) else {
            return [:]
        }
        let baseDir = configURL.deletingLastPathComponent()
        var resolved: [DistillationConnectorKind: ResolvedRemoteConnector] = [:]
        if let colab = file.colab, let entry = resolveColab(colab, baseDir: baseDir) {
            resolved[.colab] = entry
        }
        if let diloco = file.diloco, let entry = resolveDiLoCo(diloco, baseDir: baseDir) {
            resolved[.diloco] = entry
        }
        return resolved
    }

    static func liveProbe(kind: DistillationConnectorKind, url: URL) async -> Bool {
        _ = kind
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 2.0
        config.timeoutIntervalForResource = 2.0
        config.httpMaximumConnectionsPerHost = 1
        config.waitsForConnectivity = false
        let session = URLSession(configuration: config, delegate: NoRedirects(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        request.timeoutInterval = 2.0
        do {
            let (_, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else { return false }
            return (200 ... 299).contains(http.statusCode)
        } catch {
            return false
        }
    }

    private static func resolveColab(_ config: ColabHandoffConfig, baseDir: URL) -> ResolvedRemoteConnector? {
        guard config.enabled,
              let endpoint = RemoteEndpointValidator.validateEndpoint(
                  config.endpointURL,
                  allowedHosts: config.allowedHosts,
                  allowLoopbackHTTP: config.allowInsecureLoopbackHTTP ?? false
              ),
              let trainerPath = RemoteEndpointValidator.normalizeRelativePath(config.trainerConfigPath) else {
            return nil
        }
        if let envName = config.hmacSecretEnvName, !RemoteEndpointValidator.isValidEnvName(envName) {
            return nil
        }
        if let spool = config.telemetrySpoolPath, RemoteEndpointValidator.normalizeRelativePath(spool) == nil {
            return nil
        }
        guard let data = try? LocalDistillIO.readContainedFile(
                  relativePath: trainerPath,
                  in: baseDir,
                  maxBytes: maxConfigBytes,
                  rootErrorReason: "config_dir_unavailable"
              ),
              let trainer = try? JSONDecoder().decode(ColabTrainerContract.self, from: data),
              RemoteEndpointValidator.isValidColabTrainer(trainer) else {
            return nil
        }
        if let trainerEndpoint = trainer.transport.endpointURL,
           trainerEndpoint != config.endpointURL {
            return nil
        }
        let cfgHosts = Set(config.allowedHosts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
        let trHosts = Set(trainer.transport.allowedHosts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
        guard trHosts.isSubset(of: cfgHosts) else { return nil }
        return ResolvedRemoteConnector(
            connectorID: colabConnectorID,
            kind: .colab,
            endpointURL: endpoint.url,
            redactedEndpoint: endpoint.redacted,
            allowedHosts: endpoint.hosts,
            allowInsecureLoopbackHTTP: config.allowInsecureLoopbackHTTP ?? false
        )
    }

    private static func resolveDiLoCo(_ config: DiLoCoHandoffConfig, baseDir: URL) -> ResolvedRemoteConnector? {
        let allowLoopback = config.allowInsecureLoopbackHTTP ?? false
        guard config.enabled,
              let endpoint = RemoteEndpointValidator.validateEndpoint(
                  config.endpointURL,
                  allowedHosts: config.allowedHosts,
                  allowLoopbackHTTP: allowLoopback
              ),
              let manifestPath = RemoteEndpointValidator.normalizeRelativePath(config.peerManifestPath) else {
            return nil
        }
        if let envName = config.hmacSecretEnvName, !RemoteEndpointValidator.isValidEnvName(envName) {
            return nil
        }
        guard let data = try? LocalDistillIO.readContainedFile(
                  relativePath: manifestPath,
                  in: baseDir,
                  maxBytes: maxConfigBytes,
                  rootErrorReason: "config_dir_unavailable"
              ),
              let manifest = try? JSONDecoder().decode(DiLoCoPeerManifest.self, from: data),
              isValidPeerManifest(manifest, allowedHosts: config.allowedHosts, allowLoopbackHTTP: allowLoopback) else {
            return nil
        }
        return ResolvedRemoteConnector(
            connectorID: dilocoConnectorID,
            kind: .diloco,
            endpointURL: endpoint.url,
            redactedEndpoint: endpoint.redacted,
            allowedHosts: endpoint.hosts,
            allowInsecureLoopbackHTTP: allowLoopback
        )
    }

    private static func isValidPeerManifest(
        _ manifest: DiLoCoPeerManifest,
        allowedHosts: [String],
        allowLoopbackHTTP: Bool
    ) -> Bool {
        guard manifest.version == 1,
              ColabDiLoCoConfig.innerStepsRange.contains(manifest.innerSteps),
              !manifest.peers.isEmpty else {
            return false
        }
        var seen: Set<String> = []
        for peer in manifest.peers {
            guard !peer.peerID.isEmpty, peer.peerID.utf8.count <= 64,
                  !DistillationEndpointRedactor.containsSecretOrLocalPath(peer.peerID),
                  peer.peerID.utf8.allSatisfy({ (48 ... 57).contains($0) || (65 ... 90).contains($0) || (97 ... 122).contains($0) || $0 == 45 || $0 == 95 }),
                  seen.insert(peer.peerID).inserted,
                  RemoteEndpointValidator.validateEndpoint(
                      peer.endpointURL,
                      allowedHosts: allowedHosts,
                      allowLoopbackHTTP: allowLoopbackHTTP
                  ) != nil else {
                return false
            }
            if let weight = peer.weight, (!weight.isFinite || weight <= 0) {
                return false
            }
        }
        return true
    }
}
