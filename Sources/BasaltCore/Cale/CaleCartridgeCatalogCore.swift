import CryptoKit
import Darwin
import Foundation

public enum CaleCartridgeKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable { case specialist; case microJev = "micro_jev" }

public struct CaleBackboneSpec: Sendable, Codable, Equatable, Hashable {
    public let modelID, relativePath, sha256: String
    public let parameterCount, residentBytes: Int64
    enum CodingKeys: String, CodingKey {
        case modelID = "model_id", parameterCount = "parameter_count", residentBytes = "resident_bytes", relativePath = "relative_path", sha256
    }
    public init(
        modelID: String, parameterCount: Int64 = CaleCartridgeCatalog.nominalBackboneParameters,
        residentBytes: Int64, relativePath: String, sha256: String
    ) {
        (self.modelID, self.parameterCount, self.residentBytes, self.relativePath, self.sha256) =
            (modelID, parameterCount, residentBytes, relativePath, sha256)
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelID = try c.decode(String.self, forKey: .modelID)
        parameterCount = try c.decodeIfPresent(Int64.self, forKey: .parameterCount) ?? CaleCartridgeCatalog.nominalBackboneParameters
        residentBytes = try c.decode(Int64.self, forKey: .residentBytes)
        relativePath = try c.decode(String.self, forKey: .relativePath)
        sha256 = try c.decode(String.self, forKey: .sha256)
    }
    public func matchesDigest(of data: Data) -> Bool { CanonicalManifestDigest.sha256Hex(of: data) == sha256.lowercased() }
}

public struct CaleCartridgeEntry: Sendable, Codable, Equatable, Hashable {
    public let alias, relativePath, sha256: String
    public let kind: CaleCartridgeKind
    public let sizeBytes: Int64
    public let description: String?
    public var manifestSHA256: String?
    package var packedShards: [CalePackFile]?
    enum CodingKeys: String, CodingKey {
        case alias, kind, sha256, description, relativePath = "relative_path", sizeBytes = "size_bytes"
        case manifestSHA256 = "manifest_sha256", packedShards = "packed_shards"
    }
    public init(
        alias: String, kind: CaleCartridgeKind, relativePath: String, sha256: String, sizeBytes: Int64, description: String? = nil
    ) {
        (self.alias, self.kind, self.relativePath, self.sha256, self.sizeBytes, self.description) =
            (alias, kind, relativePath, sha256, sizeBytes, description)
    }
    public func matchesDigest(of data: Data) -> Bool { CanonicalManifestDigest.sha256Hex(of: data) == sha256.lowercased() }
    public func validate() throws(BasaltError) {
        try CaleCartridgeCatalog.validateAlias(alias)
        try CaleCartridgeCatalog.validateRelativePath(relativePath, label: "cartridge '\(alias)' relative_path")
        try CaleCartridgeCatalog.validateSHA256Hex(sha256, path: relativePath)
        if let manifestSHA256 {
            try CaleCartridgeCatalog.validateSHA256Hex(manifestSHA256, path: relativePath)
        }
        try validatePackFiles()
        guard sizeBytes > 0, sizeBytes <= CaleCartridgeCatalog.maxCartridgeBytes else {
            throw .modelConfigurationInvalid(path: relativePath, reason: "cartridge '\(alias)' size_bytes \(sizeBytes) out of bounds")
        }
    }
}

public struct CaleMemoryBudgetCheck: Sendable, Codable, Equatable {
    public let alias: String
    public let backboneBytes, cartridgeBytes, reservedOverheadBytes, availableUMABytes: Int64
    public let refusalReason: String?
    enum CodingKeys: String, CodingKey {
        case alias, backboneBytes = "backbone_bytes", cartridgeBytes = "cartridge_bytes"
        case reservedOverheadBytes = "reserved_overhead_bytes", availableUMABytes = "available_uma_bytes", refusalReason = "refusal_reason"
    }
    public init(
        alias: String, backboneBytes: Int64, cartridgeBytes: Int64,
        reservedOverheadBytes: Int64, availableUMABytes: Int64, refusalReason: String?
    ) {
        (self.alias, self.backboneBytes, self.cartridgeBytes, self.reservedOverheadBytes, self.availableUMABytes, self.refusalReason) =
            (alias, backboneBytes, cartridgeBytes, reservedOverheadBytes, availableUMABytes, refusalReason)
    }
    fileprivate static func total(_ backbone: Int64, _ cartridge: Int64, _ overhead: Int64) -> Int64? {
        guard backbone > 0, cartridge > 0, overhead >= 0 else { return nil }
        return Int64(exactly: Int128(backbone) + Int128(cartridge) + Int128(overhead))
    }
    private var exactBytes: Int64? { Self.total(backboneBytes, cartridgeBytes, reservedOverheadBytes) }
    public var requiredBytes: Int64 { exactBytes ?? .max }
    public var headroomBytes: Int64 { let (d, o) = availableUMABytes.subtractingReportingOverflow(requiredBytes); return o ? Int64.min : d }
    public var admitted: Bool {
        guard let exactBytes else { return false }
        return refusalReason == nil && exactBytes <= availableUMABytes
    }
}

public struct CaleCartridgeCatalog: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1, maxManifestBytes = 4 * 1_048_576, maxCartridgeCount = 256
    public static let manifestFileName = "cartridges_manifest.json"
    public static let nominalBackboneParameters: Int64 = 1_940_000_000, minTypicalCartridgeBytes: Int64 = 140_000_000
    public static let maxCartridgeBytes: Int64 = 5_153_960_756, maxBackboneBytes: Int64 = 64 * 1_073_741_824

    public let schemaVersion: Int
    public let backbone: CaleBackboneSpec
    public let cartridges: [CaleCartridgeEntry]
    public let defaultAlias: String?
    enum CodingKeys: String, CodingKey { case schemaVersion = "schema_version", backbone, cartridges, defaultAlias = "default_alias" }
    public init(
        schemaVersion: Int = CaleCartridgeCatalog.currentSchemaVersion,
        backbone: CaleBackboneSpec, cartridges: [CaleCartridgeEntry], defaultAlias: String? = nil
    ) {
        (self.schemaVersion, self.backbone, self.cartridges, self.defaultAlias) = (schemaVersion, backbone, cartridges, defaultAlias)
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? Self.currentSchemaVersion
        backbone = try c.decode(CaleBackboneSpec.self, forKey: .backbone)
        cartridges = try c.decode([CaleCartridgeEntry].self, forKey: .cartridges)
        defaultAlias = try c.decodeIfPresent(String.self, forKey: .defaultAlias)
    }
    public static func parse(manifestData: Data, path: String = manifestFileName) throws(BasaltError) -> CaleCartridgeCatalog {
        guard !manifestData.isEmpty, manifestData.count <= maxManifestBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "manifest byte size \(manifestData.count) out of bounds")
        }
        let decoded: CaleCartridgeCatalog
        do { decoded = try JSONDecoder().decode(CaleCartridgeCatalog.self, from: manifestData) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid cartridges_manifest.json: \(error.localizedDescription)") }
        try decoded.validate(path: path)
        return decoded
    }
    public func encodeCanonical() throws(BasaltError) -> Data { try validate(); return try CanonicalManifestDigest.canonicalJSONData(self) }
    public func entry(forAlias alias: String) -> CaleCartridgeEntry? { cartridges.first { $0.alias == alias } }
    public func contains(alias: String) -> Bool { entry(forAlias: alias) != nil }
}

extension CaleCartridgeCatalog {
    public func validate(path: String = CaleCartridgeCatalog.manifestFileName) throws(BasaltError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported schema_version \(schemaVersion)")
        }
        try validateBackbone(path: path)
        guard !cartridges.isEmpty, cartridges.count <= Self.maxCartridgeCount else {
            throw .modelConfigurationInvalid(path: path, reason: "cartridges count \(cartridges.count) outside 1...\(Self.maxCartridgeCount)")
        }
        var seenAliases: Set<String> = []
        seenAliases.reserveCapacity(cartridges.count)
        for entry in cartridges {
            try entry.validate()
            guard seenAliases.insert(entry.alias.lowercased()).inserted else {
                throw .modelConfigurationInvalid(path: path, reason: "duplicate cartridge alias '\(entry.alias)'")
            }
        }
        if let defaultAlias {
            try Self.validateAlias(defaultAlias)
            guard contains(alias: defaultAlias) else {
                throw .modelConfigurationInvalid(path: path, reason: "default_alias '\(defaultAlias)' not found in cartridges")
            }
        }
    }

    private func validateBackbone(path: String) throws(BasaltError) {
        let trimmed = backbone.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == backbone.modelID, !Self.containsControlCharacters(backbone.modelID),
              backbone.parameterCount > 0, backbone.residentBytes > 0, backbone.residentBytes <= Self.maxBackboneBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid backbone descriptor in manifest")
        }
        try Self.validateRelativePath(backbone.relativePath, label: "backbone.relative_path")
        try Self.validateSHA256Hex(backbone.sha256, path: backbone.relativePath)
    }

    public static func validateAlias(_ alias: String) throws(BasaltError) {
        let bytes = Array(alias.utf8)
        guard !bytes.isEmpty, bytes.count <= 64, !alias.contains(".."), isASCIIAlphaNumeric(bytes[0]) else {
            throw .invalidRequestStructure(details: "cale: invalid cartridge alias '\(alias)'")
        }
        for byte in bytes.dropFirst() where !(isASCIIAlphaNumeric(byte) || byte == 45 || byte == 95 || byte == 46) {
            throw .invalidRequestStructure(details: "cale: cartridge alias '\(alias)' contains illegal character")
        }
    }

    public static func validateRelativePath(_ relativePath: String, label: String) throws(BasaltError) {
        let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !relativePath.isEmpty, relativePath.utf8.count <= 512, trimmed == relativePath,
              !containsControlCharacters(relativePath), !relativePath.contains("\\"), !relativePath.contains(":"),
              !relativePath.hasPrefix("/"), !relativePath.hasPrefix("~"), !relativePath.hasSuffix("/") else {
            throw .modelConfigurationInvalid(path: relativePath, reason: "\(label) must be a contained relative path")
        }
        for part in relativePath.split(separator: "/", omittingEmptySubsequences: false)
        where !HubPathContainment.isSafePathComponent(String(part)) {
            throw .modelConfigurationInvalid(path: relativePath, reason: "\(label) contains disallowed component '\(part)'")
        }
    }

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) || ($0 >= 65 && $0 <= 70) }
    }

    public static func validateSHA256Hex(_ value: String, path: String) throws(BasaltError) {
        guard isValidSHA256Hex(value) else { throw .modelConfigurationInvalid(path: path, reason: "sha256 must be a 64-character hex digest") }
    }

    public func checkMemoryBudget(
        forAlias alias: String, availableUMABytes: Int64, reservedOverheadBytes: Int64 = 0
    ) throws(BasaltError) -> CaleMemoryBudgetCheck {
        guard let entry = entry(forAlias: alias) else { throw .modelNotFound(identifier: alias) }
        guard availableUMABytes >= 0, reservedOverheadBytes >= 0 else {
            throw .invalidRequestStructure(details: "cale: UMA budget parameters must be non-negative")
        }
        let required = CaleMemoryBudgetCheck.total(backbone.residentBytes, entry.sizeBytes, reservedOverheadBytes)
        let reason: String?
        if let required {
            let fits = required <= availableUMABytes
            reason = fits ? nil : "cale: '\(alias)' requires \(Self.bytesToMB(required)) MB, exceeding \(Self.bytesToMB(availableUMABytes)) MB UMA budget"
        } else {
            reason = "cale: invalid or overflowing memory budget"
        }
        return CaleMemoryBudgetCheck(
            alias: alias, backboneBytes: backbone.residentBytes, cartridgeBytes: entry.sizeBytes,
            reservedOverheadBytes: reservedOverheadBytes, availableUMABytes: availableUMABytes, refusalReason: reason
        )
    }

    public func checkMemoryBudget(forAlias alias: String, memoryGuard: IOGPUMemoryGuard, activeNonBackboneBytes: Int64 = 0) throws(BasaltError) -> CaleMemoryBudgetCheck {
        try checkMemoryBudget(forAlias: alias, availableUMABytes: memoryGuard.hardCeilingBytes, reservedOverheadBytes: activeNonBackboneBytes)
    }

    public func requireMemoryBudget(forAlias alias: String, availableUMABytes: Int64, reservedOverheadBytes: Int64 = 0) throws(BasaltError) -> CaleMemoryBudgetCheck {
        let check = try checkMemoryBudget(forAlias: alias, availableUMABytes: availableUMABytes, reservedOverheadBytes: reservedOverheadBytes)
        guard check.admitted else {
            throw .outOfMemory(requestedMB: Self.bytesToMB(check.requiredBytes), availableMB: Self.bytesToMB(check.availableUMABytes))
        }
        return check
    }
}

extension CaleCartridgeCatalog {
    public func verifyCartridgeFile(forAlias alias: String, under rootDirectory: URL) throws(BasaltError) -> URL {
        guard let entry = entry(forAlias: alias) else { throw .modelNotFound(identifier: alias) }
        try Self.validateRelativePath(entry.relativePath, label: "cartridge '\(alias)' relative_path")
        guard PosixIO.isDirectoryNoFollow(path: rootDirectory.path),
              let canonicalRoot = HubPathContainment.canonicalPath(rootDirectory.path) else {
            throw .modelConfigurationInvalid(path: rootDirectory.path, reason: "cale: cartridge root must be a real directory")
        }
        try entry.validate()
        let files = entry.packedShards ?? [CalePackFile(relativePath: entry.relativePath, sha256: entry.sha256, sizeBytes: entry.sizeBytes)]
        var first: URL?
        for file in files {
            let url = try Self.verifyShard(file, canonicalRoot: canonicalRoot)
            if first == nil { first = url }
        }
        guard let first else { throw CalePackIndex.invalid(alias) }
        return first
    }

    static func verifyShard(_ entry: CalePackFile, canonicalRoot: String) throws(BasaltError) -> URL {
        let fd = try Self.openContainedFileDescriptor(relativePath: entry.relativePath, canonicalRoot: canonicalRoot)
        let prefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
        guard let canonicalFile = HubPathContainment.canonicalPath(prefix + entry.relativePath), canonicalFile.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: entry.relativePath, reason: "cale: cartridge path escapes root directory")
        }
        let digest = try Self.sha256PinnedFile(fd, expectedBytes: entry.sizeBytes, path: canonicalFile)
        guard digest == entry.sha256.lowercased() else {
            throw .weightsCorrupted(path: canonicalFile, reason: "cale: SHA-256 mismatch for '\(entry.relativePath)'")
        }
        return URL(fileURLWithPath: canonicalFile)
    }

    static func openContainedFileDescriptor(relativePath: String, canonicalRoot: String) throws(BasaltError) -> PosixFileDescriptor {
        let components = relativePath.split(separator: "/").map(String.init)
        guard let leaf = components.last else { throw .modelConfigurationInvalid(path: relativePath, reason: "cale: missing leaf") }
        var dirFD = try PosixIO.openDirectory(path: canonicalRoot, allowSymlinks: false)
        for component in components.dropLast() {
            dirFD = try PosixIO.openAt(directory: dirFD, name: component, flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK)
        }
        return try PosixIO.openAt(directory: dirFD, name: leaf, flags: O_RDONLY | O_NONBLOCK)
    }

    private static func sha256PinnedFile(_ descriptor: borrowing PosixFileDescriptor, expectedBytes: Int64, path: String) throws(BasaltError) -> String {
        let before = try descriptor.stat()
        guard (before.st_mode & S_IFMT) == S_IFREG,
              before.st_size > 0, before.st_size == expectedBytes, before.st_size <= maxCartridgeBytes else {
            throw .weightsCorrupted(path: path, reason: "cale: cartridge must be a regular file of \(expectedBytes) bytes")
        }
        let rawFD = descriptor.rawValue
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        var totalRead: Int64 = 0
        while totalRead < expectedBytes {
            let toRead = Int(min(Int64(buffer.count), expectedBytes - totalRead))
            let count = buffer.withUnsafeMutableBytes { raw in raw.baseAddress.map { Darwin.read(rawFD, $0, toRead) } ?? -1 }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw .weightsCorrupted(path: path, reason: "cale: unexpected EOF while hashing cartridge") }
            buffer.withUnsafeBytes { raw in
                if let base = raw.baseAddress { hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: count)) }
            }
            totalRead += Int64(count)
        }
        let after = try descriptor.stat()
        guard after.st_size == before.st_size, after.st_ino == before.st_ino, after.st_dev == before.st_dev,
              after.st_mtimespec.tv_sec == before.st_mtimespec.tv_sec, after.st_mtimespec.tv_nsec == before.st_mtimespec.tv_nsec else {
            throw .weightsCorrupted(path: path, reason: "cale: cartridge file changed during SHA-256 verification")
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func bytesToMB(_ bytes: Int64) -> Int {
        bytes <= 0 ? 0 : Int(clamping: bytes / 1_048_576 + (bytes % 1_048_576 == 0 ? 0 : 1))
    }
    private static func isASCIIAlphaNumeric(_ b: UInt8) -> Bool { (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) }
    private static func containsControlCharacters(_ text: String) -> Bool { text.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F } }
}

public struct CaleSwapToken: Sendable, Codable, Equatable, Hashable {
    public let epoch, promptCacheEpoch: UInt64
    public let targetAlias: String
    public let previousAlias: String?
    enum CodingKeys: String, CodingKey { case epoch, promptCacheEpoch = "prompt_cache_epoch", targetAlias = "target_alias", previousAlias = "previous_alias" }
    public init(epoch: UInt64, promptCacheEpoch: UInt64, targetAlias: String, previousAlias: String?) {
        (self.epoch, self.promptCacheEpoch, self.targetAlias, self.previousAlias) = (epoch, promptCacheEpoch, targetAlias, previousAlias)
    }
}

public enum CaleSwapTransitionKind: String, Sendable, Codable, Equatable, Hashable { case begun, committed, rolledBack = "rolled_back" }

public struct CaleSwapState: Sendable, Codable, Equatable {
    public fileprivate(set) var activeAlias: String?
    public fileprivate(set) var pendingToken: CaleSwapToken?
    public fileprivate(set) var swapEpoch, promptCacheEpoch: UInt64
    public fileprivate(set) var requiresTraceInvalidation, requiresMemoryCacheClear: Bool
    enum CodingKeys: String, CodingKey {
        case activeAlias = "active_alias", pendingToken = "pending_token", swapEpoch = "swap_epoch"
        case promptCacheEpoch = "prompt_cache_epoch", requiresTraceInvalidation = "requires_trace_invalidation", requiresMemoryCacheClear = "requires_memory_cache_clear"
    }
    public init(
        activeAlias: String? = nil, pendingToken: CaleSwapToken? = nil, swapEpoch: UInt64 = 0,
        promptCacheEpoch: UInt64 = 0, requiresTraceInvalidation: Bool = false, requiresMemoryCacheClear: Bool = false
    ) {
        (self.activeAlias, self.pendingToken, self.swapEpoch, self.promptCacheEpoch, self.requiresTraceInvalidation, self.requiresMemoryCacheClear) =
            (activeAlias, pendingToken, swapEpoch, promptCacheEpoch, requiresTraceInvalidation, requiresMemoryCacheClear)
    }
    public var pendingEpoch: UInt64? { pendingToken?.epoch }
    public var pendingAlias: String? { pendingToken?.targetAlias }
    public var isSwapping: Bool { pendingToken != nil }
    public var kvCacheFenceKey: String { "\(activeAlias ?? "backbone"):\(promptCacheEpoch)" }
}

package struct CaleRequestFence: Sendable, Equatable {
    package let key: String

    package init(_ key: String) {
        self.key = key
    }

    package func validate(current: String?) throws(BasaltError) {
        guard !key.isEmpty, key == (current ?? CaleSwapState().kvCacheFenceKey) else {
            throw .serverBusy(retryAfterSeconds: 1)
        }
    }
}

public struct CaleSwapTransition: Sendable, Codable, Equatable {
    public let kind: CaleSwapTransitionKind
    public let token: CaleSwapToken
    public let state: CaleSwapState
    public let requiresTraceInvalidation, requiresMemoryCacheClear: Bool
    public let reason: String?
    enum CodingKeys: String, CodingKey {
        case kind, token, state, reason, requiresTraceInvalidation = "requires_trace_invalidation", requiresMemoryCacheClear = "requires_memory_cache_clear"
    }
    public init(
        kind: CaleSwapTransitionKind, token: CaleSwapToken, state: CaleSwapState,
        requiresTraceInvalidation: Bool, requiresMemoryCacheClear: Bool, reason: String? = nil
    ) {
        (self.kind, self.token, self.state, self.requiresTraceInvalidation, self.requiresMemoryCacheClear, self.reason) =
            (kind, token, state, requiresTraceInvalidation, requiresMemoryCacheClear, reason)
    }
}

public struct CaleCartridgeSwapReducer: Sendable, Codable, Equatable {
    public let catalog: CaleCartridgeCatalog
    public private(set) var state: CaleSwapState
    public private(set) var lastRollbackReason: String?
    enum CodingKeys: String, CodingKey { case catalog, state, lastRollbackReason = "last_rollback_reason" }

    public init(catalog: CaleCartridgeCatalog, initialAlias: String? = nil) throws(BasaltError) {
        try catalog.validate()
        let startingAlias = initialAlias ?? catalog.defaultAlias
        if let startingAlias, !catalog.contains(alias: startingAlias) { throw .modelNotFound(identifier: startingAlias) }
        (self.catalog, self.state, self.lastRollbackReason) = (catalog, CaleSwapState(activeAlias: startingAlias), nil)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        catalog = try c.decode(CaleCartridgeCatalog.self, forKey: .catalog)
        state = try c.decode(CaleSwapState.self, forKey: .state)
        lastRollbackReason = try c.decodeIfPresent(String.self, forKey: .lastRollbackReason)
        try catalog.validate()
        try validateRestoredState()
    }

    private func validateRestoredState() throws(BasaltError) {
        if let active = state.activeAlias, !catalog.contains(alias: active) {
            throw .modelNotFound(identifier: active)
        }
        guard state.promptCacheEpoch >= state.swapEpoch,
              state.promptCacheEpoch - state.swapEpoch <= state.swapEpoch else {
            throw .invalidRequestStructure(details: "cale: inconsistent restored cache and swap epochs")
        }
        guard let pending = state.pendingToken else { return }
        guard pending.previousAlias == state.activeAlias, catalog.contains(alias: pending.targetAlias),
              pending.epoch == state.swapEpoch, pending.promptCacheEpoch == state.promptCacheEpoch,
              state.promptCacheEpoch - state.swapEpoch < state.swapEpoch, state.promptCacheEpoch < UInt64.max,
              state.requiresTraceInvalidation, state.requiresMemoryCacheClear else {
            throw .invalidRequestStructure(details: "cale: invalid restored pending swap")
        }
    }

    public mutating func beginSwap(
        alias: String, expectedEpoch: UInt64, availableUMABytes: Int64? = nil, reservedOverheadBytes: Int64 = 0
    ) throws(BasaltError) -> CaleSwapTransition {
        try CaleCartridgeCatalog.validateAlias(alias)
        guard catalog.contains(alias: alias) else { throw .modelNotFound(identifier: alias) }
        guard state.pendingToken == nil else { throw .modelSwitching(from: state.activeAlias ?? "backbone", to: state.pendingAlias ?? alias) }
        guard expectedEpoch == state.swapEpoch else {
            throw .invalidRequestStructure(details: "cale: stale swap epoch \(expectedEpoch), expected \(state.swapEpoch)")
        }
        guard state.swapEpoch < UInt64.max, state.promptCacheEpoch < UInt64.max - 1 else {
            throw .invalidRequestStructure(details: "cale: swap or prompt cache epoch overflow")
        }
        if let availableUMABytes {
            _ = try catalog.requireMemoryBudget(forAlias: alias, availableUMABytes: availableUMABytes, reservedOverheadBytes: reservedOverheadBytes)
        }
        let token = CaleSwapToken(
            epoch: state.swapEpoch + 1, promptCacheEpoch: state.promptCacheEpoch + 1, targetAlias: alias, previousAlias: state.activeAlias
        )
        (state.swapEpoch, state.promptCacheEpoch, state.pendingToken) = (token.epoch, token.promptCacheEpoch, token)
        (state.requiresTraceInvalidation, state.requiresMemoryCacheClear) = (true, true)
        return CaleSwapTransition(kind: .begun, token: token, state: state, requiresTraceInvalidation: true, requiresMemoryCacheClear: true)
    }

    public mutating func commitSwap(token: CaleSwapToken) throws(BasaltError) -> CaleSwapTransition {
        guard let pending = state.pendingToken, token.epoch == pending.epoch, token == pending else {
            throw .invalidRequestStructure(details: "cale: stale swap commit token epoch \(token.epoch)")
        }
        (state.activeAlias, state.pendingToken, lastRollbackReason) = (pending.targetAlias, nil, nil)
        (state.requiresTraceInvalidation, state.requiresMemoryCacheClear) = (true, true)
        return CaleSwapTransition(kind: .committed, token: token, state: state, requiresTraceInvalidation: true, requiresMemoryCacheClear: true)
    }

    public mutating func rollbackSwap(token: CaleSwapToken, reason: String) throws(BasaltError) -> CaleSwapTransition {
        guard let pending = state.pendingToken, token.epoch == pending.epoch, token == pending else {
            throw .invalidRequestStructure(details: "cale: stale swap rollback token epoch \(token.epoch)")
        }
        guard state.promptCacheEpoch < UInt64.max else {
            throw .invalidRequestStructure(details: "cale: prompt cache epoch overflow on rollback")
        }
        let trimmed = reason.trimmingCharacters(in: .whitespacesAndNewlines)
        let recorded = trimmed.isEmpty ? "unspecified rollback" : trimmed
        (state.activeAlias, state.pendingToken, lastRollbackReason) = (pending.previousAlias, nil, recorded)
        state.promptCacheEpoch += 1
        (state.requiresTraceInvalidation, state.requiresMemoryCacheClear) = (true, true)
        return CaleSwapTransition(
            kind: .rolledBack, token: token, state: state, requiresTraceInvalidation: true, requiresMemoryCacheClear: true, reason: recorded
        )
    }

    public mutating func acknowledgeRuntimeMaintenance(
        for completed: CaleSwapState, traceInvalidated: Bool, memoryCacheCleared: Bool
    ) throws(BasaltError) {
        guard !state.isSwapping, !completed.isSwapping, state.swapEpoch == completed.swapEpoch,
              state.promptCacheEpoch == completed.promptCacheEpoch, state.activeAlias == completed.activeAlias else {
            throw .invalidRequestStructure(details: "cale: stale runtime maintenance acknowledgement")
        }
        if traceInvalidated { state.requiresTraceInvalidation = false }
        if memoryCacheCleared { state.requiresMemoryCacheClear = false }
    }
}

public struct CaleCartridgeRESTRequest: Sendable, Codable, Equatable {
    public let alias: String
    public let expectedEpoch: UInt64?
    public let forceCacheClear: Bool
    enum CodingKeys: String, CodingKey { case alias, expectedEpoch = "expected_epoch", forceCacheClear = "force_cache_clear" }
    public init(alias: String, expectedEpoch: UInt64? = nil, forceCacheClear: Bool = true) {
        (self.alias, self.expectedEpoch, self.forceCacheClear) = (alias, expectedEpoch, forceCacheClear)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        alias = try c.decode(String.self, forKey: .alias)
        expectedEpoch = try c.decodeIfPresent(UInt64.self, forKey: .expectedEpoch)
        forceCacheClear = try c.decodeIfPresent(Bool.self, forKey: .forceCacheClear) ?? true
    }

    public func validateActivationRequest(
        isAdmin: Bool, catalog: CaleCartridgeCatalog, currentEpoch: UInt64? = nil, originAllowed: Bool = true
    ) throws(BasaltError) -> CaleCartridgeEntry {
        guard isAdmin else { throw .authenticationFailed(details: "cale: cartridge activation requires admin authorization") }
        guard originAllowed else { throw .authenticationFailed(details: "cale: request origin rejected for cartridge activation") }
        try CaleCartridgeCatalog.validateAlias(alias)
        guard let entry = catalog.entry(forAlias: alias) else { throw .modelNotFound(identifier: alias) }
        if let expectedEpoch, let currentEpoch, expectedEpoch != currentEpoch {
            throw .invalidRequestStructure(details: "cale: expected_epoch \(expectedEpoch) mismatches current epoch \(currentEpoch)")
        }
        return entry
    }

    public static func validateActivationRequest(
        _ request: CaleCartridgeRESTRequest, isAdmin: Bool, catalog: CaleCartridgeCatalog, currentEpoch: UInt64? = nil, originAllowed: Bool = true
    ) throws(BasaltError) -> CaleCartridgeEntry {
        try request.validateActivationRequest(isAdmin: isAdmin, catalog: catalog, currentEpoch: currentEpoch, originAllowed: originAllowed)
    }

    public static func validateChatCartridgeField(
        _ cartridgeAlias: String?, catalog: CaleCartridgeCatalog, activeAlias: String?,
        allowImplicitSwap: Bool = false, isAdmin: Bool = false
    ) throws(BasaltError) -> CaleCartridgeEntry? {
        guard let rawAlias = cartridgeAlias else { return nil }
        try CaleCartridgeCatalog.validateAlias(rawAlias)
        guard let entry = catalog.entry(forAlias: rawAlias) else { throw .modelNotFound(identifier: rawAlias) }
        if rawAlias == activeAlias { return entry }
        guard isAdmin else { throw .authenticationFailed(details: "cale: switching active cartridge via chat requires admin authorization") }
        guard allowImplicitSwap else {
            throw .invalidRequestStructure(details: "cale: cartridge '\(rawAlias)' is inactive; activate via admin endpoint")
        }
        return entry
    }
}
