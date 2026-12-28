import BasaltCore
import Foundation

public struct SimReadyStreamOptions: Sendable, Codable, Equatable {
    public static let defaultAllowedHosts: Set<String> = [
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
    ]
    public static let `default` = SimReadyStreamOptions()

    public let datasetRepo: String
    public let revision: String
    public let includeThumbnail: Bool
    public let includeGeometryUSD: Bool
    public let limits: CorpusTransferLimits
    public let allowedHosts: Set<String>

    public init(
        datasetRepo: String = "nvidia/simready-assets",
        revision: String = "main",
        includeThumbnail: Bool = true,
        includeGeometryUSD: Bool = false,
        limits: CorpusTransferLimits = .default,
        allowedHosts: Set<String> = SimReadyStreamOptions.defaultAllowedHosts
    ) {
        self.datasetRepo = datasetRepo
        self.revision = revision
        self.includeThumbnail = includeThumbnail
        self.includeGeometryUSD = includeGeometryUSD
        self.limits = limits
        self.allowedHosts = allowedHosts
    }
}

public enum SimReadyLayerKind: String, Sendable, Codable, Equatable {
    case usdaLayer, metadata, thumbnail, referencedAsset
}

public struct SimReadyByteAccounting: Sendable, Codable, Equatable {
    public var usdaLayerBytes: Int
    public var metadataBytes: Int
    public var thumbnailBytes: Int
    public var referencedAssetBytes: Int
    public var skippedGeometryBytes: Int
    public private(set) var missingResponseBytes = 0
    public var totalFetchedBytes: Int
    public var fetchedPaths: [String]
    public var skippedPaths: [String]

    public init(
        usdaLayerBytes: Int = 0,
        metadataBytes: Int = 0,
        thumbnailBytes: Int = 0,
        referencedAssetBytes: Int = 0,
        skippedGeometryBytes: Int = 0
    ) {
        self.usdaLayerBytes = max(0, usdaLayerBytes)
        self.metadataBytes = max(0, metadataBytes)
        self.thumbnailBytes = max(0, thumbnailBytes)
        self.referencedAssetBytes = max(0, referencedAssetBytes)
        self.skippedGeometryBytes = max(0, skippedGeometryBytes)
        self.totalFetchedBytes = Self.saturatingSum([
            self.usdaLayerBytes, self.metadataBytes, self.thumbnailBytes, self.referencedAssetBytes,
        ])
        self.fetchedPaths = []
        self.skippedPaths = []
    }

    private static func saturatingSum(_ values: [Int]) -> Int {
        var total = 0
        for value in values {
            let (next, overflow) = total.addingReportingOverflow(value)
            total = overflow ? Int.max : next
        }
        return total
    }

    private static func adding(_ bytes: Int, to count: Int) throws(BasaltError) -> Int {
        let (next, overflow) = count.addingReportingOverflow(bytes)
        guard count >= 0, !overflow else { throw .contextLengthExceeded(maxTokens: Int.max, requested: Int.max) }
        return next
    }

    public mutating func recordFetched(path: String, bytes: Int, kind: SimReadyLayerKind) throws(BasaltError) {
        let measured = max(0, bytes)
        let nextTotal = try Self.adding(measured, to: totalFetchedBytes)
        switch kind {
        case .usdaLayer: usdaLayerBytes = try Self.adding(measured, to: usdaLayerBytes)
        case .metadata: metadataBytes = try Self.adding(measured, to: metadataBytes)
        case .thumbnail: thumbnailBytes = try Self.adding(measured, to: thumbnailBytes)
        case .referencedAsset: referencedAssetBytes = try Self.adding(measured, to: referencedAssetBytes)
        }
        totalFetchedBytes = nextTotal
        fetchedPaths.append(path)
    }

    fileprivate mutating func recordMissing(bytes: Int) throws(BasaltError) {
        let nextTotal = try Self.adding(bytes, to: totalFetchedBytes)
        missingResponseBytes = try Self.adding(bytes, to: missingResponseBytes)
        totalFetchedBytes = nextTotal
    }

    public mutating func recordSkipped(path: String, declaredBytes: Int) throws(BasaltError) {
        let size = max(0, declaredBytes)
        let (nextSkipped, overflow) = skippedGeometryBytes.addingReportingOverflow(size)
        guard !overflow else { throw .invalidRequestStructure(details: "simready_packaging_size_overflow") }
        skippedGeometryBytes = nextSkipped
        skippedPaths.append(path)
    }
}

public struct SimReadyFetchedAsset: Sendable, Equatable {
    public let manifest: SimReadySceneManifest
    public let accounting: SimReadyByteAccounting
    public let thumbnailData: Data?

    public init(manifest: SimReadySceneManifest, accounting: SimReadyByteAccounting, thumbnailData: Data? = nil) {
        self.manifest = manifest
        self.accounting = accounting
        self.thumbnailData = thumbnailData
    }
}

public struct SimReadyOpenUSDAdapter: Sendable {
    public let options: SimReadyStreamOptions
    private let transport: any CorpusByteStreamTransport

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        options: SimReadyStreamOptions = .default
    ) {
        self.transport = transport
        self.options = options
    }

    public func fetchAsset(at assetPath: String) async throws(BasaltError) -> SimReadyFetchedAsset {
        let context = try buildFetchContext(assetPath: assetPath)
        var accounting = SimReadyByteAccounting()
        let packagingPlan = try await fetchPackagingPlan(context: context, accounting: &accounting)
        let metadataJSON = try await fetchOptionalData(
            relativePath: ".metadata/metadata.json", kind: .metadata, context: context, accounting: &accounting
        )
        guard let baseUSDA = try await fetchUSDALayer(
            relativePath: "payloads/base.usda", required: true, context: context, accounting: &accounting
        ) else {
            throw .modelNotFound(identifier: "\(context.normalizedAssetPath)/payloads/base.usda")
        }
        let physicsUSDA = try await fetchUSDALayer(
            relativePath: "Physics/physics.usda", required: false, context: context, accounting: &accounting
        )
        let newtonUSDA = try await fetchUSDALayer(
            relativePath: "Newton/enabled.usda", required: false, context: context, accounting: &accounting
        )
        let thumbnailData = try await fetchOptionalThumbnail(context: context, accounting: &accounting)
        if options.includeGeometryUSD {
            try await fetchGeometryAssets(plan: packagingPlan, context: context, accounting: &accounting)
        }
        let manifest = try SimReadyUSDAParser.parse(
            assetID: context.normalizedAssetPath,
            baseUSDA: baseUSDA,
            physicsUSDA: physicsUSDA,
            newtonUSDA: newtonUSDA,
            metadataJSON: metadataJSON
        )
        return SimReadyFetchedAsset(manifest: manifest, accounting: accounting, thumbnailData: thumbnailData)
    }

    public func listEligibleMetadataPaths(
        from packagingJSON: Data
    ) throws(BasaltError) -> (fetch: [String], skipped: [String], skippedBytes: Int) {
        let plan = try SimReadyPackagingParser.classify(packagingJSON, options: options)
        return (fetch: plan.fetchPaths, skipped: plan.skippedEntries.map(\.path), skippedBytes: plan.skippedBytes)
    }

    public func resolveURL(assetPath: String, relativePath: String) throws(BasaltError) -> URL {
        let context = try buildFetchContext(assetPath: assetPath)
        let url = try buildURL(relativePath: relativePath, context: context)
        try CorpusSSRFGuard.validate(url, allowedHosts: context.allowedHosts)
        return url
    }

    private struct FetchContext: Sendable {
        let repoSegments: [String]
        let revisionSegments: [String]
        let assetSegments: [String]
        let normalizedAssetPath: String
        let assetName: String
        let allowedHosts: Set<String>
    }

    private func buildFetchContext(assetPath: String) throws(BasaltError) -> FetchContext {
        let repoSegments = try SimReadyPathValidator.validateRepo(options.datasetRepo)
        let revisionSegments = try SimReadyPathValidator.validateRevision(options.revision)
        let assetSegments = try SimReadyPathValidator.validateAssetPath(assetPath)
        let allowedHosts = try SimReadyPathValidator.validateAllowedHosts(options.allowedHosts)
        let context = FetchContext(
            repoSegments: repoSegments,
            revisionSegments: revisionSegments,
            assetSegments: assetSegments,
            normalizedAssetPath: assetSegments.joined(separator: "/"),
            assetName: assetSegments[assetSegments.count - 1],
            allowedHosts: allowedHosts
        )
        let probeURL = try buildURL(relativePath: "payloads/base.usda", context: context)
        try CorpusSSRFGuard.validate(probeURL, allowedHosts: allowedHosts)
        return context
    }

    private func buildURL(relativePath: String, context: FetchContext) throws(BasaltError) -> URL {
        let relSegments = try SimReadyPathValidator.validateRelativePath(relativePath)
        var components = URLComponents()
        components.scheme = "https"
        components.host = "huggingface.co"
        let segments = ["datasets"] + context.repoSegments + ["resolve"]
            + context.revisionSegments + context.assetSegments + relSegments
        components.path = "/" + segments.joined(separator: "/")
        guard let url = components.url else {
            throw .invalidRequestStructure(details: "simready_invalid_url:\(relativePath)")
        }
        return url
    }
}

extension SimReadyOpenUSDAdapter {
    private func fetchPackagingPlan(
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> SimReadyPackagingPlan? {
        guard let data = try await performFetch(
            relativePath: "packaging.json", required: false, context: context, accounting: &accounting
        ) else { return nil }
        try accounting.recordFetched(path: "packaging.json", bytes: data.count, kind: .metadata)
        let plan = try SimReadyPackagingParser.classify(data, options: options)
        for skipped in plan.skippedEntries {
            try accounting.recordSkipped(path: skipped.path, declaredBytes: skipped.size)
        }
        return plan
    }

    private func fetchOptionalData(
        relativePath: String,
        kind: SimReadyLayerKind,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> Data? {
        guard let data = try await performFetch(
            relativePath: relativePath, required: false, context: context, accounting: &accounting
        ) else { return nil }
        try accounting.recordFetched(path: relativePath, bytes: data.count, kind: kind)
        return data
    }

    private func fetchUSDALayer(
        relativePath: String,
        required: Bool,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> String? {
        guard let data = try await performFetch(
            relativePath: relativePath, required: required, context: context, accounting: &accounting
        ) else { return nil }
        guard let text = String(data: data, encoding: .utf8) else {
            throw .weightsCorrupted(path: relativePath, reason: "simready_invalid_utf8_usda")
        }
        try accounting.recordFetched(path: relativePath, bytes: data.count, kind: .usdaLayer)
        return text
    }

    private func fetchOptionalThumbnail(
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> Data? {
        guard options.includeThumbnail else { return nil }
        return try await fetchOptionalData(
            relativePath: ".thumbs/256x256/\(context.assetName).png",
            kind: .thumbnail,
            context: context,
            accounting: &accounting
        )
    }

    private func fetchGeometryAssets(
        plan: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) {
        let targets = plan.map { $0.fetchPaths.filter { SimReadyPackagingParser.isBinaryUSDPath($0) } }
            ?? ["payloads/geometries.usd"]
        for target in targets {
            _ = try await fetchOptionalData(
                relativePath: target, kind: .referencedAsset, context: context, accounting: &accounting
            )
        }
    }

    private func performFetch(
        relativePath: String,
        required: Bool,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> Data? {
        do { try Task.checkCancellation() } catch { throw .cancelled }
        let url = try buildURL(relativePath: relativePath, context: context)
        try CorpusSSRFGuard.validate(url, allowedHosts: context.allowedHosts)
        let remaining = options.limits.maxTransferBytes - accounting.totalFetchedBytes
        guard remaining > 0 else {
            guard required else { return nil }
            let used = accounting.totalFetchedBytes
            throw .contextLengthExceeded(maxTokens: options.limits.maxTransferBytes, requested: used == Int.max ? used : used + 1)
        }
        let stepLimits = CorpusTransferLimits(
            maxTransferBytes: remaining,
            maxExpandedBytes: options.limits.maxExpandedBytes,
            maxArchiveEntries: options.limits.maxArchiveEntries,
            maxNestingDepth: options.limits.maxNestingDepth,
            maxExpansionRatio: options.limits.maxExpansionRatio
        )
        let response = try await transport.stream(URLRequest(url: url), limits: stepLimits, allowedHosts: context.allowedHosts)
        if let finalURL = response.finalURL {
            try CorpusSSRFGuard.validate(finalURL, allowedHosts: context.allowedHosts)
        }
        return try handleResponse(
            response,
            identifier: "\(context.normalizedAssetPath)/\(relativePath)",
            required: required,
            remainingBytes: remaining,
            accounting: &accounting
        )
    }

    private func handleResponse(
        _ response: CorpusStreamResponse,
        identifier: String,
        required: Bool,
        remainingBytes: Int,
        accounting: inout SimReadyByteAccounting
    ) throws(BasaltError) -> Data? {
        if (300 ..< 400).contains(response.statusCode) {
            throw .invalidRequestStructure(details: "ssrf_redirect_blocked:status_\(response.statusCode)")
        }
        if response.statusCode == 404, required { throw .modelNotFound(identifier: identifier) }
        if response.statusCode == 401 || response.statusCode == 403 {
            throw .authenticationFailed(details: "simready_http_\(response.statusCode):\(identifier)")
        }
        if response.statusCode == 429 { throw .rateLimitExceeded(retryAfter: nil) }
        guard response.statusCode == 200 || response.statusCode == 404 else {
            throw .inferenceError("simready_http_\(response.statusCode):\(identifier)")
        }
        let (nextTotal, overflow) = accounting.totalFetchedBytes.addingReportingOverflow(response.data.count)
        guard !overflow, response.data.count <= remainingBytes else {
            throw .contextLengthExceeded(maxTokens: options.limits.maxTransferBytes, requested: overflow ? Int.max : nextTotal)
        }
        if response.statusCode == 404 {
            try accounting.recordMissing(bytes: response.data.count)
            return nil
        }
        return response.data
    }
}

private enum SimReadyPathValidator {
    private static let maxPathBytes = 512
    private static let maxSegmentCount = 32
    private static let forbiddenScalars: Set<Unicode.Scalar> = [":", "\\", "?", "#", "%", "@"]

    static func validateAssetPath(_ path: String) throws(BasaltError) -> [String] {
        try validateRelativePath(path, label: "asset_path")
    }

    static func validateRelativePath(_ path: String, label: String = "relative_path") throws(BasaltError) -> [String] {
        guard !path.isEmpty, path.utf8.count <= maxPathBytes else {
            throw .invalidRequestStructure(details: "simready_invalid_\(label):empty_or_too_long")
        }
        guard !path.hasPrefix("/"), !path.hasSuffix("/"), !path.hasPrefix("~") else {
            throw .invalidRequestStructure(details: "simready_invalid_\(label):boundary_char")
        }
        try validateScalars(path, label: label)
        let rawSegments = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !rawSegments.isEmpty, rawSegments.count <= maxSegmentCount else {
            throw .invalidRequestStructure(details: "simready_invalid_\(label):segment_count")
        }
        var segments: [String] = []
        segments.reserveCapacity(rawSegments.count)
        for segment in rawSegments {
            let value = String(segment)
            guard !value.isEmpty, value != ".", value != ".." else {
                throw .invalidRequestStructure(details: "simready_invalid_\(label):traversal")
            }
            segments.append(value)
        }
        return segments
    }

    static func validateRepo(_ repo: String) throws(BasaltError) -> [String] {
        let segments = try validateRelativePath(repo, label: "dataset_repo")
        guard segments.count <= 2 else { throw .invalidRequestStructure(details: "simready_invalid_dataset_repo:segment_count") }
        return segments
    }

    static func validateRevision(_ revision: String) throws(BasaltError) -> [String] {
        let segments = try validateRelativePath(revision, label: "revision")
        guard segments.count <= 8 else { throw .invalidRequestStructure(details: "simready_invalid_revision:segment_count") }
        return segments
    }

    static func validateAllowedHosts(_ hosts: Set<String>) throws(BasaltError) -> Set<String> {
        var normalized: Set<String> = []
        for host in hosts {
            let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if !trimmed.isEmpty { normalized.insert(trimmed) }
        }
        guard !normalized.isEmpty else { throw .invalidRequestStructure(details: "ssrf_empty_allowed_hosts") }
        return normalized
    }

    private static func validateScalars(_ text: String, label: String) throws(BasaltError) {
        for scalar in text.unicodeScalars {
            if scalar.value == 0 { throw .invalidRequestStructure(details: "simready_invalid_\(label):nul_byte") }
            if scalar.value < 0x20 || scalar.value == 0x7F || CharacterSet.controlCharacters.contains(scalar) {
                throw .invalidRequestStructure(details: "simready_invalid_\(label):control_char")
            }
            if CharacterSet.whitespacesAndNewlines.contains(scalar) {
                throw .invalidRequestStructure(details: "simready_invalid_\(label):whitespace")
            }
            if forbiddenScalars.contains(scalar) {
                throw .invalidRequestStructure(details: "simready_invalid_\(label):forbidden_char")
            }
        }
    }
}

private enum SimReadyPackagingFieldKey: String, CodingKey {
    case path, relativePath, file, name, size, sizeBytes, bytes, byteSize
    case relativePathSnake = "relative_path", sizeBytesSnake = "size_bytes", byteSizeSnake = "byte_size"

    static let pathKeys: [Self] = [.path, .relativePath, .relativePathSnake, .file, .name]
    static let sizeKeys: [Self] = [.size, .sizeBytes, .sizeBytesSnake, .bytes, .byteSize, .byteSizeSnake]

    static func decodeSize(from container: KeyedDecodingContainer<Self>) throws -> Int {
        for key in sizeKeys {
            if let value = try container.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        return 0
    }
}

private struct SimReadyPackagingEntry: Sendable, Equatable, Decodable {
    let path: String
    let size: Int

    init(path: String, size: Int) { (self.path, self.size) = (path, size) }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: SimReadyPackagingFieldKey.self)
        var resolvedPath: String?
        for key in SimReadyPackagingFieldKey.pathKeys {
            if let value = try container.decodeIfPresent(String.self, forKey: key) { resolvedPath = value; break }
        }
        guard let resolvedPath else {
            throw DecodingError.keyNotFound(
                SimReadyPackagingFieldKey.path,
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "missing path")
            )
        }
        self.path = resolvedPath
        self.size = try SimReadyPackagingFieldKey.decodeSize(from: container)
    }
}

private struct SimReadyPackagingSizeBox: Decodable {
    let size: Int
    init(from decoder: any Decoder) throws {
        self.size = try SimReadyPackagingFieldKey.decodeSize(
            from: decoder.container(keyedBy: SimReadyPackagingFieldKey.self)
        )
    }
}

private struct SimReadyPackagingEntryList: Decodable {
    let entries: [SimReadyPackagingEntry]

    init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let list = try? single.decode([SimReadyPackagingEntry].self) { self.entries = list; return }
        if let sizeMap = try? single.decode([String: Int].self) {
            self.entries = sizeMap.keys.sorted().map { SimReadyPackagingEntry(path: $0, size: sizeMap[$0] ?? 0) }
            return
        }
        if let boxMap = try? single.decode([String: SimReadyPackagingSizeBox].self) {
            self.entries = boxMap.keys.sorted().map { SimReadyPackagingEntry(path: $0, size: boxMap[$0]?.size ?? 0) }
            return
        }
        throw DecodingError.dataCorruptedError(in: single, debugDescription: "unsupported packaging list")
    }
}

private struct SimReadyPackagingDocument: Decodable {
    let entries: [SimReadyPackagingEntry]
    private enum CodingKeys: String, CodingKey { case files, entries, assets, contents }

    init(from decoder: any Decoder) throws {
        if let container = try? decoder.container(keyedBy: CodingKeys.self) {
            for key in [CodingKeys.files, .entries, .assets, .contents] where container.contains(key) {
                self.entries = try container.decode(SimReadyPackagingEntryList.self, forKey: key).entries
                return
            }
            self.entries = []
            return
        }
        self.entries = try decoder.singleValueContainer().decode([SimReadyPackagingEntry].self)
    }
}

private struct SimReadyPackagingPlan: Sendable, Equatable {
    let fetchPaths: [String]
    let skippedEntries: [SimReadyPackagingEntry]
    let skippedBytes: Int
}

private enum SimReadyPackagingParser {
    static func classify(_ data: Data, options: SimReadyStreamOptions) throws(BasaltError) -> SimReadyPackagingPlan {
        guard data.count <= options.limits.maxTransferBytes else {
            throw .contextLengthExceeded(maxTokens: options.limits.maxTransferBytes, requested: data.count)
        }
        let document: SimReadyPackagingDocument
        do {
            document = try JSONDecoder().decode(SimReadyPackagingDocument.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "simready_invalid_packaging_json")
        }
        guard document.entries.count <= options.limits.maxArchiveEntries else {
            throw .contextLengthExceeded(maxTokens: options.limits.maxArchiveEntries, requested: document.entries.count)
        }
        return try partitionEntries(document.entries, options: options)
    }

    static func isBinaryUSDPath(_ path: String) -> Bool {
        let lower = path.lowercased()
        return lower.hasSuffix(".usd") || lower.hasSuffix(".usdc") || lower.hasSuffix(".usdz")
    }

    private static func partitionEntries(
        _ entries: [SimReadyPackagingEntry],
        options: SimReadyStreamOptions
    ) throws(BasaltError) -> SimReadyPackagingPlan {
        var seen: Set<String> = []
        var fetchPaths: [String] = []
        var skippedEntries: [SimReadyPackagingEntry] = []
        var skippedBytes = 0
        for entry in entries {
            let normalized = try SimReadyPathValidator.validateRelativePath(entry.path).joined(separator: "/")
            guard entry.size >= 0 else {
                throw .invalidRequestStructure(details: "simready_packaging_negative_size:\(normalized)")
            }
            guard seen.insert(normalized).inserted else { continue }
            if isEligibleForFetch(normalized, options: options) {
                fetchPaths.append(normalized)
            } else {
                let (nextSkipped, overflow) = skippedBytes.addingReportingOverflow(entry.size)
                guard !overflow else { throw .invalidRequestStructure(details: "simready_packaging_size_overflow") }
                skippedBytes = nextSkipped
                skippedEntries.append(SimReadyPackagingEntry(path: normalized, size: entry.size))
            }
        }
        return SimReadyPackagingPlan(fetchPaths: fetchPaths, skippedEntries: skippedEntries, skippedBytes: skippedBytes)
    }

    private static func isEligibleForFetch(_ path: String, options: SimReadyStreamOptions) -> Bool {
        let lower = path.lowercased()
        if lower.hasSuffix(".usda") { return true }
        if lower == "packaging.json" || lower == ".metadata/metadata.json" { return true }
        if lower.hasPrefix(".metadata/"), lower.hasSuffix(".json") { return true }
        if lower.hasPrefix(".thumbs/"), isThumbnailImage(lower) { return options.includeThumbnail }
        if isBinaryUSDPath(lower) { return options.includeGeometryUSD }
        return false
    }

    private static func isThumbnailImage(_ lowerPath: String) -> Bool {
        lowerPath.hasSuffix(".png") || lowerPath.hasSuffix(".jpg")
            || lowerPath.hasSuffix(".jpeg") || lowerPath.hasSuffix(".webp")
    }
}
