import BasaltCore
import CryptoKit
import Foundation

private enum SimReadyLivePaths {
    static let packagingJSON = "com.nvidia.simready.packaging.json"
    static let defaultBOMName = "com.nvidia.simready.packaging.bom.json"
    static let baseUSDA = "simready_usd/payloads/base.usda"
    static let physicsUSDA = "simready_usd/payloads/Physics/physics.usda"
    static let newtonUSDA = "simready_usd/payloads/Newton/enabled.usda"
    static let legacyMetadataJSON = ".metadata/metadata.json"
    static let defaultGeometryUSD = "simready_usd/payloads/geometries.usd"
}

extension SimReadyOpenUSDAdapter {
    func recordLegacyPackagingPlan(
        data: Data,
        accounting: inout SimReadyByteAccounting
    ) throws(BasaltError) -> SimReadyPackagingPlan {
        try accounting.recordFetched(path: "packaging.json", bytes: data.count, kind: .metadata)
        let plan = try SimReadyPackagingParser.classify(data, options: options)
        for skipped in plan.skippedEntries {
            try accounting.recordSkipped(path: skipped.path, declaredBytes: skipped.size)
        }
        return plan
    }

    func fetchAutoAsset(
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> SimReadyFetchedAsset {
        if let livePkg = try await performFetch(
            relativePath: SimReadyLivePaths.packagingJSON, required: false, context: context, accounting: &accounting
        ) {
            return try await fetchLiveNVIDIAAsset(
                context: context, accounting: &accounting, prefetchedPackaging: livePkg, prefetchedBaseUSDA: nil
            )
        }
        if let legacyPkg = try await performFetch(
            relativePath: "packaging.json", required: false, context: context, accounting: &accounting
        ) {
            return try await fetchLegacyAsset(context: context, accounting: &accounting, prefetchedPackaging: legacyPkg)
        }
        if let liveBase = try await performFetch(
            relativePath: SimReadyLivePaths.baseUSDA, required: false, context: context, accounting: &accounting
        ) {
            return try await fetchLiveNVIDIAAsset(
                context: context,
                accounting: &accounting,
                prefetchedPackaging: nil,
                prefetchedBaseUSDA: liveBase,
                skipPackagingFetch: true
            )
        }
        return try await fetchLegacyAsset(
            context: context, accounting: &accounting, prefetchedPackaging: nil, skipPackagingFetch: true
        )
    }

    func fetchLiveNVIDIAAsset(
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        prefetchedPackaging: Data?,
        prefetchedBaseUSDA: Data?,
        skipPackagingFetch: Bool = false
    ) async throws(BasaltError) -> SimReadyFetchedAsset {
        var verified: [String: String] = [:]
        let pkg = try await loadLivePackaging(
            prefetched: prefetchedPackaging,
            skipFetch: skipPackagingFetch,
            context: context,
            accounting: &accounting
        )
        let bom = try await loadLiveBOM(
            manifest: pkg, context: context, accounting: &accounting, verified: &verified
        )
        let baseUSDA = try await loadLiveBaseUSDA(
            prefetched: prefetchedBaseUSDA, bom: bom, context: context, accounting: &accounting, verified: &verified
        )
        let physicsUSDA = try await loadLiveOptionalUSDA(
            path: SimReadyLivePaths.physicsUSDA, bom: bom, context: context, accounting: &accounting, verified: &verified
        )
        let newtonUSDA = try await loadLiveOptionalUSDA(
            path: SimReadyLivePaths.newtonUSDA, bom: bom, context: context, accounting: &accounting, verified: &verified
        )
        let metadataJSON = try await loadLiveOptionalMetadata(
            bom: bom, context: context, accounting: &accounting, verified: &verified
        )
        let thumbnail = try await loadLiveThumbnail(
            bom: bom, context: context, accounting: &accounting, verified: &verified
        )
        if options.includeGeometryUSD {
            try await loadLiveGeometries(bom: bom, context: context, accounting: &accounting, verified: &verified)
        }
        let manifest = try SimReadyUSDAParser.parse(
            assetID: context.normalizedAssetPath,
            baseUSDA: baseUSDA,
            physicsUSDA: physicsUSDA,
            newtonUSDA: newtonUSDA,
            metadataJSON: metadataJSON
        )
        return SimReadyFetchedAsset(
            manifest: manifest, accounting: accounting, thumbnailData: thumbnail, verifiedBOMDigests: verified
        )
    }

    private func loadLivePackaging(
        prefetched: Data?,
        skipFetch: Bool,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting
    ) async throws(BasaltError) -> SimReadyLivePackagingManifest? {
        let data: Data?
        if let prefetched {
            data = prefetched
        } else if skipFetch {
            data = nil
        } else {
            data = try await performFetch(
                relativePath: SimReadyLivePaths.packagingJSON, required: false, context: context, accounting: &accounting
            )
        }
        guard let data else { return nil }
        try accounting.recordFetched(path: SimReadyLivePaths.packagingJSON, bytes: data.count, kind: .metadata)
        return try SimReadyLivePackagingManifest.parse(data, limits: options.limits)
    }

    private func loadLiveBOM(
        manifest: SimReadyLivePackagingManifest?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) -> SimReadyPackagingPlan? {
        let bomName = manifest?.bomFilename ?? SimReadyLivePaths.defaultBOMName
        let bomPath = ".metadata/\(bomName)"
        guard let bomData = try await performFetch(
            relativePath: bomPath, required: false, context: context, accounting: &accounting
        ) else { return nil }
        try verifyIfExpected(bomData, path: bomPath, expectedHex: manifest?.expectedBOMSHA256, verified: &verified)
        try accounting.recordFetched(path: bomPath, bytes: bomData.count, kind: .metadata)
        let plan = try SimReadyPackagingParser.classify(bomData, options: options)
        for skipped in plan.skippedEntries {
            try accounting.recordSkipped(path: skipped.path, declaredBytes: skipped.size)
        }
        return plan
    }
}

extension SimReadyOpenUSDAdapter {
    private func loadLiveBaseUSDA(
        prefetched: Data?,
        bom: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) -> String {
        let path = SimReadyLivePaths.baseUSDA
        let data: Data
        if let prefetched {
            data = prefetched
        } else if let fetched = try await performFetch(
            relativePath: path, required: true, context: context, accounting: &accounting
        ) {
            data = fetched
        } else {
            throw .modelNotFound(identifier: "\(context.normalizedAssetPath)/\(path)")
        }
        try verifyIfExpected(data, path: path, expectedHex: bom?.sha256ByPath[path], verified: &verified)
        guard let text = String(data: data, encoding: .utf8) else {
            throw .weightsCorrupted(path: path, reason: "simready_invalid_utf8_usda")
        }
        try accounting.recordFetched(path: path, bytes: data.count, kind: .usdaLayer)
        return text
    }

    private func loadLiveOptionalUSDA(
        path: String,
        bom: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) -> String? {
        if let bom, !bom.allPaths.contains(path) { return nil }
        guard let data = try await performFetch(
            relativePath: path, required: false, context: context, accounting: &accounting
        ) else { return nil }
        try verifyIfExpected(data, path: path, expectedHex: bom?.sha256ByPath[path], verified: &verified)
        guard let text = String(data: data, encoding: .utf8) else {
            throw .weightsCorrupted(path: path, reason: "simready_invalid_utf8_usda")
        }
        try accounting.recordFetched(path: path, bytes: data.count, kind: .usdaLayer)
        return text
    }

    private func loadLiveOptionalMetadata(
        bom: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) -> Data? {
        let path = SimReadyLivePaths.legacyMetadataJSON
        guard let bom, bom.allPaths.contains(path) else { return nil }
        guard let data = try await performFetch(
            relativePath: path, required: false, context: context, accounting: &accounting
        ) else { return nil }
        try verifyIfExpected(data, path: path, expectedHex: bom.sha256ByPath[path], verified: &verified)
        try accounting.recordFetched(path: path, bytes: data.count, kind: .metadata)
        return data
    }

    private func loadLiveThumbnail(
        bom: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) -> Data? {
        guard options.includeThumbnail else { return nil }
        let path = bom?.preferredLiveThumbnailPath()
            ?? "simready_usd/.thumbs/256x256/sm_\(context.assetName)_01.usd.png"
        guard let data = try await performFetch(
            relativePath: path, required: false, context: context, accounting: &accounting
        ) else { return nil }
        try verifyIfExpected(data, path: path, expectedHex: bom?.sha256ByPath[path], verified: &verified)
        try accounting.recordFetched(path: path, bytes: data.count, kind: .thumbnail)
        return data
    }

    private func loadLiveGeometries(
        bom: SimReadyPackagingPlan?,
        context: FetchContext,
        accounting: inout SimReadyByteAccounting,
        verified: inout [String: String]
    ) async throws(BasaltError) {
        let targets = bom.map { $0.fetchPaths.filter { SimReadyPackagingParser.isBinaryUSDPath($0) } }
            ?? [SimReadyLivePaths.defaultGeometryUSD]
        for target in targets {
            guard let data = try await performFetch(
                relativePath: target, required: false, context: context, accounting: &accounting
            ) else { continue }
            try verifyIfExpected(data, path: target, expectedHex: bom?.sha256ByPath[target], verified: &verified)
            try accounting.recordFetched(path: target, bytes: data.count, kind: .referencedAsset)
        }
    }

    private func verifyIfExpected(
        _ data: Data,
        path: String,
        expectedHex: String?,
        verified: inout [String: String]
    ) throws(BasaltError) {
        guard options.verifyBOMHashes, let expectedHex else { return }
        verified[path] = try SimReadyBOMDigestVerifier.verify(data, expectedHex: expectedHex, path: path)
    }
}

enum SimReadyBOMDigestVerifier {
    static func sha256Hex(of data: Data) -> String {
        CryptoKit.SHA256.hash(data: data).map {
            $0 < 16 ? "0" + String($0, radix: 16) : String($0, radix: 16)
        }.joined()
    }

    static func verify(_ data: Data, expectedHex: String, path: String) throws(BasaltError) -> String {
        let normalized = expectedHex.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard normalized.utf8.count == 64,
              normalized.utf8.allSatisfy({ (0x30 ... 0x39).contains($0) || (0x61 ... 0x66).contains($0) }) else {
            throw .weightsCorrupted(path: path, reason: "simready_invalid_bom_sha256_format")
        }
        let actual = sha256Hex(of: data)
        guard actual == normalized else {
            throw .weightsCorrupted(path: path, reason: "simready_bom_sha256_mismatch")
        }
        return actual
    }
}

struct SimReadyLivePackagingManifest: Sendable, Equatable {
    let bomFilename: String
    let expectedBOMSHA256: String?

    private struct RawManifest: Decodable {
        let metadata: [RawMetadataItem]?
    }

    private struct RawMetadataItem: Decodable {
        let name: String
        let hash: SimReadyPackagingHashBox?
    }

    static func parse(_ data: Data, limits: CorpusTransferLimits) throws(BasaltError) -> SimReadyLivePackagingManifest {
        guard data.count <= limits.maxTransferBytes else {
            throw .contextLengthExceeded(maxTokens: limits.maxTransferBytes, requested: data.count)
        }
        let raw: RawManifest
        do {
            raw = try JSONDecoder().decode(RawManifest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "simready_invalid_live_packaging_json")
        }
        let entries = raw.metadata ?? []
        let chosen = entries.first { $0.name.hasSuffix(".bom.json") } ?? entries.first
        guard let chosen else {
            return SimReadyLivePackagingManifest(bomFilename: SimReadyLivePaths.defaultBOMName, expectedBOMSHA256: nil)
        }
        let segments = try SimReadyPathValidator.validateRelativePath(chosen.name, label: "bom_filename")
        guard segments.count == 1 else {
            throw .invalidRequestStructure(details: "simready_invalid_bom_filename:nested_path")
        }
        return SimReadyLivePackagingManifest(bomFilename: segments[0], expectedBOMSHA256: chosen.hash?.sha256)
    }
}

struct SimReadyPackagingHashBox: Sendable, Equatable, Decodable {
    let sha256: String?
}

private enum SimReadyPackagingFieldKey: String, CodingKey {
    case path, relativePath, file, name, size, sizeBytes, bytes, byteSize, hash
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

struct SimReadyPackagingEntry: Sendable, Equatable, Decodable {
    let path: String
    let size: Int
    let sha256: String?

    init(path: String, size: Int, sha256: String? = nil) {
        (self.path, self.size, self.sha256) = (path, size, sha256)
    }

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
        self.sha256 = try container.decodeIfPresent(SimReadyPackagingHashBox.self, forKey: .hash)?.sha256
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
    private enum CodingKeys: String, CodingKey { case files, entries, assets, contents, items }

    init(from decoder: any Decoder) throws {
        if let container = try? decoder.container(keyedBy: CodingKeys.self) {
            for key in [CodingKeys.files, .entries, .assets, .contents, .items] where container.contains(key) {
                self.entries = try container.decode(SimReadyPackagingEntryList.self, forKey: key).entries
                return
            }
            self.entries = []
            return
        }
        self.entries = try decoder.singleValueContainer().decode([SimReadyPackagingEntry].self)
    }
}

struct SimReadyPackagingPlan: Sendable, Equatable {
    let fetchPaths: [String]
    let skippedEntries: [SimReadyPackagingEntry]
    let skippedBytes: Int
    let allPaths: Set<String>
    let sha256ByPath: [String: String]

    func preferredLiveThumbnailPath() -> String? {
        let thumbs256 = allPaths.filter { path in
            let lower = path.lowercased()
            return lower.hasPrefix("simready_usd/.thumbs/256x256/") && SimReadyPackagingParser.isThumbnailImage(lower)
        }.sorted()
        if let primary = thumbs256.first(where: { !$0.hasSuffix("_light.png") && !$0.hasSuffix("_transparent.png") }) {
            return primary
        }
        if let fallback256 = thumbs256.first { return fallback256 }
        return allPaths.filter { path in
            let lower = path.lowercased()
            return lower.hasPrefix("simready_usd/.thumbs/") && SimReadyPackagingParser.isThumbnailImage(lower)
        }.sorted().first
    }
}

enum SimReadyPackagingParser {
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

    static func isThumbnailImage(_ lowerPath: String) -> Bool {
        lowerPath.hasSuffix(".png") || lowerPath.hasSuffix(".jpg")
            || lowerPath.hasSuffix(".jpeg") || lowerPath.hasSuffix(".webp")
    }

    private static func partitionEntries(
        _ entries: [SimReadyPackagingEntry],
        options: SimReadyStreamOptions
    ) throws(BasaltError) -> SimReadyPackagingPlan {
        var seen: Set<String> = []
        var fetchPaths: [String] = []
        var skippedEntries: [SimReadyPackagingEntry] = []
        var sha256ByPath: [String: String] = [:]
        var skippedBytes = 0
        for entry in entries {
            let normalized = try SimReadyPathValidator.validateRelativePath(entry.path).joined(separator: "/")
            guard entry.size >= 0 else {
                throw .invalidRequestStructure(details: "simready_packaging_negative_size:\(normalized)")
            }
            guard seen.insert(normalized).inserted else { continue }
            if let digest = entry.sha256 { sha256ByPath[normalized] = digest }
            if isEligibleForFetch(normalized, options: options) {
                fetchPaths.append(normalized)
            } else {
                let (nextSkipped, overflow) = skippedBytes.addingReportingOverflow(entry.size)
                guard !overflow else { throw .invalidRequestStructure(details: "simready_packaging_size_overflow") }
                skippedBytes = nextSkipped
                skippedEntries.append(SimReadyPackagingEntry(path: normalized, size: entry.size))
            }
        }
        return SimReadyPackagingPlan(
            fetchPaths: fetchPaths,
            skippedEntries: skippedEntries,
            skippedBytes: skippedBytes,
            allPaths: seen,
            sha256ByPath: sha256ByPath
        )
    }

    private static func isEligibleForFetch(_ path: String, options: SimReadyStreamOptions) -> Bool {
        let lower = path.lowercased()
        if lower.hasSuffix(".usda") { return true }
        if lower == "packaging.json" || lower == SimReadyLivePaths.packagingJSON || lower == ".metadata/metadata.json" {
            return true
        }
        if lower.hasPrefix(".metadata/"), lower.hasSuffix(".json") { return true }
        if (lower.hasPrefix(".thumbs/") || lower.hasPrefix("simready_usd/.thumbs/")), isThumbnailImage(lower) {
            return options.includeThumbnail
        }
        if isBinaryUSDPath(lower) { return options.includeGeometryUSD }
        return false
    }
}
