import Darwin
import Foundation

public struct LocalCachedModel: Sendable, Codable, Equatable {
    public let id: String
    public let sizeBytes: Int64
    public let sizeHuman: String
    public let modifiedAt: Date?
    public let path: String
    public let author: String?
    public let quantization: String?
    public let quantizationAliases: [String]
    public let bitWidth: Double?
    public let effectiveBitsPerWeight: Double?
    public let parameterBillions: Double?

    enum CodingKeys: String, CodingKey {
        case id
        case sizeBytes = "size_bytes"
        case sizeHuman = "size_human"
        case modifiedAt = "modified_at"
        case path
        case author
        case quantization
        case quantizationAliases = "quantization_aliases"
        case bitWidth = "bit_width"
        case effectiveBitsPerWeight = "effective_bits_per_weight"
        case parameterBillions = "parameter_billions"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        sizeBytes = try c.decode(Int64.self, forKey: .sizeBytes)
        sizeHuman = try c.decode(String.self, forKey: .sizeHuman)
        modifiedAt = try c.decodeIfPresent(Date.self, forKey: .modifiedAt)
        path = try c.decode(String.self, forKey: .path)
        author = try c.decodeIfPresent(String.self, forKey: .author)
        let label = try c.decodeIfPresent(String.self, forKey: .quantization)
        let width = try c.decodeIfPresent(Double.self, forKey: .bitWidth)
        let aliases = try c.decodeIfPresent([String].self, forKey: .quantizationAliases)
        let legacy = aliases == nil && label == nil && width == nil ? ModelFacetExtractor.extract(id: id) : nil
        quantization = label ?? legacy?.quantization
        bitWidth = width ?? legacy?.bitWidth
        effectiveBitsPerWeight = try c.decodeIfPresent(Double.self, forKey: .effectiveBitsPerWeight)
        quantizationAliases = aliases ?? legacy?.quantizationAliases ?? []
        parameterBillions = try c.decodeIfPresent(Double.self, forKey: .parameterBillions)
    }

    public init(
        id: String,
        sizeBytes: Int64,
        sizeHuman: String,
        modifiedAt: Date?,
        path: String
    ) {
        let extracted = ModelFacetExtractor.extract(
            id: id,
            metadata: ModelFacetMetadata(sizeBytes: sizeBytes, modifiedAt: modifiedAt)
        )
        self.id = id
        self.sizeBytes = sizeBytes
        self.sizeHuman = sizeHuman
        self.modifiedAt = modifiedAt
        self.path = path
        self.author = extracted.author.isEmpty ? nil : extracted.author
        self.quantization = extracted.quantization
        self.quantizationAliases = extracted.quantizationAliases
        self.bitWidth = extracted.bitWidth
        self.effectiveBitsPerWeight = extracted.effectiveBitsPerWeight
        self.parameterBillions = extracted.parameterBillions
    }

    public init(
        id: String,
        sizeBytes: Int64,
        sizeHuman: String,
        modifiedAt: Date?,
        path: String,
        facets: ModelDescriptorFacets
    ) {
        self.id = id
        self.sizeBytes = sizeBytes
        self.sizeHuman = sizeHuman
        self.modifiedAt = modifiedAt
        self.path = path
        self.author = facets.author.isEmpty ? nil : facets.author
        self.quantization = facets.quantization
        self.quantizationAliases = facets.quantizationAliases
        self.bitWidth = facets.bitWidth
        self.effectiveBitsPerWeight = facets.effectiveBitsPerWeight
        self.parameterBillions = facets.parameterBillions
    }

    public var facets: ModelDescriptorFacets {
        var metadata = ModelFacetMetadata(sizeBytes: sizeBytes, modifiedAt: modifiedAt)
        metadata.author = author
        var extracted = ModelFacetExtractor.extract(id: id, metadata: metadata)
        extracted.quantization = quantization
        extracted.bitWidth = bitWidth
        extracted.effectiveBitsPerWeight = effectiveBitsPerWeight
        extracted.quantizationAliases = quantizationAliases
        if let width = extracted.formattedBitWidth, !quantizationAliases.contains(width + "bit") {
            extracted.quantizationAliases.insert(width + "bit", at: 0)
        }
        if let parameterBillions { extracted.parameterBillions = parameterBillions }
        return extracted
    }
}

extension ModelCache {
    public static func directorySize(at url: URL) -> Int64 {
        directoryStats(at: url).sizeBytes
    }

    public static func localModels(
        in root: URL = ModelCache.root,
        search: String? = nil
    ) -> [LocalCachedModel] {
        var filter = ModelFilterQuery()
        if let needle = search?.trimmingCharacters(in: .whitespacesAndNewlines), !needle.isEmpty {
            filter.search = needle
        }
        return localModels(in: root, filter: filter, ramBudgetBytes: nil)
    }

    public static func localModels(
        in root: URL = ModelCache.root,
        filter: ModelFilterQuery,
        ramBudgetBytes: Int64? = nil
    ) -> [LocalCachedModel] {
        ModelFilterMatcher.filterAndSort(
            localInventory(in: root),
            by: filter,
            ramBudgetBytes: ramBudgetBytes,
            facets: \.facets
        ).map { item in
            let bytes = item.facets.sizeBytes ?? 0
            return LocalCachedModel(
                id: item.facets.id,
                sizeBytes: bytes,
                sizeHuman: ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file),
                modifiedAt: item.facets.modifiedAt,
                path: item.path,
                facets: item.facets
            )
        }
    }

    package static func cachedModels(in root: URL, loadedId: String) -> [CachedModelInfo] {
        localInventory(in: root).map { item in
            CachedModelInfo(
                id: item.facets.id,
                sizeBytes: item.facets.sizeBytes ?? 0,
                isLoaded: item.facets.id == loadedId,
                facets: item.facets
            )
        }
    }

    private static func localInventory(in root: URL) -> [(path: String, facets: ModelDescriptorFacets)] {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: root.path) else {
            return []
        }
        let scanned: [(path: String, facets: ModelDescriptorFacets)] = entries.compactMap { dir in
            guard dir.hasPrefix("models--") else { return nil }
            let repoId = canonicalRepoId(from: dir)
            let modelURL = root.appendingPathComponent(dir)
            guard !repoId.isEmpty, HubPathContainment.isContainedDirectory(modelURL, under: root),
                  let repoPath = HubPathContainment.canonicalPath(modelURL.path) else { return nil }
            let stats = directoryStats(at: modelURL, repoPrefix: repoPath + "/")
            let config = localConfig(forModelRoot: modelURL, repoId: repoId, root: root)
            let facets = ModelFacetExtractor.extract(
                id: repoId,
                config: config,
                metadata: ModelFacetMetadata(sizeBytes: stats.sizeBytes, modifiedAt: stats.modifiedAt)
            )
            return (modelURL.path, facets)
        }
        return scanned.sorted { $0.facets.id < $1.facets.id }
    }
}

extension ModelCache {
    public static func localConfig(
        forModelRoot modelURL: URL,
        repoId _: String,
        root: URL = ModelCache.root
    ) -> [String: Any]? {
        guard HubPathContainment.isContainedDirectory(modelURL, under: root) else { return nil }
        let snapshotsDir = modelURL.appendingPathComponent("snapshots")
        guard HubPathContainment.isContainedDirectory(snapshotsDir, under: modelURL) else { return nil }
        let preferredRevision: String
        switch HubPathContainment.readRefRevision(
            at: modelURL.appendingPathComponent("refs/main"),
            under: modelURL
        ) {
        case .valid(let rev): preferredRevision = rev
        case .missing: preferredRevision = "main"
        case .invalid: return nil
        }
        let preferredDir = snapshotsDir.appendingPathComponent(preferredRevision)
        if let cfg = containedSnapshotConfig(at: preferredDir, under: snapshotsDir) {
            return cfg
        }
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: nil
        ) else {
            return nil
        }
        for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            if let cfg = containedSnapshotConfig(at: entry, under: snapshotsDir) {
                return cfg
            }
        }
        return nil
    }

    private static func containedSnapshotConfig(at snapshotDir: URL, under snapshotsDir: URL) -> [String: Any]? {
        guard HubPathContainment.isContainedDirectory(snapshotDir, under: snapshotsDir) else { return nil }
        if let cfg = inspectConfig(at: snapshotDir) { return cfg }
        for folder in quantFolders {
            let target = snapshotDir.appendingPathComponent(folder)
            if HubPathContainment.isContainedDirectory(target, under: snapshotDir),
               let cfg = inspectConfig(at: target) {
                return cfg
            }
        }
        return nil
    }

    package static func localModelSize(at path: String) -> Int64? {
        guard !path.isEmpty, !path.contains("\0"),
              let resolved = HubPathContainment.canonicalPath(path), resolved != "/" else {
            return nil
        }
        let url = URL(fileURLWithPath: resolved)
        guard let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey, .fileSizeKey]) else {
            return nil
        }
        if values.isRegularFile == true, let size = values.fileSize { return Int64(size) }
        guard values.isDirectory == true else { return nil }
        return directoryStats(at: url, repoPrefix: resolved + "/").sizeBytes
    }

    private static func directoryStats(at url: URL, repoPrefix: String? = nil) -> (sizeBytes: Int64, modifiedAt: Date?) {
        var latestDate = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
            options: []
        ) else {
            return (0, latestDate)
        }
        var visitedTargets = Set<String>()
        var totalBytes: Int64 = 0
        for case let entry as URL in enumerator {
            guard let path = HubPathContainment.canonicalPath(entry.path) else { continue }
            if let repoPrefix, !path.hasPrefix(repoPrefix),
               !HubPathContainment.isUnderHubBlobs(canonicalPath: path, directory: entry.deletingLastPathComponent()) {
                continue
            }
            let target = URL(fileURLWithPath: path)
            guard let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]) else {
                continue
            }
            if let modified = values.contentModificationDate, latestDate.map({ modified > $0 }) ?? true {
                latestDate = modified
            }
            guard values.isRegularFile == true, visitedTargets.insert(path).inserted else {
                continue
            }
            if let size = values.fileSize, size > 0 {
                totalBytes += min(Int64(size), Int64.max - totalBytes)
            }
        }
        return (totalBytes, latestDate)
    }
}
