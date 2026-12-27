import Foundation

public struct LocalCachedModel: Sendable, Codable, Equatable {
    public let id: String
    public let sizeBytes: Int64
    public let sizeHuman: String
    public let modifiedAt: Date?
    public let path: String
    public let author: String?
    public let quantization: String?
    public let bitWidth: Double?
    public let parameterBillions: Double?

    enum CodingKeys: String, CodingKey {
        case id
        case sizeBytes = "size_bytes"
        case sizeHuman = "size_human"
        case modifiedAt = "modified_at"
        case path
        case author
        case quantization
        case bitWidth = "bit_width"
        case parameterBillions = "parameter_billions"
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
        self.bitWidth = extracted.bitWidth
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
        self.bitWidth = facets.bitWidth
        self.parameterBillions = facets.parameterBillions
    }

    public var facets: ModelDescriptorFacets {
        var metadata = ModelFacetMetadata(sizeBytes: sizeBytes, modifiedAt: modifiedAt)
        metadata.author = author
        var extracted = ModelFacetExtractor.extract(id: id, metadata: metadata)
        if let bitWidth {
            extracted.bitWidth = bitWidth
            extracted.quantizationAliases = extracted.quantizationAliases.filter {
                !$0.hasSuffix("bit") && !$0.hasSuffix("bpw")
            }
            extracted.quantizationAliases.insert("\(ModelDescriptorFacets.trimDecimal(bitWidth))bit", at: 0)
        }
        if let quantization {
            extracted.quantization = quantization
            let norm = ModelFacetExtractor.normalizeQuantToken(quantization)
            if !extracted.quantizationAliases.contains(norm) {
                extracted.quantizationAliases.insert(norm, at: 0)
            }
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
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: root.path) else {
            return []
        }
        let scanned: [(model: LocalCachedModel, facets: ModelDescriptorFacets)] = entries
            .filter { $0.hasPrefix("models--") }
            .map { dir in
                let repoId = canonicalRepoId(from: dir)
                let modelURL = root.appendingPathComponent(dir)
                let stats = directoryStats(at: modelURL)
                let sizeHuman = ByteCountFormatter.string(fromByteCount: stats.sizeBytes, countStyle: .file)
                let localCfg = localConfig(forModelRoot: modelURL, repoId: repoId, root: root)
                let facets = ModelFacetExtractor.extract(
                    id: repoId,
                    config: localCfg,
                    metadata: ModelFacetMetadata(sizeBytes: stats.sizeBytes, modifiedAt: stats.modifiedAt)
                )
                let model = LocalCachedModel(
                    id: repoId,
                    sizeBytes: stats.sizeBytes,
                    sizeHuman: sizeHuman,
                    modifiedAt: stats.modifiedAt,
                    path: modelURL.path,
                    facets: facets
                )
                return (model, facets)
            }
            .sorted { $0.model.id < $1.model.id }
        return ModelFilterMatcher.filterAndSort(
            scanned,
            by: filter,
            ramBudgetBytes: ramBudgetBytes,
            facets: \.facets
        ).map(\.model)
    }

    public static func localConfig(
        forModelRoot modelURL: URL,
        repoId: String,
        root: URL = ModelCache.root
    ) -> [String: Any]? {
        if let resolved = resolve(repoId: repoId, root: root), let cfg = inspectConfig(at: resolved) {
            return cfg
        }
        let snapshotsDir = modelURL.appendingPathComponent("snapshots")
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: nil
        ) else {
            return nil
        }
        for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            if let cfg = inspectConfig(at: entry) {
                return cfg
            }
        }
        return nil
    }

    private static func directoryStats(at url: URL) -> (sizeBytes: Int64, modifiedAt: Date?) {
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
            let target = entry.resolvingSymlinksInPath().standardizedFileURL
            guard let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]) else {
                continue
            }
            if let modified = values.contentModificationDate, latestDate.map({ modified > $0 }) ?? true {
                latestDate = modified
            }
            guard values.isRegularFile == true, visitedTargets.insert(target.path).inserted else {
                continue
            }
            if let size = values.fileSize {
                totalBytes += Int64(size)
            }
        }
        return (totalBytes, latestDate)
    }
}
