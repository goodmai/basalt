import Foundation

public enum ModelRegistrySource: String, Codable, Sendable, Equatable, CaseIterable {
    case huggingFace = "hf"
    case modelScope = "ms"
    case local = "local"

    public init?(parsing raw: String) {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "hf", "huggingface", "hugging-face": self = .huggingFace
        case "ms", "modelscope", "model-scope": self = .modelScope
        case "local": self = .local
        default: return nil
        }
    }
}

public enum BinarySizeFormatter {
    private static let kib: Double = 1024.0
    private static let mib: Double = 1024.0 * 1024.0
    private static let gib: Double = 1024.0 * 1024.0 * 1024.0

    public static func format(_ bytes: Int64) -> String {
        let clamped = max(0, bytes)
        let value = Double(clamped)
        if value >= gib {
            return String(format: "%.2f GiB", value / gib)
        }
        if value >= mib {
            return String(format: "%.1f MiB", value / mib)
        }
        if value >= kib {
            return String(format: "%.1f KiB", value / kib)
        }
        return "\(clamped) B"
    }
}

public enum HubMirrorError: Error, Sendable, Equatable, LocalizedError {
    case invalidMirrorURL(String)
    case invalidRepoId(String)
    case invalidRelativePath(String)
    case httpFailure(statusCode: Int, resource: String)
    case invalidResponse(String)

    public var errorDescription: String? {
        switch self {
        case .invalidMirrorURL(let raw):
            "Invalid mirror URL '\(raw)': expected http:// or https:// with a valid host"
        case .invalidRepoId(let repo):
            "Invalid repository ID '\(repo)': expected org/name"
        case .invalidRelativePath(let path):
            "Invalid repository file path '\(path)'"
        case .httpFailure(let code, let resource):
            "Registry request failed with HTTP \(code) for \(resource)"
        case .invalidResponse(let detail):
            "Invalid registry response: \(detail)"
        }
    }
}

public struct HubMirrorConfig: Sendable, Equatable, Codable {
    public static let defaultHFEndpoint = "https://huggingface.co"
    public static let defaultMSEndpoint = "https://modelscope.cn"
    public static let defaultMetadataTimeoutSeconds: TimeInterval = 45.0

    public let hfMirrorURL: String?
    public let msMirrorURL: String?
    public let metadataTimeoutSeconds: TimeInterval

    public init(
        hfMirrorURL: String? = nil,
        msMirrorURL: String? = nil,
        metadataTimeoutSeconds: TimeInterval = HubMirrorConfig.defaultMetadataTimeoutSeconds
    ) {
        self.hfMirrorURL = Self.normalizedOptional(hfMirrorURL)
        self.msMirrorURL = Self.normalizedOptional(msMirrorURL)
        let safeTimeout = metadataTimeoutSeconds.isFinite ? max(15.0, min(300.0, metadataTimeoutSeconds)) : Self.defaultMetadataTimeoutSeconds
        self.metadataTimeoutSeconds = safeTimeout
    }

    public static func resolved(
        hfOverride: String? = nil,
        msOverride: String? = nil,
        environment: BasaltEnvironment = .live
    ) throws(HubMirrorError) -> HubMirrorConfig {
        let hf = normalizedOptional(hfOverride) ?? environment.hfEndpoint
        let ms = normalizedOptional(msOverride) ?? environment.msEndpoint
        if let hf { try validateBaseURL(hf) }
        if let ms { try validateBaseURL(ms) }
        return HubMirrorConfig(hfMirrorURL: hf, msMirrorURL: ms)
    }

    public var effectiveHFEndpoint: String {
        hfMirrorURL ?? Self.defaultHFEndpoint
    }

    public var effectiveMSEndpoint: String {
        msMirrorURL ?? Self.defaultMSEndpoint
    }

    public func hfResolveURL(repoId: String, revision: String = "main", path: String) throws(HubMirrorError) -> URL {
        try Self.validateRepoId(repoId)
        try Self.validateRelativePath(path)
        let encodedRev = revision.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? revision
        let encodedPath = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
        guard let url = URL(string: "\(effectiveHFEndpoint)/\(repoId)/resolve/\(encodedRev)/\(encodedPath)") else {
            throw .invalidMirrorURL(effectiveHFEndpoint)
        }
        return url
    }

    public func msSearchURL(query: String, limit: Int) throws(HubMirrorError) -> URL {
        guard var components = URLComponents(string: "\(effectiveMSEndpoint)/api/v1/dolphin/models") else {
            throw .invalidMirrorURL(effectiveMSEndpoint)
        }
        components.queryItems = [
            URLQueryItem(name: "PageSize", value: String(max(1, min(100, limit)))),
            URLQueryItem(name: "PageNumber", value: "1"),
            URLQueryItem(name: "Name", value: query),
        ]
        guard let url = components.url else { throw .invalidMirrorURL(effectiveMSEndpoint) }
        return url
    }

    public func msFilesURL(repoId: String, revision: String = "master") throws(HubMirrorError) -> URL {
        try Self.validateRepoId(repoId)
        guard var components = URLComponents(string: "\(effectiveMSEndpoint)/api/v1/models/\(repoId)/repo/files") else {
            throw .invalidMirrorURL(effectiveMSEndpoint)
        }
        components.queryItems = [
            URLQueryItem(name: "Revision", value: revision),
            URLQueryItem(name: "Recursive", value: "True"),
        ]
        guard let url = components.url else { throw .invalidMirrorURL(effectiveMSEndpoint) }
        return url
    }

    public func msResolveURL(repoId: String, revision: String = "master", path: String) throws(HubMirrorError) -> URL {
        try Self.validateRepoId(repoId)
        try Self.validateRelativePath(path)
        let encodedRev = revision.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? revision
        let encodedPath = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
        guard let url = URL(string: "\(effectiveMSEndpoint)/models/\(repoId)/resolve/\(encodedRev)/\(encodedPath)") else {
            throw .invalidMirrorURL(effectiveMSEndpoint)
        }
        return url
    }

    public static func validateBaseURL(_ raw: String) throws(HubMirrorError) {
        guard let url = URL(string: raw),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else {
            throw .invalidMirrorURL(raw)
        }
    }

    public static func validateRepoId(_ repoId: String) throws(HubMirrorError) {
        let parts = repoId.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ part in
            !part.isEmpty && !part.hasPrefix(".") && !part.contains("..") && part.count <= 96
                && part.unicodeScalars.allSatisfy { ($0.isASCII && CharacterSet.alphanumerics.contains($0)) || "-_.".unicodeScalars.contains($0) }
        }) else {
            throw .invalidRepoId(repoId)
        }
    }

    public static func validateRelativePath(_ path: String) throws(HubMirrorError) {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !path.isEmpty, !path.contains("\\"), !path.contains("\0"),
              parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            throw .invalidRelativePath(path)
        }
    }

    private static func normalizedOptional(_ raw: String?) -> String? {
        guard var trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        while trimmed.hasSuffix("/") { trimmed.removeLast() }
        return trimmed.isEmpty ? nil : trimmed
    }
}

public struct ModelScopeModelSummary: Codable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let downloads: Int
    public let likes: Int
    public let source: ModelRegistrySource
    public let alreadyDownloaded: Bool
    public var modifiedAt: Date? = nil
    public var createdAt: Date? = nil
    public var sizeBytes: Int64? = nil
    public var tags: [String] = []

    enum CodingKeys: String, CodingKey {
        case id, name, downloads, likes, source, alreadyDownloaded
        case modifiedAt, createdAt, sizeBytes, tags
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        downloads = try c.decode(Int.self, forKey: .downloads)
        likes = try c.decode(Int.self, forKey: .likes)
        source = try c.decode(ModelRegistrySource.self, forKey: .source)
        alreadyDownloaded = try c.decode(Bool.self, forKey: .alreadyDownloaded)
        modifiedAt = try c.decodeIfPresent(Date.self, forKey: .modifiedAt)
        createdAt = try c.decodeIfPresent(Date.self, forKey: .createdAt)
        sizeBytes = try c.decodeIfPresent(Int64.self, forKey: .sizeBytes)
        tags = try c.decodeIfPresent([String].self, forKey: .tags) ?? []
    }

    public init(
        id: String,
        name: String,
        downloads: Int = 0,
        likes: Int = 0,
        source: ModelRegistrySource = .modelScope,
        alreadyDownloaded: Bool = false
    ) {
        self.id = id
        self.name = name
        self.downloads = downloads
        self.likes = likes
        self.source = source
        self.alreadyDownloaded = alreadyDownloaded
    }
}

public struct ModelScopeFileEntry: Codable, Sendable, Equatable {
    public let path: String
    public let sizeBytes: Int64
    public let sha256: String?
    public let isDirectory: Bool

    public var sizeHuman: String { BinarySizeFormatter.format(sizeBytes) }

    public init(path: String, sizeBytes: Int64, sha256: String? = nil, isDirectory: Bool = false) {
        self.path = path
        self.sizeBytes = max(0, sizeBytes)
        self.sha256 = sha256
        self.isDirectory = isDirectory
    }
}

public actor ModelScopeHubClient {
    private let config: HubMirrorConfig
    private let session: URLSession
    private let token: String?

    public init(
        config: HubMirrorConfig = HubMirrorConfig(),
        configuration: URLSessionConfiguration = .default,
        token: String? = nil
    ) {
        self.config = config
        self.token = token
        let copied = configuration
        copied.timeoutIntervalForRequest = config.metadataTimeoutSeconds
        copied.timeoutIntervalForResource = 24 * 3600
        self.session = URLSession(configuration: copied)
    }

    public func searchModels(
        query: String,
        limit: Int = 20,
        localInventory: Set<String> = []
    ) async throws(HubMirrorError) -> [ModelScopeModelSummary] {
        let url = try config.msSearchURL(query: query, limit: limit)
        let data = try await performGET(url: url, resource: "search:\(query)")
        return try Self.parseSearchResponse(data, localInventory: localInventory)
    }

    public func listFiles(
        repoId: String,
        revision: String = "master"
    ) async throws(HubMirrorError) -> [ModelScopeFileEntry] {
        let url = try config.msFilesURL(repoId: repoId, revision: revision)
        let data = try await performGET(url: url, resource: repoId)
        return try Self.parseFileTreeResponse(data)
    }

    public func fetchModelCard(
        repoId: String,
        revision: String = "master"
    ) async throws(HubMirrorError) -> String {
        let url = try config.msResolveURL(repoId: repoId, revision: revision, path: "README.md")
        let data = try await performGET(url: url, resource: "\(repoId)/README.md")
        return String(decoding: data, as: UTF8.self)
    }

    public nonisolated func resolveDownloadURL(
        repoId: String,
        revision: String = "master",
        path: String
    ) throws(HubMirrorError) -> URL {
        try config.msResolveURL(repoId: repoId, revision: revision, path: path)
    }

    public static func selectFiles(
        from entries: [ModelScopeFileEntry],
        requestedFiles: [String] = []
    ) -> [ModelScopeFileEntry] {
        let files = entries.filter { !$0.isDirectory }
        if !requestedFiles.isEmpty {
            let wanted = Set(requestedFiles)
            var picked = files.filter { wanted.contains($0.path) }
            let pickedGGUF = picked.contains { $0.path.lowercased().hasSuffix(".gguf") }
            if pickedGGUF {
                for entry in files where isMMProj(entry.path) && !picked.contains(entry) {
                    picked.append(entry)
                }
            }
            return picked
        }
        return files.filter { entry in
            let lower = entry.path.lowercased()
            return lower.hasSuffix(".safetensors")
                || lower.hasSuffix(".json")
                || lower.hasSuffix(".jinja")
                || lower.hasSuffix(".model")
                || lower.hasSuffix(".tiktoken")
                || lower.hasSuffix(".txt")
        }
    }

    public static func parseSearchResponse(
        _ data: Data,
        localInventory: Set<String> = []
    ) throws(HubMirrorError) -> [ModelScopeModelSummary] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw .invalidResponse("root is not a JSON object")
        }
        let container = (root["Data"] as? [String: Any]) ?? root
        let rawList = (container["Models"] as? [[String: Any]])
            ?? (container["Model"] as? [[String: Any]])
            ?? (container["models"] as? [[String: Any]])
            ?? []
        return rawList.compactMap { item -> ModelScopeModelSummary? in
            let path = (item["Path"] as? String) ?? (item["Namespace"] as? String)
            let name = (item["Name"] as? String) ?? (item["name"] as? String)
            let explicitId = item["id"] as? String
            let id: String
            if let explicitId, explicitId.contains("/") {
                id = explicitId
            } else if let path, let name, !path.isEmpty, !name.isEmpty {
                id = "\(path)/\(name)"
            } else {
                return nil
            }
            let downloads = (item["Downloads"] as? Int) ?? (item["downloads"] as? Int) ?? 0
            let likes = (item["Stars"] as? Int) ?? (item["Likes"] as? Int) ?? (item["likes"] as? Int) ?? 0
            let modifiedAt = parseTimestamp(
                item["LastUpdatedTime"] ?? item["GmtModified"] ?? item["lastUpdatedTime"] ?? item["lastModified"]
            )
            let createdAt = parseTimestamp(
                item["CreatedTime"] ?? item["GmtCreate"] ?? item["createdTime"] ?? item["createdAt"]
            )
            let sizeBytes = parseByteCount(item["Size"] ?? item["ModelSize"] ?? item["TotalFileSize"] ?? item["sizeBytes"])
            let tags = parseTags(item["Tags"] ?? item["tags"])
            var summary = ModelScopeModelSummary(
                id: id,
                name: name ?? id,
                downloads: downloads,
                likes: likes,
                source: .modelScope,
                alreadyDownloaded: localInventory.contains(id)
            )
            summary.modifiedAt = modifiedAt
            summary.createdAt = createdAt
            summary.sizeBytes = sizeBytes
            summary.tags = tags
            return summary
        }
    }

    public static func parseFileTreeResponse(_ data: Data) throws(HubMirrorError) -> [ModelScopeFileEntry] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw .invalidResponse("file tree root is not a JSON object")
        }
        let container = (root["Data"] as? [String: Any]) ?? root
        let rawFiles = (container["Files"] as? [[String: Any]]) ?? (container["files"] as? [[String: Any]]) ?? []
        var entries: [ModelScopeFileEntry] = []
        for item in rawFiles {
            guard let path = (item["Path"] as? String) ?? (item["Name"] as? String),
                  (try? HubMirrorConfig.validateRelativePath(path)) != nil else {
                continue
            }
            let typeStr = ((item["Type"] as? String) ?? "blob").lowercased()
            let size = (item["Size"] as? Int64) ?? (item["Size"] as? Int).map(Int64.init) ?? 0
            let sha = (item["Sha256"] as? String) ?? (item["sha256"] as? String)
            entries.append(ModelScopeFileEntry(path: path, sizeBytes: size, sha256: sha, isDirectory: typeStr == "tree"))
        }
        return entries
    }

    private func performGET(url: URL, resource: String) async throws(HubMirrorError) -> Data {
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = config.metadataTimeoutSeconds
        if let token, !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        do {
            let (data, response) = try await session.data(for: req)
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200 ... 299).contains(code) else {
                throw HubMirrorError.httpFailure(statusCode: code, resource: resource)
            }
            return data
        } catch let error as HubMirrorError {
            throw error
        } catch {
            throw .invalidResponse(error.localizedDescription)
        }
    }

    private static func isMMProj(_ path: String) -> Bool {
        let name = (path as NSString).lastPathComponent.lowercased()
        return name.contains("mmproj") && name.hasSuffix(".gguf")
    }
}

extension ModelScopeModelSummary {
    public var facets: ModelDescriptorFacets {
        ModelFacetExtractor.extract(
            id: id,
            tags: tags,
            metadata: ModelFacetMetadata(
                sizeBytes: sizeBytes,
                modifiedAt: modifiedAt,
                createdAt: createdAt,
                downloads: downloads,
                likes: likes
            )
        )
    }
}

extension ModelScopeHubClient {
    public static func validateFilter(_ filter: ModelFilterQuery) throws(HubMirrorError) {
        if filter.sizeBytes != nil || filter.sort == .size {
            throw .invalidResponse("ModelScope listing lacks byte-size metadata; remove --size / --sort size")
        }
    }

    public func searchModels(
        filter: ModelFilterQuery,
        localInventory: Set<String> = [],
        ramBudgetBytes: Int64? = nil
    ) async throws(HubMirrorError) -> [ModelScopeModelSummary] {
        try Self.validateFilter(filter)
        let requestedLimit = min(max(filter.limit ?? 20, 1), 100)
        let fetchLimit = filter.needsClientSideFiltering
            ? min(max(requestedLimit * 4, 40), 100)
            : requestedLimit
        let raw = try await searchModels(
            query: filter.searchForPushdown ?? "",
            limit: fetchLimit,
            localInventory: localInventory
        )
        var effective = filter
        effective.limit = requestedLimit
        return ModelFilterMatcher.filterAndSort(
            raw,
            by: effective,
            ramBudgetBytes: ramBudgetBytes,
            facets: \.facets
        )
    }

    private static func parseTimestamp(_ raw: Any?) -> Date? {
        guard let raw else { return nil }
        if let str = raw as? String {
            if let iso = ModelFilterParsers.parseISO8601(str) { return iso }
            if let num = Double(str), num.isFinite, num > 0 {
                return Date(timeIntervalSince1970: num > 100_000_000_000 ? num / 1_000.0 : num)
            }
            return nil
        }
        if let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() {
            let val = num.doubleValue
            guard val.isFinite, val > 0 else { return nil }
            return Date(timeIntervalSince1970: val > 100_000_000_000 ? val / 1_000.0 : val)
        }
        return nil
    }

    private static func parseByteCount(_ raw: Any?) -> Int64? {
        guard let raw else { return nil }
        if let n = raw as? Int64, n > 0 { return n }
        if let n = raw as? Int, n > 0 { return Int64(n) }
        if let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() {
            let v = num.int64Value
            return v > 0 ? v : nil
        }
        return nil
    }

    private static func parseTags(_ raw: Any?) -> [String] {
        if let arr = raw as? [String] { return arr }
        if let dicts = raw as? [[String: Any]] {
            return dicts.compactMap { ($0["Name"] as? String) ?? ($0["name"] as? String) }
        }
        return []
    }
}
