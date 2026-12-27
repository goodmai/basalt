import Foundation
import HuggingFace

package struct HubPublishOptions: Sendable {
    package var repoId: String
    package var isPrivate: Bool
    package var commitMessage: String
    package var token: String?
    package var maxConcurrent: Int

    package init(
        repoId: String,
        isPrivate: Bool = false,
        commitMessage: String = "Upload MLX checkpoint via Basalt",
        token: String? = nil,
        maxConcurrent: Int = 3
    ) {
        self.repoId = repoId
        self.isPrivate = isPrivate
        self.commitMessage = commitMessage
        self.token = token
        self.maxConcurrent = maxConcurrent
    }
}

extension HuggingFaceHub {
    static func parseNativeRepoID(_ repoId: String) throws(HFError) -> HuggingFace::Repo.ID {
        let parts = repoId.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, isRepoId(repoId) else {
            throw .invalidRepoId(repoId)
        }
        return HuggingFace::Repo.ID(namespace: String(parts[0]), name: String(parts[1]))
    }

    nonisolated func makeNativeHubClient(token: String?, cacheRoot: URL = ModelCache.root) throws(HFError) -> HuggingFace::HubClient {
        guard let hostURL = URL(string: baseURL) else {
            throw .invalidURL
        }
        let provider: HuggingFace::TokenProvider = resolveToken(explicit: token).map { .fixed(token: $0) } ?? HuggingFace::TokenProvider.none
        let hubCache = HuggingFace::HubCache(cacheDirectory: cacheRoot)
        return HuggingFace::HubClient(
            session: session,
            host: hostURL,
            userAgent: "Basalt/1.0",
            tokenProvider: provider,
            cache: hubCache
        )
    }

    package func downloadSnapshotNative(
        repoId: String,
        subfolder: String? = nil,
        rootOnly: Bool = false,
        token: String? = nil,
        cacheRoot: URL = ModelCache.root,
        onFile: @escaping Progress
    ) async throws -> URL {
        let repo = try Self.parseNativeRepoID(repoId)
        let resolvedToken = resolveToken(explicit: token)
        let client = try makeNativeHubClient(token: resolvedToken, cacheRoot: cacheRoot)
        let details = try await modelDetails(repoId: repoId, token: resolvedToken)
        let targetName = subfolder.map { "\(repoId)/\($0)" } ?? repoId
        let downloadableList = HubRequest.downloadable(
            (details.siblings ?? []).map(\.rfilename),
            subfolder: subfolder,
            rootOnly: rootOnly
        )
        let downloadable = Set(downloadableList)
        guard !downloadable.isEmpty else {
            throw HFError.emptyDownload(targetName)
        }
        let globs = HubRequest.snapshotMatchingGlobs(downloadableList, subfolder: subfolder, rootOnly: rootOnly)
        let snapshotDir: URL
        do {
            snapshotDir = try await client.downloadSnapshot(
                of: repo,
                kind: .model,
                revision: "main",
                matching: globs,
                localFilesOnly: false,
                maxConcurrentDownloads: 8,
                progressHandler: nil
            ) { rows in
                for row in rows where downloadable.contains(row.path) {
                    let total = row.sizeBytes ?? 0
                    let done = Int64((Double(total) * row.fractionCompleted).rounded())
                    onFile(row.path, done, total)
                }
            }
        } catch {
            throw Self.mapNativeError(error, repoId: repoId)
        }
        let targetDir = subfolder.map { snapshotDir.appendingPathComponent($0) } ?? snapshotDir
        try HubResponse.validateSnapshot(at: targetDir, repoId: targetName)
        return targetDir
    }

    static func mapNativeError(_ error: any Error, repoId: String) -> any Error {
        if error is HFError || error is CancellationError { return error }
        if let http = error as? HuggingFace::HTTPClientError {
            if let code = http.statusCode, code == 401 || code == 403 {
                return HFError.unauthorized(repoId: repoId, statusCode: code)
            }
            return HFError.downloadFailed("\(repoId): \(http.description)")
        }
        return error
    }

    package static func shouldFallbackFromNativeDownload(_ error: any Error) -> Bool {
        if error is CancellationError || (error as? URLError)?.code == .cancelled { return false }
        if let hfError = error as? HFError { return hfError.isRetryable }
        return true
    }

    package func searchCatalog(
        query: String,
        limit: Int = 20
    ) async throws -> [HFModelInfo] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let bounded = min(max(limit, 1), 50)
        var components = URLComponents(string: "\(apiURL)/models")
        var items: [URLQueryItem] = [
            .init(name: "sort", value: "downloads"),
            .init(name: "direction", value: "-1"),
            .init(name: "limit", value: "\(bounded)"),
            .init(name: "filter", value: "mlx"),
        ]
        if !trimmed.isEmpty {
            items.append(.init(name: "search", value: trimmed))
        }
        components?.queryItems = items
        guard let url = components?.url else {
            throw HFError.invalidURL
        }
        let request = HubRequest.file(url, token: resolveToken())
        let (data, response) = try await session.data(for: request, delegate: HubAuthRedirects())
        state = HubState.reduce(state, .fetched(bytes: data.count))
        if let failure = HubResponse.apiFailure(
            status: (response as? HTTPURLResponse)?.statusCode,
            resource: trimmed.isEmpty ? "huggingface.co" : trimmed
        ) {
            throw failure
        }
        return try JSONDecoder().decode([HFModelInfo].self, from: data)
    }
}

extension HuggingFaceHub {
    struct PublishableFile: Sendable {
        let relativePath: String
        let url: URL
        let size: Int64
    }

    package func publishDirectory(
        at directory: URL,
        options: HubPublishOptions,
        onFile: @escaping Progress
    ) async throws -> HubPublishResult {
        let repo = try Self.parseNativeRepoID(options.repoId)
        let client = try makeNativeHubClient(token: options.token)
        let files = try Self.collectPublishableFiles(in: directory)
        guard !files.isEmpty else {
            throw HFError.modelNotFound(directory.path)
        }
        let visibility: HuggingFace::Repo.Visibility = options.isPrivate ? .private : .public
        let created = try await client.createRepo(
            kind: .model,
            name: repo.name,
            organization: repo.namespace,
            visibility: visibility,
            existOk: true
        )
        for item in files {
            onFile(item.relativePath, 0, item.size)
        }
        try await Self.uploadPublishableFiles(
            files,
            client: client,
            repo: repo,
            commitMessage: options.commitMessage,
            maxConcurrent: options.maxConcurrent,
            onFile: onFile
        )
        let totalBytes = files.reduce(Int64(0)) { $0 + $1.size }
        let resolvedURL = created.url.isEmpty ? "\(baseURL)/\(options.repoId)" : created.url
        return HubPublishResult(
            repoId: options.repoId,
            url: resolvedURL,
            uploadedFiles: files.count,
            totalBytes: totalBytes
        )
    }

    private static func uploadPublishableFiles(
        _ files: [PublishableFile],
        client: HuggingFace::HubClient,
        repo: HuggingFace::Repo.ID,
        commitMessage: String,
        maxConcurrent: Int,
        onFile: @escaping Progress
    ) async throws {
        let concurrency = max(1, maxConcurrent)
        try await withThrowingTaskGroup(of: (String, Int64).self) { group in
            var active = 0
            for item in files {
                while active >= concurrency {
                    if let (finishedPath, finishedSize) = try await group.next() {
                        onFile(finishedPath, finishedSize, finishedSize)
                        active -= 1
                    }
                }
                group.addTask {
                    _ = try await client.uploadFile(
                        item.url,
                        to: item.relativePath,
                        in: repo,
                        kind: .model,
                        branch: "main",
                        message: commitMessage
                    )
                    return (item.relativePath, item.size)
                }
                active += 1
            }
            for try await (finishedPath, finishedSize) in group {
                onFile(finishedPath, finishedSize, finishedSize)
            }
        }
    }

    static func collectPublishableFiles(in directory: URL) throws -> [PublishableFile] {
        let root = directory.standardizedFileURL
        let prefix = root.path.hasSuffix("/") ? root.path : root.path + "/"
        let allowedPrefixes = publishableAllowedPrefixes(for: root)
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey]
        ) else {
            return []
        }
        var result: [PublishableFile] = []
        for case let itemURL as URL in enumerator {
            let rel = itemURL.standardizedFileURL.path.hasPrefix(prefix)
                ? String(itemURL.standardizedFileURL.path.dropFirst(prefix.count))
                : itemURL.lastPathComponent
            if rel.split(separator: "/").contains(where: { $0.hasPrefix(".") }) {
                continue
            }
            let resolved = itemURL.resolvingSymlinksInPath().standardizedFileURL
            guard allowedPrefixes.contains(where: { resolved.path.hasPrefix($0) }) else {
                continue
            }
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: resolved.path, isDirectory: &isDir),
                  !isDir.boolValue else {
                continue
            }
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
            result.append(PublishableFile(relativePath: rel, url: resolved, size: size))
        }
        return result.sorted { $0.relativePath < $1.relativePath }
    }

    private static func publishableAllowedPrefixes(for root: URL) -> [String] {
        let canonicalRoot = root.resolvingSymlinksInPath().standardizedFileURL
        let rootPrefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        let snapshotsDir = canonicalRoot.deletingLastPathComponent()
        let repoDir = snapshotsDir.deletingLastPathComponent()
        if snapshotsDir.lastPathComponent == "snapshots", repoDir.lastPathComponent.hasPrefix("models--") {
            let blobsPath = repoDir.appendingPathComponent("blobs").path
            let blobsPrefix = blobsPath.hasSuffix("/") ? blobsPath : blobsPath + "/"
            return [rootPrefix, blobsPrefix]
        }
        return [rootPrefix]
    }
}

extension HFModelInfo {
    package var facets: ModelDescriptorFacets {
        var metadata = ModelFacetMetadata(
            sizeBytes: usedStorage ?? safetensors?.totalFileSize,
            modifiedAt: lastModified.flatMap(ModelFilterParsers.parseISO8601),
            createdAt: createdAt.flatMap(ModelFilterParsers.parseISO8601),
            downloads: downloads,
            likes: likes
        )
        metadata.author = author
        metadata.safetensorsTotal = safetensors?.total
        return ModelFacetExtractor.extract(id: id, tags: tags ?? [], metadata: metadata)
    }
}

extension HuggingFaceHub {
    private static let expandedHubFields = [
        "author", "createdAt", "lastModified", "downloads", "likes", "tags", "safetensors",
    ]

    package static func hubQueryItems(
        for filter: ModelFilterQuery,
        defaultAuthor: String?,
        libraryParam: (name: String, value: String)?,
        defaultLimit: Int
    ) -> [URLQueryItem] {
        let requestedLimit = min(max(filter.limit ?? defaultLimit, 1), 100)
        let fetchLimit = filter.needsClientSideFiltering
            ? min(max(requestedLimit * 5, 50), 200)
            : requestedLimit
        let sortField: String
        let directionValue: String
        switch filter.sort {
        case .likes?:
            sortField = "likes"
            directionValue = filter.sortDirection == .ascending ? "1" : "-1"
        case .date?:
            sortField = "lastModified"
            directionValue = filter.sortDirection == .ascending ? "1" : "-1"
        case .downloads?:
            sortField = "downloads"
            directionValue = filter.sortDirection == .ascending ? "1" : "-1"
        case .size?, .bits?, .params?, .name?, nil:
            sortField = "downloads"
            directionValue = "-1"
        }

        var items: [URLQueryItem] = [
            .init(name: "sort", value: sortField),
            .init(name: "direction", value: directionValue),
            .init(name: "limit", value: "\(fetchLimit)"),
        ]
        if let libraryParam {
            items.append(.init(name: libraryParam.name, value: libraryParam.value))
        }
        if let pushedAuthor = filter.singleAuthorForPushdown ?? (filter.authors.isEmpty ? defaultAuthor : nil) {
            items.append(.init(name: "author", value: pushedAuthor))
        }
        if let pushedSearch = filter.searchForPushdown {
            items.append(.init(name: "search", value: pushedSearch))
        }
        for field in expandedHubFields {
            items.append(.init(name: "expand[]", value: field))
        }
        return items
    }

    package func listModels(
        filter: ModelFilterQuery,
        defaultAuthor: String? = "mlx-community",
        ramBudgetBytes: Int64? = nil
    ) async throws -> [HFModelInfo] {
        try await fetchFilteredModels(
            filter: filter,
            defaultAuthor: defaultAuthor,
            libraryParam: ("library", "mlx"),
            defaultLimit: 20,
            ramBudgetBytes: ramBudgetBytes
        )
    }

    package func searchCatalog(
        filter: ModelFilterQuery,
        ramBudgetBytes: Int64? = nil
    ) async throws -> [HFModelInfo] {
        try await fetchFilteredModels(
            filter: filter,
            defaultAuthor: nil,
            libraryParam: ("filter", "mlx"),
            defaultLimit: 20,
            ramBudgetBytes: ramBudgetBytes
        )
    }

    private func fetchFilteredModels(
        filter: ModelFilterQuery,
        defaultAuthor: String?,
        libraryParam: (name: String, value: String)?,
        defaultLimit: Int,
        ramBudgetBytes: Int64?
    ) async throws -> [HFModelInfo] {
        guard var components = URLComponents(string: "\(apiURL)/models") else {
            throw HFError.invalidURL
        }
        components.queryItems = Self.hubQueryItems(
            for: filter,
            defaultAuthor: defaultAuthor,
            libraryParam: libraryParam,
            defaultLimit: defaultLimit
        )
        guard let url = components.url else {
            throw HFError.invalidURL
        }
        let request = HubRequest.file(url, token: resolveToken())
        let (data, response) = try await session.data(for: request, delegate: HubAuthRedirects())
        state = HubState.reduce(state, .fetched(bytes: data.count))
        let resource = filter.singleAuthorForPushdown ?? filter.search ?? defaultAuthor ?? "huggingface.co"
        if let failure = HubResponse.apiFailure(
            status: (response as? HTTPURLResponse)?.statusCode,
            resource: resource
        ) {
            throw failure
        }
        let models = try JSONDecoder().decode([HFModelInfo].self, from: data)
        var effective = filter
        if effective.limit == nil {
            effective.limit = defaultLimit
        }
        return ModelFilterMatcher.filterAndSort(
            models,
            by: effective,
            ramBudgetBytes: ramBudgetBytes,
            facets: \.facets
        )
    }
}
