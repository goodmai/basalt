import CryptoKit
import Foundation
import BasaltCore

public struct CorpusHTTPResponse: Sendable, Equatable {
    public let statusCode: Int
    public let data: Data
    public let headers: [String: String]

    public init(statusCode: Int, data: Data, headers: [String: String] = [:]) {
        self.statusCode = statusCode
        self.data = data
        self.headers = headers
    }

    public func headerValue(_ name: String) -> String? {
        let target = name.lowercased()
        for (key, value) in headers where key.lowercased() == target {
            return value
        }
        return nil
    }
}

public protocol CorpusHTTPTransport: Sendable {
    func fetch(_ request: URLRequest) async throws -> (Int, Data)
    func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse
}

extension CorpusHTTPTransport {
    public func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        let (status, data) = try await fetch(request)
        return CorpusHTTPResponse(statusCode: status, data: data, headers: [:])
    }
}

public struct URLSessionCorpusTransport: CorpusHTTPTransport {
    public init() {}

    public func fetch(_ request: URLRequest) async throws -> (Int, Data) {
        let response = try await fetchResponse(request)
        return (response.statusCode, response.data)
    }

    public func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            return CorpusHTTPResponse(statusCode: 0, data: data, headers: [:])
        }
        var headers: [String: String] = [:]
        for (key, value) in http.allHeaderFields {
            headers[String(describing: key)] = String(describing: value)
        }
        return CorpusHTTPResponse(statusCode: http.statusCode, data: data, headers: headers)
    }
}

public struct FetchedCorpus: Sendable, Equatable {
    public let jsonl: String
    public let rowCount: Int
    public let repo: String?
    public let subset: String?
    public let split: String?
    public let cacheFile: URL?
}

public enum HFDatasetStreamer {
    public typealias Sleeper = @Sendable (Duration) async throws -> Void
    public typealias ProgressHandler = @Sendable (Int, Int) -> Void

    static let serverBase = "https://datasets-server.huggingface.co"
    static let hubBase = "https://huggingface.co"
    static let pageSize = 100

    struct CacheMeta: Codable {
        let config: String
        let split: String
    }

    struct StreamHooks: Sendable {
        let transport: any CorpusHTTPTransport
        let sleeper: Sleeper
        let onProgress: ProgressHandler
    }

    struct RemoteFetchContext: Sendable {
        let repo: String
        let spec: CorpusSourceSpec
        let targetFetch: Int
        let authToken: String?
        let transport: any CorpusHTTPTransport
        let sleeper: Sleeper
        let onProgress: ProgressHandler
    }

    public static func load(
        _ spec: CorpusSourceSpec,
        transport: any CorpusHTTPTransport = URLSessionCorpusTransport(),
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        sleeper: @escaping Sleeper = { try await Task.sleep(for: $0) },
        onProgress: @escaping ProgressHandler = { _, _ in }
    ) async throws(BasaltError) -> FetchedCorpus {
        try spec.validate(prefix: "train")
        let hooks = StreamHooks(transport: transport, sleeper: sleeper, onProgress: onProgress)
        switch spec.location {
        case .localFile(let path):
            let expanded = (path as NSString).expandingTildeInPath
            let data: Data
            do {
                data = try Data(contentsOf: URL(fileURLWithPath: expanded))
            } catch {
                throw .invalidRequestStructure(details: "train: could not read local corpus \(path): \(error.localizedDescription)")
            }
            let text = String(decoding: data, as: UTF8.self)
            let rows = try NemotronRowMapper.parseJSONLines(text)
            onProgress(rows.count, rows.count)
            return FetchedCorpus(jsonl: text, rowCount: rows.count, repo: nil, subset: spec.subset, split: spec.split, cacheFile: nil)
        case .preset(let preset):
            return try await fetchRemote(makeContext(repo: preset.repoID, spec: spec, home: home, environment: environment, hooks: hooks), home: home)
        case .huggingFace(let repo):
            return try await fetchRemote(makeContext(repo: repo, spec: spec, home: home, environment: environment, hooks: hooks), home: home)
        }
    }

    private static func makeContext(
        repo: String,
        spec: CorpusSourceSpec,
        home: URL,
        environment: [String: String],
        hooks: StreamHooks
    ) -> RemoteFetchContext {
        let targetFetch = min(max(spec.maxRows * 2, spec.maxRows + 16), 100_000)
        return RemoteFetchContext(
            repo: repo,
            spec: spec,
            targetFetch: targetFetch,
            authToken: resolveHFToken(home: home, environment: environment),
            transport: hooks.transport,
            sleeper: hooks.sleeper,
            onProgress: hooks.onProgress
        )
    }

    private static func fetchRemote(_ ctx: RemoteFetchContext, home: URL) async throws(BasaltError) -> FetchedCorpus {
        let cacheURL = cachePath(ctx, home: home)
        if let cached = try loadCached(from: cacheURL, ctx: ctx) {
            ctx.onProgress(cached.rowCount, cached.rowCount)
            return cached
        }
        let outcome = try await fetchFromDatasetsServer(ctx)
        let (jsonl, count, config, split): (String, Int, String, String)
        switch outcome {
        case .rows(let text, let rowCount, let resolvedConfig, let resolvedSplit):
            (jsonl, count, config, split) = (text, rowCount, resolvedConfig, resolvedSplit)
        case .fallbackNeeded:
            let hub = try await fetchFromHubFallback(ctx)
            (jsonl, count, config, split) = (hub.jsonl, hub.count, ctx.spec.resolvedSubset ?? "default", ctx.spec.resolvedSplit ?? "train")
        }
        try persistCache(jsonl, meta: CacheMeta(config: config, split: split), to: cacheURL)
        return FetchedCorpus(jsonl: jsonl, rowCount: count, repo: ctx.repo, subset: config, split: split, cacheFile: cacheURL)
    }

    private static func loadCached(from cacheURL: URL, ctx: RemoteFetchContext) throws(BasaltError) -> FetchedCorpus? {
        guard let cachedData = try? Data(contentsOf: cacheURL), !cachedData.isEmpty else { return nil }
        let text = String(decoding: cachedData, as: UTF8.self)
        let parsed = try NemotronRowMapper.parseJSONLines(text)
        guard !parsed.isEmpty else { return nil }
        let metaURL = cacheURL.appendingPathExtension("meta.json")
        let meta = (try? Data(contentsOf: metaURL)).flatMap { try? JSONDecoder().decode(CacheMeta.self, from: $0) }
        return FetchedCorpus(
            jsonl: text,
            rowCount: parsed.count,
            repo: ctx.repo,
            subset: meta?.config ?? ctx.spec.resolvedSubset ?? "default",
            split: meta?.split ?? ctx.spec.resolvedSplit ?? "train",
            cacheFile: cacheURL
        )
    }
}
