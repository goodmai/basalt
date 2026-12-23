import CryptoKit
import Foundation
import BasaltCore

public enum CorpusTransferLimitError: Error, Sendable, Equatable {
    case responseTooLarge(limit: Int)
}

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
    func fetchResponse(_ request: URLRequest, maxBytes: Int) async throws -> CorpusHTTPResponse
    func streamLines(
        _ request: URLRequest,
        maxBytes: Int,
        maxLineBytes: Int,
        onLine: (String) throws -> Bool
    ) async throws -> CorpusHTTPResponse
}

extension CorpusHTTPTransport {
    public func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        let (status, data) = try await fetch(request)
        return CorpusHTTPResponse(statusCode: status, data: data, headers: [:])
    }

    public func fetchResponse(_ request: URLRequest, maxBytes: Int) async throws -> CorpusHTTPResponse {
        let response = try await fetchResponse(request)
        if response.statusCode == 200 && response.data.count > maxBytes {
            throw CorpusTransferLimitError.responseTooLarge(limit: maxBytes)
        }
        return response
    }

    public func streamLines(
        _ request: URLRequest,
        maxBytes: Int,
        maxLineBytes: Int,
        onLine: (String) throws -> Bool
    ) async throws -> CorpusHTTPResponse {
        let response = try await fetchResponse(request)
        guard response.statusCode == 200 else { return response }
        var total = 0
        var start = response.data.startIndex
        let end = response.data.endIndex
        while start < end {
            let nl = response.data[start ..< end].firstIndex(of: 0x0A) ?? end
            let lineLen = response.data.distance(from: start, to: nl)
            let chunkBytes = lineLen + (nl < end ? 1 : 0)
            if total + chunkBytes > maxBytes || lineLen > maxLineBytes {
                throw CorpusTransferLimitError.responseTooLarge(limit: lineLen > maxLineBytes ? maxLineBytes : maxBytes)
            }
            total += chunkBytes
            let line = String(decoding: response.data[start ..< nl], as: UTF8.self)
            start = nl < end ? response.data.index(after: nl) : end
            if !(try onLine(line)) { break }
        }
        return CorpusHTTPResponse(statusCode: response.statusCode, data: Data(), headers: response.headers)
    }
}

public struct URLSessionCorpusTransport: CorpusHTTPTransport {
    public init() {}

    public func fetch(_ request: URLRequest) async throws -> (Int, Data) {
        let response = try await fetchResponse(request)
        return (response.statusCode, response.data)
    }

    public func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        try await fetchResponse(request, maxBytes: HFDatasetStreamer.TransferLimits.standard.maxJSONShardBytes)
    }

    public func fetchResponse(_ request: URLRequest, maxBytes: Int) async throws -> CorpusHTTPResponse {
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            return CorpusHTTPResponse(statusCode: 0, data: Data(), headers: [:])
        }
        let headers = Self.extractHeaders(from: http)
        if http.statusCode != 200 {
            let preview = try await Self.readBoundedBytes(bytes, limit: min(maxBytes, 65_536), failOnOverflow: false)
            return CorpusHTTPResponse(statusCode: http.statusCode, data: preview, headers: headers)
        }
        if http.expectedContentLength > 0 && http.expectedContentLength > Int64(maxBytes) {
            throw CorpusTransferLimitError.responseTooLarge(limit: maxBytes)
        }
        let data = try await Self.readBoundedBytes(bytes, limit: maxBytes, failOnOverflow: true)
        return CorpusHTTPResponse(statusCode: http.statusCode, data: data, headers: headers)
    }

    public func streamLines(
        _ request: URLRequest,
        maxBytes: Int,
        maxLineBytes: Int,
        onLine: (String) throws -> Bool
    ) async throws -> CorpusHTTPResponse {
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            return CorpusHTTPResponse(statusCode: 0, data: Data(), headers: [:])
        }
        let headers = Self.extractHeaders(from: http)
        if http.statusCode != 200 {
            let preview = try await Self.readBoundedBytes(bytes, limit: min(maxBytes, 65_536), failOnOverflow: false)
            return CorpusHTTPResponse(statusCode: http.statusCode, data: preview, headers: headers)
        }
        var total = 0
        var line = Data()
        var stoppedEarly = false
        for try await byte in bytes {
            if total % 4096 == 0 { try Task.checkCancellation() }
            guard total < maxBytes else {
                throw CorpusTransferLimitError.responseTooLarge(limit: maxBytes)
            }
            total += 1
            if byte == 0x0A {
                try Task.checkCancellation()
                let text = String(decoding: line, as: UTF8.self)
                line.removeAll(keepingCapacity: true)
                if !(try onLine(text)) {
                    stoppedEarly = true
                    break
                }
            } else {
                guard line.count < maxLineBytes else {
                    throw CorpusTransferLimitError.responseTooLarge(limit: maxLineBytes)
                }
                line.append(byte)
            }
        }
        if !stoppedEarly && !line.isEmpty {
            try Task.checkCancellation()
            _ = try onLine(String(decoding: line, as: UTF8.self))
        }
        return CorpusHTTPResponse(statusCode: http.statusCode, data: Data(), headers: headers)
    }

    private static func extractHeaders(from http: HTTPURLResponse) -> [String: String] {
        var headers: [String: String] = [:]
        for (key, value) in http.allHeaderFields {
            headers[String(describing: key)] = String(describing: value)
        }
        return headers
    }

    private static func readBoundedBytes(
        _ bytes: URLSession.AsyncBytes,
        limit: Int,
        failOnOverflow: Bool
    ) async throws -> Data {
        var data = Data()
        for try await byte in bytes {
            if data.count % 4096 == 0 { try Task.checkCancellation() }
            if data.count >= limit {
                if failOnOverflow {
                    throw CorpusTransferLimitError.responseTooLarge(limit: limit)
                }
                break
            }
            data.append(byte)
        }
        return data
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

    public struct TransferLimits: Sendable, Equatable {
        public let maxTreeBytes: Int
        public let maxRowsPageBytes: Int
        public let maxJSONShardBytes: Int
        public let maxJSONLStreamBytes: Int
        public let maxLineBytes: Int
        public let maxTreePages: Int

        public static let standard = TransferLimits()

        public init(
            maxTreeBytes: Int = 16 * 1024 * 1024,
            maxRowsPageBytes: Int = 32 * 1024 * 1024,
            maxJSONShardBytes: Int = 32 * 1024 * 1024,
            maxJSONLStreamBytes: Int = 64 * 1024 * 1024,
            maxLineBytes: Int = 4 * 1024 * 1024,
            maxTreePages: Int = 20
        ) {
            self.maxTreeBytes = maxTreeBytes
            self.maxRowsPageBytes = maxRowsPageBytes
            self.maxJSONShardBytes = maxJSONShardBytes
            self.maxJSONLStreamBytes = maxJSONLStreamBytes
            self.maxLineBytes = maxLineBytes
            self.maxTreePages = maxTreePages
        }
    }

    static let serverBase = "https://datasets-server.huggingface.co"
    static let hubBase = "https://huggingface.co"
    static let pageSize = 100

    struct CacheMeta: Codable {
        let config: String
        let split: String
    }

    package struct StreamHooks: Sendable {
        package let transport: any CorpusHTTPTransport
        package let sleeper: Sleeper
        package let onProgress: ProgressHandler
        package let limits: TransferLimits

        package init(
            transport: any CorpusHTTPTransport = URLSessionCorpusTransport(),
            sleeper: @escaping Sleeper = { try await Task.sleep(for: $0) },
            onProgress: @escaping ProgressHandler = { _, _ in },
            limits: TransferLimits = .standard
        ) {
            self.transport = transport
            self.sleeper = sleeper
            self.onProgress = onProgress
            self.limits = limits
        }
    }

    struct RemoteFetchContext: Sendable {
        let repo: String
        let spec: CorpusSourceSpec
        let targetFetch: Int
        let authToken: String?
        let transport: any CorpusHTTPTransport
        let sleeper: Sleeper
        let onProgress: ProgressHandler
        let limits: TransferLimits
        let resolvedRevisionSHA: String?

        func pinning(revisionSHA: String) -> RemoteFetchContext {
            RemoteFetchContext(
                repo: repo,
                spec: spec,
                targetFetch: targetFetch,
                authToken: authToken,
                transport: transport,
                sleeper: sleeper,
                onProgress: onProgress,
                limits: limits,
                resolvedRevisionSHA: revisionSHA
            )
        }
    }

    public static func load(
        _ spec: CorpusSourceSpec,
        transport: any CorpusHTTPTransport = URLSessionCorpusTransport(),
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        sleeper: @escaping Sleeper = { try await Task.sleep(for: $0) },
        onProgress: @escaping ProgressHandler = { _, _ in }
    ) async throws(BasaltError) -> FetchedCorpus {
        let hooks = StreamHooks(transport: transport, sleeper: sleeper, onProgress: onProgress, limits: .standard)
        return try await load(spec, hooks: hooks, home: home, environment: environment)
    }

    package static func load(
        _ spec: CorpusSourceSpec,
        hooks: StreamHooks,
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) async throws(BasaltError) -> FetchedCorpus {
        try spec.validate(prefix: "train")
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
            hooks.onProgress(rows.count, rows.count)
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
            onProgress: hooks.onProgress,
            limits: hooks.limits,
            resolvedRevisionSHA: nil
        )
    }

    private static func fetchRemote(_ ctx: RemoteFetchContext, home: URL) async throws(BasaltError) -> FetchedCorpus {
        let pinnedCtx: RemoteFetchContext
        if let requestedRev = ctx.spec.resolvedRevision {
            let sha = try await resolveHubRevisionSHA(requestedRev, ctx: ctx)
            pinnedCtx = ctx.pinning(revisionSHA: sha)
        } else {
            pinnedCtx = ctx
        }
        let cacheURL = cachePath(pinnedCtx, home: home)
        if let cached = try loadCached(from: cacheURL, ctx: pinnedCtx) {
            pinnedCtx.onProgress(cached.rowCount, cached.rowCount)
            return cached
        }
        let outcome = try await fetchFromDatasetsServer(pinnedCtx)
        let (jsonl, count, config, split): (String, Int, String, String)
        switch outcome {
        case .rows(let text, let rowCount, let resolvedConfig, let resolvedSplit):
            (jsonl, count, config, split) = (text, rowCount, resolvedConfig, resolvedSplit)
        case .fallbackNeeded:
            let hub = try await fetchFromHubFallback(pinnedCtx)
            (jsonl, count, config, split) = (hub.jsonl, hub.count, hub.config, hub.split)
        }
        try persistCache(jsonl, meta: CacheMeta(config: config, split: split), to: cacheURL)
        return FetchedCorpus(jsonl: jsonl, rowCount: count, repo: pinnedCtx.repo, subset: config, split: split, cacheFile: cacheURL)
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
