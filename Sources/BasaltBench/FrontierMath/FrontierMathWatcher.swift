import Foundation

public protocol FrontierMathFeedTransport: Sendable {
    func fetchSnapshot(for entry: FrontierMathRepoEntry) async -> FrontierMathRepoSnapshot
}

public struct OfflineFixtureFrontierMathTransport: FrontierMathFeedTransport {
    private let snapshotsByID: [String: FrontierMathRepoSnapshot]
    private let snapshotsByRepo: [String: FrontierMathRepoSnapshot]

    public init(snapshot: FrontierMathWatchSnapshot) {
        self.snapshotsByID = Dictionary(
            snapshot.repos.map { ($0.id, $0) },
            uniquingKeysWith: { _, latest in latest }
        )
        self.snapshotsByRepo = Dictionary(
            snapshot.repos.map { ($0.repo.lowercased(), $0) },
            uniquingKeysWith: { _, latest in latest }
        )
    }

    public static func load(from fileURL: URL, under root: URL? = nil) throws -> OfflineFixtureFrontierMathTransport {
        let data = try FrontierMathFileIO.readRegularFile(at: fileURL, under: root)
        let snapshot: FrontierMathWatchSnapshot
        do {
            snapshot = try JSONDecoder().decode(FrontierMathWatchSnapshot.self, from: data)
        } catch {
            throw BenchmarkError.invalidResponse("offline fixture '\(fileURL.path)' malformed: \(error.localizedDescription)")
        }
        return OfflineFixtureFrontierMathTransport(snapshot: snapshot)
    }

    public func fetchSnapshot(for entry: FrontierMathRepoEntry) async -> FrontierMathRepoSnapshot {
        if let hit = snapshotsByID[entry.id] ?? snapshotsByRepo[entry.repo.lowercased()] {
            return hit
        }
        return FrontierMathRepoSnapshot(
            id: entry.id,
            lab: entry.lab,
            repo: entry.repo,
            defaultBranch: entry.defaultBranch,
            fetchError: "missing from offline fixture"
        )
    }
}

public struct GitHubFrontierMathTransport: FrontierMathFeedTransport {
    public let apiBaseURL: URL
    public let rawBaseURL: URL
    public let token: String?
    public let timeoutSeconds: TimeInterval
    private let session: URLSession

    public init(
        apiBaseURL: URL = URL(string: "https://api.github.com")!,
        rawBaseURL: URL = URL(string: "https://raw.githubusercontent.com")!,
        token: String? = nil,
        timeoutSeconds: TimeInterval = 12,
        session: URLSession = .shared
    ) {
        self.apiBaseURL = apiBaseURL
        self.rawBaseURL = rawBaseURL
        self.token = token ?? ProcessInfo.processInfo.environment["GITHUB_TOKEN"]
            ?? ProcessInfo.processInfo.environment["GH_TOKEN"]
        self.timeoutSeconds = timeoutSeconds
        self.session = session
    }

    public func fetchSnapshot(for entry: FrontierMathRepoEntry) async -> FrontierMathRepoSnapshot {
        do {
            let repoInfo = try await fetchJSONObject(path: "/repos/\(entry.repo)")
            let branch = (repoInfo["default_branch"] as? String) ?? entry.defaultBranch
            let pushedAt = repoInfo["pushed_at"] as? String
            let headSHA = await fetchHeadSHA(repo: entry.repo, branch: branch)
            let topLevel = (await fetchDirectoryNames(repo: entry.repo, path: nil)) ?? []
            var manuscripts: [String] = []
            var problemStatuses: [String: String] = [:]
            var conjectures: [String] = []
            var superhuman: [String] = []
            if entry.id == "openai-math" {
                manuscripts = await fetchOpenAIManuscripts(repo: entry.repo, branch: branch)
            } else if entry.id == "deepmind-alphaevolve-problems" {
                problemStatuses = await fetchAlphaEvolveStatuses(repo: entry.repo, branch: branch)
            } else if entry.id == "deepmind-formal-conjectures" {
                conjectures = (await fetchDirectoryNames(repo: entry.repo, path: "FormalConjectures")) ?? []
            } else if entry.id == "deepmind-superhuman" {
                superhuman = await fetchSuperhumanEntries(repo: entry.repo, topLevel: topLevel)
            }
            var snapshot = FrontierMathRepoSnapshot(
                id: entry.id,
                lab: entry.lab,
                repo: entry.repo,
                defaultBranch: branch,
                headSHA: headSHA
            )
            snapshot.pushedAt = pushedAt
            snapshot.topLevelEntries = topLevel.sorted()
            snapshot.manuscriptTitles = manuscripts
            snapshot.alphaEvolveProblemStatuses = problemStatuses
            snapshot.formalConjectureModules = conjectures.sorted()
            snapshot.superhumanSubdirs = superhuman.sorted()
            return snapshot
        } catch {
            let message = (error as? BenchmarkError)?.description ?? error.localizedDescription
            return FrontierMathRepoSnapshot(
                id: entry.id,
                lab: entry.lab,
                repo: entry.repo,
                defaultBranch: entry.defaultBranch,
                fetchError: message
            )
        }
    }

    private func makeRequest(url: URL, accept: String) -> URLRequest {
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = timeoutSeconds
        req.setValue("basalt-frontier-math-watch/1.0", forHTTPHeaderField: "User-Agent")
        req.setValue(accept, forHTTPHeaderField: "Accept")
        if let token, !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    private func send(_ req: URLRequest) async throws -> (Data, HTTPURLResponse) {
        var activeReq = req
        var (data, response) = try await session.data(for: activeReq)
        if let http = response as? HTTPURLResponse,
           http.statusCode == 401,
           activeReq.value(forHTTPHeaderField: "Authorization") != nil {
            activeReq.setValue(nil, forHTTPHeaderField: "Authorization")
            (data, response) = try await session.data(for: activeReq)
        }
        guard let http = response as? HTTPURLResponse else {
            throw BenchmarkError.invalidResponse("non-HTTP response from GitHub API")
        }
        if http.statusCode == 403 || http.statusCode == 429 {
            let remaining = http.value(forHTTPHeaderField: "X-RateLimit-Remaining") ?? "?"
            let reset = http.value(forHTTPHeaderField: "X-RateLimit-Reset") ?? "?"
            throw BenchmarkError.invalidResponse("GitHub rate limited (HTTP \(http.statusCode), remaining=\(remaining), reset=\(reset))")
        }
        guard (200 ... 299).contains(http.statusCode) else {
            throw BenchmarkError.httpFailure(
                status: http.statusCode,
                path: req.url?.path ?? "",
                body: String(decoding: data.prefix(200), as: UTF8.self)
            )
        }
        guard data.count <= 4 * 1024 * 1024 else {
            throw BenchmarkError.invalidResponse("GitHub response exceeded 4 MiB bound")
        }
        return (data, http)
    }

    private func fetchJSONObject(path: String) async throws -> [String: Any] {
        guard let url = URL(string: path, relativeTo: apiBaseURL) else {
            throw BenchmarkError.invalidResponse("invalid GitHub API path '\(path)'")
        }
        let (data, _) = try await send(makeRequest(url: url, accept: "application/vnd.github+json"))
        return try FrontierMathFileIO.parseJSONObject(data, label: path)
    }

    private func fetchHeadSHA(repo: String, branch: String) async -> String? {
        guard let url = URL(string: "/repos/\(repo)/commits/\(branch)", relativeTo: apiBaseURL) else {
            return nil
        }
        guard let (data, _) = try? await send(makeRequest(url: url, accept: "application/vnd.github.sha")) else {
            return nil
        }
        let sha = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return sha.count >= 7 ? sha : nil
    }

    private func fetchDirectoryNames(repo: String, path: String?) async -> [String]? {
        let suffix = path.map { "/\($0)" } ?? ""
        guard let url = URL(string: "/repos/\(repo)/contents\(suffix)", relativeTo: apiBaseURL) else {
            return nil
        }
        guard let (data, _) = try? await send(makeRequest(url: url, accept: "application/vnd.github+json")),
              let items = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]] else {
            return nil
        }
        return items.compactMap { $0["name"] as? String }.sorted()
    }

    private func fetchRawFile(repo: String, branch: String, path: String) async -> Data? {
        guard let url = URL(string: "/\(repo)/\(branch)/\(path)", relativeTo: rawBaseURL) else {
            return nil
        }
        return (try? await send(makeRequest(url: url, accept: "text/plain")))?.0
    }

    private func fetchOpenAIManuscripts(repo: String, branch: String) async -> [String] {
        guard let data = await fetchRawFile(repo: repo, branch: branch, path: "CONTENTS.md") else {
            return []
        }
        let entries = OpenAIMathParser.parseContentsMarkdown(String(decoding: data, as: UTF8.self))
        return entries.map { "\($0.number). \($0.title)" }
    }

    private func fetchAlphaEvolveStatuses(repo: String, branch: String) async -> [String: String] {
        guard let data = await fetchRawFile(repo: repo, branch: branch, path: "status.json"),
              let parsed = try? DeepMindAlphaEvolveParser.parseStatusJSON(data) else {
            return [:]
        }
        var out: [String: String] = [:]
        for item in parsed {
            let bound = item.alphaEvolveBound ?? item.bestKnownBound ?? ""
            out[item.id] = bound.isEmpty ? item.status : "\(item.status):\(bound)"
        }
        return out
    }

    private func fetchSuperhumanEntries(repo: String, topLevel: [String]) async -> [String] {
        var found: [String] = []
        for dir in ["imobench", "aletheia"] where topLevel.contains(dir) {
            if let children = await fetchDirectoryNames(repo: repo, path: dir) {
                found += children.map { "\(dir)/\($0)" }
            }
        }
        return found.sorted()
    }
}

public struct FrontierMathWatcher: Sendable {
    public let transport: any FrontierMathFeedTransport
    public let clock: @Sendable () -> Date

    public init(
        transport: any FrontierMathFeedTransport = GitHubFrontierMathTransport(),
        clock: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.transport = transport
        self.clock = clock
    }

    public func run(
        filter: FrontierMathLabFilter = .all,
        stateURL: URL?,
        dryRun: Bool = false
    ) async throws -> FrontierMathWatchReport {
        let previous = try loadPreviousSnapshot(at: stateURL)
        let entries = FrontierMathRepoCatalog.entries(for: filter)
        let fetched = await fetchAll(entries: entries)
        let timestamp = Self.iso8601String(clock())
        let current = FrontierMathWatchSnapshot(capturedAt: timestamp, repos: fetched)
        let report = FrontierMathWatchDiff.diff(previous: previous, current: current, filter: filter)
        if !dryRun, let stateURL {
            let merged = mergeSnapshot(previous: previous, current: current, timestamp: timestamp)
            let encoded = try FrontierMathFileIO.makeEncoder().encode(merged)
            try FrontierMathFileIO.writePrivateRegularFile(encoded, to: stateURL)
        }
        return report
    }

    private func fetchAll(entries: [FrontierMathRepoEntry]) async -> [FrontierMathRepoSnapshot] {
        await withTaskGroup(of: FrontierMathRepoSnapshot.self) { group in
            for entry in entries {
                group.addTask { await transport.fetchSnapshot(for: entry) }
            }
            var results: [FrontierMathRepoSnapshot] = []
            for await snap in group {
                results.append(snap)
            }
            return results.sorted { $0.id < $1.id }
        }
    }

    private func loadPreviousSnapshot(at url: URL?) throws -> FrontierMathWatchSnapshot? {
        guard let url else { return nil }
        var st = stat()
        if Darwin.lstat(url.path, &st) != 0 {
            if errno == ENOENT { return nil }
            throw BenchmarkError.invalidResponse("cannot stat watch state '\(url.path)': \(String(cString: strerror(errno)))")
        }
        let data = try FrontierMathFileIO.readRegularFile(at: url, under: url.deletingLastPathComponent())
        do {
            return try JSONDecoder().decode(FrontierMathWatchSnapshot.self, from: data)
        } catch {
            throw BenchmarkError.invalidResponse("corrupt watch state '\(url.path)': \(error.localizedDescription)")
        }
    }

    private func mergeSnapshot(
        previous: FrontierMathWatchSnapshot?,
        current: FrontierMathWatchSnapshot,
        timestamp: String
    ) -> FrontierMathWatchSnapshot {
        var byID = Dictionary(
            (previous?.repos ?? []).map { ($0.id, $0) },
            uniquingKeysWith: { _, latest in latest }
        )
        for snap in current.repos {
            if snap.fetchError == nil || byID[snap.id] == nil {
                byID[snap.id] = snap
            }
        }
        return FrontierMathWatchSnapshot(capturedAt: timestamp, repos: Array(byID.values))
    }

    private static func iso8601String(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.string(from: date)
    }
}
