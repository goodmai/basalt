import Darwin
import Foundation

public struct ReleaseAsset: Sendable, Equatable, Codable {
    public var name: String
    public var downloadURL: URL
    public var size: Int
    public var digest: String?

    public init(
        name: String,
        downloadURL: URL,
        size: Int,
        digest: String? = nil
    ) {
        self.name = name
        self.downloadURL = downloadURL
        self.size = size
        self.digest = digest
    }
}

public struct ReleaseUpdate: Sendable, Equatable, Codable {
    public var version: String
    public var url: URL
    public var title: String
    public var notes: String
    public var publishedAt: Date?
    public var assets: [ReleaseAsset]

    public init(
        version: String,
        url: URL,
        title: String = "",
        notes: String = "",
        publishedAt: Date? = nil,
        assets: [ReleaseAsset] = []
    ) {
        self.version = version
        self.url = url
        self.title = title
        self.notes = notes
        self.publishedAt = publishedAt
        self.assets = assets
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decode(String.self, forKey: .version)
        url = try container.decode(URL.self, forKey: .url)
        title = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        notes = try container.decodeIfPresent(String.self, forKey: .notes) ?? ""
        publishedAt = try container.decodeIfPresent(Date.self, forKey: .publishedAt)
        assets = try container.decodeIfPresent([ReleaseAsset].self, forKey: .assets) ?? []
    }

    public var displayTitle: String {
        title.isEmpty ? "Basalt v\(version)" : title
    }
}

public struct ReleaseUpdateCacheEntry: Sendable, Equatable, Codable {
    public var checkedAt: Date
    public var currentVersion: String
    public var latest: ReleaseUpdate?

    public init(checkedAt: Date, currentVersion: String, latest: ReleaseUpdate?) {
        self.checkedAt = checkedAt
        self.currentVersion = currentVersion
        self.latest = latest
    }
}

public enum ReleaseFetchOutcome: Sendable, Equatable {
    case update(ReleaseUpdate)
    case upToDate
    case failed
}

public enum ReleaseUpdateCheckCore {
    public static let checkInterval: TimeInterval = 86_400
    public static let maxResponseBytes = 512 * 1024
    public static let maxCacheBytes = 256 * 1024
    public static let releasesPageURL = URL(string: "https://github.com/goodmai/basalt/releases")!
    public static let releasesAPIURL = URL(string: "https://api.github.com/repos/goodmai/basalt/releases/latest")!
    public static let trustedAssetHosts: Set<String> = [
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    ]

    public static func isTrustedAssetURL(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "https",
              let host = url.host?.lowercased(),
              trustedAssetHosts.contains(host) else {
            return false
        }
        return true
    }

    public static var defaultCacheURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".cache/basalt/update-check.json")
    }

    public static func normalizeVersion(_ raw: String) -> String {
        raw.trimmingCharacters(in: CharacterSet(charactersIn: "vV \t\n\r"))
    }

    public static func components(_ version: String) -> [Int] {
        let trimmed = normalizeVersion(version)
        guard !trimmed.isEmpty, let core = trimmed.split(separator: "-", maxSplits: 1).first else {
            return []
        }
        let parts = core.split(separator: ".")
        guard !parts.isEmpty else { return [] }
        var values: [Int] = []
        values.reserveCapacity(parts.count)
        for part in parts {
            guard let number = Int(part), number >= 0 else { return [] }
            values.append(number)
        }
        return values
    }

    public static func isNewer(_ candidate: String, than current: String) -> Bool {
        let a = components(candidate)
        let b = components(current)
        guard !a.isEmpty else { return false }
        for index in 0 ..< max(a.count, b.count) {
            let x = index < a.count ? a[index] : 0
            let y = index < b.count ? b[index] : 0
            if x != y { return x > y }
        }
        return false
    }

    public static func isDue(last: Date?, now: Date, interval: TimeInterval = checkInterval) -> Bool {
        last.map { now.timeIntervalSince($0) >= interval } ?? true
    }

    public static func parseGitHubRelease(_ data: Data, current: String) -> ReleaseUpdate? {
        guard let release = parseGitHubReleaseAny(data), isNewer(release.version, than: current) else {
            return nil
        }
        return release
    }

    public static func parseGitHubReleaseAny(_ data: Data) -> ReleaseUpdate? {
        guard data.count <= maxResponseBytes,
              let payload = try? JSONDecoder().decode(GitHubReleasePayload.self, from: data),
              payload.draft != true,
              payload.prerelease != true,
              let rawURL = payload.htmlURL,
              let url = URL(string: rawURL),
              url.scheme?.lowercased() == "https",
              url.host?.lowercased() == "github.com" else {
            return nil
        }
        let version = normalizeVersion(payload.tagName)
        guard !components(version).isEmpty else { return nil }
        let title = (payload.name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let notes = (payload.body ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let published = payload.publishedAt.flatMap(parseISO8601Date)
        let assets = (payload.assets ?? []).compactMap(parseAsset)
        return ReleaseUpdate(version: version, url: url, title: title, notes: notes, publishedAt: published, assets: assets)
    }

    private static func parseAsset(_ raw: GitHubReleaseAssetPayload) -> ReleaseAsset? {
        let name = raw.name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty,
              !name.contains("/"),
              !name.contains("\\"),
              name != ".",
              name != "..",
              let downloadURL = URL(string: raw.browserDownloadURL),
              isTrustedAssetURL(downloadURL) else {
            return nil
        }
        let size = max(0, raw.size ?? 0)
        let digest = raw.digest?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanDigest = (digest?.isEmpty == false) ? digest : nil
        return ReleaseAsset(name: name, downloadURL: downloadURL, size: size, digest: cleanDigest)
    }

    private static func parseISO8601Date(_ raw: String) -> Date? {
        let standard = ISO8601DateFormatter()
        standard.formatOptions = [.withInternetDateTime]
        if let parsed = standard.date(from: raw) { return parsed }
        standard.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return standard.date(from: raw)
    }
}

extension ReleaseUpdateCheckCore {
    public static func loadCache(at url: URL = defaultCacheURL) -> ReleaseUpdateCacheEntry? {
        guard let data = readRegularFile(at: url, maxBytes: maxCacheBytes) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(ReleaseUpdateCacheEntry.self, from: data)
    }

    public static func saveCache(_ entry: ReleaseUpdateCacheEntry, at url: URL = defaultCacheURL) {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(entry) else { return }
        _ = writeProtectedFile(data, to: url)
    }

    @discardableResult
    public static func writeProtectedFile(_ data: Data, to url: URL) -> Bool {
        let dir = url.deletingLastPathComponent()
        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try? fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
        guard (try? data.write(to: url, options: .atomic)) != nil else { return false }
        try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        return true
    }

    public static func cachedUpdateIfFresh(
        current: String = HealthResponse.version,
        now: Date = Date(),
        cacheURL: URL = defaultCacheURL,
        interval: TimeInterval = checkInterval
    ) -> (isFresh: Bool, update: ReleaseUpdate?) {
        guard let entry = loadCache(at: cacheURL), !isDue(last: entry.checkedAt, now: now, interval: interval) else {
            return (false, nil)
        }
        if let latest = entry.latest {
            return (true, isNewer(latest.version, than: current) ? latest : nil)
        }
        if normalizeVersion(entry.currentVersion) != normalizeVersion(current) {
            return (false, nil)
        }
        return (true, nil)
    }

    public static func checkCached(
        current: String = HealthResponse.version,
        now: Date = Date(),
        cacheURL: URL = defaultCacheURL,
        force: Bool = false,
        fetch: @Sendable () async -> ReleaseFetchOutcome
    ) async -> ReleaseUpdate? {
        if !force {
            let cached = cachedUpdateIfFresh(current: current, now: now, cacheURL: cacheURL)
            if cached.isFresh { return cached.update }
        }
        let existingValid = loadCache(at: cacheURL)?.latest.flatMap {
            isNewer($0.version, than: current) ? $0 : nil
        }
        switch await fetch() {
        case .update(let release):
            let valid = isNewer(release.version, than: current) ? release : nil
            saveCache(ReleaseUpdateCacheEntry(checkedAt: now, currentVersion: current, latest: valid), at: cacheURL)
            return valid
        case .upToDate:
            saveCache(ReleaseUpdateCacheEntry(checkedAt: now, currentVersion: current, latest: nil), at: cacheURL)
            return nil
        case .failed:
            saveCache(ReleaseUpdateCacheEntry(checkedAt: now, currentVersion: current, latest: existingValid), at: cacheURL)
            return existingValid
        }
    }
}

extension ReleaseUpdateCheckCore {
    public static func fetchOutcome(
        current: String = HealthResponse.version,
        timeout: TimeInterval = 10,
        session: URLSession = .shared,
        releasesURL: URL = releasesAPIURL
    ) async -> ReleaseFetchOutcome {
        guard let data = await fetchReleaseData(current: current, timeout: timeout, session: session, releasesURL: releasesURL) else {
            return .failed
        }
        if let update = parseGitHubRelease(data, current: current) {
            return .update(update)
        }
        if (try? JSONDecoder().decode(GitHubReleasePayload.self, from: data)) != nil {
            return .upToDate
        }
        return .failed
    }

    public static func fetchLatest(
        current: String = HealthResponse.version,
        timeout: TimeInterval = 10,
        session: URLSession = .shared,
        releasesURL: URL = releasesAPIURL
    ) async -> ReleaseUpdate? {
        if case .update(let release) = await fetchOutcome(current: current, timeout: timeout, session: session, releasesURL: releasesURL) {
            return release
        }
        return nil
    }

    public static func fetchReleaseAny(
        current: String = HealthResponse.version,
        timeout: TimeInterval = 5,
        session: URLSession = .shared,
        releasesURL: URL = releasesAPIURL
    ) async -> ReleaseUpdate? {
        guard let data = await fetchReleaseData(current: current, timeout: timeout, session: session, releasesURL: releasesURL) else {
            return nil
        }
        return parseGitHubReleaseAny(data)
    }

    static func readRegularFile(at url: URL, maxBytes: Int) -> Data? {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size >= 0,
              Int(st.st_size) <= maxBytes else {
            return nil
        }
        let expected = Int(st.st_size)
        guard expected > 0 else { return Data() }
        var buffer = Data(count: expected)
        var total = 0
        let ok = buffer.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            while total < expected {
                let n = Darwin.read(fd, base.advanced(by: total), expected - total)
                if n <= 0 { break }
                total += n
            }
            return true
        }
        guard ok, total == expected else { return nil }
        return buffer
    }

    private static func fetchReleaseData(
        current: String,
        timeout: TimeInterval,
        session: URLSession,
        releasesURL: URL
    ) async -> Data? {
        var request = URLRequest(url: releasesURL)
        request.timeoutInterval = timeout
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("2022-11-28", forHTTPHeaderField: "X-GitHub-Api-Version")
        request.setValue("Basalt/\(normalizeVersion(current))", forHTTPHeaderField: "User-Agent")
        guard let (data, response) = try? await session.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              data.count <= maxResponseBytes else {
            return nil
        }
        return data
    }
}

private struct GitHubReleaseAssetPayload: Decodable {
    let name: String
    let browserDownloadURL: String
    let size: Int?
    let digest: String?

    enum CodingKeys: String, CodingKey {
        case name
        case browserDownloadURL = "browser_download_url"
        case size
        case digest
    }
}

private struct GitHubReleasePayload: Decodable {
    let tagName: String
    let name: String?
    let htmlURL: String?
    let body: String?
    let publishedAt: String?
    let draft: Bool?
    let prerelease: Bool?
    let assets: [GitHubReleaseAssetPayload]?

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case name
        case htmlURL = "html_url"
        case body
        case publishedAt = "published_at"
        case draft
        case prerelease
        case assets
    }
}
