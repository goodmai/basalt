import Foundation

public enum SelfUpdateError: Error, Sendable, Equatable, CustomStringConvertible {
    case missingAsset(String)
    case missingChecksum(String)
    case untrustedURL(String)
    case downloadTooLarge(Int)
    case downloadFailed(String)
    case checksumMismatch(expected: String, actual: String)
    case unsafeArchive(String)
    case extractionFailed(String)
    case verificationFailed(String)
    case installFailed(String)
    case lockBusy

    public var description: String {
        switch self {
        case .missingAsset(let detail): return "Missing release asset: \(detail)"
        case .missingChecksum(let detail): return "Missing SHA-256 checksum: \(detail)"
        case .untrustedURL(let url): return "Untrusted download URL: \(url)"
        case .downloadTooLarge(let bytes): return "Update archive exceeds size limit (\(bytes) bytes)"
        case .downloadFailed(let detail): return "Download failed: \(detail)"
        case .checksumMismatch(let expected, let actual): return "SHA-256 mismatch (expected \(expected), got \(actual))"
        case .unsafeArchive(let detail): return "Unsafe archive contents: \(detail)"
        case .extractionFailed(let detail): return "Extraction failed: \(detail)"
        case .verificationFailed(let detail): return "Verification failed: \(detail)"
        case .installFailed(let detail): return "Install failed: \(detail)"
        case .lockBusy: return "Another update is already in progress"
        }
    }
}

public enum BasaltInstallKind: Sendable, Equatable {
    case appBundle(URL)
    case standaloneCLI(directory: URL, binary: URL)
    case homebrew(formula: String)
    case developmentBuild(URL)
}

public struct SelfUpdateState: Sendable, Equatable, Codable {
    public var lastAttemptAt: Date?
    public var lastAttemptedVersion: String?
    public var consecutiveFailures: Int
    public var nextAllowedAttemptAt: Date?
    public var lastInstalledVersion: String?
    public var lastInstalledAt: Date?
    public var lastError: String?
    public var lastAcceptedFeedSequence: UInt64?

    public init() {
        self.lastAttemptAt = nil
        self.lastAttemptedVersion = nil
        self.consecutiveFailures = 0
        self.nextAllowedAttemptAt = nil
        self.lastInstalledVersion = nil
        self.lastInstalledAt = nil
        self.lastError = nil
        self.lastAcceptedFeedSequence = nil
    }
}

public enum SelfUpdateCore {
    public static let maxDownloadBytes = 512 * 1024 * 1024
    public static let maxManifestBytes = 64 * 1024
    public static let maxArchiveEntries = 10_000
    public static let maxStateBytes = 64 * 1024

    public static var defaultCacheDirectoryURL: URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/basalt")
    }

    public static var defaultStateURL: URL {
        defaultCacheDirectoryURL.appending(path: "update-state.json")
    }

    public static var defaultLockURL: URL {
        defaultCacheDirectoryURL.appending(path: "auto-update.lock")
    }

    public static var defaultStagingRootURL: URL {
        defaultCacheDirectoryURL.appending(path: "staging")
    }

    public static func detectInstallKind(
        executableURL: URL,
        bundleURL: URL? = nil,
        resolveSymlinks: Bool = true
    ) -> BasaltInstallKind {
        let standardized = executableURL.standardizedFileURL
        let resolved = resolveSymlinks ? standardized.resolvingSymlinksInPath().standardizedFileURL : standardized
        if isDevelopmentPath(resolved.path) || isDevelopmentPath(standardized.path) {
            return .developmentBuild(resolved)
        }
        if let formula = homebrewFormula(in: resolved.path) ?? homebrewFormula(in: standardized.path) {
            return .homebrew(formula: formula)
        }
        if let bundleURL, bundleURL.pathExtension.lowercased() == "app" {
            let cleanBundle = bundleURL.standardizedFileURL
            if isDevelopmentPath(cleanBundle.path) {
                return .developmentBuild(cleanBundle)
            }
            return .appBundle(cleanBundle)
        }
        if let appURL = enclosingAppBundle(for: resolved) {
            return .appBundle(appURL)
        }
        return .standaloneCLI(directory: resolved.deletingLastPathComponent(), binary: resolved)
    }

    public static func selectCLIAsset(in release: ReleaseUpdate) -> ReleaseAsset? {
        let ver = ReleaseUpdateCheckCore.normalizeVersion(release.version)
        let preferred = "basalt-v\(ver)-macos-arm64.tar.gz"
        if let match = release.assets.first(where: { $0.name == preferred }) {
            return match
        }
        return release.assets.first(where: { $0.name == "basalt-macos-arm64.tar.gz" })
    }

    public static func selectAppAsset(in release: ReleaseUpdate) -> ReleaseAsset? {
        let ver = ReleaseUpdateCheckCore.normalizeVersion(release.version)
        let preferred = "Basalt-\(ver).zip"
        if let match = release.assets.first(where: { $0.name == preferred }) {
            return match
        }
        return release.assets.first(where: { $0.name == "Basalt-v\(ver).zip" })
    }

    public static func selectChecksumManifestAsset(in release: ReleaseUpdate) -> ReleaseAsset? {
        release.assets.first(where: { $0.name == "basalt-sha256.txt" })
    }

    public static func parseDigest(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.lowercased().hasPrefix("sha256:") else { return nil }
        let hex = String(trimmed.dropFirst(7)).lowercased()
        return isValidSHA256Hex(hex) ? hex : nil
    }

    public static func parseChecksumManifest(_ text: String) -> [String: String] {
        var result: [String: String] = [:]
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty, !line.hasPrefix("#") else { continue }
            let parts = line.split(maxSplits: 1, whereSeparator: { $0 == " " || $0 == "\t" })
            guard parts.count == 2 else { continue }
            let hex = String(parts[0]).lowercased()
            guard isValidSHA256Hex(hex) else { continue }
            var name = String(parts[1]).trimmingCharacters(in: .whitespaces)
            if name.hasPrefix("*") { name.removeFirst() }
            if name.hasPrefix("./") { name.removeFirst(2) }
            guard !name.isEmpty else { continue }
            result[name] = hex
        }
        return result
    }

    public static func resolveExpectedSHA256(for asset: ReleaseAsset, manifestText: String?) -> String? {
        let digestHex = parseDigest(asset.digest)
        let manifestHex = manifestText.flatMap { parseChecksumManifest($0)[asset.name] }
        if let digestHex, let manifestHex {
            return digestHex == manifestHex ? digestHex : nil
        }
        return digestHex ?? manifestHex
    }

    private static func isDevelopmentPath(_ path: String) -> Bool {
        let markers = ["/.build/", "/DerivedData/", "/SourcePackages/", "/Intermediates.noindex/"]
        return markers.contains(where: { path.contains($0) })
    }

    private static func homebrewFormula(in path: String) -> String? {
        let components = path.split(separator: "/").map(String.init)
        guard let index = components.firstIndex(of: "Cellar"), index + 1 < components.count else {
            return nil
        }
        let formula = components[index + 1]
        guard !formula.isEmpty else { return nil }
        return formula == "basalt" ? "goodmai/basalt/basalt" : formula
    }

    private static func enclosingAppBundle(for url: URL) -> URL? {
        var current = url.deletingLastPathComponent()
        while current.path != "/" {
            if current.pathExtension.lowercased() == "app" {
                let prefix = current.path + "/Contents/"
                if url.path.hasPrefix(prefix) {
                    return current
                }
            }
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { break }
            current = parent
        }
        return nil
    }

    private static func isValidSHA256Hex(_ hex: String) -> Bool {
        hex.count == 64 && hex.unicodeScalars.allSatisfy {
            ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f")
        }
    }
}

extension SelfUpdateCore {
    public static func validateArchiveEntryPath(_ path: String) -> Bool {
        guard !path.isEmpty,
              !path.hasPrefix("/"),
              !path.hasPrefix("\\"),
              !path.hasPrefix("~"),
              !path.contains("\\") else {
            return false
        }
        for scalar in path.unicodeScalars {
            if scalar.value == 0 || scalar.value < 0x20 || scalar.value == 0x7F {
                return false
            }
        }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return !parts.contains("..")
    }

    public static func validateArchiveSymlink(entryPath: String, linkTarget: String) -> Bool {
        guard validateArchiveEntryPath(entryPath),
              !linkTarget.isEmpty,
              !linkTarget.hasPrefix("/"),
              !linkTarget.hasPrefix("\\"),
              !linkTarget.contains("\\") else {
            return false
        }
        for scalar in linkTarget.unicodeScalars {
            if scalar.value == 0 || scalar.value < 0x20 || scalar.value == 0x7F {
                return false
            }
        }
        var stack = normalizedComponents(entryPath)
        guard !stack.isEmpty else { return false }
        stack.removeLast()
        for part in linkTarget.split(separator: "/", omittingEmptySubsequences: true) {
            if part == "." { continue }
            if part == ".." {
                if stack.isEmpty { return false }
                stack.removeLast()
            } else {
                stack.append(String(part))
            }
        }
        return true
    }

    public static func validateTarListing(
        _ listing: String,
        maxTotalBytes: Int = maxDownloadBytes
    ) throws(SelfUpdateError) {
        var count = 0
        var totalBytes = 0
        for rawLine in listing.split(whereSeparator: \.isNewline) {
            let line = String(rawLine)
            if line.trimmingCharacters(in: .whitespaces).isEmpty { continue }
            count += 1
            guard count <= maxArchiveEntries else {
                throw .unsafeArchive("archive exceeds \(maxArchiveEntries) entries")
            }
            let parsed = try parseTarListingLine(line)
            totalBytes += parsed.size
            guard totalBytes <= maxTotalBytes else {
                throw .downloadTooLarge(totalBytes)
            }
        }
        guard count > 0 else {
            throw .unsafeArchive("archive is empty")
        }
    }

    public static func validateZipInfoListing(
        _ listing: String,
        maxTotalBytes: Int = maxDownloadBytes
    ) throws(SelfUpdateError) -> [String] {
        var symlinks: [String] = []
        var count = 0
        var totalBytes = 0
        for rawLine in listing.split(whereSeparator: \.isNewline) {
            let line = String(rawLine)
            guard isZipInfoEntryLine(line) else { continue }
            count += 1
            guard count <= maxArchiveEntries else {
                throw .unsafeArchive("archive exceeds \(maxArchiveEntries) entries")
            }
            let (mode, size, path) = try parseZipInfoLine(line)
            guard validateArchiveEntryPath(path) else {
                throw .unsafeArchive("invalid entry path: \(path)")
            }
            totalBytes += size
            guard totalBytes <= maxTotalBytes else {
                throw .downloadTooLarge(totalBytes)
            }
            if mode.hasPrefix("l") {
                symlinks.append(path)
            }
        }
        guard count > 0 else {
            throw .unsafeArchive("archive is empty")
        }
        return symlinks
    }
}

extension SelfUpdateCore {
    private static func normalizedComponents(_ path: String) -> [String] {
        path.split(separator: "/", omittingEmptySubsequences: true)
            .filter { $0 != "." }
            .map(String.init)
    }

    private static func parseTarListingLine(_ line: String) throws(SelfUpdateError) -> (size: Int, path: String) {
        let fields = splitColumns(line, maxColumns: 9)
        guard fields.count == 9 else {
            throw .unsafeArchive("unrecognized tar entry: \(line)")
        }
        let mode = fields[0]
        guard let kind = mode.first, kind == "-" || kind == "d" || kind == "l" || kind == "h" else {
            throw .unsafeArchive("disallowed tar file type in mode \(mode)")
        }
        let size = max(0, Int(fields[4]) ?? 0)
        let rest = fields[8]
        if kind == "l" {
            guard let arrow = rest.range(of: " -> ") else {
                throw .unsafeArchive("malformed symlink entry: \(rest)")
            }
            let path = String(rest[..<arrow.lowerBound])
            let target = String(rest[arrow.upperBound...])
            guard validateArchiveSymlink(entryPath: path, linkTarget: target) else {
                throw .unsafeArchive("escaping symlink \(path) -> \(target)")
            }
            return (size, path)
        }
        if kind == "h" {
            guard let linkRange = rest.range(of: " link to ") else {
                throw .unsafeArchive("malformed hardlink entry: \(rest)")
            }
            let path = String(rest[..<linkRange.lowerBound])
            let target = String(rest[linkRange.upperBound...])
            guard validateArchiveEntryPath(path), validateArchiveEntryPath(target) else {
                throw .unsafeArchive("escaping hardlink \(path) -> \(target)")
            }
            return (size, path)
        }
        guard validateArchiveEntryPath(rest) else {
            throw .unsafeArchive("invalid entry path: \(rest)")
        }
        return (size, rest)
    }

    private static func isZipInfoEntryLine(_ line: String) -> Bool {
        guard let first = line.first else { return false }
        return first == "-" || first == "d" || first == "l" || first == "b" || first == "c" || first == "p"
    }

    private static func parseZipInfoLine(_ line: String) throws(SelfUpdateError) -> (mode: String, size: Int, path: String) {
        let fields = splitColumns(line, maxColumns: 10)
        guard fields.count == 10 else {
            throw .unsafeArchive("unrecognized zip entry: \(line)")
        }
        let mode = fields[0]
        guard let kind = mode.first, kind == "-" || kind == "d" || kind == "l" else {
            throw .unsafeArchive("disallowed zip file type in mode \(mode)")
        }
        let size = max(0, Int(fields[3]) ?? 0)
        return (mode, size, fields[9])
    }

    private static func splitColumns(_ line: String, maxColumns: Int) -> [String] {
        var cols: [String] = []
        cols.reserveCapacity(maxColumns)
        var index = line.startIndex
        while index < line.endIndex, cols.count < maxColumns - 1 {
            while index < line.endIndex, line[index] == " " || line[index] == "\t" {
                index = line.index(after: index)
            }
            guard index < line.endIndex else { break }
            var end = index
            while end < line.endIndex, line[end] != " ", line[end] != "\t" {
                end = line.index(after: end)
            }
            cols.append(String(line[index ..< end]))
            index = end
        }
        while index < line.endIndex, line[index] == " " || line[index] == "\t" {
            index = line.index(after: index)
        }
        if index < line.endIndex {
            cols.append(String(line[index...]))
        }
        return cols
    }
}

extension SelfUpdateCore {
    public static func backoffInterval(failures: Int) -> TimeInterval {
        switch max(0, min(failures, 10)) {
        case 0: return 0
        case 1: return 900
        case 2: return 3_600
        case 3: return 21_600
        default: return 86_400
        }
    }

    public static func shouldAttemptAutoUpdate(
        state: SelfUpdateState?,
        targetVersion: String,
        currentVersion: String,
        now: Date
    ) -> Bool {
        let normalizedTarget = ReleaseUpdateCheckCore.normalizeVersion(targetVersion)
        guard ReleaseUpdateCheckCore.isNewer(normalizedTarget, than: currentVersion) else {
            return false
        }
        guard let state else { return true }
        if let installed = state.lastInstalledVersion,
           ReleaseUpdateCheckCore.normalizeVersion(installed) == normalizedTarget {
            return false
        }
        if let attempted = state.lastAttemptedVersion,
           ReleaseUpdateCheckCore.isNewer(normalizedTarget, than: attempted) {
            return true
        }
        if let nextAllowed = state.nextAllowedAttemptAt {
            return now >= nextAllowed
        }
        return true
    }

    public static func recordSuccess(
        state: SelfUpdateState?,
        version: String,
        now: Date
    ) -> SelfUpdateState {
        let normalized = ReleaseUpdateCheckCore.normalizeVersion(version)
        var next = SelfUpdateState()
        next.lastAttemptAt = now
        next.lastAttemptedVersion = normalized
        next.consecutiveFailures = 0
        next.nextAllowedAttemptAt = nil
        next.lastInstalledVersion = normalized
        next.lastInstalledAt = now
        next.lastError = nil
        return next
    }

    public static func recordFailure(
        state: SelfUpdateState?,
        version: String,
        error: String,
        now: Date
    ) -> SelfUpdateState {
        let normalized = ReleaseUpdateCheckCore.normalizeVersion(version)
        let sameVersion = state?.lastAttemptedVersion.map {
            ReleaseUpdateCheckCore.normalizeVersion($0) == normalized
        } ?? false
        let failures = sameVersion ? (state?.consecutiveFailures ?? 0) + 1 : 1
        let delay = backoffInterval(failures: failures)
        var next = SelfUpdateState()
        next.lastAttemptAt = now
        next.lastAttemptedVersion = normalized
        next.consecutiveFailures = failures
        next.nextAllowedAttemptAt = now.addingTimeInterval(delay)
        next.lastInstalledVersion = state?.lastInstalledVersion
        next.lastInstalledAt = state?.lastInstalledAt
        next.lastError = error
        return next
    }

    public static func loadState(at url: URL = defaultStateURL) -> SelfUpdateState? {
        guard let data = ReleaseUpdateCheckCore.readRegularFile(at: url, maxBytes: maxStateBytes) else {
            return nil
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(SelfUpdateState.self, from: data)
    }

    public static func saveState(_ state: SelfUpdateState, at url: URL = defaultStateURL) {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(state) else { return }
        _ = ReleaseUpdateCheckCore.writeProtectedFile(data, to: url)
    }
}
