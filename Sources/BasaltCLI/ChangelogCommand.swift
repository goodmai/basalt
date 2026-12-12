import ArgumentParser
import BasaltCore
import BasaltUI
import Foundation

public struct ChangelogRequest: Sendable {
    public var version: String?
    public var all: Bool
    public var remote: Bool
    public var raw: Bool
    public var currentVersion: String = HealthResponse.version
    public var cacheURL: URL = ReleaseUpdateCheckCore.defaultCacheURL
    public var changelogURL: URL? = ChangelogParser.locateChangelogFile()
    public var colorize: Bool = TerminalUI.isStdoutTTY

    public init(
        version: String? = nil,
        all: Bool = false,
        remote: Bool = false,
        raw: Bool = false
    ) {
        self.version = version
        self.all = all
        self.remote = remote
        self.raw = raw
    }
}

public struct ChangelogCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "changelog",
        abstract: "Display release notes and changelog for Basalt."
    )

    @Option(name: .long, help: "Show release notes for a specific version (e.g. 0.17.0)")
    public var version: String?

    @Flag(name: .long, help: "Show recent releases summary instead of only the latest")
    public var all: Bool = false

    @Flag(name: .long, help: "Fetch the latest release notes from GitHub Releases")
    public var remote: Bool = false

    @Flag(name: .long, help: "Output raw Markdown without terminal formatting")
    public var raw: Bool = false

    public init() {}

    public mutating func run() async throws {
        try await Self.display(ChangelogRequest(version: version, all: all, remote: remote, raw: raw))
    }

    public static func display(
        _ request: ChangelogRequest = ChangelogRequest(),
        fetchRemote: @Sendable () async -> ReleaseUpdate? = { await ReleaseUpdateCheckCore.fetchReleaseAny(timeout: 5) }
    ) async throws {
        let output = try await resolveOutput(request, fetchRemote: fetchRemote)
        print(output)
    }

    public static func resolveOutput(
        _ request: ChangelogRequest = ChangelogRequest(),
        fetchRemote: @Sendable () async -> ReleaseUpdate? = { await ReleaseUpdateCheckCore.fetchReleaseAny(timeout: 5) }
    ) async throws -> String {
        let useColor = request.colorize && !request.raw
        if request.remote, let fetched = await fetchRemote() {
            if ReleaseUpdateCheckCore.isNewer(fetched.version, than: request.currentVersion) {
                ReleaseUpdateCheckCore.saveCache(
                    ReleaseUpdateCacheEntry(checkedAt: Date(), currentVersion: request.currentVersion, latest: fetched),
                    at: request.cacheURL
                )
            }
            return renderMarkdown(ChangelogParser.formatReleaseMarkdown(fetched, currentVersion: request.currentVersion), colorize: useColor)
        }
        if !request.all, let cached = matchingCachedRelease(request) {
            return renderMarkdown(ChangelogParser.formatReleaseMarkdown(cached, currentVersion: request.currentVersion), colorize: useColor)
        }
        if let changelogURL = request.changelogURL, let markdown = ChangelogParser.loadChangelogMarkdown(at: changelogURL) {
            return try resolveFromMarkdown(markdown, request: request, useColor: useColor)
        }
        if let requested = request.version {
            throw ValidationError("No local CHANGELOG.md found for version '\(requested)'. Try `basalt --changelog --remote`.")
        }
        let fallback = ChangelogParser.embeddedSummary(for: request.currentVersion)
        let composed = "# \(ChangelogParser.formatSectionHeader(fallback))\n\n\(fallback.body)"
        return renderMarkdown(composed, colorize: useColor)
    }

    private static func resolveFromMarkdown(
        _ markdown: String,
        request: ChangelogRequest,
        useColor: Bool
    ) throws -> String {
        if request.all {
            let sections = ChangelogParser.summary(from: markdown, limit: 5)
            let combined = sections.map { "# \(ChangelogParser.formatSectionHeader($0))\n\n\($0.body)" }.joined(separator: "\n\n---\n\n")
            return renderMarkdown(combined, colorize: useColor)
        }
        if let section = ChangelogParser.section(for: request.version, in: markdown) {
            let composed = "# \(ChangelogParser.formatSectionHeader(section))\n\n\(section.body)"
            return renderMarkdown(composed, colorize: useColor)
        }
        if let requested = request.version {
            let available = ChangelogParser.summary(from: markdown, limit: 8).map(\.version).joined(separator: ", ")
            throw ValidationError("No changelog section found for version '\(requested)'. Available: \(available)")
        }
        let fallback = ChangelogParser.embeddedSummary(for: request.currentVersion)
        return renderMarkdown("# \(ChangelogParser.formatSectionHeader(fallback))\n\n\(fallback.body)", colorize: useColor)
    }

    private static func matchingCachedRelease(_ request: ChangelogRequest) -> ReleaseUpdate? {
        guard let cached = ReleaseUpdateCheckCore.loadCache(at: request.cacheURL)?.latest, !cached.notes.isEmpty else {
            return nil
        }
        if let version = request.version {
            let target = ReleaseUpdateCheckCore.normalizeVersion(version)
            return ReleaseUpdateCheckCore.normalizeVersion(cached.version).caseInsensitiveCompare(target) == .orderedSame ? cached : nil
        }
        return ReleaseUpdateCheckCore.isNewer(cached.version, than: request.currentVersion) ? cached : nil
    }

    private static func renderMarkdown(_ markdown: String, colorize: Bool) -> String {
        let trimmed = markdown.trimmingCharacters(in: .whitespacesAndNewlines)
        guard colorize else { return trimmed }
        return MarkdownRenderer.render(trimmed, colorize: true).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
