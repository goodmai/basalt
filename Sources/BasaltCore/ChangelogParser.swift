import Foundation

public struct ChangelogSection: Sendable, Equatable {
    public var version: String
    public var date: String?
    public var heading: String
    public var body: String

    public init(version: String, date: String?, heading: String, body: String) {
        self.version = version
        self.date = date
        self.heading = heading
        self.body = body
    }
}

public enum ChangelogParser {
    public static let maxChangelogBytes = 4 * 1024 * 1024

    public static func parse(_ markdown: String) -> [ChangelogSection] {
        var sections: [ChangelogSection] = []
        var currentHeader: (version: String, date: String?, heading: String)?
        var currentLines: [String] = []
        var inCodeFence = false

        for rawLine in markdown.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine)
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                inCodeFence.toggle()
            }
            if !inCodeFence, line.hasPrefix("## ") {
                if let header = currentHeader {
                    let body = currentLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
                    sections.append(ChangelogSection(version: header.version, date: header.date, heading: header.heading, body: body))
                }
                let heading = String(line.dropFirst(3)).trimmingCharacters(in: .whitespacesAndNewlines)
                currentHeader = parseHeading(heading)
                currentLines = []
                continue
            }
            if currentHeader != nil {
                currentLines.append(line)
            }
        }
        if let header = currentHeader {
            let body = currentLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            sections.append(ChangelogSection(version: header.version, date: header.date, heading: header.heading, body: body))
        }
        return sections
    }

    public static func section(for version: String?, in markdown: String) -> ChangelogSection? {
        let sections = parse(markdown)
        guard !sections.isEmpty else { return nil }
        if let requested = version?.trimmingCharacters(in: .whitespacesAndNewlines), !requested.isEmpty {
            let normalized = ReleaseUpdateCheckCore.normalizeVersion(requested)
            return sections.first { section in
                section.version.caseInsensitiveCompare(requested) == .orderedSame
                    || ReleaseUpdateCheckCore.normalizeVersion(section.version).caseInsensitiveCompare(normalized) == .orderedSame
            }
        }
        if let released = sections.first(where: { $0.version.caseInsensitiveCompare("unreleased") != .orderedSame && !$0.body.isEmpty }) {
            return released
        }
        return sections.first(where: { !$0.body.isEmpty }) ?? sections.first
    }

    public static func summary(from markdown: String, limit: Int = 5) -> [ChangelogSection] {
        guard limit > 0 else { return [] }
        let nonEmpty = parse(markdown).filter { !$0.body.isEmpty }
        return Array(nonEmpty.prefix(limit))
    }

    public static func locateChangelogFile(
        startingAt currentDirectory: String = FileManager.default.currentDirectoryPath,
        executablePath: String? = CommandLine.arguments.first
    ) -> URL? {
        var candidates: [URL] = []
        var dir = URL(fileURLWithPath: currentDirectory).standardizedFileURL
        for _ in 0 ..< 5 {
            candidates.append(dir.appending(path: "CHANGELOG.md"))
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path { break }
            dir = parent
        }
        if let executablePath, !executablePath.isEmpty {
            let execDir = URL(fileURLWithPath: executablePath).resolvingSymlinksInPath().deletingLastPathComponent()
            candidates.append(execDir.appending(path: "CHANGELOG.md"))
            candidates.append(execDir.deletingLastPathComponent().appending(path: "share/basalt/CHANGELOG.md"))
            candidates.append(execDir.deletingLastPathComponent().deletingLastPathComponent().appending(path: "CHANGELOG.md"))
        }
        for candidate in candidates {
            if ReleaseUpdateCheckCore.readRegularFile(at: candidate, maxBytes: maxChangelogBytes) != nil {
                return candidate
            }
        }
        return nil
    }

    public static func loadChangelogMarkdown(at url: URL) -> String? {
        guard let data = ReleaseUpdateCheckCore.readRegularFile(at: url, maxBytes: maxChangelogBytes) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    public static func embeddedSummary(for version: String = HealthResponse.version) -> ChangelogSection {
        let normalized = ReleaseUpdateCheckCore.normalizeVersion(version)
        let body = """
        Basalt v\(normalized) — local Apple Silicon MLX inference runtime, server (REST + MCP), CLI, and macOS app.

        Full release history and benchmarks are published at:
        \(ReleaseUpdateCheckCore.releasesPageURL.absoluteString)
        """
        return ChangelogSection(
            version: normalized,
            date: nil,
            heading: "v\(normalized)",
            body: body
        )
    }

    public static func formatCLIUpdateNotice(
        _ update: ReleaseUpdate,
        currentVersion: String = HealthResponse.version,
        ansi: Bool
    ) -> String {
        let current = ReleaseUpdateCheckCore.normalizeVersion(currentVersion)
        let headline = "Update available: Basalt v\(current) → v\(update.version)"
        let details = "Release: \(update.url.absoluteString)  (run `basalt --changelog` for release notes)"
        if ansi {
            return "\(bold(headline))\n\(dim(details))\n"
        }
        return "\(headline)\n\(details)\n"
    }

    public static func formatSectionHeader(_ section: ChangelogSection) -> String {
        if let date = section.date, !date.isEmpty {
            return "Basalt v\(section.version) — \(date)"
        }
        if section.version.caseInsensitiveCompare("unreleased") == .orderedSame {
            return "Basalt Unreleased"
        }
        return "Basalt v\(section.version)"
    }

    public static func formatReleaseMarkdown(_ update: ReleaseUpdate, currentVersion: String = HealthResponse.version) -> String {
        let current = ReleaseUpdateCheckCore.normalizeVersion(currentVersion)
        let statusLine = ReleaseUpdateCheckCore.isNewer(update.version, than: current)
            ? "Installed: v\(current) → Available: v\(update.version)"
            : "Version: v\(update.version)"
        var parts = ["# \(update.displayTitle)", statusLine, "Release: \(update.url.absoluteString)"]
        if !update.notes.isEmpty {
            parts.append("")
            parts.append(update.notes)
        }
        return parts.joined(separator: "\n")
    }

    private static func parseHeading(_ heading: String) -> (version: String, date: String?, heading: String) {
        let separators = [" — ", " – ", " - "]
        for separator in separators {
            if let range = heading.range(of: separator) {
                let rawVersion = stripBrackets(String(heading[..<range.lowerBound]))
                let date = String(heading[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                return (rawVersion, date.isEmpty ? nil : date, heading)
            }
        }
        if let open = heading.firstIndex(of: "("), let close = heading.lastIndex(of: ")"), open < close {
            let rawVersion = stripBrackets(String(heading[..<open]))
            let date = String(heading[heading.index(after: open) ..< close]).trimmingCharacters(in: .whitespacesAndNewlines)
            return (rawVersion, date.isEmpty ? nil : date, heading)
        }
        return (stripBrackets(heading), nil, heading)
    }

    private static func stripBrackets(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: CharacterSet(charactersIn: "[] \t"))
        if trimmed.caseInsensitiveCompare("unreleased") == .orderedSame {
            return "Unreleased"
        }
        let normalized = ReleaseUpdateCheckCore.normalizeVersion(trimmed)
        return normalized.isEmpty ? trimmed : normalized
    }
}
