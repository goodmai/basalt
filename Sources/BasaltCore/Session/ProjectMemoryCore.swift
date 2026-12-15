import Foundation

public enum ProjectMemorySection: String, Codable, Sendable, CaseIterable {
    case codebase = "Codebase"
    case workflow = "Workflow"

    public var headingLine: String {
        "# \(rawValue)"
    }
}

public struct ProjectMemoryAddition: Codable, Sendable, Equatable {
    public let section: ProjectMemorySection
    public let bullet: String

    public init(section: ProjectMemorySection, bullet: String) {
        self.section = section
        self.bullet = bullet
    }
}

public struct ProjectMemoryUpdate: Codable, Sendable, Equatable {
    public let oldBullet: String
    public let newBullet: String
    public let section: ProjectMemorySection?

    public init(
        oldBullet: String,
        newBullet: String,
        section: ProjectMemorySection? = nil
    ) {
        self.oldBullet = oldBullet
        self.newBullet = newBullet
        self.section = section
    }
}

public struct ProjectMemoryDiff: Codable, Sendable, Equatable {
    public let additions: [ProjectMemoryAddition]
    public let updates: [ProjectMemoryUpdate]
    public let deletions: [String]

    public init(
        additions: [ProjectMemoryAddition] = [],
        updates: [ProjectMemoryUpdate] = [],
        deletions: [String] = []
    ) {
        self.additions = additions
        self.updates = updates
        self.deletions = deletions
    }
}

public struct ProjectMemoryApplyOutcome: Sendable, Equatable {
    public let markdown: String
    public let lineCount: Int
    public let addedCount: Int
    public let updatedCount: Int
    public let deletedCount: Int
    public let trimmedCount: Int
    public let warnings: [String]
}

public struct ProjectMemoryTranscriptTurn: Sendable, Equatable {
    public let role: String
    public let content: String
    public let toolSummary: String?

    public init(role: String, content: String, toolSummary: String? = nil) {
        self.role = role
        self.content = content
        self.toolSummary = toolSummary
    }
}

public struct ProjectMemoryLedger: Sendable, Equatable {
    public static let defaultMaxLines = 150
    public static let defaultTranscriptMaxChars = 35_000

    public var codebase: [String]
    public var workflow: [String]

    public init(codebase: [String] = [], workflow: [String] = []) {
        self.codebase = codebase
        self.workflow = workflow
    }

    public static func parse(_ markdown: String) -> ProjectMemoryLedger {
        var ledger = ProjectMemoryLedger()
        var activeSection: ProjectMemorySection = .codebase
        var seen: Set<String> = []
        for rawLine in markdown.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if let section = parseSectionHeader(trimmed) {
                activeSection = section
                continue
            }
            if let bullet = normalizeBulletText(trimmed) {
                let key = deduplicationKey(bullet)
                if seen.insert(key).inserted {
                    ledger.append(bullet, to: activeSection)
                }
            }
        }
        return ledger
    }

    public func render() -> String {
        var blocks: [String] = []
        if !codebase.isEmpty {
            let lines = [ProjectMemorySection.codebase.headingLine] + codebase.map { "- \($0)" }
            blocks.append(lines.joined(separator: "\n"))
        }
        if !workflow.isEmpty {
            let lines = [ProjectMemorySection.workflow.headingLine] + workflow.map { "- \($0)" }
            blocks.append(lines.joined(separator: "\n"))
        }
        return blocks.joined(separator: "\n\n")
    }

    public var renderedLineCount: Int {
        let text = render()
        if text.isEmpty { return 0 }
        return text.split(separator: "\n", omittingEmptySubsequences: false).count
    }

    public mutating func apply(
        _ diff: ProjectMemoryDiff,
        maxLines: Int = defaultMaxLines
    ) -> ProjectMemoryApplyOutcome {
        var warnings: [String] = []
        let deleted = applyDeletions(diff.deletions, warnings: &warnings)
        let updated = applyUpdates(diff.updates, warnings: &warnings)
        let added = applyAdditions(diff.additions, warnings: &warnings)
        let trimmed = enforceLineBudget(maxLines: max(0, maxLines))
        let markdown = render()
        let lineCount = markdown.isEmpty ? 0 : markdown.split(separator: "\n", omittingEmptySubsequences: false).count
        return ProjectMemoryApplyOutcome(
            markdown: markdown,
            lineCount: lineCount,
            addedCount: added,
            updatedCount: updated,
            deletedCount: deleted,
            trimmedCount: trimmed,
            warnings: warnings
        )
    }

    public mutating func enforceLineBudget(maxLines: Int = defaultMaxLines) -> Int {
        let limit = max(0, maxLines)
        var trimmed = 0
        while renderedLineCount > limit, (!codebase.isEmpty || !workflow.isEmpty) {
            if codebase.count >= workflow.count, !codebase.isEmpty {
                codebase.removeFirst()
            } else if !workflow.isEmpty {
                workflow.removeFirst()
            } else {
                break
            }
            trimmed += 1
        }
        return trimmed
    }

    public static func buildExtractionTranscript(
        turns: [ProjectMemoryTranscriptTurn],
        maxChars: Int = defaultTranscriptMaxChars
    ) -> String {
        let cap = max(0, maxChars)
        guard cap > 0, !turns.isEmpty else { return "" }
        var chunks: [String] = []
        var used = 0
        for turn in turns.reversed() {
            let formatted = formatTurn(turn)
            let separatorCost = chunks.isEmpty ? 0 : 2
            if used + separatorCost + formatted.count <= cap {
                chunks.append(formatted)
                used += separatorCost + formatted.count
            } else {
                let remaining = cap - used - separatorCost
                if remaining > 32 {
                    let marker = "\n...[truncated]"
                    let prefixLen = max(0, remaining - marker.count)
                    chunks.append(String(formatted.prefix(prefixLen)) + marker)
                }
                break
            }
        }
        return chunks.reversed().joined(separator: "\n\n")
    }
}

private extension ProjectMemoryLedger {
    mutating func append(_ bullet: String, to section: ProjectMemorySection) {
        switch section {
        case .codebase: codebase.append(bullet)
        case .workflow: workflow.append(bullet)
        }
    }

    func containsNormalizedKey(_ key: String) -> Bool {
        codebase.contains { Self.deduplicationKey($0) == key }
            || workflow.contains { Self.deduplicationKey($0) == key }
    }

    mutating func applyDeletions(_ deletions: [String], warnings: inout [String]) -> Int {
        var count = 0
        for raw in deletions {
            guard let target = Self.normalizeBulletText(raw) else { continue }
            let key = Self.deduplicationKey(target)
            if let idx = codebase.firstIndex(where: { Self.deduplicationKey($0) == key }) {
                codebase.remove(at: idx)
                count += 1
            } else if let idx = workflow.firstIndex(where: { Self.deduplicationKey($0) == key }) {
                workflow.remove(at: idx)
                count += 1
            } else {
                warnings.append("deletion target not found: \(target)")
            }
        }
        return count
    }

    mutating func applyUpdates(_ updates: [ProjectMemoryUpdate], warnings: inout [String]) -> Int {
        var count = 0
        for item in updates {
            guard let oldText = Self.normalizeBulletText(item.oldBullet),
                  let newText = Self.normalizeBulletText(item.newBullet) else { continue }
            let oldKey = Self.deduplicationKey(oldText)
            let newKey = Self.deduplicationKey(newText)
            if let idx = codebase.firstIndex(where: { Self.deduplicationKey($0) == oldKey }) {
                if oldKey != newKey, containsNormalizedKey(newKey) {
                    codebase.remove(at: idx)
                } else if let dest = item.section, dest != .codebase {
                    codebase.remove(at: idx)
                    append(newText, to: dest)
                } else {
                    codebase[idx] = newText
                }
                count += 1
            } else if let idx = workflow.firstIndex(where: { Self.deduplicationKey($0) == oldKey }) {
                if oldKey != newKey, containsNormalizedKey(newKey) {
                    workflow.remove(at: idx)
                } else if let dest = item.section, dest != .workflow {
                    workflow.remove(at: idx)
                    append(newText, to: dest)
                } else {
                    workflow[idx] = newText
                }
                count += 1
            } else {
                warnings.append("update target not found: \(oldText)")
            }
        }
        return count
    }

    mutating func applyAdditions(_ additions: [ProjectMemoryAddition], warnings: inout [String]) -> Int {
        var count = 0
        for item in additions {
            guard let bullet = Self.normalizeBulletText(item.bullet) else { continue }
            let key = Self.deduplicationKey(bullet)
            if containsNormalizedKey(key) {
                warnings.append("duplicate bullet skipped: \(bullet)")
                continue
            }
            append(bullet, to: item.section)
            count += 1
        }
        return count
    }

    static func parseSectionHeader(_ line: String) -> ProjectMemorySection? {
        guard line.hasPrefix("#") else { return nil }
        let title = line.drop(while: { $0 == "#" })
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch title {
        case "codebase": return .codebase
        case "workflow": return .workflow
        default: return nil
        }
    }

    static func normalizeBulletText(_ raw: String) -> String? {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("- ") || text.hasPrefix("* ") {
            text = String(text.dropFirst(2))
        }
        let collapsed = text.split(whereSeparator: { $0.isNewline || $0 == "\t" })
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        return collapsed.isEmpty ? nil : collapsed
    }

    static func deduplicationKey(_ bullet: String) -> String {
        bullet.split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
            .lowercased()
    }

    static func formatTurn(_ turn: ProjectMemoryTranscriptTurn) -> String {
        var lines = ["[\(turn.role)] \(turn.content)"]
        if let summary = turn.toolSummary, !summary.isEmpty {
            lines.append("tools: \(summary)")
        }
        return lines.joined(separator: "\n")
    }
}
