import Foundation

public struct MarkdownFileReference: Sendable, Equatable {
    public let label: String
    public let rawTarget: String
    public let path: String
    public let section: String?
    public let isScratchpadURI: Bool
    public let lineNumber: Int

    public init(
        label: String,
        rawTarget: String,
        path: String,
        section: String?,
        isScratchpadURI: Bool,
        lineNumber: Int
    ) {
        self.label = label
        self.rawTarget = rawTarget
        self.path = path
        self.section = section
        self.isScratchpadURI = isScratchpadURI
        self.lineNumber = lineNumber
    }
}

public struct RejectedMarkdownFileRef: Sendable, Equatable {
    public let label: String
    public let rawTarget: String
    public let reason: String
    public let lineNumber: Int
}

public struct MarkdownFileScanResult: Sendable, Equatable {
    public let references: [MarkdownFileReference]
    public let rejected: [RejectedMarkdownFileRef]
}

public enum MarkdownFileRefScanner {
    public static func scan(_ markdown: String) -> MarkdownFileScanResult {
        var state = ScannerState()
        let lines = markdown.split(separator: "\n", omittingEmptySubsequences: false)
        for (index, rawLine) in lines.enumerated() {
            let line = String(rawLine)
            let lineNumber = index + 1
            if state.consumeFenceLine(line) { continue }
            if state.inFence { continue }
            scanLine(line, lineNumber: lineNumber, into: &state)
        }
        return MarkdownFileScanResult(references: state.references, rejected: state.rejected)
    }

    public static func scanValidReferences(_ markdown: String) -> [MarkdownFileReference] {
        scan(markdown).references
    }

    public static func extractSection(_ section: String, from markdown: String) -> String? {
        let targetSlug = slugifyHeading(section)
        guard !targetSlug.isEmpty else { return nil }
        var state = FenceState()
        var captureLevel: Int?
        var collected: [String] = []
        for rawLine in markdown.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine)
            if state.consumeFenceLine(line) {
                if captureLevel != nil { collected.append(line) }
                continue
            }
            if !state.inFence, let heading = parseATXHeading(line) {
                if let activeLevel = captureLevel {
                    if heading.level <= activeLevel { break }
                    collected.append(line)
                } else if slugifyHeading(heading.title) == targetSlug {
                    captureLevel = heading.level
                    collected.append(line)
                }
            } else if captureLevel != nil {
                collected.append(line)
            }
        }
        return captureLevel != nil ? collected.joined(separator: "\n") : nil
    }
}

private extension MarkdownFileRefScanner {
    struct FenceState {
        var fenceChar: Character?
        var fenceLength: Int = 0
        var inFence: Bool { fenceChar != nil }

        mutating func consumeFenceLine(_ line: String) -> Bool {
            let trimmed = line.drop(while: { $0 == " " || $0 == "\t" })
            guard let first = trimmed.first, first == "`" || first == "~" else {
                return false
            }
            let runLength = trimmed.prefix(while: { $0 == first }).count
            guard runLength >= 3 else { return false }
            if let active = fenceChar {
                let rest = trimmed.dropFirst(runLength).trimmingCharacters(in: .whitespaces)
                if active == first, runLength >= fenceLength, rest.isEmpty {
                    fenceChar = nil
                    fenceLength = 0
                }
                return true
            }
            fenceChar = first
            fenceLength = runLength
            return true
        }
    }

    struct ScannerState {
        var fence = FenceState()
        var references: [MarkdownFileReference] = []
        var rejected: [RejectedMarkdownFileRef] = []

        var inFence: Bool { fence.inFence }

        mutating func consumeFenceLine(_ line: String) -> Bool {
            fence.consumeFenceLine(line)
        }
    }

    static func scanLine(_ line: String, lineNumber: Int, into state: inout ScannerState) {
        let chars = Array(line)
        var i = 0
        while i < chars.count {
            if chars[i] == "\\" {
                i += 2
                continue
            }
            if chars[i] == "`" {
                i = skipInlineCodeSpan(chars, from: i)
                continue
            }
            if chars[i] == "!", i + 1 < chars.count, chars[i + 1] == "[" {
                i += 2
                continue
            }
            if chars[i] == "[", let parsed = parseMarkdownLink(chars, from: i) {
                classifyLink(
                    label: parsed.label,
                    target: parsed.target,
                    lineNumber: lineNumber,
                    into: &state
                )
                i = parsed.nextIndex
                continue
            }
            i += 1
        }
    }

    static func skipInlineCodeSpan(_ chars: [Character], from start: Int) -> Int {
        var ticks = 0
        while start + ticks < chars.count, chars[start + ticks] == "`" { ticks += 1 }
        var j = start + ticks
        while j < chars.count {
            if chars[j] == "`" {
                var closeTicks = 0
                while j + closeTicks < chars.count, chars[j + closeTicks] == "`" {
                    closeTicks += 1
                }
                if closeTicks == ticks { return j + closeTicks }
                j += closeTicks
            } else {
                j += 1
            }
        }
        return start + ticks
    }
}

private extension MarkdownFileRefScanner {
    static func parseMarkdownLink(
        _ chars: [Character],
        from start: Int
    ) -> (label: String, target: String, nextIndex: Int)? {
        var i = start + 1
        while i < chars.count {
            if chars[i] == "\\" { i += 2; continue }
            if chars[i] == "`" { i = skipInlineCodeSpan(chars, from: i); continue }
            if chars[i] == "[" { return nil }
            if chars[i] == "]" { break }
            i += 1
        }
        guard i < chars.count, chars[i] == "]" else { return nil }
        let label = String(chars[(start + 1) ..< i])
        let openParen = i + 1
        guard openParen < chars.count, chars[openParen] == "(" else { return nil }
        guard let closeParen = findClosingParen(chars, from: openParen + 1) else { return nil }
        let rawTarget = String(chars[(openParen + 1) ..< closeParen])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (label, rawTarget, closeParen + 1)
    }

    static func findClosingParen(_ chars: [Character], from start: Int) -> Int? {
        var depth = 0
        var i = start
        while i < chars.count {
            if chars[i] == "\\" { i += 2; continue }
            if chars[i] == "(" { depth += 1 }
            else if chars[i] == ")" {
                if depth == 0 { return i }
                depth -= 1
            }
            i += 1
        }
        return nil
    }

    static func classifyLink(
        label: String,
        target: String,
        lineNumber: Int,
        into state: inout ScannerState
    ) {
        let cleaned = stripAngleBracketsAndTitle(target)
        guard !cleaned.isEmpty,
              !cleaned.hasPrefix("#"),
              !isExternalScheme(cleaned) else {
            return
        }
        let (path, section) = splitSection(cleaned)
        if let reason = rejectionReason(for: path) {
            state.rejected.append(RejectedMarkdownFileRef(
                label: label,
                rawTarget: cleaned,
                reason: reason,
                lineNumber: lineNumber
            ))
            return
        }
        let isScratchpad = path == "$M" || path.hasPrefix("$M/")
            || path == "${M}" || path.hasPrefix("${M}/")
        state.references.append(MarkdownFileReference(
            label: label,
            rawTarget: cleaned,
            path: path,
            section: section,
            isScratchpadURI: isScratchpad,
            lineNumber: lineNumber
        ))
    }
}

private extension MarkdownFileRefScanner {
    static func stripAngleBracketsAndTitle(_ raw: String) -> String {
        if raw.hasPrefix("<"), let end = raw.firstIndex(of: ">") {
            return String(raw[raw.index(after: raw.startIndex) ..< end])
        }
        if let space = raw.firstIndex(where: { $0 == " " || $0 == "\t" }) {
            return String(raw[..<space])
        }
        return raw
    }

    static func isExternalScheme(_ target: String) -> Bool {
        let lower = target.lowercased()
        return lower.hasPrefix("http://") || lower.hasPrefix("https://")
            || lower.hasPrefix("mailto:") || lower.hasPrefix("data:")
            || lower.hasPrefix("file://")
    }

    static func splitSection(_ target: String) -> (path: String, section: String?) {
        guard let hash = target.firstIndex(of: "#") else { return (target, nil) }
        let path = String(target[..<hash])
        let section = String(target[target.index(after: hash)...])
        return (path, section.isEmpty ? nil : section)
    }

    static func rejectionReason(for path: String) -> String? {
        if path.isEmpty || path.contains("\0") { return "empty_or_null" }
        let relative: String
        if path == "$M" || path == "${M}" {
            return nil
        } else if path.hasPrefix("$M/") {
            relative = String(path.dropFirst(3))
        } else if path.hasPrefix("${M}/") {
            relative = String(path.dropFirst(5))
        } else if path.hasPrefix("/") {
            return "absolute_path"
        } else {
            relative = path
        }
        do {
            _ = try SessionSecureFileIO.normalizeRelativeSegments(relative)
            return nil
        } catch {
            return "parent_escape"
        }
    }

    static func parseATXHeading(_ line: String) -> (level: Int, title: String)? {
        let trimmed = line.drop(while: { $0 == " " })
        let level = trimmed.prefix(while: { $0 == "#" }).count
        guard (1...6).contains(level) else { return nil }
        let rest = trimmed.dropFirst(level)
        guard rest.first == " " || rest.first == "\t" else { return nil }
        let title = rest.trimmingCharacters(in: .whitespaces)
        return title.isEmpty ? nil : (level, title)
    }

    static func slugifyHeading(_ text: String) -> String {
        var out = ""
        var prevHyphen = false
        for scalar in text.lowercased().unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                out.unicodeScalars.append(scalar)
                prevHyphen = false
            } else if scalar == " " || scalar == "-" || scalar == "_" {
                if !out.isEmpty, !prevHyphen {
                    out.append("-")
                    prevHyphen = true
                }
            }
        }
        while out.hasSuffix("-") { out.removeLast() }
        return out
    }
}
