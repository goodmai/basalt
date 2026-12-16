import Foundation

public enum LineEditError: Error, Sendable, Equatable, LocalizedError {
    case malformedOperation(String)
    case outOfBounds(operation: String, lineCount: Int)
    case overlappingOperations(String)

    public var errorDescription: String? {
        switch self {
        case .malformedOperation(let detail):
            "malformed line edit operation: \(detail)"
        case .outOfBounds(let op, let lineCount):
            "line edit \(op) out of bounds for \(lineCount) lines"
        case .overlappingOperations(let detail):
            "overlapping line edit operations: \(detail)"
        }
    }
}

public enum LineNumberedEditCodec: Sendable {
    public enum EditOp: Sendable, Equatable {
        case replace(from: Int, to: Int, content: String)
        case remove(from: Int, to: Int)
        case insert(after: Int, content: String)
    }

    public static func formatNumberedLines(_ content: String, startLine: Int = 1) -> String {
        let (lines, _) = splitLines(content)
        guard !lines.isEmpty else { return "" }
        var out: [String] = []
        out.reserveCapacity(lines.count)
        for (offset, line) in lines.enumerated() {
            out.append("\(startLine + offset)|\(line)")
        }
        return out.joined(separator: "\n")
    }

    public static func decodeNumberedLines(_ formatted: String) throws(LineEditError) -> [(line: Int, content: String)] {
        guard !formatted.isEmpty else { return [] }
        let rawLines = formatted.split(separator: "\n", omittingEmptySubsequences: false)
        var result: [(line: Int, content: String)] = []
        result.reserveCapacity(rawLines.count)
        for raw in rawLines {
            guard let pipe = raw.firstIndex(of: "|"),
                  let number = Int(raw[..<pipe]) else {
                throw .malformedOperation("expected N|content line, got '\(raw)'")
            }
            result.append((line: number, content: String(raw[raw.index(after: pipe)...])))
        }
        return result
    }

    public static func parseEditOps(_ markup: String) throws(LineEditError) -> [EditOp] {
        var ops: [EditOp] = []
        var cursor = markup.startIndex
        while let openStart = markup[cursor...].firstIndex(of: "<") {
            let gap = markup[cursor ..< openStart].trimmingCharacters(in: .whitespacesAndNewlines)
            if !gap.isEmpty {
                throw .malformedOperation("unexpected text outside edit tag: \(gap)")
            }
            guard let openEnd = markup[openStart...].firstIndex(of: ">") else {
                throw .malformedOperation("unclosed tag starting at '\(markup[openStart...])'")
            }
            let tagHeader = String(markup[markup.index(after: openStart) ..< openEnd])
            let (op, nextCursor) = try parseTag(tagHeader: tagHeader, markup: markup, bodyStart: markup.index(after: openEnd))
            ops.append(op)
            cursor = nextCursor
        }
        let trailing = markup[cursor...].trimmingCharacters(in: .whitespacesAndNewlines)
        if !trailing.isEmpty {
            throw .malformedOperation("unexpected trailing text: \(trailing)")
        }
        return ops
    }

    public static func apply(markup: String, to content: String) throws(LineEditError) -> String {
        let ops = try parseEditOps(markup)
        return try apply(ops, to: content)
    }

    public static func apply(_ ops: [EditOp], to content: String) throws(LineEditError) -> String {
        var (lines, hadTrailingNewline) = splitLines(content)
        try validateOps(ops, lineCount: lines.count)
        let sorted = ops.enumerated().sorted { lhs, rhs in
            let anchorL = anchorLine(for: lhs.element)
            let anchorR = anchorLine(for: rhs.element)
            if anchorL != anchorR { return anchorL > anchorR }
            return lhs.offset > rhs.offset
        }
        for (_, op) in sorted {
            applySingle(op, to: &lines, hadTrailingNewline: &hadTrailingNewline)
        }
        if lines.isEmpty { return "" }
        let joined = lines.joined(separator: "\n")
        return hadTrailingNewline ? joined + "\n" : joined
    }
}

extension LineNumberedEditCodec {
    private static func splitLines(_ content: String) -> (lines: [String], hadTrailingNewline: Bool) {
        guard !content.isEmpty else { return ([], false) }
        let normalized = content.replacingOccurrences(of: "\r\n", with: "\n")
        let hadTrailing = normalized.hasSuffix("\n")
        var parts = normalized.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if hadTrailing && parts.last == "" {
            parts.removeLast()
        }
        return (parts, hadTrailing)
    }

    private static func splitInsertionLines(_ text: String) -> [String] {
        let normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
        return normalized.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    private static func stripTagBoundaryNewlines(_ raw: String) -> String {
        var text = raw.replacingOccurrences(of: "\r\n", with: "\n")
        if text.hasPrefix("\n") { text.removeFirst() }
        if text.hasSuffix("\n") { text.removeLast() }
        return text
    }

    private static func parseTag(
        tagHeader: String,
        markup: String,
        bodyStart: String.Index
    ) throws(LineEditError) -> (EditOp, String.Index) {
        let trimmed = tagHeader.trimmingCharacters(in: .whitespacesAndNewlines)
        let selfClosing = trimmed.hasSuffix("/")
        let headerBody = selfClosing ? String(trimmed.dropLast()).trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
        let attrs = try parseAttributes(headerBody)
        switch attrs.name {
        case "remove":
            let from = try requireIntAttr("from", in: attrs.values, tag: "remove")
            let to = try requireIntAttr("to", in: attrs.values, tag: "remove")
            if selfClosing {
                return (.remove(from: from, to: to), bodyStart)
            }
            guard let closeRange = markup.range(of: "</remove>", range: bodyStart ..< markup.endIndex) else {
                throw .malformedOperation("missing </remove>")
            }
            return (.remove(from: from, to: to), closeRange.upperBound)
        case "replace":
            guard !selfClosing else { throw .malformedOperation("<replace> cannot be self-closing") }
            let from = try requireIntAttr("from", in: attrs.values, tag: "replace")
            let to = try requireIntAttr("to", in: attrs.values, tag: "replace")
            guard let closeRange = markup.range(of: "</replace>", range: bodyStart ..< markup.endIndex) else {
                throw .malformedOperation("missing </replace>")
            }
            let body = stripTagBoundaryNewlines(String(markup[bodyStart ..< closeRange.lowerBound]))
            return (.replace(from: from, to: to, content: body), closeRange.upperBound)
        case "insert":
            guard !selfClosing else { throw .malformedOperation("<insert> cannot be self-closing") }
            let after = try requireIntAttr("after", in: attrs.values, tag: "insert")
            guard let closeRange = markup.range(of: "</insert>", range: bodyStart ..< markup.endIndex) else {
                throw .malformedOperation("missing </insert>")
            }
            let body = stripTagBoundaryNewlines(String(markup[bodyStart ..< closeRange.lowerBound]))
            return (.insert(after: after, content: body), closeRange.upperBound)
        default:
            throw .malformedOperation("unknown tag '\(attrs.name)'")
        }
    }

    private static func parseAttributes(_ header: String) throws(LineEditError) -> (name: String, values: [String: String]) {
        let parts = header.split(whereSeparator: \.isWhitespace)
        guard let tagName = parts.first else {
            throw .malformedOperation("empty tag header")
        }
        var values: [String: String] = [:]
        for attr in parts.dropFirst() {
            guard let eq = attr.firstIndex(of: "=") else {
                throw .malformedOperation("invalid attribute '\(attr)'")
            }
            let key = String(attr[..<eq])
            var val = String(attr[attr.index(after: eq)...])
            if (val.hasPrefix("\"") && val.hasSuffix("\"")) || (val.hasPrefix("'") && val.hasSuffix("'")) {
                val = String(val.dropFirst().dropLast())
            }
            values[key] = val
        }
        return (String(tagName), values)
    }

    private static func requireIntAttr(_ key: String, in values: [String: String], tag: String) throws(LineEditError) -> Int {
        guard let raw = values[key], let value = Int(raw) else {
            throw .malformedOperation("<\(tag)> missing integer attribute '\(key)'")
        }
        return value
    }

    private static func anchorLine(for op: EditOp) -> Int {
        switch op {
        case .replace(let from, _, _), .remove(let from, _): from
        case .insert(let after, _): after
        }
    }

    private static func validateOps(_ ops: [EditOp], lineCount: Int) throws(LineEditError) {
        var ranges: [ClosedRange<Int>] = []
        var inserts: Set<Int> = []
        for op in ops {
            switch op {
            case .replace(let from, let to, _), .remove(let from, let to):
                guard from >= 1, to >= from, to <= lineCount else {
                    throw .outOfBounds(operation: "\(from)...\(to)", lineCount: lineCount)
                }
                let candidate = from ... to
                if ranges.contains(where: { $0.overlaps(candidate) }) {
                    throw .overlappingOperations("range \(from)...\(to)")
                }
                ranges.append(candidate)
            case .insert(let after, _):
                guard after >= 0, after <= lineCount else {
                    throw .outOfBounds(operation: "insert after \(after)", lineCount: lineCount)
                }
                guard inserts.insert(after).inserted else {
                    throw .overlappingOperations("multiple inserts after line \(after)")
                }
            }
        }
        for after in inserts {
            if let conflicting = ranges.first(where: { after >= $0.lowerBound && after < $0.upperBound }) {
                throw .overlappingOperations("insert after line \(after) inside \(conflicting)")
            }
        }
    }

    private static func applySingle(_ op: EditOp, to lines: inout [String], hadTrailingNewline: inout Bool) {
        switch op {
        case .replace(let from, let to, let content):
            let replacement = splitInsertionLines(content)
            lines.replaceSubrange((from - 1) ..< to, with: replacement)
        case .remove(let from, let to):
            lines.removeSubrange((from - 1) ..< to)
        case .insert(let after, let content):
            let insertion = splitInsertionLines(content)
            if lines.isEmpty && content.hasSuffix("\n") {
                hadTrailingNewline = true
            }
            lines.insert(contentsOf: insertion, at: after)
        }
    }
}
