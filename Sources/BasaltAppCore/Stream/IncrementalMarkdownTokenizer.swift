import Foundation

public struct IncrementalMarkdownTokenizer: Sendable, Equatable {
    public enum Block: Sendable, Equatable {
        case heading(level: Int, text: String)
        case paragraph(String)
        case codeBlock(language: String?, code: String, closed: Bool)
        case blockQuote(String)
        case list(ordered: Bool, start: Int, items: [String])
        case table(headers: [String], rows: [[String]])
        case thematicBreak
    }

    public struct Update: Sendable, Equatable {
        public let newlyFinalizedCount: Int
        public let activeBlockChanged: Bool
    }

    private enum OpenState: Sendable, Equatable {
        case neutral
        case paragraph(lines: [String])
        case codeBlock(fenceChar: Character, fenceLen: Int, language: String?, lines: [String])
        case blockQuote(lines: [String])
        case list(ordered: Bool, start: Int, items: [String])
        case table(headers: [String], rows: [[String]])
    }

    public private(set) var finalizedBlocks: [Block] = []
    private var openState: OpenState = .neutral
    private var currentLine = ""

    public init() {}

    public var activeBlock: Block? {
        materializeActiveBlock()
    }

    public var blocks: [Block] {
        if let active = activeBlock {
            return finalizedBlocks + [active]
        }
        return finalizedBlocks
    }

    @discardableResult
    public mutating func append(_ delta: String) -> Update {
        guard !delta.isEmpty else {
            return Update(newlyFinalizedCount: 0, activeBlockChanged: false)
        }
        let beforeFinalized = finalizedBlocks.count
        let hadPartialBefore = !currentLine.isEmpty || openState != .neutral
        for ch in delta {
            if ch == "\r" { continue }
            if ch == "\n" {
                processCompletedLine(currentLine)
                currentLine.removeAll(keepingCapacity: true)
            } else {
                currentLine.append(ch)
            }
        }
        let finalizedDelta = finalizedBlocks.count - beforeFinalized
        let hasActiveAfter = !currentLine.isEmpty || openState != .neutral
        return Update(
            newlyFinalizedCount: finalizedDelta,
            activeBlockChanged: hadPartialBefore || hasActiveAfter
        )
    }

    @discardableResult
    public mutating func finish() -> [Block] {
        if !currentLine.isEmpty {
            processCompletedLine(currentLine)
            currentLine.removeAll(keepingCapacity: false)
        }
        flushOpenState(closingCodeBlock: false)
        return finalizedBlocks
    }
}

extension IncrementalMarkdownTokenizer {
    private mutating func processCompletedLine(_ line: String) {
        if case .codeBlock(let ch, let len, let lang, var codeLines) = openState {
            if isClosingFence(line, char: ch, minLen: len) {
                finalizedBlocks.append(.codeBlock(language: lang, code: codeLines.joined(separator: "\n"), closed: true))
                openState = .neutral
            } else {
                codeLines.append(line)
                openState = .codeBlock(fenceChar: ch, fenceLen: len, language: lang, lines: codeLines)
            }
            return
        }
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty {
            flushOpenState(closingCodeBlock: true)
            return
        }
        if let fence = parseOpeningFence(trimmed) {
            flushOpenState(closingCodeBlock: true)
            openState = .codeBlock(fenceChar: fence.char, fenceLen: fence.len, language: fence.language, lines: [])
            return
        }
        if case .paragraph(let pLines) = openState,
           pLines.count == 1,
           let headers = parseTableRow(pLines[0]),
           isTableSeparator(trimmed, expectedCols: headers.count) {
            openState = .table(headers: headers, rows: [])
            return
        }
        if case .table(let headers, var rows) = openState,
           let row = parseTableRow(trimmed) {
            rows.append(row)
            openState = .table(headers: headers, rows: rows)
            return
        }
        processNonTableLine(line, trimmed: trimmed)
    }

    private mutating func processNonTableLine(_ line: String, trimmed: String) {
        if let heading = parseHeading(trimmed) {
            flushOpenState(closingCodeBlock: true)
            finalizedBlocks.append(heading)
            return
        }
        if isThematicBreak(trimmed) {
            flushOpenState(closingCodeBlock: true)
            finalizedBlocks.append(.thematicBreak)
            return
        }
        if let quoteText = parseBlockQuote(trimmed) {
            if case .blockQuote(var lines) = openState {
                lines.append(quoteText)
                openState = .blockQuote(lines: lines)
            } else {
                flushOpenState(closingCodeBlock: true)
                openState = .blockQuote(lines: [quoteText])
            }
            return
        }
        if let listItem = parseListItem(trimmed) {
            appendListItem(listItem)
            return
        }
        if case .paragraph(var lines) = openState {
            lines.append(line)
            openState = .paragraph(lines: lines)
        } else {
            flushOpenState(closingCodeBlock: true)
            openState = .paragraph(lines: [line])
        }
    }

    private mutating func appendListItem(_ item: (ordered: Bool, number: Int, text: String)) {
        if case .list(let ordered, let start, var items) = openState, ordered == item.ordered {
            items.append(item.text)
            openState = .list(ordered: ordered, start: start, items: items)
        } else {
            flushOpenState(closingCodeBlock: true)
            openState = .list(ordered: item.ordered, start: item.ordered ? item.number : 1, items: [item.text])
        }
    }

    private mutating func flushOpenState(closingCodeBlock: Bool) {
        switch openState {
        case .neutral:
            break
        case .paragraph(let lines):
            finalizedBlocks.append(.paragraph(lines.joined(separator: "\n")))
        case .codeBlock(_, _, let lang, let lines):
            finalizedBlocks.append(.codeBlock(language: lang, code: lines.joined(separator: "\n"), closed: closingCodeBlock))
        case .blockQuote(let lines):
            finalizedBlocks.append(.blockQuote(lines.joined(separator: "\n")))
        case .list(let ordered, let start, let items):
            finalizedBlocks.append(.list(ordered: ordered, start: start, items: items))
        case .table(let headers, let rows):
            finalizedBlocks.append(.table(headers: headers, rows: rows))
        }
        openState = .neutral
    }

    private func materializeActiveBlock() -> Block? {
        let partial = currentLine
        switch openState {
        case .neutral:
            return materializeNeutralLine(partial)
        case .paragraph(let lines):
            let all = partial.isEmpty ? lines : lines + [partial]
            return .paragraph(all.joined(separator: "\n"))
        case .codeBlock(_, _, let lang, let lines):
            let all = partial.isEmpty ? lines : lines + [partial]
            return .codeBlock(language: lang, code: all.joined(separator: "\n"), closed: false)
        case .blockQuote(let lines):
            return materializeOpenQuote(lines: lines, partial: partial)
        case .list(let ordered, let start, let items):
            return materializeOpenList(ordered: ordered, start: start, items: items, partial: partial)
        case .table(let headers, let rows):
            return .table(headers: headers, rows: rows)
        }
    }

    private func materializeNeutralLine(_ partial: String) -> Block? {
        guard !partial.isEmpty else { return nil }
        let trimmed = partial.trimmingCharacters(in: .whitespaces)
        if let heading = parseHeading(trimmed) { return heading }
        if let quote = parseBlockQuote(trimmed) { return .blockQuote(quote) }
        if let item = parseListItem(trimmed) {
            return .list(ordered: item.ordered, start: item.ordered ? item.number : 1, items: [item.text])
        }
        if let fence = parseOpeningFence(trimmed) {
            return .codeBlock(language: fence.language, code: "", closed: false)
        }
        return .paragraph(partial)
    }

    private func materializeOpenQuote(lines: [String], partial: String) -> Block {
        guard !partial.isEmpty else { return .blockQuote(lines.joined(separator: "\n")) }
        let next = parseBlockQuote(partial.trimmingCharacters(in: .whitespaces)) ?? partial
        return .blockQuote((lines + [next]).joined(separator: "\n"))
    }

    private func materializeOpenList(ordered: Bool, start: Int, items: [String], partial: String) -> Block {
        guard !partial.isEmpty else { return .list(ordered: ordered, start: start, items: items) }
        let trimmed = partial.trimmingCharacters(in: .whitespaces)
        if let item = parseListItem(trimmed), item.ordered == ordered {
            return .list(ordered: ordered, start: start, items: items + [item.text])
        }
        return .list(ordered: ordered, start: start, items: items)
    }
}

extension IncrementalMarkdownTokenizer {
    private func parseOpeningFence(_ trimmed: String) -> (char: Character, len: Int, language: String?)? {
        guard let first = trimmed.first, first == "`" || first == "~" else { return nil }
        let len = trimmed.prefix(while: { $0 == first }).count
        guard len >= 3 else { return nil }
        let rest = String(trimmed.dropFirst(len)).trimmingCharacters(in: .whitespaces)
        if first == "`" && rest.contains("`") { return nil }
        return (first, len, rest.isEmpty ? nil : rest)
    }

    private func isClosingFence(_ line: String, char: Character, minLen: Int) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, trimmed.allSatisfy({ $0 == char }) else { return false }
        return trimmed.count >= minLen
    }

    private func parseHeading(_ trimmed: String) -> Block? {
        let hashes = trimmed.prefix(while: { $0 == "#" }).count
        guard (1 ... 6).contains(hashes) else { return nil }
        let rest = trimmed.dropFirst(hashes)
        guard rest.isEmpty || rest.first == " " || rest.first == "\t" else { return nil }
        let title = rest.trimmingCharacters(in: .whitespaces)
        return .heading(level: hashes, text: title)
    }

    private func isThematicBreak(_ trimmed: String) -> Bool {
        let compact = trimmed.filter { !$0.isWhitespace }
        guard compact.count >= 3, let first = compact.first, first == "-" || first == "*" || first == "_" else {
            return false
        }
        return compact.allSatisfy { $0 == first }
    }

    private func parseBlockQuote(_ trimmed: String) -> String? {
        guard trimmed.hasPrefix(">") else { return nil }
        let after = trimmed.dropFirst()
        return after.first == " " ? String(after.dropFirst()) : String(after)
    }

    private func parseListItem(_ trimmed: String) -> (ordered: Bool, number: Int, text: String)? {
        for marker in ["- ", "* ", "+ "] {
            if trimmed.hasPrefix(marker) {
                return (false, 1, String(trimmed.dropFirst(marker.count)))
            }
        }
        let digits = trimmed.prefix(while: \.isNumber)
        guard !digits.isEmpty, let num = Int(digits) else { return nil }
        let afterDigits = trimmed.dropFirst(digits.count)
        guard let punct = afterDigits.first, punct == "." || punct == ")" else { return nil }
        let afterPunct = afterDigits.dropFirst()
        guard afterPunct.first == " " else { return nil }
        return (true, num, String(afterPunct.dropFirst()))
    }

    private func parseTableRow(_ trimmed: String) -> [String]? {
        guard trimmed.contains("|") else { return nil }
        var inner = trimmed
        if inner.hasPrefix("|") { inner.removeFirst() }
        if inner.hasSuffix("|") { inner.removeLast() }
        let cells = inner.split(separator: "|", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return cells.isEmpty ? nil : cells
    }

    private func isTableSeparator(_ trimmed: String, expectedCols: Int) -> Bool {
        guard let cells = parseTableRow(trimmed), cells.count == expectedCols else { return false }
        return cells.allSatisfy { cell in
            guard !cell.isEmpty else { return false }
            let stripped = cell.trimmingCharacters(in: CharacterSet(charactersIn: ":"))
            return !stripped.isEmpty && stripped.allSatisfy { $0 == "-" }
        }
    }
}
