import Foundation

struct PendingHeredoc: Sendable {
    let id: Int
    let delimiter: String
    let expandBody: Bool
    let stripTabs: Bool
}

struct CapturedHeredoc: Sendable, Equatable {
    let body: String
    let substitutions: [String]
}

extension ShellCommandParser {
    mutating func parseMultilineHeredocRedirect() -> ShellRedirect {
        pos += 2
        var stripTabs = false
        if pos < chars.count && chars[pos] == "-" {
            stripTabs = true
            pos += 1
        }
        while pos < chars.count && (chars[pos] == " " || chars[pos] == "\t") {
            pos += 1
        }
        let target = readWord() ?? ShellWord(
            raw: "",
            literal: "",
            hasDynamicExpansion: false,
            isQuoted: false,
            substitutions: []
        )
        if target.literal.isEmpty {
            hasError = true
            return ShellRedirect(kind: .heredoc, target: target, heredocID: nil)
        }
        let id = nextHeredocID
        nextHeredocID += 1
        let expandBody = !target.isQuoted && !target.raw.contains("\\")
        pendingHeredocs.append(PendingHeredoc(
            id: id,
            delimiter: target.literal,
            expandBody: expandBody,
            stripTabs: stripTabs
        ))
        return ShellRedirect(kind: .heredoc, target: target, heredocID: id)
    }

    mutating func consumePendingHeredocs() {
        guard !pendingHeredocs.isEmpty else { return }
        let queue = pendingHeredocs
        pendingHeredocs.removeAll(keepingCapacity: true)
        for item in queue {
            let body = readHeredocBody(delimiter: item.delimiter, stripTabs: item.stripTabs)
            let subs = item.expandBody ? scanHeredocExpansions(in: body) : []
            capturedHeredocs[item.id] = CapturedHeredoc(body: body, substitutions: subs)
        }
    }

    private mutating func readHeredocBody(delimiter: String, stripTabs: Bool) -> String {
        var body = ""
        while pos < chars.count {
            let lineStart = pos
            while pos < chars.count && chars[pos] != "\n" {
                pos += 1
            }
            let lineEnd = pos
            let hadNewline = pos < chars.count && chars[pos] == "\n"
            if hadNewline { pos += 1 }
            let rawLine = String(chars[lineStart ..< lineEnd])
            let candidate = stripTabs ? String(rawLine.drop(while: { $0 == "\t" })) : rawLine
            if candidate == delimiter {
                return body
            }
            body.append(rawLine)
            if hadNewline { body.append("\n") }
        }
        hasError = true
        return body
    }

    private mutating func scanHeredocExpansions(in body: String) -> [String] {
        var scanner = ShellCommandParser(chars: Array(body))
        var subs: [String] = []
        while scanner.pos < scanner.chars.count {
            let ch = scanner.chars[scanner.pos]
            if ch == "\\" {
                let next = scanner.peek(1)
                let escaped = next == "$" || next == "`" || next == "\\" || next == "\n"
                scanner.pos += (escaped && next != nil) ? 2 : 1
                continue
            }
            if ch == "$" {
                var dummyRaw = ""
                var dummyLit = ""
                var dummyDyn = false
                scanner.readDollar(
                    raw: &dummyRaw,
                    literal: &dummyLit,
                    dynamic: &dummyDyn,
                    substitutions: &subs,
                    inDoubleQuotes: true
                )
                continue
            }
            if ch == "`" {
                var dummyRaw = ""
                subs.append(scanner.readBacktick(raw: &dummyRaw, inDoubleQuotes: false))
                continue
            }
            scanner.pos += 1
        }
        if scanner.hasError { hasError = true }
        return subs
    }
}

extension ShellCommandParser {
    mutating func readArithmeticOrSubshell(raw: inout String, substitutions: inout [String]) {
        let afterCmdSubPos = pos + 2
        let savedRawCount = raw.count
        let savedSubsCount = substitutions.count
        if readArithmeticExpansion(raw: &raw, substitutions: &substitutions) {
            return
        }
        raw = String(raw.prefix(savedRawCount)) + "$("
        if substitutions.count > savedSubsCount {
            substitutions.removeSubrange(savedSubsCount...)
        }
        pos = afterCmdSubPos
        substitutions.append(readCommandSubstitutionBody(raw: &raw))
    }

    mutating func readArithmeticExpansion(raw: inout String, substitutions: inout [String]) -> Bool {
        raw += "$(("
        pos += 3
        var parenDepth = 0
        while pos < chars.count {
            let ch = chars[pos]
            if ch == "\\" {
                raw.append(ch); pos += 1
                if pos < chars.count { raw.append(chars[pos]); pos += 1 }
                continue
            }
            if ch == "'" { var ign = ""; readSingleQuoted(raw: &raw, literal: &ign); continue }
            if ch == "\"" { var ign = ""; var dyn = false; readDoubleQuoted(raw: &raw, literal: &ign, dynamic: &dyn, substitutions: &substitutions); continue }
            if ch == "$" && peek(1) == "(" {
                if peek(2) == "(" { readArithmeticOrSubshell(raw: &raw, substitutions: &substitutions) }
                else { raw += "$("; pos += 2; substitutions.append(readCommandSubstitutionBody(raw: &raw)) }
                continue
            }
            if ch == "`" { substitutions.append(readBacktick(raw: &raw, inDoubleQuotes: false)); continue }
            if ch == "(" { parenDepth += 1; raw.append(ch); pos += 1; continue }
            if ch == ")" {
                if parenDepth == 0 {
                    guard peek(1) == ")" else { return false }
                    raw += "))"
                    pos += 2
                    return true
                }
                parenDepth -= 1
                raw.append(ch)
                pos += 1
                continue
            }
            raw.append(ch)
            pos += 1
        }
        hasError = true
        return true
    }
}

struct CmdSubCaseState {
    var depth = 0
    var inPattern = false
    var atCommandPosition = true

    mutating func sawWordToken() {
        atCommandPosition = false
    }

    mutating func sawSeparator() {
        if !inPattern { atCommandPosition = true }
    }

    mutating func sawDoubleSemicolon() {
        if depth > 0 { inPattern = true }
        atCommandPosition = false
    }

    mutating func consumePatternClose() -> Bool {
        guard depth > 0, inPattern else { return false }
        inPattern = false
        atCommandPosition = true
        return true
    }

    mutating func observeKeyword(_ word: String) {
        if word == "case" && atCommandPosition {
            depth += 1
            atCommandPosition = false
        } else if word == "in" && depth > 0 && !inPattern {
            inPattern = true
            atCommandPosition = false
        } else if word == "esac" && depth > 0 {
            depth -= 1
            inPattern = false
            atCommandPosition = false
        } else if ["then", "else", "elif", "do"].contains(word) {
            atCommandPosition = true
        } else {
            atCommandPosition = false
        }
    }
}

extension ShellCommandParser {
    mutating func readCommandSubstitutionBody(raw: inout String) -> String {
        var body = ""
        var parenDepth = 1
        var caseState = CmdSubCaseState()
        while pos < chars.count {
            let ch = chars[pos]
            if consumeCmdSubQuotedOrEscaped(ch: ch, raw: &raw, body: &body, caseState: &caseState) {
                continue
            }
            if ch == "#" && isCommentStart(body: body) {
                consumeCmdSubComment(raw: &raw, body: &body)
                continue
            }
            if ch == "(" {
                parenDepth += 1
                raw.append(ch); body.append(ch); pos += 1
                caseState.atCommandPosition = true
                continue
            }
            if ch == ")" {
                if parenDepth == 1 && caseState.consumePatternClose() {
                    raw.append(ch); body.append(ch); pos += 1
                    continue
                }
                parenDepth -= 1
                if parenDepth == 0 {
                    raw.append(ch); pos += 1
                    if caseState.depth > 0 { hasError = true }
                    return body
                }
                if parenDepth == 1 && caseState.inPattern {
                    caseState.inPattern = false
                    caseState.atCommandPosition = true
                }
                raw.append(ch); body.append(ch); pos += 1
                continue
            }
            stepCmdSubUnquoted(ch: ch, raw: &raw, body: &body, caseState: &caseState)
        }
        hasError = true
        return body
    }
}

extension ShellCommandParser {
    private mutating func consumeCmdSubQuotedOrEscaped(
        ch: Character,
        raw: inout String,
        body: inout String,
        caseState: inout CmdSubCaseState
    ) -> Bool {
        if ch == "'" {
            let start = pos; var ign = ""
            readSingleQuoted(raw: &raw, literal: &ign)
            body.append(contentsOf: chars[start ..< pos])
            caseState.sawWordToken()
            return true
        }
        if ch == "\"" {
            let start = pos; var ign = ""; var dyn = false; var nested: [String] = []
            readDoubleQuoted(raw: &raw, literal: &ign, dynamic: &dyn, substitutions: &nested)
            body.append(contentsOf: chars[start ..< pos])
            caseState.sawWordToken()
            return true
        }
        if ch == "$" && peek(1) == "'" {
            let start = pos
            readAnsiCQuoted(raw: &raw)
            body.append(contentsOf: chars[start ..< pos])
            caseState.sawWordToken()
            return true
        }
        if ch == "`" {
            let start = pos
            _ = readBacktick(raw: &raw, inDoubleQuotes: false)
            body.append(contentsOf: chars[start ..< pos])
            caseState.sawWordToken()
            return true
        }
        if ch == "\\" {
            raw.append(ch); body.append(ch); pos += 1
            if pos < chars.count { raw.append(chars[pos]); body.append(chars[pos]); pos += 1 }
            caseState.sawWordToken()
            return true
        }
        return false
    }

    private func isCommentStart(body: String) -> Bool {
        guard let prev = body.last else { return true }
        return prev == " " || prev == "\t" || prev == "\n" || prev == ";" || prev == "|" || prev == "&" || prev == "(" || prev == "{"
    }

    private mutating func consumeCmdSubComment(raw: inout String, body: inout String) {
        while pos < chars.count && chars[pos] != "\n" {
            raw.append(chars[pos])
            body.append(chars[pos])
            pos += 1
        }
    }

    private mutating func stepCmdSubUnquoted(
        ch: Character,
        raw: inout String,
        body: inout String,
        caseState: inout CmdSubCaseState
    ) {
        if ch == ";" && (peek(1) == ";" || peek(1) == "&") {
            raw.append(ch); body.append(ch); pos += 1
            raw.append(chars[pos]); body.append(chars[pos]); pos += 1
            caseState.sawDoubleSemicolon()
            return
        }
        if Self.isCmdSubSeparator(ch) {
            raw.append(ch); body.append(ch); pos += 1
            caseState.sawSeparator()
            return
        }
        if ch == " " || ch == "\t" {
            raw.append(ch); body.append(ch); pos += 1
            return
        }
        if ch.isASCII && ch.isLetter {
            consumeCmdSubIdentifier(raw: &raw, body: &body, caseState: &caseState)
            return
        }
        raw.append(ch); body.append(ch); pos += 1
        caseState.sawWordToken()
    }

    private mutating func consumeCmdSubIdentifier(
        raw: inout String,
        body: inout String,
        caseState: inout CmdSubCaseState
    ) {
        let start = pos
        while pos < chars.count && Self.isASCIIIdentChar(chars[pos]) {
            raw.append(chars[pos]); body.append(chars[pos]); pos += 1
        }
        if pos >= chars.count || isCmdSubBoundary(chars[pos]) {
            caseState.observeKeyword(String(chars[start ..< pos]))
        } else {
            caseState.sawWordToken()
        }
    }

    private static func isCmdSubSeparator(_ ch: Character) -> Bool {
        ch == ";" || ch == "\n" || ch == "|" || ch == "&"
    }

    private static func isASCIIIdentChar(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_")
    }

    private func isCmdSubBoundary(_ ch: Character) -> Bool {
        ch.isWhitespace || ch == ";" || ch == "|" || ch == "&" || ch == "(" || ch == ")"
    }
}
