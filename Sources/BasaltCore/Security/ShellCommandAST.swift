import Foundation

public enum ShellCommandSafety: Int, Comparable, Sendable, Equatable, Codable {
    case readonly = 0
    case normal = 1
    case massDestructive = 2
    case forbidden = 3

    public static func < (lhs: ShellCommandSafety, rhs: ShellCommandSafety) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public struct ShellWord: Sendable, Equatable {
    public let raw: String
    public let literal: String
    public let hasDynamicExpansion: Bool
    public let isQuoted: Bool
    public let substitutions: [String]
}

public struct ShellRedirect: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        case read
        case write
        case append
        case readWrite
        case heredoc
        case dup
    }

    public let kind: Kind
    public let target: ShellWord

    public var isFileWrite: Bool {
        switch kind {
        case .write, .append, .readWrite:
            target.literal != "/dev/null"
        case .read, .heredoc, .dup:
            false
        }
    }
}

public struct ShellSimpleCommand: Sendable, Equatable {
    public let assignments: [(name: String, value: ShellWord)]
    public let words: [ShellWord]
    public let redirects: [ShellRedirect]

    public static func == (lhs: ShellSimpleCommand, rhs: ShellSimpleCommand) -> Bool {
        lhs.words == rhs.words
            && lhs.redirects == rhs.redirects
            && lhs.assignments.count == rhs.assignments.count
            && zip(lhs.assignments, rhs.assignments).allSatisfy { $0.name == $1.name && $0.value == $1.value }
    }
}

public indirect enum ShellCommandNode: Sendable, Equatable {
    case simple(ShellSimpleCommand)
    case pipeline([ShellCommandNode])
    case sequence([ShellCommandNode])
    case subshell(ShellCommandNode)
    case group(ShellCommandNode)
}

public struct ShellParseOutput: Sendable, Equatable {
    public let node: ShellCommandNode?
    public let hasParseError: Bool
}

public struct ShellCommandParser: Sendable {
    private let chars: [Character]
    private var pos = 0
    private var hasError = false

    public static func parse(_ source: String) -> ShellParseOutput {
        var parser = ShellCommandParser(chars: Array(source))
        let node = parser.parseSequence(stopAt: nil)
        return ShellParseOutput(node: node, hasParseError: parser.hasError)
    }

    private mutating func parseSequence(stopAt closer: Character?) -> ShellCommandNode? {
        var items: [ShellCommandNode] = []
        while pos < chars.count {
            skipHorizontalWhitespaceAndComments()
            if pos >= chars.count { break }
            let ch = chars[pos]
            if let closer, ch == closer { break }
            if ch == ";" || ch == "\n" || ch == "&" {
                pos += 1
                if ch == "&" && peek() == "&" { pos += 1 }
                continue
            }
            if ch == "|" {
                if peek() == "|" { pos += 2; continue }
                hasError = true
                pos += 1
                continue
            }
            if let pipeline = parsePipeline(stopAt: closer) {
                items.append(pipeline)
            } else if pos < chars.count, chars[pos] != closer {
                pos += 1
            }
        }
        if items.isEmpty { return nil }
        return items.count == 1 ? items[0] : .sequence(items)
    }

    private mutating func parsePipeline(stopAt closer: Character?) -> ShellCommandNode? {
        var stages: [ShellCommandNode] = []
        while pos < chars.count {
            skipHorizontalWhitespaceAndComments()
            if pos >= chars.count { break }
            if let closer, chars[pos] == closer { break }
            if let stage = parseCommandUnit() {
                stages.append(stage)
            } else {
                break
            }
            skipHorizontalWhitespaceAndComments()
            guard pos < chars.count else { break }
            if chars[pos] == "|" && peek(1) != "|" {
                pos += 1
                if pos < chars.count && chars[pos] == "&" { pos += 1 }
                continue
            }
            break
        }
        if stages.isEmpty { return nil }
        return stages.count == 1 ? stages[0] : .pipeline(stages)
    }

    private mutating func parseCommandUnit() -> ShellCommandNode? {
        skipHorizontalWhitespaceAndComments()
        guard pos < chars.count else { return nil }
        let ch = chars[pos]
        if ch == "(" {
            pos += 1
            let inner = parseSequence(stopAt: ")")
            if pos < chars.count && chars[pos] == ")" { pos += 1 } else { hasError = true }
            return inner.map(ShellCommandNode.subshell)
        }
        if ch == "{" && isBraceTokenStart() {
            pos += 1
            let inner = parseSequence(stopAt: "}")
            if pos < chars.count && chars[pos] == "}" { pos += 1 } else { hasError = true }
            return inner.map(ShellCommandNode.group)
        }
        return parseSimpleCommand().map(ShellCommandNode.simple)
    }
}

extension ShellCommandParser {
    private func peek(_ offset: Int = 1) -> Character? {
        let target = pos + offset
        return target < chars.count ? chars[target] : nil
    }

    private func isBraceTokenStart() -> Bool {
        guard let next = peek(1) else { return false }
        return next == " " || next == "\t" || next == "\n" || next == ";"
    }

    private mutating func skipHorizontalWhitespaceAndComments() {
        while pos < chars.count {
            let ch = chars[pos]
            if ch == " " || ch == "\t" {
                pos += 1
            } else if ch == "\\" && peek(1) == "\n" {
                pos += 2
            } else if ch == "#" && (pos == 0 || chars[pos - 1] == " " || chars[pos - 1] == "\t" || chars[pos - 1] == "\n" || chars[pos - 1] == ";") {
                while pos < chars.count && chars[pos] != "\n" { pos += 1 }
            } else {
                break
            }
        }
    }

    private mutating func parseSimpleCommand() -> ShellSimpleCommand? {
        var assignments: [(name: String, value: ShellWord)] = []
        var words: [ShellWord] = []
        var redirects: [ShellRedirect] = []
        while pos < chars.count {
            skipHorizontalWhitespaceAndComments()
            guard pos < chars.count else { break }
            let ch = chars[pos]
            if isCommandTerminator(ch) { break }
            if let redirect = tryParseRedirect() {
                redirects.append(redirect)
                continue
            }
            guard let word = readWord() else { break }
            if words.isEmpty, let eqIndex = word.raw.firstIndex(of: "="),
               !word.isQuoted, eqIndex != word.raw.startIndex,
               isValidAssignmentName(word.raw[..<eqIndex]) {
                let name = String(word.raw[..<eqIndex])
                let valStart = word.raw.index(after: eqIndex)
                let valWord = ShellWord(
                    raw: String(word.raw[valStart...]),
                    literal: String(word.literal.dropFirst(name.count + 1)),
                    hasDynamicExpansion: word.hasDynamicExpansion,
                    isQuoted: word.isQuoted,
                    substitutions: word.substitutions
                )
                assignments.append((name: name, value: valWord))
            } else {
                words.append(word)
            }
        }
        if assignments.isEmpty && words.isEmpty && redirects.isEmpty { return nil }
        return ShellSimpleCommand(assignments: assignments, words: words, redirects: redirects)
    }

    private func isCommandTerminator(_ ch: Character) -> Bool {
        ch == ";" || ch == "\n" || ch == "|" || ch == "&" || ch == ")" || ch == "}"
    }

    private func isValidAssignmentName(_ slice: Substring) -> Bool {
        guard let first = slice.first, first.isLetter || first == "_" else { return false }
        return slice.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
    }

    private mutating func tryParseRedirect() -> ShellRedirect? {
        let saved = pos
        while pos < chars.count && chars[pos].isNumber { pos += 1 }
        let hadFD = pos > saved
        guard pos < chars.count else { pos = saved; return nil }
        let ch = chars[pos]
        if ch == "&" && peek(1) == ">" && !hadFD {
            pos += 2
            let kind: ShellRedirect.Kind = (pos < chars.count && chars[pos] == ">") ? .append : .write
            if kind == .append { pos += 1 }
            return readRedirectTarget(kind: kind)
        }
        guard ch == ">" || ch == "<" else { pos = saved; return nil }
        if peek(1) == "(" && !hadFD { pos = saved; return nil }
        let kind = consumeRedirectOperator(ch)
        return readRedirectTarget(kind: kind)
    }

    private mutating func consumeRedirectOperator(_ ch: Character) -> ShellRedirect.Kind {
        pos += 1
        return ch == ">" ? consumeGreaterRedirect() : consumeLessRedirect()
    }

    private mutating func consumeGreaterRedirect() -> ShellRedirect.Kind {
        guard pos < chars.count else { return .write }
        switch chars[pos] {
        case ">": pos += 1; return .append
        case "&": pos += 1; return .dup
        case "|": pos += 1; return .write
        default: return .write
        }
    }

    private mutating func consumeLessRedirect() -> ShellRedirect.Kind {
        guard pos < chars.count else { return .read }
        switch chars[pos] {
        case "<":
            pos += 1
            if pos < chars.count && chars[pos] == "<" { pos += 1 }
            return .heredoc
        case ">": pos += 1; return .readWrite
        case "&": pos += 1; return .dup
        default: return .read
        }
    }

    private mutating func readRedirectTarget(kind: ShellRedirect.Kind) -> ShellRedirect {
        skipHorizontalWhitespaceAndComments()
        let target = readWord() ?? ShellWord(raw: "", literal: "", hasDynamicExpansion: false, isQuoted: false, substitutions: [])
        return ShellRedirect(kind: kind, target: target)
    }
}

extension ShellCommandParser {
    private mutating func readWord() -> ShellWord? {
        var acc = WordAccumulator()
        let start = pos
        while pos < chars.count {
            let ch = chars[pos]
            if isWordBoundary(ch) { break }
            if (ch == "<" || ch == ">") && peek(1) == "(" {
                acc.dynamic = true
                acc.raw.append(ch); acc.raw.append("(")
                pos += 2
                acc.substitutions.append(readCommandSubstitutionBody(raw: &acc.raw))
                continue
            }
            if ch == ">" || ch == "<" { break }
            stepWordChar(ch, into: &acc)
        }
        guard pos > start else { return nil }
        return ShellWord(
            raw: acc.raw,
            literal: acc.literal,
            hasDynamicExpansion: acc.dynamic,
            isQuoted: acc.quoted,
            substitutions: acc.substitutions
        )
    }

    private struct WordAccumulator {
        var raw = ""
        var literal = ""
        var dynamic = false
        var quoted = false
        var substitutions: [String] = []
    }

    private func isWordBoundary(_ ch: Character) -> Bool {
        ch.isWhitespace || ch == ";" || ch == "|" || ch == "&" || ch == ")"
    }

    private mutating func stepWordChar(_ ch: Character, into acc: inout WordAccumulator) {
        switch ch {
        case "'":
            acc.quoted = true
            readSingleQuoted(raw: &acc.raw, literal: &acc.literal)
        case "\"":
            acc.quoted = true
            readDoubleQuoted(raw: &acc.raw, literal: &acc.literal, dynamic: &acc.dynamic, substitutions: &acc.substitutions)
        case "\\":
            pos += 1
            acc.raw.append(ch)
            if pos < chars.count { acc.raw.append(chars[pos]); acc.literal.append(chars[pos]); pos += 1 }
        case "$":
            readDollar(raw: &acc.raw, literal: &acc.literal, dynamic: &acc.dynamic, substitutions: &acc.substitutions)
        case "`":
            acc.dynamic = true
            acc.substitutions.append(readBacktick(raw: &acc.raw))
        default:
            acc.raw.append(ch)
            acc.literal.append(ch)
            pos += 1
        }
    }

    private mutating func readSingleQuoted(raw: inout String, literal: inout String) {
        raw.append(chars[pos])
        pos += 1
        while pos < chars.count {
            let ch = chars[pos]
            raw.append(ch)
            pos += 1
            if ch == "'" { return }
            literal.append(ch)
        }
        hasError = true
    }

    private mutating func readDoubleQuoted(
        raw: inout String,
        literal: inout String,
        dynamic: inout Bool,
        substitutions: inout [String]
    ) {
        raw.append(chars[pos])
        pos += 1
        while pos < chars.count {
            let ch = chars[pos]
            if ch == "\"" { raw.append(ch); pos += 1; return }
            if ch == "\\" {
                raw.append(ch)
                pos += 1
                if pos < chars.count { raw.append(chars[pos]); literal.append(chars[pos]); pos += 1 }
                continue
            }
            if ch == "$" {
                readDollar(raw: &raw, literal: &literal, dynamic: &dynamic, substitutions: &substitutions)
                continue
            }
            if ch == "`" {
                dynamic = true
                substitutions.append(readBacktick(raw: &raw))
                continue
            }
            raw.append(ch)
            literal.append(ch)
            pos += 1
        }
        hasError = true
    }

    private mutating func readDollar(
        raw: inout String,
        literal: inout String,
        dynamic: inout Bool,
        substitutions: inout [String]
    ) {
        if peek(1) == "'" {
            dynamic = true
            readAnsiCQuoted(raw: &raw)
            return
        }
        if peek(1) == "(" && peek(2) == "(" {
            dynamic = true
            readArithmeticExpansion(raw: &raw, substitutions: &substitutions)
            return
        }
        if peek(1) == "(" {
            dynamic = true
            raw += "$("
            pos += 2
            substitutions.append(readCommandSubstitutionBody(raw: &raw))
            return
        }
        if peek(1) == "{" {
            dynamic = true
            readBraceExpansion(raw: &raw, substitutions: &substitutions)
            return
        }
        if consumeSimpleVariable(raw: &raw) {
            dynamic = true
            return
        }
        raw.append("$")
        literal.append("$")
        pos += 1
    }
}

extension ShellCommandParser {
    private mutating func consumeSimpleVariable(raw: inout String) -> Bool {
        let specialVars: Set<Character> = ["_", "?", "$", "#", "@", "*"]
        guard let next = peek(1), next.isLetter || next.isNumber || specialVars.contains(next) else {
            return false
        }
        raw.append("$"); raw.append(next)
        pos += 2
        while pos < chars.count && (chars[pos].isLetter || chars[pos].isNumber || chars[pos] == "_") {
            raw.append(chars[pos])
            pos += 1
        }
        return true
    }

    private mutating func readAnsiCQuoted(raw: inout String) {
        raw += "$'"
        pos += 2
        while pos < chars.count {
            let ch = chars[pos]
            raw.append(ch)
            pos += 1
            if ch == "\\" {
                if pos < chars.count { raw.append(chars[pos]); pos += 1 }
                continue
            }
            if ch == "'" { return }
        }
        hasError = true
    }
}

extension ShellCommandParser {
    private mutating func readArithmeticExpansion(raw: inout String, substitutions: inout [String]) {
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
                if peek(2) == "(" { readArithmeticExpansion(raw: &raw, substitutions: &substitutions) }
                else {
                    raw += "$("
                    pos += 2
                    substitutions.append(readCommandSubstitutionBody(raw: &raw))
                }
                continue
            }
            if ch == "`" { substitutions.append(readBacktick(raw: &raw)); continue }
            if ch == "(" { parenDepth += 1; raw.append(ch); pos += 1; continue }
            if ch == ")" {
                if parenDepth == 0 && peek(1) == ")" {
                    raw += "))"
                    pos += 2
                    return
                }
                parenDepth = max(0, parenDepth - 1)
                raw.append(ch)
                pos += 1
                continue
            }
            raw.append(ch)
            pos += 1
        }
        hasError = true
    }

    private mutating func readCommandSubstitutionBody(raw: inout String) -> String {
        var body = ""
        var parenDepth = 1
        while pos < chars.count {
            let ch = chars[pos]
            if ch == "'" {
                let start = pos
                var ign = ""
                readSingleQuoted(raw: &raw, literal: &ign)
                body.append(contentsOf: chars[start ..< pos])
                continue
            }
            if ch == "\"" {
                let start = pos
                var ign = ""
                var dyn = false
                var nested: [String] = []
                readDoubleQuoted(raw: &raw, literal: &ign, dynamic: &dyn, substitutions: &nested)
                body.append(contentsOf: chars[start ..< pos])
                continue
            }
            if ch == "\\" {
                raw.append(ch); body.append(ch); pos += 1
                if pos < chars.count { raw.append(chars[pos]); body.append(chars[pos]); pos += 1 }
                continue
            }
            if ch == "(" { parenDepth += 1 }
            else if ch == ")" {
                parenDepth -= 1
                if parenDepth == 0 { raw.append(ch); pos += 1; return body }
            }
            raw.append(ch)
            body.append(ch)
            pos += 1
        }
        hasError = true
        return body
    }

    private mutating func readBraceExpansion(raw: inout String, substitutions: inout [String]) {
        raw += "${"
        pos += 2
        var depth = 1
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
                if peek(2) == "(" { readArithmeticExpansion(raw: &raw, substitutions: &substitutions) }
                else { raw += "$("; pos += 2; substitutions.append(readCommandSubstitutionBody(raw: &raw)) }
                continue
            }
            if ch == "`" { substitutions.append(readBacktick(raw: &raw)); continue }
            if ch == "{" { depth += 1 }
            else if ch == "}" { depth -= 1; raw.append(ch); pos += 1; if depth == 0 { return }; continue }
            raw.append(ch)
            pos += 1
        }
        hasError = true
    }

    private mutating func readBacktick(raw: inout String) -> String {
        raw.append("`")
        pos += 1
        var body = ""
        while pos < chars.count {
            let ch = chars[pos]
            if ch == "\\" {
                raw.append(ch); pos += 1
                if pos < chars.count { raw.append(chars[pos]); body.append(chars[pos]); pos += 1 }
                continue
            }
            if ch == "`" { raw.append(ch); pos += 1; return body }
            raw.append(ch)
            body.append(ch)
            pos += 1
        }
        hasError = true
        return body
    }
}
