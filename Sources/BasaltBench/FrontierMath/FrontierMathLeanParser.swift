import Foundation

struct LeanLexResult: Sendable {
    let stripped: String
    let unterminatedLine: Int?
}

enum LeanSourceLexer {
    static func isIdentChar(_ s: Unicode.Scalar) -> Bool {
        s == "_" || s == "'" || (s.value >= 0x30 && s.value <= 0x39) || s.properties.isAlphabetic || s.properties.numericType != nil
    }

    static func strip(_ source: String) -> LeanLexResult {
        lex(source, preserveLiterals: false)
    }

    static func stripCommentsPreservingLiterals(_ source: String) -> String {
        lex(source, preserveLiterals: true).stripped
    }

    static func normalizeLineEndings(_ source: String) -> String {
        source.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
    }

    private static func lex(_ source: String, preserveLiterals: Bool) -> LeanLexResult {
        let chars = Array(normalizeLineEndings(source).unicodeScalars)
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(chars.count)
        var state = LexState(chars: chars, preserveLiterals: preserveLiterals)
        while state.index < chars.count {
            if state.blockDepth > 0 { state.consumeBlock(into: &out); continue }
            if state.consumeLineComment(into: &out) || state.startBlockComment(into: &out) || state.consumeStringOrChar(into: &out) {
                if state.unterminatedLine != nil && state.blockDepth == 0 {
                    return LeanLexResult(stripped: String(String.UnicodeScalarView(out)), unterminatedLine: state.unterminatedLine)
                }
                continue
            }
            let c = chars[state.index]
            if c == "\n" { state.line += 1 }
            out.append(c); state.index += 1
        }
        return LeanLexResult(stripped: String(String.UnicodeScalarView(out)), unterminatedLine: state.blockDepth > 0 ? (state.unterminatedLine ?? state.line) : nil)
    }

    private struct LexState {
        let chars: [Unicode.Scalar]
        let preserveLiterals: Bool
        var index = 0
        var line = 1
        var blockDepth = 0
        var unterminatedLine: Int?

        func matches(_ a: Unicode.Scalar, _ b: Unicode.Scalar) -> Bool { index + 1 < chars.count && chars[index] == a && chars[index + 1] == b }
        mutating func emitBlank(_ c: Unicode.Scalar, into out: inout [Unicode.Scalar]) {
            if c == "\n" { line += 1; out.append("\n") } else { out.append(" ") }
        }
        mutating func consumeLineComment(into out: inout [Unicode.Scalar]) -> Bool {
            guard matches("-", "-") else { return false }
            while index < chars.count && chars[index] != "\n" { out.append(" "); index += 1 }
            return true
        }
        mutating func startBlockComment(into out: inout [Unicode.Scalar]) -> Bool {
            guard matches("/", "-") else { return false }
            unterminatedLine = line; blockDepth = 1; out.append(" "); out.append(" "); index += 2
            return true
        }
        mutating func consumeBlock(into out: inout [Unicode.Scalar]) {
            if matches("/", "-") { blockDepth += 1; out.append(" "); out.append(" "); index += 2 }
            else if matches("-", "/") { blockDepth -= 1; if blockDepth == 0 { unterminatedLine = nil }; out.append(" "); out.append(" "); index += 2 }
            else { emitBlank(chars[index], into: &out); index += 1 }
        }
        mutating func consumeStringOrChar(into out: inout [Unicode.Scalar]) -> Bool {
            if chars[index] == "\"" { return consumeString(into: &out) }
            guard chars[index] == "'", index + 2 < chars.count, index == 0 || !LeanSourceLexer.isIdentChar(chars[index - 1]) else { return false }
            return consumeCharLiteral(into: &out)
        }
        mutating func consumeString(into out: inout [Unicode.Scalar]) -> Bool {
            let startLine = line
            out.append(preserveLiterals ? "\"" : " "); index += 1
            while index < chars.count {
                let c = chars[index]
                if c == "\\" {
                    out.append(preserveLiterals ? "\\" : " "); index += 1
                    if index < chars.count {
                        let escaped = chars[index]
                        if preserveLiterals {
                            if escaped == "\n" { line += 1 }
                            out.append(escaped)
                        } else {
                            emitBlank(escaped, into: &out)
                        }
                        index += 1
                    }
                    continue
                }
                if c == "\"" { out.append(preserveLiterals ? "\"" : " "); index += 1; return true }
                if preserveLiterals {
                    if c == "\n" { line += 1 }
                    out.append(c)
                } else {
                    emitBlank(c, into: &out)
                }
                index += 1
            }
            unterminatedLine = startLine; return true
        }
        mutating func consumeCharLiteral(into out: inout [Unicode.Scalar]) -> Bool {
            if chars[index + 1] == "\\" && chars[index + 2] != "\n" {
                var cursor = index + 3
                while cursor < chars.count && cursor - index <= 12 && chars[cursor] != "\n" {
                    if chars[cursor] == "'" {
                        for pos in index ... cursor { out.append(preserveLiterals ? chars[pos] : " ") }
                        index = cursor + 1; return true
                    }
                    cursor += 1
                }
                return false
            }
            guard chars[index + 1] != "\n", chars[index + 1] != "'", chars[index + 2] == "'" else { return false }
            if preserveLiterals {
                out.append(chars[index]); out.append(chars[index + 1]); out.append(chars[index + 2])
            } else {
                out.append(" "); out.append(" "); out.append(" ")
            }
            index += 3
            return true
        }
    }
}

public enum LeanDeclarationParser {
    public struct ParsedFile: Sendable, Equatable {
        public var imports: [String]
        public var context: String
        public var declarations: [LeanTheoremDeclaration]
        public var axioms: Set<String>
        public var hasUnterminatedConstruct: Bool
    }

    public static func parseFile(_ source: String) -> ParsedFile {
        let normalized = LeanSourceLexer.normalizeLineEndings(source)
        let lexed = LeanSourceLexer.strip(normalized)
        guard lexed.unterminatedLine == nil else {
            return ParsedFile(imports: [], context: "", declarations: [], axioms: [], hasUnterminatedConstruct: true)
        }
        let origLines = splitLines(normalized)
        let strippedLines = splitLines(lexed.stripped)
        let blocks = segmentLines(orig: origLines, stripped: strippedLines, count: min(origLines.count, strippedLines.count))
        var decls = blocks.declarations.map { raw in
            var decl = LeanTheoremDeclaration(kind: raw.kind, name: raw.name, statement: raw.statement, proof: raw.proof, imports: blocks.imports, context: blocks.context)
            let localReport = LeanHygienePolicy().inspect(raw.proof, fileAxioms: blocks.axioms)
            decl.hasSorry = localReport.hasSorry
            decl.referencedAxioms = blocks.axioms
            decl.taintedRules = Set(localReport.violations.map(\.rule))
            return decl
        }
        propagateTaint(in: &decls)
        return ParsedFile(imports: blocks.imports, context: blocks.context, declarations: decls, axioms: blocks.axioms, hasUnterminatedConstruct: false)
    }

    public static func parsePaired(challenge: String, solution: String) -> (declarations: [LeanTheoremDeclaration], hasUnterminatedConstruct: Bool) {
        let chFile = parseFile(challenge)
        let solFile = parseFile(solution)
        if chFile.hasUnterminatedConstruct || solFile.hasUnterminatedConstruct { return ([], true) }
        var solByKey: [[UInt8]: [LeanTheoremDeclaration]] = [:]
        for decl in solFile.declarations { solByKey[declarationKey(decl), default: []].append(decl) }
        let matchedKeys = Set(chFile.declarations.map(declarationKey))
        let helpers = solFile.declarations.filter { !matchedKeys.contains(declarationKey($0)) }
        let helperContext = helpers.map { $0.proof.isEmpty ? $0.statement : "\($0.statement) := \($0.proof)" }
        let baseImports = solFile.imports.isEmpty ? chFile.imports : solFile.imports
        let baseContext = solFile.context.isEmpty ? chFile.context : solFile.context
        let fullContext = ([baseContext] + helperContext).filter { !$0.isEmpty }.joined(separator: "\n\n")
        let combinedAxioms = chFile.axioms.union(solFile.axioms)
        let paired = buildPairedDeclarations(
            chDecls: chFile.declarations, solByKey: solByKey,
            imports: baseImports, context: fullContext, axioms: combinedAxioms
        )
        return (paired, false)
    }
}

private extension LeanDeclarationParser {
    struct RawDecl { let kind: String; let name: String; let statement: String; let proof: String }
    struct Segmented { var imports: [String] = []; var context = ""; var axioms: Set<String> = []; var declarations: [RawDecl] = [] }

    static func buildPairedDeclarations(
        chDecls: [LeanTheoremDeclaration], solByKey: [[UInt8]: [LeanTheoremDeclaration]],
        imports: [String], context: String, axioms: Set<String>
    ) -> [LeanTheoremDeclaration] {
        chDecls.map { chDecl in
            let key = declarationKey(chDecl)
            let matches = solByKey[key] ?? []
            let matchedSol = matches.count == 1 ? matches[0] : nil
            let proof = matchedSol?.proof ?? ""
            var decl = LeanTheoremDeclaration(kind: chDecl.kind, name: chDecl.name, statement: chDecl.statement, proof: proof, imports: imports, context: context)
            let proofReport = LeanHygienePolicy().inspect(proof, fileAxioms: axioms)
            var tainted = matchedSol?.taintedRules ?? []
            tainted.formUnion(proofReport.violations.map(\.rule))
            if matches.count > 1 { tainted.insert("ambiguous_solution") }
            decl.hasSorry = proof.isEmpty || proofReport.hasSorry || (matchedSol?.hasSorry ?? false) || tainted.contains("sorry")
            decl.referencedAxioms = axioms
            decl.taintedRules = tainted
            return decl
        }
    }

    static func declarationKey(_ decl: LeanTheoremDeclaration) -> [UInt8] {
        Array("\(decl.kind)::\(normalizeStatement(decl.statement))".utf8)
    }

    static func normalizeStatement(_ statement: String) -> String {
        let stripped = LeanSourceLexer.stripCommentsPreservingLiterals(statement)
        let scalars = Array(stripped.unicodeScalars)
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(scalars.count)
        var idx = 0
        var pendingSpace = false
        while idx < scalars.count {
            let c = scalars[idx]
            if c == "\"" {
                if pendingSpace && !out.isEmpty { out.append(" "); pendingSpace = false }
                idx = copyStringLiteral(scalars, from: idx, into: &out)
                continue
            }
            if c == "'", idx + 2 < scalars.count, idx == 0 || !LeanSourceLexer.isIdentChar(scalars[idx - 1]),
               let end = charLiteralEnd(scalars, from: idx) {
                if pendingSpace && !out.isEmpty { out.append(" "); pendingSpace = false }
                for pos in idx ..< end { out.append(scalars[pos]) }
                idx = end
                continue
            }
            if c.properties.isWhitespace {
                pendingSpace = !out.isEmpty
            } else {
                if pendingSpace { out.append(" "); pendingSpace = false }
                out.append(c)
            }
            idx += 1
        }
        return String(String.UnicodeScalarView(out))
    }

    static func copyStringLiteral(_ scalars: [Unicode.Scalar], from start: Int, into out: inout [Unicode.Scalar]) -> Int {
        out.append(scalars[start])
        var idx = start + 1
        while idx < scalars.count {
            let c = scalars[idx]
            out.append(c)
            idx += 1
            if c == "\\" && idx < scalars.count {
                out.append(scalars[idx]); idx += 1
            } else if c == "\"" {
                break
            }
        }
        return idx
    }

    static func charLiteralEnd(_ scalars: [Unicode.Scalar], from start: Int) -> Int? {
        if scalars[start + 1] == "\\" && scalars[start + 2] != "\n" {
            var cursor = start + 3
            while cursor < scalars.count && cursor - start <= 12 && scalars[cursor] != "\n" {
                if scalars[cursor] == "'" { return cursor + 1 }
                cursor += 1
            }
            return nil
        }
        guard scalars[start + 1] != "\n", scalars[start + 1] != "'", scalars[start + 2] == "'" else { return nil }
        return start + 3
    }

    static func propagateTaint(in declarations: inout [LeanTheoremDeclaration]) {
        guard !declarations.isEmpty else { return }
        let allNames = Set(declarations.map(\.name))
        var dependentsByName: [String: [Int]] = [:]
        var queue: [Int] = []
        for idx in declarations.indices {
            if !declarations[idx].taintedRules.isEmpty { queue.append(idx) }
            for ref in referencedTokens(allNames, in: declarations[idx].proof) {
                dependentsByName[ref, default: []].append(idx)
            }
        }
        var head = 0
        while head < queue.count {
            let src = queue[head]
            head += 1
            let inherited = declarations[src].taintedRules
            guard !inherited.isEmpty, let dependents = dependentsByName[declarations[src].name] else { continue }
            for dst in dependents where dst != src {
                let before = declarations[dst].taintedRules.count
                declarations[dst].taintedRules.formUnion(inherited)
                if inherited.contains("sorry") { declarations[dst].hasSorry = true }
                if declarations[dst].taintedRules.count != before { queue.append(dst) }
            }
        }
    }

    static func referencedTokens(_ names: Set<String>, in source: String) -> Set<String> {
        guard !names.isEmpty, !source.isEmpty else { return [] }
        let scalars = Array(LeanSourceLexer.strip(source).stripped.unicodeScalars)
        var hits: Set<String> = []
        var idx = 0
        while idx < scalars.count {
            guard LeanSourceLexer.isIdentChar(scalars[idx]) else { idx += 1; continue }
            let start = idx
            while idx < scalars.count && LeanSourceLexer.isIdentChar(scalars[idx]) { idx += 1 }
            let token = String(String.UnicodeScalarView(scalars[start ..< idx]))
            if names.contains(token) { hits.insert(token) }
        }
        return hits
    }
}

private extension LeanDeclarationParser {
    static func splitLines(_ text: String) -> [String] {
        text.split(separator: "\n", omittingEmptySubsequences: false).map { $0.hasSuffix("\r") ? String($0.dropLast()) : String($0) }
    }

    static func segmentLines(orig: [String], stripped: [String], count: Int) -> Segmented {
        var out = Segmented()
        var contextLines: [String] = []
        var idx = 0
        while idx < count {
            if stripped[idx].hasPrefix("import ") { out.imports.append(orig[idx].trimmingCharacters(in: .whitespaces)); idx += 1; continue }
            if stripped[idx].hasPrefix("axiom "), let axName = extractDeclName(after: "axiom", in: stripped[idx]) {
                out.axioms.insert(axName); contextLines.append(orig[idx]); idx += 1; continue
            }
            if let start = topLevelDeclStart(stripped: stripped, at: idx) {
                let end = findDeclEnd(stripped: stripped, start: idx, keywordLine: start.keywordLine, count: count)
                if let parsed = splitDeclaration(orig: orig[idx ..< end].joined(separator: "\n"), stripped: stripped[idx ..< end].joined(separator: "\n"), kind: start.kind) {
                    out.declarations.append(parsed)
                }
                idx = end; continue
            }
            if !stripped[idx].trimmingCharacters(in: .whitespaces).isEmpty || !contextLines.isEmpty { contextLines.append(orig[idx]) }
            idx += 1
        }
        out.context = contextLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        return out
    }

    static func topLevelDeclStart(stripped: [String], at idx: Int) -> (kind: String, keywordLine: Int)? {
        let first = stripped[idx]
        guard !first.isEmpty, first.first != " ", first.first != "\t" else { return nil }
        guard first.hasPrefix("@[") else { return declKind(in: first).map { ($0, idx) } }
        var line = idx
        var attrDepth = 0
        while line < stripped.count {
            let cur = stripped[line]
            for (offset, ch) in cur.enumerated() {
                if ch == "[" { attrDepth += 1 }
                else if ch == "]" {
                    attrDepth -= 1
                    if attrDepth == 0 {
                        if let kind = declKind(in: cur.dropFirst(offset + 1).trimmingCharacters(in: .whitespaces)) { return (kind, line) }
                        guard line + 1 < stripped.count, let kind = declKind(in: stripped[line + 1]) else { return nil }
                        return (kind, line + 1)
                    }
                }
            }
            line += 1
        }
        return nil
    }

    static func declKind(in strippedLine: String) -> String? {
        guard !strippedLine.isEmpty, strippedLine.first != " ", strippedLine.first != "\t" else { return nil }
        let modifiers: Set<String> = ["private", "protected", "noncomputable", "partial", "unsafe", "public", "scoped", "local"]
        for word in strippedLine.split(whereSeparator: { $0 == " " || $0 == "\t" }) {
            if modifiers.contains(String(word)) { continue }
            return (word == "theorem" || word == "lemma" || word == "def") ? String(word) : nil
        }
        return nil
    }

    static func findDeclEnd(stripped: [String], start: Int, keywordLine: Int, count: Int) -> Int {
        var idx = keywordLine + 1
        while idx < count {
            if (idx > start && topLevelDeclStart(stripped: stripped, at: idx) != nil) || isBoundaryDirective(stripped[idx]) { return idx }
            idx += 1
        }
        return count
    }

    static func isBoundaryDirective(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed == "end" || trimmed == "section" { return true }
        let prefixes = ["end ", "namespace ", "section ", "open ", "variable ", "universe ", "set_option ", "axiom ", "structure ", "class ", "inductive ", "abbrev ", "instance ", "attribute "]
        return prefixes.contains { line.hasPrefix($0) }
    }

    static func splitDeclaration(orig: String, stripped: String, kind: String) -> RawDecl? {
        guard let name = extractDeclName(after: kind, in: stripped) else { return nil }
        let origScalars = Array(orig.unicodeScalars)
        guard let pos = findTopLevelAssign(in: Array(stripped.unicodeScalars)), pos + 2 <= origScalars.count else {
            return RawDecl(kind: kind, name: name, statement: orig.trimmingCharacters(in: .whitespacesAndNewlines), proof: "")
        }
        let stmt = String(String.UnicodeScalarView(origScalars[..<pos])).trimmingCharacters(in: .whitespacesAndNewlines)
        let proof = String(String.UnicodeScalarView(origScalars[(pos + 2)...])).trimmingCharacters(in: .whitespacesAndNewlines)
        return RawDecl(kind: kind, name: name, statement: stmt, proof: proof)
    }

    static func findTopLevelAssign(in scalars: [Unicode.Scalar]) -> Int? {
        var parens = 0, brackets = 0, braces = 0, idx = 0
        while idx + 1 < scalars.count {
            switch scalars[idx] {
            case "(": parens += 1
            case ")": parens = max(0, parens - 1)
            case "[": brackets += 1
            case "]": brackets = max(0, brackets - 1)
            case "{": braces += 1
            case "}": braces = max(0, braces - 1)
            case ":" where parens == 0 && brackets == 0 && braces == 0 && scalars[idx + 1] == "=": return idx
            default: break
            }
            idx += 1
        }
        return nil
    }

    static func extractDeclName(after keyword: String, in text: String) -> String? {
        let scalars = Array(text.unicodeScalars)
        var search = text.startIndex
        while let hit = text.range(of: keyword, range: search ..< text.endIndex) {
            search = hit.upperBound
            let prev = hit.lowerBound == text.startIndex ? nil : text[..<hit.lowerBound].unicodeScalars.last
            guard prev == nil || prev.map({ !LeanSourceLexer.isIdentChar($0) }) == true else { continue }
            guard let next = text[hit.upperBound...].unicodeScalars.first, next == " " || next == "\t" || next == "\n" else { continue }
            let offset = text[..<hit.upperBound].unicodeScalars.count
            return readIdentifier(in: scalars, from: offset)
        }
        return nil
    }

    static func readIdentifier(in scalars: [Unicode.Scalar], from offset: Int) -> String? {
        var start = offset
        while start < scalars.count && (scalars[start] == " " || scalars[start] == "\t" || scalars[start] == "\n") { start += 1 }
        var end = start
        while end < scalars.count && (LeanSourceLexer.isIdentChar(scalars[end]) || scalars[end] == ".") { end += 1 }
        return end > start ? String(String.UnicodeScalarView(scalars[start ..< end])) : nil
    }
}
