import Foundation

public enum SimReadyUSDAParser {
    public static let maxInputBytes = 4 * 1024 * 1024
    public static let maxNestingDepth = 32

    public static func parse(
        assetID: String,
        baseUSDA: String,
        physicsUSDA: String?,
        newtonUSDA: String?,
        metadataJSON: Data?
    ) throws(BasaltError) -> SimReadySceneManifest {
        let trimmedID = assetID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty, trimmedID.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x7F }) else {
            throw invalid("SimReady assetID must be a non-empty printable string")
        }
        let sourceBytes = try measureSourceBytes(
            base: baseUSDA.utf8.count, physics: physicsUSDA?.utf8.count,
            newton: newtonUSDA?.utf8.count, metadata: metadataJSON?.count
        )
        var stage = USDAStageState()
        try parseLayer(baseUSDA, label: "base", isBase: true, into: &stage)
        if let physicsUSDA { try parseLayer(physicsUSDA, label: "physics", isBase: false, into: &stage) }
        if let newtonUSDA { try parseLayer(newtonUSDA, label: "newton", isBase: false, into: &stage) }
        let metadata = try SimReadyMetadataTable.parse(metadataJSON)
        return try SimReadySceneAssembler.assemble(
            assetID: trimmedID, stage: stage, metadata: metadata, sourceFileBytes: sourceBytes
        )
    }

    private static func measureSourceBytes(base: Int, physics: Int?, newton: Int?, metadata: Int?) throws(BasaltError) -> [String: Int] {
        var counts: [String: Int] = [:], total = 0
        let inputs: [(String, Int?)] = [("base", base), ("physics", physics), ("newton", newton), ("metadata", metadata)]
        for (name, size) in inputs {
            guard let size else { continue }
            counts[name] = size
            let (next, overflow) = total.addingReportingOverflow(size)
            guard !overflow else { throw invalid("SimReady input byte count overflow") }
            total = next
        }
        guard total <= maxInputBytes else { throw invalid("SimReady total input size \(total) exceeds limit \(maxInputBytes)") }
        return counts
    }

    private static func parseLayer(_ text: String, label: String, isBase: Bool, into stage: inout USDAStageState) throws(BasaltError) {
        var parser = USDALayerParser(tokens: try USDALexer.tokenize(text, label: label), label: label, isBase: isBase)
        try parser.parse(into: &stage)
    }

    fileprivate static func invalid(_ details: String) -> BasaltError { .invalidRequestStructure(details: details) }
}

private enum USDAToken: Equatable, Sendable {
    case lBrace, rBrace, lParen, rParen, lBracket, rBracket, equals, comma, semicolon, colon
    case string(String), path(String), asset(String), number(String), word(String), eof
}

private struct LocatedUSDAToken: Sendable { let token: USDAToken; let line: Int }

private indirect enum USDAValue: Sendable {
    case string(String), path(String), asset(String), number(Double), word(String)
    case tuple([USDAValue]), array([USDAValue]), dict([(String, USDAValue)])
}

private struct USDALexer {
    private static let punctuation: [UInt8: USDAToken] = [
        0x7B: .lBrace, 0x7D: .rBrace, 0x28: .lParen, 0x29: .rParen, 0x5B: .lBracket,
        0x5D: .rBracket, 0x3D: .equals, 0x2C: .comma, 0x3B: .semicolon, 0x3A: .colon,
    ]
    let bytes: [UInt8]
    let label: String
    var index = 0
    var line = 1

    static func tokenize(_ text: String, label: String) throws(BasaltError) -> [LocatedUSDAToken] {
        let raw = Array(text.utf8)
        guard !JSONNesting.containsZero(raw.span) else { throw SimReadyUSDAParser.invalid("SimReady \(label) USDA contains NUL byte") }
        var lexer = USDALexer(bytes: raw, label: label)
        try lexer.consumeHeader()
        var tokens: [LocatedUSDAToken] = []
        while let located = try lexer.nextToken() { tokens.append(located) }
        tokens.append(LocatedUSDAToken(token: .eof, line: lexer.line))
        return tokens
    }

    private mutating func consumeHeader() throws(BasaltError) {
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { index = 3 }
        let header = "#usda 1.0".utf8
        guard index < bytes.count, bytes[index...].starts(with: header) else {
            throw SimReadyUSDAParser.invalid("SimReady \(label) missing #usda 1.0 header")
        }
        index += header.count
        if index < bytes.count, ![0x0A, 0x0D, 0x20, 0x09].contains(bytes[index]) {
            throw SimReadyUSDAParser.invalid("SimReady \(label) unsupported #usda version header")
        }
        while index < bytes.count, bytes[index] != 0x0A { index += 1 }
    }

    private mutating func nextToken() throws(BasaltError) -> LocatedUSDAToken? {
        skipWhitespaceAndComments()
        guard index < bytes.count else { return nil }
        let tokenLine = line, b = bytes[index]
        if let punct = Self.punctuation[b] { index += 1; return LocatedUSDAToken(token: punct, line: tokenLine) }
        let tok: USDAToken
        if b == 0x22 || b == 0x27 { tok = .string(try scanString(quote: b)) }
        else if b == 0x3C { tok = .path(try scanBracketed(close: 0x3E)) }
        else if b == 0x40 { tok = .asset(hasTriple(0x40) ? try scanTripleDelimited(byte: 0x40) : try scanBracketed(close: 0x40)) }
        else if isNumberStart() { tok = scanNumber() }
        else { tok = try scanWord() }
        return LocatedUSDAToken(token: tok, line: tokenLine)
    }

    private mutating func skipWhitespaceAndComments() {
        while index < bytes.count {
            let b = bytes[index]
            if b == 0x0A { line += 1; index += 1 }
            else if b == 0x20 || b == 0x09 || b == 0x0D { index += 1 }
            else if b == 0x23 { while index < bytes.count, bytes[index] != 0x0A { index += 1 } }
            else { return }
        }
    }

    private mutating func scanString(quote: UInt8) throws(BasaltError) -> String {
        if hasTriple(quote) { return try scanTripleDelimited(byte: quote) }
        index += 1
        var out: [UInt8] = []
        while index < bytes.count {
            let b = bytes[index]
            if b == quote { index += 1; return String(decoding: out, as: UTF8.self) }
            if b == 0x0A || b == 0x0D { throw SimReadyUSDAParser.invalid("SimReady \(label) newline inside string") }
            if b == 0x5C {
                index += 1
                guard index < bytes.count else { throw SimReadyUSDAParser.invalid("SimReady \(label) trailing escape") }
                let esc = bytes[index]
                out.append(esc == 0x6E ? 0x0A : esc == 0x72 ? 0x0D : esc == 0x74 ? 0x09 : esc)
            } else { out.append(b) }
            index += 1
        }
        throw SimReadyUSDAParser.invalid("SimReady \(label) unterminated string")
    }

    private mutating func scanTripleDelimited(byte: UInt8) throws(BasaltError) -> String {
        index += 3
        let start = index
        while index + 2 < bytes.count {
            if bytes[index] == byte, bytes[index + 1] == byte, bytes[index + 2] == byte {
                let result = String(decoding: bytes[start ..< index], as: UTF8.self)
                index += 3
                return result
            }
            if bytes[index] == 0x0A { line += 1 }
            index += 1
        }
        throw SimReadyUSDAParser.invalid("SimReady \(label) unterminated multiline literal")
    }

    private mutating func scanBracketed(close: UInt8) throws(BasaltError) -> String {
        index += 1
        let start = index
        while index < bytes.count, bytes[index] != close {
            if bytes[index] == 0x0A || bytes[index] == 0x0D { throw SimReadyUSDAParser.invalid("SimReady \(label) unterminated path literal") }
            index += 1
        }
        guard index < bytes.count else { throw SimReadyUSDAParser.invalid("SimReady \(label) unterminated path literal") }
        let result = String(decoding: bytes[start ..< index], as: UTF8.self)
        index += 1
        return result
    }

    private func hasTriple(_ byte: UInt8) -> Bool { index + 2 < bytes.count && bytes[index + 1] == byte && bytes[index + 2] == byte }

    private func isNumberStart() -> Bool {
        let first = bytes[index]
        if Self.isDigit(first) { return true }
        guard index + 1 < bytes.count else { return false }
        let next = bytes[index + 1]
        return first == 0x2E ? Self.isDigit(next) : (first == 0x2B || first == 0x2D) && (Self.isDigit(next) || next == 0x2E)
    }

    private mutating func scanNumber() -> USDAToken {
        let start = index
        if bytes[index] == 0x2B || bytes[index] == 0x2D { index += 1 }
        while index < bytes.count {
            let b = bytes[index]
            let isExpSign = (b == 0x2B || b == 0x2D) && index > start && (bytes[index - 1] == 0x65 || bytes[index - 1] == 0x45)
            guard Self.isWordChar(b) || b == 0x2E || isExpSign else { break }
            index += 1
        }
        return .number(String(decoding: bytes[start ..< index], as: UTF8.self))
    }

    private mutating func scanWord() throws(BasaltError) -> USDAToken {
        let start = index
        if bytes[index] == 0x2B || bytes[index] == 0x2D { index += 1 }
        while index < bytes.count, Self.isWordChar(bytes[index]) || bytes[index] == 0x2E || bytes[index] == 0x21 { index += 1 }
        guard index > start else { throw SimReadyUSDAParser.invalid("SimReady \(label) unexpected character byte \(bytes[start])") }
        return .word(String(decoding: bytes[start ..< index], as: UTF8.self))
    }

    private static func isDigit(_ b: UInt8) -> Bool { (0x30 ... 0x39).contains(b) }
    private static func isWordChar(_ b: UInt8) -> Bool { (0x41 ... 0x5A).contains(b) || (0x61 ... 0x7A).contains(b) || isDigit(b) || b == 0x5F || b == 0x3A }
}

private struct USDALayerParser {
    let tokens: [LocatedUSDAToken]
    let label: String
    let isBase: Bool
    var index = 0
    var primDepth = 0
    var valueDepth = 0
    var seenDefs: Set<String> = []

    var current: USDAToken { index < tokens.count ? tokens[index].token : .eof }
    var currentLine: Int { index < tokens.count ? tokens[index].line : 0 }

    mutating func parse(into stage: inout USDAStageState) throws(BasaltError) {
        if current == .lParen {
            let meta = try parseParenMetadata()
            try applyStageMetadata(meta, into: &stage)
        }
        while current != .eof {
            if current == .semicolon { index += 1; continue }
            guard case .word(let kw) = current else { throw SimReadyUSDAParser.invalid("SimReady \(label) unexpected top-level token") }
            if kw == "def" || kw == "over" || kw == "class" { try parsePrim(parentPath: nil, into: &stage) }
            else if kw == "reorder" { try skipStatement() }
            else { throw SimReadyUSDAParser.invalid("SimReady \(label) unexpected top-level keyword '\(kw)'") }
        }
    }

    private mutating func parsePrim(parentPath: String?, into stage: inout USDAStageState) throws(BasaltError) {
        let header = try parsePrimHeader(parentPath: parentPath)
        guard current == .lBrace else { throw SimReadyUSDAParser.invalid("SimReady \(label) expected '{' for prim '\(header.path)'") }
        index += 1
        try enterPrimDepth()
        defer { primDepth -= 1 }
        var record = stage.prims[header.path] ?? USDAPrimRecord(primPath: header.path, parentPath: parentPath)
        if header.specifier == "def" { record.hasDef = true }
        if header.specifier == "class" { record.isClass = true }
        if let typeName = header.typeName { record.typeName = typeName }
        applyPrimMetadata(header.meta, to: &record)
        stage.prims[header.path] = record
        try parsePrimBody(primPath: header.path, into: &stage)
    }

    private mutating func parsePrimHeader(
        parentPath: String?
    ) throws(BasaltError) -> (specifier: String, typeName: String?, path: String, meta: [(String, USDAValue)]) {
        guard case .word(let specifier) = current else { throw SimReadyUSDAParser.invalid("SimReady \(label) expected prim specifier") }
        index += 1
        var typeName: String?
        if case .word(let t) = current { typeName = t; index += 1 }
        guard case .string(let primName) = current else { throw SimReadyUSDAParser.invalid("SimReady \(label) expected quoted prim name") }
        index += 1
        let path = try joinPrimPath(parent: parentPath, name: primName)
        if specifier == "def", !seenDefs.insert(path).inserted {
            throw SimReadyUSDAParser.invalid("SimReady \(label) duplicate def prim '\(path)'")
        }
        return (specifier, typeName, path, current == .lParen ? try parseParenMetadata() : [])
    }

    private mutating func parsePrimBody(primPath: String, into stage: inout USDAStageState) throws(BasaltError) {
        while current != .rBrace {
            if current == .eof { throw SimReadyUSDAParser.invalid("SimReady \(label) unclosed prim '\(primPath)'") }
            if current == .semicolon { index += 1; continue }
            if case .word(let kw) = current, kw == "def" || kw == "over" || kw == "class" {
                try parsePrim(parentPath: primPath, into: &stage)
            } else if case .word(let kw) = current, kw == "variantSet" || kw == "reorder" {
                try skipStatement()
            } else {
                try parseProperty(into: &stage, primPath: primPath)
            }
        }
        index += 1
    }

    private mutating func parseProperty(into stage: inout USDAStageState, primPath: String) throws(BasaltError) {
        let propName = try scanDeclarationName(context: "property in '\(primPath)'")
        var value: USDAValue?
        if current == .equals { index += 1; value = try parseValue() }
        if current == .lParen { _ = try parseParenMetadata() }
        if current == .semicolon { index += 1 }
        if let value, var record = stage.prims[primPath] {
            try USDAPropertyApplier.apply(name: propName, value: value, to: &record)
            stage.prims[primPath] = record
        }
    }

    private mutating func parseParenMetadata() throws(BasaltError) -> [(String, USDAValue)] {
        guard current == .lParen else { return [] }
        index += 1
        try enterValueDepth()
        defer { valueDepth -= 1 }
        var entries: [(String, USDAValue)] = []
        while current != .rParen {
            if current == .eof { throw SimReadyUSDAParser.invalid("SimReady \(label) unclosed '(' metadata block") }
            if current == .semicolon || current == .comma { index += 1; continue }
            if case .string = current { index += 1; continue }
            let key = try scanDeclarationName(context: "metadata entry")
            if current == .equals { index += 1; entries.append((key, try parseValue())) }
        }
        index += 1
        return entries
    }

    private mutating func parseValue() throws(BasaltError) -> USDAValue {
        switch current {
        case .string(let s): index += 1; return .string(s)
        case .path(let p): index += 1; return .path(p)
        case .asset(let a):
            index += 1
            if case .path = current { index += 1 }
            if current == .lParen { _ = try parseParenMetadata() }
            return .asset(a)
        case .number(let raw): index += 1; return .number(try Self.parseFiniteDouble(raw, label: label))
        case .word(let w): index += 1; try Self.rejectNonFiniteToken(w, label: label); return .word(w)
        case .lParen: return try parseSequence(close: .rParen, isTuple: true)
        case .lBracket: return try parseSequence(close: .rBracket, isTuple: false)
        case .lBrace: return try parseDictionaryValue()
        default: throw SimReadyUSDAParser.invalid("SimReady \(label) unexpected value token")
        }
    }
}

private extension USDALayerParser {
    mutating func scanDeclarationName(context: String, allowQuoted: Bool = false) throws(BasaltError) -> String {
        let declLine = currentLine
        var lastWord: String?
        while currentLine == declLine {
            if case .word(let w) = current { lastWord = w; index += 1 }
            else if current == .lBracket, index + 1 < tokens.count, tokens[index + 1].token == .rBracket { index += 2 }
            else if allowQuoted, case .string(let s) = current, lastWord != nil { index += 1; return s }
            else { break }
        }
        guard let lastWord else { throw SimReadyUSDAParser.invalid("SimReady \(label) expected \(context)") }
        return lastWord
    }

    mutating func parseSequence(close: USDAToken, isTuple: Bool) throws(BasaltError) -> USDAValue {
        index += 1
        try enterValueDepth()
        defer { valueDepth -= 1 }
        var items: [USDAValue] = []
        while current != close {
            if current == .eof { throw SimReadyUSDAParser.invalid("SimReady \(label) unclosed sequence") }
            items.append(try parseValue())
            if current == .comma { index += 1 }
        }
        index += 1
        return isTuple ? .tuple(items) : .array(items)
    }

    mutating func parseDictionaryValue() throws(BasaltError) -> USDAValue {
        index += 1
        try enterValueDepth()
        defer { valueDepth -= 1 }
        var pairs: [(String, USDAValue)] = []
        while current != .rBrace {
            if current == .eof { throw SimReadyUSDAParser.invalid("SimReady \(label) unclosed dictionary value") }
            if current == .semicolon || current == .comma { index += 1; continue }
            let key: String
            if case .string(let s) = current { index += 1; key = s }
            else if case .number(let n) = current { index += 1; key = n }
            else { key = try scanDeclarationName(context: "dictionary key", allowQuoted: true) }
            guard current == .equals || current == .colon else { throw SimReadyUSDAParser.invalid("SimReady \(label) expected '=' or ':' in dictionary") }
            index += 1
            pairs.append((key, try parseValue()))
        }
        index += 1
        return .dict(pairs)
    }

    mutating func skipStatement() throws(BasaltError) {
        let stmtLine = currentLine
        while current != .eof && current != .rBrace && current != .semicolon {
            if let closer = blockCloser(for: current) { try skipBalanced(close: closer); return }
            if current == .equals {
                index += 1
                if let closer = blockCloser(for: current) { try skipBalanced(close: closer); return }
                continue
            }
            if currentLine != stmtLine { return }
            index += 1
        }
        if current == .semicolon { index += 1 }
    }

    func blockCloser(for token: USDAToken) -> USDAToken? { token == .lBrace ? .rBrace : token == .lBracket ? .rBracket : token == .lParen ? .rParen : nil }

    mutating func skipBalanced(close: USDAToken) throws(BasaltError) {
        index += 1; try enterValueDepth(); defer { valueDepth -= 1 }
        while current != close {
            if current == .eof { throw SimReadyUSDAParser.invalid("SimReady \(label) unclosed delimiter") }
            if let nested = blockCloser(for: current) { try skipBalanced(close: nested) } else { index += 1 }
        }
        index += 1
    }

    mutating func enterPrimDepth() throws(BasaltError) {
        primDepth += 1
        guard primDepth <= SimReadyUSDAParser.maxNestingDepth else { throw SimReadyUSDAParser.invalid("SimReady \(label) nesting depth exceeds \(SimReadyUSDAParser.maxNestingDepth)") }
    }

    mutating func enterValueDepth() throws(BasaltError) {
        valueDepth += 1
        guard valueDepth <= SimReadyUSDAParser.maxNestingDepth else { throw SimReadyUSDAParser.invalid("SimReady \(label) value nesting depth exceeds \(SimReadyUSDAParser.maxNestingDepth)") }
    }

    func joinPrimPath(parent: String?, name: String) throws(BasaltError) -> String {
        guard !name.isEmpty, !name.contains("/"), name.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x7F }) else {
            throw SimReadyUSDAParser.invalid("SimReady \(label) invalid prim name '\(name)'")
        }
        return parent.map { "\($0)/\(name)" } ?? "/\(name)"
    }

    func applyStageMetadata(_ entries: [(String, USDAValue)], into stage: inout USDAStageState) throws(BasaltError) {
        for (key, value) in entries {
            if key == "upAxis" {
                guard case .string(let raw) = value, let axis = SimReadyUpAxis(rawValue: raw) else { throw SimReadyUSDAParser.invalid("SimReady \(label) upAxis must be \"Y\" or \"Z\"") }
                if isBase || stage.upAxis == nil { stage.upAxis = axis }
            } else if key == "metersPerUnit" {
                guard case .number(let mpu) = value, mpu.isFinite, mpu > 0 else { throw SimReadyUSDAParser.invalid("SimReady \(label) metersPerUnit must be finite and positive") }
                if isBase || stage.metersPerUnit == nil { stage.metersPerUnit = mpu }
            }
        }
    }

    func applyPrimMetadata(_ entries: [(String, USDAValue)], to record: inout USDAPrimRecord) {
        for (key, value) in entries where key == "customData" {
            guard case .dict(let pairs) = value else { continue }
            for (k, v) in pairs {
                guard case .string(let text) = v, !text.isEmpty else { continue }
                if k == "semantic:class" || k == "semanticClass" || k == "semantic_class" { record.semanticClass = text }
                else if k == "wikidata" || k == "wikidata_id" || k == "wikidataID" { record.wikidataID = text }
            }
        }
    }

    static func parseFiniteDouble(_ raw: String, label: String) throws(BasaltError) -> Double {
        try rejectNonFiniteToken(raw, label: label)
        guard let value = Double(raw), value.isFinite else { throw SimReadyUSDAParser.invalid("SimReady \(label) invalid or non-finite float '\(raw)'") }
        return value
    }

    static func rejectNonFiniteToken(_ raw: String, label: String) throws(BasaltError) {
        let lower = raw.lowercased()
        let stripped = lower.hasPrefix("+") || lower.hasPrefix("-") ? String(lower.dropFirst()) : lower
        if stripped == "nan" || stripped == "inf" || stripped == "infinity" { throw SimReadyUSDAParser.invalid("SimReady \(label) non-finite float '\(raw)' is not permitted") }
    }
}

private enum USDAPropertyApplier {
    private static let axisVectors: [String: SIMD3<Double>] = [
        "X": SIMD3(1, 0, 0), "Y": SIMD3(0, 1, 0), "Z": SIMD3(0, 0, 1),
        "-X": SIMD3(-1, 0, 0), "-Y": SIMD3(0, -1, 0), "-Z": SIMD3(0, 0, -1),
    ]

    static func apply(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) {
        if case .word("None") = value { return }
        if try applyGeometry(name: name, value: value, to: &record) { return }
        if try applyPhysics(name: name, value: value, to: &record) { return }
        try applyJointAndSemantics(name: name, value: value, to: &record)
    }

    private static func applyGeometry(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        switch name {
        case "extent": record.extent = try parseExtent(value)
        case "points": try applyPoints(value, to: &record)
        case "xformOp:translate": record.translate = try parseVec3(value, name: name)
        case "xformOp:scale": record.scale = try parseVec3(value, name: name)
        case "size": record.cubeSize = try parseBounded(value, name: name, positive: true)
        case "radius": record.radius = try parseBounded(value, name: name, positive: true)
        case "height": record.height = try parseBounded(value, name: name, positive: true)
        case "axis":
            guard case .string(let s) = value, s == "X" || s == "Y" || s == "Z" else {
                throw SimReadyUSDAParser.invalid("Property 'axis' must be \"X\", \"Y\", or \"Z\"")
            }
            record.geomAxis = s
        default: return false
        }
        return true
    }

    private static func applyPhysics(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        switch name {
        case "physics:mass": record.massKg = try parseBounded(value, name: name, positive: false)
        case "newton:mass": record.newtonMassKg = try parseBounded(value, name: name, positive: false)
        case "physics:staticFriction": record.staticFriction = try parseBounded(value, name: name, positive: false)
        case "physics:dynamicFriction": record.dynamicFriction = try parseBounded(value, name: name, positive: false)
        case "physics:restitution": record.restitution = try parseRestitution(value, name: name)
        case "newton:staticFriction": record.newtonStaticFriction = try parseBounded(value, name: name, positive: false)
        case "newton:dynamicFriction": record.newtonDynamicFriction = try parseBounded(value, name: name, positive: false)
        case "newton:restitution": record.newtonRestitution = try parseRestitution(value, name: name)
        case "material:binding:physics": record.physicsMaterialBinding = try parseTargetPath(value, name: name, allowEmpty: true)
        case "material:binding": record.materialBinding = try parseTargetPath(value, name: name, allowEmpty: true)
        default: return false
        }
        return true
    }

    private static func applyJointAndSemantics(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) {
        switch name {
        case "physics:body0": record.jointBody0 = try parseTargetPath(value, name: name, allowEmpty: true)
        case "physics:body1": record.jointBody1 = try parseTargetPath(value, name: name, allowEmpty: false)
        case "physics:axis": record.jointAxis = try parseJointAxis(value)
        case "physics:lowerLimit": record.jointLowerLimit = try parseNumber(value, name: name)
        case "physics:upperLimit": record.jointUpperLimit = try parseNumber(value, name: name)
        case "physics:localPos0": record.jointLocalPos0 = try parseVec3(value, name: name)
        case "semantic:class", "semantics:labels:class":
            if case .string(let s) = value, !s.isEmpty { record.semanticClass = s }
        case "wikidata", "semantics:labels:wikidata":
            if case .string(let s) = value, !s.isEmpty { record.wikidataID = s }
        default: break
        }
    }

    private static func parseNumber(_ value: USDAValue, name: String) throws(BasaltError) -> Double {
        guard case .number(let v) = value, v.isFinite else { throw SimReadyUSDAParser.invalid("Property '\(name)' must be a finite number") }
        return v
    }

    private static func parseBounded(_ value: USDAValue, name: String, positive: Bool) throws(BasaltError) -> Double {
        let v = try parseNumber(value, name: name)
        guard positive ? v > 0 : v >= 0 else { throw SimReadyUSDAParser.invalid("Property '\(name)' must be \(positive ? "> 0" : ">= 0")") }
        return v
    }

    private static func parseRestitution(_ value: USDAValue, name: String) throws(BasaltError) -> Double {
        let v = try parseNumber(value, name: name)
        guard (0.0 ... 1.0).contains(v) else { throw SimReadyUSDAParser.invalid("Property '\(name)' must be in [0, 1]") }
        return v
    }

    private static func parseVec3(_ value: USDAValue, name: String) throws(BasaltError) -> SIMD3<Double> {
        guard case .tuple(let items) = value, items.count == 3 else { throw SimReadyUSDAParser.invalid("Property '\(name)' must be a 3-element numeric tuple") }
        return SIMD3(try parseNumber(items[0], name: name), try parseNumber(items[1], name: name), try parseNumber(items[2], name: name))
    }

    private static func parseExtent(_ value: USDAValue) throws(BasaltError) -> (min: SIMD3<Double>, max: SIMD3<Double>) {
        guard case .array(let pair) = value, pair.count == 2 else { throw SimReadyUSDAParser.invalid("Property 'extent' must contain [min, max] 3-tuples") }
        let lo = try parseVec3(pair[0], name: "extent"), hi = try parseVec3(pair[1], name: "extent")
        guard lo.x <= hi.x, lo.y <= hi.y, lo.z <= hi.z else { throw SimReadyUSDAParser.invalid("Property 'extent' has min > max") }
        return (lo, hi)
    }

    private static func applyPoints(_ value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) {
        guard case .array(let items) = value, !items.isEmpty else { return }
        var lo = SIMD3<Double>(repeating: Double.infinity), hi = SIMD3<Double>(repeating: -Double.infinity)
        for item in items {
            let p = try parseVec3(item, name: "points")
            lo = SIMD3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = SIMD3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        }
        (record.pointsMin, record.pointsMax) = (lo, hi)
    }

    private static func parseJointAxis(_ value: USDAValue) throws(BasaltError) -> SIMD3<Double> {
        if case .string(let token) = value {
            guard let axis = axisVectors[token] else { throw SimReadyUSDAParser.invalid("Invalid physics:axis token '\(token)'") }
            return axis
        }
        let v = try parseVec3(value, name: "physics:axis")
        let mag = (v.x * v.x + v.y * v.y + v.z * v.z).squareRoot()
        guard mag.isFinite, mag > 0 else { throw SimReadyUSDAParser.invalid("physics:axis vector must be non-zero and finite") }
        return v / mag
    }

    private static func parseTargetPath(_ value: USDAValue, name: String, allowEmpty: Bool) throws(BasaltError) -> String? {
        let raw: String
        switch value {
        case .path(let p): raw = p
        case .array(let items):
            if items.isEmpty, allowEmpty { return nil }
            guard let first = items.first, case .path(let p) = first else {
                throw SimReadyUSDAParser.invalid("Relationship '\(name)' must reference a prim path")
            }
            raw = p
        default: throw SimReadyUSDAParser.invalid("Relationship '\(name)' must reference a prim path")
        }
        let normalized = raw.count > 1 && raw.hasSuffix("/") ? String(raw.dropLast()) : raw
        guard normalized.hasPrefix("/"), !normalized.contains("//"), normalized.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x7F }) else {
            throw SimReadyUSDAParser.invalid("Relationship '\(name)' has invalid prim path '\(raw)'")
        }
        return normalized
    }
}
