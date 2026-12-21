import Foundation

public enum LeanCorpusTrack: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case verifiedProofSFT = "verified_proof_sft"
    case conjectureRLVR = "conjecture_rlvr"
    case preferencePair = "preference_pair"
}

public enum LeanCorpusSplit: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case train
    case val
    case test
}

public enum LeanCorpusError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidSplitRatios(String)
    case invalidRoot(String)
    case pathViolation(String)
    case invalidOptions(String)
    case limitExceeded(String)
    case encodingFailure(String)

    public var description: String {
        switch self {
        case .invalidSplitRatios(let detail): "invalid split ratios: \(detail)"
        case .invalidRoot(let detail): "invalid repo root: \(detail)"
        case .pathViolation(let detail): "path violation: \(detail)"
        case .invalidOptions(let detail): "invalid corpus options: \(detail)"
        case .limitExceeded(let detail): "corpus limit exceeded: \(detail)"
        case .encodingFailure(let detail): "corpus encoding failure: \(detail)"
        }
    }
}

public struct LeanHygieneViolation: Sendable, Codable, Equatable {
    public var rule: String
    public var line: Int
    public var token: String

    public init(rule: String, line: Int, token: String) {
        self.rule = rule; self.line = line; self.token = token
    }
}

public struct LeanHygieneReport: Sendable, Codable, Equatable {
    public var violations: [LeanHygieneViolation]
    public var hasSorry: Bool
    public var hasUnterminatedConstruct: Bool

    public init(violations: [LeanHygieneViolation], hasSorry: Bool, hasUnterminatedConstruct: Bool) {
        self.violations = violations; self.hasSorry = hasSorry; self.hasUnterminatedConstruct = hasUnterminatedConstruct
    }

    public var nonSorryViolations: [LeanHygieneViolation] { violations.filter { $0.rule != "sorry" } }
    public var isClean: Bool { !hasUnterminatedConstruct && violations.isEmpty }
    public var isCleanForSFT: Bool { !hasUnterminatedConstruct && !hasSorry && nonSorryViolations.isEmpty }
}

public struct LeanHygienePolicy: Sendable, Codable, Equatable {
    public var allowSorry: Bool
    public var allowAdmit: Bool
    public var allowAxiom: Bool
    public var allowNativeDecide: Bool

    public init(allowSorry: Bool = false, allowAdmit: Bool = false, allowAxiom: Bool = false, allowNativeDecide: Bool = false) {
        self.allowSorry = allowSorry; self.allowAdmit = allowAdmit
        self.allowAxiom = allowAxiom; self.allowNativeDecide = allowNativeDecide
    }

    public func inspect(_ source: String, fileAxioms: Set<String> = []) -> LeanHygieneReport {
        let lexed = LeanSourceLexer.strip(source)
        if let line = lexed.unterminatedLine {
            let hit = LeanHygieneViolation(rule: "unterminated_lexical_construct", line: line, token: "unterminated")
            return LeanHygieneReport(violations: [hit], hasSorry: false, hasUnterminatedConstruct: true)
        }
        let scan = scanTokens(in: lexed.stripped, fileAxioms: fileAxioms)
        return LeanHygieneReport(violations: scan.violations, hasSorry: scan.hasSorry, hasUnterminatedConstruct: false)
    }

    public func inspect(declaration: LeanTheoremDeclaration, fileAxioms: Set<String> = []) -> LeanHygieneReport {
        let primary = declaration.proof.isEmpty ? declaration.statement : "\(declaration.statement)\n\(declaration.proof)"
        let report = inspect(primary, fileAxioms: fileAxioms.union(declaration.referencedAxioms))
        var violations = report.violations
        var hasSorry = report.hasSorry
        var hasUnterminated = report.hasUnterminatedConstruct
        if !declaration.context.isEmpty {
            let ctxReport = LeanHygienePolicy(
                allowSorry: allowSorry,
                allowAdmit: allowAdmit,
                allowAxiom: true,
                allowNativeDecide: allowNativeDecide
            ).inspect(declaration.context, fileAxioms: [])
            hasSorry = hasSorry || ctxReport.hasSorry
            hasUnterminated = hasUnterminated || ctxReport.hasUnterminatedConstruct
            violations.append(contentsOf: ctxReport.violations)
        }
        for rule in declaration.taintedRules.sorted() where !ruleAllowed(rule) {
            if rule == "sorry" { hasSorry = true }
            if !violations.contains(where: { $0.rule == rule }) {
                violations.append(LeanHygieneViolation(rule: rule, line: 0, token: "tainted_helper"))
            }
        }
        return LeanHygieneReport(violations: violations, hasSorry: hasSorry, hasUnterminatedConstruct: hasUnterminated)
    }

    private func ruleAllowed(_ rule: String) -> Bool {
        switch rule {
        case "sorry": allowSorry
        case "admit": allowAdmit
        case "axiom": allowAxiom
        case "native_decide": allowNativeDecide
        default: false
        }
    }

    private func scanTokens(in stripped: String, fileAxioms: Set<String>) -> (violations: [LeanHygieneViolation], hasSorry: Bool) {
        var violations: [LeanHygieneViolation] = []
        var hasSorry = false
        let scalars = Array(stripped.unicodeScalars)
        var line = 1
        var index = 0
        while index < scalars.count {
            let scalar = scalars[index]
            if scalar == "\n" { line += 1; index += 1; continue }
            guard LeanSourceLexer.isIdentChar(scalar) else { index += 1; continue }
            let start = index
            while index < scalars.count && LeanSourceLexer.isIdentChar(scalars[index]) { index += 1 }
            let token = String(String.UnicodeScalarView(scalars[start ..< index]))
            recordViolation(token: token, line: line, fileAxioms: fileAxioms, hasSorry: &hasSorry, into: &violations)
        }
        return (violations, hasSorry)
    }

    private func recordViolation(
        token: String, line: Int, fileAxioms: Set<String>,
        hasSorry: inout Bool, into violations: inout [LeanHygieneViolation]
    ) {
        switch token {
        case "sorry":
            hasSorry = true
            if !allowSorry { violations.append(LeanHygieneViolation(rule: "sorry", line: line, token: token)) }
        case "admit":
            if !allowAdmit { violations.append(LeanHygieneViolation(rule: "admit", line: line, token: token)) }
        case "axiom":
            if !allowAxiom { violations.append(LeanHygieneViolation(rule: "axiom", line: line, token: token)) }
        case "native_decide":
            if !allowNativeDecide { violations.append(LeanHygieneViolation(rule: "native_decide", line: line, token: token)) }
        default:
            if !allowAxiom && fileAxioms.contains(token) {
                violations.append(LeanHygieneViolation(rule: "axiom", line: line, token: token))
            }
        }
    }
}

public struct LeanProvenance: Sendable, Codable, Equatable {
    public var repoID: String
    public var repo: String
    public var relativePath: String
    public var commitSHA: String?

    public init(repoID: String, repo: String, relativePath: String, commitSHA: String? = nil) {
        self.repoID = repoID; self.repo = repo; self.relativePath = relativePath; self.commitSHA = commitSHA
    }

    enum CodingKeys: String, CodingKey {
        case repo, repoID = "repo_id", relativePath = "relative_path", commitSHA = "commit_sha"
    }
}

public struct LeanSplitRatios: Sendable, Codable, Equatable {
    public var train: Int
    public var val: Int
    public var test: Int

    public init(train: Int = 80, val: Int = 10, test: Int = 10) {
        self.train = train; self.val = val; self.test = test
    }

    public func validated() throws(LeanCorpusError) -> LeanSplitRatios {
        guard train >= 0, val >= 0, test >= 0 else {
            throw .invalidSplitRatios("ratios must be non-negative (got \(train)/\(val)/\(test))")
        }
        let (tv, o1) = train.addingReportingOverflow(val)
        let (total, o2) = tv.addingReportingOverflow(test)
        guard !o1, !o2, total > 0 else {
            throw .invalidSplitRatios("ratio sum must be positive and fit in Int (got \(train)/\(val)/\(test))")
        }
        return self
    }

    public func assignSplit(groupKey: String) throws(LeanCorpusError) -> LeanCorpusSplit {
        let valid = try validated()
        let bucket = Int(Self.fnv1a64(groupKey) % UInt64(valid.train + valid.val + valid.test))
        if bucket < valid.train { return .train }
        if bucket < valid.train + valid.val { return .val }
        return .test
    }

    public static func canonicalFamilyGroup(repo: String, relativePath: String, familyOverride: String? = nil) -> String {
        let normalizedRepo = repo.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let override = familyOverride?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !override.isEmpty {
            return "\(normalizedRepo)::\(override)"
        }
        let clean = relativePath.replacingOccurrences(of: "\\", with: "/").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let components = clean.split(separator: "/").filter { $0 != "." }.map(String.init)
        guard !components.isEmpty else { return "\(normalizedRepo)::root" }
        let fileName = components[components.count - 1]
        let stem = fileName.hasSuffix(".lean") ? String(fileName.dropLast(5)) : fileName
        let groupedNames: Set<String> = ["challenge", "solution", "main", "aux", "basic", "helper", "lemmas"]
        if components.count >= 2 && groupedNames.contains(stem) {
            return "\(normalizedRepo)::\(components.dropLast().joined(separator: "/"))"
        }
        return "\(normalizedRepo)::\((Array(components.dropLast()) + [stem]).joined(separator: "/"))"
    }

    private static func fnv1a64(_ text: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in text.utf8 { hash ^= UInt64(byte); hash &*= 1_099_511_628_211 }
        return hash
    }
}

public struct LeanTheoremDeclaration: Sendable, Codable, Equatable {
    public var kind: String
    public var name: String
    public var statement: String
    public var proof: String
    public var imports: [String]
    public var context: String
    public var hasSorry: Bool = false
    public var referencedAxioms: Set<String> = []
    public var taintedRules: Set<String> = []

    public init(kind: String, name: String, statement: String, proof: String, imports: [String] = [], context: String = "") {
        self.kind = kind; self.name = name; self.statement = statement; self.proof = proof
        self.imports = imports; self.context = context
    }
}

public struct LeanCorpusRecord: Sendable, Codable, Equatable {
    public var id: String
    public var track: LeanCorpusTrack
    public var split: LeanCorpusSplit
    public var kind: String
    public var name: String
    public var statement: String
    public var proof: String?
    public var rejectedProof: String?
    public var imports: [String]
    public var context: String
    public var prompt: String
    public var provenance: LeanProvenance
    public var spdxLicense: String
    public var problemFamilyGroup: String
    public var hasSorry: Bool
    public var comparatorPassed: Bool?

    enum CodingKeys: String, CodingKey {
        case id, track, split, kind, name, statement, proof, imports, context, prompt, provenance
        case rejectedProof = "rejected_proof", spdxLicense = "spdx_license"
        case problemFamilyGroup = "problem_family_group", hasSorry = "has_sorry", comparatorPassed = "comparator_passed"
    }

    public static func makePrompt(imports: [String], context: String, statement: String) -> String {
        var sections: [String] = []
        if !imports.isEmpty { sections.append(imports.joined(separator: "\n")) }
        if !context.isEmpty { sections.append(context) }
        sections.append(statement)
        return "Complete the Lean 4 proof for the following declaration without sorry, admit, axiom, or native_decide:\n\n\(sections.joined(separator: "\n\n"))"
    }
}

public enum LeanCorpusJSONL {
    public static func encode(_ records: [LeanCorpusRecord]) throws(LeanCorpusError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        var out = Data()
        for record in records {
            let line: Data
            do { line = try encoder.encode(record) } catch { throw .encodingFailure(error.localizedDescription) }
            out.append(line)
            out.append(0x0A)
        }
        return out
    }

    public static func decode(_ data: Data) throws -> [LeanCorpusRecord] {
        let decoder = JSONDecoder()
        var records: [LeanCorpusRecord] = []
        for rawLine in String(decoding: data, as: UTF8.self).split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if !trimmed.isEmpty { records.append(try decoder.decode(LeanCorpusRecord.self, from: Data(trimmed.utf8))) }
        }
        return records
    }
}
