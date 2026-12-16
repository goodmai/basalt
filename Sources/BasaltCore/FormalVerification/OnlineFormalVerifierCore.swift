import Foundation

public enum FormalVerificationTier: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case tier0FastGate = "tier0_fast_gate"
    case tier1SMTBMC = "tier1_smt_bmc"
    case tier2DeepKernel = "tier2_deep_kernel"

    public var recommendedTimeoutSeconds: Double {
        switch self {
        case .tier0FastGate: 15.0
        case .tier1SMTBMC: 45.0
        case .tier2DeepKernel: 90.0
        }
    }
}

public enum FormalCommentSyntax: String, Sendable, Equatable {
    case cLike, rustLike, scalaLike, lean, coq, haskellDaml
}

public enum FormalVerifierBackend: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case rustcClippy = "rustc_clippy"
    case verus, kani, lean4, stainless, coq, quint, foundry, daml

    public var defaultTier: FormalVerificationTier {
        switch self {
        case .rustcClippy: .tier0FastGate
        case .verus, .kani, .stainless, .quint, .foundry: .tier1SMTBMC
        case .lean4, .coq, .daml: .tier2DeepKernel
        }
    }

    public var executableCandidates: [String] {
        switch self {
        case .rustcClippy: ["rustc"]
        case .verus: ["verus"]
        case .kani: ["cargo-kani", "kani"]
        case .lean4: ["lean"]
        case .stainless: ["stainless"]
        case .coq: ["coqc"]
        case .quint: ["quint"]
        case .foundry: ["forge"]
        case .daml: ["daml"]
        }
    }

    public var defaultEntryFileName: String {
        switch self {
        case .rustcClippy, .verus, .kani: "main.rs"
        case .lean4: "Main.lean"
        case .stainless: "Main.scala"
        case .coq: "Main.v"
        case .quint: "main.qnt"
        case .foundry: "Contract.sol"
        case .daml: "Main.daml"
        }
    }

    public var commentSyntax: FormalCommentSyntax {
        switch self {
        case .rustcClippy, .verus, .kani: .rustLike
        case .stainless: .scalaLike
        case .quint, .foundry: .cLike
        case .lean4: .lean
        case .coq: .coq
        case .daml: .haskellDaml
        }
    }

    public func invocationArguments(
        entryFile: String,
        outputDir: String,
        allowUnsafeCode: Bool,
        extraArguments: [String]
    ) -> [String] {
        let base: [String] = switch self {
        case .rustcClippy:
            ["--crate-type", "lib", "--emit=metadata", allowUnsafeCode ? "-W" : "-F", "unsafe-code", "-D", "warnings", "-o", "\(outputDir)/lib.rmeta", entryFile]
        case .verus, .kani, .lean4, .stainless: [entryFile]
        case .coq: ["-Q", outputDir, "Verify", entryFile]
        case .quint: ["verify", entryFile]
        case .foundry: ["test", "--root", outputDir]
        case .daml: ["build"]
        }
        return base + extraArguments
    }
}

public enum FormalVerificationLimits {
    public static let maxSourceBytes = 512 * 1024
    public static let maxAdditionalFiles = 64
    public static let maxTotalBytes = 2 * 1024 * 1024
    public static let timeoutRange: ClosedRange<Double> = 0.25 ... 300.0
    public static let outputBytesRange: ClosedRange<Int> = 1024 ... 1_048_576
    public static let maxExtraArguments = 32
    public static let maxExtraArgumentLength = 256
    public static let maxCounterexamples = 16
    public static let maxTraceLines = 32
}

public struct CheatGuardViolation: Error, Sendable, Codable, Equatable {
    public let rule: String
    public let line: Int
    public let excerpt: String
    public init(rule: String, line: Int, excerpt: String) {
        self.rule = rule; self.line = line; self.excerpt = excerpt
    }
}

public enum FormalVerificationError: Error, Sendable, Equatable, LocalizedError {
    case invalidRequest(String)
    case cheatGuardRejected([CheatGuardViolation])
    case sandboxViolation(String)
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let detail): "Invalid verification request: \(detail)"
        case .cheatGuardRejected(let hits): "Cheat guard rejected \(hits.count) violation(s): \(hits.map(\.rule).joined(separator: ", "))"
        case .sandboxViolation(let detail): "Sandbox violation: \(detail)"
        case .ioFailure(let detail): "Verification I/O failure: \(detail)"
        }
    }
}

public struct VerificationExecutionOptions: Sendable, Codable, Equatable {
    public var entryFileName: String?
    public var contractName: String?
    public var timeoutSeconds: Double?
    public var maxOutputBytes: Int
    public var allowUnsafeCode: Bool
    public var extraArguments: [String]

    public init(entryFileName: String? = nil, contractName: String? = nil, timeoutSeconds: Double? = nil,
                maxOutputBytes: Int = 131_072, allowUnsafeCode: Bool = false, extraArguments: [String] = []) {
        self.entryFileName = entryFileName; self.contractName = contractName; self.timeoutSeconds = timeoutSeconds
        self.maxOutputBytes = maxOutputBytes; self.allowUnsafeCode = allowUnsafeCode; self.extraArguments = extraArguments
    }
}

public struct VerificationRequest: Sendable, Codable, Equatable {
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let source: String
    public let additionalFiles: [String: String]
    public let options: VerificationExecutionOptions

    public init(backend: FormalVerifierBackend, tier: FormalVerificationTier? = nil, source: String,
                additionalFiles: [String: String] = [:], options: VerificationExecutionOptions = VerificationExecutionOptions()) {
        let resolvedTier = tier ?? backend.defaultTier
        var normalizedOptions = options
        if normalizedOptions.timeoutSeconds == nil { normalizedOptions.timeoutSeconds = resolvedTier.recommendedTimeoutSeconds }
        self.backend = backend; self.tier = resolvedTier; self.source = source
        self.additionalFiles = additionalFiles; self.options = normalizedOptions
    }

    public var entryFileName: String? { options.entryFileName }
    public var contractName: String? { options.contractName }
    public var timeoutSeconds: Double { options.timeoutSeconds ?? tier.recommendedTimeoutSeconds }
    public var maxOutputBytes: Int { options.maxOutputBytes }
    public var allowUnsafeCode: Bool { options.allowUnsafeCode }
    public var extraArguments: [String] { options.extraArguments }
    public var resolvedEntryFileName: String { options.entryFileName ?? backend.defaultEntryFileName }

    public func validated() throws(FormalVerificationError) -> VerificationRequest {
        guard !source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequest("source must not be empty")
        }
        guard source.utf8.count <= FormalVerificationLimits.maxSourceBytes else {
            throw .invalidRequest("source exceeds \(FormalVerificationLimits.maxSourceBytes) bytes")
        }
        let entry = resolvedEntryFileName
        guard SessionSecureFileIO.isSafeRelativePath(entry),
              !entry.split(separator: "/").contains(where: { $0.hasPrefix("-") }),
              !entry.hasPrefix(".basalt_") else {
            throw .invalidRequest("invalid entryFileName '\(entry)'")
        }
        guard additionalFiles.count <= FormalVerificationLimits.maxAdditionalFiles else {
            throw .invalidRequest("additionalFiles exceeds \(FormalVerificationLimits.maxAdditionalFiles) entries")
        }
        var totalBytes = source.utf8.count
        for (path, content) in additionalFiles {
            guard SessionSecureFileIO.isSafeRelativePath(path),
                  !path.split(separator: "/").contains(where: { $0.hasPrefix("-") }),
                  !path.hasPrefix(".basalt_"),
                  path != entry else {
                throw .invalidRequest("invalid or conflicting additionalFiles path '\(path)'")
            }
            totalBytes += content.utf8.count
            guard totalBytes <= FormalVerificationLimits.maxTotalBytes else {
                throw .invalidRequest("total source payload exceeds \(FormalVerificationLimits.maxTotalBytes) bytes")
            }
        }
        guard timeoutSeconds.isFinite, FormalVerificationLimits.timeoutRange.contains(timeoutSeconds) else {
            throw .invalidRequest("timeoutSeconds must be in \(FormalVerificationLimits.timeoutRange)")
        }
        guard FormalVerificationLimits.outputBytesRange.contains(maxOutputBytes) else {
            throw .invalidRequest("maxOutputBytes must be in \(FormalVerificationLimits.outputBytesRange)")
        }
        try validateExtraArguments()
        return self
    }

    private func validateExtraArguments() throws(FormalVerificationError) {
        guard extraArguments.count <= FormalVerificationLimits.maxExtraArguments else {
            throw .invalidRequest("extraArguments exceeds \(FormalVerificationLimits.maxExtraArguments) items")
        }
        for arg in extraArguments {
            guard Self.isAllowlistedExtraArgument(arg) else {
                throw .invalidRequest("unsafe extra argument '\(arg)'")
            }
        }
    }

    private static func isAllowlistedExtraArgument(_ arg: String) -> Bool {
        guard !arg.isEmpty, arg.count <= FormalVerificationLimits.maxExtraArgumentLength,
              !arg.contains("\0"), !arg.contains("\n"), !arg.contains("\r") else {
            return false
        }
        let exact: Set<String> = [
            "--no-color", "--verbose", "--quiet", "--edition", "2021", "2024",
            "--color=never", "--error-format=short", "--error-format=json", "--error-format=human",
        ]
        if exact.contains(arg) { return true }
        for prefix in ["--edition=", "--json=", "-W", "-D"] where arg.hasPrefix(prefix) {
            let suffix = arg.dropFirst(prefix.count)
            return !suffix.isEmpty && suffix.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
        }
        return false
    }
}

public struct VerificationProcessOutput: Sendable, Codable, Equatable {
    public let stdout: String
    public let stderr: String
    public let truncated: Bool
    public init(stdout: String = "", stderr: String = "", truncated: Bool = false) {
        self.stdout = stdout; self.stderr = stderr; self.truncated = truncated
    }
}

public struct VerificationReportDetails: Sendable, Codable, Equatable {
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let durationMs: Int
    public let exitCode: Int32?
    public let output: VerificationProcessOutput

    public var stdout: String { output.stdout }
    public var stderr: String { output.stderr }
    public var truncated: Bool { output.truncated }

    public init(backend: FormalVerifierBackend, tier: FormalVerificationTier, durationMs: Int,
                exitCode: Int32? = nil, output: VerificationProcessOutput = VerificationProcessOutput()) {
        self.backend = backend; self.tier = tier; self.durationMs = max(0, durationMs)
        self.exitCode = exitCode; self.output = output
    }
}

public struct VerificationCounterexample: Sendable, Codable, Equatable {
    public let location: String?
    public let property: String?
    public let trace: [String]
    public let summary: String
    public init(location: String? = nil, property: String? = nil, trace: [String] = [], summary: String) {
        self.location = location; self.property = property; self.trace = trace; self.summary = summary
    }
}

public struct CounterexampleReport: Sendable, Codable, Equatable {
    public let details: VerificationReportDetails
    public let counterexamples: [VerificationCounterexample]
    public let reason: String
    public init(details: VerificationReportDetails, counterexamples: [VerificationCounterexample], reason: String) {
        self.details = details; self.counterexamples = counterexamples; self.reason = reason
    }
}

public struct VerificationDiagnostic: Sendable, Codable, Equatable {
    public let details: VerificationReportDetails
    public let message: String
    public let cheatViolations: [CheatGuardViolation]
    public init(details: VerificationReportDetails, message: String, cheatViolations: [CheatGuardViolation] = []) {
        self.details = details; self.message = message; self.cheatViolations = cheatViolations
    }
}

public enum VerificationResult: Sendable, Codable, Equatable {
    case verified(VerificationReportDetails)
    case counterexample(CounterexampleReport)
    case compileError(VerificationDiagnostic)
    case timeout(VerificationDiagnostic)
    case unavailable(VerificationDiagnostic)

    public var isVerified: Bool {
        if case .verified = self { return true }
        return false
    }

    public var statusLabel: String {
        switch self {
        case .verified: "verified"
        case .counterexample: "counterexample"
        case .compileError: "compile_error"
        case .timeout: "timeout"
        case .unavailable: "unavailable"
        }
    }

    public var details: VerificationReportDetails {
        switch self {
        case .verified(let d): d
        case .counterexample(let r): r.details
        case .compileError(let d), .timeout(let d), .unavailable(let d): d.details
        }
    }

    public var summaryMessage: String {
        switch self {
        case .verified(let d): "Verified via \(d.backend.rawValue) (\(d.tier.rawValue)) in \(d.durationMs) ms"
        case .counterexample(let r): r.reason
        case .compileError(let d), .timeout(let d), .unavailable(let d): d.message
        }
    }
}

private struct CheatGuardLexer {
    let chars: [Unicode.Scalar]
    let syntax: FormalCommentSyntax
    var index = 0
    var line = 1
    var output = ""
    var unterminatedStartLine: Int?
    var blockDepth = 0

    init(source: String, syntax: FormalCommentSyntax) {
        self.chars = Array(source.unicodeScalars)
        self.syntax = syntax
        self.output.reserveCapacity(self.chars.count)
    }

    mutating func strip() -> (stripped: String, unterminatedLine: Int?) {
        while index < chars.count {
            if blockDepth > 0 { consumeBlockComment(); continue }
            if tryConsumeLineComment() || tryConsumeBlockCommentStart() || tryConsumeStringLiteral() {
                if unterminatedStartLine != nil, blockDepth == 0 { return (output, unterminatedStartLine) }
                continue
            }
            let c = chars[index]
            if c == "\n" { line += 1; output.append("\n") } else { output.unicodeScalars.append(c) }
            index += 1
        }
        return (output, blockDepth > 0 ? (unterminatedStartLine ?? line) : nil)
    }

    private func at(_ token: String) -> Bool { chars[index...].starts(with: token.unicodeScalars) }

    private mutating func emitSpaceOrNewline(_ c: Unicode.Scalar) {
        if c == "\n" { line += 1; output.append("\n") } else { output.append(" ") }
    }

    private mutating func tryConsumeLineComment() -> Bool {
        let marker = switch syntax {
        case .cLike, .rustLike, .scalaLike: "//"
        case .lean, .haskellDaml: "--"
        case .coq: ""
        }
        guard !marker.isEmpty, at(marker) else { return false }
        while index < chars.count, chars[index] != "\n" { output.append(" "); index += 1 }
        return true
    }

    private func blockMarkers() -> (open: String, close: String) {
        switch syntax {
        case .cLike, .rustLike, .scalaLike: ("/*", "*/")
        case .lean: ("/-", "-/")
        case .coq: ("(*", "*)")
        case .haskellDaml: ("{-", "-}")
        }
    }

    private mutating func tryConsumeBlockCommentStart() -> Bool {
        let (open, _) = blockMarkers()
        guard at(open) else { return false }
        unterminatedStartLine = line; blockDepth = 1
        output.append("  "); index += open.unicodeScalars.count
        return true
    }

    private mutating func consumeBlockComment() {
        let (open, close) = blockMarkers()
        if at(open), syntax != .cLike {
            blockDepth += 1; output.append("  "); index += open.unicodeScalars.count
        } else if at(close) {
            blockDepth -= 1
            if blockDepth == 0 { unterminatedStartLine = nil }
            output.append("  "); index += close.unicodeScalars.count
        } else {
            emitSpaceOrNewline(chars[index]); index += 1
        }
    }

    private mutating func tryConsumeStringLiteral() -> Bool {
        if syntax == .rustLike, tryConsumeRustRawString() { return true }
        if syntax == .scalaLike, at("\"\"\"") { return consumeDelimitedString("\"\"\"") }
        if chars[index] == "'", tryConsumeCharLiteral() { return true }
        guard chars[index] == "\"" else { return false }
        return syntax == .coq ? consumeCoqString() : consumeStandardString()
    }

    private mutating func tryConsumeRustRawString() -> Bool {
        let prevIsIdent = index > 0 && (CharacterSet.alphanumerics.contains(chars[index - 1]) || chars[index - 1] == "_")
        guard !prevIsIdent else { return false }
        let prefixLen: Int
        if chars[index] == "r" {
            prefixLen = 1
        } else if (chars[index] == "b" || chars[index] == "c"), index + 1 < chars.count, chars[index + 1] == "r" {
            prefixLen = 2
        } else {
            return false
        }
        var hashes = 0
        while index + prefixLen + hashes < chars.count, chars[index + prefixLen + hashes] == "#" { hashes += 1 }
        let quoteIndex = index + prefixLen + hashes
        guard quoteIndex < chars.count, chars[quoteIndex] == "\"" else { return false }
        let startLine = line
        output.append(String(repeating: " ", count: prefixLen + 1 + hashes))
        index = quoteIndex + 1
        let closing = "\"" + String(repeating: "#", count: hashes)
        while index < chars.count {
            if at(closing) { output.append(String(repeating: " ", count: closing.count)); index += closing.unicodeScalars.count; return true }
            emitSpaceOrNewline(chars[index]); index += 1
        }
        unterminatedStartLine = startLine
        return true
    }

    private mutating func tryConsumeCharLiteral() -> Bool {
        guard syntax == .rustLike || syntax == .lean || syntax == .scalaLike, index + 2 < chars.count else { return false }
        if chars[index + 1] == "\\", chars[index + 2] != "\n" {
            var cursor = index + 3
            while cursor < chars.count, cursor - index <= 12, chars[cursor] != "\n" {
                if chars[cursor] == "'" {
                    output.append(String(repeating: " ", count: cursor - index + 1))
                    index = cursor + 1
                    return true
                }
                cursor += 1
            }
            return false
        }
        if chars[index + 1] != "\n", chars[index + 1] != "'", chars[index + 2] == "'" {
            output.append("   ")
            index += 3
            return true
        }
        return false
    }

    private mutating func consumeDelimitedString(_ delimiter: String) -> Bool {
        let startLine = line
        output.append(String(repeating: " ", count: delimiter.count))
        index += delimiter.unicodeScalars.count
        while index < chars.count {
            if at(delimiter) { output.append(String(repeating: " ", count: delimiter.count)); index += delimiter.unicodeScalars.count; return true }
            emitSpaceOrNewline(chars[index]); index += 1
        }
        unterminatedStartLine = startLine
        return true
    }

    private mutating func consumeCoqString() -> Bool {
        let startLine = line
        output.append(" "); index += 1
        while index < chars.count {
            if at("\"\"") { output.append("  "); index += 2; continue }
            if chars[index] == "\"" { output.append(" "); index += 1; return true }
            emitSpaceOrNewline(chars[index]); index += 1
        }
        unterminatedStartLine = startLine
        return true
    }

    private mutating func consumeStandardString() -> Bool {
        let startLine = line
        output.append(" "); index += 1
        while index < chars.count {
            let c = chars[index]
            if c == "\\" {
                output.append(" "); index += 1
                if index < chars.count { emitSpaceOrNewline(chars[index]); index += 1 }
                continue
            }
            if c == "\"" { output.append(" "); index += 1; return true }
            emitSpaceOrNewline(c); index += 1
        }
        unterminatedStartLine = startLine
        return true
    }
}

public enum FormalProofCheatGuard {
    private static let patterns: [(rule: String, requiresStrictUnsafe: Bool, regex: NSRegularExpression)] = [
        ("sorry", false, #"(?<![A-Za-z0-9_])sorry(?![A-Za-z0-9_])"#),
        ("admit", false, #"(?<![A-Za-z0-9_])(?:admit|Admitted)(?![A-Za-z0-9_])"#),
        ("axiom", false, #"(?i)(?<![A-Za-z0-9_])axiom(?:\s+|(?![A-Za-z0-9_]))"#),
        ("allow_unsafe_code", false, #"#\s*!?\s*\[\s*(?:allow\s*\(\s*(?:unsafe_code|warnings)\s*\)|(?:unsafe\s*\(\s*)?no_mangle\b)"#),
        ("external_body", false, #"#\s*!?\s*\[\s*verifier\s*::\s*external_body\b"#),
        ("assume_false", false, #"(?i)(?<![A-Za-z0-9_])assume\s*\(\s*false\s*\)"#),
        ("unsafe", true, #"(?<![A-Za-z0-9_])unsafe(?![A-Za-z0-9_])"#),
    ].compactMap { item in
        (try? NSRegularExpression(pattern: item.2)).map { (item.0, item.1, $0) }
    }

    public static func inspect(source: String, backend: FormalVerifierBackend, allowUnsafeCode: Bool = false) -> [CheatGuardViolation] {
        var lexer = CheatGuardLexer(source: source, syntax: backend.commentSyntax)
        let (stripped, unterminatedLine) = lexer.strip()
        if let unterminatedLine {
            return [CheatGuardViolation(rule: "unterminated_lexical_construct", line: unterminatedLine, excerpt: "Unterminated comment or string literal (fail-closed)")]
        }
        var violations: [CheatGuardViolation] = []
        let fullRange = NSRange(stripped.startIndex ..< stripped.endIndex, in: stripped)
        for entry in patterns where !(entry.requiresStrictUnsafe && allowUnsafeCode) {
            for match in entry.regex.matches(in: stripped, range: fullRange) {
                guard let swiftRange = Range(match.range, in: stripped) else { continue }
                let prefix = stripped[..<swiftRange.lowerBound]
                let lineNum = 1 + prefix.reduce(into: 0) { count, ch in if ch == "\n" { count += 1 } }
                let excerpt = String(stripped[swiftRange]).split(whereSeparator: \.isNewline).joined(separator: " ").prefix(160)
                violations.append(CheatGuardViolation(rule: entry.rule, line: lineNum, excerpt: String(excerpt)))
            }
        }
        return violations.sorted { ($0.line, $0.rule) < ($1.line, $1.rule) }
    }

    public static func inspectFiles(_ files: [String: String], backend: FormalVerifierBackend, allowUnsafeCode: Bool = false) -> [CheatGuardViolation] {
        var all: [CheatGuardViolation] = []
        for path in files.keys.sorted() {
            guard let content = files[path] else { continue }
            for hit in inspect(source: content, backend: backend, allowUnsafeCode: allowUnsafeCode) {
                all.append(CheatGuardViolation(rule: hit.rule, line: hit.line, excerpt: "\(path): \(hit.excerpt)"))
            }
        }
        return all
    }
}
