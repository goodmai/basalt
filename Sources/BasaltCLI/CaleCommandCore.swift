import BasaltCore
import Darwin
import Foundation

public enum CaleCLIParseError: Error, Sendable, Equatable, Hashable, LocalizedError {
    case missingSubcommand(expected: [String])
    case unknownSubcommand(String)
    case unknownFlag(String)
    case unexpectedPositionalArgument(String)
    case missingOptionValue(String)
    case missingRequiredOption(String)
    case duplicateOption(String)
    case invalidOptionValue(flag: String, value: String, reason: String)
    case invalidPath(flag: String, reason: String)
    case pathOutsideAllowedRoots(flag: String, path: String)
    case symlinkNotPermitted(flag: String, path: String)

    public var errorDescription: String? {
        pathErrorDescription ?? argumentErrorDescription
    }

    private var pathErrorDescription: String? {
        switch self {
        case .invalidPath(let flag, let reason): "\(flag): invalid path (\(reason))"
        case .pathOutsideAllowedRoots(let flag, let path): "\(flag): path '\(path)' is outside allowed roots"
        case .symlinkNotPermitted(let flag, let path): "\(flag): symbolic link '\(path)' is not permitted"
        default: nil
        }
    }

    private var argumentErrorDescription: String {
        switch self {
        case .missingSubcommand(let expected): "Missing subcommand; expected one of: \(expected.joined(separator: ", "))"
        case .unknownSubcommand(let value): "Unknown subcommand '\(value)'"
        case .unknownFlag(let flag): "Unknown flag '\(flag)'"
        case .unexpectedPositionalArgument(let arg): "Unexpected positional argument '\(arg)'"
        case .missingOptionValue(let flag): "Missing value for option '\(flag)'"
        case .missingRequiredOption(let flag): "Missing required option '\(flag)'"
        case .duplicateOption(let flag): "Duplicate option '\(flag)'"
        case .invalidOptionValue(let flag, let value, let reason): "\(flag): invalid value '\(value)' (\(reason))"
        case .invalidPath, .pathOutsideAllowedRoots, .symlinkNotPermitted: "Invalid path argument"
        }
    }
}

public enum CaleCartridgeComposeOperation: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case add, subtract, average, ties, slerp, orthogonal
    case dareTies = "dare-ties"
}

public enum CaleCartridgesAction: Sendable, Equatable, Hashable {
    case list(repo: String?)
    case swap(alias: String, port: Int)
    case compose(lhs: String, rhs: String, operation: CaleCartridgeComposeOperation, outDir: String)
}

public enum CaleSurgeryCarveMode: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case specialist6B = "specialist_6b"
    case microJev0p5 = "micro_jev_0p5"
    case microJev0p1 = "micro_jev_0p1"
}

public struct CaleSurgeryCarveOptions: Sendable, Codable, Equatable, Hashable {
    public let specPath: String
    public let auditOnly: Bool
    public let mode: CaleSurgeryCarveMode
    public let outDir: String?

    enum CodingKeys: String, CodingKey {
        case specPath = "spec_path"
        case auditOnly = "audit_only"
        case mode
        case outDir = "out_dir"
    }

    public init(specPath: String, auditOnly: Bool = false, mode: CaleSurgeryCarveMode = .specialist6B, outDir: String? = nil) {
        self.specPath = specPath
        self.auditOnly = auditOnly
        self.mode = mode
        self.outDir = outDir
    }
}

public enum CaleCommandCore: Sendable {
    public static let defaultPort = 8080

    public static func defaultAllowedRoots() -> [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return [
            home.appending(path: ".basalt"),
            home.appending(path: ".cache/huggingface/hub"),
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath),
        ]
    }

    public static func parseCartridges(
        _ arguments: [String],
        allowedRoots: [URL] = defaultAllowedRoots(),
        requireExistingInputs: Bool = false
    ) throws(CaleCLIParseError) -> CaleCartridgesAction {
        guard let subcommand = arguments.first else { throw .missingSubcommand(expected: ["list", "swap", "compose"]) }
        if subcommand.hasPrefix("-") { throw .unknownFlag(subcommand) }
        let rest = Array(arguments.dropFirst())
        switch subcommand {
        case "list": return try parseList(rest, allowedRoots: allowedRoots, requireExisting: requireExistingInputs)
        case "swap": return try parseSwap(rest)
        case "compose": return try parseCompose(rest, allowedRoots: allowedRoots, requireExisting: requireExistingInputs)
        default: throw .unknownSubcommand(subcommand)
        }
    }

    public static func parseSurgery(
        _ arguments: [String],
        allowedRoots: [URL] = defaultAllowedRoots(),
        requireExistingInputs: Bool = false
    ) throws(CaleCLIParseError) -> CaleSurgeryCarveOptions {
        guard let subcommand = arguments.first else { throw .missingSubcommand(expected: ["carve"]) }
        if subcommand.hasPrefix("-") { throw .unknownFlag(subcommand) }
        guard subcommand == "carve" else { throw .unknownSubcommand(subcommand) }
        return try parseSurgeryCarve(Array(arguments.dropFirst()), allowedRoots: allowedRoots, requireExistingInputs: requireExistingInputs)
    }

    public static func parseSurgeryCarve(
        _ arguments: [String],
        allowedRoots: [URL] = defaultAllowedRoots(),
        requireExistingInputs: Bool = false
    ) throws(CaleCLIParseError) -> CaleSurgeryCarveOptions {
        let parsed = try parseOptions(arguments, valueFlags: ["--spec", "--mode", "--out-dir"], boolFlags: ["--audit-only"])
        guard let rawSpec = parsed.values["--spec"] else { throw .missingRequiredOption("--spec") }
        let specPath = try validatePath(rawSpec, flag: "--spec", kind: .regularFile, allowedRoots: allowedRoots, requireExisting: requireExistingInputs)
        let auditOnly = parsed.flags.contains("--audit-only")
        let mode = try parseCarveMode(parsed.values["--mode"])
        let outDir = try parseOptionalOutDir(parsed.values["--out-dir"], auditOnly: auditOnly, allowedRoots: allowedRoots)
        return CaleSurgeryCarveOptions(specPath: specPath, auditOnly: auditOnly, mode: mode, outDir: outDir)
    }
}

private extension CaleCommandCore {
    struct ParsedOptions {
        var values: [String: String] = [:]
        var flags: Set<String> = []
    }

    static func parseOptions(
        _ arguments: [String],
        valueFlags: Set<String>,
        boolFlags: Set<String>
    ) throws(CaleCLIParseError) -> ParsedOptions {
        var parsed = ParsedOptions()
        var index = 0
        while index < arguments.count {
            let token = arguments[index]
            guard token.hasPrefix("-") else { throw .unexpectedPositionalArgument(token) }
            guard token != "-", token != "--" else { throw .unknownFlag(token) }
            if let eqIndex = token.firstIndex(of: "=") {
                try consumeInlineOption(token: token, eqIndex: eqIndex, valueFlags: valueFlags, boolFlags: boolFlags, into: &parsed)
                index += 1
            } else if boolFlags.contains(token) {
                guard parsed.flags.insert(token).inserted else { throw .duplicateOption(token) }
                index += 1
            } else if valueFlags.contains(token) {
                try consumeNextValue(arguments: arguments, index: &index, flag: token, into: &parsed)
            } else {
                throw .unknownFlag(token)
            }
        }
        return parsed
    }

    static func consumeNextValue(arguments: [String], index: inout Int, flag: String, into parsed: inout ParsedOptions) throws(CaleCLIParseError) {
        guard parsed.values[flag] == nil else { throw .duplicateOption(flag) }
        guard index + 1 < arguments.count else { throw .missingOptionValue(flag) }
        let value = arguments[index + 1]
        guard !value.isEmpty, !value.hasPrefix("--") else { throw .missingOptionValue(flag) }
        parsed.values[flag] = value
        index += 2
    }

    static func consumeInlineOption(
        token: String, eqIndex: String.Index, valueFlags: Set<String>, boolFlags: Set<String>, into parsed: inout ParsedOptions
    ) throws(CaleCLIParseError) {
        let flag = String(token[..<eqIndex])
        let value = String(token[token.index(after: eqIndex)...])
        if boolFlags.contains(flag) { throw .unknownFlag(token) }
        guard valueFlags.contains(flag) else { throw .unknownFlag(flag) }
        guard parsed.values[flag] == nil else { throw .duplicateOption(flag) }
        guard !value.isEmpty else { throw .missingOptionValue(flag) }
        parsed.values[flag] = value
    }

    static func parseList(_ arguments: [String], allowedRoots: [URL], requireExisting: Bool) throws(CaleCLIParseError) -> CaleCartridgesAction {
        let parsed = try parseOptions(arguments, valueFlags: ["--repo"], boolFlags: [])
        guard let rawRepo = parsed.values["--repo"] else { return .list(repo: nil) }
        return .list(repo: try validateRepo(rawRepo, allowedRoots: allowedRoots, requireExisting: requireExisting))
    }

    static func parseSwap(_ arguments: [String]) throws(CaleCLIParseError) -> CaleCartridgesAction {
        let parsed = try parseOptions(arguments, valueFlags: ["--alias", "--port"], boolFlags: [])
        guard let rawAlias = parsed.values["--alias"] else { throw .missingRequiredOption("--alias") }
        let alias = try validateAlias(rawAlias)
        let port = try parseOptionalPort(parsed.values["--port"])
        return .swap(alias: alias, port: port)
    }

    static func parseCompose(_ arguments: [String], allowedRoots: [URL], requireExisting: Bool) throws(CaleCLIParseError) -> CaleCartridgesAction {
        let parsed = try parseOptions(arguments, valueFlags: ["--lhs", "--rhs", "--operation", "--out-dir"], boolFlags: [])
        guard let rawLHS = parsed.values["--lhs"] else { throw .missingRequiredOption("--lhs") }
        guard let rawRHS = parsed.values["--rhs"] else { throw .missingRequiredOption("--rhs") }
        guard let rawOp = parsed.values["--operation"] else { throw .missingRequiredOption("--operation") }
        guard let rawOutDir = parsed.values["--out-dir"] else { throw .missingRequiredOption("--out-dir") }
        guard let operation = CaleCartridgeComposeOperation(rawValue: rawOp) else {
            let allowed = CaleCartridgeComposeOperation.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidOptionValue(flag: "--operation", value: rawOp, reason: "expected one of: \(allowed)")
        }
        let lhs = try validatePath(rawLHS, flag: "--lhs", kind: .fileOrDirectory, allowedRoots: allowedRoots, requireExisting: requireExisting)
        let rhs = try validatePath(rawRHS, flag: "--rhs", kind: .fileOrDirectory, allowedRoots: allowedRoots, requireExisting: requireExisting)
        let outDir = try validatePath(rawOutDir, flag: "--out-dir", kind: .directory, allowedRoots: allowedRoots, requireExisting: false)
        return .compose(lhs: lhs, rhs: rhs, operation: operation, outDir: outDir)
    }

    static func parseCarveMode(_ rawMode: String?) throws(CaleCLIParseError) -> CaleSurgeryCarveMode {
        guard let rawMode else { return .specialist6B }
        guard let parsedMode = CaleSurgeryCarveMode(rawValue: rawMode) else {
            let allowed = CaleSurgeryCarveMode.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidOptionValue(flag: "--mode", value: rawMode, reason: "expected one of: \(allowed)")
        }
        return parsedMode
    }

    static func parseOptionalOutDir(_ rawOutDir: String?, auditOnly: Bool, allowedRoots: [URL]) throws(CaleCLIParseError) -> String? {
        if let rawOutDir {
            return try validatePath(rawOutDir, flag: "--out-dir", kind: .directory, allowedRoots: allowedRoots, requireExisting: false)
        }
        guard auditOnly else { throw .missingRequiredOption("--out-dir") }
        return nil
    }
}

private extension CaleCommandCore {
    enum ExpectedPathKind {
        case regularFile, directory, fileOrDirectory
    }

    struct MatchedRoot {
        let rootCanonical: String
        let relativeComponents: [String]
        let canonicalRoots: [String]
    }

    static func isSafeIdentifierScalar(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x30 ... 0x39, 0x41 ... 0x5A, 0x61 ... 0x7A, 0x2D, 0x2E, 0x5F: true
        default: false
        }
    }

    static func validateAlias(_ raw: String) throws(CaleCLIParseError) -> String {
        guard !raw.isEmpty, raw.count <= 128, !raw.hasPrefix("-"), !raw.hasPrefix("."), !raw.contains(".."),
              raw.unicodeScalars.allSatisfy(isSafeIdentifierScalar)
        else {
            throw .invalidOptionValue(flag: "--alias", value: raw, reason: "must be 1...128 safe ASCII characters")
        }
        return raw
    }

    static func parseOptionalPort(_ rawPort: String?) throws(CaleCLIParseError) -> Int {
        guard let raw = rawPort else { return defaultPort }
        guard !raw.isEmpty, raw.unicodeScalars.allSatisfy({ $0.value >= 0x30 && $0.value <= 0x39 }),
              let port = Int(raw), (1 ... 65_535).contains(port)
        else {
            throw .invalidOptionValue(flag: "--port", value: raw, reason: "must be an integer in 1...65535")
        }
        return port
    }

    static func validateRepo(_ raw: String, allowedRoots: [URL], requireExisting: Bool) throws(CaleCLIParseError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else { throw .invalidPath(flag: "--repo", reason: "path must not be empty") }
        if isSafeHFRepoIdentifier(trimmed) { return trimmed }
        return try validatePath(trimmed, flag: "--repo", kind: .directory, allowedRoots: allowedRoots, requireExisting: requireExisting)
    }

    static func isSafeHFRepoIdentifier(_ raw: String) -> Bool {
        guard !raw.hasPrefix("/"), !raw.hasPrefix("."), !raw.hasPrefix("~"), !raw.contains("\\") else { return false }
        let parts = raw.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        return parts.allSatisfy { segment in
            !segment.isEmpty && segment != "." && segment != ".." && segment.unicodeScalars.allSatisfy(isSafeIdentifierScalar)
        }
    }

    static func validatePath(
        _ raw: String, flag: String, kind: ExpectedPathKind, allowedRoots: [URL], requireExisting: Bool
    ) throws(CaleCLIParseError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\\"),
              !trimmed.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F })
        else { throw .invalidPath(flag: flag, reason: "path is empty or contains invalid characters") }
        if trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") {
            throw .invalidPath(flag: flag, reason: "path traversal '..' is not permitted")
        }
        guard !allowedRoots.isEmpty else { throw .pathOutsideAllowedRoots(flag: flag, path: trimmed) }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0"),
              !expanded.split(separator: "/", omittingEmptySubsequences: false).contains("..")
        else { throw .invalidPath(flag: flag, reason: "expanded path is invalid") }
        let standardized = URL(fileURLWithPath: expanded).standardizedFileURL.path
        guard let matched = matchAllowedRoot(standardized: standardized, allowedRoots: allowedRoots) else {
            throw .pathOutsideAllowedRoots(flag: flag, path: trimmed)
        }
        let exists = try walkExistingComponents(
            rootCanonical: matched.rootCanonical, components: matched.relativeComponents, flag: flag, raw: trimmed
        )
        let finalPath = joinPath(root: matched.rootCanonical, components: matched.relativeComponents)
        guard VerifyPathPolicy.isContained(finalPath, under: matched.canonicalRoots) else {
            throw .pathOutsideAllowedRoots(flag: flag, path: trimmed)
        }
        if exists {
            try verifyOpenedDescriptor(path: finalPath, flag: flag, raw: trimmed, kind: kind)
        } else if requireExisting {
            throw .invalidPath(flag: flag, reason: "path does not exist")
        }
        return finalPath
    }
}

private extension CaleCommandCore {
    static func canonicalPath(_ path: String) -> String {
        HubPathContainment.canonicalPath(path)
            ?? URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.path
    }

    static func joinPath(root: String, components: [String]) -> String {
        guard !components.isEmpty else { return root }
        let suffix = components.joined(separator: "/")
        return root == "/" ? "/\(suffix)" : "\(root)/\(suffix)"
    }

    static func matchAllowedRoot(standardized: String, allowedRoots: [URL]) -> MatchedRoot? {
        let canonicalRoots = allowedRoots.map { canonicalPath($0.standardizedFileURL.path) }
        for (index, root) in allowedRoots.enumerated() {
            let rootCan = canonicalRoots[index]
            for candidate in [root.standardizedFileURL.path, rootCan] {
                if standardized == candidate {
                    return MatchedRoot(rootCanonical: rootCan, relativeComponents: [], canonicalRoots: canonicalRoots)
                }
                let prefix = candidate.hasSuffix("/") ? candidate : candidate + "/"
                if standardized.hasPrefix(prefix) {
                    let parts = standardized.dropFirst(prefix.count).split(separator: "/").map(String.init)
                    return parts.contains("..") ? nil : MatchedRoot(rootCanonical: rootCan, relativeComponents: parts, canonicalRoots: canonicalRoots)
                }
            }
        }
        return matchCanonicalPrefix(standardized: standardized, canonicalRoots: canonicalRoots)
    }

    static func matchCanonicalPrefix(standardized: String, canonicalRoots: [String]) -> MatchedRoot? {
        let canonicalSet = Set(canonicalRoots)
        let parts = standardized.split(separator: "/").map(String.init)
        guard !parts.contains("..") else { return nil }
        for prefixCount in 0 ... parts.count {
            let prefixPath = prefixCount == 0 ? "/" : "/" + parts.prefix(prefixCount).joined(separator: "/")
            let resolvedPrefix = canonicalPath(prefixPath)
            if canonicalSet.contains(resolvedPrefix) {
                return MatchedRoot(
                    rootCanonical: resolvedPrefix, relativeComponents: Array(parts.dropFirst(prefixCount)), canonicalRoots: canonicalRoots
                )
            }
        }
        return nil
    }

    static func walkExistingComponents(rootCanonical: String, components: [String], flag: String, raw: String) throws(CaleCLIParseError) -> Bool {
        var rootStat = Darwin.stat()
        guard Darwin.lstat(rootCanonical, &rootStat) == 0 else { return false }
        var cursor = rootCanonical
        for (index, component) in components.enumerated() {
            cursor = cursor == "/" ? "/\(component)" : "\(cursor)/\(component)"
            var st = Darwin.stat()
            if Darwin.lstat(cursor, &st) == 0 {
                let mode = st.st_mode & S_IFMT
                if mode == S_IFLNK { throw .symlinkNotPermitted(flag: flag, path: raw) }
                if index < components.count - 1 && mode != S_IFDIR {
                    throw .invalidPath(flag: flag, reason: "intermediate path component is not a directory")
                }
            } else if errno == ENOENT {
                return false
            } else {
                throw .invalidPath(flag: flag, reason: String(cString: strerror(errno)))
            }
        }
        return true
    }

    static func verifyOpenedDescriptor(path: String, flag: String, raw: String, kind: ExpectedPathKind) throws(CaleCLIParseError) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            if code == ELOOP { throw .symlinkNotPermitted(flag: flag, path: raw) }
            throw .invalidPath(flag: flag, reason: String(cString: strerror(code)))
        }
        defer { _ = Darwin.close(fd) }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0 else { throw .invalidPath(flag: flag, reason: "cannot stat path") }
        let fileType = st.st_mode & S_IFMT
        switch kind {
        case .regularFile:
            guard fileType == S_IFREG else { throw .invalidPath(flag: flag, reason: "path must be a regular file") }
        case .directory:
            guard fileType == S_IFDIR else { throw .invalidPath(flag: flag, reason: "path must be a directory") }
        case .fileOrDirectory:
            guard fileType == S_IFREG || fileType == S_IFDIR else {
                throw .invalidPath(flag: flag, reason: "path must be a regular file or directory")
            }
        }
    }
}
