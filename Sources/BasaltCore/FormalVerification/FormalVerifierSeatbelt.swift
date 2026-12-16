import Foundation

public enum FormalCounterexampleExtractor {
    private static let failureMarkers = [
        "VERIFICATION:- FAILED", "Failed Checks:", "Counter-example:", "Counterexample:",
        "unsolved goals", "postcondition not satisfied", "precondition not satisfied",
        "assertion failed", "[violation]", "Invariant", "[FAIL", "falsified", "verification failed",
    ]

    public static func extract(backend: FormalVerifierBackend, stdout: String, stderr: String) -> [VerificationCounterexample] {
        let combined = [stdout, stderr].filter { !$0.isEmpty }.joined(separator: "\n")
        let lines = combined.split(whereSeparator: \.isNewline).map(String.init)
        var results: [VerificationCounterexample] = []
        var i = 0
        while i < lines.count, results.count < FormalVerificationLimits.maxCounterexamples {
            let line = lines[i]
            if isTriggerLine(line, backend: backend) {
                let traceEnd = min(lines.count, i + 7)
                let slice = lines[i ..< traceEnd].map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                results.append(VerificationCounterexample(
                    location: extractLocation(from: lines, around: i),
                    property: extractProperty(from: line),
                    trace: Array(slice.prefix(FormalVerificationLimits.maxTraceLines)),
                    summary: String(line.trimmingCharacters(in: .whitespaces).prefix(200))
                ))
                i = traceEnd
            } else {
                i += 1
            }
        }
        return results
    }

    private static func isTriggerLine(_ line: String, backend: FormalVerifierBackend) -> Bool {
        if failureMarkers.contains(where: { line.range(of: $0, options: .caseInsensitive) != nil }) {
            if line.range(of: "Invariant", options: .caseInsensitive) != nil {
                return line.range(of: "violated", options: .caseInsensitive) != nil || line.range(of: "failed", options: .caseInsensitive) != nil
            }
            return true
        }
        switch backend {
        case .quint: return line.contains("State 0:")
        case .lean4: return line.contains("⊢")
        case .stainless: return line.contains("=>") && line.range(of: "Invalid", options: .caseInsensitive) != nil
        default: return false
        }
    }

    private static func extractLocation(from lines: [String], around index: Int) -> String? {
        for j in max(0, index - 2) ... index {
            let trimmed = lines[j].trimmingCharacters(in: .whitespaces)
            if [".rs:", ".lean:", ".scala:", ".v:", ".qnt:", ".sol:"].contains(where: { trimmed.contains($0) }) {
                return String(trimmed.prefix(120))
            }
        }
        return nil
    }

    private static func extractProperty(from line: String) -> String? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? nil : String(trimmed.prefix(120))
    }
}

public enum SeatbeltProfileBuilder {
    private static let fixedReadRoots = [
        "/usr", "/System", "/Library", "/Applications", "/opt/homebrew",
        "/private/var/db", "/private/var/select", "/private/etc/ssl", "/dev", "/tmp", "/private/tmp",
    ]
    private static let fixedReadLiterals = ["/etc", "/var", "/tmp", "/"]

    public static func build(sandboxDirectory: URL, extraReadRoots: [String] = []) throws(FormalVerificationError) -> String {
        let escapedRun = escapePath(try validateAndCanonicalize(sandboxDirectory.path))
        var readRules = fixedReadRoots.map { "(subpath \"\($0)\")" } + fixedReadLiterals.map { "(literal \"\($0)\")" }
        readRules.append("(subpath \"\(escapedRun)\")")
        for root in extraReadRoots {
            guard root.hasPrefix("/"), !root.contains("\0"), !root.contains("\n"),
                  !root.contains("\r"), !root.split(separator: "/").contains("..") else {
                throw .sandboxViolation("invalid read root '\(root)'")
            }
            if let canonicalRoot = SessionSecureFileIO.canonicalPath(root) {
                readRules.append("(subpath \"\(escapePath(canonicalRoot))\")")
            }
        }
        return [
            "(version 1)", "(deny default)", "(deny network*)",
            "(allow process-exec*)", "(allow process-fork)", "(allow sysctl-read)", "(allow file-read-metadata)",
            "(allow file-read* \(readRules.joined(separator: " ")))",
            "(allow file-write* (subpath \"\(escapedRun)\"))",
            "(allow file-write* (literal \"/dev/null\"))",
        ].joined(separator: "\n")
    }

    private static func validateAndCanonicalize(_ rawPath: String) throws(FormalVerificationError) -> String {
        guard rawPath.hasPrefix("/"), !rawPath.contains("\0"), !rawPath.contains("\n"),
              !rawPath.contains("\r"), !rawPath.split(separator: "/").contains("..") else {
            throw .sandboxViolation("invalid sandbox directory path '\(rawPath)'")
        }
        guard let canonical = SessionSecureFileIO.canonicalPath(rawPath) else {
            throw .sandboxViolation("cannot canonicalize sandbox directory '\(rawPath)'")
        }
        return canonical
    }

    private static func escapePath(_ path: String) -> String {
        path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
    }

    public static func sandboxExecArguments(profile: String, executable: String, arguments: [String]) -> [String] {
        ["-p", profile, executable] + arguments
    }
}
