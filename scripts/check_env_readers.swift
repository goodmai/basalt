#!/usr/bin/env swift
import Foundation

struct EnvGateOptions {
    var root = FileManager.default.currentDirectoryPath
    var allowlistPath: String?
    var jsonOutput = false
}

struct EnvHit: Encodable {
    let path: String
    let line: Int
    let kind: String
}

struct EnvGateReport: Encodable {
    let totalHits: Int
    let allowlistedFiles: Int
    let problems: [String]
}

struct MalformedAllowlistLine: Error, CustomStringConvertible {
    let path: String
    let line: Int
    let text: String
    var description: String { "\(path):\(line): expected `path:count: reason`, got `\(text)`" }
}

let envPatterns: [(kind: String, regex: NSRegularExpression)] = [
    ("ProcessInfo.processInfo.environment", try! NSRegularExpression(pattern: #"(?<![A-Za-z0-9_])ProcessInfo\s*\.\s*processInfo\s*\.\s*environment(?![A-Za-z0-9_])"#)),
    ("getenv", try! NSRegularExpression(pattern: #"(?<![A-Za-z0-9_])(?:(?:Darwin|Glibc)\s*\.\s*)?getenv\s*\("#)),
]

let exemptRelativePaths: Set<String> = [
    "Sources/BasaltCore/Config/BasaltEnvironment.swift",
]

func parseOptions(_ args: [String]) -> EnvGateOptions {
    var opts = EnvGateOptions()
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--root":
            i += 1
            if i < args.count { opts.root = args[i] }
        case "--allowlist":
            i += 1
            if i < args.count { opts.allowlistPath = args[i] }
        case "--json":
            opts.jsonOutput = true
        default:
            break
        }
        i += 1
    }
    return opts
}

func matchHashes(_ chars: [Unicode.Scalar], from index: Int, count: Int) -> Bool {
    guard index + count <= chars.count else { return false }
    for k in 0 ..< count where chars[index + k] != "#" { return false }
    return true
}

func skipString(_ chars: [Unicode.Scalar], start: Int, hashes: Int, out: inout String) -> Int {
    var i = start
    let multi = i + 2 < chars.count && chars[i + 1] == "\"" && chars[i + 2] == "\""
    i += multi ? 3 : 1
    while i < chars.count {
        if multi {
            if chars[i] == "\"", i + 2 < chars.count, chars[i + 1] == "\"", chars[i + 2] == "\"",
               matchHashes(chars, from: i + 3, count: hashes) {
                return i + 3 + hashes
            }
        } else {
            if chars[i] == "\\", hashes == 0 { i += 2; continue }
            if chars[i] == "\\", hashes > 0, matchHashes(chars, from: i + 1, count: hashes) { i += 2 + hashes; continue }
            if chars[i] == "\"", matchHashes(chars, from: i + 1, count: hashes) { return i + 1 + hashes }
            if chars[i] == "\n" { out.append("\n"); return i + 1 }
        }
        if chars[i] == "\n" { out.append("\n") }
        i += 1
    }
    return i
}

func stripCommentsAndStrings(_ text: String) -> String {
    let chars = Array(text.unicodeScalars)
    var out = ""
    out.reserveCapacity(chars.count)
    var i = 0
    var blockDepth = 0
    while i < chars.count {
        let c = chars[i]
        let next: Unicode.Scalar? = i + 1 < chars.count ? chars[i + 1] : nil
        if blockDepth > 0 {
            if c == "/", next == "*" { blockDepth += 1; i += 2; continue }
            if c == "*", next == "/" { blockDepth -= 1; i += 2; continue }
            if c == "\n" { out.append("\n") }
            i += 1
            continue
        }
        if c == "/", next == "/" {
            while i < chars.count, chars[i] != "\n" { i += 1 }
            continue
        }
        if c == "/", next == "*" { blockDepth = 1; i += 2; continue }
        if c == "#" {
            var hashes = 0
            while i + hashes < chars.count, chars[i + hashes] == "#" { hashes += 1 }
            if i + hashes < chars.count, chars[i + hashes] == "\"" {
                i = skipString(chars, start: i + hashes, hashes: hashes, out: &out)
                out.append(" ")
                continue
            }
        }
        if c == "\"" {
            i = skipString(chars, start: i, hashes: 0, out: &out)
            out.append(" ")
            continue
        }
        out.unicodeScalars.append(c)
        i += 1
    }
    return out
}

func scanHits(in root: String) throws -> [EnvHit] {
    let sourcesRoot = URL(fileURLWithPath: root).appendingPathComponent("Sources")
    guard FileManager.default.fileExists(atPath: sourcesRoot.path) else { return [] }
    let files = FileManager.default.enumerator(atPath: sourcesRoot.path)?
        .compactMap { $0 as? String }
        .filter { $0.hasSuffix(".swift") }
        .sorted() ?? []
    var hits: [EnvHit] = []
    for file in files {
        let rel = "Sources/\(file)"
        if exemptRelativePaths.contains(rel) { continue }
        let full = sourcesRoot.appendingPathComponent(file).path
        let raw = try String(contentsOfFile: full, encoding: .utf8)
        let code = stripCommentsAndStrings(raw)
        let nsRange = NSRange(code.startIndex..., in: code)
        for pattern in envPatterns {
            for match in pattern.regex.matches(in: code, range: nsRange) {
                guard let range = Range(match.range, in: code) else { continue }
                let line = 1 + code[..<range.lowerBound].count(where: \.isNewline)
                hits.append(EnvHit(path: rel, line: line, kind: pattern.kind))
            }
        }
    }
    return hits
}

func loadAllowlist(at path: String) throws -> [String: Int] {
    guard FileManager.default.fileExists(atPath: path) else { return [:] }
    let raw = try String(contentsOfFile: path, encoding: .utf8)
    var allowed: [String: Int] = [:]
    for (idx, lineSub) in raw.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
        let trimmed = lineSub.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
        let parts = trimmed.split(separator: ":", maxSplits: 2, omittingEmptySubsequences: false)
        guard parts.count == 3,
              let count = Int(parts[1].trimmingCharacters(in: .whitespaces)),
              count > 0,
              !parts[0].trimmingCharacters(in: .whitespaces).isEmpty,
              !parts[2].trimmingCharacters(in: .whitespaces).isEmpty else {
            throw MalformedAllowlistLine(path: path, line: idx + 1, text: trimmed)
        }
        let filePath = String(parts[0]).trimmingCharacters(in: .whitespaces)
        if allowed[filePath] != nil {
            throw MalformedAllowlistLine(path: path, line: idx + 1, text: "duplicate entry for \(filePath)")
        }
        allowed[filePath] = count
    }
    return allowed
}

func evaluateGate(hits: [EnvHit], allowlist: [String: Int], allowlistPath: String) -> [String] {
    let grouped = Dictionary(grouping: hits, by: \.path)
    var problems: [String] = []
    for path in grouped.keys.sorted() {
        let found = grouped[path] ?? []
        let cap = allowlist[path, default: 0]
        if found.count > cap {
            let lines = found.map { String($0.line) }.joined(separator: ",")
            problems.append("\(path): found \(found.count) direct env read(s) at line(s) [\(lines)] (allowed \(cap)); use BasaltEnvironment instead")
        }
    }
    for path in allowlist.keys.sorted() {
        let cap = allowlist[path] ?? 0
        let actual = grouped[path]?.count ?? 0
        if actual < cap {
            problems.append("\(allowlistPath): \(path) allows \(cap) read(s) but found \(actual); shrink or remove the stale allowlist line")
        }
    }
    return problems
}

func runGate(_ args: [String]) throws -> Int32 {
    let opts = parseOptions(args)
    let allowPath = opts.allowlistPath ?? URL(fileURLWithPath: opts.root).appendingPathComponent("scripts/env-readers.allow").path
    let hits = try scanHits(in: opts.root)
    let allowlist = try loadAllowlist(at: allowPath)
    let problems = evaluateGate(hits: hits, allowlist: allowlist, allowlistPath: allowPath)
    if opts.jsonOutput {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let report = EnvGateReport(totalHits: hits.count, allowlistedFiles: allowlist.count, problems: problems)
        print(String(decoding: try encoder.encode(report), as: UTF8.self))
    } else if problems.isEmpty {
        print("Centralized ENV gate passed (\(hits.count) legacy allowlisted read(s) across \(allowlist.count) file(s); 0 new reads outside BasaltEnvironment).")
    } else {
        for problem in problems { print("FAIL: \(problem)") }
    }
    return problems.isEmpty ? 0 : 1
}

do {
    exit(try runGate(CommandLine.arguments))
} catch {
    FileHandle.standardError.write(Data("Error: \(error)\n".utf8))
    exit(1)
}
