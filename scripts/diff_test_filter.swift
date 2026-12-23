#!/usr/bin/env swift
import Foundation

struct FilterResult: Codable, Equatable {
    let mode: String
    let filter: String
    let suites: [String]
    let changedFiles: [String]

    static func full(changedFiles: [String]) -> FilterResult {
        FilterResult(mode: "full", filter: "FULL", suites: [], changedFiles: changedFiles)
    }

    static func none(changedFiles: [String]) -> FilterResult {
        FilterResult(mode: "none", filter: "NONE", suites: [], changedFiles: changedFiles)
    }

    static func filtered(suites: [String], changedFiles: [String]) -> FilterResult {
        let sorted = Array(Set(suites)).sorted()
        let regex = sorted.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
        return FilterResult(mode: "filter", filter: regex, suites: sorted, changedFiles: changedFiles)
    }
}

enum SwiftSymbolScanner {
    private static let typePattern = try! Regex(
        #"^(?:(?:public|internal|private|fileprivate|package|open)\s+)*(?:final\s+)?(struct|class|actor|enum|protocol)\s+([A-Za-z_][A-Za-z0-9_]*)"#
    )
    private static let suiteTypePattern = try! Regex(
        #"^(?:(?:public|internal|private|fileprivate|package|open)\s+)*(?:final\s+)?(struct|class|actor|extension)\s+([A-Za-z_][A-Za-z0-9_]*)"#
    )

    static func testSuites(in source: String) -> [String] {
        var found: [String] = []
        var stack: [(name: String, openDepth: Int, isExtension: Bool, hasSuite: Bool, hasTest: Bool)] = []
        var pendingSuite = false
        var suiteParenDepth = 0
        var braceDepth = 0

        for rawLine in source.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if suiteParenDepth > 0 {
                suiteParenDepth += parenDelta(trimmed)
                if suiteParenDepth < 0 { suiteParenDepth = 0 }
                continue
            }
            if trimmed.hasPrefix("@Suite") {
                pendingSuite = true
                suiteParenDepth = max(0, parenDelta(trimmed))
                continue
            }
            if trimmed.hasPrefix("@Test"), !stack.isEmpty {
                stack[stack.count - 1].hasTest = true
            }
            if let (kind, name) = matchedKindAndName(trimmed, pattern: suiteTypePattern) {
                stack.append((name: name, openDepth: braceDepth, isExtension: kind == "extension", hasSuite: pendingSuite, hasTest: false))
                pendingSuite = false
            } else if !trimmed.isEmpty && !trimmed.hasPrefix("@") {
                pendingSuite = false
            }
            braceDepth += braceDelta(trimmed)
            while let last = stack.last, braceDepth <= last.openDepth {
                stack.removeLast()
                if last.hasSuite || last.hasTest || (last.isExtension && last.name.hasSuffix("Tests")) {
                    found.append(last.name)
                }
            }
        }
        return Array(Set(found)).sorted()
    }

    static func primaryTypeNames(in source: String) -> Set<String> {
        var names: Set<String> = []
        var braceDepth = 0
        for rawLine in source.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if braceDepth == 0, let name = matchedTypeName(trimmed, pattern: typePattern) {
                if name.count >= 2 { names.insert(name) }
            }
            braceDepth += braceDelta(trimmed)
            if braceDepth < 0 { braceDepth = 0 }
        }
        return names
    }

    static func identifierTokens(in source: String) -> Set<String> {
        var tokens: Set<String> = []
        var current: [UInt8] = []
        for byte in source.utf8 {
            let isIdent = (byte >= 65 && byte <= 90)
                || (byte >= 97 && byte <= 122)
                || (byte >= 48 && byte <= 57)
                || byte == 95
            if isIdent {
                current.append(byte)
            } else if !current.isEmpty {
                tokens.insert(String(decoding: current, as: UTF8.self))
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty {
            tokens.insert(String(decoding: current, as: UTF8.self))
        }
        return tokens
    }

    private static func matchedKindAndName(_ line: String, pattern: Regex<AnyRegexOutput>) -> (String, String)? {
        guard let match = line.prefixMatch(of: pattern),
              let kind = match.output[1].substring,
              let capture = match.output[2].substring else { return nil }
        return (String(kind), String(capture))
    }

    private static func matchedTypeName(_ line: String, pattern: Regex<AnyRegexOutput>) -> String? {
        matchedKindAndName(line, pattern: pattern)?.1
    }

    private static func braceDelta(_ line: String) -> Int {
        var delta = 0
        for byte in line.utf8 {
            if byte == 123 { delta += 1 } else if byte == 125 { delta -= 1 }
        }
        return delta
    }

    private static func parenDelta(_ line: String) -> Int {
        var delta = 0
        for byte in line.utf8 {
            if byte == 40 { delta += 1 } else if byte == 41 { delta -= 1 }
        }
        return delta
    }
}

struct TestFileIndex {
    let relativePath: String
    let tokens: Set<String>
    let suites: [String]
}

enum DiffTestFilter {
    static func compute(
        root: URL,
        changedFiles: [String],
        maxSuites: Int,
        testIndex: [TestFileIndex]? = nil
    ) -> FilterResult {
        let sortedChanged = Array(Set(changedFiles)).sorted()
        if sortedChanged.contains(where: isPackageManifest) {
            return .full(changedFiles: sortedChanged)
        }
        if sortedChanged.allSatisfy(isDocsOnly) {
            return .none(changedFiles: sortedChanged)
        }
        let nonDocs = sortedChanged.filter { !isDocsOnly($0) }
        if nonDocs.contains(where: { !isSwiftInSourcesOrTests($0) }) {
            return .full(changedFiles: sortedChanged)
        }
        let changedTests = nonDocs.filter { $0.hasPrefix("Tests/") }
        let changedSources = nonDocs.filter { $0.hasPrefix("Sources/") }
        let index = testIndex ?? loadTestIndex(root: root)
        let byPath = Dictionary(uniqueKeysWithValues: index.map { ($0.relativePath, $0) })
        var matchedSuites: Set<String> = []
        for path in changedTests {
            guard let entry = byPath[path], !entry.suites.isEmpty else {
                return .full(changedFiles: sortedChanged)
            }
            matchedSuites.formUnion(entry.suites)
        }
        for path in changedSources {
            guard let needles = sourceNeedles(root: root, relativePath: path) else {
                return .full(changedFiles: sortedChanged)
            }
            var matchedForSource = false
            for entry in index where !entry.suites.isEmpty && !entry.tokens.isDisjoint(with: needles) {
                matchedSuites.formUnion(entry.suites)
                matchedForSource = true
            }
            if !matchedForSource {
                return .full(changedFiles: sortedChanged)
            }
        }
        if matchedSuites.isEmpty {
            return .full(changedFiles: sortedChanged)
        }
        if matchedSuites.count > maxSuites {
            return .full(changedFiles: sortedChanged)
        }
        return .filtered(suites: Array(matchedSuites), changedFiles: sortedChanged)
    }

    static func loadTestIndex(root: URL) -> [TestFileIndex] {
        let testsURL = root.appendingPathComponent("Tests")
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: testsURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }
        let prefix = root.standardizedFileURL.path + "/"
        var entries: [TestFileIndex] = []
        for case let fileURL as URL in enumerator {
            guard fileURL.pathExtension == "swift",
                  let source = try? String(contentsOf: fileURL, encoding: .utf8) else { continue }
            let full = fileURL.standardizedFileURL.path
            let rel = full.hasPrefix(prefix) ? String(full.dropFirst(prefix.count)) : fileURL.lastPathComponent
            let suites = SwiftSymbolScanner.testSuites(in: source)
            entries.append(TestFileIndex(
                relativePath: rel,
                tokens: SwiftSymbolScanner.identifierTokens(in: source),
                suites: suites
            ))
        }
        return entries.sorted { $0.relativePath < $1.relativePath }
    }

    private static func isDocsOnly(_ path: String) -> Bool {
        let lower = path.lowercased()
        return lower.hasPrefix("docs/")
            || lower.hasSuffix(".md")
            || lower.hasPrefix(".github/issue_template/")
            || path == "LICENSE"
            || path == "NOTICE"
    }

    private static func isSwiftInSourcesOrTests(_ path: String) -> Bool {
        path.hasSuffix(".swift") && (path.hasPrefix("Sources/") || path.hasPrefix("Tests/"))
    }

    private static func isPackageManifest(_ path: String) -> Bool {
        path == "Package.swift" || path == "Package.resolved"
            || path.hasSuffix("/Package.swift") || path.hasSuffix("/Package.resolved")
    }

    private static func sourceNeedles(root: URL, relativePath: String) -> Set<String>? {
        let fileURL = root.appendingPathComponent(relativePath)
        guard let source = try? String(contentsOf: fileURL, encoding: .utf8) else {
            return nil
        }
        var needles: Set<String> = []
        let stem = fileURL.deletingPathExtension().lastPathComponent
        if stem.count >= 2 { needles.insert(stem) }
        needles.formUnion(SwiftSymbolScanner.primaryTypeNames(in: source))
        return needles
    }
}

struct GitError: Error, CustomStringConvertible {
    let description: String
}

enum GitChangedFiles {
    static func collect(base: String, includeWorkingTree: Bool) throws -> [String] {
        var files: Set<String> = []
        let diff = try runGit(["-c", "core.quotePath=false", "diff", "--name-only", "\(base)...HEAD"])
        for line in diff.split(whereSeparator: \.isNewline) {
            let path = String(line).trimmingCharacters(in: .whitespaces)
            if !path.isEmpty { files.insert(path) }
        }
        if includeWorkingTree {
            let status = try runGit(["-c", "core.quotePath=false", "status", "--porcelain"])
            for line in status.split(whereSeparator: \.isNewline) {
                guard let path = parsePorcelainPath(String(line)) else { continue }
                files.insert(path)
            }
        }
        return files.sorted()
    }

    static func parsePorcelainPath(_ line: String) -> String? {
        guard line.count > 3 else { return nil }
        let start = line.index(line.startIndex, offsetBy: 3)
        var path = String(line[start...]).trimmingCharacters(in: .whitespaces)
        if let range = path.range(of: " -> ") {
            path = String(path[range.upperBound...])
        }
        if path.hasPrefix("\""), path.hasSuffix("\""), path.count >= 2 {
            path = String(path.dropFirst().dropLast())
        }
        return path.isEmpty ? nil : path
    }

    private static func runGit(_ arguments: [String]) throws -> String {
        let process = Process()
        let outPipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["git"] + arguments
        process.standardOutput = outPipe
        process.standardError = FileHandle.standardError
        try process.run()
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw GitError(description: "git \(arguments.joined(separator: " ")) failed (\(process.terminationStatus))")
        }
        return String(decoding: data, as: UTF8.self)
    }
}

struct CLIOptions: Equatable {
    var base: String = "origin/main"
    var workingTree: Bool = false
    var maxSuites: Int = 40
    var json: Bool = false
    var selfTest: Bool = false

    static func parse(_ args: [String]) -> CLIOptions? {
        var options = CLIOptions()
        var idx = 0
        while idx < args.count {
            switch args[idx] {
            case "--base":
                guard idx + 1 < args.count else { return nil }
                options.base = args[idx + 1]
                idx += 2
            case "--working-tree":
                options.workingTree = true
                idx += 1
            case "--max-suites":
                guard idx + 1 < args.count, let value = Int(args[idx + 1]), value >= 1 else { return nil }
                options.maxSuites = value
                idx += 2
            case "--json":
                options.json = true
                idx += 1
            case "--self-test":
                options.selfTest = true
                idx += 1
            default:
                return nil
            }
        }
        return options
    }
}

enum SelfTest {
    static func runAll() -> Int32 {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("diff-test-filter-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            try testDirectTestEdit(root: root)
            try testSourceToTestMapping(root: root)
            try testPackageManifestFallback(root: root)
            try testMaxSuitesFallback(root: root)
            try testDocsOnlyReturnsNone(root: root)
            try testScriptsAndMixedDiffFallbackToFull(root: root)
            try testDeletedSourceWithMatchingStemReturnsFull(root: root)
            try testInvalidGitRefThrows()
            try testRegexEscaping()
            print("diff_test_filter self-test passed (9/9).")
            return 0
        } catch {
            fputs("diff_test_filter self-test FAILED: \(error)\n", stderr)
            return 1
        }
    }

    private static func require(_ condition: Bool, _ message: String) throws {
        if !condition {
            throw NSError(domain: "SelfTest", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
        }
    }

    private static func write(_ text: String, at url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    private static func testDirectTestEdit(root: URL) throws {
        let fixture = root.appendingPathComponent("direct")
        try write(
            """
            import Testing
            struct HelperOnly { let value: Int }
            @Suite("Alpha")
            struct AlphaTests {
                @Test func ok() {}
            }
            struct BetaTests {
                @Test func alsoOk() {}
            }
            """,
            at: fixture.appendingPathComponent("Tests/BasaltTests/AlphaTests.swift")
        )
        let result = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Tests/BasaltTests/AlphaTests.swift"],
            maxSuites: 40
        )
        try require(result.mode == "filter", "expected filter mode, got \(result.mode)")
        try require(result.suites == ["AlphaTests", "BetaTests"], "unexpected suites: \(result.suites)")
        try require(result.filter == "AlphaTests|BetaTests", "unexpected filter: \(result.filter)")
    }

    private static func testSourceToTestMapping(root: URL) throws {
        let fixture = root.appendingPathComponent("mapping")
        try write(
            """
            public struct WidgetPlanner {
                public init() {}
            }
            """,
            at: fixture.appendingPathComponent("Sources/BasaltCore/Planner.swift")
        )
        try write(
            """
            import Testing
            @Suite("Widget planner")
            struct WidgetPlannerTests {
                @Test func plans() { _ = WidgetPlanner() }
            }
            """,
            at: fixture.appendingPathComponent("Tests/BasaltTests/WidgetPlannerTests.swift")
        )
        try write(
            """
            import Testing
            @Suite("Unrelated")
            struct UnrelatedTests {
                @Test func ok() {}
            }
            """,
            at: fixture.appendingPathComponent("Tests/BasaltTests/UnrelatedTests.swift")
        )
        let result = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Sources/BasaltCore/Planner.swift"],
            maxSuites: 40
        )
        try require(result.suites == ["WidgetPlannerTests"], "unexpected mapped suites: \(result.suites)")
        try require(result.filter == "WidgetPlannerTests", "unexpected filter: \(result.filter)")
    }

    private static func testPackageManifestFallback(root: URL) throws {
        let result = DiffTestFilter.compute(
            root: root,
            changedFiles: ["Package.swift", "Tests/BasaltTests/AlphaTests.swift"],
            maxSuites: 40
        )
        try require(result.mode == "full" && result.filter == "FULL", "expected FULL for Package.swift, got \(result)")
    }

    private static func testMaxSuitesFallback(root: URL) throws {
        let fixture = root.appendingPathComponent("max")
        let index = (1...3).map { i in
            TestFileIndex(relativePath: "Tests/BasaltTests/S\(i)Tests.swift", tokens: ["Shared"], suites: ["S\(i)Tests"])
        }
        let result = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Tests/BasaltTests/S1Tests.swift", "Tests/BasaltTests/S2Tests.swift", "Tests/BasaltTests/S3Tests.swift"],
            maxSuites: 2,
            testIndex: index
        )
        try require(result.mode == "full" && result.filter == "FULL", "expected FULL above maxSuites, got \(result)")
    }

    private static func testDocsOnlyReturnsNone(root: URL) throws {
        let result = DiffTestFilter.compute(
            root: root,
            changedFiles: ["README.md", "docs/notes.md"],
            maxSuites: 40
        )
        try require(result.mode == "none" && result.filter == "NONE", "expected NONE for docs only, got \(result)")
    }

    private static func testScriptsAndMixedDiffFallbackToFull(root: URL) throws {
        let scriptsResult = DiffTestFilter.compute(root: root, changedFiles: ["scripts/diff_test_filter.swift"], maxSuites: 40)
        try require(scriptsResult.mode == "full", "expected FULL for scripts/*.swift, got \(scriptsResult)")

        let fixture = root.appendingPathComponent("mixed")
        try write(
            "@Suite(\"A\")\nstruct AlphaTests {\n    @Test func a() {}\n}\n",
            at: fixture.appendingPathComponent("Tests/BasaltTests/AlphaTests.swift")
        )
        try write(
            "extension AlphaTests {\n    @Test func deployed() {}\n}\n",
            at: fixture.appendingPathComponent("Tests/BasaltTests/AlphaTests+Deployment.swift")
        )
        let extResult = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Tests/BasaltTests/AlphaTests.swift", "Tests/BasaltTests/AlphaTests+Deployment.swift"],
            maxSuites: 40
        )
        try require(extResult.mode == "filter" && extResult.suites == ["AlphaTests"], "expected AlphaTests for extension diff, got \(extResult)")

        let missingResult = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Tests/BasaltTests/AlphaTests.swift", "Tests/BasaltTests/DeletedTests.swift"],
            maxSuites: 40
        )
        try require(missingResult.mode == "full", "expected FULL for unresolved/deleted test file, got \(missingResult)")

        let fixtureResult = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Tests/BasaltTests/AlphaTests.swift", "Tests/BasaltTests/Fixtures/golden/out.json"],
            maxSuites: 40
        )
        try require(fixtureResult.mode == "full", "expected FULL for mixed fixture file, got \(fixtureResult)")
    }

    private static func testDeletedSourceWithMatchingStemReturnsFull(root: URL) throws {
        let fixture = root.appendingPathComponent("deleted-source")
        try write(
            "@Suite(\"Widget\")\nstruct WidgetPlannerTests {\n    @Test func ok() { _ = WidgetPlanner() }\n}\n",
            at: fixture.appendingPathComponent("Tests/BasaltTests/WidgetPlannerTests.swift")
        )
        let result = DiffTestFilter.compute(
            root: fixture,
            changedFiles: ["Sources/BasaltCore/WidgetPlanner.swift"],
            maxSuites: 40
        )
        try require(result.mode == "full" && result.filter == "FULL", "expected FULL for deleted source matching stem, got \(result)")
    }

    private static func testInvalidGitRefThrows() throws {
        do {
            _ = try GitChangedFiles.collect(base: "refs/heads/does-not-exist-9f8e7d6c", includeWorkingTree: false)
            throw NSError(domain: "SelfTest", code: 2, userInfo: [NSLocalizedDescriptionKey: "expected invalid ref to throw"])
        } catch is GitError {
            return
        }
    }

    private static func testRegexEscaping() throws {
        let result = FilterResult.filtered(suites: ["Outer.InnerTests", "A+BTests"], changedFiles: [])
        try require(result.filter == "A\\+BTests|Outer\\.InnerTests", "unexpected escaped filter: \(result.filter)")
    }
}

guard let options = CLIOptions.parse(Array(CommandLine.arguments.dropFirst())) else {
    fputs("usage: swift scripts/diff_test_filter.swift [--base <ref>] [--working-tree] [--max-suites <n>] [--json] [--self-test]\n", stderr)
    exit(2)
}
if options.selfTest {
    exit(SelfTest.runAll())
}
let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let changed: [String]
do {
    changed = try GitChangedFiles.collect(base: options.base, includeWorkingTree: options.workingTree)
} catch {
    fputs("diff_test_filter error: \(error)\n", stderr)
    exit(1)
}
let result = DiffTestFilter.compute(root: root, changedFiles: changed, maxSuites: options.maxSuites)
if options.json {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let data = try encoder.encode(result)
    print(String(decoding: data, as: UTF8.self))
} else {
    print(result.filter)
}
