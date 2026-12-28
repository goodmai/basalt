import Foundation

struct RunnerResult {
    let exitCode: Int32
}

struct RerunOutcome {
    let exitCode: Int32
    let rerunFilter: String?
    let failedTests: [String]
    let summaryMarkdown: String?
}

enum XUnitExtractor {
    static func companionSwiftTestingPath(for path: String) -> String {
        if path.hasSuffix(".xml") {
            return String(path.dropLast(4)) + "-swift-testing.xml"
        }
        return path + "-swift-testing.xml"
    }

    static func existingPaths(for basePath: String) -> [String] {
        let fm = FileManager.default
        let candidates = [basePath, companionSwiftTestingPath(for: basePath)]
        return candidates.filter { path in
            guard let attrs = try? fm.attributesOfItem(atPath: path),
                  let size = attrs[.size] as? NSNumber else { return false }
            return size.intValue > 0
        }
    }

    static func failedTests(fromXMLPaths paths: [String]) throws -> [String] {
        var seen: Set<String> = []
        var failed: [String] = []
        for element in try testCases(paths, query: "//testcase[failure or error]") {
            guard let id = testIdentifier(from: element) else { throw CocoaError(.fileReadCorruptFile) }
            if seen.insert(id).inserted { failed.append(id) }
        }
        return failed
    }

    private static func testCases(_ paths: [String], query: String) throws -> [XMLElement] {
        try paths.flatMap { path in
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let doc = try XMLDocument(data: data, options: [.nodeLoadExternalEntitiesNever])
            return try doc.nodes(forXPath: query).compactMap { $0 as? XMLElement }
        }
    }

    static func testIdentifier(from element: XMLElement) -> String? {
        guard let cls = element.attribute(forName: "classname")?.stringValue, !cls.isEmpty,
              let name = element.attribute(forName: "name")?.stringValue, !name.isEmpty else { return nil }
        let parts = cls.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        return String(parts[0]) + "." + (parts.dropFirst().map(String.init) + [name]).joined(separator: "/")
    }

    static func confirmedPasses(_ tests: [String], at path: String) -> Bool {
        let paths = existingPaths(for: path)
        guard let cases = try? testCases(paths, query: "//testcase") else { return false }
        let required = Set(tests)
        var passed: Set<String> = []
        for element in cases {
            guard element.elements(forName: "failure").isEmpty, element.elements(forName: "error").isEmpty,
                  let id = testIdentifier(from: element) else { return false }
            guard required.contains(id) else { continue }
            guard element.elements(forName: "skipped").isEmpty,
                  let seconds = element.attribute(forName: "time")?.stringValue.flatMap(Double.init),
                  seconds.isFinite, seconds >= 0, passed.insert(id).inserted else { return false }
        }
        return passed == required
    }

    static func filterRegex(for tests: [String]) -> String {
        let alternatives = tests.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
        return "^(?:\(alternatives))(?:/|$)"
    }
}

enum FlakeSummary {
    static func flakyMarkdown(tests: [String]) -> String {
        var lines = [
            "### Flaky Tests Detected (Passed on 1x Rerun)",
            "",
            "| Test | First run | Rerun |",
            "|---|---|---|",
        ]
        for t in tests {
            lines.append("| `\(t)` | failed | passed |")
        }
        lines.append("")
        return lines.joined(separator: "\n") + "\n"
    }

    static func persistentMarkdown(tests: [String]) -> String {
        var lines = [
            "### Persistent Test Failures (Failed on First Run and 1x Rerun)",
            "",
        ]
        for t in tests {
            lines.append("- `\(t)`")
        }
        lines.append("")
        return lines.joined(separator: "\n") + "\n"
    }

    static func append(_ markdown: String, to path: String?) {
        guard let path, !path.isEmpty, let data = markdown.data(using: .utf8) else { return }
        if FileManager.default.fileExists(atPath: path), let handle = FileHandle(forWritingAtPath: path) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        } else {
            try? data.write(to: URL(fileURLWithPath: path))
        }
    }
}

struct TestRunScope {
    var filter: String? = nil
    var skip: String? = nil
    var enableCoverage: Bool = true
    var skipBuild: Bool = false

    func arguments(attachmentsPath: String, xunitPath: String) -> [String] {
        var result = ["test"]
        if skipBuild { result.append("--skip-build") }
        if enableCoverage { result.append("--enable-code-coverage") }
        result += ["--attachments-path", attachmentsPath, "--xunit-output", xunitPath]
        if let filter, !filter.isEmpty { result += ["--filter", filter] }
        if let skip, !skip.isEmpty { result += ["--skip", skip] }
        return result
    }
}

enum TestRerunCoordinator {
    static func execute(
        attachmentsPath: String,
        xunitPath: String,
        maxRerun: Int,
        scope: TestRunScope = TestRunScope(),
        runCommand: ([String]) -> RunnerResult,
        exportCoverage: () -> Void = {}
    ) -> RerunOutcome {
        preparePaths(attachmentsPath: attachmentsPath, xunitPath: xunitPath)
        let first = runCommand(scope.arguments(attachmentsPath: attachmentsPath, xunitPath: xunitPath))
        if first.exitCode == 0 {
            return RerunOutcome(exitCode: 0, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        let xmlPaths = XUnitExtractor.existingPaths(for: xunitPath)
        guard !xmlPaths.isEmpty else {
            print("::error::Swift Tests failed (exit \(first.exitCode)) without xUnit output at \(xunitPath) — skipping rerun.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        guard let failed = try? XUnitExtractor.failedTests(fromXMLPaths: xmlPaths), !failed.isEmpty else {
            print("::error::Swift Tests exited \(first.exitCode) with no failing <testcase> entries in xUnit — skipping rerun.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        guard failed.count <= maxRerun else {
            print("::error::\(failed.count) tests failed (> \(maxRerun) flake cap) — treating as real failure.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: failed, summaryMarkdown: nil)
        }
        let retry = xunitPath + ".\(UUID().uuidString).xml"
        let filter = XUnitExtractor.filterRegex(for: failed)
        print("::warning::Rerunning failed tests (\(failed.count)) once with filter '\(filter)'.")
        let rerun = runCommand(["test", "--skip-build", "--filter", filter, "--xunit-output", retry])
        guard rerun.exitCode == 0 else {
            print("::error::Rerun of failed tests also failed (exit \(rerun.exitCode)).")
            return RerunOutcome(
                exitCode: rerun.exitCode, rerunFilter: filter, failedTests: failed,
                summaryMarkdown: FlakeSummary.persistentMarkdown(tests: failed))
        }
        guard XUnitExtractor.confirmedPasses(failed, at: retry) else {
            print("::error::Rerun did not confirm every failed test in fresh xUnit output.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: filter, failedTests: failed, summaryMarkdown: nil)
        }
        print("::warning::Rerun confirmed all previously failing tests (\(failed.count)).")
        if scope.enableCoverage { exportCoverage() }
        return RerunOutcome(
            exitCode: 0, rerunFilter: filter, failedTests: failed,
            summaryMarkdown: FlakeSummary.flakyMarkdown(tests: failed))
    }

    private static func preparePaths(attachmentsPath: String, xunitPath: String) {
        let fm = FileManager.default
        let companion = XUnitExtractor.companionSwiftTestingPath(for: xunitPath)
        try? fm.removeItem(atPath: attachmentsPath)
        try? fm.removeItem(atPath: xunitPath)
        try? fm.removeItem(atPath: companion)
        try? fm.createDirectory(atPath: attachmentsPath, withIntermediateDirectories: true)
        let xunitDir = URL(fileURLWithPath: xunitPath).deletingLastPathComponent().path
        try? fm.createDirectory(atPath: xunitDir, withIntermediateDirectories: true)
    }
}

enum SwiftProcessRunner {
    static func runSwift(arguments: [String]) -> RunnerResult {
        runTool(executable: "swift", arguments: arguments)
    }

    static func runTool(executable: String, arguments: [String], stdoutURL: URL? = nil) -> RunnerResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [executable] + arguments
        var outHandle: FileHandle?
        if let stdoutURL {
            FileManager.default.createFile(atPath: stdoutURL.path, contents: nil)
            outHandle = FileHandle(forWritingAtPath: stdoutURL.path)
            process.standardOutput = outHandle
        }
        defer { try? outHandle?.close() }
        do {
            try process.run()
            process.waitUntilExit()
            return RunnerResult(exitCode: process.terminationStatus)
        } catch {
            fputs("Failed to launch \(executable): \(error)\n", stderr)
            return RunnerResult(exitCode: 1)
        }
    }

    static func captureStdout(executable: String, arguments: [String]) -> String? {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [executable] + arguments
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { return nil }
            return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }
}

enum CoverageBackfill {
    static func exportIfMissing() {
        guard let rawPath = SwiftProcessRunner.captureStdout(executable: "swift", arguments: ["test", "--show-codecov-path"]),
              !rawPath.isEmpty else { return }
        let codecovURL = URL(fileURLWithPath: rawPath)
        if FileManager.default.fileExists(atPath: codecovURL.path) { return }
        let codecovDir = codecovURL.deletingLastPathComponent()
        let profraws = profrawFiles(in: codecovDir)
        let binaries = testBinaries(in: codecovDir.deletingLastPathComponent())
        guard !profraws.isEmpty, let firstBinary = binaries.first else {
            print("::warning::Cannot backfill \(codecovURL.lastPathComponent): profraws=\(profraws.count), binaries=\(binaries.count)")
            return
        }
        let profdataURL = codecovDir.appendingPathComponent("default.profdata")
        let mergeArgs = ["llvm-profdata", "merge", "-sparse"] + profraws.map(\.path) + ["-o", profdataURL.path]
        guard SwiftProcessRunner.runTool(executable: "xcrun", arguments: mergeArgs).exitCode == 0 else {
            print("::warning::llvm-profdata merge failed during coverage backfill.")
            return
        }
        var exportArgs = [
            "llvm-cov", "export", "--skip-expansions", "--ignore-filename-regex=/.build/",
            "-instr-profile=\(profdataURL.path)", firstBinary.path,
        ]
        for extra in binaries.dropFirst() {
            exportArgs += ["-object", extra.path]
        }
        let exported = SwiftProcessRunner.runTool(executable: "xcrun", arguments: exportArgs, stdoutURL: codecovURL)
        if exported.exitCode != 0 {
            try? FileManager.default.removeItem(at: codecovURL)
            print("::warning::llvm-cov export failed during coverage backfill (exit \(exported.exitCode)).")
        }
    }

    static func profrawFiles(in directory: URL) -> [URL] {
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "profraw" }.sorted { $0.path < $1.path }
    }

    static func testBinaries(in productsDir: URL) -> [URL] {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: productsDir, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "xctest" }.sorted { $0.path < $1.path }.compactMap { bundle in
            let name = bundle.deletingPathExtension().lastPathComponent
            let candidate = bundle.appendingPathComponent("Contents/MacOS/\(name)")
            return fm.isExecutableFile(atPath: candidate.path) ? candidate : nil
        }
    }
}

enum SelfTest {
    static func runAll() -> Int32 {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ci-rerun-selftest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            try testFlakyPass(root: root)
            try testRerunEvidence(root: root)
            try testEmptyRerun(root: root)
            try testPersistentFailure(root: root)
            try testExceedsCap(root: root)
            try testFilterAndSkipForwarded(root: root)
            try testNoCoverageOmitsFlagAndSkipsExport(root: root)
            print("ci_run_tests_with_rerun self-test passed (7/7).")
            return 0
        } catch {
            fputs("ci_run_tests_with_rerun self-test FAILED: \(error)\n", stderr)
            return 1
        }
    }

    private static func require(_ condition: Bool, _ message: String) throws {
        if !condition {
            throw NSError(domain: "SelfTest", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
        }
    }

    private static func xmlDocument(failingCount: Int) -> String {
        var cases: [String] = [
            "    <testcase classname=\"BasaltTests.CleanSuite\" name=\"passes()\" time=\"0.01\" />",
        ]
        for i in 1...failingCount {
            cases.append("    <testcase classname=\"BasaltTests.FlakeSuite\" name=\"case\(i)()\" time=\"0.1\"><failure message=\"boom\"/></testcase>")
        }
        return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites><testsuite name=\"TestResults\">\n"
            + cases.joined(separator: "\n") + "\n</testsuite></testsuites>\n"
    }

    private static func reportPass(_ args: [String]) -> RunnerResult {
        guard let option = args.firstIndex(of: "--xunit-output") else { return RunnerResult(exitCode: 2) }
        let path = XUnitExtractor.companionSwiftTestingPath(for: args[option + 1])
        let xml = xmlDocument(failingCount: 1).replacingOccurrences(of: "<failure message=\"boom\"/>", with: "")
        try? xml.write(toFile: path, atomically: true, encoding: .utf8)
        return RunnerResult(exitCode: 0)
    }

    private static func testRerunEvidence(root: URL) throws {
        let path = root.appendingPathComponent("evidence.xml").path
        let suite = "BasaltTests.Outer.Inner"
        let first = #"<testcase classname="\#(suite)" name="run(arg:)" time="0.1"/>"#
        let top = #"<testcase classname="BasaltTests" name="top()" time="0.02"/>"#
        let tests = ["BasaltTests.Outer/Inner/run(arg:)", "BasaltTests.top()"]
        let selector = try Regex(XUnitExtractor.filterRegex(for: tests))
        try require(tests.allSatisfy { ($0 + "/File.swift:123:4").contains(selector) }, "missed test ID")
        try require(!"BasaltTests.Outer/Inner/run(other:)".contains(selector), "wrong overload")
        try require(!XUnitExtractor.confirmedPasses(tests, at: path), "missing report passed")
        let variants = [
            "", first, first + top + first,
            first + top.replacingOccurrences(of: "time=", with: "missing="),
            top + first.replacingOccurrences(of: "arg:", with: "other:"),
        ] + ["failure", "error", "skipped"].map { tag in
            first + top.replacingOccurrences(of: "/>", with: "><\(tag)/></testcase>")
        }
        for content in variants + [first + top] {
            try "<testsuite>\(content)</testsuite>".write(toFile: path, atomically: true, encoding: .utf8)
            try require(XUnitExtractor.confirmedPasses(tests, at: path) == (content == first + top), "unexpected rerun result")
        }
    }

    private static func testEmptyRerun(root: URL) throws {
        let path = root.appendingPathComponent("empty.xml").path
        let att = root.appendingPathComponent("missing").path
        var calls = 0
        var exported = false
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att, xunitPath: path, maxRerun: 2,
            runCommand: { _ in
                calls += 1
                guard calls == 1 else { return RunnerResult(exitCode: 0) }
                try? xmlDocument(failingCount: 2).write(toFile: path, atomically: true, encoding: .utf8)
                return RunnerResult(exitCode: 1)
            },
            exportCoverage: { exported = true })
        try require(calls == 2 && outcome.exitCode != 0, "missing rerun report accepted")
        try require(outcome.summaryMarkdown == nil && !exported, "missing evidence counted as flaky")
    }

    private static func testFlakyPass(root: URL) throws {
        let xunit = root.appendingPathComponent("flaky/xunit.xml").path
        let att = root.appendingPathComponent("flaky/att").path
        var calls = 0
        var exportedCoverage = 0
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            runCommand: { args in
                calls += 1
                if calls == 1 {
                    let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                    try? xmlDocument(failingCount: 1).write(toFile: st, atomically: true, encoding: .utf8)
                    return RunnerResult(exitCode: 1)
                }
                return reportPass(args)
            },
            exportCoverage: { exportedCoverage += 1 }
        )
        try require(calls == 2, "expected 2 calls for flaky pass, got \(calls)")
        try require(exportedCoverage == 1, "expected coverage export once on flaky pass, got \(exportedCoverage)")
        try require(outcome.exitCode == 0, "expected exit 0 on flaky pass")
        try require(outcome.failedTests == ["BasaltTests.FlakeSuite/case1()"], "unexpected failed list: \(outcome.failedTests)")
        try require(outcome.rerunFilter == XUnitExtractor.filterRegex(for: outcome.failedTests), "unexpected filter: \(String(describing: outcome.rerunFilter))")
        try require(outcome.summaryMarkdown?.contains("Flaky Tests Detected") == true, "missing flaky summary")
    }

    private static func testPersistentFailure(root: URL) throws {
        let xunit = root.appendingPathComponent("persist/xunit.xml").path
        let att = root.appendingPathComponent("persist/att").path
        var calls = 0
        var exportedCoverage = 0
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            runCommand: { _ in
                calls += 1
                if calls == 1 {
                    let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                    try? xmlDocument(failingCount: 2).write(toFile: st, atomically: true, encoding: .utf8)
                }
                return RunnerResult(exitCode: 1)
            },
            exportCoverage: { exportedCoverage += 1 }
        )
        try require(calls == 2, "expected 2 calls for persistent failure, got \(calls)")
        try require(exportedCoverage == 0, "expected no coverage export on persistent failure")
        try require(outcome.exitCode == 1, "expected exit 1 on persistent failure")
        try require(outcome.failedTests.count == 2, "expected 2 failed tests")
        try require(outcome.summaryMarkdown?.contains("Persistent Test Failures") == true, "missing persistent summary")
    }

    private static func testExceedsCap(root: URL) throws {
        let xunit = root.appendingPathComponent("cap/xunit.xml").path
        let att = root.appendingPathComponent("cap/att").path
        var calls = 0
        let outcome = TestRerunCoordinator.execute(attachmentsPath: att, xunitPath: xunit, maxRerun: 10) { _ in
            calls += 1
            let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
            try? xmlDocument(failingCount: 11).write(toFile: st, atomically: true, encoding: .utf8)
            return RunnerResult(exitCode: 1)
        }
        try require(calls == 1, "expected rerun skipped above cap, got \(calls) calls")
        try require(outcome.exitCode == 1, "expected exit 1 above cap")
        try require(outcome.rerunFilter == nil, "expected no rerun filter above cap")
    }

    private static func testFilterAndSkipForwarded(root: URL) throws {
        let xunit = root.appendingPathComponent("scoped/xunit.xml").path
        let att = root.appendingPathComponent("scoped/att").path
        var recordedArgs: [String] = []
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            scope: TestRunScope(filter: "SuiteA", skip: "SuiteB", skipBuild: true)
        ) { args in
            recordedArgs = args
            return RunnerResult(exitCode: 0)
        }
        try require(outcome.exitCode == 0, "expected exit 0 for scoped run")
        try require(recordedArgs.contains("--skip-build") && recordedArgs.contains("--enable-code-coverage"), "prebuilt coverage")
        try require(recordedArgs.contains("--filter") && recordedArgs.contains("SuiteA"), "missing --filter args: \(recordedArgs)")
        try require(recordedArgs.contains("--skip") && recordedArgs.contains("SuiteB"), "missing --skip args: \(recordedArgs)")
    }

    private static func testNoCoverageOmitsFlagAndSkipsExport(root: URL) throws {
        let parsedNoCov = ParsedCLIArgs.parse(["att", "x.xml", "--no-coverage"])
        let parsedDefault = ParsedCLIArgs.parse(["att", "x.xml"])
        let built = ParsedCLIArgs.parse(["att", "x.xml", "--skip-build", "--no-coverage", "--filter", "A"])
        try require(built?.skipBuild == true && built?.enableCoverage == false && built?.filter == "A", "prebuilt scope")
        try require(parsedDefault?.skipBuild == false, "unexpected --skip-build")
        try require(parsedNoCov?.enableCoverage == false, "expected --no-coverage to set enableCoverage=false")
        try require(parsedDefault?.enableCoverage == true, "expected default enableCoverage=true")
        let xunit = root.appendingPathComponent("nocov/xunit.xml").path
        let att = root.appendingPathComponent("nocov/att").path
        var firstArgs: [String] = []
        var calls = 0
        var exportedCoverage = 0
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            scope: TestRunScope(enableCoverage: false),
            runCommand: { args in
                calls += 1
                if calls == 1 {
                    firstArgs = args
                    let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                    try? xmlDocument(failingCount: 1).write(toFile: st, atomically: true, encoding: .utf8)
                    return RunnerResult(exitCode: 1)
                }
                return reportPass(args)
            },
            exportCoverage: { exportedCoverage += 1 }
        )
        try require(!firstArgs.contains("--skip-build"), "expected build by default")
        try require(!firstArgs.contains("--enable-code-coverage"), "unexpected --enable-code-coverage: \(firstArgs)")
        try require(exportedCoverage == 0, "expected exportCoverage skipped when coverage disabled")
        try require(outcome.exitCode == 0, "expected exit 0 on flaky pass without coverage")
    }
}

struct ParsedCLIArgs {
    let attachmentsPath: String
    let xunitPath: String
    let maxRerun: Int
    let filter: String?
    let skip: String?
    let enableCoverage: Bool
    let skipBuild: Bool

    static func parse(_ args: [String]) -> ParsedCLIArgs? {
        var positional: [String] = []
        var filter: String?
        var skip: String?
        var enableCoverage = true
        var skipBuild = false
        var idx = 0
        while idx < args.count {
            let arg = args[idx]
            if arg == "--filter" || arg == "--skip" {
                guard idx + 1 < args.count else { return nil }
                if arg == "--filter" { filter = args[idx + 1] } else { skip = args[idx + 1] }
                idx += 2
            } else if arg == "--skip-build" {
                skipBuild = true
                idx += 1
            } else if arg == "--no-coverage" {
                enableCoverage = false
                idx += 1
            } else {
                positional.append(arg)
                idx += 1
            }
        }
        guard positional.count >= 2 else { return nil }
        return ParsedCLIArgs(
            attachmentsPath: positional[0],
            xunitPath: positional[1],
            maxRerun: positional.count >= 3 ? (Int(positional[2]) ?? 10) : 10,
            filter: filter,
            skip: skip,
            enableCoverage: enableCoverage,
            skipBuild: skipBuild
        )
    }
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--self-test"] {
    exit(SelfTest.runAll())
}
guard let parsed = ParsedCLIArgs.parse(args) else {
    fputs("usage: swift scripts/ci_run_tests_with_rerun.swift <attachments_dir> <xunit_xml_path> [max_flake_rerun] [--filter <regex>] [--skip <regex>] [--no-coverage] [--skip-build]\n", stderr)
    fputs("       swift scripts/ci_run_tests_with_rerun.swift --self-test\n", stderr)
    exit(2)
}
let outcome = TestRerunCoordinator.execute(
    attachmentsPath: parsed.attachmentsPath,
    xunitPath: parsed.xunitPath,
    maxRerun: parsed.maxRerun,
    scope: TestRunScope(filter: parsed.filter, skip: parsed.skip, enableCoverage: parsed.enableCoverage, skipBuild: parsed.skipBuild),
    runCommand: SwiftProcessRunner.runSwift(arguments:),
    exportCoverage: CoverageBackfill.exportIfMissing
)
if let summary = outcome.summaryMarkdown {
    FlakeSummary.append(summary, to: ProcessInfo.processInfo.environment["GITHUB_STEP_SUMMARY"])
}
exit(outcome.exitCode)
