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
        var failed: [String] = []
        var seen: Set<String> = []
        for path in paths {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let doc = try XMLDocument(data: data, options: [])
            let nodes = try doc.nodes(forXPath: "//testcase[failure or error]")
            for case let element as XMLElement in nodes {
                guard let ident = testIdentifier(from: element), seen.insert(ident).inserted else { continue }
                failed.append(ident)
            }
        }
        return failed
    }

    static func testIdentifier(from element: XMLElement) -> String? {
        let cls = (element.attribute(forName: "classname")?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let rawName = (element.attribute(forName: "name")?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let name = stripParameters(rawName)
        if !cls.isEmpty && !name.isEmpty { return "\(cls)/\(name)" }
        if !name.isEmpty { return name }
        return nil
    }

    static func stripParameters(_ name: String) -> String {
        guard let open = name.firstIndex(of: "("), name.hasSuffix(")") else { return name }
        return String(name[..<open]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func filterRegex(for tests: [String]) -> String {
        tests.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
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

enum TestRerunCoordinator {
    static func execute(
        attachmentsPath: String,
        xunitPath: String,
        maxRerun: Int,
        runCommand: ([String]) -> RunnerResult
    ) -> RerunOutcome {
        preparePaths(attachmentsPath: attachmentsPath, xunitPath: xunitPath)
        let first = runCommand([
            "test", "--enable-code-coverage",
            "--attachments-path", attachmentsPath,
            "--xunit-output", xunitPath,
        ])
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
        let filter = XUnitExtractor.filterRegex(for: failed)
        print("::warning::\(failed.count) test(s) failed on first run; rerunning failed subset once (--filter '\(filter)')...")
        let rerun = runCommand(["test", "--skip-build", "--filter", filter])
        if rerun.exitCode == 0 {
            print("::warning::All \(failed.count) failed test(s) passed on 1x rerun — marking as flaky.")
            return RerunOutcome(
                exitCode: 0, rerunFilter: filter, failedTests: failed,
                summaryMarkdown: FlakeSummary.flakyMarkdown(tests: failed))
        }
        print("::error::Rerun of failed tests also failed (exit \(rerun.exitCode)) — real regression.")
        return RerunOutcome(
            exitCode: rerun.exitCode, rerunFilter: filter, failedTests: failed,
            summaryMarkdown: FlakeSummary.persistentMarkdown(tests: failed))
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
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["swift"] + arguments
        do {
            try process.run()
            process.waitUntilExit()
            return RunnerResult(exitCode: process.terminationStatus)
        } catch {
            fputs("Failed to launch swift: \(error)\n", stderr)
            return RunnerResult(exitCode: 1)
        }
    }
}

enum SelfTest {
    static func runAll() -> Int32 {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ci-rerun-selftest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            try testFlakyPass(root: root)
            try testPersistentFailure(root: root)
            try testExceedsCap(root: root)
            print("ci_run_tests_with_rerun self-test passed (3/3).")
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

    private static func testFlakyPass(root: URL) throws {
        let xunit = root.appendingPathComponent("flaky/xunit.xml").path
        let att = root.appendingPathComponent("flaky/att").path
        var calls = 0
        let outcome = TestRerunCoordinator.execute(attachmentsPath: att, xunitPath: xunit, maxRerun: 10) { args in
            calls += 1
            if calls == 1 {
                let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                try? xmlDocument(failingCount: 1).write(toFile: st, atomically: true, encoding: .utf8)
                return RunnerResult(exitCode: 1)
            }
            return RunnerResult(exitCode: 0)
        }
        try require(calls == 2, "expected 2 calls for flaky pass, got \(calls)")
        try require(outcome.exitCode == 0, "expected exit 0 on flaky pass")
        try require(outcome.failedTests == ["BasaltTests.FlakeSuite/case1"], "unexpected failed list: \(outcome.failedTests)")
        try require(outcome.rerunFilter == "BasaltTests\\.FlakeSuite\\/case1", "unexpected filter: \(String(describing: outcome.rerunFilter))")
        try require(outcome.summaryMarkdown?.contains("Flaky Tests Detected") == true, "missing flaky summary")
    }

    private static func testPersistentFailure(root: URL) throws {
        let xunit = root.appendingPathComponent("persist/xunit.xml").path
        let att = root.appendingPathComponent("persist/att").path
        var calls = 0
        let outcome = TestRerunCoordinator.execute(attachmentsPath: att, xunitPath: xunit, maxRerun: 10) { _ in
            calls += 1
            if calls == 1 {
                let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                try? xmlDocument(failingCount: 2).write(toFile: st, atomically: true, encoding: .utf8)
            }
            return RunnerResult(exitCode: 1)
        }
        try require(calls == 2, "expected 2 calls for persistent failure, got \(calls)")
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
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--self-test"] {
    exit(SelfTest.runAll())
}
guard args.count >= 2 else {
    fputs("usage: swift scripts/ci_run_tests_with_rerun.swift <attachments_dir> <xunit_xml_path> [max_flake_rerun]\n", stderr)
    fputs("       swift scripts/ci_run_tests_with_rerun.swift --self-test\n", stderr)
    exit(2)
}
let maxRerun = args.count >= 3 ? (Int(args[2]) ?? 10) : 10
let outcome = TestRerunCoordinator.execute(
    attachmentsPath: args[0],
    xunitPath: args[1],
    maxRerun: maxRerun,
    runCommand: SwiftProcessRunner.runSwift(arguments:)
)
if let summary = outcome.summaryMarkdown {
    FlakeSummary.append(summary, to: ProcessInfo.processInfo.environment["GITHUB_STEP_SUMMARY"])
}
exit(outcome.exitCode)
