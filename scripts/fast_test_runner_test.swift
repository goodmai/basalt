#!/usr/bin/env swift
import Foundation

struct TestFailure: Error, CustomStringConvertible {
    let description: String
}

var checksPassed = 0

func expect(_ condition: Bool, _ label: String, _ detail: String = "") throws {
    guard condition else {
        throw TestFailure(description: "FAIL: \(label)\(detail.isEmpty ? "" : " — \(detail)")")
    }
    checksPassed += 1
    print("ok   \(label)")
}

func loadRunnerSource() throws -> String {
    let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0])
        .deletingLastPathComponent()
        .appendingPathComponent("fast_test_runner.swift")
    return try String(contentsOf: scriptURL, encoding: .utf8)
}

func runSwiftEval(_ snippet: String, label: String) throws {
    let src = try loadRunnerSource()
    let cutMarker = "\ndo {\n    exit(try await FastTestRunnerApp.run"
    guard let range = src.range(of: cutMarker) else {
        throw TestFailure(description: "Cannot locate CLI entrypoint marker in fast_test_runner.swift")
    }
    let combined = String(src[..<range.lowerBound]) + "\n" + snippet + "\n"
    let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("ftr-test-\(UUID().uuidString).swift")
    defer { try? FileManager.default.removeItem(at: tmp) }
    try combined.write(to: tmp, atomically: true, encoding: .utf8)
    let log = FileManager.default.temporaryDirectory.appendingPathComponent("ftr-eval-\(UUID().uuidString).log")
    defer { try? FileManager.default.removeItem(at: log) }
    FileManager.default.createFile(atPath: log.path, contents: nil)
    let fh = try FileHandle(forWritingTo: log)
    defer { try? fh.close() }
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    proc.arguments = ["swift", tmp.path]
    proc.environment = [
        "PATH": ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin",
        "HOME": ProcessInfo.processInfo.environment["HOME"] ?? "/tmp",
        "TMPDIR": FileManager.default.temporaryDirectory.path,
    ]
    proc.standardOutput = fh
    proc.standardError = fh
    try proc.run()
    proc.waitUntilExit()
    let output = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
    try expect(proc.terminationStatus == 0, label, output)
}

do {
    let snippet = """
    func assertCond(_ ok: Bool, _ msg: String) {
        if !ok { fputs("ASSERT FAILED: \\(msg)\\n", stderr); exit(1) }
    }
    let specs = [
        "BasaltTests.FeatureMatrixTests/featureLeavesGreedyOutputUnchanged(family:)",
        "BasaltTests.PromptLookupDecodingTests/draftLookup()",
        "BasaltTests.SpeculativeWidthParityTests/promptLookup(family:)",
        "BasaltTests.RingAttentionWiringTests/flagReachesTheEngine()",
        "BasaltTests.PureCoreParserTests/parsesEmpty()",
        "BasaltTests.PureConfigTests/loadsDefaults()",
        "BasaltTests.ChessTests/opening()",
        "BasaltTests.Weird+Name$Tests/case1()",
    ]
    let allSuites = try ShardPlanner.extractSuites(fromSpecifiers: specs, filter: nil, skip: "^BasaltTests\\\\.ChessTests/")
    assertCond(allSuites.count == 7, "expected 7 suites after skip, got \\(allSuites.count)")
    assertCond(!allSuites.contains("BasaltTests.ChessTests"), "ChessTests must be skipped")
    let filtered = try ShardPlanner.extractSuites(fromSpecifiers: specs, filter: "Pure", skip: nil)
    assertCond(filtered == ["BasaltTests.PureConfigTests", "BasaltTests.PureCoreParserTests"], "filter mismatch: \\(filtered)")

    let mlxNames: Set<String> = ["FeatureMatrixTests", "PromptLookupDecodingTests", "SpeculativeWidthParityTests", "RingAttentionWiringTests"]
    let cpuNames: Set<String> = ["PureCoreParserTests", "PureConfigTests"]
    let plans = ShardPlanner.buildPlans(
        suites: allSuites, mlxNames: mlxNames, cpuNames: cpuNames,
        mlxShardCount: 4, weightOverrides: [:]
    )
    let union = plans.flatMap(\\.suites)
    assertCond(Set(union) == Set(allSuites), "union must equal allSuites")
    assertCond(union.count == allSuites.count, "no duplicate suite across shards")
    let cpuPlan = plans.first { $0.id == "cpu" }
    assertCond(cpuPlan?.suites == ["BasaltTests.PureConfigTests", "BasaltTests.PureCoreParserTests"], "CPU shard mismatch")

    let heavy = ["BasaltTests.FeatureMatrixTests", "BasaltTests.PromptLookupDecodingTests", "BasaltTests.SpeculativeWidthParityTests", "BasaltTests.RingAttentionWiringTests"]
    var heavyShards: Set<String> = []
    for h in heavy {
        let found = plans.first { $0.suites.contains(h) }!.id
        assertCond(heavyShards.insert(found).inserted, "heavy suite \\(h) collided on shard \\(found)")
    }

    let chunks = ShardPlanner.filterRegexChunks(for: ["BasaltTests.Weird+Name$Tests", "BasaltTests.PureCoreParserTests"], maxBytes: 120)
    assertCond(chunks.count == 1, "expected 1 chunk")
    let rx = try NSRegularExpression(pattern: chunks[0])
    let matchTarget = "BasaltTests.Weird+Name$Tests/case1()"
    assertCond(rx.firstMatch(in: matchTarget, range: NSRange(matchTarget.startIndex ..< matchTarget.endIndex, in: matchTarget)) != nil, "escaped regex must match Weird+Name$Tests")
    let nonMatch = "BasaltTests.Weird+Name$TestsExtra/case1()"
    assertCond(rx.firstMatch(in: nonMatch, range: NSRange(nonMatch.startIndex ..< nonMatch.endIndex, in: nonMatch)) == nil, "anchored regex must reject prefix collision")

    let splitChunks = ShardPlanner.filterRegexChunks(for: allSuites, maxBytes: 45)
    assertCond(splitChunks.count >= 4, "expected regex chunking when maxBytes is small, got \\(splitChunks.count)")
    print("OK internal unit checks")
    """
    try runSwiftEval(snippet, label: "partition, skip/filter, CPU/MLX split, LPT spreading, and regex escaping")
    let src = try loadRunnerSource()
    let hasComment = src.split(separator: "\n").contains { line in
        let t = line.trimmingCharacters(in: .whitespaces)
        return t.hasPrefix("//") || t.hasPrefix("/*") || t.contains(" // ")
    }
    try expect(!hasComment, "fast_test_runner.swift contains zero comments")
    try expect(src.split(separator: "\n", omittingEmptySubsequences: false).count <= 600, "fast_test_runner.swift <= 600 lines")
    print("All fast_test_runner tests passed (\(checksPassed) checks).")
} catch {
    fputs("\(error)\n", stderr)
    exit(1)
}
