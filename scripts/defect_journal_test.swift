#!/usr/bin/env swift
import Foundation

struct ShellOutput {
    let status: Int32
    let stdout: String
    let stderr: String
}

let scriptPath = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appending(path: "defect_journal.swift").path

func runCLI(_ arguments: [String], in directory: String? = nil) throws -> ShellOutput {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["swift", scriptPath] + arguments
    if let directory {
        process.currentDirectoryURL = URL(fileURLWithPath: directory)
    }
    let outPipe = Pipe()
    let errPipe = Pipe()
    process.standardOutput = outPipe
    process.standardError = errPipe
    try process.run()
    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    try outPipe.fileHandleForReading.close()
    try errPipe.fileHandleForReading.close()
    return ShellOutput(
        status: process.terminationStatus,
        stdout: String(decoding: outData, as: UTF8.self),
        stderr: String(decoding: errData, as: UTF8.self)
    )
}

func runGit(_ arguments: [String], in directory: URL) throws {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["git"] + arguments
    process.currentDirectoryURL = directory
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    try process.run()
    process.waitUntilExit()
    if process.terminationStatus != 0 {
        throw NSError(domain: "DefectJournalTest", code: Int(process.terminationStatus))
    }
}

var failures = 0

func expect(_ condition: Bool, _ name: String, _ details: String = "") {
    if condition {
        print("ok   \(name)")
    } else {
        failures += 1
        print("FAIL \(name)\(details.isEmpty ? "" : ": \(details)")")
    }
}

let stages = ["spec-review", "code-review", "post-model", "test-methods", "all"]
for stage in stages {
    let out = try runCLI(["checklist", "--stage", stage, "--json"])
    let data = Data(out.stdout.utf8)
    let decoded = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
    expect(out.status == 0 && !(decoded ?? []).isEmpty, "checklist stage \(stage)", out.stderr)
}

let rulesAll = try runCLI(["rules", "--json"])
let rulesDecoded = (try? JSONSerialization.jsonObject(with: Data(rulesAll.stdout.utf8)) as? [[String: Any]]) ?? []
expect(rulesAll.status == 0 && rulesDecoded.count == 7, "rules count == 7", rulesAll.stderr)

let ruleDJ3 = try runCLI(["rules", "--id", "DJ-3", "--json"])
expect(ruleDJ3.status == 0 && ruleDJ3.stdout.contains("resolvingSymlinksInPath"), "rules filter DJ-3")

let tempRoot = FileManager.default.temporaryDirectory.appending(path: "defect-journal-test-\(UUID().uuidString)")
try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(at: tempRoot) }

try runGit(["init", "-q", "-b", "main"], in: tempRoot)
try runGit(["config", "user.name", "Tester"], in: tempRoot)
try runGit(["config", "user.email", "tester@example.com"], in: tempRoot)
try "Sources/BasaltInference/\n".write(to: tempRoot.appending(path: "README.txt"), atomically: true, encoding: .utf8)
try runGit(["add", "-A"], in: tempRoot)
try runGit(["commit", "-qm", "base"], in: tempRoot)

let unignoredVerify = try runCLI(["verify-gitignore"], in: tempRoot.path)
expect(unignoredVerify.status != 0, "verify-gitignore rejects unignored journal")

let unignoredRecord = try runCLI([
    "record", "--stage", "audit", "--rule", "DJ-2", "--severity", "p1",
    "--title", "Missing bias", "--files", "OFTLinear.swift",
    "--problem", "p", "--fix", "f", "--root-cause", "r", "--prevention", "p"
], in: tempRoot.path)
expect(unignoredRecord.status == 2, "record refuses unignored journal")
expect(!FileManager.default.fileExists(atPath: tempRoot.appending(path: ".basalt/defect-journal.jsonl").path), "unignored record writes nothing")

try ".basalt/defect-journal.jsonl\n.basalt/defect-journal/\n".write(to: tempRoot.appending(path: ".gitignore"), atomically: true, encoding: .utf8)
try runGit(["add", ".gitignore"], in: tempRoot)
try runGit(["commit", "-qm", "ignore journal"], in: tempRoot)

let ignoredVerify = try runCLI(["verify-gitignore"], in: tempRoot.path)
expect(ignoredVerify.status == 0, "verify-gitignore passes once ignored", ignoredVerify.stderr)

let recorded = try runCLI([
    "record", "--stage", "audit", "--rule", "DJ-2", "--severity", "p1",
    "--title", "MXFP4 dropped bias", "--files", "OFTLinear.swift,PHMLinear.swift",
    "--problem", "mode == .affine omitted bias", "--fix", "forward bias unconditionally",
    "--root-cause", "copied affine template", "--prevention", "test biased mxfp4"
], in: tempRoot.path)
expect(recorded.status == 0, "record writes gitignored journal", recorded.stderr)

let mdReport = try runCLI(["report", "--format", "markdown"], in: tempRoot.path)
expect(mdReport.status == 0 && mdReport.stdout.contains("MXFP4 dropped bias") && mdReport.stdout.contains("DJ-2"), "report markdown renders entry")

let jsonReport = try runCLI(["report", "--rule", "DJ-2", "--format", "json"], in: tempRoot.path)
let reportArray = (try? JSONSerialization.jsonObject(with: Data(jsonReport.stdout.utf8)) as? [[String: Any]]) ?? []
expect(jsonReport.status == 0 && reportArray.count == 1, "report json parses 1 filtered entry")

let sourcesDir = tempRoot.appending(path: "Sources/BasaltInference/Adapters")
let testsDir = tempRoot.appending(path: "Tests/BasaltTests")
try FileManager.default.createDirectory(at: sourcesDir, withIntermediateDirectories: true)
try FileManager.default.createDirectory(at: testsDir, withIntermediateDirectories: true)

let badAdapter = sourcesDir.appending(path: "BadAdapter.swift")
try """
struct BadAdapter {
    func bad(_ linear: FakeLinear) {
        if linear.mode == .affine {
            super.init(weight: linear.weight)
        }
    }
    func q(_ w: Int) {
        let mode = Mode.nvfp4
        _ = MLX.quantized(w, groupSize: 64, bits: 4, mode: mode)
    }
    func stat(_ u: URL) throws {
        _ = try FileManager.default.attributesOfItem(atPath: u.path)
    }
    func norm(_ x: FakeArray) -> FakeArray {
        x.l2Normalized().asType(.float32)
    }
    func pos(_ positionEmbedding: FakeEmb) -> Any {
        positionEmbedding.weight.dtype
    }
    func revert(_ model: FakeModel) {
        model.unfreeze()
    }
}
""".write(to: badAdapter, atomically: true, encoding: .utf8)

let badTest = testsDir.appending(path: "BadTests.swift")
try """
func sleepTest() async throws {
    try await Task.sleep(for: .milliseconds(5))
}
""".write(to: badTest, atomically: true, encoding: .utf8)

let cleanFile = sourcesDir.appending(path: "Clean.swift")
try """
struct CleanAdapter {
    func statResolved(_ u: URL) throws {
        let resolved = u.resolvingSymlinksInPath()
        _ = try FileManager.default.attributesOfItem(atPath: resolved.path)
    }
}
""".write(to: cleanFile, atomically: true, encoding: .utf8)

let badScan = try runCLI(["scan", "--files", badAdapter.path, badTest.path, "--json"], in: tempRoot.path)
expect(badScan.status == 1 && badScan.stdout.contains("DJ-1") && badScan.stdout.contains("DJ-2") && badScan.stdout.contains("DJ-3") && badScan.stdout.contains("DJ-5") && badScan.stdout.contains("DJ-6"), "scan catches DJ-1/2/3/5/6 violations", badScan.stdout)

let cleanScan = try runCLI(["scan", "--files", cleanFile.path], in: tempRoot.path)
expect(cleanScan.status == 0, "scan accepts clean Swift file", cleanScan.stdout)

let gitScan = try runCLI(["scan", "--vcs", "git", "--base", "main", "--json"], in: tempRoot.path)
expect(gitScan.status == 1 && gitScan.stdout.contains("BadTests.swift"), "scan --vcs git discovers untracked BadTests.swift", gitScan.stdout)

if failures > 0 {
    print("\(failures) failure(s)")
    exit(1)
}
print("All defect_journal tests passed.")
