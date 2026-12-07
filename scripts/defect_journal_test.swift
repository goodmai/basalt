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
expect(rulesAll.status == 0 && rulesDecoded.count == 10, "rules count == 10", rulesAll.stderr)

let ruleDJ3 = try runCLI(["rules", "--id", "DJ-3", "--json"])
expect(ruleDJ3.status == 0 && ruleDJ3.stdout.contains("resolvingSymlinksInPath"), "rules filter DJ-3")
let ruleDJ8 = try runCLI(["rules", "--id", "DJ-8", "--json"])
expect(ruleDJ8.status == 0 && ruleDJ8.stdout.contains("caseInsensitive"), "rules filter DJ-8")
let ruleDJ9 = try runCLI(["rules", "--id", "DJ-9", "--json"])
expect(ruleDJ9.status == 0 && ruleDJ9.stdout.contains("subprocess.PIPE"), "rules filter DJ-9")
let ruleDJ10 = try runCLI(["rules", "--id", "DJ-10", "--json"])
expect(ruleDJ10.status == 0 && ruleDJ10.stdout.contains("QATAdapterLinear"), "rules filter DJ-10")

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
    "record", "--stage", "audit", "--rule", "DJ-8", "--severity", "p1",
    "--title", "Lowercased index reused on original String", "--files", "DKEParaphraseExpander.swift",
    "--problem", "Subscripted core using Range from core.lowercased()", "--fix", "Use core.range(of:options:.caseInsensitive)",
    "--root-cause", "Assumed String.Index portable across lowercased()", "--prevention", "Never share indices across String copies"
], in: tempRoot.path)
expect(recorded.status == 0, "record writes gitignored journal", recorded.stderr)

let mdReport = try runCLI(["report", "--format", "markdown"], in: tempRoot.path)
expect(mdReport.status == 0 && mdReport.stdout.contains("Lowercased index reused") && mdReport.stdout.contains("DJ-8"), "report markdown renders entry")

let jsonReport = try runCLI(["report", "--rule", "DJ-8", "--format", "json"], in: tempRoot.path)
let reportArray = (try? JSONSerialization.jsonObject(with: Data(jsonReport.stdout.utf8)) as? [[String: Any]]) ?? []
expect(jsonReport.status == 0 && reportArray.count == 1, "report json parses 1 filtered entry")

let sourcesDir = tempRoot.appending(path: "Sources/BasaltInference/Adapters")
let testsDir = tempRoot.appending(path: "Tests/BasaltTests")
let scriptsDir = tempRoot.appending(path: "scripts")
try FileManager.default.createDirectory(at: sourcesDir, withIntermediateDirectories: true)
try FileManager.default.createDirectory(at: testsDir, withIntermediateDirectories: true)
try FileManager.default.createDirectory(at: scriptsDir, withIntermediateDirectories: true)

let badAdapter = sourcesDir.appending(path: "BadAdapter.swift")
try """
struct BadAdapter {
    @Option(help: "bad optional default")
    var quant: String? = nil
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
        for (_, m) in model.namedModules() where m is Quantized { m.freeze(recursive: false) }
    }
    func parse(_ core: String) -> String? {
        let lower = core.lowercased()
        guard let ofRange = lower.range(of: " of ") else { return nil }
        return String(core[ofRange.upperBound...])
    }
}
""".write(to: badAdapter, atomically: true, encoding: .utf8)

let badTest = testsDir.appending(path: "BadTests.swift")
try """
func sleepTest() async throws {
    try await Task.sleep(for: .milliseconds(5))
}
""".write(to: badTest, atomically: true, encoding: .utf8)

let badSwiftScript = scriptsDir.appending(path: "bad_serve.swift")
try """
func start() throws {
    let p = Process()
    p.arguments = ["serve", "--port", "8080"]
    let out = Pipe()
    p.standardOutput = out
    try p.run()
}
""".write(to: badSwiftScript, atomically: true, encoding: .utf8)

let badPyScript = scriptsDir.appending(path: "bad_serve.py")
try """
import subprocess
server = subprocess.Popen(["Basalt", "serve", "--port", "8080"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
err = server.stderr.read()
""".write(to: badPyScript, atomically: true, encoding: .utf8)

let cleanFile = sourcesDir.appending(path: "Clean.swift")
try """
struct CleanAdapter {
    @Option(help: "ok optional")
    var quant: String?
    @Option(help: "ok default")
    var limit: Int = 20
    func statResolved(_ u: URL) throws {
        let resolved = u.resolvingSymlinksInPath()
        _ = try FileManager.default.attributesOfItem(atPath: resolved.path)
    }
    func revertClean(_ model: FakeModel) {
        model.unfreeze()
        reFreezeQuantizedModules(in: model)
    }
    func parseClean(_ core: String) -> String? {
        guard let ofRange = core.range(of: " of ", options: .caseInsensitive) else { return nil }
        return String(core[ofRange.upperBound...])
    }
}
""".write(to: cleanFile, atomically: true, encoding: .utf8)

let cleanPyScript = scriptsDir.appending(path: "clean_serve.py")
try """
import subprocess
with open("/tmp/serve.log", "wb") as log:
    server = subprocess.Popen(["Basalt", "serve", "--port", "8080"], stdout=log, stderr=log)
    server.terminate()
    server.wait()
""".write(to: cleanPyScript, atomically: true, encoding: .utf8)

let badScan = try runCLI(["scan", "--files", badAdapter.path, badTest.path, badSwiftScript.path, badPyScript.path, "--json"], in: tempRoot.path)
expect(
    badScan.status == 1 && badScan.stdout.contains("DJ-1") && badScan.stdout.contains("DJ-2")
        && badScan.stdout.contains("DJ-3") && badScan.stdout.contains("DJ-4") && badScan.stdout.contains("DJ-5")
        && badScan.stdout.contains("DJ-6") && badScan.stdout.contains("DJ-8") && badScan.stdout.contains("DJ-9"),
    "scan catches DJ-1/2/3/4/5/6/8/9 violations",
    badScan.stdout
)

let cleanScan = try runCLI(["scan", "--files", cleanFile.path, cleanPyScript.path], in: tempRoot.path)
expect(cleanScan.status == 0, "scan accepts clean Swift and Python files", cleanScan.stdout)

let gitScan = try runCLI(["scan", "--vcs", "git", "--base", "main", "--json"], in: tempRoot.path)
expect(
    gitScan.status == 1 && gitScan.stdout.contains("BadTests.swift") && gitScan.stdout.contains("bad_serve.py"),
    "scan --vcs git discovers untracked Swift and Python files",
    gitScan.stdout
)

if failures > 0 {
    print("\(failures) failure(s)")
    exit(1)
}
print("All defect_journal tests passed.")
