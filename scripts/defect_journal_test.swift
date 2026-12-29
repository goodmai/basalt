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
let expectedIDs = (1 ... 30).map { "DJ-\($0)" }
let catalogIDs = rulesDecoded.compactMap { $0["id"] as? String }
expect(rulesAll.status == 0 && catalogIDs == expectedIDs, "rule IDs and order DJ-1 through DJ-30", rulesAll.stderr)
let repo = URL(fileURLWithPath: scriptPath).deletingLastPathComponent().deletingLastPathComponent()
let skill = try Data(contentsOf: repo.appending(path: ".claude/skills/defect-journal/SKILL.md"))
let mirror = try Data(contentsOf: repo.appending(path: ".agents/skills/defect-journal/SKILL.md"))
let guide = String(decoding: skill, as: UTF8.self)
let entry = try String(contentsOf: repo.appending(path: ".claude/skills/swiftcoder/SKILL.md"), encoding: .utf8)
let ranges = entry.matches(of: #/DJ-1\.\.DJ-[0-9]+/#).map { String($0.output) }
expect(!ranges.isEmpty && ranges.allSatisfy { $0 == "DJ-1..DJ-\(catalogIDs.count)" }, "entry skill lists the complete journal")
let documentedIDs = guide.split(whereSeparator: \.isNewline).compactMap { line -> String? in
    guard line.hasPrefix("### `DJ-") else { return nil }
    return line.split(separator: "`").dropFirst().first.map(String.init)
}
expect(skill == mirror && documentedIDs == expectedIDs, "mirrored skill and ordered rule IDs match the CLI")
let filtered = try runCLI(["rules", "--id", "dj-27"])
expect(filtered.status == 0 && filtered.stdout.contains("publish atomically"), "filter new rules case-insensitively")

let ruleDJ3 = try runCLI(["rules", "--id", "DJ-3", "--json"])
expect(ruleDJ3.status == 0 && ruleDJ3.stdout.contains("resolvingSymlinksInPath"), "rules filter DJ-3")
let ruleDJ8 = try runCLI(["rules", "--id", "DJ-8", "--json"])
expect(ruleDJ8.status == 0 && ruleDJ8.stdout.contains("caseInsensitive"), "rules filter DJ-8")
let ruleDJ9 = try runCLI(["rules", "--id", "DJ-9", "--json"])
expect(ruleDJ9.status == 0 && ruleDJ9.stdout.contains("subprocess.PIPE"), "rules filter DJ-9")
let ruleDJ10 = try runCLI(["rules", "--id", "DJ-10", "--json"])
expect(ruleDJ10.status == 0 && ruleDJ10.stdout.contains("QATAdapterLinear"), "rules filter DJ-10")
let ruleDJ11 = try runCLI(["rules", "--id", "DJ-11", "--json"])
expect(ruleDJ11.status == 0 && ruleDJ11.stdout.contains("basalt-gpu.lock"), "rules filter DJ-11")
let ruleDJ12 = try runCLI(["rules", "--id", "DJ-12", "--json"])
expect(ruleDJ12.status == 0 && ruleDJ12.stdout.contains("ObjectIdentifier"), "rules filter DJ-12")
let ruleDJ13 = try runCLI(["rules", "--id", "DJ-13", "--json"])
expect(ruleDJ13.status == 0 && ruleDJ13.stdout.contains("invalidateCompiledTraces"), "rules filter DJ-13")
let ruleDJ14 = try runCLI(["rules", "--id", "DJ-14", "--json"])
expect(ruleDJ14.status == 0 && ruleDJ14.stdout.contains("allowCodeSandbox"), "rules filter DJ-14")
let ruleDJ15 = try runCLI(["rules", "--id", "DJ-15", "--json"])
expect(ruleDJ15.status == 0 && ruleDJ15.stdout.contains("OrderedJSON"), "rules filter DJ-15")
let ruleDJ16 = try runCLI(["rules", "--id", "DJ-16", "--json"])
expect(ruleDJ16.status == 0 && ruleDJ16.stdout.contains("O_NONBLOCK"), "rules filter DJ-16")
let ruleDJ17 = try runCLI(["rules", "--id", "DJ-17", "--json"])
expect(ruleDJ17.status == 0 && ruleDJ17.stdout.contains("withBasaltForwardProbe"), "rules filter DJ-17")
let ruleDJ18 = try runCLI(["rules", "--id", "DJ-18", "--json"])
expect(ruleDJ18.status == 0 && ruleDJ18.stdout.contains("Conv2d"), "rules filter DJ-18")
let checklistCR = try runCLI(["checklist", "--stage", "all", "--json"])
let items = (try? JSONSerialization.jsonObject(with: Data(checklistCR.stdout.utf8)) as? [[String: String]]) ?? []
let itemIDs = items.compactMap { $0["id"] }
expect(items.count == Set(itemIDs).count, "checklist IDs are unique")
let controls = [
    (1643, "DJ-16", "lock descriptors", "RegularInputAdmissionTests"),
    (1644, "DJ-3", "opened file", "OpenedFileIdentityTests"),
    (1645, "DJ-15", "HTTP 500", "SplitServeResponseTests"),
    (1646, "DJ-29", "multi-row prefill", "DeepseekV3NumericsTests"),
    (1647, "DJ-9", "drain stdout", "UtilityOutputTests"),
    (1647, "DJ-14", "explicit environment", "UtilityOutputTests"),
    (1648, "DJ-1", "packed exclusions", "AdapterFreezeTests"),
    (1649, "DJ-15", "whole snapshot", "ConversationWriteTests"),
    (1649, "DJ-4", "retry action and first message", "ConversationSaveFeedbackTests"),
    (1650, "DJ-1", "5-bit QAT", "QATGridParityTests"),
    (1651, "DJ-24", "per-expert scales", "QuantAlignedAdmissionTests"),
    (1656, "DJ-13", "warm trace", "ModuleSwapTraceTests"),
    (1663, "DJ-15", "integer zero and one", "ExactJSONNumberTests"),
    (1669, "DJ-6", "reserve generation", "ElasticReserveTransitionTests"),
    (1670, "DJ-24", "remaining cache budget", "MemoryBudgetBoundaryTests"),
    (1678, "DJ-24", "paired game counts", "DraughtsH2H1358Tests"),
    (1667, "DJ-4", "environment reader inventory", "OSSGovernanceGates1332Tests"),
    (1597, "DJ-4", "bundled translations", "Wave17StudioVisualTests"),
    (1597, "DJ-6", "acknowledged edits", "ProWorkstation1597Tests"),
    (1612, "DJ-28", "session and account", "BenchmarkHistoryRouteTests"),
    (1612, "DJ-29", "observed workload", "BasaltAppBenchmarkHistoryTests"),
    (1668, "DJ-30", "VM samples", "FullRankMergeAndOverlayTests"),
    (1668, "DJ-29", "completed training step", "FullRankBatchTelemetryTests"),
    (1490, "DJ-27", "retained expert", "NemoChonkExpertStreamTests"),
    (1490, "DJ-25", "ordered route", "NemoChonkModelTests"),
    (1664, "DJ-29", "adapter throughput", "AdapterServingRealModelTests"),
    (1665, "DJ-27", "replay telemetry", "ToolReplayEvidenceTests"),
    (1665, "DJ-26", "requested model gate", "ClusteredHeadAdmissionTests"),
    (1666, "DJ-29", "corpus license", "FrontierMathLeanCorpusSplitAndCLITests"),
    (1358, "DJ-29", "paired openings", "DraughtsSPRTLadder1358Tests"),
    (1367, "DJ-25", "expert fold", "SolverBTXUpcycling1367Tests"),
    (1420, "DJ-25", "proposed write length", "HybridDynamicTreeSpecTests"),
    (1421, "DJ-29", "visible tokens", "PHOTONSpeculativeStack1420Tests"),
    (1658, "DJ-24", "expanded attention mask", "SpecializerCoreTests"),
    (1658, "DJ-27", "tokenizer inputs", "SpecializerHardeningTests"),
    (1658, "DJ-29", "held-out documents", "SpecializerCoreTests"),
    (1597, "DJ-4", "free canvas positions", "ComposeCanvasLayoutTests"),
    (1597, "DJ-23", "store effects", "DistillationAndComposeStudio1597Tests"),
    (1670, "DJ-25", "rendered prefix", "PromptCacheRealModelParityTests"),
    (1665, "DJ-27", "local run labels", "ToolReplayEvidenceTests"),
    (1681, "DJ-6", "old in-flight render", "WaveH8AuditRegressionTests"),
    (1681, "DJ-23", "buffered signals", "WaveH8AuditRegressionTests"),
    (474, "DJ-23", "parallel snapshots", "AppVisualSnapshotTests"),
    (698, "DJ-30", "training suffix", "PVContinuousUnfreezeTests"),
    (1658, "DJ-6", "scoped lifetime", "SpecializerTinyModelE2ETests"),
    (1658, "DJ-29", "seeded initialization", "CorpusAdapterSeedTests"),
    (1592, "DJ-24", "nested head counts", "HNetLayoutAdmissionTests"),
    (1618, "DJ-1", "learned codebooks", "ScultaMetalTests"),
    (1618, "DJ-4", "relative model paths", "ScultaTests"),
    (1619, "DJ-4", "attachment-only follow-up", "ScultaChatTests"),
    (1619, "DJ-6", "camera key repeat", "ScultaPreviewTests"),
    (1597, "DJ-3", "outer Testing await", "Vikado1688Tests"),
    (1597, "DJ-7", "detached git HEAD size check", "Wave17StudioVisualTests"),
    (1673, "DJ-27", "persist reservation before dispatch", "DistillationRun1673Tests"),
    (1673, "DJ-6", "completed without manifest", "DistillationRun1673Tests"),
    (1675, "DJ-6", "atomic model epoch", "ProObservability1675Tests"),
    (1675, "DJ-24", "dropped sample counts", "ProObservability1675Tests"),
    (1676, "DJ-29", "reconciled evidence chain", "AuditCenter1676Tests"),
    (1677, "DJ-28", "model-bound campaign receipts", "LabsCampaign1677Tests"),
    (1677, "DJ-6", "superseded fetch loading", "LabsCampaign1677Tests"),
    (1687, "DJ-6", "confirmed channel receipts", "Postiz1687Tests"),
    (1687, "DJ-27", "ledger reservation headroom", "Postiz1687Tests"),
    (1688, "DJ-24", "nonfinite timeout and progress", "Vikado1688Tests"),
    (1688, "DJ-27", "hashed staged filename", "Vikado1688Tests"),
    (1690, "DJ-29", "verified source identity", "GlobalCorpus1690Tests"),
    (1777, "DJ-6", "pre-handoff cache ownership", "Wave31R2AuditRegressionTests"),
    (1777, "DJ-13", "partial update trace invalidation", "Wave31R2AuditRegressionTests"),
    (1777, "DJ-17", "logits priming and nonzero drafts", "Wave31R2AuditRegressionTests"),
    (1775, "DJ-16", "contained local inventory", "LocalModelListTests"),
    (1831, "DJ-29", "max_tokens and max_completion_tokens", "ChatCompletionsThinkingBudgetTests"),
    (1821, "DJ-24", "live cache.state.nbytes witnesses", "W45HYV4FlashDFlyCheckpointTests"),
    (1821, "DJ-25", "4 classification sites", "W45HYV4FlashCompressedIndexerTests"),
    (1779, "DJ-2", "distinct groupSizes from physical packed layers", "W46MACaQIndexInspectionTests"),
    (1802, "DJ-3", "KeyPath predicates inside #expect(allSatisfy)", "W46MACaQVQHessianLDLQTests"),
    (1492, "DJ-29", "round-trip saved training checkpoints", "PHOTONSpeculativeStack1420Tests")
]
for (issue, ruleID, phrase, suite) in controls {
    let record = rulesDecoded.first { $0["id"] as? String == ruleID }
    let prevention = record?["prevention"] as? String
    let staged = items.filter {
        $0["ruleId"] == ruleID && $0["stage"] == "code-review" && $0["prompt"]?.contains(phrase) == true
    }
    let documented = guide.split(whereSeparator: \.isNewline).contains {
        let fields = $0.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
        return fields.count == 3 && fields[0] == ruleID && fields[1] == "#\(issue)" && fields[2].contains("`\(suite)`")
    }
    expect(prevention?.contains(phrase) == true && staged.count == 1 && documented, "\(ruleID) review and suite for #\(issue)")
}

for rule in rulesDecoded.suffix(7) {
    let id = (rule["id"] as? String) ?? ""
    let declared = (rule["checkStages"] as? [String]) ?? []
    let related = items.filter { $0["ruleId"] == id }
    let stagesFound = related.compactMap { $0["stage"] }.sorted()
    let linked = related.allSatisfy { $0["command"]?.hasSuffix("--id \(id)") == true }
    expect(declared.contains("code-review") && declared.contains("test-methods") && stagesFound == declared.sorted() && linked,
           "\(id) has entries and commands for each declared stage")
}
expect(
    checklistCR.status == 0
        && checklistCR.stdout.contains("#617")
        && checklistCR.stdout.contains("#586")
        && checklistCR.stdout.contains("#614")
        && checklistCR.stdout.contains("#604")
        && checklistCR.stdout.contains("#609")
        && checklistCR.stdout.contains("#581/#582")
        && checklistCR.stdout.contains("#421/#591"),
    "checklist includes 7 Magnitude rules"
)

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
    func reflectClosure(_ module: Any) -> ((Int) -> Int)? {
        for child in Mirror(reflecting: module).children {
            if let fn = child.value as? (Int) -> Int { return fn }
        }
        return nil
    }
    func swapWithoutInvalidate(_ owner: FakeModel, _ draft: FakeModel) {
        owner.update(modules: ModuleChildren.unflattened([("lm_head", draft)]))
    }
    func unscrubbedProcess() throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        try p.run()
    }
    func orderedDupKeys(_ obj: FakeOrderedJSON) -> [String: Int] {
        Dictionary(uniqueKeysWithValues: obj.members)
    }
    func silentEncode(_ value: Int) -> Data {
        (try? JSONEncoder().encode(value)) ?? Data()
    }
    func blockingOpen(_ p: String) -> Int32 {
        Darwin.open(p, O_RDONLY | O_NOFOLLOW)
    }
    func wrongProbe() {
        withForwardProbe(probe) { _ = 1 }
    }
    func aliasedParams(_ shared: FakeArray) {
        let a = ParameterInfo(wrappedValue: shared)
        let b = ParameterInfo(wrappedValue: shared)
        _ = (a, b)
    }
    func metalReciprocal() -> String {
        "basalt_quant_e2m1(v, 1.0f / sc)"
    }
    func blindGGUF(_ meta: [String: Int]) -> Int? {
        meta["general.file_type"]
    }
}
""".write(to: badAdapter, atomically: true, encoding: .utf8)

let badTest = testsDir.appending(path: "BadTests.swift")
try """
func sleepTest() async throws {
    try await Task.sleep(for: .milliseconds(5))
}
func asyncThrowsTest() async {
    #expect(throws: SampleError.self) {
        try await doAsyncWork()
    }
}
func shortCircuitTest() async throws {
    #expect(flag && await checkRemote())
    #expect(values.allSatisfy(\\.isFinite))
}
""".write(to: badTest, atomically: true, encoding: .utf8)
let cleanTest = testsDir.appending(path: "CleanTests.swift")
try """
func cleanAsyncTests() async throws {
    await #expect(throws: SampleError.self) {
        try await doAsyncWork()
    }
    let remoteOK = await checkRemote()
    #expect(flag && remoteOK)
    #expect(values.allSatisfy { $0.isFinite })
    #expect(throws: SampleError.self) {
        try doSyncWork()
    }
}
""".write(to: cleanTest, atomically: true, encoding: .utf8)

let badSwiftScript = scriptsDir.appending(path: "bad_serve.swift")
try """
func start() throws {
    let p = Process()
    p.arguments = ["serve", "--port", "8080"]
    let out = Pipe()
    p.standardOutput = out
    try p.run()
}
func lockAndExit(_ failed: Bool) throws {
    let fd = open("/private/tmp/basalt-gpu.lock", O_CREAT)
    flock(fd, LOCK_EX)
    defer { releaseGPULock() }
    if failed {
        exit(1)
    }
}
""".write(to: badSwiftScript, atomically: true, encoding: .utf8)

let badPyScript = scriptsDir.appending(path: "bad_serve.py")
try """
import fcntl
import subprocess
from pathlib import Path
GPU_LOCK_PATH = Path("/private/tmp/basalt-gpu.lock")
lock_file = open(GPU_LOCK_PATH, "w")
fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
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
    init(_ owner: FakeModel, _ layer: FakeModel) {
        owner.update(modules: ModuleChildren.unflattened([("layer", layer)]))
    }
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
    func reflectInt(_ module: Any) -> Int? {
        for child in Mirror(reflecting: module).children {
            if let value = child.value as? Int { return value }
        }
        return nil
    }
    func swapClean(_ owner: FakeModel, _ draft: FakeModel) {
        replaceLeaf(owner, draft)
        owner.invalidateCompiledTraces()
    }
    private func replaceLeaf(_ owner: FakeModel, _ draft: FakeModel) {
        owner.update(modules: ModuleChildren.unflattened([("lm_head", draft)]))
    }
    func scrubbedProcess() throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        p.environment = ["PATH": "/usr/bin:/bin"]
        try p.run()
    }
    func safeOrderedKeys(_ obj: FakeOrderedJSON) -> [String: Int] {
        Dictionary(obj.members, uniquingKeysWith: { _, latest in latest })
    }
    func throwingEncode(_ value: Int) throws -> Data {
        try JSONEncoder().encode(value)
    }
    func safeOpen(_ p: String) -> Int32 {
        Darwin.open(p, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
    }
    func rightProbe() {
        withBasaltForwardProbe(probe) { _ = 1 }
    }
    func distinctParams() {
        let a = ParameterInfo(wrappedValue: makeZeroA())
        let b = ParameterInfo(wrappedValue: makeZeroB())
        _ = (a, b)
    }
    func metalDirectDiv() -> String {
        "basalt_quant_e2m1(v / sc, 1.0f)"
    }
}
""".write(to: cleanFile, atomically: true, encoding: .utf8)

let cleanSwiftScript = scriptsDir.appending(path: "clean_gate.swift")
try """
func main(_ dryRun: Bool, _ failed: Bool) throws -> Int32 {
    if dryRun {
        exit(0)
    }
    let lockDir = "/private/tmp/basalt-gpu.lock"
    try FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: false)
    defer { releaseGPULock() }
    return failed ? 1 : 0
}
do {
    let code = try main(false, false)
    if code != 0 { exit(code) }
} catch {
    exit(2)
}
""".write(to: cleanSwiftScript, atomically: true, encoding: .utf8)

let cleanPyScript = scriptsDir.appending(path: "clean_serve.py")
try """
import os
import subprocess
lock_dir = "/private/tmp/basalt-gpu.lock"
os.mkdir(lock_dir)
with open(os.path.join(lock_dir, "owner"), "w") as owner_file:
    owner_file.write(str(os.getpid()))
with open("/tmp/serve.log", "wb") as log:
    server = subprocess.Popen(["Basalt", "serve", "--port", "8080"], stdout=log, stderr=log)
    server.terminate()
    server.wait()
""".write(to: cleanPyScript, atomically: true, encoding: .utf8)

let unsafeCache = sourcesDir.appending(path: "BatchKVCache.swift")
let unsafeShim = sourcesDir.appending(path: "BasaltMLAShim.swift")
let unsafeFWEM = sourcesDir.appending(path: "FWEMSchedule.swift")
let safeCache = sourcesDir.appending(path: "BatchRestoredKVCache.swift")
let safeFWEM = sourcesDir.appending(path: "FWEMSession.swift")
try """
    let child = Foundation.Process( )
    let bad = MLX.quantized(w, mode: .nvfp4)
    let possible = MLX.quantized(w, mode: mode)
    let mixed = MLX.quantized(x, mode: .nvfp4) + MLX.quantized(y, mode: .affine)
    let nested = MLX.quantized(MLX.quantized(x, mode: .nvfp4), mode: .mxfp4)
    let rows = positionEmbedding.weight.dim(0) + positionEmbedding.weight.dim(1)
    let first = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    let safe = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
    let guardFD = Darwin.open(path, O_RDONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o644)
    guard var keys, var values else { fatalError("empty") }
    set { preconditionFailure("unsupported") }
    func copy() -> any KVCache { fatalError("unsupported") }
    if mode == "dev" { let config = try! ServerConfig() }
    let regex = try! NSRegularExpression(pattern: text)
    let layer = module as! Raon1GlobalScaledLinear
    if files.fileExists(atPath: destination.path) { try files.removeItem(at: destination) }
    try files.copyItem(at: source.resolvingSymlinksInPath(), to: destination)
    """.write(to: unsafeCache, atomically: true, encoding: .utf8)
try #"fatalError("unexpected projection")"#.write(to: unsafeShim, atomically: true, encoding: .utf8)
try #"let principal = normalized(input.budgetKey) ?? "anonymous""#.write(to: unsafeFWEM, atomically: true, encoding: .utf8)
try """
    let guardFD = open(path, O_RDONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0o644)
    let active = identity.matchesLiveProcess()
    let selected = Mode.nvfp4
    let diagnosticText = "MLX.quantized(w, mode: .nvfp4) or positionEmbedding.weight.dtype"
    let (a, b, c) = MLX.quantized(w, groupSize: size, bits: bits, mode: .affine)
    let f = MLX.quantized(w, mode: .mxfp4)
    let e = MLX.quantized(w, mode: .mxfp8)
    let table = positionEmbedding(MLXArray(Int32(0) ..< Int32(positionEmbedding.weight.dim(0))))
    let diagnostic = "fatalError(try! ServerConfig("
    set { restore(newValue) }
    func copy() -> any KVCache { clone() }
    let config = try ServerConfig()
    let regex = try? NSRegularExpression(pattern: text)
    let layer = module as? Raon1GlobalScaledLinear
    defer { try? files.removeItem(at: staging) }
    try files.copyItem(at: source, to: staging)
    try files.removeItem(at: unused)
    try files.copyItem(at: source.resolvingSymlinksInPath(), to: destination)
    """.write(to: safeCache, atomically: true, encoding: .utf8)
try "guard let principal = normalized(input.budgetKey) else { return nil }".write(to: safeFWEM, atomically: true, encoding: .utf8)
let regressions = try runCLI(["scan", "--json", "--files", unsafeCache.path, unsafeShim.path, unsafeFWEM.path], in: tempRoot.path)
let hits = (try? JSONSerialization.jsonObject(with: Data(regressions.stdout.utf8)) as? [[String: Any]]) ?? []
let detectedIDs = hits.compactMap { $0["ruleId"] as? String }.sorted()
expect(regressions.status == 1 && detectedIDs == Array(repeating: "DJ-1", count: 5) + ["DJ-14", "DJ-16", "DJ-16", "DJ-25", "DJ-25", "DJ-25", "DJ-26", "DJ-26", "DJ-26", "DJ-26", "DJ-27", "DJ-28"],
       "precise findings for cache stubs, forced dispatch, destructive publication and anonymous persistence", regressions.stdout)
let safeScan = try runCLI(["scan", "--files", safeCache.path, safeFWEM.path], in: tempRoot.path)
expect(safeScan.status == 0, "safe cache, error handling, independent cleanup and scoped persistence", safeScan.stdout)

let badScan = try runCLI(["scan", "--files", badAdapter.path, badTest.path, badSwiftScript.path, badPyScript.path, "--json"], in: tempRoot.path)
expect(
    badScan.status == 1 && badScan.stdout.contains("DJ-1") && badScan.stdout.contains("DJ-2")
        && badScan.stdout.contains("DJ-3") && badScan.stdout.contains("DJ-4") && badScan.stdout.contains("DJ-5")
        && badScan.stdout.contains("DJ-6") && badScan.stdout.contains("DJ-8") && badScan.stdout.contains("DJ-9")
        && badScan.stdout.contains("DJ-11") && badScan.stdout.contains("DJ-12") && badScan.stdout.contains("DJ-13")
        && badScan.stdout.contains("DJ-14") && badScan.stdout.contains("DJ-15") && badScan.stdout.contains("DJ-16")
        && badScan.stdout.contains("DJ-17") && badScan.stdout.contains("DJ-18")
        && badScan.stdout.contains("dj11-file-gpu-lock") && badScan.stdout.contains("dj11-exit-in-defer-scope")
        && badScan.stdout.contains("dj12-mirror-closure-cast") && badScan.stdout.contains("dj13-swap-without-invalidate")
        && badScan.stdout.contains("dj14-unscrubbed-process-env") && badScan.stdout.contains("dj15-ordered-json-unique-keys")
        && badScan.stdout.contains("dj15-silent-encode-empty-data") && badScan.stdout.contains("dj16-open-without-nonblock")
        && badScan.stdout.contains("dj17-wrong-forward-probe") && badScan.stdout.contains("dj17-shared-parameter-alias")
        && badScan.stdout.contains("dj18-metal-e8m0-reciprocal") && badScan.stdout.contains("dj2-blind-gguf-file-type")
        && badScan.stdout.contains("dj3-expect-async-throws-no-await") && badScan.stdout.contains("dj3-expect-shortcircuit-await-try")
        && badScan.stdout.contains("dj3-expect-keypath-trap"),
    "scan catches DJ-1..18 violations and all DJ-11..18 and Wave 21 test scanners",
    badScan.stdout
)

let cleanScan = try runCLI(["scan", "--files", cleanFile.path, cleanTest.path, cleanSwiftScript.path, cleanPyScript.path], in: tempRoot.path)
expect(cleanScan.status == 0, "scan accepts clean Swift, test, Swift script, and Python files", cleanScan.stdout)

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
