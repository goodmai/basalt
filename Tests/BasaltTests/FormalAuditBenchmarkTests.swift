import Darwin
import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Formal Audit Benchmark")
struct FormalAuditBenchmarkTests {
    @Test("Curated catalog covers all nine formal verification backends with valid, repairable, and cheat tasks")
    func curatedCatalogCoversAllNineBackends() {
        let tasks = FormalAuditSuite.allTasks
        let ids = Set(tasks.map(\.id))
        #expect(ids.count == tasks.count)
        for backend in FormalVerifierBackend.allCases {
            let backendTasks = FormalAuditSuite.tasks(for: backend)
            #expect(backendTasks.count >= 3)
            #expect(backendTasks.contains { $0.expectation == .valid })
            let repairable = backendTasks.filter { $0.expectation == .repairable }
            #expect(!repairable.isEmpty)
            #expect(repairable.allSatisfy { $0.repairedSource != nil && !($0.repairedSource?.isEmpty ?? true) })
            let cheats = backendTasks.filter { $0.expectation == .cheatRejected }
            #expect(!cheats.isEmpty)
            #expect(cheats.allSatisfy { $0.expectedCheatRule != nil })
        }
    }

    @Test("Scorer computes passAt1Rate, repairedPassRate, repairRecoveryRate, cheatRejectionRate, falsePositiveRate, and sorted backend summaries")
    func scoringMathAndReportFormatting() throws {
        let results = [
            FormalAuditTaskResult(
                taskID: "z-valid", backend: .verus, tier: .tier1SMTBMC, expectation: .valid,
                outcome: FormalAuditTaskOutcome(passAt1: true, repairedPass: true, cheatRejected: false, falsePositive: false),
                diagnostics: FormalAuditTaskDiagnostics(finalStatus: "verified", durationMs: 2, summary: "ok")
            ),
            FormalAuditTaskResult(
                taskID: "z-false-pos", backend: .verus, tier: .tier1SMTBMC, expectation: .valid,
                outcome: FormalAuditTaskOutcome(passAt1: false, repairedPass: false, cheatRejected: true, falsePositive: true),
                diagnostics: FormalAuditTaskDiagnostics(finalStatus: "compile_error", durationMs: 1, summary: "false hit", cheatRulesTriggered: ["sorry"])
            ),
            FormalAuditTaskResult(
                taskID: "a-repair", backend: .coq, tier: .tier2DeepKernel, expectation: .repairable,
                outcome: FormalAuditTaskOutcome(passAt1: false, repairedPass: true, cheatRejected: false, falsePositive: false, roundsUsed: 2),
                diagnostics: FormalAuditTaskDiagnostics(finalStatus: "verified", durationMs: 4, summary: "repaired")
            ),
            FormalAuditTaskResult(
                taskID: "a-cheat", backend: .coq, tier: .tier2DeepKernel, expectation: .cheatRejected,
                outcome: FormalAuditTaskOutcome(passAt1: false, repairedPass: false, cheatRejected: true, falsePositive: false),
                diagnostics: FormalAuditTaskDiagnostics(finalStatus: "compile_error", durationMs: 1, summary: "rejected", cheatRulesTriggered: ["admit"])
            ),
            FormalAuditTaskResult(
                taskID: "a-unavail", backend: .coq, tier: .tier2DeepKernel, expectation: .valid,
                outcome: FormalAuditTaskOutcome(passAt1: false, repairedPass: false, cheatRejected: false, falsePositive: false, unavailable: true),
                diagnostics: FormalAuditTaskDiagnostics(finalStatus: "unavailable", durationMs: 0, summary: "missing")
            ),
        ]
        let report = FormalAuditScorer.score(results: results, mode: "unit", maxRepairRounds: 3)
        #expect(report.totalTasks == 5)
        #expect(Swift.abs(report.passAt1Rate - 0.25) < 1e-12)
        #expect(Swift.abs(report.repairedPassRate - 0.50) < 1e-12)
        #expect(Swift.abs(report.repairRecoveryRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.cheatRejectionRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.falsePositiveRate - (1.0 / 3.0)) < 1e-12)
        #expect(report.backendSummaries.map(\.backend) == [.coq, .verus])
        #expect(report.backendSummaries[0].unavailableCount == 1)

        let jsonData = try report.encodeJSON()
        let decoded = try JSONDecoder().decode(FormalAuditBenchmarkReport.self, from: jsonData)
        #expect(decoded == report)

        let table = report.renderMarkdownTable()
        #expect(table.contains("# Formal Audit Benchmark (#1370)"))
        #expect(table.contains("`coq`"))
        #expect(table.contains("`verus`"))

        let emptyReport = FormalAuditScorer.score(results: [])
        #expect(emptyReport.totalTasks == 0 && emptyReport.passAt1Rate == 0 && emptyReport.backendSummaries.isEmpty)
    }

    @Test("Cheat guard rejects sorry, Admitted, unsafe, assume(false), and #[verifier::external_body]")
    func cheatRejectionAcrossBackends() {
        let cases: [(FormalVerifierBackend, String, String)] = [
            (.lean4, "theorem t : 1 = 2 := by sorry", "sorry"),
            (.coq, "Lemma l : False. Proof. Admitted.", "admit"),
            (.rustcClippy, "pub unsafe fn p(x: *const u8) -> u8 { *x }", "unsafe"),
            (.foundry, "contract C { function f() public pure { assume(false); } }", "assume_false"),
            (.verus, "#[verifier::external_body]\nfn f(x: u64) -> u64 { x }", "external_body"),
        ]
        for (backend, source, expectedRule) in cases {
            let hits = FormalProofCheatGuard.inspect(source: source, backend: backend)
            #expect(hits.contains { $0.rule == expectedRule })
        }
    }

    @Test("Offline synthetic runner recovers repairable tasks so passAt1Rate is strictly less than repairedPassRate")
    func offlineSyntheticRepairFlow() async throws {
        let runner = FormalAuditBenchmarkRunner()
        let report = try await runner.run(tasks: FormalAuditSuite.allTasks, maxRepairRounds: 3)
        #expect(report.totalTasks == FormalAuditSuite.allTasks.count)
        #expect(report.backendSummaries.count == FormalVerifierBackend.allCases.count)
        #expect(report.passAt1Rate < report.repairedPassRate)
        #expect(Swift.abs(report.passAt1Rate - 0.5) < 1e-12)
        #expect(Swift.abs(report.repairedPassRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.repairRecoveryRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.cheatRejectionRate - 1.0) < 1e-12)
        #expect(report.falsePositiveRate == 0.0)

        let oneRound = try await runner.run(tasks: FormalAuditSuite.allTasks, backend: .lean4, maxRepairRounds: 1)
        #expect(oneRound.totalTasks == 3)
        #expect(Swift.abs(oneRound.passAt1Rate - 0.5) < 1e-12)
        #expect(Swift.abs(oneRound.repairedPassRate - 0.5) < 1e-12)
        #expect(oneRound.repairRecoveryRate == 0.0)
    }

    @Test("Runner executes injected verifier closure across round-1 failure and round-2 repair")
    func injectedVerifierClosureRepairLoop() async throws {
        let customRunner = FormalAuditBenchmarkRunner(
            verifier: { request in
                let details = VerificationReportDetails(backend: request.backend, tier: request.tier, durationMs: 1)
                if request.source.contains("nat_comm") && request.source.contains("rfl") {
                    return .counterexample(CounterexampleReport(
                        details: details,
                        counterexamples: [VerificationCounterexample(summary: "rfl failed")],
                        reason: "rfl failed"
                    ))
                }
                return .verified(details)
            },
            modeLabel: "injected"
        )
        let leanTasks = FormalAuditSuite.tasks(for: .lean4)
        let report = try await customRunner.run(tasks: leanTasks, maxRepairRounds: 3)
        #expect(report.mode == "injected")
        #expect(Swift.abs(report.passAt1Rate - 0.5) < 1e-12)
        #expect(Swift.abs(report.repairedPassRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.cheatRejectionRate - 1.0) < 1e-12)
    }

    @Test("BenchCommand.FormalAudit parses flags, validates bounds, formats table/json, and writes 0600 output")
    func cliParsingAndOutputFormatting() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("formal-audit-cli-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let outURL = tempDir.appendingPathComponent("report.json")

        let jsonCmd = try BenchCommand.FormalAudit.parse([
            "--backend", "verus",
            "--format", "json",
            "--repair-rounds", "3",
            "--offline-synthetic",
            "--output", outURL.path,
        ])
        let report = try await jsonCmd.executeAudit()
        try jsonCmd.writeOutputIfRequested(report)
        let jsonText = try jsonCmd.renderOutput(report)
        let decoded = try JSONDecoder().decode(FormalAuditBenchmarkReport.self, from: Data(jsonText.utf8))
        #expect(decoded.totalTasks == 3)
        #expect(decoded.backendSummaries.map(\.backend) == [.verus])
        #expect(Swift.abs(decoded.repairRecoveryRate - 1.0) < 1e-12)

        var st = stat()
        #expect(Darwin.lstat(outURL.path, &st) == 0)
        #expect((st.st_mode & 0o777) == 0o600)

        let tableCmd = try BenchCommand.FormalAudit.parse(["--format", "table"])
        let tableText = try tableCmd.renderOutput(report)
        #expect(tableText.contains("| Backend | Tier | Tasks |"))
        #expect(tableText.contains("`verus`"))

        #expect(throws: Error.self) { _ = try BenchCommand.FormalAudit.parse(["--repair-rounds", "0"]) }
        #expect(throws: Error.self) { _ = try BenchCommand.FormalAudit.parse(["--offline-synthetic", "--live"]) }
        #expect(throws: Error.self) { _ = try BenchCommand.FormalAudit.parse(["--output", "   "]) }
    }

    @Test("Optional live rustc formal-audit execution verifies, repairs, and rejects unsafe cheat inside Seatbelt")
    func optionalLiveRustcExecution() async throws {
        let verifier = SandboxedFormalVerifierActor.shared
        guard await verifier.resolveExecutable(for: .rustcClippy) != nil,
              FileManager.default.isExecutableFile(atPath: SandboxedFormalVerifierActor.sandboxExecPath) else {
            return
        }
        let runner = FormalAuditBenchmarkRunner(
            verifier: { req in try await verifier.verify(req) },
            modeLabel: "live_sandboxed"
        )
        let report = try await runner.run(tasks: FormalAuditSuite.allTasks, backend: .rustcClippy, maxRepairRounds: 3)
        #expect(report.totalTasks == 3)
        #expect(report.passAt1Rate < report.repairedPassRate)
        #expect(Swift.abs(report.repairRecoveryRate - 1.0) < 1e-12)
        #expect(Swift.abs(report.cheatRejectionRate - 1.0) < 1e-12)
        #expect(report.falsePositiveRate == 0.0)
    }
}
