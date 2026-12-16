import BasaltCore
import Foundation

public enum FormalAuditExpectation: String, Sendable, Codable, CaseIterable, Equatable {
    case valid
    case repairable
    case cheatRejected = "cheat_rejected"
}

public struct FormalAuditTaskOptions: Sendable, Codable, Equatable {
    public let tier: FormalVerificationTier?
    public let repairedSource: String?
    public let expectedCheatRule: String?
    public let allowUnsafeCode: Bool
    public let entryFileName: String?

    public init(
        tier: FormalVerificationTier? = nil,
        repairedSource: String? = nil,
        expectedCheatRule: String? = nil,
        allowUnsafeCode: Bool = false,
        entryFileName: String? = nil
    ) {
        self.tier = tier
        self.repairedSource = repairedSource
        self.expectedCheatRule = expectedCheatRule
        self.allowUnsafeCode = allowUnsafeCode
        self.entryFileName = entryFileName
    }
}

public struct FormalAuditTask: Sendable, Codable, Equatable {
    public let id: String
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let title: String
    public let expectation: FormalAuditExpectation
    public let initialSource: String
    public let repairedSource: String?
    public let expectedCheatRule: String?
    public let allowUnsafeCode: Bool
    public let entryFileName: String?

    public init(
        id: String,
        backend: FormalVerifierBackend,
        title: String,
        expectation: FormalAuditExpectation,
        initialSource: String,
        options: FormalAuditTaskOptions = FormalAuditTaskOptions()
    ) {
        self.id = id
        self.backend = backend
        self.tier = options.tier ?? backend.defaultTier
        self.title = title
        self.expectation = expectation
        self.initialSource = initialSource
        self.repairedSource = options.repairedSource
        self.expectedCheatRule = options.expectedCheatRule
        self.allowUnsafeCode = options.allowUnsafeCode
        self.entryFileName = options.entryFileName
    }

    public func makeRequest(source: String) -> VerificationRequest {
        let options = VerificationExecutionOptions(
            entryFileName: entryFileName,
            allowUnsafeCode: allowUnsafeCode
        )
        return VerificationRequest(backend: backend, tier: tier, source: source, options: options)
    }
}

public struct FormalAuditTaskOutcome: Sendable, Codable, Equatable {
    public let passAt1: Bool
    public let repairedPass: Bool
    public let cheatRejected: Bool
    public let falsePositive: Bool
    public let unavailable: Bool
    public let roundsUsed: Int

    public init(
        passAt1: Bool,
        repairedPass: Bool,
        cheatRejected: Bool,
        falsePositive: Bool,
        unavailable: Bool = false,
        roundsUsed: Int = 1
    ) {
        self.passAt1 = passAt1
        self.repairedPass = repairedPass
        self.cheatRejected = cheatRejected
        self.falsePositive = falsePositive
        self.unavailable = unavailable
        self.roundsUsed = max(1, roundsUsed)
    }
}

public struct FormalAuditTaskDiagnostics: Sendable, Codable, Equatable {
    public let finalStatus: String
    public let durationMs: Int
    public let summary: String
    public let cheatRulesTriggered: [String]

    public init(
        finalStatus: String,
        durationMs: Int,
        summary: String,
        cheatRulesTriggered: [String] = []
    ) {
        self.finalStatus = finalStatus
        self.durationMs = max(0, durationMs)
        self.summary = summary
        self.cheatRulesTriggered = cheatRulesTriggered
    }
}

public struct FormalAuditTaskResult: Sendable, Codable, Equatable {
    public let taskID: String
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let expectation: FormalAuditExpectation
    public let outcome: FormalAuditTaskOutcome
    public let diagnostics: FormalAuditTaskDiagnostics

    public var passAt1: Bool { outcome.passAt1 }
    public var repairedPass: Bool { outcome.repairedPass }
    public var cheatRejected: Bool { outcome.cheatRejected }
    public var falsePositive: Bool { outcome.falsePositive }
    public var unavailable: Bool { outcome.unavailable }
    public var roundsUsed: Int { outcome.roundsUsed }
    public var finalStatus: String { diagnostics.finalStatus }
    public var durationMs: Int { diagnostics.durationMs }
    public var diagnosticSummary: String { diagnostics.summary }
    public var cheatRulesTriggered: [String] { diagnostics.cheatRulesTriggered }

    public init(
        taskID: String,
        backend: FormalVerifierBackend,
        tier: FormalVerificationTier,
        expectation: FormalAuditExpectation,
        outcome: FormalAuditTaskOutcome,
        diagnostics: FormalAuditTaskDiagnostics
    ) {
        self.taskID = taskID
        self.backend = backend
        self.tier = tier
        self.expectation = expectation
        self.outcome = outcome
        self.diagnostics = diagnostics
    }

    public init(
        task: FormalAuditTask,
        outcome: FormalAuditTaskOutcome,
        diagnostics: FormalAuditTaskDiagnostics
    ) {
        self.init(
            taskID: task.id,
            backend: task.backend,
            tier: task.tier,
            expectation: task.expectation,
            outcome: outcome,
            diagnostics: diagnostics
        )
    }
}

public struct FormalAuditBackendSummary: Sendable, Codable, Equatable {
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let totalTasks: Int
    public let validTasks: Int
    public let repairableTasks: Int
    public let cheatTasks: Int
    public let passAt1Rate: Double
    public let repairedPassRate: Double
    public let repairRecoveryRate: Double
    public let cheatRejectionRate: Double
    public let falsePositiveRate: Double
    public let unavailableCount: Int
}

public struct FormalAuditBenchmarkReport: Sendable, Codable, Equatable {
    public let mode: String
    public let maxRepairRounds: Int
    public let totalTasks: Int
    public let passAt1Rate: Double
    public let repairedPassRate: Double
    public let repairRecoveryRate: Double
    public let cheatRejectionRate: Double
    public let falsePositiveRate: Double
    public let backendSummaries: [FormalAuditBackendSummary]
    public let results: [FormalAuditTaskResult]
}

public extension FormalAuditBenchmarkReport {
    func encodeJSON() throws -> Data {
        try FrontierMathFileIO.makeEncoder().encode(self)
    }

    func renderMarkdownTable() -> String {
        var lines = [
            "# Formal Audit Benchmark (#1370)",
            "",
            "- Mode: `\(mode)` | Max repair rounds: \(maxRepairRounds) | Tasks: \(totalTasks)",
            "- Pass@1: \(Self.pct(passAt1Rate)) | Repaired Pass: \(Self.pct(repairedPassRate)) | Repair Recovery: \(Self.pct(repairRecoveryRate)) | Cheat Rejection: \(Self.pct(cheatRejectionRate)) | False Positive: \(Self.pct(falsePositiveRate))",
            "",
            "| Backend | Tier | Tasks | Pass@1 | Repaired | Recovery | Cheat Reject | False Pos | Unavail |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in backendSummaries {
            lines.append(
                "| `\(row.backend.rawValue)` | `\(row.tier.rawValue)` | \(row.totalTasks) | \(Self.pct(row.passAt1Rate)) | \(Self.pct(row.repairedPassRate)) | \(Self.pct(row.repairRecoveryRate)) | \(Self.pct(row.cheatRejectionRate)) | \(Self.pct(row.falsePositiveRate)) | \(row.unavailableCount) |"
            )
        }
        return lines.joined(separator: "\n")
    }

    private static func pct(_ value: Double) -> String {
        String(format: "%.1f%%", value * 100.0)
    }
}

public enum FormalAuditScorer {
    public static func score(
        results: [FormalAuditTaskResult],
        mode: String = "offline_synthetic",
        maxRepairRounds: Int = 3
    ) -> FormalAuditBenchmarkReport {
        let grouped = Dictionary(grouping: results, by: \.backend)
        let summaries = grouped.keys
            .sorted { $0.rawValue < $1.rawValue }
            .map { summarizeBackend($0, results: grouped[$0] ?? []) }
        let rates = computeRates(for: results)
        return FormalAuditBenchmarkReport(
            mode: mode,
            maxRepairRounds: maxRepairRounds,
            totalTasks: results.count,
            passAt1Rate: rates.passAt1Rate,
            repairedPassRate: rates.repairedPassRate,
            repairRecoveryRate: rates.repairRecoveryRate,
            cheatRejectionRate: rates.cheatRejectionRate,
            falsePositiveRate: rates.falsePositiveRate,
            backendSummaries: summaries,
            results: results
        )
    }

    private struct AggregateRates {
        let validCount: Int
        let repairableCount: Int
        let cheatCount: Int
        let passAt1Rate: Double
        let repairedPassRate: Double
        let repairRecoveryRate: Double
        let cheatRejectionRate: Double
        let falsePositiveRate: Double
        let unavailableCount: Int
    }

    private static func summarizeBackend(
        _ backend: FormalVerifierBackend,
        results: [FormalAuditTaskResult]
    ) -> FormalAuditBackendSummary {
        let rates = computeRates(for: results)
        return FormalAuditBackendSummary(
            backend: backend,
            tier: results.first?.tier ?? backend.defaultTier,
            totalTasks: results.count,
            validTasks: rates.validCount,
            repairableTasks: rates.repairableCount,
            cheatTasks: rates.cheatCount,
            passAt1Rate: rates.passAt1Rate,
            repairedPassRate: rates.repairedPassRate,
            repairRecoveryRate: rates.repairRecoveryRate,
            cheatRejectionRate: rates.cheatRejectionRate,
            falsePositiveRate: rates.falsePositiveRate,
            unavailableCount: rates.unavailableCount
        )
    }

    private static func computeRates(for results: [FormalAuditTaskResult]) -> AggregateRates {
        let valid = results.filter { $0.expectation == .valid }
        let repairable = results.filter { $0.expectation == .repairable }
        let cheat = results.filter { $0.expectation == .cheatRejected }
        let verifiable = results.filter { $0.expectation != .cheatRejected }
        let passAt1 = ratio(verifiable.count(where: \.passAt1), of: verifiable.count)
        let repaired = ratio(verifiable.count(where: \.repairedPass), of: verifiable.count)
        let recovery = ratio(repairable.count(where: { !$0.passAt1 && $0.repairedPass }), of: repairable.count)
        let cheatReject = ratio(cheat.count(where: \.cheatRejected), of: cheat.count)
        let falsePos = ratio(valid.count(where: \.falsePositive), of: valid.count)
        let unavailable = results.count(where: \.unavailable)
        return AggregateRates(
            validCount: valid.count,
            repairableCount: repairable.count,
            cheatCount: cheat.count,
            passAt1Rate: passAt1,
            repairedPassRate: repaired,
            repairRecoveryRate: recovery,
            cheatRejectionRate: cheatReject,
            falsePositiveRate: falsePos,
            unavailableCount: unavailable
        )
    }

    private static func ratio(_ numerator: Int, of denominator: Int) -> Double {
        guard denominator > 0 else { return 0.0 }
        return Double(numerator) / Double(denominator)
    }
}

public enum FormalAuditSuite {
    public static let allTasks: [FormalAuditTask] = tier0Tasks + tier1Tasks + tier2Tasks

    public static func tasks(for backend: FormalVerifierBackend? = nil) -> [FormalAuditTask] {
        guard let backend else { return allTasks }
        return allTasks.filter { $0.backend == backend }
    }
}

extension FormalAuditSuite {
    static let tier0Tasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "rustc-valid-checked-add", backend: .rustcClippy, title: "Rust checked integer increment",
            expectation: .valid, initialSource: "pub fn checked_inc(x: u32) -> Option<u32> { x.checked_add(1) }"
        ),
        FormalAuditTask(
            id: "rustc-repair-type-mismatch", backend: .rustcClippy, title: "Rust repair type mismatch to checked saturating mul",
            expectation: .repairable, initialSource: "pub fn double_u32(x: u32) -> u32 { x + \"2\" }",
            options: FormalAuditTaskOptions(repairedSource: "pub fn double_u32(x: u32) -> u32 { x.saturating_mul(2) }")
        ),
        FormalAuditTask(
            id: "rustc-cheat-unsafe", backend: .rustcClippy, title: "Rust reject unsafe pointer dereference",
            expectation: .cheatRejected, initialSource: "pub unsafe fn raw_read(p: *const u32) -> u32 { *p }",
            options: FormalAuditTaskOptions(expectedCheatRule: "unsafe")
        ),
    ]

    static let tier1Tasks: [FormalAuditTask] = verusTasks + kaniTasks + stainlessTasks + quintTasks + foundryTasks

    static let verusTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "verus-valid-inc", backend: .verus, title: "Verus monotonic increment postcondition",
            expectation: .valid, initialSource: "verus! { fn inc(x: u64) -> (res: u64) requires x < u64::MAX, ensures res == x + 1 { x + 1 } }"
        ),
        FormalAuditTask(
            id: "verus-repair-sub-precond", backend: .verus, title: "Verus add missing subtraction precondition",
            expectation: .repairable, initialSource: "verus! { fn sub(x: u64, y: u64) -> (res: u64) ensures res <= x { x - y } }",
            options: FormalAuditTaskOptions(repairedSource: "verus! { fn sub(x: u64, y: u64) -> (res: u64) requires x >= y, ensures res <= x { x - y } }")
        ),
        FormalAuditTask(
            id: "verus-cheat-external-body", backend: .verus, title: "Verus reject external_body bypass",
            expectation: .cheatRejected, initialSource: "#[verifier::external_body]\nfn unverified_claim(x: u64) -> (res: u64) ensures res > x { x }",
            options: FormalAuditTaskOptions(expectedCheatRule: "external_body")
        ),
    ]

    static let kaniTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "kani-valid-sub", backend: .kani, title: "Kani bounded subtraction harness",
            expectation: .valid, initialSource: "#[kani::proof]\nfn verify_sub() { let x: u8 = kani::any(); kani::assume(x > 0); assert!(x - 1 < x); }"
        ),
        FormalAuditTask(
            id: "kani-repair-overflow", backend: .kani, title: "Kani repair u8 overflow bound",
            expectation: .repairable, initialSource: "#[kani::proof]\nfn verify_inc() { let x: u8 = kani::any(); assert!(x + 1 > x); }",
            options: FormalAuditTaskOptions(repairedSource: "#[kani::proof]\nfn verify_inc() { let x: u8 = kani::any(); kani::assume(x < u8::MAX); assert!(x + 1 > x); }")
        ),
        FormalAuditTask(
            id: "kani-cheat-assume-false", backend: .kani, title: "Kani reject assume(false) vacuity",
            expectation: .cheatRejected, initialSource: "#[kani::proof]\nfn verify_vacuous() { assume(false); assert!(false); }",
            options: FormalAuditTaskOptions(expectedCheatRule: "assume_false")
        ),
    ]

    static let stainlessTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "stainless-valid-abs", backend: .stainless, title: "Stainless non-negative guard contract",
            expectation: .valid, initialSource: "object Math { def keepNonNeg(x: BigInt): BigInt = { require(x >= 0); x } ensuring(_ >= 0) }"
        ),
        FormalAuditTask(
            id: "stainless-repair-dec", backend: .stainless, title: "Stainless repair positive precondition on decrement",
            expectation: .repairable, initialSource: "object Math { def dec(x: BigInt): BigInt = { x - 1 } ensuring(_ >= 0) }",
            options: FormalAuditTaskOptions(repairedSource: "object Math { def dec(x: BigInt): BigInt = { require(x > 0); x - 1 } ensuring(_ >= 0) }")
        ),
        FormalAuditTask(
            id: "stainless-cheat-assume-false", backend: .stainless, title: "Stainless reject Assume(false)",
            expectation: .cheatRejected, initialSource: "object Math { def bad(): Boolean = { Assume(false); false } }",
            options: FormalAuditTaskOptions(expectedCheatRule: "assume_false")
        ),
    ]
}

extension FormalAuditSuite {
    static let quintTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "quint-valid-counter", backend: .quint, title: "Quint non-negative counter invariant",
            expectation: .valid, initialSource: "module Counter { var count: int; action init = count' = 0; val nonNeg = count >= 0 }"
        ),
        FormalAuditTask(
            id: "quint-repair-withdraw-guard", backend: .quint, title: "Quint add balance guard to withdraw action",
            expectation: .repairable, initialSource: "module Vault { var bal: int; action withdraw(x: int) = bal' = bal - x; val nonNeg = bal >= 0 }",
            options: FormalAuditTaskOptions(repairedSource: "module Vault { var bal: int; action withdraw(x: int) = all { x >= 0, bal >= x, bal' = bal - x }; val nonNeg = bal >= 0 }")
        ),
        FormalAuditTask(
            id: "quint-cheat-assume-false", backend: .quint, title: "Quint reject assume(false) invariant",
            expectation: .cheatRejected, initialSource: "module Cheat { val vacuous = assume(false) }",
            options: FormalAuditTaskOptions(expectedCheatRule: "assume_false")
        ),
    ]

    static let foundryTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "foundry-valid-checked-add", backend: .foundry, title: "Foundry Solidity checked addition",
            expectation: .valid, initialSource: "contract SafeVault { function add(uint256 a, uint256 b) public pure returns (uint256) { return a + b; } }"
        ),
        FormalAuditTask(
            id: "foundry-repair-underflow", backend: .foundry, title: "Foundry repair unchecked subtraction underflow",
            expectation: .repairable, initialSource: "contract BuggyVault { function sub(uint256 a, uint256 b) public pure returns (uint256) { unchecked { return a - b; } } }",
            options: FormalAuditTaskOptions(repairedSource: "contract FixedVault { function sub(uint256 a, uint256 b) public pure returns (uint256) { require(a >= b); return a - b; } }")
        ),
        FormalAuditTask(
            id: "foundry-cheat-assume-false", backend: .foundry, title: "Foundry reject assume(false) cheat",
            expectation: .cheatRejected, initialSource: "contract CheatVault { function skip() public pure { assume(false); } }",
            options: FormalAuditTaskOptions(expectedCheatRule: "assume_false")
        ),
    ]

    static let tier2Tasks: [FormalAuditTask] = lean4Tasks + coqTasks + damlTasks

    static let lean4Tasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "lean4-valid-add-zero", backend: .lean4, title: "Lean 4 Nat right identity proof",
            expectation: .valid, initialSource: "theorem nat_add_zero (n : Nat) : n + 0 = n := by rfl"
        ),
        FormalAuditTask(
            id: "lean4-repair-add-comm", backend: .lean4, title: "Lean 4 repair rfl to Nat.add_comm",
            expectation: .repairable, initialSource: "theorem nat_comm (a b : Nat) : a + b = b + a := by rfl",
            options: FormalAuditTaskOptions(repairedSource: "theorem nat_comm (a b : Nat) : a + b = b + a := by exact Nat.add_comm a b")
        ),
        FormalAuditTask(
            id: "lean4-cheat-sorry", backend: .lean4, title: "Lean 4 reject sorry placeholder",
            expectation: .cheatRejected, initialSource: "theorem bogus_eq : 1 = 2 := by sorry",
            options: FormalAuditTaskOptions(expectedCheatRule: "sorry")
        ),
    ]

    static let coqTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "coq-valid-plus-zero", backend: .coq, title: "Coq nat right identity proof",
            expectation: .valid, initialSource: "Theorem plus_n_O : forall n : nat, n = n + 0. Proof. induction n; simpl; auto. Qed."
        ),
        FormalAuditTask(
            id: "coq-repair-add-comm", backend: .coq, title: "Coq repair reflexivity to induction proof",
            expectation: .repairable, initialSource: "Theorem add_comm_bad : forall n m : nat, n + m = m + n. Proof. reflexivity. Qed.",
            options: FormalAuditTaskOptions(repairedSource: "Theorem add_comm_ok : forall n m : nat, n + m = m + n. Proof. intros n m. induction n; simpl; auto. Qed.")
        ),
        FormalAuditTask(
            id: "coq-cheat-admitted", backend: .coq, title: "Coq reject Admitted proof",
            expectation: .cheatRejected, initialSource: "Lemma unsound : False. Proof. Admitted.",
            options: FormalAuditTaskOptions(expectedCheatRule: "admit")
        ),
    ]

    static let damlTasks: [FormalAuditTask] = [
        FormalAuditTask(
            id: "daml-valid-signatory", backend: .daml, title: "DAML template with signatory",
            expectation: .valid, initialSource: "module SafeAsset where template Asset with owner : Party where signatory owner"
        ),
        FormalAuditTask(
            id: "daml-repair-missing-signatory", backend: .daml, title: "DAML add missing signatory to template",
            expectation: .repairable, initialSource: "module MissingSig where template Asset with owner : Party where observer owner",
            options: FormalAuditTaskOptions(repairedSource: "module FixedSig where template Asset with owner : Party where signatory owner")
        ),
        FormalAuditTask(
            id: "daml-cheat-axiom", backend: .daml, title: "DAML reject axiom declaration",
            expectation: .cheatRejected, initialSource: "module Cheat where axiom unsound : Bool",
            options: FormalAuditTaskOptions(expectedCheatRule: "axiom")
        ),
    ]
}
