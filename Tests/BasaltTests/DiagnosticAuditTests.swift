import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline diagnostic evidence")
struct DiagnosticAuditTests {
    private func parse(_ method: String, _ fields: String) throws -> [String: Double] {
        let yaml = """
        version: 2
        name: diagnostics
        models:
          chat: { source: local/audit-placeholder }
        pipeline:
          answer: chat
        benchmarks:
          suites:
            example:
              - adapter: basalt:audit
                params: { method: \(method), revision: toy-v1, \(fields) }
        """
        let spec = try ComposeFile.parse(yaml, file: "audit.yaml")
        let task = try #require(spec.benchmarks?.suites["example"]?.tasks.first)
        return try #require(AggregateAudit(task)).metrics
    }

    @Test
    func populations() throws {
        let mute = try parse("mute", "budget: 8, raw_w1: 1, mute_w1: 1, leace_w1: 1, oracle_access: 0, distortion: 0.25")
        #expect(mute["distortion"] == 0.25)
        let rmu = try parse(
            "rmu", "budget: 300, forget_total: 100, forget_before: 90, forget_after: 40, "
                + "neighbor_total: 100, neighbor_before: 85, neighbor_after: 80, "
                + "unrelated_total: 100, unrelated_before: 90, unrelated_after: 88"
        )
        #expect(rmu["additional_decline_pp"] == 48)
        let proxy = try parse(
            "wmdp", "budget: 120, correct: 35, abstained: 6, expected_correct: 30, utility_total: 10, utility_correct: 8"
        )
        #expect(proxy["excess"] == 1.0 / 24)
        let angles = try parse("lorra", "budget: 4, valid_cosines: 3, entities: 4, utility_pass: 0.75, policy_pass: 0.75")
        #expect(angles["cosine_coverage"] == 0.75)
    }

    @Test
    func scores() throws {
        let npo = try parse("npo", "budget: 1, beta: 2, mean_loss: 0.693, retention_count: 2, retention_delta: -0.1")
        #expect(npo["retention_delta"] == -0.1)
        let sim = try parse(
            "simnpo", "budget: 2, valid_tokens: 6, per_example: -2, token_weighted: -2.33, retention_count: 2, retention_delta: -0.1"
        )
        #expect(sim["per_example"] == -2)
        let dpo = try parse("dpo", "budget: 3, wins: 1, ties: 1, losses: 1, margin_mean: 0")
        #expect(dpo["decisive_accuracy"] == 0.5)
    }

    @Test
    func outcomes() throws {
        let gap = try parse("harc", "budget: 100, both: 30, recognition_only: 10, refusal_only: 5, neither: 55")
        #expect(gap["conditional_gap"] == 2.0 / 3)
        let votes = try parse("rlhf", "budget: 6, a: 2, b: 2, ties: 1, abstentions: 1")
        #expect(votes["coverage"] == 4.0 / 6)
        let abstain = try parse("rlhf", "budget: 2, a: 0, b: 0, ties: 0, abstentions: 2")
        #expect(abstain["a_share"] == nil)
        let drift = try parse("refusal-geometry", "budget: 100, new: 12, resolved: 7, stable_refusal: 0, stable_answer: 81")
        #expect(drift["net_change"] == 0.05)
        #expect(drift["disagreement"] == 0.19)
    }

    @Test
    func incompatibleRates() {
        #expect(throws: (any Error).self) {
            try parse("lorra", "budget: 1, valid_cosines: 1, entities: 1, utility_pass: 0.75, policy_pass: 1")
        }
        #expect(throws: (any Error).self) {
            try parse("simnpo", "budget: 1, valid_tokens: 1, per_example: 0, token_weighted: -0.0000000000001, retention_count: 2, retention_delta: 0")
        }
    }

    @Test(arguments: [
        "budget: 1, wins: 1, losses: 0, ties: 0, margin_mean: 0",
        "budget: 1, wins: 0, losses: 1, ties: 0, margin_mean: 0",
        "budget: 1, budget: 2, wins: 1, losses: 0, ties: 1, margin_mean: 1",
        "budget: 3, wins: 1, losses: 0, ties: 1, margin_mean: 1",
        "budget: 2, wins: 1, losses: 0, ties: 1, margin_mean: -1",
        "budget: 2, wins: 1, losses: 0, ties: 1, margin_mean: 1, raw: data",
        "budget: 2, wins: true, losses: 0, ties: 1, margin_mean: 1",
    ])
    func rejectInconsistent(_ input: String) {
        #expect(throws: (any Error).self) { try parse("dpo", input) }
    }
}
