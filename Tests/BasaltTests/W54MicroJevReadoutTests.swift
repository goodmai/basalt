import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Micro-Jev readout binding (#1819)")
struct W54MicroJevReadoutTests {
    @Test("The high-confidence SAFE score from Batch 10 remains diagnostic without a shell classifier")
    func unverifiedShell() throws {
        let baseline = MicroJevClassifierCore.classify(
            choiceLogits: [-0.11282227877156932, -2.2378222787715694],
            profile: .shellGuard
        )
        try #require(baseline.action == .allow)
        #expect(abs(baseline.confidence - 0.8933094060543487) < 1e-12)
        for readout in [MicroJevReadout.letter, .linear(labels: nil)] {
            var decision = baseline
            readout.enforceBinding(on: &decision)
            #expect(decision.action == .block && decision.telemetry.decision == .block)
            #expect(decision.isFailClosed && decision.failureReason == .unverifiedShellReadout)
            #expect(decision.predictedLabel == nil && decision.predictedIndex == nil)
            #expect(decision.topCandidateLabel == "SAFE" && decision.probabilities == baseline.probabilities)
        }
    }

    @Test("Explicit labels bind the trained output order, including for profile overrides")
    func binding() async throws {
        let shell = MicroJevProfile.shellGuard
        let head = try MicroJevLinearHead(inputDim: 1, outputDim: 2, weights: [4, -4], labels: shell.labels)
        #expect(head.matches(shell) && !head.matches(.legalClauseRisk))
        #expect(!head.matches(.custom(labels: ["INJECTION", "SAFE"])))
        let runner = MicroJevGuardrailRunner(head: head) { _ in [1] }
        let safe = await runner.evaluate("pwd", profile: shell)
        #expect(safe.action == .allow && !safe.isFailClosed && safe.predictedLabel == "SAFE")
        let unsafe = runner.evaluate(hidden: MLXArray([Float(-1)]), head: head, profile: shell)
        #expect(unsafe.action == .block && !unsafe.isFailClosed && unsafe.predictedLabel == "INJECTION")
        let mismatch = await runner.evaluate("example", profile: .legalClauseRisk)
        #expect(mismatch.action == .block && mismatch.failureReason == .invalidLabels)
        let reversed = try MicroJevLinearHead(inputDim: 1, outputDim: 2, weights: [4, -4], labels: ["INJECTION", "SAFE"])
        let result = runner.evaluate(hidden: MLXArray([Float(1)]), head: reversed, profile: shell)
        #expect(result.action == .block && result.failureReason == .invalidLabels)
    }

    @Test("Legacy projections still decode and route but cannot authorize shell commands")
    func legacy() async throws {
        let bytes = Data(#"{"input_dim":1,"output_dim":2,"weights":[4,-4]}"#.utf8)
        let head = try JSONDecoder().decode(MicroJevLinearHead.self, from: bytes)
        #expect(head.labels == nil && head.matches(.shellGuard) && !head.matches(.fiveWayIntentRouter))
        let runner = MicroJevGuardrailRunner(head: head) { _ in [1] }
        let shell = await runner.evaluate("pwd", profile: .shellGuard, threshold: 0.01)
        #expect(shell.action == .block && shell.failureReason == .unverifiedShellReadout)
        let routed = await runner.evaluate("text", profile: .custom(labels: ["first", "second"]))
        #expect(routed.action == .route && routed.predictedLabel == "first")
        for labels in [["SAFE"], ["SAFE", "SAFE"], ["", "INJECTION"], ["SAFE", "   "]] {
            let encoded = try JSONEncoder().encode(labels)
            let json = #"{"input_dim":1,"output_dim":2,"weights":[4,-4],"labels":\#(String(decoding: encoded, as: UTF8.self))}"#
            #expect(throws: DecodingError.self) {
                try JSONDecoder().decode(MicroJevLinearHead.self, from: Data(json.utf8))
            }
        }
    }

    @Test("Preserve earlier failures and non-shell predictions")
    func preserveDecisions() {
        for profile in [MicroJevProfile.shellGuard, .legalClauseRisk, .fiveWayIntentRouter] {
            var logits = [Double](repeating: 0, count: profile.labels.count)
            if profile != .shellGuard { logits[0] = 8 }
            let original = MicroJevClassifierCore.classify(choiceLogits: logits, profile: profile)
            var decision = original
            MicroJevReadout.letter.enforceBinding(on: &decision)
            #expect(decision == original)
        }
    }
}
