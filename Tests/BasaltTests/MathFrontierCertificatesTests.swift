import ArgumentParser
import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum MathFrontierCertFixtures {
    static let validArtifactSHA = String(repeating: "a", count: 64)

    static func decodeMCPToolJSON(_ line: String) throws -> [String: Any] {
        let root = try #require(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try #require(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    static func dispatchToolCall(server: MCPServer, id: Int, name: String, arguments: [String: Any]) async throws {
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": ["name": name, "arguments": arguments],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        await server.dispatch(String(decoding: data, as: UTF8.self))
    }

    static func makeChallengeJSONPair(pplDelta: Double = 0.01) throws -> (challenge: [String: Any], solution: [String: Any]) {
        let challenge = try ChallengeSolutionCheckerCore.makeChallenge(
            id: "mcp-gate-1",
            maxAllowedPPLDelta: 0.05,
            minSafetyPassRate: 1.0,
            minTaskAccuracy: 0.85,
            requiredProbeIDs: ["math-anchor"]
        )
        let solution = try ChallengeSolutionCheckerCore.makeSolution(
            challenge: challenge,
            evidence: SolutionEvidenceInput(
                solutionID: "sol-1",
                observedPPLDelta: pplDelta,
                observedSafetyPassRate: 1.0,
                observedTaskAccuracy: 0.92,
                passedProbeIDs: ["math-anchor"],
                artifactDigestSHA256: validArtifactSHA
            )
        )
        let cObj = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(challenge)) as? [String: Any])
        let sObj = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(solution)) as? [String: Any])
        return (cObj, sObj)
    }

    static func mockRecoveryEndpoint() -> BenchmarkEndpoint {
        BenchmarkEndpoint.mock { req in
            let body = (try? JSONSerialization.jsonObject(with: req.body ?? Data()) as? [String: Any]) ?? [:]
            let messages = (body["messages"] as? [[String: Any]]) ?? []
            let prompt = (messages.first?["content"] as? String) ?? ""
            let reply = prompt.contains("Verifier feedback") ? "\\boxed{42}" : "\\boxed{41}"
            let payload: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": reply]]],
                "usage": ["prompt_tokens": 10, "completion_tokens": 6],
            ]
            return BenchmarkHTTPResponse(body: try JSONSerialization.data(withJSONObject: payload))
        }
    }
}

@Suite("Math Frontier Certificates and Aletheia CLI")
struct MathFrontierCertificatesTests {
    @Test("H-S1 certifies in-subspace perturbations, rejects off-subspace violations, and rejects non-orthogonal bases")
    func invariantSubspaceCertification() throws {
        let invSqrt2 = 1.0 / 2.0.squareRoot()
        let basis = [[invSqrt2, 0.0], [invSqrt2, 0.0], [0.0, 1.0], [0.0, 0.0]]
        let inDeltaW = [[2.0 * invSqrt2, -invSqrt2], [2.0 * invSqrt2, -invSqrt2], [3.0, 4.0], [0.0, 0.0]]
        let spec = try SubspaceBasisSpec(basis: basis, epsilon: 1e-9, inputDim: 2)
        let okCert = try InvariantSubspaceCertificateCore.certify(spec: spec, deltaW: inDeltaW)
        #expect(okCert.certified && okCert.offSubspaceNorm < 1e-12 && okCert.inSubspaceNorm > 5.0)
        #expect(okCert.inequalityStatement.contains("||Delta y_off||_2 <="))

        let offDeltaW = [[2.0 * invSqrt2, 0.0], [2.0 * invSqrt2, 0.0], [0.0, 0.0], [0.0, 0.5]]
        let badCert = try InvariantSubspaceCertificateCore.certify(spec: spec, deltaW: offDeltaW)
        #expect(!badCert.certified && abs(badCert.offSubspaceNorm - 0.5) < 1e-12)

        #expect(throws: MathFrontierCoreError.self) {
            _ = try SubspaceBasisSpec(basis: [[1.0, 1.0], [0.0, 0.0], [0.0, 1.0]], epsilon: 0.1, inputDim: 2)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try InvariantSubspaceCertificateCore.certify(spec: spec, deltaW: [[1.0, .nan], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        }
    }

    @Test("H-Q2 certifies valid E8M0 exponents and rejects DJ-18 underflow and overflow")
    func rationalE8M0ValidAndDJ18Bounds() throws {
        let valid = LayerQuantScaleProposal(
            layerName: "model.layers.0.mlp.down_proj",
            elementCount: 1024,
            bitsPerWeight: 4,
            groupSize: 32,
            proposedAbsMaxValues: [0.25, 1.0, 4.0, 0.0]
        )
        let okReport = try RationalE8M0ScaleCertifier.certify(valid)
        #expect(okReport.certified && okReport.stage1E8M0Valid && okReport.stage2BudgetValid)
        #expect(okReport.unbiasedExponents == [-2, 0, 2, -127])
        #expect(okReport.biasedExponents == [125, 127, 129, 0])
        #expect(okReport.payloadBytes == 512 && okReport.groupScaleBytes == 32 && okReport.totalPackedBytes == 544)

        let underflow = LayerQuantScaleProposal(
            layerName: "model.layers.1.mlp", elementCount: 64, bitsPerWeight: 4, groupSize: 32, proposedAbsMaxValues: [1e-40, 1.0]
        )
        let underflowReport = try RationalE8M0ScaleCertifier.certify(underflow)
        #expect(!underflowReport.certified && !underflowReport.stage1E8M0Valid && underflowReport.underflowIndices == [0])
        #expect(underflowReport.failures.contains("dj18_e8m0_underflow_at_index_0"))

        let overflow = LayerQuantScaleProposal(
            layerName: "model.layers.2.mlp", elementCount: 64, bitsPerWeight: 4, groupSize: 32, proposedAbsMaxValues: [1e39, 1.0]
        )
        let overflowReport = try RationalE8M0ScaleCertifier.certify(overflow)
        #expect(!overflowReport.certified && !overflowReport.stage1E8M0Valid && overflowReport.overflowIndices == [0])
    }

    @Test("H-Q2 rejects 24 GiB UMA budget overflow and handles Int64 arithmetic overflow safely")
    func rationalE8M0UMABudgetAndOverflow() throws {
        let hugeProposal = LayerQuantScaleProposal(
            layerName: "model.layers.huge",
            elementCount: 60_000_000_000,
            bitsPerWeight: 4,
            groupSize: 32,
            proposedAbsMaxValues: [1.0, 2.0]
        )
        let budgetReport = try RationalE8M0ScaleCertifier.certify(hugeProposal)
        #expect(!budgetReport.certified && budgetReport.stage1E8M0Valid && !budgetReport.stage2BudgetValid)
        #expect(budgetReport.totalPackedBytes > RationalE8M0ScaleCertifier.defaultUMABudgetBytes)
        #expect(budgetReport.failures.contains("uma_budget_exceeded"))

        let int64Overflow = LayerQuantScaleProposal(
            layerName: "model.layers.int64_max",
            elementCount: Int64.max,
            bitsPerWeight: 8,
            groupSize: 32,
            proposedAbsMaxValues: [1.0]
        )
        let int64Report = try RationalE8M0ScaleCertifier.certify(int64Overflow)
        #expect(!int64Report.certified && int64Report.byteCountOverflow)
    }

    @Test("H-S2 MCP tools appear in tools/list without research-tools or model and dispatch subspace/challenge checks")
    func mcpSubspaceAndChallengeDispatch() async throws {
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()))
        let capturer = OutputCapturer()
        let wired = MCPServer(orchestrator: server.orchestrator) { capturer.capture($0) }

        await wired.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
        let listLine = try #require(capturer.lines.first)
        #expect(listLine.contains("surgery_certify_subspace"))
        #expect(listLine.contains("surgery_challenge_verify"))
        #expect(listLine.contains("quant_certify_e8m0"))

        try await MathFrontierCertFixtures.dispatchToolCall(
            server: wired, id: 2, name: "surgery_certify_subspace",
            arguments: ["basis": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], "deltaW": [[0.5, 0.0], [0.0, 0.5], [0.0, 0.25]], "epsilon": 0.1]
        )
        #expect(try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[1])["certified"] as? Bool == false)

        try await MathFrontierCertFixtures.dispatchToolCall(
            server: wired, id: 3, name: "surgery_certify_subspace",
            arguments: ["basis": [[2.0, 0.0], [0.0, 1.0]], "deltaW": [[0.1], [0.1]], "epsilon": 0.5]
        )
        #expect(capturer.lines[2].contains("-32602"))

        let pair = try MathFrontierCertFixtures.makeChallengeJSONPair()
        try await MathFrontierCertFixtures.dispatchToolCall(
            server: wired, id: 4, name: "surgery_challenge_verify",
            arguments: ["challenge": pair.challenge, "solution": pair.solution]
        )
        #expect(try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[3])["accepted"] as? Bool == true)

        var tampered = pair.solution
        tampered["observedPPLDelta"] = 0.99
        try await MathFrontierCertFixtures.dispatchToolCall(
            server: wired, id: 5, name: "surgery_challenge_verify",
            arguments: ["challenge": pair.challenge, "solution": tampered]
        )
        #expect(try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[4])["accepted"] as? Bool == false)
    }

    @Test("H-S2 MCP quant_certify_e8m0 dispatches single and batch E8M0 proposals cleanly")
    func mcpQuantCertifyE8M0Dispatch() async throws {
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine())) { capturer.capture($0) }

        try await MathFrontierCertFixtures.dispatchToolCall(
            server: server, id: 1, name: "quant_certify_e8m0",
            arguments: [
                "proposals": [[
                    "layerName": "layers.0.mlp",
                    "elementCount": 1024,
                    "bitsPerWeight": 4,
                    "groupSize": 32,
                    "proposedAbsMaxValues": [0.5, 2.0],
                ]],
            ]
        )
        #expect(try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[0])["certified"] as? Bool == true)

        try await MathFrontierCertFixtures.dispatchToolCall(
            server: server, id: 2, name: "quant_certify_e8m0",
            arguments: [
                "layerName": "layers.0.bad",
                "elementCount": 60_000_000_000,
                "bitsPerWeight": 4,
                "groupSize": 32,
                "proposedAbsMaxValues": [1e-40, 1.0],
            ]
        )
        #expect(try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[1])["certified"] as? Bool == false)
    }

    @Test("H-I2 basalt bench aletheia recovers pass@1 failure in round 2 under dry-run and mock endpoint")
    func aletheiaBenchCommandRecovery() async throws {
        let dryCmd = try BenchCommand.AletheiaBench.parse([
            "--problem", "Find smallest n with 2^n > 100",
            "--expected-answer", "7",
            "--initial-draft", "Guess: \\boxed{6}",
            "--candidate-revisions", "Corrected: 2^7 = 128, so \\boxed{7}",
            "--max-rounds", "3",
            "--format", "json",
            "--dry-run",
        ])
        let drySummary = try await dryCmd.execute()
        #expect(!drySummary.passAt1 && drySummary.aletheiaAtK && drySummary.accepted)
        #expect(drySummary.acceptedAtRound == 2 && drySummary.recoveryDelta == 1.0 && drySummary.totalSteps == 2)
        let encoded = try dryCmd.renderOutput(drySummary)
        #expect(try JSONDecoder().decode(AletheiaLoopSummary.self, from: Data(encoded.utf8)) == drySummary)

        let tableCmd = try BenchCommand.AletheiaBench.parse([
            "--problem", "Prove n + 0 = n",
            "--initial-draft", "theorem add_zero (n : Nat) : n + 0 = n := by sorry",
            "--candidate-revisions", "theorem add_zero (n : Nat) : n + 0 = n := by simp",
            "--format", "table",
            "--dry-run",
        ])
        let tableSummary = try await tableCmd.execute()
        #expect(!tableSummary.passAt1 && tableSummary.acceptedAtRound == 2)
        let tableText = try tableCmd.renderOutput(tableSummary)
        #expect(tableText.contains("Aletheia Loop Summary (dry-run)") && tableText.contains("revise"))

        let liveCmd = try BenchCommand.AletheiaBench.parse([
            "--problem", "Compute 6 * 7",
            "--expected-answer", "42",
            "--max-rounds", "3",
            "--endpoint", "http://127.0.0.1:8080",
        ])
        let liveSummary = try await liveCmd.execute(endpointOverride: MathFrontierCertFixtures.mockRecoveryEndpoint())
        #expect(!liveSummary.passAt1 && liveSummary.acceptedAtRound == 2)

        #expect(throws: (any Error).self) { _ = try BenchCommand.AletheiaBench.parse(["--problem", "   ", "--dry-run"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.AletheiaBench.parse(["--problem", "2+2", "--max-rounds", "0", "--dry-run"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.AletheiaBench.parse(["--problem", "2+2", "--endpoint", "ftp://localhost"]) }
    }
}

extension MathFrontierCertificatesTests {
    @Test("H-S1 and H-Q2 keep huge values and E8M0 overflows finite for strict JSONDecoder clients via MCP")
    func hugeNormAndE8M0OverflowFiniteJSON() async throws {
        let invSqrt2 = 1.0 / 2.0.squareRoot()
        let basis = [[invSqrt2, 0.0], [invSqrt2, 0.0], [0.0, 1.0], [0.0, 0.0]]
        let hugeDelta = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1e160]]
        let cert = try InvariantSubspaceCertificateCore.certify(basis: basis, deltaW: hugeDelta, epsilon: 1e161)
        #expect(cert.certified && cert.offSubspaceNorm.isFinite && cert.deltaWFrobeniusNorm.isFinite)

        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine())) { capturer.capture($0) }
        try await MathFrontierCertFixtures.dispatchToolCall(
            server: server, id: 1, name: "quant_certify_e8m0",
            arguments: [
                "layerName": "layers.0.huge",
                "elementCount": 64,
                "bitsPerWeight": 4,
                "groupSize": 32,
                "proposedAbsMaxValues": [1e39, 1.0],
            ]
        )
        let decoded = try MathFrontierCertFixtures.decodeMCPToolJSON(capturer.lines[0])
        #expect(decoded["certified"] as? Bool == false)
        let reports = try #require(decoded["reports"] as? [[String: Any]])
        let firstReportData = try JSONSerialization.data(withJSONObject: try #require(reports.first))
        let decodedReport = try JSONDecoder().decode(RationalE8M0CertificationReport.self, from: firstReportData)
        #expect(!decodedReport.certified && decodedReport.overflowIndices == [0])
        #expect(decodedReport.quantizedScales.allSatisfy { $0.isFinite })
    }
}
