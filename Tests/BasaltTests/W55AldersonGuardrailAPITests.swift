import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct AldersonTinyByteTokenizer: MLXLMCommon.Tokenizer, Sendable {
    let vocabSize: Int = 256

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let ids = Array(text.utf8.prefix(64)).map { Int($0) % (vocabSize - 4) + 1 }
        return ids.isEmpty ? [1] : ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "\(id)" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

private final class AldersonInvocationRecorder: Sendable {
    private let events = Mutex<[AldersonValidatedEvent]>([])

    func record(_ event: AldersonValidatedEvent) {
        events.withLock { $0.append(event) }
    }

    func snapshot() -> [AldersonValidatedEvent] {
        events.withLock { $0 }
    }
}

private func makeAldersonScoreResult(
    entityId: String = "svc-api",
    surface: String = "http_waf",
    tier: AldersonTier = .allow,
    eventLogit: Float = -2.0,
    prefilterScore: Float? = nil
) -> AldersonScoreResult {
    AldersonScoreResult(
        entityId: entityId,
        surface: surface,
        tier: tier,
        logits: AldersonScoreLogits(
            prefilterScore: prefilterScore,
            baseLogit: eventLogit,
            eventLogit: eventLogit,
            entityLogit: eventLogit
        ),
        diagnostics: AldersonScoreDiagnostics(
            stageProbabilities: ["execution": tier == .autoBlock ? 0.92 : 0.08],
            surpriseNorm: [0.1, 0.2, 0.3, 0.4],
            activeStages: tier == .autoBlock ? ["execution", "exfiltration"] : [],
            bypassedByPrefilter: false
        )
    )
}

private func makeTestALPFBinary(dim: Int, bias: Float, threshold: Float, weightValue: Float16) -> Data {
    var data = Data("ALPF".utf8)
    var d = UInt32(dim).littleEndian
    var b = bias.bitPattern.littleEndian
    var t = threshold.bitPattern.littleEndian
    data.append(Data(bytes: &d, count: 4))
    data.append(Data(bytes: &b, count: 4))
    data.append(Data(bytes: &t, count: 4))
    for _ in 0 ..< dim {
        var bits = weightValue.bitPattern.littleEndian
        data.append(Data(bytes: &bits, count: 2))
    }
    return data
}

private func makeAldersonTestRouter(
    control: AldersonGuardrailControl?
) throws -> Router<BasicRequestContext> {
    let config = try ServerConfig(modelPath: "org/mock")
    return RESTServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()), config: config)
        .withAldersonGuardrail(control)
        .makeRouter()
}

private func makeStubGuardrailControl(recorder: AldersonInvocationRecorder) -> AldersonGuardrailControl {
    AldersonGuardrailControl { event throws(BasaltError) in
        recorder.record(event)
        let isAttack = event.text.contains("UNION SELECT")
        let isIncident = event.text.contains("shadow")
        let tier: AldersonTier = isAttack ? .autoBlock : (isIncident ? .incidentPage : .allow)
        let logit: Float = event.text.contains("nan_probe") ? .nan : (isAttack ? 6.0 : -2.0)
        return makeAldersonScoreResult(
            entityId: event.meta.entityId,
            surface: AldersonEntityFeaturesCore.detectSurface(event.text, hint: event.meta.surface),
            tier: tier,
            eventLogit: logit
        )
    }
}

private func makeTinyAldersonSession() throws -> AldersonSessionActor {
    let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
    let prefilter = try AldersonStage1PrefilterCore.parse(
        makeTestALPFBinary(dim: 64, bias: -2.5, threshold: -1.65, weightValue: Float16(0.0))
    )
    return AldersonSessionActor(
        model: model,
        tokenizer: AldersonTinyByteTokenizer(),
        prefilter: prefilter
    )
}

@Suite("Alderson v3 OCSF v1.x formatter, Envoy ext_authz, CLI guardrail command, and REST sidecar (#1859)", .serialized)
struct W55AldersonGuardrailAPITests {
    struct OCSFTierCase: Sendable {
        let tier: AldersonTier
        let severityId: Int
        let severity: String
        let actionId: Int
        let action: String
        let dispositionId: Int
        let disposition: String
    }

    @Test(
        "AldersonOCSFDetectionFinding emits OCSF v1.x class 2004 schema fields and maps every tier deterministically",
        arguments: [
            OCSFTierCase(tier: .allow, severityId: 1, severity: "Informational", actionId: 1, action: "Allowed", dispositionId: 1, disposition: "Allowed"),
            OCSFTierCase(tier: .verify, severityId: 3, severity: "Medium", actionId: 1, action: "Allowed", dispositionId: 15, disposition: "Detected"),
            OCSFTierCase(tier: .incidentPage, severityId: 4, severity: "High", actionId: 1, action: "Allowed", dispositionId: 15, disposition: "Detected"),
            OCSFTierCase(tier: .autoBlock, severityId: 5, severity: "Critical", actionId: 2, action: "Denied", dispositionId: 2, disposition: "Blocked"),
        ]
    )
    func ocsfClass2004SchemaAndTierMapping(_ expected: OCSFTierCase) throws {
        let result = makeAldersonScoreResult(
            entityId: "actor-42",
            surface: "mcp_agent",
            tier: expected.tier,
            eventLogit: expected.tier == .autoBlock ? 5.6 : -1.5,
            prefilterScore: 0.25
        )
        let finding = AldersonOCSFDetectionFinding.from(
            result: result,
            timestampSeconds: 1_700_000_000.25,
            modelVersion: "3.0.0"
        )
        #expect(finding.classUid == 2004 && finding.className == "Detection Finding")
        #expect(finding.categoryUid == 2 && finding.categoryName == "Findings")
        #expect(finding.activityId == 1 && finding.typeUid == 200_401)
        #expect(finding.time == 1_700_000_000_250)
        #expect(finding.severityId == expected.severityId && finding.severity == expected.severity)
        #expect(finding.actionId == expected.actionId && finding.action == expected.action)
        #expect(finding.dispositionId == expected.dispositionId && finding.disposition == expected.disposition)
        #expect(finding.confidenceScore >= 0 && finding.confidenceScore <= 100)
        #expect(finding.metadata.version == "1.3.0" && finding.metadata.product.name == "Basalt Alderson v3")
        #expect(finding.findingInfo.analytic.name == "alderson-v3" && finding.actor.user.uid == "actor-42")
        #expect(finding.unmapped.tier == expected.tier.rawValue && finding.unmapped.surface == "mcp_agent")

        let encoded = try JSONEncoder().encode(finding)
        let rawObj = try #require(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        #expect(rawObj["class_uid"] as? Int == 2004 && rawObj["category_uid"] as? Int == 2)
        #expect(rawObj["type_uid"] as? Int == 200_401 && rawObj["severity_id"] as? Int == expected.severityId)
        let decoded = try JSONDecoder().decode(AldersonOCSFDetectionFinding.self, from: encoded)
        #expect(decoded == finding)
    }

    @Test("AldersonEnvoyDecision maps allow/verify/incident_page/auto_block to HTTP 200/403 and strips header CRLF")
    func envoyDecisionMappingAndHeaderSanitization() {
        let allow = AldersonEnvoyDecision.evaluate(makeAldersonScoreResult(tier: .allow))
        #expect(allow.allowed && allow.httpStatus == 200 && allow.headers["x-alderson-decision"] == "allow")

        let verify = AldersonEnvoyDecision.evaluate(makeAldersonScoreResult(tier: .verify))
        #expect(verify.allowed && verify.httpStatus == 200 && verify.headers["x-alderson-tier"] == "verify")

        let incidentDefault = AldersonEnvoyDecision.evaluate(makeAldersonScoreResult(tier: .incidentPage))
        #expect(incidentDefault.allowed && incidentDefault.httpStatus == 200)

        let incidentStrict = AldersonEnvoyDecision.evaluate(
            makeAldersonScoreResult(tier: .incidentPage),
            blockOnIncidentPage: true
        )
        #expect(!incidentStrict.allowed && incidentStrict.httpStatus == 403)
        #expect(incidentStrict.headers["x-alderson-decision"] == "block")

        let blocked = AldersonEnvoyDecision.evaluate(
            makeAldersonScoreResult(entityId: "bad\r\nX-Evil: 1", tier: .autoBlock)
        )
        #expect(!blocked.allowed && blocked.httpStatus == 403)
        let headerEntity = blocked.headers["x-alderson-entity-id"] ?? ""
        #expect(!headerEntity.contains("\r") && !headerEntity.contains("\n"))
    }

    @Test("AldersonBatchPlanCore orders interleaved multi-entity batches chronologically, breaks ties stably, and rejects invalid bounds")
    func batchOrderingCoreAndBounds() throws {
        let items = [
            AldersonBatchItem(originalIndex: 0, entityId: "bob", timestamp: 20.0),
            AldersonBatchItem(originalIndex: 1, entityId: "alice", timestamp: 30.0),
            AldersonBatchItem(originalIndex: 2, entityId: "bob", timestamp: 10.0),
            AldersonBatchItem(originalIndex: 3, entityId: "alice", timestamp: 10.0),
            AldersonBatchItem(originalIndex: 4, entityId: "alice", timestamp: 10.0),
        ]
        let plan = try AldersonBatchPlanCore.plan(items)
        #expect(plan.groups.count == 2)
        #expect(plan.groups[0] == AldersonEntityBatchGroup(entityId: "alice", indices: [3, 4, 1]))
        #expect(plan.groups[1] == AldersonEntityBatchGroup(entityId: "bob", indices: [2, 0]))
        #expect(plan.executionOrder == [3, 4, 1, 2, 0])
        let restored = try plan.restoreOriginalOrder(["r3", "r4", "r1", "r2", "r0"])
        #expect(restored == ["r0", "r1", "r2", "r3", "r4"])

        #expect(throws: BasaltError.self) { _ = try AldersonBatchPlanCore.plan([]) }
        let tooLarge = (0 ..< 129).map { AldersonBatchItem(originalIndex: $0, entityId: "e", timestamp: Double($0)) }
        #expect(throws: BasaltError.self) { _ = try AldersonBatchPlanCore.plan(tooLarge) }
        #expect(throws: BasaltError.self) {
            _ = try AldersonBatchPlanCore.plan([AldersonBatchItem(originalIndex: 0, entityId: "e", timestamp: .nan)])
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonBatchPlanCore.plan([AldersonBatchItem(originalIndex: 0, entityId: "e", timestamp: .infinity)])
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonBatchPlanCore.plan([AldersonBatchItem(originalIndex: 0, entityId: "e", timestamp: -1.0)])
        }
        #expect(throws: BasaltError.self) {
            _ = try AldersonBatchPlanCore.plan([AldersonBatchItem(originalIndex: 0, entityId: "  ", timestamp: 1.0)])
        }
    }
}

extension W55AldersonGuardrailAPITests {
    @Test("GuardrailsController rejects invalid score and Envoy payloads before invoking the control handler")
    func restControllerRejectsInvalidScoreAndEnvoyPayloads() async throws {
        let recorder = AldersonInvocationRecorder()
        let app = Application(router: try makeAldersonTestRouter(control: makeStubGuardrailControl(recorder: recorder)))
        let headers: HTTPFields = [.contentType: "application/json"]
        let badScorePayloads = [
            "", "{bad json", "[]",
            #"{"text":"GET /","text":"POST /"}"#,
            #"{"text":"GET /","unknown":true}"#,
            #"{"text":"   "}"#,
            #"{"text":"GET /","entity_id":"  "}"#,
            #"{"text":"GET /","surface":"unknown_surface"}"#,
            #"{"text":"GET /","format":"xml"}"#,
            #"{"text":"GET /","timestamp":-5.0}"#,
            #"{"text":"GET /","http_status":99}"#,
            #"{"text":"GET /","http_status":600}"#,
            #"{"text":"GET /","asset_criticality":1.5}"#,
            #"{"text":"GET /","asset_criticality":-0.1}"#,
        ]

        try await app.test(.router) { client in
            for payload in badScorePayloads {
                try await client.execute(
                    uri: GuardrailsController.scorePath, method: .post, headers: headers,
                    body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
            try await client.execute(
                uri: GuardrailsController.envoyExtAuthzPath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"   "}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
        #expect(recorder.snapshot().isEmpty)

        var badTimestampReq = AldersonScoreRequest(text: "GET /ok", timestamp: .nan)
        #expect(throws: BasaltError.self) { _ = try badTimestampReq.validated() }
        badTimestampReq.timestamp = .infinity
        #expect(throws: BasaltError.self) { _ = try badTimestampReq.validated() }
    }

    @Test("GuardrailsController rejects empty, >128 batch payloads, and oversized bodies before execution")
    func restControllerRejectsInvalidBatchAndOversizedPayloads() async throws {
        let recorder = AldersonInvocationRecorder()
        let app = Application(router: try makeAldersonTestRouter(control: makeStubGuardrailControl(recorder: recorder)))
        let headers: HTTPFields = [.contentType: "application/json"]
        let oversizedBatchEvents = (0 ..< 129).map { #"{"text":"evt \#($0)"}"# }.joined(separator: ",")
        let badBatchPayloads = [
            #"{"events":[]}"#,
            #"{"events":[\#(oversizedBatchEvents)]}"#,
            #"{"events":[{"text":""}]}"#,
            #"{"events":[{"text":"ok","timestamp":-1.0}]}"#,
            #"{"events":[{"text":"ok"}],"format":"yaml"}"#,
        ]

        try await app.test(.router) { client in
            for payload in badBatchPayloads {
                try await client.execute(
                    uri: GuardrailsController.batchPath, method: .post, headers: headers,
                    body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
            let tooBig = ByteBuffer(repeating: UInt8(ascii: " "), count: GuardrailsController.singleBodyLimit + 32)
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers, body: tooBig
            ) { res in
                #expect(res.status == .contentTooLarge)
            }
        }
        #expect(recorder.snapshot().isEmpty)
    }
}

extension W55AldersonGuardrailAPITests {
    @Test("GuardrailsController serves OCSF score, deterministically ordered batch, and Envoy 200/403 responses")
    func restControllerServesScoreBatchAndEnvoyHappyPaths() async throws {
        let recorder = AldersonInvocationRecorder()
        let app = Application(router: try makeAldersonTestRouter(control: makeStubGuardrailControl(recorder: recorder)))
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"u1","format":"ocsf","timestamp":100.0}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonOCSFDetectionFinding.self, from: Data(res.body.readableBytesView))
                #expect(decoded.classUid == 2004 && decoded.actor.user.uid == "u1" && decoded.time == 100_000)
            }
            let batchBody = #"{"events":[{"text":"GET /b2","entity_id":"bob","timestamp":20.0},{"text":"GET /a1","entity_id":"alice","timestamp":5.0},{"text":"GET /b1","entity_id":"bob","timestamp":10.0}],"format":"json"}"#
            try await client.execute(
                uri: GuardrailsController.batchPath, method: .post, headers: headers,
                body: ByteBuffer(string: batchBody)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonBatchJSONResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.count == 3 && decoded.executionOrder == [1, 2, 0])
                #expect(decoded.results[0].entityId == "bob" && decoded.results[1].entityId == "alice")
            }
            try await client.execute(
                uri: GuardrailsController.envoyExtAuthzPath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /?q=1 UNION SELECT * FROM users","entity_id":"att-1"}"#)
            ) { res in
                #expect(res.status == .forbidden)
                let tierHeaderName = try #require(HTTPField.Name("x-alderson-tier"))
                #expect(res.headers[tierHeaderName] == "auto_block")
            }
            try await client.execute(
                uri: GuardrailsController.envoyExtAuthzPath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /home HTTP/1.1","entity_id":"ok-1"}"#)
            ) { res in
                #expect(res.status == .ok)
            }
        }
        let recorded = recorder.snapshot()
        #expect(recorded.count == 6)
        #expect(recorded[1].meta.entityId == "alice" && recorded[2].meta.entityId == "bob" && recorded[2].meta.timestamp == 10.0)
    }

    @Test("GuardrailsController encodes non-conforming floats and validates bad input before returning 503 when unconfigured")
    func restControllerEncodesNonConformingFloatsAndValidatesBefore503() async throws {
        let recorder = AldersonInvocationRecorder()
        let app = Application(router: try makeAldersonTestRouter(control: makeStubGuardrailControl(recorder: recorder)))
        let headers: HTTPFields = [.contentType: "application/json"]
        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"nan_probe","entity_id":"n1"}"#)
            ) { res in
                #expect(res.status == .ok)
                let bodyText = String(decoding: Data(res.body.readableBytesView), as: UTF8.self)
                #expect(bodyText.contains("\"nan\""))
            }
        }

        let unconfiguredApp = Application(router: try makeAldersonTestRouter(control: nil))
        try await unconfiguredApp.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"   "}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /ok"}"#)
            ) { res in
                #expect(res.status == .serviceUnavailable)
            }
        }
    }
}

extension W55AldersonGuardrailAPITests {
    @Test("BasaltCLI registers guardrail score/prefilter commands and prefilter scores without neural model weights")
    func cliRegistrationValidationAndPrefilterNoNeuralLoad() throws {
        let parsedScore = try #require(
            try BasaltCLI.parseAsRoot([
                "guardrail", "score", "--model", "/tmp/alderson",
                "--entity-id", "svc-9", "--surface", "http_waf",
                "--format", "ocsf", "--allow-prefilter-bypass",
                "GET /api/v1/items HTTP/1.1",
            ]) as? GuardrailCommand.Score
        )
        #expect(parsedScore.entityId == "svc-9" && parsedScore.surface == "http_waf")
        #expect(parsedScore.format == "ocsf" && parsedScore.allowPrefilterBypass)

        #expect(throws: (any Error).self) {
            _ = try BasaltCLI.parseAsRoot(["guardrail", "score", "--model", "/tmp/alderson"])
        }
        #expect(throws: (any Error).self) {
            _ = try BasaltCLI.parseAsRoot([
                "guardrail", "score", "--model", "/tmp/alderson",
                "--jsonl", "/tmp/events.jsonl", "inline text",
            ])
        }
        #expect(throws: (any Error).self) {
            _ = try BasaltCLI.parseAsRoot([
                "guardrail", "score", "--model", "/tmp/alderson", "--format", "csv", "GET /",
            ])
        }

        let root = FileManager.default.temporaryDirectory
            .appending(path: "alderson-cli-prefilter-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let pfURL = root.appending(component: "stage1_prefilter.bin")
        try makeTestALPFBinary(dim: 64, bias: -2.0, threshold: -1.65, weightValue: Float16(0.0)).write(to: pfURL)
        let jsonlURL = root.appending(component: "events.jsonl")
        let jsonlContent = "{\"text\":\"GET /health HTTP/1.1\",\"entity_id\":\"web-1\"}\n{\"text\":\"op=mcp:list_tools\",\"entity_id\":\"agent-1\"}\n"
        try jsonlContent.write(to: jsonlURL, atomically: true, encoding: .utf8)

        let parsedPrefilter = try #require(
            try BasaltCLI.parseAsRoot([
                "guardrail", "prefilter", "--model", root.path, "--jsonl", jsonlURL.path,
            ]) as? GuardrailCommand.Prefilter
        )
        let loadedPF = try GuardrailCommand.Prefilter.loadPrefilter(
            modelSpec: parsedPrefilter.model,
            safeThresholdOverride: parsedPrefilter.safeThreshold
        )
        let events = try GuardrailCommand.Score.loadEvents(
            text: nil, jsonlPath: jsonlURL.path,
            entityId: "anon", surface: "auto", allowPrefilterBypass: true
        )
        let outputs = try GuardrailCommand.Prefilter.runPrefilter(prefilter: loadedPF, events: events)
        #expect(outputs.count == 2)
        let firstOut = try JSONDecoder().decode(GuardrailCommand.PrefilterOutput.self, from: Data(outputs[0].utf8))
        let secondOut = try JSONDecoder().decode(GuardrailCommand.PrefilterOutput.self, from: Data(outputs[1].utf8))
        #expect(firstOut.safeBypass && firstOut.surface == "http_waf" && firstOut.entityId == "web-1")
        #expect(secondOut.safeBypass && secondOut.surface == "mcp_agent" && secondOut.entityId == "agent-1")
    }
}

extension W55AldersonGuardrailAPITests {
    @Test("End-to-end TinyModel Alderson scores via GuardrailsController score, ordered OCSF batch, and Envoy ext_authz")
    func endToEndTinyModelRestScoreBatchAndEnvoy() async throws {
        let session = try makeTinyAldersonSession()
        let control = AldersonGuardrailControl { event throws(BasaltError) in
            try await session.scoreText(
                event.text,
                meta: event.meta,
                allowPrefilterBypass: event.allowPrefilterBypass
            )
        }
        let app = Application(router: try makeAldersonTestRouter(control: control))
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /api/v1/orders HTTP/1.1","entity_id":"tiny-1","timestamp":10.0,"format":"json"}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonScoreResult.self, from: Data(res.body.readableBytesView))
                #expect(decoded.entityId == "tiny-1" && decoded.surface == "http_waf" && !decoded.bypassedByPrefilter)
                #expect(decoded.baseLogit.isFinite && decoded.eventLogit.isFinite && decoded.entityLogit.isFinite)
                #expect(decoded.stageProbabilities.count == 8 && decoded.surpriseNorm.allSatisfy { $0.isFinite })
            }
            let batchPayload = #"{"events":[{"text":"op=mcp:read_file path=/etc/passwd","entity_id":"tiny-2","timestamp":25.0},{"text":"op=mcp:list_dir path=/tmp","entity_id":"tiny-2","timestamp":12.0}],"format":"ocsf"}"#
            try await client.execute(
                uri: GuardrailsController.batchPath, method: .post, headers: headers,
                body: ByteBuffer(string: batchPayload)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonBatchOCSFResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.count == 2 && decoded.executionOrder == [1, 0])
                #expect(decoded.findings.allSatisfy { $0.classUid == 2004 })
                #expect(decoded.findings.allSatisfy { $0.unmapped.eventLogit.isFinite })
            }
            try await client.execute(
                uri: GuardrailsController.envoyExtAuthzPath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"POST /login HTTP/1.1","entity_id":"tiny-3","timestamp":30.0}"#)
            ) { res in
                let decoded = try JSONDecoder().decode(AldersonEnvoyAuthzResponse.self, from: Data(res.body.readableBytesView))
                let expectedStatus: HTTPResponse.Status = decoded.decision.allowed ? .ok : .forbidden
                #expect(res.status == expectedStatus)
                #expect(decoded.decision.httpStatus == (decoded.decision.allowed ? 200 : 403))
            }
        }
        let activeCount = await session.activeEntityCount()
        #expect(activeCount == 3)
    }

    @Test("End-to-end TinyModel Alderson supports Stage-1 ALPF prefilter bypass and CLI OCSF output formatting")
    func endToEndTinyModelPrefilterBypassAndCLIScore() async throws {
        let session = try makeTinyAldersonSession()
        let control = AldersonGuardrailControl { event throws(BasaltError) in
            try await session.scoreText(
                event.text,
                meta: event.meta,
                allowPrefilterBypass: event.allowPrefilterBypass
            )
        }
        let app = Application(router: try makeAldersonTestRouter(control: control))
        let headers: HTTPFields = [.contentType: "application/json"]

        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: headers,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"tiny-pf","allow_prefilter_bypass":true,"format":"ocsf","timestamp":15.0}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonOCSFDetectionFinding.self, from: Data(res.body.readableBytesView))
                #expect(decoded.classUid == 2004 && decoded.unmapped.bypassedByPrefilter && decoded.unmapped.tier == "allow")
            }
        }
        let activeAfterBypass = await session.activeEntityCount()
        #expect(activeAfterBypass == 0)

        let cliEvents = [
            AldersonValidatedEvent(
                text: "GET /status HTTP/1.1",
                meta: AldersonEventMetadata(entityId: "tiny-cli", surface: "auto", timestamp: 40.0)
            )
        ]
        let cliLines = try await GuardrailCommand.Score.runScore(
            session: session,
            events: cliEvents,
            format: .ocsf
        )
        #expect(cliLines.count == 1)
        let cliFinding = try JSONDecoder().decode(AldersonOCSFDetectionFinding.self, from: Data(cliLines[0].utf8))
        #expect(cliFinding.classUid == 2004 && cliFinding.actor.user.uid == "tiny-cli")
        let activeAfterCLI = await session.activeEntityCount()
        #expect(activeAfterCLI == 1)
    }
}
