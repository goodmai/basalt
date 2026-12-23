@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import Synchronization
import Testing

private actor ReceiptTestGate {
    private var arrived = false
    private var released = false
    private var arrivalWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?

    func enterAndWait() async {
        arrived = true
        arrivalWaiter?.resume()
        arrivalWaiter = nil
        if released { return }
        await withCheckedContinuation { continuation in
            releaseWaiter = continuation
        }
    }

    func waitForArrival() async {
        if arrived { return }
        await withCheckedContinuation { continuation in
            arrivalWaiter = continuation
        }
    }

    func release() {
        released = true
        releaseWaiter?.resume()
        releaseWaiter = nil
    }
}

@Suite("LabsServerReceiptLedger & LiveLabsCampaignHost server-verified receipts (#1677)")
struct LabsServerReceiptLedgerTests {
    @Test("Ledger verifies all receipt kinds, isolates FIFO bounds per kind, and rejects forged/stale/cross-principal/wrong-status entries")
    func ledgerLifecycleAndIsolation() throws {
        var ledger = LabsServerReceiptLedger(maxEntriesPerKind: 2)
        let binding = LabsReceiptBinding(ownerPrincipalID: "p1", modelID: "org/m1", modelGeneration: 3, verifiedAtMs: 1_000)

        let rT1 = ledger.recordTrainingJob(id: "t1", binding: binding, phase: .succeeded, artifactSHA256: "abc", qualityMetricScore: 0.9)
        let rB1 = ledger.recordBoardOutcome(id: "b1", binding: binding, boardKind: .chess, outcome: .firstWon, plyCount: 10)
        let rB2 = ledger.recordBoardOutcome(id: "b2", binding: binding, boardKind: .chess, outcome: .firstWon, plyCount: 12)
        let rB3 = ledger.recordBoardOutcome(id: "b3", binding: binding, boardKind: .chess, outcome: .firstWon, plyCount: 14)
        let rC1 = ledger.recordDiagnostic(id: "c1", kind: .compressionMeasurement, binding: binding, phase: .succeeded, qualityMetricScore: .nan)
        let rS1 = ledger.recordDiagnostic(id: "s1", kind: .surgeryInspection, binding: binding, phase: .succeeded, qualityMetricScore: 0.4)
        let rA1 = ledger.recordDiagnostic(id: "a1", kind: .auditEvaluation, binding: binding, phase: .cancelled)
        let rBad = ledger.recordDiagnostic(id: "bad-kind", kind: .trainingJob, binding: binding, phase: .succeeded)
        let rEmpty = ledger.recordArenaOutcome(id: "   ", binding: binding, boardKind: .nim, counts: LabsArenaCounts(wins: 1, draws: 0, losses: 0, unresolvedCount: 0), aborted: false)
        #expect(rT1 && rB1 && rB2 && rB3 && rC1 && rS1 && rA1)
        #expect(!rBad && !rEmpty)

        let trainSpec = try #require(LabsCampaignTrackCatalog.step(id: "ldb-train-adapter"))
        let trainReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "t1")
        let trainEv = try ledger.verify(request: trainReq, spec: trainSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 3)
        #expect(trainEv.qualityMetricScore == 0.9)

        let boardSpec = try #require(LabsCampaignTrackCatalog.step(id: "gf-chess-solver"))
        let evictedReq = LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "b1")
        #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try ledger.verify(request: evictedReq, spec: boardSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 3)
        }
        let keptReq = LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "b3")
        _ = try ledger.verify(request: keptReq, spec: boardSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 3)

        let compSpec = try #require(LabsCampaignTrackCatalog.step(id: "ca-quant-compare"))
        let compReq = LabsStepRecordRequest(campaignID: .compressionAlchemy, stepID: "ca-quant-compare", receiptKind: .compressionMeasurement, receiptID: "c1")
        let compEv = try ledger.verify(request: compReq, spec: compSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 3)
        #expect(compEv.qualityMetricScore == nil)

        let auditSpec = try #require(LabsCampaignTrackCatalog.step(id: "ss-defensive-audit"))
        let auditReq = LabsStepRecordRequest(campaignID: .surgeonAndShield, stepID: "ss-defensive-audit", receiptKind: .auditEvaluation, receiptID: "a1")
        #expect(throws: LabsCampaignError.receiptRejected(.cancelled)) {
            _ = try ledger.verify(request: auditReq, spec: auditSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 3)
        }

        #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try ledger.verify(request: trainReq, spec: trainSpec, principalID: "p2", modelID: "org/m1", modelGeneration: 3)
        }
        #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try ledger.verify(request: trainReq, spec: trainSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 4)
        }
        #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try ledger.verify(request: trainReq, spec: trainSpec, principalID: "p1", modelID: "org/other", modelGeneration: 3)
        }
    }

    @Test("Ledger rejects training jobs without SHA256 and arena runs with zero resolved or aborted status")
    func ledgerTerminalStatusChecks() throws {
        var ledger = LabsServerReceiptLedger()
        let binding = LabsReceiptBinding(ownerPrincipalID: "p1", modelID: "org/m1", modelGeneration: 1, verifiedAtMs: 10)
        let rNoSha = ledger.recordTrainingJob(id: "no-sha", binding: binding, phase: .succeeded, artifactSHA256: "  ")
        let rCancel = ledger.recordTrainingJob(id: "cancel-t", binding: binding, phase: .cancelled, artifactSHA256: "sha")
        let rAborted = ledger.recordArenaOutcome(id: "aborted-a", binding: binding, boardKind: .nim, counts: LabsArenaCounts(wins: 1, draws: 0, losses: 0, unresolvedCount: 0), aborted: true)
        let rUnres = ledger.recordArenaOutcome(id: "unres-a", binding: binding, boardKind: .nim, counts: LabsArenaCounts(wins: 0, draws: 0, losses: 0, unresolvedCount: 2), aborted: false)
        #expect(rNoSha && rCancel && rAborted && rUnres)

        let trainSpec = try #require(LabsCampaignTrackCatalog.step(id: "ldb-train-adapter"))
        let arenaSpec = try #require(LabsCampaignTrackCatalog.step(id: "ldb-btx-arena"))

        #expect(throws: LabsCampaignError.receiptRejected(.failed)) {
            _ = try ledger.verify(request: LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "no-sha"), spec: trainSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 1)
        }
        #expect(throws: LabsCampaignError.receiptRejected(.cancelled)) {
            _ = try ledger.verify(request: LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "cancel-t"), spec: trainSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 1)
        }
        #expect(throws: LabsCampaignError.receiptRejected(.cancelled)) {
            _ = try ledger.verify(request: LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: "aborted-a"), spec: arenaSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 1)
        }
        #expect(throws: LabsCampaignError.receiptRejected(.failed)) {
            _ = try ledger.verify(request: LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: "unres-a"), spec: arenaSpec, principalID: "p1", modelID: "org/m1", modelGeneration: 1)
        }
    }
}

extension LabsServerReceiptLedgerTests {
    @Test("LiveLabsCampaignHost verifies server-recorded training and diagnostic receipts end-to-end and rejects stale or unbound claims")
    func hostVerifiesServerRecordedReceipts() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/m1")
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")
        let modelID = await host.activeModelID()

        #expect(await host.recordTrainingJobReceipt(jobID: "job-1", phase: .succeeded, artifactSHA256: "deadbeef", qualityMetricScore: 0.72))
        #expect(await host.recordDiagnosticReceipt(evidenceID: "comp-1", kind: .compressionMeasurement, phase: .succeeded, qualityMetricScore: 4.0))
        #expect(await host.recordDiagnosticReceipt(evidenceID: "surg-1", kind: .surgeryInspection, phase: .succeeded, qualityMetricScore: 0.91))
        #expect(await host.recordDiagnosticReceipt(evidenceID: "aud-1", kind: .auditEvaluation, phase: .succeeded, qualityMetricScore: 1.0))
        #expect(!(await host.recordDiagnosticReceipt(evidenceID: "wrong-p", kind: .auditEvaluation, phase: .succeeded, principalID: "principal-b")))
        #expect(!(await host.recordDiagnosticReceipt(evidenceID: "spoof-t", kind: .trainingJob, phase: .succeeded)))

        let checks: [(LabsCampaignTrackID, String, LabsReceiptKind, String)] = [
            (.loraDoraBTX, "ldb-train-adapter", .trainingJob, "job-1"),
            (.compressionAlchemy, "ca-quant-compare", .compressionMeasurement, "comp-1"),
            (.surgeonAndShield, "ss-routing-surgery", .surgeryInspection, "surg-1"),
            (.surgeonAndShield, "ss-defensive-audit", .auditEvaluation, "aud-1"),
        ]
        for (track, step, kind, id) in checks {
            let req = LabsStepRecordRequest(campaignID: track, stepID: step, receiptKind: kind, receiptID: id)
            let evidence = try await host.verifyTerminalReceipt(request: req, principalID: "principal-a", modelID: modelID)
            #expect(evidence.receiptID == id)
            #expect(evidence.receiptKind == kind)
            await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
                _ = try await host.verifyTerminalReceipt(request: req, principalID: "principal-b", modelID: modelID)
            }
        }

        let reqAfterSwap = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "job-1")
        try await orchestrator.loadModel(path: "org/m2")
        try await orchestrator.loadModel(path: "org/m1")
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try await host.verifyTerminalReceipt(request: reqAfterSwap, principalID: "principal-a", modelID: modelID)
        }

        let unbound = LiveLabsCampaignHost(orchestrator: orchestrator)
        #expect(!(await unbound.recordTrainingJobReceipt(jobID: "u1", phase: .succeeded, artifactSHA256: "abc")))
    }

    @Test("LiveLabsCampaignHost supports injectable model arena evaluator, verifies scoreboard receipts, rejects mismatches and stale swaps")
    func hostInjectableModelArenaEvaluator() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/candidate")
        let host = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: { req, _, _, _ in
                [
                    LabsArenaPositionOutcome(positionID: req.positionIDs[0], result: .win, reason: "checkmate", plies: 12),
                    LabsArenaPositionOutcome(positionID: req.positionIDs[1], result: .draw, reason: "repetition", plies: 20),
                    LabsArenaPositionOutcome(positionID: req.positionIDs[2], result: .loss, reason: "checkmate", plies: 16),
                    LabsArenaPositionOutcome(positionID: req.positionIDs[3], result: .unresolved, reason: "ply_limit", plies: req.limits.maxPlies),
                ]
            }
        )
        let modelID = await host.activeModelID()
        let wrongModelReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .chess,
            candidateModelID: "org/wrong-model",
            baselineModelID: "org/baseline",
            positionIDs: ["p1", "p2", "p3", "p4"],
            limits: LabsArenaLimits(maxPlies: 24, moveTimeMs: 250)
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.runLocalArena(request: wrongModelReq, principalID: "principal-a")
        }

        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .chess,
            candidateModelID: modelID,
            baselineModelID: "org/baseline",
            positionIDs: ["p1", "p2", "p3", "p4"],
            limits: LabsArenaLimits(maxPlies: 24, moveTimeMs: 250)
        )
        let board = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(board.wins == 1 && board.draws == 1 && board.losses == 1 && board.unresolvedCount == 1)
        let stepReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: board.runID)
        let evidence = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: modelID)
        if case let .arenaOutcome(receipt) = evidence {
            #expect(receipt.counts == LabsArenaCounts(wins: 1, draws: 1, losses: 1, unresolvedCount: 1))
        } else {
            Issue.record("expected arenaOutcome receipt")
        }

        let badEvaluatorHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: { _, _, _, _ in
                [LabsArenaPositionOutcome(positionID: "wrong", result: .win, plies: 2)]
            }
        )
        await #expect(throws: LabsCampaignError.invalidRequest("arena_result_mismatch")) {
            _ = try await badEvaluatorHost.runLocalArena(request: req, principalID: "principal-a")
        }

        let foreignBoard = try await host.runLocalArena(request: req, principalID: "principal-b")
        let foreignReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: foreignBoard.runID)
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: foreignReq, principalID: "principal-a", modelID: modelID)
        }
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: foreignReq, principalID: "principal-b", modelID: modelID)
        }

        let gate = ReceiptTestGate()
        let staleHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: { req, _, _, _ in
                await gate.enterAndWait()
                return req.positionIDs.map { LabsArenaPositionOutcome(positionID: $0, result: .win, plies: 4) }
            }
        )
        let runTask = Task {
            try await staleHost.runLocalArena(request: req, principalID: "principal-a")
        }
        await gate.waitForArrival()
        try await orchestrator.loadModel(path: "org/other")
        await gate.release()
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try await runTask.value
        }

        let mismatchedCandidateReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .chess,
            candidateModelID: "org/wrong-candidate",
            baselineModelID: "org/baseline",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 10, moveTimeMs: 250)
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.runLocalArena(request: mismatchedCandidateReq, principalID: "principal-a")
        }
    }
}

extension LabsServerReceiptLedgerTests {
    @Test("LiveLabsCampaignHost fails closed on budget expiry during post-identity read and on incoherent alternating identities")
    func hostBudgetExpiryAndIncoherentIdentityFailClosed() async throws {
        let baseInstant = ContinuousClock.now
        let calls = Synchronization::Mutex(0)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/candidate")
        let expiredPostRead = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            arenaNow: {
                let n = calls.withLock { count in count += 1; return count }
                return n >= 4 ? baseInstant.advanced(by: .seconds(60)) : baseInstant
            },
            modelArenaEvaluator: { req, _, _, _ in
                req.positionIDs.map { LabsArenaPositionOutcome(positionID: $0, result: .win, plies: 4) }
            }
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .chess,
            candidateModelID: "org/candidate",
            baselineModelID: "org/baseline",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 10, moveTimeMs: 100)
        )
        await #expect(throws: LabsCampaignError.self) {
            _ = try await expiredPostRead.runLocalArena(request: req, principalID: "principal-a")
        }

        let probeCalls = Synchronization::Mutex(0)
        let unstableHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            identityOverride: {
                let n = probeCalls.withLock { count in count += 1; return count }
                if n <= 2 {
                    return LiveLabsCampaignHost.ModelObservationIdentity(
                        modelID: "org/candidate", modelPath: "org/candidate", modelEpoch: 1,
                        modelInfo: "", loaded: true, adapterNames: [], dkeOverlayNames: []
                    )
                }
                return LiveLabsCampaignHost.ModelObservationIdentity(
                    modelID: "org/candidate", modelPath: "org/candidate", modelEpoch: n,
                    modelInfo: "", loaded: true, adapterNames: [], dkeOverlayNames: []
                )
            }
        )
        #expect(await unstableHost.recordTrainingJobReceipt(jobID: "stable-1", phase: .succeeded, artifactSHA256: "abc"))
        #expect(!(await unstableHost.recordTrainingJobReceipt(jobID: "unstable-1", phase: .succeeded, artifactSHA256: "def")))
        let verifyReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "stable-1")
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try await unstableHost.verifyTerminalReceipt(request: verifyReq, principalID: "principal-a", modelID: "org/candidate")
        }
    }
}
