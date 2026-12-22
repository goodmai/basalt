@testable import BasaltApp
import BasaltAppCore
@testable import BasaltCLI
import BasaltCore
import Foundation
import SwiftUI
import Synchronization
import Testing

private actor InMemorySurgeryBackend: ProSurgeryBackend {
    var modelID = "org/model-a"
    var modelLoaded = true
    var modelGeneration: UInt64 = 1
    var baseWeightRevision = "rev-a-1"
    var ledger = SurgeryOverlayLedger()
    var overlayCommits: [UInt64: SurgeryOverlayCommit] = [:]
    var applyCount = 0
    var gateCount = 0
    var undoCount = 0
    var simulateLostAckOnNextApply = false
    var simulateLostGateReply = false
    var simulateAmbiguousCommit = false
    var simulateMismatchedAppliedEntry = false
    var simulateUnchangedUndoSnapshot = false
    var simulateUncertainNonCommit = false
    var pauseApplyOnce = false
    private var applyPausedWaiter: CheckedContinuation<Void, Never>?
    private var applyResumeGate: CheckedContinuation<Void, Never>?
    private var isPausedInApply = false
    var nextGateKL: Double = 0.01
    var intervalID: UInt64 = 1
    var activeScaleProduct: Double = 1.0

    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState {
        ProObservabilityEngineState(
            modelID: modelID,
            modelLoaded: modelLoaded,
            modelGeneration: modelGeneration,
            baseWeightRevision: baseWeightRevision,
            currentOverlayID: ledger.top?.id,
            activeOverlays: ledger.entries
        ).withOverlayCommits(overlayCommits)
    }

    func switchModel(to id: String, revision: String, preserveOverlayID: Bool = false) {
        modelID = id
        modelGeneration &+= 1
        baseWeightRevision = revision
        ledger = SurgeryOverlayLedger()
        overlayCommits = [:]
        activeScaleProduct = 1.0
        intervalID = 1
        if preserveOverlayID {
            let entry = try? ledger.apply(SurgeryDraft(kind: .weightsDelta, target: "layers.0.mlp", scale: 1.05))
            if let entry {
                overlayCommits[entry.id] = SurgeryOverlayCommit(planID: "foreign-plan", ownerSessionID: "foreign::s")
            }
        }
    }

    func setSimulateLostAck(_ flag: Bool) { simulateLostAckOnNextApply = flag }
    func setSimulateLostGateReply(_ flag: Bool) { simulateLostGateReply = flag }
    func setSimulateAmbiguousCommit(_ flag: Bool) { simulateAmbiguousCommit = flag }
    func setSimulateMismatchedAppliedEntry(_ flag: Bool) { simulateMismatchedAppliedEntry = flag }
    func setSimulateUnchangedUndoSnapshot(_ flag: Bool) { simulateUnchangedUndoSnapshot = flag }
    func setSimulateUncertainNonCommit(_ flag: Bool) { simulateUncertainNonCommit = flag }
    func setPauseApplyOnce(_ flag: Bool) { pauseApplyOnce = flag }
    func setNextGateKL(_ kl: Double) { nextGateKL = kl }

    func waitUntilApplyPaused() async {
        if isPausedInApply { return }
        await withCheckedContinuation { continuation in
            applyPausedWaiter = continuation
        }
    }

    func resumePausedApply() {
        isPausedInApply = false
        let waiter = applyResumeGate
        applyResumeGate = nil
        waiter?.resume()
    }

    private func verifyPrecondition(_ precondition: SurgeryMutationPrecondition, requireOverlay: Bool) throws(ProSurgeryError) {
        guard modelLoaded else { throw .invalidRequest("model_not_loaded") }
        guard modelID == precondition.modelID, modelGeneration == precondition.modelGeneration else {
            throw .generationMismatch(expected: precondition.modelGeneration, actual: modelGeneration)
        }
        guard baseWeightRevision == precondition.baseWeightRevision else {
            throw .revisionMismatch(expected: precondition.baseWeightRevision, actual: baseWeightRevision)
        }
        guard ledger.top?.id == precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: precondition.expectedOverlayID, actual: ledger.top?.id)
        }
        if requireOverlay, let id = precondition.expectedOverlayID {
            guard let commit = overlayCommits[id],
                  commit.planID == precondition.planID,
                  commit.ownerSessionID == precondition.ownerSessionID else {
                throw .sessionMismatch
            }
        }
    }

    func applyOverlay(
        plan: SurgeryPlanToken,
        draft: SurgeryDraft,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry {
        if pauseApplyOnce {
            pauseApplyOnce = false
            isPausedInApply = true
            let pausedWaiter = applyPausedWaiter
            applyPausedWaiter = nil
            pausedWaiter?.resume()
            await withCheckedContinuation { continuation in
                applyResumeGate = continuation
            }
        }
        try verifyPrecondition(precondition, requireOverlay: false)
        applyCount += 1
        if simulateUncertainNonCommit {
            simulateUncertainNonCommit = false
            throw .uncertainReconcileRequired(planID: plan.planID)
        }
        let entry: SurgeryOverlayEntry
        do throws(SurgeryValidationError) {
            entry = try ledger.apply(draft)
        } catch {
            throw .invalidRequest(error.errorKey)
        }
        if !simulateAmbiguousCommit {
            overlayCommits[entry.id] = SurgeryOverlayCommit(
                planID: precondition.planID,
                ownerSessionID: precondition.ownerSessionID
            )
        }
        simulateAmbiguousCommit = false
        activeScaleProduct *= draft.scale
        intervalID &+= 1
        if simulateMismatchedAppliedEntry {
            simulateMismatchedAppliedEntry = false
            return SurgeryOverlayEntry(id: entry.id, kind: entry.kind, target: "layers.99.wrong", scale: entry.scale, note: entry.note)
        }
        if simulateLostAckOnNextApply {
            simulateLostAckOnNextApply = false
            throw .uncertainReconcileRequired(planID: plan.planID)
        }
        return entry
    }

    func runGateCheck(
        precondition: SurgeryMutationPrecondition,
        thresholdKL: Double
    ) async throws(ProSurgeryError) -> SurgeryGateOutcome {
        try verifyPrecondition(precondition, requireOverlay: true)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: nil, actual: ledger.top?.id)
        }
        gateCount += 1
        let updated: SurgeryOverlayEntry
        do {
            updated = try ledger.recordGateCheck(
                id: overlayID,
                maxKL: nextGateKL,
                threshold: thresholdKL,
                summary: "kl=\(nextGateKL)"
            )
        } catch {
            throw .overlayMismatch(expected: ledger.top?.id, actual: overlayID)
        }
        if simulateLostGateReply {
            simulateLostGateReply = false
            throw .uncertainReconcileRequired(planID: precondition.planID)
        }
        return updated.gate
    }

    func undoOverlay(precondition: SurgeryMutationPrecondition) async throws(ProSurgeryError) -> ProObservabilityEngineState {
        try verifyPrecondition(precondition, requireOverlay: true)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .staleUndo(expected: ledger.top?.id, requested: 0)
        }
        undoCount += 1
        if simulateUnchangedUndoSnapshot {
            simulateUnchangedUndoSnapshot = false
            return try await liveEngineState()
        }
        do {
            let removed = try ledger.undo(id: overlayID)
            overlayCommits.removeValue(forKey: overlayID)
            activeScaleProduct /= removed.scale
            intervalID &+= 1
            return try await liveEngineState()
        } catch {
            throw .staleUndo(expected: ledger.top?.id, requested: overlayID)
        }
    }
}

extension InMemorySurgeryBackend {
    func replayFixedPrompt(_ prompt: String) -> (output: String, intervalID: UInt64, counters: [ObservabilityCounter]) {
        let baseHash = CanonicalManifestDigest.sha256Hex(of: Data(prompt.utf8)).prefix(8)
        let scaled = String(format: "%.3f", activeScaleProduct)
        let output = "replay:\(modelID):\(baseHash):scale=\(scaled)"
        let counters = [
            ObservabilityCounter.measured(
                id: "roofline.decode_tok_s",
                category: .roofline,
                labelKey: "pro.counter.decode_tok_s",
                value: 84.5 * activeScaleProduct,
                unit: "tok/s"
            ),
            ObservabilityCounter.unavailable(
                id: "hardware.ane_util",
                category: .roofline,
                labelKey: "pro.counter.ane_util",
                unit: "%",
                reason: "hardware_counter_absent"
            ),
        ]
        return (output, intervalID, counters)
    }
}

private func expectAccepted(_ value: Bool) { #expect(value) }
private func expectRejected(_ value: Bool) { #expect(!value) }

@Suite("Pro observability ribbon reducer and redaction (#1675)")
struct ProObservabilityRibbon1675Tests {
    @Test("Two layers of the same step keep distinct composite IDs and new generation accepts repeated steps")
    func multiLayerAndNewGeneration() {
        var reducer = TokenRoutingRibbonReducer()
        let pGen1 = RibbonPartitionKey(principalID: "acct1", sessionID: "acct1::s1", modelID: "model-a", modelGeneration: 1)
        let ep1 = reducer.activate(partition: pGen1)
        let scope1 = RoutingSampleScope(sessionID: "acct1::s1", intervalID: 1, modelGeneration: 1, timestampMs: 100)
        let s0L0 = RedactedRoutingSample(
            scope: scope1, location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [1, 3], expertLoadBuckets: [0.6, 0.4]
        )
        let s0L1 = RedactedRoutingSample(
            scope: scope1, location: RoutingSampleLocation(step: 0, layer: 1),
            activeExpertIDs: [2, 5], expertLoadBuckets: [0.7, 0.3]
        )
        #expect(s0L0.id != s0L1.id)
        expectAccepted(reducer.ingest(s0L0, partition: pGen1, subscriptionEpoch: ep1))
        expectAccepted(reducer.ingest(s0L1, partition: pGen1, subscriptionEpoch: ep1))
        expectRejected(reducer.ingest(s0L0, partition: pGen1, subscriptionEpoch: ep1))
        #expect(reducer.feed().samples.count == 2)

        let pGen2 = RibbonPartitionKey(principalID: "acct1", sessionID: "acct1::s1", modelID: "model-a", modelGeneration: 2)
        let ep2 = reducer.activate(partition: pGen2)
        let nextGenStep0 = RedactedRoutingSample(
            scope: RoutingSampleScope(sessionID: "acct1::s1", intervalID: 1, modelGeneration: 2, timestampMs: 200),
            location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [4]
        )
        expectAccepted(reducer.ingest(nextGenStep0, partition: pGen2, subscriptionEpoch: ep2))
        #expect(reducer.feed().modelGeneration == 2)
        #expect(reducer.feed().samples.count == 1)
        expectRejected(reducer.ingest(s0L0, partition: pGen1, subscriptionEpoch: ep1))
    }

    @Test("Reconnect on identical partition bumps epoch and drops late packet with intervalID 999")
    func identicalPartitionReconnectDropsLateHighInterval() {
        var reducer = TokenRoutingRibbonReducer()
        let partition = RibbonPartitionKey(principalID: "p1", sessionID: "p1::s1", modelID: "model-a", modelGeneration: 1)
        let epoch1 = reducer.activate(partition: partition)
        let firstFeed = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "p1::s1", intervalID: 50, modelID: "model-a", modelGeneration: 1),
            samples: [
                RedactedRoutingSample(
                    scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 50, modelGeneration: 1, timestampMs: 100),
                    location: RoutingSampleLocation(step: 0, layer: 0),
                    activeExpertIDs: [0]
                ),
            ]
        )
        expectAccepted(reducer.applyFeed(firstFeed, principalID: "p1", subscriptionEpoch: epoch1))
        #expect(reducer.lastIntervalID == 50)

        let epoch2 = reducer.activate(partition: partition)
        #expect(epoch2 == epoch1 + 1)
        #expect(reducer.lastIntervalID == 0)

        let newEpochFeed = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "p1::s1", intervalID: 1, modelID: "model-a", modelGeneration: 1),
            samples: [
                RedactedRoutingSample(
                    scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 1, modelGeneration: 1, timestampMs: 200),
                    location: RoutingSampleLocation(step: 0, layer: 0),
                    activeExpertIDs: [2]
                ),
            ]
        )
        expectAccepted(reducer.applyFeed(newEpochFeed, principalID: "p1", subscriptionEpoch: epoch2))
        #expect(reducer.lastIntervalID == 1)

        let lateOldEpoch999 = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "p1::s1", intervalID: 999, modelID: "model-a", modelGeneration: 1),
            samples: [
                RedactedRoutingSample(
                    scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 999, modelGeneration: 1, timestampMs: 300),
                    location: RoutingSampleLocation(step: 1, layer: 0),
                    activeExpertIDs: [9]
                ),
            ]
        )
        expectRejected(reducer.applyFeed(lateOldEpoch999, principalID: "p1", subscriptionEpoch: epoch1))
        #expect(reducer.lastIntervalID == 1)
        #expect(reducer.feed().samples.count == 1)
        #expect(reducer.feed().samples[0].activeExpertIDs == [2])
    }

    private func makeSingleSampleFeed(
        partition: RibbonPartitionKey,
        intervalID: UInt64,
        expertID: Int,
        timestampMs: Int64
    ) -> TokenRoutingRibbonFeed {
        let sample = RedactedRoutingSample(
            scope: RoutingSampleScope(
                sessionID: partition.sessionID,
                intervalID: intervalID,
                modelGeneration: partition.modelGeneration,
                timestampMs: timestampMs
            ),
            location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [expertID]
        )
        return TokenRoutingRibbonFeed(
            principalID: partition.principalID,
            header: RibbonFeedHeader(
                sessionID: partition.sessionID,
                intervalID: intervalID,
                modelID: partition.modelID,
                modelGeneration: partition.modelGeneration
            ),
            samples: [sample]
        )
    }

    @Test("Partition switches A to B with reset counters, A to B to A, and account switches require explicit activation")
    func partitionSwitchesAndResetCounters() {
        var reducer = TokenRoutingRibbonReducer()
        let pA1 = RibbonPartitionKey(principalID: "p1", sessionID: "p1::s1", modelID: "model-a", modelGeneration: 1)
        let epA1 = reducer.activate(partition: pA1)
        let feedA = makeSingleSampleFeed(partition: pA1, intervalID: 50, expertID: 0, timestampMs: 500)
        expectAccepted(reducer.applyFeed(feedA, principalID: "p1", subscriptionEpoch: epA1))

        let pB2 = RibbonPartitionKey(principalID: "p1", sessionID: "p1::s1", modelID: "model-b", modelGeneration: 2)
        let feedB = makeSingleSampleFeed(partition: pB2, intervalID: 1, expertID: 2, timestampMs: 600)
        expectRejected(reducer.applyFeed(feedB, principalID: "p1", subscriptionEpoch: epA1))

        let epB2 = reducer.activate(partition: pB2)
        expectAccepted(reducer.applyFeed(feedB, principalID: "p1", subscriptionEpoch: epB2))
        #expect(reducer.lastIntervalID == 1)

        let pA3 = RibbonPartitionKey(principalID: "p1", sessionID: "p1::s1", modelID: "model-a", modelGeneration: 3)
        let epA3 = reducer.activate(partition: pA3)
        let feedAReload = makeSingleSampleFeed(partition: pA3, intervalID: 1, expertID: 1, timestampMs: 700)
        expectAccepted(reducer.applyFeed(feedAReload, principalID: "p1", subscriptionEpoch: epA3))
        expectRejected(reducer.applyFeed(feedA, principalID: "p1", subscriptionEpoch: epA1))
        expectRejected(reducer.applyFeed(feedA, principalID: "p1", subscriptionEpoch: epA3))

        let pAccount2 = RibbonPartitionKey(principalID: "p2", sessionID: "p2::s2", modelID: "model-a", modelGeneration: 3)
        let epAcct2 = reducer.activate(partition: pAccount2)
        let feedAcct2 = makeSingleSampleFeed(partition: pAccount2, intervalID: 1, expertID: 7, timestampMs: 800)
        expectAccepted(reducer.applyFeed(feedAcct2, principalID: "p2", subscriptionEpoch: epAcct2))
        #expect(reducer.activePartition == pAccount2)
    }
}

extension ProObservabilityRibbon1675Tests {
    @Test("Feed rejects any sample whose sessionID, intervalID, or modelGeneration mismatches envelope")
    func sampleEnvelopeMismatchRejected() {
        var reducer = TokenRoutingRibbonReducer()
        let partition = RibbonPartitionKey(principalID: "p1", sessionID: "s1", modelID: "m1", modelGeneration: 1)
        let epoch = reducer.activate(partition: partition)
        let badSamples = [
            RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "wrong-session", intervalID: 5, modelGeneration: 1, timestampMs: 10),
                location: RoutingSampleLocation(step: 0, layer: 0), activeExpertIDs: [0]
            ),
            RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 4, modelGeneration: 1, timestampMs: 10),
                location: RoutingSampleLocation(step: 0, layer: 0), activeExpertIDs: [0]
            ),
            RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 5, modelGeneration: 2, timestampMs: 10),
                location: RoutingSampleLocation(step: 0, layer: 0), activeExpertIDs: [0]
            ),
        ]
        for bad in badSamples {
            let feed = TokenRoutingRibbonFeed(
                principalID: "p1",
                header: RibbonFeedHeader(sessionID: "s1", intervalID: 5, modelID: "m1", modelGeneration: 1, intervalMs: 500),
                samples: [bad]
            )
            expectRejected(reducer.applyFeed(feed, principalID: "p1", subscriptionEpoch: epoch))
        }
        #expect(reducer.feed().samples.isEmpty)
    }

    @Test("Overflow above 256 samples, expert count above 16, and 64 KiB serialized cap are bounded")
    func boundedSamplesExpertsAndByteCap() {
        var reducer = TokenRoutingRibbonReducer()
        let partition = RibbonPartitionKey(principalID: "p1", sessionID: "s1", modelID: "m1", modelGeneration: 1)
        let epoch = reducer.activate(partition: partition)
        let manyExperts = Array(0 ..< 32)
        for step in 0 ..< 300 {
            let sample = RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 1, modelGeneration: 1, timestampMs: Int64(step)),
                location: RoutingSampleLocation(step: step, layer: 0),
                activeExpertIDs: manyExperts,
                expertLoadBuckets: Array(repeating: 0.123456, count: 32)
            )
            _ = reducer.ingest(sample, partition: partition, subscriptionEpoch: epoch)
        }
        let feed = reducer.feed()
        #expect(feed.samples.count <= TokenRoutingRibbonFeed.maxSamples)
        #expect(feed.droppedOverflowCount >= 44)
        #expect(feed.samples.allSatisfy { $0.activeExpertIDs.count <= TokenRoutingRibbonFeed.maxExpertsPerSample })
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: feed) <= TokenRoutingRibbonFeed.maxSerializedBytes)

        var heavyReducer = TokenRoutingRibbonReducer()
        let heavyEpoch = heavyReducer.activate(partition: partition)
        let wideAvailability = Dictionary(uniqueKeysWithValues: (0 ..< 40).map { ("hardware.metric.name.\($0)", true) })
        for step in 0 ..< 120 {
            let sample = RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 2, modelGeneration: 1, timestampMs: Int64(step)),
                location: RoutingSampleLocation(step: step, layer: 0),
                activeExpertIDs: [1, 2, 3],
                counterAvailability: wideAvailability
            )
            _ = heavyReducer.ingest(sample, partition: partition, subscriptionEpoch: heavyEpoch)
        }
        let heavyFeed = heavyReducer.feed()
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: heavyFeed) <= TokenRoutingRibbonFeed.maxSerializedBytes)
        #expect(heavyFeed.droppedOverflowCount > 0)
    }

    @Test("Absent counters never fabricate zero and CLI mirror redacts prompts, paths, and credentials")
    func absentCountersAndRedaction() throws {
        let absent = ObservabilityCounter(
            id: "hardware.ane_util", category: .roofline, labelKey: "pro.counter.ane", unit: "%",
            measurement: ObservabilityCounterValue(value: 0.0, available: false)
        )
        #expect(!absent.available)
        #expect(absent.value == nil)
        #expect(absent.unavailableReason != nil)

        let rawCLI = "Basalt serve --model /Users/alice/models/secret --api-key sk-live-999 --prompt \"top secret\" token=abc123"
        let redacted = ProObservabilityRedactor.redactCLIMirror(rawCLI)
        #expect(!redacted.contains("/Users/alice"))
        #expect(!redacted.contains("sk-live-999"))
        #expect(!redacted.contains("abc123"))
        #expect(redacted.contains("[REDACTED]"))

        let sample = RedactedRoutingSample(
            scope: RoutingSampleScope(sessionID: "s1", intervalID: 1, modelGeneration: 1, timestampMs: 1),
            location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [1]
        )
        let encoded = try String(decoding: JSONEncoder().encode(sample), as: UTF8.self)
        #expect(!encoded.contains("prompt"))
        #expect(!encoded.contains("token"))
    }
}

@Suite("Pro surgery owner actor lifecycle and replay parity (#1675)")
struct ProSurgeryOwner1675Tests {
    @Test("A to B to A switch rejects plan from first A and second plan in one generation fails after first applies")
    func switchAndCompetingPlansRejected() async throws {
        let backend = InMemorySurgeryBackend()
        let owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 10_000 })

        let planA1 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        let planA2 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.1.mlp", scale: 0.9)
        )

        let applied1 = try await owner.applyPlan(
            SurgeryApplyRequest(
                planID: planA1.planID, sessionID: "p1::s1",
                canonicalOperationDigest: planA1.canonicalOperationDigest, confirmApply: true
            )
        )
        #expect(applied1.state == .appliedPendingGate)
        #expect(applied1.appliedOverlayID == 1)

        await #expect(throws: ProSurgeryError.overlayMismatch(expected: nil, actual: 1)) {
            _ = try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: planA2.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: planA2.canonicalOperationDigest, confirmApply: true
                )
            )
        }

        let planBeforeSwitch = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.2.mlp", scale: 1.1)
        )
        await backend.switchModel(to: "org/model-b", revision: "rev-b-1")
        await backend.switchModel(to: "org/model-a", revision: "rev-a-2")

        await #expect(throws: ProSurgeryError.generationMismatch(expected: 1, actual: 3)) {
            _ = try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: planBeforeSwitch.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: planBeforeSwitch.canonicalOperationDigest, confirmApply: true
                )
            )
        }
    }

    @Test("Lost acknowledgement reconciles read-only without re-applying and failed gate stays reversible")
    func lostAckReconcileFailedGateAndFixedPromptReplay() async throws {
        let backend = InMemorySurgeryBackend()
        let owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 20_000 })

        let before = await backend.replayFixedPrompt("fixed parity prompt")
        let plan = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.5)
        )
        await backend.setSimulateLostAck(true)
        await #expect(throws: ProSurgeryError.uncertainReconcileRequired(planID: plan.planID)) {
            _ = try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: plan.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
                )
            )
        }

        let reconciled = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        #expect(reconciled.state == .appliedPendingGate)
        #expect(reconciled.appliedOverlayID == 1)
        #expect(reconciled.reversible)
        #expect(await backend.applyCount == 1)

        let during = await backend.replayFixedPrompt("fixed parity prompt")
        #expect(during.output != before.output)
        #expect(during.intervalID > before.intervalID)
        #expect(during.counters[0].available)
        #expect(!during.counters[1].available && during.counters[1].value == nil)

        await backend.setNextGateKL(0.25)
        let failedGate = try await owner.runGate(
            SurgeryGateRequest(planID: plan.planID, sessionID: "p1::s1", overlayID: 1, maxKLThreshold: 0.05)
        )
        #expect(failedGate.state == .gateFailedReversible)
        #expect(failedGate.reversible)
        #expect(failedGate.gate?.status == .failed)

        let undone = try await owner.undo(
            SurgeryUndoRequest(
                sessionID: "p1::s1", overlayID: 1,
                expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
            )
        )
        #expect(undone.state == .undone)
        #expect(!undone.reversible)

        await #expect(throws: ProSurgeryError.staleUndo(expected: nil, requested: 1)) {
            _ = try await owner.undo(
                SurgeryUndoRequest(
                    sessionID: "p1::s1", overlayID: 1,
                    expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
                )
            )
        }

        let after = await backend.replayFixedPrompt("fixed parity prompt")
        #expect(after.output == before.output)
    }

    private static func makeFixtureSnapshot() -> ProObservabilitySnapshot {
        let initialFeed = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "p1::s1", intervalID: 1, modelID: "org/model-a", modelGeneration: 1),
            samples: [
                RedactedRoutingSample(
                    scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 1, modelGeneration: 1, timestampMs: 100),
                    location: RoutingSampleLocation(step: 0, layer: 0),
                    activeExpertIDs: [1]
                ),
            ]
        )
        return ProObservabilitySnapshot(
            identity: ProObservabilityIdentity(
                principalID: "p1", sessionID: "p1::s1", intervalID: 1, intervalMs: 1000, timestampMs: 100
            ),
            model: ProObservabilityModelState(
                modelID: "org/model-a", modelLoaded: true, modelGeneration: 1,
                baseWeightRevision: "rev-1", currentOverlayID: nil, activeOverlays: []
            ),
            counters: [],
            routingFeed: initialFeed,
            capabilities: ProObservabilityCapabilities(
                redactedCLIMirror: "Basalt serve", researchToolsEnabled: true, surgeryAvailable: true
            )
        )
    }

    @Test("ViewModel clears stale snapshot, routing ribbon, and active plan on 401 and 403 permission loss")
    @MainActor
    func viewModelClearsStateOnPermissionLoss() async {
        let initialSnapshot = Self.makeFixtureSnapshot()
        actor CallCounter {
            var count = 0
            func next() -> Int {
                count += 1
                return count
            }
        }
        let counter = CallCounter()
        let read = ProObservabilityReadEndpoints(
            fetchSnapshot: { _ throws(ProObservabilityClientError) in
                let call = await counter.next()
                if call == 1 { return initialSnapshot }
                if call == 2 { throw .unauthorized }
                throw .forbidden("account_revoked")
            },
            streamEvents: { _ in AsyncThrowingStream { $0.finish() } }
        )
        let surgery = ProObservabilitySurgeryEndpoints(
            planSurgery: { _ throws(ProObservabilityClientError) in throw .unauthorized },
            applySurgery: { _ throws(ProObservabilityClientError) in throw .unauthorized },
            gateSurgery: { _ throws(ProObservabilityClientError) in throw .unauthorized },
            undoSurgery: { _ throws(ProObservabilityClientError) in throw .unauthorized },
            surgeryStatus: { _, _ throws(ProObservabilityClientError) in throw .unauthorized }
        )
        let vm = ProObservabilityViewModel(client: ProObservabilityClient(read: read, surgery: surgery), sessionID: "p1::s1")
        await vm.refreshSnapshot()
        #expect(vm.state.snapshot != nil)
        #expect(vm.state.routingFeed.samples.count == 1)

        await vm.refreshSnapshot()
        #expect(vm.state.permissionDenied)
        #expect(vm.state.snapshot == nil)
        #expect(vm.state.routingFeed.samples.isEmpty)
        #expect(vm.state.activePlan == nil)

        await vm.refreshSnapshot()
        #expect(vm.state.permissionDenied)
        #expect(vm.state.errorDetail == "account_revoked")
    }
}

extension ProSurgeryOwner1675Tests {
    @Test("SessionEndpointLoader taskKey changes on loading to ready, epoch restart, and model switch")
    @MainActor
    func sessionEndpointLoaderTaskKeyTransitions() {
        var loading = EngineState()
        loading.epoch = 3
        loading.phase = .loading(port: 8080)
        var ready = loading
        ready.phase = .ready(port: 8080)
        var restarted = ready
        restarted.epoch = 4

        let loadingKey = SessionEndpointLoader<EmptyView>.taskKey(engine: loading, model: "model-a")
        let readyKey = SessionEndpointLoader<EmptyView>.taskKey(engine: ready, model: "model-a")
        let restartedKey = SessionEndpointLoader<EmptyView>.taskKey(engine: restarted, model: "model-a")
        let switchedModelKey = SessionEndpointLoader<EmptyView>.taskKey(engine: ready, model: "model-b")

        #expect(SessionEndpointLoader<EmptyView>.taskKey(engine: nil, model: "") == "none")
        #expect(loadingKey != readyKey)
        #expect(readyKey != restartedKey)
        #expect(readyKey != switchedModelKey)
    }

    @Test("Foreign principalID routing feed leaves buffer and cursor unchanged even with same session, model, and generation")
    func foreignPrincipalFeedRejected() {
        var state = ProObservabilityPanelState(sessionID: "p1::s1")
        let initialHeader = RibbonFeedHeader(sessionID: "p1::s1", intervalID: 1, modelID: "model-a", modelGeneration: 2)
        let ownSample = RedactedRoutingSample(
            scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 1, modelGeneration: 2, timestampMs: 100),
            location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [1]
        )
        let ownFeed = TokenRoutingRibbonFeed(principalID: "alice", header: initialHeader, samples: [ownSample])
        let snapshot = ProObservabilitySnapshot(
            identity: ProObservabilityIdentity(principalID: "alice", sessionID: "p1::s1", intervalID: 1, intervalMs: 1000, timestampMs: 100),
            model: ProObservabilityModelState(
                modelID: "model-a", modelLoaded: true, modelGeneration: 2,
                baseWeightRevision: "rev-1", currentOverlayID: nil, activeOverlays: []
            ),
            counters: [],
            routingFeed: ownFeed,
            capabilities: ProObservabilityCapabilities(redactedCLIMirror: "basalt", researchToolsEnabled: false, surgeryAvailable: false)
        )
        state.applySnapshot(snapshot)
        let epoch = state.beginStreamSubscription()
        state.applyStreamEvent(.routing(ownFeed), streamEpoch: epoch)
        #expect(state.routingReducer.samples.count == 1)
        #expect(state.routingReducer.lastIntervalID == 1)

        let foreignHeader = RibbonFeedHeader(sessionID: "p1::s1", intervalID: 5, modelID: "model-a", modelGeneration: 2)
        let foreignSample = RedactedRoutingSample(
            scope: RoutingSampleScope(sessionID: "p1::s1", intervalID: 5, modelGeneration: 2, timestampMs: 500),
            location: RoutingSampleLocation(step: 9, layer: 0),
            activeExpertIDs: [9]
        )
        let foreignFeed = TokenRoutingRibbonFeed(principalID: "mallory", header: foreignHeader, samples: [foreignSample])
        state.applyStreamEvent(.routing(foreignFeed), streamEpoch: epoch)
        #expect(state.routingReducer.samples == [ownSample])
        #expect(state.routingReducer.lastIntervalID == 1)
    }

    @Test("LiveProObservabilityHost bumps modelGeneration monotonically across A to B to A")
    func liveHostModelGenerationMonotonicABA() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "model-A")
        let host = LiveProObservabilityHost(orchestrator: orchestrator, researchTools: false, masterKeyDigest: "master-digest")

        let s1 = try await host.snapshot(sessionID: "master-digest::s1")
        try await orchestrator.loadModel(path: "model-B")
        let s2 = try await host.snapshot(sessionID: "master-digest::s1")
        try await orchestrator.loadModel(path: "model-A")
        let s3 = try await host.snapshot(sessionID: "master-digest::s1")

        #expect(s1.modelID == "model-A")
        #expect(s2.modelID == "model-B")
        #expect(s3.modelID == "model-A")
        #expect(s1.modelGeneration < s2.modelGeneration)
        #expect(s2.modelGeneration < s3.modelGeneration)
    }
}

extension ProSurgeryOwner1675Tests {
    @Test("H49: status read keeps executing plan applying, ambiguous commit stays unresolved, and P2 owns applied overlay")
    func h49InFlightReconciliationAndProvenance() async throws {
        let backend = InMemorySurgeryBackend()
        let owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 10_000 })
        let p1 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        await backend.setPauseApplyOnce(true)
        await backend.setSimulateUncertainNonCommit(true)
        let applyTask = Task {
            try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: p1.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: p1.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        await backend.waitUntilApplyPaused()
        let duringApply = try await owner.status(planID: p1.planID, sessionID: "p1::s1")
        #expect(duringApply.state == .applying)
        #expect(duringApply.appliedOverlayID == nil)

        await backend.resumePausedApply()
        await #expect(throws: ProSurgeryError.uncertainReconcileRequired(planID: p1.planID)) {
            _ = try await applyTask.value
        }

        let p2 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p2::s2", kind: .weightsDelta, target: "layers.1.mlp", scale: 1.3)
        )
        let appliedP2 = try await owner.applyPlan(
            SurgeryApplyRequest(
                planID: p2.planID, sessionID: "p2::s2",
                canonicalOperationDigest: p2.canonicalOperationDigest, confirmApply: true
            )
        )
        #expect(appliedP2.state == .appliedPendingGate && appliedP2.appliedOverlayID == 1 && appliedP2.reversible)

        let p1AfterP2 = try await owner.status(planID: p1.planID, sessionID: "p1::s1")
        #expect(p1AfterP2.state == .uncertainReconcileRequired)
        #expect(p1AfterP2.appliedOverlayID == nil && !p1AfterP2.reversible)

        let ambiguousBackend = InMemorySurgeryBackend()
        let ambiguousOwner = ProSurgeryOwnerActor(backend: ambiguousBackend, clockMs: { 10_000 })
        let pAmb = try await ambiguousOwner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.1)
        )
        await ambiguousBackend.setSimulateAmbiguousCommit(true)
        await ambiguousBackend.setSimulateLostAck(true)
        await #expect(throws: ProSurgeryError.uncertainReconcileRequired(planID: pAmb.planID)) {
            _ = try await ambiguousOwner.applyPlan(
                SurgeryApplyRequest(
                    planID: pAmb.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: pAmb.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        let ambStatus = try await ambiguousOwner.status(planID: pAmb.planID, sessionID: "p1::s1")
        #expect(ambStatus.state == .uncertainReconcileRequired)
        #expect(ambStatus.appliedOverlayID == nil && !ambStatus.reversible)
    }

    @Test("H50: reused overlay ID after A to B switch, mismatched applied entry, and unchanged undo snapshot are rejected")
    func h50PreconditionAndResponseVerification() async throws {
        let backend = InMemorySurgeryBackend()
        let owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 10_000 })
        let plan = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        await backend.setPauseApplyOnce(true)
        let applyTask = Task {
            try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: plan.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        await backend.waitUntilApplyPaused()
        await backend.switchModel(to: "org/model-b", revision: "rev-b-1", preserveOverlayID: true)
        await backend.resumePausedApply()
        await #expect(throws: ProSurgeryError.generationMismatch(expected: 1, actual: 2)) {
            _ = try await applyTask.value
        }
        let driftedStatus = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        #expect(driftedStatus.state == .reconciledDrift && !driftedStatus.reversible)

        let b2 = InMemorySurgeryBackend()
        let o2 = ProSurgeryOwnerActor(backend: b2, clockMs: { 10_000 })
        let badEntryPlan = try await o2.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        await b2.setSimulateMismatchedAppliedEntry(true)
        await #expect(throws: ProSurgeryError.overlayMismatch(expected: nil, actual: 1)) {
            _ = try await o2.applyPlan(
                SurgeryApplyRequest(
                    planID: badEntryPlan.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: badEntryPlan.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        let badStatus = try await o2.status(planID: badEntryPlan.planID, sessionID: "p1::s1")
        #expect(badStatus.state == .reconciledDrift && badStatus.appliedOverlayID == nil && !badStatus.reversible)

        let b3 = InMemorySurgeryBackend()
        let o3 = ProSurgeryOwnerActor(backend: b3, clockMs: { 10_000 })
        let undoPlan = try await o3.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        _ = try await o3.applyPlan(
            SurgeryApplyRequest(
                planID: undoPlan.planID, sessionID: "p1::s1",
                canonicalOperationDigest: undoPlan.canonicalOperationDigest, confirmApply: true
            )
        )
        await b3.setSimulateUnchangedUndoSnapshot(true)
        await #expect(throws: ProSurgeryError.staleUndo(expected: 1, requested: 1)) {
            _ = try await o3.undo(
                SurgeryUndoRequest(
                    sessionID: "p1::s1", overlayID: 1,
                    expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
                )
            )
        }
        let stillActive = try await o3.status(planID: undoPlan.planID, sessionID: "p1::s1")
        #expect(stillActive.state == .appliedPendingGate && stillActive.reversible)
    }
}

extension ProSurgeryOwner1675Tests {
    @Test("M14: overflow-safe expiry clock, exact boundary instant, and bounded retention protecting reversible overlays")
    func m14BoundedRetentionAndOverflowSafeExpiry() async throws {
        let backend = InMemorySurgeryBackend()
        let maxOwner = ProSurgeryOwnerActor(backend: backend, defaultTTLMs: 5_000, maxRetainedPlans: 4, clockMs: { Int64.max - 500 })
        let boundaryPlan = try await maxOwner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.1)
        )
        #expect(boundaryPlan.expiresAtMs == Int64.max)

        let exactClock = Mutex<Int64>(1_000)
        let b2 = InMemorySurgeryBackend()
        let o2 = ProSurgeryOwnerActor(
            backend: b2,
            defaultTTLMs: 1_000,
            maxRetainedPlans: 3,
            clockMs: { exactClock.withLock { $0 } }
        )
        let activePlan = try await o2.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.1)
        )
        _ = try await o2.applyPlan(
            SurgeryApplyRequest(
                planID: activePlan.planID, sessionID: "p1::s1",
                canonicalOperationDigest: activePlan.canonicalOperationDigest, confirmApply: true
            )
        )
        let preview1 = try await o2.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.1.mlp", scale: 1.1)
        )
        _ = try await o2.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.2.mlp", scale: 1.1)
        )
        exactClock.withLock { $0 = preview1.expiresAtMs }
        await #expect(throws: ProSurgeryError.planCapacityExceeded) {
            _ = try await o2.createPlan(
                SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.3.mlp", scale: 1.1)
            )
        }
        exactClock.withLock { $0 = preview1.expiresAtMs + 1 }
        let afterExpiry = try await o2.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.3.mlp", scale: 1.1)
        )
        #expect(await o2.retainedPlanCount <= 3)
        #expect(afterExpiry.expiresAtMs == exactClock.withLock { $0 } + 1_000)
        let preserved = try await o2.status(planID: activePlan.planID, sessionID: "p1::s1")
        #expect(preserved.state == .appliedPendingGate && preserved.reversible)
    }

    @Test("M15: lost gate reply reconciles failed gate from live entry without repeating gate and preserves one undo")
    func m15LostGateReplyReconcilesOnStatus() async throws {
        let backend = InMemorySurgeryBackend()
        let owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 10_000 })
        let plan = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        _ = try await owner.applyPlan(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: "p1::s1",
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        await backend.setNextGateKL(0.25)
        await backend.setSimulateLostGateReply(true)
        await #expect(throws: ProSurgeryError.uncertainReconcileRequired(planID: plan.planID)) {
            _ = try await owner.runGate(
                SurgeryGateRequest(planID: plan.planID, sessionID: "p1::s1", overlayID: 1, maxKLThreshold: 0.05)
            )
        }
        let reconciled = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        #expect(reconciled.state == .gateFailedReversible)
        #expect(reconciled.gate?.status == .failed)
        #expect(reconciled.gate?.maxKL == 0.25)
        #expect(reconciled.reversible)
        #expect(await backend.gateCount == 1)

        let undone = try await owner.undo(
            SurgeryUndoRequest(
                sessionID: "p1::s1", overlayID: 1,
                expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
            )
        )
        #expect(undone.state == .undone && !undone.reversible)
        #expect(await backend.undoCount == 1)
    }
}

extension ProObservabilityRibbon1675Tests {
    @Test("C10: drop counter saturates at Int.max across intervals and both trim loops and replay is idempotent")
    func c10SaturatingOverflowAndIdempotentReplay() {
        var reducer = TokenRoutingRibbonReducer()
        let p = RibbonPartitionKey(principalID: "p1", sessionID: "s1", modelID: "m1", modelGeneration: 1)
        let ep = reducer.activate(partition: p)
        let fMax = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "s1", intervalID: 1, modelID: "m1", modelGeneration: 1),
            availability: RibbonFeedAvailability(available: true, droppedOverflowCount: Int.max)
        )
        expectAccepted(reducer.applyFeed(fMax, principalID: "p1", subscriptionEpoch: ep))
        #expect(reducer.droppedOverflowCount == Int.max)
        let fPlus1 = TokenRoutingRibbonFeed(
            principalID: "p1",
            header: RibbonFeedHeader(sessionID: "s1", intervalID: 2, modelID: "m1", modelGeneration: 1),
            availability: RibbonFeedAvailability(available: true, droppedOverflowCount: 1)
        )
        expectAccepted(reducer.applyFeed(fPlus1, principalID: "p1", subscriptionEpoch: ep))
        #expect(reducer.droppedOverflowCount == Int.max)
        let countSamples = (0 ..< 270).map {
            RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 3, modelGeneration: 1, timestampMs: Int64($0)),
                location: RoutingSampleLocation(step: $0, layer: 0), activeExpertIDs: [1]
            )
        }
        let fCount = TokenRoutingRibbonFeed(
            principalID: "p1", header: RibbonFeedHeader(sessionID: "s1", intervalID: 3, modelID: "m1", modelGeneration: 1),
            samples: countSamples
        )
        expectAccepted(reducer.applyFeed(fCount, principalID: "p1", subscriptionEpoch: ep))
        #expect(reducer.droppedOverflowCount == Int.max && reducer.samples.count <= TokenRoutingRibbonFeed.maxSamples)
        let wide = Dictionary(uniqueKeysWithValues: (0 ..< 40).map { ("hardware.metric.name.\($0)", true) })
        let byteSamples = (0 ..< 120).map {
            RedactedRoutingSample(
                scope: RoutingSampleScope(sessionID: "s1", intervalID: 4, modelGeneration: 1, timestampMs: Int64($0)),
                location: RoutingSampleLocation(step: $0, layer: 0), activeExpertIDs: [1], counterAvailability: wide
            )
        }
        let fBytes = TokenRoutingRibbonFeed(
            principalID: "p1", header: RibbonFeedHeader(sessionID: "s1", intervalID: 4, modelID: "m1", modelGeneration: 1),
            samples: byteSamples
        )
        expectAccepted(reducer.applyFeed(fBytes, principalID: "p1", subscriptionEpoch: ep))
        #expect(reducer.droppedOverflowCount == Int.max)
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: reducer.feed()) <= TokenRoutingRibbonFeed.maxSerializedBytes)

        var replay = TokenRoutingRibbonReducer()
        let rEp = replay.activate(partition: p)
        let baseFeed = TokenRoutingRibbonFeed(
            principalID: "p1", header: RibbonFeedHeader(sessionID: "s1", intervalID: 10, modelID: "m1", modelGeneration: 1),
            availability: RibbonFeedAvailability(available: true, droppedOverflowCount: 7)
        )
        expectAccepted(replay.applyFeed(baseFeed, principalID: "p1", subscriptionEpoch: rEp))
        let snapshot = replay.feed()
        expectAccepted(replay.applyFeed(baseFeed, principalID: "p1", subscriptionEpoch: rEp))
        expectAccepted(replay.applyFeed(snapshot, principalID: "p1", subscriptionEpoch: rEp))
        #expect(replay.droppedOverflowCount == 7)
    }

    @Test("M26 and H12: 70 KiB unavailable reasons bounded, oversized headers rejected, and principalID verified and preserved")
    func m26EncodedCapAndH12PrincipalIdentity() {
        var reducer = TokenRoutingRibbonReducer()
        let p = RibbonPartitionKey(principalID: "alice", sessionID: "s1", modelID: "m1", modelGeneration: 1)
        let ep = reducer.activate(partition: p)
        let hugeReason = String(repeating: "x", count: 70_000)

        reducer.markUnavailable(partition: p, intervalID: 1, reason: hugeReason, subscriptionEpoch: ep)
        let afterMark = reducer.feed()
        #expect(!afterMark.available && afterMark.principalID == "alice" && afterMark.sessionID == "s1")
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: afterMark) <= TokenRoutingRibbonFeed.maxSerializedBytes)

        let hugeUnavailFeed = TokenRoutingRibbonFeed(
            principalID: "alice",
            header: RibbonFeedHeader(sessionID: "s1", intervalID: 2, modelID: "m1", modelGeneration: 1),
            availability: RibbonFeedAvailability(available: false, unavailableReason: hugeReason)
        )
        expectAccepted(reducer.applyFeed(hugeUnavailFeed, principalID: "alice", subscriptionEpoch: ep))
        let afterApply = reducer.feed()
        #expect(afterApply.principalID == "alice" && afterApply.sessionID == "s1")
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: afterApply) <= TokenRoutingRibbonFeed.maxSerializedBytes)

        let hugeSession = String(repeating: "s", count: 70_000)
        let epHuge = reducer.activate(partition: RibbonPartitionKey(principalID: "alice", sessionID: hugeSession, modelID: "m1", modelGeneration: 1))
        let hugeHeader = TokenRoutingRibbonFeed(
            principalID: "alice", header: RibbonFeedHeader(sessionID: hugeSession, intervalID: 1, modelID: "m1", modelGeneration: 1)
        )
        expectRejected(reducer.applyFeed(hugeHeader, principalID: "alice", subscriptionEpoch: epHuge))
        #expect(TokenRoutingRibbonReducer.encodedByteCount(of: reducer.feed()) <= TokenRoutingRibbonFeed.maxSerializedBytes)

        let ep2 = reducer.activate(partition: p)
        let header5 = RibbonFeedHeader(sessionID: "s1", intervalID: 5, modelID: "m1", modelGeneration: 1)
        expectRejected(reducer.applyFeed(TokenRoutingRibbonFeed(principalID: "mallory", header: header5), principalID: "alice", subscriptionEpoch: ep2))
        expectRejected(reducer.applyFeed(TokenRoutingRibbonFeed(header: header5), principalID: "alice", subscriptionEpoch: ep2))
        #expect(reducer.lastIntervalID == 0)
        let valid = TokenRoutingRibbonFeed(principalID: "alice", header: RibbonFeedHeader(sessionID: "s1", intervalID: 6, modelID: "m1", modelGeneration: 1))
        expectAccepted(reducer.applyFeed(valid, principalID: "alice", subscriptionEpoch: ep2))
        #expect(reducer.feed().principalID == "alice")
    }
}

private actor LiveHostTickGate {
    private var waiter: CheckedContinuation<Bool, Never>?
    private var waitingWaiter: CheckedContinuation<Void, Never>?
    private var isWaiting = false

    func waitForNextTick() async -> Bool {
        isWaiting = true
        let w = waitingWaiter
        waitingWaiter = nil
        w?.resume()
        return await withCheckedContinuation { waiter = $0 }
    }

    func awaitConsumerReady() async {
        if isWaiting { return }
        await withCheckedContinuation { waitingWaiter = $0 }
    }

    func emit(_ keepGoing: Bool) {
        isWaiting = false
        let w = waiter
        waiter = nil
        w?.resume(returning: keepGoing)
    }
}

extension ProObservabilityRibbon1675Tests {
    @Test("H13: LiveProObservabilityHost bumps generation on path change and streams subsequent live updates")
    func h13IdentityRevisionAndLiveStreaming() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/rev1/model-A")
        await orchestrator.setModelId("model-A")

        let ticks = LiveHostTickGate()
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator, researchTools: false, masterKeyDigest: "m",
            pollWait: { await ticks.waitForNextTick() }
        )
        let sub = try await host.subscribe(sessionID: "m::s1")
        var iter = sub.events.makeAsyncIterator()
        guard case .snapshot(let first) = await iter.next() else {
            Issue.record("Expected initial snapshot")
            return
        }
        #expect(first.modelID == "model-A")
        await ticks.awaitConsumerReady()
        try await orchestrator.loadModel(path: "/models/rev2/model-A")
        await orchestrator.setModelId("model-A")
        await ticks.emit(true)
        guard case .snapshot(let second) = await iter.next() else {
            Issue.record("Expected second live snapshot")
            return
        }
        #expect(second.modelID == "model-A" && second.modelGeneration > first.modelGeneration)
        await ticks.awaitConsumerReady()
        await ticks.emit(false)
        await sub.release()
    }

    @Test("H97: LiveProObservabilityHost sanitizes local CLI paths in JSON and SSE, bumps generation on distinct dirs, and preserves org/model")
    func h97SanitizesLocalCLIModelIDAndPreservesPublicRepoID() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let path1 = "/Users/alice/secret-dir-1/model-x"
        let path2 = "/Users/alice/secret-dir-2/model-x"
        try await orchestrator.loadModel(path: path1)
        await orchestrator.setModelId(path1)

        let ticks = LiveHostTickGate()
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator, researchTools: false, masterKeyDigest: "m",
            pollWait: { await ticks.waitForNextTick() }
        )
        let snap1 = try await host.snapshot(sessionID: "m::s1")
        let json1 = String(decoding: try JSONEncoder().encode(snap1), as: UTF8.self)
        #expect(snap1.modelID == "model-x" && snap1.routingFeed.modelID == "model-x")
        #expect(!json1.contains("/Users/alice") && !json1.contains("secret-dir-1"))

        let sub = try await host.subscribe(sessionID: "m::s1")
        var iter = sub.events.makeAsyncIterator()
        guard case .snapshot(let sse1) = await iter.next() else {
            Issue.record("Expected initial SSE snapshot")
            return
        }
        let sse1JSON = String(decoding: try JSONEncoder().encode(sse1), as: UTF8.self)
        #expect(sse1.modelID == "model-x" && !sse1JSON.contains("/Users/alice"))

        await ticks.awaitConsumerReady()
        try await orchestrator.loadModel(path: path2)
        await orchestrator.setModelId(path2)
        await ticks.emit(true)
        guard case .snapshot(let sse2) = await iter.next() else {
            Issue.record("Expected second SSE snapshot")
            return
        }
        #expect(sse2.modelID == "model-x" && sse2.modelGeneration > sse1.modelGeneration)
        await ticks.awaitConsumerReady()
        await ticks.emit(false)
        await sub.release()

        try await orchestrator.loadModel(path: "/Users/alice/cache/org--model-a")
        await orchestrator.setModelId("org/model-a")
        let publicSnap = try await host.snapshot(sessionID: "m::s1")
        #expect(publicSnap.modelID == "org/model-a" && publicSnap.routingFeed.modelID == "org/model-a")
        #expect(LiveProObservabilityHost.sanitizeDisplayModelID(modelID: "", modelPath: "rev1/model-z") == "model-z")
        #expect(LiveProObservabilityHost.sanitizeDisplayModelID(modelID: "org/hf_synthetic0000", modelPath: "") == "local-model")
        #expect(LiveProObservabilityHost.sanitizeDisplayModelID(modelID: "/Users/alice/sk-123456789012345678901234", modelPath: "") == "local-model")
        #expect(LiveProObservabilityHost.sanitizeDisplayModelID(modelID: "~/private/model-y", modelPath: "") == "model-y")
        #expect(LiveProObservabilityHost.sanitizeDisplayModelID(modelID: "../escape/model-y", modelPath: "") == "model-y")
    }
}

private actor ProSurgeryFaultProxy: ProSurgeryBackend {
    let base: InMemorySurgeryBackend
    var failNextLiveStateOnce = false
    var holdNextLiveState = false
    var returnPendingGateOnLiveState = false
    private var liveHoldWaiter: CheckedContinuation<Void, Never>?
    private var liveReleaseGate: CheckedContinuation<Void, Never>?
    private var isLiveHeld = false

    init(_ base: InMemorySurgeryBackend) { self.base = base }

    func setFailNextLiveStateOnce(_ flag: Bool) { failNextLiveStateOnce = flag }
    func setHoldNextLiveState(_ flag: Bool) { holdNextLiveState = flag }
    func setReturnPendingGateOnLiveState(_ flag: Bool) { returnPendingGateOnLiveState = flag }

    func waitUntilLiveHeld() async {
        if isLiveHeld { return }
        await withCheckedContinuation { liveHoldWaiter = $0 }
    }

    func releaseHeldLive() {
        isLiveHeld = false
        let w = liveReleaseGate
        liveReleaseGate = nil
        w?.resume()
    }

    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState {
        if failNextLiveStateOnce {
            failNextLiveStateOnce = false
            throw .backendFailed("preflight_unavailable")
        }
        var snapshot = try await base.liveEngineState()
        if returnPendingGateOnLiveState {
            let masked = snapshot.activeOverlays.map {
                SurgeryOverlayEntry(id: $0.id, kind: $0.kind, target: $0.target, scale: $0.scale, note: $0.note, gate: SurgeryGateOutcome())
            }
            snapshot = ProObservabilityEngineState(
                modelID: snapshot.modelID, modelLoaded: snapshot.modelLoaded,
                modelGeneration: snapshot.modelGeneration, baseWeightRevision: snapshot.baseWeightRevision,
                currentOverlayID: snapshot.currentOverlayID, activeOverlays: masked
            ).withOverlayCommits(snapshot.overlayCommits)
        }
        if holdNextLiveState {
            holdNextLiveState = false
            isLiveHeld = true
            let w = liveHoldWaiter
            liveHoldWaiter = nil
            w?.resume()
            await withCheckedContinuation { liveReleaseGate = $0 }
        }
        return snapshot
    }

    func applyOverlay(
        plan: SurgeryPlanToken, draft: SurgeryDraft, precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry {
        try await base.applyOverlay(plan: plan, draft: draft, precondition: precondition)
    }

    func runGateCheck(
        precondition: SurgeryMutationPrecondition, thresholdKL: Double
    ) async throws(ProSurgeryError) -> SurgeryGateOutcome {
        try await base.runGateCheck(precondition: precondition, thresholdKL: thresholdKL)
    }

    func undoOverlay(precondition: SurgeryMutationPrecondition) async throws(ProSurgeryError) -> ProObservabilityEngineState {
        try await base.undoOverlay(precondition: precondition)
    }
}

extension ProSurgeryOwner1675Tests {
    @Test("H71: preflight failure before dispatch settles applying and recovers capacity=1")
    func h71PreflightFailureRecoversCapacityOne() async throws {
        let base = InMemorySurgeryBackend()
        let proxy = ProSurgeryFaultProxy(base)
        let owner = ProSurgeryOwnerActor(backend: proxy, maxRetainedPlans: 1, clockMs: { 10_000 })
        let p1 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
        )
        await proxy.setFailNextLiveStateOnce(true)
        await #expect(throws: ProSurgeryError.backendFailed("preflight_unavailable")) {
            _ = try await owner.applyPlan(
                SurgeryApplyRequest(
                    planID: p1.planID, sessionID: "p1::s1",
                    canonicalOperationDigest: p1.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        #expect(await base.applyCount == 0)
        #expect((try await owner.status(planID: p1.planID, sessionID: "p1::s1")).state == .rejected)
        let p2 = try await owner.createPlan(
            SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.1.mlp", scale: 1.1)
        )
        let retainedCount = await owner.retainedPlanCount
        #expect(p2.planID != p1.planID && retainedCount == 1)
    }

    @Test("H72: out-of-order gate on lower overlay preserves ownership and undo stack order")
    func h72OutOfOrderGatePreservesLowerOverlayReversibility() async throws {
        let owner = ProSurgeryOwnerActor(backend: InMemorySurgeryBackend(), maxRetainedPlans: 2, clockMs: { 10_000 })
        let planA = try await owner.createPlan(SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2))
        let idA = try #require((try await owner.applyPlan(
            SurgeryApplyRequest(planID: planA.planID, sessionID: "p1::s1", canonicalOperationDigest: planA.canonicalOperationDigest, confirmApply: true)
        )).appliedOverlayID)
        let planB = try await owner.createPlan(SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.1.mlp", scale: 1.3))
        let idB = try #require((try await owner.applyPlan(
            SurgeryApplyRequest(planID: planB.planID, sessionID: "p1::s1", canonicalOperationDigest: planB.canonicalOperationDigest, confirmApply: true)
        )).appliedOverlayID)
        await #expect(throws: ProSurgeryError.overlayMismatch(expected: idA, actual: idB)) {
            _ = try await owner.runGate(SurgeryGateRequest(planID: planA.planID, sessionID: "p1::s1", overlayID: idA))
        }
        await #expect(throws: ProSurgeryError.planCapacityExceeded) {
            _ = try await owner.createPlan(SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.2.mlp", scale: 1.1))
        }
        #expect((try await owner.undo(SurgeryUndoRequest(sessionID: "p1::s1", overlayID: idB, expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"))).state == .undone)
        let statusA = try await owner.status(planID: planA.planID, sessionID: "p1::s1")
        #expect(statusA.state == .appliedPendingGate && statusA.reversible)
        let undoA = try await owner.undo(SurgeryUndoRequest(sessionID: "p1::s1", overlayID: idA, expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"))
        #expect(undoA.state == .undone && !undoA.reversible)
    }
}

extension ProSurgeryOwner1675Tests {
    @Test("H73: stale status snapshot held across apply, gate, and undo never corrupts newer plan state")
    func h73StatusGenerationGuardAcrossMutations() async throws {
        let proxy = ProSurgeryFaultProxy(InMemorySurgeryBackend())
        let owner = ProSurgeryOwnerActor(backend: proxy, clockMs: { 10_000 })
        let plan = try await owner.createPlan(SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2))
        await proxy.setHoldNextLiveState(true)
        let preApply = Task { try await owner.status(planID: plan.planID, sessionID: "p1::s1") }
        await proxy.waitUntilLiveHeld()
        let overlayID = try #require((try await owner.applyPlan(
            SurgeryApplyRequest(planID: plan.planID, sessionID: "p1::s1", canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true)
        )).appliedOverlayID)
        await proxy.releaseHeldLive()
        let afterApply = try await preApply.value
        #expect(afterApply.state == .appliedPendingGate && afterApply.reversible)

        await proxy.setHoldNextLiveState(true)
        let preGate = Task { try await owner.status(planID: plan.planID, sessionID: "p1::s1") }
        await proxy.waitUntilLiveHeld()
        _ = try await owner.runGate(SurgeryGateRequest(planID: plan.planID, sessionID: "p1::s1", overlayID: overlayID))
        await proxy.releaseHeldLive()
        let afterGate = try await preGate.value
        #expect(afterGate.state == .gatePassed && afterGate.reversible)

        await proxy.setHoldNextLiveState(true)
        let preUndo = Task { try await owner.status(planID: plan.planID, sessionID: "p1::s1") }
        await proxy.waitUntilLiveHeld()
        _ = try await owner.undo(SurgeryUndoRequest(sessionID: "p1::s1", overlayID: overlayID, expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"))
        await proxy.releaseHeldLive()
        let afterUndo = try await preUndo.value
        #expect(afterUndo.state == .undone && !afterUndo.reversible)
    }

    @Test("H74: passing gate ack with pending live entry stays pending reconciliation until observations agree")
    func h74PendingLiveGateDefersPassUntilConsistent() async throws {
        let proxy = ProSurgeryFaultProxy(InMemorySurgeryBackend())
        let owner = ProSurgeryOwnerActor(backend: proxy, clockMs: { 10_000 })
        let plan = try await owner.createPlan(SurgeryPlanRequest(sessionID: "p1::s1", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2))
        let overlayID = try #require((try await owner.applyPlan(
            SurgeryApplyRequest(planID: plan.planID, sessionID: "p1::s1", canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true)
        )).appliedOverlayID)
        await proxy.setReturnPendingGateOnLiveState(true)
        let gateResult = try await owner.runGate(
            SurgeryGateRequest(planID: plan.planID, sessionID: "p1::s1", overlayID: overlayID, maxKLThreshold: 0.05)
        )
        #expect(gateResult.state == .appliedPendingGate && gateResult.gate == nil && gateResult.reversible)
        let s1 = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        let s2 = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        #expect(s1.state == .appliedPendingGate && s1.gate == nil && s1.reversible)
        #expect(s2.state == .appliedPendingGate && s2.gate == nil && s2.reversible)

        await proxy.setReturnPendingGateOnLiveState(false)
        let s3 = try await owner.status(planID: plan.planID, sessionID: "p1::s1")
        #expect(s3.state == .gatePassed && s3.gate?.status == .passed && s3.reversible)
        let undone = try await owner.undo(
            SurgeryUndoRequest(sessionID: "p1::s1", overlayID: overlayID, expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1")
        )
        #expect(undone.state == .undone && !undone.reversible)
    }
}
