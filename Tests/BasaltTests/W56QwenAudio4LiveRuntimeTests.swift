import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltServer
@testable import BasaltSpeech

private actor LiveBackgroundGate {
    private var entered = false
    private var cancelled = false
    private var releasedOutput: Result<String, any Error>?
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<String, any Error>?

    var wasCancelled: Bool { cancelled }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { cont in
            if entered { cont.resume() } else { enteredWaiter = cont }
        }
    }

    func execute() async throws -> String {
        entered = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        if let releasedOutput { return try releasedOutput.get() }
        return try await withCheckedThrowingContinuation { cont in
            if let releasedOutput { cont.resume(with: releasedOutput) } else { releaseWaiter = cont }
        }
    }

    func executeCancellable() async throws -> String {
        try await withTaskCancellationHandler {
            try await execute()
        } onCancel: {
            Task { await self.markCancelled() }
        }
    }

    func release(_ output: String) {
        releasedOutput = .success(output)
        releaseWaiter?.resume(returning: output)
        releaseWaiter = nil
    }

    private func markCancelled() {
        cancelled = true
        releasedOutput = .failure(CancellationError())
        releaseWaiter?.resume(throwing: CancellationError())
        releaseWaiter = nil
    }
}

private actor LiveSessionRegistry {
    private var sessions: [String: QwenAudio4LiveSessionActor] = [:]

    func create(_ req: QwenAudio4LiveValidatedCreateRequest) async throws(BasaltError) -> QwenAudio4LiveSessionSnapshotDTO {
        guard sessions[req.sessionID] == nil else {
            throw .invalidRequestStructure(details: "qwen4-live: session '\(req.sessionID)' already exists")
        }
        let thresholds = QwenAudio4LiveThresholds(
            energyThresholdDB: req.thresholds.energyThresholdDB,
            pauseMs: req.thresholds.pauseMs,
            interjectConfidenceThreshold: req.thresholds.interjectConfidenceThreshold
        )
        let config = QwenAudio4LiveSessionConfig(
            sessionID: req.sessionID, modelID: req.model,
            sampleRate: req.sampleRate, frameSamples: req.frameSamples, thresholds: thresholds
        )
        let phase: BasaltSpeech::QwenAudio4LivePhase = req.initialPhase == "standby" ? .standby : .activeListening
        let actor = try QwenAudio4LiveSessionActor(config: config, initialPhase: phase)
        sessions[req.sessionID] = actor
        return Self.snapshotDTO(await actor.snapshot())
    }

    func postEvent(sessionID: String, event: QwenAudio4LiveValidatedEvent) async throws(BasaltError) -> QwenAudio4LiveEventResponseDTO {
        guard let actor = sessions[sessionID] else { throw .modelNotFound(identifier: sessionID) }
        let (eventType, effect) = try await applyValidatedEvent(event, on: actor)
        return Self.eventResponseDTO(eventType: eventType, effect: effect, snapshot: Self.snapshotDTO(await actor.snapshot()))
    }

    func get(sessionID: String) async throws(BasaltError) -> QwenAudio4LiveSessionSnapshotDTO {
        guard let actor = sessions[sessionID] else { throw .modelNotFound(identifier: sessionID) }
        return Self.snapshotDTO(await actor.snapshot())
    }

    func delete(sessionID: String) async throws(BasaltError) -> QwenAudio4LiveDeleteResponseDTO {
        guard let actor = sessions.removeValue(forKey: sessionID) else { throw .modelNotFound(identifier: sessionID) }
        return QwenAudio4LiveDeleteResponseDTO(sessionID: sessionID, deleted: true, finalStats: Self.statsDTO(await actor.shutdown()))
    }

    func makeControl() -> QwenAudio4LiveControl {
        QwenAudio4LiveControl(
            createSession: { req throws(BasaltError) in try await self.create(req) },
            postEvent: { id, event throws(BasaltError) in try await self.postEvent(sessionID: id, event: event) },
            getSession: { id throws(BasaltError) in try await self.get(sessionID: id) },
            deleteSession: { id throws(BasaltError) in try await self.delete(sessionID: id) }
        )
    }
}

private extension LiveSessionRegistry {
    func applyValidatedEvent(
        _ event: QwenAudio4LiveValidatedEvent, on actor: QwenAudio4LiveSessionActor
    ) async throws(BasaltError) -> (QwenAudio4LiveRESTEventType, BasaltSpeech::QwenAudio4LiveEffect) {
        switch event {
        case .audioFrame(let samples, let rate, let tone, let speaking, let duration):
            let frame = QwenAudio4LiveAudioFrame(
                pcmSamples: samples, sampleRate: rate, toneConfidence: tone,
                assistantSpeaking: speaking, frameDurationMs: duration
            )
            return (.audioFrame, try await actor.processAudioFrame(frame))
        case .beginSpeaking: return (.beginSpeaking, try await actor.beginSpeaking())
        case .bargeIn: return (.bargeIn, try await actor.triggerBargeIn())
        case .enterStandby: return (.enterStandby, try await actor.enterStandby())
        case .resume(let standbyMs): return (.resume, try await actor.resume(standbyDurationMs: standbyMs))
        case .dispatchTool(let taskID, let kind, let toolName, let args):
            let bgKind: QwenAudio4LiveBackgroundKind = kind == "reasoning" ? .reasoning : .toolCall
            let pending = try await actor.registerBackgroundTask(taskID: taskID, kind: bgKind, toolName: toolName, argumentsJSON: args)
            return (.dispatchTool, .backgroundTaskDispatched(stamp: pending.stamp))
        case .completeTool(let payload):
            let bgKind: QwenAudio4LiveBackgroundKind = payload.backgroundKind == "reasoning" ? .reasoning : .toolCall
            let result = QwenAudio4LiveBackgroundResult(
                taskID: payload.taskID, kind: bgKind, toolName: payload.toolName,
                outputText: payload.outputText, succeeded: payload.succeeded,
                stamp: QwenAudio4LiveStamp(epoch: payload.epoch, turnID: payload.turnID, dispatchID: payload.stamp.dispatchID)
            )
            return (.completeTool, try await actor.applyBackgroundResult(result))
        case .updateThresholds(let dto):
            let updated = QwenAudio4LiveThresholds(
                energyThresholdDB: dto.energyThresholdDB, pauseMs: dto.pauseMs,
                interjectConfidenceThreshold: dto.interjectConfidenceThreshold
            )
            return (.updateThresholds, try await actor.updateThresholds(updated))
        }
    }

    static func statsDTO(_ stats: QwenAudio4LiveSessionStats) -> QwenAudio4LiveStatsDTO {
        var dto = QwenAudio4LiveStatsDTO()
        dto.activeAudioMs = stats.activeAudioMs
        dto.standbyMs = stats.standbyMs
        dto.bargeInCount = stats.bargeInCount
        dto.backgroundToolsCompleted = stats.backgroundToolsCompleted
        dto.backgroundToolsFailed = stats.backgroundToolsFailed
        dto.backgroundToolsDispatched = stats.backgroundToolsDispatched
        dto.backgroundToolsDroppedStale = stats.backgroundToolsDroppedStale
        dto.foregroundFramesProcessed = stats.foregroundFramesProcessed
        dto.duplexOverlapFrames = stats.duplexOverlapFrames
        dto.standbyTransitions = stats.standbyTransitions
        dto.resumeTransitions = stats.resumeTransitions
        return dto
    }

    static func snapshotDTO(_ core: QwenAudio4LiveRuntimeCore) -> QwenAudio4LiveSessionSnapshotDTO {
        var dto = QwenAudio4LiveSessionSnapshotDTO(
            sessionID: core.config.sessionID, model: core.config.modelID, phase: core.phase.rawValue,
            sessionEpoch: core.sessionEpoch, turnID: core.turnID, stats: statsDTO(core.stats)
        )
        dto.isClosed = core.isClosed
        dto.sampleRate = core.config.sampleRate
        dto.frameSamples = core.config.frameSamples
        dto.thresholds = QwenAudio4LiveThresholdsDTO(
            energyThresholdDB: core.thresholds.energyThresholdDB, pauseMs: core.thresholds.pauseMs,
            interjectConfidenceThreshold: core.thresholds.interjectConfidenceThreshold
        )
        dto.pendingTaskIDs = core.pendingTasks.map(\.taskID)
        return dto
    }

    static func eventResponseDTO(
        eventType: QwenAudio4LiveRESTEventType, effect: BasaltSpeech::QwenAudio4LiveEffect, snapshot: QwenAudio4LiveSessionSnapshotDTO
    ) -> QwenAudio4LiveEventResponseDTO {
        switch effect {
        case .bargeInTriggered(_, let cancelled):
            return QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: "barge_in_triggered", cancelledTaskIDs: cancelled, session: snapshot)
        case .enteredStandby(_, let cancelled):
            return QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: "entered_standby", cancelledTaskIDs: cancelled, session: snapshot)
        case .backgroundTaskDispatched(let stamp):
            var response = QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: eventType.rawValue, session: snapshot)
            response.stamp = QwenAudio4LiveStampDTO(epoch: stamp.epoch, turnID: stamp.turnID, dispatchID: stamp.dispatchID)
            return response
        case .backgroundTaskCompleted(let res):
            return QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: "background_task_completed", completedTaskID: res.taskID, session: snapshot)
        case .backgroundTaskDroppedStale(let taskID, _, _):
            return QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: "background_task_dropped_stale", droppedStaleTaskID: taskID, session: snapshot)
        default:
            return QwenAudio4LiveEventResponseDTO(eventType: eventType, effectKind: eventType.rawValue, session: snapshot)
        }
    }
}

@Suite("W56QwenAudio4LiveRuntimeTests", .serialized)
struct W56QwenAudio4LiveRuntimeTests {
    static func makePCM(amplitude: Float, count: Int = 1_920) -> [Float] {
        (0 ..< count).map { idx in amplitude * Float(sin(2.0 * Double.pi * 440.0 * Double(idx) / 24_000.0)) }
    }

    @Test("Simultaneous foreground PCM audio frames run without blocking while background tool executes and completes cleanly")
    func simultaneousForegroundAudioAndBackgroundToolCompletion() async throws {
        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-duplex-1"))
        let gate = LiveBackgroundGate()
        let bgTask = Task {
            try await session.executeBackgroundTask(
                taskID: "tool-weather-1", kind: .toolCall, toolName: "get_weather",
                argumentsJSON: #"{"city":"Tokyo"}"#, operation: { try await gate.execute() }
            )
        }
        await gate.waitUntilEntered()

        let quietPCM = Self.makePCM(amplitude: 0.001)
        for _ in 0 ..< 3 {
            let effect = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: quietPCM, sampleRate: 24_000))
            if case .foregroundFrameProcessed(let phase, _, _, let stamp) = effect {
                #expect(phase == .activeListening && stamp.epoch == 1)
            } else {
                Issue.record("Expected foregroundFrameProcessed effect while background tool is running")
            }
        }

        let midSnap = await session.snapshot()
        #expect(midSnap.pendingTasks.count == 1 && midSnap.stats.foregroundFramesProcessed == 3)
        #expect(abs(midSnap.stats.activeAudioMs - 240.0) < 1e-6 && midSnap.stats.backgroundToolsCompleted == 0)

        await gate.release("22C clear")
        let bgEffect = try await bgTask.value
        if case .backgroundTaskCompleted(let result) = bgEffect {
            #expect(result.taskID == "tool-weather-1" && result.outputText == "22C clear" && result.succeeded && result.epoch == 1)
        } else {
            Issue.record("Expected backgroundTaskCompleted effect")
        }

        let finalSnap = await session.snapshot()
        #expect(finalSnap.pendingTasks.isEmpty && finalSnap.stats.backgroundToolsCompleted == 1 && finalSnap.stats.backgroundToolsDroppedStale == 0)
        _ = await session.shutdown()
    }

    @Test("Structured background batch executes reasoning and tool closures concurrently while foreground audio streams")
    func structuredBackgroundBatchRunsConcurrentlyWithForegroundAudio() async throws {
        try await QwenAudio4LiveSessionActor.withSession(config: QwenAudio4LiveSessionConfig(sessionID: "live-batch-1")) { session in
            let gateA = LiveBackgroundGate()
            let gateB = LiveBackgroundGate()
            let dispatches = [
                QwenAudio4LiveBackgroundDispatch(taskID: "reason-1", kind: .reasoning, toolName: "chain_planner", operation: { try await gateA.execute() }),
                QwenAudio4LiveBackgroundDispatch(taskID: "tool-2", kind: .toolCall, toolName: "calendar_lookup", operation: { try await gateB.execute() }),
            ]
            let batchTask = Task { try await session.executeBackgroundBatch(dispatches) }
            await gateA.waitUntilEntered()
            await gateB.waitUntilEntered()

            _ = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.002), sampleRate: 24_000))
            let mid = await session.snapshot()
            #expect(mid.pendingTasks.count == 2 && mid.stats.foregroundFramesProcessed == 1)

            await gateA.release("plan ready")
            await gateB.release("2pm meeting")
            let effects = try await batchTask.value
            #expect(effects.count == 2)
            let done = await session.snapshot()
            #expect(done.stats.backgroundToolsCompleted == 2 && done.pendingTasks.isEmpty)
        }
    }

    @Test("Automatic energy and tone barge-in bumps epoch, preserves soft duplex overlap, and drops stale background tool result")
    func staleEpochBackgroundResultDroppedAfterBargeIn() async throws {
        let thresholds = QwenAudio4LiveThresholds(energyThresholdDB: -30.0, pauseMs: 160.0, interjectConfidenceThreshold: 0.7)
        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-barge-1", thresholds: thresholds))
        _ = try await session.beginSpeaking()

        let gate = LiveBackgroundGate()
        let bgTask = Task {
            try await session.executeBackgroundTask(taskID: "tool-stale-barge", kind: .toolCall, toolName: "slow_search", operation: { try await gate.execute() })
        }
        await gate.waitUntilEntered()

        let overlap = try await session.processAudioFrame(
            QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.25), sampleRate: 24_000, toneConfidence: 0.35, assistantSpeaking: true)
        )
        if case .foregroundFrameProcessed(let phase, _, _, let stamp) = overlap {
            #expect(phase == .duplexOverlap && stamp.epoch == 1)
        } else {
            Issue.record("Expected soft overlap to remain at epoch 1")
        }

        let barge = try await session.processAudioFrame(
            QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.5), sampleRate: 24_000, toneConfidence: 0.85, assistantSpeaking: true)
        )
        #expect(barge == .bargeInTriggered(stamp: QwenAudio4LiveStamp(epoch: 2, turnID: 2), cancelledTaskIDs: ["tool-stale-barge"]))

        await gate.release("stale answer")
        let dropped = try await bgTask.value
        #expect(dropped == .backgroundTaskDroppedStale(taskID: "tool-stale-barge", resultEpoch: 1, currentEpoch: 2))

        let snap = await session.snapshot()
        #expect(snap.stats.bargeInCount == 1 && snap.stats.backgroundToolsCompleted == 0 && snap.stats.backgroundToolsDroppedStale == 1)
        #expect(snap.completedResults.isEmpty)
        _ = await session.shutdown()
    }
}

extension W56QwenAudio4LiveRuntimeTests {
    @Test("Entering standby invalidates pending background reasoning and drops its stale result cleanly")
    func staleEpochBackgroundResultDroppedAfterStandby() async throws {
        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-stale-standby-1"))
        let gate = LiveBackgroundGate()
        let bgTask = Task {
            try await session.executeBackgroundTask(taskID: "reason-standby", kind: .reasoning, toolName: "deep_plan", operation: { try await gate.execute() })
        }
        await gate.waitUntilEntered()

        let standby = try await session.enterStandby()
        #expect(standby == .enteredStandby(newEpoch: 2, cancelledTaskIDs: ["reason-standby"]))

        await gate.release("stale standby plan")
        let dropped = try await bgTask.value
        #expect(dropped == .backgroundTaskDroppedStale(taskID: "reason-standby", resultEpoch: 1, currentEpoch: 2))

        let snap = await session.snapshot()
        #expect(snap.phase == .standby && snap.stats.backgroundToolsDroppedStale == 1 && snap.stats.backgroundToolsCompleted == 0)
        _ = await session.shutdown()
    }
}

extension W56QwenAudio4LiveRuntimeTests {
    @Test("Re-dispatching the same taskID in the same epoch uses monotonic dispatch tokens so prior cleanup or late completion never corrupts the second task")
    func sameTaskIDRedispatchInSameEpochPreservesSecondTaskHandle() async throws {
        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-redispatch-1"))
        let gate1 = LiveBackgroundGate()
        let firstTask = Task {
            try await session.executeBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup", operation: { try await gate1.execute() })
        }
        await gate1.waitUntilEntered()
        await gate1.release("first-output")
        let firstEffect = try await firstTask.value
        guard case .backgroundTaskCompleted(let firstRes) = firstEffect else {
            Issue.record("Expected first job x to complete")
            return
        }
        #expect(firstRes.outputText == "first-output" && firstRes.epoch == 1 && firstRes.dispatchID == 1)

        let gate2 = LiveBackgroundGate()
        let secondTask = Task {
            try await session.executeBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup", operation: { try await gate2.executeCancellable() })
        }
        await gate2.waitUntilEntered()

        let mid = await session.snapshot()
        #expect(mid.sessionEpoch == 1 && mid.pendingTasks.count == 1 && mid.pendingTasks[0].taskID == "x" && mid.pendingTasks[0].dispatchID == 2)

        let lateFirst = QwenAudio4LiveBackgroundResult(
            taskID: "x", kind: .toolCall, toolName: "lookup", outputText: "stale-first", succeeded: true, stamp: firstRes.stamp
        )
        let staleDrop = try await session.applyBackgroundResult(lateFirst)
        #expect(staleDrop == .backgroundTaskDroppedStale(taskID: "x", resultEpoch: 1, currentEpoch: 1))
        let stillPending = await session.snapshot()
        #expect(stillPending.pendingTasks.count == 1 && stillPending.pendingTasks[0].dispatchID == 2)

        await gate2.release("second-output")
        let secondEffect = try await secondTask.value
        if case .backgroundTaskCompleted(let secondRes) = secondEffect {
            #expect(secondRes.outputText == "second-output" && secondRes.epoch == 1 && secondRes.dispatchID == 2)
        } else {
            Issue.record("Expected second job x to complete cleanly without interference from first job x")
        }

        let gateOld = LiveBackgroundGate()
        let overlapOld = Task {
            try await session.executeBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup", operation: { try await gateOld.execute() })
        }
        await gateOld.waitUntilEntered()
        _ = try await session.triggerBargeIn()
        _ = try await session.resume()

        let gateNew = LiveBackgroundGate()
        let overlapNew = Task {
            try await session.executeBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup", operation: { try await gateNew.executeCancellable() })
        }
        await gateNew.waitUntilEntered()

        await gateOld.release("late-old-epoch")
        let oldEffect = try await overlapOld.value
        #expect(oldEffect == .backgroundTaskDroppedStale(taskID: "x", resultEpoch: 1, currentEpoch: 2))

        _ = try await session.triggerBargeIn()
        let newEffect = try await overlapNew.value
        let newCancelled = await gateNew.wasCancelled
        #expect(newCancelled && newEffect == .backgroundTaskDroppedStale(taskID: "x", resultEpoch: 2, currentEpoch: 3))
        _ = await session.shutdown()
    }

    @Test("Standby to resume lifecycle tracks standbyMs separately from activeAudioMs and shutdown drains active work")
    func standbyResumeBillingAndDeterministicShutdown() async throws {
        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-standby-1"))
        _ = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.01), sampleRate: 24_000, frameDurationMs: 80.0))
        _ = try await session.enterStandby()
        let standbyFrame = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.001), sampleRate: 24_000, frameDurationMs: 120.0))
        if case .foregroundFrameProcessed(let phase, _, _, _) = standbyFrame { #expect(phase == .standby) }
        else { Issue.record("Expected standby phase while in standby") }

        let resumed = try await session.resume(standbyDurationMs: 380.0)
        #expect(resumed == .resumed(phase: .resumed, stamp: QwenAudio4LiveStamp(epoch: 2, turnID: 2)))

        let afterResume = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.02), sampleRate: 24_000, frameDurationMs: 100.0))
        if case .foregroundFrameProcessed(let phase, _, _, _) = afterResume { #expect(phase == .activeListening) }
        else { Issue.record("Expected resumed to transition to activeListening on active audio") }

        let gate = LiveBackgroundGate()
        let inflight = Task {
            try await session.executeBackgroundTask(taskID: "drain-me", kind: .toolCall, toolName: "flush_state", operation: { try await gate.executeCancellable() })
        }
        await gate.waitUntilEntered()
        let finalStats = await session.shutdown()
        let drainedEffect = try await inflight.value
        let gateCancelled = await gate.wasCancelled
        #expect(gateCancelled)
        #expect(drainedEffect == .backgroundTaskDroppedStale(taskID: "drain-me", resultEpoch: 2, currentEpoch: 3))
        #expect(abs(finalStats.activeAudioMs - 180.0) < 1e-6 && abs(finalStats.standbyMs - 500.0) < 1e-6)
        #expect(finalStats.standbyTransitions == 1 && finalStats.resumeTransitions == 1 && finalStats.backgroundToolsDroppedStale == 1)
        await #expect(throws: BasaltError.self) {
            _ = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: Self.makePCM(amplitude: 0.01), sampleRate: 24_000))
        }
    }

    @Test("Boundary validation rejects invalid thresholds, empty or unsafe session IDs, and non-finite inputs without mutating live state")
    func boundaryValidationRejectsInvalidInputsWithoutMutation() async throws {
        let invalidConfigs = [
            QwenAudio4LiveSessionConfig(sessionID: ""),
            QwenAudio4LiveSessionConfig(sessionID: "   "),
            QwenAudio4LiveSessionConfig(sessionID: "../escape"),
            QwenAudio4LiveSessionConfig(sessionID: "ok-id", sampleRate: 1),
            QwenAudio4LiveSessionConfig(sessionID: "ok-id", thresholds: QwenAudio4LiveThresholds(energyThresholdDB: 5.0)),
            QwenAudio4LiveSessionConfig(sessionID: "ok-id", thresholds: QwenAudio4LiveThresholds(pauseMs: 0.0)),
            QwenAudio4LiveSessionConfig(sessionID: "ok-id", thresholds: QwenAudio4LiveThresholds(interjectConfidenceThreshold: 1.2)),
            QwenAudio4LiveSessionConfig(sessionID: "ok-id", thresholds: QwenAudio4LiveThresholds(interjectConfidenceThreshold: .nan)),
        ]
        for cfg in invalidConfigs {
            #expect(throws: BasaltError.self) { _ = try QwenAudio4LiveSessionActor(config: cfg) }
        }

        let session = try QwenAudio4LiveSessionActor(config: QwenAudio4LiveSessionConfig(sessionID: "live-valid-1"))
        let before = await session.snapshot()
        await #expect(throws: BasaltError.self) { _ = try await session.updateThresholds(QwenAudio4LiveThresholds(pauseMs: -10.0)) }
        await #expect(throws: BasaltError.self) { _ = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: [.nan, 0.1], sampleRate: 24_000)) }
        await #expect(throws: BasaltError.self) { _ = try await session.processAudioFrame(QwenAudio4LiveAudioFrame(pcmSamples: [0.1], sampleRate: 24_000, toneConfidence: 1.5)) }
        await #expect(throws: BasaltError.self) { _ = try await session.resume(standbyDurationMs: -1.0) }
        let after = await session.snapshot()
        #expect(before == after)
        _ = await session.shutdown()
    }
}

extension W56QwenAudio4LiveRuntimeTests {
    @Test("REST controller creates, inspects, posts JSON and SSE events, and deletes live sessions end-to-end")
    func restControllerLifecycleAndSSERoundTrip() async throws {
        let registry = LiveSessionRegistry()
        let router = Router(context: BasicRequestContext.self)
        QwenAudio4LiveController(control: await registry.makeControl()).registerRoutes(on: router)

        try await Application(router: router).test(.router) { client in
            let createBody = #"{"session_id":"rest-live-1","model":"qwen-audio-4-live","sample_rate":24000,"thresholds":{"energy_threshold_db":-28.0,"pause_ms":300.0,"interject_confidence_threshold":0.7}}"#
            let created: QwenAudio4LiveSessionSnapshotDTO = try await client.execute(
                uri: "/v1/audio/live/sessions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: createBody)
            ) { res in
                #expect(res.status == .created)
                return try JSONDecoder().decode(QwenAudio4LiveSessionSnapshotDTO.self, from: Data(res.body.readableBytesView))
            }
            #expect(created.sessionID == "rest-live-1" && created.phase == "active_listening" && created.sessionEpoch == 1)

            let dispatchJSON = #"{"type":"dispatch_tool","task_id":"rest-tool-1","background_kind":"tool_call","tool_name":"lookup"}"#
            let dispatched: QwenAudio4LiveEventResponseDTO = try await client.execute(
                uri: "/v1/audio/live/sessions/rest-live-1/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: dispatchJSON)
            ) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(QwenAudio4LiveEventResponseDTO.self, from: Data(res.body.readableBytesView))
            }
            let issued = try #require(dispatched.stamp)
            #expect(dispatched.session.pendingTaskIDs == ["rest-tool-1"] && issued.dispatchID == 1)

            let bargeResp: QwenAudio4LiveEventResponseDTO = try await client.execute(
                uri: "/v1/audio/live/sessions/rest-live-1/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: #"{"type":"barge_in"}"#)
            ) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(QwenAudio4LiveEventResponseDTO.self, from: Data(res.body.readableBytesView))
            }
            #expect(bargeResp.cancelledTaskIDs == ["rest-tool-1"] && bargeResp.session.sessionEpoch == 2)

            let staleComplete = #"{"type":"complete_tool","task_id":"rest-tool-1","tool_name":"lookup","output_text":"late","epoch":\#(issued.epoch),"turn_id":\#(issued.turnID),"dispatch_id":\#(issued.dispatchID)}"#
            let staleResp: QwenAudio4LiveEventResponseDTO = try await client.execute(
                uri: "/v1/audio/live/sessions/rest-live-1/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: staleComplete)
            ) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(QwenAudio4LiveEventResponseDTO.self, from: Data(res.body.readableBytesView))
            }
            #expect(staleResp.droppedStaleTaskID == "rest-tool-1" && staleResp.session.stats.backgroundToolsDroppedStale == 1)

            let pcmB64 = AudioChunk(samples: Self.makePCM(amplitude: 0.05, count: 480), sampleRate: 24_000).encodePCM16LE().base64EncodedString()
            let sseBody = #"{"type":"audio_frame","audio_base64":"\#(pcmB64)","sample_rate":24000,"stream":true}"#
            let ssePayload: String = try await client.execute(
                uri: "/v1/audio/live/sessions/rest-live-1/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: sseBody)
            ) { res in
                #expect(res.status == .ok && res.headers[.contentType]?.contains("text/event-stream") == true)
                return String(decoding: Data(res.body.readableBytesView), as: UTF8.self)
            }
            #expect(ssePayload.contains("event: live.effect") && ssePayload.contains("event: live.done"))

            let deleted: QwenAudio4LiveDeleteResponseDTO = try await client.execute(uri: "/v1/audio/live/sessions/rest-live-1", method: .delete) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(QwenAudio4LiveDeleteResponseDTO.self, from: Data(res.body.readableBytesView))
            }
            #expect(deleted.deleted && deleted.sessionID == "rest-live-1" && deleted.finalStats.foregroundFramesProcessed == 1)

            let missingStatus = try await client.execute(uri: "/v1/audio/live/sessions/rest-live-1", method: .get) { $0.status }
            #expect(missingStatus == .notFound)
        }
    }

    @Test("REST controller rejects invalid thresholds, bad session IDs, duplicate keys with 400 without mutating live state, and returns 503 when unconfigured")
    func restControllerBoundaryValidationPreservesLiveState() async throws {
        let registry = LiveSessionRegistry()
        let router = Router(context: BasicRequestContext.self)
        QwenAudio4LiveController(control: await registry.makeControl()).registerRoutes(on: router)

        try await Application(router: router).test(.router) { client in
            let created: QwenAudio4LiveSessionSnapshotDTO = try await client.execute(
                uri: "/v1/audio/live/sessions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: #"{"session_id":"rest-guard-1"}"#)
            ) { res in
                #expect(res.status == .created)
                return try JSONDecoder().decode(QwenAudio4LiveSessionSnapshotDTO.self, from: Data(res.body.readableBytesView))
            }

            let badEventPayloads = [
                #"{"type":"complete_tool","task_id":"x","tool_name":"lookup","epoch":1,"turn_id":1}"#,
                #"{"type":"complete_tool","task_id":"x","tool_name":"lookup","epoch":1,"turn_id":1,"dispatch_id":0}"#,
                #"{"type":"update_thresholds","thresholds":{"energy_threshold_db":10.0,"pause_ms":-5.0,"interject_confidence_threshold":0.7}}"#,
                #"{"type":"barge_in","type":"resume"}"#,
                #"{"type":"barge_in","unknown_field":1}"#,
                #"{"type":"audio_frame","pcm_samples":[0.1],"sample_rate":24000,"tone_confidence":1.5}"#,
            ]
            for payload in badEventPayloads {
                let status = try await client.execute(
                    uri: "/v1/audio/live/sessions/rest-guard-1/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: payload)
                ) { $0.status }
                #expect(status == .badRequest)
            }
            let badPathStatus = try await client.execute(
                uri: "/v1/audio/live/sessions/%20%20/events", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: #"{"type":"barge_in"}"#)
            ) { $0.status }
            #expect(badPathStatus == .badRequest)

            let unchanged: QwenAudio4LiveSessionSnapshotDTO = try await client.execute(uri: "/v1/audio/live/sessions/rest-guard-1", method: .get) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(QwenAudio4LiveSessionSnapshotDTO.self, from: Data(res.body.readableBytesView))
            }
            #expect(unchanged == created)
        }

        let unconfiguredRouter = Router(context: BasicRequestContext.self)
        QwenAudio4LiveController(control: nil).registerRoutes(on: unconfiguredRouter)
        try await Application(router: unconfiguredRouter).test(.router) { client in
            let emptyIDStatus = try await client.execute(
                uri: "/v1/audio/live/sessions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: #"{"session_id":"   "}"#)
            ) { $0.status }
            #expect(emptyIDStatus == .badRequest)

            let unavailableStatus = try await client.execute(
                uri: "/v1/audio/live/sessions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: #"{"session_id":"valid-id"}"#)
            ) { $0.status }
            #expect(unavailableStatus == .serviceUnavailable)
        }
    }
}

extension W56QwenAudio4LiveRuntimeTests {
    @Test("The completion must identify the exact pending dispatch")
    func requiresIssuedStampAndTool() throws {
        var core = try QwenAudio4LiveRuntimeCore(config: .init(sessionID: "dispatch-stamp"))
        let old = try core.registerBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup")
        _ = core.completeBackgroundTask(.init(task: old, outputText: "first", succeeded: true))
        let pending = try core.registerBackgroundTask(taskID: "x", kind: .toolCall, toolName: "lookup")
        let wrongTurn = QwenAudio4LiveStamp(epoch: 1, turnID: 2, dispatchID: pending.dispatchID)
        for (stamp, kind, name) in [(core.currentStamp, pending.kind, "lookup"), (wrongTurn, .toolCall, "lookup"),
                                    (pending.stamp, .reasoning, "lookup"), (pending.stamp, .toolCall, "other")] {
            let stale = QwenAudio4LiveBackgroundResult(taskID: "x", kind: kind, toolName: name, outputText: "late", succeeded: true, stamp: stamp)
            let effect = core.completeBackgroundTask(stale)
            #expect(effect == .backgroundTaskDroppedStale(taskID: "x", resultEpoch: 1, currentEpoch: 1))
            #expect(core.pendingTasks == [pending] && core.completedResults.count == 1)
        }
        let current = QwenAudio4LiveBackgroundResult(task: pending, outputText: "new", succeeded: true)
        let accepted = core.completeBackgroundTask(current)
        #expect(accepted == .backgroundTaskCompleted(current) && core.pendingTasks.isEmpty)
    }
}
