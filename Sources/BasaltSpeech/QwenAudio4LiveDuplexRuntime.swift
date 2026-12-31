import BasaltCore
import Foundation

public enum QwenAudio4LivePhase: String, Sendable, Codable, Equatable, CaseIterable {
    case standby, activeListening = "active_listening", speaking
    case duplexOverlap = "duplex_overlap", bargeInInterjecting = "barge_in_interjecting", resumed
}

public enum QwenAudio4LiveBackgroundKind: String, Sendable, Codable, Equatable, CaseIterable {
    case reasoning, toolCall = "tool_call"
}

public struct QwenAudio4LiveStamp: Sendable, Codable, Equatable {
    public let epoch, turnID, dispatchID: UInt64
    enum CodingKeys: String, CodingKey { case epoch, turnID = "turn_id", dispatchID = "dispatch_id" }
    public init(epoch: UInt64, turnID: UInt64, dispatchID: UInt64 = 0) {
        (self.epoch, self.turnID, self.dispatchID) = (epoch, turnID, dispatchID)
    }
}

public struct QwenAudio4LiveThresholds: Sendable, Codable, Equatable {
    public static let minEnergyDB: Double = -120.0, maxEnergyDB: Double = 0.0, maxPauseMs: Double = 60_000.0
    public var energyThresholdDB, pauseMs, interjectConfidenceThreshold: Double

    enum CodingKeys: String, CodingKey {
        case energyThresholdDB = "energy_threshold_db", pauseMs = "pause_ms"
        case interjectConfidenceThreshold = "interject_confidence_threshold"
    }

    public init(energyThresholdDB: Double = -32.0, pauseMs: Double = 450.0, interjectConfidenceThreshold: Double = 0.65) {
        (self.energyThresholdDB, self.pauseMs, self.interjectConfidenceThreshold) =
            (energyThresholdDB, pauseMs, interjectConfidenceThreshold)
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard energyThresholdDB.isFinite, energyThresholdDB >= Self.minEnergyDB, energyThresholdDB <= Self.maxEnergyDB else { throw .invalidRequestStructure(details: "qwen4-live: energy_threshold_db out of range") }
        guard pauseMs.isFinite, pauseMs > 0.0, pauseMs <= Self.maxPauseMs else { throw .invalidRequestStructure(details: "qwen4-live: pause_ms out of range") }
        guard interjectConfidenceThreshold.isFinite, interjectConfidenceThreshold > 0.0, interjectConfidenceThreshold <= 1.0 else { throw .invalidRequestStructure(details: "qwen4-live: interject_confidence_threshold out of range") }
        return self
    }
}

public struct QwenAudio4LiveSessionConfig: Sendable, Codable, Equatable {
    public static let defaultModelID = "qwen-audio-4-live", defaultFrameSamples = 1_920
    public static let maxSessionIDLength = 128, maxPendingTasksLimit = 64

    public var sessionID, modelID: String
    public var sampleRate, frameSamples, maxPendingBackgroundTasks: Int
    public var thresholds: QwenAudio4LiveThresholds

    enum CodingKeys: String, CodingKey {
        case sessionID = "session_id", modelID = "model_id", sampleRate = "sample_rate"
        case frameSamples = "frame_samples", thresholds, maxPendingBackgroundTasks = "max_pending_background_tasks"
    }

    public init(
        sessionID: String, modelID: String = QwenAudio4LiveSessionConfig.defaultModelID,
        sampleRate: Int = SpeechRequest.defaultSampleRate, frameSamples: Int = QwenAudio4LiveSessionConfig.defaultFrameSamples,
        thresholds: QwenAudio4LiveThresholds = .init(), maxPendingBackgroundTasks: Int = 8
    ) {
        (self.sessionID, self.modelID, self.sampleRate, self.frameSamples, self.thresholds, self.maxPendingBackgroundTasks) =
            (sessionID, modelID, sampleRate, frameSamples, thresholds, maxPendingBackgroundTasks)
    }

    @discardableResult
    public static func validateIdentifier(
        _ raw: String, field: String, maxLength: Int = QwenAudio4LiveSessionConfig.maxSessionIDLength
    ) throws(BasaltError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == raw, trimmed.count <= maxLength, !trimmed.contains("..") else {
            throw .invalidRequestStructure(details: "qwen4-live: \(field) must be a valid non-empty identifier")
        }
        let valid = trimmed.unicodeScalars.allSatisfy { s in
            (s >= "a" && s <= "z") || (s >= "A" && s <= "Z") || (s >= "0" && s <= "9") || s == "-" || s == "_" || s == "."
        }
        guard valid else { throw .invalidRequestStructure(details: "qwen4-live: \(field) contains unsupported characters") }
        return trimmed
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        _ = try Self.validateIdentifier(sessionID, field: "session_id")
        let trimmedModel = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedModel.isEmpty, trimmedModel.count <= 256 else { throw .invalidRequestStructure(details: "qwen4-live: invalid model_id") }
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else { throw .invalidRequestStructure(details: "qwen4-live: sample_rate out of range") }
        guard frameSamples >= 1, frameSamples <= AudioChunk.validSampleRateRange.upperBound else { throw .invalidRequestStructure(details: "qwen4-live: frame_samples out of bounds") }
        _ = try thresholds.validated()
        guard maxPendingBackgroundTasks >= 1, maxPendingBackgroundTasks <= Self.maxPendingTasksLimit else { throw .invalidRequestStructure(details: "qwen4-live: max_pending_background_tasks out of bounds") }
        return self
    }
}

public struct QwenAudio4LiveSessionStats: Sendable, Codable, Equatable {
    public var activeAudioMs = 0.0, standbyMs = 0.0
    public var bargeInCount = 0, backgroundToolsCompleted = 0, backgroundToolsFailed = 0
    public var backgroundToolsDispatched = 0, backgroundToolsDroppedStale = 0
    public var foregroundFramesProcessed = 0, duplexOverlapFrames = 0
    public var standbyTransitions = 0, resumeTransitions = 0

    enum CodingKeys: String, CodingKey {
        case activeAudioMs = "active_audio_ms", standbyMs = "standby_ms", bargeInCount = "barge_in_count"
        case backgroundToolsCompleted = "background_tools_completed", backgroundToolsFailed = "background_tools_failed"
        case backgroundToolsDispatched = "background_tools_dispatched", backgroundToolsDroppedStale = "background_tools_dropped_stale"
        case foregroundFramesProcessed = "foreground_frames_processed", duplexOverlapFrames = "duplex_overlap_frames"
        case standbyTransitions = "standby_transitions", resumeTransitions = "resume_transitions"
    }

    public init() {}
}

public struct QwenAudio4LivePendingTask: Sendable, Codable, Equatable {
    public let taskID, toolName, argumentsJSON: String
    public let kind: QwenAudio4LiveBackgroundKind
    public let stamp: QwenAudio4LiveStamp
    public var issuedEpoch: UInt64 { stamp.epoch }
    public var issuedTurnID: UInt64 { stamp.turnID }
    public var dispatchID: UInt64 { stamp.dispatchID }

    public init(taskID: String, kind: QwenAudio4LiveBackgroundKind, toolName: String, argumentsJSON: String, stamp: QwenAudio4LiveStamp) {
        (self.taskID, self.kind, self.toolName, self.argumentsJSON, self.stamp) = (taskID, kind, toolName, argumentsJSON, stamp)
    }
}

public struct QwenAudio4LiveBackgroundResult: Sendable, Codable, Equatable {
    public let taskID, toolName, outputText: String
    public let kind: QwenAudio4LiveBackgroundKind
    public let succeeded: Bool
    public let stamp: QwenAudio4LiveStamp
    public var epoch: UInt64 { stamp.epoch }
    public var turnID: UInt64 { stamp.turnID }
    public var dispatchID: UInt64 { stamp.dispatchID }

    public init(
        taskID: String, kind: QwenAudio4LiveBackgroundKind, toolName: String,
        outputText: String, succeeded: Bool, stamp: QwenAudio4LiveStamp
    ) { (self.taskID, self.kind, self.toolName, self.outputText, self.succeeded, self.stamp) = (taskID, kind, toolName, outputText, succeeded, stamp) }

    public init(task: QwenAudio4LivePendingTask, outputText: String, succeeded: Bool) {
        self.init(taskID: task.taskID, kind: task.kind, toolName: task.toolName, outputText: outputText, succeeded: succeeded, stamp: task.stamp)
    }
}

public struct QwenAudio4LiveAudioFrame: Sendable, Codable, Equatable {
    public static let maxFrameSamples = 192_000, maxFrameDurationMs = 60_000.0
    public var pcmSamples: [Float]
    public var sampleRate: Int
    public var toneConfidence, frameDurationMs: Double?
    public var assistantSpeaking: Bool

    public init(
        pcmSamples: [Float], sampleRate: Int = SpeechRequest.defaultSampleRate,
        toneConfidence: Double? = nil, assistantSpeaking: Bool = false, frameDurationMs: Double? = nil
    ) {
        (self.pcmSamples, self.sampleRate, self.toneConfidence, self.assistantSpeaking, self.frameDurationMs) =
            (pcmSamples, sampleRate, toneConfidence, assistantSpeaking, frameDurationMs)
    }

    public func validatedDurationMs() throws(BasaltError) -> Double {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else { throw .invalidRequestStructure(details: "qwen4-live: frame sample_rate out of range") }
        guard !pcmSamples.isEmpty, pcmSamples.count <= Self.maxFrameSamples else { throw .invalidRequestStructure(details: "qwen4-live: pcm_samples count out of bounds") }
        guard pcmSamples.allSatisfy({ $0.isFinite }) else { throw .invalidRequestStructure(details: "qwen4-live: pcm_samples must be finite") }
        if let explicit = frameDurationMs {
            guard explicit.isFinite, explicit > 0.0, explicit <= Self.maxFrameDurationMs else { throw .invalidRequestStructure(details: "qwen4-live: invalid frame_duration_ms") }
            return explicit
        }
        return Double(pcmSamples.count) * 1_000.0 / Double(sampleRate)
    }

    public static func computeEnergyDB(_ samples: [Float]) -> Double {
        guard !samples.isEmpty else { return QwenAudio4LiveThresholds.minEnergyDB }
        var sumSq = 0.0, count = 0
        for sample in samples where sample.isFinite {
            let clamped = min(1.0, max(-1.0, Double(sample)))
            sumSq += clamped * clamped
            count += 1
        }
        guard count > 0 else { return QwenAudio4LiveThresholds.minEnergyDB }
        let rms = (sumSq / Double(count)).squareRoot()
        guard rms > 1e-6 else { return QwenAudio4LiveThresholds.minEnergyDB }
        return min(QwenAudio4LiveThresholds.maxEnergyDB, max(QwenAudio4LiveThresholds.minEnergyDB, 20.0 * log10(rms)))
    }
}

public struct QwenAudio4LiveBackgroundDispatch: Sendable {
    public let taskID, toolName, argumentsJSON: String
    public let kind: QwenAudio4LiveBackgroundKind
    public let operation: @Sendable () async throws -> String

    public init(
        taskID: String, kind: QwenAudio4LiveBackgroundKind = .toolCall, toolName: String,
        argumentsJSON: String = "{}", operation: @escaping @Sendable () async throws -> String
    ) {
        (self.taskID, self.kind, self.toolName, self.argumentsJSON, self.operation) =
            (taskID, kind, toolName, argumentsJSON, operation)
    }
}

public enum QwenAudio4LiveEffect: Sendable, Equatable {
    case foregroundFrameProcessed(phase: QwenAudio4LivePhase, energyDB: Double, toneConfidence: Double, stamp: QwenAudio4LiveStamp)
    case speakingStarted(stamp: QwenAudio4LiveStamp)
    case bargeInTriggered(stamp: QwenAudio4LiveStamp, cancelledTaskIDs: [String])
    case enteredStandby(newEpoch: UInt64, cancelledTaskIDs: [String])
    case resumed(phase: QwenAudio4LivePhase, stamp: QwenAudio4LiveStamp)
    case backgroundTaskDispatched(stamp: QwenAudio4LiveStamp)
    case backgroundTaskCompleted(QwenAudio4LiveBackgroundResult)
    case backgroundTaskDroppedStale(taskID: String, resultEpoch: UInt64, currentEpoch: UInt64)
    case thresholdsUpdated(QwenAudio4LiveThresholds)
    case sessionClosed(stats: QwenAudio4LiveSessionStats, cancelledTaskIDs: [String])
}

public struct QwenAudio4LiveRuntimeCore: Sendable, Equatable {
    public static let maxRetainedResults = 64

    public let config: QwenAudio4LiveSessionConfig
    public private(set) var phase: QwenAudio4LivePhase
    public private(set) var sessionEpoch: UInt64 = 1, turnID: UInt64 = 1
    public private(set) var isClosed = false
    public private(set) var thresholds: QwenAudio4LiveThresholds
    public private(set) var pendingTasks: [QwenAudio4LivePendingTask] = []
    public private(set) var completedResults: [QwenAudio4LiveBackgroundResult] = []
    public private(set) var stats = QwenAudio4LiveSessionStats()
    public private(set) var accumulatedPauseMs = 0.0, lastEnergyDB = QwenAudio4LiveThresholds.minEnergyDB, lastToneConfidence = 0.0
    private var hasUserSpeechInTurn = false
    private var nextTaskDispatchID: UInt64 = 0

    public var currentStamp: QwenAudio4LiveStamp { QwenAudio4LiveStamp(epoch: sessionEpoch, turnID: turnID) }

    public init(config: QwenAudio4LiveSessionConfig, initialPhase: QwenAudio4LivePhase = .activeListening) throws(BasaltError) {
        let validated = try config.validated()
        (self.config, self.phase, self.thresholds) = (validated, initialPhase, validated.thresholds)
    }

    public mutating func processAudioFrame(_ frame: QwenAudio4LiveAudioFrame) throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        let durationMs = try frame.validatedDurationMs()
        let energyDB = QwenAudio4LiveAudioFrame.computeEnergyDB(frame.pcmSamples)
        let confidence = try resolveToneConfidence(frame.toneConfidence, energyDB: energyDB)
        (lastEnergyDB, lastToneConfidence) = (energyDB, confidence)
        stats.foregroundFramesProcessed += 1
        if phase == .standby {
            stats.standbyMs += durationMs
            return .foregroundFrameProcessed(phase: phase, energyDB: energyDB, toneConfidence: confidence, stamp: currentStamp)
        }
        return applyActiveAudioFrame(durationMs: durationMs, energyDB: energyDB, toneConfidence: confidence, assistantSpeaking: frame.assistantSpeaking)
    }

    public mutating func beginSpeaking() throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        guard phase != .standby else { throw .invalidRequestStructure(details: "qwen4-live: cannot speak in standby") }
        (phase, accumulatedPauseMs) = (.speaking, 0.0)
        return .speakingStarted(stamp: currentStamp)
    }

    public mutating func triggerBargeIn() throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        let cancelled = invalidateEpochAndClearPending()
        turnID &+= 1; stats.bargeInCount += 1
        (phase, accumulatedPauseMs, hasUserSpeechInTurn) = (.bargeInInterjecting, 0.0, false)
        return .bargeInTriggered(stamp: currentStamp, cancelledTaskIDs: cancelled)
    }

    public mutating func enterStandby() throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        let cancelled = invalidateEpochAndClearPending()
        stats.standbyTransitions += 1
        (phase, accumulatedPauseMs, hasUserSpeechInTurn) = (.standby, 0.0, false)
        return .enteredStandby(newEpoch: sessionEpoch, cancelledTaskIDs: cancelled)
    }

    public mutating func resume(standbyDurationMs: Double = 0.0) throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        guard standbyDurationMs.isFinite, standbyDurationMs >= 0.0, standbyDurationMs <= 86_400_000.0 else { throw .invalidRequestStructure(details: "qwen4-live: invalid standby_duration_ms") }
        stats.standbyMs += standbyDurationMs
        if phase == .standby || phase == .bargeInInterjecting {
            turnID &+= 1; stats.resumeTransitions += 1
            (phase, accumulatedPauseMs, hasUserSpeechInTurn) = (.resumed, 0.0, false)
        }
        return .resumed(phase: phase, stamp: currentStamp)
    }

    public mutating func updateThresholds(_ updated: QwenAudio4LiveThresholds) throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !isClosed else { throw .modelNotLoaded }
        thresholds = try updated.validated()
        return .thresholdsUpdated(thresholds)
    }
}

extension QwenAudio4LiveRuntimeCore {
    public mutating func registerBackgroundTask(
        taskID: String, kind: QwenAudio4LiveBackgroundKind, toolName: String, argumentsJSON: String = "{}"
    ) throws(BasaltError) -> QwenAudio4LivePendingTask {
        guard !isClosed else { throw .modelNotLoaded }
        guard phase != .standby else { throw .invalidRequestStructure(details: "qwen4-live: cannot dispatch background task in standby") }
        let validTaskID = try QwenAudio4LiveSessionConfig.validateIdentifier(taskID, field: "task_id")
        let trimmedTool = toolName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedTool.isEmpty, trimmedTool.count <= 128 else { throw .invalidRequestStructure(details: "qwen4-live: invalid tool_name") }
        guard !pendingTasks.contains(where: { $0.taskID == validTaskID }) else { throw .invalidRequestStructure(details: "qwen4-live: duplicate pending task_id") }
        guard pendingTasks.count < config.maxPendingBackgroundTasks else { throw .serverBusy(retryAfterSeconds: 1) }
        guard nextTaskDispatchID < .max else { throw .serverBusy(retryAfterSeconds: 1) }
        nextTaskDispatchID += 1
        let stamped = QwenAudio4LiveStamp(epoch: sessionEpoch, turnID: turnID, dispatchID: nextTaskDispatchID)
        let task = QwenAudio4LivePendingTask(taskID: validTaskID, kind: kind, toolName: trimmedTool, argumentsJSON: argumentsJSON, stamp: stamped)
        pendingTasks.append(task)
        stats.backgroundToolsDispatched += 1
        return task
    }

    public mutating func completeBackgroundTask(_ result: QwenAudio4LiveBackgroundResult) -> QwenAudio4LiveEffect {
        guard !isClosed, result.epoch == sessionEpoch, result.dispatchID != 0,
              let index = pendingTasks.firstIndex(where: { pending in
                  pending.taskID == result.taskID && pending.stamp == result.stamp
                      && pending.kind == result.kind && pending.toolName == result.toolName
              }) else {
            stats.backgroundToolsDroppedStale += 1
            return .backgroundTaskDroppedStale(taskID: result.taskID, resultEpoch: result.epoch, currentEpoch: sessionEpoch)
        }
        pendingTasks.remove(at: index)
        if result.succeeded { stats.backgroundToolsCompleted += 1 } else { stats.backgroundToolsFailed += 1 }
        if completedResults.count >= Self.maxRetainedResults { completedResults.removeFirst() }
        completedResults.append(result)
        return .backgroundTaskCompleted(result)
    }

    public mutating func markClosed() -> (stats: QwenAudio4LiveSessionStats, cancelledTaskIDs: [String]) {
        guard !isClosed else { return (stats, []) }
        isClosed = true
        let cancelled = invalidateEpochAndClearPending()
        phase = .standby
        return (stats, cancelled)
    }

    private func resolveToneConfidence(_ explicit: Double?, energyDB: Double) throws(BasaltError) -> Double {
        if let explicit {
            guard explicit.isFinite, (0.0 ... 1.0).contains(explicit) else { throw .invalidRequestStructure(details: "qwen4-live: invalid tone_confidence") }
            return explicit
        }
        return min(1.0, max(0.0, energyDB - thresholds.energyThresholdDB) / 24.0)
    }

    private mutating func invalidateEpochAndClearPending() -> [String] {
        sessionEpoch &+= 1
        let cancelled = pendingTasks.map(\.taskID)
        pendingTasks.removeAll()
        return cancelled
    }

    private mutating func applyActiveAudioFrame(
        durationMs: Double, energyDB: Double, toneConfidence: Double, assistantSpeaking: Bool
    ) -> QwenAudio4LiveEffect {
        stats.activeAudioMs += durationMs
        let isSpeech = energyDB >= thresholds.energyThresholdDB
        if phase == .resumed { phase = assistantSpeaking ? .speaking : .activeListening }
        else if assistantSpeaking, phase == .activeListening { phase = .speaking }
        if phase == .speaking || phase == .duplexOverlap {
            if let barge = evaluateSpeakingOverlap(durationMs: durationMs, isSpeech: isSpeech, toneConfidence: toneConfidence, assistantSpeaking: assistantSpeaking) { return barge }
        } else {
            advanceListeningOrBargeInPause(durationMs: durationMs, isSpeech: isSpeech)
        }
        return .foregroundFrameProcessed(phase: phase, energyDB: energyDB, toneConfidence: toneConfidence, stamp: currentStamp)
    }

    private mutating func evaluateSpeakingOverlap(
        durationMs: Double, isSpeech: Bool, toneConfidence: Double, assistantSpeaking: Bool
    ) -> QwenAudio4LiveEffect? {
        if isSpeech {
            accumulatedPauseMs = 0.0; stats.duplexOverlapFrames += 1
            if toneConfidence >= thresholds.interjectConfidenceThreshold {
                let cancelled = invalidateEpochAndClearPending()
                turnID &+= 1; stats.bargeInCount += 1; (phase, hasUserSpeechInTurn) = (.bargeInInterjecting, true)
                return .bargeInTriggered(stamp: currentStamp, cancelledTaskIDs: cancelled)
            }
            phase = .duplexOverlap
            return nil
        }
        accumulatedPauseMs += durationMs
        if phase == .duplexOverlap, accumulatedPauseMs >= thresholds.pauseMs { (accumulatedPauseMs, phase) = (0.0, assistantSpeaking ? .speaking : .activeListening) }
        return nil
    }

    private mutating func advanceListeningOrBargeInPause(durationMs: Double, isSpeech: Bool) {
        if isSpeech { (accumulatedPauseMs, hasUserSpeechInTurn) = (0.0, true); return }
        accumulatedPauseMs += durationMs
        guard accumulatedPauseMs >= thresholds.pauseMs else { return }
        accumulatedPauseMs = 0.0
        if phase == .bargeInInterjecting { (phase, hasUserSpeechInTurn) = (.activeListening, false) }
        else if phase == .activeListening, hasUserSpeechInTurn { turnID &+= 1; hasUserSpeechInTurn = false }
    }
}

public actor QwenAudio4LiveSessionActor {
    private enum CancelWaiterSlot { case armed(UInt64), waiting(CheckedContinuation<Void, Never>), triggered }
    private enum BackgroundRaceOutcome: Sendable { case completed(String), failed(String), invalidated }
    fileprivate struct DispatchKey: Hashable, Sendable { let taskID: String, epoch: UInt64, token: UInt64 }
    fileprivate struct ArmedEntry: Sendable {
        let index: Int, pending: QwenAudio4LivePendingTask, key: DispatchKey
        let operation: @Sendable () async throws -> String
    }

    private var core: QwenAudio4LiveRuntimeCore
    private var waiterStates: [DispatchKey: CancelWaiterSlot] = [:]
    private var activeBackgroundCount = 0
    private var drainWaiters: [CheckedContinuation<Void, Never>] = []

    public init(config: QwenAudio4LiveSessionConfig, initialPhase: QwenAudio4LivePhase = .activeListening) throws(BasaltError) {
        self.core = try QwenAudio4LiveRuntimeCore(config: config, initialPhase: initialPhase)
    }

    public static func withSession<T: Sendable>(
        config: QwenAudio4LiveSessionConfig, initialPhase: QwenAudio4LivePhase = .activeListening,
        operation: (QwenAudio4LiveSessionActor) async throws -> T
    ) async throws -> T {
        let session = try QwenAudio4LiveSessionActor(config: config, initialPhase: initialPhase)
        defer { _ = await session.shutdown() }
        return try await operation(session)
    }

    public func snapshot() -> QwenAudio4LiveRuntimeCore { core }
    public func beginSpeaking() throws(BasaltError) -> QwenAudio4LiveEffect { try core.beginSpeaking() }
    public func resume(standbyDurationMs: Double = 0.0) throws(BasaltError) -> QwenAudio4LiveEffect { try core.resume(standbyDurationMs: standbyDurationMs) }
    public func updateThresholds(_ updated: QwenAudio4LiveThresholds) throws(BasaltError) -> QwenAudio4LiveEffect { try core.updateThresholds(updated) }

    public func processAudioFrame(_ frame: QwenAudio4LiveAudioFrame) throws(BasaltError) -> QwenAudio4LiveEffect {
        let effect = try core.processAudioFrame(frame)
        if case .bargeInTriggered = effect { triggerAllCancelWaiters() }
        return effect
    }

    public func triggerBargeIn() throws(BasaltError) -> QwenAudio4LiveEffect {
        let effect = try core.triggerBargeIn()
        triggerAllCancelWaiters()
        return effect
    }

    public func enterStandby() throws(BasaltError) -> QwenAudio4LiveEffect {
        let effect = try core.enterStandby()
        triggerAllCancelWaiters()
        return effect
    }

    public func registerBackgroundTask(
        taskID: String, kind: QwenAudio4LiveBackgroundKind = .toolCall, toolName: String, argumentsJSON: String = "{}"
    ) throws(BasaltError) -> QwenAudio4LivePendingTask {
        try core.registerBackgroundTask(taskID: taskID, kind: kind, toolName: toolName, argumentsJSON: argumentsJSON)
    }

    public func applyBackgroundResult(_ result: QwenAudio4LiveBackgroundResult) throws(BasaltError) -> QwenAudio4LiveEffect {
        guard !core.isClosed else { throw .modelNotLoaded }
        return core.completeBackgroundTask(result)
    }

    public func executeBackgroundTask(
        taskID: String, kind: QwenAudio4LiveBackgroundKind = .toolCall, toolName: String,
        argumentsJSON: String = "{}", operation: @escaping @Sendable () async throws -> String
    ) async throws(BasaltError) -> QwenAudio4LiveEffect {
        let pending = try core.registerBackgroundTask(taskID: taskID, kind: kind, toolName: toolName, argumentsJSON: argumentsJSON)
        let entry = ArmedEntry(index: 0, pending: pending, key: armBackgroundExecution(for: pending), operation: operation)
        return await runAndFinalize(entry)
    }

    public func executeBackgroundBatch(_ dispatches: [QwenAudio4LiveBackgroundDispatch]) async throws(BasaltError) -> [QwenAudio4LiveEffect] {
        guard !core.isClosed else { throw .modelNotLoaded }
        guard core.phase != .standby else { throw .invalidRequestStructure(details: "qwen4-live: cannot dispatch batch in standby") }
        try validateBatchDispatches(dispatches)
        let entries = try armBatchEntries(dispatches)
        return await withTaskGroup(of: (Int, QwenAudio4LiveEffect).self) { group in
            for entry in entries { group.addTask { (entry.index, await self.runAndFinalize(entry)) } }
            var ordered = Array<QwenAudio4LiveEffect?>(repeating: nil, count: entries.count)
            for await (idx, effect) in group { ordered[idx] = effect }
            return ordered.compactMap { $0 }
        }
    }

    public nonisolated consuming func shutdown() async -> QwenAudio4LiveSessionStats {
        await closeAndDrain()
    }

    private func closeAndDrain() async -> QwenAudio4LiveSessionStats {
        await withTaskCancellationShield {
            _ = core.markClosed(); triggerAllCancelWaiters(); await waitForBackgroundDrain()
            return core.stats
        }
    }
}

private extension QwenAudio4LiveSessionActor {
    nonisolated static func makeCompletion(for task: QwenAudio4LivePendingTask, outputText: String, succeeded: Bool) -> QwenAudio4LiveBackgroundResult {
        QwenAudio4LiveBackgroundResult(task: task, outputText: outputText, succeeded: succeeded)
    }

    func runAndFinalize(_ entry: ArmedEntry) async -> QwenAudio4LiveEffect {
        let dispatchedTask = entry.pending
        defer { finishBackgroundExecution(key: entry.key) }
        let outcome = await Self.runStructuredBackgroundOperation(
            registerCancelWaiter: { await self.waitForEpochInvalidation(key: entry.key, expectedEpoch: dispatchedTask.issuedEpoch) },
            clearCancelWaiter: { await self.triggerCancelWaiter(key: entry.key) },
            operation: entry.operation
        )
        return core.completeBackgroundTask(Self.makeCompletion(for: dispatchedTask, outputText: outcome.outputText, succeeded: outcome.succeeded))
    }

    func validateBatchDispatches(_ dispatches: [QwenAudio4LiveBackgroundDispatch]) throws(BasaltError) {
        guard core.pendingTasks.count + dispatches.count <= core.config.maxPendingBackgroundTasks else { throw .serverBusy(retryAfterSeconds: 1) }
        var seen = Set(core.pendingTasks.map(\.taskID))
        for item in dispatches {
            let validID = try QwenAudio4LiveSessionConfig.validateIdentifier(item.taskID, field: "task_id")
            guard seen.insert(validID).inserted else { throw .invalidRequestStructure(details: "qwen4-live: duplicate task_id '\(validID)'") }
            let trimmed = item.toolName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.count <= 128 else { throw .invalidRequestStructure(details: "qwen4-live: invalid tool_name") }
        }
    }

    func armBatchEntries(_ dispatches: [QwenAudio4LiveBackgroundDispatch]) throws(BasaltError) -> [ArmedEntry] {
        var entries: [ArmedEntry] = []
        entries.reserveCapacity(dispatches.count)
        for (index, item) in dispatches.enumerated() {
            let pending = try core.registerBackgroundTask(taskID: item.taskID, kind: item.kind, toolName: item.toolName, argumentsJSON: item.argumentsJSON)
            entries.append(ArmedEntry(index: index, pending: pending, key: armBackgroundExecution(for: pending), operation: item.operation))
        }
        return entries
    }

    func armBackgroundExecution(for task: QwenAudio4LivePendingTask) -> DispatchKey {
        let key = DispatchKey(taskID: task.taskID, epoch: task.issuedEpoch, token: task.dispatchID)
        waiterStates[key] = .armed(task.issuedEpoch)
        activeBackgroundCount += 1
        return key
    }

    func finishBackgroundExecution(key: DispatchKey) {
        triggerCancelWaiter(key: key)
        waiterStates.removeValue(forKey: key)
        activeBackgroundCount = max(0, activeBackgroundCount - 1)
        guard activeBackgroundCount == 0 else { return }
        let waiters = drainWaiters
        drainWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func waitForEpochInvalidation(key: DispatchKey, expectedEpoch: UInt64) async {
        guard !Task.isCancelled, !core.isClosed, core.sessionEpoch == expectedEpoch,
              case .armed(let armedEpoch) = waiterStates[key], armedEpoch == expectedEpoch else { return }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                if !Task.isCancelled, !core.isClosed, core.sessionEpoch == expectedEpoch,
                   case .armed(let currentEpoch) = waiterStates[key], currentEpoch == expectedEpoch {
                    waiterStates[key] = .waiting(continuation)
                } else {
                    waiterStates[key] = .triggered
                    continuation.resume()
                }
            }
        } onCancel: { Task { await self.triggerCancelWaiter(key: key) } }
    }

    func triggerCancelWaiter(key: DispatchKey) {
        guard let slot = waiterStates[key] else { return }
        waiterStates[key] = .triggered
        if case .waiting(let continuation) = slot { continuation.resume() }
    }

    func triggerAllCancelWaiters() { for key in Array(waiterStates.keys) { triggerCancelWaiter(key: key) } }

    func waitForBackgroundDrain() async {
        guard activeBackgroundCount > 0 else { return }
        await withCheckedContinuation { continuation in
            if activeBackgroundCount == 0 { continuation.resume() } else { drainWaiters.append(continuation) }
        }
    }

    nonisolated static func runStructuredBackgroundOperation(
        registerCancelWaiter: @escaping @Sendable () async -> Void,
        clearCancelWaiter: @escaping @Sendable () async -> Void,
        operation: @escaping @Sendable () async throws -> String
    ) async -> (outputText: String, succeeded: Bool) {
        await withTaskGroup(of: BackgroundRaceOutcome.self) { group in
            group.addTask { do { return .completed(try await operation()) } catch { return .failed(error.localizedDescription) } }
            group.addTask { await registerCancelWaiter(); return .invalidated }
            var finalResult: (String, Bool) = ("", false)
            if let first = await group.next() {
                switch first {
                case .completed(let text): finalResult = (text, true); await clearCancelWaiter()
                case .failed(let msg): finalResult = (msg, false); await clearCancelWaiter()
                case .invalidated: finalResult = ("", false)
                }
            }
            group.cancelAll()
            for await _ in group {}
            return finalResult
        }
    }
}
