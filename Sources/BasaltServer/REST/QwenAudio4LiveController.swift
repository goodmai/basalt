import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

public enum QwenAudio4LiveRESTValidation: Sendable {
    public static let maxSessionIDLength = 128
    public static let maxAudioSamplesPerFrame = 192_000
    public static let maxPauseMs = 60_000.0
    public static let allowedInitialPhases: Set<String> = ["active_listening", "standby"]
    public static let allowedBackgroundKinds: Set<String> = ["reasoning", "tool_call"]

    @discardableResult
    public static func validateIdentifier(
        _ raw: String, field: String, maxLength: Int = QwenAudio4LiveRESTValidation.maxSessionIDLength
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
}

public struct QwenAudio4LiveThresholdsDTO: Codable, Sendable, Equatable {
    public var energyThresholdDB: Double
    public var pauseMs: Double
    public var interjectConfidenceThreshold: Double

    enum CodingKeys: String, CodingKey {
        case energyThresholdDB = "energy_threshold_db"
        case pauseMs = "pause_ms"
        case interjectConfidenceThreshold = "interject_confidence_threshold"
    }

    public init(energyThresholdDB: Double = -32.0, pauseMs: Double = 450.0, interjectConfidenceThreshold: Double = 0.65) {
        (self.energyThresholdDB, self.pauseMs, self.interjectConfidenceThreshold) =
            (energyThresholdDB, pauseMs, interjectConfidenceThreshold)
    }

    public func validate() throws(BasaltError) {
        guard energyThresholdDB.isFinite, energyThresholdDB >= -120.0, energyThresholdDB <= 0.0 else {
            throw .invalidRequestStructure(details: "qwen4-live: energy_threshold_db must be finite in -120...0")
        }
        guard pauseMs.isFinite, pauseMs > 0.0, pauseMs <= QwenAudio4LiveRESTValidation.maxPauseMs else {
            throw .invalidRequestStructure(details: "qwen4-live: pause_ms must be finite in (0, \(QwenAudio4LiveRESTValidation.maxPauseMs)]")
        }
        guard interjectConfidenceThreshold.isFinite, interjectConfidenceThreshold > 0.0, interjectConfidenceThreshold <= 1.0 else {
            throw .invalidRequestStructure(details: "qwen4-live: interject_confidence_threshold must be finite in (0, 1]")
        }
    }
}

public struct QwenAudio4LiveStampDTO: Codable, Sendable, Equatable {
    public let epoch, turnID, dispatchID: UInt64

    enum CodingKeys: String, CodingKey { case epoch, turnID = "turn_id", dispatchID = "dispatch_id" }

    public init(epoch: UInt64, turnID: UInt64, dispatchID: UInt64) {
        (self.epoch, self.turnID, self.dispatchID) = (epoch, turnID, dispatchID)
    }
}

public struct QwenAudio4LiveCreateSessionRequest: Codable, Sendable, Equatable {
    public var sessionID: String?
    public var model: String?
    public var sampleRate: Int?
    public var frameSamples: Int?
    public var thresholds: QwenAudio4LiveThresholdsDTO?
    public var initialPhase: String?

    enum CodingKeys: String, CodingKey {
        case sessionID = "session_id", model, sampleRate = "sample_rate"
        case frameSamples = "frame_samples", thresholds, initialPhase = "initial_phase"
    }

    public init(
        sessionID: String? = nil, model: String? = nil, sampleRate: Int? = nil,
        frameSamples: Int? = nil, thresholds: QwenAudio4LiveThresholdsDTO? = nil, initialPhase: String? = nil
    ) {
        (self.sessionID, self.model, self.sampleRate, self.frameSamples, self.thresholds, self.initialPhase) =
            (sessionID, model, sampleRate, frameSamples, thresholds, initialPhase)
    }

    public func validated() throws(BasaltError) -> QwenAudio4LiveValidatedCreateRequest {
        let resolvedID = if let sessionID {
            try QwenAudio4LiveRESTValidation.validateIdentifier(sessionID, field: "session_id")
        } else {
            "qwen4-live-\(UUID().uuidString.lowercased())"
        }
        let resolvedModel = (model ?? "qwen-audio-4-live").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !resolvedModel.isEmpty, resolvedModel.count <= 256 else {
            throw .invalidRequestStructure(details: "qwen4-live: model must be non-empty and <= 256 characters")
        }
        let resolvedRate = sampleRate ?? SpeechRequest.defaultSampleRate
        guard AudioChunk.validSampleRateRange.contains(resolvedRate) else {
            throw .invalidRequestStructure(details: "qwen4-live: sample_rate \(resolvedRate) out of range")
        }
        let resolvedFrame = frameSamples ?? 1_920
        guard resolvedFrame >= 1, resolvedFrame <= AudioChunk.validSampleRateRange.upperBound else {
            throw .invalidRequestStructure(details: "qwen4-live: frame_samples \(resolvedFrame) out of bounds")
        }
        let resolvedThresholds = thresholds ?? QwenAudio4LiveThresholdsDTO()
        try resolvedThresholds.validate()
        let resolvedPhase = initialPhase ?? "active_listening"
        guard QwenAudio4LiveRESTValidation.allowedInitialPhases.contains(resolvedPhase) else {
            throw .invalidRequestStructure(details: "qwen4-live: initial_phase must be active_listening or standby")
        }
        return QwenAudio4LiveValidatedCreateRequest(
            sessionID: resolvedID, model: resolvedModel, sampleRate: resolvedRate,
            frameSamples: resolvedFrame, thresholds: resolvedThresholds, initialPhase: resolvedPhase
        )
    }
}

public struct QwenAudio4LiveValidatedCreateRequest: Sendable, Equatable {
    public let sessionID: String
    public let model: String
    public let sampleRate: Int
    public let frameSamples: Int
    public let thresholds: QwenAudio4LiveThresholdsDTO
    public let initialPhase: String

    public init(
        sessionID: String, model: String, sampleRate: Int,
        frameSamples: Int, thresholds: QwenAudio4LiveThresholdsDTO, initialPhase: String
    ) {
        (self.sessionID, self.model, self.sampleRate, self.frameSamples, self.thresholds, self.initialPhase) =
            (sessionID, model, sampleRate, frameSamples, thresholds, initialPhase)
    }
}

public enum QwenAudio4LiveRESTEventType: String, Codable, Sendable, Equatable, CaseIterable {
    case audioFrame = "audio_frame"
    case beginSpeaking = "begin_speaking"
    case bargeIn = "barge_in"
    case enterStandby = "enter_standby"
    case resume
    case dispatchTool = "dispatch_tool"
    case completeTool = "complete_tool"
    case updateThresholds = "update_thresholds"
}

public struct QwenAudio4LiveToolCompletionPayload: Sendable, Equatable {
    public let taskID: String
    public let backgroundKind: String
    public let toolName: String
    public let outputText: String
    public let succeeded: Bool
    public let stamp: QwenAudio4LiveStampDTO

    public var epoch: UInt64 { stamp.epoch }
    public var turnID: UInt64 { stamp.turnID }

    public init(
        taskID: String, backgroundKind: String, toolName: String,
        outputText: String, succeeded: Bool, stamp: QwenAudio4LiveStampDTO
    ) {
        (self.taskID, self.backgroundKind, self.toolName, self.outputText, self.succeeded, self.stamp) =
            (taskID, backgroundKind, toolName, outputText, succeeded, stamp)
    }
}

public enum QwenAudio4LiveValidatedEvent: Sendable, Equatable {
    case audioFrame(pcmSamples: [Float], sampleRate: Int, toneConfidence: Double?, assistantSpeaking: Bool, frameDurationMs: Double?)
    case beginSpeaking
    case bargeIn
    case enterStandby
    case resume(standbyDurationMs: Double)
    case dispatchTool(taskID: String, backgroundKind: String, toolName: String, argumentsJSON: String)
    case completeTool(QwenAudio4LiveToolCompletionPayload)
    case updateThresholds(QwenAudio4LiveThresholdsDTO)
}

public struct QwenAudio4LiveEventRequest: Codable, Sendable, Equatable {
    public var type: QwenAudio4LiveRESTEventType
    public var audioBase64: String?
    public var pcmSamples: [Float]?
    public var sampleRate: Int?
    public var toneConfidence: Double?
    public var assistantSpeaking: Bool?
    public var frameDurationMs: Double?
    public var standbyDurationMs: Double?
    public var taskID: String?
    public var backgroundKind: String?
    public var toolName: String?
    public var argumentsJSON: String?
    public var outputText: String?
    public var succeeded: Bool?
    public var epoch: UInt64?
    public var turnID: UInt64?
    public var dispatchID: UInt64?
    public var thresholds: QwenAudio4LiveThresholdsDTO?
    public var stream: Bool?

    enum CodingKeys: String, CodingKey {
        case type, audioBase64 = "audio_base64", pcmSamples = "pcm_samples", sampleRate = "sample_rate"
        case toneConfidence = "tone_confidence", assistantSpeaking = "assistant_speaking"
        case frameDurationMs = "frame_duration_ms", standbyDurationMs = "standby_duration_ms"
        case taskID = "task_id", backgroundKind = "background_kind", toolName = "tool_name"
        case argumentsJSON = "arguments_json", outputText = "output_text", succeeded, epoch, turnID = "turn_id"
        case dispatchID = "dispatch_id", thresholds, stream
    }

    public init(type: QwenAudio4LiveRESTEventType) { self.type = type }

    public func validated() throws(BasaltError) -> QwenAudio4LiveValidatedEvent {
        switch type {
        case .audioFrame: return try validateAudioFrame()
        case .beginSpeaking: return .beginSpeaking
        case .bargeIn: return .bargeIn
        case .enterStandby: return .enterStandby
        case .resume:
            let duration = standbyDurationMs ?? 0.0
            guard duration.isFinite, duration >= 0.0, duration <= 86_400_000.0 else {
                throw .invalidRequestStructure(details: "qwen4-live: standby_duration_ms must be finite and non-negative")
            }
            return .resume(standbyDurationMs: duration)
        case .dispatchTool: return try validateDispatchTool()
        case .completeTool: return try validateCompleteTool()
        case .updateThresholds:
            guard let thresholds else { throw .invalidRequestStructure(details: "qwen4-live: update_thresholds requires thresholds") }
            try thresholds.validate()
            return .updateThresholds(thresholds)
        }
    }
}

private extension QwenAudio4LiveEventRequest {
    func validateAudioFrame() throws(BasaltError) -> QwenAudio4LiveValidatedEvent {
        let rate = sampleRate ?? SpeechRequest.defaultSampleRate
        guard AudioChunk.validSampleRateRange.contains(rate) else {
            throw .invalidRequestStructure(details: "qwen4-live: sample_rate \(rate) out of range")
        }
        if let toneConfidence, !toneConfidence.isFinite || !(0.0 ... 1.0).contains(toneConfidence) {
            throw .invalidRequestStructure(details: "qwen4-live: tone_confidence must be finite in 0...1")
        }
        if let frameDurationMs,
           !frameDurationMs.isFinite || frameDurationMs <= 0.0 || frameDurationMs > QwenAudio4LiveRESTValidation.maxPauseMs {
            throw .invalidRequestStructure(details: "qwen4-live: frame_duration_ms must be finite and positive")
        }
        let samples = try decodeAudioSamples(sampleRate: rate)
        guard !samples.isEmpty, samples.count <= QwenAudio4LiveRESTValidation.maxAudioSamplesPerFrame else {
            throw .invalidRequestStructure(details: "qwen4-live: audio frame sample count out of bounds")
        }
        guard samples.allSatisfy({ $0.isFinite }) else {
            throw .invalidRequestStructure(details: "qwen4-live: pcm_samples must contain only finite floats")
        }
        return .audioFrame(
            pcmSamples: samples, sampleRate: rate, toneConfidence: toneConfidence,
            assistantSpeaking: assistantSpeaking ?? false, frameDurationMs: frameDurationMs
        )
    }

    func decodeAudioSamples(sampleRate: Int) throws(BasaltError) -> [Float] {
        if let pcmSamples {
            guard audioBase64 == nil else {
                throw .invalidRequestStructure(details: "qwen4-live: specify either pcm_samples or audio_base64")
            }
            return pcmSamples
        }
        guard let audioBase64, !audioBase64.isEmpty, let raw = Data(base64Encoded: audioBase64), !raw.isEmpty else {
            throw .invalidRequestStructure(details: "qwen4-live: audio_frame requires pcm_samples or audio_base64")
        }
        return try AudioChunk.decodePCM16LE(raw, sampleRate: sampleRate).samples
    }

    func validateToolHeader() throws(BasaltError) -> (taskID: String, kind: String, toolName: String) {
        let validTaskID = try QwenAudio4LiveRESTValidation.validateIdentifier(taskID ?? "", field: "task_id")
        let resolvedKind = backgroundKind ?? "tool_call"
        guard QwenAudio4LiveRESTValidation.allowedBackgroundKinds.contains(resolvedKind) else {
            throw .invalidRequestStructure(details: "qwen4-live: background_kind must be reasoning or tool_call")
        }
        let trimmedTool = (toolName ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedTool.isEmpty, trimmedTool.count <= 128 else {
            throw .invalidRequestStructure(details: "qwen4-live: tool_name must be non-empty and <= 128 characters")
        }
        return (validTaskID, resolvedKind, trimmedTool)
    }

    func validateDispatchTool() throws(BasaltError) -> QwenAudio4LiveValidatedEvent {
        let header = try validateToolHeader()
        return .dispatchTool(taskID: header.taskID, backgroundKind: header.kind, toolName: header.toolName, argumentsJSON: argumentsJSON ?? "{}")
    }

    func validateCompleteTool() throws(BasaltError) -> QwenAudio4LiveValidatedEvent {
        let header = try validateToolHeader()
        guard let epoch, epoch >= 1, let turnID, turnID >= 1, let dispatchID, dispatchID >= 1 else {
            throw .invalidRequestStructure(details: "qwen4-live: complete_tool requires positive epoch, turn_id and dispatch_id")
        }
        let payload = QwenAudio4LiveToolCompletionPayload(
            taskID: header.taskID, backgroundKind: header.kind, toolName: header.toolName,
            outputText: outputText ?? "", succeeded: succeeded ?? true,
            stamp: QwenAudio4LiveStampDTO(epoch: epoch, turnID: turnID, dispatchID: dispatchID)
        )
        return .completeTool(payload)
    }
}

public struct QwenAudio4LiveStatsDTO: Codable, Sendable, Equatable {
    public var activeAudioMs = 0.0
    public var standbyMs = 0.0
    public var bargeInCount = 0
    public var backgroundToolsCompleted = 0
    public var backgroundToolsFailed = 0
    public var backgroundToolsDispatched = 0
    public var backgroundToolsDroppedStale = 0
    public var foregroundFramesProcessed = 0
    public var duplexOverlapFrames = 0
    public var standbyTransitions = 0
    public var resumeTransitions = 0

    enum CodingKeys: String, CodingKey {
        case activeAudioMs = "active_audio_ms", standbyMs = "standby_ms", bargeInCount = "barge_in_count"
        case backgroundToolsCompleted = "background_tools_completed", backgroundToolsFailed = "background_tools_failed"
        case backgroundToolsDispatched = "background_tools_dispatched", backgroundToolsDroppedStale = "background_tools_dropped_stale"
        case foregroundFramesProcessed = "foreground_frames_processed", duplexOverlapFrames = "duplex_overlap_frames"
        case standbyTransitions = "standby_transitions", resumeTransitions = "resume_transitions"
    }

    public init() {}
}

public struct QwenAudio4LiveSessionSnapshotDTO: Codable, Sendable, Equatable {
    public let sessionID: String
    public let model: String
    public let phase: String
    public let sessionEpoch: UInt64
    public let turnID: UInt64
    public var isClosed = false
    public var sampleRate = SpeechRequest.defaultSampleRate
    public var frameSamples = 1_920
    public var thresholds = QwenAudio4LiveThresholdsDTO()
    public var pendingTaskIDs: [String] = []
    public let stats: QwenAudio4LiveStatsDTO

    enum CodingKeys: String, CodingKey {
        case sessionID = "session_id", model, phase, sessionEpoch = "session_epoch", turnID = "turn_id"
        case isClosed = "is_closed", sampleRate = "sample_rate", frameSamples = "frame_samples"
        case thresholds, pendingTaskIDs = "pending_task_ids", stats
    }

    public init(
        sessionID: String, model: String, phase: String,
        sessionEpoch: UInt64, turnID: UInt64, stats: QwenAudio4LiveStatsDTO
    ) {
        (self.sessionID, self.model, self.phase, self.sessionEpoch, self.turnID, self.stats) =
            (sessionID, model, phase, sessionEpoch, turnID, stats)
    }
}

public struct QwenAudio4LiveEventResponseDTO: Codable, Sendable, Equatable {
    public let eventType: QwenAudio4LiveRESTEventType
    public let effectKind: String
    public let cancelledTaskIDs: [String]
    public let droppedStaleTaskID: String?
    public let completedTaskID: String?
    public var stamp: QwenAudio4LiveStampDTO?
    public let session: QwenAudio4LiveSessionSnapshotDTO

    enum CodingKeys: String, CodingKey {
        case eventType = "event_type", effectKind = "effect_kind", cancelledTaskIDs = "cancelled_task_ids"
        case droppedStaleTaskID = "dropped_stale_task_id", completedTaskID = "completed_task_id", stamp, session
    }

    public init(
        eventType: QwenAudio4LiveRESTEventType, effectKind: String, cancelledTaskIDs: [String] = [],
        droppedStaleTaskID: String? = nil, completedTaskID: String? = nil, session: QwenAudio4LiveSessionSnapshotDTO
    ) {
        (self.eventType, self.effectKind, self.cancelledTaskIDs, self.droppedStaleTaskID, self.completedTaskID, self.session) =
            (eventType, effectKind, cancelledTaskIDs, droppedStaleTaskID, completedTaskID, session)
    }
}

public struct QwenAudio4LiveDeleteResponseDTO: Codable, Sendable, Equatable {
    public let sessionID: String
    public let deleted: Bool
    public let finalStats: QwenAudio4LiveStatsDTO

    enum CodingKeys: String, CodingKey { case sessionID = "session_id", deleted, finalStats = "final_stats" }

    public init(sessionID: String, deleted: Bool, finalStats: QwenAudio4LiveStatsDTO) {
        (self.sessionID, self.deleted, self.finalStats) = (sessionID, deleted, finalStats)
    }
}

public struct QwenAudio4LiveControl: Sendable {
    public typealias CreateHandler = @Sendable (QwenAudio4LiveValidatedCreateRequest) async throws(BasaltError) -> QwenAudio4LiveSessionSnapshotDTO
    public typealias EventHandler = @Sendable (String, QwenAudio4LiveValidatedEvent) async throws(BasaltError) -> QwenAudio4LiveEventResponseDTO
    public typealias GetHandler = @Sendable (String) async throws(BasaltError) -> QwenAudio4LiveSessionSnapshotDTO
    public typealias DeleteHandler = @Sendable (String) async throws(BasaltError) -> QwenAudio4LiveDeleteResponseDTO

    public let createSession: CreateHandler
    public let postEvent: EventHandler
    public let getSession: GetHandler
    public let deleteSession: DeleteHandler

    public init(
        createSession: @escaping CreateHandler, postEvent: @escaping EventHandler,
        getSession: @escaping GetHandler, deleteSession: @escaping DeleteHandler
    ) {
        (self.createSession, self.postEvent, self.getSession, self.deleteSession) =
            (createSession, postEvent, getSession, deleteSession)
    }
}

public struct QwenAudio4LiveController: Sendable {
    public static let bodyLimit = 4 * 1024 * 1024
    public static let sessionsPath = "/v1/audio/live/sessions"

    private static let optionalCreateKeys: Set<String> = [
        "session_id", "model", "sample_rate", "frame_samples", "thresholds", "initial_phase",
    ]
    private static let optionalEventKeys: Set<String> = [
        "audio_base64", "pcm_samples", "sample_rate", "tone_confidence", "assistant_speaking",
        "frame_duration_ms", "standby_duration_ms", "task_id", "background_kind", "tool_name",
        "arguments_json", "output_text", "succeeded", "epoch", "turn_id", "dispatch_id", "thresholds", "stream",
    ]

    public let control: QwenAudio4LiveControl?

    public init(control: QwenAudio4LiveControl?) { self.control = control }

    public func registerRoutes(on router: Router<BasicRequestContext>) { add(to: router.group("/v1")) }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/audio/live/sessions", use: createSession)
        group.post("/audio/live/sessions/:id/events", use: postEvent)
        group.get("/audio/live/sessions/:id", use: getSession)
        group.delete("/audio/live/sessions/:id", use: deleteSession)
    }

    @Sendable
    func createSession(request: Request, context _: BasicRequestContext) async -> Response {
        let data: Data
        switch await Self.collectBody(from: request, path: Self.sessionsPath) {
        case .success(let collected): data = collected
        case .failure(let errResponse): return errResponse
        }
        guard let parsed = OrderedJSON.decodeExact(
            QwenAudio4LiveCreateSessionRequest.self, from: data, allowingNull: Self.allowsCreateNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(details: "qwen4-live: invalid JSON body for \(Self.sessionsPath)"),
                path: Self.sessionsPath
            )
        }
        let validated: QwenAudio4LiveValidatedCreateRequest
        do { validated = try parsed.validated() } catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
        guard let control else { return Self.unavailableResponse(path: Self.sessionsPath) }
        do { return Self.jsonResponse(.created, try await control.createSession(validated), path: Self.sessionsPath) }
        catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
    }

    @Sendable
    func postEvent(request: Request, context: BasicRequestContext) async -> Response {
        let path = Self.sessionsPath + "/events"
        let sessionID: String
        do { sessionID = try Self.resolveSessionID(context) } catch { return ProviderErrorResponse.response(for: error, path: path) }
        let data: Data
        switch await Self.collectBody(from: request, path: path) {
        case .success(let collected): data = collected
        case .failure(let errResponse): return errResponse
        }
        guard let parsed = OrderedJSON.decodeExact(
            QwenAudio4LiveEventRequest.self, from: data, allowingNull: Self.allowsEventNull
        ) else {
            return ProviderErrorResponse.response(
                for: BasaltError.invalidRequestStructure(details: "qwen4-live: invalid JSON body for session event"),
                path: path
            )
        }
        let validated: QwenAudio4LiveValidatedEvent
        do { validated = try parsed.validated() } catch { return ProviderErrorResponse.response(for: error, path: path) }
        guard let control else { return Self.unavailableResponse(path: path) }
        if parsed.stream == true || Self.acceptsEventStream(request) {
            return Self.sseEventResponse(sessionID: sessionID, event: validated, handler: control.postEvent)
        }
        do { return Self.jsonResponse(.ok, try await control.postEvent(sessionID, validated), path: path) }
        catch { return ProviderErrorResponse.response(for: error, path: path) }
    }

    @Sendable
    func getSession(request _: Request, context: BasicRequestContext) async -> Response {
        let sessionID: String
        do { sessionID = try Self.resolveSessionID(context) } catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
        guard let control else { return Self.unavailableResponse(path: Self.sessionsPath) }
        do { return Self.jsonResponse(.ok, try await control.getSession(sessionID), path: Self.sessionsPath) }
        catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
    }

    @Sendable
    func deleteSession(request _: Request, context: BasicRequestContext) async -> Response {
        let sessionID: String
        do { sessionID = try Self.resolveSessionID(context) } catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
        guard let control else { return Self.unavailableResponse(path: Self.sessionsPath) }
        do { return Self.jsonResponse(.ok, try await control.deleteSession(sessionID), path: Self.sessionsPath) }
        catch { return ProviderErrorResponse.response(for: error, path: Self.sessionsPath) }
    }
}

private extension QwenAudio4LiveController {
    enum BodyOutcome: Sendable { case success(Data), failure(Response) }

    static func resolveSessionID(_ context: BasicRequestContext) throws(BasaltError) -> String {
        let raw = context.parameters.get("id")?.removingPercentEncoding ?? ""
        return try QwenAudio4LiveRESTValidation.validateIdentifier(raw, field: "session_id")
    }

    static func acceptsEventStream(_ request: Request) -> Bool {
        guard let field = HTTPField.Name("Accept"), let value = request.headers[field] else { return false }
        return value.lowercased().contains("text/event-stream")
    }

    static func allowsCreateNull(key: String, parent: String) -> Bool { parent.isEmpty && optionalCreateKeys.contains(key) }
    static func allowsEventNull(key: String, parent: String) -> Bool { parent.isEmpty && optionalEventKeys.contains(key) }

    static func collectBody(from request: Request, path: String) async -> BodyOutcome {
        do {
            return .success(Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView))
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return .failure(ProviderErrorResponse.response(
                status: .contentTooLarge, message: "Request body exceeds \(Self.bodyLimit >> 20) MB limit.", path: path
            ))
        } catch {
            return .failure(ProviderErrorResponse.response(
                status: .badRequest, message: "Unable to read request body for \(path).", path: path
            ))
        }
    }

    static func unavailableResponse(path: String) -> Response {
        ProviderErrorResponse.response(
            status: .serviceUnavailable, message: "Qwen-Audio-4-Live runtime is not configured on this server.", path: path
        )
    }

    static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return encoder
    }

    static func jsonResponse(_ status: HTTPResponse.Status, _ value: some Encodable, path: String) -> Response {
        do {
            var buffer = ByteBuffer()
            buffer.writeBytes(try makeEncoder().encode(value))
            return Response(
                status: status,
                headers: [.contentType: "application/json; charset=utf-8", .cacheControl: "no-store"],
                body: ResponseBody(byteBuffer: buffer)
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError, message: "Failed to encode Qwen-Audio-4-Live JSON response.", path: path
            )
        }
    }

    static func sseEventResponse(
        sessionID: String, event: QwenAudio4LiveValidatedEvent, handler: @escaping QwenAudio4LiveControl.EventHandler
    ) -> Response {
        let headers: HTTPFields = [.contentType: "text/event-stream", .cacheControl: "no-store", .connection: "keep-alive"]
        return SSEStream.response(headers: headers) { continuation in
            let encoder = makeEncoder()
            do {
                let encoded = try encoder.encode(try await handler(sessionID, event))
                _ = SSEStream.yieldEvent("live.effect", data: String(decoding: encoded, as: UTF8.self), to: continuation)
                _ = SSEStream.yieldEvent("live.done", data: #"{"session_id":"\#(sessionID)","status":"done"}"#, to: continuation)
            } catch {
                guard !SSEStream.isCancellation(error) else { return }
                let message = ModelsController.publicMessage(for: error)
                if let errData = try? JSONSerialization.data(withJSONObject: ["type": "error", "error": ["message": message]]) {
                    _ = SSEStream.yieldEvent("error", data: String(decoding: errData, as: UTF8.self), to: continuation)
                }
            }
        }
    }
}
