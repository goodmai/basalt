import BasaltCore
import BasaltServer
import Foundation

actor LiveProObservabilityHost: ProObservabilityHost {
    private struct ModelObservationIdentity: Equatable {
        let modelID: String
        let modelPath: String
        let modelEpoch: Int
        let modelInfo: String
        let loaded: Bool
        let adapterNames: [String]
        let dkeOverlayNames: [String]
        let activeDeltas: [OverlayInfo]
    }

    private let orchestrator: any ModelOrchestrating
    private let principalRegistry: ProPrincipalRegistry?
    private let researchTools: Bool
    private let masterPrincipalID: String
    private let intervalMs: Int
    private let clockMs: @Sendable () -> Int64
    private let pollWait: (@Sendable () async -> Bool)?
    private var lastObservedIdentity: ModelObservationIdentity?
    private var modelGeneration: UInt64 = 0

    init(
        orchestrator: any ModelOrchestrating,
        researchTools: Bool,
        masterKeyDigest: String,
        principalRegistry: ProPrincipalRegistry? = nil,
        intervalMs: Int = 1000,
        pollWait: (@Sendable () async -> Bool)? = nil
    ) {
        self.orchestrator = orchestrator
        self.principalRegistry = principalRegistry
        self.researchTools = researchTools
        self.masterPrincipalID = masterKeyDigest
        self.intervalMs = max(100, intervalMs)
        self.clockMs = { Int64(Date().timeIntervalSince1970 * 1000.0) }
        self.pollWait = pollWait
    }

    func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
        guard let coherent = await readCoherentModelState() else {
            throw .generationMismatch(expected: modelGeneration, actual: modelGeneration &+ 1)
        }
        let now = clockMs()
        let intervalID = UInt64(max(0, now / Int64(intervalMs)))
        let identity = ProObservabilityIdentity(
            principalID: masterPrincipalID,
            sessionID: sessionID,
            intervalID: intervalID,
            intervalMs: intervalMs,
            timestampMs: now
        )
        let displayModelID = Self.sanitizeDisplayModelID(
            modelID: coherent.identity.modelID,
            modelPath: coherent.identity.modelPath
        )
        let modelState = ProObservabilityModelState(
            modelID: displayModelID,
            modelLoaded: coherent.identity.loaded,
            modelGeneration: coherent.generation,
            baseWeightRevision: "",
            currentOverlayID: nil,
            activeOverlays: []
        )
        let counters = Self.buildCounters(telemetry: coherent.telemetry, modelLoaded: coherent.identity.loaded)
        let ribbon = TokenRoutingRibbonFeed(
            principalID: masterPrincipalID,
            header: RibbonFeedHeader(
                sessionID: sessionID,
                intervalID: intervalID,
                modelID: displayModelID,
                modelGeneration: coherent.generation,
                intervalMs: intervalMs
            ),
            availability: RibbonFeedAvailability(
                available: false,
                unavailableReason: "routing_trace_not_active"
            ),
            samples: []
        )
        let capabilities = ProObservabilityCapabilities(
            redactedCLIMirror: "basalt xray inspect --model <redacted>",
            researchToolsEnabled: researchTools,
            surgeryAvailable: false
        )
        return ProObservabilitySnapshot(
            identity: identity,
            model: modelState,
            counters: counters,
            routingFeed: ribbon,
            capabilities: capabilities
        )
    }

    func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription {
        let initial = try await snapshot(sessionID: sessionID)
        let observerID = UUID()
        let (stream, continuation) = AsyncStream<ProObservabilityStreamEvent>.makeStream(
            bufferingPolicy: .bufferingNewest(8)
        )
        continuation.yield(.snapshot(initial))
        let registry = principalRegistry
        let principalID = masterPrincipalID
        let delayMs = intervalMs
        let waiter = pollWait
        let streamTask = Task {
            defer { continuation.finish() }
            await withTaskGroup(of: Void.self) { group in
                if let reg = registry {
                    group.addTask {
                        let sub = await reg.subscribeRevocation(principalID: principalID)
                        defer {
                            await withTaskCancellationShield {
                                await reg.unsubscribeRevocation(principalID: principalID, id: sub.id)
                            }
                        }
                        for await _ in sub.stream {
                            continuation.finish()
                            break
                        }
                    }
                }
                group.addTask {
                    await self.runPollLoop(
                        sessionID: sessionID, delayMs: delayMs, waiter: waiter, continuation: continuation
                    )
                }
                if registry != nil {
                    _ = await group.next()
                    group.cancelAll()
                }
            }
        }
        continuation.onTermination = { _ in streamTask.cancel() }
        return ProObservabilitySubscription(
            observerID: observerID,
            events: stream,
            release: {
                streamTask.cancel()
                continuation.finish()
            }
        )
    }

    func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken {
        throw .hostUnavailable
    }

    func plannedToolName(planID: String, sessionID: String) async -> String? { nil }

    func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }
}

extension LiveProObservabilityHost {
    static func sanitizeDisplayModelID(modelID: String, modelPath: String) -> String {
        let trimmedID = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedID.isEmpty {
            return isPublicModelID(trimmedID) ? trimmedID : safeBasename(from: trimmedID)
        }
        let trimmedPath = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmedPath.isEmpty ? "" : safeBasename(from: trimmedPath)
    }

    private static func isPublicModelID(_ value: String) -> Bool {
        let lowered = value.lowercased()
        let forbiddenPrefixes = ["/", "~", ".", "file:", "http:", "https:"]
        guard !forbiddenPrefixes.contains(where: { lowered.hasPrefix($0) }),
              !value.contains(".."), !value.contains("\\"), !value.contains("\0"),
              SecretRedactor.redact(value) == value,
              HuggingFaceHub.isRepoId(value) else {
            return false
        }
        return value.split(separator: "/").allSatisfy { !BenchmarkSecretGuard.looksLikeSecret(String($0)) }
    }

    private static func safeBasename(from raw: String) -> String {
        let withoutScheme = raw.lowercased().hasPrefix("file://") ? (URL(string: raw)?.path ?? raw) : raw
        let last = withoutScheme.replacingOccurrences(of: "\\", with: "/").split(separator: "/").last.map(String.init) ?? ""
        guard !last.isEmpty, last != ".", last != "..", !last.contains(".."),
              SecretRedactor.redact(last) == last,
              !BenchmarkSecretGuard.looksLikeSecret(last) else {
            return "local-model"
        }
        return last
    }

    private func captureModelIdentity(activeDeltas: [OverlayInfo]) async -> ModelObservationIdentity {
        let modelID = await orchestrator.currentModelId
        let modelPath = await orchestrator.modelPath
        let modelEpoch = await orchestrator.modelEpoch
        let modelInfo = await orchestrator.modelInfo
        let loaded = await orchestrator.isLoaded
        let adapters = await orchestrator.adapterNames
        let overlays = await orchestrator.dkeOverlayNames
        return ModelObservationIdentity(
            modelID: modelID,
            modelPath: modelPath,
            modelEpoch: modelEpoch,
            modelInfo: modelInfo,
            loaded: loaded,
            adapterNames: adapters,
            dkeOverlayNames: overlays,
            activeDeltas: activeDeltas
        )
    }

    private func readCoherentModelState() async -> (identity: ModelObservationIdentity, telemetry: ServerTelemetrySnapshot, generation: UInt64)? {
        for _ in 0 ..< 3 {
            let before = await captureModelIdentity(activeDeltas: [])
            let telemetry = await orchestrator.telemetrySnapshot()
            let after = await captureModelIdentity(activeDeltas: [])
            if before == after {
                let observed = ModelObservationIdentity(
                    modelID: after.modelID,
                    modelPath: after.modelPath,
                    modelEpoch: after.modelEpoch,
                    modelInfo: after.modelInfo,
                    loaded: after.loaded,
                    adapterNames: after.adapterNames,
                    dkeOverlayNames: after.dkeOverlayNames,
                    activeDeltas: telemetry.activeDeltas ?? []
                )
                if lastObservedIdentity != observed {
                    lastObservedIdentity = observed
                    modelGeneration &+= 1
                }
                return (observed, telemetry, modelGeneration)
            }
        }
        return nil
    }

    private func runPollLoop(
        sessionID: String,
        delayMs: Int,
        waiter: (@Sendable () async -> Bool)?,
        continuation: AsyncStream<ProObservabilityStreamEvent>.Continuation
    ) async {
        while !Task.isCancelled {
            if let waiter {
                guard await waiter() else { break }
            } else {
                do { try await Task.sleep(for: .milliseconds(delayMs)) } catch { break }
            }
            guard !Task.isCancelled else { break }
            guard let next = try? await snapshot(sessionID: sessionID) else { continue }
            guard !Task.isCancelled else { break }
            continuation.yield(.snapshot(next))
        }
    }

    private static func buildCounters(
        telemetry: ServerTelemetrySnapshot,
        modelLoaded: Bool
    ) -> [ObservabilityCounter] {
        [
            ObservabilityCounter(
                id: "model_ram_mb",
                category: .memoryTraffic,
                labelKey: "Model RAM",
                unit: "MB",
                measurement: ObservabilityCounterValue(
                    value: modelLoaded ? Double(telemetry.modelRAMMB) : nil,
                    available: modelLoaded,
                    unavailableReason: modelLoaded ? nil : "model_not_loaded"
                )
            ),
            ObservabilityCounter(
                id: "total_ram_gb",
                category: .memoryTraffic,
                labelKey: "Unified Memory",
                unit: "GB",
                measurement: ObservabilityCounterValue(
                    value: telemetry.totalRAMGB > 0 ? Double(telemetry.totalRAMGB) : nil,
                    available: telemetry.totalRAMGB > 0,
                    unavailableReason: telemetry.totalRAMGB > 0 ? nil : "hardware_counter_unavailable"
                )
            ),
            ObservabilityCounter(
                id: "decode_tok_s",
                category: .roofline,
                labelKey: "Decode Throughput",
                unit: "tok/s",
                measurement: ObservabilityCounterValue(
                    value: telemetry.tokensPerSecond > 0 ? telemetry.tokensPerSecond : nil,
                    available: telemetry.tokensPerSecond > 0,
                    unavailableReason: telemetry.tokensPerSecond > 0 ? nil : "no_recent_decode_interval"
                )
            ),
            ObservabilityCounter(
                id: "gpu_temp_c",
                category: .roofline,
                labelKey: "GPU Temperature",
                unit: "C",
                measurement: ObservabilityCounterValue(
                    value: nil,
                    available: false,
                    unavailableReason: "hardware_counter_unavailable"
                )
            ),
        ]
    }
}
