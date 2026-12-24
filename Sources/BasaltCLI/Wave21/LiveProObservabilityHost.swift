import BasaltCore
import BasaltServer
import Foundation

actor LiveProObservabilityHost: ProObservabilityHost {
    private let orchestrator: any ModelOrchestrating
    private let principalRegistry: ProPrincipalRegistry?
    private let researchTools: Bool
    private let masterPrincipalID: String
    private let intervalMs: Int
    private let clockMs: @Sendable () -> Int64
    private let pollWait: (@Sendable () async -> Bool)?
    private let surgeryBackend: LiveProSurgeryBackend
    private let surgeryOwner: ProSurgeryOwnerActor

    init(
        orchestrator: any ModelOrchestrating,
        researchTools: Bool,
        masterKeyDigest: String,
        principalRegistry: ProPrincipalRegistry? = nil,
        intervalMs: Int = 1000,
        pollWait: (@Sendable () async -> Bool)? = nil
    ) {
        let backend = LiveProSurgeryBackend(orchestrator: orchestrator, researchTools: researchTools)
        self.orchestrator = orchestrator
        self.principalRegistry = principalRegistry
        self.researchTools = researchTools
        self.masterPrincipalID = masterKeyDigest
        self.intervalMs = max(100, intervalMs)
        self.clockMs = { Int64(Date().timeIntervalSince1970 * 1000.0) }
        self.pollWait = pollWait
        self.surgeryBackend = backend
        self.surgeryOwner = ProSurgeryOwnerActor(backend: backend)
    }

    func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
        let coherent = try await readCoherentModelState()
        let live = coherent.live
        let now = clockMs()
        let intervalID = UInt64(max(0, now / Int64(intervalMs)))
        let identity = ProObservabilityIdentity(
            principalID: masterPrincipalID,
            sessionID: sessionID,
            intervalID: intervalID,
            intervalMs: intervalMs,
            timestampMs: now
        )
        let modelState = ProObservabilityModelState(
            modelID: live.modelID,
            modelLoaded: live.modelLoaded,
            modelGeneration: live.modelGeneration,
            baseWeightRevision: live.baseWeightRevision,
            currentOverlayID: live.currentOverlayID,
            activeOverlays: live.activeOverlays
        )
        let counters = Self.buildCounters(telemetry: coherent.telemetry, modelLoaded: live.modelLoaded)
        let ribbon = LiveRoutingFeedBuilder.build(
            identity: identity,
            live: live,
            telemetry: coherent.telemetry
        )
        let capabilities = ProObservabilityCapabilities(
            redactedCLIMirror: "basalt xray inspect --model <redacted>",
            researchToolsEnabled: researchTools,
            surgeryAvailable: researchTools
        )
        return ProObservabilitySnapshot(
            identity: identity,
            model: modelState,
            counters: counters,
            routingFeed: ribbon,
            capabilities: capabilities
        )
    }

    func latestRoutingFeed(sessionID: String) async -> TokenRoutingRibbonFeed? {
        guard let coherent = try? await readCoherentModelState() else { return nil }
        let now = clockMs()
        let intervalID = UInt64(max(0, now / Int64(intervalMs)))
        let identity = ProObservabilityIdentity(
            principalID: masterPrincipalID,
            sessionID: sessionID,
            intervalID: intervalID,
            intervalMs: intervalMs,
            timestampMs: now
        )
        return LiveRoutingFeedBuilder.build(
            identity: identity,
            live: coherent.live,
            telemetry: coherent.telemetry
        )
    }

    func authoritativeModelState() async -> (modelID: String, generation: UInt64, loaded: Bool)? {
        guard let coherent = try? await readCoherentModelState() else { return nil }
        return (coherent.live.modelID, coherent.live.modelGeneration, coherent.live.modelLoaded)
    }

    func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription {
        let observerID = UUID()
        let (stream, continuation) = AsyncStream<ProObservabilityStreamEvent>.makeStream(
            bufferingPolicy: .bufferingNewest(8)
        )
        let registry = principalRegistry
        let principalID = masterPrincipalID
        let initialRevocationSub: (id: UUID, stream: AsyncStream<Void>)? = if let registry {
            await registry.subscribeRevocation(principalID: principalID)
        } else {
            nil
        }
        let initial = try await initialSnapshotOrUnsubscribe(
            sessionID: sessionID,
            registry: registry,
            principalID: principalID,
            revocationSub: initialRevocationSub
        )
        continuation.yield(.snapshot(initial))
        let delayMs = intervalMs
        let waiter = pollWait
        let streamTask = Task {
            defer { continuation.finish() }
            await withTaskGroup(of: Void.self) { group in
                if let reg = registry, let sub = initialRevocationSub {
                    group.addTask {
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
        guard researchTools else { throw .researchToolsDisabled(tool: request.kind.mcpToolName) }
        return try await surgeryOwner.createPlan(request)
    }

    func plannedToolName(planID: String, sessionID: String) async -> String? {
        guard researchTools else { return nil }
        return await surgeryOwner.plannedToolName(planID: planID, sessionID: sessionID)
    }

    func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard researchTools else {
            throw .researchToolsDisabled(tool: SurgeryOperationKind.weightsDelta.mcpToolName)
        }
        return try await surgeryOwner.applyPlan(request)
    }

    func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard researchTools else { throw .researchToolsDisabled(tool: "gate_check") }
        return try await surgeryOwner.runGate(request)
    }

    func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard researchTools else { throw .researchToolsDisabled(tool: "overlay_undo") }
        return try await surgeryOwner.undo(request)
    }

    func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard researchTools else { throw .researchToolsDisabled(tool: "overlays_list") }
        return try await surgeryOwner.status(planID: planID, sessionID: sessionID)
    }
}

private enum LiveRoutingFeedBuilder {
    private static let inactiveReason = "routing_trace_not_active"

    static func build(
        identity: ProObservabilityIdentity,
        live: ProObservabilityEngineState,
        telemetry: ServerTelemetrySnapshot
    ) -> TokenRoutingRibbonFeed {
        let header = RibbonFeedHeader(
            sessionID: identity.sessionID,
            intervalID: identity.intervalID,
            modelID: live.modelID,
            modelGeneration: live.modelGeneration,
            intervalMs: identity.intervalMs
        )
        guard live.modelLoaded, let experts = telemetry.experts else {
            return .unavailable(header: header, reason: inactiveReason, principalID: identity.principalID)
        }
        let scope = RoutingSampleScope(
            sessionID: identity.sessionID,
            intervalID: identity.intervalID,
            modelGeneration: live.modelGeneration,
            timestampMs: identity.timestampMs
        )
        let sampled = traceSamples(from: experts.tokenTraces, scope: scope)
            ?? layerSamples(from: experts.layers, scope: scope)
        guard !sampled.samples.isEmpty else {
            return .unavailable(header: header, reason: inactiveReason, principalID: identity.principalID)
        }
        return boundedFeed(
            principalID: identity.principalID,
            header: header,
            samples: sampled.samples,
            dropped: sampled.dropped
        )
    }

    private static func traceSamples(
        from traces: [TokenExpertRoutingTrace]?,
        scope: RoutingSampleScope
    ) -> (samples: [RedactedRoutingSample], dropped: Int)? {
        guard let traces, !traces.isEmpty else { return nil }
        let valid = traces.filter { $0.primaryExpert >= 0 }
        guard !valid.isEmpty else { return nil }
        let cap = TokenRoutingRibbonFeed.maxSamples
        let dropped = max(0, valid.count - cap)
        let kept = valid.suffix(cap).map { trace -> RedactedRoutingSample in
            let finiteAffinities = Array(trace.affinities.filter(\.isFinite).prefix(TokenRoutingRibbonFeed.maxExpertsPerSample))
            return RedactedRoutingSample(
                scope: scope,
                location: RoutingSampleLocation(step: trace.tokenIndex, layer: trace.layer),
                activeExpertIDs: [trace.primaryExpert],
                expertLoadBuckets: finiteAffinities.isEmpty ? nil : finiteAffinities,
                counterAvailability: ["expert_routing": true]
            )
        }
        return (kept, dropped)
    }

    private static func layerSamples(
        from layers: [ExpertLayerRouting],
        scope: RoutingSampleScope
    ) -> (samples: [RedactedRoutingSample], dropped: Int) {
        var out: [RedactedRoutingSample] = []
        for layer in layers.sorted(by: { $0.layer < $1.layer }) where layer.routed > 0 {
            let top = layer.top.filter { $0.count > 0 && $0.expert >= 0 }.prefix(TokenRoutingRibbonFeed.maxExpertsPerSample)
            guard !top.isEmpty else { continue }
            let denom = Double(layer.routed)
            out.append(RedactedRoutingSample(
                scope: scope,
                location: RoutingSampleLocation(step: 0, layer: layer.layer),
                activeExpertIDs: top.map(\.expert),
                expertLoadBuckets: top.map { Double($0.count) / denom },
                counterAvailability: ["expert_routing": true, "aggregate_layer_counts": true]
            ))
        }
        let cap = TokenRoutingRibbonFeed.maxSamples
        return (Array(out.suffix(cap)), max(0, out.count - cap))
    }

    private static func boundedFeed(
        principalID: String,
        header: RibbonFeedHeader,
        samples: [RedactedRoutingSample],
        dropped: Int
    ) -> TokenRoutingRibbonFeed {
        var kept = samples
        var totalDropped = max(0, dropped)
        while !kept.isEmpty {
            let feed = TokenRoutingRibbonFeed(
                principalID: principalID,
                header: header,
                availability: RibbonFeedAvailability(available: true, droppedOverflowCount: totalDropped),
                samples: kept
            )
            if TokenRoutingRibbonReducer.encodedByteCount(of: feed) <= TokenRoutingRibbonFeed.maxSerializedBytes {
                return feed
            }
            kept.removeFirst()
            totalDropped += 1
        }
        return .unavailable(header: header, reason: inactiveReason, principalID: principalID)
    }
}

extension LiveProObservabilityHost {
    func initialSnapshotOrUnsubscribe(
        sessionID: String,
        registry: ProPrincipalRegistry?,
        principalID: String,
        revocationSub: (id: UUID, stream: AsyncStream<Void>)?
    ) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
        do {
            return try await snapshot(sessionID: sessionID)
        } catch {
            if let reg = registry, let sub = revocationSub {
                await withTaskCancellationShield {
                    await reg.unsubscribeRevocation(principalID: principalID, id: sub.id)
                }
            }
            throw error
        }
    }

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

    private func readCoherentModelState() async throws(ProSurgeryError) -> (
        live: ProObservabilityEngineState,
        telemetry: ServerTelemetrySnapshot
    ) {
        var lastBefore: UInt64 = 0
        var lastAfter: UInt64 = 0
        for _ in 0 ..< 3 {
            let before = try await surgeryBackend.liveEngineState()
            let telemetry = await orchestrator.telemetrySnapshot()
            let after = try await surgeryBackend.liveEngineState()
            if before.modelGeneration == after.modelGeneration
                && before.modelID == after.modelID
                && before.modelLoaded == after.modelLoaded
                && before.baseWeightRevision == after.baseWeightRevision
                && before.currentOverlayID == after.currentOverlayID
                && before.activeOverlays == after.activeOverlays {
                return (after, telemetry)
            }
            lastBefore = before.modelGeneration
            lastAfter = after.modelGeneration
        }
        throw .generationMismatch(expected: lastBefore, actual: lastAfter)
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
