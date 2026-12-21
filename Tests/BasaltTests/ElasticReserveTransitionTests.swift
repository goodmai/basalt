import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Elastic memory reserve transitions")
struct ElasticReserveTransitionTests {
    @Test
    func saturatesBeforeAdding() {
        let maxMiB = ElasticVRAMConfig.maxReserveMiB
        var state = ElasticVisionBorrowState(baseReserveMiB: 1, defaultBorrowMiB: .max)
        #expect(state.beginVisionEncode(nowNanos: 0) == maxMiB)
        #expect(state.setBaseReserve(.max) == maxMiB)
        #expect(state.setBaseReserve(.min) == maxMiB)
        #expect(state.beginVisionEncode(nowNanos: 1, borrowMiB: -1) == 0)
        #expect(state.setBaseReserve(maxMiB - 7) == maxMiB - 7)
        #expect(state.beginVisionEncode(nowNanos: 2, borrowMiB: 7) == maxMiB)
        #expect(state.tickIdle(nowNanos: 2) == nil)
        #expect(state.tickIdle(nowNanos: 120_000_000_002) == maxMiB - 7)
        #expect(state.effectiveReserveMiB == maxMiB - 7)
    }

    @Test("An idle vision loan restores a representable reserve", arguments: [
        (Int.min, 0), (-1, 0), (0, 0), (17, 17), (Int.max, ElasticVRAMConfig.maxReserveMiB)
    ])
    func idleClampsPublicBase(raw: Int, expected: Int) {
        var state = ElasticVisionBorrowState(idleTimeoutSeconds: 1)
        _ = state.beginVisionEncode(nowNanos: 0, borrowMiB: 1)
        state.baseReserveMiB = raw
        #expect(state.tickIdle(nowNanos: 1_000_000_000) == expected)
        #expect(state.effectiveReserveMiB == expected)
        #expect(state.tickIdle(nowNanos: 2_000_000_000) == nil)
    }

    @Test("Free memory saturates on shrink and floors at zero on regrowth")
    func arenaFreeMemoryBounds() throws {
        let store = try ExpertStore(files: [], layouts: [], capacity: .zero)
        store.elasticArena = ElasticExpertArena(
            totalSlots: 2, bytesPerSlotAllModules: 2 << 20, segmentBytes: 2 << 20, floorSlots: 1
        )
        let high = store.adjustElasticVRAM(
            reserveMiB: ElasticVRAMConfig.maxReserveMiB, freeMemoryBytes: Int64.max - 2_000_000
        )
        #expect(high.activeSegments == 1)
        #expect(high.vramFreeMiB == ElasticVRAMConfig.maxReserveMiB)
        let low = store.adjustElasticVRAM(reserveMiB: nil, freeMemoryBytes: .min)
        #expect(low.activeSegments == 2)
        #expect(low.vramFreeMiB == 0)
        #expect(store.adjustElasticVRAM(reserveMiB: 1, freeMemoryBytes: .min).vramFreeMiB == 2)
        #expect(store.adjustElasticVRAM(reserveMiB: nil, freeMemoryBytes: 8 << 20).vramFreeMiB == 6)
    }

    @Test
    func invalidatesOnlySupersededRequests() throws {
        let initial = OrchestratorState(kv: KVPlanner(maxTokens: 1000, precisionLadder: [nil], zones: nil))
        let pending = OrchestratorState.reduce(initial, .elasticVRAMUpdated(32))
        let token = pending.elasticUpdateToken
        var vision = pending.visionBorrowState
        _ = vision.beginVisionEncode(nowNanos: 0, borrowMiB: 128)
        let events: [OrchestratorEvent] = [
            .elasticVRAMUpdated(8), .elasticVRAMUpdated(nil), .visionBorrowUpdated(vision),
            .memoryCapUpdated(1024), .unloaded,
            .loaded(path: "local", modelId: nil, geometry: KVCacheGeometry(parameterProxy: 4), takes: (true, false, false, false))
        ]
        for event in events {
            let newer = OrchestratorState.reduce(pending, event)
            #expect(throws: BasaltError.self) { try token.check(newer) }
            try newer.elasticUpdateToken.check(newer)
        }
        let reset = OrchestratorState.reduce(pending, .elasticVRAMUpdated(nil))
        let same = OrchestratorState.reduce(reset, .elasticVRAMUpdated(32))
        #expect(same.elasticReserveMiB == pending.elasticReserveMiB)
        #expect(throws: BasaltError.self) { try token.check(same) }
        #expect(same.memoryCapEpoch == pending.memoryCapEpoch)
        try token.check(.reduce(pending, .trainingEnded))
    }

    @Test
    func reserveAndBorrowOrder() async throws {
        let maxMiB = ElasticVRAMConfig.maxReserveMiB
        let actor = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        _ = try await actor.setElasticVRAM(reserveMiB: 1)
        let original = await actor.state.elasticUpdateToken
        for bad in [Int.min, -1, maxMiB, Int.max] {
            await #expect(throws: BasaltError.self) { try await actor.beginVisionElasticBorrow(borrowMiB: bad, nowNanos: 0) }
        }
        #expect(await actor.state.elasticUpdateToken == original)
        let borrowed = try await actor.beginVisionElasticBorrow(borrowMiB: maxMiB - 1, nowNanos: 0)
        #expect(borrowed.reserveMiB == maxMiB)
        let active = await actor.state.elasticUpdateToken
        await #expect(throws: BasaltError.self) { try await actor.setElasticVRAM(reserveMiB: 2) }
        #expect(await actor.state.elasticUpdateToken == active)
        let early = try await actor.tickVisionElasticIdle(nowNanos: 119_999_999_999)
        #expect(early == nil)
        #expect(await actor.state.elasticUpdateToken == active)
        let restored = try await actor.tickVisionElasticIdle(nowNanos: 120_000_000_000)
        #expect(restored?.reserveMiB == 1)
        #expect(await actor.state.elasticUpdateToken != active)
        _ = try await actor.setElasticVRAM(reserveMiB: maxMiB)
        await #expect(throws: BasaltError.self) { try await actor.beginVisionElasticBorrow(nowNanos: 0) }
        #expect(await actor.state.visionBorrowState.visionActive == false)
    }
}

@Suite("Loaded model reserve admission")
struct ElasticLoadedReserveTests {
    @Test
    func rejectionKeepsTheLoadedModel() async throws {
        let engine = try await TinyModel.engine()
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let container = try #require(await engine.container)
        let prior = await actor.state.elasticUpdateToken
        await #expect(throws: BasaltError.self) { try await actor.beginVisionElasticBorrow(borrowMiB: .max, nowNanos: 0) }
        #expect(await actor.state.elasticUpdateToken == prior)
        #expect(await engine.container === container)
    }
}

@Suite("Elastic controls and memory caps share one writer", .serialized)
struct MemoryControlOrderingTests {
    @Test("A queued cap clear cannot relax a newer reserve")
    func reserveSupersedesClear() async throws {
        let engine = try await TinyModel.engine(promptCacheBytes: 4096)
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let gate = actor.memoryControls
        let (clear, reserve) = await gate.exclusively {
            let clear = Task { try await actor.applyMemoryCap(bytes: nil) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            let reserve = Task { try await actor.setElasticVRAM(reserveMiB: 2048) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 2 })
            return (clear, reserve)
        }
        let stale = await #expect(throws: BasaltError.self) { try await clear.value }
        #expect(stale?.httpStatus == 503)
        let applied = try await reserve.value
        #expect(applied.reserveMiB == 2048)
        #expect(await actor.state.elasticReserveMiB == 2048)
        #expect(await engine.coordinatorDirective == .tight)
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }

    @Test("A pending clear cannot touch a reattached model even if the container is reused")
    func reattachedModelRejectsOldEpoch() async throws {
        let engine = try await TinyModel.engine()
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let container = try #require(await engine.container)
        let epoch = await engine.modelEpoch
        try await engine.checkElasticModel(epoch, container: container)
        let gate = actor.memoryControls
        let (clear, unload) = await gate.exclusively {
            let clear = Task { try await actor.applyMemoryCap(bytes: nil) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            let unload = Task { await actor.unloadModel() }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 2 })
            #expect(await actor.state.memoryTransition)
            await #expect(throws: BasaltError.self) { try await actor.setElasticVRAM(reserveMiB: 64) }
            return (clear, unload)
        }
        await unload.value
        await engine.attach(container)
        _ = await engine.apply(.critical)
        let staleClear = await #expect(throws: BasaltError.self) { try await clear.value }
        let staleModel = await #expect(throws: BasaltError.self) {
            try await engine.checkElasticModel(epoch, container: container)
        }
        #expect(staleClear?.httpStatus == 503)
        #expect(staleModel?.httpStatus == 503)
        #expect(await engine.container === container)
        #expect(await engine.coordinatorDirective == .critical)
    }

    @Test("An engine write already in flight finishes before the winning request writes")
    func inFlightMutationCannotOvertake() async throws {
        let engine = try await TinyModel.engine()
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let token = await actor.state.elasticUpdateToken
        let started = AsyncStream.makeStream(of: Void.self)
        let resume = AsyncStream.makeStream(of: Void.self)
        let older = Task {
            try await actor.serializedMemoryControl(token) { engine in
                started.continuation.finish()
                for await _ in resume.stream {}
                return await engine.apply(.relaxed)
            }
        }
        for await _ in started.stream {}
        let newer = Task { try await actor.setElasticVRAM(reserveMiB: 2048) }
        #expect(await AdapterServingTests.until { await actor.memoryControls.exclusiveWaiting == 1 })
        resume.continuation.finish()
        let stale = await #expect(throws: BasaltError.self) { try await older.value }
        #expect(stale?.httpStatus == 503)
        _ = try await newer.value
        #expect(await engine.coordinatorDirective == .tight)
        #expect(await actor.state.memoryLimits != nil)
    }

    @Test("A cap supersedes a queued loan and its idle restoration")
    func capSupersedesVision() async throws {
        let engine = try await TinyModel.engine()
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let gate = actor.memoryControls
        let candidate = CacheYieldCandidate(id: "spare", subsystem: .spareGranules, heldBytes: 8, secondsSaved: 0)
        let (loan, idle, cap) = await gate.exclusively {
            let loan = Task { try await actor.beginVisionElasticBorrow(borrowMiB: 5, nowNanos: 1) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            let idle = Task { try await actor.tickVisionElasticIdle(nowNanos: 120_000_000_001) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 2 })
            let cap = Task { try await actor.applyMemoryCap(bytes: 0, candidates: [candidate]) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 3 })
            return (loan, idle, cap)
        }
        let staleLoan = await #expect(throws: BasaltError.self) { try await loan.value }
        let staleIdle = await #expect(throws: BasaltError.self) { try await idle.value }
        #expect(staleLoan?.httpStatus == 503)
        #expect(staleIdle?.httpStatus == 503)
        let applied = try await cap.value
        #expect(applied.reclaimedBytes == 8)
        #expect(applied.capBytes == 0)
        #expect(await actor.state.visionBorrowState.visionActive == false)
        #expect(await engine.coordinatorDirective == .critical)
        let cleared = try await actor.applyMemoryCap(bytes: nil)
        #expect(cleared.capBytes == nil)
        #expect(await engine.coordinatorDirective == .relaxed)
    }
}

@Suite("Queueing and cancellation of memory controls without a loaded model", .serialized)
struct MemoryControlOrderingCPUTests {
    @Test("Cancellation removes a waiting writer without touching the engine")
    func cancelQueuedWriter() async throws {
        let actor = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let token = await actor.state.elasticUpdateToken
        let gate = actor.memoryControls
        let queued = await gate.exclusively {
            let queued = Task {
                try await actor.serializedMemoryControl(token) { _ in
                    Issue.record("A cancelled writer entered the engine")
                }
            }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            queued.cancel()
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 0 })
            return queued
        }
        let cancelled = await #expect(throws: BasaltError.self) { try await queued.value }
        #expect(cancelled?.errorDescription == BasaltError.cancelled.errorDescription)
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }

    @Test("A failed write releases the next writer")
    func failedWriterPromotesNext() async throws {
        let actor = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let gate = actor.memoryControls
        let token = await actor.state.elasticUpdateToken
        let (first, next) = await gate.exclusively {
            let first = Task {
                try await actor.serializedMemoryControl(token) { _ async throws(BasaltError) -> Int in
                    throw .modelNotLoaded
                }
            }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            let next = Task { try await actor.serializedMemoryControl(token) { _ in 42 } }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 2 })
            return (first, next)
        }
        let error = await #expect(throws: BasaltError.self) { try await first.value }
        #expect(error?.errorDescription == BasaltError.modelNotLoaded.errorDescription)
        #expect(try await next.value == 42)
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }

    @Test("Changing reserve supersedes a queued pressure directive")
    func supersededDirective() async throws {
        let engine = MLXInferenceEngine()
        let actor = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await actor.shutdown() } }
        let token = await actor.state.elasticUpdateToken
        let gate = actor.memoryControls
        let old = try await gate.exclusively {
            let old = Task { try await actor.setMemoryLimits(.critical, token: token, releasingCaches: true) }
            #expect(await AdapterServingTests.until { await gate.exclusiveWaiting == 1 })
            _ = try await actor.setElasticVRAM(reserveMiB: 32)
            return old
        }
        let stale = await #expect(throws: BasaltError.self) { try await old.value }
        #expect(stale?.httpStatus == 503)
        #expect(await actor.state.memoryLimits == nil)
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }
}
