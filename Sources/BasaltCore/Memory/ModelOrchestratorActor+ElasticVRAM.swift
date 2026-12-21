import Foundation

struct ElasticUpdateToken: Equatable, Sendable {
    let generation: UInt64
    let model: Int
    let cap: UInt64

    func check(_ state: borrowing OrchestratorState) throws(BasaltError) {
        guard !state.memoryTransition, self == state.elasticUpdateToken else { throw .serverBusy(retryAfterSeconds: nil) }
    }
}

extension OrchestratorState {
    var elasticUpdateToken: ElasticUpdateToken {
        ElasticUpdateToken(generation: elasticGeneration, model: modelEpoch, cap: memoryCapEpoch)
    }
}

extension ModelOrchestratorActor {
    public func setElasticVRAM(
        reserveMiB: Int?,
        device: Int? = nil
    ) async throws(BasaltError) -> ElasticVRAMStatus {
        try ElasticVRAMConfig.validate(
            reserveMiB: reserveMiB, device: device, borrowingMiB: state.visionBorrowState.activeBorrowMiB
        )
        try acceptMemoryControl()
        state = .reduce(state, .elasticVRAMUpdated(reserveMiB))
        let token = state.elasticUpdateToken
        let effective = state.visionBorrowState.visionActive
            ? state.visionBorrowState.effectiveReserveMiB
            : reserveMiB
        let loaded = await engine.isLoaded
        try token.check(state)
        guard loaded else {
            return ElasticVRAMStatus(
                status: "not loaded",
                reserveMiB: reserveMiB,
                cache: .init(vramFreeMiB: Int(max(0, freeMemory()) >> 20)),
                note: "applied when the model loads"
            )
        }
        let status = try await adjustReserve(effective, token: token)
        try token.check(state)
        if let status { return status }
        let tight = (effective ?? 0) > 0
        try await setMemoryLimits(tight ? .tight : .relaxed, token: token, releasingCaches: tight)
        try token.check(state)
        return buildFallbackElasticStatus(reserveMiB: reserveMiB, freeBytes: freeMemory())
    }

    public func beginVisionElasticBorrow(
        borrowMiB: Int? = nil,
        nowNanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) async throws(BasaltError) -> ElasticVRAMStatus {
        var next = state.visionBorrowState
        try ElasticVRAMConfig.validate(
            reserveMiB: next.baseReserveMiB, device: nil, borrowingMiB: borrowMiB ?? next.defaultBorrowMiB
        )
        let effective = next.beginVisionEncode(nowNanos: nowNanos, borrowMiB: borrowMiB)
        return try await updateVisionReserve(next, reserveMiB: effective)
    }

    public func tickVisionElasticIdle(
        nowNanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) async throws(BasaltError) -> ElasticVRAMStatus? {
        var next = state.visionBorrowState
        guard let base = next.tickIdle(nowNanos: nowNanos) else { return nil }
        return try await updateVisionReserve(next, reserveMiB: state.elasticReserveMiB ?? (base == 0 ? nil : base))
    }

    private func updateVisionReserve(
        _ next: ElasticVisionBorrowState, reserveMiB: Int?
    ) async throws(BasaltError) -> ElasticVRAMStatus {
        try acceptMemoryControl()
        state = .reduce(state, .visionBorrowUpdated(next))
        let token = state.elasticUpdateToken
        let loaded = await engine.isLoaded
        try token.check(state)
        if loaded {
            let status = try await adjustReserve(reserveMiB, token: token)
            try token.check(state)
            if let status { return status }
        }
        return buildFallbackElasticStatus(reserveMiB: reserveMiB, freeBytes: freeMemory())
    }

    private func adjustReserve(
        _ reserveMiB: Int?, token: ElasticUpdateToken
    ) async throws(BasaltError) -> ElasticVRAMStatus? {
        let probe = freeMemory
        return try await serializedMemoryControl(token) { (engine: Engine) async throws(BasaltError) -> ElasticVRAMStatus? in
            try await engine.adjustElasticVRAM(reserveMiB: reserveMiB, freeMemoryBytes: probe())
        }
    }

    private func buildFallbackElasticStatus(reserveMiB: Int?, freeBytes: Int64) -> ElasticVRAMStatus {
        ElasticVRAMStatus(
            status: "ok",
            reserveMiB: reserveMiB,
            cache: .init(vramFreeMiB: Int(max(0, freeBytes) >> 20))
        )
    }
}
