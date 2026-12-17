import Foundation

extension ModelOrchestratorActor {
    public func setElasticVRAM(
        reserveMiB: Int?,
        device: Int? = nil
    ) async throws(BasaltError) -> ElasticVRAMStatus {
        if let reserveMiB, reserveMiB < 0 {
            throw .invalidRequestStructure(details: "reserve_mib must be non-negative")
        }
        if let device {
            guard reserveMiB != nil else {
                throw .invalidRequestStructure(details: "device requires an explicit reserve_mib")
            }
            guard device >= 0 else {
                throw .invalidRequestStructure(details: "device must be non-negative")
            }
        }
        state = .reduce(state, .elasticVRAMUpdated(reserveMiB))
        let capEpoch = state.memoryCapEpoch
        let effectiveReserve = state.visionBorrowState.visionActive
            ? state.visionBorrowState.effectiveReserveMiB
            : reserveMiB
        let engineLoaded = await engine.isLoaded
        guard engineLoaded else {
            return ElasticVRAMStatus(
                status: "not loaded",
                reserveMiB: reserveMiB,
                cache: .init(vramFreeMiB: Int(max(0, freeMemory()) >> 20)),
                note: "applied when the model loads"
            )
        }
        let freeBytes = freeMemory()
        if let status = try await engine.adjustElasticVRAM(reserveMiB: effectiveReserve, freeMemoryBytes: freeBytes) {
            return status
        }
        guard capEpoch == state.memoryCapEpoch else {
            return buildFallbackElasticStatus(reserveMiB: reserveMiB, freeBytes: freeBytes)
        }
        if let effectiveReserve {
            let directive: MemoryDirective = effectiveReserve > 0 ? .tight : .relaxed
            if let limits = await engine.apply(directive), capEpoch == state.memoryCapEpoch {
                state = .reduce(state, .limitsApplied(limits))
            }
            if effectiveReserve > 0, capEpoch == state.memoryCapEpoch {
                await engine.releaseCaches()
            }
        } else if let limits = await engine.apply(.relaxed), capEpoch == state.memoryCapEpoch {
            state = .reduce(state, .limitsApplied(limits))
        }
        return buildFallbackElasticStatus(reserveMiB: reserveMiB, freeBytes: freeMemory())
    }

    public func beginVisionElasticBorrow(
        borrowMiB: Int? = nil,
        nowNanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) async throws(BasaltError) -> ElasticVRAMStatus {
        var nextBorrow = state.visionBorrowState
        let effective = nextBorrow.beginVisionEncode(nowNanos: nowNanos, borrowMiB: borrowMiB)
        state = .reduce(state, .visionBorrowUpdated(nextBorrow))
        let freeBytes = freeMemory()
        if await engine.isLoaded,
           let status = try await engine.adjustElasticVRAM(reserveMiB: effective, freeMemoryBytes: freeBytes) {
            return status
        }
        return buildFallbackElasticStatus(reserveMiB: effective, freeBytes: freeBytes)
    }

    public func tickVisionElasticIdle(
        nowNanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) async throws(BasaltError) -> ElasticVRAMStatus? {
        var nextBorrow = state.visionBorrowState
        guard let restoredBase = nextBorrow.tickIdle(nowNanos: nowNanos) else {
            return nil
        }
        state = .reduce(state, .visionBorrowUpdated(nextBorrow))
        let targetReserve = state.elasticReserveMiB ?? (restoredBase == 0 ? nil : restoredBase)
        let freeBytes = freeMemory()
        if await engine.isLoaded,
           let status = try await engine.adjustElasticVRAM(reserveMiB: targetReserve, freeMemoryBytes: freeBytes) {
            return status
        }
        return buildFallbackElasticStatus(reserveMiB: targetReserve, freeBytes: freeBytes)
    }

    private func buildFallbackElasticStatus(reserveMiB: Int?, freeBytes: Int64) -> ElasticVRAMStatus {
        ElasticVRAMStatus(
            status: "ok",
            reserveMiB: reserveMiB,
            cache: .init(vramFreeMiB: Int(max(0, freeBytes) >> 20))
        )
    }
}
