import Foundation

extension ModelOrchestratorActor {
    public func sleepModel() async throws(BasaltError) -> ModelSleepStatus {
        if state.isSleeping {
            let parkedId = state.sleepingModel?.modelId
            return ModelSleepStatus(
                status: "sleeping",
                sleeping: true,
                modelId: parkedId?.isEmpty == false ? parkedId : nil,
                releasedBytes: 0
            )
        }
        do {
            return try await gate.exclusively { try await self.performSleep() }
        } catch {
            throw Self.basaltError(error, "Model sleep error")
        }
    }

    public func wakeModel() async throws(BasaltError) -> ModelSleepStatus {
        do {
            return try await gate.exclusively { try await self.performWakeIfNeeded() }
        } catch {
            throw Self.basaltError(error, "Model wake error")
        }
    }

    public func applyMemoryCap(
        bytes: Int64?,
        candidates: [CacheYieldCandidate] = []
    ) async throws(BasaltError) -> MemoryCapStatus {
        if let bytes, bytes < 0 {
            throw .invalidRequestStructure(details: "cap_bytes must be non-negative")
        }
        state = .reduce(state, .memoryCapUpdated(bytes))
        let capEpoch = state.memoryCapEpoch
        let engineLoaded = await engine.isLoaded
        guard capEpoch == state.memoryCapEpoch else {
            return buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
        }
        guard let cap = bytes else {
            if engineLoaded, let limits = await engine.apply(.relaxed), capEpoch == state.memoryCapEpoch {
                state = .reduce(state, .limitsApplied(limits))
            }
            return buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
        }
        let candidateBytes = candidates.reduce(Int64(0)) { acc, cand in
            let (next, ov) = acc.addingReportingOverflow(max(0, cand.heldBytes))
            return ov ? Int64.max : next
        }
        let weightBytes = await currentWeightFootprintBytes()
        guard capEpoch == state.memoryCapEpoch else {
            return buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
        }
        let currentBytes = max(candidateBytes, weightBytes)
        let plan = MemoryYieldRanker.planToCap(candidates: candidates, currentBytes: currentBytes, capBytes: cap)
        let stillLoaded = await engine.isLoaded
        guard capEpoch == state.memoryCapEpoch else {
            return buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
        }
        if stillLoaded && (plan.reclaimedBytes > 0 || cap < currentBytes) {
            let directive: MemoryDirective = cap == 0 ? .critical : .tight
            if let limits = await engine.apply(directive), capEpoch == state.memoryCapEpoch {
                state = .reduce(state, .limitsApplied(limits))
            }
            if capEpoch == state.memoryCapEpoch {
                await engine.releaseCaches()
            }
        }
        return buildMemoryCapStatus(reclaimedBytes: plan.reclaimedBytes, yieldPlan: plan)
    }

    public func memoryCapStatus() async -> MemoryCapStatus {
        buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
    }

    private func performSleep() async throws(BasaltError) -> ModelSleepStatus {
        if state.isSleeping {
            let parkedId = state.sleepingModel?.modelId
            return ModelSleepStatus(
                status: "sleeping",
                sleeping: true,
                modelId: parkedId?.isEmpty == false ? parkedId : nil,
                releasedBytes: 0
            )
        }
        let engineLoaded = await engine.isLoaded
        guard engineLoaded || !state.modelPath.isEmpty else {
            state = .reduce(state, .sleepRecorded(path: "", modelId: ""))
            return ModelSleepStatus(status: "sleeping", sleeping: true, modelId: nil, releasedBytes: 0)
        }
        let releasedBytes = await currentWeightFootprintBytes()
        await engine.persistPromptCache(within: .seconds(5))
        await engine.persistExpertProfile()
        await engine.releaseCaches()
        let previous = await performUnload()
        state = .reduce(state, .sleepRecorded(path: previous.path, modelId: previous.modelId))
        let reportedId = previous.modelId.isEmpty ? nil : previous.modelId
        return ModelSleepStatus(status: "sleeping", sleeping: true, modelId: reportedId, releasedBytes: releasedBytes)
    }

    private func performWakeIfNeeded() async throws(BasaltError) -> ModelSleepStatus {
        if !state.isSleeping {
            if await engine.isLoaded {
                let loadedId = currentModelId.isEmpty ? nil : currentModelId
                return ModelSleepStatus(status: "awake", sleeping: false, modelId: loadedId, releasedBytes: 0)
            }
            throw BasaltError.modelNotLoaded
        }
        return try await performWake()
    }

    private func performWake() async throws(BasaltError) -> ModelSleepStatus {
        guard let parked = state.sleepingModel else {
            state = .reduce(state, .wakeCleared)
            return ModelSleepStatus(status: "awake", sleeping: false, modelId: nil, releasedBytes: 0)
        }
        let restoreId = parked.modelId.isEmpty ? nil : parked.modelId
        try await performLoad(path: parked.path, modelId: restoreId)
        let activeId = currentModelId.isEmpty ? nil : currentModelId
        return ModelSleepStatus(status: "awake", sleeping: false, modelId: activeId, releasedBytes: 0)
    }

    private func currentWeightFootprintBytes() async -> Int64 {
        let active = Int64(clamping: await engine.activeWeightBytes)
        let drafter = Int64(clamping: await engine.drafterWeightBytes)
        let (sum, overflow) = active.addingReportingOverflow(drafter)
        return overflow ? Int64.max : sum
    }

    private func buildMemoryCapStatus(reclaimedBytes: Int64, yieldPlan: MemoryYieldPlan?) -> MemoryCapStatus {
        let parkedId = state.sleepingModel?.modelId
        return MemoryCapStatus(
            capBytes: state.memoryCapBytes,
            isSleeping: state.isSleeping,
            sleepingModelId: parkedId?.isEmpty == false ? parkedId : nil,
            activeModelId: currentModelId.isEmpty ? nil : currentModelId,
            reclaimedBytes: reclaimedBytes,
            yieldPlan: yieldPlan
        )
    }
}
