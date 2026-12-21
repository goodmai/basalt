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
        try acceptMemoryControl()
        state = .reduce(state, .memoryCapUpdated(bytes))
        let token = state.elasticUpdateToken
        guard let cap = bytes else {
            let loaded = await engine.isLoaded
            try token.check(state)
            if loaded {
                try await setMemoryLimits(.relaxed, token: token, releasingCaches: false)
                try token.check(state)
            }
            return buildMemoryCapStatus(reclaimedBytes: 0, yieldPlan: nil)
        }
        let candidateBytes = candidates.reduce(Int64(0)) { acc, cand in
            let (next, ov) = acc.addingReportingOverflow(max(0, cand.heldBytes))
            return ov ? Int64.max : next
        }
        let weightBytes = try await currentWeightFootprintBytes(token: token)
        try token.check(state)
        let currentBytes = max(candidateBytes, weightBytes)
        let plan = MemoryYieldRanker.planToCap(candidates: candidates, currentBytes: currentBytes, capBytes: cap)
        let loaded = await engine.isLoaded
        try token.check(state)
        if loaded && (plan.reclaimedBytes > 0 || cap < currentBytes) {
            let directive: MemoryDirective = cap == 0 ? .critical : .tight
            try await setMemoryLimits(directive, token: token, releasingCaches: true)
            try token.check(state)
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
        let releasedBytes = try await currentWeightFootprintBytes(token: nil)
        let previous = await performUnload(persist: true)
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

    private func currentWeightFootprintBytes(token: ElasticUpdateToken?) async throws(BasaltError) -> Int64 {
        let active = Int64(clamping: await engine.activeWeightBytes)
        try token?.check(state)
        let drafter = Int64(clamping: await engine.drafterWeightBytes)
        try token?.check(state)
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

extension ModelOrchestratorActor {
    func acceptMemoryControl() throws(BasaltError) {
        guard !Task.isCancelled else { throw .cancelled }
        guard !state.memoryTransition else { throw .serverBusy(retryAfterSeconds: nil) }
    }

    func serializedMemoryControl<Value: Sendable>(
        _ token: ElasticUpdateToken,
        _ effect: @Sendable (Engine) async throws(BasaltError) -> Value
    ) async throws(BasaltError) -> Value {
        try token.check(state)
        do {
            let value = try await memoryControls.boundedExclusively {
                try token.check(await self.state)
                try Task.checkCancellation()
                return try await effect(self.engine)
            }
            try token.check(state)
            return value
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw Self.basaltError(error, "Memory control error")
        }
    }

    func setMemoryLimits(
        _ directive: MemoryDirective, token: ElasticUpdateToken, releasingCaches: Bool
    ) async throws(BasaltError) {
        try await serializedMemoryControl(token) { (engine: Engine) async throws(BasaltError) -> Void in
            let limits = await engine.apply(directive)
            try await self.finishMemoryLimits(limits, token: token, releasingCaches: releasingCaches)
        }
    }

    private func finishMemoryLimits(
        _ limits: MemoryLimits?, token: ElasticUpdateToken, releasingCaches: Bool
    ) async throws(BasaltError) {
        try token.check(state)
        if let limits { state = .reduce(state, .limitsApplied(limits)) }
        if releasingCaches {
            await engine.releaseCaches()
            try token.check(state)
        }
    }
}
