import Foundation

extension ModelOrchestratorActor {
    public var supportsResearchTools: Bool { engine is any ModelResearch }

    public func research<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        guard await engine.isLoaded else { throw .modelNotLoaded }
        guard let model = engine as? any ModelResearch else {
            throw .invalidRequestStructure(details: "the inference engine of this server has no research tools")
        }
        let ticket = try await admitted(.background, adapter: nil)
        defer {
            await withTaskCancellationShield {
                await gate.release(ticket)
            }
        }
        return try await body(model)
    }

    public func researchIfIdle<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        guard await engine.isLoaded else { throw .modelNotLoaded }
        guard let model = engine as? any ModelResearch else {
            throw .invalidRequestStructure(details: "the inference engine of this server has no research tools")
        }
        let engine = self.engine
        return try await gate.tryExclusivelyIfIdle { () async throws(BasaltError) -> T in
            if await engine.activeAdapter != nil {
                try await engine.useAdapter(nil)
            }
            return try await body(model)
        }
    }

    public func activeModelBinding() -> ModelBindingSnapshot {
        ModelBindingSnapshot(modelId: state.modelId, epoch: state.modelEpoch)
    }

    public func preemptibly<T: Sendable>(
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        try await preemptibly(expectedBinding: nil, body)
    }

    public func preemptibly<T: Sendable>(
        expectedBinding: ModelBindingSnapshot?,
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        guard await engine.isLoaded else { throw .modelNotLoaded }
        guard let lab = engine as? any ModelLab else {
            throw .invalidRequestStructure(details: "the inference engine of this server has no lab tools")
        }
        try checkExpectedBinding(expectedBinding)
        try markTraining(true)
        defer { try? markTraining(false) }
        let gate = gate
        return try await body(lab, StepLease(
            enter: { () async throws(BasaltError) -> Int in try await self.stepTicket(expectedBinding: expectedBinding) },
            leave: { await gate.release($0) }
        ))
    }

    private func checkExpectedBinding(_ expectedBinding: ModelBindingSnapshot?) throws(BasaltError) {
        guard let expectedBinding else { return }
        let current = activeModelBinding()
        guard current == expectedBinding else {
            throw .modelSwitching(from: expectedBinding.modelId, to: current.modelId)
        }
    }

    func stepTicket(expectedBinding: ModelBindingSnapshot? = nil) async throws(BasaltError) -> Int {
        while true {
            try checkExpectedBinding(expectedBinding)
            while await !gate.idle(within: .seconds(1)) {
                guard !Task.isCancelled else { throw .cancelled }
                try checkExpectedBinding(expectedBinding)
            }
            try checkExpectedBinding(expectedBinding)
            do throws(BasaltError) {
                let ticket = try await admitted(.background, adapter: nil)
                if let expectedBinding {
                    let current = activeModelBinding()
                    if current != expectedBinding {
                        await withTaskCancellationShield {
                            await gate.release(ticket)
                        }
                        throw .modelSwitching(from: expectedBinding.modelId, to: current.modelId)
                    }
                }
                return ticket
            } catch .serverBusy(retryAfterSeconds: .some) {
                guard !Task.isCancelled else { throw .cancelled }
            }
        }
    }
}
