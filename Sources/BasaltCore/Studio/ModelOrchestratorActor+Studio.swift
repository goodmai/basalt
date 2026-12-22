import Foundation

package struct StudioRuntimeIdentity: Equatable, Sendable {
    package let serverSessionID: String
    package let modelID: String
    package let orchestratorEpoch: Int

    package init(serverSessionID: String, modelID: String, orchestratorEpoch: Int) {
        self.serverSessionID = serverSessionID
        self.modelID = modelID
        self.orchestratorEpoch = orchestratorEpoch
    }
}

package typealias StudioProgress = @Sendable (Int, Double) async -> Void

package protocol StudioTrainingBackend: Sendable {
    func validateStudioBase(_ identity: StudioRuntimeIdentity) async throws(BasaltError)

    func inspectStudio(
        _ recipe: StudioTrainingRecipe, corpus: StudioCorpus, identity: StudioRuntimeIdentity
    ) async throws(BasaltError) -> StudioInspection

    func runStudio(
        _ start: StudioStart, root: URL, identity: StudioRuntimeIdentity, staging: URL,
        lease: StepLease, progress: @escaping StudioProgress
    ) async throws(BasaltError)
}

package protocol StudioTrainingHost: Sendable {
    func inspectStudio(
        _ recipe: StudioTrainingRecipe, root: URL, sessionID: String
    ) async throws(BasaltError) -> StudioInspection

    func reserveStudio(_ start: StudioStart) async throws(BasaltError)
    func releaseStudio(_ requestID: String, sessionID: String) async

    func trainStudio(
        _ start: StudioStart, root: URL, staging: URL, onCancel: @escaping @Sendable () -> Void,
        progress: @escaping StudioProgress
    ) async throws(BasaltError)
}

struct StudioReservation: Equatable, Sendable {
    let start: StudioStart
    let identity: StudioRuntimeIdentity

    func owns(_ requestID: String, _ sessionID: String) -> Bool {
        start.requestID == requestID && identity.serverSessionID == sessionID
    }
}

extension ModelOrchestratorActor: StudioTrainingHost {
    package func inspectStudio(
        _ recipe: StudioTrainingRecipe, root: URL, sessionID: String
    ) async throws(BasaltError) -> StudioInspection {
        let backend = try studioBackend()
        let identity = try studioIdentity(sessionID)
        guard !state.training else { throw .serverBusy(retryAfterSeconds: 1) }
        guard recipe.modelID == "local" || recipe.modelID == identity.modelID else {
            throw .invalidRequestStructure(details: StudioAdmission.staleInspection)
        }
        try await checkStudioBase(identity)
        let resolved = StudioTrainingRecipe(
            modelID: identity.modelID, method: recipe.method, hyperparameters: recipe.hyperparameters, corpus: recipe.corpus
        )
        let corpus = try await StudioCorpus.load(resolved, root: root)
        try checkStudio(identity)
        let result = try await gate.tryExclusivelyIfIdle { () async throws(BasaltError) -> StudioInspection in
            try await self.checkStudioBase(identity)
            return try await backend.inspectStudio(resolved, corpus: corpus, identity: identity)
        }
        try checkStudio(identity)
        return result
    }

    package func reserveStudio(_ start: StudioStart) async throws(BasaltError) {
        _ = try studioBackend()
        let identity = try studioIdentity(start.sessionID)
        guard !state.training else { throw .serverBusy(retryAfterSeconds: 1) }
        guard identity.modelID == start.recipe.modelID else {
            throw .invalidRequestStructure(details: StudioAdmission.staleInspection)
        }
        let reservation = StudioReservation(start: start, identity: identity)
        state = .reduce(state, .trainingStarted(reservation))
        do {
            try await checkStudioBase(identity, owner: reservation)
        } catch {
            releaseStudio(start.requestID, sessionID: start.sessionID)
            throw error
        }
    }

    package func releaseStudio(_ requestID: String, sessionID: String) {
        guard state.studio?.owns(requestID, sessionID) == true else { return }
        state = .reduce(state, .trainingEnded)
    }

    package func trainStudio(
        _ start: StudioStart, root: URL, staging: URL, onCancel: @escaping @Sendable () -> Void,
        progress: @escaping StudioProgress
    ) async throws(BasaltError) {
        let backend = try studioBackend()
        guard let owner = state.studio, owner.start == start else { throw .cancelled }
        try checkStudio(owner.identity, owner: owner)
        let gate = gate
        let lease = StepLease(enter: { () async throws(BasaltError) -> Int in
            try await self.studioTicket(owner, onCancel: onCancel)
        }, leave: { ticket in await withTaskCancellationShield { await gate.release(ticket) } })
        try await backend.runStudio(
            start, root: root, identity: owner.identity, staging: staging, lease: lease, progress: progress
        )
        try await checkStudioBase(owner.identity, owner: owner)
    }

    private func studioBackend() throws(BasaltError) -> any StudioTrainingBackend {
        guard let backend = engine as? any StudioTrainingBackend else {
            throw .modelNotLoaded
        }
        return backend
    }

    private func studioIdentity(_ sessionID: String) throws(BasaltError) -> StudioRuntimeIdentity {
        guard !Task.isCancelled else { throw .cancelled }
        guard !state.memoryTransition, state.pendingSwitch == nil, !state.isSleeping else {
            throw .serverBusy(retryAfterSeconds: 1)
        }
        return StudioRuntimeIdentity(
            serverSessionID: sessionID, modelID: StudioAdmission.validModel(currentModelId) ? currentModelId : "local",
            orchestratorEpoch: state.modelEpoch
        )
    }

    private func checkStudio(
        _ identity: StudioRuntimeIdentity, owner: StudioReservation? = nil
    ) throws(BasaltError) {
        if let owner, state.studio != owner { throw .cancelled }
        guard try studioIdentity(identity.serverSessionID) == identity else {
            throw .invalidRequestStructure(details: StudioAdmission.staleInspection)
        }
        guard state.studio == owner, state.training == (owner != nil) else {
            throw .serverBusy(retryAfterSeconds: 1)
        }
    }

    private func checkStudioBase(
        _ identity: StudioRuntimeIdentity, owner: StudioReservation? = nil
    ) async throws(BasaltError) {
        try checkStudio(identity, owner: owner)
        try await studioBackend().validateStudioBase(identity)
        try checkStudio(identity, owner: owner)
    }

    private func studioTicket(
        _ owner: StudioReservation, onCancel: @escaping @Sendable () -> Void
    ) async throws(BasaltError) -> Int {
        while true {
            try checkStudio(owner.identity, owner: owner)
            guard let ticket = try await gate.admitIdleStep(onCancel: onCancel) else {
                _ = await gate.idle(within: .seconds(1))
                continue
            }
            do {
                try await checkStudioBase(owner.identity, owner: owner)
                return ticket
            } catch {
                await withTaskCancellationShield { await gate.release(ticket) }
                throw error
            }
        }
    }
}
