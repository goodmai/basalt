import BasaltCore
import BasaltServer
import Foundation

extension ComposeHost {
    private struct Proposal {
        let target: ComposeDeploymentBook.State
        let binding: ComposeDeploymentBook.Binding
        let inventory: ComposeReviewCache
    }

    func review(_ edit: ComposeBlockAPI.Edit) async throws(ComposeBlockAPI.Failure) -> ComposeBlockAPI.Preview {
        guard !deployments.degraded else { throw .degraded }
        guard !applying, !Task.isCancelled else { throw .changed }
        switch edit {
        case .preview(let source):
            return try await inspect(propose(source))
        case .apply(let request):
            guard let ticket = takeTicket(request.token),
                  let proposal = try? propose(request.yaml) else { throw .changed }
            return try await publishReview(proposal, ticket: ticket)
        case .previewRollback:
            guard let point = deployments.previous else {
                return .init(ComposeDiff(), canRollback: false, unchanged: true)
            }
            return try await inspect(reversion(point))
        case .rollback(let saved):
            guard let ticket = takeTicket(saved.token), let point = deployments.previous else { throw .changed }
            return try await publishReview(reversion(point), ticket: ticket)
        }
    }

    func recoveryPath() async throws(BasaltError) -> String {
        guard await chat.isLoaded else { return "" }
        let current = await chat.modelPath
        guard let inventory else { return current }
        guard !current.isEmpty, let source = spec.local(spec.answer) else { throw .serverBusy(retryAfterSeconds: 5) }
        let pinned = try inventory.path(source)
        guard URL(filePath: current).resolvingSymlinksInPath().path == pinned else {
            throw .serverBusy(retryAfterSeconds: 5)
        }
        return pinned
    }

    func verifyInventory(_ next: ComposeSpec, targets: [String: ComposeHeld]? = nil) async throws(BasaltError) {
        guard let inventory else { return }
        guard await canPublishBlocks(checking: targets), inventory == ComposeReviewCache(spec, next, cached: services.cached) else {
            throw .serverBusy(retryAfterSeconds: 5)
        }
        guard !Task.isCancelled else { throw .cancelled }
    }

    func canPublishBlocks(checking overrideTargets: [String: ComposeHeld]? = nil) async -> Bool {
        guard await chat.adapterNames.isEmpty else { return false }
        for item in (overrideTargets ?? held).values {
            switch item {
            case .resident(let engine):
                if !(await engine.adapterNames.isEmpty) { return false }
            case .onDemand(let lazy):
                guard await lazy.adapters.isEmpty, await lazy.model.adapterNames.isEmpty else { return false }
            case .cloud, .decision, .onDemandDecision, .speaker, .onDemandSpeaker,
                 .imageGenerator, .onDemandImageGenerator, .imageDecoder: break
            }
        }
        return true
    }

    private func propose(_ source: String) throws(ComposeBlockAPI.Failure) -> Proposal {
        guard (try? ComposeFile.importBlocks(source)) != nil,
              let document = try? Self.resolvePreset(ComposeApply(yaml: source)),
              let cached = ComposeReviewCache(spec, document.spec, cached: services.cached) else { throw .refused }
        return Proposal(
            target: .init(spec: document.spec, revision: document.revision),
            binding: .source(source, revision: document.revision), inventory: cached
        )
    }

    private func reversion(
        _ point: ComposeDeploymentBook.RestorePoint
    ) throws(ComposeBlockAPI.Failure) -> Proposal {
        guard point.inventory == ComposeReviewCache(spec, point.state.spec, cached: services.cached) else {
            throw .changed
        }
        return Proposal(target: point.state, binding: .rollback(point.id), inventory: point.inventory)
    }

    private func inspect(_ proposal: Proposal) async throws(ComposeBlockAPI.Failure) -> ComposeBlockAPI.Preview {
        let epoch = applyEpoch
        let diff: ComposeDiff
        do {
            diff = try await previewSpec(proposal.target.spec, sizes: proposal.inventory.sizes)
        } catch {
            throw .changed
        }
        let available = await canPublishBlocks()
        guard !applying, applyEpoch == epoch, !deployments.degraded, !Task.isCancelled,
              proposal.inventory == ComposeReviewCache(spec, proposal.target.spec, cached: services.cached)
        else { throw .changed }
        guard available else { throw .refused }
        let prior = deployments.previous != nil
        guard diff.restart == nil, diff.refusal == nil else { return .init(diff, canRollback: prior) }
        if proposal.target.spec == spec && proposal.target.revision == presetRevision {
            return .init(diff, canRollback: prior, unchanged: true)
        }
        guard let token = issueTicket(proposal.binding, inventory: proposal.inventory) else { throw .changed }
        return .init(diff, operation: proposal.binding.operation, token: token, canRollback: prior)
    }

    private func publishReview(
        _ proposal: Proposal, ticket: ComposeDeploymentBook.Ticket
    ) async throws(ComposeBlockAPI.Failure) -> ComposeBlockAPI.Preview {
        guard ticket.matches(proposal.binding, inventory: proposal.inventory),
              spec != proposal.target.spec || presetRevision != proposal.target.revision else { throw .changed }
        let id = UUID()
        let operation = proposal.binding.operation
        let diff: ComposeDiff
        do {
            diff = try await change(proposal.target, id: id, cached: proposal.inventory, undoable: operation == .apply)
        } catch {
            if deployments.degraded { throw .degraded }
            if case .serverBusy = error { throw .changed }
            if case .inferenceError("Cancelled") = error { throw .changed }
            throw .refused
        }
        guard deployments.generation == id, !deployments.degraded else { throw .changed }
        let result = ComposeBlockAPI.Preview(diff, canRollback: deployments.previous != nil)
        await events.emit("applied", operation.rawValue)
        return result
    }
}
