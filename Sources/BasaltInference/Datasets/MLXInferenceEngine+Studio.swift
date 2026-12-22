import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MLXInferenceEngine: StudioTrainingBackend {
    package typealias StudioProgressObserver = @Sendable (Int, Double) async -> Void

    package func validateStudioBase(_ identity: StudioRuntimeIdentity) throws(BasaltError) {
        _ = try studioIdentity(identity)
    }

    package func inspectStudio(
        _ recipe: StudioTrainingRecipe, corpus: StudioCorpus, identity: StudioRuntimeIdentity
    ) async throws(BasaltError) -> StudioInspection {
        try await prepareStudio(recipe, corpus: corpus, identity: identity, lease: nil).inspection
    }

    package func runStudio(
        _ start: StudioStart, root: URL, identity: StudioRuntimeIdentity, staging: URL, lease: StepLease,
        progress: @escaping StudioProgressObserver
    ) async throws(BasaltError) {
        let session = try studioIdentity(identity)
        guard start.sessionID == identity.serverSessionID, start.recipe.modelID == identity.modelID else {
            throw .invalidRequestStructure(details: StudioAdmission.staleInspection)
        }
        let corpus = try await StudioCorpus.load(start.recipe, root: root)
        guard try studioIdentity(identity) == session else { throw .modelNotLoaded }
        let checked = studioLease(lease, session: session, identity: identity)
        let plan = try await prepareStudio(start.recipe, corpus: corpus, identity: identity, lease: checked)
        guard try studioIdentity(identity) == session, plan.inspection.fingerprint == start.fingerprint else {
            throw .invalidRequestStructure(details: StudioAdmission.staleInspection)
        }
        guard !plan.validation.isEmpty else { throw .invalidRequestStructure(details: "studio_insufficient_rows") }
        var config = plan.request
        config.output = staging.path
        let result: CorpusTrainReport
        do {
            result = try await trainPreSplitSpecializer(
                config, train: plan.train, validation: plan.validation,
                systemPromptOverride: nil, lease: checked.reporting(progress)
            )
        } catch {
            if Task.isCancelled { throw .cancelled }
            switch error {
            case .inferenceError("Cancelled"), .modelNotLoaded, .modelSwitching, .inferenceHardwareFailure, .serverBusy:
                throw error
            case .invalidRequestStructure("studio_requires_base_model"),
                 .invalidRequestStructure(StudioAdmission.staleInspection):
                throw error
            default:
                guard try studioIdentity(identity) == session else { throw .modelNotLoaded }
                throw .inferenceError("studio_training_failed")
            }
        }
        guard try studioIdentity(identity) == session else { throw .modelNotLoaded }
        guard result.verdict == nil,
              result.keptRows == plan.train.count, result.heldOutRows == plan.validation.count,
              result.provenance?.rowDigest == plan.rowDigest, result.rejected["too_long"] == 0,
              result.nllBefore?.isFinite == true, result.nllAfter?.isFinite == true,
              !result.losses.isEmpty, result.losses.allSatisfy(\.isFinite) else {
            throw .inferenceError("studio_invalid_training_result")
        }
    }

    private func studioLease(_ lease: StepLease, session: String, identity: StudioRuntimeIdentity) -> StepLease {
        StepLease(enter: { () async throws(BasaltError) -> Int in
            let ticket = try await lease.enter()
            do throws(BasaltError) {
                guard try await self.studioIdentity(identity) == session else { throw BasaltError.modelNotLoaded }
                return ticket
            } catch {
                await withTaskCancellationShield { await lease.leave(ticket) }
                throw error
            }
        }, leave: lease.leave)
    }

    private func studioIdentity(_ identity: StudioRuntimeIdentity) throws(BasaltError) -> String {
        guard !Task.isCancelled else { throw .cancelled }
        guard container != nil else { throw .modelNotLoaded }
        let now = Date()
        let overlay = experiments.epoch == modelEpoch && experiments.registry.overlays.contains {
            $0.intervention == nil || ($0.info.expiresAt.map { $0 > now } ?? true)
        }
        guard !overlay, !modelModified, activeAdapter == nil, !modelFacts.switchingAdapter else {
            throw .invalidRequestStructure(details: "studio_requires_base_model")
        }
        return try CanonicalManifestDigest.sha256Hex(of: [
            modelFacts.studioSession.uuidString, String(modelEpoch.rawValue), String(modelFacts.weightRevision),
            modelFingerprint ?? modelDescription, identity.serverSessionID,
            identity.modelID, String(identity.orchestratorEpoch)
        ])
    }
}

extension MLXInferenceEngine {
    func prepareStudio(
        _ recipe: StudioTrainingRecipe, corpus: StudioCorpus, identity: StudioRuntimeIdentity, lease: StepLease?
    ) async throws(BasaltError) -> StudioPlan {
        let session = try studioIdentity(identity)
        guard recipe == corpus.input, recipe.modelID == identity.modelID else {
            throw .invalidRequestStructure(details: "studio_recipe_mismatch")
        }
        try Self.validateCorpusRequest(corpus.request)
        let steps = try adapterSteps(
            layers: nil, method: corpus.request.effectiveMethod, lease: lease, what: "studio"
        )
        let markers = profile.thinkingMarkers
        let files = steps.sourceModelDirectory.map { Self.tokenizerRevisionFingerprint(modelPath: $0.path) }
        guard files != "unavailable" else { throw .invalidRequestStructure(details: "studio_tokenizer_unavailable") }
        let plan = try await steps.read { context in
            let vocabulary = try Self.studioVocabulary(context, recipe: corpus.recipe)
            let probe = Self.tokenizerFingerprint(context.tokenizer)
            let revision = try CanonicalManifestDigest.sha256Hex(of: [files ?? "in-memory", probe])
            return try corpus.plan(
                session: session, serverSessionID: identity.serverSessionID, tokenizer: revision, vocabulary: vocabulary
            ) {
                (record: SpecializerRecord) throws(BasaltError) -> DistillRow in
                let example = Self.corpusExample(from: record, systemPromptOverride: nil)
                do {
                    return try CorpusAdapterRunner.encodeExample(
                        example, includeReasoning: true, markers: markers, context: context
                    )
                } catch {
                    throw .invalidRequestStructure(details: "studio_tokenization_failed")
                }
            }
        }
        guard try studioIdentity(identity) == session else { throw .modelNotLoaded }
        return plan
    }

    static func knownVocabularySize(in modules: [(String, Module)]) -> Int? {
        let table = SparseTokenRowAdapter.locateEmbedding(in: modules)
        let head = SparseTokenRowAdapter.locateHead(in: modules, excluding: table?.path ?? "")
        let inputs = table?.embedding.weight.shape.first
        let outputs = head?.linear.weight.shape.first
        if let inputs, let outputs { return min(inputs, outputs) }
        return inputs ?? outputs
    }

    private static func studioVocabulary(
        _ context: ModelContext, recipe: StudioTrainingRecipe
    ) throws(BasaltError) -> Int {
        guard !loraBlocks(of: context.model).isEmpty,
              let vocabulary = knownVocabularySize(in: (context.model as Module).namedModules()),
              (1...Int(Int32.max)).contains(vocabulary) else {
            throw .invalidRequestStructure(details: "studio_unsupported_model")
        }
        let scan = AnatomyScan(model: context.model, caches: [])
        guard scan.parameterCount > 0, scan.bytes.rawValue > 0 else {
            throw .invalidRequestStructure(details: "studio_unsupported_model")
        }
        let count = Double(scan.parameterCount)
        let memory = Double(ProcessInfo.processInfo.physicalMemory) / FineTuningEstimator.bytesPerGiB
        let request = FineTuningResourceRequest(
            modelParametersBillions: count / 1e9, baseBitsPerWeight: Double(scan.bytes.rawValue) * 8 / count,
            method: recipe.method, hyperparameters: recipe.hyperparameters,
            hardware: FineTuningHardwareProfile(availableUMAGiB: memory), deduplicateCorpus: recipe.corpus.deduplicate
        )
        guard (try? FineTuningEstimator.estimate(request))?.fitsInUMA == true else {
            throw .invalidRequestStructure(details: "studio_memory_budget")
        }
        return vocabulary
    }
}
