import Foundation
import func MLX.withError
import MLXNN
import MLXLMCommon
import BasaltCore

struct ServedAdapter: Sendable {
    let weights: any ModelAdapter
    let namespace: String
    let directory: URL
    let sharedALoRA: SharedALoRABundle?
    let usesCoDesignRuntime: Bool
}

extension MLXInferenceEngine: SimpleAdapterSource {
    package var simpleWeightsReady: Bool {
        isLoaded && !modelModified && !modelFacts.switchingAdapter
            && (experiments.epoch != modelEpoch || experiments.registry.overlays.isEmpty)
    }

    package func simpleAdapter(_ name: String) -> SimpleAdapterIdentity? {
        guard simpleWeightsReady, let item = modelFacts.adapters[name] else { return nil }
        let directory = item.directory
        return SimpleAdapterIdentity(directory: directory, namespace: item.namespace) { live in
            guard let digest = AdapterContentDigest.verifiedSHA256(at: directory, continuing: live) else { return nil }
            return AdapterContentDigest.namespaceTag(name: name, sha256: digest)
        }
    }

    public var adapterNames: [String] { modelFacts.adapters.keys.sorted() }
    public var activeAdapter: String? { modelFacts.adapter }
    var adapterNamespace: String? { modelFacts.adapter.flatMap { modelFacts.adapters[$0]?.namespace } }
    var activeServedAdapter: ServedAdapter? { modelFacts.adapter.flatMap { modelFacts.adapters[$0] } }

    func checkAdapterIdle() throws(BasaltError) {
        guard !modelFacts.switchingAdapter else {
            throw .inferenceError("an adapter change is in progress; try again when it finishes")
        }
    }

    private func requireIdleAdapterWriter() throws(BasaltError) {
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
    }

    private func checkRegistration(_ epoch: ModelEpoch, _ target: ModelContainer) throws(BasaltError) {
        guard !Task.isCancelled else { throw .cancelled }
        guard modelEpoch == epoch, container === target, !modelModified, modelFacts.adapter == nil else {
            throw .inferenceError("the model changed while the adapters were checked; none is registered")
        }
    }

    public func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) {
        guard let container else { throw .modelNotLoaded }
        try checkAdapterIdle()
        try requireIdleAdapterWriter()
        guard modelFacts.adapter == nil, !modelModified else {
            throw .invalidRequestStructure(details: "adapters register on the plain base model; undo every overlay first")
        }
        let epoch = modelEpoch
        guard !Task.isCancelled else { throw .cancelled }
        record(.learned(epoch) { $0.switchingAdapter = true })
        defer { record(.learned(epoch) { $0.switchingAdapter = false }) }
        let baseContext = PEFTBaseContext.detect(fromModelDirectory: resolvedSourceDirectory())
        var served: [String: ServedAdapter] = [:]
        for (name, directory) in directories.sorted(by: { $0.key < $1.key }) {
            let weights = try await checkedAdapter(name, directory, baseContext, container)
            try checkRegistration(epoch, container)
            let bundle = SharedALoRAExtractor.extract(from: weights, name: name)
            let isCoDesign = (weights is SoftPromptAdapterContainer) || (weights is MAMAndUniPELTContainer)
            let adapterSHA = AdapterContentDigest.directorySHA256(at: directory)
            served[name] = ServedAdapter(
                weights: weights,
                namespace: AdapterContentDigest.namespaceTag(name: name, sha256: adapterSHA),
                directory: directory,
                sharedALoRA: bundle,
                usesCoDesignRuntime: isCoDesign)
        }
        try checkRegistration(epoch, container)
        let fence = leases.keys.max() ?? 0
        record(.learned(epoch) { [served] in
            $0.adapters = served
            $0.cacheFence = max($0.cacheFence, fence)
            $0.weightRevision &+= 1
            $0.patchKVResiduals.removeAll()
        })
    }

    private func checkedAdapter(
        _ name: String, _ directory: URL, _ baseContext: PEFTBaseContext, _ container: ModelContainer
    ) async throws(BasaltError) -> any ModelAdapter {
        let hints = modelFacts.coDesignHints
        let batchSlots = configuration.batchSlots
        let allowExperimentalWSC = configuration.experimentalWSCAdapter
        let weights: (any ModelAdapter)? = try await Self.labRun(container, "checking adapter \(name)") { context in
            guard !Task.isCancelled else { return nil }
            let loaded = try Self.loadServedAdapter(
                at: directory,
                into: context.model,
                baseContext: baseContext,
                allowExperimentalWSC: allowExperimentalWSC,
                refused: Self.adapterRefusal(name)
            )
            if loaded is SoftPromptAdapterContainer || loaded is MAMAndUniPELTContainer {
                let label = (loaded as? SoftPromptAdapterContainer)?.configuration.fineTuneType
                    ?? (loaded as? MAMAndUniPELTContainer)?.configuration.fineTuneType
                    ?? name
                _ = try ClassicPEFTCompatibility.validateCoDesignSupport(
                    model: context.model, hints: hints, methodLabel: label
                )
                try ClassicPEFTCompatibility.validateSingleRequestServing(
                    batchSlots: batchSlots, methodLabel: label
                )
            }
            return loaded
        }
        guard let weights else { throw .cancelled }
        return weights
    }
}

extension MLXInferenceEngine {
    public func useAdapter(_ name: String?) async throws(BasaltError) {
        try checkAdapterIdle()
        guard name != modelFacts.adapter else { return }
        try requireIdleAdapterWriter()
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else { throw .invalidRequestStructure(details: "adapter: an overlay changes the live model; undo it before switching adapters") }
        let current = modelFacts.adapter.flatMap { modelFacts.adapters[$0] }
        let next = name.flatMap { modelFacts.adapters[$0] }
        guard name == nil || next != nil else { throw .invalidRequestStructure(details: "unknown adapter \(name ?? "")") }
        let epoch = modelEpoch
        guard !Task.isCancelled else { throw .cancelled }
        record(.learned(epoch) { $0.switchingAdapter = true })
        var attempted = true
        var active: String?
        defer {
            let fence = leases.keys.max() ?? 0
            record(.learned(epoch) { [active, attempted] in
                $0.switchingAdapter = false
                guard attempted else { return }
                $0.adapter = active
                $0.cacheFence = max($0.cacheFence, fence)
                $0.weightRevision &+= 1
                $0.patchKVResiduals.removeAll()
            })
        }
        let swapped = try await Self.labRun(container, "the adapter switch") { context in
            guard !Task.isCancelled else { return false }
            try Self.swapAdapter(current?.weights, for: next?.weights, in: context.model)
            return true
        }
        guard modelEpoch == epoch, self.container === container else {
            throw .inferenceError("the model changed during the adapter switch")
        }
        guard swapped else {
            attempted = false
            throw .cancelled
        }
        active = name
    }

    static func swapAdapter(_ current: (any ModelAdapter)?, for next: (any ModelAdapter)?, in model: any LanguageModel) throws {
        defer { model.train(false) }
        current?.unload(from: model)
        settle(model)
        guard let next else { return }
        do {
            try withError { try model.load(adapter: next) }
        } catch {
            next.unload(from: model)
            settle(model)
            throw error
        }
    }

    static func adapterRefusal(_ name: String) -> (String) -> BasaltError {
        { .invalidRequestStructure(details: "adapter \(name): \($0)") }
    }
}
