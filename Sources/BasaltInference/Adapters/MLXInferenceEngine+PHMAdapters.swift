import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

enum ConfiguredAdapter: Sendable {
    case lora(LoRAConfiguration)
    case adalora(AdaLoRAAdapterConfiguration)
    case phm(PHMAdapterConfiguration)
    case oft(OFTAdapterConfiguration)
    case moeLoRA(MoELoRAConfiguration)
}

private struct AdapterTypeProbe: Decodable {
    let fineTuneType: String?

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
    }
}

extension MLXInferenceEngine {
    static func configuredMethod(explicit: AdapterMethod?, fallbackRank: Int) -> AdapterMethod {
        explicit ?? .lora(rank: fallbackRank, scale: 10.0)
    }

    static func attachConfiguredAdapter(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        keys: [String]? = nil,
        skipRandomInit: Bool = false
    ) throws(BasaltError) -> ConfiguredAdapter {
        switch method {
        case .lora(let rank, let scale):
            return .lora(try attachLoRA(to: model, layers: layers, rank: rank, scale: scale, fineTuneType: .lora, keys: keys))
        case .dora(let rank, let scale):
            return .lora(try attachLoRA(to: model, layers: layers, rank: rank, scale: scale, fineTuneType: .dora, keys: keys))
        case .adalora(let initRank, let targetAverageRank, let scale):
            return try attachAdaLoRAConfig(
                to: model,
                layers: layers,
                method: .adalora(initRank: initRank, targetAverageRank: targetAverageRank, scale: scale),
                keys: keys,
                skipRandomInit: skipRandomInit
            )
        case .phm(let hypercomplexDim, let factorRank, let sharedBasis, let scale):
            return try attachPHMConfig(
                to: model, layers: layers, keys: keys,
                method: .phm(hypercomplexDim: hypercomplexDim, factorRank: factorRank, sharedBasis: sharedBasis, scale: scale)
            )
        case .oft(let blockSize, let parameterization, let blockShared):
            return try attachOFTConfig(
                to: model, layers: layers, keys: keys,
                method: .oft(blockSize: blockSize, parameterization: parameterization, blockShared: blockShared)
            )
        case .moeLoRA(let moeConfig):
            return try attachMoELoRAConfig(to: model, layers: layers, keys: keys, config: moeConfig)
        }
    }

    private static func attachAdaLoRAConfig(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        keys: [String]?,
        skipRandomInit: Bool
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .adalora(let initRank, let targetAverageRank, let scale) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .adalora method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.applyAdaLoRA(
            to: model,
            spec: spec,
            allocatedRanks: nil,
            targetSuffixes: sel.targetKeys,
            skipRandomInit: skipRandomInit
        )
        let params = AdaLoRAAdapterConfiguration.Parameters(
            initRank: initRank,
            targetAverageRank: targetAverageRank,
            scale: scale,
            allocatedRanks: nil,
            layers: sel.chosen.sorted(),
            keys: sel.targetKeys
        )
        return .adalora(AdaLoRAAdapterConfiguration(numLayers: sel.blocks.count - sel.first, adaloraParameters: params))
    }

    private static func resolveAdapterSelection(
        in model: Module,
        layers: [Int]?,
        keys: [String]?
    ) throws(BasaltError) -> (blocks: [Module], chosen: [Int], first: Int, targetKeys: [String]) {
        let blocks = loraBlocks(of: model)
        guard !blocks.isEmpty else {
            throw .invalidRequestStructure(details: "train: this architecture has no LoRA layers in the fork")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "train: an adapter is applied; undo it before training another")
        }
        let chosen = layers ?? Array(blocks.indices)
        guard let first = chosen.min(), chosen.allSatisfy(blocks.indices.contains) else {
            throw .invalidRequestStructure(details: "train: layers must be a non-empty subset of 0..<\(blocks.count)")
        }
        let defaultKeys = (model as? LoRAModel)?.loraDefaultKeys
            ?? Array(Set(blocks.flatMap { $0.namedModules() }.compactMap { $0.1 is Linear ? $0.0 : nil }))
        return (blocks, chosen, first, (keys ?? defaultKeys).sorted())
    }
}

extension MLXInferenceEngine {
    private static func attachPHMConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        method: AdapterMethod
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .phm(let hypercomplexDim, let factorRank, let sharedBasis, let scale) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .phm method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
        let params = PHMAdapterConfiguration.Parameters(
            hypercomplexDim: hypercomplexDim, factorRank: factorRank, sharedBasis: sharedBasis,
            scale: scale, layers: sel.chosen.sorted(), keys: sel.targetKeys
        )
        return .phm(PHMAdapterConfiguration(numLayers: sel.blocks.count - sel.first, phmParameters: params))
    }

    private static func attachOFTConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        method: AdapterMethod
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .oft(let blockSize, let parameterization, let blockShared) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .oft method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
        let params = OFTAdapterConfiguration.Parameters(
            blockSize: blockSize, parameterization: parameterization, blockShared: blockShared,
            layers: sel.chosen.sorted(), keys: sel.targetKeys
        )
        return .oft(OFTAdapterConfiguration(numLayers: sel.blocks.count - sel.first, oftParameters: params))
    }

    private static func attachMoELoRAConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        config: MoELoRAConfig
    ) throws(BasaltError) -> ConfiguredAdapter {
        let sel = try resolveAdapterSelection(in: model, layers: layers ?? config.layers, keys: keys ?? config.targetSuffixes)
        var resolved = config
        resolved.layers = sel.chosen.sorted()
        resolved.targetSuffixes = sel.targetKeys
        _ = try MoELoRAApplicator.apply(to: model, config: resolved)
        return .moeLoRA(MoELoRAConfiguration(numLayers: sel.blocks.count - sel.first, moeParameters: resolved))
    }
}

extension MLXInferenceEngine {
    static func saveConfiguredAdapter(_ configuration: ConfiguredAdapter, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            switch configuration {
            case .lora(let loraConfig):
                try saveAdapter(loraConfig, model: model, to: directory)
            case .adalora(let adaConfig):
                try AdaLoRAAdapterContainer.save(configuration: adaConfig, model: model, to: directory)
            case .phm(let phmConfig):
                try PHMAdapterContainer.save(configuration: phmConfig, model: model, to: directory)
            case .oft(let oftConfig):
                try OFTAdapterContainer.save(configuration: oftConfig, model: model, to: directory)
            case .moeLoRA(let moeConfig):
                try MoELoRAAdapterContainer.save(configuration: moeConfig, model: model, to: directory)
            }
        }
    }

    static func probeFineTuneType(_ directory: URL) -> String? {
        let configURL = directory.appending(component: "adapter_config.json")
        guard let data = try? Data(contentsOf: configURL),
              let probe = try? JSONDecoder().decode(AdapterTypeProbe.self, from: data) else {
            return nil
        }
        return probe.fineTuneType
    }

    static func isPHMAdapterDirectory(_ directory: URL) -> Bool {
        probeFineTuneType(directory) == "phm"
    }

    static func isOFTAdapterDirectory(_ directory: URL) -> Bool {
        probeFineTuneType(directory) == "oft"
    }

    private static func loadCustomAdapter(
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        if EditAdapter.isEditAdapterDirectory(directory) {
            return try loadApprovedEditAdapter(at: directory, refused: refused)
        }
        if LongLoRAAdapterContainer.isLongLoRADirectory(directory) {
            return try loadTypedAdapter("LongLoRA", refused: refused) {
                try LongLoRAAdapterContainer.from(directory: directory)
            }
        }
        guard let kind = probeFineTuneType(directory) else { return nil }
        return try loadCustomFineTuneType(kind, at: directory, refused: refused)
    }

    private static func loadApprovedEditAdapter(
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> EditAdapter {
        let adapter: EditAdapter
        do {
            adapter = try EditAdapter.from(directory: directory)
        } catch {
            throw refused("invalid edit adapter directory: \(briefly(error))")
        }
        guard adapter.program.approval == .approved else {
            throw refused("edit adapter '\(directory.lastPathComponent)' has approval status '\(adapter.program.approval.rawValue)'; approve explicitly via `basalt selfedit --accept-edit \(directory.path)` before serving")
        }
        return adapter
    }

    private static func loadCustomFineTuneType(
        _ kind: String,
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        switch kind {
        case "adalora":
            return try loadTypedAdapter("AdaLoRA", refused: refused) { try AdaLoRAAdapterContainer.from(directory: directory) }
        case "phm":
            return try loadTypedAdapter("PHM", refused: refused) { try PHMAdapterContainer.from(directory: directory) }
        case "oft":
            return try loadTypedAdapter("OFT", refused: refused) { try OFTAdapterContainer.from(directory: directory) }
        case "vera":
            return try loadTypedAdapter("VeRA", refused: refused) { try VeRAAdapterContainer.from(directory: directory) }
        case "moe_lora":
            return try loadTypedAdapter("MoE-LoRA", refused: refused) { try MoELoRAAdapterContainer.from(directory: directory) }
        default:
            return nil
        }
    }

    private static func loadTypedAdapter(
        _ label: String,
        refused: (String) -> BasaltError,
        load: () throws -> any ModelAdapter
    ) throws(BasaltError) -> any ModelAdapter {
        do {
            return try load()
        } catch {
            throw refused("invalid \(label) adapter directory: \(briefly(error))")
        }
    }

    static func attachAnyAdapterDirectory(_ directory: URL, to model: any LanguageModel) throws(BasaltError) -> [String] {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "adapter_apply \(directory.path): \(reason)") }
        if EditAdapter.isEditAdapterDirectory(directory) {
            throw refused("edit adapters are served through --adapter / loadAdapters or applied to a WeightCopy, not live adapter_apply")
        }
        guard let custom = try loadCustomAdapter(at: directory, refused: refused) else {
            return try attachContainer(try loraContainer(at: directory, for: model, refused), to: model, refused)
        }
        guard loraModules(of: model).isEmpty else {
            throw refused("another adapter is applied; undo it first")
        }
        do {
            try model.load(adapter: custom)
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw refused(briefly(error))
        }
        let modules = loraModules(of: model)
        guard !modules.isEmpty else { throw refused("it matches no linear layer of this model") }
        return modules
    }

    static func loadServedAdapter(
        at directory: URL,
        into model: any LanguageModel,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> any ModelAdapter {
        let saved = snapshotDirectoryBaseTensors(directory, in: model)
        defer { try? restoreBaseTensors(saved, in: model) }
        guard let custom = try loadCustomAdapter(at: directory, refused: refused) else {
            let weights = try loraContainer(at: directory, for: model, refused)
            _ = try attachContainer(weights, to: model, refused)
            weights.unload(from: model)
            settle(model)
            return weights
        }
        do {
            try model.load(adapter: custom)
        } catch {
            custom.unload(from: model)
            settle(model)
            throw refused(briefly(error))
        }
        custom.unload(from: model)
        settle(model)
        return custom
    }
}
