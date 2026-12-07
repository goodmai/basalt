import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

final class ClusteredDraftHeadLinear: Linear {
    let clusteredHead: ClusteredOutputHead

    init(_ clusteredHead: ClusteredOutputHead) {
        self.clusteredHead = clusteredHead
        super.init(weight: clusteredHead.weight.weight, bias: nil)
        freeze()
        train(false)
    }

    override var shape: (Int, Int) {
        (clusteredHead.weight.rows, clusteredHead.weight.dimensions)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        clusteredHead.sparseLogits(x).asType(x.dtype)
    }
}

final class ClusteredDraftEmbedding: Embedding {
    private let original: Embedding
    let clusteredHead: ClusteredOutputHead

    init(wrapping original: Embedding, clusteredHead: ClusteredOutputHead) {
        self.original = original
        self.clusteredHead = clusteredHead
        super.init(weight: original.weight)
        freeze()
        train(false)
    }

    override var shape: (Int, Int) {
        (clusteredHead.weight.rows, clusteredHead.weight.dimensions)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        original(x)
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        clusteredHead.sparseLogits(x).asType(x.dtype)
    }
}

struct ResolvedOutputHead {
    enum Slot {
        case linear(path: String, module: Linear)
        case tiedEmbedding(path: String, module: Embedding)
    }

    let owner: Module
    let slot: Slot
    let weight: ClusteredHeadWeight?
    let typeName: String

    var path: String {
        switch slot {
        case .linear(let path, _), .tiedEmbedding(let path, _): path
        }
    }

    var originalModule: Module {
        switch slot {
        case .linear(_, let linear): linear
        case .tiedEmbedding(_, let embedding): embedding
        }
    }

    func project(_ hidden: MLXArray) -> MLXArray {
        switch slot {
        case .linear(_, let linear): linear(hidden)
        case .tiedEmbedding(_, let embedding): embedding.asLinear(hidden)
        }
    }

    func makeDraftModule(_ head: ClusteredOutputHead) -> Module {
        switch slot {
        case .linear: ClusteredDraftHeadLinear(head)
        case .tiedEmbedding(_, let embedding): ClusteredDraftEmbedding(wrapping: embedding, clusteredHead: head)
        }
    }

    func withDraftModule<R>(_ draft: Module, _ body: () throws -> R) rethrows -> R {
        owner.update(modules: ModuleChildren.unflattened([(path, draft)]))
        defer { owner.update(modules: ModuleChildren.unflattened([(path, originalModule)])) }
        return try body()
    }

    static func resolve(in root: Module) -> ResolvedOutputHead? {
        let modules = root.namedModules()
        let preferredHeads = ["language_model.lm_head", "lm_head"]
        let headMatch = preferredHeads.compactMap { key in modules.first { $0.0 == key } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "lm_head" }
        if let (path, module) = headMatch {
            let typeName = String(describing: type(of: module))
            guard let linear = module as? Linear else { return nil }
            return ResolvedOutputHead(
                owner: root, slot: .linear(path: path, module: linear),
                weight: ClusteredHeadWeight(head: linear, embedding: nil), typeName: typeName)
        }
        let preferredTables = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let tableMatch = preferredTables.compactMap { key in modules.first { $0.0 == key && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        guard let (path, module) = tableMatch, let table = module as? Embedding else { return nil }
        return ResolvedOutputHead(
            owner: root, slot: .tiedEmbedding(path: path, module: table),
            weight: ClusteredHeadWeight(head: nil, embedding: table), typeName: "tied \(type(of: table))")
    }
}

final class ClusteredHeadStatefulMTPDrafter: Module, StatefulMTPDrafterModel {
    let inner: any StatefulMTPDrafterModel
    let resolved: ResolvedOutputHead
    let draftModule: Module

    init(_ inner: any StatefulMTPDrafterModel, resolved: ResolvedOutputHead, head: ClusteredOutputHead) {
        self.inner = inner
        self.resolved = resolved
        self.draftModule = resolved.makeDraftModule(head)
        super.init()
    }

    var maximumBlockSize: Int? { inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { inner.requiresGreedySampling }
    var draftWidthCost: Double? { inner.draftWidthCost }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { inner.makeState(parameters: parameters) }

    func prepareDrafterState(target: any LanguageModel, input: MTPPrefillInput, state: inout MTPDrafterState, sampler: any LogitSampler) {
        resolved.withDraftModule(draftModule) {
            inner.prepareDrafterState(target: target, input: input, state: &state, sampler: sampler)
        }
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        resolved.withDraftModule(draftModule) {
            inner.draftBlock(target: target, input: input, sampler: sampler)
        }
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        resolved.withDraftModule(draftModule) {
            inner.draftBlock(target: target, input: input, state: &state, sampler: sampler)
        }
    }

    func commitDrafterState(target: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler: any LogitSampler) {
        resolved.withDraftModule(draftModule) {
            inner.commitDrafterState(target: target, input: input, state: &state, sampler: sampler)
        }
    }
}

final class ClusteredHeadSharedKVDrafter: Module, MTPDrafterModel {
    let inner: any MTPDrafterModel
    let resolved: ResolvedOutputHead
    let draftModule: Module

    init(_ inner: any MTPDrafterModel, resolved: ResolvedOutputHead, head: ClusteredOutputHead) {
        self.inner = inner
        self.resolved = resolved
        self.draftModule = resolved.makeDraftModule(head)
        super.init()
    }

    var maximumBlockSize: Int? { inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { inner.requiresGreedySampling }
    var draftWidthCost: Double? { inner.draftWidthCost }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        resolved.withDraftModule(draftModule) {
            inner.draftBlock(target: target, input: input, sampler: sampler)
        }
    }
}

extension ClusteredOutputHead {
    static func unwrappedAssistant(of drafter: any MTPDrafterModel) -> Gemma4AssistantDraftModel? {
        if let assistant = drafter as? Gemma4AssistantDraftModel { return assistant }
        if let greedy = drafter as? GreedySharedKVDrafter { return greedy.inner as? Gemma4AssistantDraftModel }
        return nil
    }

    static func draftOutputHead(for drafter: any MTPDrafterModel, target: any LanguageModel) -> ResolvedOutputHead? {
        if let assistant = unwrappedAssistant(of: drafter) {
            guard assistant.maskedEmbedding == nil else { return nil }
            return ResolvedOutputHead.resolve(in: assistant)
        }
        return ResolvedOutputHead.resolve(in: target as Module)
    }

    static func wrap(drafter: any MTPDrafterModel, head: ClusteredOutputHead, target: any LanguageModel) -> (any MTPDrafterModel)? {
        guard let resolved = draftOutputHead(for: drafter, target: target) else { return nil }
        if let stateful = drafter as? any StatefulMTPDrafterModel {
            return ClusteredHeadStatefulMTPDrafter(stateful, resolved: resolved, head: head)
        }
        return ClusteredHeadSharedKVDrafter(drafter, resolved: resolved, head: head)
    }
}
