import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

struct WeightHandleSnapshot: Equatable {
    let weight: UInt
    let scales: UInt
    let biases: UInt
    let globalScale: UInt

    init(_ headWeight: ClusteredHeadWeight) {
        weight = UInt(bitPattern: headWeight.weight.ctx.ctx)
        scales = UInt(bitPattern: headWeight.scales?.ctx.ctx)
        biases = UInt(bitPattern: headWeight.biases?.ctx.ctx)
        globalScale = UInt(bitPattern: headWeight.globalScale?.ctx.ctx)
    }
}

final class ClusteredArgMaxBox {
    var token: MLXArray?
    var directHits: Int = 0
}

private struct ClusteredDirectArgMaxSampler: LogitSampler {
    let box: ClusteredArgMaxBox
    private let fallback = ArgMaxSampler()

    func sample(logits: MLXArray) -> MLXArray {
        if let token = box.token {
            box.token = nil
            box.directHits += 1
            return token
        }
        return fallback.sample(logits: logits)
    }
}

final class ClusteredDraftHeadLinear: Linear, BasaltUntracedModuleMarker {
    let original: Linear?
    let clusteredHead: ClusteredOutputHead
    var directArgMaxBox: ClusteredArgMaxBox?

    init(_ clusteredHead: ClusteredOutputHead, original: Linear? = nil) {
        self.original = original
        self.clusteredHead = clusteredHead
        super.init(weight: clusteredHead.weight.weight, bias: nil)
        freeze()
        train(false)
    }

    override var shape: (Int, Int) {
        (clusteredHead.weight.rows, clusteredHead.weight.dimensions)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let box = directArgMaxBox, x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1 {
            box.token = clusteredHead.argMax(x)
            return MLXArray.zeros([1, 1, 1], dtype: x.dtype)
        }
        return clusteredHead.sparseLogits(x, dtype: x.dtype)
    }
}

final class ClusteredDraftEmbedding: Embedding, BasaltUntracedModuleMarker {
    let original: Embedding
    let clusteredHead: ClusteredOutputHead
    var directArgMaxBox: ClusteredArgMaxBox?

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
        if let box = directArgMaxBox, x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1 {
            box.token = clusteredHead.argMax(x)
            return MLXArray.zeros([1, 1, 1], dtype: x.dtype)
        }
        return clusteredHead.sparseLogits(x, dtype: x.dtype)
    }
}

struct ResolvedOutputHead {
    enum Slot {
        case linear(path: String, module: Linear)
        case tiedEmbedding(path: String, module: Embedding)
    }

    let owner: Module
    let slot: Slot
    let pathSegments: [String]
    let weight: ClusteredHeadWeight?
    let handles: WeightHandleSnapshot?
    let typeName: String
    let isTargetHead: Bool

    init(owner: Module, slot: Slot, weight: ClusteredHeadWeight?, typeName: String, isTargetHead: Bool = false) {
        self.owner = owner
        self.slot = slot
        switch slot {
        case .linear(let path, _), .tiedEmbedding(let path, _):
            self.pathSegments = path.split(separator: ".").map(String.init)
        }
        self.weight = weight
        self.handles = weight.map(WeightHandleSnapshot.init)
        self.typeName = typeName
        self.isTargetHead = isTargetHead
    }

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
        case .linear(_, let linear): ClusteredDraftHeadLinear(head, original: linear)
        case .tiedEmbedding(_, let embedding): ClusteredDraftEmbedding(wrapping: embedding, clusteredHead: head)
        }
    }

    func liveModule() -> Module? {
        var current: NestedItem<String, Module> = .value(owner)
        for key in pathSegments {
            switch current {
            case .value(let module):
                guard let next = module.children()[key] else { return nil }
                current = next
            case .dictionary(let dict):
                guard let next = dict[key] else { return nil }
                current = next
            case .array(let items):
                guard let idx = Int(key), items.indices.contains(idx) else { return nil }
                current = items[idx]
            case .none:
                return nil
            }
        }
        guard case .value(let module) = current else { return nil }
        return module
    }

    private func liveWeight(of current: Module) -> ClusteredHeadWeight? {
        switch slot {
        case .linear:
            guard let linear = current as? Linear, linear.bias == nil else { return nil }
            return ClusteredHeadWeight(head: linear, embedding: nil)
        case .tiedEmbedding:
            guard let embedding = current as? Embedding else { return nil }
            return ClusteredHeadWeight(head: nil, embedding: embedding)
        }
    }

    func liveFreshModule(for target: (any LanguageModel)? = nil) -> Module? {
        if isTargetHead, let target, owner !== (target as Module) { return nil }
        guard let handles,
              let current = liveModule(),
              current === originalModule,
              (current as? Linear)?.bias == nil,
              let live = liveWeight(of: current),
              WeightHandleSnapshot(live) == handles
        else { return nil }
        return current
    }

    private func draftHandlesMatch(_ draft: Module) -> Bool {
        guard let handles,
              let origLive = liveWeight(of: originalModule),
              WeightHandleSnapshot(origLive) == handles
        else { return false }
        if let linear = draft as? ClusteredDraftHeadLinear {
            return UInt(bitPattern: linear.weight.ctx.ctx) == handles.weight && linear.bias == nil
        }
        if let embedding = draft as? ClusteredDraftEmbedding {
            return UInt(bitPattern: embedding.weight.ctx.ctx) == handles.weight
        }
        return false
    }

    private func fallbackModuleAfterDraftMutation(_ draft: Module) -> Module {
        if let origLive = liveWeight(of: originalModule),
           let handles,
           WeightHandleSnapshot(origLive) != handles {
            return originalModule
        }
        if let linear = draft as? ClusteredDraftHeadLinear, type(of: originalModule) == Linear.self {
            return Linear(weight: linear.weight, bias: nil)
        }
        if let embedding = draft as? ClusteredDraftEmbedding, type(of: originalModule) == Embedding.self {
            return Embedding(weight: embedding.weight)
        }
        return originalModule
    }

    private func replaceSlotModule(_ module: Module) {
        owner.update(modules: ModuleChildren.unflattened([(path, module)]))
    }

    func withDrafterModule<R>(_ draft: Module, target: (any LanguageModel)? = nil, _ body: () throws -> R) rethrows -> R {
        if isTargetHead {
            return try withDraftModule(draft, target: target, body)
        }
        guard let current = liveModule() else {
            return try body()
        }
        if current === draft {
            if draftHandlesMatch(draft) {
                return try body()
            }
            let replacement = fallbackModuleAfterDraftMutation(draft)
            replaceSlotModule(replacement)
            owner.invalidateCompiledTraces()
            return try body()
        }
        guard current === originalModule, liveFreshModule(for: target) != nil else {
            return try body()
        }
        replaceSlotModule(draft)
        owner.invalidateCompiledTraces()
        return try body()
    }

    func withDraftModule<R>(_ draft: Module, target: (any LanguageModel)? = nil, _ body: () throws -> R) rethrows -> R {
        guard let current = liveFreshModule(for: target) else {
            return try body()
        }
        replaceSlotModule(draft)
        defer {
            replaceSlotModule(current)
        }
        return try body()
    }

    static func resolve(in root: Module, isTargetHead: Bool = false) -> ResolvedOutputHead? {
        let modules = root.namedModules()
        let preferredHeads = ["language_model.lm_head", "lm_head"]
        let headMatch = preferredHeads.compactMap { key in modules.first { $0.0 == key } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "lm_head" }
        if let (path, module) = headMatch {
            guard let linear = module as? Linear else { return nil }
            if let draft = linear as? ClusteredDraftHeadLinear {
                let base = draft.original ?? linear
                return ResolvedOutputHead(
                    owner: root, slot: .linear(path: path, module: base),
                    weight: draft.clusteredHead.weight, typeName: String(describing: type(of: base)), isTargetHead: isTargetHead)
            }
            let typeName = String(describing: type(of: linear))
            return ResolvedOutputHead(
                owner: root, slot: .linear(path: path, module: linear),
                weight: ClusteredHeadWeight(head: linear, embedding: nil), typeName: typeName, isTargetHead: isTargetHead)
        }
        let preferredTables = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let tableMatch = preferredTables.compactMap { key in modules.first { $0.0 == key && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        guard let (path, module) = tableMatch, let table = module as? Embedding else { return nil }
        let baseTable = (table as? ClusteredDraftEmbedding)?.original ?? table
        let weight = (table as? ClusteredDraftEmbedding)?.clusteredHead.weight ?? ClusteredHeadWeight(head: nil, embedding: baseTable)
        return ResolvedOutputHead(
            owner: root, slot: .tiedEmbedding(path: path, module: baseTable),
            weight: weight, typeName: "tied \(type(of: baseTable))", isTargetHead: isTargetHead)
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
        resolved.withDrafterModule(draftModule, target: target) {
            inner.prepareDrafterState(target: target, input: input, state: &state, sampler: sampler)
        }
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        resolved.withDrafterModule(draftModule, target: target) {
            inner.draftBlock(target: target, input: input, sampler: sampler)
        }
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        resolved.withDrafterModule(draftModule, target: target) {
            inner.draftBlock(target: target, input: input, state: &state, sampler: sampler)
        }
    }

    func commitDrafterState(target: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler: any LogitSampler) {
        resolved.withDrafterModule(draftModule, target: target) {
            inner.commitDrafterState(target: target, input: input, state: &state, sampler: sampler)
        }
    }
}

final class ClusteredHeadSharedKVDrafter: Module, MTPDrafterModel {
    let inner: any MTPDrafterModel
    let resolved: ResolvedOutputHead
    let draftModule: Module
    private(set) var directArgMaxTokenCount: Int = 0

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
        resolved.withDrafterModule(draftModule, target: target) {
            if let assistant = directArgMaxAssistant(sampler: sampler) {
                let box = ClusteredArgMaxBox()
                let directSampler = ClusteredDirectArgMaxSampler(box: box)
                if let embedding = draftModule as? ClusteredDraftEmbedding {
                    embedding.directArgMaxBox = box
                    defer {
                        embedding.directArgMaxBox = nil
                        directArgMaxTokenCount += box.directHits
                    }
                    return assistant.draftBlock(target: target, input: input, sampler: directSampler)
                }
                if let linear = draftModule as? ClusteredDraftHeadLinear {
                    linear.directArgMaxBox = box
                    defer {
                        linear.directArgMaxBox = nil
                        directArgMaxTokenCount += box.directHits
                    }
                    return assistant.draftBlock(target: target, input: input, sampler: directSampler)
                }
            }
            return inner.draftBlock(target: target, input: input, sampler: sampler)
        }
    }

    private func directArgMaxAssistant(sampler: any LogitSampler) -> Gemma4AssistantDraftModel? {
        if let greedy = inner as? GreedySharedKVDrafter,
           let assistant = greedy.inner as? Gemma4AssistantDraftModel,
           assistant.maskedEmbedding == nil {
            return assistant
        }
        if sampler is ArgMaxSampler,
           let assistant = inner as? Gemma4AssistantDraftModel,
           assistant.maskedEmbedding == nil {
            return assistant
        }
        return nil
    }
}

extension ClusteredOutputHead {
    static func swapsOwnDraft(_ current: Module?, with replacement: Any) -> Bool {
        guard let current, let next = replacement as? Module else { return false }
        func original(_ module: Module) -> Module? {
            if let linear = module as? ClusteredDraftHeadLinear { return linear.original }
            return (module as? ClusteredDraftEmbedding)?.original
        }
        return original(current) === next || original(next) === current
    }

    static func unwrappedDrafter(of drafter: any MTPDrafterModel) -> any MTPDrafterModel {
        var current = drafter
        while true {
            if let greedy = current as? GreedyDraftingMTPDrafter { current = greedy.inner }
            else if let probing = current as? ProbingMTPDrafter { current = probing.inner }
            else if let shared = current as? GreedySharedKVDrafter { current = shared.inner }
            else if let clustered = current as? ClusteredHeadStatefulMTPDrafter { current = clustered.inner }
            else if let clustered = current as? ClusteredHeadSharedKVDrafter { current = clustered.inner }
            else { return current }
        }
    }

    static func unwrappedAssistant(of drafter: any MTPDrafterModel) -> Gemma4AssistantDraftModel? {
        unwrappedDrafter(of: drafter) as? Gemma4AssistantDraftModel
    }

    static func draftOutputHead(for drafter: any MTPDrafterModel, target: any LanguageModel) -> ResolvedOutputHead? {
        let inner = unwrappedDrafter(of: drafter)
        if let assistant = inner as? Gemma4AssistantDraftModel {
            guard assistant.maskedEmbedding == nil else { return nil }
            return ResolvedOutputHead.resolve(in: assistant, isTargetHead: false)
        }
        if (inner as? Qwen35MTPDraftModel)?.draftHead != nil { return nil }
        return ResolvedOutputHead.resolve(in: target as Module, isTargetHead: true)
    }

    static func fastArgMax(hidden: MLXArray, head: Linear?, embedding: Embedding?, sampler: any LogitSampler) -> MLXArray? {
        guard sampler is ArgMaxSampler, hidden.size == hidden.dim(-1) else { return nil }
        if let clustered = head as? ClusteredDraftHeadLinear {
            return clustered.clusteredHead.argMax(hidden).reshaped(1, 1)
        }
        if head == nil, let clustered = embedding as? ClusteredDraftEmbedding {
            return clustered.clusteredHead.argMax(hidden).reshaped(1, 1)
        }
        return nil
    }

    static func wrap(drafter: any MTPDrafterModel, head: ClusteredOutputHead, target: any LanguageModel) -> (any MTPDrafterModel)? {
        guard let resolved = draftOutputHead(for: drafter, target: target),
              let resolvedWeight = resolved.weight,
              resolvedWeight.rows == head.weight.rows,
              resolvedWeight.dimensions == head.weight.dimensions
        else { return nil }
        if let stateful = drafter as? any StatefulMTPDrafterModel {
            return ClusteredHeadStatefulMTPDrafter(stateful, resolved: resolved, head: head)
        }
        return ClusteredHeadSharedKVDrafter(drafter, resolved: resolved, head: head)
    }
}
