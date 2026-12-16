import Foundation
import BasaltCore
import MLX
import MLXLMCommon
import MLXNN

public final class VocabSlicedTiedEmbedding: Embedding {
    private let original: Embedding
    private let outputProjection: Linear
    public let plan: VocabCodecPlan

    init(wrapping original: Embedding, outputProjection: Linear, plan: VocabCodecPlan) {
        self.original = original
        self.outputProjection = outputProjection
        self.plan = plan
        super.init(weight: original.weight)
        freeze()
        train(false)
    }

    public override var shape: (Int, Int) {
        (plan.compactVocabSize, original.shape.1)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        original(x)
    }

    public override func asLinear(_ x: MLXArray) -> MLXArray {
        outputProjection(x)
    }
}

public struct VocabSlicedLMHead {
    public let plan: VocabCodecPlan
    public let keptIndices: MLXArray
    public let head: Linear
    public let headPath: String?

    public var canonicalVocabSize: Int { plan.vocabSize }
    public var compactVocabSize: Int { plan.compactVocabSize }

    public func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        head(hidden)
    }

    public func project(_ hidden: MLXArray) -> MLXArray {
        head(hidden)
    }

    public func remapToCanonical(_ compactIDs: MLXArray) -> MLXArray {
        if plan.isIdentity { return compactIDs }
        return keptIndices.take(compactIDs, axis: 0)
    }

    public func remapToCanonical(_ compactIDs: [Int]) throws(BasaltError) -> [Int] {
        try plan.remapCompactIDs(compactIDs)
    }

    public func remapToCompact(_ canonicalIDs: [Int]) -> [Int] {
        plan.remapCanonicalIDs(canonicalIDs)
    }

    public func argmaxCanonical(_ hidden: MLXArray, axis: Int = -1) -> MLXArray {
        remapToCanonical(argMax(project(hidden), axis: axis))
    }

    public func topKCanonical(_ hidden: MLXArray, k: Int) -> (canonicalIDs: MLXArray, logits: MLXArray) {
        let compactLogits = project(hidden)
        let clampedK = min(max(1, k), compactVocabSize)
        let compactTopIdx = argPartition(-compactLogits, kth: clampedK - 1, axis: -1)[.ellipsis, ..<clampedK]
        let topLogits = takeAlong(compactLogits, compactTopIdx, axis: -1)
        return (remapToCanonical(compactTopIdx), topLogits)
    }

    public func samplePhilox(
        hidden: MLXArray,
        sampler: PhiloxGumbelSampler,
        position: UInt32? = nil,
        domain: SelectionDomain = .target
    ) throws(BasaltError) -> MLXArray {
        let compactLogits = project(hidden)
        let pos = position ?? sampler.consumePosition()
        let vocabIDs = plan.isIdentity ? nil : keptIndices.asType(.uint32)
        let compactChoice = try sampler.sample(logits: compactLogits, position: pos, domain: domain, vocabIDs: vocabIDs)
        return remapToCanonical(compactChoice)
    }
}

extension VocabSlicedLMHead {
    public static func collectSpecialTokenIDs(
        tokenizer: any MLXLMCommon.Tokenizer,
        modelDirectory: URL? = nil,
        extraSpecialTokenIDs: Set<Int> = []
    ) -> Set<Int> {
        var ids = extraSpecialTokenIDs
        for candidate in [tokenizer.eosTokenId, tokenizer.unknownTokenId] {
            if let id = candidate, id >= 0 { ids.insert(id) }
        }
        for token in [tokenizer.bosToken, tokenizer.eosToken, tokenizer.unknownToken] {
            if let token, let id = tokenizer.convertTokenToId(token), id >= 0 {
                ids.insert(id)
            }
        }
        if let modelDirectory {
            for entry in TokenizerControlTokenExtractor.extract(from: modelDirectory) {
                if let id = entry.tokenId, id >= 0 {
                    ids.insert(id)
                }
                if let resolved = tokenizer.convertTokenToId(entry.token), resolved >= 0 {
                    ids.insert(resolved)
                }
            }
        }
        return ids
    }

    public static func buildPlan(
        codec: VocabCodec,
        vocabSize: Int,
        tokenizer: any MLXLMCommon.Tokenizer,
        modelDirectory: URL? = nil,
        extraSpecialTokenIDs: Set<Int> = []
    ) -> VocabCodecPlan {
        let specialIDs = collectSpecialTokenIDs(
            tokenizer: tokenizer,
            modelDirectory: modelDirectory,
            extraSpecialTokenIDs: extraSpecialTokenIDs
        )
        return VocabCodecCore.buildPlan(
            codec: codec,
            vocabSize: vocabSize,
            specialTokenIDs: specialIDs,
            isSpecialToken: { id in
                let withSpecial = tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
                guard !withSpecial.isEmpty else { return false }
                return tokenizer.decode(tokenIds: [id], skipSpecialTokens: true).isEmpty
            },
            decodeToken: { id in
                let decoded = tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
                if !decoded.isEmpty { return decoded }
                return tokenizer.convertIdToToken(id)
            }
        )
    }

    public static func slice(head: Linear, plan: VocabCodecPlan, path: String? = nil) throws(BasaltError) -> VocabSlicedLMHead {
        let headRows = head.weight.dim(0)
        try validatePlan(plan, headRows: headRows, path: path ?? "lm_head")
        let keptIndices = MLXArray(plan.keptTokenIDs.map(Int32.init))
        if plan.isIdentity, headRows == plan.vocabSize {
            return VocabSlicedLMHead(plan: plan, keptIndices: keptIndices, head: head, headPath: path)
        }
        let sliced = try sliceLinear(head, keptIndices: keptIndices, headRows: headRows, path: path ?? "lm_head")
        return VocabSlicedLMHead(plan: plan, keptIndices: keptIndices, head: sliced, headPath: path)
    }

    public static func slice(embedding: Embedding, plan: VocabCodecPlan, path: String? = nil) throws(BasaltError) -> VocabSlicedLMHead {
        let headRows = embedding.weight.dim(0)
        let targetPath = path ?? "embed_tokens"
        try validatePlan(plan, headRows: headRows, path: targetPath)
        let keptIndices = MLXArray(plan.keptTokenIDs.map(Int32.init))
        let sliced = try sliceEmbeddingAsLinear(
            embedding,
            keptIndices: keptIndices,
            headRows: headRows,
            isIdentity: plan.isIdentity && headRows == plan.vocabSize,
            path: targetPath
        )
        return VocabSlicedLMHead(plan: plan, keptIndices: keptIndices, head: sliced, headPath: path)
    }

    public static func resolveAndSlice(in root: Module, plan: VocabCodecPlan) throws(BasaltError) -> VocabSlicedLMHead {
        switch try resolveOutputSlot(in: root) {
        case .linear(let path, let linear):
            return try slice(head: linear, plan: plan, path: path)
        case .tiedEmbedding(let path, let embedding):
            return try slice(embedding: embedding, plan: plan, path: path)
        }
    }

    @discardableResult
    public static func install(in root: Module, plan: VocabCodecPlan) throws(BasaltError) -> VocabSlicedLMHead {
        let slot = try resolveOutputSlot(in: root)
        switch slot {
        case .linear(let path, let linear):
            let sliced = try slice(head: linear, plan: plan, path: path)
            if !plan.isIdentity || linear.weight.dim(0) != plan.vocabSize {
                root.update(modules: ModuleChildren.unflattened([(path, sliced.head)]))
                root.invalidateCompiledTraces()
            }
            return sliced
        case .tiedEmbedding(let path, let embedding):
            let sliced = try slice(embedding: embedding, plan: plan, path: path)
            if !plan.isIdentity || embedding.weight.dim(0) != plan.vocabSize {
                let wrapped = VocabSlicedTiedEmbedding(wrapping: embedding, outputProjection: sliced.head, plan: plan)
                root.update(modules: ModuleChildren.unflattened([(path, wrapped)]))
                root.invalidateCompiledTraces()
            }
            return sliced
        }
    }
}

private extension VocabSlicedLMHead {
    enum OutputSlot {
        case linear(path: String, module: Linear)
        case tiedEmbedding(path: String, module: Embedding)
    }

    static func resolveOutputSlot(in root: Module) throws(BasaltError) -> OutputSlot {
        let modules = root.namedModules()
        let preferredHeads = ["language_model.lm_head", "lm_head"]
        let headMatch = preferredHeads.compactMap { key in modules.first { $0.0 == key } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "lm_head" }
        if let (path, module) = headMatch {
            guard let linear = module as? Linear else {
                throw .modelConfigurationInvalid(path: path, reason: "lm_head is \(type(of: module)), expected Linear")
            }
            return .linear(path: path, module: linear)
        }
        let preferredTables = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let tableMatch = preferredTables.compactMap { key in modules.first { $0.0 == key && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        if let (path, module) = tableMatch, let table = module as? Embedding {
            return .tiedEmbedding(path: path, module: table)
        }
        throw .modelConfigurationInvalid(path: "lm_head", reason: "no lm_head or tied embed_tokens output layer found")
    }

    static func validatePlan(_ plan: VocabCodecPlan, headRows: Int, path: String) throws(BasaltError) {
        guard plan.vocabSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "vocab codec plan has empty vocabSize (\(plan.vocabSize))")
        }
        guard !plan.keptTokenIDs.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "vocab codec '\(plan.codec.rawValue)' retained zero tokens")
        }
        guard plan.vocabSize <= headRows else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "vocab codec plan vocabSize \(plan.vocabSize) exceeds lm_head rows \(headRows)"
            )
        }
        guard plan.keptTokenIDs.allSatisfy({ $0 >= 0 && $0 < headRows }) else {
            throw .modelConfigurationInvalid(path: path, reason: "vocab codec kept token ID is out of bounds for lm_head rows \(headRows)")
        }
    }

    static func sliceLinear(
        _ head: Linear,
        keptIndices: MLXArray,
        headRows: Int,
        path: String
    ) throws(BasaltError) -> Linear {
        let slicedBias = head.bias?.take(keptIndices, axis: 0)
        if type(of: head) == Linear.self {
            let sliced = Linear(weight: head.weight.take(keptIndices, axis: 0), bias: slicedBias)
            sliced.train(false)
            return sliced
        }
        if let direct = head as? Raon1GlobalScaledLinear, type(of: direct) == Raon1GlobalScaledLinear.self {
            let sliced = Raon1GlobalScaledLinear(
                weight: direct.weight.take(keptIndices, axis: 0),
                scales: direct.scales.take(keptIndices, axis: 0),
                globalScale: sliceGlobalScale(direct.globalScale, keptIndices: keptIndices, headRows: headRows) ?? direct.globalScale,
                bias: slicedBias
            )
            sliced.train(false)
            return sliced
        }
        if let quantized = head as? QuantizedLinear,
           type(of: quantized) == QuantizedLinear.self || type(of: quantized) == SmallMQuantizedLinear.self {
            let result = QuantizedLinear(
                weight: quantized.weight.take(keptIndices, axis: 0),
                bias: slicedBias,
                scales: quantized.scales.take(keptIndices, axis: 0),
                biases: quantized.biases?.take(keptIndices, axis: 0),
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode,
                globalScale: sliceGlobalScale(quantized.globalScale, keptIndices: keptIndices, headRows: headRows)
            )
            result.freeze()
            result.train(false)
            return result
        }
        throw .modelConfigurationInvalid(
            path: path,
            reason: "unsupported lm_head layer type '\(type(of: head))' for vocab slicing"
        )
    }

    static func sliceEmbeddingAsLinear(
        _ embedding: Embedding,
        keptIndices: MLXArray,
        headRows: Int,
        isIdentity: Bool,
        path: String
    ) throws(BasaltError) -> Linear {
        if type(of: embedding) == Embedding.self {
            let weight = isIdentity ? embedding.weight : embedding.weight.take(keptIndices, axis: 0)
            let sliced = Linear(weight: weight, bias: nil)
            sliced.train(false)
            return sliced
        }
        if let quantized = embedding as? QuantizedEmbedding, type(of: quantized) == QuantizedEmbedding.self {
            let weight = isIdentity ? quantized.weight : quantized.weight.take(keptIndices, axis: 0)
            let scales = isIdentity ? quantized.scales : quantized.scales.take(keptIndices, axis: 0)
            let biases = isIdentity ? quantized.biases : quantized.biases?.take(keptIndices, axis: 0)
            let globalScale = isIdentity
                ? quantized.globalScale
                : sliceGlobalScale(quantized.globalScale, keptIndices: keptIndices, headRows: headRows)
            let sliced = QuantizedLinear(
                weight: weight,
                bias: nil,
                scales: scales,
                biases: biases,
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode,
                globalScale: globalScale
            )
            sliced.freeze()
            sliced.train(false)
            return sliced
        }
        throw .modelConfigurationInvalid(
            path: path,
            reason: "unsupported tied embedding type '\(type(of: embedding))' for vocab slicing"
        )
    }

    static func sliceGlobalScale(_ globalScale: MLXArray?, keptIndices: MLXArray, headRows: Int) -> MLXArray? {
        guard let globalScale else { return nil }
        guard globalScale.ndim > 0, globalScale.dim(0) == headRows, globalScale.size > 1 || headRows == 1 else {
            return globalScale
        }
        return globalScale.take(keptIndices, axis: 0)
    }
}
