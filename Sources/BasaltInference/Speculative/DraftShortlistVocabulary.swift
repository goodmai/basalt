import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct DraftShortlistMask: Sendable, Equatable {
    public let keep: [Bool]
    public let shortlistToGlobalIDs: [Int]
    public let globalToShortlistIDs: [Int]

    public var fullVocabSize: Int { keep.count }
    public var shortlistVocabSize: Int { shortlistToGlobalIDs.count }
    public var isFullVocabulary: Bool { shortlistToGlobalIDs.count == keep.count }

    public init(keep: [Bool]) throws(BasaltError) {
        guard !keep.isEmpty else {
            throw .invalidRequestStructure(details: "draft shortlist mask must not be empty")
        }
        var shortlist: [Int] = []
        shortlist.reserveCapacity(keep.count)
        var inverse = [Int](repeating: -1, count: keep.count)
        for (globalID, isKept) in keep.enumerated() where isKept {
            inverse[globalID] = shortlist.count
            shortlist.append(globalID)
        }
        guard !shortlist.isEmpty else {
            throw .invalidRequestStructure(details: "draft shortlist must select at least one vocabulary ID")
        }
        self.keep = keep
        self.shortlistToGlobalIDs = shortlist
        self.globalToShortlistIDs = inverse
    }
}

extension DraftShortlistMask {
    public func contains(globalTokenID: Int) -> Bool {
        globalTokenID >= 0 && globalTokenID < keep.count && keep[globalTokenID]
    }

    public func shortlistID(forGlobal globalID: Int) -> Int? {
        guard globalID >= 0, globalID < globalToShortlistIDs.count else { return nil }
        let mapped = globalToShortlistIDs[globalID]
        return mapped >= 0 ? mapped : nil
    }

    public func globalID(forShortlist shortlistID: Int) -> Int? {
        guard shortlistID >= 0, shortlistID < shortlistToGlobalIDs.count else { return nil }
        return shortlistToGlobalIDs[shortlistID]
    }

    public func mapToGlobalIDs(_ shortlistIDs: [Int]) throws(BasaltError) -> [Int] {
        var mapped: [Int] = []
        mapped.reserveCapacity(shortlistIDs.count)
        for localID in shortlistIDs {
            guard let globalID = globalID(forShortlist: localID) else {
                throw .invalidRequestStructure(
                    details: "shortlist token ID \(localID) is outside 0..<\(shortlistVocabSize)"
                )
            }
            mapped.append(globalID)
        }
        return mapped
    }

    public func missingTokenCount(in promptTokens: [Int]) -> Int {
        var missing = 0
        for token in promptTokens where !contains(globalTokenID: token) {
            missing += 1
        }
        return missing
    }

    public func coversPrompt(_ promptTokens: [Int]) -> Bool {
        let missing = missingTokenCount(in: promptTokens)
        let (scaled, overflow) = missing.multipliedReportingOverflow(by: 8)
        return !overflow && scaled <= promptTokens.count
    }
}

public struct DraftShortlistVocabulary {
    public let mask: DraftShortlistMask
    public let draftHead: Linear
    public let shortlistToGlobalArray: MLXArray
    public let globalToShortlistArray: MLXArray
    public let sourcePath: String?

    private init(mask: DraftShortlistMask, draftHead: Linear, sourcePath: String?) {
        let idArray = MLXArray(mask.shortlistToGlobalIDs.map { Int32($0) })
        let inverseArray = MLXArray(mask.globalToShortlistIDs.map { Int32($0) })
        eval(draftHead)
        eval(idArray, inverseArray)
        self.mask = mask
        self.draftHead = draftHead
        self.shortlistToGlobalArray = idArray
        self.globalToShortlistArray = inverseArray
        self.sourcePath = sourcePath
    }

    package init(mask: DraftShortlistMask, prebuiltHead: Linear, sourcePath: String?) {
        self.init(mask: mask, draftHead: prebuiltHead, sourcePath: sourcePath)
    }

    public init(head: Linear, mask: DraftShortlistMask, sourcePath: String? = nil) throws(BasaltError) {
        let sliced = try DraftShortlistHeadSlicer.sliceLinear(head, mask: mask, path: sourcePath ?? "lm_head")
        self.init(mask: mask, draftHead: sliced, sourcePath: sourcePath)
    }

    public init(head: Linear, keep: [Bool], sourcePath: String? = nil) throws(BasaltError) {
        let mask = try DraftShortlistMask(keep: keep)
        try self.init(head: head, mask: mask, sourcePath: sourcePath)
    }

    public init(embedding: Embedding, mask: DraftShortlistMask, sourcePath: String? = nil) throws(BasaltError) {
        let sliced = try DraftShortlistHeadSlicer.sliceEmbedding(
            embedding,
            mask: mask,
            path: sourcePath ?? "embed_tokens"
        )
        self.init(mask: mask, draftHead: sliced, sourcePath: sourcePath)
    }

    public init(embedding: Embedding, keep: [Bool], sourcePath: String? = nil) throws(BasaltError) {
        let mask = try DraftShortlistMask(keep: keep)
        try self.init(embedding: embedding, mask: mask, sourcePath: sourcePath)
    }

    public var keep: [Bool] { mask.keep }
    public var shortlistToGlobalIDs: [Int] { mask.shortlistToGlobalIDs }
    public var fullVocabSize: Int { mask.fullVocabSize }
    public var shortlistVocabSize: Int { mask.shortlistVocabSize }
    public var isFullVocabulary: Bool { mask.isFullVocabulary }
}

extension DraftShortlistVocabulary {
    public func coversPrompt(_ promptTokens: [Int]) -> Bool {
        mask.coversPrompt(promptTokens)
    }

    public func shortlistLogits(_ hiddenStates: MLXArray) -> MLXArray {
        if hiddenStates.ndim >= 1, hiddenStates.size == 0 {
            let outShape = Array(hiddenStates.shape.dropLast()) + [shortlistVocabSize]
            return MLXArray.zeros(outShape, dtype: hiddenStates.dtype)
        }
        return draftHead(hiddenStates)
    }

    public func proposeTokenIDs(_ hiddenStates: MLXArray) -> MLXArray {
        if hiddenStates.ndim >= 1, hiddenStates.size == 0 {
            return MLXArray.zeros(Array(hiddenStates.shape.dropLast()), dtype: .int32)
        }
        let logits = shortlistLogits(hiddenStates)
        let localArgMax = MLX.argMax(logits, axis: -1)
        return mapShortlistIDsToGlobal(localArgMax)
    }

    public func proposeTokenIDList(_ hiddenStates: MLXArray) -> [Int] {
        if hiddenStates.size == 0 { return [] }
        let proposed = proposeTokenIDs(hiddenStates)
        eval(proposed)
        return proposed.asArray(Int32.self).map { Int($0) }
    }

    public func mapShortlistIDsToGlobal(_ localIDs: MLXArray) -> MLXArray {
        isFullVocabulary ? localIDs.asType(.int32) : shortlistToGlobalArray.take(localIDs, axis: 0)
    }

    public func mapShortlistIDsToGlobal(_ localIDs: [Int]) throws(BasaltError) -> [Int] {
        try mask.mapToGlobalIDs(localIDs)
    }

    public func verifyAgainstFullTarget(
        draftTokens: [Int],
        fullTargetLogits: MLXArray
    ) throws(BasaltError) -> DFlashVerificationResult {
        guard fullTargetLogits.ndim == 2 || (fullTargetLogits.ndim == 3 && fullTargetLogits.dim(0) == 1) else {
            throw .invalidRequestStructure(
                details: "target verification logits must have shape [seq, vocab] or [1, seq, vocab]"
            )
        }
        let actualVocab = fullTargetLogits.dim(-1)
        guard actualVocab == fullVocabSize else {
            throw .invalidRequestStructure(
                details: "target verification requires 100% full vocabulary logits (\(fullVocabSize)), got \(actualVocab)"
            )
        }
        let sequenceRows = fullTargetLogits.ndim == 3 ? fullTargetLogits.dim(1) : fullTargetLogits.dim(0)
        guard sequenceRows >= draftTokens.count + 1 else {
            throw .invalidRequestStructure(
                details: "target verification requires at least \(draftTokens.count + 1) rows for \(draftTokens.count) draft tokens, got \(sequenceRows)"
            )
        }
        return DFlashVerifier.verifyGreedy(draftTokens: draftTokens, targetLogits: fullTargetLogits)
    }

    public func verifyAgainstFullTarget(
        draftTokens: [Int],
        hiddenStates: MLXArray,
        fullTargetHead: Linear
    ) throws(BasaltError) -> DFlashVerificationResult {
        let headRows = fullTargetHead.weight.dim(0)
        guard headRows == fullVocabSize else {
            throw .invalidRequestStructure(
                details: "target verification head rows (\(headRows)) must equal full vocabulary (\(fullVocabSize))"
            )
        }
        return try verifyAgainstFullTarget(draftTokens: draftTokens, fullTargetLogits: fullTargetHead(hiddenStates))
    }

    public func verifyAgainstFullTarget(
        draftTokens: [Int],
        hiddenStates: MLXArray,
        fullTargetEmbedding: Embedding
    ) throws(BasaltError) -> DFlashVerificationResult {
        let headRows = fullTargetEmbedding.weight.dim(0)
        guard headRows == fullVocabSize else {
            throw .invalidRequestStructure(
                details: "target verification embedding rows (\(headRows)) must equal full vocabulary (\(fullVocabSize))"
            )
        }
        return try verifyAgainstFullTarget(
            draftTokens: draftTokens,
            fullTargetLogits: fullTargetEmbedding.asLinear(hiddenStates)
        )
    }
}

public enum DraftShortlistBuilder {
    public static let defaultPrefixRows = 96_000

    public static func buildPrefixKeepMask(
        vocabSize: Int,
        prefixRows: Int = defaultPrefixRows,
        addedTokenIDs: [Int] = []
    ) throws(BasaltError) -> [Bool] {
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "draft shortlist vocabSize must be positive")
        }
        guard prefixRows >= 0 else {
            throw .invalidRequestStructure(details: "draft shortlist prefixRows must be non-negative")
        }
        let prefixCount = min(prefixRows, vocabSize)
        var keep = [Bool](repeating: false, count: vocabSize)
        for index in 0 ..< prefixCount {
            keep[index] = true
        }
        for id in addedTokenIDs where id >= 0 && id < vocabSize {
            keep[id] = true
        }
        guard keep.contains(true) else {
            throw .invalidRequestStructure(details: "draft shortlist must select at least one vocabulary ID")
        }
        return keep
    }

    public static func buildPrefixKeepMask(
        vocabSize: Int,
        prefixRows: Int = defaultPrefixRows,
        tokenizer: any MLXLMCommon.Tokenizer,
        modelDirectory: URL? = nil,
        extraAddedTokenIDs: Set<Int> = []
    ) throws(BasaltError) -> [Bool] {
        let added = VocabSlicedLMHead.collectSpecialTokenIDs(
            tokenizer: tokenizer,
            modelDirectory: modelDirectory,
            extraSpecialTokenIDs: extraAddedTokenIDs
        )
        return try buildPrefixKeepMask(vocabSize: vocabSize, prefixRows: prefixRows, addedTokenIDs: Array(added))
    }

    public static func buildTopFrequencyKeepMask(
        frequencies: [Double],
        topK: Int,
        requiredTokenIDs: [Int] = []
    ) throws(BasaltError) -> [Bool] {
        guard !frequencies.isEmpty else {
            throw .invalidRequestStructure(details: "frequency table must not be empty")
        }
        guard topK >= 0 else {
            throw .invalidRequestStructure(details: "draft shortlist topK must be non-negative")
        }
        for value in frequencies {
            guard value.isFinite, value >= 0 else {
                throw .invalidRequestStructure(details: "frequency table contains invalid weight \(value)")
            }
        }
        let ranked = frequencies.indices.sorted { lhs, rhs in
            if frequencies[lhs] != frequencies[rhs] {
                return frequencies[lhs] > frequencies[rhs]
            }
            return lhs < rhs
        }
        var keep = [Bool](repeating: false, count: frequencies.count)
        for index in ranked.prefix(min(topK, frequencies.count)) {
            keep[index] = true
        }
        for id in requiredTokenIDs where id >= 0 && id < frequencies.count {
            keep[id] = true
        }
        guard keep.contains(true) else {
            throw .invalidRequestStructure(details: "draft shortlist must select at least one vocabulary ID")
        }
        return keep
    }

    public static func build(
        from head: Linear,
        keep: [Bool],
        sourcePath: String? = nil
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        try DraftShortlistVocabulary(head: head, keep: keep, sourcePath: sourcePath)
    }

    public static func build(
        from head: Linear,
        prefixRows: Int = defaultPrefixRows,
        addedTokenIDs: [Int] = [],
        sourcePath: String? = nil
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        let keep = try buildPrefixKeepMask(
            vocabSize: head.weight.dim(0),
            prefixRows: prefixRows,
            addedTokenIDs: addedTokenIDs
        )
        return try DraftShortlistVocabulary(head: head, keep: keep, sourcePath: sourcePath)
    }

    public static func build(
        from head: Linear,
        frequencies: [Double],
        topK: Int,
        requiredTokenIDs: [Int] = [],
        sourcePath: String? = nil
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        let keep = try buildTopFrequencyKeepMask(
            frequencies: frequencies,
            topK: topK,
            requiredTokenIDs: requiredTokenIDs
        )
        return try DraftShortlistVocabulary(head: head, keep: keep, sourcePath: sourcePath)
    }

    public static func build(
        from embedding: Embedding,
        keep: [Bool],
        sourcePath: String? = nil
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        try DraftShortlistVocabulary(embedding: embedding, keep: keep, sourcePath: sourcePath)
    }
}

extension DraftShortlistBuilder {
    public static func build(fromModel root: Module, keep: [Bool]) throws(BasaltError) -> DraftShortlistVocabulary {
        let slot = try DraftShortlistHeadSlicer.resolveOutputHead(in: root)
        return try build(fromSlot: slot, keep: keep)
    }

    public static func build(
        fromModel root: Module,
        prefixRows: Int = defaultPrefixRows,
        addedTokenIDs: [Int] = []
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        let slot = try DraftShortlistHeadSlicer.resolveOutputHead(in: root)
        let keep = try buildPrefixKeepMask(
            vocabSize: slot.vocabSize,
            prefixRows: prefixRows,
            addedTokenIDs: addedTokenIDs
        )
        return try build(fromSlot: slot, keep: keep)
    }

    public static func build(
        fromModel root: Module,
        frequencies: [Double],
        topK: Int,
        requiredTokenIDs: [Int] = []
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        let keep = try buildTopFrequencyKeepMask(
            frequencies: frequencies,
            topK: topK,
            requiredTokenIDs: requiredTokenIDs
        )
        return try build(fromModel: root, keep: keep)
    }

    private static func build(
        fromSlot slot: DraftShortlistHeadSlicer.OutputSlot,
        keep: [Bool]
    ) throws(BasaltError) -> DraftShortlistVocabulary {
        switch slot {
        case .linear(let path, let linear):
            return try DraftShortlistVocabulary(head: linear, keep: keep, sourcePath: path)
        case .tiedEmbedding(let path, let embedding):
            return try DraftShortlistVocabulary(embedding: embedding, keep: keep, sourcePath: path)
        }
    }
}

private enum DraftShortlistHeadSlicer {
    enum OutputSlot {
        case linear(path: String, module: Linear)
        case tiedEmbedding(path: String, module: Embedding)

        var vocabSize: Int {
            switch self {
            case .linear(_, let linear): linear.weight.dim(0)
            case .tiedEmbedding(_, let embedding): embedding.weight.dim(0)
            }
        }
    }

    static func resolveOutputHead(in root: Module) throws(BasaltError) -> OutputSlot {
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

    static func validateShape(headRows: Int, mask: DraftShortlistMask, path: String) throws(BasaltError) {
        guard headRows > 0, mask.fullVocabSize == headRows else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "draft shortlist mask length \(mask.fullVocabSize) must match head rows \(headRows)"
            )
        }
    }

    static func sliceLinear(_ head: Linear, mask: DraftShortlistMask, path: String) throws(BasaltError) -> Linear {
        let headRows = head.weight.dim(0)
        try validateShape(headRows: headRows, mask: mask, path: path)
        if mask.isFullVocabulary { return head }
        let keptIndices = MLXArray(mask.shortlistToGlobalIDs.map { Int32($0) })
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
        if let macaq = head as? MACaQQuantizedLinear {
            return sliceMACaQLinear(macaq, keptIndices: keptIndices, slicedBias: slicedBias)
        }
        if let quantized = head as? QuantizedLinear,
           type(of: quantized) == QuantizedLinear.self || type(of: quantized) == SmallMQuantizedLinear.self {
            return sliceQuantizedLinear(quantized, keptIndices: keptIndices, slicedBias: slicedBias, headRows: headRows)
        }
        throw .modelConfigurationInvalid(
            path: path,
            reason: "unsupported head layer type '\(type(of: head))' for draft shortlist"
        )
    }

    static func sliceQuantizedLinear(
        _ quantized: QuantizedLinear,
        keptIndices: MLXArray,
        slicedBias: MLXArray?,
        headRows: Int
    ) -> QuantizedLinear {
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

    static func sliceMACaQLinear(
        _ macaq: MACaQQuantizedLinear,
        keptIndices: MLXArray,
        slicedBias: MLXArray?
    ) -> MACaQQuantizedLinear {
        var spec = MACaQLayerSpec(
            bits: macaq.bits,
            groupSize: macaq.groupSize,
            mode: macaq.mode,
            hadamardBlock: macaq.hadamardBlock
        )
        spec.hasBias = slicedBias != nil
        spec.levels = macaq.levels != nil ? true : nil
        spec.codebookSize = macaq.codebook?.dim(0)
        let packed = MACaQPackedWeights(
            weight: macaq.weight.take(keptIndices, axis: 0),
            scales: macaq.scales.take(keptIndices, axis: 0),
            biases: macaq.biases?.take(keptIndices, axis: 0),
            levels: macaq.levels,
            codebook: macaq.codebook
        )
        let result = MACaQQuantizedLinear(
            packed: packed,
            bias: slicedBias,
            preScale: macaq.preScale,
            spec: spec,
            rowScale: macaq.rowScale?.take(keptIndices, axis: 0),
            activationMode: macaq.activationMode
        )
        result.useSmallMKernel = macaq.useSmallMKernel
        result.useQ3Kernel = macaq.useQ3Kernel
        result.useLearnedLevelsKernel = macaq.useLearnedLevelsKernel
        result.useVectorCodebookKernel = macaq.useVectorCodebookKernel
        result.train(false)
        return result
    }

    static func sliceEmbedding(
        _ embedding: Embedding,
        mask: DraftShortlistMask,
        path: String
    ) throws(BasaltError) -> Linear {
        let headRows = embedding.weight.dim(0)
        try validateShape(headRows: headRows, mask: mask, path: path)
        let keptIndices = MLXArray(mask.shortlistToGlobalIDs.map { Int32($0) })
        if type(of: embedding) == Embedding.self {
            let weight = mask.isFullVocabulary ? embedding.weight : embedding.weight.take(keptIndices, axis: 0)
            let sliced = Linear(weight: weight, bias: nil)
            sliced.train(false)
            return sliced
        }
        if let quantized = embedding as? QuantizedEmbedding,
           type(of: quantized) == QuantizedEmbedding.self || type(of: quantized) == SmallMQuantizedEmbedding.self {
            let weight = mask.isFullVocabulary ? quantized.weight : quantized.weight.take(keptIndices, axis: 0)
            let scales = mask.isFullVocabulary ? quantized.scales : quantized.scales.take(keptIndices, axis: 0)
            let biases = mask.isFullVocabulary ? quantized.biases : quantized.biases?.take(keptIndices, axis: 0)
            let globalScale = mask.isFullVocabulary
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
            reason: "unsupported tied embedding type '\(type(of: embedding))' for draft shortlist"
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
