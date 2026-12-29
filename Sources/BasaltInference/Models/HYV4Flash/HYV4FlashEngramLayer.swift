import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct HYV4FlashEngramHashSpec: Sendable, Equatable {
    public static let defaultPrimeBase = 257
    private var layerIndex: Int?
    private var vocabularySize = 120_818
    private var multipliers: [UInt64] = []

    public let maxNgramSize: Int
    public let nHeadPerNgram: Int
    public let headVocabSizes: [Int]
    public let lookupOffsets: [Int]
    public let totalRows: Int
    public let padTokenId: Int32
    public let seed: UInt64

    public var ngramOrderCount: Int { max(0, maxNgramSize - 1) }
    public var totalHeads: Int { headVocabSizes.count }

    public init(
        maxNgramSize: Int = 3,
        nHeadPerNgram: Int = 8,
        headVocabSizes: [Int],
        padTokenId: Int32 = 0,
        seed: UInt64 = 0
    ) {
        let clampedOrder = max(2, maxNgramSize)
        let clampedHeads = max(1, nHeadPerNgram)
        let expectedHeads = (clampedOrder - 1) * clampedHeads
        let resolved = Self.resolveHeadVocabSizes(
            provided: headVocabSizes,
            totalHeads: expectedHeads,
            layerZeroBasedIndex: 0
        )
        let (offsets, total) = Self.computeLookupOffsets(headVocabSizes: resolved)
        self.maxNgramSize = clampedOrder
        self.nHeadPerNgram = clampedHeads
        self.headVocabSizes = resolved
        self.lookupOffsets = offsets
        self.totalRows = total
        self.padTokenId = padTokenId
        self.seed = seed
    }

    public init(
        engram: HYV4FlashEngramConfig,
        layerZeroBasedIndex: Int,
        padTokenId: Int32? = nil,
        seed: UInt64? = nil
    ) {
        let clampedOrder = max(2, engram.maxNgramSize)
        let clampedHeads = max(1, engram.nHeadPerNgram)
        let expectedHeads = (clampedOrder - 1) * clampedHeads
        let resolved = Self.resolveHeadVocabSizes(
            provided: engram.widths(forZeroBasedLayer: layerZeroBasedIndex),
            totalHeads: expectedHeads,
            layerZeroBasedIndex: layerZeroBasedIndex
        )
        self.init(
            maxNgramSize: clampedOrder,
            nHeadPerNgram: clampedHeads,
            headVocabSizes: resolved,
            padTokenId: padTokenId ?? engram.padTokenID,
            seed: seed ?? engram.seed
        )
        configure(layer: layerZeroBasedIndex, vocabularySize: engram.lookupTableSize)
    }

    mutating func configure(layer: Int, vocabularySize: Int) {
        layerIndex = layer
        self.vocabularySize = vocabularySize
        multipliers = Self.layerMultipliers(
            maxNgramSize: maxNgramSize, layerZeroBasedIndex: layer, seed: seed, vocabularySize: vocabularySize
        )
    }

    public func computeFlatIndices(tokenIds: [Int32], layerZeroBasedIndex: Int) -> [Int32] {
        computeFlatIndices(
            tokenIds: tokenIds,
            layerZeroBasedIndex: layerZeroBasedIndex,
            padTokenId: padTokenId
        )
    }

    package func computeFlatIndices(
        tokenIds: [Int32],
        layerZeroBasedIndex: Int,
        padTokenId effectivePad: Int32
    ) -> [Int32] {
        guard !tokenIds.isEmpty, totalHeads > 0, ngramOrderCount > 0 else { return [] }
        let multipliers = layerZeroBasedIndex == layerIndex ? self.multipliers : Self.layerMultipliers(
            maxNgramSize: maxNgramSize, layerZeroBasedIndex: layerZeroBasedIndex, seed: seed, vocabularySize: vocabularySize
        )
        var result: [Int32] = []
        result.reserveCapacity(tokenIds.count * totalHeads)
        for position in 0 ..< tokenIds.count {
            var runningMix = UInt64(bitPattern: Int64(tokenIds[position])) &* multipliers[0]
            for order in 2 ... maxNgramSize {
                let offset = order - 1
                let prevToken = position >= offset ? tokenIds[position - offset] : effectivePad
                runningMix ^= UInt64(bitPattern: Int64(prevToken)) &* multipliers[offset]
                let headBase = (order - 2) * nHeadPerNgram
                for head in 0 ..< nHeadPerNgram {
                    let globalHead = headBase + head
                    let modulus = UInt64(headVocabSizes[globalHead])
                    let localRow = Int(runningMix % modulus)
                    result.append(Int32(lookupOffsets[globalHead] + localRow))
                }
            }
        }
        return result
    }
}

extension HYV4FlashEngramHashSpec {
    public static func layerMultipliers(
        maxNgramSize: Int,
        layerZeroBasedIndex: Int,
        seed: UInt64 = 0,
        vocabularySize: Int = 120_818
    ) -> [UInt64] {
        var stream = HYV4FlashEngramSequence(seed: seed, layerZeroBasedIndex: layerZeroBasedIndex)
        return (0 ..< max(0, maxNgramSize)).map { _ in stream.oddMultiplier(vocabularySize: vocabularySize) }
    }

    public static func isPrime(_ value: Int) -> Bool {
        if value < 2 { return false }
        if value % 2 == 0 { return value == 2 }
        var divisor = 3
        while divisor <= value / divisor {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    public static func nextPrime(atOrAbove start: Int) -> Int {
        var candidate = max(2, start)
        if candidate > 2 && candidate % 2 == 0 {
            candidate += 1
        }
        while !isPrime(candidate) {
            candidate += candidate == 2 ? 1 : 2
        }
        return candidate
    }

    public static func defaultHeadVocabSizes(
        totalHeads: Int,
        layerZeroBasedIndex: Int,
        baseSize: Int = defaultPrimeBase
    ) -> [Int] {
        guard totalHeads > 0 else { return [] }
        let skipCount = max(0, layerZeroBasedIndex) * totalHeads
        var current = max(2, baseSize)
        for _ in 0 ..< skipCount {
            current = nextPrime(atOrAbove: current) + 1
        }
        var sizes: [Int] = []
        sizes.reserveCapacity(totalHeads)
        for _ in 0 ..< totalHeads {
            let prime = nextPrime(atOrAbove: current)
            sizes.append(prime)
            current = prime + 1
        }
        return sizes
    }

    public static func resolveHeadVocabSizes(
        provided: [Int],
        totalHeads: Int,
        layerZeroBasedIndex: Int
    ) -> [Int] {
        guard totalHeads > 0 else { return [] }
        if provided.count == totalHeads {
            return provided.map { max(1, $0) }
        }
        if provided.isEmpty {
            return defaultHeadVocabSizes(totalHeads: totalHeads, layerZeroBasedIndex: layerZeroBasedIndex)
        }
        var sizes = provided.prefix(totalHeads).map { max(1, $0) }
        var candidate = max(2, (sizes.last ?? defaultPrimeBase) + 1)
        while sizes.count < totalHeads {
            let prime = nextPrime(atOrAbove: candidate)
            sizes.append(prime)
            candidate = prime + 1
        }
        return sizes
    }

    public static func computeLookupOffsets(headVocabSizes: [Int]) -> (offsets: [Int], totalRows: Int) {
        var offsets: [Int] = []
        offsets.reserveCapacity(headVocabSizes.count)
        var running = 0
        for size in headVocabSizes {
            offsets.append(running)
            running += size
        }
        return (offsets, running)
    }
}

package final class HYV4FlashEngramLayer: Module {
    @ModuleInfo(key: "multi_head_embedding") package var multiHeadEmbedding: Embedding?
    @ModuleInfo(key: "lookup_per_head_norms") package var lookupPerHeadNorms: [RMSNorm]
    @ModuleInfo(key: "key_projs") package var keyProjs: [Linear]
    @ModuleInfo(key: "norm_key") package var normKey: [RMSNorm]
    @ModuleInfo(key: "norm_query") package var normQuery: [RMSNorm]
    @ModuleInfo(key: "value_proj") package var valueProj: Linear
    @ParameterInfo(key: "unified_pre_gamma") package var unifiedPreGamma: MLXArray
    @ParameterInfo(key: "unified_per_hc_scales") package var unifiedPerHCScales: MLXArray
    @ParameterInfo(key: "lookup_table") package var lookupTable: MLXArray?

    package var rowStore: NGramRowStore?
    package let hiddenSize: Int
    package let hcMult: Int
    package let headDim: Int
    package let engramDim: Int
    package let layerZeroBasedIndex: Int
    package let rmsNormEps: Float
    package private(set) var hashSpec: HYV4FlashEngramHashSpec

    package init(
        hiddenSize: Int,
        engram: HYV4FlashEngramConfig,
        layerZeroBasedIndex: Int,
        rmsNormEps: Float = 1e-5,
        rowStore: NGramRowStore? = nil
    ) {
        let resolvedHidden = max(1, hiddenSize)
        let resolvedHCMult = max(1, engram.hcMult)
        let spec = HYV4FlashEngramHashSpec(engram: engram, layerZeroBasedIndex: layerZeroBasedIndex)
        let resolvedHeadDim = max(1, engram.nEmbedPerNgram / max(1, spec.nHeadPerNgram))
        let resolvedEngramDim = spec.totalHeads * resolvedHeadDim
        self.hiddenSize = resolvedHidden
        self.hcMult = resolvedHCMult
        self.headDim = resolvedHeadDim
        self.engramDim = resolvedEngramDim
        self.layerZeroBasedIndex = layerZeroBasedIndex
        self.rmsNormEps = rmsNormEps
        self.hashSpec = spec
        self.rowStore = rowStore
        if rowStore == nil {
            self._multiHeadEmbedding.wrappedValue = Embedding(
                embeddingCount: spec.totalRows,
                dimensions: resolvedHeadDim
            )
        } else {
            self._multiHeadEmbedding.wrappedValue = nil
        }
        self._lookupPerHeadNorms.wrappedValue = (0 ..< spec.totalHeads).map { _ in
            RMSNorm(dimensions: resolvedHeadDim, eps: rmsNormEps)
        }
        self._keyProjs.wrappedValue = (0 ..< resolvedHCMult).map { _ in
            Linear(resolvedEngramDim, resolvedHidden, bias: true)
        }
        self._normKey.wrappedValue = (0 ..< resolvedHCMult).map { _ in
            RMSNorm(dimensions: resolvedHidden, eps: rmsNormEps)
        }
        self._normQuery.wrappedValue = (0 ..< resolvedHCMult).map { _ in
            RMSNorm(dimensions: resolvedHidden, eps: rmsNormEps)
        }
        self._valueProj.wrappedValue = Linear(resolvedEngramDim, resolvedHidden, bias: true)
        self._unifiedPreGamma.wrappedValue = MLXArray.ones([resolvedHidden], dtype: .float32)
        self._unifiedPerHCScales.wrappedValue = MLXArray.zeros([resolvedHCMult, resolvedHidden], dtype: .float32)
        super.init()
    }

    package func attachRowStore(_ store: NGramRowStore, dropResidentEmbedding: Bool = true) {
        rowStore = store
        if dropResidentEmbedding, multiHeadEmbedding != nil {
            update(modules: ModuleChildren(values: ["multi_head_embedding": .none]))
            invalidateCompiledTraces()
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        var updatedSpec = hashSpec
        if let table = parameters[unwrapping: "lookup_table"] {
            guard table.ndim == 1, table.dtype == .int32, Int(hashSpec.padTokenId) < table.dim(0),
                  hashSpec.padTokenId >= 0, table.min().item(Int32.self) >= 0 else {
                throw BasaltError.modelConfigurationInvalid(path: "lookup_table", reason: "Invalid Engram token map")
            }
            updatedSpec.configure(layer: layerZeroBasedIndex, vocabularySize: Int(table.max().item(Int32.self)) + 1)
            if lookupTable == nil || (!verify.contains(.shapeMismatch) && lookupTable?.shape != table.shape) {
                try resetParameterSlot(key: "lookup_table", shape: table.shape, dtype: table.dtype)
            }
        }
        if let scales = parameters[unwrapping: "unified_per_hc_scales"],
           scales.shape == [hcMult] || scales.shape == [hcMult, hiddenSize],
           unifiedPerHCScales.shape != scales.shape {
            try resetParameterSlot(key: "unified_per_hc_scales", shape: scales.shape, dtype: scales.dtype)
        }
        try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        hashSpec = updatedSpec
        return self
    }

    private func resetParameterSlot(key: String, shape: [Int], dtype: DType) throws {
        try updateModule(key: key, MLXArray.zeros(shape, dtype: dtype))
        _ = update(modules: ModuleChildren())
        invalidateCompiledTraces()
    }

    package func callAsFunction(
        tokenIds: MLXArray,
        streams: MLXArray,
        cache: (any KVCache)? = nil
    ) -> MLXArray {
        let normalizedIds = (tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds).asType(.int32)
        let batch = normalizedIds.dim(0)
        let seqLen = normalizedIds.dim(1)
        guard batch > 0, seqLen > 0, hashSpec.totalHeads > 0 else { return streams }
        guard let fetched = lookupRows(
            normalizedIds: normalizedIds,
            batch: batch,
            seqLen: seqLen,
            engramCache: cache as? HYV4FlashEngramKVCache
        ) else {
            return streams
        }
        let outDType = streams.dtype
        let embeddings = normalizePerHead(fetched, outputDType: outDType)
        let stackedGates = computeStreamGates(embeddings: embeddings, streams: streams)
        let valueRaw = valueProj(embeddings).asType(.float32)
        let valueNormed = MLXFast.rmsNorm(valueRaw, weight: MLXArray.mlxNone, eps: rmsNormEps)
        let mainSignal = valueNormed * unifiedPreGamma.asType(.float32)
        let expandedSignal = mainSignal.expandedDimensions(axis: 2)
        let branchScales = resolvedBranchScales()
        let delta = stackedGates * expandedSignal + branchScales * expandedSignal
        let isPadding = (normalizedIds .== hashSpec.padTokenId).reshaped(batch, seqLen, 1, 1)
        return MLX.where(isPadding, streams, (streams.asType(.float32) + delta).asType(outDType))
    }
}

extension HYV4FlashEngramLayer {
    private func lookupRows(
        normalizedIds: MLXArray,
        batch: Int,
        seqLen: Int,
        engramCache: HYV4FlashEngramKVCache?
    ) -> MLXArray? {
        let (mappedIds, padArray) = remapTokensIfNeeded(normalizedIds)
        if let padArray {
            eval(mappedIds, padArray)
        } else {
            eval(mappedIds)
        }
        let effectivePad = padArray?.item(Int32.self) ?? hashSpec.padTokenId
        let hostTokens = mappedIds.asArray(Int32.self)
        let prefixCap = max(0, hashSpec.maxNgramSize - 1)
        var flatIndices: [Int32] = []
        flatIndices.reserveCapacity(batch * seqLen * hashSpec.totalHeads)
        var appendedRows: [[Int32]] = []
        appendedRows.reserveCapacity(batch)
        for row in 0 ..< batch {
            let start = row * seqLen
            let slice = Array(hostTokens[start ..< (start + seqLen)])
            appendedRows.append(slice)
            let prev = engramCache?.previousSuffix(row: row, maxCount: prefixCap) ?? []
            if prev.isEmpty {
                flatIndices.append(contentsOf: hashSpec.computeFlatIndices(
                    tokenIds: slice,
                    layerZeroBasedIndex: layerZeroBasedIndex,
                    padTokenId: effectivePad
                ))
            } else {
                let allIndices = hashSpec.computeFlatIndices(
                    tokenIds: prev + slice,
                    layerZeroBasedIndex: layerZeroBasedIndex,
                    padTokenId: effectivePad
                )
                flatIndices.append(contentsOf: allIndices.dropFirst(prev.count * hashSpec.totalHeads))
            }
        }
        engramCache?.appendTokens(appendedRows)
        let gathered = fetchFlatRows(flatIndices)
        return gathered?.reshaped(batch, seqLen, hashSpec.totalHeads, headDim)
    }

    private func remapTokensIfNeeded(_ ids: MLXArray) -> (ids: MLXArray, padArray: MLXArray?) {
        guard let table = lookupTable, table.ndim == 1, table.dim(0) > 0 else {
            return (ids, nil)
        }
        let tableSize = table.dim(0)
        let clamped = clip(ids, min: Int32(0), max: Int32(tableSize - 1))
        let mapped = table.take(clamped, axis: 0).asType(.int32)
        let inRange = (ids .>= Int32(0)) & (ids .< Int32(tableSize))
        let padIndex = min(max(0, Int(hashSpec.padTokenId)), tableSize - 1)
        let padValue = table[padIndex].asType(.int32)
        return (MLX.where(inRange, mapped, padValue), padValue)
    }

    private func fetchFlatRows(_ flatIndices: [Int32]) -> MLXArray? {
        if let rowStore {
            do {
                return try rowStore.lookup(flatIndices.map(Int.init))
            } catch {
                guard let multiHeadEmbedding else {
                    preconditionFailure("HYV4FlashEngramLayer: rowStore lookup failed with no resident embedding: \(error)")
                }
                BasaltLogger(module: "HYV4FlashEngram").warn("Falling back to resident embedding after rowStore error: \(error)")
                return multiHeadEmbedding(MLXArray(flatIndices))
            }
        }
        guard let multiHeadEmbedding else { return nil }
        return multiHeadEmbedding(MLXArray(flatIndices))
    }

    private func normalizePerHead(_ fetched: MLXArray, outputDType: DType) -> MLXArray {
        var normedHeads: [MLXArray] = []
        normedHeads.reserveCapacity(hashSpec.totalHeads)
        for head in 0 ..< hashSpec.totalHeads {
            let slice = fetched[0..., 0..., head, 0...]
            let norm = lookupPerHeadNorms[head]
            let normed = MLXFast.rmsNorm(
                slice.asType(.float32),
                weight: norm.weight.asType(.float32),
                eps: norm.eps
            ).asType(outputDType)
            normedHeads.append(normed)
        }
        return concatenated(normedHeads, axis: -1)
    }

    private func computeStreamGates(embeddings: MLXArray, streams: MLXArray) -> MLXArray {
        let invSqrtHidden = Float(1.0 / Double(hiddenSize).squareRoot())
        var gates: [MLXArray] = []
        gates.reserveCapacity(hcMult)
        for hc in 0 ..< hcMult {
            let key = MLXFast.rmsNorm(
                keyProjs[hc](embeddings).asType(.float32),
                weight: normKey[hc].weight.asType(.float32),
                eps: normKey[hc].eps
            )
            let query = MLXFast.rmsNorm(
                streams[0..., 0..., hc, 0...].asType(.float32),
                weight: normQuery[hc].weight.asType(.float32),
                eps: normQuery[hc].eps
            )
            let dot = (key * query).sum(axis: -1, keepDims: true) * invSqrtHidden
            let signed = sqrt(maximum(abs(dot), Float(1e-6))) * sign(dot)
            gates.append(sigmoid(signed))
        }
        return stacked(gates, axis: 2)
    }

    private func resolvedBranchScales() -> MLXArray {
        let scales = unifiedPerHCScales.asType(.float32)
        if scales.ndim == 2 {
            return scales.reshaped(1, 1, hcMult, hiddenSize)
        }
        if scales.ndim == 1 {
            return scales.reshaped(1, 1, hcMult, 1)
        }
        return scales
    }
}
