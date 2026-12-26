import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct FLUNGBlockModulation {
    let shift1: MLXArray
    let onePlusScale1: MLXArray
    let gate1: MLXArray
    let shift2: MLXArray
    let onePlusScale2: MLXArray
    let gate2: MLXArray

    static func live(block: FLUNGBlock, tCond: MLXArray) -> FLUNGBlockModulation {
        let (shift1, scale1, gate1) = block.mod1(tCond)
        let (shift2, scale2, gate2) = block.mod2(tCond)
        return FLUNGBlockModulation(
            shift1: shift1,
            onePlusScale1: MLXArray(Float(1), dtype: scale1.dtype) + scale1,
            gate1: gate1,
            shift2: shift2,
            onePlusScale2: MLXArray(Float(1), dtype: scale2.dtype) + scale2,
            gate2: gate2
        )
    }
}

struct FLUNGModulationKey: Hashable {
    let tBits: UInt32
    let tRefBits: UInt32?
    let dtype: DType

    init(timestep: Float, tRef: Float?, dtype: DType) {
        self.tBits = timestep == 0 ? Float(0).bitPattern : timestep.bitPattern
        self.tRefBits = tRef.map { $0 == 0 ? Float(0).bitPattern : $0.bitPattern }
        self.dtype = dtype
    }
}

let flungCompiledScaleShift: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    normed, onePlusScale, shift in
    normed * onePlusScale + shift
}

let flungCompiledGatedResidual: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    x, gate, delta in
    x + gate * delta
}

final class FLUNGModulationCache: CompiledTraceInvalidating {
    private var entries: [FLUNGModulationKey: [FLUNGBlockModulation]] = [:]
    private var embeddingRowScales: MLXArray?

    func invalidate() {
        entries.removeAll(keepingCapacity: false)
        embeddingRowScales = nil
    }

    func lookup(timestep: Float, tRef: Float?, dtype: DType) -> [FLUNGBlockModulation]? {
        let resolvedRef = timestep != 0.0 ? tRef : nil
        return entries[FLUNGModulationKey(timestep: timestep, tRef: resolvedRef, dtype: dtype)]
    }

    func precompute(model: FLUNGModel, pairs: [(Float, Float?)], dtype: DType) {
        guard !model.training else { return }
        var missing: [(FLUNGModulationKey, Float, Float?)] = []
        var seen: Set<FLUNGModulationKey> = []
        for (timestep, rawRef) in pairs {
            let resolvedRef = timestep != 0.0 ? rawRef : nil
            let key = FLUNGModulationKey(timestep: timestep, tRef: resolvedRef, dtype: dtype)
            if entries[key] == nil, seen.insert(key).inserted {
                missing.append((key, timestep, resolvedRef))
            }
        }
        guard !missing.isEmpty else { return }

        let condRows = missing.map { (_, timestep, tRef) in
            model.computeTimeConditioning(timestep: timestep, tRef: tRef, dtype: dtype).squeezed(axis: 0)
        }
        let condMatrix = silu(concatenated(condRows, axis: 0))
        eval(condMatrix)

        let blockCount = model.blocks.count
        var perKey: [[FLUNGBlockModulation]] = Array(
            repeating: [],
            count: missing.count
        )
        for idx in 0 ..< missing.count {
            perKey[idx].reserveCapacity(blockCount)
        }

        for block in model.blocks {
            let m1 = block.mod1.lin(condMatrix)
            let m2 = block.mod2.lin(condMatrix)
            let p1 = m1.split(parts: 3, axis: -1)
            let p2 = m2.split(parts: 3, axis: -1)
            let one1 = MLXArray(Float(1), dtype: p1[1].dtype)
            let one2 = MLXArray(Float(1), dtype: p2[1].dtype)
            let s1 = one1 + p1[1]
            let s2 = one2 + p2[1]
            eval(p1[0], s1, p1[2], p2[0], s2, p2[2])
            for stepIdx in 0 ..< missing.count {
                let slice = stepIdx ..< (stepIdx + 1)
                perKey[stepIdx].append(
                    FLUNGBlockModulation(
                        shift1: p1[0][slice, 0...].expandedDimensions(axis: 0),
                        onePlusScale1: s1[slice, 0...].expandedDimensions(axis: 0),
                        gate1: p1[2][slice, 0...].expandedDimensions(axis: 0),
                        shift2: p2[0][slice, 0...].expandedDimensions(axis: 0),
                        onePlusScale2: s2[slice, 0...].expandedDimensions(axis: 0),
                        gate2: p2[2][slice, 0...].expandedDimensions(axis: 0)
                    )
                )
            }
        }

        for (stepIdx, item) in missing.enumerated() {
            entries[item.0] = perKey[stepIdx]
        }
    }

    func cachedEmbeddingRowScales(for model: FLUNGModel) -> MLXArray? {
        if let embeddingRowScales { return embeddingRowScales }
        guard let built = model.computeEmbeddingRowScales() else { return nil }
        eval(built)
        embeddingRowScales = built
        return built
    }
}

extension FLUNGModel {
    func prepareFlowSchedule(dtype: DType) {
        let profile = configuration.samplingProfile
        let steps = FLUNGFlowTokenIterator.effectiveFlowSteps(for: configuration)
        let ts = FLUNGFlowTokenIterator.descentGrid(steps: steps, tMin: profile.tMin)
        var pairs: [(Float, Float?)] = [(Float(0.0), nil)]
        pairs.reserveCapacity(ts.count)
        for idx in 0 ..< (ts.count - 1) {
            let tStart = ts[idx]
            let tNext = ts[idx + 1]
            let effectiveT: Float
            if tStart > profile.epsMin {
                let a = Swift.min(Float(1), Swift.max(Float(0), Float(1) - profile.sdeGamma * Swift.max(Float(0), tStart - tNext)))
                effectiveT = Float(1) - a * (Float(1) - tStart)
            } else {
                effectiveT = tStart
            }
            pairs.append((effectiveT, tNext))
        }
        fastDecodeCache.precompute(model: self, pairs: pairs, dtype: dtype)
    }

    func computeEmbeddingRowScales() -> MLXArray? {
        guard configuration.repMode == "embedding", let embedTable else { return nil }
        let vocabSize = embedTable.weight.dim(0)
        guard vocabSize > 0 else { return MLXArray.zeros([0], dtype: .float32) }
        let chunkSize = 4096
        let embedScale = MLXArray(configuration.embedScale, dtype: .float32)
        let eps = MLXArray(Float(1e-12), dtype: .float32)
        var chunks: [MLXArray] = []
        chunks.reserveCapacity((vocabSize + chunkSize - 1) / chunkSize)
        var start = 0
        while start < vocabSize {
            let end = Swift.min(vocabSize, start + chunkSize)
            let chunkScale: MLXArray = autoreleasepool {
                let rows = Self.dequantizedEmbeddingSlice(embedTable, range: start ..< end)
                let norm = maximum(sqrt(sum(rows * rows, axis: -1)), eps)
                let scales = embedScale / norm
                eval(scales)
                return scales
            }
            chunks.append(chunkScale)
            start = end
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    private static func dequantizedEmbeddingSlice(_ embedding: Embedding, range: Range<Int>) -> MLXArray {
        if let q = embedding as? QuantizedEmbedding {
            let spec = BaseConfiguration.Quantization(groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            if let gs = q.globalScale, UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: q.weight.dim(0)) {
                let count = range.count
                let deq = dequantized(
                    q.weight[range],
                    scales: q.scales[range],
                    biases: q.biases.map { $0[range] },
                    groupSize: q.groupSize,
                    bits: q.bits,
                    mode: q.mode,
                    dtype: .float32
                )
                let factor = (gs[range].reshaped([count]).asType(.float32) / Float(448 * 6)).reshaped([count, 1])
                return deq * factor
            }
            return UniversalSourceReader.dequantizeWithGlobalScale(
                q.weight[range],
                scales: q.scales[range],
                biases: q.biases.map { $0[range] },
                globalScale: q.globalScale,
                quantization: spec,
                dtype: .float32
            )
        }
        return embedding.weight[range].asType(.float32)
    }

    package func expectedStateFromProbabilities(_ filtered: MLXArray) -> MLXArray {
        guard configuration.repMode == "embedding",
              let embedTable,
              let rowScales = fastDecodeCache.cachedEmbeddingRowScales(for: self)
        else {
            return filtered.asType(.float32)
        }
        let scaled = filtered.asType(.float32) * rowScales
        if let q = embedTable as? QuantizedEmbedding {
            if q.globalScale != nil {
                return Self.chunkedGlobalScaleProjection(scaled: scaled, embedding: q)
            }
            let inputDType: DType = q.mode == .affine ? q.scales.dtype : .float32
            return MLX.quantizedMM(
                scaled.asType(inputDType),
                q.weight,
                scales: q.scales,
                biases: q.biases,
                transpose: false,
                groupSize: q.groupSize,
                bits: q.bits,
                mode: q.mode
            ).asType(.float32)
        }
        let weight = embedTable.weight
        let weightDType: DType = weight.dtype == .bfloat16 ? .bfloat16 : .float32
        return matmul(scaled.asType(weightDType), weight.asType(weightDType)).asType(.float32)
    }

    private static func chunkedGlobalScaleProjection(
        scaled: MLXArray,
        embedding: QuantizedEmbedding
    ) -> MLXArray {
        let vocabSize = embedding.weight.dim(0)
        guard vocabSize > 0 else {
            return MLXArray.zeros(Array(scaled.shape.dropLast()) + [embedding.shape.1], dtype: .float32)
        }
        let chunkSize = 4096
        var acc: MLXArray?
        var start = 0
        while start < vocabSize {
            let end = Swift.min(vocabSize, start + chunkSize)
            let part: MLXArray = autoreleasepool {
                let rows = dequantizedEmbeddingSlice(embedding, range: start ..< end)
                let slice = scaled[.ellipsis, start ..< end]
                let partial = matmul(slice, rows).asType(.float32)
                eval(partial)
                return partial
            }
            if let existing = acc {
                let summed = existing + part
                eval(summed)
                acc = summed
            } else {
                acc = part
            }
            start = end
        }
        return acc ?? MLXArray.zeros(Array(scaled.shape.dropLast()) + [embedding.shape.1], dtype: .float32)
    }

    func predictBlockFlow(
        states: MLXArray,
        condition: FLUNGForwardCondition,
        cache: [any KVCache]?,
        positionOffset: Int?,
        computeFlowResidual: Bool
    ) -> (logits: MLXArray, flowResidual: MLXArray?) {
        let hidden = forwardHidden(
            states: states, condition: condition,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: false, positionOffset: positionOffset
        )
        return (projectLogits(hidden), computeFlowResidual ? flowVelocityHead?(hidden) : nil)
    }
}

extension FLUNGModel: FLUNGBlockFlowPredictor {
    public var blockSize: Int { configuration.blockSize }

    public func newFlowCache() throws -> [any KVCache] {
        try newCache(parameters: nil)
    }

    public static func makeBlockBidirectionalMask(
        promptLength: Int,
        blockSize: Int,
        totalLength: Int
    ) -> MLXArray {
        guard totalLength > 0 else { return MLXArray.zeros([0, 0], type: Bool.self) }
        let clampedPrompt = min(max(0, promptLength), totalLength)
        let safeBlock = max(1, blockSize)
        var limits = [Int32](repeating: 0, count: totalLength)
        for row in 0 ..< totalLength {
            if row < clampedPrompt {
                limits[row] = Int32(row + 1)
            } else {
                let blockIdx = (row - clampedPrompt) / safeBlock
                limits[row] = Int32(min(totalLength, clampedPrompt + (blockIdx + 1) * safeBlock))
            }
        }
        let cols = MLXArray(Int32(0) ..< Int32(totalLength))[.newAxis, 0...]
        let rowLimits = MLXArray(limits)[0..., .newAxis]
        return cols .< rowLimits
    }

    public func prefillPrefix(tokens: MLXArray, cache: [any KVCache]) {
        prefillAlignedPrefix(tokens: tokens, cache: cache, positionOffset: nil)
    }

    public func prefillAlignedPrefix(tokens: MLXArray, cache: [any KVCache], positionOffset: Int?) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: 0.0, selfCond: configuration.selfConditioning ? clean : nil)
        _ = forwardHidden(
            states: clean, condition: cond, mask: nil, cache: cache, commitToCache: true, positionOffset: positionOffset)
        if !cache.isEmpty { eval(cache) }
    }

    public func commitBlock(tokens: MLXArray, cache: [any KVCache]) {
        commitAlignedBlock(tokens: tokens, cache: cache, positionOffset: nil)
    }

    public func commitAlignedBlock(tokens: MLXArray, cache: [any KVCache], positionOffset: Int?) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: 0.0, selfCond: configuration.selfConditioning ? clean : nil)
        _ = forwardHidden(
            states: clean, condition: cond,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: true, positionOffset: positionOffset
        )
        if !cache.isEmpty { eval(cache) }
    }

    public func predictBlockLogits(
        probabilities: MLXArray,
        timestep: Float,
        cache: [any KVCache]?
    ) -> MLXArray {
        let probs = probabilities.ndim == 2 ? probabilities.expandedDimensions(axis: 0) : probabilities
        let hidden = forwardHidden(
            states: softEmbed(probs), condition: FLUNGForwardCondition(timestep: timestep),
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: false
        )
        return projectLogits(hidden)
    }

    public func predictBlockFlow(
        states: MLXArray,
        timestep: Float,
        tRef: Float? = nil,
        selfCond: MLXArray? = nil,
        cache: [any KVCache]?,
        positionOffset: Int? = nil
    ) -> (logits: MLXArray, flowResidual: MLXArray?) {
        predictBlockFlow(
            states: states,
            condition: FLUNGForwardCondition(timestep: timestep, tRef: tRef, selfCond: selfCond),
            cache: cache,
            positionOffset: positionOffset,
            computeFlowResidual: true
        )
    }

    public func forwardFullSequence(
        tokens: MLXArray,
        promptLength: Int,
        timestep: Float = 0.0,
        blockSize: Int? = nil
    ) -> MLXArray {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let maskArray = Self.makeBlockBidirectionalMask(
            promptLength: promptLength,
            blockSize: blockSize ?? configuration.blockSize,
            totalLength: batch.dim(1)
        )
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: timestep, selfCond: configuration.selfConditioning ? clean : nil)
        let hidden = forwardHidden(
            states: clean, condition: cond,
            mask: .array(maskArray), cache: nil, commitToCache: false
        )
        return projectLogits(hidden)
    }
}
