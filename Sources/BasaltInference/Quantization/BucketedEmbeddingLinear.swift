import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class BucketedEmbeddingSlot: Module {
    @ParameterInfo(key: "weight") package var weight: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray?
    @ParameterInfo(key: "biases") package var biases: MLXArray?

    package let width: BucketedEmbeddingWidth
    package let groupSize: Int
    package let rowCount: Int
    let rhtBuffers: FusedKroneckerRHT.Buffers?

    init(
        rows: MLXArray,
        width: BucketedEmbeddingWidth,
        groupSize: Int,
        rhtBuffers: FusedKroneckerRHT.Buffers?
    ) {
        self.width = width
        self.groupSize = groupSize
        self.rowCount = rows.dim(0)
        self.rhtBuffers = rhtBuffers
        if width.isDense {
            self._weight.wrappedValue = rows.asType(.float16)
            self._scales.wrappedValue = nil
            self._biases.wrappedValue = nil
        } else {
            let rotated = rhtBuffers.map {
                FusedKroneckerRHT.forward(rows, buffers: $0, outputDType: .float32)
            } ?? rows.asType(.float32)
            let q = MLX.quantized(rotated.asType(.float16), groupSize: groupSize, bits: width.rawValue, mode: .affine)
            self._weight.wrappedValue = q.wq
            self._scales.wrappedValue = q.scales
            self._biases.wrappedValue = q.biases
        }
        super.init()
        freeze()
        train(false)
    }
}

extension BucketedEmbeddingSlot {
    func decodeRows(_ localIndices: MLXArray) -> MLXArray {
        if width.isDense {
            return weight.take(localIndices, axis: 0).asType(.float32)
        }
        let wSlice = weight.take(localIndices, axis: 0)
        let sSlice = scales!.take(localIndices, axis: 0)
        let bSlice = biases?.take(localIndices, axis: 0)
        let deq = MLX.dequantized(
            wSlice, scales: sSlice, biases: bSlice,
            groupSize: groupSize, bits: width.rawValue, mode: .affine, dtype: .float32)
        return rhtBuffers.map { FusedKroneckerRHT.inverse(deq, buffers: $0, outputDType: .float32) } ?? deq
    }

    func project(_ x2d: MLXArray) -> MLXArray {
        if width.isDense {
            let aligned = x2d.dtype == weight.dtype ? x2d : x2d.asType(weight.dtype)
            return matmul(aligned, weight.T).asType(.float32)
        }
        let xRot = rhtBuffers.map {
            FusedKroneckerRHT.forward(x2d, buffers: $0, outputDType: .float32)
        } ?? x2d.asType(.float32)
        let scaleType = scales!.dtype
        let aligned = scaleType.isFloatingPoint && xRot.dtype != scaleType ? xRot.asType(scaleType) : xRot
        return quantizedMM(
            aligned, weight, scales: scales!, biases: biases,
            transpose: true, groupSize: groupSize, bits: width.rawValue, mode: .affine
        ).asType(.float32)
    }

    func storedBytes() -> Int64 {
        Int64(weight.nbytes) + Int64(scales?.nbytes ?? 0) + Int64(biases?.nbytes ?? 0)
    }
}

public final class BucketedEmbeddingLinear: Embedding {
    @ModuleInfo(key: "buckets") var bucketSlots: [BucketedEmbeddingSlot]

    public let plan: BucketedEmbeddingPlan
    public let outputDType: DType
    public let resolvedGroupSize: Int
    let tokenToBucketArray: MLXArray
    let tokenToLocalRowArray: MLXArray
    let inverseOrderArray: MLXArray

    public override var shape: (Int, Int) {
        (plan.vocabSize, plan.hiddenSize)
    }

    public init(weight: MLXArray, plan: BucketedEmbeddingPlan, outputDType: DType? = nil) throws(BasaltError) {
        try plan.validate()
        guard weight.ndim == 2, weight.dim(0) == plan.vocabSize, weight.dim(1) == plan.hiddenSize else {
            throw .invalidRequestStructure(details: "bucketed embedding: weight shape mismatch")
        }
        let resolvedOut = outputDType ?? (weight.dtype == .float64 ? .float32 : weight.dtype)
        let groupSize = try Self.resolveGroupSize(plan: plan)
        let slots = try Self.buildSlots(weight: weight, plan: plan, groupSize: groupSize)
        var inv = [Int32](repeating: 0, count: plan.vocabSize)
        for (pos, tok) in plan.concatenatedTokenOrder.enumerated() {
            inv[Int(tok)] = Int32(pos)
        }
        self._bucketSlots.wrappedValue = slots
        self.plan = plan
        self.outputDType = resolvedOut
        self.resolvedGroupSize = groupSize
        self.tokenToBucketArray = MLXArray(plan.tokenToBucket)
        self.tokenToLocalRowArray = MLXArray(plan.tokenToLocalRow)
        self.inverseOrderArray = MLXArray(inv)
        super.init(weight: MLXArray.zeros([1, 1], dtype: resolvedOut))
        freeze()
        train(false)
        eval(self)
        eval(tokenToBucketArray, tokenToLocalRowArray, inverseOrderArray)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu, (x.dtype == .float64 || outputDType == .float64) {
            return Device.withDefaultDevice(.cpu) { callAsFunction(x) }
        }
        guard x.size > 0 else {
            return MLXArray.zeros(x.shape + [plan.hiddenSize], dtype: outputDType)
        }
        let flat = clip(x.flattened().asType(.int32), min: Int32(0), max: Int32(max(0, plan.vocabSize - 1)))
        let bucketIDs = tokenToBucketArray.take(flat, axis: 0)
        let localRows = tokenToLocalRowArray.take(flat, axis: 0)
        var acc = MLXArray.zeros([flat.size, plan.hiddenSize], dtype: .float32)
        for (idx, slot) in bucketSlots.enumerated() {
            let mask = (bucketIDs .== Int32(idx))
            let safeLocal = which(mask, localRows, Int32(0))
            let decoded = slot.decodeRows(safeLocal)
            acc = acc + which(expandedDimensions(mask, axis: -1), decoded, Float(0))
        }
        return acc.reshaped(x.shape + [plan.hiddenSize]).asType(outputDType)
    }

    public override func asLinear(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu, x.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) { asLinear(x) }
        }
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [plan.vocabSize]
        guard x.ndim >= 1, x.size > 0, x.dim(-1) == plan.hiddenSize else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        let rows = x.size / plan.hiddenSize
        let x2d = x.reshaped(rows, plan.hiddenSize)
        let parts = bucketSlots.map { $0.project(x2d) }
        let concat = parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
        return concat.take(inverseOrderArray, axis: -1).reshaped(outShape).asType(x.dtype)
    }
}

extension BucketedEmbeddingLinear {
    public convenience init(embedding: Embedding, plan: BucketedEmbeddingPlan) throws(BasaltError) {
        let denseWeight: MLXArray
        if let qEmb = embedding as? QuantizedEmbedding {
            denseWeight = dequantized(
                qEmb.weight, scales: qEmb.scales, biases: qEmb.biases,
                groupSize: qEmb.groupSize, bits: qEmb.bits, mode: qEmb.mode, dtype: .float32)
        } else {
            denseWeight = embedding.weight
        }
        try self.init(weight: denseWeight, plan: plan, outputDType: denseWeight.dtype)
    }

    public func dequantizedFullWeight(dtype: DType = .float32) -> MLXArray {
        let parts = bucketSlots.map { slot in
            slot.decodeRows(MLXArray(0 ..< Int32(slot.rowCount)))
        }
        let stacked = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        return stacked.take(inverseOrderArray, axis: 0).asType(dtype)
    }

    public func estimatedStoredBytes() -> Int64 {
        bucketSlots.reduce(0) { $0 + $1.storedBytes() }
    }
}

extension BucketedEmbeddingLinear {
    private static func resolveGroupSize(plan: BucketedEmbeddingPlan) throws(BasaltError) -> Int {
        let hasQuantized = plan.buckets.contains { !$0.width.isDense }
        guard hasQuantized else { return plan.groupSize }
        if [32, 64, 128].contains(plan.groupSize), plan.hiddenSize.isMultiple(of: plan.groupSize) {
            return plan.groupSize
        }
        for candidate in [128, 64, 32] where plan.hiddenSize.isMultiple(of: candidate) {
            return candidate
        }
        throw .invalidRequestStructure(
            details: "bucketed embedding: hiddenSize \(plan.hiddenSize) must be a multiple of 32 for quantized buckets"
        )
    }

    private static func buildSlots(
        weight: MLXArray,
        plan: BucketedEmbeddingPlan,
        groupSize: Int
    ) throws(BasaltError) -> [BucketedEmbeddingSlot] {
        var slots: [BucketedEmbeddingSlot] = []
        slots.reserveCapacity(plan.buckets.count)
        for bucket in plan.buckets {
            let rowIndices = MLXArray(bucket.tokenIDs)
            let slice = weight.take(rowIndices, axis: 0)
            let buffers: FusedKroneckerRHT.Buffers?
            if !bucket.width.isDense, plan.useHiddenRHT {
                guard let spec = FusedKroneckerRHT.Spec(dimension: plan.hiddenSize, seed: bucket.rhtSeed) else {
                    throw .invalidRequestStructure(
                        details: "bucketed embedding: hiddenSize \(plan.hiddenSize) is unsupported by hidden-axis RHT"
                    )
                }
                buffers = FusedKroneckerRHT.Buffers(spec: spec)
            } else {
                buffers = nil
            }
            slots.append(BucketedEmbeddingSlot(
                rows: slice, width: bucket.width, groupSize: groupSize, rhtBuffers: buffers))
        }
        return slots
    }
}

public final class BucketedEmbeddingHeadLinear: Linear {
    @ModuleInfo(key: "bucketed") public var bucketed: BucketedEmbeddingLinear

    public override var shape: (Int, Int) {
        bucketed.shape
    }

    public init(bucketed: BucketedEmbeddingLinear, bias: MLXArray? = nil) {
        self._bucketed.wrappedValue = bucketed
        super.init(weight: MLXArray.zeros([1, 1], dtype: bucketed.outputDType), bias: bias)
        freeze()
        train(false)
        eval(self)
    }

    public convenience init(linear: Linear, plan: BucketedEmbeddingPlan) throws(BasaltError) {
        let denseWeight: MLXArray
        if let qLin = linear as? QuantizedLinear {
            denseWeight = dequantized(
                qLin.weight, scales: qLin.scales, biases: qLin.biases,
                groupSize: qLin.groupSize, bits: qLin.bits, mode: qLin.mode, dtype: .float32)
        } else {
            denseWeight = linear.weight
        }
        let emb = try BucketedEmbeddingLinear(weight: denseWeight, plan: plan, outputDType: denseWeight.dtype)
        self.init(bucketed: emb, bias: linear.bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = bucketed.asLinear(x)
        guard let bias else { return logits }
        return logits + bias.asType(logits.dtype)
    }
}

public enum BucketedEmbeddingCalibrator {
    public static func softmaxFisher(logits: MLXArray) -> [Double] {
        guard logits.ndim >= 1, logits.size > 0 else { return [] }
        let vocab = logits.dim(-1)
        let rows = logits.size / vocab
        let probs = softmax(logits.reshaped(rows, vocab).asType(.float32), axis: -1)
        let fisher = (probs * (1.0 - probs)).sum(axis: 0)
        eval(fisher)
        return fisher.asArray(Float.self).map { max(0.0, Double($0)) }
    }

    public static func collectStats(
        model: any LanguageModel,
        sequences: [[Int32]],
        vocabSize: Int
    ) throws(BasaltError) -> BucketedEmbeddingStats {
        guard vocabSize > 0, !sequences.isEmpty else {
            throw .invalidRequestStructure(details: "bucketed calibrator: vocabSize and sequences must be non-empty")
        }
        var freqs = [Double](repeating: 0.0, count: vocabSize)
        var sfAccum = [Double](repeating: 0.0, count: vocabSize)
        for seq in sequences where !seq.isEmpty {
            for tok in seq where Int(tok) >= 0 && Int(tok) < vocabSize {
                freqs[Int(tok)] += 1.0
            }
            let input = MLXArray(seq).reshaped(1, seq.count)
            let logits = model(input, cache: nil)
            let slice = seq.count >= 2 ? logits[0..., ..<(seq.count - 1), 0...] : logits
            let batchSF = softmaxFisher(logits: slice)
            for idx in 0 ..< min(vocabSize, batchSF.count) {
                sfAccum[idx] += batchSF[idx]
            }
        }
        return BucketedEmbeddingStats(corpusFrequencies: freqs, softmaxFisher: sfAccum)
    }
}

public enum BucketedEmbeddingInstaller {
    public static func install(
        into model: Module,
        embedPlan: BucketedEmbeddingPlan? = nil,
        headPlan: BucketedEmbeddingPlan? = nil
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (path, module) in model.namedModules() {
            let leaf = path.split(separator: ".").last.map(String.init) ?? path
            if let embedPlan, leaf == "embed_tokens", let emb = module as? Embedding {
                updates.append((path, try BucketedEmbeddingLinear(embedding: emb, plan: embedPlan)))
            } else if let headPlan, leaf == "lm_head", let lin = module as? Linear {
                updates.append((path, try BucketedEmbeddingHeadLinear(linear: lin, plan: headPlan)))
            }
        }
        guard !updates.isEmpty else {
            throw .invalidRequestStructure(details: "bucketed installer: no matching embed_tokens or lm_head modules found")
        }
        model.update(modules: ModuleChildren.unflattened(updates))
        model.invalidateCompiledTraces()
    }
}
