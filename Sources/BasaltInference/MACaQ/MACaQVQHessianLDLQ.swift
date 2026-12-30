import BasaltCore
import Foundation
import MLX

public enum MACaQVQHessianLDLQ: Sendable {
    public struct EMOptions: Sendable, Equatable {
        public var groupSize: Int; public var layout: MACaQVQLayout; public var codebookSize: Int?
        public var iterations: Int; public var damping: Double; public var seed: UInt64
        public init(
            groupSize: Int = 64, layout: MACaQVQLayout = .singleU8, codebookSize: Int? = nil,
            iterations: Int = 12, damping: Double = 0.01, seed: UInt64 = 0
        ) {
            self.groupSize = groupSize; self.layout = layout; self.codebookSize = codebookSize
            self.iterations = iterations; self.damping = damping; self.seed = seed
        }
    }

    public struct BlockLDLQOptions: Sendable, Equatable {
        public var groupSize: Int; public var layout: MACaQVQLayout
        public var damping: Double; public var rowChunkElements: Int
        public init(
            groupSize: Int = 64, layout: MACaQVQLayout = .singleU8,
            damping: Double = 0.01, rowChunkElements: Int = 2_097_152
        ) {
            self.groupSize = groupSize; self.layout = layout
            self.damping = damping; self.rowChunkElements = rowChunkElements
        }
    }

    public struct FlipOptions: Sendable, Equatable {
        public var topK: Int; public var maxSweeps: Int; public var damping: Double
        public var relativeTolerance: Double; public var rowChunkElements: Int
        public init(
            topK: Int = 32, maxSweeps: Int = 4, damping: Double = 0.01,
            relativeTolerance: Double = 1e-5, rowChunkElements: Int = 2_097_152
        ) {
            self.topK = topK; self.maxSweeps = maxSweeps; self.damping = damping
            self.relativeTolerance = relativeTolerance; self.rowChunkElements = rowChunkElements
        }
    }

    public struct FlipRefinementResult: Sendable, Equatable {
        public let flips: Int; public let signFlips: Int; public let indexFlips: Int
        public let sweeps: Int; public let lossBefore: Double; public let lossAfter: Double
        public init(flips: Int, signFlips: Int, indexFlips: Int, sweeps: Int, lossBefore: Double, lossAfter: Double) {
            self.flips = flips; self.signFlips = signFlips; self.indexFlips = indexFlips
            self.sweeps = sweeps; self.lossBefore = lossBefore; self.lossAfter = lossAfter
        }
    }
}

extension MACaQVQHessianLDLQ {
    public static func exactHessianLoss(
        values: MLXArray, target: MLXArray, hessian: MLXArray
    ) throws(BasaltError) -> Double {
        guard values.ndim == 2, target.ndim == 2, values.shape == target.shape, values.dim(0) > 0, values.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "exactHessianLoss requires matching non-empty 2D tensors")
        }
        let cols = target.dim(1)
        let ok1D = hessian.ndim == 1 && hessian.dim(0) == cols
        guard ok1D || (hessian.ndim == 2 && hessian.dim(0) == cols && hessian.dim(1) == cols) else {
            throw .invalidRequestStructure(details: "Hessian shape \(hessian.shape) mismatches inDim \(cols)")
        }
        try ensureFinite(values, label: "values"); try ensureFinite(target, label: "target"); try ensureFinite(hessian, label: "hessian")
        eval([values, target, hessian].filter { $0.dtype != .float64 })
        let loss: Double = Device.withDefaultDevice(.cpu) {
            let (diff, h) = (cpuF64(values) - cpuF64(target), cpuF64(hessian))
            let total: MLXArray = ok1D
                ? (diff * diff * h.reshaped(1, cols)).sum()
                : (matmul(diff, MLXArray(float64: 0.5) * (h + h.T)) * diff).sum()
            eval(total); return total.item(Double.self)
        }
        guard loss.isFinite else { throw .invalidRequestStructure(details: "exactHessianLoss produced non-finite value") }
        return loss
    }

    public static func dampedUpperCholeskyInverse(
        hessian: MLXArray, damping: Double = 0.01
    ) throws(BasaltError) -> MLXArray {
        guard damping.isFinite, damping >= 0.0 else {
            throw .invalidRequestStructure(details: "damping must be finite and non-negative, got \(damping)")
        }
        if hessian.ndim == 1 {
            let cols = hessian.dim(0)
            guard cols > 0 else { throw .invalidRequestStructure(details: "1D Hessian must be non-empty") }
            let diag = try dampedDiagonalHost(hessian: hessian, cols: cols, damping: damping)
            var work = [Double](repeating: 0.0, count: cols * cols)
            for i in 0 ..< cols { work[i * cols + i] = 1.0 / Foundation.sqrt(diag.damped[i]) }
            return Device.withDefaultDevice(.cpu) { let arr = MLXArray(work, [cols, cols]); eval(arr); return arr }
        }
        guard hessian.ndim == 2, hessian.dim(0) > 0, hessian.dim(0) == hessian.dim(1) else {
            throw .invalidRequestStructure(details: "dampedUpperCholeskyInverse requires 1D or square 2D Hessian, got \(hessian.shape)")
        }
        let k = hessian.dim(0)
        try ensureFinite(hessian, label: "hessian")
        let diagMean = toDoubleHost(hessian, diagonalOnly: true).reduce(0.0, +) / Double(k)
        if diagMean <= 1e-12 {
            let shift = Swift.max(damping, 1e-6)
            if hessian.dtype != .float64 { eval(hessian) }
            let shifted = Device.withDefaultDevice(.cpu) {
                let out = cpuF64(hessian) + eye(k, dtype: .float64) * MLXArray(float64: shift)
                eval(out); return out
            }
            return try Float64LazyBatchLDLQ.factor(hessian: shifted, damp: 0.0)
        }
        return try Float64LazyBatchLDLQ.factor(hessian: hessian, damp: damping > 0.0 ? damping : 1e-9)
    }
}

private extension MACaQVQHessianLDLQ {
    struct DampedDiagonal { let rawNonNeg: [Double]; let damped: [Double]; let normDiag: MLXArray }

    static func validateInputs(
        weight: MLXArray, groupSize: Int, layout: MACaQVQLayout, codebook: MLXArray? = nil
    ) throws(BasaltError) -> (rows: Int, cols: Int) {
        guard layout.numCodebooks == 1, weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0,
              VectorCodebookMetal.groupSizes.contains(groupSize), groupSize.isMultiple(of: layout.vectorDim),
              weight.dim(1).isMultiple(of: groupSize), weight.dim(1).isMultiple(of: layout.vectorDim) else {
            throw .invalidRequestStructure(details: "invalid weight \(weight.shape), groupSize \(groupSize), or layout \(layout.rawValue)")
        }
        try ensureFinite(weight, label: "weight")
        if let codebook {
            guard codebook.ndim == 2, layout.expectedCodebookEntries.contains(codebook.dim(0)),
                  codebook.dim(1) == layout.vectorDim else {
                throw .invalidRequestStructure(details: "codebook shape \(codebook.shape) incompatible with \(layout.rawValue)")
            }
            try ensureFinite(codebook, label: "codebook")
        }
        return (weight.dim(0), weight.dim(1))
    }

    static func dampedDiagonalHost(
        hessian: MLXArray, cols: Int, damping: Double
    ) throws(BasaltError) -> DampedDiagonal {
        let is1D = hessian.ndim == 1 && hessian.dim(0) == cols
        let is2D = hessian.ndim == 2 && hessian.dim(0) == cols && hessian.dim(1) == cols
        guard damping.isFinite, damping >= 0.0, is1D || is2D else {
            throw .invalidRequestStructure(details: "invalid damping \(damping) or Hessian shape \(hessian.shape) for inDim \(cols)")
        }
        try ensureFinite(hessian, label: "hessian")
        let raw = toDoubleHost(hessian, diagonalOnly: is2D)
        let maxAbs = raw.reduce(0.0) { Swift.max($0, Swift.abs($1)) }
        guard (raw.min() ?? 0.0) >= -1e-6 * Swift.max(maxAbs, 1.0) else {
            throw .invalidRequestStructure(details: "Hessian diagonal contains negative entries")
        }
        let rawNonNeg = raw.map { Swift.max($0, 0.0) }
        let diagMean = rawNonNeg.reduce(0.0, +) / Double(cols)
        let shift = Swift.max(damping, 1e-6) * (diagMean > 1e-12 ? diagMean : 1.0)
        let damped = rawNonNeg.map { $0 + shift }
        let dampedMean = damped.reduce(0.0, +) / Double(cols)
        return DampedDiagonal(rawNonNeg: rawNonNeg, damped: damped, normDiag: MLXArray(damped.map { Float($0 / dampedMean) }, [cols]))
    }

    static func ensureFinite(_ array: MLXArray, label: String) throws(BasaltError) {
        guard array.size > 0 else { return }
        let ok: Bool = array.dtype == .float64
            ? Device.withDefaultDevice(.cpu) { let f = isFinite(array).all(); eval(f); return f.item(Bool.self) }
            : { let f = isFinite(array).all(); eval(f); return f.item(Bool.self) }()
        guard ok else { throw .invalidRequestStructure(details: "\(label) contains non-finite entries") }
    }

    static func cpuF64(_ array: MLXArray) -> MLXArray {
        array.dtype == .float64 ? array : array.asType(.float64, stream: .cpu)
    }

    static func asF32(_ array: MLXArray) -> MLXArray {
        guard array.dtype == .float64 else { return array.asType(.float32) }
        return Device.withDefaultDevice(.cpu) { let f = array.asType(.float32, stream: .cpu); eval(f); return f }
    }

    static func toDoubleHost(_ array: MLXArray, diagonalOnly: Bool = false) -> [Double] {
        if array.dtype != .float64 { eval(array) }
        return Device.withDefaultDevice(.cpu) {
            let typed = cpuF64(array)
            let flat = contiguous(diagonalOnly ? diagonal(typed) : typed).reshaped(-1)
            eval(flat); return flat.asArray(Double.self)
        }
    }

    static func sign4PatternTable() -> MLXArray {
        var table = [Float](repeating: 1.0, count: 64)
        for mask in 0 ..< 16 { for bit in 0 ..< 4 where ((mask >> bit) & 1) == 1 { table[mask * 4 + bit] = -1.0 } }
        return MLXArray(table, [16, 4])
    }

    static func weightedGroupScales(wGrouped: MLXArray, hNorm: MLXArray) -> MLXArray {
        let hG = hNorm.reshaped(1, wGrouped.dim(1), wGrouped.dim(2))
        let rms = MLX.sqrt((hG * wGrouped * wGrouped).sum(axis: -1, keepDims: true) / MLX.maximum(hG.sum(axis: -1, keepDims: true), Float(1e-12)))
        return MLX.clip(rms, min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude))
    }
}

extension MACaQVQHessianLDLQ {
    public static func fitWeightedCodebook(
        weight: MLXArray, hessian: MLXArray, options: EMOptions = EMOptions()
    ) throws(BasaltError) -> MLXArray {
        let layout = options.layout
        let (rows, cols) = try validateInputs(weight: weight, groupSize: options.groupSize, layout: layout)
        let targetK = options.codebookSize ?? layout.defaultCodebookSize
        guard layout.expectedCodebookEntries.contains(targetK), options.iterations >= 0 else {
            throw .invalidRequestStructure(details: "invalid EM codebookSize \(targetK) or iterations \(options.iterations)")
        }
        let diag = try dampedDiagonalHost(hessian: hessian, cols: cols, damping: options.damping)
        let (d, groups, numVecs) = (layout.vectorDim, cols / options.groupSize, cols / layout.vectorDim)
        let wG = asF32(weight).reshaped(rows, groups, options.groupSize)
        let scales = weightedGroupScales(wGrouped: wG, hNorm: diag.normDiag)
        let norm = (wG / scales).reshaped(rows, numVecs, d)
        let vectors = layout.isSigned ? MLX.abs(norm) : norm
        let hVec = diag.normDiag.reshaped(numVecs, d)
        let sSq = repeated(scales.squeezed(axis: -1) * scales.squeezed(axis: -1), count: options.groupSize / d, axis: -1)
        let cb = fitSingleTableEM(vectors: vectors, hVec: hVec, scaleSq: sSq, targetK: targetK, options: options).asType(.bfloat16)
        eval(cb)
        return cb
    }
}

private extension MACaQVQHessianLDLQ {
    static func fitSingleTableEM(
        vectors: MLXArray, hVec: MLXArray, scaleSq: MLXArray, targetK: Int, options: EMOptions
    ) -> MLXArray {
        let (rows, numVecs, d) = (vectors.dim(0), vectors.dim(1), vectors.dim(2))
        let (total, flatVecs) = (rows * numVecs, vectors.reshaped(rows * numVecs, d))
        let omega = (scaleSq.expandedDimensions(axis: -1) * hVec.expandedDimensions(axis: 0)).reshaped(total, d)
        if total <= targetK {
            let pad = total < targetK ? concatenated([flatVecs, MLXArray.zeros([targetK - total, d], dtype: .float32)], axis: 0) : flatVecs
            return options.layout.isSigned ? MLX.maximum(pad, Float(0)) : pad
        }
        var (centroids, prevLoss) = (seedWeightedCentroids(flatVecs: flatVecs, omega: omega, targetK: targetK, seed: options.seed), Double.infinity)
        for iter in 0 ..< options.iterations {
            let codesFlat = MACaQVQHessianRefiner.assignHessianWeighted(vectors: vectors, codebook: centroids, hVec: hVec).reshaped(total)
            let (numer, denom) = MACaQBucketAccumulation.accumulatePairs(
                codesFlat: codesFlat, bucketCount: targetK, numerValues: omega * flatVecs, denomValues: omega)
            var nextCB = which(denom .> Float(1e-12), numer / MLX.maximum(denom, Float(1e-12)), centroids)
            if options.layout.isSigned { nextCB = MLX.maximum(nextCB, Float(0)) }
            let revived = iter + 1 < options.iterations
                ? reviveEmptyCentroids(centroids: nextCB, flatVecs: flatVecs, codesFlat: codesFlat, omega: omega, denom: denom) : (nextCB, 0)
            let err = flatVecs - revived.0.take(codesFlat, axis: 0)
            let lossArr = (omega * err * err).sum()
            eval(revived.0, lossArr)
            let curLoss = Double(lossArr.item(Float.self))
            if curLoss.isFinite {
                centroids = revived.0
                if prevLoss.isFinite, revived.1 == 0, prevLoss - curLoss <= 1e-6 * Swift.max(prevLoss, 1e-12) { break }
                prevLoss = curLoss
            }
        }
        return options.layout.isSigned ? MLX.maximum(centroids, Float(0)) : centroids
    }

    static func seedWeightedCentroids(flatVecs: MLXArray, omega: MLXArray, targetK: Int, seed: UInt64) -> MLXArray {
        let (total, d, cap) = (flatVecs.dim(0), flatVecs.dim(1), Swift.min(flatVecs.dim(0), Swift.max(targetK * 8, 4096)))
        var rng = SplitMix64(seed: seed)
        let (vSrc, wSrc): (MLXArray, MLXArray) = total > cap ? {
            let step = Swift.max(1, total / cap)
            let idx = MLXArray((0 ..< cap).map { Int32(Swift.min(total - 1, $0 * step + Int(rng.next() % UInt64(step)))) })
            return (flatVecs.take(idx, axis: 0), omega.take(idx, axis: 0))
        }() : (flatVecs, omega)
        eval(vSrc, wSrc)
        let (vHost, wHost, n) = (vSrc.asArray(Float.self), wSrc.asArray(Float.self), vSrc.dim(0))
        var (out, minCost) = ([Float](repeating: 0, count: targetK * d), [Double](repeating: .infinity, count: n))
        let firstIdx = (0 ..< n).max { a, b in
            (0 ..< d).reduce(0.0) { $0 + Double(wHost[a * d + $1]) } < (0 ..< d).reduce(0.0) { $0 + Double(wHost[b * d + $1]) }
        } ?? 0
        for t in 0 ..< d { out[t] = vHost[firstIdx * d + t] }
        for m in 1 ..< targetK {
            if targetK <= 512 { updateSeedCosts(vHost: vHost, wHost: wHost, out: out, cRow: m - 1, minCost: &minCost, dim: d) }
            let pick = targetK <= 512 ? drawWeightedIndex(costs: minCost, rng: &rng, fallback: m % n) : Int(rng.next() % UInt64(n))
            for t in 0 ..< d { out[m * d + t] = vHost[pick * d + t] }
        }
        return MLXArray(out, [targetK, d])
    }

    static func updateSeedCosts(vHost: [Float], wHost: [Float], out: [Float], cRow: Int, minCost: inout [Double], dim d: Int) {
        let cBase = cRow * d
        for i in 0 ..< minCost.count {
            var dist = 0.0
            for t in 0 ..< d { let diff = Double(vHost[i * d + t]) - Double(out[cBase + t]); dist += Double(wHost[i * d + t]) * diff * diff }
            if dist < minCost[i] { minCost[i] = dist }
        }
    }

    static func drawWeightedIndex(costs: [Double], rng: inout SplitMix64, fallback: Int) -> Int {
        let total = costs.reduce(0.0) { $1.isFinite && $1 > 0.0 ? $0 + $1 : $0 }
        guard total > 0.0 else { return fallback }
        let u = Double(rng.next() >> 11) * (1.0 / Double(1 << 53)) * total
        var acc = 0.0
        for i in 0 ..< costs.count where costs[i].isFinite && costs[i] > 0.0 {
            acc += costs[i]; if acc >= u { return i }
        }
        return fallback
    }

    static func reviveEmptyCentroids(
        centroids: MLXArray, flatVecs: MLXArray, codesFlat: MLXArray, omega: MLXArray, denom: MLXArray
    ) -> (MLXArray, Int) {
        let deadMask = denom.sum(axis: -1) .<= Float(1e-12); eval(deadMask)
        let deadIds = deadMask.asArray(Bool.self).enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
        guard !deadIds.isEmpty else { return (centroids, 0) }
        let diff = flatVecs - centroids.take(codesFlat, axis: 0)
        let count = Swift.min(deadIds.count, flatVecs.dim(0))
        let topIdx: MLXArray = count < flatVecs.dim(0)
            ? argPartition(-(omega * diff * diff).sum(axis: -1), kth: count - 1)[0 ..< count].asType(.int32) : MLXArray(0 ..< count).asType(.int32)
        let idx2D = broadcast(MLXArray(Array(deadIds.prefix(count))).expandedDimensions(axis: 1), to: [count, flatVecs.dim(1)])
        return (putAlong(centroids, idx2D, values: flatVecs.take(topIdx, axis: 0), axis: 0), count)
    }
}

extension MACaQVQHessianLDLQ {
    public static func quantizeBlockLDLQ(
        weight: MLXArray, hessian: MLXArray, codebook: MLXArray, options: BlockLDLQOptions = BlockLDLQOptions()
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let layout = options.layout
        let (rows, cols) = try validateInputs(weight: weight, groupSize: options.groupSize, layout: layout, codebook: codebook)
        let diag = try dampedDiagonalHost(hessian: hessian, cols: cols, damping: options.damping)
        let outDType: DType = (codebook.dtype.isFloatingPoint && codebook.dtype != .float64) ? codebook.dtype : .bfloat16
        let wF32 = asF32(weight)
        let cbStored = (codebook.dtype == .float64 ? asF32(codebook) : codebook).asType(outDType)
        let baseline = try quantizeDiagonalWeighted(weight: wF32, hNorm: diag.normDiag, codebook: cbStored, options: options, outDType: outDType)
        guard hessian.ndim == 2 else { return baseline }
        let factors = try buildBlockFactors(hessian: hessian, cols: cols, vectorDim: layout.vectorDim, damping: options.damping)
        let chunkR = Swift.max(1, Swift.min(rows, options.rowChunkElements / Swift.max(1, cols)))
        var (codeChunks, scaleChunks) = ([MLXArray](), [MLXArray]())
        for r0 in stride(from: 0, to: rows, by: chunkR) {
            let chunk = quantizeLDLQChunk(wChunk: wF32[r0 ..< Swift.min(rows, r0 + chunkR)], factors: factors, codebook: cbStored, options: options, outDType: outDType)
            codeChunks.append(chunk.rawCodes); scaleChunks.append(chunk.scales)
        }
        let packed = try VectorCodebookV2Codec.pack(codeChunks.count == 1 ? codeChunks[0] : concatenated(codeChunks, axis: 0), layout: layout, columns: cols)
        let candidate = VectorCodebookV2Weights(
            codes: packed, scales: scaleChunks.count == 1 ? scaleChunks[0] : concatenated(scaleChunks, axis: 0),
            codebook: cbStored, groupSize: options.groupSize, columns: cols, layout: layout)
        return try selectLowerLossRows(baseline: baseline, candidate: candidate, target: wF32, hessian: hessian)
    }
}

private extension MACaQVQHessianLDLQ {
    struct BlockFactors { let uF32: MLXArray; let blockInv: [MLXArray]; let effDiag: MLXArray }

    static func buildBlockFactors(hessian: MLXArray, cols: Int, vectorDim d: Int, damping: Double) throws(BasaltError) -> BlockFactors {
        let uHost = toDoubleHost(try dampedUpperCholeskyInverse(hessian: hessian, damping: damping))
        var (invList, effAll) = ([MLXArray](), [Float]()); effAll.reserveCapacity(cols)
        for v in 0 ..< (cols / d) {
            let blk = try invertUpperBlock(uHost, offset: v * d, dim: d, fullDim: cols)
            invList.append(blk.inv); effAll.append(contentsOf: blk.effDiag)
        }
        let (uF32, effDiag) = (MLXArray(uHost.map(Float.init), [cols, cols]), MLXArray(effAll, [cols]))
        eval(uF32, effDiag)
        return BlockFactors(uF32: uF32, blockInv: invList, effDiag: effDiag)
    }

    static func invertUpperBlock(_ uHost: [Double], offset: Int, dim w: Int, fullDim cols: Int) throws(BasaltError) -> (inv: MLXArray, effDiag: [Float]) {
        var inv = [Double](repeating: 0.0, count: w * w)
        for i in stride(from: w - 1, through: 0, by: -1) {
            let dVal = uHost[(offset + i) * cols + (offset + i)]
            guard dVal.isFinite, Swift.abs(dVal) > 1e-15 else {
                throw .invalidRequestStructure(details: "singular block diagonal in Cholesky inverse factor")
            }
            let invD = 1.0 / dVal
            inv[i * w + i] = invD
            for j in (i + 1) ..< w {
                var sum = 0.0
                for p in (i + 1) ... j { sum += uHost[(offset + i) * cols + (offset + p)] * inv[p * w + j] }
                inv[i * w + j] = -sum * invD
            }
        }
        let eff = (0 ..< w).map { i in Float(Swift.max((i ..< w).reduce(0.0) { $0 + inv[i * w + $1] * inv[i * w + $1] }, 1e-12)) }
        return (MLXArray(inv.map(Float.init), [w, w]), eff)
    }

    static func quantizeDiagonalWeighted(
        weight: MLXArray, hNorm: MLXArray, codebook: MLXArray, options: BlockLDLQOptions, outDType: DType
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let (rows, cols, layout) = (weight.dim(0), weight.dim(1), options.layout)
        let (d, wG) = (layout.vectorDim, weight.reshaped(rows, cols / options.groupSize, options.groupSize))
        let scales = weightedGroupScales(wGrouped: wG, hNorm: hNorm).squeezed(axis: -1).asType(outDType)
        let sF = scales.asType(.float32).expandedDimensions(axis: -1)
        let norm = (wG / which(MLX.abs(sF) .> Float(1e-12), sF, Float(1))).reshaped(rows, cols / d, d)
        let (hVec, cbF) = (hNorm.reshaped(cols / d, d), asF32(codebook))
        let rawCodes: MLXArray = layout.isSigned ? {
            let mag = MACaQVQHessianRefiner.assignHessianWeighted(vectors: MLX.abs(norm), codebook: cbF, hVec: hVec)
            let mask = ((norm .< Float(0)).asType(.uint32) * MLXArray([UInt32(1), 2, 4, 8]).reshaped(1, 1, 4)).sum(axis: -1)
            return (mag.asType(.uint32) & UInt32((1 << layout.magnitudeBits) - 1)) | (mask << UInt32(layout.magnitudeBits))
        }() : MACaQVQHessianRefiner.assignHessianWeighted(vectors: norm, codebook: cbF, hVec: hVec).asType(.uint32)
        let packed = try VectorCodebookV2Codec.pack(rawCodes, layout: layout, columns: cols)
        eval(packed, scales)
        return VectorCodebookV2Weights(codes: packed, scales: scales, codebook: codebook.asType(outDType), groupSize: options.groupSize, columns: cols, layout: layout)
    }

    static func quantizeLDLQChunk(
        wChunk: MLXArray, factors: BlockFactors, codebook: MLXArray, options: BlockLDLQOptions, outDType: DType
    ) -> (rawCodes: MLXArray, scales: MLXArray) {
        let (cols, layout, groupSize) = (wChunk.dim(1), options.layout, options.groupSize)
        let (d, vecsPerGroup, numGroups) = (layout.vectorDim, groupSize / layout.vectorDim, cols / groupSize)
        let (cbF, unitH) = (asF32(codebook), MLXArray.ones([1, d], dtype: .float32))
        let table = layout.isSigned ? (sign4PatternTable().expandedDimensions(axis: 1) * cbF.expandedDimensions(axis: 0)).reshaped(16 * cbF.dim(0), 4) : cbF
        var (wRem, codeBlocks, scaleBlocks) = (wChunk, [MLXArray](), [MLXArray]())
        for g in 0 ..< numGroups {
            let (gStart, gEnd) = (g * groupSize, (g + 1) * groupSize)
            var wGrp = wRem[0..., 0 ..< groupSize]
            let hG = factors.effDiag[gStart ..< gEnd].reshaped(1, groupSize)
            let curScale = MLX.clip(MLX.sqrt((hG * wGrp * wGrp).sum(axis: -1, keepDims: true) / MLX.maximum(hG.sum(), Float(1e-12))), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(outDType)
            scaleBlocks.append(curScale)
            let sF = curScale.asType(.float32)
            let safeS = which(MLX.abs(sF) .> Float(1e-12), sF, Float(1))
            var zGroup: [MLXArray] = []
            for lv in 0 ..< vecsPerGroup {
                let (bIdx, bStart, bEnd) = (g * vecsPerGroup + lv, gStart + lv * d, gStart + (lv + 1) * d)
                let (wVec, invB) = (wGrp[0..., 0 ..< d], factors.blockInv[bIdx])
                let xW = matmul(wVec / safeS, invB).expandedDimensions(axis: 1)
                let idx = MACaQVQHessianRefiner.assignHessianWeighted(vectors: xW, codebook: matmul(table, invB), hVec: unitH).squeezed(axis: 1)
                codeBlocks.append(idx.asType(.uint32).expandedDimensions(axis: 1))
                let zVec = matmul(wVec - table.take(idx, axis: 0) * sF, invB)
                zGroup.append(zVec)
                if lv + 1 < vecsPerGroup { wGrp = wGrp[0..., d...] - matmul(zVec, factors.uF32[bStart ..< bEnd, bEnd ..< gEnd]) }
            }
            if gEnd < cols {
                wRem = wRem[0..., groupSize...] - matmul(zGroup.count == 1 ? zGroup[0] : concatenated(zGroup, axis: 1), factors.uF32[gStart ..< gEnd, gEnd ..< cols])
                eval(wRem)
            }
        }
        let (rawCodes, scales) = (concatenated(codeBlocks, axis: 1), concatenated(scaleBlocks, axis: 1))
        eval(rawCodes, scales); return (rawCodes, scales)
    }

    static func selectLowerLossRows(
        baseline: VectorCodebookV2Weights, candidate: VectorCodebookV2Weights, target: MLXArray, hessian: MLXArray
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let dBase = try VectorCodebookV2Codec.dequantize(baseline, dtype: .float32) - target
        let dCand = try VectorCodebookV2Codec.dequantize(candidate, dtype: .float32) - target
        let hF = asF32(hessian)
        let hSym = Float(0.5) * (hF + hF.T)
        let peakArr = MLX.abs(hSym).max(); eval(peakArr)
        guard peakArr.item(Float.self) > 0 else { return baseline }
        let hScaled = hSym / peakArr.item(Float.self)
        let (rBase, rCand) = ((matmul(dBase, hScaled) * dBase).sum(axis: -1), (matmul(dCand, hScaled) * dCand).sum(axis: -1))
        let mask = (isFinite(rCand) .&& (rCand .< rBase)).expandedDimensions(axis: 1)
        let (codes, scales) = (which(mask, candidate.codes, baseline.codes), which(mask, candidate.scales, baseline.scales))
        eval(codes, scales)
        return VectorCodebookV2Weights(codes: codes, scales: scales, codebook: baseline.codebook, groupSize: baseline.groupSize, columns: baseline.columns, layout: baseline.layout)
    }
}

extension MACaQVQHessianLDLQ {
    public static func refineSignAndIndexFlips(
        weight: MLXArray, hessian: MLXArray, initial: VectorCodebookV2Weights, options: FlipOptions = FlipOptions()
    ) throws(BasaltError) -> (weights: VectorCodebookV2Weights, result: FlipRefinementResult) {
        let (rows, cols) = try validateInputs(weight: weight, groupSize: initial.groupSize, layout: initial.layout, codebook: initial.codebook)
        guard initial.columns == cols, initial.codes.ndim == 2, initial.codes.dim(0) == rows,
              options.topK > 0, options.maxSweeps > 0, options.relativeTolerance.isFinite, options.relativeTolerance >= 0.0 else {
            throw .invalidRequestStructure(details: "invalid flip-refinement inputs or options")
        }
        let diag = try dampedDiagonalHost(hessian: hessian, cols: cols, damping: options.damping)
        let deq0 = try VectorCodebookV2Codec.dequantize(initial, dtype: .float32)
        let lossBefore = try exactHessianLoss(values: deq0, target: weight, hessian: hessian)
        let diagPeak = diag.rawNonNeg.max() ?? 0.0
        guard diagPeak > 0.0 else {
            return (initial, FlipRefinementResult(flips: 0, signFlips: 0, indexFlips: 0, sweeps: 0, lossBefore: lossBefore, lossAfter: lossBefore))
        }
        let hF = asF32(hessian)
        let hFull: MLXArray? = hessian.ndim == 2 ? (Float(0.5) * (hF + hF.T)) : nil
        let ctx = FlipContext(
            hFull: hFull, hDiag: hFull.map { diagonal($0) } ?? hF,
            hFloor: Float(Swift.max(options.damping, 1e-6) * diagPeak), codebook: asF32(initial.codebook),
            signTable: initial.layout.isSigned ? sign4PatternTable() : nil, layout: initial.layout,
            groupSize: initial.groupSize, topK: options.topK, rtol: Float(options.relativeTolerance))
        let rawUnpacked = try VectorCodebookV2Codec.unpack(initial.codes, layout: initial.layout, columns: cols).asType(.int32)
        let unpacked = initial.layout.isSigned ? rawUnpacked : MLX.minimum(rawUnpacked, Int32(initial.codebook.dim(0) - 1))
        let (wF32, chunkR) = (asF32(weight), Swift.max(1, Swift.min(rows, options.rowChunkElements / Swift.max(1, cols))))
        var (rawChunks, tally, sweepsMax) = ([MLXArray](), (0, 0, 0), 0)
        for r0 in stride(from: 0, to: rows, by: chunkR) {
            let r1 = Swift.min(rows, r0 + chunkR)
            let res = runFlipChunk(wTarget: wF32[r0 ..< r1], deqInit: deq0[r0 ..< r1], scales: asF32(initial.scales[r0 ..< r1]), initCodes: unpacked[r0 ..< r1], ctx: ctx, maxSweeps: options.maxSweeps)
            rawChunks.append(res.rawCodes); tally = (tally.0 + res.flips, tally.1 + res.signFlips, tally.2 + res.indexFlips)
            sweepsMax = Swift.max(sweepsMax, res.sweeps)
        }
        let packed = try VectorCodebookV2Codec.pack(rawChunks.count == 1 ? rawChunks[0] : concatenated(rawChunks, axis: 0), layout: initial.layout, columns: cols)
        let cand = VectorCodebookV2Weights(codes: packed, scales: initial.scales, codebook: initial.codebook, groupSize: initial.groupSize, columns: cols, layout: initial.layout)
        let lossAfter = try exactHessianLoss(values: try VectorCodebookV2Codec.dequantize(cand, dtype: .float32), target: weight, hessian: hessian)
        guard lossAfter.isFinite, lossAfter <= lossBefore else {
            return (initial, FlipRefinementResult(flips: 0, signFlips: 0, indexFlips: 0, sweeps: sweepsMax, lossBefore: lossBefore, lossAfter: lossBefore))
        }
        return (cand, FlipRefinementResult(flips: tally.0, signFlips: tally.1, indexFlips: tally.2, sweeps: sweepsMax, lossBefore: lossBefore, lossAfter: lossAfter))
    }
}

private extension MACaQVQHessianLDLQ {
    struct FlipContext {
        let hFull: MLXArray?; let hDiag: MLXArray; let hFloor: Float; let codebook: MLXArray
        let signTable: MLXArray?; let layout: MACaQVQLayout; let groupSize: Int; let topK: Int; let rtol: Float
    }
    struct FlipState { let wTarget: MLXArray; let scaleVec: MLXArray; var colWHat: [MLXArray]; var colCode: [MLXArray]; var g: MLXArray }
    struct FlipWindow { let bRange: Range<Int>; var gBlk: MLXArray?; var flips: MLXArray; var signFlips: MLXArray; var indexFlips: MLXArray }

    static func runFlipChunk(
        wTarget: MLXArray, deqInit: MLXArray, scales: MLXArray, initCodes: MLXArray, ctx: FlipContext, maxSweeps: Int
    ) -> (rawCodes: MLXArray, flips: Int, signFlips: Int, indexFlips: Int, sweeps: Int) {
        let (cols, d) = (wTarget.dim(1), ctx.layout.vectorDim)
        let numVecs = cols / d
        var state = FlipState(
            wTarget: wTarget, scaleVec: repeated(scales, count: ctx.groupSize / d, axis: -1),
            colWHat: (0 ..< numVecs).map { deqInit[0..., ($0 * d) ..< (($0 + 1) * d)] },
            colCode: (0 ..< numVecs).map { initCodes[0..., $0] },
            g: ctx.hFull.map { matmul(deqInit - wTarget, $0) } ?? ((deqInit - wTarget) * ctx.hDiag.reshaped(1, cols)))
        var (totF, totS, totI, sweeps) = (0, 0, 0, 0)
        for sweep in 0 ..< maxSweeps {
            sweeps += 1
            let step = runFlipSweep(numVecs: numVecs, cols: cols, state: &state, ctx: ctx)
            totF += step.flips; totS += step.signFlips; totI += step.indexFlips
            if step.flips == 0 || sweep + 1 == maxSweeps { break }
            if let hFull = ctx.hFull { state.g = matmul(concatenated(state.colWHat, axis: 1) - wTarget, hFull); eval(state.g) }
        }
        let rawCodes = stacked(state.colCode, axis: 1).asType(.uint32); eval(rawCodes)
        return (rawCodes, totF, totS, totI, sweeps)
    }

    static func runFlipSweep(numVecs: Int, cols: Int, state: inout FlipState, ctx: FlipContext) -> (flips: Int, signFlips: Int, indexFlips: Int) {
        let d = ctx.layout.vectorDim
        var (totF, totS, totI, gRem) = (MLXArray(Int32(0)), MLXArray(Int32(0)), MLXArray(Int32(0)), ctx.hFull != nil ? state.g : nil)
        for v0 in stride(from: 0, to: numVecs, by: 16) {
            let v1 = Swift.min(numVecs, v0 + 16)
            let (bStart, bEnd) = (v0 * d, v1 * d)
            var win = FlipWindow(bRange: bStart ..< bEnd, gBlk: gRem.map { $0[0..., 0 ..< (bEnd - bStart)] }, flips: totF, signFlips: totS, indexFlips: totI)
            var deltas: [MLXArray] = []
            for v in v0 ..< v1 {
                let delta = refineSingleVector(v: v, win: &win, state: &state, ctx: ctx)
                if ctx.hFull != nil { deltas.append(delta) }
            }
            (totF, totS, totI) = (win.flips, win.signFlips, win.indexFlips)
            if let hFull = ctx.hFull, let rem = gRem, bEnd < cols {
                let nextRem = rem[0..., (bEnd - bStart)...] + matmul(concatenated(deltas, axis: 1), hFull[bStart ..< bEnd, bEnd ..< cols])
                eval(nextRem, totF, totS, totI); gRem = nextRem
            } else { eval(totF, totS, totI) }
        }
        eval(totF, totS, totI)
        return (Int(totF.item(Int32.self)), Int(totS.item(Int32.self)), Int(totI.item(Int32.self)))
    }

    static func refineSingleVector(v: Int, win: inout FlipWindow, state: inout FlipState, ctx: FlipContext) -> MLXArray {
        let d = ctx.layout.vectorDim
        let (cRange, locRange) = ((v * d) ..< ((v + 1) * d), (v * d - win.bRange.lowerBound) ..< ((v + 1) * d - win.bRange.lowerBound))
        let (hBlk, scaleCol, curCode) = (ctx.hDiag[cRange], state.scaleVec[0..., v ..< (v + 1)], state.colCode[v])
        let (safeH, safeS) = (MLX.maximum(hBlk, ctx.hFloor), which(MLX.abs(scaleCol) .> Float(1e-12), scaleCol, Float(1)))
        let gSlice = win.gBlk.map { $0[0..., locRange] } ?? ((state.colWHat[v] - state.wTarget[0..., cRange]) * hBlk.reshaped(1, d))
        let (cCodes, cDeq) = buildFlipCandidates(normOpt: (state.colWHat[v] - gSlice / safeH.reshaped(1, d)) / safeS, curCode: curCode, scaleCol: scaleCol, safeH: safeH, ctx: ctx)
        let delta = cDeq - state.colWHat[v].expandedDimensions(axis: 1)
        let quad = ctx.hFull.map { (matmul(delta, $0[cRange, cRange]) * delta).sum(axis: -1) } ?? ((delta * delta) * hBlk.reshaped(1, 1, d)).sum(axis: -1)
        let dLoss = Float(2) * (delta * gSlice.expandedDimensions(axis: 1)).sum(axis: -1) + quad
        let bestPos = argMin(dLoss, axis: -1).asType(.int32)
        let pos2D = bestPos.expandedDimensions(axis: 1)
        let (bestDL, bestQ, bestCode) = (takeAlong(dLoss, pos2D, axis: 1).squeezed(axis: 1), takeAlong(quad, pos2D, axis: 1).squeezed(axis: 1), takeAlong(cCodes, pos2D, axis: 1).squeezed(axis: 1))
        let bestDelta = takeAlong(delta, broadcast(bestPos.reshaped(state.colWHat[v].dim(0), 1, 1), to: [state.colWHat[v].dim(0), 1, d]), axis: 1).squeezed(axis: 1)
        let improve = isFinite(bestDL) .&& all(isFinite(bestDelta), axis: -1) .&& (bestDL .< -ctx.rtol * MLX.maximum(bestQ, Float(1e-12))) .&& (bestDL .< Float(0)) .&& (bestCode .!= curCode)
        let (chosenCode, chosenDelta) = (which(improve, bestCode, curCode), which(improve.expandedDimensions(axis: -1), bestDelta, Float(0)))
        state.colCode[v] = chosenCode; state.colWHat[v] = state.colWHat[v] + chosenDelta
        if let hFull = ctx.hFull, let curG = win.gBlk { win.gBlk = curG + matmul(chosenDelta, hFull[cRange, win.bRange]) }
        win.flips = win.flips + improve.asType(.int32).sum()
        if ctx.layout.isSigned {
            let (mBits, mMask, oldU, newU) = (UInt32(ctx.layout.magnitudeBits), UInt32((1 << ctx.layout.magnitudeBits) - 1), curCode.asType(.uint32), chosenCode.asType(.uint32))
            win.signFlips = win.signFlips + (improve .&& ((oldU >> mBits) .!= (newU >> mBits))).asType(.int32).sum()
            win.indexFlips = win.indexFlips + (improve .&& ((oldU & mMask) .!= (newU & mMask))).asType(.int32).sum()
        } else { win.indexFlips = win.indexFlips + improve.asType(.int32).sum() }
        return chosenDelta
    }

    static func buildFlipCandidates(
        normOpt: MLXArray, curCode: MLXArray, scaleCol: MLXArray, safeH: MLXArray, ctx: FlipContext
    ) -> (codes: MLXArray, deq: MLXArray) {
        let (rows, scale3D, table) = (normOpt.dim(0), scaleCol.expandedDimensions(axis: -1), ctx.codebook)
        if ctx.layout.isSigned, let signTable = ctx.signTable {
            let (mBits, mMask, curU) = (UInt32(ctx.layout.magnitudeBits), UInt32((1 << ctx.layout.magnitudeBits) - 1), curCode.asType(.uint32))
            let (curMag, curSign) = ((curU & mMask).asType(.int32), curU >> mBits)
            let allMasks = broadcast(MLXArray((0 ..< 16).map(UInt32.init)).reshaped(1, 16), to: [rows, 16])
            let sCodes = (curMag.asType(.uint32).expandedDimensions(axis: 1) | (allMasks << mBits)).asType(.int32)
            let sDeq = table.take(curMag, axis: 0).expandedDimensions(axis: 1) * signTable.expandedDimensions(axis: 0) * scale3D
            let (optNeg, bitVec) = (normOpt .< Float(0), MLXArray([UInt32(1), 2, 4, 8]).reshaped(1, 4))
            let optMask = (optNeg.asType(.uint32) * bitVec).sum(axis: -1)
            let topMags = MACaQVQHessianRefiner.topKCentroidIndices(vectors: MLX.abs(normOpt), codebook: table, hWeight: safeH, k: ctx.topK)
            let oCodes = (topMags.asType(.uint32) | (optMask.expandedDimensions(axis: 1) << mBits)).asType(.int32)
            let oDeq = table.take(topMags, axis: 0) * which(optNeg, Float(-1), Float(1)).expandedDimensions(axis: 1) * scale3D
            let cCodes = (topMags.asType(.uint32) | (curSign.expandedDimensions(axis: 1) << mBits)).asType(.int32)
            let cDeq = table.take(topMags, axis: 0) * signTable.take(curSign.asType(.int32), axis: 0).expandedDimensions(axis: 1) * scale3D
            let bestMag = MACaQVQHessianRefiner.topKCentroidIndices(vectors: MLX.abs(normOpt), codebook: table, hWeight: safeH, k: 1).squeezed(axis: 1)
            let fMasks = optMask.expandedDimensions(axis: 1) ^ bitVec
            let bCodes = (bestMag.asType(.uint32).expandedDimensions(axis: 1) | (fMasks << mBits)).asType(.int32)
            let bDeq = table.take(bestMag, axis: 0).expandedDimensions(axis: 1) * signTable.take(fMasks.asType(.int32), axis: 0) * scale3D
            return (concatenated([sCodes, oCodes, cCodes, bCodes], axis: 1), concatenated([sDeq, oDeq, cDeq, bDeq], axis: 1))
        }
        let entries = Int32(table.dim(0))
        let top = MACaQVQHessianRefiner.topKCentroidIndices(vectors: normOpt, codebook: table, hWeight: safeH, k: ctx.topK)
        let prevN = which(curCode .> Int32(0), curCode - Int32(1), MLXArray(entries - 1)).expandedDimensions(axis: 1)
        let nextN = which(curCode .< Int32(entries - 1), curCode + Int32(1), MLXArray(Int32(0))).expandedDimensions(axis: 1)
        let codes = concatenated([top, prevN, nextN], axis: 1)
        return (codes, table.take(codes, axis: 0) * scale3D)
    }
}
