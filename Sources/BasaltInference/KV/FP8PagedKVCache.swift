import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension FP8KVFormat {
    package init(_ format: FP8Format) {
        self = format == .e5m2 ? .e5m2 : .e4m3fn
    }
}

extension FP8PagedKVMetaKernels {
    package static func quantizeToFP8(_ tensor: MLXArray, format: FP8KVFormat) -> (codes: MLXArray, scales: MLXArray) {
        precondition(tensor.ndim == 4, "quantizeToFP8 expects [B, H_kv, L, D]")
        let (batch, kvHeads, seqLen, headDim) = (tensor.dim(0), tensor.dim(1), tensor.dim(2), tensor.dim(3))
        let host = contiguous(tensor.transposed(0, 2, 1, 3).asType(.float32)).asArray(Float.self)
        let numVecs = batch * seqLen * kvHeads
        var codes = [UInt8](repeating: 0, count: numVecs * headDim)
        var scales = [Float](repeating: 1.0, count: numVecs)
        let maxFinite = format.maxFinite
        for v in 0 ..< numVecs {
            let base = v * headDim
            var maxAbs: Float = 0
            for d in 0 ..< headDim {
                let mag = abs(host[base + d])
                if mag.isFinite && mag > maxAbs { maxAbs = mag }
            }
            let scale = maxAbs > 0 ? (maxAbs / maxFinite) : 1.0
            let invScale = 1.0 / scale
            scales[v] = scale
            for d in 0 ..< headDim { codes[base + d] = encodeFP8(host[base + d] * invScale, format: format) }
        }
        return (MLXArray(codes, [batch, seqLen, kvHeads, headDim]), MLXArray(scales, [batch, seqLen, kvHeads]))
    }

    package static func dequantizeFromFP8(codes: MLXArray, scales: MLXArray, format: FP8KVFormat, dtype: DType) -> MLXArray {
        let (batch, seqLen, kvHeads, headDim) = (codes.dim(0), codes.dim(1), codes.dim(2), codes.dim(3))
        let byteArr = contiguous(codes).asArray(UInt8.self)
        let scaleArr = contiguous(scales.asType(.float32)).asArray(Float.self)
        let numVecs = batch * seqLen * kvHeads
        var out = [Float](repeating: 0, count: numVecs * headDim)
        for v in 0 ..< numVecs {
            let base = v * headDim
            let sc = scaleArr[v]
            for d in 0 ..< headDim { out[base + d] = decodeFP8(byteArr[base + d], format: format) * sc }
        }
        return MLXArray(out, [batch, seqLen, kvHeads, headDim]).transposed(0, 2, 1, 3).asType(dtype)
    }
}

package final class FP8PagedKVCache: KVCacheAttentionProtocol {
    package static let defaultBlockSize = 16
    package static let initialPoolBlocks = 8

    package let format: FP8KVFormat
    package let blockSize: Int
    package var requiresAttentionThroughCache: Bool { true }

    private var kPool: MLXArray?
    private var vPool: MLXArray?
    private var kScalePool: MLXArray?
    private var vScalePool: MLXArray?
    private var sharesPool = false
    private var nextBlockID = 0
    private(set) var poolCapacity = 0
    private(set) var poolReallocationCount = 0
    private var freeBlocks: [Int32] = []
    private var sequenceBlockIDs: [[Int32]] = []
    private var seqLens: [Int] = []
    private var numKVHeads = 0
    private var headDim = 0
    private var lastDType: DType = .float32
    private var denseFallbackKeys: MLXArray?
    private var denseFallbackValues: MLXArray?
    private(set) var denseFallbackActive = false
    private(set) var shapeMismatchRejections = 0
    private(set) var fp8DecodeSteps = 0
    private(set) var metalDecodeSteps = 0
    private(set) var materializedForCaller = false

    package init(format: FP8KVFormat = .e4m3fn, blockSize: Int = defaultBlockSize) {
        self.format = format
        self.blockSize = max(1, blockSize)
    }

    package var offset: Int { denseFallbackActive ? (denseFallbackKeys?.dim(2) ?? 0) : (seqLens.max() ?? 0) }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { true }

    package func innerState() -> [MLXArray] {
        if denseFallbackActive { return [denseFallbackKeys, denseFallbackValues].compactMap { $0 } }
        return [kPool, vPool, kScalePool, vScalePool].compactMap { $0 }
    }

    package var state: [MLXArray] {
        get {
            guard let pair = materializedKV() else { return [] }
            return [pair.0, pair.1]
        }
        set {
            reset()
            if newValue.count == 2 { append(keys: newValue[0], values: newValue[1]) }
        }
    }

    package var metaState: [String] {
        get { [format == .e5m2 ? "fp8_e5m2" : "fp8_e4m3", String(blockSize), String(offset)] }
        set {}
    }

    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        guard appendAdmitting(keys: keys, values: values) else { return (keys, values) }
        return materializedKV() ?? (keys, values)
    }

    package func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard appendAdmitting(keys: keys, values: values) else {
            let localMask: MLXFast.ScaledDotProductAttentionMaskMode = queries.dim(2) > 1 ? .causal : .none
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: localMask)
        }
        if !denseFallbackActive, queries.dim(2) == 1, Self.isDecodeMask(mask), let out = decodeStep(queries: queries, scale: scale) {
            fp8DecodeSteps += 1
            if Device.defaultDevice() == .gpu { metalDecodeSteps += 1 }
            return out
        }
        guard let (fullK, fullV) = materializedKV() else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return MLXFast.scaledDotProductAttention(queries: queries, keys: fullK, values: fullV, scale: scale, mask: mask)
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        if denseFallbackActive {
            let trimmed = min(offset, max(0, n))
            guard trimmed > 0 else { return 0 }
            let keep = offset - trimmed
            if keep == 0 {
                denseFallbackKeys = nil
                denseFallbackValues = nil
            } else if let dk = denseFallbackKeys, let dv = denseFallbackValues {
                denseFallbackKeys = dk[0..., 0..., 0 ..< keep, 0...]
                denseFallbackValues = dv[0..., 0..., 0 ..< keep, 0...]
            }
            return trimmed
        }
        guard !seqLens.isEmpty else { return 0 }
        let trimmed = min(offset, max(0, n))
        guard trimmed > 0 else { return 0 }
        for b in 0 ..< seqLens.count {
            seqLens[b] = max(0, seqLens[b] - trimmed)
            let needed = (seqLens[b] + blockSize - 1) / blockSize
            while sequenceBlockIDs[b].count > needed { freeBlocks.append(sequenceBlockIDs[b].removeLast()) }
        }
        return trimmed
    }

    package func copy() -> any KVCache {
        let copy = FP8PagedKVCache(format: format, blockSize: blockSize)
        sharesPool = true
        copy.sharesPool = true
        copy.kPool = kPool
        copy.vPool = vPool
        copy.kScalePool = kScalePool
        copy.vScalePool = vScalePool
        copy.nextBlockID = nextBlockID
        copy.poolCapacity = poolCapacity
        copy.poolReallocationCount = poolReallocationCount
        copy.freeBlocks = freeBlocks
        copy.sequenceBlockIDs = sequenceBlockIDs
        copy.seqLens = seqLens
        copy.numKVHeads = numKVHeads
        copy.headDim = headDim
        copy.lastDType = lastDType
        copy.denseFallbackKeys = denseFallbackKeys
        copy.denseFallbackValues = denseFallbackValues
        copy.denseFallbackActive = denseFallbackActive
        copy.shapeMismatchRejections = shapeMismatchRejections
        copy.fp8DecodeSteps = fp8DecodeSteps
        copy.metalDecodeSteps = metalDecodeSteps
        copy.materializedForCaller = materializedForCaller
        return copy
    }

    package func append(keys: MLXArray, values: MLXArray) {
        _ = appendAdmitting(keys: keys, values: values)
    }

    package func appendAdmitting(keys: MLXArray, values: MLXArray) -> Bool {
        guard keys.ndim == 4, values.ndim == 4, keys.dim(2) == values.dim(2), keys.dim(2) > 0 else { return false }
        let uniform = keys.shape == values.shape
        let matches = seqLens.isEmpty || (keys.dim(0) == seqLens.count && keys.dim(1) == numKVHeads && keys.dim(3) == headDim)
        if denseFallbackActive || !uniform || !matches {
            guard transitionToDenseFallback(keys: keys, values: values) else { return false }
            lastDType = keys.dtype
            return true
        }
        lastDType = keys.dtype
        if seqLens.isEmpty {
            numKVHeads = keys.dim(1)
            headDim = keys.dim(3)
            seqLens = Array(repeating: 0, count: keys.dim(0))
            sequenceBlockIDs = Array(repeating: [], count: keys.dim(0))
        }
        let kQ = FP8PagedKVMetaKernels.quantizeToFP8(keys, format: format)
        let vQ = FP8PagedKVMetaKernels.quantizeToFP8(values, format: format)
        for b in 0 ..< seqLens.count {
            writeSequence(batchIndex: b, incomingLen: keys.dim(2), kQ: kQ, vQ: vQ)
        }
        return true
    }

    package func cacheView() -> FP8PagedKVCacheView? {
        guard !denseFallbackActive, let kp = kPool, let vp = vPool, let ksp = kScalePool, let vsp = vScalePool,
              offset > 0, !seqLens.isEmpty else { return nil }
        let maxBlocks = max(1, sequenceBlockIDs.map(\.count).max() ?? 1)
        let batch = seqLens.count
        var flatTable = [Int32](repeating: 0, count: batch * maxBlocks)
        for b in 0 ..< batch {
            for i in 0 ..< sequenceBlockIDs[b].count { flatTable[b * maxBlocks + i] = sequenceBlockIDs[b][i] }
        }
        return FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: kp, scales: ksp),
            values: FP8KVPlane(pool: vp, scales: vsp),
            blockTables: MLXArray(flatTable, [batch, maxBlocks]),
            seqLens: MLXArray(seqLens.map(Int32.init), [batch]),
            format: format
        )
    }

    package func decodeStep(queries: MLXArray, scale: Float) -> MLXArray? {
        guard queries.ndim == 4, queries.dim(2) == 1, let view = cacheView() else { return nil }
        return FP8PagedKVMetaKernels.pagedDecodeSDPA(q: queries.squeezed(axis: 2), cache: view, scale: scale)?.expandedDimensions(axis: 2)
    }

    package static func replacingFullAttention(
        _ caches: [any KVCache],
        format: FP8KVFormat,
        blockSize: Int = defaultBlockSize
    ) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? FP8PagedKVCache(format: format, blockSize: blockSize) : $0 }
    }

    package static func modelAttendsThroughCache(_ model: any LanguageModel, format: FP8KVFormat) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), format: format)
        let probes = caches.compactMap { $0 as? FP8PagedKVCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else { return false }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller && !$0.denseFallbackActive }
    }
}

extension FP8PagedKVCache {
    private static func isDecodeMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private func reset() {
        kPool = nil
        vPool = nil
        kScalePool = nil
        vScalePool = nil
        nextBlockID = 0
        sharesPool = false
        poolCapacity = 0
        poolReallocationCount = 0
        freeBlocks = []
        sequenceBlockIDs = []
        seqLens = []
        numKVHeads = 0
        headDim = 0
        denseFallbackKeys = nil
        denseFallbackValues = nil
        denseFallbackActive = false
        shapeMismatchRejections = 0
    }

    private func matchesShape(_ existing: (MLXArray, MLXArray), keys: MLXArray, values: MLXArray) -> Bool {
        existing.0.ndim == 4 && existing.1.ndim == 4
            && existing.0.dim(0) == keys.dim(0) && existing.0.dim(1) == keys.dim(1) && existing.0.dim(3) == keys.dim(3)
            && existing.1.dim(0) == values.dim(0) && existing.1.dim(1) == values.dim(1) && existing.1.dim(3) == values.dim(3)
    }

    private func transitionToDenseFallback(keys: MLXArray, values: MLXArray) -> Bool {
        let existing = denseFallbackActive
            ? (denseFallbackKeys.flatMap { dk in denseFallbackValues.map { (dk, $0) } })
            : materializedKV()
        if let existing, !matchesShape(existing, keys: keys, values: values) {
            shapeMismatchRejections += 1
            return false
        }
        kPool = nil
        vPool = nil
        kScalePool = nil
        vScalePool = nil
        freeBlocks = []
        sequenceBlockIDs = []
        seqLens = []
        nextBlockID = 0
        sharesPool = false
        poolCapacity = 0
        denseFallbackActive = true
        if let existing {
            denseFallbackKeys = concatenated([existing.0, keys], axis: 2)
            denseFallbackValues = concatenated([existing.1, values], axis: 2)
        } else {
            denseFallbackKeys = keys
            denseFallbackValues = values
        }
        return true
    }

    private func ensurePoolCapacity(for blockID: Int) {
        guard blockID >= poolCapacity else { return }
        let newCap = max(Self.initialPoolBlocks, max(poolCapacity * 2, blockID + 1))
        let add = newCap - poolCapacity
        let zK = MLXArray.zeros([add, blockSize, numKVHeads, headDim], dtype: .uint8)
        let zV = MLXArray.zeros([add, blockSize, numKVHeads, headDim], dtype: .uint8)
        let zKS = MLXArray.ones([add, blockSize, numKVHeads], dtype: .float32)
        let zVS = MLXArray.ones([add, blockSize, numKVHeads], dtype: .float32)
        kPool = kPool.map { concatenated([$0, zK], axis: 0) } ?? zK
        vPool = vPool.map { concatenated([$0, zV], axis: 0) } ?? zV
        kScalePool = kScalePool.map { concatenated([$0, zKS], axis: 0) } ?? zKS
        vScalePool = vScalePool.map { concatenated([$0, zVS], axis: 0) } ?? zVS
        sharesPool = false
        poolCapacity = newCap
        poolReallocationCount += 1
    }

    private func allocateBlock() -> Int {
        if let reused = freeBlocks.popLast() { return Int(reused) }
        let id = nextBlockID
        nextBlockID += 1
        ensurePoolCapacity(for: id)
        return id
    }

    private func writeSequence(
        batchIndex b: Int,
        incomingLen: Int,
        kQ: (codes: MLXArray, scales: MLXArray),
        vQ: (codes: MLXArray, scales: MLXArray)
    ) {
        var pos = 0
        while pos < incomingLen {
            let tokenIdx = seqLens[b] + pos
            let logical = tokenIdx / blockSize
            let slot = tokenIdx % blockSize
            while sequenceBlockIDs[b].count <= logical { sequenceBlockIDs[b].append(Int32(allocateBlock())) }
            let phys = Int(sequenceBlockIDs[b][logical])
            let take = min(blockSize - slot, incomingLen - pos)
            if let kp = kPool, let vp = vPool, let ksp = kScalePool, let vsp = vScalePool {
                let (tk, tv, tks, tvs) = sharesPool ? (kp + 0, vp + 0, ksp + 0, vsp + 0) : (kp, vp, ksp, vsp)
                sharesPool = false
                tk[phys, slot ..< (slot + take), 0..., 0...] = kQ.codes[b, pos ..< (pos + take), 0..., 0...]
                tv[phys, slot ..< (slot + take), 0..., 0...] = vQ.codes[b, pos ..< (pos + take), 0..., 0...]
                tks[phys, slot ..< (slot + take), 0...] = kQ.scales[b, pos ..< (pos + take), 0...]
                tvs[phys, slot ..< (slot + take), 0...] = vQ.scales[b, pos ..< (pos + take), 0...]
                kPool = tk
                vPool = tv
                kScalePool = tks
                vScalePool = tvs
            }
            pos += take
        }
        seqLens[b] += incomingLen
    }

    private func materializedKV() -> (MLXArray, MLXArray)? {
        if denseFallbackActive {
            guard let dk = denseFallbackKeys, let dv = denseFallbackValues else { return nil }
            return (dk, dv)
        }
        guard offset > 0, !seqLens.isEmpty, let kp = kPool, let vp = vPool, let ksp = kScalePool, let vsp = vScalePool else { return nil }
        var kSeqs: [MLXArray] = []
        var vSeqs: [MLXArray] = []
        for b in 0 ..< seqLens.count {
            let len = seqLens[b]
            let ids = MLXArray(Array(sequenceBlockIDs[b].prefix((len + blockSize - 1) / blockSize)))
            let kC = kp.take(ids, axis: 0).reshaped([-1, numKVHeads, headDim])[0 ..< len].expandedDimensions(axis: 0)
            let vC = vp.take(ids, axis: 0).reshaped([-1, numKVHeads, headDim])[0 ..< len].expandedDimensions(axis: 0)
            let kS = ksp.take(ids, axis: 0).reshaped([-1, numKVHeads])[0 ..< len].expandedDimensions(axis: 0)
            let vS = vsp.take(ids, axis: 0).reshaped([-1, numKVHeads])[0 ..< len].expandedDimensions(axis: 0)
            kSeqs.append(FP8PagedKVMetaKernels.dequantizeFromFP8(codes: kC, scales: kS, format: format, dtype: lastDType))
            vSeqs.append(FP8PagedKVMetaKernels.dequantizeFromFP8(codes: vC, scales: vS, format: format, dtype: lastDType))
        }
        return (concatenated(kSeqs, axis: 0), concatenated(vSeqs, axis: 0))
    }
}
