import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum MuseGlimmerParityAffineKernel {
    package static let maxParityRows = 32
    package static let supportedBits: Set<Int> = [3, 4, 6, 8]
    package static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let rowsPerSimdgroup = 4

    package static func matmulIfEligible(
        _ x: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        bits: Int,
        groupSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supportedBits.contains(bits),
              supportedGroupSizes.contains(groupSize),
              x.ndim >= 1, x.size > 0,
              weight.ndim == 2, weight.dtype == .uint32,
              scales.ndim == 2, biases.ndim == 2,
              supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(scales.dtype),
              supportedDTypes.contains(biases.dtype)
        else { return nil }
        let inputs = x.dim(-1)
        let outputs = weight.dim(0)
        guard inputs > 0, outputs > 0, inputs.isMultiple(of: groupSize), (inputs * bits).isMultiple(of: 32) else {
            return nil
        }
        let rows = x.size / inputs
        guard (1 ... maxParityRows).contains(rows),
              outputs <= Int(Int32.max), inputs <= Int(Int32.max),
              weight.dim(1) == (inputs * bits) / 32,
              scales.shape == [outputs, inputs / groupSize],
              biases.shape == [outputs, inputs / groupSize]
        else { return nil }
        let mTile = rowTile(for: rows)
        let simdgroups = (outputs + rowsPerSimdgroup - 1) / rowsPerSimdgroup
        let shapes = MLXArray([Int32(rows), Int32(outputs), Int32(inputs), Int32(0), 0, 0, 0, 0])
        let out = MuseGlimmerParityAffineMSL.affineKernel(
            [x.reshaped(rows, inputs), weight, scales, biases, shapes],
            template: [("T", x.dtype), ("BITS", bits), ("G", groupSize), ("MT", mTile)],
            grid: (32, 2 * ((simdgroups + 1) / 2), (rows + mTile - 1) / mTile),
            threadGroup: (32, 2, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(Array(x.shape.dropLast()) + [outputs])
    }

    package static func denseMatmulIfEligible(_ x: MLXArray, weight: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 1, x.size > 0, weight.ndim == 2,
              supportedDTypes.contains(x.dtype), supportedDTypes.contains(weight.dtype)
        else { return nil }
        let inputs = x.dim(-1)
        let outputs = weight.dim(0)
        guard inputs > 0, outputs > 0, weight.dim(1) == inputs,
              outputs <= Int(Int32.max), inputs <= Int(Int32.max)
        else { return nil }
        let rows = x.size / inputs
        guard (1 ... maxParityRows).contains(rows) else { return nil }
        let mTile = rowTile(for: rows)
        let simdgroups = (outputs + rowsPerSimdgroup - 1) / rowsPerSimdgroup
        let shapes = MLXArray([Int32(rows), Int32(outputs), Int32(inputs), Int32(0), 0, 0, 0, 0])
        let out = MuseGlimmerParityAffineMSL.denseHeadKernel(
            [x.reshaped(rows, inputs), weight, shapes],
            template: [("T", x.dtype), ("MT", mTile)],
            grid: (32, 2 * ((simdgroups + 1) / 2), (rows + mTile - 1) / mTile),
            threadGroup: (32, 2, 1),
            outputShapes: [[rows, outputs]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(Array(x.shape.dropLast()) + [outputs])
    }

    package static func projectHeadIfEligible(
        _ hidden: MLXArray,
        lmHead: Linear?,
        embedTokens: Embedding
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else { return nil }
        if let head = lmHead {
            if let macaq = MuseGlimmerMACaQSupport.projectSingle(hidden, using: head) { return macaq }
            if let q = head as? QuantizedLinear,
               type(of: q) == QuantizedLinear.self || q is SmallMQuantizedLinear,
               q.mode == .affine, q.globalScale == nil, q.bias?.dtype != .float64,
               let biases = q.biases,
               let raw = matmulIfEligible(hidden, weight: q.weight, scales: q.scales, biases: biases, bits: q.bits, groupSize: q.groupSize) {
                return q.bias.map { raw + $0 } ?? raw
            }
            if type(of: head) == Linear.self, head.bias?.dtype != .float64,
               let raw = denseMatmulIfEligible(hidden, weight: head.weight) {
                return head.bias.map { raw + $0 } ?? raw
            }
            return nil
        }
        if let qEmb = embedTokens as? QuantizedEmbedding,
           type(of: qEmb) == QuantizedEmbedding.self || qEmb is SmallMQuantizedEmbedding,
           qEmb.mode == .affine, qEmb.globalScale == nil, let biases = qEmb.biases {
            return matmulIfEligible(hidden, weight: qEmb.weight, scales: qEmb.scales, biases: biases, bits: qEmb.bits, groupSize: qEmb.groupSize)
        }
        if type(of: embedTokens) == Embedding.self {
            return denseMatmulIfEligible(hidden, weight: embedTokens.weight)
        }
        return nil
    }

    private static func rowTile(for rows: Int) -> Int {
        if rows <= 1 { return 1 }
        if rows <= 2 { return 2 }
        return rows <= 4 ? 4 : 8
    }
}

package enum MuseGlimmerParityAttention {
    private static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let headsPerTG = 4
    private static let nsg = 4
    private static let targetTGs = 160
    private static let maxSplits = 32
    private static let minTokensPerSplit = 32

    private struct CacheStepView {
        let keys: MLXArray
        let values: MLXArray
        let keyPositions: MLXArray
        let queryPositions: MLXArray
        let validLengths: MLXArray
        let kLimits: [Int]
        let windowArg: Int32
    }

    package static func attendCompiledStep(
        attention: MuseGlimmerTextAttention,
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        context: MuseGlimmerLayerStepContext
    ) -> MLXArray {
        let spec = MuseGlimmerGQAAttentionSpec(scale: attention.scale, windowSize: attention.isSliding ? attention.slidingWindow : nil)
        guard context.standardCausalMask, context.probe == nil, let cache = context.cache,
              Device.defaultDevice() == .gpu,
              queries.ndim == 4, keys.ndim == 4, values.ndim == 4,
              queries.dim(0) == 1, keys.dim(0) == 1, values.shape == keys.shape,
              supportedDTypes.contains(queries.dtype), keys.dtype == queries.dtype, values.dtype == queries.dtype
        else {
            return attention.attend(queries: queries, keys: keys, values: values, mask: context.mask, cache: context.cache)
        }
        let queryLen = queries.dim(2)
        let headDim = queries.dim(3)
        let numHeads = queries.dim(1)
        let numKVHeads = keys.dim(1)
        guard (1 ... MuseGlimmerFusedLinearGroup.defaultMaxFusedRows).contains(queryLen),
              keys.dim(2) == queryLen, numKVHeads > 0, numHeads.isMultiple(of: numKVHeads),
              headDim > 0, headDim <= 128, spec.scale.isFinite
        else {
            return attention.attend(queries: queries, keys: keys, values: values, mask: context.mask, cache: context.cache)
        }
        let is16to1 = numHeads == numKVHeads * MuseGlimmerGQAAttentionKernel.requiredGQARatio && (headDim == 64 || headDim == 128)
        if is16to1 && queryLen == 1 {
            return MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, spec: spec, mask: context.mask
            )
        }
        guard let stepView = appendCacheView(cache: cache, keys: keys, values: values, queryLen: queryLen, spec: spec) else {
            return MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, spec: spec, mask: context.mask
            )
        }
        let out = is16to1
            ? dispatchSplitKV16to1Verify(queries: queries, view: stepView, scale: spec.scale)
            : dispatchSmallParity(queries: queries, view: stepView, scale: spec.scale)
        if is16to1, let swa = cache as? MuseGlimmerSWACache { swa.recordFastDecodeHit() }
        return out
    }

    private static func appendCacheView(
        cache: KVCache,
        keys: MLXArray,
        values: MLXArray,
        queryLen: Int,
        spec: MuseGlimmerGQAAttentionSpec
    ) -> CacheStepView? {
        if let swa = cache as? MuseGlimmerSWACache {
            return appendSWACacheView(swa: swa, keys: keys, values: values, queryLen: queryLen, spec: spec)
        }
        if type(of: cache) == KVCacheSimple.self, let simple = cache as? KVCacheSimple {
            return appendSimpleCacheView(simple: simple, keys: keys, values: values, queryLen: queryLen, spec: spec)
        }
        return nil
    }

    private static func appendSWACacheView(
        swa: MuseGlimmerSWACache,
        keys: MLXArray,
        values: MLXArray,
        queryLen: Int,
        spec: MuseGlimmerGQAAttentionSpec
    ) -> CacheStepView? {
        guard queryLen <= swa.maxVerifyTokens else { return nil }
        let prevCap = swa.decodeBuffers?.keys.dim(2) ?? 0
        let prevOffset = swa.offset
        let prevValid = swa.retainedKeyCount
        let wasWrapped = prevCap > 0 && prevCap == swa.ringCapacity && swa.activeScanLength == swa.ringCapacity
        guard let view = swa.appendForDecode(keys: keys, values: values) else { return nil }
        let bufCap = view.keys.dim(2)
        let effWin = spec.windowSize.map { min($0, swa.window) } ?? swa.window
        let winArg: Int32 = effWin > Int(Int32.max) ? -1 : Int32(effWin)
        let grewDuringStep = prevCap > 0 && !wasWrapped && bufCap > prevCap
        var qPos: [Int32] = []
        var vLens: [Int32] = []
        var kLims: [Int] = []
        qPos.reserveCapacity(queryLen); vLens.reserveCapacity(queryLen); kLims.reserveCapacity(queryLen)
        for t in 0 ..< queryLen {
            qPos.append(Int32(prevOffset + t))
            vLens.append(Int32(wasWrapped ? bufCap : min(bufCap, prevValid + t + 1)))
            kLims.append((grewDuringStep && prevValid + t + 1 <= prevCap) ? prevCap : bufCap)
        }
        return CacheStepView(
            keys: view.keys, values: view.values, keyPositions: view.positions.keyPositions,
            queryPositions: MLXArray(qPos), validLengths: MLXArray(vLens), kLimits: kLims, windowArg: winArg
        )
    }

    private static func appendSimpleCacheView(
        simple: KVCacheSimple,
        keys: MLXArray,
        values: MLXArray,
        queryLen: Int,
        spec: MuseGlimmerGQAAttentionSpec
    ) -> CacheStepView? {
        guard simple.offset <= Int(Int32.max) - queryLen else { return nil }
        let (cachedK, cachedV) = simple.update(keys: keys, values: values)
        let seqLen = cachedK.dim(2)
        let prevLen = max(0, seqLen - queryLen)
        let startPos = max(0, simple.offset - seqLen)
        let winArg: Int32 = spec.windowSize.map { $0 > Int(Int32.max) ? -1 : Int32(max(0, $0)) } ?? -1
        let qPos = (0 ..< queryLen).map { Int32(max(0, simple.offset - queryLen + $0)) }
        let vLens = (0 ..< queryLen).map { Int32(prevLen + $0 + 1) }
        let kLims = (0 ..< queryLen).map { prevLen + $0 + 1 }
        let kPos = MLXArray(Int32(startPos) ..< Int32(startPos + seqLen))
        return CacheStepView(
            keys: cachedK, values: cachedV, keyPositions: kPos,
            queryPositions: MLXArray(qPos), validLengths: MLXArray(vLens), kLimits: kLims, windowArg: winArg
        )
    }

    private static func dispatchSplitKV16to1Verify(queries: MLXArray, view: CacheStepView, scale: Float) -> MLXArray {
        let (numHeads, queryLen, headDim) = (queries.dim(1), queries.dim(2), queries.dim(3))
        let (numKVHeads, keyBufLen) = (view.keys.dim(1), view.keys.dim(2))
        let totalGroups = numKVHeads * (MuseGlimmerGQAAttentionKernel.requiredGQARatio / headsPerTG)
        let splitsArr = view.kLimits.map { Int32(computeSplits(totalGroups: totalGroups, keyLen: $0)) }
        let maxNS = max(1, Int(splitsArr.max() ?? 1))
        let shapes = MLXArray([Int32(queryLen), Int32(numHeads), Int32(numKVHeads), Int32(keyBufLen), Int32(maxNS), view.windowArg, 0, 0])
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        let kLimitsArr = MLXArray(view.kLimits.map(Int32.init))
        let splitsTensor = MLXArray(splitsArr)
        let tg = nsg * 32
        let parts = MuseGlimmerParityAttentionMSL.verify16Pass1Kernel(
            [queries, view.keys, view.values, view.queryPositions, view.keyPositions, view.validLengths, kLimitsArr, splitsTensor, shapes, params],
            template: [("T", queries.dtype), ("HEAD_DIM", headDim), ("G_TG", headsPerTG), ("NSG", nsg)],
            grid: (tg, totalGroups, queryLen * maxNS),
            threadGroup: (tg, 1, 1),
            outputShapes: [[queryLen, numHeads, maxNS], [queryLen, numHeads, maxNS], [queryLen, numHeads, maxNS, headDim]],
            outputDTypes: [.float32, .float32, .float32]
        )
        return MuseGlimmerParityAttentionMSL.verify16Pass2Kernel(
            [parts[0], parts[1], parts[2], splitsTensor, shapes],
            template: [("T", queries.dtype), ("HEAD_DIM", headDim)],
            grid: (32, numHeads, queryLen),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, numHeads, queryLen, headDim]],
            outputDTypes: [queries.dtype]
        )[0]
    }

    private static func dispatchSmallParity(queries: MLXArray, view: CacheStepView, scale: Float) -> MLXArray {
        let (numHeads, queryLen, headDim) = (queries.dim(1), queries.dim(2), queries.dim(3))
        let (numKVHeads, keyBufLen) = (view.keys.dim(1), view.keys.dim(2))
        let shapes = MLXArray([Int32(queryLen), Int32(numHeads), Int32(numKVHeads), Int32(keyBufLen), view.windowArg, 0, 0, 0])
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        return MuseGlimmerParityAttentionMSL.smallParityKernel(
            [queries, view.keys, view.values, view.queryPositions, view.keyPositions, view.validLengths, shapes, params],
            template: [("T", queries.dtype), ("HEAD_DIM", headDim)],
            grid: (32, numHeads, queryLen),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, numHeads, queryLen, headDim]],
            outputDTypes: [queries.dtype]
        )[0]
    }

    private static func computeSplits(totalGroups: Int, keyLen: Int) -> Int {
        let baseTGs = max(1, totalGroups)
        let ideal = max(1, (targetTGs + baseTGs - 1) / baseTGs)
        let byTokens = max(1, (keyLen + minTokensPerSplit - 1) / minTokensPerSplit)
        return min(maxSplits, max(1, min(ideal, byTokens)))
    }
}

extension MuseGlimmerTextModel {
    package func projectRawLogits(_ hidden: MLXArray) -> MLXArray {
        if !training,
           let fast = MuseGlimmerParityAffineKernel.projectHeadIfEligible(hidden, lmHead: lmHead, embedTokens: model.embedTokens) {
            return fast
        }
        return lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }

    package func projectLogitsForTextCall(_ hidden: MLXArray, emitMTP: Bool, allowCompiled: Bool) -> MLXArray {
        if emitMTP, !training, hidden.ndim == 3, hidden.dim(1) > MuseGlimmerParityAffineKernel.maxParityRows {
            return projectLogits(hidden[.ellipsis, (-1)..., 0...], allowCompiled: allowCompiled)
        }
        return projectLogits(hidden, allowCompiled: allowCompiled)
    }
}
