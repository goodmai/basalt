import Foundation
import MLX
import MLXLMCommon

package enum FlashAttentionD512Metal {
    package struct Config: Sendable, Equatable {
        package var scale: Float
        package var causalOffset: Int?
        package var logitSoftcap: Float?
        package var slidingWindow: Int?

        package init(
            scale: Float,
            causalOffset: Int? = nil,
            logitSoftcap: Float? = nil,
            slidingWindow: Int? = nil
        ) {
            self.scale = scale
            self.causalOffset = causalOffset
            self.logitSoftcap = logitSoftcap
            self.slidingWindow = slidingWindow
        }
    }

    package struct TileGeometry: Sendable, Equatable {
        package let blockQ: Int
        package let blockK: Int
        package let softmaxThreads: Int
        package let accumThreads: Int
        package let scoreTileBytes: Int
    }

    private struct ResolvedMask {
        let doCausal: Bool
        let hasMask: Bool
        let boolMask: Bool
        let array: MLXArray?
    }

    private struct BlockContext {
        let keys: MLXArray
        let values: MLXArray
        let resolved: ResolvedMask
        let causalOffset: Int
        let scale: Float
        let softcap: Float?
        let slidingWindow: Int?
        let blockK: Int
        let gqa: Int
    }

    private struct SoftmaxRequest {
        let scores: MLXArray
        let mask: ResolvedMask
        let mIn: MLXArray
        let lIn: MLXArray
        let qStart: Int
        let kStart: Int
        let causalOffset: Int
        let scale: Float
        let softcap: Float?
        let slidingWindow: Int?
        let firstTile: Bool
        let singleTile: Bool
    }

    private struct SoftmaxResult {
        let probs: MLXArray
        let mOut: MLXArray
        let lOut: MLXArray
        let alpha: MLXArray
    }

    package static let headDim = 512
    package static let maxThreadgroupMemoryBytes = 32_768
    package static let maxScoreTileBytes = 16 << 20
    package static let maxBlockK = 2_048
    package static let minPrefillQueryLength = 2
    package static let softmaxThreads = 256
    package static let accumThreads = 128

    package static func isKEqualsV(keys: MLXArray, values: MLXArray) -> Bool {
        keys === values
    }

    package static func tileGeometry(
        dtype: DType,
        qLen: Int,
        qHeads: Int = 16
    ) -> TileGeometry {
        let elemBytes = dtype == .float32 ? 4 : 2
        let blockQ: Int
        if qLen <= 128 {
            blockQ = max(qLen, 1)
        } else if qLen <= 512 {
            blockQ = 128
        } else {
            blockQ = 256
        }
        let maxKForDType = dtype == .float32 ? 1_024 : maxBlockK
        let rowBytes = max(qHeads, 1) * blockQ * elemBytes
        let budgetK = max(256, (maxScoreTileBytes / max(rowBytes, 1)) / 256 * 256)
        let blockK = min(maxKForDType, budgetK)
        return TileGeometry(
            blockQ: blockQ,
            blockK: blockK,
            softmaxThreads: softmaxThreads,
            accumThreads: accumThreads,
            scoreTileBytes: rowBytes * blockK
        )
    }

    package static func threadgroupMemoryBytes(
        dtype: DType,
        qLen: Int,
        qHeads: Int = 16
    ) -> Int {
        _ = (dtype, qLen, qHeads)
        return 16 * MemoryLayout<Float>.size
    }

    package static func shouldDispatch(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        nax: Bool = PrefillAttentionScratch.deviceHasNAX
    ) -> Bool {
        guard !nax,
              queries.ndim == 4,
              queries.dim(2) >= minPrefillQueryLength,
              queries.dim(3) == headDim
        else {
            return false
        }
        return isEligible(queries: queries, keys: keys, values: values, mask: mask)
    }

    package static func isEligible(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard hasValidShapesAndDTypes(queries: queries, keys: keys, values: values) else {
            return false
        }
        let targetShape = [queries.dim(0), queries.dim(1), queries.dim(2), keys.dim(2)]
        return resolveMask(mask, targetShape: targetShape) != nil
    }

    package static func attention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray? {
        attention(queries: queries, keys: keys, values: values, mask: mask, config: Config(scale: scale))
    }

    package static func attention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        config: Config
    ) -> MLXArray? {
        guard hasValidShapesAndDTypes(queries: queries, keys: keys, values: values) else {
            return nil
        }
        let (batch, qHeads, qLen) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let (kvHeads, kLen) = (keys.dim(1), keys.dim(2))
        let targetShape = [batch, qHeads, qLen, kLen]
        guard let resolved = resolveMask(mask, targetShape: targetShape) else {
            return nil
        }
        if batch == 0 || qHeads == 0 || kvHeads == 0 || qLen == 0 || kLen == 0 {
            return MLXArray.zeros([batch, qHeads, qLen, headDim], dtype: queries.dtype)
        }
        let geom = tileGeometry(dtype: queries.dtype, qLen: qLen, qHeads: qHeads)
        let ctx = BlockContext(
            keys: keys,
            values: values,
            resolved: resolved,
            causalOffset: config.causalOffset ?? (kLen - qLen),
            scale: config.scale,
            softcap: resolvedSoftcap(config.logitSoftcap),
            slidingWindow: resolvedSlidingWindow(config.slidingWindow),
            blockK: geom.blockK,
            gqa: qHeads / kvHeads
        )
        let qBlocks = (qLen + geom.blockQ - 1) / geom.blockQ
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(qBlocks)
        for qBlockIdx in 0 ..< qBlocks {
            let qStart = qBlockIdx * geom.blockQ
            let qEnd = min(qStart + geom.blockQ, qLen)
            let qSlice = queries[0..., 0..., qStart ..< qEnd, 0...]
            let blockOut = attendQueryBlock(qSlice: qSlice, qStart: qStart, ctx: ctx)
            outputs.append(blockOut)
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }
}

extension FlashAttentionD512Metal {
    private static func attendQueryBlock(
        qSlice: MLXArray,
        qStart: Int,
        ctx: BlockContext
    ) -> MLXArray {
        let (batch, qHeads, qRows) = (qSlice.dim(0), qSlice.dim(1), qSlice.dim(2))
        let (kvHeads, kLen) = (ctx.keys.dim(1), ctx.keys.dim(2))
        let kLimit = ctx.resolved.doCausal ? max(0, min(kLen, ctx.causalOffset + qStart + qRows)) : kLen
        let kMin = ctx.slidingWindow.map { max(0, ctx.causalOffset + qStart + 1 - $0) } ?? 0
        let kSpan = kLimit - kMin
        if kSpan <= 0 {
            return MLXArray.zeros([batch, qHeads, qRows, headDim], dtype: qSlice.dtype)
        }
        let qGQA = qSlice.reshaped([batch, kvHeads, ctx.gqa * qRows, headDim])
        let kTiles = (kSpan + ctx.blockK - 1) / ctx.blockK
        let isSingleTile = kTiles == 1
        var mRun = MLXArray.zeros([8], dtype: .float32)
        var lRun = mRun
        var oAcc: MLXArray?
        for tileIdx in 0 ..< kTiles {
            let kStart = kMin + tileIdx * ctx.blockK
            let kEnd = min(kStart + ctx.blockK, kLimit)
            let kCols = kEnd - kStart
            let kSlice = ctx.keys[0..., 0..., kStart ..< kEnd, 0...]
            let vSlice = (ctx.keys === ctx.values) ? kSlice : ctx.values[0..., 0..., kStart ..< kEnd, 0...]
            let scores = MLX.matmul(qGQA, kSlice.transposed(0, 1, 3, 2))
                .reshaped([batch, qHeads, qRows, kCols])
            let soft = runTileSoftmax(SoftmaxRequest(
                scores: scores, mask: ctx.resolved, mIn: mRun, lIn: lRun,
                qStart: qStart, kStart: kStart, causalOffset: ctx.causalOffset,
                scale: ctx.scale, softcap: ctx.softcap, slidingWindow: ctx.slidingWindow,
                firstTile: tileIdx == 0, singleTile: isSingleTile
            ))
            let pv = MLX.matmul(soft.probs.reshaped([batch, kvHeads, ctx.gqa * qRows, kCols]), vSlice)
                .reshaped([batch, qHeads, qRows, headDim])
            if isSingleTile {
                return pv
            }
            mRun = soft.mOut
            lRun = soft.lOut
            oAcc = mergeTileOutput(
                prev: oAcc, pv: pv, alpha: soft.alpha, lCur: lRun, mCur: mRun, finalTile: tileIdx == kTiles - 1
            )
        }
        return oAcc ?? MLXArray.zeros([batch, qHeads, qRows, headDim], dtype: qSlice.dtype)
    }

    private static func mergeTileOutput(
        prev: MLXArray?,
        pv: MLXArray,
        alpha: MLXArray,
        lCur: MLXArray,
        mCur: MLXArray,
        finalTile: Bool
    ) -> MLXArray {
        guard let prev else {
            return pv.asType(.float32)
        }
        let totalRows = prev.dim(0) * prev.dim(1) * prev.dim(2)
        let shapes = MLXArray([
            Int32(totalRows), Int32(headDim), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0),
        ])
        let outDType: DType = finalTile ? pv.dtype : .float32
        return Self.accumOMetalKernel(
            [prev, pv, alpha, lCur, mCur, shapes],
            template: [("T", pv.dtype), ("OUT_T", outDType), ("FINAL_TILE", finalTile)],
            grid: (accumThreads, totalRows, 1),
            threadGroup: (accumThreads, 1, 1),
            outputShapes: [pv.shape],
            outputDTypes: [outDType]
        )[0]
    }

    private static func runTileSoftmax(_ req: SoftmaxRequest) -> SoftmaxResult {
        let (batch, qHeads, qRows, kCols) = (
            req.scores.dim(0), req.scores.dim(1), req.scores.dim(2), req.scores.dim(3)
        )
        let totalRows = batch * qHeads * qRows
        let maskSlice: MLXArray
        if req.mask.hasMask, let fullMask = req.mask.array {
            maskSlice = fullMask[0..., 0..., req.qStart ..< (req.qStart + qRows), req.kStart ..< (req.kStart + kCols)]
        } else {
            maskSlice = MLXArray.zeros([8], dtype: .float32)
        }
        let params = MLXArray([
            req.scale,
            req.softcap ?? 0,
            Float(0), Float(0), Float(0), Float(0), Float(0), Float(0),
        ])
        let shapes = MLXArray([
            Int32(totalRows), Int32(kCols), Int32(qRows), Int32(req.qStart),
            Int32(req.kStart), Int32(req.causalOffset), Int32(qHeads), Int32(req.slidingWindow ?? 0),
        ])
        let stateShape = req.singleTile ? [1] : [totalRows]
        let alphaShape = (req.singleTile || req.firstTile) ? [1] : [totalRows]
        let template: [(String, any KernelTemplateArg)] = [
            ("T", req.scores.dtype),
            ("M", req.mask.hasMask ? maskSlice.dtype : .float32),
            ("DO_CAUSAL", req.mask.doCausal),
            ("HAS_MASK", req.mask.hasMask),
            ("BOOL_MASK", req.mask.boolMask),
            ("HAS_SOFTCAP", req.softcap != nil),
            ("HAS_WINDOW", req.slidingWindow != nil),
            ("FIRST_TILE", req.firstTile),
            ("SINGLE_TILE", req.singleTile),
        ]
        let outs = Self.tileSoftmaxMetalKernel(
            [req.scores, maskSlice, req.mIn, req.lIn, params, shapes],
            template: template,
            grid: (softmaxThreads, totalRows, 1),
            threadGroup: (softmaxThreads, 1, 1),
            outputShapes: [[batch, qHeads, qRows, kCols], stateShape, stateShape, alphaShape],
            outputDTypes: [req.scores.dtype, .float32, .float32, .float32]
        )
        return SoftmaxResult(probs: outs[0], mOut: outs[1], lOut: outs[2], alpha: outs[3])
    }
}

extension FlashAttentionD512Metal {
    private static func resolvedSoftcap(_ raw: Float?) -> Float? {
        guard let cap = raw, cap.isFinite, cap > 0 else { return nil }
        return cap
    }

    private static func resolvedSlidingWindow(_ raw: Int?) -> Int? {
        guard let window = raw, window > 0 else { return nil }
        return window
    }

    private static func hasValidShapesAndDTypes(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray
    ) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4 else { return false }
        guard queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim else {
            return false
        }
        guard queries.dim(0) == keys.dim(0), keys.dim(0) == values.dim(0),
              keys.dim(1) == values.dim(1), keys.dim(2) == values.dim(2)
        else {
            return false
        }
        let (qHeads, kvHeads) = (queries.dim(1), keys.dim(1))
        guard qHeads > 0, kvHeads > 0, qHeads % kvHeads == 0 else { return false }
        guard queries.dtype == keys.dtype, keys.dtype == values.dtype else { return false }
        return queries.dtype == .bfloat16 || queries.dtype == .float16 || queries.dtype == .float32
    }

    private static func resolveMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        targetShape: [Int]
    ) -> ResolvedMask? {
        switch mask {
        case .none:
            return ResolvedMask(doCausal: false, hasMask: false, boolMask: false, array: nil)
        case .causal:
            return ResolvedMask(doCausal: true, hasMask: false, boolMask: false, array: nil)
        case .array(let arr):
            return resolveArrayMask(arr, targetShape: targetShape)
        case .arrays(let list):
            if list.isEmpty {
                return ResolvedMask(doCausal: false, hasMask: false, boolMask: false, array: nil)
            }
            guard list.count == 1 else { return nil }
            return resolveArrayMask(list[0], targetShape: targetShape)
        }
    }

    private static func resolveArrayMask(_ arr: MLXArray, targetShape: [Int]) -> ResolvedMask? {
        let boolMask: Bool
        switch arr.dtype {
        case .bool:
            boolMask = true
        case .float32, .bfloat16, .float16:
            boolMask = false
        default:
            return nil
        }
        guard arr.ndim <= 4 else { return nil }
        let padded = arr.ndim < 4
            ? arr.reshaped([Int](repeating: 1, count: 4 - arr.ndim) + arr.shape)
            : arr
        guard zip(padded.shape, targetShape).allSatisfy({ $0 == 1 || $0 == $1 }) else {
            return nil
        }
        let empty = targetShape.contains(0)
        let resolvedArray = empty ? nil : MLX.broadcast(padded, to: targetShape)
        return ResolvedMask(doCausal: false, hasMask: true, boolMask: boolMask, array: resolvedArray)
    }
}
