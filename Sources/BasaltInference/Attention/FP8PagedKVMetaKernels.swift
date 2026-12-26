import BasaltCore
import Foundation
import MLX

package enum FP8KVFormat: Int32, Sendable, CaseIterable, Equatable {
    case e4m3fn = 0
    case e5m2 = 1

    package var maxFinite: Float {
        switch self {
        case .e4m3fn: 448.0
        case .e5m2: 57_344.0
        }
    }
}

package struct FP8KVPlane {
    package let pool: MLXArray
    package let scales: MLXArray

    package init(pool: MLXArray, scales: MLXArray) {
        self.pool = pool
        self.scales = scales
    }
}

package struct FP8PagedKVCacheView {
    package let keys: FP8KVPlane
    package let values: FP8KVPlane
    package let blockTables: MLXArray
    package let seqLens: MLXArray
    package let format: FP8KVFormat

    package var kPool: MLXArray { keys.pool }
    package var vPool: MLXArray { values.pool }
    package var kScales: MLXArray { keys.scales }
    package var vScales: MLXArray { values.scales }

    package init(
        keys: FP8KVPlane,
        values: FP8KVPlane,
        blockTables: MLXArray,
        seqLens: MLXArray,
        format: FP8KVFormat
    ) {
        self.keys = keys
        self.values = values
        self.blockTables = blockTables
        self.seqLens = seqLens
        self.format = format
    }
}

package struct FP8PagedKernelStatus: Sendable, Equatable {
    package let available: Bool
    package let reason: String

    package init(available: Bool, reason: String) {
        self.available = available
        self.reason = reason
    }
}

package enum FP8PagedKVMetaKernels {
    package static let maxHeadDim = 512
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package static func nativeKernelStatus() -> FP8PagedKernelStatus {
        guard Device.defaultDevice() == .gpu else {
            return FP8PagedKernelStatus(available: false, reason: "GPU device unavailable; using CPU FP32 reference")
        }
        return FP8PagedKernelStatus(available: true, reason: "Metal FP8 E4M3FN/E5M2 paged KV decode SDPA ready")
    }

    package static func e4m3fnToFloat(_ bits: UInt8) -> Float {
        let signMul: Float = (bits & 0x80) != 0 ? -1.0 : 1.0
        let exp = (bits >> 3) & 0x0F
        let mant = bits & 0x07
        if exp == 0 {
            return signMul * Float(mant) * (1.0 / 512.0)
        }
        if exp == 15 && mant == 7 {
            return .nan
        }
        let expScale = Float(bitPattern: (UInt32(exp) + 120) << 23)
        return signMul * (1.0 + Float(mant) * 0.125) * expScale
    }

    package static func floatToE4M3FN(_ value: Float) -> UInt8 {
        let sign: UInt8 = value.sign == .minus ? 0x80 : 0
        if value.isNaN { return sign | 0x7F }
        let mag = abs(value)
        if mag >= 448.0 { return sign | 0x7E }
        if mag < 1.0 / 1024.0 { return sign }
        if mag < 1.0 / 64.0 {
            let sub = Int((mag * 512.0).rounded(.toNearestOrEven))
            return sign | UInt8(min(max(sub, 0), 8))
        }
        let bits = mag.bitPattern
        var exp = Int((bits >> 23) & 0xFF) - 120
        var mant = (bits & 0x007F_FFFF) >> 20
        let rem = bits & 0x000F_FFFF
        if rem > 0x0008_0000 || (rem == 0x0008_0000 && (mant & 1) == 1) {
            mant += 1
        }
        if mant == 8 {
            mant = 0
            exp += 1
        }
        if exp >= 15 && mant >= 7 {
            return sign | 0x7E
        }
        return sign | UInt8((exp << 3) | Int(mant))
    }

    package static func e5m2ToFloat(_ bits: UInt8) -> Float {
        Float(Float16(bitPattern: UInt16(bits) << 8))
    }

    package static func floatToE5M2(_ value: Float) -> UInt8 {
        if value.isInfinite { return (value.sign == .minus ? 0x80 : 0) | 0x7C }
        return FP8CodecCore.encodeE5M2(value, saturate: true)
    }

    package static func decodeFP8(_ bits: UInt8, format: FP8KVFormat) -> Float {
        switch format {
        case .e4m3fn: e4m3fnToFloat(bits)
        case .e5m2: e5m2ToFloat(bits)
        }
    }

    package static func encodeFP8(_ value: Float, format: FP8KVFormat) -> UInt8 {
        switch format {
        case .e4m3fn: floatToE4M3FN(value)
        case .e5m2: floatToE5M2(value)
        }
    }

    package static func hasValidInputs(q: MLXArray, cache: FP8PagedKVCacheView) -> Bool {
        hasValidRanksAndDTypes(q: q, cache: cache) && hasValidShapes(q: q, cache: cache)
    }

    package static func supportsMetalKernel(q: MLXArray, cache: FP8PagedKVCacheView) -> Bool {
        Device.defaultDevice() == .gpu && hasValidInputs(q: q, cache: cache)
    }

    private static func hasValidRanksAndDTypes(q: MLXArray, cache: FP8PagedKVCacheView) -> Bool {
        q.ndim == 3 && cache.kPool.ndim == 4 && cache.vPool.ndim == 4
            && cache.kScales.ndim == 3 && cache.vScales.ndim == 3
            && cache.blockTables.ndim == 2 && cache.seqLens.ndim == 1
            && supportedDTypes.contains(q.dtype)
            && cache.kPool.dtype == .uint8 && cache.vPool.dtype == .uint8
            && cache.kScales.dtype == .float32 && cache.vScales.dtype == .float32
            && cache.blockTables.dtype == .int32 && cache.seqLens.dtype == .int32
    }

    private static func hasValidShapes(q: MLXArray, cache: FP8PagedKVCacheView) -> Bool {
        let (batch, numHeads, headDim) = (q.dim(0), q.dim(1), q.dim(2))
        let numKVHeads = cache.kPool.dim(2)
        let scaleShape = Array(cache.kPool.shape.prefix(3))
        let maxSeq = cache.blockTables.dim(1).multipliedReportingOverflow(by: cache.kPool.dim(1))
        guard batch > 0, batch <= Int(Int32.max), numHeads > 0, numKVHeads > 0,
              numHeads.isMultiple(of: numKVHeads), headDim > 0, headDim <= maxHeadDim else {
            return false
        }
        guard cache.kPool.dim(0) > 0, cache.kPool.dim(0) <= Int(Int32.max),
              cache.kPool.dim(1) > 0, cache.blockTables.dim(1) > 0,
              !maxSeq.overflow, maxSeq.partialValue <= Int(Int32.max) else {
            return false
        }
        return cache.kPool.shape == cache.vPool.shape
            && cache.kScales.shape == scaleShape && cache.vScales.shape == scaleShape
            && cache.kPool.dim(3) == headDim
            && cache.blockTables.dim(0) == batch && cache.seqLens.dim(0) == batch
    }

    package static func pagedDecodeSDPA(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        scale: Float,
        tailK: MLXArray? = nil,
        tailV: MLXArray? = nil
    ) -> MLXArray? {
        guard hasValidInputs(q: q, cache: cache),
              scale.isFinite,
              FP8PagedSplitKVKernels.hasValidTail(q: q, cache: cache, tailK: tailK, tailV: tailV) else {
            return nil
        }
        if Device.defaultDevice() == .gpu {
            if tailK != nil || tailV != nil || cache.blockTables.dim(1) >= 8 {
                return FP8PagedSplitKVKernels.pagedDecodeSDPA(
                    q: q, cache: cache, scale: scale, tailK: tailK, tailV: tailV
                )
            }
            return launchKernel(q: q, cache: cache, scale: scale)
        }
        return cpuReferencePagedSDPA(q: q, cache: cache, scale: scale, tailK: tailK, tailV: tailV)
    }

    private static func launchKernel(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        scale: Float
    ) -> MLXArray {
        let batch = q.dim(0)
        let numHeads = q.dim(1)
        let headDim = q.dim(2)
        let blockSize = cache.kPool.dim(1)
        let numKVHeads = cache.kPool.dim(2)
        let maxBlocks = cache.blockTables.dim(1)
        let chunks = max(1, (headDim + 31) / 32)
        let shapes = MLXArray([
            Int32(batch), Int32(numHeads), Int32(numKVHeads),
            Int32(headDim), Int32(blockSize), Int32(maxBlocks),
        ])
        let params = MLXArray([scale])
        let qContig = contiguous(q)
        let kContig = contiguous(cache.kPool)
        let vContig = contiguous(cache.vPool)
        let ksContig = contiguous(cache.kScales)
        let vsContig = contiguous(cache.vScales)
        let btContig = contiguous(cache.blockTables)
        let slContig = contiguous(cache.seqLens)
        let numSG = 8
        return fp8PagedSDPAKernel(
            [qContig, kContig, vContig, ksContig, vsContig, btContig, slContig, shapes, params],
            template: [
                ("T", q.dtype),
                ("CHUNKS", chunks),
                ("IS_E5M2", cache.format == .e5m2),
                ("NSG", numSG),
            ],
            grid: (numSG * 32, numHeads, batch),
            threadGroup: (numSG * 32, 1, 1),
            outputShapes: [[batch, numHeads, headDim]],
            outputDTypes: [q.dtype]
        )[0]
    }
}

extension FP8PagedKVMetaKernels {
    private struct RefContext {
        let qVals: [Float]
        let kBytes: [UInt8]
        let vBytes: [UInt8]
        let kScales: [Float]
        let vScales: [Float]
        let blockTables: [Int32]
        let seqLens: [Int32]
        let tailK: [Float]
        let tailV: [Float]
        let tailLen: Int
        let dims: RefDims
        let format: FP8KVFormat
        let scale: Float
    }

    private struct RefDims {
        let batch: Int
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let blockSize: Int
        let maxBlocks: Int
        let numBlocks: Int
    }

    package static func cpuReferencePagedSDPA(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        scale: Float,
        tailK: MLXArray? = nil,
        tailV: MLXArray? = nil
    ) -> MLXArray {
        precondition(hasValidInputs(q: q, cache: cache), "Invalid FP8 paged KV inputs")
        precondition(
            FP8PagedSplitKVKernels.hasValidTail(q: q, cache: cache, tailK: tailK, tailV: tailV),
            "Invalid FP8 paged KV tail inputs"
        )
        let dims = RefDims(
            batch: q.dim(0),
            numHeads: q.dim(1),
            numKVHeads: cache.kPool.dim(2),
            headDim: q.dim(2),
            blockSize: cache.kPool.dim(1),
            maxBlocks: cache.blockTables.dim(1),
            numBlocks: cache.kPool.dim(0)
        )
        let ctx = RefContext(
            qVals: q.asType(.float32).asArray(Float.self),
            kBytes: cache.kPool.asArray(UInt8.self),
            vBytes: cache.vPool.asArray(UInt8.self),
            kScales: cache.kScales.asType(.float32).asArray(Float.self),
            vScales: cache.vScales.asType(.float32).asArray(Float.self),
            blockTables: cache.blockTables.asType(.int32).asArray(Int32.self),
            seqLens: cache.seqLens.asType(.int32).asArray(Int32.self),
            tailK: tailK.map { contiguous($0.asType(.float32)).asArray(Float.self) } ?? [],
            tailV: tailV.map { contiguous($0.asType(.float32)).asArray(Float.self) } ?? [],
            tailLen: tailK?.dim(2) ?? 0,
            dims: dims,
            format: cache.format,
            scale: scale
        )
        var out = [Float](repeating: 0, count: dims.batch * dims.numHeads * dims.headDim)
        for b in 0 ..< dims.batch {
            for h in 0 ..< dims.numHeads {
                computeRefRow(ctx: ctx, batchIndex: b, headIndex: h, into: &out)
            }
        }
        return MLXArray(out, [dims.batch, dims.numHeads, dims.headDim]).asType(q.dtype)
    }

    private struct RefRowState {
        var mRun: Float = -.infinity
        var lRun: Float = 0
        var acc: [Float]
        init(headDim: Int) { acc = [Float](repeating: 0, count: headDim) }
    }

    private static func updateRefSoftmax(score: Float, state: inout RefRowState) -> (alpha: Float, beta: Float) {
        let bad = state.mRun.isNaN || score.isNaN
        let mNew: Float = bad ? .nan : max(state.mRun, score)
        let alpha: Float = bad ? .nan : ((state.mRun == -.infinity || mNew == -.infinity) ? 0 : expf(state.mRun - mNew))
        let beta: Float = bad ? .nan : ((mNew == -.infinity || score == -.infinity) ? 0 : expf(score - mNew))
        state.lRun = state.lRun * alpha + beta
        state.mRun = mNew
        return (alpha, beta)
    }

    private static func attendPrefixRef(
        ctx: RefContext,
        batchIndex: Int,
        kvHead: Int,
        qBase: Int,
        seqLen: Int,
        state: inout RefRowState
    ) {
        let d = ctx.dims
        for pos in 0 ..< max(0, seqLen) {
            let physBlock = Int(ctx.blockTables[batchIndex * d.maxBlocks + (pos / d.blockSize)])
            guard physBlock >= 0, physBlock < d.numBlocks else { continue }
            let scaleIdx = (physBlock * d.blockSize + (pos % d.blockSize)) * d.numKVHeads + kvHead
            let kvBase = scaleIdx * d.headDim
            let kSc = ctx.kScales[scaleIdx]
            let vSc = ctx.vScales[scaleIdx]
            var dot: Float = 0
            for c in 0 ..< d.headDim {
                dot += ctx.qVals[qBase + c] * decodeFP8(ctx.kBytes[kvBase + c], format: ctx.format) * kSc
            }
            let (alpha, beta) = updateRefSoftmax(score: dot * ctx.scale, state: &state)
            for c in 0 ..< d.headDim {
                let vv = decodeFP8(ctx.vBytes[kvBase + c], format: ctx.format) * vSc
                state.acc[c] = state.acc[c] * alpha + beta * vv
            }
        }
    }

    private static func attendTailRef(
        ctx: RefContext,
        batchIndex: Int,
        kvHead: Int,
        qBase: Int,
        state: inout RefRowState
    ) {
        let d = ctx.dims
        let tailHeadBase = (batchIndex * d.numKVHeads + kvHead) * ctx.tailLen * d.headDim
        for t in 0 ..< ctx.tailLen {
            let rowBase = tailHeadBase + t * d.headDim
            var dot: Float = 0
            for c in 0 ..< d.headDim { dot += ctx.qVals[qBase + c] * ctx.tailK[rowBase + c] }
            let (alpha, beta) = updateRefSoftmax(score: dot * ctx.scale, state: &state)
            for c in 0 ..< d.headDim {
                state.acc[c] = state.acc[c] * alpha + beta * ctx.tailV[rowBase + c]
            }
        }
    }

    private static func computeRefRow(
        ctx: RefContext,
        batchIndex: Int,
        headIndex: Int,
        into out: inout [Float]
    ) {
        let d = ctx.dims
        let seqLen = min(Int(ctx.seqLens[batchIndex]), d.maxBlocks * d.blockSize)
        guard seqLen > 0 || ctx.tailLen > 0 else { return }
        let kvHead = headIndex / (d.numHeads / d.numKVHeads)
        let qBase = (batchIndex * d.numHeads + headIndex) * d.headDim
        var state = RefRowState(headDim: d.headDim)
        attendPrefixRef(ctx: ctx, batchIndex: batchIndex, kvHead: kvHead, qBase: qBase, seqLen: seqLen, state: &state)
        if ctx.tailLen > 0 {
            attendTailRef(ctx: ctx, batchIndex: batchIndex, kvHead: kvHead, qBase: qBase, state: &state)
        }
        let inv: Float = (state.mRun.isNaN || state.lRun.isNaN)
            ? .nan
            : ((state.lRun > 0 && state.lRun.isFinite) ? (1.0 / state.lRun) : 0)
        for c in 0 ..< d.headDim { out[qBase + c] = state.acc[c] * inv }
    }
}

private let fp8PagedSDPAKernel = MLXFast.metalKernel(
    name: "basalt_fp8_paged_kv_sdpa",
    inputNames: ["q_in", "k_pool", "v_pool", "k_scales", "v_scales", "block_tables", "seq_lens", "shapes", "params"],
    outputNames: ["out"],
    source: FP8PagedKVMetaMSL.sdpaSource,
    header: FP8PagedKVMetaMSL.header
)
