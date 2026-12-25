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
        scale: Float
    ) -> MLXArray? {
        guard hasValidInputs(q: q, cache: cache), scale.isFinite else {
            return nil
        }
        if Device.defaultDevice() == .gpu {
            return launchKernel(q: q, cache: cache, scale: scale)
        }
        return cpuReferencePagedSDPA(q: q, cache: cache, scale: scale)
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
        scale: Float
    ) -> MLXArray {
        precondition(hasValidInputs(q: q, cache: cache), "Invalid FP8 paged KV inputs")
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

    private static func computeRefRow(
        ctx: RefContext,
        batchIndex: Int,
        headIndex: Int,
        into out: inout [Float]
    ) {
        let d = ctx.dims
        let seqLen = min(Int(ctx.seqLens[batchIndex]), d.maxBlocks * d.blockSize)
        guard seqLen > 0 else { return }
        let kvHead = headIndex / (d.numHeads / d.numKVHeads)
        let qBase = (batchIndex * d.numHeads + headIndex) * d.headDim
        var mRun: Float = -.infinity
        var lRun: Float = 0
        var acc = [Float](repeating: 0, count: d.headDim)
        for pos in 0 ..< seqLen {
            let logicalBlock = pos / d.blockSize
            let offset = pos % d.blockSize
            let physBlock = Int(ctx.blockTables[batchIndex * d.maxBlocks + logicalBlock])
            guard physBlock >= 0, physBlock < d.numBlocks else { continue }
            let scaleIdx = (physBlock * d.blockSize + offset) * d.numKVHeads + kvHead
            let kvBase = scaleIdx * d.headDim
            let kSc = ctx.kScales[scaleIdx]
            let vSc = ctx.vScales[scaleIdx]
            var dot: Float = 0
            for c in 0 ..< d.headDim {
                let kv = decodeFP8(ctx.kBytes[kvBase + c], format: ctx.format) * kSc
                dot += ctx.qVals[qBase + c] * kv
            }
            let s = dot * ctx.scale
            let mNew = max(mRun, s)
            let alpha: Float = (mRun == -.infinity || mNew == -.infinity) ? 0 : expf(mRun - mNew)
            let beta: Float = (mNew == -.infinity || s == -.infinity) ? 0 : expf(s - mNew)
            lRun = lRun * alpha + beta
            mRun = mNew
            for c in 0 ..< d.headDim {
                let vv = decodeFP8(ctx.vBytes[kvBase + c], format: ctx.format) * vSc
                acc[c] = acc[c] * alpha + beta * vv
            }
        }
        let inv: Float = (lRun > 0 && lRun.isFinite) ? (1.0 / lRun) : 0
        for c in 0 ..< d.headDim {
            out[qBase + c] = acc[c] * inv
        }
    }
}

private let fp8DecodeHeader = """
    #include <metal_math>
    #include <metal_simdgroup>

    template <typename P>
    inline int basalt_fp8_load_int(P ptr, size_t idx) {
        return int(ptr[idx]);
    }

    template <typename P>
    inline float basalt_fp8_load_float(P ptr, size_t idx) {
        return float(ptr[idx]);
    }

    inline float basalt_e4m3fn_to_float(uchar bits) {
        const uint s = uint(bits >> 7);
        const uint e = uint((bits >> 3) & 0xFu);
        const uint m = uint(bits & 0x7u);
        const float sign_mul = (s != 0u) ? -1.0f : 1.0f;
        if (e == 0u) {
            return sign_mul * float(m) * (1.0f / 512.0f);
        }
        if (e == 15u && m == 7u) {
            return as_type<float>(0x7FC00000u);
        }
        const float exp_scale = as_type<float>((e + 120u) << 23);
        return sign_mul * (1.0f + float(m) * 0.125f) * exp_scale;
    }

    inline float basalt_e5m2_to_float(uchar bits) {
        const ushort hbits = ushort(bits) << 8;
        return float(as_type<half>(hbits));
    }

    inline float basalt_fp8_decode(uchar bits, bool is_e5m2) {
        return is_e5m2 ? basalt_e5m2_to_float(bits) : basalt_e4m3fn_to_float(bits);
    }
    """

private let fp8PagedSDPASource = """
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int h = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int B = basalt_fp8_load_int(shapes, 0);
    const int H = basalt_fp8_load_int(shapes, 1);
    const int HKV = basalt_fp8_load_int(shapes, 2);
    const int D = basalt_fp8_load_int(shapes, 3);
    const int BS = basalt_fp8_load_int(shapes, 4);
    const int MB = basalt_fp8_load_int(shapes, 5);
    if (b >= B || h >= H) { return; }

    const float attn_scale = basalt_fp8_load_float(params, 0);
    const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(D);
    const int raw_len = basalt_fp8_load_int(seq_lens, size_t(b));
    const size_t max_pos = size_t(MB) * size_t(BS);
    if (raw_len <= 0 || max_pos == 0) {
        if (sg == 0) {
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { out[q_base + size_t(d)] = static_cast<T>(0.0f); }
            }
        }
        return;
    }

    const int kv_head = h / (H / HKV);
    const int num_blocks = int(k_pool_shape[0]);
    const size_t seq_len = (size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos;
    const size_t uBS = size_t(BS);
    float q_reg[CHUNKS];
    float o_acc[CHUNKS];
    for (int c = 0; c < CHUNKS; ++c) {
        const int d = c * 32 + lane;
        q_reg[c] = (d < D) ? float(q_in[q_base + size_t(d)]) : 0.0f;
        o_acc[c] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    const size_t bt_base = size_t(b) * size_t(MB);
    for (size_t pos = size_t(sg); pos < seq_len; pos += size_t(NSG)) {
        const size_t lb = pos / uBS;
        const size_t off = pos % uBS;
        const int pb = basalt_fp8_load_int(block_tables, bt_base + lb);
        if (pb < 0 || pb >= num_blocks) { continue; }
        const size_t sc_idx = (size_t(pb) * uBS + off) * size_t(HKV) + size_t(kv_head);
        const size_t kv_base = sc_idx * size_t(D);
        const float k_sc = basalt_fp8_load_float(k_scales, sc_idx);
        const float v_sc = basalt_fp8_load_float(v_scales, sc_idx);

        float dot_part = 0.0f;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float kv = basalt_fp8_decode(k_pool[kv_base + size_t(d)], IS_E5M2) * k_sc;
                dot_part = fma(q_reg[c], kv, dot_part);
            }
        }
        const float score = simd_sum(dot_part) * attn_scale;
        const bool bad = ((as_type<uint>(m_run) & 0x7F800000u) == 0x7F800000u && (as_type<uint>(m_run) & 0x007FFFFFu) != 0u)
            || ((as_type<uint>(score) & 0x7F800000u) == 0x7F800000u && (as_type<uint>(score) & 0x007FFFFFu) != 0u);
        const float m_new = bad ? NAN : metal::max(m_run, score);
        const bool active = bad || (m_new != -INFINITY);
        const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
        const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float vv = basalt_fp8_decode(v_pool[kv_base + size_t(d)], IS_E5M2) * v_sc;
                o_acc[c] = fma(beta, vv, o_acc[c] * alpha);
            }
        }
    }

    threadgroup float sm_m[NSG];
    threadgroup float sm_l[NSG];
    threadgroup float sm_o[NSG * 32];
    if (lane == 0) {
        sm_m[sg] = m_run;
        sm_l[sg] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = -INFINITY;
    bool any_nan = false;
    for (int s = 0; s < NSG; ++s) {
        const float ms = sm_m[s];
        const float ls = sm_l[s];
        const uint mb = as_type<uint>(ms);
        const uint lb = as_type<uint>(ls);
        if (((mb & 0x7F800000u) == 0x7F800000u && (mb & 0x007FFFFFu) != 0u)
            || ((lb & 0x7F800000u) == 0x7F800000u && (lb & 0x007FFFFFu) != 0u)) {
            any_nan = true;
        } else if (ms > m_glob) {
            m_glob = ms;
        }
    }
    float l_glob = 0.0f;
    float weights[NSG];
    if (any_nan) {
        m_glob = NAN;
        l_glob = NAN;
        for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
    } else {
        for (int s = 0; s < NSG; ++s) {
            const float ms = sm_m[s];
            const float ls = sm_l[s];
            const float w = (ms != -INFINITY && m_glob != -INFINITY) ? metal::exp(ms - m_glob) : 0.0f;
            weights[s] = w;
            l_glob = fma(ls, w, l_glob);
        }
    }
    const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
    for (int c = 0; c < CHUNKS; ++c) {
        sm_o[sg * 32 + lane] = o_acc[c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const int d = c * 32 + lane;
            if (d < D) {
                float sum_o = 0.0f;
                for (int s = 0; s < NSG; ++s) {
                    const float ov = sm_o[s * 32 + lane];
                    const float w = weights[s];
                    sum_o = fma(ov, w, sum_o);
                }
                out[q_base + size_t(d)] = static_cast<T>(sum_o * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    """

private let fp8PagedSDPAKernel = MLXFast.metalKernel(
    name: "basalt_fp8_paged_kv_sdpa",
    inputNames: ["q_in", "k_pool", "v_pool", "k_scales", "v_scales", "block_tables", "seq_lens", "shapes", "params"],
    outputNames: ["out"],
    source: fp8PagedSDPASource,
    header: fp8DecodeHeader
)
