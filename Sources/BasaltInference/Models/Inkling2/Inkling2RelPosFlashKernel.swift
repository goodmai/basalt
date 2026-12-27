import BasaltCore
import Foundation
import MLX
import Synchronization

public struct Inkling2RelPosKernelStatus: Sendable, Equatable, Codable {
    public let gpuAvailable: Bool
    public let fp16MetalHits: UInt64
    public let fp8InlineMetalHits: UInt64
    public let transposedRelProjHits: UInt64
    public let fallbackHits: UInt64
    public let lastFallbackReason: String?

    public var isActive: Bool {
        gpuAvailable && (fp16MetalHits > 0 || fp8InlineMetalHits > 0)
    }
}

private let ink2E4M3FNLUTDecl: String = {
    let entries = (0 ..< 256).map { raw in
        let bits = Inkling2FP8Codec.decodeScalar(UInt8(raw)).bitPattern
        return "0x" + String(bits, radix: 16, uppercase: true) + "u"
    }.joined(separator: ",")
    return "constant uint kInk2E4M3FNBits[256] = {\(entries)};\n"
}()

private let relPosFlashHeader = """
    #include <metal_simdgroup>
    #include <metal_math>
    """ + "\n" + ink2E4M3FNLUTDecl + """
    template <typename P>
    inline uint ink2_rp_u32(P ptr, ulong idx) {
        return uint(ptr[idx]);
    }

    template <typename P>
    inline int ink2_rp_i32(P ptr, ulong idx) {
        return int(ptr[idx]);
    }

    template <typename P>
    inline float ink2_rp_f32(P ptr, ulong idx) {
        return float(ptr[idx]);
    }

    template <typename P>
    inline uchar ink2_rp_u8(P ptr, ulong idx) {
        return uchar(ptr[idx]);
    }

    inline float ink2_e4m3_lut(uchar code) {
        return as_type<float>(kInk2E4M3FNBits[code]);
    }

    template <int CHUNKS>
    inline void ink2_online_softmax_update(
        float score,
        float v_sc,
        const thread float v_val[CHUNKS],
        int head_dim,
        uint lane,
        thread float& m_max,
        thread float& l_sum,
        thread float o_acc[CHUNKS]
    ) {
        if (as_type<uint>(score) == 0xFF800000u) { return; }
        if (l_sum == 0.0f) {
            m_max = score;
            l_sum = 1.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + int(lane);
                if (d < head_dim) { o_acc[c] = v_val[c] * v_sc; }
            }
            return;
        }
        const float mn = metal::max(m_max, score);
        const float corr = metal::exp(m_max - mn);
        const float p = metal::exp(score - mn);
        l_sum = fma(l_sum, corr, p);
        m_max = mn;
        const float pv = p * v_sc;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < head_dim) { o_acc[c] = fma(o_acc[c], corr, pv * v_val[c]); }
        }
    }
    """

private let relPosFlashMergeTail = """
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * CHUNKS * 32];
    if (lane == 0u) {
        sm_m[sg] = m_max;
        sm_l[sg] = l_sum;
    }
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        sm_o[(sg * CHUNKS + c) * 32 + int(lane)] = o_acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const ulong sink_idx = (ulong(b * L + l) * ulong(H)) + ulong(h);
        const float sink_val = ink2_rp_f32(sinks, sink_idx);
        const bool sink_valid = (as_type<uint>(sink_val) != 0xFF800000u);
        float m_glob = sink_valid ? sink_val : -INFINITY;
        bool any_valid = sink_valid;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sm_l[s] > 0.0f) {
                m_glob = any_valid ? metal::max(m_glob, sm_m[s]) : sm_m[s];
                any_valid = true;
            }
        }
        float l_glob = (any_valid && sink_valid) ? metal::exp(sink_val - m_glob) : 0.0f;
        float sg_w[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (any_valid && sm_l[s] > 0.0f) {
                const float w = metal::exp(sm_m[s] - m_glob);
                sg_w[s] = w;
                l_glob = fma(sm_l[s], w, l_glob);
            } else {
                sg_w[s] = 0.0f;
            }
        }
        const bool valid_denom = (l_glob > 0.0f) && (as_type<uint>(l_glob) < 0x7F800000u);
        const ulong out_base = (ulong(b * L + l) * ulong(H) + ulong(h)) * ulong(HEAD_DIM);
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < HEAD_DIM) {
                float acc = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    acc = fma(sm_o[(s * CHUNKS + c) * 32 + int(lane)], sg_w[s], acc);
                }
                const float val = valid_denom ? metal::precise::divide(acc, l_glob) : 0.0f;
                out[out_base + ulong(d)] = T(val);
            }
        }
    }
    """

private let relPosFlashPreamble = """
    const int B = int(ink2_rp_u32(params, 0ul));
    const int H = int(ink2_rp_u32(params, 1ul));
    const int KVH = int(ink2_rp_u32(params, 2ul));
    const int L = int(ink2_rp_u32(params, 3ul));
    const int K = int(ink2_rp_u32(params, 4ul));
    const int Q_START = ink2_rp_i32(params, 5ul);
    const int K_START = ink2_rp_i32(params, 6ul);
    const int WIN = ink2_rp_i32(params, 7ul);
    const int EXTENT = ink2_rp_i32(params, 8ul);
    const float SCALE = as_type<float>(ink2_rp_u32(params, 9ul));
    const ulong KV_STRIDE = ulong(ink2_rp_u32(params, 10ul));
    const int l = int(threadgroup_position_in_grid.y);
    const int bh = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = uint(thread_index_in_simdgroup);
    if (l >= L || bh >= B * H) { return; }
    const int b = bh / H;
    const int h = bh - b * H;
    const int gqa = max(1, H / KVH);
    const int kh = h / gqa;
    const long qpos64 = long(Q_START) + long(l);
    const long kstart64 = long(K_START);
    constexpr int CHUNKS = (HEAD_DIM + 31) / 32;
    float q_reg[CHUNKS];
    float o_acc[CHUNKS];
    const ulong q_base = (ulong(b * H + h) * ulong(L) + ulong(l)) * ulong(HEAD_DIM);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int d = c * 32 + int(lane);
        q_reg[c] = (d < HEAD_DIM) ? (ink2_rp_f32(q, q_base + ulong(d)) * SCALE) : 0.0f;
        o_acc[c] = 0.0f;
    }
    const ulong r_base = (ulong(b * L + l) * ulong(H) + ulong(h)) * ulong(D_REL);
    const float r_reg = (int(lane) < D_REL) ? ink2_rp_f32(r, r_base + ulong(lane)) : 0.0f;
    const long k_min_abs = (WIN > 0) ? max(kstart64, qpos64 - long(WIN) + 1L) : kstart64;
    const long k_start_idx = clamp(k_min_abs - kstart64, 0L, long(K));
    const long k_end_idx = clamp(qpos64 - kstart64 + 1L, 0L, long(K));
    const ulong kv_head_stride = KV_STRIDE * ulong(HEAD_DIM);
    const ulong kv_base = ulong(b * KVH + kh) * kv_head_stride;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    """

private let relPosFlashSource = relPosFlashPreamble + """
    for (long k_idx = k_start_idx + long(sg); k_idx < k_end_idx; k_idx += 4L) {
        const ulong row_off = kv_base + ulong(k_idx) * ulong(HEAD_DIM);
        float qk = 0.0f;
        float v_val[CHUNKS];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < HEAD_DIM) {
                qk = fma(q_reg[c], ink2_rp_f32(k, row_off + ulong(d)), qk);
                v_val[c] = ink2_rp_f32(v, row_off + ulong(d));
            } else {
                v_val[c] = 0.0f;
            }
        }
        float score = simd_sum(qk);
        const long dist64 = qpos64 - (kstart64 + long(k_idx));
        float rb = 0.0f;
        if (dist64 >= 0L && dist64 < long(EXTENT) && int(lane) < D_REL) {
            const ulong rp_idx = REL_T
                ? (ulong(dist64) * ulong(D_REL) + ulong(lane))
                : (ulong(lane) * ulong(EXTENT) + ulong(dist64));
            rb = r_reg * ink2_rp_f32(rel_proj, rp_idx);
        }
        score += simd_sum(rb);
        ink2_online_softmax_update<CHUNKS>(score, 1.0f, v_val, HEAD_DIM, lane, m_max, l_sum, o_acc);
    }
    """ + relPosFlashMergeTail

private let relPosFlashFP8Source = relPosFlashPreamble + """
    const ulong SCALE_STRIDE = ulong(ink2_rp_u32(params, 11ul));
    const uint SCALE_BLOCK = max(1u, ink2_rp_u32(params, 12ul));
    const ulong scale_base = ulong(b * KVH + kh) * SCALE_STRIDE;
    for (long k_idx = k_start_idx + long(sg); k_idx < k_end_idx; k_idx += 4L) {
        const ulong row_off = kv_base + ulong(k_idx) * ulong(HEAD_DIM);
        float qk = 0.0f;
        float v_val[CHUNKS];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < HEAD_DIM) {
                qk = fma(q_reg[c], ink2_e4m3_lut(ink2_rp_u8(k_codes, row_off + ulong(d))), qk);
                v_val[c] = ink2_e4m3_lut(ink2_rp_u8(v_codes, row_off + ulong(d)));
            } else {
                v_val[c] = 0.0f;
            }
        }
        float k_sc = 1.0f;
        float v_sc = 1.0f;
        if (HAS_SCALES) {
            const ulong sc_idx = scale_base + ulong(k_idx) / ulong(SCALE_BLOCK);
            k_sc = ink2_rp_f32(k_scales, sc_idx);
            v_sc = ink2_rp_f32(v_scales, sc_idx);
        }
        float score = simd_sum(qk) * k_sc;
        const long dist64 = qpos64 - (kstart64 + long(k_idx));
        float rb = 0.0f;
        if (dist64 >= 0L && dist64 < long(EXTENT) && int(lane) < D_REL) {
            const ulong rp_idx = REL_T
                ? (ulong(dist64) * ulong(D_REL) + ulong(lane))
                : (ulong(lane) * ulong(EXTENT) + ulong(dist64));
            rb = r_reg * ink2_rp_f32(rel_proj, rp_idx);
        }
        score += simd_sum(rb);
        ink2_online_softmax_update<CHUNKS>(score, v_sc, v_val, HEAD_DIM, lane, m_max, l_sum, o_acc);
    }
    """ + relPosFlashMergeTail

private let ink2RelPosFlashKernel = MLXFast.metalKernel(
    name: "ink2_relpos_flash_attn_4sg",
    inputNames: ["q", "k", "v", "r", "rel_proj", "sinks", "params"],
    outputNames: ["out"],
    source: relPosFlashSource,
    header: relPosFlashHeader
)

private let ink2RelPosFlashFP8Kernel = MLXFast.metalKernel(
    name: "ink2_relpos_flash_attn_fp8_4sg",
    inputNames: ["q", "k_codes", "v_codes", "k_scales", "v_scales", "r", "rel_proj", "sinks", "params"],
    outputNames: ["out"],
    source: relPosFlashFP8Source,
    header: relPosFlashHeader
)

struct Inkling2RelPosFlashRequest {
    let queries: MLXArray
    let keys: MLXArray
    let values: MLXArray
    let relative: MLXArray
    let relProj: MLXArray
    let sinks: MLXArray
    let positions: Inkling2Positions
    let window: Int
    let scale: Float
    var relProjTransposed: MLXArray? = nil
}

struct Inkling2RelPosFlashFP8Request {
    let queries: MLXArray
    let keyCodes: MLXArray
    let valueCodes: MLXArray
    let keyScales: MLXArray?
    let valueScales: MLXArray?
    let keyLength: Int
    let scaleBlockSize: Int
    let relative: MLXArray
    let relProj: MLXArray
    let sinks: MLXArray
    let positions: Inkling2Positions
    let window: Int
    let scale: Float
    var relProjTransposed: MLXArray? = nil
}

enum Inkling2RelPosFlashKernel {
    private struct CounterState: Sendable {
        var fp16Hits: UInt64 = 0
        var fp8Hits: UInt64 = 0
        var transposedHits: UInt64 = 0
        var fallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]
    private static let maxHeadDim = 512
    private static let counters = Mutex<CounterState>(CounterState())

    static func nativeKernelStatus() -> Inkling2RelPosKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock { box in
            Inkling2RelPosKernelStatus(
                gpuAvailable: gpu,
                fp16MetalHits: box.fp16Hits,
                fp8InlineMetalHits: box.fp8Hits,
                transposedRelProjHits: box.transposedHits,
                fallbackHits: box.fallbackHits,
                lastFallbackReason: box.lastFallbackReason
            )
        }
    }

    static func resetKernelStatus() {
        counters.withLock { $0 = CounterState() }
    }

    static func attend(_ req: Inkling2RelPosFlashRequest) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else {
            return recordFallback("cpu_device")
        }
        guard let dims = validateCommon(
            q: req.queries, k: req.keys, v: req.values,
            relative: req.relative, relProj: req.relProj, sinks: req.sinks
        ),
            req.scale.isFinite,
            req.queries.dtype == req.keys.dtype,
            req.keys.dtype == req.values.dtype
        else {
            return recordFallback("unsupported_fp16_shape_or_dtype")
        }
        let kLen = req.keys.dim(2)
        guard kLen > 0 else { return recordFallback("empty_keys") }
        let kContig = contiguous(req.keys)
        let vContig = contiguous(req.values)
        let spec = KernelParamsSpec(
            kLen: kLen, kvStride: kContig.dim(2),
            scaleStride: 1, scaleBlock: 1,
            positions: req.positions, window: req.window, scale: req.scale
        )
        guard let params = makeParams(dims: dims, spec: spec) else {
            return recordFallback("params_out_of_range")
        }
        let (rpArr, isTransposed) = resolveRelProj(
            relProj: req.relProj, transposed: req.relProjTransposed,
            dRel: dims.dRel, extent: dims.extent, kLen: kLen, dtype: req.queries.dtype
        )
        counters.withLock { box in
            box.fp16Hits &+= 1
            if isTransposed { box.transposedHits &+= 1 }
        }
        NativeKernelStatusRegistry.shared.recordKernelHit("ink2_relpos_flash_attn_4sg", category: "inkling2_attention", uses64BitOffsets: true)
        return ink2RelPosFlashKernel(
            [
                contiguous(req.queries), kContig, vContig,
                contiguous(req.relative.asType(req.queries.dtype)),
                rpArr, contiguous(req.sinks.asType(.float32)), params,
            ],
            template: [
                ("T", req.queries.dtype),
                ("HEAD_DIM", dims.headDim),
                ("D_REL", dims.dRel),
                ("REL_T", isTransposed),
            ],
            grid: (128, dims.l, dims.b * dims.h),
            threadGroup: (128, 1, 1),
            outputShapes: [[dims.b, dims.l, dims.h, dims.headDim]],
            outputDTypes: [req.queries.dtype]
        )[0]
    }

    static func attendFP8(_ req: Inkling2RelPosFlashFP8Request) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else {
            return recordFallback("cpu_device")
        }
        guard let dims = validateCommon(
            q: req.queries, k: req.keyCodes, v: req.valueCodes,
            relative: req.relative, relProj: req.relProj, sinks: req.sinks
        ),
            req.scale.isFinite,
            req.keyCodes.dtype == .uint8,
            req.valueCodes.dtype == .uint8,
            req.keyLength > 0,
            req.keyCodes.dim(2) >= req.keyLength,
            req.valueCodes.dim(2) == req.keyCodes.dim(2)
        else {
            return recordFallback("unsupported_fp8_shape_or_dtype")
        }
        guard let scales = resolveScales(req, dims: dims) else {
            return recordFallback("invalid_fp8_scales")
        }
        let kContig = contiguous(req.keyCodes)
        let vContig = contiguous(req.valueCodes)
        let spec = KernelParamsSpec(
            kLen: req.keyLength, kvStride: kContig.dim(2),
            scaleStride: scales.stride, scaleBlock: scales.block,
            positions: req.positions, window: req.window, scale: req.scale
        )
        guard let params = makeParams(dims: dims, spec: spec) else {
            return recordFallback("params_out_of_range")
        }
        let (rpArr, isTransposed) = resolveRelProj(
            relProj: req.relProj, transposed: req.relProjTransposed,
            dRel: dims.dRel, extent: dims.extent, kLen: req.keyLength, dtype: req.queries.dtype
        )
        counters.withLock { box in
            box.fp8Hits &+= 1
            if isTransposed { box.transposedHits &+= 1 }
        }
        NativeKernelStatusRegistry.shared.recordKernelHit("ink2_relpos_flash_attn_fp8_4sg", category: "inkling2_attention", uses64BitOffsets: true)
        return ink2RelPosFlashFP8Kernel(
            [
                contiguous(req.queries), kContig, vContig,
                scales.kScales, scales.vScales,
                contiguous(req.relative.asType(req.queries.dtype)),
                rpArr, contiguous(req.sinks.asType(.float32)), params,
            ],
            template: [
                ("T", req.queries.dtype),
                ("HEAD_DIM", dims.headDim),
                ("D_REL", dims.dRel),
                ("REL_T", isTransposed),
                ("HAS_SCALES", scales.hasScales),
            ],
            grid: (128, dims.l, dims.b * dims.h),
            threadGroup: (128, 1, 1),
            outputShapes: [[dims.b, dims.l, dims.h, dims.headDim]],
            outputDTypes: [req.queries.dtype]
        )[0]
    }
}

extension Inkling2RelPosFlashKernel {
    private struct ValidatedDims {
        let b: Int
        let h: Int
        let kvh: Int
        let l: Int
        let headDim: Int
        let dRel: Int
        let extent: Int
    }

    private struct ResolvedScales {
        let kScales: MLXArray
        let vScales: MLXArray
        let stride: Int
        let block: Int
        let hasScales: Bool
    }

    private static func recordFallback(_ reason: String) -> MLXArray? {
        counters.withLock { box in
            box.fallbackHits &+= 1
            box.lastFallbackReason = reason
        }
        NativeKernelStatusRegistry.shared.recordKernelFallback("ink2_relpos_flash_attn_4sg", category: "inkling2_attention", reason: reason)
        return nil
    }

    private static func validateCommon(
        q: MLXArray, k: MLXArray, v: MLXArray,
        relative: MLXArray, relProj: MLXArray, sinks: MLXArray
    ) -> ValidatedDims? {
        guard q.ndim == 4, k.ndim == 4, v.ndim == 4,
              relative.ndim == 4, relProj.ndim == 2,
              supported.contains(q.dtype)
        else { return nil }
        let (b, h, l, headDim) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let (kvh, dRel, extent) = (k.dim(1), relative.dim(3), relProj.dim(1))
        guard b > 0, h > 0, kvh > 0, h.isMultiple(of: kvh), l > 0,
              headDim > 0, headDim <= maxHeadDim,
              dRel > 0, dRel <= 32, extent > 0,
              k.dim(0) == b, k.dim(3) == headDim,
              v.dim(0) == b, v.dim(1) == kvh, v.dim(2) == k.dim(2), v.dim(3) == headDim,
              relative.dim(0) == b, relative.dim(1) == l, relative.dim(2) == h,
              relProj.dim(0) == dRel, sinks.size >= b * l * h
        else { return nil }
        return ValidatedDims(b: b, h: h, kvh: kvh, l: l, headDim: headDim, dRel: dRel, extent: extent)
    }

    private static func resolveScales(_ req: Inkling2RelPosFlashFP8Request, dims: ValidatedDims) -> ResolvedScales? {
        if req.keyScales == nil && req.valueScales == nil {
            let unit = MLXArray([Float(1.0)])
            return ResolvedScales(kScales: unit, vScales: unit, stride: 1, block: 1, hasScales: false)
        }
        guard let ks = req.keyScales, let vs = req.valueScales,
              req.scaleBlockSize >= 1,
              UInt32(exactly: req.scaleBlockSize) != nil,
              req.keyLength >= 1,
              ks.ndim == 3, vs.ndim == 3,
              ks.dim(0) == dims.b, ks.dim(1) == dims.kvh,
              vs.dim(0) == dims.b, vs.dim(1) == dims.kvh,
              ks.dim(2) == vs.dim(2),
              ks.dim(2) >= 1 + (req.keyLength - 1) / req.scaleBlockSize
        else { return nil }
        return ResolvedScales(
            kScales: contiguous(ks.asType(.float32)),
            vScales: contiguous(vs.asType(.float32)),
            stride: ks.dim(2),
            block: req.scaleBlockSize,
            hasScales: true
        )
    }

    private static func resolveRelProj(
        relProj: MLXArray, transposed: MLXArray?,
        dRel: Int, extent: Int, kLen: Int, dtype: DType
    ) -> (array: MLXArray, isTransposed: Bool) {
        if let transposed, transposed.ndim == 2, transposed.dim(0) == extent, transposed.dim(1) == dRel {
            let aligned = transposed.dtype == dtype ? transposed : transposed.asType(dtype)
            return (contiguous(aligned), true)
        }
        if kLen >= 32 {
            return (contiguous(relProj.asType(dtype).transposed()), true)
        }
        return (contiguous(relProj.asType(dtype)), false)
    }

    private struct KernelParamsSpec {
        let kLen: Int
        let kvStride: Int
        let scaleStride: Int
        let scaleBlock: Int
        let positions: Inkling2Positions
        let window: Int
        let scale: Float
    }

    private static func makeParams(dims: ValidatedDims, spec: KernelParamsSpec) -> MLXArray? {
        let (bh, bhOver) = dims.b.multipliedReportingOverflow(by: dims.h)
        let (bl, blOver) = dims.b.multipliedReportingOverflow(by: dims.l)
        let (bkvh, bkvhOver) = dims.b.multipliedReportingOverflow(by: dims.kvh)
        guard !bhOver, !blOver, !bkvhOver,
              Int32(exactly: bh) != nil,
              Int32(exactly: bl) != nil,
              Int32(exactly: bkvh) != nil,
              let b = Int32(exactly: dims.b),
              let h = Int32(exactly: dims.h),
              let kvh = Int32(exactly: dims.kvh),
              let l = Int32(exactly: dims.l),
              let kLen = Int32(exactly: spec.kLen),
              let qPos = Int32(exactly: spec.positions.query),
              let kPos = Int32(exactly: spec.positions.key),
              let win = Int32(exactly: spec.window),
              let ext = Int32(exactly: dims.extent),
              let kvStride = UInt32(exactly: spec.kvStride),
              let scaleStride = UInt32(exactly: spec.scaleStride),
              let scaleBlock = UInt32(exactly: spec.scaleBlock)
        else { return nil }
        return MLXArray([
            UInt32(bitPattern: b),
            UInt32(bitPattern: h),
            UInt32(bitPattern: kvh),
            UInt32(bitPattern: l),
            UInt32(bitPattern: kLen),
            UInt32(bitPattern: qPos),
            UInt32(bitPattern: kPos),
            UInt32(bitPattern: win),
            UInt32(bitPattern: ext),
            spec.scale.bitPattern,
            kvStride,
            scaleStride,
            scaleBlock,
            UInt32(0),
            UInt32(0),
            UInt32(0),
        ])
    }
}
