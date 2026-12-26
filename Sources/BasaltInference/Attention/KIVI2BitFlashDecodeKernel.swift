import Foundation
import MLX

package struct KIVI2BitFlashDecodeView {
    package let kPacked: MLXArray
    package let kMins: MLXArray
    package let kScales: MLXArray
    package let vPacked: MLXArray
    package let vMins: MLXArray
    package let vScales: MLXArray
    package let tokenChunkIds: MLXArray
    package let tailK: MLXArray
    package let tailV: MLXArray
    package let headDim: Int
    package let quantizedTokens: Int
    package let tailTokens: Int
}

package enum KIVI2BitFlashDecodeKernel {
    package static let simdGroups = 8
    package static let maxHeadDim = 512
    private static let supportedQDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let supportedScaleDTypes: Set<DType> = [.float16, .float32]

    package static func hasValidInputs(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        hasValidRanksAndDTypes(q: q, view: view) && hasValidShapes(q: q, view: view)
    }

    package static func decodeSDPA(
        q: MLXArray,
        view: KIVI2BitFlashDecodeView,
        scale: Float
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              scale.isFinite,
              hasValidInputs(q: q, view: view) else { return nil }
        let batch = q.dim(0)
        let numHeads = q.dim(1)
        let numKVHeads = view.kPacked.dim(1)
        let headDim = q.dim(2)
        let packedCols = view.kPacked.dim(3)
        let numChunks = view.kMins.dim(2)
        let tailBufLen = view.tailK.dim(2)
        let chunks = max(1, (headDim + 31) / 32)
        let shapes = MLXArray([
            Int32(batch), Int32(numHeads), Int32(numKVHeads), Int32(headDim),
            Int32(packedCols), Int32(numChunks), Int32(view.quantizedTokens),
            Int32(view.tailTokens), Int32(tailBufLen),
        ])
        let params = MLXArray([scale])
        return kivi2FlashDecodeKernel(
            [
                contiguous(q),
                contiguous(view.kPacked), contiguous(view.kMins), contiguous(view.kScales),
                contiguous(view.vPacked), contiguous(view.vMins), contiguous(view.vScales),
                contiguous(view.tokenChunkIds),
                contiguous(view.tailK), contiguous(view.tailV),
                shapes, params,
            ],
            template: [
                ("T", q.dtype),
                ("S", view.kMins.dtype),
                ("CHUNKS", chunks),
                ("NSG", simdGroups),
            ],
            grid: (simdGroups * 32, numHeads, batch),
            threadGroup: (simdGroups * 32, 1, 1),
            outputShapes: [[batch, numHeads, headDim]],
            outputDTypes: [q.dtype]
        )[0]
    }

    private static func hasValidRanksAndDTypes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        hasValidRanks(q: q, view: view) && hasValidDTypes(q: q, view: view)
    }

    private static func hasValidRanks(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        q.ndim == 3
            && view.kPacked.ndim == 4 && view.vPacked.ndim == 4
            && view.kMins.ndim == 4 && view.kScales.ndim == 4
            && view.vMins.ndim == 3 && view.vScales.ndim == 3
            && view.tokenChunkIds.ndim == 1
            && view.tailK.ndim == 4 && view.tailV.ndim == 4
    }

    private static func hasValidDTypes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        let sDType = view.kMins.dtype
        return supportedQDTypes.contains(q.dtype)
            && view.tailK.dtype == q.dtype && view.tailV.dtype == q.dtype
            && view.kPacked.dtype == .uint8 && view.vPacked.dtype == .uint8
            && view.tokenChunkIds.dtype == .int32
            && supportedScaleDTypes.contains(sDType)
            && view.kScales.dtype == sDType && view.vMins.dtype == sDType && view.vScales.dtype == sDType
    }

    private static func hasValidShapes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        let (batch, numHeads, headDim) = (q.dim(0), q.dim(1), q.dim(2))
        let numKVHeads = view.kPacked.dim(1)
        let qTokens = view.quantizedTokens
        let numChunks = view.kMins.dim(2)
        let packedCols = (headDim + 3) / 4
        let tailBufLen = view.tailK.dim(2)
        let limit = Int(Int32.max)
        guard batch > 0, numHeads > 0, numKVHeads > 0, headDim > 0, headDim <= maxHeadDim,
              qTokens > 0, numChunks > 0, packedCols > 0,
              view.tailTokens >= 0, tailBufLen >= max(1, view.tailTokens),
              numHeads % numKVHeads == 0, view.headDim == headDim,
              batch <= limit, numHeads <= limit, numKVHeads <= limit,
              qTokens <= limit, numChunks <= limit, view.tailTokens <= limit, tailBufLen <= limit else {
            return false
        }
        return view.kPacked.shape == [batch, numKVHeads, qTokens, packedCols]
            && view.vPacked.shape == [batch, numKVHeads, qTokens, packedCols]
            && view.kMins.shape == [batch, numKVHeads, numChunks, headDim]
            && view.kScales.shape == [batch, numKVHeads, numChunks, headDim]
            && view.vMins.shape == [batch, numKVHeads, qTokens]
            && view.vScales.shape == [batch, numKVHeads, qTokens]
            && view.tokenChunkIds.shape == [qTokens]
            && view.tailK.shape == [batch, numKVHeads, tailBufLen, headDim]
            && view.tailV.shape == [batch, numKVHeads, tailBufLen, headDim]
    }
}

private let kivi2DecodeHeader = """
    #include <metal_math>
    #include <metal_simdgroup>

    inline bool basalt_kivi_is_nan(float v) {
        const uint bits = as_type<uint>(v);
        return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
    }

    inline float basalt_kivi_unpack(uchar byte, int d) {
        return float((uint(byte) >> uint((d & 3) * 2)) & 3u);
    }
    """

private let kivi2FlashDecodeSource = """
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int h = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int B = int(shapes[0]);
    const int H = int(shapes[1]);
    const int HKV = int(shapes[2]);
    const int D = int(shapes[3]);
    const int PC = int(shapes[4]);
    const int NC = int(shapes[5]);
    const int Q = int(shapes[6]);
    const int TL = int(shapes[7]);
    const int TB = int(shapes[8]);
    if (b >= B || h >= H) { return; }

    const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(D);
    if (Q <= 0 && TL <= 0) {
        if (sg == 0) {
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { out[q_base + size_t(d)] = static_cast<T>(0.0f); }
            }
        }
        return;
    }

    const int kv_head = h / (H / HKV);
    const size_t uD = size_t(D);
    const size_t uPC = size_t(PC);
    const size_t uQ = (Q > 0) ? size_t(Q) : size_t(0);
    const size_t uTL = (TL > 0) ? size_t(TL) : size_t(0);
    const size_t uNC = size_t(NC);
    const size_t uTB = size_t(TB);
    const float attn_scale = float(params[0]);

    const size_t bh = size_t(b) * size_t(HKV) + size_t(kv_head);
    const size_t p_row = bh * uQ * uPC;
    const size_t km_row = bh * uNC * uD;
    const size_t vm_row = bh * uQ;
    const size_t t_row = bh * uTB * uD;

    float q_reg[CHUNKS];
    float o_acc[CHUNKS];
    for (int c = 0; c < CHUNKS; ++c) {
        const int d = c * 32 + lane;
        q_reg[c] = (d < D) ? float(q_in[q_base + size_t(d)]) : 0.0f;
        o_acc[c] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (size_t pos = size_t(sg); pos < uQ; pos += size_t(NSG)) {
        const int cidx = int(token_chunk_ids[pos]);
        if (cidx < 0 || cidx >= NC) { continue; }
        const size_t kp_base = p_row + pos * uPC;
        const size_t km_base = km_row + size_t(cidx) * uD;
        float dot_part = 0.0f;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float code = basalt_kivi_unpack(k_packed[kp_base + size_t(d >> 2)], d);
                const float kv = float(static_cast<T>(float(k_mins[km_base + size_t(d)]) + code * float(k_scales[km_base + size_t(d)])));
                dot_part = fma(q_reg[c], kv, dot_part);
            }
        }
        const float score = simd_sum(dot_part) * attn_scale;
        const bool bad = basalt_kivi_is_nan(m_run) || basalt_kivi_is_nan(score);
        const float m_new = bad ? NAN : metal::max(m_run, score);
        const bool active = bad || (m_new != -INFINITY);
        const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
        const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
        const float v_min = float(v_mins[vm_row + pos]);
        const float v_sc = float(v_scales[vm_row + pos]);
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float code = basalt_kivi_unpack(v_packed[kp_base + size_t(d >> 2)], d);
                const float vv = float(static_cast<T>(v_min + code * v_sc));
                o_acc[c] = fma(beta, vv, o_acc[c] * alpha);
            }
        }
    }

    for (size_t tpos = size_t(sg); tpos < uTL; tpos += size_t(NSG)) {
        const size_t tk_base = t_row + tpos * uD;
        float dot_part = 0.0f;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                dot_part = fma(q_reg[c], float(tail_k[tk_base + size_t(d)]), dot_part);
            }
        }
        const float score = simd_sum(dot_part) * attn_scale;
        const bool bad = basalt_kivi_is_nan(m_run) || basalt_kivi_is_nan(score);
        const float m_new = bad ? NAN : metal::max(m_run, score);
        const bool active = bad || (m_new != -INFINITY);
        const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
        const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                o_acc[c] = fma(beta, float(tail_v[tk_base + size_t(d)]), o_acc[c] * alpha);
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
        if (basalt_kivi_is_nan(ms) || basalt_kivi_is_nan(ls)) {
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
                    sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o);
                }
                out[q_base + size_t(d)] = static_cast<T>(sum_o * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    """

private let kivi2FlashDecodeKernel = MLXFast.metalKernel(
    name: "basalt_kivi2_flash_decode_sdpa",
    inputNames: [
        "q_in",
        "k_packed", "k_mins", "k_scales",
        "v_packed", "v_mins", "v_scales",
        "token_chunk_ids",
        "tail_k", "tail_v",
        "shapes", "params",
    ],
    outputNames: ["out"],
    source: kivi2FlashDecodeSource,
    header: kivi2DecodeHeader
)
