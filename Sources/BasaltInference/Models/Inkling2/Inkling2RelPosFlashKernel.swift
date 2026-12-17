import Foundation
import MLX

private let relPosFlashHeader = """
    #include <metal_simdgroup>
    #include <metal_math>

    template <typename P>
    inline uint ink2_rp_u32(P ptr, int idx) {
        return uint(ptr[idx]);
    }

    template <typename P>
    inline int ink2_rp_i32(P ptr, int idx) {
        return int(ptr[idx]);
    }
    """

private let relPosFlashSource = """
    const int B = int(ink2_rp_u32(params, 0));
    const int H = int(ink2_rp_u32(params, 1));
    const int KVH = int(ink2_rp_u32(params, 2));
    const int L = int(ink2_rp_u32(params, 3));
    const int K = int(ink2_rp_u32(params, 4));
    const int Q_START = ink2_rp_i32(params, 5);
    const int K_START = ink2_rp_i32(params, 6);
    const int WIN = ink2_rp_i32(params, 7);
    const int EXTENT = ink2_rp_i32(params, 8);
    const float SCALE = as_type<float>(ink2_rp_u32(params, 9));
    const int l = int(threadgroup_position_in_grid.y);
    const int bh = int(threadgroup_position_in_grid.z);
    const uint lane = uint(thread_index_in_simdgroup);
    if (l >= L || bh >= B * H) { return; }
    const int b = bh / H;
    const int h = bh - b * H;
    const int gqa = max(1, H / KVH);
    const int kh = h / gqa;
    const int qpos = Q_START + l;
    constexpr int CHUNKS = (HEAD_DIM + 31) / 32;
    float q_reg[CHUNKS];
    float o_acc[CHUNKS];
    const ulong q_base = (ulong(b * H + h) * ulong(L) + ulong(l)) * ulong(HEAD_DIM);
    for (int c = 0; c < CHUNKS; ++c) {
        const int d = c * 32 + int(lane);
        q_reg[c] = (d < HEAD_DIM) ? (float(q[q_base + ulong(d)]) * SCALE) : 0.0f;
        o_acc[c] = 0.0f;
    }
    const ulong r_base = (ulong(b * L + l) * ulong(H) + ulong(h)) * ulong(D_REL);
    const float r_reg = (int(lane) < D_REL) ? float(r[r_base + ulong(lane)]) : 0.0f;
    const ulong sink_idx = (ulong(b * L + l) * ulong(H)) + ulong(h);
    float m_max = float(sinks[sink_idx]);
    float l_sum = 1.0f;
    const int k_min_abs = (WIN > 0) ? max(K_START, qpos - WIN + 1) : K_START;
    const int k_start_idx = max(0, k_min_abs - K_START);
    const int k_end_idx = min(K, qpos - K_START + 1);
    const ulong kv_head_stride = ulong(K) * ulong(HEAD_DIM);
    const ulong kv_base = ulong(b * KVH + kh) * kv_head_stride;
    for (int k_idx = k_start_idx; k_idx < k_end_idx; ++k_idx) {
        const ulong row_off = kv_base + ulong(k_idx) * ulong(HEAD_DIM);
        float qk = 0.0f;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < HEAD_DIM) {
                qk += q_reg[c] * float(k[row_off + ulong(d)]);
            }
        }
        float score = simd_sum(qk);
        const int dist = qpos - (K_START + k_idx);
        float rb = 0.0f;
        if (dist >= 0 && dist < EXTENT && int(lane) < D_REL) {
            rb = r_reg * float(rel_proj[ulong(lane) * ulong(EXTENT) + ulong(dist)]);
        }
        score += simd_sum(rb);
        const float mn = max(m_max, score);
        const float corr = exp(m_max - mn);
        const float p = exp(score - mn);
        l_sum = l_sum * corr + p;
        m_max = mn;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + int(lane);
            if (d < HEAD_DIM) {
                o_acc[c] = o_acc[c] * corr + p * float(v[row_off + ulong(d)]);
            }
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const ulong out_base = (ulong(b * L + l) * ulong(H) + ulong(h)) * ulong(HEAD_DIM);
    for (int c = 0; c < CHUNKS; ++c) {
        const int d = c * 32 + int(lane);
        if (d < HEAD_DIM) {
            out[out_base + ulong(d)] = T(o_acc[c] * inv_l);
        }
    }
    """

private let ink2RelPosFlashKernel = MLXFast.metalKernel(
    name: "ink2_relpos_flash_attn",
    inputNames: ["q", "k", "v", "r", "rel_proj", "sinks", "params"],
    outputNames: ["out"],
    source: relPosFlashSource,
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
}

enum Inkling2RelPosFlashKernel {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    static func attend(_ req: Inkling2RelPosFlashRequest) -> MLXArray? {
        let q = req.queries
        let k = req.keys
        let v = req.values
        let b = q.dim(0)
        let h = q.dim(1)
        let l = q.dim(2)
        let headDim = q.dim(3)
        let kvh = k.dim(1)
        let kLen = k.dim(2)
        let dRel = req.relative.dim(3)
        let extent = req.relProj.dim(1)
        guard Device.defaultDevice() == .gpu,
              q.ndim == 4, k.ndim == 4, v.ndim == 4,
              b > 0, h > 0, kvh > 0, l > 0, kLen > 0, headDim > 0,
              k.dim(0) == b, k.dim(1) == kvh, k.dim(2) == kLen, k.dim(3) == headDim,
              v.dim(0) == b, v.dim(1) == kvh, v.dim(2) == kLen, v.dim(3) == headDim,
              req.relative.ndim == 4, req.relative.dim(0) == b, req.relative.dim(1) == l,
              req.relative.dim(2) == h, req.relProj.ndim == 2, req.relProj.dim(0) == dRel,
              req.sinks.size >= b * l * h,
              dRel > 0, dRel <= 32, extent > 0,
              supported.contains(q.dtype),
              q.dtype == k.dtype, k.dtype == v.dtype
        else { return nil }
        let params = MLXArray([
            UInt32(b),
            UInt32(h),
            UInt32(kvh),
            UInt32(l),
            UInt32(kLen),
            UInt32(bitPattern: Int32(req.positions.query)),
            UInt32(bitPattern: Int32(req.positions.key)),
            UInt32(bitPattern: Int32(req.window)),
            UInt32(bitPattern: Int32(extent)),
            req.scale.bitPattern,
            UInt32(0),
            UInt32(0),
        ])
        let out = ink2RelPosFlashKernel(
            [
                contiguous(q),
                contiguous(k),
                contiguous(v),
                contiguous(req.relative.asType(q.dtype)),
                contiguous(req.relProj.asType(q.dtype)),
                contiguous(req.sinks.asType(q.dtype)),
                params,
            ],
            template: [
                ("T", q.dtype),
                ("HEAD_DIM", headDim),
                ("D_REL", dRel),
            ],
            grid: (32, l, b * h),
            threadGroup: (32, 1, 1),
            outputShapes: [[b, l, h, headDim]],
            outputDTypes: [q.dtype]
        )[0]
        return out
    }
}
