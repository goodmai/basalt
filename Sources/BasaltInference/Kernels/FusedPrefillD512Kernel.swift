import Foundation
import MLX
import MLXLMCommon

enum FusedPrefillD512Kernel {
    struct Policy: Sendable, Equatable {
        var respectNAXGuard: Bool = true
        var minQueryLength: Int = 2
    }

    private struct ResolvedMask {
        let doCausal: Bool
        let hasMask: Bool
        let boolMask: Bool
        let array: MLXArray
    }

    static let headDim = 512
    static let blockQ = 16
    static let enableEnvKey = "BASALT_EXPERIMENTAL_FUSED_PREFILL_D512"
    static let disableEnvKey = "BASALT_DISABLE_FUSED_PREFILL_D512"

    static var isDisabled: Bool {
        ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    }

    static var isEnabled: Bool {
        ProcessInfo.processInfo.environment[enableEnvKey] == "1" && !isDisabled
    }

    static func shouldFuseRuntime(
        nax: Bool = PrefillAttentionScratch.deviceHasNAX,
        optIn: Bool = isEnabled
    ) -> Bool {
        !nax && optIn && !isDisabled
    }

    static func isEligible(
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

    static func attention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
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
        let nqBlocks = (qLen + blockQ - 1) / blockQ
        let shapes = MLXArray([
            Int32(batch), Int32(qHeads), Int32(kvHeads),
            Int32(qLen), Int32(kLen), Int32(nqBlocks),
        ])
        let scaleArr = MLXArray([scale])
        let template: [(String, any KernelTemplateArg)] = [
            ("T", queries.dtype),
            ("M", resolved.hasMask ? resolved.array.dtype : .float32),
            ("BK", queries.dtype == .float32 ? 8 : 16),
            ("DO_CAUSAL", resolved.doCausal),
            ("HAS_MASK", resolved.hasMask),
            ("BOOL_MASK", resolved.boolMask),
        ]
        return fusedPrefillD512MetalKernel(
            [queries, keys, values, resolved.array, scaleArr, shapes],
            template: template,
            grid: (256, nqBlocks, batch * qHeads),
            threadGroup: (256, 1, 1),
            outputShapes: [[batch, qHeads, qLen, headDim]],
            outputDTypes: [queries.dtype]
        )[0]
    }

    static func attendOrFallback(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        policy: Policy = Policy()
    ) -> MLXArray {
        let policyAllows = !policy.respectNAXGuard || shouldFuseRuntime()
        if policyAllows,
           queries.dim(2) >= policy.minQueryLength,
           let out = attention(queries: queries, keys: keys, values: values, scale: scale, mask: mask) {
            return out
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }

    private static func hasValidShapesAndDTypes(
        queries: MLXArray, keys: MLXArray, values: MLXArray
    ) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4 else { return false }
        guard queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim else {
            return false
        }
        guard queries.dim(0) == keys.dim(0), keys.dim(0) == values.dim(0),
              keys.dim(1) == values.dim(1), keys.dim(2) == values.dim(2) else {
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
            return ResolvedMask(
                doCausal: false, hasMask: false, boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
        case .causal:
            return ResolvedMask(
                doCausal: true, hasMask: false, boolMask: false,
                array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
        case .array(let arr):
            return resolveArrayMask(arr, targetShape: targetShape)
        case .arrays(let list):
            if list.isEmpty {
                return ResolvedMask(
                    doCausal: false, hasMask: false, boolMask: false,
                    array: MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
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
        let resolvedArray = empty
            ? MLXArray.zeros([1, 1, 1, 1], dtype: arr.dtype)
            : MLX.broadcast(padded, to: targetShape)
        return ResolvedMask(doCausal: false, hasMask: true, boolMask: boolMask, array: resolvedArray)
    }
}

private enum FusedPrefillD512MSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>

        static inline float fused_d512_nan_max(float a, float b) {
            return (isnan(a) || isnan(b)) ? NAN : max(a, b);
        }

        static inline float fused_d512_apply_mask(
            float score,
            float mv,
            bool valid_col,
            bool has_mask,
            bool bool_mask
        ) {
            if (!valid_col) {
                return -INFINITY;
            }
            if (has_mask) {
                if (bool_mask) {
                    return (mv != 0.0f) ? score : -INFINITY;
                }
                return score + mv;
            }
            return score;
        }
        """

    static let prologue = """
        constexpr int BQ = 16;
        constexpr int WN = 4;
        constexpr int WM = BQ / 8;
        constexpr int D = 512;
        constexpr int DH = D / WN;
        constexpr int TDH = DH / 8;
        constexpr int TK = BK / 8;
        constexpr int PAD_KV = (BK == 8) ? 4 : 8;
        constexpr int LD_KV = D + PAD_KV;
        constexpr float kLog2E = 1.4426950408889634f;

        const int B = shapes[0];
        const int H_q = shapes[1];
        const int H_kv = shapes[2];
        const int N_q = shapes[3];
        const int N_k = shapes[4];
        const int NQ = shapes[5];
        const int BH = B * H_q;

        const int tg_q = int(threadgroup_position_in_grid.y);
        const int bh = int(threadgroup_position_in_grid.z);
        if (tg_q >= NQ || bh >= BH) { return; }

        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int lin_tid = int(thread_index_in_threadgroup);
        const int row_group = sg / WN;
        const int d_part = sg % WN;
        const int qid = lane / 4;
        const int sm = (qid & 4) + ((lane / 2) % 4);
        const int sn = (qid & 2) * 2 + (lane % 2) * 2;

        const int b = bh / H_q;
        const int h_q = bh % H_q;
        const int h_kv = h_q / (H_q / H_kv);

        const int q_base = tg_q * BQ + row_group * 8;
        const int q_row = q_base + sm;
        const bool valid_q = (q_row < N_q);

        const int64_t q_head_base = int64_t(b) * q_strides[0] + int64_t(h_q) * q_strides[1];
        const int64_t q_s2 = q_strides[2];
        const int64_t q_s3 = q_strides[3];
        const int d_base = d_part * DH;

        T q_reg[TDH][2];
        simdgroup_float8x8 o_acc[TDH];
        for (int dd = 0; dd < TDH; ++dd) {
            o_acc[dd] = simdgroup_float8x8(0.0f);
            if (valid_q) {
                const int d_col = d_base + dd * 8 + sn;
                const int64_t q_off = q_head_base + int64_t(q_row) * q_s2 + int64_t(d_col) * q_s3;
                q_reg[dd][0] = q[q_off];
                q_reg[dd][1] = q[q_off + q_s3];
            } else {
                q_reg[dd][0] = static_cast<T>(0.0f);
                q_reg[dd][1] = static_cast<T>(0.0f);
            }
        }

        threadgroup T kv_smem[BK * LD_KV];
        threadgroup float s_xchg[WM * WN * TK * 64];

        const float scale = scale_arr[0];
        float m_run = -INFINITY;
        float l_run = 0.0f;
        const int xchg_base = (row_group * WN) * TK * 64 + lane * 2;
        const int my_xchg = (row_group * WN + d_part) * TK * 64 + lane * 2;

        const int64_t k_head_base = int64_t(b) * k_strides[0] + int64_t(h_kv) * k_strides[1];
        const int64_t k_s2 = k_strides[2];
        const int64_t k_s3 = k_strides[3];
        const int64_t v_head_base = int64_t(b) * v_strides[0] + int64_t(h_kv) * v_strides[1];
        const int64_t v_s2 = v_strides[2];
        const int64_t v_s3 = v_strides[3];
        const int64_t mask_row_base = (HAS_MASK && valid_q)
            ? (int64_t(b) * mask_strides[0] + int64_t(h_q) * mask_strides[1] + int64_t(q_row) * mask_strides[2])
            : 0;
        const int64_t mask_s3 = HAS_MASK ? mask_strides[3] : 0;

        const int tg_q_end = min(N_q - 1, tg_q * BQ + BQ - 1);
        const int tg_k_limit = DO_CAUSAL ? max(0, min(N_k, N_k - N_q + tg_q_end + 1)) : N_k;
        const int k_limit = DO_CAUSAL ? (N_k - N_q + q_row) : (N_k - 1);
        """
}

private enum FusedPrefillD512MSLLoop {
    static let body = """
        for (int k_base = 0; k_base < tg_k_limit; k_base += BK) {
            for (int kr = 0; kr < BK; ++kr) {
                const int k_idx = k_base + kr;
                const int dst = kr * LD_KV;
                if (k_idx < N_k) {
                    const device T* k_row = k + k_head_base + int64_t(k_idx) * k_s2;
                    kv_smem[dst + lin_tid] = k_row[int64_t(lin_tid) * k_s3];
                    kv_smem[dst + lin_tid + 256] = k_row[int64_t(lin_tid + 256) * k_s3];
                } else {
                    kv_smem[dst + lin_tid] = static_cast<T>(0.0f);
                    kv_smem[dst + lin_tid + 256] = static_cast<T>(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_mat[TK];
            for (int ik = 0; ik < TK; ++ik) {
                s_mat[ik] = simdgroup_float8x8(0.0f);
            }
            for (int dd = 0; dd < TDH; ++dd) {
                simdgroup_float8x8 q_mat;
                q_mat.thread_elements()[0] = float(q_reg[dd][0]);
                q_mat.thread_elements()[1] = float(q_reg[dd][1]);
                const int d_off = d_base + dd * 8 + sm;
                for (int ik = 0; ik < TK; ++ik) {
                    const int k0 = ik * 8 + sn;
                    simdgroup_float8x8 k_mat;
                    k_mat.thread_elements()[0] = float(kv_smem[k0 * LD_KV + d_off]);
                    k_mat.thread_elements()[1] = float(kv_smem[(k0 + 1) * LD_KV + d_off]);
                    simdgroup_multiply_accumulate(s_mat[ik], q_mat, k_mat, s_mat[ik]);
                }
            }

            for (int ik = 0; ik < TK; ++ik) {
                s_xchg[my_xchg + ik * 64] = s_mat[ik].thread_elements()[0];
                s_xchg[my_xchg + ik * 64 + 1] = s_mat[ik].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s_full[TK][2];
            float tile_max = -INFINITY;
            for (int ik = 0; ik < TK; ++ik) {
                const int idx0 = xchg_base + ik * 64;
                const int idx1 = xchg_base + (TK + ik) * 64;
                const int idx2 = xchg_base + (2 * TK + ik) * 64;
                const int idx3 = xchg_base + (3 * TK + ik) * 64;
                const float raw0 = (s_xchg[idx0] + s_xchg[idx1]) + (s_xchg[idx2] + s_xchg[idx3]);
                const float raw1 = (s_xchg[idx0 + 1] + s_xchg[idx1 + 1]) + (s_xchg[idx2 + 1] + s_xchg[idx3 + 1]);
                const int k_col0 = k_base + ik * 8 + sn;
                const bool valid0 = valid_q && (k_col0 < N_k) && (!DO_CAUSAL || (k_col0 <= k_limit));
                const bool valid1 = valid_q && ((k_col0 + 1) < N_k) && (!DO_CAUSAL || ((k_col0 + 1) <= k_limit));
                const float mv0 = (HAS_MASK && valid0) ? float(mask[mask_row_base + int64_t(k_col0) * mask_s3]) : 0.0f;
                const float mv1 = (HAS_MASK && valid1) ? float(mask[mask_row_base + int64_t(k_col0 + 1) * mask_s3]) : 0.0f;
                const float v0 = fused_d512_apply_mask(
                    raw0 * scale, mv0, valid0, HAS_MASK, BOOL_MASK);
                const float v1 = fused_d512_apply_mask(
                    raw1 * scale, mv1, valid1, HAS_MASK, BOOL_MASK);
                s_full[ik][0] = v0;
                s_full[ik][1] = v1;
                tile_max = fused_d512_nan_max(tile_max, fused_d512_nan_max(v0, v1));
            }

            tile_max = fused_d512_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = fused_d512_nan_max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float m_new = fused_d512_nan_max(m_run, tile_max);
            const bool bad_row = isnan(m_new);
            const bool active_row = bad_row || (m_new != -INFINITY);
            const float alpha = bad_row ? NAN : ((m_run != -INFINITY && active_row) ? exp2((m_run - m_new) * kLog2E) : 0.0f);
            float tile_sum = 0.0f;
            simdgroup_float8x8 p_mat[TK];
            for (int ik = 0; ik < TK; ++ik) {
                const float p0 = bad_row ? NAN : ((active_row && s_full[ik][0] != -INFINITY) ? exp2((s_full[ik][0] - m_new) * kLog2E) : 0.0f);
                const float p1 = bad_row ? NAN : ((active_row && s_full[ik][1] != -INFINITY) ? exp2((s_full[ik][1] - m_new) * kLog2E) : 0.0f);
                p_mat[ik].thread_elements()[0] = p0;
                p_mat[ik].thread_elements()[1] = p1;
                tile_sum += p0 + p1;
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            l_run = l_run * alpha + tile_sum;
            m_run = m_new;
            for (int dd = 0; dd < TDH; ++dd) {
                o_acc[dd].thread_elements()[0] *= alpha;
                o_acc[dd].thread_elements()[1] *= alpha;
            }

            for (int kr = 0; kr < BK; ++kr) {
                const int k_idx = k_base + kr;
                const int dst = kr * LD_KV;
                if (k_idx < N_k) {
                    const device T* v_row = v + v_head_base + int64_t(k_idx) * v_s2;
                    kv_smem[dst + lin_tid] = v_row[int64_t(lin_tid) * v_s3];
                    kv_smem[dst + lin_tid + 256] = v_row[int64_t(lin_tid + 256) * v_s3];
                } else {
                    kv_smem[dst + lin_tid] = static_cast<T>(0.0f);
                    kv_smem[dst + lin_tid + 256] = static_cast<T>(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int ik = 0; ik < TK; ++ik) {
                const int v_row_off = (ik * 8 + sm) * LD_KV + d_base + sn;
                for (int dd = 0; dd < TDH; ++dd) {
                    simdgroup_float8x8 v_mat;
                    const int off = v_row_off + dd * 8;
                    v_mat.thread_elements()[0] = float(kv_smem[off]);
                    v_mat.thread_elements()[1] = float(kv_smem[off + 1]);
                    simdgroup_multiply_accumulate(o_acc[dd], p_mat[ik], v_mat, o_acc[dd]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_q) {
            const float inv_l = (isnan(l_run) || isnan(m_run)) ? NAN : ((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
            const size_t o_base = (size_t(bh) * size_t(N_q) + size_t(q_row)) * size_t(D);
            for (int dd = 0; dd < TDH; ++dd) {
                const int d_col = d_base + dd * 8 + sn;
                out[o_base + size_t(d_col)] = static_cast<T>(o_acc[dd].thread_elements()[0] * inv_l);
                out[o_base + size_t(d_col + 1)] = static_cast<T>(o_acc[dd].thread_elements()[1] * inv_l);
            }
        }
        """

    static let source = FusedPrefillD512MSL.prologue + "\n" + body
}

private let fusedPrefillD512MetalKernel = MLXFast.metalKernel(
    name: "basalt_flash_prefill_d512",
    inputNames: ["q", "k", "v", "mask", "scale_arr", "shapes"],
    outputNames: ["out"],
    source: FusedPrefillD512MSLLoop.source,
    header: FusedPrefillD512MSL.header,
    ensureRowContiguous: false
)
