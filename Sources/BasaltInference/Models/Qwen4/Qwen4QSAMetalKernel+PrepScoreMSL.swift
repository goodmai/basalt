import MLX

enum Qwen4QSAPrepScoreMSL {
    static let header = """
        #include <metal_atomic>
        #include <metal_math>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>

        template <typename P>
        inline uint q4q_u32(P ptr, int idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline int q4q_i32(P ptr, int idx) {
            return int(ptr[idx]);
        }

        inline uint q4q_okey(float f) {
            if (f == 0.0f) { return 0x80000000u; }
            const uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }

        template <int D>
        inline float q4q_fwht_tg(float x, threadgroup float* row, ushort tid, ushort lane) {
            x *= rsqrt(float(D));
            for (ushort h = 1; h < (D < 32 ? D : 32); h <<= 1) {
                const float y = simd_shuffle_xor(x, h);
                x = ((lane & h) == 0u) ? (x + y) : (y - x);
            }
            if (D > 32) {
                row[tid] = x;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float y32 = row[tid ^ 32u];
                x = ((tid & 32u) == 0u) ? (x + y32) : (y32 - x);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (D > 64) {
                row[tid] = x;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float y64 = row[tid ^ 64u];
                x = ((tid & 64u) == 0u) ? (x + y64) : (y64 - x);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (D > 128) {
                row[tid] = x;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float y128 = row[tid ^ 128u];
                x = ((tid & 128u) == 0u) ? (x + y128) : (y128 - x);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return x;
        }

        template <bool RAW, typename P>
        inline uint2 q4q_radix_thresh(
            P src, ulong base, uint count, uint budget,
            threadgroup atomic_uint* hist, threadgroup uint* sgs, threadgroup uint* sel,
            int tid, int sg, int lane
        ) {
            uint prefix = 0u, pmask = 0u, need = budget;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint b = uint(tid); b < count; b += 256u) {
                    const uint k = RAW ? q4q_okey(float(src[base + ulong(b)])) : uint(src[base + ulong(b)]);
                    if ((k & pmask) == prefix) { atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cnt = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
                const uint ex = simd_prefix_exclusive_sum(cnt);
                if (lane == 31) { sgs[sg] = ex + cnt; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint above = ex;
                for (int i = 0; i < sg; ++i) { above += sgs[i]; }
                if (above < need && above + cnt >= need) { sel[0] = uint(255 - tid); sel[1] = need - above; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shift; pmask |= 255u << shift; need = sel[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return uint2(prefix, need);
        }

        template <bool RAW, typename P>
        inline uint2 q4q_radix_part(
            P src, ulong base, uint count, uint thresh, uint need_eq,
            threadgroup uint* sgs, threadgroup uint* sgs2, int tid, int sg, int lane
        ) {
            const uint per = (count + 255u) / 256u;
            const uint b0 = min(count, uint(tid) * per), b1 = min(count, b0 + per);
            uint gt = 0u, eq = 0u;
            for (uint b = b0; b < b1; ++b) {
                const uint k = RAW ? q4q_okey(float(src[base + ulong(b)])) : uint(src[base + ulong(b)]);
                if (k > thresh) { gt += 1u; } else if (k == thresh) { eq += 1u; }
            }
            const uint eqb = simd_prefix_exclusive_sum(eq);
            if (lane == 31) { sgs2[sg] = eqb + eq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_before = eqb;
            for (int i = 0; i < sg; ++i) { eq_before += sgs2[i]; }
            const uint eq_take = (eq_before >= need_eq) ? 0u : min(eq, need_eq - eq_before);
            const uint mine = gt + eq_take, mb = simd_prefix_exclusive_sum(mine);
            if (lane == 31) { sgs[sg] = mb + mine; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = mb;
            for (int i = 0; i < sg; ++i) { off += sgs[i]; }
            return uint2(eq_take, off);
        }

        template <bool RAW, typename P>
        inline void q4q_emit_cells(
            P src, ulong base, uint count, uint2 tn, uint2 po,
            uint compress_ratio, uint max_budget, device int* out, int tid
        ) {
            const uint per = (count + 255u) / 256u;
            const uint b0 = min(count, uint(tid) * per), b1 = min(count, b0 + per);
            uint left = po.x, off = po.y;
            for (uint b = b0; b < b1; ++b) {
                const uint k = RAW ? q4q_okey(float(src[base + ulong(b)])) : uint(src[base + ulong(b)]);
                bool take = (k > tn.x);
                if (!take && k == tn.x && left > 0u) { take = true; left -= 1u; }
                if (take) {
                    const uint cellOff = off * compress_ratio, baseCell = b * compress_ratio;
                    for (uint c = 0u; c < compress_ratio; ++c) { if (cellOff + c < max_budget) { out[cellOff + c] = int(baseCell + c); } }
                    off += 1u;
                }
            }
        }

        template <bool HAS_IDX>
        inline void q4q_compact_tg(
            threadgroup const uint* src_key, threadgroup const uint* src_idx, uint base_idx,
            uint count, uint2 tn, uint2 po,
            threadgroup uint* dst_key, threadgroup uint* dst_idx, uint dst_off, int tid
        ) {
            const uint per = (count + 255u) / 256u;
            const uint b0 = min(count, uint(tid) * per), b1 = min(count, b0 + per);
            uint left = po.x, off = dst_off + po.y;
            for (uint b = b0; b < b1; ++b) {
                const uint k = src_key[b];
                bool take = (k > tn.x);
                if (!take && k == tn.x && left > 0u) { take = true; left -= 1u; }
                if (take) {
                    dst_key[off] = k;
                    dst_idx[off] = HAS_IDX ? src_idx[b] : (base_idx + b);
                    off += 1u;
                }
            }
        }
        """

    static let kvQuantSource = """
        const int NTOK = k_in_shape[2];
        const int hGlobal = int(threadgroup_position_in_grid.x);
        const int tokGlobal = int(threadgroup_position_in_grid.y);
        const int b = tokGlobal / NTOK;
        const int t = tokGlobal % NTOK;
        const int isV = (hGlobal >= QKV) ? 1 : 0;
        const int h = isV ? (hGlobal - QKV) : hGlobal;
        const ushort tid = ushort(thread_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);
        const ushort sg = ushort(simdgroup_index_in_threadgroup);
        const ulong rowIdx = ((ulong(b) * ulong(QKV) + ulong(h)) * ulong(NTOK) + ulong(t));

        threadgroup float row[256];
        threadgroup float amax[8];

        float x = float((isV ? v_in : k_in)[rowIdx * ulong(QD) + ulong(tid)]);
        if (KV_MODE == 3) {
            x = q4q_fwht_tg<QD>(x, row, tid, lane);
            float amax_v = fabs(x);
            float mval = x;
            for (ushort o = 16; o > 0; o >>= 1) {
                const float a_o = simd_shuffle_xor(amax_v, o);
                const float v_o = simd_shuffle_xor(mval, o);
                if (a_o > amax_v || (a_o == amax_v && v_o > mval)) {
                    amax_v = a_o;
                    mval = v_o;
                }
            }
            const half sh = half(mval / -8.0f);
            const float sf = float(sh);
            int q = (sf != 0.0f) ? clamp(int(rint(x / sf)) + 8, 0, 15) : 8;
            const int q_other = simd_shuffle_xor(q, 1);
            if ((tid & 1u) == 0u) {
                device uchar* dst = isV ? v_u4 : k_u4;
                dst[rowIdx * ulong(QD / 2) + ulong(tid >> 1)] = uchar(q | (q_other << 4));
            }
            if (lane == 0u) {
                (isV ? v_sc : k_sc)[rowIdx * ulong(SC_N) + ulong(sg)] = sh;
            }
        } else {
            const int grpSize = (QD >= 64) ? 64 : QD;
            const int g = int(tid) / grpSize;
            float m = simd_max(fabs(x));
            if (lane == 0u) { amax[sg] = m; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (grpSize == 64) {
                m = max(amax[2 * g], amax[2 * g + 1]);
            }
            if (KV_MODE == 2 && isV == 1) {
                const half sh = half(m / 7.0f);
                const float sf = float(sh);
                int q = (sf > 0.0f) ? clamp(int(rint(x / sf)), -7, 7) : 0;
                const int q_other = simd_shuffle_xor(q, 1);
                if ((tid & 1u) == 0u) {
                    v_u4[rowIdx * ulong(QD / 2) + ulong(tid >> 1)] = uchar((q + 8) | ((q_other + 8) << 4));
                }
                if ((int(tid) % grpSize) == 0) {
                    v_sc[rowIdx * ulong(SC_N) + ulong(g)] = sh;
                }
            } else {
                const half sh = half(m / 127.0f);
                const float sf = float(sh);
                int q = (sf > 0.0f) ? clamp(int(rint(x / sf)), -127, 127) : 0;
                (isV ? v_i8 : k_i8)[rowIdx * ulong(QD) + ulong(tid)] = char(q);
                if ((int(tid) % grpSize) == 0) {
                    (isV ? v_sc : k_sc)[rowIdx * ulong(SC_N) + ulong(g)] = sh;
                }
            }
        }
        """

    static let qFwhtSource = """
        const int NTOK = q_in_shape[2];
        const int h = int(threadgroup_position_in_grid.x);
        const int tokGlobal = int(threadgroup_position_in_grid.y);
        const int b = tokGlobal / NTOK;
        const int t = tokGlobal % NTOK;
        const ushort tid = ushort(thread_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);
        threadgroup float row[256];
        const ulong idx = (((ulong(b) * ulong(QH) + ulong(h)) * ulong(NTOK) + ulong(t)) * ulong(QD)) + ulong(tid);
        const float x = float(q_in[idx]);
        q_out[idx] = static_cast<T>(q4q_fwht_tg<QD>(x, row, tid, lane));
        """

    static let kvDequantSource = """
        const int NTOK = k_sc_shape[2];
        const int hGlobal = int(threadgroup_position_in_grid.x);
        const int tokGlobal = int(threadgroup_position_in_grid.y);
        const int b = tokGlobal / NTOK;
        const int t = tokGlobal % NTOK;
        const int isV = (hGlobal >= QKV) ? 1 : 0;
        const int h = isV ? (hGlobal - QKV) : hGlobal;
        const ushort tid = ushort(thread_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);
        const ulong rowIdx = ((ulong(b) * ulong(QKV) + ulong(h)) * ulong(NTOK) + ulong(t));
        threadgroup float row[256];

        float val = 0.0f;
        if (KV_MODE == 3) {
            const uchar byteVal = (isV ? v_u4 : k_u4)[rowIdx * ulong(QD / 2) + ulong(tid >> 1)];
            const int q = int((tid & 1u) ? (byteVal >> 4) : (byteVal & 0xFu)) - 8;
            const float sc = float((isV ? v_sc : k_sc)[rowIdx * ulong(SC_N) + ulong(tid >> 5)]);
            val = q4q_fwht_tg<QD>(float(q) * sc, row, tid, lane);
        } else {
            const int grpSize = (QD >= 64) ? 64 : QD;
            const int g = int(tid) / grpSize;
            const float sc = float((isV ? v_sc : k_sc)[rowIdx * ulong(SC_N) + ulong(g)]);
            if (KV_MODE == 2 && isV == 1) {
                const uchar byteVal = v_u4[rowIdx * ulong(QD / 2) + ulong(tid >> 1)];
                const int q = int((tid & 1u) ? (byteVal >> 4) : (byteVal & 0xFu)) - 8;
                val = float(q) * sc;
            } else {
                val = float((isV ? v_i8 : k_i8)[rowIdx * ulong(QD) + ulong(tid)]) * sc;
            }
        }
        (isV ? v_out : k_out)[rowIdx * ulong(QD) + ulong(tid)] = static_cast<TOUT>(val);
        """

    static let scoreRowsSource = """
        const int NQ = min(q_idx_shape[1], 4);
        const int GTOT = pooled_shape[1];
        const int blk0 = int(threadgroup_position_in_grid.x) * 8;
        const int b = int(threadgroup_position_in_grid.z);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int blk = blk0 + sg;
        const float scale = as_type<float>(uint(SCALE_BITS));

        threadgroup int s_nbid[4];
        if (sg == 0 && lane < NQ) {
            s_nbid[lane] = q4q_i32(complete_groups, b * NQ + lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int top = 0;
        for (int qi = 0; qi < NQ; ++qi) {
            top = max(top, s_nbid[qi]);
        }
        if (blk >= GTOT) { return; }
        if (blk >= top) {
            for (int qi = 0; qi < NQ; ++qi) {
                if (lane == 0) { scores[(ulong(b) * ulong(NQ) + ulong(qi)) * ulong(GTOT) + ulong(blk)] = -INFINITY; }
            }
            return;
        }

        if (FAST_4_128) {
            const ulong kOff = (ulong(b) * ulong(GTOT) + ulong(blk)) * 128ul + ulong(lane * 4);
            const float4 kp = float4(
                float(pooled[kOff]), float(pooled[kOff + 1ul]),
                float(pooled[kOff + 2ul]), float(pooled[kOff + 3ul])
            );
            const bool hi16 = (lane & 16) != 0;
            const bool hi8 = (lane & 8) != 0;
            for (int qi = 0; qi < NQ; ++qi) {
                const ulong rowIdx = ulong(b) * ulong(NQ) + ulong(qi);
                if (blk >= s_nbid[qi]) {
                    if (lane == 0) { scores[rowIdx * ulong(GTOT) + ulong(blk)] = -INFINITY; }
                    continue;
                }
                const ulong qBase = (rowIdx * 4ul) * 128ul + ulong(lane * 4);
                float d[4];
                for (int h = 0; h < 4; ++h) {
                    const ulong hOff = qBase + ulong(h * 128);
                    const float4 q4 = float4(
                        float(q_idx[hOff]), float(q_idx[hOff + 1ul]),
                        float(q_idx[hOff + 2ul]), float(q_idx[hOff + 3ul])
                    );
                    d[h] = kp.x * q4.x + kp.y * q4.y + kp.z * q4.z + kp.w * q4.w;
                }
                float r2[2];
                for (int i = 0; i < 2; ++i) {
                    r2[i] = (hi16 ? d[i + 2] : d[i]) + simd_shuffle_xor(hi16 ? d[i] : d[i + 2], 16);
                }
                float r = (hi8 ? r2[1] : r2[0]) + simd_shuffle_xor(hi8 ? r2[0] : r2[1], 8);
                r += simd_shuffle_xor(r, 4);
                r += simd_shuffle_xor(r, 2);
                r += simd_shuffle_xor(r, 1);
                const float s1 = simd_shuffle(r, 8);
                const float s2 = simd_shuffle(r, 16);
                const float s3 = simd_shuffle(r, 24);
                if (lane == 0) {
                    const float sumRelu = max(r, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f);
                    scores[rowIdx * ulong(GTOT) + ulong(blk)] = sumRelu * scale;
                }
            }
        } else {
            constexpr int E = (ID + 31) / 32;
            float kp[E];
            const ulong kOff = (ulong(b) * ulong(GTOT) + ulong(blk)) * ulong(ID);
            for (int i = 0; i < E; ++i) {
                const int d = i * 32 + lane;
                kp[i] = (d < ID) ? float(pooled[kOff + ulong(d)]) : 0.0f;
            }
            for (int qi = 0; qi < NQ; ++qi) {
                const ulong rowIdx = ulong(b) * ulong(NQ) + ulong(qi);
                if (blk >= s_nbid[qi]) {
                    if (lane == 0) { scores[rowIdx * ulong(GTOT) + ulong(blk)] = -INFINITY; }
                    continue;
                }
                float sumRelu = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    const ulong qOff = (rowIdx * ulong(IH) + ulong(h)) * ulong(ID);
                    float d = 0.0f;
                    for (int i = 0; i < E; ++i) {
                        const int di = i * 32 + lane;
                        const float qv = (di < ID) ? float(q_idx[qOff + ulong(di)]) : 0.0f;
                        d = fma(qv, kp[i], d);
                    }
                    d = simd_sum(d);
                    sumRelu += max(d, 0.0f);
                }
                if (lane == 0) {
                    scores[rowIdx * ulong(GTOT) + ulong(blk)] = sumRelu * scale;
                }
            }
        }
        """

    static let scoreMMSIMDSource = """
        const int NTOK = q_idx_shape[1];
        const int GTOT = pooled_shape[1];
        const int b0 = int(threadgroup_position_in_grid.x) * 32;
        const int t0 = int(threadgroup_position_in_grid.y) * 16;
        const int b = int(threadgroup_position_in_grid.z);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int tid = sg * 32 + lane;
        const float scale = as_type<float>(uint(SCALE_BITS));

        threadgroup float kTile[32][128];
        threadgroup float qTile[16][128];
        threadgroup float outTile[16][32];

        for (int idx = tid; idx < 32 * ID; idx += 128) {
            const int bk = idx / ID;
            const int d = idx % ID;
            const int blk = b0 + bk;
            kTile[bk][d] = (blk < GTOT) ? float(pooled[(ulong(b) * ulong(GTOT) + ulong(blk)) * ulong(ID) + ulong(d)]) : 0.0f;
        }
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            outTile[idx >> 5][idx & 31] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = 0; h < IH; ++h) {
            for (int idx = tid; idx < 16 * ID; idx += 128) {
                const int tt = idx / ID;
                const int d = idx % ID;
                const int tok = t0 + tt;
                qTile[tt][d] = (tok < NTOK)
                    ? float(q_idx[((ulong(b) * ulong(NTOK) + ulong(tok)) * ulong(IH) + ulong(h)) * ulong(ID) + ulong(d)])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc[2][4];
            for (int r8 = 0; r8 < 2; ++r8) {
                for (int c8 = 0; c8 < 4; ++c8) {
                    acc[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            for (int kb = 0; kb < ID; kb += 8) {
                simdgroup_float8x8 mq[2];
                for (int r8 = 0; r8 < 2; ++r8) {
                    simdgroup_load(mq[r8], &qTile[r8 * 8][kb], 128);
                }
                for (int c8 = 0; c8 < 4; ++c8) {
                    simdgroup_float8x8 mk;
                    simdgroup_load(mk, &kTile[c8 * 8][kb], 128, ulong2(0, 0), true);
                    for (int r8 = 0; r8 < 2; ++r8) {
                        simdgroup_multiply_accumulate(acc[r8][c8], mq[r8], mk, acc[r8][c8]);
                    }
                }
            }
            threadgroup float tmp[16][32];
            if (sg == 0) {
                for (int r8 = 0; r8 < 2; ++r8) {
                    for (int c8 = 0; c8 < 4; ++c8) {
                        simdgroup_store(acc[r8][c8], &tmp[r8 * 8][c8 * 8], 32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int tt = idx >> 5;
                const int j = idx & 31;
                outTile[tt][j] += max(tmp[tt][j], 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int tt = idx >> 5;
            const int j = idx & 31;
            const int tok = t0 + tt;
            const int blk = b0 + j;
            if (tok < NTOK && blk < GTOT) {
                const int cg = q4q_i32(complete_groups, b * NTOK + tok);
                scores[(ulong(b) * ulong(NTOK) + ulong(tok)) * ulong(GTOT) + ulong(blk)] = (blk < cg) ? (outTile[tt][j] * scale) : -INFINITY;
            }
        }
        """

    static let scoreMMMPPSource = """
        const int NTOK = q_idx_shape[1];
        const int GTOT = pooled_shape[1];
        const int b0 = int(threadgroup_position_in_grid.x) * 64;
        const int t0 = int(threadgroup_position_in_grid.y) * 16;
        const int b = int(threadgroup_position_in_grid.z);
        const int tid = int(thread_index_in_threadgroup);
        const float scale = as_type<float>(uint(SCALE_BITS));

        threadgroup float ot[64 * 64];
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(
            (device half*)q_idx + ulong(b) * ulong(NTOK) * ulong(IH) * ulong(ID),
            dextents<int32_t, 2>(ID, NTOK * IH)
        );
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
            (device half*)pooled + ulong(b) * ulong(GTOT) * ulong(ID),
            dextents<int32_t, 2>(ID, GTOT)
        );
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(
            ot, dextents<int32_t, 2>(64, 64)
        );
        constexpr auto desc = matmul2d_descriptor(
            64, 64, dynamic_length_v<int>, false, true, false
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tQ.slice(0, t0 * IH);
        auto mB = tK.slice(0, b0);
        op.run(mA, mB, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = tid; idx < 16 * 64; idx += 128) {
            const int tt = idx >> 6;
            const int j = idx & 63;
            const int tok = t0 + tt;
            const int blk = b0 + j;
            if (tok < NTOK && blk < GTOT) {
                const int cg = q4q_i32(complete_groups, b * NTOK + tok);
                if (blk < cg) {
                    float s = 0.0f;
                    for (int h = 0; h < IH; ++h) {
                        s += max(ot[(tt * IH + h) * 64 + j], 0.0f);
                    }
                    scores[(ulong(b) * ulong(NTOK) + ulong(tok)) * ulong(GTOT) + ulong(blk)] = s * scale;
                } else {
                    scores[(ulong(b) * ulong(NTOK) + ulong(tok)) * ulong(GTOT) + ulong(blk)] = -INFINITY;
                }
            }
        }
        """

    static let topk2Source = """
        const int GTOT = scores_shape[1], MAX_BUDGET = q4q_i32(dims, 0);
        const int row = int(threadgroup_position_in_grid.x), tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
        threadgroup atomic_uint hist[256];
        threadgroup uint sgs[8], sgs2[8], sel[2], tg_keys[4096], tg_ckey[1024], tg_cidx[1024];
        const uint n_kv = q4q_u32(query_counts, row), raw_bid = n_kv / uint(COMPRESS_RATIO);
        const uint n_bid = min(raw_bid, uint(GTOT)), tail_start = raw_bid * uint(COMPRESS_RATIO);
        const uint tail_len = n_kv - tail_start, K = uint(GROUP_BUDGET);
        device int* out = ids + ulong(row) * ulong(MAX_BUDGET);
        const ulong scBase = ulong(row) * ulong(GTOT);

        if (n_bid <= K) {
            const uint limit = min(n_kv, uint(MAX_BUDGET));
            for (uint c = uint(tid); c < limit; c += 256u) { out[c] = int(c); }
            if (tid == 0) { counts_out[row] = int(limit); }
            return;
        }

        const uint baseOut = K * uint(COMPRESS_RATIO);
        if (n_bid <= 512u || (n_bid > 4096u && K > 512u)) {
            const uint2 tn = q4q_radix_thresh<true>(scores, scBase, n_bid, K, hist, sgs, sel, tid, sg, lane);
            const uint2 po = q4q_radix_part<true>(scores, scBase, n_bid, tn.x, tn.y, sgs, sgs2, tid, sg, lane);
            q4q_emit_cells<true>(scores, scBase, n_bid, tn, po, uint(COMPRESS_RATIO), uint(MAX_BUDGET), out, tid);
        } else if (n_bid <= 4096u) {
            for (uint b = uint(tid); b < n_bid; b += 256u) { tg_keys[b] = q4q_okey(scores[scBase + ulong(b)]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint2 tn = q4q_radix_thresh<false>(tg_keys, 0ul, n_bid, K, hist, sgs, sel, tid, sg, lane);
            const uint2 po = q4q_radix_part<false>(tg_keys, 0ul, n_bid, tn.x, tn.y, sgs, sgs2, tid, sg, lane);
            q4q_emit_cells<false>(tg_keys, 0ul, n_bid, tn, po, uint(COMPRESS_RATIO), uint(MAX_BUDGET), out, tid);
        } else {
            uint cand_count = 0u;
            for (uint t0 = 0u; t0 < n_bid; t0 += 4096u) {
                const uint tlen = min(4096u, n_bid - t0);
                for (uint i = uint(tid); i < tlen; i += 256u) { tg_keys[i] = q4q_okey(scores[scBase + ulong(t0 + i)]); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tlen <= K) {
                    for (uint i = uint(tid); i < tlen; i += 256u) {
                        tg_ckey[cand_count + i] = tg_keys[i];
                        tg_cidx[cand_count + i] = t0 + i;
                    }
                    cand_count += tlen;
                } else {
                    const uint2 tn = q4q_radix_thresh<false>(tg_keys, 0ul, tlen, K, hist, sgs, sel, tid, sg, lane);
                    const uint2 po = q4q_radix_part<false>(tg_keys, 0ul, tlen, tn.x, tn.y, sgs, sgs2, tid, sg, lane);
                    q4q_compact_tg<false>(tg_keys, tg_keys, t0, tlen, tn, po, tg_ckey, tg_cidx, cand_count, tid);
                    cand_count += K;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cand_count > K) {
                    const uint2 tn2 = q4q_radix_thresh<false>(tg_ckey, 0ul, cand_count, K, hist, sgs, sel, tid, sg, lane);
                    const uint2 po2 = q4q_radix_part<false>(tg_ckey, 0ul, cand_count, tn2.x, tn2.y, sgs, sgs2, tid, sg, lane);
                    q4q_compact_tg<true>(tg_ckey, tg_cidx, 0u, cand_count, tn2, po2, tg_keys, tg_keys + 512u, 0u, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = uint(tid); i < K; i += 256u) {
                        tg_ckey[i] = tg_keys[i];
                        tg_cidx[i] = tg_keys[512u + i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cand_count = K;
                }
            }
            for (uint e = uint(tid); e < baseOut; e += 256u) {
                if (e < uint(MAX_BUDGET)) {
                    out[e] = int(tg_cidx[e / uint(COMPRESS_RATIO)] * uint(COMPRESS_RATIO) + (e % uint(COMPRESS_RATIO)));
                }
            }
        }
        for (uint i = uint(tid); i < tail_len; i += 256u) {
            if (baseOut + i < uint(MAX_BUDGET)) { out[baseOut + i] = int(tail_start + i); }
        }
        if (tid == 0) { counts_out[row] = min(int(baseOut + tail_len), MAX_BUDGET); }
        """
}
