import MLX

enum Qwen4QSAAttnMSL {
    static let mppHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        inline uchar4 q4q_load_u4(device const uchar* base, int64_t rowOff, int idx, int64_t stride) {
            if (stride == 1 && (((rowOff + int64_t(idx)) & 3) == 0)) {
                return *(device const uchar4*)(base + rowOff + int64_t(idx));
            }
            return uchar4(
                base[rowOff + int64_t(idx) * stride],
                base[rowOff + int64_t(idx + 1) * stride],
                base[rowOff + int64_t(idx + 2) * stride],
                base[rowOff + int64_t(idx + 3) * stride]
            );
        }
        inline char4 q4q_load_c4(device const char* base, int64_t rowOff, int idx, int64_t stride) {
            if (stride == 1 && (((rowOff + int64_t(idx)) & 3) == 0)) {
                return *(device const char4*)(base + rowOff + int64_t(idx));
            }
            return char4(
                base[rowOff + int64_t(idx) * stride],
                base[rowOff + int64_t(idx + 1) * stride],
                base[rowOff + int64_t(idx + 2) * stride],
                base[rowOff + int64_t(idx + 3) * stride]
            );
        }
        """ + "\n" + Qwen4QSAPrepScoreMSL.header

    static let attn2Source = """
        constexpr int QCH2 = 32;
        constexpr int HPG = QH / QKV;
        constexpr int QHG = (HPG > 6 && (HPG % 2) == 0) ? 2 : 1;
        constexpr int HPG_G = HPG / QHG;
        constexpr int K_ELEMS = QD / 32;
        constexpr int KV_GRP = (KV_MODE == 3) ? 32 : ((QD >= 64) ? 64 : QD);
        const float attnScale = as_type<float>(uint(SCALE_BITS));

        threadgroup float qs[HPG_G][QD];
        threadgroup float s[HPG_G][QCH2];
        threadgroup float mh[HPG_G];
        threadgroup float lh[HPG_G];
        threadgroup int cid[QCH2];

        const int NTOK = q_in_shape[2];
        const int MAX_BUDGET = ids_shape[1];
        const int chunk = int(threadgroup_position_in_grid.x);
        const int gCombined = int(threadgroup_position_in_grid.y);
        const int g = gCombined / QHG;
        const int hg = gCombined % QHG;
        const int row = int(threadgroup_position_in_grid.z);
        const int b = row / NTOK;
        const int t = row % NTOK;
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int h0 = g * HPG + hg * HPG_G;

        const int width = clamp(q4q_i32(counts_in, row), 0, MAX_BUDGET);
        const int c0 = chunk * QCH2;
        const int nchunks = (MAX_BUDGET + QCH2 - 1) / QCH2;
        device float* pp = part + ((ulong(row) * ulong(nchunks) + ulong(chunk)) * ulong(QH)) * ulong(QD + 2);
        if (c0 >= width) {
            for (int h = 0; h < HPG_G; ++h) {
                if (tid == 0) {
                    pp[ulong(h0 + h) * ulong(QD + 2) + ulong(QD)] = -INFINITY;
                    pp[ulong(h0 + h) * ulong(QD + 2) + ulong(QD + 1)] = 0.0f;
                }
            }
            return;
        }

        const int nc = min(QCH2, width - c0);
        for (int h = 0; h < HPG_G; ++h) {
            if (tid < QD) {
                qs[h][tid] = float(q_in[((ulong(b) * ulong(QH) + ulong(h0 + h)) * ulong(NTOK) + ulong(t)) * ulong(QD) + ulong(tid)]);
            }
        }
        if (tid < QCH2) {
            cid[tid] = (tid < nc) ? ids[ulong(row) * ulong(MAX_BUDGET) + ulong(c0 + tid)] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int64_t kHeadBase = int64_t(b) * k_buf_strides[0] + int64_t(g) * k_buf_strides[1];
        const int64_t kTokStride = k_buf_strides[2];
        const int64_t kDimStride = k_buf_strides[3];
        const int kLen = min(k_buf_shape[2], v_buf_shape[2]);
        const int64_t kScHeadBase = (KV_MODE != 0) ? (int64_t(b) * k_sc_strides[0] + int64_t(g) * k_sc_strides[1]) : 0;
        const int64_t kScTokStride = (KV_MODE != 0) ? k_sc_strides[2] : 0;
        const int64_t kScDimStride = (KV_MODE != 0) ? k_sc_strides[3] : 0;
        for (int c = sg; c < nc; c += 8) {
            const int64_t tokId = int64_t(cid[c]);
            const bool validTok = (tokId >= 0 && tokId < int64_t(kLen));
            const int64_t kRowOff = validTok ? (kHeadBase + tokId * kTokStride) : 0;
            const int dBase = lane * K_ELEMS;
            float kv[K_ELEMS];
            if (!validTok) {
                for (int i = 0; i < K_ELEMS; ++i) { kv[i] = 0.0f; }
            } else if (KV_MODE == 3) {
                const float scl = float(k_sc[kScHeadBase + tokId * kScTokStride + int64_t(dBase / KV_GRP) * kScDimStride]);
                for (int i = 0; i < K_ELEMS; ++i) {
                    const int dd = dBase + i;
                    const uchar byteVal = ((device const uchar*)k_buf)[kRowOff + int64_t(dd >> 1) * kDimStride];
                    kv[i] = float(int((dd & 1) ? (byteVal >> 4) : (byteVal & 0xFu)) - 8) * scl;
                }
            } else if (KV_MODE == 1 || KV_MODE == 2) {
                const float scl = float(k_sc[kScHeadBase + tokId * kScTokStride + int64_t(dBase / KV_GRP) * kScDimStride]);
                if (kDimStride == 1) {
                    device const char* kp = ((device const char*)k_buf) + kRowOff + int64_t(dBase);
                    for (int i = 0; i < K_ELEMS; ++i) { kv[i] = float(kp[i]) * scl; }
                } else {
                    for (int i = 0; i < K_ELEMS; ++i) {
                        kv[i] = float(((device const char*)k_buf)[kRowOff + int64_t(dBase + i) * kDimStride]) * scl;
                    }
                }
            } else {
                if (kDimStride == 1) {
                    device const TK* kp = ((device const TK*)k_buf) + kRowOff + int64_t(dBase);
                    for (int i = 0; i < K_ELEMS; ++i) { kv[i] = float(kp[i]); }
                } else {
                    for (int i = 0; i < K_ELEMS; ++i) {
                        kv[i] = float(((device const TK*)k_buf)[kRowOff + int64_t(dBase + i) * kDimStride]);
                    }
                }
            }
            for (int h = 0; h < HPG_G; ++h) {
                float d = 0.0f;
                for (int i = 0; i < K_ELEMS; ++i) {
                    d = fma(qs[h][dBase + i], kv[i], d);
                }
                d = simd_sum(d);
                if (lane == 0) { s[h][c] = validTok ? (d * attnScale) : -INFINITY; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = sg; h < HPG_G; h += 8) {
            const float sv = (lane < nc) ? s[h][lane] : -INFINITY;
            const float m = simd_max(sv);
            const float p = (lane < nc && isfinite(m)) ? exp(sv - m) : 0.0f;
            const float l = simd_sum(p);
            if (lane < nc) { s[h][lane] = p; }
            if (lane == 0) { mh[h] = m; lh[h] = l; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int64_t vHeadBase = int64_t(b) * v_buf_strides[0] + int64_t(g) * v_buf_strides[1];
        const int64_t vTokStride = v_buf_strides[2];
        const int64_t vDimStride = v_buf_strides[3];
        const int vLen = kLen;
        const int64_t vScHeadBase = (KV_MODE != 0) ? (int64_t(b) * v_sc_strides[0] + int64_t(g) * v_sc_strides[1]) : 0;
        const int64_t vScTokStride = (KV_MODE != 0) ? v_sc_strides[2] : 0;
        const int64_t vScDimStride = (KV_MODE != 0) ? v_sc_strides[3] : 0;
        float acc[HPG_G];
        for (int h = 0; h < HPG_G; ++h) { acc[h] = 0.0f; }
        for (int cb = 0; cb < nc; cb += 8) {
            float v[8];
            const int m = min(8, nc - cb);
            for (int c = 0; c < 8; ++c) {
                v[c] = 0.0f;
                if (c < m && tid < QD) {
                    const int64_t tokId = int64_t(cid[cb + c]);
                    if (tokId < 0 || tokId >= int64_t(vLen)) { continue; }
                    const int64_t vRowOff = vHeadBase + tokId * vTokStride;
                    if (KV_MODE == 2 || KV_MODE == 3) {
                        const uchar byteVal = ((device const uchar*)v_buf)[vRowOff + int64_t(tid >> 1) * vDimStride];
                        const int q = int((tid & 1) ? (byteVal >> 4) : (byteVal & 0xFu)) - 8;
                        const float scl = float(v_sc[vScHeadBase + tokId * vScTokStride + int64_t(tid / KV_GRP) * vScDimStride]);
                        v[c] = float(q) * scl;
                    } else if (KV_MODE == 1) {
                        const float scl = float(v_sc[vScHeadBase + tokId * vScTokStride + int64_t(tid / KV_GRP) * vScDimStride]);
                        v[c] = float(((device const char*)v_buf)[vRowOff + int64_t(tid) * vDimStride]) * scl;
                    } else {
                        v[c] = float(((device const TV*)v_buf)[vRowOff + int64_t(tid) * vDimStride]);
                    }
                }
            }
            for (int c = 0; c < m; ++c) {
                for (int h = 0; h < HPG_G; ++h) {
                    acc[h] = fma(s[h][cb + c], v[c], acc[h]);
                }
            }
        }
        if (tid < QD) {
            for (int h = 0; h < HPG_G; ++h) {
                device float* o = pp + ulong(h0 + h) * ulong(QD + 2);
                o[tid] = acc[h];
                if (tid == 0) {
                    o[QD] = mh[h];
                    o[QD + 1] = lh[h];
                }
            }
        }
        """

    static let merge2Source = """
        constexpr int QCH2 = 32;
        threadgroup float msum[256];
        const int NTOK = part_shape[1];
        const int nchunks = part_shape[2];
        const int h = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        const int b = row / NTOK;
        const int t = row % NTOK;
        const ushort tid = ushort(thread_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);

        const int rawWidth = q4q_i32(counts_in, row);
        const uint width = (rawWidth > 0) ? uint(rawWidth) : 0u;
        const int nc = (width > 0u) ? int(min(uint(nchunks), (width + uint(QCH2) - 1u) / uint(QCH2))) : 0;
        device const float* pp = part + (ulong(row) * ulong(nchunks) * ulong(QH) + ulong(h)) * ulong(QD + 2);

        float M = -INFINITY;
        for (int k = 0; k < nc; ++k) {
            M = max(M, pp[ulong(k) * ulong(QH) * ulong(QD + 2) + ulong(QD)]);
        }
        float L = 0.0f;
        float o = 0.0f;
        if (isfinite(M)) {
            for (int k = 0; k < nc; ++k) {
                device const float* q = pp + ulong(k) * ulong(QH) * ulong(QD + 2);
                const float qm = q[QD];
                if (isfinite(qm)) {
                    const float e = exp(qm - M);
                    L = fma(q[QD + 1], e, L);
                    o = fma(q[tid], e, o);
                }
            }
        }
        o = (L > 0.0f) ? (o / L) : 0.0f;
        if (KV_MODE == 3) {
            o = q4q_fwht_tg<QD>(o, msum, tid, lane);
        }
        if (FUSE_GATE) {
            const ulong outIdx = (ulong(row) * ulong(QH) + ulong(h)) * ulong(QD) + ulong(tid);
            const float gv = float(gate_in[outIdx]);
            const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gv));
            out_buf[outIdx] = static_cast<TOUT>(o * sig);
        } else {
            const ulong outIdx = ((ulong(b) * ulong(QH) + ulong(h)) * ulong(NTOK) + ulong(t)) * ulong(QD) + ulong(tid);
            out_buf[outIdx] = static_cast<TOUT>(o);
        }
        """

    static let flashMPPSource = """
        constexpr int QCH = 64;
        constexpr int HPG = QH / QKV;
        const float attnScale = as_type<float>(uint(SCALE_BITS));

        threadgroup float sp[4][16 * QCH];
        threadgroup half p[16 * QCH];
        threadgroup int cid[QCH];
        threadgroup float fac[16];
        threadgroup float lsum[16];
        threadgroup float mrun[16];

        const int NTOK = qh_in_shape[1];
        const int MAX_BUDGET = ids_shape[1];
        const int g = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        const int b = row / NTOK;
        const int t = row % NTOK;
        const ushort tid = ushort(thread_index_in_threadgroup);
        const ushort sg = ushort(simdgroup_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);

        const int width = clamp(q4q_i32(counts_in, row), 0, MAX_BUDGET);
        const int nch = (width > 0) ? ((width + QCH - 1) / QCH) : 0;
        if (tid < 16u) {
            mrun[tid] = -INFINITY;
            lsum[tid] = 0.0f;
            if (tid >= uint(HPG)) { fac[tid] = 0.0f; }
        }
        for (int it = int(tid); it < (16 - HPG) * QCH; it += 128) {
            p[HPG * QCH + it] = half(0.0h);
        }

        constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(
            (device half*)qh_in + (ulong(row) * ulong(QH) + ulong(g * HPG)) * ulong(QD),
            dextents<int32_t, 2>(QD, HPG)
        );
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
        threadgroup half* kv_tg = (threadgroup half*)&sp[sg][0];
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(kv_tg, dextents<int32_t, 2>(32, QCH));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(kv_tg, dextents<int32_t, 2>(32, 64));
        auto tPh = tP.template slice<32, 16>(0, 0);
        auto acc = opO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
        auto tot = opO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) { tot[i] = 0.0f; }
        }

        const int d0 = int(sg) * 64;
        const int kvLen = min(k_buf_shape[2], v_buf_shape[2]);
        const int64_t kHeadBase = int64_t(b) * k_buf_strides[0] + int64_t(g) * k_buf_strides[1];
        const int64_t kTokStride = k_buf_strides[2];
        const int64_t kDimStride = k_buf_strides[3];
        const int64_t vHeadBase = int64_t(b) * v_buf_strides[0] + int64_t(g) * v_buf_strides[1];
        const int64_t vTokStride = v_buf_strides[2];
        const int64_t vDimStride = v_buf_strides[3];
        const int64_t kScHeadBase = (KV_MODE != 0) ? (int64_t(b) * k_sc_strides[0] + int64_t(g) * k_sc_strides[1]) : 0;
        const int64_t kScTokStride = (KV_MODE != 0) ? k_sc_strides[2] : 0;
        const int64_t kScDimStride = (KV_MODE != 0) ? k_sc_strides[3] : 0;
        const int64_t vScHeadBase = (KV_MODE != 0) ? (int64_t(b) * v_sc_strides[0] + int64_t(g) * v_sc_strides[1]) : 0;
        const int64_t vScTokStride = (KV_MODE != 0) ? v_sc_strides[2] : 0;
        const int64_t vScDimStride = (KV_MODE != 0) ? v_sc_strides[3] : 0;

        for (int ch = 0; ch < nch; ++ch) {
            const int c0 = ch * QCH;
            const int nc = min(QCH, width - c0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(QCH)) {
                cid[tid] = (int(tid) < nc) ? ids[ulong(row) * ulong(MAX_BUDGET) + ulong(c0 + int(tid))] : -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const int rawId0 = cid[lane];
                const int rawId1 = cid[lane + 32u];
                const int id0 = (rawId0 >= 0 && rawId0 < kvLen) ? rawId0 : -1;
                const int id1 = (rawId1 >= 0 && rawId1 < kvLen) ? rawId1 : -1;
                const int64_t kRow0 = kHeadBase + int64_t(max(id0, 0)) * kTokStride;
                const int64_t kRow1 = kHeadBase + int64_t(max(id1, 0)) * kTokStride;
                auto tA = tQ.template slice<32, 16>(d0, 0);
                auto s = opS.template get_destination_cooperative_tensor<decltype(tA), decltype(tK), float>();
                for (uint16_t i = 0; i < s.get_capacity(); ++i) {
                    if (s.is_valid_element(i)) { s[i] = 0.0f; }
                }
                for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                    threadgroup half4* dst0 = (threadgroup half4*)(kv_tg + lane * 32u);
                    threadgroup half4* dst1 = (threadgroup half4*)(kv_tg + (lane + 32u) * 32u);
                    if (KV_MODE == 3) {
                        const int grp = k0 >> 5;
                        if (id0 >= 0) {
                            const float sc0 = float(k_sc[kScHeadBase + int64_t(id0) * kScTokStride + int64_t(grp) * kScDimStride]);
                            const float b0 = -8.0f * sc0;
                            for (int j = 0; j < 4; ++j) {
                                const uchar4 u4 = q4q_load_u4((device const uchar*)k_buf, kRow0, (k0 >> 1) + 4 * j, kDimStride);
                                dst0[2 * j] = half4(fma(float(u4.x & 0xFu), sc0, b0), fma(float(u4.x >> 4), sc0, b0), fma(float(u4.y & 0xFu), sc0, b0), fma(float(u4.y >> 4), sc0, b0));
                                dst0[2 * j + 1] = half4(fma(float(u4.z & 0xFu), sc0, b0), fma(float(u4.z >> 4), sc0, b0), fma(float(u4.w & 0xFu), sc0, b0), fma(float(u4.w >> 4), sc0, b0));
                            }
                        } else {
                            for (int j = 0; j < 8; ++j) { dst0[j] = half4(0.0h); }
                        }
                        if (id1 >= 0) {
                            const float sc1 = float(k_sc[kScHeadBase + int64_t(id1) * kScTokStride + int64_t(grp) * kScDimStride]);
                            const float b1 = -8.0f * sc1;
                            for (int j = 0; j < 4; ++j) {
                                const uchar4 u4 = q4q_load_u4((device const uchar*)k_buf, kRow1, (k0 >> 1) + 4 * j, kDimStride);
                                dst1[2 * j] = half4(fma(float(u4.x & 0xFu), sc1, b1), fma(float(u4.x >> 4), sc1, b1), fma(float(u4.y & 0xFu), sc1, b1), fma(float(u4.y >> 4), sc1, b1));
                                dst1[2 * j + 1] = half4(fma(float(u4.z & 0xFu), sc1, b1), fma(float(u4.z >> 4), sc1, b1), fma(float(u4.w & 0xFu), sc1, b1), fma(float(u4.w >> 4), sc1, b1));
                            }
                        } else {
                            for (int j = 0; j < 8; ++j) { dst1[j] = half4(0.0h); }
                        }
                    } else if (KV_MODE == 1 || KV_MODE == 2) {
                        const float sc0 = (id0 >= 0) ? float(k_sc[kScHeadBase + int64_t(id0) * kScTokStride + int64_t(sg) * kScDimStride]) : 0.0f;
                        const float sc1 = (id1 >= 0) ? float(k_sc[kScHeadBase + int64_t(id1) * kScTokStride + int64_t(sg) * kScDimStride]) : 0.0f;
                        for (int j = 0; j < 8; ++j) {
                            dst0[j] = (id0 >= 0) ? half4(float4(q4q_load_c4((device const char*)k_buf, kRow0, k0 + 4 * j, kDimStride)) * sc0) : half4(0.0h);
                            dst1[j] = (id1 >= 0) ? half4(float4(q4q_load_c4((device const char*)k_buf, kRow1, k0 + 4 * j, kDimStride)) * sc1) : half4(0.0h);
                        }
                    } else if (kDimStride == 1) {
                        device const TK* kp0 = ((device const TK*)k_buf) + kRow0 + int64_t(k0);
                        device const TK* kp1 = ((device const TK*)k_buf) + kRow1 + int64_t(k0);
                        for (int j = 0; j < 8; ++j) {
                            dst0[j] = (id0 >= 0) ? half4(half(kp0[4 * j]), half(kp0[4 * j + 1]), half(kp0[4 * j + 2]), half(kp0[4 * j + 3])) : half4(0.0h);
                            dst1[j] = (id1 >= 0) ? half4(half(kp1[4 * j]), half(kp1[4 * j + 1]), half(kp1[4 * j + 2]), half(kp1[4 * j + 3])) : half4(0.0h);
                        }
                    } else {
                        for (int j = 0; j < 8; ++j) {
                            const int kd = k0 + 4 * j;
                            dst0[j] = (id0 >= 0) ? half4(
                                half(((device const TK*)k_buf)[kRow0 + int64_t(kd) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow0 + int64_t(kd + 1) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow0 + int64_t(kd + 2) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow0 + int64_t(kd + 3) * kDimStride])
                            ) : half4(0.0h);
                            dst1[j] = (id1 >= 0) ? half4(
                                half(((device const TK*)k_buf)[kRow1 + int64_t(kd) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow1 + int64_t(kd + 1) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow1 + int64_t(kd + 2) * kDimStride]),
                                half(((device const TK*)k_buf)[kRow1 + int64_t(kd + 3) * kDimStride])
                            ) : half4(0.0h);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    tA = tQ.template slice<32, 16>(k0, 0);
                    opS.run(tA, tK, s);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, 16));
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int h = int(sg); h < HPG; h += 4) {
                const int q0 = h * QCH + int(lane);
                const int q1 = q0 + 32;
                const int c0Id = cid[int(lane)];
                const int c1Id = cid[int(lane) + 32];
                const bool valid0 = (int(lane) < nc && c0Id >= 0 && c0Id < kvLen);
                const bool valid1 = (int(lane) + 32 < nc && c1Id >= 0 && c1Id < kvLen);
                const float s0 = valid0 ? (((sp[0][q0] + sp[1][q0]) + (sp[2][q0] + sp[3][q0])) * attnScale) : -INFINITY;
                const float s1 = valid1 ? (((sp[0][q1] + sp[1][q1]) + (sp[2][q1] + sp[3][q1])) * attnScale) : -INFINITY;
                const float mc = simd_max(max(s0, s1));
                const float m = max(mrun[h], mc);
                const float e0 = (valid0 && isfinite(m)) ? exp(s0 - m) : 0.0f;
                const float e1 = (valid1 && isfinite(m)) ? exp(s1 - m) : 0.0f;
                p[q0] = half(e0);
                p[q1] = half(e1);
                const float lc = simd_sum(e0 + e1);
                if (lane == 0u) {
                    const float f = (isfinite(mrun[h]) && isfinite(m)) ? exp(mrun[h] - m) : 0.0f;
                    lsum[h] = lsum[h] * f + lc;
                    mrun[h] = m;
                    fac[h] = f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
            }
            for (int c0v = 0; c0v < QCH; c0v += 32) {
                const int id = cid[c0v + int(lane)];
                if (id >= 0 && id < kvLen) {
                    const int64_t vRow = vHeadBase + int64_t(id) * vTokStride;
                    if (KV_MODE == 3) {
                        const int64_t vScRow = vScHeadBase + int64_t(id) * vScTokStride;
                        const float sc0 = float(v_sc[vScRow + int64_t(sg * 2u) * vScDimStride]);
                        const float sc1 = float(v_sc[vScRow + int64_t(sg * 2u + 1u) * vScDimStride]);
                        const float b0 = -8.0f * sc0;
                        const float b1 = -8.0f * sc1;
                        for (int j = 0; j < 32; j += 4) {
                            const float sc = (j < 16) ? sc0 : sc1;
                            const float bias = (j < 16) ? b0 : b1;
                            const uchar4 b4 = q4q_load_u4((device const uchar*)v_buf, vRow, (d0 >> 1) + j, vDimStride);
                            kv_tg[(2 * j + 0) * 32 + int(lane)] = half(fma(float(b4.x & 0xFu), sc, bias));
                            kv_tg[(2 * j + 1) * 32 + int(lane)] = half(fma(float(b4.x >> 4), sc, bias));
                            kv_tg[(2 * j + 2) * 32 + int(lane)] = half(fma(float(b4.y & 0xFu), sc, bias));
                            kv_tg[(2 * j + 3) * 32 + int(lane)] = half(fma(float(b4.y >> 4), sc, bias));
                            kv_tg[(2 * j + 4) * 32 + int(lane)] = half(fma(float(b4.z & 0xFu), sc, bias));
                            kv_tg[(2 * j + 5) * 32 + int(lane)] = half(fma(float(b4.z >> 4), sc, bias));
                            kv_tg[(2 * j + 6) * 32 + int(lane)] = half(fma(float(b4.w & 0xFu), sc, bias));
                            kv_tg[(2 * j + 7) * 32 + int(lane)] = half(fma(float(b4.w >> 4), sc, bias));
                        }
                    } else if (KV_MODE == 2) {
                        const float sc = float(v_sc[vScHeadBase + int64_t(id) * vScTokStride + int64_t(sg) * vScDimStride]);
                        const float bias = -8.0f * sc;
                        for (int j = 0; j < 32; j += 4) {
                            const uchar4 b4 = q4q_load_u4((device const uchar*)v_buf, vRow, (d0 >> 1) + j, vDimStride);
                            kv_tg[(2 * j + 0) * 32 + int(lane)] = half(fma(float(b4.x & 0xFu), sc, bias));
                            kv_tg[(2 * j + 1) * 32 + int(lane)] = half(fma(float(b4.x >> 4), sc, bias));
                            kv_tg[(2 * j + 2) * 32 + int(lane)] = half(fma(float(b4.y & 0xFu), sc, bias));
                            kv_tg[(2 * j + 3) * 32 + int(lane)] = half(fma(float(b4.y >> 4), sc, bias));
                            kv_tg[(2 * j + 4) * 32 + int(lane)] = half(fma(float(b4.z & 0xFu), sc, bias));
                            kv_tg[(2 * j + 5) * 32 + int(lane)] = half(fma(float(b4.z >> 4), sc, bias));
                            kv_tg[(2 * j + 6) * 32 + int(lane)] = half(fma(float(b4.w & 0xFu), sc, bias));
                            kv_tg[(2 * j + 7) * 32 + int(lane)] = half(fma(float(b4.w >> 4), sc, bias));
                        }
                    } else if (KV_MODE == 1) {
                        const float sc = float(v_sc[vScHeadBase + int64_t(id) * vScTokStride + int64_t(sg) * vScDimStride]);
                        for (int j = 0; j < 64; j += 4) {
                            const char4 v4 = q4q_load_c4((device const char*)v_buf, vRow, d0 + j, vDimStride);
                            kv_tg[(j + 0) * 32 + int(lane)] = half(float(v4.x) * sc);
                            kv_tg[(j + 1) * 32 + int(lane)] = half(float(v4.y) * sc);
                            kv_tg[(j + 2) * 32 + int(lane)] = half(float(v4.z) * sc);
                            kv_tg[(j + 3) * 32 + int(lane)] = half(float(v4.w) * sc);
                        }
                    } else if (vDimStride == 1) {
                        device const TV* vp = ((device const TV*)v_buf) + vRow + int64_t(d0);
                        for (int j = 0; j < 64; ++j) {
                            kv_tg[j * 32 + int(lane)] = half(vp[j]);
                        }
                    } else {
                        for (int j = 0; j < 64; ++j) {
                            kv_tg[j * 32 + int(lane)] = half(((device const TV*)v_buf)[vRow + int64_t(d0 + j) * vDimStride]);
                        }
                    }
                } else {
                    for (int d = 0; d < 64; ++d) { kv_tg[d * 32 + int(lane)] = half(0.0h); }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                tPh = tP.template slice<32, 16>(c0v, 0);
                opO.run(tPh, tV, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (KV_MODE == 3) {
            threadgroup float* flat_o = &sp[0][0];
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int h = ix[1];
                    const int d = d0 + ix[0];
                    if (h < HPG) {
                        const float ls = lsum[h];
                        flat_o[h * QD + d] = (ls > 0.0f) ? (tot[i] / ls) : 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int h = int(sg); h < HPG; h += 4) {
                float reg[8];
                for (int j = 0; j < 8; ++j) { reg[j] = flat_o[h * QD + j * 32 + int(lane)] * 0.0625f; }
                for (ushort step = 1u; step < 32u; step <<= 1) {
                    for (int j = 0; j < 8; ++j) {
                        const float y = simd_shuffle_xor(reg[j], step);
                        reg[j] = ((lane & step) == 0u) ? (reg[j] + y) : (y - reg[j]);
                    }
                }
                for (int st = 1; st < 8; st <<= 1) {
                    for (int j = 0; j < 8; j += 2 * st) {
                        for (int k = 0; k < st; ++k) {
                            const float a0 = reg[j + k];
                            const float b0 = reg[j + k + st];
                            reg[j + k] = a0 + b0;
                            reg[j + k + st] = a0 - b0;
                        }
                    }
                }
                const int hh = g * HPG + h;
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 32 + int(lane);
                    float ov = reg[j];
                    if (FUSE_GATE) {
                        const ulong gIdx = (ulong(row) * ulong(QH) + ulong(hh)) * ulong(QD) + ulong(d);
                        const float gv = float(gate_in[gIdx]);
                        ov *= metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gv));
                        out_buf[gIdx] = static_cast<TOUT>(ov);
                    } else {
                        const ulong oIdx = ((ulong(b) * ulong(QH) + ulong(hh)) * ulong(NTOK) + ulong(t)) * ulong(QD) + ulong(d);
                        out_buf[oIdx] = static_cast<TOUT>(ov);
                    }
                }
            }
        } else {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int h = ix[1];
                    const int d = d0 + ix[0];
                    if (h < HPG) {
                        const int hh = g * HPG + h;
                        const float ls = lsum[h];
                        float ov = (ls > 0.0f) ? (tot[i] / ls) : 0.0f;
                        if (FUSE_GATE) {
                            const ulong gIdx = (ulong(row) * ulong(QH) + ulong(hh)) * ulong(QD) + ulong(d);
                            const float gv = float(gate_in[gIdx]);
                            ov *= metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gv));
                            out_buf[gIdx] = static_cast<TOUT>(ov);
                        } else {
                            const ulong oIdx = ((ulong(b) * ulong(QH) + ulong(hh)) * ulong(NTOK) + ulong(t)) * ulong(QD) + ulong(d);
                            out_buf[oIdx] = static_cast<TOUT>(ov);
                        }
                    }
                }
            }
        }
        """
}
