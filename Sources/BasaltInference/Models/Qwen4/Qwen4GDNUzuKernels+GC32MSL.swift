import MLX

enum Qwen4GDNGC32MSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>

        template <typename P>
        inline uint q4gc_u32(P ptr, int idx) {
            return uint(ptr[idx]);
        }

        inline float q4gc_softplus(float x) {
            return (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log1p(exp(x)));
        }

        inline float q4gc_sigmoid(float x) {
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-x));
        }

        inline float q4gc_silu(float x) {
            return (x >= 0.0f) ? (x / (1.0f + exp(-x))) : ((x < -88.0f) ? 0.0f : (x / (1.0f + exp(-x))));
        }
        """

    static let preSource = """
        const int x = int(threadgroup_position_in_grid.x);
        const int t = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        constexpr int keyDim = Hk * Dk;
        constexpr int valueDim = Hv * Dv;
        constexpr int convDim = keyDim * 2 + valueDim;
        constexpr int stateLen = KS - 1;
        const int qkvStride = PACKED_LD ? GDN_LD : convDim;
        const int abStride = PACKED_LD ? GDN_LD : Hv;
        const ulong qkvBatchBase = ulong(b) * ulong(NTOK) * ulong(qkvStride);
        const ulong abBatchBase = ulong(b) * ulong(NTOK) * ulong(abStride);
        const ulong priorBase = ulong(b) * ulong(stateLen) * ulong(convDim);

        threadgroup float part[8];
        threadgroup float prod[128];

        int ch = -1;
        if (x < Hk) {
            const int d = tid & 127;
            if (d < Dk) {
                ch = (tid < 128) ? (x * Dk + d) : (keyDim + x * Dk + d);
            }
        } else {
            const int h = 2 * (x - Hk) + (tid >> 7);
            const int d = tid & 127;
            if (h < Hv && d < Dv) {
                ch = 2 * keyDim + h * Dv + d;
            }
        }

        float cv = 0.0f;
        if (ch >= 0) {
            float acc = 0.0f;
            for (int k = 0; k < KS; ++k) {
                const int src = t - stateLen + k;
                float xv = 0.0f;
                if (src >= 0) {
                    xv = float(qkv_src[qkvBatchBase + ulong(src) * ulong(qkvStride) + ulong(ch)]);
                } else if (HAS_PRIOR) {
                    xv = float(prior_conv[priorBase + ulong(src + stateLen) * ulong(convDim) + ulong(ch)]);
                }
                acc = fma(xv, float(conv_w[ulong(ch) * ulong(KS) + ulong(k)]), acc);
            }
            cv = float(static_cast<T>(q4gc_silu(acc)));
            if (t == NTOK - 1) {
                for (int k = 0; k < stateLen; ++k) {
                    const int src = NTOK - stateLen + k;
                    float xv = 0.0f;
                    if (src >= 0) {
                        xv = float(qkv_src[qkvBatchBase + ulong(src) * ulong(qkvStride) + ulong(ch)]);
                    } else if (HAS_PRIOR) {
                        xv = float(prior_conv[priorBase + ulong(src + stateLen) * ulong(convDim) + ulong(ch)]);
                    }
                    next_conv[priorBase + ulong(k) * ulong(convDim) + ulong(ch)] = static_cast<T>(xv);
                }
            }
        }

        if (x < Hk) {
            const float ssq = simd_sum(cv * cv);
            if (lane == 0) { part[sg] = ssq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int base = (tid < 128) ? 0 : 4;
            const float tot = (part[base] + part[base + 1]) + (part[base + 2] + part[base + 3]);
            const float inv = rsqrt(tot + 1e-6f);
            const float nv = (tid < 128) ? float(static_cast<T>((inv * cv) * rsqrt(float(Dk)))) : float(static_cast<T>(inv * cv));
            const int d = tid & 127;
            if (tid < 128 && d < Dk) {
                qn[(ulong(b) * ulong(NTOK) + ulong(t)) * ulong(keyDim) + ulong(x * Dk + d)] = nv;
                prod[d] = nv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kq_p = 0.0f;
            if (tid >= 128 && d < Dk) {
                kn[(ulong(b) * ulong(NTOK) + ulong(t)) * ulong(keyDim) + ulong(x * Dk + d)] = nv;
                kq_p = nv * prod[d];
            }
            const float kq_s = simd_sum(kq_p);
            if (tid >= 128 && lane == 0) { part[sg] = kq_s; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                kq[(ulong(b) * ulong(NTOK) + ulong(t)) * ulong(Hk) + ulong(x)] = (part[4] + part[5]) + (part[6] + part[7]);
            }
        } else {
            const int h = 2 * (x - Hk) + (tid >> 7);
            const int d = tid & 127;
            if (h < Hv) {
                if (d < Dv) {
                    vc[(ulong(b) * ulong(NTOK) + ulong(t)) * ulong(valueDim) + ulong(h * Dv + d)] = cv;
                }
                if (d == 0) {
                    const int aCol = PACKED_LD ? (convDim + valueDim) : 0;
                    const int bCol = PACKED_LD ? (convDim + valueDim + Hv) : 0;
                    const ulong abOff = abBatchBase + ulong(t) * ulong(abStride);
                    const float av = float(a_src[abOff + ulong(aCol + h)]) + float(dt_bias[h]);
                    const float sp = q4gc_softplus(av);
                    const float neg_decay = (sp == 0.0f) ? 0.0f : (-exp(float(a_log[h])) * sp);
                    const float g = exp(neg_decay);
                    const float bv = q4gc_sigmoid(float(b_src[abOff + ulong(bCol + h)]));
                    const ulong gbIdx = ((ulong(b) * ulong(NTOK) + ulong(t)) * ulong(Hv) + ulong(h)) * 2ul;
                    gb[gbIdx] = g;
                    gb[gbIdx + 1ul] = bv;
                }
            }
        }
        """

    static let scanFusedSource = """
        const int h_global = int(threadgroup_position_in_grid.x);
        const int b = h_global / Hv;
        const int h = h_global % Hv;
        const int hk = h / (Hv / Hk);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        constexpr int IB = NSG / CB;
        constexpr int R = Dk / IB;
        constexpr int TB = 8;
        const int cb = sg / IB;
        const int ib = sg % IB;
        const int j = cb * 32 + lane;
        const int i0 = ib * R;
        const float eps = as_type<float>(uint(EPS_BITS));
        const int zStride = PACKED_LD ? GDN_LD : (Hv * Dv);
        const ulong zBatchBase = ulong(b) * ulong(NTOK) * ulong(zStride);
        const ulong stateHeadBase = (ulong(b) * ulong(Hv) + ulong(h)) * ulong(Dv) * ulong(Dk);

        threadgroup float qs[TB][128];
        threadgroup float ks[TB][128];
        threadgroup float vs[TB][128];
        threadgroup float4 gk[TB];
        threadgroup float2 red[2][NSG][32];
        threadgroup float ot[TB][128];
        threadgroup float osq[TB][4];

        float st[R];
        if (j < Dv) {
            for (int r = 0; r < R; ++r) {
                st[r] = HAS_STATE ? state_in[stateHeadBase + ulong(j) * ulong(Dk) + ulong(i0 + r)] : 0.0f;
            }
        } else {
            for (int r = 0; r < R; ++r) { st[r] = 0.0f; }
        }

        for (int t0 = 0; t0 < NTOK; t0 += TB) {
            const int nb = min(TB, NTOK - t0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = tid; idx < nb * Dk; idx += NSG * 32) {
                const int tt = idx / Dk;
                const int d = idx % Dk;
                const ulong qkOff = (ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hk * Dk) + ulong(hk * Dk + d);
                qs[tt][d] = qn[qkOff];
                ks[tt][d] = kn[qkOff];
            }
            for (int idx = tid; idx < nb * Dv; idx += NSG * 32) {
                const int tt = idx / Dv;
                const int d = idx % Dv;
                vs[tt][d] = vc[(ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hv * Dv) + ulong(h * Dv + d)];
            }
            for (int tt = tid; tt < nb; tt += NSG * 32) {
                const ulong gbIdx = ((ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hv) + ulong(h)) * 2ul;
                const float g = gb[gbIdx];
                const float bv = gb[gbIdx + 1ul];
                const float kqv = kq[(ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hk) + ulong(hk)];
                gk[tt] = float4(g, bv, kqv, 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int tt = 0; tt < nb; ++tt) {
                const int slot = tt & 1;
                float ka = 0.0f;
                float qa = 0.0f;
                for (int r = 0; r < R; ++r) {
                    ka = fma(st[r], ks[tt][i0 + r], ka);
                    qa = fma(st[r], qs[tt][i0 + r], qa);
                }
                red[slot][sg][lane] = float2(ka, qa);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float2 s = red[slot][cb * IB][lane];
                for (int bi = 1; bi < IB; ++bi) {
                    s += red[slot][cb * IB + bi][lane];
                }
                const float4 g_b = gk[tt];
                const float g = g_b.x;
                const float vv = (j < Dv) ? vs[tt][j] : 0.0f;
                const float delta = (vv - g * s.x) * g_b.y;
                if (ib == 0) {
                    const float ov = (j < Dv) ? float(static_cast<T>(fma(g, s.y, delta * g_b.z))) : 0.0f;
                    if (j < Dv) { ot[tt][j] = ov; }
                    const float ss = simd_sum(ov * ov);
                    if (lane == 0) { osq[tt][cb] = ss; }
                }
                for (int r = 0; r < R; ++r) {
                    st[r] = fma(g, st[r], ks[tt][i0 + r] * delta);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int idx = tid; idx < nb * Dv; idx += NSG * 32) {
                const int tt = idx / Dv;
                const int c = idx % Dv;
                float tot = 0.0f;
                for (int cbi = 0; cbi < CB; ++cbi) { tot += osq[tt][cbi]; }
                const float rs = rsqrt(tot / float(Dv) + eps);
                const float normed = float(static_cast<T>(ot[tt][c] * rs)) * float(norm_w[c]);
                const int zCol = PACKED_LD ? (Hk * Dk * 2 + Hv * Dv) : 0;
                const float gv = float(z_src[zBatchBase + ulong(t0 + tt) * ulong(zStride) + ulong(zCol + h * Dv + c)]);
                const float act = USE_SIGMOID ? q4gc_sigmoid(gv) : q4gc_silu(gv);
                gated_out[(ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hv * Dv) + ulong(h * Dv + c)] = static_cast<T>(normed * act);
            }
        }
        if (j < Dv) {
            for (int r = 0; r < R; ++r) {
                state_out[stateHeadBase + ulong(j) * ulong(Dk) + ulong(i0 + r)] = st[r];
            }
        }
        """

    static let chunkPrep2Source = """
        constexpr int GC = 32;
        const int h = int(threadgroup_position_in_grid.x);
        const int c = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int tid = int(thread_index_in_threadgroup);
        const int hk = h / (Hv / Hk);
        const int NC = (NTOK + GC - 1) / GC;
        const int t0 = c * GC;
        const int nb = min(GC, NTOK - t0);

        threadgroup float Ks[GC * Dk];
        threadgroup float A[GC * GC];
        threadgroup float lg[GC];
        threadgroup float bt[GC];

        if (tid == 0) {
            float s = 0.0f;
            for (int t = 0; t < GC; ++t) {
                if (t < nb) {
                    const ulong gbIdx = ((ulong(b) * ulong(NTOK) + ulong(t0 + t)) * ulong(Hv) + ulong(h)) * 2ul;
                    const float g = gb[gbIdx];
                    s += max(log(max(g, 1e-35f)), -80.0f);
                    bt[t] = gb[gbIdx + 1ul];
                } else {
                    bt[t] = 0.0f;
                }
                lg[t] = s;
            }
        }
        for (int idx = tid; idx < GC * Dk; idx += 256) {
            const int t = idx / Dk;
            const int d = idx % Dk;
            Ks[idx] = (t < nb) ? kn[(ulong(b) * ulong(NTOK) + ulong(t0 + t)) * ulong(Hk * Dk) + ulong(hk * Dk + d)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong chunkMatBase = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC * GC);
        for (int idx = tid; idx < GC * GC; idx += 256) {
            const int t = idx / GC;
            const int s = idx % GC;
            float av = 0.0f;
            float mv = 0.0f;
            if (t < nb && s <= t) {
                const ulong qBase = (ulong(b) * ulong(NTOK) + ulong(t0 + t)) * ulong(Hk * Dk) + ulong(hk * Dk);
                float dm = 0.0f;
                float da = 0.0f;
                for (int i = 0; i < Dk; ++i) {
                    const float kv = Ks[s * Dk + i];
                    dm = fma(qn[qBase + ulong(i)], kv, dm);
                    da = fma(Ks[t * Dk + i], kv, da);
                }
                const float f = exp(lg[t] - lg[s]);
                mv = dm * f;
                if (s < t) {
                    av = bt[t] * da * f;
                }
            }
            A[t * GC + s] = av;
            Mo[chunkMatBase + ulong(t * GC + s)] = mv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int j = tid & 127;
        const bool isw = tid >= 128;
        const int dimLimit = isw ? Dk : Dv;
        if (j < dimLimit) {
            float x[GC];
            for (int t = 0; t < GC; ++t) {
                float rhs = 0.0f;
                if (t < nb) {
                    if (isw) {
                        rhs = bt[t] * exp(lg[t]) * Ks[t * Dk + j];
                    } else {
                        rhs = bt[t] * vc[(ulong(b) * ulong(NTOK) + ulong(t0 + t)) * ulong(Hv * Dv) + ulong(h * Dv + j)];
                    }
                }
                for (int s = 0; s < t; ++s) {
                    rhs = fma(-A[t * GC + s], x[s], rhs);
                }
                x[t] = rhs;
            }
            const ulong outBase = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC * dimLimit) + ulong(j);
            device float* dst = isw ? W_out : U_out;
            for (int t = 0; t < GC; ++t) {
                dst[outBase + ulong(t * dimLimit)] = x[t];
            }
        }
        if (tid < GC) {
            lgo[((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC) + ulong(tid)] = lg[tid];
        }
        """

    static let chunkState2Source = """
        constexpr int GC = 32;
        constexpr int DK_SUB = Dk / 32;
        const int num_vt = (Dv + 31) / 32;
        const int tgZ = int(threadgroup_position_in_grid.z);
        const int b = tgZ / (Hv * num_vt);
        const int rem = tgZ - b * (Hv * num_vt);
        const int h = rem / num_vt;
        const int vt = rem % num_vt;
        const int valueBase = vt * 32;
        const int hk = h / (Hv / Hk);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int tid = sg * 32 + lane;
        const int NC = (NTOK + GC - 1) / GC;

        threadgroup float Sm[Dk][32];
        threadgroup float Dl[GC][32];
        threadgroup float X[GC][32];
        threadgroup float Y[GC][32];

        const ulong stateHead = (ulong(b) * ulong(Hv) + ulong(h)) * ulong(Dv) * ulong(Dk);
        for (int idx = tid; idx < Dk * 32; idx += 128) {
            const int lv = idx & 31;
            const int lk = idx >> 5;
            const int dv = valueBase + lv;
            Sm[lk][lv] = (HAS_STATE && dv < Dv) ? state_in[stateHead + ulong(dv) * ulong(Dk) + ulong(lk)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 st[DK_SUB][4];
        for (int rt = 0; rt < DK_SUB; ++rt) {
            for (int jt = 0; jt < 4; ++jt) {
                simdgroup_load(st[rt][jt], &Sm[(DK_SUB * 8) * sg + 8 * rt][8 * jt], 32);
            }
        }

        for (int c = 0; c < NC; ++c) {
            const int t0 = c * GC;
            const int nb = min(GC, NTOK - t0);
            const ulong cBaseU = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC * Dv);
            const ulong cBaseW = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC * Dk);
            const ulong cBaseM = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC * GC);
            const ulong cBaseL = ((ulong(b) * ulong(Hv) + ulong(h)) * ulong(NC) + ulong(c)) * ulong(GC);

            for (int rt = 0; rt < DK_SUB; ++rt) {
                for (int jt = 0; jt < 4; ++jt) {
                    simdgroup_store(st[rt][jt], &Sm[(DK_SUB * 8) * sg + 8 * rt][8 * jt], 32);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc1[4];
            simdgroup_float8x8 acc2[4];
            for (int jt = 0; jt < 4; ++jt) {
                acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc2[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            for (int kb32 = 0; kb32 < Dk; kb32 += 32) {
                if (nb < GC) {
                    for (int idx = tid; idx < GC * 32; idx += 128) {
                        const int tt = idx >> 5;
                        const int d = idx & 31;
                        Dl[tt][d] = (tt < nb)
                            ? qn[(ulong(b) * ulong(NTOK) + ulong(t0 + tt)) * ulong(Hk * Dk) + ulong(hk * Dk + kb32 + d)]
                            : 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (int k8 = 0; k8 < 4; ++k8) {
                    const int kb = (kb32 >> 3) + k8;
                    simdgroup_float8x8 aw;
                    simdgroup_float8x8 aq;
                    simdgroup_float8x8 bs;
                    simdgroup_load(aw, W_in + cBaseW + ulong(8 * sg) * ulong(Dk) + ulong(8 * kb), Dk);
                    if (nb < GC) {
                        simdgroup_load(aq, &Dl[8 * sg][8 * k8], 32);
                    } else {
                        simdgroup_load(aq, qn + (ulong(b) * ulong(NTOK) + ulong(t0 + 8 * sg)) * ulong(Hk * Dk) + ulong(hk * Dk + 8 * kb), Hk * Dk);
                    }
                    for (int jt = 0; jt < 4; ++jt) {
                        simdgroup_load(bs, &Sm[8 * kb][8 * jt], 32);
                        simdgroup_multiply_accumulate(acc1[jt], aw, bs, acc1[jt]);
                        simdgroup_multiply_accumulate(acc2[jt], aq, bs, acc2[jt]);
                    }
                }
                if (nb < GC) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (int jt = 0; jt < 4; ++jt) {
                simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], 32);
                simdgroup_store(acc2[jt], &Y[8 * sg][8 * jt], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int idx = tid; idx < GC * 32; idx += 128) {
                const int t = idx >> 5;
                const int j = idx & 31;
                const int dv = valueBase + j;
                Dl[t][j] = (t < nb && dv < Dv) ? (U_in[cBaseU + ulong(t * Dv + dv)] - X[t][j]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int jt = 0; jt < 4; ++jt) {
                acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (int kb = 0; kb < 4; ++kb) {
                simdgroup_float8x8 am;
                simdgroup_float8x8 bd;
                simdgroup_load(am, Mo + cBaseM + ulong(8 * sg * GC + 8 * kb), GC);
                for (int jt = 0; jt < 4; ++jt) {
                    simdgroup_load(bd, &Dl[8 * kb][8 * jt], 32);
                    simdgroup_multiply_accumulate(acc1[jt], am, bd, acc1[jt]);
                }
            }
            for (int jt = 0; jt < 4; ++jt) {
                simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float lgl = lgo[cBaseL + ulong(nb - 1)];
            const float gl = exp(lgl);
            for (int idx = tid; idx < GC * 32; idx += 128) {
                const int t = idx >> 5;
                const int j = idx & 31;
                const int dv = valueBase + j;
                if (t < nb && dv < Dv) {
                    const float lg_t = lgo[cBaseL + ulong(t)];
                    o_out[(ulong(b) * ulong(NTOK) + ulong(t0 + t)) * ulong(Hv * Dv) + ulong(h * Dv + dv)] =
                        fma(exp(lg_t), Y[t][j], X[t][j]);
                    Dl[t][j] *= exp(lgl - lg_t);
                } else {
                    Dl[t][j] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int rt = 0; rt < DK_SUB; ++rt) {
                for (int jt = 0; jt < 4; ++jt) {
                    st[rt][jt].thread_elements()[0] *= gl;
                    st[rt][jt].thread_elements()[1] *= gl;
                }
            }

            if (nb < GC) {
                for (int kb = 0; kb < 4; ++kb) {
                    for (int idx = tid; idx < 8 * Dk; idx += 128) {
                        const int tt = idx / Dk;
                        const int d = idx % Dk;
                        const int tok = kb * 8 + tt;
                        const float kv = (tok < nb)
                            ? kn[(ulong(b) * ulong(NTOK) + ulong(t0 + tok)) * ulong(Hk * Dk) + ulong(hk * Dk + d)]
                            : 0.0f;
                        Sm[d][tt] = kv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_float8x8 bd[4];
                    for (int jt = 0; jt < 4; ++jt) {
                        simdgroup_load(bd[jt], &Dl[8 * kb][8 * jt], 32);
                    }
                    for (int rt = 0; rt < DK_SUB; ++rt) {
                        simdgroup_float8x8 ak;
                        simdgroup_load(ak, &Sm[(DK_SUB * 8) * sg + 8 * rt][0], 32);
                        for (int jt = 0; jt < 4; ++jt) {
                            simdgroup_multiply_accumulate(st[rt][jt], ak, bd[jt], st[rt][jt]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (int kb = 0; kb < 4; ++kb) {
                    simdgroup_float8x8 bd[4];
                    for (int jt = 0; jt < 4; ++jt) {
                        simdgroup_load(bd[jt], &Dl[8 * kb][8 * jt], 32);
                    }
                    for (int rt = 0; rt < DK_SUB; ++rt) {
                        simdgroup_float8x8 ak;
                        simdgroup_load(ak, kn + (ulong(b) * ulong(NTOK) + ulong(t0 + 8 * kb)) * ulong(Hk * Dk) + ulong(hk * Dk + (DK_SUB * 8) * sg + 8 * rt), Hk * Dk, ulong2(0, 0), true);
                        for (int jt = 0; jt < 4; ++jt) {
                            simdgroup_multiply_accumulate(st[rt][jt], ak, bd[jt], st[rt][jt]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int rt = 0; rt < DK_SUB; ++rt) {
            for (int jt = 0; jt < 4; ++jt) {
                simdgroup_store(st[rt][jt], &Sm[(DK_SUB * 8) * sg + 8 * rt][8 * jt], 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = tid; idx < Dk * 32; idx += 128) {
            const int lv = idx & 31;
            const int lk = idx >> 5;
            const int dv = valueBase + lv;
            if (dv < Dv) {
                state_out[stateHead + ulong(dv) * ulong(Dk) + ulong(lk)] = Sm[lk][lv];
            }
        }
        """

    static let postSource = """
        const int h = int(threadgroup_position_in_grid.x);
        const int t = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const float eps = as_type<float>(uint(EPS_BITS));
        const int zStride = PACKED_LD ? GDN_LD : (Hv * Dv);

        threadgroup float part[4];
        const ulong oIdx = (ulong(b) * ulong(NTOK) + ulong(t)) * ulong(Hv * Dv) + ulong(h * Dv + tid);
        const float ov = (tid < Dv) ? float(static_cast<T>(o_in[oIdx])) : 0.0f;
        const float ss = simd_sum(ov * ov);
        if (lane == 0) { part[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (part[0] + part[1]) + (part[2] + part[3]);
        const float rs = rsqrt(tot / float(Dv) + eps);
        if (tid < Dv) {
            const int zCol = PACKED_LD ? (Hk * Dk * 2 + Hv * Dv) : 0;
            const ulong zIdx = (ulong(b) * ulong(NTOK) + ulong(t)) * ulong(zStride) + ulong(zCol + h * Dv + tid);
            const float normed = float(static_cast<T>(ov * rs)) * float(norm_w[tid]);
            const float gv = float(z_src[zIdx]);
            const float act = USE_SIGMOID ? q4gc_sigmoid(gv) : q4gc_silu(gv);
            gated_out[oIdx] = static_cast<T>(normed * act);
        }
        """
}
