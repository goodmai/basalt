import MLX

extension Qwen4GDNUzuMSL {

    static let treeVerifySource = """
        const uint TREE_SZ = q4g_u32(params, 1);
        const uint HK = q4g_u32(params, 2);
        const uint HV = q4g_u32(params, 3);
        const uint DK = q4g_u32(params, 4);
        const uint DV = q4g_u32(params, 5);
        const uint KS = q4g_u32(params, 6);
        const uint FLAGS = q4g_u32(params, 7);
        const float eps = as_type<float>(q4g_u32(params, 8));
        const bool HAS_PRIOR = (FLAGS & 1u) != 0u;
        const bool HAS_STATE = (FLAGS & 2u) != 0u;
        const bool USE_SIG = (FLAGS & 4u) != 0u;
        const uint n = uint(threadgroup_position_in_grid.z);
        const uint b_idx = n / HV;
        const uint hv_idx = n - b_idx * HV;
        const uint hk_idx = hv_idx / (HV / HK);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint key_dim = HK * DK;
        const uint val_dim = HV * DV;
        const uint conv_dim = 2u * key_dim + val_dim;
        const uint state_taps = KS - 1u;

        threadgroup int conv_rows[16][8];
        threadgroup uint t_start[16];
        threadgroup uint t_end[16];
        threadgroup float row_prefix[16];
        threadgroup float row_beta[16];
        threadgroup float row_decay[16];
        threadgroup float q_tile[16 * 128];
        threadgroup float k_tile[16 * 128];
        threadgroup float v_tile[16 * 128];
        threadgroup float a_tile[16 * 16];
        threadgroup float a_inv[16 * 16];
        threadgroup float qkd_tile[16 * 16];

        if (sg == 0u) {
            const bool lv = lane < TREE_SZ;
            const int par = lv ? q4g_i32(parents, int(lane)) : -1;
            const uint ts = lv ? q4g_u32(trie_start, int(lane)) : 1u;
            const uint te = lv ? q4g_u32(trie_end, int(lane)) : 0u;
            int anc[8];
            anc[0] = par;
            for (uint t = 1u; t < state_taps; ++t) {
                const int prev = anc[t - 1u];
                const int np = simd_shuffle(par, ushort(max(prev, 0)));
                anc[t] = (prev >= 0) ? np : (prev - 1);
            }
            const ulong g_idx_safe = (ulong(b_idx) * ulong(TREE_SZ) + ulong(lv ? lane : 0u)) * ulong(HV) + ulong(hv_idx);
            const float bv = lv ? q4g_sigmoid(float(b_in[g_idx_safe])) : 0.0f;
            const float sp = lv ? q4g_softplus(float(a_in[g_idx_safe]) + float(dt_bias[hv_idx])) : 0.0f;
            const float ld = lv ? (-metal::precise::exp(float(a_log[hv_idx])) * sp) : 0.0f;
            if (lane < 16u) {
                t_start[lane] = ts;
                t_end[lane] = te;
                conv_rows[lane][state_taps] = int(lane);
                for (uint t = 0u; t < state_taps; ++t) {
                    conv_rows[lane][state_taps - 1u - t] = anc[t];
                }
                row_beta[lane] = bv;
                if (lv) {
                    beta_out[g_idx_safe] = bv;
                    log_decay_out[g_idx_safe] = ld;
                }
            }
            for (uint r = 0u; r < TREE_SZ; ++r) {
                const float psum = simd_sum((lv && r >= ts && r <= te) ? ld : 0.0f);
                if (lane == r) {
                    row_prefix[r] = psum;
                    row_decay[r] = metal::precise::exp(psum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < TREE_SZ) {
            const uint tok = sg;
            const bool write_qk = (hv_idx % (HV / HK)) == 0u;
            const float q_scale = metal::precise::rsqrt(float(DK));
            float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (uint i = 0u; i < DK / 32u; ++i) {
                const uint d = i * 32u + lane;
                const uint cq = hk_idx * DK + d;
                const uint ck = key_dim + cq;
                float aq = 0.0f;
                float ak = 0.0f;
                for (uint tap = 0u; tap < KS; ++tap) {
                    const int src_r = conv_rows[tok][tap];
                    float sq = 0.0f;
                    float sk = 0.0f;
                    if (src_r < 0) {
                        if (HAS_PRIOR) {
                            const uint pr = uint(int(state_taps) + src_r);
                            sq = float(prior_conv[(ulong(b_idx) * ulong(state_taps) + ulong(pr)) * ulong(conv_dim) + ulong(cq)]);
                            sk = float(prior_conv[(ulong(b_idx) * ulong(state_taps) + ulong(pr)) * ulong(conv_dim) + ulong(ck)]);
                        }
                    } else {
                        sq = float(qkv[(ulong(b_idx) * ulong(TREE_SZ) + ulong(src_r)) * ulong(conv_dim) + ulong(cq)]);
                        sk = float(qkv[(ulong(b_idx) * ulong(TREE_SZ) + ulong(src_r)) * ulong(conv_dim) + ulong(ck)]);
                    }
                    aq = fma(sq, float(conv_w[ulong(cq) * ulong(KS) + ulong(tap)]), aq);
                    ak = fma(sk, float(conv_w[ulong(ck) * ulong(KS) + ulong(tap)]), ak);
                }
                q_reg[i] = float(static_cast<T>(q4g_silu(aq)));
                k_reg[i] = float(static_cast<T>(q4g_silu(ak)));
                q_ss = fma(q_reg[i], q_reg[i], q_ss);
                k_ss = fma(k_reg[i], k_reg[i], k_ss);
            }
            const float q_inv = metal::precise::rsqrt(simd_sum(q_ss) + 1e-6f) * q_scale;
            const float k_inv = metal::precise::rsqrt(simd_sum(k_ss) + 1e-6f);
            for (uint i = 0u; i < DK / 32u; ++i) {
                const uint d = i * 32u + lane;
                const T qt = static_cast<T>(q_reg[i] * q_inv);
                const T kt = static_cast<T>(k_reg[i] * k_inv);
                q_tile[tok * 128u + d] = float(qt);
                k_tile[tok * 128u + d] = float(kt);
                if (write_qk) {
                    const ulong o_off = ((ulong(b_idx) * ulong(TREE_SZ) + ulong(tok)) * ulong(HK) + ulong(hk_idx)) * ulong(DK) + ulong(d);
                    q_out[o_off] = qt;
                    k_out[o_off] = kt;
                }
            }
            for (uint dv = lane; dv < DV; dv += 32u) {
                const uint cv = 2u * key_dim + hv_idx * DV + dv;
                float av = 0.0f;
                for (uint tap = 0u; tap < KS; ++tap) {
                    const int src_r = conv_rows[tok][tap];
                    float sv = 0.0f;
                    if (src_r < 0) {
                        if (HAS_PRIOR) {
                            const uint pr = uint(int(state_taps) + src_r);
                            sv = float(prior_conv[(ulong(b_idx) * ulong(state_taps) + ulong(pr)) * ulong(conv_dim) + ulong(cv)]);
                        }
                    } else {
                        sv = float(qkv[(ulong(b_idx) * ulong(TREE_SZ) + ulong(src_r)) * ulong(conv_dim) + ulong(cv)]);
                    }
                    av = fma(sv, float(conv_w[ulong(cv) * ulong(KS) + ulong(tap)]), av);
                }
                const T vt = static_cast<T>(q4g_silu(av));
                v_tile[tok * 128u + dv] = float(vt);
                v_out[((ulong(b_idx) * ulong(TREE_SZ) + ulong(tok)) * ulong(HV) + ulong(hv_idx)) * ulong(DV) + ulong(dv)] = vt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < TREE_SZ) {
            const uint r = sg;
            for (uint c = 0u; c < TREE_SZ; ++c) {
                float dkk = 0.0f;
                float dqk = 0.0f;
                for (uint d = lane; d < DK; d += 32u) {
                    dkk = fma(k_tile[r * 128u + d], k_tile[c * 128u + d], dkk);
                    dqk = fma(q_tile[r * 128u + d], k_tile[c * 128u + d], dqk);
                }
                dkk = simd_sum(dkk);
                dqk = simd_sum(dqk);
                if (lane == 0u) {
                    const bool in_sub = r >= t_start[c] && r <= t_end[c];
                    const float dec = metal::precise::exp(row_prefix[r] - row_prefix[c]);
                    a_tile[r * 16u + c] = (in_sub && r != c) ? (row_beta[r] * dec * dkk) : 0.0f;
                    qkd_tile[r * 16u + c] = in_sub ? (dec * dqk) : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && lane < 16u) {
            float inv_col[16];
            for (uint r = 0u; r < 16u; ++r) { inv_col[r] = (r == lane) ? 1.0f : 0.0f; }
            for (uint r = lane + 1u; r < TREE_SZ; ++r) {
                float acc = 0.0f;
                for (uint p = lane; p < r; ++p) { acc = fma(a_tile[r * 16u + p], inv_col[p], acc); }
                inv_col[r] = -acc;
            }
            for (uint r = 0u; r < 16u; ++r) { a_inv[r * 16u + lane] = inv_col[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dv = sg; dv < DV; dv += 16u) {
            const ulong h_off = (ulong(n) * ulong(DV) + ulong(dv)) * ulong(DK);
            float h_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = 0u; i < DK / 32u; ++i) {
                const uint d = i * 32u + lane;
                h_reg[i] = HAS_STATE ? h0[h_off + ulong(d)] : 0.0f;
            }
            float r_vec[16];
            float qh_vec[16];
            for (uint tok = 0u; tok < TREE_SZ; ++tok) {
                float kh = 0.0f;
                float qh = 0.0f;
                for (uint i = 0u; i < DK / 32u; ++i) {
                    const uint d = i * 32u + lane;
                    kh = fma(h_reg[i], k_tile[tok * 128u + d], kh);
                    qh = fma(h_reg[i], q_tile[tok * 128u + d], qh);
                }
                kh = simd_sum(kh);
                qh = simd_sum(qh);
                r_vec[tok] = row_beta[tok] * (v_tile[tok * 128u + dv] - row_decay[tok] * kh);
                qh_vec[tok] = row_decay[tok] * qh;
            }
            float u_tok = 0.0f;
            if (lane < TREE_SZ) {
                for (uint c = 0u; c <= lane; ++c) {
                    u_tok = fma(a_inv[lane * 16u + c], r_vec[c], u_tok);
                }
            }
            float out_tok = (lane < TREE_SZ) ? qh_vec[lane] : 0.0f;
            for (uint c = 0u; c < TREE_SZ; ++c) {
                const float all_u = simd_shuffle(u_tok, ushort(c));
                if (lane < TREE_SZ) {
                    out_tok = fma(qkd_tile[lane * 16u + c], all_u, out_tok);
                }
            }
            if (lane < TREE_SZ) {
                v_tile[lane * 128u + dv] = float(static_cast<T>(out_tok));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < TREE_SZ) {
            const uint tok = sg;
            float ss = 0.0f;
            for (uint dv = lane; dv < DV; dv += 32u) {
                const float v_o = v_tile[tok * 128u + dv];
                ss = fma(v_o, v_o, ss);
            }
            const float inv_rms = metal::precise::rsqrt(simd_sum(ss) / float(DV) + eps);
            const ulong out_base = ((ulong(b_idx) * ulong(TREE_SZ) + ulong(tok)) * ulong(HV) + ulong(hv_idx)) * ulong(DV);
            for (uint dv = lane; dv < DV; dv += 32u) {
                const float normed = float(static_cast<T>(v_tile[tok * 128u + dv] * inv_rms)) * float(norm_w[dv]);
                const float gv = float(z[out_base + ulong(dv)]);
                const float act = USE_SIG ? q4g_sigmoid(gv) : q4g_silu(gv);
                gated_out[out_base + ulong(dv)] = static_cast<T>(normed * act);
            }
        }
        """

    static let stateAdvanceSource = """
        const uint TREE_SZ = q4g_u32(params, 1);
        const uint ACC_LEN = q4g_u32(params, 2);
        const uint HK = q4g_u32(params, 3);
        const uint HV = q4g_u32(params, 4);
        const uint DK = q4g_u32(params, 5);
        const uint DV = q4g_u32(params, 6);
        const uint KS = q4g_u32(params, 7);
        const uint HAS_STATE = q4g_u32(params, 8);
        const uint HAS_PRIOR = q4g_u32(params, 9);
        const uint CONV_DIM = q4g_u32(params, 10);
        const uint n = uint(threadgroup_position_in_grid.z);
        const uint b_idx = n / HV;
        const uint hv_idx = n - b_idx * HV;
        const uint hk_idx = hv_idx / (HV / HK);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint state_taps = KS - 1u;

        for (uint dv = sg; dv < DV; dv += 16u) {
            const ulong s_off = (ulong(n) * ulong(DV) + ulong(dv)) * ulong(DK);
            float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = 0u; i < DK / 32u; ++i) {
                const uint dk = i * 32u + lane;
                s_reg[i] = (HAS_STATE != 0u) ? state_in[s_off + ulong(dk)] : 0.0f;
            }
            for (uint a_i = 0u; a_i < ACC_LEN; ++a_i) {
                const uint t_idx = min(q4g_u32(accepted_indices, int(a_i)), TREE_SZ - 1u);
                const ulong h_off = (ulong(b_idx) * ulong(TREE_SZ) + ulong(t_idx)) * ulong(HV) + ulong(hv_idx);
                const float dec = metal::precise::exp(log_decay[h_off]);
                const float beta = beta_in[h_off];
                const ulong k_off = ((ulong(b_idx) * ulong(TREE_SZ) + ulong(t_idx)) * ulong(HK) + ulong(hk_idx)) * ulong(DK);
                float k_reg[4];
                float kv_mem = 0.0f;
                for (uint i = 0u; i < DK / 32u; ++i) {
                    const uint dk = i * 32u + lane;
                    s_reg[i] *= dec;
                    k_reg[i] = float(k[k_off + ulong(dk)]);
                    kv_mem = fma(s_reg[i], k_reg[i], kv_mem);
                }
                kv_mem = simd_sum(kv_mem);
                const float vv = float(v[((ulong(b_idx) * ulong(TREE_SZ) + ulong(t_idx)) * ulong(HV) + ulong(hv_idx)) * ulong(DV) + ulong(dv)]);
                const float delta = beta * (vv - kv_mem);
                for (uint i = 0u; i < DK / 32u; ++i) {
                    s_reg[i] = fma(k_reg[i], delta, s_reg[i]);
                }
            }
            for (uint i = 0u; i < DK / 32u; ++i) {
                state_out[s_off + ulong(i * 32u + lane)] = s_reg[i];
            }
        }

        if (hv_idx == 0u && state_taps > 0u) {
            for (uint ch = tid; ch < CONV_DIM; ch += 512u) {
                for (uint tap = 0u; tap < state_taps; ++tap) {
                    const uint pos = ACC_LEN + tap;
                    float val = 0.0f;
                    if (pos < state_taps) {
                        if (HAS_PRIOR != 0u) {
                            val = float(conv_state_in[(ulong(b_idx) * ulong(state_taps) + ulong(pos)) * ulong(CONV_DIM) + ulong(ch)]);
                        }
                    } else {
                        const uint t_idx = min(q4g_u32(accepted_indices, int(pos - state_taps)), TREE_SZ - 1u);
                        val = float(in_proj[(ulong(b_idx) * ulong(TREE_SZ) + ulong(t_idx)) * ulong(CONV_DIM) + ulong(ch)]);
                    }
                    conv_state_out[(ulong(b_idx) * ulong(state_taps) + ulong(tap)) * ulong(CONV_DIM) + ulong(ch)] = static_cast<T>(val);
                }
            }
        }
        """
}
