import MLX

enum Qwen4GDNUzuMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        #include <metal_math>
        \(Qwen4UzuCacheControlMSL.header)

        template <typename P>
        inline uint q4g_u32(P ptr, int idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline int q4g_i32(P ptr, int idx) {
            return int(ptr[idx]);
        }

        inline float q4g_softplus(float x) {
            return (x > 20.0f) ? x : ((x < -20.0f) ? metal::precise::exp(x) : metal::precise::log(1.0f + metal::precise::exp(x)));
        }

        inline float q4g_sigmoid(float x) {
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-x));
        }

        inline float q4g_silu(float x) {
            return (x < -88.0f) ? 0.0f : (x * q4g_sigmoid(x));
        }
        """

    static let convPackSource = """
        const uint B = q4g_u32(params, 0);
        const uint SEQ_LEN = q4g_u32(params, 1);
        const uint TILE_TOKENS = q4g_u32(params, 2);
        const uint ROW_STRIDE = q4g_u32(params, 3);
        const uint CONV_DIM = q4g_u32(params, 4);
        const uint STATE_LEN = q4g_u32(params, 6);
        const uint NUM_TILES = q4g_u32(params, 7);
        const uint c = uint(thread_position_in_grid.x);
        const uint tile = uint(thread_position_in_grid.y);
        const uint b = uint(thread_position_in_grid.z);
        if (c >= CONV_DIM || tile >= NUM_TILES || b >= B) { return; }
        const int first_row = int(tile) * int(TILE_TOKENS);
        for (uint tap = 0u; tap < STATE_LEN; ++tap) {
            const int src_row = first_row - int(STATE_LEN) + int(tap);
            float val;
            if (src_row < 0) {
                const int st_row = int(STATE_LEN) + src_row;
                val = float(state_in[(ulong(b) * ulong(STATE_LEN) + ulong(st_row)) * ulong(CONV_DIM) + ulong(c)]);
            } else {
                val = float(x[(ulong(b) * ulong(SEQ_LEN) + ulong(src_row)) * ulong(ROW_STRIDE) + ulong(c)]);
            }
            packed[((ulong(b) * ulong(NUM_TILES) + ulong(tile)) * ulong(STATE_LEN) + ulong(tap)) * ulong(CONV_DIM) + ulong(c)] = static_cast<TOUT>(val);
        }
        """

    static let deltaNetUpdateSource = """
        const uint B = q4g_u32(params, 0);
        const uint HK = q4g_u32(params, 1);
        const uint HV = q4g_u32(params, 2);
        const uint DV = q4g_u32(params, 4);
        const float eps = as_type<float>(q4g_u32(params, 5));
        const uint HAS_STATE = q4g_u32(params, 6);
        const uint n = uint(threadgroup_position_in_grid.z);
        if (n >= B * HV) { return; }
        const uint b_idx = n / HV;
        const uint hv_idx = n - b_idx * HV;
        const uint hk_idx = hv_idx / (HV / HK);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        constexpr uint ELEMS = DK / 32u;

        float q_reg[ELEMS];
        float k_reg[ELEMS];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        const ulong qk_base = (ulong(b_idx) * ulong(HK) + ulong(hk_idx)) * ulong(DK);
        for (uint i = 0u; i < ELEMS; ++i) {
            const uint dk = lane + 32u * i;
            q_reg[i] = float(q[qk_base + ulong(dk)]);
            k_reg[i] = float(k[qk_base + ulong(dk)]);
            q_sq = fma(q_reg[i], q_reg[i], q_sq);
            k_sq = fma(k_reg[i], k_reg[i], k_sq);
        }
        if (NORMALIZE_QK) {
            const float q_inv = metal::precise::rsqrt(simd_sum(q_sq) + 1e-6f) * metal::precise::rsqrt(float(DK));
            const float k_inv = metal::precise::rsqrt(simd_sum(k_sq) + 1e-6f);
            for (uint i = 0u; i < ELEMS; ++i) {
                q_reg[i] *= q_inv;
                k_reg[i] *= k_inv;
            }
        }
        float kq_partial = 0.0f;
        for (uint i = 0u; i < ELEMS; ++i) {
            kq_partial = fma(q_reg[i], k_reg[i], kq_partial);
        }
        const float kq_dot = simd_sum(kq_partial);

        const float beta = q4g_sigmoid(float(b[n]));
        const float sp = q4g_softplus(float(a[n]) + float(dt_bias[hv_idx]));
        const float decay = metal::precise::exp(-metal::precise::exp(float(a_log[hv_idx])) * sp);

        threadgroup float shared_o[256];
        for (uint dv = sg; dv < DV; dv += 16u) {
            const ulong s_base = (ulong(n) * ulong(DV) + ulong(dv)) * ulong(DK);
            float s[ELEMS];
            float sq_p = 0.0f;
            float sk_p = 0.0f;
            for (uint i = 0u; i < ELEMS; ++i) {
                const uint dk = lane + 32u * i;
                s[i] = (HAS_STATE != 0u) ? load_cache_control<CachePolicy::BypassL1>(state_in + s_base + ulong(dk)) : 0.0f;
                sq_p = fma(s[i], q_reg[i], sq_p);
                sk_p = fma(s[i], k_reg[i], sk_p);
            }
            const float sq_acc = simd_sum(sq_p);
            const float sk_acc = simd_sum(sk_p);
            const float v_i = float(v[ulong(n) * ulong(DV) + ulong(dv)]);
            const float delta = beta * (v_i - decay * sk_acc);
            const float o_i = decay * sq_acc + delta * kq_dot;
            for (uint i = 0u; i < ELEMS; ++i) {
                const uint dk = lane + 32u * i;
                store_cache_control<CachePolicy::BypassL1>(state_out + s_base + ulong(dk), fma(decay, s[i], k_reg[i] * delta));
            }
            if (lane == 0u) {
                shared_o[dv] = float(static_cast<T>(o_i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o_sq = 0.0f;
        for (uint dv = tid; dv < DV; dv += 512u) {
            const float ov = shared_o[dv];
            o_sq = fma(ov, ov, o_sq);
        }
        o_sq = simd_sum(o_sq);
        threadgroup float sg_sum[16];
        if (lane == 0u) { sg_sum[sg] = o_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = simd_sum(lane < 16u ? sg_sum[lane] : 0.0f);
            if (lane == 0u) { sg_sum[0] = metal::precise::rsqrt(tot / float(DV) + eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sum[0];
        const ulong out_base = ulong(n) * ulong(DV);
        for (uint dv = tid; dv < DV; dv += 512u) {
            const float normed = float(static_cast<T>(shared_o[dv] * inv_rms)) * float(norm_w[dv]);
            const float gv = float(z[out_base + ulong(dv)]);
            const float act = USE_SIGMOID ? q4g_sigmoid(gv) : q4g_silu(gv);
            out[out_base + ulong(dv)] = static_cast<T>(normed * act);
        }
        """

    static let chunkPrecomputeSource = """
        const uint SEQ_LEN = q4g_u32(params, 1);
        const uint HK = q4g_u32(params, 2);
        const uint HV = q4g_u32(params, 3);
        const uint DK = q4g_u32(params, 4);
        const uint NUM_CHUNKS = q4g_u32(params, 6);
        const uint tgZ = uint(threadgroup_position_in_grid.z);
        const uint b_idx = tgZ / (NUM_CHUNKS * HK);
        const uint rem = tgZ - b_idx * (NUM_CHUNKS * HK);
        const uint chunk_idx = rem / HK;
        const uint hk_idx = rem - chunk_idx * HK;
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint chunk_base = chunk_idx * 64u;
        const uint valid_tokens = (chunk_base < SEQ_LEN) ? min(64u, SEQ_LEN - chunk_base) : 0u;
        const uint groups_per_head = HV / HK;

        threadgroup float tg_work[64 * 64];
        threadgroup float diag_inv[4 * 16 * 16];
        threadgroup float g_tile[64];
        threadgroup float beta_tile[64];

        simdgroup_float8x8 kk_acc[2][8];
        simdgroup_float8x8 qk_acc[2][8];
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                kk_acc[r8][c8] = simdgroup_float8x8(0.0f);
                qk_acc[r8][c8] = simdgroup_float8x8(0.0f);
            }
        }

        for (uint kb = 0u; kb < DK; kb += 16u) {
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 4;
                const uint c = idx & 15u;
                const uint tok = chunk_base + r;
                if (tok < SEQ_LEN) {
                    const ulong off = ((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HK) + ulong(hk_idx)) * ulong(DK) + ulong(kb + c);
                    tg_work[idx] = float(q[off]);
                    tg_work[1024u + idx] = float(k[off]);
                } else {
                    tg_work[idx] = 0.0f;
                    tg_work[1024u + idx] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k8 = 0u; k8 < 2u; ++k8) {
                simdgroup_float8x8 ma_q[2];
                simdgroup_float8x8 ma_k[2];
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    const uint r_off = (sg * 16u + r8 * 8u) * 16u + k8 * 8u;
                    simdgroup_load(ma_q[r8], tg_work + r_off, 16, ulong2(0, 0), false);
                    simdgroup_load(ma_k[r8], tg_work + 1024u + r_off, 16, ulong2(0, 0), false);
                }
                const uint col_frags = (sg + 1u) * 2u;
                for (uint c8 = 0u; c8 < col_frags; ++c8) {
                    simdgroup_float8x8 mb_k;
                    simdgroup_load(mb_k, tg_work + 1024u + (c8 * 8u) * 16u + k8 * 8u, 16, ulong2(0, 0), true);
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        simdgroup_multiply_accumulate(kk_acc[r8][c8], ma_k[r8], mb_k, kk_acc[r8][c8]);
                        simdgroup_multiply_accumulate(qk_acc[r8][c8], ma_q[r8], mb_k, qk_acc[r8][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint col_frags = (sg + 1u) * 2u;
        for (uint grp = 0u; grp < groups_per_head; ++grp) {
            const uint hv_idx = hk_idx * groups_per_head + grp;
            if (sg == 0u) {
                const float al = metal::precise::exp(float(a_log[hv_idx]));
                const float dtb = float(dt_bias[hv_idx]);
                float carry = 0.0f;
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint local = pass * 32u + lane;
                    const bool valid = local < valid_tokens;
                    const ulong g_off = (ulong(b_idx) * ulong(SEQ_LEN) + ulong(chunk_base + local)) * ulong(HV) + ulong(hv_idx);
                    const float bv = valid ? q4g_sigmoid(float(b_in[g_off])) : 0.0f;
                    const float ld = valid ? (-al * q4g_softplus(float(a_in[g_off]) + dtb)) : 0.0f;
                    g_tile[local] = carry + simd_prefix_inclusive_sum(ld);
                    beta_tile[local] = bv;
                    carry += simd_sum(ld);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < valid_tokens && valid_tokens > 0u) {
                const float g_tok = g_tile[tid];
                const float g_last = g_tile[valid_tokens - 1u];
                const float eg = metal::precise::exp(g_tok);
                const ulong sc_base = (((ulong(b_idx) * ulong(HV) + ulong(hv_idx)) * ulong(SEQ_LEN)) + ulong(chunk_base + tid)) * 4ul;
                token_scales[sc_base + 0ul] = beta_tile[tid];
                token_scales[sc_base + 1ul] = eg;
                token_scales[sc_base + 2ul] = eg;
                token_scales[sc_base + 3ul] = metal::precise::exp(g_last - g_tok);
            }

            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < col_frags; ++c8) {
                    simdgroup_store(qk_acc[r8][c8], tg_work + (sg * 16u + r8 * 8u) * 64u + c8 * 8u, 64, ulong2(0, 0), false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong mat_base = ((ulong(b_idx) * ulong(NUM_CHUNKS) + ulong(chunk_idx)) * ulong(HV) + ulong(hv_idx)) * 4096ul;
            for (uint idx = tid; idx < 4096u; idx += 128u) {
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                const float val = (r < valid_tokens && c <= r) ? (tg_work[idx] * metal::precise::exp(g_tile[r] - g_tile[c])) : 0.0f;
                qk_scaled[mat_base + ulong(idx)] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < col_frags; ++c8) {
                    simdgroup_store(kk_acc[r8][c8], tg_work + (sg * 16u + r8 * 8u) * 64u + c8 * 8u, 64, ulong2(0, 0), false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4096u; idx += 128u) {
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                tg_work[idx] = (r < valid_tokens && c < r) ? (beta_tile[r] * metal::precise::exp(g_tile[r] - g_tile[c]) * tg_work[idx]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < 16u) {
                const uint row_base = sg * 16u;
                const uint valid_rows = (valid_tokens > row_base) ? min(16u, valid_tokens - row_base) : 0u;
                float inv_col[16];
                for (uint r = 0u; r < 16u; ++r) { inv_col[r] = (r == lane) ? 1.0f : 0.0f; }
                for (uint r = lane + 1u; r < valid_rows; ++r) {
                    float acc = 0.0f;
                    for (uint p = lane; p < r; ++p) {
                        acc = fma(tg_work[(row_base + r) * 64u + row_base + p], inv_col[p], acc);
                    }
                    inv_col[r] = -acc;
                }
                for (uint r = 0u; r < 16u; ++r) {
                    diag_inv[sg * 256u + r * 16u + lane] = inv_col[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 t_blk[4][2][2];
            for (uint b = 0u; b < 4u; ++b) {
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 2u; ++c8) {
                        t_blk[b][r8][c8] = simdgroup_float8x8(0.0f);
                    }
                }
                if (b == sg) {
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        for (uint c8 = 0u; c8 < 2u; ++c8) {
                            simdgroup_load(t_blk[b][r8][c8], diag_inv + b * 256u + r8 * 8u * 16u + c8 * 8u, 16, ulong2(0, 0), false);
                        }
                    }
                } else if (b > sg) {
                    simdgroup_float8x8 acc[2][2];
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        for (uint c8 = 0u; c8 < 2u; ++c8) {
                            acc[r8][c8] = simdgroup_float8x8(0.0f);
                        }
                    }
                    for (uint m = sg; m < b; ++m) {
                        for (uint k8 = 0u; k8 < 2u; ++k8) {
                            simdgroup_float8x8 ma[2];
                            for (uint r8 = 0u; r8 < 2u; ++r8) {
                                simdgroup_load(ma[r8], tg_work + (b * 16u + r8 * 8u) * 64u + m * 16u + k8 * 8u, 64, ulong2(0, 0), false);
                            }
                            for (uint c8 = 0u; c8 < 2u; ++c8) {
                                simdgroup_multiply_accumulate(acc[0][c8], ma[0], t_blk[m][k8][c8], acc[0][c8]);
                                simdgroup_multiply_accumulate(acc[1][c8], ma[1], t_blk[m][k8][c8], acc[1][c8]);
                            }
                        }
                    }
                    for (uint k8 = 0u; k8 < 2u; ++k8) {
                        simdgroup_float8x8 inv_l[2];
                        for (uint r8 = 0u; r8 < 2u; ++r8) {
                            simdgroup_load(inv_l[r8], diag_inv + b * 256u + r8 * 8u * 16u + k8 * 8u, 16, ulong2(0, 0), false);
                        }
                        for (uint c8 = 0u; c8 < 2u; ++c8) {
                            simdgroup_multiply_accumulate(t_blk[b][0][c8], inv_l[0], acc[k8][c8], t_blk[b][0][c8]);
                            simdgroup_multiply_accumulate(t_blk[b][1][c8], inv_l[1], acc[k8][c8], t_blk[b][1][c8]);
                        }
                    }
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        for (uint c8 = 0u; c8 < 2u; ++c8) {
                            t_blk[b][r8][c8].thread_elements()[0] = -t_blk[b][r8][c8].thread_elements()[0];
                            t_blk[b][r8][c8].thread_elements()[1] = -t_blk[b][r8][c8].thread_elements()[1];
                        }
                    }
                }
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 2u; ++c8) {
                        simdgroup_store(
                            t_blk[b][r8][c8],
                            t_out + mat_base + ulong(b * 16u + r8 * 8u) * 64ul + ulong(sg * 16u + c8 * 8u),
                            64,
                            ulong2(0, 0),
                            false
                        );
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}
