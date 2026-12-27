import MLX

enum Qwen4GDNMultiTokenMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline uint q4gm_u32(P ptr, int idx) {
            return uint(ptr[idx]);
        }

        inline float q4gm_silu(float x) {
            return (x >= 0.0f) ? (x / (1.0f + exp(-x))) : ((x < -88.0f) ? 0.0f : (x / (1.0f + exp(-x))));
        }

        inline float q4gm_softplus(float x) {
            return (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log1p(exp(x)));
        }

        inline float q4gm_sigmoid(float x) {
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-x));
        }
        """

    static let stateOnlyHeader = "#define Q4GM_STATE_ONLY 1\n" + header

    static let multiStepSource = """
        const size_t n = size_t(threadgroup_position_in_grid.z);
        const size_t b_idx = n / size_t(Hv);
        const size_t hv_idx = n % size_t(Hv);
        const size_t hk_idx = hv_idx / size_t(Hv / Hk);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        #ifndef Q4GM_STATE_ONLY
        const int tid = sg * 32 + lane;
        constexpr int TG = NSG * 32;
        #endif
        constexpr int n_per_t = Dk / 32;
        constexpr int n_dv = (Dv + NSG - 1) / NSG;
        constexpr size_t keyDim = size_t(Hk) * size_t(Dk);
        constexpr size_t convDim = keyDim * 2 + size_t(Hv) * size_t(Dv);
        constexpr size_t stateLen = size_t(KS - 1);
        const bool write_qk_state = (hv_idx % size_t(Hv / Hk)) == 0;

        #ifndef Q4GM_STATE_ONLY
        threadgroup float q_shared[Dk];
        threadgroup float sg_ss[NSG];
        threadgroup float red[Dv];
        #endif
        threadgroup float k_shared[Dk];
        threadgroup float vy_shared[Dv];
        threadgroup float hst_q[Dk * (KS - 1)];
        threadgroup float hst_k[Dk * (KS - 1)];
        threadgroup float hst_v[Dv * (KS - 1)];

        if (sg == 0) {
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = hk_idx * size_t(Dk) + size_t(d);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    hst_q[d * (KS - 1) + k] = pv;
                    if (COMMIT_AT == 0 && write_qk_state) {
                        next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(pv);
                    }
                }
            }
        } else if (sg == 1) {
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = keyDim + hk_idx * size_t(Dk) + size_t(d);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    hst_k[d * (KS - 1) + k] = pv;
                    if (COMMIT_AT == 0 && write_qk_state) {
                        next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(pv);
                    }
                }
            }
        } else {
            const int v_tid = (sg - 2) * 32 + lane;
            const int v_stride = (NSG - 2) * 32;
            for (int dv = v_tid; dv < Dv; dv += v_stride) {
                const size_t c = keyDim * 2 + hv_idx * size_t(Dv) + size_t(dv);
                const size_t priorBase = b_idx * stateLen * convDim + c;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = HAS_PRIOR ? float(prior_conv[priorBase + size_t(k) * convDim]) : 0.0f;
                    hst_v[dv * (KS - 1) + k] = pv;
                    if (COMMIT_AT == 0) {
                        next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(pv);
                    }
                }
            }
        }

        float state[n_dv][n_per_t];
        for (int r = 0; r < n_dv; ++r) {
            const int dv = sg + r * NSG;
            if (dv < Dv) {
                const size_t stateBase = (n * size_t(Dv) + size_t(dv)) * size_t(Dk);
                for (int i = 0; i < n_per_t; ++i) {
                    const int s_idx = n_per_t * lane + i;
                    const float sv = HAS_STATE ? float(state_in[stateBase + size_t(s_idx)]) : 0.0f;
                    state[r][i] = sv;
                    if (COMMIT_AT == 0) {
                        state_out[stateBase + size_t(s_idx)] = sv;
                    }
                }
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_log_hv = float(a_log[hv_idx]);
        const float dt_bias_hv = float(dt_bias[hv_idx]);
        #ifndef Q4GM_STATE_ONLY
        const float eps = as_type<float>(uint(EPS_BITS));
        #endif

        for (int t = 0; t < NTOK; ++t) {
            const size_t tokRow = b_idx * size_t(NTOK) + size_t(t);
            if (sg == 0) {
                #ifdef Q4GM_STATE_ONLY
                for (int i = 0; i < n_per_t; ++i) {
                    const int d = i * 32 + lane;
                    const size_t c = hk_idx * size_t(Dk) + size_t(d);
                    const float xCur = float(qkv[tokRow * convDim + c]);
                    for (int k = 0; k < KS - 2; ++k) {
                        hst_q[d * (KS - 1) + k] = hst_q[d * (KS - 1) + k + 1];
                    }
                    hst_q[d * (KS - 1) + (KS - 2)] = xCur;
                }
                #else
                float q_tmp[n_per_t];
                float ss_q = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                    const int d = i * 32 + lane;
                    const size_t c = hk_idx * size_t(Dk) + size_t(d);
                    const size_t wOff = c * size_t(KS);
                    const float xCur = float(qkv[tokRow * convDim + c]);
                    float acc = 0.0f;
                    for (int k = 0; k < KS - 1; ++k) {
                        acc = fma(hst_q[d * (KS - 1) + k], float(conv_w[wOff + size_t(k)]), acc);
                    }
                    acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                    const float qv = float(static_cast<T>(q4gm_silu(acc)));
                    q_tmp[i] = qv;
                    ss_q = fma(qv, qv, ss_q);
                    for (int k = 0; k < KS - 2; ++k) {
                        hst_q[d * (KS - 1) + k] = hst_q[d * (KS - 1) + k + 1];
                    }
                    hst_q[d * (KS - 1) + (KS - 2)] = xCur;
                }
                const float q_factor = rsqrt(simd_sum(ss_q) + 1e-6f) * rsqrt(float(Dk));
                for (int i = 0; i < n_per_t; ++i) {
                    const int d = i * 32 + lane;
                    q_shared[d] = float(static_cast<T>(q_tmp[i] * q_factor));
                }
                #endif
            } else if (sg == 1) {
                float k_tmp[n_per_t];
                float ss_k = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                    const int d = i * 32 + lane;
                    const size_t c = keyDim + hk_idx * size_t(Dk) + size_t(d);
                    const size_t wOff = c * size_t(KS);
                    const float xCur = float(qkv[tokRow * convDim + c]);
                    float acc = 0.0f;
                    for (int k = 0; k < KS - 1; ++k) {
                        acc = fma(hst_k[d * (KS - 1) + k], float(conv_w[wOff + size_t(k)]), acc);
                    }
                    acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                    const float kv = float(static_cast<T>(q4gm_silu(acc)));
                    k_tmp[i] = kv;
                    ss_k = fma(kv, kv, ss_k);
                    for (int k = 0; k < KS - 2; ++k) {
                        hst_k[d * (KS - 1) + k] = hst_k[d * (KS - 1) + k + 1];
                    }
                    hst_k[d * (KS - 1) + (KS - 2)] = xCur;
                }
                const float k_factor = rsqrt(simd_sum(ss_k) + 1e-6f);
                for (int i = 0; i < n_per_t; ++i) {
                    const int d = i * 32 + lane;
                    k_shared[d] = float(static_cast<T>(k_tmp[i] * k_factor));
                }
            } else {
                const int v_tid = (sg - 2) * 32 + lane;
                const int v_stride = (NSG - 2) * 32;
                for (int dv = v_tid; dv < Dv; dv += v_stride) {
                    const size_t c = keyDim * 2 + hv_idx * size_t(Dv) + size_t(dv);
                    const size_t wOff = c * size_t(KS);
                    const float xCur = float(qkv[tokRow * convDim + c]);
                    float acc = 0.0f;
                    for (int k = 0; k < KS - 1; ++k) {
                        acc = fma(hst_v[dv * (KS - 1) + k], float(conv_w[wOff + size_t(k)]), acc);
                    }
                    acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                    vy_shared[dv] = float(static_cast<T>(q4gm_silu(acc)));
                    for (int k = 0; k < KS - 2; ++k) {
                        hst_v[dv * (KS - 1) + k] = hst_v[dv * (KS - 1) + k + 1];
                    }
                    hst_v[dv * (KS - 1) + (KS - 2)] = xCur;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #ifndef Q4GM_STATE_ONLY
            float q_reg[n_per_t];
            #endif
            float k_reg[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
                const int s_idx = n_per_t * lane + i;
                #ifndef Q4GM_STATE_ONLY
                q_reg[i] = q_shared[s_idx];
                #endif
                k_reg[i] = k_shared[s_idx];
            }

            const size_t ab_idx = tokRow * size_t(Hv) + hv_idx;
            const float beta_val = q4gm_sigmoid(float(b[ab_idx]));
            const float sp = q4gm_softplus(float(a[ab_idx]) + dt_bias_hv);
            const float neg_decay = (sp == 0.0f) ? 0.0f : (-exp(a_log_hv) * sp);
            const float g_val = exp(neg_decay);

            #ifndef Q4GM_STATE_ONLY
            float sg_ss_acc = 0.0f;
            #endif
            for (int r = 0; r < n_dv; ++r) {
                const int dv = sg + r * NSG;
                if (dv >= Dv) { break; }
                float kv_mem = 0.0f;
                {
                    #pragma clang fp reassociate(off)
                    #pragma clang fp contract(off)
                    float kv_comp = 0.0f;
                    for (int i = 0; i < n_per_t; ++i) {
                        state[r][i] = state[r][i] * g_val;
                        const float product = state[r][i] * k_reg[i];
                        const float corrected = product - kv_comp;
                        const float next_sum = kv_mem + corrected;
                        kv_comp = isfinite(next_sum) ? ((next_sum - kv_mem) - corrected) : 0.0f;
                        kv_mem = next_sum;
                    }
                }
                kv_mem = simd_sum(kv_mem);
                const float delta = (vy_shared[dv] - kv_mem) * beta_val;
                #ifndef Q4GM_STATE_ONLY
                float out_val = 0.0f;
                #endif
                for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] + k_reg[i] * delta;
                    #ifndef Q4GM_STATE_ONLY
                    out_val += state[r][i] * q_reg[i];
                    #endif
                }
                #ifndef Q4GM_STATE_ONLY
                out_val = simd_sum(out_val);
                if (lane == 0) {
                    const float y_val = float(static_cast<T>(out_val));
                    red[dv] = y_val;
                    sg_ss_acc = fma(y_val, y_val, sg_ss_acc);
                }
                #endif
            }

            #ifndef Q4GM_STATE_ONLY
            if (lane == 0) {
                sg_ss[sg] = sg_ss_acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float total_ss = 0.0f;
            for (int s = 0; s < NSG; ++s) {
                total_ss += sg_ss[s];
            }
            const float inv_rms = rsqrt(total_ss / float(Dv) + eps);
            const size_t headBase = ab_idx * size_t(Dv);
            for (int dv = tid; dv < Dv; dv += TG) {
                const float y_val = red[dv];
                const float normed = float(static_cast<T>(y_val * inv_rms)) * float(norm_w[dv]);
                const float gv = float(z[headBase + size_t(dv)]);
                const float act = USE_SIGMOID ? q4gm_sigmoid(gv) : q4gm_silu(gv);
                gated_out[headBase + size_t(dv)] = static_cast<T>(normed * act);
            }
            #endif

            if (COMMIT_AT > 0 && t + 1 == COMMIT_AT) {
                for (int r = 0; r < n_dv; ++r) {
                    const int dv = sg + r * NSG;
                    if (dv >= Dv) { break; }
                    const size_t stateBase = (n * size_t(Dv) + size_t(dv)) * size_t(Dk);
                    for (int i = 0; i < n_per_t; ++i) {
                        const int s_idx = n_per_t * lane + i;
                        state_out[stateBase + size_t(s_idx)] = state[r][i];
                    }
                }
                if (sg == 0 && write_qk_state) {
                    for (int i = 0; i < n_per_t; ++i) {
                        const int d = i * 32 + lane;
                        const size_t c = hk_idx * size_t(Dk) + size_t(d);
                        const size_t priorBase = b_idx * stateLen * convDim + c;
                        for (int k = 0; k < KS - 1; ++k) {
                            next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(hst_q[d * (KS - 1) + k]);
                        }
                    }
                } else if (sg == 1 && write_qk_state) {
                    for (int i = 0; i < n_per_t; ++i) {
                        const int d = i * 32 + lane;
                        const size_t c = keyDim + hk_idx * size_t(Dk) + size_t(d);
                        const size_t priorBase = b_idx * stateLen * convDim + c;
                        for (int k = 0; k < KS - 1; ++k) {
                            next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(hst_k[d * (KS - 1) + k]);
                        }
                    }
                } else if (sg >= 2) {
                    const int v_tid = (sg - 2) * 32 + lane;
                    const int v_stride = (NSG - 2) * 32;
                    for (int dv = v_tid; dv < Dv; dv += v_stride) {
                        const size_t c = keyDim * 2 + hv_idx * size_t(Dv) + size_t(dv);
                        const size_t priorBase = b_idx * stateLen * convDim + c;
                        for (int k = 0; k < KS - 1; ++k) {
                            next_conv[priorBase + size_t(k) * convDim] = static_cast<T>(hst_v[dv * (KS - 1) + k]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let batchedStepSource = """
        const size_t n = size_t(threadgroup_position_in_grid.z);
        const size_t b_idx = n / size_t(Hv);
        const size_t hv_idx = n % size_t(Hv);
        const size_t hk_idx = hv_idx / size_t(Hv / Hk);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lane;
        constexpr int TG = NSG * 32;
        constexpr int n_per_t = Dk / 32;
        constexpr size_t keyDim = size_t(Hk) * size_t(Dk);
        constexpr size_t convDim = keyDim * 2 + size_t(Hv) * size_t(Dv);
        constexpr size_t stateLen = size_t(KS - 1);
        const bool write_qk_state = (hv_idx % size_t(Hv / Hk)) == 0;

        const size_t slotIdx = size_t(q4gm_u32(slot_table, int(b_idx) * 2));
        const size_t parity = size_t(q4gm_u32(slot_table, int(b_idx) * 2 + 1));
        const size_t convPoolSlot = slotIdx * 2 + parity;

        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];
        threadgroup float vy_shared[Dv];
        threadgroup float sg_ss[NSG];

        if (sg == 0) {
            float q_tmp[n_per_t];
            float ss_q = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = hk_idx * size_t(Dk) + size_t(d);
                const size_t wOff = c * size_t(KS);
                const size_t poolBase = convPoolSlot * stateLen * convDim + c;
                const size_t outBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = float(conv_pool[poolBase + size_t(k) * convDim]);
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                const float qv = float(static_cast<T>(q4gm_silu(acc)));
                q_tmp[i] = qv;
                ss_q = fma(qv, qv, ss_q);
                if (write_qk_state) {
                    for (int t = 0; t < KS - 2; ++t) {
                        const float nv = float(conv_pool[poolBase + size_t(t + 1) * convDim]);
                        next_conv[outBase + size_t(t) * convDim] = static_cast<T>(nv);
                    }
                    next_conv[outBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
                }
            }
            const float q_factor = rsqrt(simd_sum(ss_q) + 1e-6f) * rsqrt(float(Dk));
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                q_shared[d] = float(static_cast<T>(q_tmp[i] * q_factor));
            }
        } else if (sg == 1) {
            float k_tmp[n_per_t];
            float ss_k = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                const size_t c = keyDim + hk_idx * size_t(Dk) + size_t(d);
                const size_t wOff = c * size_t(KS);
                const size_t poolBase = convPoolSlot * stateLen * convDim + c;
                const size_t outBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = float(conv_pool[poolBase + size_t(k) * convDim]);
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                const float kv = float(static_cast<T>(q4gm_silu(acc)));
                k_tmp[i] = kv;
                ss_k = fma(kv, kv, ss_k);
                if (write_qk_state) {
                    for (int t = 0; t < KS - 2; ++t) {
                        const float nv = float(conv_pool[poolBase + size_t(t + 1) * convDim]);
                        next_conv[outBase + size_t(t) * convDim] = static_cast<T>(nv);
                    }
                    next_conv[outBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
                }
            }
            const float k_factor = rsqrt(simd_sum(ss_k) + 1e-6f);
            for (int i = 0; i < n_per_t; ++i) {
                const int d = i * 32 + lane;
                k_shared[d] = float(static_cast<T>(k_tmp[i] * k_factor));
            }
        } else {
            const int v_tid = (sg - 2) * 32 + lane;
            const int v_stride = (NSG - 2) * 32;
            for (int dv = v_tid; dv < Dv; dv += v_stride) {
                const size_t c = keyDim * 2 + hv_idx * size_t(Dv) + size_t(dv);
                const size_t wOff = c * size_t(KS);
                const size_t poolBase = convPoolSlot * stateLen * convDim + c;
                const size_t outBase = b_idx * stateLen * convDim + c;
                const float xCur = float(qkv[b_idx * convDim + c]);
                float acc = 0.0f;
                for (int k = 0; k < KS - 1; ++k) {
                    const float pv = float(conv_pool[poolBase + size_t(k) * convDim]);
                    acc = fma(pv, float(conv_w[wOff + size_t(k)]), acc);
                }
                acc = fma(xCur, float(conv_w[wOff + size_t(KS - 1)]), acc);
                vy_shared[dv] = float(static_cast<T>(q4gm_silu(acc)));
                for (int t = 0; t < KS - 2; ++t) {
                    const float nv = float(conv_pool[poolBase + size_t(t + 1) * convDim]);
                    next_conv[outBase + size_t(t) * convDim] = static_cast<T>(nv);
                }
                next_conv[outBase + size_t(KS - 2) * convDim] = static_cast<T>(xCur);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_reg[n_per_t];
        float k_reg[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
            const int s_idx = n_per_t * lane + i;
            q_reg[i] = q_shared[s_idx];
            k_reg[i] = k_shared[s_idx];
        }

        const float b_f = float(b[n]);
        const float beta_val = q4gm_sigmoid(b_f);
        const float a_plus_dt = float(a[n]) + float(dt_bias[hv_idx]);
        const float sp = q4gm_softplus(a_plus_dt);
        const float neg_decay = (sp == 0.0f) ? 0.0f : (-exp(float(a_log[hv_idx])) * sp);
        const float g_val = exp(neg_decay);

        float sg_ss_acc = 0.0f;
        for (int dv = sg; dv < Dv; dv += NSG) {
            const size_t poolStateBase = ((slotIdx * size_t(Hv) + hv_idx) * size_t(Dv) + size_t(dv)) * size_t(Dk);
            const size_t outStateBase = (n * size_t(Dv) + size_t(dv)) * size_t(Dk);
            float state[n_per_t];
            if (n_per_t == 4) {
                const float4 sv = reinterpret_cast<const device float4*>(rec_pool + poolStateBase)[lane];
                state[0] = sv.x;
                state[1 % n_per_t] = sv.y;
                state[2 % n_per_t] = sv.z;
                state[3 % n_per_t] = sv.w;
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    const int s_idx = n_per_t * lane + i;
                    state[i] = float(rec_pool[poolStateBase + size_t(s_idx)]);
                }
            }

            float kv_mem = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_comp = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                    state[i] = state[i] * g_val;
                    const float product = state[i] * k_reg[i];
                    const float corrected = product - kv_comp;
                    const float next_sum = kv_mem + corrected;
                    kv_comp = isfinite(next_sum) ? ((next_sum - kv_mem) - corrected) : 0.0f;
                    kv_mem = next_sum;
                }
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = (vy_shared[dv] - kv_mem) * beta_val;

            float out_val = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                state[i] = state[i] + k_reg[i] * delta;
                out_val += state[i] * q_reg[i];
            }
            out_val = simd_sum(out_val);

            if (n_per_t == 4) {
                reinterpret_cast<device float4*>(state_out + outStateBase)[lane] = float4(
                    state[0], state[1 % n_per_t], state[2 % n_per_t], state[3 % n_per_t]
                );
            } else {
                for (int i = 0; i < n_per_t; ++i) {
                    const int s_idx = n_per_t * lane + i;
                    state_out[outStateBase + size_t(s_idx)] = state[i];
                }
            }

            if (lane == 0) {
                const float y_val = float(static_cast<T>(out_val));
                vy_shared[dv] = y_val;
                sg_ss_acc = fma(y_val, y_val, sg_ss_acc);
            }
        }

        if (lane == 0) {
            sg_ss[sg] = sg_ss_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_ss = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            total_ss += sg_ss[s];
        }
        const float eps = as_type<float>(uint(EPS_BITS));
        const float inv_rms = rsqrt(total_ss / float(Dv) + eps);
        const size_t headBase = n * size_t(Dv);

        for (int dv = tid; dv < Dv; dv += TG) {
            const float normed = float(static_cast<T>(vy_shared[dv] * inv_rms)) * float(norm_w[dv]);
            const float gv = float(z[headBase + size_t(dv)]);
            const float act = q4gm_sigmoid(gv);
            const float silu_act = (gv < -88.0f) ? 0.0f : (gv * act);
            gated_out[headBase + size_t(dv)] = static_cast<T>(normed * (USE_SIGMOID ? act : silu_act));
        }
        """
}
