import MLX

extension Qwen4GDNUzuMSL {

    static let chunkOutputStateSource = """
        const uint SEQ_LEN = q4g_u32(params, 1);
        const uint HK = q4g_u32(params, 2);
        const uint HV = q4g_u32(params, 3);
        const uint DK = q4g_u32(params, 4);
        const uint DV = q4g_u32(params, 5);
        const uint NUM_CHUNKS = q4g_u32(params, 6);
        const uint HAS_STATE = q4g_u32(params, 7);
        const uint num_vt = (DV + 31u) / 32u;
        const uint tgZ = uint(threadgroup_position_in_grid.z);
        const uint b_idx = tgZ / (HV * num_vt);
        const uint rem = tgZ - b_idx * (HV * num_vt);
        const uint hv_idx = rem / num_vt;
        const uint vt_idx = rem - hv_idx * num_vt;
        const uint value_base = vt_idx * 32u;
        const uint hk_idx = hv_idx / (HV / HK);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;

        threadgroup float tg_state[128 * 32];
        threadgroup float tg_work[64 * 32];
        threadgroup float tg_stage[4 * 16 * 16];

        const ulong state_head = (ulong(b_idx) * ulong(HV) + ulong(hv_idx)) * ulong(DV) * ulong(DK);
        for (uint idx = tid; idx < DK * 32u; idx += 128u) {
            const uint lv = idx / DK;
            const uint lk = idx - lv * DK;
            const uint dv = value_base + lv;
            tg_state[lk * 32u + lv] = (HAS_STATE != 0u && dv < DV) ? state_in[state_head + ulong(dv) * ulong(DK) + ulong(lk)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong scale_head = (ulong(b_idx) * ulong(HV) + ulong(hv_idx)) * ulong(SEQ_LEN) * 4ul;
        for (uint chunk = 0u; chunk < NUM_CHUNKS; ++chunk) {
            const uint tok_base = chunk * 64u;
            const uint valid_tokens = min(64u, SEQ_LEN - tok_base);
            const uint sg_tok_base = sg * 16u;
            const uint sg_valid = (sg_tok_base < valid_tokens) ? min(16u, valid_tokens - sg_tok_base) : 0u;
            const ulong mat_base = ((ulong(b_idx) * ulong(NUM_CHUNKS) + ulong(chunk)) * ulong(HV) + ulong(hv_idx)) * 4096ul;
            threadgroup float* own_stage = tg_stage + sg * 256u;

            simdgroup_float8x8 res_acc[2][4];
            simdgroup_float8x8 q_acc[2][4];
            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    res_acc[r8][c8] = simdgroup_float8x8(0.0f);
                    q_acc[r8][c8] = simdgroup_float8x8(0.0f);
                }
            }

            for (uint kb = 0u; kb < DK; kb += 16u) {
                for (uint idx = lane; idx < 256u; idx += 32u) {
                    const uint r = idx >> 4;
                    const uint c = idx & 15u;
                    const uint tok = tok_base + sg_tok_base + r;
                    const ulong off = ((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HK) + ulong(hk_idx)) * ulong(DK) + ulong(kb + c);
                    own_stage[idx] = (r < sg_valid) ? float(k[off]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 ms[2][4];
                for (uint k8 = 0u; k8 < 2u; ++k8) {
                    simdgroup_float8x8 mk[2];
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        simdgroup_load(mk[r8], own_stage + r8 * 8u * 16u + k8 * 8u, 16, ulong2(0, 0), false);
                    }
                    for (uint c8 = 0u; c8 < 4u; ++c8) {
                        simdgroup_load(ms[k8][c8], tg_state + (kb + k8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(res_acc[0][c8], mk[0], ms[k8][c8], res_acc[0][c8]);
                        simdgroup_multiply_accumulate(res_acc[1][c8], mk[1], ms[k8][c8], res_acc[1][c8]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 256u; idx += 32u) {
                    const uint r = idx >> 4;
                    const uint c = idx & 15u;
                    const uint tok = tok_base + sg_tok_base + r;
                    const ulong off = ((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HK) + ulong(hk_idx)) * ulong(DK) + ulong(kb + c);
                    own_stage[idx] = (r < sg_valid) ? float(q[off]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k8 = 0u; k8 < 2u; ++k8) {
                    simdgroup_float8x8 mq[2];
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        simdgroup_load(mq[r8], own_stage + r8 * 8u * 16u + k8 * 8u, 16, ulong2(0, 0), false);
                    }
                    for (uint c8 = 0u; c8 < 4u; ++c8) {
                        simdgroup_multiply_accumulate(q_acc[0][c8], mq[0], ms[k8][c8], q_acc[0][c8]);
                        simdgroup_multiply_accumulate(q_acc[1][c8], mq[1], ms[k8][c8], q_acc[1][c8]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    simdgroup_store(res_acc[r8][c8], tg_work + (sg_tok_base + r8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 512u; idx += 32u) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint dv = value_base + c;
                const uint tok = tok_base + sg_tok_base + r;
                if (r < sg_valid && dv < DV) {
                    const ulong sc_base = scale_head + ulong(tok) * 4ul;
                    const float sc_x = token_scales[sc_base + 0ul];
                    const float sc_y = token_scales[sc_base + 1ul];
                    const float vv = float(v[((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HV) + ulong(hv_idx)) * ulong(DV) + ulong(dv)]);
                    tg_work[sg_tok_base * 32u + idx] = sc_x * (vv - sc_y * tg_work[sg_tok_base * 32u + idx]);
                } else {
                    tg_work[sg_tok_base * 32u + idx] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 vnew_acc[2][4];
            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    vnew_acc[r8][c8] = simdgroup_float8x8(0.0f);
                }
            }
            const uint causal_end = min(64u, sg_tok_base + 16u);
            for (uint sb = 0u; sb < causal_end; sb += 16u) {
                for (uint k8 = 0u; k8 < 2u; ++k8) {
                    simdgroup_float8x8 mt[2];
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        simdgroup_load(mt[r8], t_mat + mat_base + ulong(sg_tok_base + r8 * 8u) * 64ul + ulong(sb + k8 * 8u), 64, ulong2(0, 0), false);
                    }
                    for (uint c8 = 0u; c8 < 4u; ++c8) {
                        simdgroup_float8x8 mr;
                        simdgroup_load(mr, tg_work + (sb + k8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(vnew_acc[0][c8], mt[0], mr, vnew_acc[0][c8]);
                        simdgroup_multiply_accumulate(vnew_acc[1][c8], mt[1], mr, vnew_acc[1][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r8 = 0u; r8 < 2u; ++r8) {
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    simdgroup_store(vnew_acc[r8][c8], tg_work + (sg_tok_base + r8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint half_c = 0u; half_c < 2u; ++half_c) {
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 2u; ++c8) {
                        simdgroup_store(q_acc[r8][half_c * 2u + c8], own_stage + r8 * 8u * 16u + c8 * 8u, 16, ulong2(0, 0), false);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 256u; idx += 32u) {
                    const uint r = idx >> 4;
                    if (r < sg_valid) {
                        own_stage[idx] *= token_scales[scale_head + ulong(tok_base + sg_tok_base + r) * 4ul + 2ul];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 2u; ++c8) {
                        simdgroup_load(q_acc[r8][half_c * 2u + c8], own_stage + r8 * 8u * 16u + c8 * 8u, 16, ulong2(0, 0), false);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint sb = 0u; sb < causal_end; sb += 16u) {
                for (uint k8 = 0u; k8 < 2u; ++k8) {
                    simdgroup_float8x8 mqk[2];
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        simdgroup_load(mqk[r8], qk_scaled + mat_base + ulong(sg_tok_base + r8 * 8u) * 64ul + ulong(sb + k8 * 8u), 64, ulong2(0, 0), false);
                    }
                    for (uint c8 = 0u; c8 < 4u; ++c8) {
                        simdgroup_float8x8 mvn;
                        simdgroup_load(mvn, tg_work + (sb + k8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(q_acc[0][c8], mqk[0], mvn, q_acc[0][c8]);
                        simdgroup_multiply_accumulate(q_acc[1][c8], mqk[1], mvn, q_acc[1][c8]);
                    }
                }
            }

            for (uint half_c = 0u; half_c < 2u; ++half_c) {
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 2u; ++c8) {
                        simdgroup_store(q_acc[r8][half_c * 2u + c8], own_stage + r8 * 8u * 16u + c8 * 8u, 16, ulong2(0, 0), false);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 256u; idx += 32u) {
                    const uint r = idx >> 4;
                    const uint c = half_c * 16u + (idx & 15u);
                    const uint dv = value_base + c;
                    if (r < sg_valid && dv < DV) {
                        const uint tok = tok_base + sg_tok_base + r;
                        out[((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HV) + ulong(hv_idx)) * ulong(DV) + ulong(dv)] = static_cast<O>(own_stage[idx]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint r = idx >> 5;
                tg_work[idx] = (r < valid_tokens) ? (tg_work[idx] * token_scales[scale_head + ulong(tok_base + r) * 4ul + 3ul]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float g_last_decay = token_scales[scale_head + ulong(tok_base + valid_tokens - 1u) * 4ul + 1ul];
            for (uint kb = sg * 16u; kb < DK; kb += 64u) {
                simdgroup_float8x8 upd_acc[2][4];
                for (uint r8 = 0u; r8 < 2u; ++r8) {
                    for (uint c8 = 0u; c8 < 4u; ++c8) {
                        upd_acc[r8][c8] = simdgroup_float8x8(0.0f);
                    }
                }
                for (uint tb = 0u; tb < valid_tokens; tb += 16u) {
                    for (uint idx = lane; idx < 256u; idx += 32u) {
                        const uint kr = idx >> 4;
                        const uint kc = idx & 15u;
                        const uint tok = tok_base + tb + kc;
                        const ulong off = ((ulong(b_idx) * ulong(SEQ_LEN) + ulong(tok)) * ulong(HK) + ulong(hk_idx)) * ulong(DK) + ulong(kb + kr);
                        own_stage[idx] = (tb + kc < valid_tokens) ? float(k[off]) : 0.0f;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint k8 = 0u; k8 < 2u; ++k8) {
                        simdgroup_float8x8 mkt[2];
                        for (uint r8 = 0u; r8 < 2u; ++r8) {
                            simdgroup_load(mkt[r8], own_stage + r8 * 8u * 16u + k8 * 8u, 16, ulong2(0, 0), false);
                        }
                        for (uint c8 = 0u; c8 < 4u; ++c8) {
                            simdgroup_float8x8 mvn;
                            simdgroup_load(mvn, tg_work + (tb + k8 * 8u) * 32u + c8 * 8u, 32, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(upd_acc[0][c8], mkt[0], mvn, upd_acc[0][c8]);
                            simdgroup_multiply_accumulate(upd_acc[1][c8], mkt[1], mvn, upd_acc[1][c8]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint half_c = 0u; half_c < 2u; ++half_c) {
                    for (uint r8 = 0u; r8 < 2u; ++r8) {
                        for (uint c8 = 0u; c8 < 2u; ++c8) {
                            simdgroup_store(upd_acc[r8][half_c * 2u + c8], own_stage + r8 * 8u * 16u + c8 * 8u, 16, ulong2(0, 0), false);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = lane; idx < 256u; idx += 32u) {
                        const uint r = idx >> 4;
                        const uint c = half_c * 16u + (idx & 15u);
                        const uint s_idx = (kb + r) * 32u + c;
                        tg_state[s_idx] = fma(g_last_decay, tg_state[s_idx], own_stage[idx]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint idx = tid; idx < DK * 32u; idx += 128u) {
            const uint lv = idx / DK;
            const uint lk = idx - lv * DK;
            const uint dv = value_base + lv;
            if (dv < DV) {
                state_out[state_head + ulong(dv) * ulong(DK) + ulong(lk)] = tg_state[lk * 32u + lv];
            }
        }
        """
}
