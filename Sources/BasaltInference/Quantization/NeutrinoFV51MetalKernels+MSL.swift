import BasaltCore
import MLX

enum NeutrinoFV51MetalMSL {
    private static let helpers = """
        template <typename P>
        inline long nfv51_load_idx(P ptr, ulong idx) { return long(ptr[idx]); }

        inline ulong nfv51_u64(uint lo, uint hi) { return ulong(lo) | (ulong(hi) << 32ul); }

        inline uint nfv51_mix16(uint code) {
            uint m = code & 0xFFFFu;
            m ^= m >> 8u;
            m = (m * 0x88B5u) & 0xFFFFu;
            m ^= m >> 7u;
            m = (m * 0xDB2Du) & 0xFFFFu;
            m ^= m >> 9u;
            return m;
        }

        inline bool nfv51_row_bounds_ok(ulong base_off, ulong row, ulong bpr, ulong total_bytes) {
            if (bpr == 0ul || base_off > total_bytes) { return false; }
            const ulong rem = total_bytes - base_off;
            if (row > rem / bpr) { return false; }
            return bpr <= (rem - row * bpr);
        }

        template <typename P>
        inline uint nfv51_read_u24_bounded(
            P payload, ulong row_off, ulong byte_idx, ulong bpr, ulong payload_bytes
        ) {
            uint b0 = 0u, b1 = 0u, b2 = 0u;
            if (byte_idx < bpr && row_off + byte_idx < payload_bytes) {
                b0 = basalt_load_u32(payload, row_off + byte_idx);
            }
            if (byte_idx + 1ul < bpr && row_off + byte_idx + 1ul < payload_bytes) {
                b1 = basalt_load_u32(payload, row_off + byte_idx + 1ul);
            }
            if (byte_idx + 2ul < bpr && row_off + byte_idx + 2ul < payload_bytes) {
                b2 = basalt_load_u32(payload, row_off + byte_idx + 2ul);
            }
            return b0 | (b1 << 8u) | (b2 << 16u);
        }

        template <typename P>
        inline uint nfv51_read_u16_bounded(
            P payload, ulong row_off, ulong byte_idx, ulong bpr, ulong payload_bytes
        ) {
            uint b0 = 0u, b1 = 0u;
            if (byte_idx < bpr && row_off + byte_idx < payload_bytes) {
                b0 = basalt_load_u32(payload, row_off + byte_idx);
            }
            if (byte_idx + 1ul < bpr && row_off + byte_idx + 1ul < payload_bytes) {
                b1 = basalt_load_u32(payload, row_off + byte_idx + 1ul);
            }
            return b0 | (b1 << 8u);
        }

        template <typename PCB>
        inline float4 nfv51_decode_trellis_quartet(
            uint mixed, PCB codebook, ulong cb_entries, uint cb_mode
        ) {
            if (cb_entries == 0ul) { return float4(0.0f); }
            if (cb_mode == 0u) {
                const ulong entry = ulong(mixed & 1023u);
                if (entry >= cb_entries) { return float4(0.0f); }
                const ulong base = entry * 4ul;
                const uint rot = (mixed >> 14u) & 3u;
                float v0 = basalt_load_f32(codebook, base + ulong((0u + rot) & 3u));
                float v1 = basalt_load_f32(codebook, base + ulong((1u + rot) & 3u));
                float v2 = basalt_load_f32(codebook, base + ulong((2u + rot) & 3u));
                float v3 = basalt_load_f32(codebook, base + ulong((3u + rot) & 3u));
                if ((mixed & (1u << 10u)) != 0u) { v0 = -v0; }
                if ((mixed & (1u << 11u)) != 0u) { v1 = -v1; }
                if ((mixed & (1u << 12u)) != 0u) { v2 = -v2; }
                if ((mixed & (1u << 13u)) != 0u) { v3 = -v3; }
                return float4(v0, v1, v2, v3);
            }
            const ulong entry = ulong(mixed) & (cb_entries - 1ul);
            if (entry >= cb_entries) { return float4(0.0f); }
            const ulong base = entry * 4ul;
            const uint rot = ((mixed >> 15u) & 1u) << 1u;
            const float sign = ((mixed >> 14u) & 1u) != 0u ? -1.0f : 1.0f;
            return float4(
                sign * basalt_load_f32(codebook, base + ulong((0u + rot) & 3u)),
                sign * basalt_load_f32(codebook, base + ulong((1u + rot) & 3u)),
                sign * basalt_load_f32(codebook, base + ulong((2u + rot) & 3u)),
                sign * basalt_load_f32(codebook, base + ulong((3u + rot) & 3u))
            );
        }
        """

    static let header = BasaltMetalPrelude.header(
        features: [.stdlib, .simdgroup, .math, .usingNamespaceMetal, .templatedLoads],
        extra: helpers
    )

    static let vqMoEGemvKernel = MLXFast.metalKernel(
        name: NeutrinoFV51MetalKernelKind.vqMoEGemv.rawValue,
        inputNames: ["x", "payload", "meta", "codebook", "scales", "expert_ids", "dims"],
        outputNames: ["out"], source: vqMoEGemvSource, header: header, ensureRowContiguous: true
    )

    static let attnNFGemvKernel = MLXFast.metalKernel(
        name: NeutrinoFV51MetalKernelKind.attnNFGemv.rawValue,
        inputNames: ["x", "packed", "scales", "centroids", "eora_a", "eora_b", "bias", "dims"],
        outputNames: ["out"], source: attnNFGemvSource, header: header, ensureRowContiguous: true
    )

    static let tieredEmbedKernel = MLXFast.metalKernel(
        name: NeutrinoFV51MetalKernelKind.tieredEmbed.rawValue,
        inputNames: ["token_ids", "inv_perm", "t0_w", "t1_pay", "t1_sc", "t2_pay", "t2_sc", "t3_pay", "t3_sc", "nf_cb", "vocab_lut", "dims"],
        outputNames: ["out"], source: tieredEmbedSource, header: header, ensureRowContiguous: true
    )

    static let tieredLMHeadKernel = MLXFast.metalKernel(
        name: NeutrinoFV51MetalKernelKind.tieredLMHead.rawValue,
        inputNames: ["x", "inv_perm", "t0_w", "t1_pay", "t1_sc", "t2_pay", "t2_sc", "t3_pay", "t3_sc", "nf_cb", "vocab_lut", "dims"],
        outputNames: ["out"], source: tieredLMHeadSource, header: header, ensureRowContiguous: true
    )

    static let vqMoEGemvSource = """
        const ulong tokens_u = ulong(basalt_load_u32(dims, 0ul));
        const ulong topk_u = ulong(basalt_load_u32(dims, 1ul));
        const ulong out_u = ulong(basalt_load_u32(dims, 2ul));
        const ulong in_u = ulong(basalt_load_u32(dims, 3ul));
        const ulong num_experts = ulong(basalt_load_u32(dims, 4ul));
        const ulong payload_bytes = nfv51_u64(basalt_load_u32(dims, 5ul), basalt_load_u32(dims, 6ul));
        const ulong cb_entries = ulong(basalt_load_u32(dims, 7ul));
        const uint x_per_slot = basalt_load_u32(dims, 8ul);
        const ulong scales_total = nfv51_u64(basalt_load_u32(dims, 9ul), basalt_load_u32(dims, 10ul));
        const ulong meta_rows = ulong(basalt_load_u32(dims, 11ul));

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row = ulong(threadgroup_position_in_grid.x) * 4ul + ulong(sg);
        const ulong slot = ulong(threadgroup_position_in_grid.y);
        const ulong total_slots = tokens_u * topk_u;
        float acc = 0.0f;
        float scale = 0.0f;

        if (row < out_u && slot < total_slots && topk_u > 0ul) {
            const long eid_s = nfv51_load_idx(expert_ids, slot);
            if (eid_s >= 0l && ulong(eid_s) < num_experts && ulong(eid_s) < meta_rows) {
                const ulong eid = ulong(eid_s);
                const ulong meta_base = eid * 4ul;
                const ulong expert_off = nfv51_u64(basalt_load_u32(meta, meta_base), basalt_load_u32(meta, meta_base + 1ul));
                const ulong bpr = ulong(basalt_load_u32(meta, meta_base + 2ul));
                const uint step_bits = basalt_load_u32(meta, meta_base + 3ul);
                const ulong scale_idx = eid * out_u + row;
                if (step_bits >= 4u && step_bits <= 8u && scale_idx < scales_total
                    && nfv51_row_bounds_ok(expert_off, row, bpr, payload_bytes)) {
                    scale = basalt_load_f32(scales, scale_idx);
                    const ulong row_off = expert_off + row * bpr;
                    const ulong x_row = (x_per_slot != 0u) ? slot : (slot / topk_u);
                    const ulong x_base = x_row * in_u;
                    const ulong quartets = in_u >> 2ul;
                    for (ulong q = ulong(lane); q < quartets; q += 32ul) {
                        const ulong bit_pos = q * ulong(step_bits);
                        const uint raw24 = nfv51_read_u24_bounded(payload, row_off, bit_pos >> 3ul, bpr, payload_bytes);
                        const uint mixed = nfv51_mix16(raw24 >> uint(bit_pos & 7ul));
                        const float4 wv = nfv51_decode_trellis_quartet(mixed, codebook, cb_entries, uint(CB_MODE));
                        const float4 xv = basalt_load_f32x4(x, x_base + q * 4ul);
                        acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
                    }
                }
            }
        }
        const float total = simd_sum(acc);
        if (lane == 0u && row < out_u && slot < total_slots) {
            out[slot * out_u + row] = static_cast<OutT>(total * scale);
        }
        """

    static let attnNFGemvSource = """
        const ulong tokens_u = ulong(basalt_load_u32(dims, 0ul));
        const ulong out_u = ulong(basalt_load_u32(dims, 1ul));
        const ulong in_u = ulong(basalt_load_u32(dims, 2ul));
        const ulong group_size_u = ulong(basalt_load_u32(dims, 3ul));
        const ulong bpr_u = ulong(basalt_load_u32(dims, 4ul));
        const ulong payload_bytes = nfv51_u64(basalt_load_u32(dims, 5ul), basalt_load_u32(dims, 6ul));
        const uint rank_u = min(basalt_load_u32(dims, 7ul), 64u);
        const ulong scales_total = nfv51_u64(basalt_load_u32(dims, 8ul), basalt_load_u32(dims, 9ul));
        const ulong eora_a_elems = nfv51_u64(basalt_load_u32(dims, 10ul), basalt_load_u32(dims, 11ul));
        const ulong eora_b_elems = nfv51_u64(basalt_load_u32(dims, 12ul), basalt_load_u32(dims, 13ul));
        const ulong bias_elems = ulong(basalt_load_u32(dims, 14ul));

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong row = ulong(threadgroup_position_in_grid.x) * 4ul + ulong(sg);
        const ulong tok = ulong(threadgroup_position_in_grid.y);
        const uint cb_count = 1u << uint(BITS);
        const uint code_mask = cb_count - 1u;

        threadgroup float cb_shared[32];
        threadgroup float eora_h[64];
        if (tid < cb_count) { cb_shared[tid] = basalt_load_f32(centroids, ulong(tid)); }
        if (HAS_EORA) {
            for (uint r = sg; r < rank_u; r += 4u) {
                float part = 0.0f;
                if (tok < tokens_u && nfv51_row_bounds_ok(0ul, ulong(r), in_u, eora_b_elems)) {
                    const ulong x_base = tok * in_u;
                    const ulong b_base = ulong(r) * in_u;
                    for (ulong k = ulong(lane); k < in_u; k += 32ul) {
                        part = fma(basalt_load_f32(x, x_base + k), basalt_load_f32(eora_b, b_base + k), part);
                    }
                }
                const float h_sum = simd_sum(part);
                if (lane == 0u) { eora_h[r] = h_sum; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        const ulong groups_u = group_size_u > 0ul ? (in_u / group_size_u) : 0ul;
        if (row < out_u && tok < tokens_u && groups_u > 0ul
            && nfv51_row_bounds_ok(0ul, row, bpr_u, payload_bytes)
            && nfv51_row_bounds_ok(0ul, row, groups_u, scales_total)) {
            const ulong x_base = tok * in_u;
            const ulong row_off = row * bpr_u;
            const ulong sc_base = row * groups_u;
            for (ulong c = ulong(lane); c < in_u; c += 32ul) {
                const ulong bit_pos = c * ulong(BITS);
                const uint raw16 = nfv51_read_u16_bounded(packed, row_off, bit_pos >> 3ul, bpr_u, payload_bytes);
                const uint code = (raw16 >> uint(bit_pos & 7ul)) & code_mask;
                const float sc = basalt_load_f32(scales, sc_base + (c / group_size_u));
                acc = fma(basalt_load_f32(x, x_base + c), cb_shared[code] * sc, acc);
            }
        }
        float total = simd_sum(acc);
        if (HAS_EORA) {
            float eora_acc = 0.0f;
            if (row < out_u && tok < tokens_u && nfv51_row_bounds_ok(0ul, row, ulong(rank_u), eora_a_elems)) {
                const ulong a_base = row * ulong(rank_u);
                for (uint r = lane; r < rank_u; r += 32u) {
                    eora_acc = fma(eora_h[r], basalt_load_f32(eora_a, a_base + ulong(r)), eora_acc);
                }
            }
            total += simd_sum(eora_acc);
        }
        if (lane == 0u && row < out_u && tok < tokens_u) {
            if (HAS_BIAS && row < bias_elems) { total += basalt_load_f32(bias, row); }
            out[tok * out_u + row] = static_cast<OutT>(total);
        }
        """

    static let tieredEmbedSource = """
        const ulong tokens_u = ulong(basalt_load_u32(dims, 0ul));
        const ulong hidden_u = ulong(basalt_load_u32(dims, 1ul));
        const ulong vocab_u = ulong(basalt_load_u32(dims, 2ul));
        const ulong n0 = ulong(basalt_load_u32(dims, 3ul));
        const ulong n4 = ulong(basalt_load_u32(dims, 4ul));
        const ulong n3 = ulong(basalt_load_u32(dims, 5ul));
        const ulong nt = ulong(basalt_load_u32(dims, 6ul));
        const ulong g4 = ulong(basalt_load_u32(dims, 7ul));
        const ulong g3 = ulong(basalt_load_u32(dims, 8ul));
        const ulong bpr4 = ulong(basalt_load_u32(dims, 9ul));
        const ulong bpr3 = ulong(basalt_load_u32(dims, 10ul));
        const ulong bprt = ulong(basalt_load_u32(dims, 11ul));
        const uint step_bits = basalt_load_u32(dims, 12ul);
        const ulong lut_entries = ulong(basalt_load_u32(dims, 13ul));
        const ulong t1_bytes = nfv51_u64(basalt_load_u32(dims, 14ul), basalt_load_u32(dims, 15ul));
        const ulong t2_bytes = nfv51_u64(basalt_load_u32(dims, 16ul), basalt_load_u32(dims, 17ul));
        const ulong t3_bytes = nfv51_u64(basalt_load_u32(dims, 18ul), basalt_load_u32(dims, 19ul));
        const ulong t0_elems = nfv51_u64(basalt_load_u32(dims, 20ul), basalt_load_u32(dims, 21ul));

        const uint tid = thread_position_in_threadgroup.x;
        threadgroup float nf_shared[24];
        if (tid < 24u) { nf_shared[tid] = basalt_load_f32(nf_cb, ulong(tid)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong col = ulong(thread_position_in_grid.x);
        const ulong t = ulong(thread_position_in_grid.y);
        if (col >= hidden_u || t >= tokens_u) { return; }

        float val = 0.0f;
        const long tok_s = nfv51_load_idx(token_ids, t);
        if (tok_s >= 0l && ulong(tok_s) < vocab_u) {
            const long p_s = nfv51_load_idx(inv_perm, ulong(tok_s));
            if (p_s >= 0l && ulong(p_s) < vocab_u) {
                const ulong p = ulong(p_s);
                if (p < n0) {
                    const ulong idx = p * hidden_u + col;
                    if (idx < t0_elems) { val = basalt_load_f32(t0_w, idx); }
                } else if (p < n0 + n4) {
                    const ulong r = p - n0;
                    if (g4 > 0ul && nfv51_row_bounds_ok(0ul, r, bpr4, t1_bytes)) {
                        const ulong bit_pos = col * 4ul;
                        const uint raw16 = nfv51_read_u16_bounded(t1_pay, r * bpr4, bit_pos >> 3ul, bpr4, t1_bytes);
                        const uint code = (raw16 >> uint(bit_pos & 7ul)) & 0xFu;
                        val = nf_shared[code] * basalt_load_f32(t1_sc, r * (hidden_u / g4) + (col / g4));
                    }
                } else if (p < n0 + n4 + n3) {
                    const ulong r = p - (n0 + n4);
                    if (g3 > 0ul && nfv51_row_bounds_ok(0ul, r, bpr3, t2_bytes)) {
                        const ulong bit_pos = col * 3ul;
                        const uint raw16 = nfv51_read_u16_bounded(t2_pay, r * bpr3, bit_pos >> 3ul, bpr3, t2_bytes);
                        const uint code = (raw16 >> uint(bit_pos & 7ul)) & 0x7u;
                        val = nf_shared[16u + code] * basalt_load_f32(t2_sc, r * (hidden_u / g3) + (col / g3));
                    }
                } else if (p < n0 + n4 + n3 + nt) {
                    const ulong r = p - (n0 + n4 + n3);
                    if (step_bits >= 4u && step_bits <= 8u && nfv51_row_bounds_ok(0ul, r, bprt, t3_bytes)) {
                        const ulong bit_pos = (col >> 2ul) * ulong(step_bits);
                        const uint raw24 = nfv51_read_u24_bounded(t3_pay, r * bprt, bit_pos >> 3ul, bprt, t3_bytes);
                        const float4 qv = nfv51_decode_trellis_quartet(nfv51_mix16(raw24 >> uint(bit_pos & 7ul)), vocab_lut, lut_entries, 0u);
                        const uint lq = uint(col & 3ul);
                        val = (lq == 0u ? qv.x : (lq == 1u ? qv.y : (lq == 2u ? qv.z : qv.w))) * basalt_load_f32(t3_sc, r);
                    }
                }
            }
        }
        out[t * hidden_u + col] = static_cast<OutT>(val);
        """

    static let tieredLMHeadSource = """
        const ulong tokens_u = ulong(basalt_load_u32(dims, 0ul));
        const ulong hidden_u = ulong(basalt_load_u32(dims, 1ul));
        const ulong vocab_u = ulong(basalt_load_u32(dims, 2ul));
        const ulong n0 = ulong(basalt_load_u32(dims, 3ul));
        const ulong n4 = ulong(basalt_load_u32(dims, 4ul));
        const ulong n3 = ulong(basalt_load_u32(dims, 5ul));
        const ulong nt = ulong(basalt_load_u32(dims, 6ul));
        const ulong g4 = ulong(basalt_load_u32(dims, 7ul));
        const ulong g3 = ulong(basalt_load_u32(dims, 8ul));
        const ulong bpr4 = ulong(basalt_load_u32(dims, 9ul));
        const ulong bpr3 = ulong(basalt_load_u32(dims, 10ul));
        const ulong bprt = ulong(basalt_load_u32(dims, 11ul));
        const uint step_bits = basalt_load_u32(dims, 12ul);
        const ulong lut_entries = ulong(basalt_load_u32(dims, 13ul));
        const ulong t1_bytes = nfv51_u64(basalt_load_u32(dims, 14ul), basalt_load_u32(dims, 15ul));
        const ulong t2_bytes = nfv51_u64(basalt_load_u32(dims, 16ul), basalt_load_u32(dims, 17ul));
        const ulong t3_bytes = nfv51_u64(basalt_load_u32(dims, 18ul), basalt_load_u32(dims, 19ul));
        const ulong t0_elems = nfv51_u64(basalt_load_u32(dims, 20ul), basalt_load_u32(dims, 21ul));

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup float nf_shared[24];
        if (tid < 24u) { nf_shared[tid] = basalt_load_f32(nf_cb, ulong(tid)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong tok = ulong(threadgroup_position_in_grid.x) * 4ul + ulong(sg);
        const ulong t = ulong(threadgroup_position_in_grid.y);
        float acc = 0.0f;
        float post_scale = 1.0f;

        if (tok < vocab_u && t < tokens_u) {
            const long p_s = nfv51_load_idx(inv_perm, tok);
            if (p_s >= 0l && ulong(p_s) < vocab_u) {
                const ulong p = ulong(p_s);
                const ulong x_base = t * hidden_u;
                if (p < n0) {
                    if (nfv51_row_bounds_ok(0ul, p, hidden_u, t0_elems)) {
                        const ulong w_base = p * hidden_u;
                        for (ulong c = ulong(lane); c < hidden_u; c += 32ul) {
                            acc = fma(basalt_load_f32(x, x_base + c), basalt_load_f32(t0_w, w_base + c), acc);
                        }
                    }
                } else if (p < n0 + n4) {
                    const ulong r = p - n0;
                    if (g4 > 0ul && nfv51_row_bounds_ok(0ul, r, bpr4, t1_bytes)) {
                        const ulong row_off = r * bpr4, sc_base = r * (hidden_u / g4);
                        for (ulong c = ulong(lane); c < hidden_u; c += 32ul) {
                            const ulong bit_pos = c * 4ul;
                            const uint raw16 = nfv51_read_u16_bounded(t1_pay, row_off, bit_pos >> 3ul, bpr4, t1_bytes);
                            const uint code = (raw16 >> uint(bit_pos & 7ul)) & 0xFu;
                            acc = fma(basalt_load_f32(x, x_base + c), nf_shared[code] * basalt_load_f32(t1_sc, sc_base + (c / g4)), acc);
                        }
                    }
                } else if (p < n0 + n4 + n3) {
                    const ulong r = p - (n0 + n4);
                    if (g3 > 0ul && nfv51_row_bounds_ok(0ul, r, bpr3, t2_bytes)) {
                        const ulong row_off = r * bpr3, sc_base = r * (hidden_u / g3);
                        for (ulong c = ulong(lane); c < hidden_u; c += 32ul) {
                            const ulong bit_pos = c * 3ul;
                            const uint raw16 = nfv51_read_u16_bounded(t2_pay, row_off, bit_pos >> 3ul, bpr3, t2_bytes);
                            const uint code = (raw16 >> uint(bit_pos & 7ul)) & 0x7u;
                            acc = fma(basalt_load_f32(x, x_base + c), nf_shared[16u + code] * basalt_load_f32(t2_sc, sc_base + (c / g3)), acc);
                        }
                    }
                } else if (p < n0 + n4 + n3 + nt) {
                    const ulong r = p - (n0 + n4 + n3);
                    if (step_bits >= 4u && step_bits <= 8u && nfv51_row_bounds_ok(0ul, r, bprt, t3_bytes)) {
                        post_scale = basalt_load_f32(t3_sc, r);
                        const ulong row_off = r * bprt, quartets = hidden_u >> 2ul;
                        for (ulong q = ulong(lane); q < quartets; q += 32ul) {
                            const ulong bit_pos = q * ulong(step_bits);
                            const uint raw24 = nfv51_read_u24_bounded(t3_pay, row_off, bit_pos >> 3ul, bprt, t3_bytes);
                            const float4 wv = nfv51_decode_trellis_quartet(nfv51_mix16(raw24 >> uint(bit_pos & 7ul)), vocab_lut, lut_entries, 0u);
                            const float4 xv = basalt_load_f32x4(x, x_base + q * 4ul);
                            acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
                        }
                    }
                }
            }
        }
        const float total = simd_sum(acc) * post_scale;
        if (lane == 0u && tok < vocab_u && t < tokens_u) {
            out[t * vocab_u + tok] = static_cast<OutT>(total);
        }
        """
}
