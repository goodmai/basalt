import BasaltCore
import Foundation

enum LAMQMetal4Wave1MSL {
    static let coopHeader = LAMQMetal4MSL.mppHeader + "\n" + """
        #define BASALT_TG_FITS(BYTES) static_assert((BYTES) <= 32768, "TG > 32KB")
        template <typename PCode, typename PScale, typename PLut>
        inline half4 lamq_coop_w4(
            PCode row_code, PScale row_scale, PLut tab, uint fid, uint k, uint n_cols, uint group_size
        ) {
            if (fid == 7u) {
                const uint word = lamq_load_u32(row_code, ulong(k >> 3u));
                const uint w16 = ((k & 4u) != 0u) ? (word >> 16u) : word;
                const half sc = lamq_load_h(row_scale, ulong(k / max(group_size, 16u)));
                return u16_to_h4(w16, sc);
            }
            const LAMQChunk16 chunk = lamq_unpack_chunk(row_code, row_scale, tab, fid, k >> 4u, n_cols, group_size);
            return chunk.q[(k >> 2u) & 3u];
        }
        template <typename PCode, typename PScale, typename PLut>
        inline void lamq_coop_w8(
            PCode row_code, PScale row_scale, PLut tab, uint fid, uint k, uint n_cols, uint group_size,
            thread half4& a, thread half4& b
        ) {
            if (fid == 7u) {
                const uint gs = max(group_size, 16u);
                const uint word0 = lamq_load_u32(row_code, ulong(k >> 3u));
                const uint word1 = lamq_load_u32(row_code, ulong((k + 16u) >> 3u));
                const uint w0 = ((k & 4u) != 0u) ? (word0 >> 16u) : word0;
                const uint w1 = ((k & 4u) != 0u) ? (word1 >> 16u) : word1;
                const half sc0 = lamq_load_h(row_scale, ulong(k / gs));
                const half sc1 = (gs >= 32u) ? sc0 : lamq_load_h(row_scale, ulong((k + 16u) / gs));
                a = u16_to_h4(w0, sc0);
                b = u16_to_h4(w1, sc1);
                return;
            }
            const uint c0 = k >> 4u;
            const uint sub = (k >> 2u) & 3u;
            a = lamq_unpack_chunk(row_code, row_scale, tab, fid, c0, n_cols, group_size).q[sub];
            b = lamq_unpack_chunk(row_code, row_scale, tab, fid, c0 + 1u, n_cols, group_size).q[sub];
        }
        """

    static let coopProbeSource = """
        const uint lane = thread_index_in_simdgroup;
        constexpr auto desc = matmul2d_descriptor(
            16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        const uint cap = min(uint(rw.get_capacity()), 128u);
        for (uint i = 0u; i < cap; ++i) {
            auto ix = rw.get_multidimensional_index(uint16_t(i));
            const ulong o = (ulong(lane) * 128ul + ulong(i)) * 4ul;
            out[o] = int(ix[0]);
            out[o + 1ul] = int(ix[1]);
            out[o + 2ul] = int(rw.get_capacity());
            out[o + 3ul] = 0;
        }
        """

    static let splitResidualPrepSource = """
        const uint n = lamq_load_u32(meta, 0ul);
        const uint total = lamq_load_u32(meta, 1ul);
        const uint gid = thread_position_in_grid.x;
        if (gid >= total) { return; }
        const float v = float(x[gid]);
        const half hi = lamq_hsat(v);
        out[gid] = hi;
        out[ulong(n) + ulong(gid)] = lamq_hsat(v - float(hi));
        """

    static let denseStageCoopMPPSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint block = threadgroup_position_in_grid.x;
        const uint t0 = threadgroup_position_in_grid.y * uint(T_TILE);
        const uint part = threadgroup_position_in_grid.z;
        const uint width = lamq_load_u32(meta, 0ul), nm = lamq_load_u32(meta, 1ul);
        const uint tokens = lamq_load_u32(meta, 2ul), group_size = lamq_load_u32(meta, 3ul);
        uint rem = block, mi = 0u;
        for (; mi < nm; ++mi) {
            const uint r_mi = lamq_load_u32(dims, ulong(8u * mi + 1u));
            const uint nb = (r_mi + uint(SG * TN - 1)) / uint(SG * TN);
            if (rem < nb) { break; }
            rem -= nb;
        }
        if (mi == nm) { return; }
        const uint fid = lamq_load_u32(dims, ulong(8u * mi)), rows = lamq_load_u32(dims, ulong(8u * mi + 1u));
        const uint wpr = lamq_load_u32(dims, ulong(8u * mi + 2u)), out0 = lamq_load_u32(dims, ulong(8u * mi + 4u));
        const ulong lut_off = ulong(lamq_load_u32(dims, ulong(8u * mi + 3u)));
        const uint x_idx = lamq_load_u32(dims, ulong(8u * mi + 5u));
        auto code = codes + lamq_load_u64(offsets, ulong(2u * mi));
        auto scale = scales + lamq_load_u64(offsets, ulong(2u * mi + 1u));
        const ulong x_slice_off = ulong(x_idx) * ulong(tokens) * ulong(N) * ulong(HAS_RESIDUAL ? 2u : 1u);
        auto xin = x + x_slice_off;
        const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
        BASALT_TG_FITS(1024u * sizeof(half4));
        threadgroup half4 table4[1024];
        threadgroup half* tab = (threadgroup half*)table4;
        if (fid < 7u) {
            const uint lut_halves = (fid < 3u) ? 2048u : 4096u;
            for (uint j = tid; j < lut_halves; j += uint(32 * SG)) { tab[j] = lamq_load_h(luts, lut_off + ulong(j)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n0 = (rem * uint(SG) + sg) * uint(TN);
        if (n0 >= rows) { return; }
        constexpr auto desc = matmul2d_descriptor(
            T_TILE, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto desc_ow = matmul2d_descriptor(T_TILE, TN, 32, false, true, false);
        matmul2d<desc, execution_simdgroup> op;
        matmul2d<desc_ow, execution_simdgroup> op_ow;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        using XE = metal::dextents<int32_t, 2>;
        metal::tensor<device half, XE, metal::tensor_inline> tX((device half*)xin, XE(int32_t(N), int32_t(tokens)));
        metal::tensor<device half, XE, metal::tensor_inline> tXl(
            (device half*)(xin + ulong(tokens) * ulong(N)), XE(int32_t(N), int32_t(tokens)));
        auto tA0 = tX.template slice<32, T_TILE>(0, int32_t(t0));
        auto dst = op.template get_destination_cooperative_tensor<
            __tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>,
            __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        for (uint16_t i = 0u; i < dst.get_capacity(); ++i) {
            if (dst.is_valid_element(i)) { dst[i] = 0.0f; }
        }
        const uint steps = uint(N) / 32u;
        const uint s_beg = (part * steps) / uint(SPLITS), s_end = ((part + 1u) * steps) / uint(SPLITS);
        for (uint s = s_beg; s < s_end; ++s) {
            const uint k0 = s * 32u;
            if (!COOP_K4) {
                for (uint16_t i = 0u; i < rw.get_capacity(); ++i) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const uint row = min(n0 + uint(ix[1]), rows - 1u);
                    const uint k = k0 + uint(ix[0]);
                    rw[i] = lamq_coop_w4(
                        code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                        tab, fid, k & ~3u, uint(N), group_size)[k & 3u];
                }
            } else {
                const uint16_t half_cap = rw.get_capacity() / 2u;
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < half_cap; i += 4u) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const uint row = min(n0 + uint(ix[1]), rows - 1u);
                    half4 wa, wb;
                    lamq_coop_w8(
                        code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                        tab, fid, k0 + uint(ix[0]), uint(N), group_size, wa, wb);
                    rw[i] = wa.x; rw[i + 1u] = wa.y; rw[i + 2u] = wa.z; rw[i + 3u] = wa.w;
                    const uint16_t j = i + half_cap;
                    rw[j] = wb.x; rw[j + 1u] = wb.y; rw[j + 2u] = wb.z; rw[j + 3u] = wb.w;
                }
            }
            auto tHi = tX.template slice<32, T_TILE>(int32_t(k0), int32_t(t0));
            if (TWO_LEVEL_SUM) {
                auto p = op_ow.template get_destination_cooperative_tensor<
                    __tensor_ops_detail::__remove_addrspace_t<decltype(tHi)>,
                    __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
                op_ow.run(tHi, rw, p);
                if (HAS_RESIDUAL) {
                    auto tLo = tXl.template slice<32, T_TILE>(int32_t(k0), int32_t(t0));
                    auto pLo = op_ow.template get_destination_cooperative_tensor<
                        __tensor_ops_detail::__remove_addrspace_t<decltype(tLo)>,
                        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
                    op_ow.run(tLo, rw, pLo);
                    for (uint16_t i = 0u; i < p.get_capacity(); ++i) {
                        if (p.is_valid_element(i)) { dst[i] += p[i] + pLo[i]; }
                    }
                } else {
                    for (uint16_t i = 0u; i < p.get_capacity(); ++i) {
                        if (p.is_valid_element(i)) { dst[i] += p[i]; }
                    }
                }
            } else {
                op.run(tHi, rw, dst);
                if (HAS_RESIDUAL) {
                    auto tLo = tXl.template slice<32, T_TILE>(int32_t(k0), int32_t(t0));
                    op.run(tLo, rw, dst);
                }
            }
        }
        for (uint16_t i = 0u; i < dst.get_capacity(); ++i) {
            if (dst.is_valid_element(i)) {
                auto p = dst.get_multidimensional_index(i);
                const uint r = n0 + uint(p[0]), u = t0 + uint(p[1]);
                if (u < tokens && r < rows) {
                    const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(r));
                    y[(ulong(part) * ulong(tokens) + ulong(u)) * ulong(width) + ulong(out0) + ulong(r)] = dst[i] * sc_out;
                }
            }
        }
        """

    static let moePlan1024Source = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint num = lamq_load_u32(meta, 0ul);
        const uint n_exp = lamq_load_u32(meta, 1ul);
        constexpr uint CAP = 1025u;
        constexpr uint STRIDE = 4u;
        BASALT_TG_FITS(CAP * 8u + 64u);
        threadgroup atomic_uint h[CAP];
        threadgroup uint sums[8], starts[CAP];
        for (uint idx = tid; idx < CAP; idx += 256u) {
            atomic_store_explicit(h + idx, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < num; s += 256u) {
            const uint raw = lamq_load_u32(ids, ulong(s));
            const uint b = raw < n_exp ? raw : uint(SENTINEL);
            atomic_fetch_add_explicit(h + b, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_units = 0u;
        const uint e0 = tid * STRIDE;
        for (uint k = 0u; k < STRIDE; ++k) {
            const uint e = e0 + k;
            if (e < uint(SENTINEL)) {
                const uint c = atomic_load_explicit(h + e, memory_order_relaxed);
                local_units += (c + uint(V - 1)) / uint(V);
            }
        }
        uint b_off = simd_prefix_exclusive_sum(local_units);
        const uint sg_tot = simd_sum(local_units);
        if (lane == 0u) { sums[sg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < sg; ++j) { b_off += sums[j]; }
        uint cur = b_off;
        for (uint k = 0u; k < STRIDE; ++k) {
            const uint e = e0 + k;
            if (e < uint(SENTINEL)) {
                const uint c = atomic_load_explicit(h + e, memory_order_relaxed);
                const uint u = (c + uint(V - 1)) / uint(V);
                starts[e] = cur * uint(V);
                atomic_store_explicit(h + e, 0u, memory_order_relaxed);
                for (uint j = 0u; j < u; ++j) {
                    desc[1ul + ulong(cur + j)] = e | (min(c - j * uint(V), uint(V)) << 12u);
                }
                cur += u;
            }
        }
        if (tid == 255u) {
            const uint tail = cur;
            const uint bad = atomic_load_explicit(h + uint(SENTINEL), memory_order_relaxed);
            const uint nu = (bad + uint(V - 1)) / uint(V);
            desc[0ul] = tail + nu;
            starts[uint(SENTINEL)] = tail * uint(V);
            atomic_store_explicit(h + uint(SENTINEL), 0u, memory_order_relaxed);
            for (uint j = 0u; j < nu; ++j) {
                desc[1ul + ulong(tail + j)] = uint(SENTINEL) | (min(bad - j * uint(V), uint(V)) << 12u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < num; s += 256u) {
            const uint raw = lamq_load_u32(ids, ulong(s));
            const uint e = raw < n_exp ? raw : uint(SENTINEL);
            order[ulong(starts[e]) + ulong(atomic_fetch_add_explicit(h + e, 1u, memory_order_relaxed))] = s;
        }
        """

    static let moeRaggedScanSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint num = lamq_load_u32(meta_in, 0ul);
        const uint n_exp = lamq_load_u32(meta_in, 1ul);
        const uint ms = lamq_load_u32(meta_in, 2ul);
        constexpr uint STRIDE = 4u;
        BASALT_TG_FITS(1025u * 8u + 64u);
        threadgroup atomic_uint h[1025];
        threadgroup uint sums_r[8], sums_t[8], eoff[1025];
        for (uint idx = tid; idx < 1025u; idx += 256u) {
            atomic_store_explicit(h + idx, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < num; s += 256u) {
            const uint e = lamq_load_u32(ids, ulong(s));
            if (e < n_exp) { atomic_fetch_add_explicit(h + e, 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint loc_rows = 0u, loc_tiles = 0u;
        const uint e0 = tid * STRIDE;
        for (uint k = 0u; k < STRIDE; ++k) {
            const uint e = e0 + k;
            if (e < n_exp) {
                const uint tot = atomic_load_explicit(h + e, memory_order_relaxed);
                const uint nsub = (tot + 15u) / 16u;
                loc_rows += nsub * 16u;
                loc_tiles += (nsub + ms - 1u) / ms;
            }
        }
        uint pr = simd_prefix_exclusive_sum(loc_rows);
        uint pt = simd_prefix_exclusive_sum(loc_tiles);
        const uint sr = simd_sum(loc_rows), st = simd_sum(loc_tiles);
        if (lane == 0u) { sums_r[sg] = sr; sums_t[sg] = st; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint all_rows = 0u, all_tiles = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (i < sg) { pr += sums_r[i]; pt += sums_t[i]; }
            all_rows += sums_r[i];
            all_tiles += sums_t[i];
        }
        uint cr = pr, ct = pt;
        for (uint k = 0u; k < STRIDE; ++k) {
            const uint e = e0 + k;
            if (e < n_exp) {
                const uint tot = atomic_load_explicit(h + e, memory_order_relaxed);
                const uint nsub = (tot + 15u) / 16u;
                const uint nt = (nsub + ms - 1u) / ms;
                eoff[e] = cr;
                atomic_store_explicit(h + e, 0u, memory_order_relaxed);
                for (uint tk = 0u; tk < nt; ++tk) {
                    const uint n = min(ms, nsub - tk * ms);
                    const ulong base = ulong(ct + tk) * 2ul;
                    tiles[base] = int(e | (n << 16u));
                    tiles[base + 1ul] = int(cr + tk * ms * 16u);
                }
                cr += nsub * 16u;
                ct += nt;
            }
        }
        if (tid == 0u) {
            plan_meta[0ul] = all_tiles;
            plan_meta[1ul] = all_rows;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < num; s += 256u) {
            const uint e = lamq_load_u32(ids, ulong(s));
            if (e < n_exp) {
                const uint row = eoff[e] + atomic_fetch_add_explicit(h + e, 1u, memory_order_relaxed);
                slot_to_row[ulong(s)] = int(row);
                row_to_slot[ulong(row)] = int(s);
            } else {
                slot_to_row[ulong(s)] = -1;
            }
        }
        """

    static let moeRaggedGatherSource = """
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint all_rows = lamq_load_u32(plan_meta, 1ul);
        const uint n_embd = lamq_load_u32(meta, 0ul);
        const uint x_div = lamq_load_u32(meta, 1ul);
        if (row >= all_rows) { return; }
        const int s = int(lamq_load_u32(row_to_slot, ulong(row)));
        const uint tok = (s >= 0) ? (uint(s) / x_div) : 0u;
        device half* out_hi = xs + ulong(row) * ulong(n_embd);
        device half* out_lo = xs + ulong(all_rows + row) * ulong(n_embd);
        for (uint k = tid; k < n_embd; k += 256u) {
            const float v = (s >= 0) ? float(x[ulong(tok) * ulong(n_embd) + ulong(k)]) : 0.0f;
            const half h = lamq_hsat(v);
            out_hi[k] = h;
            if (HAS_RESIDUAL) { out_lo[k] = lamq_hsat(v - float(h)); }
        }
        """

    static let moeRaggedProjMPPSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile_idx = threadgroup_position_in_grid.y;
        const uint n_tiles = lamq_load_u32(plan_meta, 0ul);
        const uint all_rows = lamq_load_u32(plan_meta, 1ul);
        if (tile_idx >= n_tiles) { return; }
        const uint tl0 = lamq_load_u32(tiles, ulong(tile_idx) * 2ul);
        const uint row0 = lamq_load_u32(tiles, ulong(tile_idx) * 2ul + 1ul);
        const uint e = tl0 & 0xFFFFu, nsub = tl0 >> 16u;
        const uint blocks_per_rg = (uint(R) + uint(SG * TN - 1)) / uint(SG * TN);
        const uint block = threadgroup_position_in_grid.x;
        const uint rg = block / blocks_per_rg;
        const uint n0 = (block % blocks_per_rg) * uint(SG * TN) + sg * uint(TN);
        if (rg >= uint(GROUPS) || n0 >= uint(R)) { return; }
        const ulong idx = ulong(e) * ulong(GROUPS) + ulong(rg);
        const uint fid = lamq_load_u32(kf, idx);
        const uint group_size = lamq_load_u32(meta, 4ul);
        const uint k_bits = (fid == 7u) ? 4u : ((fid < 3u) ? (fid + 1u) : (fid - 2u));
        const uint wpr = (uint(N) * k_bits) >> 5u;
        const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
        auto ec = codes + lamq_load_u64(co, idx);
        const ulong so_base = lamq_load_u64(so, idx), lo_base = lamq_load_u64(lo, idx);
        BASALT_TG_FITS(1024u * sizeof(half4));
        threadgroup half4 table4[1024];
        threadgroup half* tab = (threadgroup half*)table4;
        if (fid < 7u) {
            const uint lut_halves = (fid < 3u) ? 2048u : 4096u;
            for (uint j = tid; j < lut_halves; j += uint(32 * SG)) { tab[j] = lamq_load_h(luts, lo_base + ulong(j)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        using XE = metal::dextents<int32_t, 2>;
        metal::tensor<device half, XE, metal::tensor_inline> tX((device half*)xs, XE(int32_t(N), int32_t(all_rows)));
        metal::tensor<device half, XE, metal::tensor_inline> tXl(
            (device half*)(xs + ulong(all_rows) * ulong(N)), XE(int32_t(N), int32_t(all_rows)));
        if (MS == 4 && nsub == 4u) {
            constexpr auto d64 = matmul2d_descriptor(
                64, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            constexpr auto d64_ow = matmul2d_descriptor(64, TN, 32, false, true, false);
            matmul2d<d64, execution_simdgroup> op64;
            matmul2d<d64_ow, execution_simdgroup> op64_ow;
            auto rw = op64.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA0 = tX.template slice<32, 64>(0, int32_t(row0));
            auto acc = op64.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0u; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) { acc[i] = 0.0f; } }
            for (uint k0 = 0u; k0 < uint(N); k0 += 32u) {
                if (!COOP_K4) {
                    for (uint16_t i = 0u; i < rw.get_capacity(); ++i) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const uint row = min(n0 + uint(ix[1]), uint(R - 1));
                        const uint k = k0 + uint(ix[0]);
                        rw[i] = lamq_coop_w4(ec + ulong(row) * ulong(wpr), scales + so_base + ulong(row) * scale_stride, tab, fid, k & ~3u, uint(N), group_size)[k & 3u];
                    }
                } else {
                    const uint16_t hc = rw.get_capacity() / 2u;
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0u; i < hc; i += 4u) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const uint row = min(n0 + uint(ix[1]), uint(R - 1));
                        half4 wa, wb;
                        lamq_coop_w8(ec + ulong(row) * ulong(wpr), scales + so_base + ulong(row) * scale_stride, tab, fid, k0 + uint(ix[0]), uint(N), group_size, wa, wb);
                        rw[i] = wa.x; rw[i + 1u] = wa.y; rw[i + 2u] = wa.z; rw[i + 3u] = wa.w;
                        const uint16_t j = i + hc;
                        rw[j] = wb.x; rw[j + 1u] = wb.y; rw[j + 2u] = wb.z; rw[j + 3u] = wb.w;
                    }
                }
                auto tHi = tX.template slice<32, 64>(int32_t(k0), int32_t(row0));
                if (TWO_LEVEL_SUM) {
                    auto p = op64_ow.template get_destination_cooperative_tensor<
                        __tensor_ops_detail::__remove_addrspace_t<decltype(tHi)>,
                        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
                    op64_ow.run(tHi, rw, p);
                    for (uint16_t i = 0u; i < p.get_capacity(); ++i) { if (p.is_valid_element(i)) { acc[i] += p[i]; } }
                    if (HAS_RESIDUAL) {
                        auto tLo = tXl.template slice<32, 64>(int32_t(k0), int32_t(row0));
                        op64_ow.run(tLo, rw, p);
                        for (uint16_t i = 0u; i < p.get_capacity(); ++i) { if (p.is_valid_element(i)) { acc[i] += p[i]; } }
                    }
                } else {
                    op64.run(tHi, rw, acc);
                    if (HAS_RESIDUAL) {
                        auto tLo = tXl.template slice<32, 64>(int32_t(k0), int32_t(row0));
                        op64.run(tLo, rw, acc);
                    }
                }
            }
            for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const uint r_out = n0 + uint(ix[0]), r_tok = row0 + uint(ix[1]);
                    if (r_out < uint(R) && r_tok < all_rows) {
                        const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r_out));
                        y[ulong(r_tok) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc[i] * sc_out;
                    }
                }
            }
            return;
        }
        constexpr auto desc = matmul2d_descriptor(
            16, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto desc_ow = matmul2d_descriptor(16, TN, 32, false, true, false);
        matmul2d<desc, execution_simdgroup> op;
        matmul2d<desc_ow, execution_simdgroup> op_ow;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto tA0 = tX.template slice<32, 16>(0, int32_t(row0));
        auto acc0 = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        auto acc1 = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        auto acc2 = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        auto acc3 = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        for (uint16_t i = 0u; i < acc0.get_capacity(); ++i) {
            if (acc0.is_valid_element(i)) {
                acc0[i] = 0.0f;
                if (MS > 1) { acc1[i] = 0.0f; }
                if (MS > 2) { acc2[i] = 0.0f; }
                if (MS > 3) { acc3[i] = 0.0f; }
            }
        }
        for (uint k0 = 0u; k0 < uint(N); k0 += 32u) {
            if (!COOP_K4) {
                for (uint16_t i = 0u; i < rw.get_capacity(); ++i) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const uint row = min(n0 + uint(ix[1]), uint(R - 1));
                    const uint k = k0 + uint(ix[0]);
                    rw[i] = lamq_coop_w4(ec + ulong(row) * ulong(wpr), scales + so_base + ulong(row) * scale_stride, tab, fid, k & ~3u, uint(N), group_size)[k & 3u];
                }
            } else {
                const uint16_t hc = rw.get_capacity() / 2u;
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < hc; i += 4u) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const uint row = min(n0 + uint(ix[1]), uint(R - 1));
                    half4 wa, wb;
                    lamq_coop_w8(ec + ulong(row) * ulong(wpr), scales + so_base + ulong(row) * scale_stride, tab, fid, k0 + uint(ix[0]), uint(N), group_size, wa, wb);
                    rw[i] = wa.x; rw[i + 1u] = wa.y; rw[i + 2u] = wa.z; rw[i + 3u] = wa.w;
                    const uint16_t j = i + hc;
                    rw[j] = wb.x; rw[j + 1u] = wb.y; rw[j + 2u] = wb.z; rw[j + 3u] = wb.w;
                }
            }
            for (uint s = 0u; s < uint(MS); ++s) {
                if (s >= nsub) { break; }
                const uint sr0 = row0 + s * 16u;
                auto tHi = tX.template slice<32, 16>(int32_t(k0), int32_t(sr0));
                if (TWO_LEVEL_SUM) {
                    auto p = op_ow.template get_destination_cooperative_tensor<
                        __tensor_ops_detail::__remove_addrspace_t<decltype(tHi)>,
                        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
                    op_ow.run(tHi, rw, p);
                    for (uint16_t i = 0u; i < p.get_capacity(); ++i) {
                        if (p.is_valid_element(i)) {
                            if (s == 0u) { acc0[i] += p[i]; } else if (s == 1u) { acc1[i] += p[i]; } else if (s == 2u) { acc2[i] += p[i]; } else { acc3[i] += p[i]; }
                        }
                    }
                    if (HAS_RESIDUAL) {
                        auto tLo = tXl.template slice<32, 16>(int32_t(k0), int32_t(sr0));
                        op_ow.run(tLo, rw, p);
                        for (uint16_t i = 0u; i < p.get_capacity(); ++i) {
                            if (p.is_valid_element(i)) {
                                if (s == 0u) { acc0[i] += p[i]; } else if (s == 1u) { acc1[i] += p[i]; } else if (s == 2u) { acc2[i] += p[i]; } else { acc3[i] += p[i]; }
                            }
                        }
                    }
                } else {
                    if (s == 0u) {
                        op.run(tHi, rw, acc0);
                        if (HAS_RESIDUAL) { auto tLo = tXl.template slice<32, 16>(int32_t(k0), int32_t(sr0)); op.run(tLo, rw, acc0); }
                    } else if (s == 1u) {
                        op.run(tHi, rw, acc1);
                        if (HAS_RESIDUAL) { auto tLo = tXl.template slice<32, 16>(int32_t(k0), int32_t(sr0)); op.run(tLo, rw, acc1); }
                    } else if (s == 2u) {
                        op.run(tHi, rw, acc2);
                        if (HAS_RESIDUAL) { auto tLo = tXl.template slice<32, 16>(int32_t(k0), int32_t(sr0)); op.run(tLo, rw, acc2); }
                    } else {
                        op.run(tHi, rw, acc3);
                        if (HAS_RESIDUAL) { auto tLo = tXl.template slice<32, 16>(int32_t(k0), int32_t(sr0)); op.run(tLo, rw, acc3); }
                    }
                }
            }
        }
        for (uint16_t i = 0u; i < acc0.get_capacity(); ++i) {
            if (acc0.is_valid_element(i)) {
                const auto ix = acc0.get_multidimensional_index(i);
                const uint r_out = n0 + uint(ix[0]);
                if (r_out < uint(R)) {
                    const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r_out));
                    if (nsub > 0u) { y[ulong(row0 + uint(ix[1])) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc0[i] * sc_out; }
                    if (MS > 1 && nsub > 1u) { y[ulong(row0 + 16u + uint(ix[1])) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc1[i] * sc_out; }
                    if (MS > 2 && nsub > 2u) { y[ulong(row0 + 32u + uint(ix[1])) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc2[i] * sc_out; }
                    if (MS > 3 && nsub > 3u) { y[ulong(row0 + 48u + uint(ix[1])) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc3[i] * sc_out; }
                }
            }
        }
        (void)lane;
        """

    static let moeRaggedScatterSource = """
        const uint slot = threadgroup_position_in_grid.y;
        const uint col = threadgroup_position_in_grid.x * 256u + thread_position_in_threadgroup.x;
        const uint ns = lamq_load_u32(meta, 0ul);
        const uint width = lamq_load_u32(meta, 1ul);
        if (slot >= ns || col >= width) { return; }
        const int row = int(lamq_load_u32(slot_to_row, ulong(slot)));
        out[ulong(slot) * ulong(width) + ulong(col)] = (row >= 0) ? y_padded[ulong(row) * ulong(width) + ulong(col)] : 0.0f;
        """

    static let moeRaggedSwiGLUPrepSource = """
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint all_rows = lamq_load_u32(plan_meta, 1ul);
        const uint half_m = lamq_load_u32(meta, 0ul);
        if (row >= all_rows) { return; }
        const uint m = half_m * 2u;
        device half* out_hi = hs + ulong(row) * ulong(half_m);
        device half* out_lo = hs + ulong(all_rows + row) * ulong(half_m);
        for (uint k = tid; k < half_m; k += 256u) {
            const float g = gu[ulong(row) * ulong(m) + ulong(k)];
            const float u = gu[ulong(row) * ulong(m) + ulong(half_m + k)];
            const float v = (g / (1.0f + exp(-g))) * u;
            const half h = lamq_hsat(v);
            out_hi[k] = h;
            if (HAS_RESIDUAL) { out_lo[k] = lamq_hsat(v - float(h)); }
        }
        """
}
