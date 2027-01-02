import Foundation

extension TFQ6MetalSource {
    static let moeGateUpSiLUSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;
        uint row = threadgroup_position_in_grid.z;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint rows = meta[0], topK = meta[1], R = meta[2], C = meta[3], origR = meta[4], origC = meta[5], numExperts = meta[6];
        uint nbr = R >> 7, n_bc = C >> 7, r0 = rb * 128u;
        if (row >= rows || slot >= topK || r0 >= R) return;
        uint e = uint(expert_inds[ulong(row) * topK + slot]);
        if (e >= numExperts) {
            if (sg == 0u) {
                device T* dst = out + (ulong(row) * topK + slot) * origR;
                uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
                if (o0 < origR) dst[o0] = static_cast<T>(0.0f);
                if (o1 < origR) dst[o1] = static_cast<T>(0.0f);
                if (o2 < origR) dst[o2] = static_cast<T>(0.0f);
                if (o3 < origR) dst[o3] = static_cast<T>(0.0f);
            }
            return;
        }
        uint r2g = uint(rates[ulong(e) * nbr + rb]);
        uint twg = 4u * r2g;
        float ug = tfq6_unit_f32(r2g);
        auto Wg = gate_words + ulong(e) * (ulong(nbr) * ulong(n_bc) * 64ul * ulong(twg)) + ulong(rb) * (ulong(n_bc) * 64ul * ulong(twg));
        auto Wu = up_words + ulong(e) * (ulong(nbr) * ulong(n_bc) * 64ul * ulong(twg)) + ulong(rb) * (ulong(n_bc) * 64ul * ulong(twg));
        auto scg = gate_scales + (ulong(e) * nbr + rb) * n_bc;
        auto scu = up_scales + (ulong(e) * nbr + rb) * n_bc;
        auto xr = x + ulong(row) * origC;
        threadgroup float sm_x[128], sm_g[128], sm_u[128];
        uint row_in_tile = lane >> 1, col8 = (lane & 1u) * 8u;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg == 0u) {
                uint c0 = bc * 128u;
                uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
                float4 vx = float4(
                    i0 < origC ? float(xr[i0]) : 0.0f, i1 < origC ? float(xr[i1]) : 0.0f,
                    i2 < origC ? float(xr[i2]) : 0.0f, i3 < origC ? float(xr[i3]) : 0.0f
                );
                if (HAS_SU) {
                    auto sup = su + ulong(e) * C;
                    vx *= float4(float(sup[i0]), float(sup[i1]), float(sup[i2]), float(sup[i3]));
                }
                tfq6_fwht128_simd4(vx, ushort(lane));
                sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong blk = ulong(bc) * (64ul * ulong(twg));
            float bg = 0.0f, bu = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                float4 x0 = xp[0], x1 = xp[1];
                char4 wg0, wg1, wu0, wu1;
                tfq6_decode_lane8(Wg + blk + ulong(8u * tc8 + sg) * ulong(twg), r2g, ushort(lane), wg0, wg1);
                bg = tfq6_fma8_exact(wg0, wg1, x0, x1, bg);
                tfq6_decode_lane8(Wu + blk + ulong(8u * tc8 + sg) * ulong(twg), r2g, ushort(lane), wu0, wu1);
                bu = tfq6_fma8_exact(wu0, wu1, x0, x1, bu);
            }
            acc_g = fma(bg, float(scg[bc]) * ug, acc_g);
            acc_u = fma(bu, float(scu[bc]) * ug, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc_g += simd_shuffle_xor(acc_g, 1);
        acc_u += simd_shuffle_xor(acc_u, 1);
        if ((lane & 1u) == 0u) { sm_g[sg * 16u + row_in_tile] = acc_g; sm_u[sg * 16u + row_in_tile] = acc_u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 gv = float4(sm_g[lane], sm_g[lane + 32u], sm_g[lane + 64u], sm_g[lane + 96u]);
            float4 uv = float4(sm_u[lane], sm_u[lane + 32u], sm_u[lane + 64u], sm_u[lane + 96u]);
            tfq6_fwht128_simd4(gv, ushort(lane));
            tfq6_fwht128_simd4(uv, ushort(lane));
            if (HAS_SV) {
                auto svg = gate_sv + ulong(e) * R + r0;
                auto svu = up_sv + ulong(e) * R + r0;
                gv *= float4(float(svg[lane]), float(svg[lane + 32u]), float(svg[lane + 64u]), float(svg[lane + 96u]));
                uv *= float4(float(svu[lane]), float(svu[lane + 32u]), float(svu[lane + 64u]), float(svu[lane + 96u]));
            }
            float4 act = (gv / (1.0f + exp(-gv))) * uv;
            device T* dst = out + (ulong(row) * topK + slot) * origR;
            uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
            if (o0 < origR) dst[o0] = static_cast<T>(act.x);
            if (o1 < origR) dst[o1] = static_cast<T>(act.y);
            if (o2 < origR) dst[o2] = static_cast<T>(act.z);
            if (o3 < origR) dst[o3] = static_cast<T>(act.w);
        }
    """

    static let moeDownSumSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint rows = meta[0], topK = meta[1], R = meta[2], C = meta[3], origR = meta[4], origC = meta[5], numExperts = meta[6];
        uint nbr = R >> 7, n_bc = C >> 7, r0 = rb * 128u;
        if (row >= rows || r0 >= R) return;
        threadgroup float sm_x[128], sm_out[128];
        uint row_in_tile = lane >> 1, col8 = (lane & 1u) * 8u;
        float4 sum_v = float4(0.0f);
        for (uint slot = 0u; slot < topK; ++slot) {
            uint e = uint(expert_inds[ulong(row) * topK + slot]);
            if (e >= numExperts) { continue; }
            float wt = float(router_weights[ulong(row) * topK + slot]);
            uint r2 = uint(rates[ulong(e) * nbr + rb]);
            uint tw = 4u * r2;
            float unit = tfq6_unit_f32(r2);
            auto W_rb = words + ulong(e) * (ulong(nbr) * ulong(n_bc) * 64ul * ulong(tw)) + ulong(rb) * (ulong(n_bc) * 64ul * ulong(tw));
            auto sc_row = scales + (ulong(e) * nbr + rb) * n_bc;
            auto xr = act + (ulong(row) * topK + slot) * origC;
            float acc = 0.0f;
            for (uint bc = 0u; bc < n_bc; ++bc) {
                if (sg == 0u) {
                    uint c0 = bc * 128u;
                    uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
                    float4 vx = float4(
                        i0 < origC ? float(xr[i0]) : 0.0f, i1 < origC ? float(xr[i1]) : 0.0f,
                        i2 < origC ? float(xr[i2]) : 0.0f, i3 < origC ? float(xr[i3]) : 0.0f
                    );
                    if (HAS_SU) {
                        auto sup = su + ulong(e) * C;
                        vx *= float4(float(sup[i0]), float(sup[i1]), float(sup[i2]), float(sup[i3]));
                    }
                    tfq6_fwht128_simd4(vx, ushort(lane));
                    sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ulong blk = ulong(bc) * (64ul * ulong(tw));
                float bacc = 0.0f;
                TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                    char4 w0, w1;
                    tfq6_decode_lane8(W_rb + blk + ulong(8u * tc8 + sg) * ulong(tw), r2, ushort(lane), w0, w1);
                    bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
                }
                acc = fma(bacc, float(sc_row[bc]) * unit, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            acc += simd_shuffle_xor(acc, 1);
            if ((lane & 1u) == 0u) sm_out[sg * 16u + row_in_tile] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
                tfq6_fwht128_simd4(v, ushort(lane));
                if (HAS_SV) {
                    auto svp = sv + ulong(e) * R + r0;
                    v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
                }
                sum_v = fma(v, float4(wt), sum_v);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg == 0u) {
            device T* yr = out + ulong(row) * origR;
            uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
            if (o0 < origR) yr[o0] = static_cast<T>(sum_v.x);
            if (o1 < origR) yr[o1] = static_cast<T>(sum_v.y);
            if (o2 < origR) yr[o2] = static_cast<T>(sum_v.z);
            if (o3 < origR) yr[o3] = static_cast<T>(sum_v.w);
        }
    """

    static let switchLinearSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;
        uint row = threadgroup_position_in_grid.z;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint rows = meta[0], topK = meta[1], R = meta[2], C = meta[3], origR = meta[4], origC = meta[5], xPerSlot = meta[6], numExperts = meta[7];
        uint nbr = R >> 7, n_bc = C >> 7, r0 = rb * 128u;
        if (row >= rows || slot >= topK || r0 >= R) return;
        ulong flatSlot = ulong(row) * topK + slot;
        uint e = uint(expert_inds[flatSlot]);
        if (e >= numExperts) {
            if (sg == 0u) {
                device T* yr = out + flatSlot * origR;
                uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
                if (o0 < origR) yr[o0] = static_cast<T>(0.0f);
                if (o1 < origR) yr[o1] = static_cast<T>(0.0f);
                if (o2 < origR) yr[o2] = static_cast<T>(0.0f);
                if (o3 < origR) yr[o3] = static_cast<T>(0.0f);
            }
            return;
        }
        uint r2 = uint(rates[ulong(e) * nbr + rb]);
        uint tw = 4u * r2;
        float unit = tfq6_unit_f32(r2);
        auto W_rb = words + ulong(e) * (ulong(nbr) * ulong(n_bc) * 64ul * ulong(tw)) + ulong(rb) * (ulong(n_bc) * 64ul * ulong(tw));
        auto sc_row = scales + (ulong(e) * nbr + rb) * n_bc;
        auto xr = x + ulong(xPerSlot != 0u ? flatSlot : row) * origC;
        threadgroup float sm_x[128], sm_out[128];
        uint row_in_tile = lane >> 1, col8 = (lane & 1u) * 8u;
        float acc = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg == 0u) {
                uint c0 = bc * 128u;
                uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
                float4 vx = float4(
                    i0 < origC ? float(xr[i0]) : 0.0f, i1 < origC ? float(xr[i1]) : 0.0f,
                    i2 < origC ? float(xr[i2]) : 0.0f, i3 < origC ? float(xr[i3]) : 0.0f
                );
                if (HAS_SU) {
                    auto sup = su + ulong(e) * C;
                    vx *= float4(float(sup[i0]), float(sup[i1]), float(sup[i2]), float(sup[i3]));
                }
                tfq6_fwht128_simd4(vx, ushort(lane));
                sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong blk = ulong(bc) * (64ul * ulong(tw));
            float bacc = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                char4 w0, w1;
                tfq6_decode_lane8(W_rb + blk + ulong(8u * tc8 + sg) * ulong(tw), r2, ushort(lane), w0, w1);
                bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
            }
            acc = fma(bacc, float(sc_row[bc]) * unit, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc += simd_shuffle_xor(acc, 1);
        if ((lane & 1u) == 0u) sm_out[sg * 16u + row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(v, ushort(lane));
            if (HAS_SV) {
                auto svp = sv + ulong(e) * R + r0;
                v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
            device T* yr = out + flatSlot * origR;
            uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
            if (o0 < origR) yr[o0] = static_cast<T>(v.x);
            if (o1 < origR) yr[o1] = static_cast<T>(v.y);
            if (o2 < origR) yr[o2] = static_cast<T>(v.z);
            if (o3 < origR) yr[o3] = static_cast<T>(v.w);
        }
    """
}
