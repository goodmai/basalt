import Foundation

enum TFQ6EncoderSource {
    static let fwht2DRowSource = """
        uint bc = threadgroup_position_in_grid.x;
        uint r = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint origR = meta[0], origC = meta[1], R = meta[2], C = meta[3];
        if (r >= R || bc * 128u >= C) return;
        uint c0 = bc * 128u;
        float4 v = float4(0.0f);
        if (r < origR) {
            const device float* row = w + ulong(r) * origC;
            uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            v = float4(
                i0 < origC ? row[i0] : 0.0f,
                i1 < origC ? row[i1] : 0.0f,
                i2 < origC ? row[i2] : 0.0f,
                i3 < origC ? row[i3] : 0.0f
            );
        }
        tfq6_fwht128_simd4(v, ushort(lane));
        device float* dst = tmp + ulong(r) * C + c0;
        dst[lane] = v.x; dst[lane + 32u] = v.y; dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;
    """

    static let fwht2DColSource = """
        uint br = threadgroup_position_in_grid.x;
        uint c = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint R = meta[2], C = meta[3];
        uint r0 = br * 128u;
        if (c >= C || r0 >= R) return;
        float4 v = float4(
            tmp[ulong(r0 + lane) * C + c],
            tmp[ulong(r0 + lane + 32u) * C + c],
            tmp[ulong(r0 + lane + 64u) * C + c],
            tmp[ulong(r0 + lane + 96u) * C + c]
        );
        tfq6_fwht128_simd4(v, ushort(lane));
        w_rot[ulong(r0 + lane) * C + c] = v.x;
        w_rot[ulong(r0 + lane + 32u) * C + c] = v.y;
        w_rot[ulong(r0 + lane + 64u) * C + c] = v.z;
        w_rot[ulong(r0 + lane + 96u) * C + c] = v.w;
    """

    static let encodeTilesSource = """
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tile_idx = threadgroup_position_in_grid.x * 8u + sg;
        uint R = meta[0], C = meta[1], r2 = meta[2];
        uint n_bc = C >> 7;
        uint total_tiles = (R >> 7) * n_bc * 64u;
        if (tile_idx >= total_tiles) return;
        uint blk_idx = tile_idx >> 6;
        uint sub = tile_idx & 63u;
        uint br = blk_idx / n_bc;
        uint bc = blk_idx - br * n_bc;
        uint tc8 = sub >> 3;
        uint tr8 = sub & 7u;
        uint kSc = TFQ6_KS[r2];
        uint fBits = TFQ6_FB[r2];
        uint wC = TFQ6_WC[r2];
        uint wTot = 4u * r2;
        int aMul = int(TFQ6_AM[r2]);
        int bMul = int(TFQ6_B2[r2] >> 1);
        float unit = tfq6_unit_f32(r2);
        float s_blk = float(scales[blk_idx]);
        float inv_su = (s_blk > 0.0f) ? (1.0f / (s_blk * unit)) : 0.0f;
        uint aCnt = 1u << kSc;
        uint symMask = aCnt - 1u;
        uint rBase = br * 128u + tr8 * 16u;
        uint cBase = bc * 128u + tc8 * 16u;
        threadgroup float s_x[8 * 256];
        threadgroup uint s_syms[8 * 64];
        threadgroup uint s_words[8 * 48];
        threadgroup float* tx = s_x + sg * 256u;
        threadgroup uint* ts = s_syms + sg * 64u;
        threadgroup uint* tw = s_words + sg * 48u;
        for (uint i = lane; i < 256u; i += 32u) {
            uint rr = i >> 4;
            uint cc = i & 15u;
            tx[i] = w_rot[ulong(rBase + rr) * C + (cBase + cc)];
        }
        if (lane < 48u) tw[lane] = 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint st = TFQ6_SEED & TFQ6_MASK;
        float nFm1 = float((1u << fBits) - 1u);
        float nFHalf = 0.5f * nFm1;
        float inv2b = (fBits > 0u) ? (0.5f / float(bMul)) : 0.0f;
        int nFm1i = int((1u << fBits) - 1u);
        float sum_xx = 0.0f, sum_xq = 0.0f, sum_qq = 0.0f;
        for (uint t = 0u; t < 64u; ++t) {
            uint base = t * 4u;
            float t0 = tx[base] * inv_su;
            float t1 = tx[base + 1u] * inv_su;
            float t2 = tx[base + 2u] * inv_su;
            float t3 = tx[base + 3u] * inv_su;
            uint ph = t & 3u;
            uint m0 = TFQ6_M0[ph];
            uint m1 = TFQ6_M1[ph];
            float best_err = 1e30f;
            uint best_sym = 0u;
            uint best_f = 0u;
            float4 best_q = float4(0.0f);
            for (uint sym = lane; sym < aCnt; sym += 32u) {
                uint xn = ((st << kSc) | sym) & TFQ6_MASK;
                uint A = xn * m0;
                uint B = tfq6_ror18_7(xn) * m1;
                uint s4 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                        + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
                int c0 = (int(s4 & 0xFFu) - 30) * aMul;
                int c1 = (int((s4 >> 8) & 0xFFu) - 30) * aMul;
                int c2 = (int((s4 >> 16) & 0xFFu) - 30) * aMul;
                int c3 = (int((s4 >> 24) & 0xFFu) - 30) * aMul;
                int q0 = c0, q1 = c1, q2 = c2, q3 = c3;
                uint fp = 0u;
                if (fBits > 0u) {
                    int f0 = int(clamp(rint((t0 - float(c0)) * inv2b + nFHalf), 0.0f, nFm1));
                    int f1 = int(clamp(rint((t1 - float(c1)) * inv2b + nFHalf), 0.0f, nFm1));
                    int f2 = int(clamp(rint((t2 - float(c2)) * inv2b + nFHalf), 0.0f, nFm1));
                    int f3 = int(clamp(rint((t3 - float(c3)) * inv2b + nFHalf), 0.0f, nFm1));
                    q0 = c0 + bMul * (2 * f0 - nFm1i);
                    q1 = c1 + bMul * (2 * f1 - nFm1i);
                    q2 = c2 + bMul * (2 * f2 - nFm1i);
                    q3 = c3 + bMul * (2 * f3 - nFm1i);
                    fp = uint(f0) | (uint(f1) << 8) | (uint(f2) << 16) | (uint(f3) << 24);
                }
                float d0 = t0 - float(q0), d1 = t1 - float(q1), d2 = t2 - float(q2), d3 = t3 - float(q3);
                float err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                if (err < best_err) {
                    best_err = err; best_sym = sym; best_f = fp;
                    best_q = float4(float(q0), float(q1), float(q2), float(q3));
                }
            }
            float min_err = simd_min(best_err);
            uint64_t vote = simd_vote::vote_t(simd_ballot(best_err == min_err));
            uint win_lane = uint(ctz(vote));
            uint chosen_sym = simd_broadcast(best_sym, win_lane) & symMask;
            uint chosen_f = simd_broadcast(best_f, win_lane);
            float4 cq = simd_broadcast(best_q, win_lane) * unit;
            st = ((st << kSc) | chosen_sym) & TFQ6_MASK;
            if (lane == 0u) {
                ts[t] = chosen_f;
                uint bp = t * kSc;
                for (uint bi = 0u; bi < kSc; ++bi) {
                    if (((chosen_sym >> (kSc - 1u - bi)) & 1u) != 0u) {
                        uint pos = bp + bi;
                        tw[pos >> 5] |= (1u << (31u - (pos & 31u)));
                    }
                }
                float x0 = tx[base], x1 = tx[base + 1u], x2 = tx[base + 2u], x3 = tx[base + 3u];
                sum_xx += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                sum_xq += x0 * cq.x + x1 * cq.y + x2 * cq.z + x3 * cq.w;
                sum_qq += cq.x * cq.x + cq.y * cq.y + cq.z * cq.z + cq.w * cq.w;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (fBits == 1u && lane < 8u) {
            uint w = 0u;
            for (uint k = 0u; k < 8u; ++k) w |= ts[lane * 8u + k] << k;
            tw[wC + lane] = w;
        } else if (fBits == 2u && lane < 16u) {
            uint w = 0u;
            for (uint k = 0u; k < 4u; ++k) w |= ts[lane * 4u + k] << (k * 2u);
            tw[wC + lane] = w;
        } else if (fBits == 3u && lane < 24u) {
            uint p = lane >> 3, wi = lane & 7u;
            uint w = 0u;
            for (uint k = 0u; k < 8u; ++k) w |= ((ts[wi * 8u + k] >> p) & 0x01010101u) << k;
            tw[wC + lane] = w;
        } else if (fBits == 4u && lane < 32u) {
            tw[wC + lane] = ts[lane * 2u] | (ts[lane * 2u + 1u] << 4u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device uint* dst = words + ulong(tile_idx) * ulong(wTot);
        for (uint i = lane; i < wTot; i += 32u) dst[i] = tw[i];
        if (lane == 0u) {
            stats[ulong(tile_idx) * 3ul + 0ul] = sum_xx;
            stats[ulong(tile_idx) * 3ul + 1ul] = sum_xq;
            stats[ulong(tile_idx) * 3ul + 2ul] = sum_qq;
        }
    """
}
