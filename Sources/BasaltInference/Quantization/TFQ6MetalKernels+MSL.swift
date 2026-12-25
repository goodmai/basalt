import Foundation

enum TFQ6MetalSource {
    static let header = """
    #define TFQ6_UNROLL _Pragma("clang loop unroll(full)")
    constant uint TFQ6_SEED = 0x9E375A5Au;
    constant uint TFQ6_MASK = 0x0003FFFFu;
    constant uint TFQ6_M0[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu };
    constant uint TFQ6_M1[4] = { 0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u };
    constant uint TFQ6_KS[13] = { 0u, 2u, 4u, 6u, 8u, 6u, 8u, 6u, 8u, 6u, 8u, 6u, 8u };
    constant uint TFQ6_FB[13] = { 0u, 0u, 0u, 0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u };
    constant uint TFQ6_WC[13] = { 0u, 4u, 8u, 12u, 16u, 12u, 16u, 12u, 16u, 12u, 16u, 12u, 16u };
    constant uint TFQ6_AM[13] = { 0u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 2u, 3u, 3u, 3u, 3u };
    constant uint TFQ6_B2[13] = { 0u, 0u, 0u, 0u, 0u, 12u, 10u, 6u, 10u, 10u, 10u, 4u, 4u };
    constant uint TFQ6_BIAS[13] = {
        0u,
        0x62626262u, 0x62626262u, 0x62626262u, 0x62626262u,
        0x5C5C5C5Cu, 0x5D5D5D5Du, 0x59595959u, 0x35353535u,
        0x03030303u, 0x03030303u, 0x08080808u, 0x08080808u
    };
    constant uint TFQ6_UNIT[13] = {
        0u,
        0x3D99999Au, 0x3DC28F5Cu, 0x3DD1EB85u, 0x3DE56042u,
        0x3DC7AE14u, 0x3DD91687u, 0x3DCCCCCDu, 0x3D54FDF4u,
        0x3CFDF3B6u, 0x3CFDF3B6u, 0x3D1374BCu, 0x3D16BB99u
    };

    inline uint tfq6_ror18_7(uint x) {
        return insert_bits(x >> 7u, x, 11u, 7u);
    }

    inline void tfq6_fwht128_simd4(thread float4& v, ushort lane) {
        TFQ6_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
            float4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        float a0 = v.x + v.y, b0 = v.x - v.y;
        float a1 = v.z + v.w, b1 = v.z - v.w;
        v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
    }

    inline float tfq6_unit_f32(uint r2) {
        return as_type<float>(TFQ6_UNIT[r2]);
    }

    inline float tfq6_fma8_exact(char4 w0, char4 w1, float4 x0, float4 x1, float acc) {
        acc = fma(float(w0.x), x0.x, acc);
        acc = fma(float(w0.y), x0.y, acc);
        acc = fma(float(w0.z), x0.z, acc);
        acc = fma(float(w0.w), x0.w, acc);
        acc = fma(float(w1.x), x1.x, acc);
        acc = fma(float(w1.y), x1.y, acc);
        acc = fma(float(w1.z), x1.z, acc);
        acc = fma(float(w1.w), x1.w, acc);
        return acc;
    }

    inline float tfq6_fma8_i8_exact(char4 w0, char4 w1, char4 x0, char4 x1, float acc) {
        acc = fma(float(w0.x), float(x0.x), acc);
        acc = fma(float(w0.y), float(x0.y), acc);
        acc = fma(float(w0.z), float(x0.z), acc);
        acc = fma(float(w0.w), float(x0.w), acc);
        acc = fma(float(w1.x), float(x1.x), acc);
        acc = fma(float(w1.y), float(x1.y), acc);
        acc = fma(float(w1.z), float(x1.z), acc);
        acc = fma(float(w1.w), float(x1.w), acc);
        return acc;
    }

    inline uint tfq6_ih4_swar(uint x, uint ph) {
        uint A = x * TFQ6_M0[ph];
        uint B = tfq6_ror18_7(x) * TFQ6_M1[ph];
        return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
             + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
    }

    template<typename Ptr>
    inline void tfq6_decode_lane8(Ptr w, uint r2, ushort lane, thread char4& w0, thread char4& w1) {
        uint kSc = TFQ6_KS[r2];
        uint fBits = TFQ6_FB[r2];
        uint wC = TFQ6_WC[r2];
        uint aMul = TFQ6_AM[r2];
        uint b2 = TFQ6_B2[r2];
        uint bias = TFQ6_BIAS[r2];
        uint b0 = (32u - 18u + kSc) + (2u * kSc) * uint(lane);
        uint widx = b0 >> 5;
        uint off = b0 & 31u;
        uint t0w = (widx == 0u) ? TFQ6_SEED : w[widx - 1u];
        uint t1w = (widx < wC) ? w[widx] : 0u;
        uint win = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> (64u - 18u - kSc));
        uint x0 = (win >> kSc) & TFQ6_MASK;
        uint x1 = win & TFQ6_MASK;
        uint ph0 = (uint(lane) & 1u) << 1;
        uint u0 = tfq6_ih4_swar(x0, ph0) * aMul;
        uint u1 = tfq6_ih4_swar(x1, ph0 + 1u) * aMul;
        if (fBits == 1u) {
            uint fw = w[wC + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * b2;
            u1 += ((fw >> 1) & 0x01010101u) * b2;
        } else if (fBits == 2u) {
            uint fw = w[wC + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * b2;
            u1 += ((fw >> 2) & 0x03030303u) * b2;
        } else if (fBits == 3u) {
            uint wi = uint(lane) >> 2;
            uint sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[wC + wi] >> sh;
            uint p1 = w[wC + wi + 8u] >> sh;
            uint p2 = w[wC + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += f0 * b2;
            u1 += f1 * b2;
        } else if (fBits == 4u) {
            uint wi = uint(lane);
            uint f0 = w[wC + wi] & 0x0F0F0F0Fu;
            uint f1 = (w[wC + wi] >> 4) & 0x0F0F0F0Fu;
            u0 += f0 * b2;
            u1 += f1 * b2;
        }
        uint pk0 = (u0 + bias) ^ 0x80808080u;
        uint pk1 = (u1 + bias) ^ 0x80808080u;
        w0 = as_type<char4>(pk0);
        w1 = as_type<char4>(pk1);
    }
    """

    static let fwhtXSource = """
        uint bc = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint M = meta[0];
        uint K = meta[1];
        uint origK = meta[2];
        uint hasSU = meta[3];
        if (row >= M || bc * 128u >= K) return;
        uint c0 = bc * 128u;
        auto xr = x + ulong(row) * origK;
        uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        float4 v = float4(
            i0 < origK ? float(xr[i0]) : 0.0f,
            i1 < origK ? float(xr[i1]) : 0.0f,
            i2 < origK ? float(xr[i2]) : 0.0f,
            i3 < origK ? float(xr[i3]) : 0.0f
        );
        if (hasSU != 0u) {
            v *= float4(float(su[i0]), float(su[i1]), float(su[i2]), float(su[i3]));
        }
        tfq6_fwht128_simd4(v, ushort(lane));
        device float* dst = x_rot + ulong(row) * K + c0;
        dst[lane] = v.x; dst[lane + 32u] = v.y; dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;
    """

    static let dequantRowSource = """
        uint bc = threadgroup_position_in_grid.x;
        uint br = threadgroup_position_in_grid.y;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint C = meta[1];
        uint n_bc = C >> 7;
        uint r2 = rb_rates[br];
        uint tw = 4u * r2;
        float s_blk = float(scales[ulong(br) * n_bc + bc]) * tfq6_unit_f32(r2);
        ulong blk_w = ulong(rb_woffs[br]) + ulong(bc) * (64ul * ulong(tw));
        threadgroup float sm_rows[8 * 128];
        uint row_in_tile = lane >> 1;
        uint col8 = (lane & 1u) * 8u;
        for (uint tr8 = 0u; tr8 < 8u; ++tr8) {
            for (uint r_pass = 0u; r_pass < 2u; ++r_pass) {
                uint r_sub = r_pass * 8u + sg;
                TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    char4 w0, w1;
                    tfq6_decode_lane8(words + blk_w + ulong(8u * tc8 + tr8) * ulong(tw), r2, ushort(lane), w0, w1);
                    if (row_in_tile == r_sub) {
                        threadgroup float* p = sm_rows + sg * 128u + tc8 * 16u + col8;
                        p[0] = float(w0.x) * s_blk; p[1] = float(w0.y) * s_blk;
                        p[2] = float(w0.z) * s_blk; p[3] = float(w0.w) * s_blk;
                        p[4] = float(w1.x) * s_blk; p[5] = float(w1.y) * s_blk;
                        p[6] = float(w1.z) * s_blk; p[7] = float(w1.w) * s_blk;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float* rp = sm_rows + sg * 128u;
                float4 v = float4(rp[lane], rp[lane + 32u], rp[lane + 64u], rp[lane + 96u]);
                tfq6_fwht128_simd4(v, ushort(lane));
                device float* dst = tmp + ulong(br * 128u + tr8 * 16u + r_sub) * C + bc * 128u;
                dst[lane] = v.x; dst[lane + 32u] = v.y; dst[lane + 64u] = v.z; dst[lane + 96u] = v.w;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    """

    static let dequantColSource = """
        uint lane = thread_index_in_simdgroup;
        uint br = threadgroup_position_in_grid.x;
        uint c = threadgroup_position_in_grid.y;
        uint C = meta[1];
        uint origR = meta[2];
        uint origC = meta[3];
        if (c >= origC) return;
        uint r0 = br * 128u;
        float4 v = float4(
            tmp[ulong(r0 + lane) * C + c],
            tmp[ulong(r0 + lane + 32u) * C + c],
            tmp[ulong(r0 + lane + 64u) * C + c],
            tmp[ulong(r0 + lane + 96u) * C + c]
        );
        tfq6_fwht128_simd4(v, ushort(lane));
        float cs = has_su_val ? float(su[c]) : 1.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint gr = r0 + lane + k * 32u;
            if (gr < origR) {
                float rs = has_sv_val ? float(sv[gr]) : 1.0f;
                out[ulong(gr) * origC + c] = static_cast<T>(v[k] * rs * cs);
            }
        }
    """

    static let gemvFusedSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint M = meta[0];
        uint R = meta[1];
        uint C = meta[2];
        uint origR = meta[3];
        uint origC = meta[4];
        uint r0 = rb * 128u;
        if (row >= M || r0 >= R) return;
        uint n_bc = C >> 7;
        uint r2 = (FIXED_RATE >= 1u) ? uint(FIXED_RATE) : uint(rb_rates[rb]);
        uint tw = 4u * r2;
        float unit = tfq6_unit_f32(r2);
        auto W_rb = words + rb_woffs[rb];
        auto sc_row = scales + ulong(rb) * n_bc;
        auto x_row = x + ulong(row) * origC;
        threadgroup float sm_x[128];
        threadgroup char sm_xi8[128];
        threadgroup float sm_xsc[1];
        threadgroup float sm_out[128];
        uint row_in_tile = lane >> 1;
        uint col8 = (lane & 1u) * 8u;
        float acc = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg == 0u) {
                uint c0 = bc * 128u;
                uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
                float4 vx = float4(
                    i0 < origC ? float(x_row[i0]) : 0.0f,
                    i1 < origC ? float(x_row[i1]) : 0.0f,
                    i2 < origC ? float(x_row[i2]) : 0.0f,
                    i3 < origC ? float(x_row[i3]) : 0.0f
                );
                if (HAS_SU) {
                    vx *= float4(float(su[i0]), float(su[i1]), float(su[i2]), float(su[i3]));
                }
                tfq6_fwht128_simd4(vx, ushort(lane));
                if (USE_A8) {
                    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
                    float xsc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (amax > 0.0f) ? (1.0f / xsc) : 0.0f;
                    sm_xi8[lane] = char(clamp(rint(vx.x * inv), -127.0f, 127.0f));
                    sm_xi8[lane + 32u] = char(clamp(rint(vx.y * inv), -127.0f, 127.0f));
                    sm_xi8[lane + 64u] = char(clamp(rint(vx.z * inv), -127.0f, 127.0f));
                    sm_xi8[lane + 96u] = char(clamp(rint(vx.w * inv), -127.0f, 127.0f));
                    if (lane == 0u) sm_xsc[0] = xsc;
                } else {
                    sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8(W_rb + blk_w + ulong(8u * tc8 + sg) * ulong(tw), r2, ushort(lane), w0, w1);
                if (USE_A8) {
                    const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_xi8 + tc8 * 16u + col8);
                    bacc = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc);
                } else {
                    const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                    bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
                }
            }
            float wsc = float(sc_row[bc]) * unit;
            acc = fma(bacc, USE_A8 ? (wsc * sm_xsc[0]) : wsc, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc += simd_shuffle_xor(acc, 1);
        if ((lane & 1u) == 0u) sm_out[sg * 16u + row_in_tile] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(v, ushort(lane));
            if (HAS_SV) {
                v *= float4(float(sv[r0 + lane]), float(sv[r0 + lane + 32u]), float(sv[r0 + lane + 64u]), float(sv[r0 + lane + 96u]));
            }
            device T* yr = y + ulong(row) * origR;
            uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
            if (o0 < origR) yr[o0] = static_cast<T>(v.x);
            if (o1 < origR) yr[o1] = static_cast<T>(v.y);
            if (o2 < origR) yr[o2] = static_cast<T>(v.z);
            if (o3 < origR) yr[o3] = static_cast<T>(v.w);
        }
    """

    static let gemmPrefillSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint m0 = threadgroup_position_in_grid.y * 8u;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;
        uint M = meta[0];
        uint R = meta[1];
        uint C = meta[2];
        uint origR = meta[3];
        uint origC = meta[4];
        uint r0 = rb * 128u;
        if (m0 >= M || r0 >= R) return;
        uint nb = min(8u, M - m0);
        uint n_bc = C >> 7;
        uint r2 = (FIXED_RATE >= 1u) ? uint(FIXED_RATE) : uint(rb_rates[rb]);
        uint tw = 4u * r2;
        float unit = tfq6_unit_f32(r2);
        auto W_rb = words + rb_woffs[rb];
        auto sc_row = scales + ulong(rb) * n_bc;
        threadgroup float sm_x[8 * 128];
        threadgroup char sm_xi8[8 * 128];
        threadgroup float sm_xsc[8];
        threadgroup float sm_out[8 * 128];
        uint row_in_tile = lane >> 1;
        uint col8 = (lane & 1u) * 8u;
        float acc[8];
        for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg < nb) {
                uint c0 = bc * 128u;
                auto xr = x + ulong(m0 + sg) * origC;
                uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
                float4 vx = float4(
                    i0 < origC ? float(xr[i0]) : 0.0f,
                    i1 < origC ? float(xr[i1]) : 0.0f,
                    i2 < origC ? float(xr[i2]) : 0.0f,
                    i3 < origC ? float(xr[i3]) : 0.0f
                );
                if (HAS_SU) {
                    vx *= float4(float(su[i0]), float(su[i1]), float(su[i2]), float(su[i3]));
                }
                tfq6_fwht128_simd4(vx, ushort(lane));
                if (USE_A8) {
                    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
                    float xsc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (amax > 0.0f) ? (1.0f / xsc) : 0.0f;
                    threadgroup char* dst = sm_xi8 + sg * 128u;
                    dst[lane] = char(clamp(rint(vx.x * inv), -127.0f, 127.0f));
                    dst[lane + 32u] = char(clamp(rint(vx.y * inv), -127.0f, 127.0f));
                    dst[lane + 64u] = char(clamp(rint(vx.z * inv), -127.0f, 127.0f));
                    dst[lane + 96u] = char(clamp(rint(vx.w * inv), -127.0f, 127.0f));
                    if (lane == 0u) sm_xsc[sg] = xsc;
                } else {
                    threadgroup float* dst = sm_x + sg * 128u;
                    dst[lane] = vx.x; dst[lane + 32u] = vx.y; dst[lane + 64u] = vx.z; dst[lane + 96u] = vx.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc[8];
            for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8(W_rb + blk_w + ulong(8u * tc8 + sg) * ulong(tw), r2, ushort(lane), w0, w1);
                uint xoff = tc8 * 16u + col8;
                for (uint m = 0u; m < nb; ++m) {
                    if (USE_A8) {
                        const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_xi8 + m * 128u + xoff);
                        bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    } else {
                        const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + m * 128u + xoff);
                        bacc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    }
                }
            }
            float wsc = float(sc_row[bc]) * unit;
            for (uint m = 0u; m < nb; ++m) {
                acc[m] = fma(bacc[m], USE_A8 ? (wsc * sm_xsc[m]) : wsc, acc[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        (void)tid;
        for (uint m = 0u; m < nb; ++m) {
            float v = acc[m] + simd_shuffle_xor(acc[m], 1);
            if ((lane & 1u) == 0u) sm_out[m * 128u + sg * 16u + row_in_tile] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < nb) {
            const threadgroup float* ys = sm_out + sg * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq6_fwht128_simd4(v, ushort(lane));
            if (HAS_SV) {
                v *= float4(float(sv[r0 + lane]), float(sv[r0 + lane + 32u]), float(sv[r0 + lane + 64u]), float(sv[r0 + lane + 96u]));
            }
            device T* yr = y + ulong(m0 + sg) * origR;
            uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
            if (o0 < origR) yr[o0] = static_cast<T>(v.x);
            if (o1 < origR) yr[o1] = static_cast<T>(v.y);
            if (o2 < origR) yr[o2] = static_cast<T>(v.z);
            if (o3 < origR) yr[o3] = static_cast<T>(v.w);
        }
    """
}
