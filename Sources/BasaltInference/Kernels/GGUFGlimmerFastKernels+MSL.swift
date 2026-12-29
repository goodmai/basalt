import BasaltCore
import Foundation

enum GGUFGlimmerFastMSL {
    static let header: String = {
        let iq4nl = ggmlValuesIQ4NL.map { "\($0).0f" }.joined(separator: ",")
        return """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        constant float gguf_g_iq4nl[16] = {\(iq4nl)};

        template <bool B, typename T1, typename T2> struct gguf_g_if { using type = T2; };
        template <typename T1, typename T2> struct gguf_g_if<true, T1, T2> { using type = T1; };

        inline uint gguf_g_u16(device const uchar* b, ulong o) {
            return uint(b[o]) | (uint(b[o + 1ul]) << 8u);
        }

        inline float gguf_g_h16(device const uchar* b, ulong o) {
            return float(as_type<half>(ushort(gguf_g_u16(b, o))));
        }

        inline uint4 gguf_g_load_u32x4(device const uchar* ptr) {
            if ((reinterpret_cast<ulong>(ptr) & 3ul) == 0ul) {
                return uint4(*(device const packed_uint4*)ptr);
            }
            return uint4(
                as_type<uint>(uchar4(*(device const packed_uchar4*)ptr)),
                as_type<uint>(uchar4(*(device const packed_uchar4*)(ptr + 4ul))),
                as_type<uint>(uchar4(*(device const packed_uchar4*)(ptr + 8ul))),
                as_type<uint>(uchar4(*(device const packed_uchar4*)(ptr + 12ul)))
            );
        }

        inline uint2 gguf_g_load_u32x2(device const uchar* ptr) {
            if ((reinterpret_cast<ulong>(ptr) & 3ul) == 0ul) {
                return uint2(*(device const packed_uint2*)ptr);
            }
            return uint2(
                as_type<uint>(uchar4(*(device const packed_uchar4*)ptr)),
                as_type<uint>(uchar4(*(device const packed_uchar4*)(ptr + 4ul)))
            );
        }

        inline void gguf_g_q4k_scale_min(device const uchar* b, uint g, thread uint& sc, thread uint& mn) {
            if (g < 4u) {
                sc = uint(b[4u + g]) & 63u;
                mn = uint(b[8u + g]) & 63u;
            } else {
                sc = (uint(b[8u + g]) & 15u) | ((uint(b[g]) >> 6u) << 4u);
                mn = (uint(b[8u + g]) >> 4u) | ((uint(b[4u + g]) >> 6u) << 4u);
            }
        }

        template <int Q>
        inline void gguf_g_decode32(device const uchar* b, uint sub, thread float4* wv) {
            (void)sub;
            if (Q == 8) {
                const float d = gguf_g_h16(b, 0ul);
                for (uint j = 0u; j < 8u; ++j) {
                    const packed_char4 q = *(device const packed_char4*)(b + 2ul + ulong(j) * 4ul);
                    wv[j] = d * float4(float(q.x), float(q.y), float(q.z), float(q.w));
                }
            } else if (Q == 2) {
                const float d = gguf_g_h16(b, 0ul);
                for (uint j = 0u; j < 4u; ++j) {
                    const packed_uchar4 raw = *(device const packed_uchar4*)(b + 2ul + ulong(j) * 4ul);
                    wv[j] = d * float4(
                        float(int(raw.x & 15u) - 8),
                        float(int(raw.y & 15u) - 8),
                        float(int(raw.z & 15u) - 8),
                        float(int(raw.w & 15u) - 8)
                    );
                    wv[j + 4u] = d * float4(
                        float(int(raw.x >> 4u) - 8),
                        float(int(raw.y >> 4u) - 8),
                        float(int(raw.z >> 4u) - 8),
                        float(int(raw.w >> 4u) - 8)
                    );
                }
            } else if (Q == 12) {
                uint sc = 0u, mn = 0u;
                gguf_g_q4k_scale_min(b, sub, sc, mn);
                const float dl = gguf_g_h16(b, 0ul) * float(sc);
                const float ml = gguf_g_h16(b, 2ul) * float(mn);
                const ulong q_base = 16ul + ulong(sub >> 1u) * 32ul;
                const uint shift = (sub & 1u) * 4u;
                for (uint j = 0u; j < 8u; ++j) {
                    const packed_uchar4 raw = *(device const packed_uchar4*)(b + q_base + ulong(j) * 4ul);
                    const float4 q = float4(
                        float((uint(raw.x) >> shift) & 15u),
                        float((uint(raw.y) >> shift) & 15u),
                        float((uint(raw.z) >> shift) & 15u),
                        float((uint(raw.w) >> shift) & 15u)
                    );
                    wv[j] = fma(float4(dl), q, float4(-ml));
                }
            } else if (Q == 14) {
                const float d = gguf_g_h16(b, 208ul);
                const uint chunk = sub >> 2u;
                const uint part = sub & 3u;
                const ulong ql_base = ulong(chunk) * 64ul + ulong(part & 1u) * 32ul;
                const ulong qh_base = 128ul + ulong(chunk) * 32ul;
                const ulong sc_base = 192ul + ulong(chunk) * 8ul + ulong(part) * 2ul;
                const uint ql_shift = (part >= 2u) ? 4u : 0u;
                const uint qh_shift = 2u * part;
                const float ds0 = d * float(as_type<char>(b[sc_base]));
                const float ds1 = d * float(as_type<char>(b[sc_base + 1ul]));
                for (uint j = 0u; j < 8u; ++j) {
                    const ulong o = ulong(j) * 4ul;
                    const packed_uchar4 ql = *(device const packed_uchar4*)(b + ql_base + o);
                    const packed_uchar4 qh = *(device const packed_uchar4*)(b + qh_base + o);
                    const float ds = (j < 4u) ? ds0 : ds1;
                    wv[j] = ds * float4(
                        float(int(((uint(ql.x) >> ql_shift) & 15u) | (((uint(qh.x) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.y) >> ql_shift) & 15u) | (((uint(qh.y) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.z) >> ql_shift) & 15u) | (((uint(qh.z) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.w) >> ql_shift) & 15u) | (((uint(qh.w) >> qh_shift) & 3u) << 4u)) - 32)
                    );
                }
            } else if (Q == 23) {
                const uint high = gguf_g_u16(b, 2ul);
                const uint ls = ((uint(b[4ul + ulong(sub >> 1u)]) >> (4u * (sub & 1u))) & 15u)
                              | (((high >> (2u * sub)) & 3u) << 4u);
                const float dl = gguf_g_h16(b, 0ul) * float(int(ls) - 32);
                const uint4 qv = gguf_g_load_u32x4(b + 8ul + ulong(sub) * 16ul);
                for (uint j = 0u; j < 4u; ++j) {
                    const uchar4 raw = as_type<uchar4>(qv[j]);
                    wv[j] = dl * float4(
                        gguf_g_iq4nl[raw.x & 15u],
                        gguf_g_iq4nl[raw.y & 15u],
                        gguf_g_iq4nl[raw.z & 15u],
                        gguf_g_iq4nl[raw.w & 15u]
                    );
                    wv[j + 4u] = dl * float4(
                        gguf_g_iq4nl[raw.x >> 4u],
                        gguf_g_iq4nl[raw.y >> 4u],
                        gguf_g_iq4nl[raw.z >> 4u],
                        gguf_g_iq4nl[raw.w >> 4u]
                    );
                }
            }
        }

        template <int Q>
        inline void gguf_g_decode8(device const uchar* b, uint sub, uint chunk, thread float* y8) {
            (void)sub;
            if (Q == 8) {
                const float d = gguf_g_h16(b, 0ul);
                const ulong o = 2ul + ulong(chunk) * 8ul;
                const packed_char4 q0 = *(device const packed_char4*)(b + o);
                const packed_char4 q1 = *(device const packed_char4*)(b + o + 4ul);
                y8[0] = d * float(q0.x); y8[1] = d * float(q0.y);
                y8[2] = d * float(q0.z); y8[3] = d * float(q0.w);
                y8[4] = d * float(q1.x); y8[5] = d * float(q1.y);
                y8[6] = d * float(q1.z); y8[7] = d * float(q1.w);
            } else if (Q == 2) {
                const float d = gguf_g_h16(b, 0ul);
                const ulong byte_off = 2ul + ulong(chunk & 1u) * 8ul;
                const uint shift = (chunk >= 2u) ? 4u : 0u;
                for (uint q = 0u; q < 8u; ++q) {
                    y8[q] = d * float(int((uint(b[byte_off + ulong(q)]) >> shift) & 15u) - 8);
                }
            } else if (Q == 12) {
                uint sc = 0u, mn = 0u;
                gguf_g_q4k_scale_min(b, sub, sc, mn);
                const float dl = gguf_g_h16(b, 0ul) * float(sc);
                const float ml = gguf_g_h16(b, 2ul) * float(mn);
                const ulong q_base = 16ul + ulong(sub >> 1u) * 32ul + ulong(chunk) * 8ul;
                const uint shift = (sub & 1u) * 4u;
                for (uint q = 0u; q < 8u; ++q) {
                    y8[q] = fma(dl, float((uint(b[q_base + ulong(q)]) >> shift) & 15u), -ml);
                }
            } else if (Q == 14) {
                const float d = gguf_g_h16(b, 208ul);
                const uint blk_half = sub >> 2u;
                const uint part = sub & 3u;
                const ulong ql_base = ulong(blk_half) * 64ul + ulong(part & 1u) * 32ul + ulong(chunk) * 8ul;
                const ulong qh_base = 128ul + ulong(blk_half) * 32ul + ulong(chunk) * 8ul;
                const ulong sc_idx = 192ul + ulong(blk_half) * 8ul + ulong(part) * 2ul + ulong(chunk >> 1u);
                const float ds = d * float(as_type<char>(b[sc_idx]));
                const uint ql_shift = (part >= 2u) ? 4u : 0u;
                const uint qh_shift = 2u * part;
                for (uint q = 0u; q < 8u; ++q) {
                    const uint q4 = (uint(b[ql_base + ulong(q)]) >> ql_shift) & 15u;
                    const uint q2 = (uint(b[qh_base + ulong(q)]) >> qh_shift) & 3u;
                    y8[q] = ds * float(int(q4 | (q2 << 4u)) - 32);
                }
            } else if (Q == 23) {
                const uint high = gguf_g_u16(b, 2ul);
                const uint ls = ((uint(b[4ul + ulong(sub >> 1u)]) >> (4u * (sub & 1u))) & 15u)
                              | (((high >> (2u * sub)) & 3u) << 4u);
                const float dl = gguf_g_h16(b, 0ul) * float(int(ls) - 32);
                const ulong byte_off = 8ul + ulong(sub) * 16ul + ulong(chunk & 1u) * 8ul;
                const uint shift = (chunk >= 2u) ? 4u : 0u;
                for (uint q = 0u; q < 8u; ++q) {
                    y8[q] = dl * gguf_g_iq4nl[(uint(b[byte_off + ulong(q)]) >> shift) & 15u];
                }
            }
        }

        template <int Q>
        inline float gguf_g_dot32(device const uchar* b, uint sub, thread const float4* xr, float x_sum) {
            (void)sub;
            (void)x_sum;
            if (Q == 8) {
                const float d = gguf_g_h16(b, 0ul);
                float s = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const packed_char4 q = *(device const packed_char4*)(b + 2ul + ulong(j) * 4ul);
                    s += dot(float4(float(q.x), float(q.y), float(q.z), float(q.w)), xr[j]);
                }
                return d * s;
            } else if (Q == 2) {
                const float d = gguf_g_h16(b, 0ul);
                float s = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const packed_uchar4 raw = *(device const packed_uchar4*)(b + 2ul + ulong(j) * 4ul);
                    s += dot(float4(float(raw.x & 15u), float(raw.y & 15u), float(raw.z & 15u), float(raw.w & 15u)), xr[j]);
                    s += dot(float4(float(raw.x >> 4u), float(raw.y >> 4u), float(raw.z >> 4u), float(raw.w >> 4u)), xr[j + 4u]);
                }
                return d * fma(-8.0f, x_sum, s);
            } else if (Q == 12) {
                uint sc = 0u, mn = 0u;
                gguf_g_q4k_scale_min(b, sub, sc, mn);
                const float dl = gguf_g_h16(b, 0ul) * float(sc);
                const float ml = gguf_g_h16(b, 2ul) * float(mn);
                const ulong q_base = 16ul + ulong(sub >> 1u) * 32ul;
                const uint shift = (sub & 1u) * 4u;
                float s = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const packed_uchar4 raw = *(device const packed_uchar4*)(b + q_base + ulong(j) * 4ul);
                    const float4 q = float4(
                        float((uint(raw.x) >> shift) & 15u),
                        float((uint(raw.y) >> shift) & 15u),
                        float((uint(raw.z) >> shift) & 15u),
                        float((uint(raw.w) >> shift) & 15u)
                    );
                    s += dot(q, xr[j]);
                }
                return fma(dl, s, -ml * x_sum);
            } else if (Q == 14) {
                const float d = gguf_g_h16(b, 208ul);
                const uint chunk = sub >> 2u;
                const uint part = sub & 3u;
                const ulong ql_base = ulong(chunk) * 64ul + ulong(part & 1u) * 32ul;
                const ulong qh_base = 128ul + ulong(chunk) * 32ul;
                const ulong sc_base = 192ul + ulong(chunk) * 8ul + ulong(part) * 2ul;
                const uint ql_shift = (part >= 2u) ? 4u : 0u;
                const uint qh_shift = 2u * part;
                const float ds0 = d * float(as_type<char>(b[sc_base]));
                const float ds1 = d * float(as_type<char>(b[sc_base + 1ul]));
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const ulong o = ulong(j) * 4ul;
                    const packed_uchar4 ql = *(device const packed_uchar4*)(b + ql_base + o);
                    const packed_uchar4 qh = *(device const packed_uchar4*)(b + qh_base + o);
                    const float4 q = float4(
                        float(int(((uint(ql.x) >> ql_shift) & 15u) | (((uint(qh.x) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.y) >> ql_shift) & 15u) | (((uint(qh.y) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.z) >> ql_shift) & 15u) | (((uint(qh.z) >> qh_shift) & 3u) << 4u)) - 32),
                        float(int(((uint(ql.w) >> ql_shift) & 15u) | (((uint(qh.w) >> qh_shift) & 3u) << 4u)) - 32)
                    );
                    if (j < 4u) { s0 += dot(q, xr[j]); } else { s1 += dot(q, xr[j]); }
                }
                return fma(ds0, s0, ds1 * s1);
            } else if (Q == 23) {
                const uint high = gguf_g_u16(b, 2ul);
                const uint ls = ((uint(b[4ul + ulong(sub >> 1u)]) >> (4u * (sub & 1u))) & 15u)
                              | (((high >> (2u * sub)) & 3u) << 4u);
                const float dl = gguf_g_h16(b, 0ul) * float(int(ls) - 32);
                const uint4 qv = gguf_g_load_u32x4(b + 8ul + ulong(sub) * 16ul);
                float s = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uchar4 raw = as_type<uchar4>(qv[j]);
                    s += dot(float4(gguf_g_iq4nl[raw.x & 15u], gguf_g_iq4nl[raw.y & 15u], gguf_g_iq4nl[raw.z & 15u], gguf_g_iq4nl[raw.w & 15u]), xr[j]);
                    s += dot(float4(gguf_g_iq4nl[raw.x >> 4u], gguf_g_iq4nl[raw.y >> 4u], gguf_g_iq4nl[raw.z >> 4u], gguf_g_iq4nl[raw.w >> 4u]), xr[j + 4u]);
                }
                return dl * s;
            }
            return 0.0f;
        }
        """ + "\n" + q4KHelpers
    }()

    static let fastDecodeSource = """
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const uint gpr = uint(K >> 5ul);
        if (N == 0ul || gpr == 0u) return;
        constexpr uint SUB = uint(BE) / 32u;
        const ulong row_bytes = (K / ulong(BE)) * ulong(BB);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row0 = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * 4ul;
        if (row0 >= N) return;
        device const uchar* r0 = w + row0 * row_bytes;
        device const uchar* r1 = w + metal::min(row0 + 1ul, N - 1ul) * row_bytes;
        device const uchar* r2 = w + metal::min(row0 + 2ul, N - 1ul) * row_bytes;
        device const uchar* r3 = w + metal::min(row0 + 3ul, N - 1ul) * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = lane; g < gpr; g += 32u) {
            const ulong x_base = ulong(g) * 32ul;
            float4 xr[8];
            float x_sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const ulong o = x_base + ulong(j) * 4ul;
                const float4 xv = gguf_g_load_f4(x, o);
                xr[j] = xv;
                x_sum += (xv.x + xv.y) + (xv.z + xv.w);
            }
            const ulong blk_off = ulong(g / SUB) * ulong(BB);
            const uint sub_idx = g % SUB;
            acc0 += gguf_g_dot32<Q>(r0 + blk_off, sub_idx, xr, x_sum);
            acc1 += gguf_g_dot32<Q>(r1 + blk_off, sub_idx, xr, x_sum);
            acc2 += gguf_g_dot32<Q>(r2 + blk_off, sub_idx, xr, x_sum);
            acc3 += gguf_g_dot32<Q>(r3 + blk_off, sub_idx, xr, x_sum);
        }
        const float out0 = simd_sum(acc0);
        const float out1 = simd_sum(acc1);
        const float out2 = simd_sum(acc2);
        const float out3 = simd_sum(acc3);
        if (lane == 0u) {
            out[row0] = static_cast<T>(out0);
            if (row0 + 1ul < N) { out[row0 + 1ul] = static_cast<T>(out1); }
            if (row0 + 2ul < N) { out[row0 + 2ul] = static_cast<T>(out2); }
            if (row0 + 3ul < N) { out[row0 + 3ul] = static_cast<T>(out3); }
        }
        """

    static let verifyGemmSource = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const uint gpr = uint(K >> 5ul);
        if (M == 0ul || M > 16ul || N == 0ul || gpr == 0u) return;
        constexpr uint SUB = uint(BE) / 32u;
        const ulong row_bytes = (K / ulong(BE)) * ulong(BB);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const uint lane_r = lane >> 3u;
        const uint lane_sub = lane & 7u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * 4ul + ulong(lane_r);
        threadgroup float x_sm[16][264];
        static_assert(sizeof(x_sm) <= 32768, "TG > 32KB");
        float acc[16] = {
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        const uint sm_base = lane_sub * 33u;
        for (uint gBase = 0u; gBase < gpr; gBase += 8u) {
            const uint tileG = metal::min(8u, gpr - gBase);
            const uint tileElems = tileG * 32u;
            const uint totalLoad = uint(M) * tileElems;
            const bool fullTile = (tileElems == 256u);
            for (uint idx = tid; idx < totalLoad; idx += 128u) {
                const uint lm = fullTile ? (idx >> 8u) : (idx / tileElems);
                const uint lc = fullTile ? (idx & 255u) : (idx % tileElems);
                const uint sm_c = (lc >> 5u) * 33u + (lc & 31u);
                x_sm[lm][sm_c] = float(x[ulong(lm) * K + ulong(gBase) * 32ul + ulong(lc)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row < N && lane_sub < tileG) {
                const uint g = gBase + lane_sub;
                const ulong blk_off = ulong(g / SUB) * ulong(BB);
                const uint sub_idx = g % SUB;
                float4 wv[8];
                gguf_g_decode32<Q>(w + row * row_bytes + blk_off, sub_idx, wv);
                if (M == 1ul) {
                    float s = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint o = sm_base + 4u * j;
                        s += dot(wv[j], float4(x_sm[0][o], x_sm[0][o + 1u], x_sm[0][o + 2u], x_sm[0][o + 3u]));
                    }
                    acc[0] += s;
                } else {
                    for (uint t = 0u; t < uint(M); ++t) {
                        float s = 0.0f;
                        for (uint j = 0u; j < 8u; ++j) {
                            const uint o = sm_base + 4u * j;
                            s += dot(wv[j], float4(x_sm[t][o], x_sm[t][o + 1u], x_sm[t][o + 2u], x_sm[t][o + 3u]));
                        }
                        acc[t] += s;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t = 0u; t < uint(M); ++t) {
            float sum = acc[t];
            sum += simd_shuffle_xor(sum, ushort(4u));
            sum += simd_shuffle_xor(sum, ushort(2u));
            sum += simd_shuffle_xor(sum, ushort(1u));
            if (lane_sub == 0u && row < N) {
                out[ulong(t) * N + row] = static_cast<T>(sum);
            }
        }
        """

    static let apple9PrefillGemmSource = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const uint gpr = uint(K >> 5ul);
        if (M == 0ul || N == 0ul || gpr == 0u) return;
        constexpr uint SUB = uint(BE) / 32u;
        using MatEl = typename gguf_g_if<HALF_MMA, half, float>::type;
        using MatTile = typename gguf_g_if<HALF_MMA, simdgroup_half8x8, simdgroup_float8x8>::type;
        constexpr uint STRIDE = HALF_MMA ? 40u : 36u;
        const ulong row_bytes = (K / ulong(BE)) * ulong(BB);
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * 32ul;
        const ulong tb = ulong(threadgroup_position_in_grid.y) * 32ul;
        threadgroup MatEl xs[32u * STRIDE];
        threadgroup MatEl ws[32u * STRIDE];
        threadgroup float ys[32u * 32u];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");
        const uint sg_t = (sg >> 1u) * 16u;
        const uint sg_n = (sg & 1u) * 16u;
        simdgroup_float8x8 acc[2][2];
        for (uint ti = 0u; ti < 2u; ++ti) {
            for (uint ni = 0u; ni < 2u; ++ni) {
                acc[ti][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        const uint row_loc = tid >> 2u;
        const uint chunk = tid & 3u;
        const ulong w_row = rb + ulong(row_loc);
        for (uint g = 0u; g < gpr; ++g) {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                const uint t_loc = idx >> 3u;
                const uint c4 = (idx & 7u) * 4u;
                const ulong tg = tb + ulong(t_loc);
                const uint dst = t_loc * STRIDE + c4;
                if (tg < M) {
                    const ulong x_off = tg * K + ulong(g) * 32ul + ulong(c4);
                    for (uint q = 0u; q < 4u; ++q) {
                        const float xv = float(x[x_off + ulong(q)]);
                        xs[dst + q] = HALF_MMA ? MatEl(metal::clamp(xv, -65504.0f, 65504.0f)) : MatEl(xv);
                    }
                } else {
                    for (uint q = 0u; q < 4u; ++q) {
                        xs[dst + q] = MatEl(0.0f);
                    }
                }
            }
            const uint w_dst = row_loc * STRIDE + chunk * 8u;
            if (w_row < N) {
                const ulong blk_off = ulong(g / SUB) * ulong(BB);
                const uint sub_idx = g % SUB;
                float y8[8];
                gguf_g_decode8<Q>(w + w_row * row_bytes + blk_off, sub_idx, chunk, y8);
                for (uint q = 0u; q < 8u; ++q) {
                    ws[w_dst + q] = HALF_MMA ? MatEl(metal::clamp(y8[q], -65504.0f, 65504.0f)) : MatEl(y8[q]);
                }
            } else {
                for (uint q = 0u; q < 8u; ++q) {
                    ws[w_dst + q] = MatEl(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                MatTile a_mat[2];
                MatTile b_mat[2];
                for (uint ti = 0u; ti < 2u; ++ti) {
                    simdgroup_load(a_mat[ti], xs + (sg_t + ti * 8u) * STRIDE + ks, ulong(STRIDE), ulong2(0ul, 0ul), false);
                }
                for (uint ni = 0u; ni < 2u; ++ni) {
                    simdgroup_load(b_mat[ni], ws + (sg_n + ni * 8u) * STRIDE + ks, ulong(STRIDE), ulong2(0ul, 0ul), true);
                }
                for (uint ti = 0u; ti < 2u; ++ti) {
                    for (uint ni = 0u; ni < 2u; ++ni) {
                        simdgroup_multiply_accumulate(acc[ti][ni], a_mat[ti], b_mat[ni], acc[ti][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint ti = 0u; ti < 2u; ++ti) {
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_store(acc[ti][ni], ys + (sg_t + ti * 8u) * 32u + (sg_n + ni * 8u), 32ul, ulong2(0ul, 0ul), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < 1024u; j += 128u) {
            const uint t_loc = j >> 5u;
            const uint n_loc = j & 31u;
            const ulong tg = tb + ulong(t_loc);
            const ulong ng = rb + ulong(n_loc);
            if (tg < M && ng < N) {
                out[tg * N + ng] = static_cast<T>(ys[j]);
            }
        }
        """
}
