import BasaltCore
import Foundation

extension IQMetalShaders {
    static func mmaHeader(for type: GGMLType) -> String {
        "#include <metal_simdgroup_matrix>\n" + header(for: type)
    }

    static func usesPreparedPlanes(_ type: GGMLType) -> Bool {
        switch type {
        case .q2_0, .q2K, .q3K, .q4K, .q5K, .q6K: true
        default: false
        }
    }

    static func symbolSuffixedBody(for type: GGMLType, suffix: String) -> String {
        let raw = constantTable(for: type) + formatFunctions(for: type)
        let symbols = [
            "iq_lut_const", "iq_signs_const", "iq_load_lut",
            "iq_dot32", "iq_unpack32", "iq_prep_dot32",
            "iq_q3k_scale", "iq_q4k_scale_min", "iq_q5k_scale_min",
        ]
        var result = raw
        for sym in symbols {
            result = result.replacingOccurrences(of: sym, with: "\(sym)_\(suffix)")
        }
        return result
    }

    static func preparedMatvecSource(for type: GGMLType) -> String {
        let decls = lutDeclarations(for: type)
        let loadCall = lutLoadCall(for: type)
        let lutArgs = lutExtraArgs(for: type)
        let dotFn = usesPreparedPlanes(type) ? "iq_prep_dot32" : "iq_dot32"
        let sumArg = usesPreparedPlanes(type) ? ", xs0, xs1" : ""
        return """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const uint N = uint(w_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            \(decls)
            \(loadCall)
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint g = lane; g < GPR; g += 32u) {
                float4 xr[8];
                const ulong xBase = ulong(g) * 32ul;
                for (uint j = 0u; j < 8u; ++j) {
                    const ulong o = xBase + ulong(4u * j);
                    xr[j] = float4(float(xp[o]), float(xp[o + 1ul]), float(xp[o + 2ul]), float(xp[o + 3ul]));
                }
                const float xs0 = float(s16[ulong(2u * g)]);
                const float xs1 = float(s16[ulong(2u * g + 1u)]);
                const size_t blkOff = size_t(g / SUB) * size_t(BB);
                const uint sub = g % SUB;
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] += \(dotFn)(w + size_t(min(row0 + r, N - 1u)) * size_t(ROW) + blkOff, sub, xr\(sumArg)\(lutArgs));
                }
            }
            for (uint r = 0u; r < 4u && row0 + r < N; ++r) {
                float s = simd_sum(acc[r]);
                if (lane == 0u) out[size_t(row0 + r)] = static_cast<T>(s);
            }
            """
    }

    static let q8StreamSource = """
        constexpr uint GPR = uint(K) / 32u;
        constexpr uint NR = 2u;
        constexpr uint SG = 4u;
        const uint N = uint(w_shape[HAS_HEADS ? 1 : 0]);
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint head = HAS_HEADS ? threadgroup_position_in_grid.z : 0u;
        const size_t xHeadOff = size_t(head) * size_t(HEAD_X);
        device const uchar* wp = w + size_t(head) * size_t(HEAD_W);
        device T* yp = out + size_t(head) * size_t(HEAD_Y);
        const uint row0 = (threadgroup_position_in_grid.y * SG + sg) * NR;
        const size_t rowBytes = size_t(GPR) * 34ul;
        float acc[NR][M];
        for (uint r = 0u; r < NR; ++r) {
            for (uint t = 0u; t < uint(M); ++t) { acc[r][t] = 0.0f; }
        }
        for (uint u = lane; u < GPR; u += 32u) {
            ushort raw[NR][16];
            float sc[NR];
            for (uint r = 0u; r < NR; ++r) {
                device const uchar* b = wp + size_t(min(row0 + r, N - 1u)) * rowBytes + size_t(u) * 34ul;
                device const packed_ushort4* p = (device const packed_ushort4*)(b + 2u);
                for (uint q = 0u; q < 4u; ++q) {
                    const ushort4 v = p[q];
                    raw[r][4u * q] = v.x; raw[r][4u * q + 1u] = v.y;
                    raw[r][4u * q + 2u] = v.z; raw[r][4u * q + 3u] = v.w;
                }
                sc[r] = iq_h16(b, 0u);
            }
            if (M <= 2) {
                float c[NR][2][4];
                for (uint r = 0u; r < NR; ++r) {
                    for (uint t = 0u; t < uint(M); ++t) { c[r][t][0] = 0.0f; c[r][t][1] = 0.0f; c[r][t][2] = 0.0f; c[r][t][3] = 0.0f; }
                }
                for (uint j = 0u; j < 16u; j += 4u) {
                    float4 xa[2], xb[2];
                    for (uint t = 0u; t < uint(M); ++t) {
                        const ulong xBase = ulong(t) * ulong(K) + ulong(u) * 32ul;
                        const ulong oA = xBase + ulong(j);
                        const ulong oB = xBase + 16ul + ulong(j);
                        xa[t] = float4(float(x[xHeadOff + oA]), float(x[xHeadOff + oA + 1ul]),
                                       float(x[xHeadOff + oA + 2ul]), float(x[xHeadOff + oA + 3ul]));
                        xb[t] = float4(float(x[xHeadOff + oB]), float(x[xHeadOff + oB + 1ul]),
                                       float(x[xHeadOff + oB + 2ul]), float(x[xHeadOff + oB + 3ul]));
                    }
                    for (uint r = 0u; r < NR; ++r) {
                        const ushort l0 = raw[r][j >> 1u], l1 = raw[r][(j >> 1u) + 1u];
                        const ushort h0 = raw[r][8u + (j >> 1u)], h1 = raw[r][9u + (j >> 1u)];
                        const float q0 = float(as_type<char>(uchar(l0 & 255u))), q1 = float(as_type<char>(uchar(l0 >> 8u)));
                        const float q2 = float(as_type<char>(uchar(l1 & 255u))), q3 = float(as_type<char>(uchar(l1 >> 8u)));
                        const float g0 = float(as_type<char>(uchar(h0 & 255u))), g1 = float(as_type<char>(uchar(h0 >> 8u)));
                        const float g2 = float(as_type<char>(uchar(h1 & 255u))), g3 = float(as_type<char>(uchar(h1 >> 8u)));
                        for (uint t = 0u; t < uint(M); ++t) {
                            c[r][t][0] = fma(q0, xa[t].x, c[r][t][0]);
                            c[r][t][1] = fma(q1, xa[t].y, c[r][t][1]);
                            c[r][t][2] = fma(g0, xb[t].x, c[r][t][2]);
                            c[r][t][3] = fma(g1, xb[t].y, c[r][t][3]);
                            c[r][t][0] = fma(q2, xa[t].z, c[r][t][0]);
                            c[r][t][1] = fma(q3, xa[t].w, c[r][t][1]);
                            c[r][t][2] = fma(g2, xb[t].z, c[r][t][2]);
                            c[r][t][3] = fma(g3, xb[t].w, c[r][t][3]);
                        }
                    }
                }
                for (uint r = 0u; r < NR; ++r) {
                    for (uint t = 0u; t < uint(M); ++t) {
                        acc[r][t] += sc[r] * ((c[r][t][0] + c[r][t][1]) + (c[r][t][2] + c[r][t][3]));
                    }
                }
            } else {
                for (uint t = 0u; t < uint(M); ++t) {
                    const ulong xBase = ulong(t) * ulong(K) + ulong(u) * 32ul;
                    float c[NR][4];
                    for (uint r = 0u; r < NR; ++r) { c[r][0] = 0.0f; c[r][1] = 0.0f; c[r][2] = 0.0f; c[r][3] = 0.0f; }
                    for (uint j = 0u; j < 16u; j += 4u) {
                        const ulong oA = xBase + ulong(j), oB = xBase + 16ul + ulong(j);
                        const float4 xa = float4(float(x[xHeadOff + oA]), float(x[xHeadOff + oA + 1ul]),
                                                 float(x[xHeadOff + oA + 2ul]), float(x[xHeadOff + oA + 3ul]));
                        const float4 xb = float4(float(x[xHeadOff + oB]), float(x[xHeadOff + oB + 1ul]),
                                                 float(x[xHeadOff + oB + 2ul]), float(x[xHeadOff + oB + 3ul]));
                        for (uint r = 0u; r < NR; ++r) {
                            const ushort l0 = raw[r][j >> 1u], l1 = raw[r][(j >> 1u) + 1u];
                            const ushort h0 = raw[r][8u + (j >> 1u)], h1 = raw[r][9u + (j >> 1u)];
                            c[r][0] = fma(float(as_type<char>(uchar(l0 & 255u))), xa.x, c[r][0]);
                            c[r][1] = fma(float(as_type<char>(uchar(l0 >> 8u))), xa.y, c[r][1]);
                            c[r][2] = fma(float(as_type<char>(uchar(h0 & 255u))), xb.x, c[r][2]);
                            c[r][3] = fma(float(as_type<char>(uchar(h0 >> 8u))), xb.y, c[r][3]);
                            c[r][0] = fma(float(as_type<char>(uchar(l1 & 255u))), xa.z, c[r][0]);
                            c[r][1] = fma(float(as_type<char>(uchar(l1 >> 8u))), xa.w, c[r][1]);
                            c[r][2] = fma(float(as_type<char>(uchar(h1 & 255u))), xb.z, c[r][2]);
                            c[r][3] = fma(float(as_type<char>(uchar(h1 >> 8u))), xb.w, c[r][3]);
                        }
                    }
                    for (uint r = 0u; r < NR; ++r) {
                        acc[r][t] += sc[r] * ((c[r][0] + c[r][1]) + (c[r][2] + c[r][3]));
                    }
                }
            }
        }
        (void)tid;
        for (uint r = 0u; r < NR && row0 + r < N; ++r) {
            for (uint t = 0u; t < uint(M); ++t) {
                const float v = simd_sum(acc[r][t]);
                if (lane == 0u) { yp[size_t(t) * size_t(N) + size_t(row0 + r)] = static_cast<T>(v); }
            }
        }
        """

    static func gemvPairHeader(gateType: GGMLType, upType: GGMLType) -> String {
        commonHeader
            + symbolSuffixedBody(for: gateType, suffix: "g")
            + symbolSuffixedBody(for: upType, suffix: "u")
    }

    private static func gemvPairAccumLoop(suffix: String, args: String) -> String {
        let tag = suffix.uppercased()
        return """
            for (uint g = lane; g < GPR_\(tag); g += 32u) {
                const size_t blkOff = size_t(g / SUB_\(tag)) * size_t(BB_\(tag));
                const uint sub = g % SUB_\(tag);
                float4 wv[8];
                const float sc = iq_unpack32_\(suffix)(w\(suffix) + size_t(rr) * size_t(ROW_\(tag)) + blkOff, sub, wv\(args));
                for (uint t = 0u; t < uint(M); ++t) {
                    const size_t xOff = size_t(t) * size_t(K) + size_t(g) * 32ul;
                    float s = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        const size_t o = xOff + size_t(4u * j);
                        s += dot(wv[j], float4(float(x[o]), float(x[o + 1ul]), float(x[o + 2ul]), float(x[o + 3ul])));
                    }
                    a\(suffix)[t] += sc * s;
                }
            }
        """
    }

    static func gemvPairSource(gateType: GGMLType, upType: GGMLType) -> String {
        let gDecls = lutDeclarations(for: gateType).replacingOccurrences(of: "lut_tg", with: "lut_tg_g")
        let gLoad = lutLoadCall(for: gateType).replacingOccurrences(of: "lut_tg", with: "lut_tg_g").replacingOccurrences(of: "iq_load_lut", with: "iq_load_lut_g")
        let gArgs = lutExtraArgs(for: gateType).replacingOccurrences(of: "lut_tg", with: "lut_tg_g")
        let uTooBig = usesThreadgroupLUT(gateType) && usesThreadgroupLUT(upType) && (gateType == .iq1S || gateType == .iq1M) && (upType == .iq1S || upType == .iq1M)
        let uDecls = uTooBig ? "" : lutDeclarations(for: upType).replacingOccurrences(of: "lut_tg", with: "lut_tg_u")
        let uLoad = uTooBig ? "" : lutLoadCall(for: upType).replacingOccurrences(of: "lut_tg", with: "lut_tg_u").replacingOccurrences(of: "iq_load_lut", with: "iq_load_lut_u")
        let uArgs = uTooBig ? ", iq_lut_const_u" : lutExtraArgs(for: upType).replacingOccurrences(of: "lut_tg", with: "lut_tg_u")
        let gLoop = gemvPairAccumLoop(suffix: "g", args: gArgs)
        let uLoop = gemvPairAccumLoop(suffix: "u", args: uArgs)
        return """
            constexpr uint GPR_G = uint(K) / 32u, SUB_G = uint(BE_G) / 32u, ROW_G = (uint(K) / uint(BE_G)) * uint(BB_G);
            constexpr uint GPR_U = uint(K) / 32u, SUB_U = uint(BE_U) / 32u, ROW_U = (uint(K) / uint(BE_U)) * uint(BB_U);
            const uint N = uint(wg_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rr = min(row, N - 1u);
            \(gDecls)
            \(uDecls)
            \(gLoad)
            \(uLoad)
            float ag[M], au[M];
            for (uint t = 0u; t < uint(M); ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
            \(gLoop)
            \(uLoop)
            for (uint t = 0u; t < uint(M); ++t) {
                const float gv = simd_sum(ag[t]);
                const float uv = simd_sum(au[t]);
                if (lane == 0u && row < N) {
                    out[size_t(t) * size_t(N) + size_t(row)] = static_cast<T>((gv / (1.0f + exp(-gv))) * uv);
                }
            }
            (void)tid;
            """
    }

    static func gemvCatSource(for type: GGMLType) -> String {
        let decls = lutDeclarations(for: type)
        let loadCall = lutLoadCall(for: type)
        let lutArgs = lutExtraArgs(for: type)
        return """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const uint n1 = uint(w1_shape[0]), n2 = uint(w2_shape[0]), totalN = n1 + n2;
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            \(decls)
            \(loadCall)
            float acc[4][M];
            for (uint r = 0u; r < 4u; ++r) { for (uint t = 0u; t < uint(M); ++t) { acc[r][t] = 0.0f; } }
            for (uint g = lane; g < GPR; g += 32u) {
                const size_t blkOff = size_t(g / SUB) * size_t(BB);
                const uint sub = g % SUB;
                for (uint r = 0u; r < 4u; ++r) {
                    const uint row = min(row0 + r, totalN - 1u);
                    device const uchar* rowPtr = (row < n1) ? (w1 + size_t(row) * size_t(ROW)) : (w2 + size_t(row - n1) * size_t(ROW));
                    float4 wv[8];
                    const float sc = iq_unpack32(rowPtr + blkOff, sub, wv\(lutArgs));
                    for (uint t = 0u; t < uint(M); ++t) {
                        const size_t xOff = size_t(t) * size_t(K) + size_t(g) * 32ul;
                        float s = 0.0f;
                        for (uint j = 0u; j < 8u; ++j) {
                            const size_t o = xOff + size_t(4u * j);
                            s += dot(wv[j], float4(float(x[o]), float(x[o + 1ul]), float(x[o + 2ul]), float(x[o + 3ul])));
                        }
                        acc[r][t] += sc * s;
                    }
                }
            }
            for (uint r = 0u; r < 4u && row0 + r < totalN; ++r) {
                const uint row = row0 + r;
                for (uint t = 0u; t < uint(M); ++t) {
                    const float v = simd_sum(acc[r][t]);
                    if (lane == 0u) {
                        if (row < n1) { y1[size_t(t) * size_t(n1) + size_t(row)] = static_cast<T>(v); }
                        else { y2[size_t(t) * size_t(n2) + size_t(row - n1)] = static_cast<T>(v); }
                    }
                }
            }
            (void)tid;
            """
    }

    static func gemvMMASource(for type: GGMLType) -> String {
        let decls = lutDeclarations(for: type)
        let loadCall = lutLoadCall(for: type)
        let lutArgs = lutExtraArgs(for: type)
        let lutBytes = usesThreadgroupLUT(type) ? "sizeof(lut_tg) + " : ""
        return """
            constexpr uint SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const uint N = uint(w_shape[HAS_HEADS ? 1 : 0]);
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint head = HAS_HEADS ? threadgroup_position_in_grid.z : 0u;
            const size_t xHeadOff = size_t(head) * size_t(HEAD_X);
            device const uchar* wp = w + size_t(head) * size_t(HEAD_W);
            device T* yp = out + size_t(head) * size_t(HEAD_Y);
            const uint row0 = (threadgroup_position_in_grid.y * 2u + sg) * 8u;
            threadgroup float wt[2][8 * 128];
            threadgroup float xt[8 * 128];
            threadgroup float ct[2][64];
            \(decls)
            static_assert(\(lutBytes)sizeof(wt) + sizeof(xt) + sizeof(ct) <= 32768, "TG > 32KB");
            \(loadCall)
            simdgroup_float8x8 mC = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup float* w8 = wt[sg];
            for (uint k0 = 0u; k0 < uint(K); k0 += 128u) {
                for (uint it = tid; it < 1024u; it += 64u) {
                    const uint m = it >> 7u, k_loc = it & 127u;
                    xt[it] = (m < uint(M)) ? float(x[xHeadOff + size_t(m) * size_t(K) + size_t(k0 + k_loc)]) : 0.0f;
                }
                const uint r = lane >> 2u, uu = lane & 3u;
                const uint rr = min(row0 + r, N - 1u);
                const uint g = (k0 >> 5u) + uu;
                float4 wv[8];
                const float sc = iq_unpack32(wp + size_t(rr) * size_t(ROW) + size_t(g / SUB) * size_t(BB), g % SUB, wv\(lutArgs));
                for (uint j = 0u; j < 8u; ++j) {
                    const float4 scaled = wv[j] * sc;
                    const uint dstOff = r * 128u + uu * 32u + 4u * j;
                    w8[dstOff] = scaled.x; w8[dstOff + 1u] = scaled.y; w8[dstOff + 2u] = scaled.z; w8[dstOff + 3u] = scaled.w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k8 = 0u; k8 < 128u; k8 += 8u) {
                    simdgroup_float8x8 mA, mB;
                    simdgroup_load(mA, w8 + k8, 128ul);
                    simdgroup_load(mB, xt + k8, 128ul, ulong2(0ul, 0ul), true);
                    simdgroup_multiply_accumulate(mC, mA, mB, mC);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(mC, ct[sg], 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3u, t = e & 7u;
                if (t < uint(M) && row0 + r < N) {
                    yp[size_t(t) * size_t(N) + size_t(row0 + r)] = static_cast<T>(ct[sg][e]);
                }
            }
            """
    }
}
