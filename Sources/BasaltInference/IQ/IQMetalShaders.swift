import BasaltCore
import Foundation

enum IQMetalShaders {
    static let simdgroups = 2

    static func header(for type: GGMLType) -> String {
        commonHeader + constantTable(for: type) + formatFunctions(for: type)
    }

    private static func table<T: FixedWidthInteger>(_ name: String, _ type: String, _ values: [T], suffix: String = "") -> String {
        let body = values.map { "0x" + String(UInt64(truncatingIfNeeded: $0) & (T.bitWidth == 64 ? .max : (1 << T.bitWidth) - 1), radix: 16) + suffix }
        return "constant \(type) \(name)[\(values.count)] = {\(body.joined(separator: ","))};\n"
    }

    static func constantTable(for type: GGMLType) -> String {
        switch type {
        case .iq4NL, .iq4XS:
            "constant float iq_lut_const[16] = {\(ggmlValuesIQ4NL.map { "\($0).0f" }.joined(separator: ","))};\n"
        case .iq3S:
            table("iq_lut_const", "uint", ggmlIQ3SGrid, suffix: "u")
        case .iq3XXS:
            table("iq_lut_const", "uint", ggmlIQ3XXSGrid, suffix: "u")
        case .iq2S:
            table("iq_lut_const", "ulong", ggmlIQ2SGrid, suffix: "ul")
        case .iq2XS:
            table("iq_lut_const", "ulong", ggmlIQ2XSGrid, suffix: "ul")
        case .iq2XXS:
            table("iq_lut_const", "ulong", ggmlIQ2XXSGrid, suffix: "ul")
        case .iq1S, .iq1M:
            table("iq_lut_const", "ulong", ggmlIQ1SGrid, suffix: "ul")
        default:
            ""
        }
    }

    static func matvecSource(for type: GGMLType) -> String {
        let lutSetup = lutSetupBlock(for: type)
        let lutArgs = lutSetupExtraArgs(for: type)
        let tgCheck = usesLUT(type)
            ? "#if !USE_CTAB\n            static_assert(sizeof(lut_tg) + sizeof(x_tg) <= 32768, \"TG > 32KB\");\n            #else\n            static_assert(sizeof(x_tg) <= 32768, \"TG > 32KB\");\n            #endif"
            : "static_assert(sizeof(x_tg) <= 32768, \"TG > 32KB\");"
        return """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const uint N = uint(w_shape[HAS_HEADS ? 1 : 0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            const uint head = HAS_HEADS ? threadgroup_position_in_grid.z : 0u;
            const size_t xHeadOff = size_t(head) * size_t(HEAD_X);
            device const uchar* wp = w + size_t(head) * size_t(HEAD_W);
            device T* yp = out + size_t(head) * size_t(HEAD_Y);
            threadgroup float4 x_tg[512];
            \(lutSetup)
            \(tgCheck)
            \(matvecTileLoop(type: type, lutArgs: lutArgs))
            """
    }

    private static func matvecTileLoop(type: GGMLType, lutArgs: String) -> String {
        """
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint gBase = 0u; gBase < GPR; gBase += 64u) {
                const uint tileG = min(64u, GPR - gBase);
                const uint vecCount = tileG * 8u;
                const uint xTileBase = gBase * 32u;
                for (uint idx = tid; idx < vecCount; idx += 64u) {
                    const size_t xOff = xHeadOff + size_t(xTileBase + idx * 4u);
                    x_tg[idx] = float4(float(x[xOff]), float(x[xOff + 1ul]), float(x[xOff + 2ul]), float(x[xOff + 3ul]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < tileG) {
                    const uint g0 = gBase + lane;
                    const uint g1 = g0 + 32u;
                    const bool has1 = (lane + 32u) < tileG;
                    float4 xr0[8], xr1[8];
                    for (uint j = 0u; j < 8u; ++j) { xr0[j] = x_tg[lane * 8u + j]; }
                    if (has1) { for (uint j = 0u; j < 8u; ++j) { xr1[j] = x_tg[(lane + 32u) * 8u + j]; } }
                    const size_t blk0 = size_t(g0 / SUB) * size_t(BB);
                    const uint sub0 = g0 % SUB;
                    const size_t blk1 = has1 ? size_t(g1 / SUB) * size_t(BB) : 0ul;
                    const uint sub1 = has1 ? (g1 % SUB) : 0u;
                    for (uint r = 0u; r < 4u; ++r) {
                        device const uchar* rowPtr = wp + size_t(min(row0 + r, N - 1u)) * size_t(ROW);
                        float4 wv0[8], wv1[8];
                        const float sc0 = iq_unpack32(rowPtr + blk0, sub0, wv0\(lutArgs));
                        const float sc1 = has1 ? iq_unpack32(rowPtr + blk1, sub1, wv1\(lutArgs)) : 0.0f;
                        float d0 = 0.0f;
                        for (uint j = 0u; j < 8u; ++j) { d0 += dot(wv0[j], xr0[j]); }
                        acc[r] += sc0 * d0;
                        if (has1) {
                            float d1 = 0.0f;
                            for (uint j = 0u; j < 8u; ++j) { d1 += dot(wv1[j], xr1[j]); }
                            acc[r] += sc1 * d1;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint r = 0u; r < 4u && row0 + r < N; ++r) {
                float s = simd_sum(acc[r]);
                if (lane == 0u) yp[size_t(row0 + r)] = static_cast<T>(s);
            }
            \(lutCleanup(for: type))
            """
    }

    static func smallMSource(for type: GGMLType) -> String {
        let lutSetup = lutSetupBlock(for: type)
        let lutArgs = lutSetupExtraArgs(for: type)
        return """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u;
            const size_t ROW = size_t(w_shape[HAS_HEADS ? 2 : 1]);
            const uint N = uint(w_shape[HAS_HEADS ? 1 : 0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            const uint head = HAS_HEADS ? threadgroup_position_in_grid.z : 0u;
            const size_t xHeadOff = size_t(head) * size_t(HEAD_X);
            device const uchar* wp = w + size_t(head) * size_t(HEAD_W);
            device T* yp = out + size_t(head) * size_t(HEAD_Y);
            \(lutSetup)
            float acc[4][M];
            for (uint r = 0u; r < 4u; ++r)
                for (uint m = 0u; m < uint(M); ++m) acc[r][m] = 0.0f;
            for (uint g = lane; g < GPR; g += 32u) {
                const size_t blkOff = size_t(g / SUB) * size_t(BB);
                const uint sub = g % SUB;
                for (uint r = 0u; r < 4u; ++r) {
                    float4 wv[8];
                    const size_t wOff = size_t(min(row0 + r, N - 1u)) * ROW + blkOff;
                    float scale = iq_unpack32(wp + wOff, sub, wv\(lutArgs));
                    for (uint m = 0u; m < uint(M); ++m) {
                        const size_t xOff = xHeadOff + size_t(m) * size_t(K) + size_t(g) * size_t(32);
                        float s = 0.0f;
                        for (uint j = 0u; j < 8u; ++j) {
                            const size_t xj = xOff + size_t(4u * j);
                            s += dot(wv[j], float4(float(x[xj]), float(x[xj + size_t(1)]), float(x[xj + size_t(2)]), float(x[xj + size_t(3)])));
                        }
                        acc[r][m] += scale * s;
                    }
                }
            }
            for (uint r = 0u; r < 4u && row0 + r < N; ++r) {
                for (uint m = 0u; m < uint(M); ++m) {
                    float sum = simd_sum(acc[r][m]);
                    if (lane == 0u) yp[size_t(m) * size_t(N) + size_t(row0 + r)] = static_cast<T>(sum);
                }
            }
            \(lutCleanup(for: type))
            """
    }

    static let commonHeader = """
        #include <metal_stdlib>
        using namespace metal;
        inline uint iq_u16(device const uchar* b, uint o) { return uint(*(device const ushort*)(b + o)); }
        inline uint iq_u32(device const uchar* b, uint o) {
            ushort2 p = *(device const packed_ushort2*)(b + o);
            return uint(p.x) | (uint(p.y) << 16);
        }
        inline float iq_h16(device const uchar* b, uint o) { return float(*(device const half*)(b + o)); }
        inline uint iq_sign_byte(uint v) { return v | ((popcount(v) & 1u) << 7u); }
        inline float4 iq_signed4(uint g, uint nibble) {
            uint t = ((nibble & 15u) * 0x204081u) & 0x01010101u;
            return float4(as_type<char4>((g ^ (t * 255u)) + t));
        }

        """

    static func usesThreadgroupLUT(_ type: GGMLType) -> Bool {
        switch type {
        case .iq3S, .iq3XXS, .iq2S, .iq2XS, .iq2XXS, .iq1S, .iq1M: true
        default: false
        }
    }

    static func lutDeclarations(for type: GGMLType) -> String {
        switch type {
        case .iq3S: "threadgroup uint lut_tg[512];"
        case .iq3XXS: "threadgroup uint lut_tg[256];"
        case .iq2S: "threadgroup ulong lut_tg[1024];"
        case .iq2XS: "threadgroup ulong lut_tg[512];"
        case .iq2XXS: "threadgroup ulong lut_tg[256];"
        case .iq1S, .iq1M: "threadgroup ulong lut_tg[2048];"
        default: "(void)tid;"
        }
    }

    static func lutLoadCall(for type: GGMLType) -> String {
        usesThreadgroupLUT(type) ? "iq_load_lut(lut_tg, tid);" : ""
    }

    static func lutExtraArgs(for type: GGMLType) -> String {
        usesThreadgroupLUT(type) ? ", lut_tg" : ""
    }
    private static let shaderMap: [GGMLType: String] = [
        .iq4NL: iq4NLFunctions,
        .iq4XS: iq4XSFunctions,
        .iq3S: iq3SFunctions,
        .iq3XXS: iq3XXSFunctions,
        .iq2S: iq2SFunctions,
        .iq2XS: iq2XSFunctions,
        .iq2XXS: iq2XXSFunctions,
        .iq1S: iq1SFunctions,
        .iq1M: iq1MFunctions,
        .q2_0: q2_0Functions,
        .q2K: q2KFunctions,
        .q3K: q3KFunctions,
        .q4K: q4KFunctions,
        .q5K: q5KFunctions,
        .q6K: q6KFunctions,
        .q8_0: q8_0Functions,
    ]

    static func formatFunctions(for type: GGMLType) -> String {
        shaderMap[type] ?? ""
    }
}

extension IQMetalShaders {
    fileprivate static let iq4NLFunctions = iq4Helpers + """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const float* lut) {
            (void)g;
            ushort4 q0 = *(device const packed_ushort4*)(b + 2u), q1 = *(device const packed_ushort4*)(b + 10u);
            uint4 qv = uint4(uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                             uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16));
            return iq_h16(b, 0u) * iq4_word_dot_const(qv, xr, lut);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const half2* tab) {
            (void)g;
            ushort4 q0 = *(device const packed_ushort4*)(b + 2u), q1 = *(device const packed_ushort4*)(b + 10u);
            uint4 qv = uint4(uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                             uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16));
            return iq_h16(b, 0u) * iq4_word_dot(qv, xr, tab);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const float* lut) {
            (void)g;
            ushort4 q0 = *(device const packed_ushort4*)(b + 2u), q1 = *(device const packed_ushort4*)(b + 10u);
            uint4 qv = uint4(uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                             uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16));
            iq4_word_unpack_const(qv, wv, lut);
            return iq_h16(b, 0u);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const half2* tab) {
            (void)g;
            ushort4 q0 = *(device const packed_ushort4*)(b + 2u), q1 = *(device const packed_ushort4*)(b + 10u);
            uint4 qv = uint4(uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                             uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16));
            iq4_word_unpack(qv, wv, tab);
            return iq_h16(b, 0u);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            return iq_dot32(b, g, xr, iq_lut_const);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            return iq_unpack32(b, g, wv, iq_lut_const);
        }

        """

    fileprivate static let iq4XSFunctions = iq4Helpers + """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const float* lut) {
            uint high = iq_u16(b, 2u);
            uint ls = ((uint(b[4u + g / 2u]) >> (4u * (g & 1u))) & 15u) | (((high >> (2u * g)) & 3u) << 4u);
            uint4 qv = *(device const packed_uint4*)(b + 8u + g * 16u);
            return iq_h16(b, 0u) * float(int(ls) - 32) * iq4_word_dot_const(qv, xr, lut);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const half2* tab) {
            uint high = iq_u16(b, 2u);
            uint ls = ((uint(b[4u + g / 2u]) >> (4u * (g & 1u))) & 15u) | (((high >> (2u * g)) & 3u) << 4u);
            uint4 qv = *(device const packed_uint4*)(b + 8u + g * 16u);
            return iq_h16(b, 0u) * float(int(ls) - 32) * iq4_word_dot(qv, xr, tab);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const float* lut) {
            uint high = iq_u16(b, 2u);
            uint ls = ((uint(b[4u + g / 2u]) >> (4u * (g & 1u))) & 15u) | (((high >> (2u * g)) & 3u) << 4u);
            uint4 qv = *(device const packed_uint4*)(b + 8u + g * 16u);
            iq4_word_unpack_const(qv, wv, lut);
            return iq_h16(b, 0u) * float(int(ls) - 32);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const half2* tab) {
            uint high = iq_u16(b, 2u);
            uint ls = ((uint(b[4u + g / 2u]) >> (4u * (g & 1u))) & 15u) | (((high >> (2u * g)) & 3u) << 4u);
            uint4 qv = *(device const packed_uint4*)(b + 8u + g * 16u);
            iq4_word_unpack(qv, wv, tab);
            return iq_h16(b, 0u) * float(int(ls) - 32);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            return iq_dot32(b, g, xr, iq_lut_const);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            return iq_unpack32(b, g, wv, iq_lut_const);
        }

        """
}

extension IQMetalShaders {
    fileprivate static let iq3SFunctions = """
        inline void iq_load_lut(threadgroup uint* grid, uint tid) {
            for (uint i = tid; i < 512u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            uint sc = uint(b[106u + g / 2u]), qh = uint(b[66u + g]), signs4 = iq_u32(b, 74u + g * 4u);
            ushort4 pairs = *(device const packed_ushort4*)(b + 2u + g * 8u);
            float s = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                uint pair = uint(pairs[l]);
                uint first = (pair & 255u) | ((qh << (8u - 2u * l)) & 256u);
                uint second = (pair >> 8u) | ((qh << (7u - 2u * l)) & 256u);
                uint sb = (signs4 >> (8u * l)) & 255u;
                s += dot(iq_signed4(grid[first], sb), xr[2u * l]) + dot(iq_signed4(grid[second], sb >> 4u), xr[2u * l + 1u]);
            }
            return iq_h16(b, 0u) * float(1u + 2u * ((g & 1u) ? (sc >> 4u) : (sc & 15u))) * s;
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            uint sc = uint(b[106u + g / 2u]), qh = uint(b[66u + g]), signs4 = iq_u32(b, 74u + g * 4u);
            ushort4 pairs = *(device const packed_ushort4*)(b + 2u + g * 8u);
            for (uint l = 0u; l < 4u; ++l) {
                uint pair = uint(pairs[l]);
                uint first = (pair & 255u) | ((qh << (8u - 2u * l)) & 256u);
                uint second = (pair >> 8u) | ((qh << (7u - 2u * l)) & 256u);
                uint sb = (signs4 >> (8u * l)) & 255u;
                wv[2u * l] = iq_signed4(grid[first], sb);
                wv[2u * l + 1u] = iq_signed4(grid[second], sb >> 4u);
            }
            return iq_h16(b, 0u) * float(1u + 2u * ((g & 1u) ? (sc >> 4u) : (sc & 15u)));
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const uint* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const uint* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const uint* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const uint* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """

    fileprivate static let iq3XXSFunctions = """
        inline void iq_load_lut(threadgroup uint* grid, uint tid) {
            for (uint i = tid; i < 256u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            uint aux = iq_u32(b, 66u + 4u * g);
            ushort4 pairs = *(device const packed_ushort4*)(b + 2u + g * 8u);
            float s = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                uint pair = uint(pairs[l]);
                uint sb = iq_sign_byte((aux >> (7u * l)) & 127u);
                s += dot(iq_signed4(grid[pair & 255u], sb), xr[2u * l]) + dot(iq_signed4(grid[pair >> 8u], sb >> 4u), xr[2u * l + 1u]);
            }
            return iq_h16(b, 0u) * (0.5f + float(aux >> 28u)) * 0.5f * s;
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            uint aux = iq_u32(b, 66u + 4u * g);
            ushort4 pairs = *(device const packed_ushort4*)(b + 2u + g * 8u);
            for (uint l = 0u; l < 4u; ++l) {
                uint pair = uint(pairs[l]);
                uint sb = iq_sign_byte((aux >> (7u * l)) & 127u);
                wv[2u * l] = iq_signed4(grid[pair & 255u], sb);
                wv[2u * l + 1u] = iq_signed4(grid[pair >> 8u], sb >> 4u);
            }
            return iq_h16(b, 0u) * (0.5f + float(aux >> 28u)) * 0.5f;
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const uint* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const uint* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const uint* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const uint* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """
}
