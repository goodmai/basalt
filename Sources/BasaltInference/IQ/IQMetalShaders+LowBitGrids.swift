import BasaltCore
import Foundation

extension IQMetalShaders {
    static let iq2SFunctions = """
        inline void iq_load_lut(threadgroup ulong* grid, uint tid) {
            for (uint i = tid; i < 1024u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            uint sc = uint(b[74u + g]), qh = uint(b[66u + g]);
            uint qs4 = iq_u32(b, 2u + g * 4u), signs4 = iq_u32(b, 34u + g * 4u);
            float sLo = 0.0f, sHi = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[((qs4 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u)];
                uint sb = (signs4 >> (8u * l)) & 255u;
                float term = dot(iq_signed4(uint(gv), sb), xr[2u * l]) + dot(iq_signed4(uint(gv >> 32u), sb >> 4u), xr[2u * l + 1u]);
                if (l < 2u) sLo += term; else sHi += term;
            }
            return iq_h16(b, 0u) * 0.25f * ((0.5f + float(sc & 15u)) * sLo + (0.5f + float(sc >> 4u)) * sHi);
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            uint sc = uint(b[74u + g]), qh = uint(b[66u + g]);
            uint qs4 = iq_u32(b, 2u + g * 4u), signs4 = iq_u32(b, 34u + g * 4u);
            float cLo = 0.5f + float(sc & 15u), cHi = 0.5f + float(sc >> 4u);
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[((qs4 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u)];
                uint sb = (signs4 >> (8u * l)) & 255u;
                float c = (l < 2u) ? cLo : cHi;
                wv[2u * l] = c * iq_signed4(uint(gv), sb);
                wv[2u * l + 1u] = c * iq_signed4(uint(gv >> 32u), sb >> 4u);
            }
            return iq_h16(b, 0u) * 0.25f;
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """

    static let iq2XSFunctions = """
        inline void iq_load_lut(threadgroup ulong* grid, uint tid) {
            for (uint i = tid; i < 512u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            uint sc = uint(b[66u + g]);
            ushort4 qs = *(device const packed_ushort4*)(b + 2u + 8u * g);
            float sLo = 0.0f, sHi = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                uint q = uint(qs[l]);
                ulong gv = grid[q & 511u];
                uint sb = iq_sign_byte(q >> 9u);
                float term = dot(iq_signed4(uint(gv), sb), xr[2u * l]) + dot(iq_signed4(uint(gv >> 32u), sb >> 4u), xr[2u * l + 1u]);
                if (l < 2u) sLo += term; else sHi += term;
            }
            return iq_h16(b, 0u) * 0.25f * ((0.5f + float(sc & 15u)) * sLo + (0.5f + float(sc >> 4u)) * sHi);
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            uint sc = uint(b[66u + g]);
            ushort4 qs = *(device const packed_ushort4*)(b + 2u + 8u * g);
            float cLo = 0.5f + float(sc & 15u), cHi = 0.5f + float(sc >> 4u);
            for (uint l = 0u; l < 4u; ++l) {
                uint q = uint(qs[l]);
                ulong gv = grid[q & 511u];
                uint sb = iq_sign_byte(q >> 9u);
                float c = (l < 2u) ? cLo : cHi;
                wv[2u * l] = c * iq_signed4(uint(gv), sb);
                wv[2u * l + 1u] = c * iq_signed4(uint(gv >> 32u), sb >> 4u);
            }
            return iq_h16(b, 0u) * 0.25f;
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """

    static let iq2XXSFunctions = """
        inline void iq_load_lut(threadgroup ulong* grid, uint tid) {
            for (uint i = tid; i < 256u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            ushort4 cs = *(device const packed_ushort4*)(b + 2u + 8u * g);
            uint codes = uint(cs.x) | (uint(cs.y) << 16), scale = uint(cs.z) | (uint(cs.w) << 16);
            float s = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[(codes >> (8u * l)) & 255u];
                uint sb = iq_sign_byte((scale >> (7u * l)) & 127u);
                s += dot(iq_signed4(uint(gv), sb), xr[2u * l]) + dot(iq_signed4(uint(gv >> 32u), sb >> 4u), xr[2u * l + 1u]);
            }
            return iq_h16(b, 0u) * (0.5f + float(scale >> 28u)) * 0.25f * s;
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            ushort4 cs = *(device const packed_ushort4*)(b + 2u + 8u * g);
            uint codes = uint(cs.x) | (uint(cs.y) << 16), scale = uint(cs.z) | (uint(cs.w) << 16);
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[(codes >> (8u * l)) & 255u];
                uint sb = iq_sign_byte((scale >> (7u * l)) & 127u);
                wv[2u * l] = iq_signed4(uint(gv), sb);
                wv[2u * l + 1u] = iq_signed4(uint(gv >> 32u), sb >> 4u);
            }
            return iq_h16(b, 0u) * (0.5f + float(scale >> 28u)) * 0.25f;
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """
}

extension IQMetalShaders {
    static let iq1SFunctions = """
        inline void iq_load_lut(threadgroup ulong* grid, uint tid) {
            for (uint i = tid; i < 2048u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            uint qh = iq_u16(b, 34u + 2u * g), qs4 = iq_u32(b, 2u + g * 4u);
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f, s = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[((qs4 >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8u)];
                s += dot(float4(as_type<char4>(uint(gv))) + delta, xr[2u * l])
                   + dot(float4(as_type<char4>(uint(gv >> 32u))) + delta, xr[2u * l + 1u]);
            }
            return iq_h16(b, 0u) * float(2u * ((qh >> 12u) & 7u) + 1u) * s;
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            uint qh = iq_u16(b, 34u + 2u * g), qs4 = iq_u32(b, 2u + g * 4u);
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            for (uint l = 0u; l < 4u; ++l) {
                ulong gv = grid[((qs4 >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8u)];
                wv[2u * l] = float4(as_type<char4>(uint(gv))) + delta;
                wv[2u * l + 1u] = float4(as_type<char4>(uint(gv >> 32u))) + delta;
            }
            return iq_h16(b, 0u) * float(2u * ((qh >> 12u) & 7u) + 1u);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """

    static let iq1MFunctions = """
        inline void iq_load_lut(threadgroup ulong* grid, uint tid) {
            for (uint i = tid; i < 2048u; i += 64u) grid[i] = iq_lut_const[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        template <typename LutPtr>
        inline float iq_dot32_impl(device const uchar* b, uint g, thread const float4* xr, LutPtr grid) {
            ushort4 sv = *(device const packed_ushort4*)(b + 48u);
            float d = float(as_type<half>(ushort((sv.x >> 12u) | ((sv.y >> 8u) & 0xf0u) | ((sv.z >> 4u) & 0xf00u) | (sv.w & 0xf000u))));
            uint sc = uint(sv[g / 2u]), shift = 6u * (g & 1u);
            float dl0 = d * float(2u * ((sc >> shift) & 7u) + 1u), dl1 = d * float(2u * ((sc >> (shift + 3u)) & 7u) + 1u);
            uint qh = iq_u16(b, 32u + g * 2u), qs4 = iq_u32(b, g * 4u);
            uint qh0 = qh & 255u, qh1 = qh >> 8u;
            ulong g0 = grid[(qs4 & 255u) | ((qh0 << 8u) & 0x700u)], g1 = grid[((qs4 >> 8u) & 255u) | ((qh0 << 4u) & 0x700u)];
            ulong g2 = grid[((qs4 >> 16u) & 255u) | ((qh1 << 8u) & 0x700u)], g3 = grid[(qs4 >> 24u) | ((qh1 << 4u) & 0x700u)];
            float dt0 = (qh0 & 0x08u) ? -0.125f : 0.125f, dt1 = (qh0 & 0x80u) ? -0.125f : 0.125f;
            float dt2 = (qh1 & 0x08u) ? -0.125f : 0.125f, dt3 = (qh1 & 0x80u) ? -0.125f : 0.125f;
            float a = dot(float4(as_type<char4>(uint(g0))) + dt0, xr[0]) + dot(float4(as_type<char4>(uint(g0 >> 32u))) + dt0, xr[1])
                    + dot(float4(as_type<char4>(uint(g1))) + dt1, xr[2]) + dot(float4(as_type<char4>(uint(g1 >> 32u))) + dt1, xr[3]);
            float c = dot(float4(as_type<char4>(uint(g2))) + dt2, xr[4]) + dot(float4(as_type<char4>(uint(g2 >> 32u))) + dt2, xr[5])
                    + dot(float4(as_type<char4>(uint(g3))) + dt3, xr[6]) + dot(float4(as_type<char4>(uint(g3 >> 32u))) + dt3, xr[7]);
            return dl0 * a + dl1 * c;
        }
        template <typename LutPtr>
        inline float iq_unpack32_impl(device const uchar* b, uint g, thread float4* wv, LutPtr grid) {
            ushort4 sv = *(device const packed_ushort4*)(b + 48u);
            float d = float(as_type<half>(ushort((sv.x >> 12u) | ((sv.y >> 8u) & 0xf0u) | ((sv.z >> 4u) & 0xf00u) | (sv.w & 0xf000u))));
            uint sc = uint(sv[g / 2u]), shift = 6u * (g & 1u);
            float c0 = float(2u * ((sc >> shift) & 7u) + 1u), c1 = float(2u * ((sc >> (shift + 3u)) & 7u) + 1u);
            uint qh = iq_u16(b, 32u + g * 2u), qs4 = iq_u32(b, g * 4u);
            uint qh0 = qh & 255u, qh1 = qh >> 8u;
            ulong g0 = grid[(qs4 & 255u) | ((qh0 << 8u) & 0x700u)], g1 = grid[((qs4 >> 8u) & 255u) | ((qh0 << 4u) & 0x700u)];
            ulong g2 = grid[((qs4 >> 16u) & 255u) | ((qh1 << 8u) & 0x700u)], g3 = grid[(qs4 >> 24u) | ((qh1 << 4u) & 0x700u)];
            float dt0 = (qh0 & 0x08u) ? -0.125f : 0.125f, dt1 = (qh0 & 0x80u) ? -0.125f : 0.125f;
            float dt2 = (qh1 & 0x08u) ? -0.125f : 0.125f, dt3 = (qh1 & 0x80u) ? -0.125f : 0.125f;
            wv[0] = c0 * (float4(as_type<char4>(uint(g0))) + dt0);
            wv[1] = c0 * (float4(as_type<char4>(uint(g0 >> 32u))) + dt0);
            wv[2] = c0 * (float4(as_type<char4>(uint(g1))) + dt1);
            wv[3] = c0 * (float4(as_type<char4>(uint(g1 >> 32u))) + dt1);
            wv[4] = c1 * (float4(as_type<char4>(uint(g2))) + dt2);
            wv[5] = c1 * (float4(as_type<char4>(uint(g2 >> 32u))) + dt2);
            wv[6] = c1 * (float4(as_type<char4>(uint(g3))) + dt3);
            wv[7] = c1 * (float4(as_type<char4>(uint(g3 >> 32u))) + dt3);
            return d;
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, constant const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr, threadgroup const ulong* p) {
            return iq_dot32_impl(b, g, xr, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, constant const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv, threadgroup const ulong* p) {
            return iq_unpack32_impl(b, g, wv, p);
        }

        """
}
