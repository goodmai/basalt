import BasaltCore
import Foundation

extension IQMetalShaders {
    static let q2_0Functions = """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            ushort4 p = *(device const packed_ushort4*)(b + 2u + g * 8u);
            float s = 0.0f;
            for (uint k = 0u; k < 4u; ++k) {
                uint w = uint(p[k]);
                float4 lo = float4(float(int(w & 3u) - 1), float(int((w >> 2u) & 3u) - 1),
                                   float(int((w >> 4u) & 3u) - 1), float(int((w >> 6u) & 3u) - 1));
                float4 hi = float4(float(int((w >> 8u) & 3u) - 1), float(int((w >> 10u) & 3u) - 1),
                                   float(int((w >> 12u) & 3u) - 1), float(int((w >> 14u) & 3u) - 1));
                s += dot(lo, xr[2u * k]) + dot(hi, xr[2u * k + 1u]);
            }
            return iq_h16(b, 0u) * s;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            ushort4 p = *(device const packed_ushort4*)(b + 2u + g * 8u);
            for (uint k = 0u; k < 4u; ++k) {
                uint w = uint(p[k]);
                wv[2u * k] = float4(float(int(w & 3u) - 1), float(int((w >> 2u) & 3u) - 1),
                                    float(int((w >> 4u) & 3u) - 1), float(int((w >> 6u) & 3u) - 1));
                wv[2u * k + 1u] = float4(float(int((w >> 8u) & 3u) - 1), float(int((w >> 10u) & 3u) - 1),
                                         float(int((w >> 12u) & 3u) - 1), float(int((w >> 14u) & 3u) - 1));
            }
            return iq_h16(b, 0u);
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            ushort4 p = *(device const packed_ushort4*)(b + 2u + g * 8u);
            float s = 0.0f;
            for (uint k = 0u; k < 4u; ++k) {
                ushort w = p[k];
                float4 lo = float4(float(w & ushort(3u)), float(w & ushort(12u)),
                                   float(w & ushort(48u)), float(w & ushort(192u)));
                float4 hi = float4(float(w & ushort(768u)), float(w & ushort(3072u)),
                                   float(w & ushort(12288u)), float(w & ushort(49152u)));
                s += dot(lo, xp[2u * k]) + dot(hi, xp[2u * k + 1u]);
            }
            return iq_h16(b, 0u) * (s - (xsum0 + xsum1));
        }

        """

    static let q2KFunctions = """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            float d = iq_h16(b, 80u), dmin = iq_h16(b, 82u);
            uint shift = 2u * (g & 3u), qBase = 16u + (g >> 2u) * 32u;
            uint sc0 = uint(b[2u * g]), sc1 = uint(b[2u * g + 1u]);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            float acc = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 q0 = as_type<uchar4>((iq_u32(b, qBase + 4u * j) >> shift) & 0x03030303u);
                uchar4 q1 = as_type<uchar4>((iq_u32(b, qBase + 16u + 4u * j) >> shift) & 0x03030303u);
                acc += dot(dl0 * float4(q0) - ml0, xr[j]);
                acc += dot(dl1 * float4(q1) - ml1, xr[4u + j]);
            }
            return acc;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            float d = iq_h16(b, 80u), dmin = iq_h16(b, 82u);
            uint shift = 2u * (g & 3u), qBase = 16u + (g >> 2u) * 32u;
            uint sc0 = uint(b[2u * g]), sc1 = uint(b[2u * g + 1u]);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 q0 = as_type<uchar4>((iq_u32(b, qBase + 4u * j) >> shift) & 0x03030303u);
                uchar4 q1 = as_type<uchar4>((iq_u32(b, qBase + 16u + 4u * j) >> shift) & 0x03030303u);
                wv[j] = dl0 * float4(q0) - ml0;
                wv[4u + j] = dl1 * float4(q1) - ml1;
            }
            return 1.0f;
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            float d = iq_h16(b, 80u), dmin = iq_h16(b, 82u);
            uint shift = 2u * (g & 3u), qBase = 16u + (g >> 2u) * 32u;
            uint sc0 = uint(b[2u * g]), sc1 = uint(b[2u * g + 1u]);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                ushort a0 = ushort((iq_u16(b, qBase + 4u * j) >> shift) & 0x0303u);
                ushort a1 = ushort((iq_u16(b, qBase + 4u * j + 2u) >> shift) & 0x0303u);
                float4 q0 = float4(float(a0 & 0xFFu), float(a0 & 0xFF00u), float(a1 & 0xFFu), float(a1 & 0xFF00u));
                ushort b0 = ushort((iq_u16(b, qBase + 16u + 4u * j) >> shift) & 0x0303u);
                ushort b1 = ushort((iq_u16(b, qBase + 16u + 4u * j + 2u) >> shift) & 0x0303u);
                float4 q1 = float4(float(b0 & 0xFFu), float(b0 & 0xFF00u), float(b1 & 0xFFu), float(b1 & 0xFF00u));
                s0 += dot(q0, xp[j]);
                s1 += dot(q1, xp[4u + j]);
            }
            return (dl0 * s0 - ml0 * xsum0) + (dl1 * s1 - ml1 * xsum1);
        }

        """

    static let q3KFunctions = """
        inline float iq_q3k_scale(device const uchar* b, uint s) {
            uint sc = ((uint(b[96u + (s & 7u)]) >> (4u * (s >> 3u))) & 15u)
                    | (((uint(b[104u + (s & 3u)]) >> (2u * (s >> 2u))) & 3u) << 4u);
            return float(int(sc) - 32);
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            float d = iq_h16(b, 108u);
            float c0 = iq_q3k_scale(b, 2u * g), c1 = iq_q3k_scale(b, 2u * g + 1u);
            uint shift = 2u * (g & 3u), qBase = 32u + (g >> 2u) * 32u;
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uint ql0 = (iq_u32(b, qBase + 4u * j) >> shift) & 0x03030303u;
                uint qh0 = ((iq_u32(b, 4u * j) >> g) & 0x01010101u) << 2u;
                uint ql1 = (iq_u32(b, qBase + 16u + 4u * j) >> shift) & 0x03030303u;
                uint qh1 = ((iq_u32(b, 16u + 4u * j) >> g) & 0x01010101u) << 2u;
                s0 += dot(float4(as_type<uchar4>(ql0 | qh0)) - 4.0f, xr[j]);
                s1 += dot(float4(as_type<uchar4>(ql1 | qh1)) - 4.0f, xr[4u + j]);
            }
            return d * (c0 * s0 + c1 * s1);
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            float d = iq_h16(b, 108u);
            float c0 = iq_q3k_scale(b, 2u * g), c1 = iq_q3k_scale(b, 2u * g + 1u);
            uint shift = 2u * (g & 3u), qBase = 32u + (g >> 2u) * 32u;
            for (uint j = 0u; j < 4u; ++j) {
                uint ql0 = (iq_u32(b, qBase + 4u * j) >> shift) & 0x03030303u;
                uint qh0 = ((iq_u32(b, 4u * j) >> g) & 0x01010101u) << 2u;
                uint ql1 = (iq_u32(b, qBase + 16u + 4u * j) >> shift) & 0x03030303u;
                uint qh1 = ((iq_u32(b, 16u + 4u * j) >> g) & 0x01010101u) << 2u;
                wv[j] = c0 * (float4(as_type<uchar4>(ql0 | qh0)) - 4.0f);
                wv[4u + j] = c1 * (float4(as_type<uchar4>(ql1 | qh1)) - 4.0f);
            }
            return d;
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            float d = iq_h16(b, 108u);
            float c0 = iq_q3k_scale(b, 2u * g), c1 = iq_q3k_scale(b, 2u * g + 1u);
            uint shift = 2u * (g & 3u), qBase = 32u + (g >> 2u) * 32u;
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                ushort a0 = ushort(((iq_u16(b, qBase + 4u * j) >> shift) & 0x0303u) | (((iq_u16(b, 4u * j) >> g) & 0x0101u) << 2u));
                ushort a1 = ushort(((iq_u16(b, qBase + 4u * j + 2u) >> shift) & 0x0303u) | (((iq_u16(b, 4u * j + 2u) >> g) & 0x0101u) << 2u));
                float4 q0 = float4(float(a0 & 0xFFu), float(a0 & 0xFF00u), float(a1 & 0xFFu), float(a1 & 0xFF00u));
                ushort b0 = ushort(((iq_u16(b, qBase + 16u + 4u * j) >> shift) & 0x0303u) | (((iq_u16(b, 16u + 4u * j) >> g) & 0x0101u) << 2u));
                ushort b1 = ushort(((iq_u16(b, qBase + 16u + 4u * j + 2u) >> shift) & 0x0303u) | (((iq_u16(b, 16u + 4u * j + 2u) >> g) & 0x0101u) << 2u));
                float4 q1 = float4(float(b0 & 0xFFu), float(b0 & 0xFF00u), float(b1 & 0xFFu), float(b1 & 0xFF00u));
                s0 += dot(q0, xp[j]);
                s1 += dot(q1, xp[4u + j]);
            }
            return d * ((c0 * (s0 - 4.0f * xsum0)) + (c1 * (s1 - 4.0f * xsum1)));
        }

        """

    static let q4KFunctions = """
        inline float2 iq_q4k_scale_min(device const uchar* b, uint g) {
            uint sc, mn;
            if (g < 4u) {
                sc = uint(b[4u + g]) & 63u;
                mn = uint(b[8u + g]) & 63u;
            } else {
                sc = (uint(b[8u + g]) & 15u) | ((uint(b[g]) >> 6u) << 4u);
                mn = (uint(b[8u + g]) >> 4u) | ((uint(b[4u + g]) >> 6u) << 4u);
            }
            return float2(iq_h16(b, 0u) * float(sc), iq_h16(b, 2u) * float(mn));
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            float2 sm = iq_q4k_scale_min(b, g);
            uint qBase = 16u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            float dotq = 0.0f, sumx = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uchar4 nib = as_type<uchar4>((iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu);
                dotq += dot(float4(nib), xr[j]);
                sumx += xr[j].x + xr[j].y + xr[j].z + xr[j].w;
            }
            return sm.x * dotq - sm.y * sumx;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            float2 sm = iq_q4k_scale_min(b, g);
            uint qBase = 16u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            for (uint j = 0u; j < 8u; ++j) {
                uchar4 nib = as_type<uchar4>((iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu);
                wv[j] = sm.x * float4(nib) - sm.y;
            }
            return 1.0f;
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            float2 sm = iq_q4k_scale_min(b, g);
            uint qBase = 16u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            float dotq = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint nib = (iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu;
                float4 qv = float4(float(nib & 0xFFu), float(nib & 0xFF00u), float(nib & 0xFF0000u), float(nib & 0xFF000000u));
                dotq += dot(qv, xp[j]);
            }
            return sm.x * dotq - sm.y * (xsum0 + xsum1);
        }

        """

    static let q5KFunctions = """
        inline float2 iq_q5k_scale_min(device const uchar* b, uint g) {
            uint sc, mn;
            if (g < 4u) {
                sc = uint(b[4u + g]) & 63u;
                mn = uint(b[8u + g]) & 63u;
            } else {
                sc = (uint(b[8u + g]) & 15u) | ((uint(b[g]) >> 6u) << 4u);
                mn = (uint(b[8u + g]) >> 4u) | ((uint(b[4u + g]) >> 6u) << 4u);
            }
            return float2(iq_h16(b, 0u) * float(sc), iq_h16(b, 2u) * float(mn));
        }
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            float2 sm = iq_q5k_scale_min(b, g);
            uint qBase = 48u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            float dotq = 0.0f, sumx = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint ql = (iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu;
                uint qh = ((iq_u32(b, 16u + 4u * j) >> g) & 0x01010101u) << 4u;
                uchar4 q5 = as_type<uchar4>(ql | qh);
                dotq += dot(float4(q5), xr[j]);
                sumx += xr[j].x + xr[j].y + xr[j].z + xr[j].w;
            }
            return sm.x * dotq - sm.y * sumx;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            float2 sm = iq_q5k_scale_min(b, g);
            uint qBase = 48u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            for (uint j = 0u; j < 8u; ++j) {
                uint ql = (iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu;
                uint qh = ((iq_u32(b, 16u + 4u * j) >> g) & 0x01010101u) << 4u;
                wv[j] = sm.x * float4(as_type<uchar4>(ql | qh)) - sm.y;
            }
            return 1.0f;
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            float2 sm = iq_q5k_scale_min(b, g);
            uint qBase = 48u + (g >> 1u) * 32u, shift = (g & 1u) * 4u;
            float dotq = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint ql = (iq_u32(b, qBase + 4u * j) >> shift) & 0x0f0f0f0fu;
                uint qh = ((iq_u32(b, 16u + 4u * j) >> g) & 0x01010101u) << 4u;
                uint q5 = ql | qh;
                float4 qv = float4(float(q5 & 0xFFu), float(q5 & 0xFF00u), float(q5 & 0xFF0000u), float(q5 & 0xFF000000u));
                dotq += dot(qv, xp[j]);
            }
            return sm.x * dotq - sm.y * (xsum0 + xsum1);
        }

        """

    static let q6KFunctions = """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            uint chunk = g >> 2u, q = g & 3u;
            uint qlOff = chunk * 64u + ((q & 1u) ? 32u : 0u), qhOff = 128u + chunk * 32u;
            uint qlShift = (q >= 2u) ? 4u : 0u, qhShift = 2u * q;
            float d = iq_h16(b, 208u);
            uint scOff = 192u + chunk * 8u + 2u * q;
            float ds0 = d * float(as_type<char>(b[scOff])), ds1 = d * float(as_type<char>(b[scOff + 1u]));
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uint ql0 = (iq_u32(b, qlOff + 4u * j) >> qlShift) & 0x0f0f0f0fu;
                uint qh0 = ((iq_u32(b, qhOff + 4u * j) >> qhShift) & 0x03030303u) << 4u;
                s0 += dot(float4(as_type<uchar4>(ql0 | qh0)) - 32.0f, xr[j]);
                uint ql1 = (iq_u32(b, qlOff + 16u + 4u * j) >> qlShift) & 0x0f0f0f0fu;
                uint qh1 = ((iq_u32(b, qhOff + 16u + 4u * j) >> qhShift) & 0x03030303u) << 4u;
                s1 += dot(float4(as_type<uchar4>(ql1 | qh1)) - 32.0f, xr[4u + j]);
            }
            return ds0 * s0 + ds1 * s1;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            uint chunk = g >> 2u, q = g & 3u;
            uint qlOff = chunk * 64u + ((q & 1u) ? 32u : 0u), qhOff = 128u + chunk * 32u;
            uint qlShift = (q >= 2u) ? 4u : 0u, qhShift = 2u * q;
            float d = iq_h16(b, 208u);
            uint scOff = 192u + chunk * 8u + 2u * q;
            float ds0 = d * float(as_type<char>(b[scOff])), ds1 = d * float(as_type<char>(b[scOff + 1u]));
            for (uint j = 0u; j < 4u; ++j) {
                uint ql0 = (iq_u32(b, qlOff + 4u * j) >> qlShift) & 0x0f0f0f0fu;
                uint qh0 = ((iq_u32(b, qhOff + 4u * j) >> qhShift) & 0x03030303u) << 4u;
                wv[j] = ds0 * (float4(as_type<uchar4>(ql0 | qh0)) - 32.0f);
                uint ql1 = (iq_u32(b, qlOff + 16u + 4u * j) >> qlShift) & 0x0f0f0f0fu;
                uint qh1 = ((iq_u32(b, qhOff + 16u + 4u * j) >> qhShift) & 0x03030303u) << 4u;
                wv[4u + j] = ds1 * (float4(as_type<uchar4>(ql1 | qh1)) - 32.0f);
            }
            return 1.0f;
        }
        inline float iq_prep_dot32(device const uchar* b, uint g, thread const float4* xp, float xsum0, float xsum1) {
            uint chunk = g >> 2u, q = g & 3u;
            uint qlOff = chunk * 64u + ((q & 1u) ? 32u : 0u), qhOff = 128u + chunk * 32u;
            uint qlShift = (q >= 2u) ? 4u : 0u, qhShift = 2u * q;
            float d = iq_h16(b, 208u);
            uint scOff = 192u + chunk * 8u + 2u * q;
            float ds0 = d * float(as_type<char>(b[scOff])), ds1 = d * float(as_type<char>(b[scOff + 1u]));
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                ushort l0 = ushort((iq_u16(b, qlOff + 4u * j) >> qlShift) & 0x0f0fu) | ushort(((iq_u16(b, qhOff + 4u * j) >> qhShift) & 0x0303u) << 4u);
                ushort l1 = ushort((iq_u16(b, qlOff + 4u * j + 2u) >> qlShift) & 0x0f0fu) | ushort(((iq_u16(b, qhOff + 4u * j + 2u) >> qhShift) & 0x0303u) << 4u);
                s0 += dot(float4(float(l0 & 0xFFu), float(l0 & 0xFF00u), float(l1 & 0xFFu), float(l1 & 0xFF00u)), xp[j]);
                ushort h0 = ushort((iq_u16(b, qlOff + 16u + 4u * j) >> qlShift) & 0x0f0fu) | ushort(((iq_u16(b, qhOff + 16u + 4u * j) >> qhShift) & 0x0303u) << 4u);
                ushort h1 = ushort((iq_u16(b, qlOff + 16u + 4u * j + 2u) >> qlShift) & 0x0f0fu) | ushort(((iq_u16(b, qhOff + 16u + 4u * j + 2u) >> qhShift) & 0x0303u) << 4u);
                s1 += dot(float4(float(h0 & 0xFFu), float(h0 & 0xFF00u), float(h1 & 0xFFu), float(h1 & 0xFF00u)), xp[4u + j]);
            }
            return ds0 * (s0 - 32.0f * xsum0) + ds1 * (s1 - 32.0f * xsum1);
        }

        """

    static let q8_0Functions = """
        inline float iq_dot32(device const uchar* b, uint g, thread const float4* xr) {
            (void)g;
            float s = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const uint o = 2u + 4u * j;
                float4 q = float4(float(as_type<char>(b[o])), float(as_type<char>(b[o + 1u])),
                                  float(as_type<char>(b[o + 2u])), float(as_type<char>(b[o + 3u])));
                s += dot(q, xr[j]);
            }
            return iq_h16(b, 0u) * s;
        }
        inline float iq_unpack32(device const uchar* b, uint g, thread float4* wv) {
            (void)g;
            for (uint j = 0u; j < 8u; ++j) {
                const uint o = 2u + 4u * j;
                wv[j] = float4(float(as_type<char>(b[o])), float(as_type<char>(b[o + 1u])),
                               float(as_type<char>(b[o + 2u])), float(as_type<char>(b[o + 3u])));
            }
            return iq_h16(b, 0u);
        }

        """
}
