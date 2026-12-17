import BasaltCore
import Foundation

extension IQMetalShaders {
    static func usesLUT(_ type: GGMLType) -> Bool {
        switch type {
        case .iq4NL, .iq4XS, .iq3S, .iq3XXS, .iq2S, .iq2XS, .iq2XXS, .iq1S, .iq1M: true
        default: false
        }
    }

    static func lutDeclaration(for type: GGMLType) -> String {
        switch type {
        case .iq4NL, .iq4XS: "threadgroup half2 lut_tg[256];"
        case .iq3S: "threadgroup uint lut_tg[512];"
        case .iq3XXS: "threadgroup uint lut_tg[256];"
        case .iq2S: "threadgroup ulong lut_tg[1024];"
        case .iq2XS: "threadgroup ulong lut_tg[512];"
        case .iq2XXS: "threadgroup ulong lut_tg[256];"
        case .iq1S, .iq1M: "threadgroup ulong lut_tg[2048];"
        default: ""
        }
    }

    static func lutSetupBlock(for type: GGMLType) -> String {
        guard usesLUT(type) else { return "(void)tid;" }
        return """
            #if !USE_CTAB
            \(lutDeclaration(for: type))
            iq_load_lut(lut_tg, tid);
            #define IQ_LUT_PTR lut_tg
            #else
            (void)tid;
            #define IQ_LUT_PTR iq_lut_const
            #endif
            """
    }

    static func lutSetupExtraArgs(for type: GGMLType) -> String {
        usesLUT(type) ? ", IQ_LUT_PTR" : ""
    }

    static func lutCleanup(for type: GGMLType) -> String {
        usesLUT(type) ? "#undef IQ_LUT_PTR" : ""
    }

    static let iq4Helpers = """
        inline void iq_load_lut(threadgroup half2* tab, uint tid) {
            for (uint i = tid; i < 256u; i += 64u) {
                tab[i] = half2(half(iq_lut_const[i & 15u]), half(iq_lut_const[i >> 4u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        inline float iq4_word_dot(uint4 qv, thread const float4* xr, threadgroup const half2* tab) {
            float s = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const uint w = qv[j];
                const half2 p0 = tab[w & 255u];
                const half2 p1 = tab[(w >> 8u) & 255u];
                const half2 p2 = tab[(w >> 16u) & 255u];
                const half2 p3 = tab[w >> 24u];
                s += dot(float4(p0.x, p1.x, p2.x, p3.x), xr[j]);
                s += dot(float4(p0.y, p1.y, p2.y, p3.y), xr[j + 4u]);
            }
            return s;
        }
        inline void iq4_word_unpack(uint4 qv, thread float4* wv, threadgroup const half2* tab) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint w = qv[j];
                const half2 p0 = tab[w & 255u];
                const half2 p1 = tab[(w >> 8u) & 255u];
                const half2 p2 = tab[(w >> 16u) & 255u];
                const half2 p3 = tab[w >> 24u];
                wv[j] = float4(p0.x, p1.x, p2.x, p3.x);
                wv[j + 4u] = float4(p0.y, p1.y, p2.y, p3.y);
            }
        }
        inline float iq4_word_dot_const(uint4 qv, thread const float4* xr, constant const float* lut) {
            float s = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 lo = as_type<uchar4>(qv[j] & 0x0f0f0f0fu), hi = as_type<uchar4>((qv[j] >> 4u) & 0x0f0f0f0fu);
                s += dot(float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]), xr[j]);
                s += dot(float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]), xr[j + 4u]);
            }
            return s;
        }
        inline void iq4_word_unpack_const(uint4 qv, thread float4* wv, constant const float* lut) {
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 lo = as_type<uchar4>(qv[j] & 0x0f0f0f0fu), hi = as_type<uchar4>((qv[j] >> 4u) & 0x0f0f0f0fu);
                wv[j] = float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]);
                wv[j + 4u] = float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]);
            }
        }
        """
}
