import Foundation
import MLX

enum TFQ6FastMetalSource {
    static let header = """
    #include <metal_simdgroup_matrix>
    \(TFQ6MetalSource.header)

    struct TFQ6LaneCfg {
        uint widx, widx_cl, lsh, rsh, kA0, kB0, kA1, kB1, fOff, fSh;
        bool rGe32;
    };

    template <uint R2>
    inline TFQ6LaneCfg tfq6_make_lane_cfg(ushort lane) {
        constexpr uint KS_C = (R2 == 1u) ? 2u : ((R2 == 2u) ? 4u : (((R2 & 1u) != 0u) ? 6u : 8u));
        constexpr uint F_BITS = (R2 <= 4u) ? 0u : ((R2 - 3u) >> 1);
        constexpr uint W_C = 2u * KS_C;
        uint b0 = (32u - 18u + KS_C) + (2u * KS_C) * uint(lane);
        uint widx = b0 >> 5;
        uint R = (46u - KS_C) - (b0 & 31u);
        bool rGe32 = (R >= 32u);
        bool odd = (lane & 1u) != 0u;
        TFQ6LaneCfg c;
        c.widx = widx;
        c.widx_cl = min(widx, W_C - 1u);
        c.lsh = 32u - R;
        c.rsh = rGe32 ? (R - 32u) : R;
        c.kA0 = odd ? 0x3C6EF373u : 0x6A09E667u;
        c.kB0 = odd ? 0x1F83D9ABu : 0x510E527Fu;
        c.kA1 = odd ? 0xA54FF53Bu : 0xBB67AE85u;
        c.kB1 = odd ? 0x5BE0CD19u : 0x9B05688Du;
        c.fOff = W_C + ((F_BITS == 2u) ? (uint(lane) >> 1) : ((F_BITS == 4u) ? uint(lane) : (uint(lane) >> 2)));
        c.fSh = (F_BITS == 2u) ? ((uint(lane) & 1u) * 4u) : ((uint(lane) & 3u) * 2u);
        c.rGe32 = rGe32;
        return c;
    }

    template <uint R2>
    inline constexpr float tfq6_bias_sub_f32() {
        return float(128u - ((R2 <= 4u) ? 0x62u : (R2 == 5u) ? 0x5Cu : (R2 == 6u) ? 0x5Du
            : (R2 == 7u) ? 0x59u : (R2 == 8u) ? 0x35u : (R2 <= 10u) ? 0x03u : 0x08u));
    }

    template <uint R2, typename Ptr>
    inline void tfq6_decode_ub(Ptr w, const thread TFQ6LaneCfg& c, thread uchar4& ub0, thread uchar4& ub1) {
        constexpr uint M_NIB = 0x0F0F0F0Fu;
        constexpr uint KS_C = (R2 == 1u) ? 2u : ((R2 == 2u) ? 4u : (((R2 & 1u) != 0u) ? 6u : 8u));
        constexpr uint F_BITS = (R2 <= 4u) ? 0u : ((R2 - 3u) >> 1);
        constexpr uint W_C = 2u * KS_C;
        constexpr uint A_MUL = (R2 == 8u) ? 2u : ((R2 >= 9u) ? 3u : 1u);
        constexpr uint B2_MUL = (R2 == 5u) ? 12u : (R2 == 7u) ? 6u : (R2 >= 11u) ? 4u : (R2 >= 6u) ? 10u : 0u;
        uint t0w = (c.widx == 0u) ? TFQ6_SEED : w[c.widx - 1u];
        uint t1w = (c.widx < W_C) ? w[c.widx_cl] : 0u;
        uint win = c.rGe32 ? (t0w >> c.rsh) : ((t0w << c.lsh) | (t1w >> c.rsh));
        uint x0 = (win >> KS_C) & TFQ6_MASK;
        uint x1 = win & TFQ6_MASK;
        uint A0 = x0 * c.kA0, B0 = tfq6_ror18_7(x0) * c.kB0;
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * c.kA1, B1 = tfq6_ror18_7(x1) * c.kB1;
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
        uint u0 = (A_MUL == 1u) ? s0 : ((A_MUL == 2u) ? (s0 << 1) : (s0 * A_MUL));
        uint u1 = (A_MUL == 1u) ? s1 : ((A_MUL == 2u) ? (s1 << 1) : (s1 * A_MUL));
        if (F_BITS == 1u) {
            uint fw = w[c.fOff] >> c.fSh;
            u0 += (fw & 0x01010101u) * B2_MUL; u1 += ((fw >> 1) & 0x01010101u) * B2_MUL;
        } else if (F_BITS == 2u) {
            uint fw = w[c.fOff] >> c.fSh;
            u0 += (fw & 0x03030303u) * B2_MUL; u1 += ((fw >> 2) & 0x03030303u) * B2_MUL;
        } else if (F_BITS == 3u) {
            uint p0 = w[c.fOff] >> c.fSh, p1 = w[c.fOff + 8u] >> c.fSh, p2 = w[c.fOff + 16u] >> c.fSh;
            u0 += ((p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2)) * B2_MUL;
            u1 += (((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2)) * B2_MUL;
        } else if (F_BITS == 4u) {
            uint fw = w[c.fOff];
            u0 += (fw & 0x0F0F0F0Fu) * B2_MUL; u1 += ((fw >> 4) & 0x0F0F0F0Fu) * B2_MUL;
        }
        ub0 = as_type<uchar4>(u0);
        ub1 = as_type<uchar4>(u1);
    }
    """

    static let fwhtXHalfSource = """
        uint bc = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint M = meta[0], K = meta[1], origK = meta[2], hasSU = meta[3];
        if (row >= M || bc * 128u >= K) return;
        uint c0 = bc * 128u;
        auto xr = x + ulong(row) * origK;
        uint i0 = c0 + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        float4 v = float4(
            i0 < origK ? float(xr[i0]) : 0.0f, i1 < origK ? float(xr[i1]) : 0.0f,
            i2 < origK ? float(xr[i2]) : 0.0f, i3 < origK ? float(xr[i3]) : 0.0f
        );
        if (hasSU != 0u) {
            v *= float4(float(su[i0]), float(su[i1]), float(su[i2]), float(su[i3]));
        }
        tfq6_fwht128_simd4(v, ushort(lane));
        device half* dst = x_rot + ulong(row) * K + c0;
        dst[lane] = half(v.x); dst[lane + 32u] = half(v.y); dst[lane + 64u] = half(v.z); dst[lane + 96u] = half(v.w);
    """

    static let gemvFastSplitKSource = """
        constexpr uint R2 = uint(FIXED_RATE);
        constexpr uint tw = 4u * R2;
        constexpr float biasF = tfq6_bias_sub_f32<R2>();
        uint tr = threadgroup_position_in_grid.x;
        uint sk = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint R = meta[0], C = meta[1], splitK = meta[2];
        uint rb = tr >> 3, tr8 = tr & 7u;
        uint n_bc = C >> 7;
        uint bc_per = (n_bc + splitK - 1u) / splitK;
        uint bc0 = sk * bc_per, bc1 = min(n_bc, bc0 + bc_per);
        if (rb * 128u >= R) return;
        uint row_in_tile = lane >> 1;
        if (bc0 >= bc1) {
            if ((lane & 1u) == 0u) part[ulong(sk) * R + tr * 16u + row_in_tile] = 0.0f;
            return;
        }
        float unit = tfq6_unit_f32(R2);
        auto W_rb = words + ulong(rb) * n_bc * (64ul * ulong(tw)) + ulong(tr8) * ulong(tw);
        auto sc_row = scales + ulong(rb) * n_bc;
        TFQ6LaneCfg c = tfq6_make_lane_cfg<R2>(ushort(lane));
        uint col2 = (lane & 1u) << 1;
        float acc = 0.0f;
        for (uint bc = bc0; bc < bc1; ++bc) {
            auto wp = W_rb + ulong(bc) * (64ul * ulong(tw));
            auto xb = reinterpret_cast<const device half4*>(x_rot) + (bc * 32u) + col2;
            float4 bacc = float4(0.0f), xsum = float4(0.0f);
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uchar4 ub0, ub1;
                tfq6_decode_ub<R2>(wp + ulong(8u * tc8) * ulong(tw), c, ub0, ub1);
                float4 xv0 = float4(xb[tc8 * 4u]), xv1 = float4(xb[tc8 * 4u + 1u]);
                bacc = fma(float4(ub0), xv0, bacc);
                bacc = fma(float4(ub1), xv1, bacc);
                xsum += xv0 + xv1;
            }
            float bs = (bacc.x + bacc.y) + (bacc.z + bacc.w);
            float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
            acc = fma(bs - biasF * xs, float(sc_row[bc]) * unit, acc);
        }
        acc += simd_shuffle_xor(acc, 1);
        if ((lane & 1u) == 0u) part[ulong(sk) * R + tr * 16u + row_in_tile] = acc;
    """

    static let gemvReduceFwhtSource = """
        uint rb = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint R = meta[0], origR = meta[1], splitK = meta[2];
        uint r0 = rb * 128u;
        if (r0 >= R) return;
        float4 v = float4(0.0f);
        for (uint sk = 0u; sk < splitK; ++sk) {
            auto p = part + ulong(sk) * R + r0;
            v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
        }
        tfq6_fwht128_simd4(v, ushort(lane));
        if (HAS_SV) {
            v *= float4(float(sv[r0 + lane]), float(sv[r0 + lane + 32u]), float(sv[r0 + lane + 64u]), float(sv[r0 + lane + 96u]));
        }
        uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
        if (o0 < origR) y[o0] = static_cast<T>(v.x);
        if (o1 < origR) y[o1] = static_cast<T>(v.y);
        if (o2 < origR) y[o2] = static_cast<T>(v.z);
        if (o3 < origR) y[o3] = static_cast<T>(v.w);
    """

    static let gemmSgmmaPrefillSource = """
        constexpr uint R2 = uint(FIXED_RATE);
        constexpr uint tw = 4u * R2;
        constexpr float biasF = tfq6_bias_sub_f32<R2>();
        uint rb = threadgroup_position_in_grid.x;
        uint m0 = threadgroup_position_in_grid.y * 64u;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint M = meta[0], R = meta[1], C = meta[2], origR = meta[3];
        if (m0 >= M || rb * 128u >= R) return;
        uint nb = min(64u, M - m0);
        uint n_bc = C >> 7;
        float unit = tfq6_unit_f32(R2);
        auto W_rb = words + ulong(rb) * n_bc * (64ul * ulong(tw));
        auto sc_row = scales + ulong(rb) * n_bc;
        TFQ6LaneCfg c = tfq6_make_lane_cfg<R2>(ushort(lane));
        uint row_in_tile = lane >> 1, col8 = (lane & 1u) * 8u;
        threadgroup half sm_x[64 * 16];
        threadgroup half sm_w[8 * 16 * 16];
        simdgroup_float8x8 acc[8][2];
        TFQ6_UNROLL for (uint mi = 0u; mi < 8u; ++mi)
            TFQ6_UNROLL for (uint ni = 0u; ni < 2u; ++ni)
                acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint bc = 0u; bc < n_bc; ++bc) {
            float wsc = float(sc_row[bc]) * unit;
            ulong blk = ulong(bc) * (64ul * ulong(tw));
            simdgroup_float8x8 bacc[8][2];
            TFQ6_UNROLL for (uint mi = 0u; mi < 8u; ++mi)
                TFQ6_UNROLL for (uint ni = 0u; ni < 2u; ++ni)
                    bacc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                uint xr = tid >> 2, xc = (tid & 3u) << 2;
                *reinterpret_cast<threadgroup half4*>(sm_x + xr * 16u + xc) =
                    (xr < nb) ? *reinterpret_cast<const device half4*>(x_rot + ulong(m0 + xr) * C + bc * 128u + tc8 * 16u + xc) : half4(0);
                uchar4 ub0, ub1;
                tfq6_decode_ub<R2>(W_rb + blk + ulong(8u * tc8 + sg) * ulong(tw), c, ub0, ub1);
                threadgroup half* wp = sm_w + sg * 256u + row_in_tile * 16u + col8;
                wp[0] = half(float(ub0.x) - biasF); wp[1] = half(float(ub0.y) - biasF);
                wp[2] = half(float(ub0.z) - biasF); wp[3] = half(float(ub0.w) - biasF);
                wp[4] = half(float(ub1.x) - biasF); wp[5] = half(float(ub1.y) - biasF);
                wp[6] = half(float(ub1.z) - biasF); wp[7] = half(float(ub1.w) - biasF);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const threadgroup half* my_w = sm_w + sg * 256u;
                TFQ6_UNROLL for (uint ki = 0u; ki < 2u; ++ki) {
                    simdgroup_half8x8 fragB0, fragB1;
                    simdgroup_load(fragB0, my_w + ki * 8u, 16, ulong2(0, 0), true);
                    simdgroup_load(fragB1, my_w + 128u + ki * 8u, 16, ulong2(0, 0), true);
                    TFQ6_UNROLL for (uint mi = 0u; mi < 8u; ++mi) {
                        simdgroup_half8x8 fragA;
                        simdgroup_load(fragA, sm_x + (mi * 8u) * 16u + ki * 8u, 16);
                        simdgroup_multiply_accumulate(bacc[mi][0], fragA, fragB0, bacc[mi][0]);
                        simdgroup_multiply_accumulate(bacc[mi][1], fragA, fragB1, bacc[mi][1]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            TFQ6_UNROLL for (uint mi = 0u; mi < 8u; ++mi)
                TFQ6_UNROLL for (uint ni = 0u; ni < 2u; ++ni)
                    acc[mi][ni].thread_elements() += bacc[mi][ni].thread_elements() * wsc;
        }
        threadgroup float sm_out[32 * 128];
        uint r0 = rb * 128u;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint mb = half_i * 32u;
            if (mb >= nb) break;
            TFQ6_UNROLL for (uint mi = 0u; mi < 4u; ++mi) {
                simdgroup_store(acc[half_i * 4u + mi][0], sm_out + (mi * 8u) * 128u + sg * 16u, 128);
                simdgroup_store(acc[half_i * 4u + mi][1], sm_out + (mi * 8u) * 128u + sg * 16u + 8u, 128);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pr = min(32u, nb - mb);
            for (uint mr = sg; mr < pr; mr += 8u) {
                const threadgroup float* ys = sm_out + mr * 128u;
                float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq6_fwht128_simd4(v, ushort(lane));
                if (HAS_SV) {
                    v *= float4(float(sv[r0 + lane]), float(sv[r0 + lane + 32u]), float(sv[r0 + lane + 64u]), float(sv[r0 + lane + 96u]));
                }
                device T* yr = y + ulong(m0 + mb + mr) * origR;
                uint o0 = r0 + lane, o1 = o0 + 32u, o2 = o0 + 64u, o3 = o0 + 96u;
                if (o0 < origR) yr[o0] = static_cast<T>(v.x);
                if (o1 < origR) yr[o1] = static_cast<T>(v.y);
                if (o2 < origR) yr[o2] = static_cast<T>(v.z);
                if (o3 < origR) yr[o3] = static_cast<T>(v.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
}

extension TFQ6MetalKernels {
    static func fwhtXHalf(_ xClean: MLXArray, suArr: MLXArray, params: TFQ6LayerParams) -> MLXArray {
        let tokens = xClean.dim(0)
        let meta = MLXArray([UInt32(tokens), UInt32(params.cols), UInt32(params.origCols), UInt32(params.hasSU ? 1 : 0)])
        return tfq6FwhtXHalfKernel(
            [xClean, suArr, meta],
            template: [("T", xClean.dtype)],
            grid: ((params.cols / 128) * 32, tokens, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[tokens, params.cols]],
            outputDTypes: [.float16]
        )[0]
    }

    static func fastDecodeMatmul(
        _ xClean: MLXArray, buffers: TFQ6DenseBuffers, suArr: MLXArray, svArr: MLXArray, outType: DType
    ) -> MLXArray {
        let p = buffers.params
        let nbc = p.cols / 128
        let splitK = min(8, max(1, nbc / 16))
        let xRot = fwhtXHalf(xClean, suArr: suArr, params: p)
        let partMeta = MLXArray([UInt32(p.rows), UInt32(p.cols), UInt32(splitK)])
        let part = tfq6GemvFastSplitKKernel(
            [xRot, contiguous(buffers.words.asType(.uint32)), contiguous(buffers.scales.asType(.float16)), partMeta],
            template: [("FIXED_RATE", p.fixedRateX2)],
            grid: ((p.rows / 128) * 8 * 32, splitK, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[splitK, p.rows]],
            outputDTypes: [.float32]
        )[0]
        let redMeta = MLXArray([UInt32(p.rows), UInt32(p.origRows), UInt32(splitK)])
        return tfq6GemvReduceFwhtKernel(
            [part, svArr, redMeta],
            template: [("T", outType), ("HAS_SV", p.hasSV)],
            grid: ((p.rows / 128) * 32, 1, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, p.origRows]],
            outputDTypes: [outType]
        )[0]
    }

    static func fastPrefillMatmul(
        _ xClean: MLXArray, buffers: TFQ6DenseBuffers, suArr: MLXArray, svArr: MLXArray, outType: DType
    ) -> MLXArray {
        let p = buffers.params
        let tokens = xClean.dim(0)
        let xRot = fwhtXHalf(xClean, suArr: suArr, params: p)
        let meta = MLXArray([UInt32(tokens), UInt32(p.rows), UInt32(p.cols), UInt32(p.origRows)])
        return tfq6GemmSgmmaPrefillKernel(
            [xRot, contiguous(buffers.words.asType(.uint32)), contiguous(buffers.scales.asType(.float16)), svArr, meta],
            template: [("T", outType), ("FIXED_RATE", p.fixedRateX2), ("HAS_SV", p.hasSV)],
            grid: ((p.rows / 128) * 256, (tokens + 63) / 64, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[tokens, p.origRows]],
            outputDTypes: [outType]
        )[0]
    }
}

private let tfq6FwhtXHalfKernel = MLXFast.metalKernel(
    name: "tfq6_fwht128_x_half", inputNames: ["x", "su", "meta"],
    outputNames: ["x_rot"], source: TFQ6FastMetalSource.fwhtXHalfSource, header: TFQ6FastMetalSource.header)
private let tfq6GemvFastSplitKKernel = MLXFast.metalKernel(
    name: "tfq6_gemv_fast_splitk", inputNames: ["x_rot", "words", "scales", "meta"],
    outputNames: ["part"], source: TFQ6FastMetalSource.gemvFastSplitKSource, header: TFQ6FastMetalSource.header)
private let tfq6GemvReduceFwhtKernel = MLXFast.metalKernel(
    name: "tfq6_gemv_reduce_fwht", inputNames: ["part", "sv", "meta"],
    outputNames: ["y"], source: TFQ6FastMetalSource.gemvReduceFwhtSource, header: TFQ6FastMetalSource.header)
private let tfq6GemmSgmmaPrefillKernel = MLXFast.metalKernel(
    name: "tfq6_gemm_sgmma_prefill", inputNames: ["x_rot", "words", "scales", "sv", "meta"],
    outputNames: ["y"], source: TFQ6FastMetalSource.gemmSgmmaPrefillSource, header: TFQ6FastMetalSource.header)
