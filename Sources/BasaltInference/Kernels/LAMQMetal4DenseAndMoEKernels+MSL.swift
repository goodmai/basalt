import BasaltCore
import Foundation

public enum LAMQDenseStageBackend: String, Sendable, CaseIterable {
    case automatic, metal4MPP, metal3SIMD, reference
}

public enum LAMQStageFormat: UInt32, Sendable, CaseIterable {
    case ht1 = 0, ht2 = 1, ht3 = 2, rtr1 = 3, rtr2 = 4, rtr3 = 5, rtr4 = 6, u4b8 = 7

    public var bitsPerWeight: Int {
        switch self {
        case .ht1, .rtr1: 1; case .ht2, .rtr2: 2; case .ht3, .rtr3: 3; case .rtr4, .u4b8: 4
        }
    }

    public var groupSize: Int {
        switch self {
        case .ht1, .ht2: 4; case .ht3: 2; default: 1
        }
    }

    public var lutEntries: Int {
        switch self {
        case .ht1, .ht2: 512; case .ht3: 1024; case .rtr1, .rtr2, .rtr3, .rtr4: 4096; case .u4b8: 0
        }
    }

    public var usesLUT: Bool { self != .u4b8 }
    public func wordsPerRow(inFeatures: Int) -> Int { (inFeatures * bitsPerWeight) / 32 }
}

package extension LAMQStageFormat {
    init?(lamqFormat: LAMQFormat) {
        switch lamqFormat {
        case .ht1: self = .ht1; case .ht2: self = .ht2; case .ht3: self = .ht3
        case .rtr1: self = .rtr1; case .rtr2: self = .rtr2; case .rtr3: self = .rtr3; case .rtr4: self = .rtr4
        case .lm4, .lm5, .lm6, .lm7, .lm8: return nil
        }
    }

    var lamqFormat: LAMQFormat? {
        switch self {
        case .ht1: .ht1; case .ht2: .ht2; case .ht3: .ht3
        case .rtr1: .rtr1; case .rtr2: .rtr2; case .rtr3: .rtr3; case .rtr4: .rtr4; case .u4b8: nil
        }
    }
}

enum LAMQMetal4MSL {
    static let commonHeader = """
        #include <metal_math>
        #include <metal_simdgroup>
        struct LAMQChunk16 { half4 q[4]; };
        template <typename P> inline float lamq_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline half lamq_load_h(P ptr, ulong idx) { return half(ptr[idx]); }
        template <typename P> inline uint lamq_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
        template <typename P> inline ulong lamq_load_u64(P ptr, ulong idx) { return ulong(ptr[idx]); }
        inline half lamq_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
        inline half4 u16_to_h4(uint w, half sc) {
            ushort4 n = ushort4(w & 15u, (w >> 4u) & 15u, (w >> 8u) & 15u, (w >> 12u) & 15u);
            return (as_type<half4>(ushort4(0x6400u) | n) - half4(1032.0h)) * sc;
        }
        template <typename PCode, typename PScale, typename PLut>
        inline LAMQChunk16 lamq_unpack_chunk(
            PCode row_code, PScale row_scale, PLut tab, uint fid, uint c, uint n_cols, uint group_size
        ) {
            LAMQChunk16 v;
            if (fid == 7u) {
                const ulong word_idx = ulong(c) * 2ul;
                const uint w0 = lamq_load_u32(row_code, word_idx);
                const uint w1 = lamq_load_u32(row_code, word_idx + 1ul);
                const half sc = lamq_load_h(row_scale, ulong((c * 16u) / max(group_size, 16u)));
                v.q[0] = u16_to_h4(w0, sc); v.q[1] = u16_to_h4(w0 >> 16u, sc);
                v.q[2] = u16_to_h4(w1, sc); v.q[3] = u16_to_h4(w1 >> 16u, sc);
                return v;
            }
            const uint k = (fid < 3u) ? (fid + 1u) : (fid - 2u);
            const uint g = (fid < 2u) ? 4u : ((fid == 2u) ? 2u : 1u);
            const uint wpr = (n_cols * k) >> 5u;
            const uint bit = ((n_cols >> 4u) - 1u - c) * 16u * k;
            const uint j = bit >> 5u;
            const uint raw0 = (j < wpr) ? lamq_load_u32(row_code, ulong(j)) : 0u;
            const uint raw1 = (j + 1u < wpr) ? lamq_load_u32(row_code, ulong(j + 1u)) : 0u;
            const uint raw2 = (j + 2u < wpr) ? lamq_load_u32(row_code, ulong(j + 2u)) : 0u;
            const bool odd16 = (bit & 16u) != 0u;
            const uint a[3] = {
                odd16 ? ((raw0 >> 16u) | (raw1 << 16u)) : raw0,
                odd16 ? ((raw1 >> 16u) | (raw2 << 16u)) : raw1,
                odd16 ? (raw2 >> 16u) : raw2
            };
            const uint shift = (fid == 2u) ? 22u : 23u;
            half vals[16];
            for (uint i = 0u; i < 16u; i += g) {
                const uint off = (16u - i - g) * k;
                const uint wi = off >> 5u, sh = off & 31u;
                const uint lo = a[wi] >> sh;
                const uint hi = (sh > 20u && wi < 2u) ? (a[wi + 1u] << (32u - sh)) : 0u;
                const uint s = (lo | hi) & 4095u;
                const uint idx = (fid < 3u) ? ((s * 0x9E3779B1u) >> shift) : s;
                for (uint u = 0u; u < g; ++u) { vals[i + u] = tab[ulong(idx) * ulong(g) + ulong(u)]; }
            }
            for (uint q = 0u; q < 4u; ++q) {
                v.q[q] = half4(vals[4u * q], vals[4u * q + 1u], vals[4u * q + 2u], vals[4u * q + 3u]);
            }
            return v;
        }
        """

    static let mppHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        #define LAMQ_TG_FITS(BYTES) static_assert((BYTES) <= 32768, "TG > 32KB")
        """ + "\n" + commonHeader

    static let moeMPPHeader = mppHeader + "\n" + """
        template <
            bool TWO_LEVEL_SUM, int B_TILE, int N, int R, int M,
            typename PX, typename PCode, typename PScale, typename PLut,
            typename POS, typename PXR, typename PY
        >
        inline void lamq_moe_mpp_run(
            uint tid, uint rb, uint rg, uint cnt, uint fid, uint group_size,
            PX x, PCode ec, PScale scales, ulong so_base, PLut lt, POS os, PXR xr, PY y,
            threadgroup half4* wstore, threadgroup half4* xstore
        ) {
            constexpr auto md = matmul2d_descriptor(
                64, B_TILE, 32, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            constexpr auto md_ow = matmul2d_descriptor(64, B_TILE, 32, false, true, false);
            matmul2d<md, execution_simdgroups<4>> op;
            matmul2d<md_ow, execution_simdgroups<4>> op_ow;
            using WE = metal::extents<int, 32, 64>;
            using XE = metal::extents<int, 32, B_TILE>;
            using WT = metal::tensor<threadgroup half, WE, metal::tensor_inline>;
            using XT = metal::tensor<threadgroup half, XE, metal::tensor_inline>;
            auto ct = op.template get_destination_cooperative_tensor<WT, XT, float>();
            for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) { ct[i] = 0.0f; }
            }
            const uint k_bits = (fid == 7u) ? 4u : ((fid < 3u) ? (fid + 1u) : (fid - 2u));
            const uint wpr = (uint(N) * k_bits) >> 5u;
            const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
            const uint r = min(rb + (tid >> 1u), uint(R - 1));
            const uint c0 = tid & 1u;
            auto row_code = ec + ulong(r) * ulong(wpr);
            auto row_scale = scales + so_base + ulong(r) * scale_stride;
            for (uint step = 0u; step < uint(N) / 32u; ++step) {
                const uint bank = step & 1u;
                threadgroup half4* wp = wstore + bank * 512u;
                threadgroup half4* xp = xstore + bank * 256u;
                const LAMQChunk16 w = lamq_unpack_chunk(row_code, row_scale, lt, fid, step * 2u + c0, uint(N), group_size);
                for (uint q = 0u; q < 4u; ++q) { wp[4u * tid + q] = w.q[q]; }
                for (uint j = 0u; j < uint(B_TILE / 16); ++j) {
                    const uint idx_x = tid + j * 128u;
                    const ulong x_off = ulong(xr[idx_x >> 3u]) * ulong(N / 4) + ulong(step) * 8ul + ulong(idx_x & 7u);
                    xp[idx_x] = ((device const half4*)x)[x_off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                WT tw((threadgroup half*)wp, WE{});
                XT tx((threadgroup half*)xp, XE{});
                if (TWO_LEVEL_SUM) {
                    auto p = op_ow.template get_destination_cooperative_tensor<WT, XT, float>();
                    op_ow.run(tw, tx, p);
                    for (uint16_t i = 0u; i < p.get_capacity(); ++i) { if (p.is_valid_element(i)) { ct[i] += p[i]; } }
                } else { op.run(tw, tx, ct); }
            }
            for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto ij = ct.get_multidimensional_index(i);
                    const uint t = uint(ij[0]), row_out = rb + uint(ij[1]);
                    if (t < cnt && row_out < uint(R)) {
                        const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(row_out));
                        y[ulong(os[t]) * ulong(M) + ulong(rg) * ulong(R) + ulong(row_out)] = ct[i] * sc_out;
                    }
                }
            }
        }
        """

    static let u16ToH4DequantSource = """
        const uint rows = lamq_load_u32(meta, 0ul), cols = lamq_load_u32(meta, 1ul);
        const uint wpr = lamq_load_u32(meta, 2ul), gpr = lamq_load_u32(meta, 3ul);
        const uint gs = max(lamq_load_u32(meta, 4ul), 16u);
        const uint row = thread_position_in_grid.y, col0 = thread_position_in_grid.x * 4u;
        if (row >= rows || col0 >= cols) { return; }
        const uint word = lamq_load_u32(codes, ulong(row) * ulong(wpr) + ulong(col0 >> 3u));
        const uint w16 = ((col0 & 4u) != 0u) ? (word >> 16u) : word;
        const half sc = lamq_load_h(scales, ulong(row) * ulong(gpr) + ulong(col0 / gs));
        const half4 vals = u16_to_h4(w16, sc);
        const ulong out_base = ulong(row) * ulong(cols) + ulong(col0);
        for (uint k = 0u; k < 4u && (col0 + k) < cols; ++k) { out[out_base + ulong(k)] = vals[k]; }
        """

    static let moePlan129Source = """
        const uint i = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint num = lamq_load_u32(meta, 0ul);
        threadgroup atomic_uint h[129];
        threadgroup uint sums[4], starts[129];
        atomic_store_explicit(h + i, 0u, memory_order_relaxed);
        if (i == 0u) { atomic_store_explicit(h + 128u, 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = i; s < num; s += 128u) {
            atomic_fetch_add_explicit(h + min(lamq_load_u32(ids, ulong(s)), 128u), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = atomic_load_explicit(h + i, memory_order_relaxed);
        const uint u = (c + uint(V - 1)) / uint(V);
        uint b = simd_prefix_exclusive_sum(u);
        const uint z = simd_sum(u);
        if (lane == 0u) { sums[sg] = z; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < sg; ++j) { b += sums[j]; }
        starts[i] = b * uint(V);
        atomic_store_explicit(h + i, 0u, memory_order_relaxed);
        for (uint j = 0u; j < u; ++j) { desc[1ul + ulong(b + j)] = i | (min(c - j * uint(V), uint(V)) << 8u); }
        if (i == 127u) {
            const uint tail = b + u, bad = atomic_load_explicit(h + 128u, memory_order_relaxed);
            const uint nu = (bad + uint(V - 1)) / uint(V);
            desc[0ul] = tail + nu;
            starts[128u] = tail * uint(V);
            atomic_store_explicit(h + 128u, 0u, memory_order_relaxed);
            for (uint j = 0u; j < nu; ++j) { desc[1ul + ulong(tail + j)] = 128u | (min(bad - j * uint(V), uint(V)) << 8u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = i; s < num; s += 128u) {
            const uint e = min(lamq_load_u32(ids, ulong(s)), 128u);
            order[ulong(starts[e]) + ulong(atomic_fetch_add_explicit(h + e, 1u, memory_order_relaxed))] = s;
        }
        """
}

extension LAMQMetal4MSL {
    private static func denseStageHeader(tileDecl: String, ntExpr: String, hasT0Part: Bool) -> String {
        let gridVars = hasT0Part
            ? "const uint t0 = threadgroup_position_in_grid.y * uint(T_TILE), part = threadgroup_position_in_grid.z;"
            : ""
        return """
        const uint tid = thread_position_in_threadgroup.x;
        uint block = threadgroup_position_in_grid.x;
        \(gridVars)
        const uint width = lamq_load_u32(meta, 0ul), nm = lamq_load_u32(meta, 1ul);
        const uint tokens = lamq_load_u32(meta, 2ul), group_size = lamq_load_u32(meta, 3ul);
        uint mi = 0u, nb = 0u, workers = 0u;
        for (; mi < nm; ++mi) {
            nb = (lamq_load_u32(dims, ulong(8u * mi + 1u)) + uint(M_TILE - 1)) / uint(M_TILE);
            workers = (LIMIT > 0) ? min(nb, uint(LIMIT)) : nb;
            if (block < workers) { break; }
            block -= workers;
        }
        if (mi == nm) { return; }
        const uint fid = lamq_load_u32(dims, ulong(8u * mi)), rows = lamq_load_u32(dims, ulong(8u * mi + 1u));
        const uint wpr = lamq_load_u32(dims, ulong(8u * mi + 2u)), out0 = lamq_load_u32(dims, ulong(8u * mi + 4u));
        const ulong lut_off = ulong(lamq_load_u32(dims, ulong(8u * mi + 3u)));
        const uint x_idx = lamq_load_u32(dims, ulong(8u * mi + 5u));
        auto code = codes + lamq_load_u64(offsets, ulong(2u * mi));
        auto scale = scales + lamq_load_u64(offsets, ulong(2u * mi + 1u));
        auto xin = x + ulong(x_idx) * ulong(tokens) * ulong(N);
        const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
        threadgroup half4 table4[1024];
        threadgroup half* tab = (threadgroup half*)table4;
        if (fid < 7u) {
            const uint lut_halves = (fid < 3u) ? 2048u : 4096u;
            for (uint j = tid; j < lut_halves; j += \(ntExpr)) { tab[j] = lamq_load_h(luts, lut_off + ulong(j)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        \(tileDecl)
        """
    }

    static let denseStageDotSource = denseStageHeader(
        tileDecl: """
        for (uint rb = block; rb < nb; rb += workers) {
            const uint row0 = rb * uint(M_TILE) + (tid / uint(LANES)) * uint(RPS), sub = tid % uint(LANES);
            float4 acc[RPS][T_TOK];
            for (uint r = 0u; r < uint(RPS); ++r) {
                for (uint u = 0u; u < uint(T_TOK); ++u) { acc[r][u] = float4(0.0f); }
            }
            for (uint c = sub; c < uint(N / 16); c += uint(LANES)) {
                float4 xx[T_TOK][4];
                for (uint u = 0u; u < uint(T_TOK); ++u) {
                    const device half4* xp = (const device half4*)(xin + ulong(u) * ulong(N) + ulong(16u * c));
                    for (uint j = 0u; j < 4u; ++j) { xx[u][j] = float4(xp[j]); }
                }
                for (uint r = 0u; r < uint(RPS); ++r) {
                    const uint row = min(row0 + r, rows - 1u);
                    const LAMQChunk16 w = lamq_unpack_chunk(
                        code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                        tab, fid, c, uint(N), group_size);
                    for (uint j = 0u; j < 4u; ++j) {
                        const float4 ww = float4(w.q[j]);
                        for (uint u = 0u; u < uint(T_TOK); ++u) { acc[r][u] = fma(ww, xx[u][j], acc[r][u]); }
                    }
                }
            }
            for (uint r = 0u; r < uint(RPS); ++r) {
                for (uint u = 0u; u < uint(T_TOK); ++u) {
                    const float4 a = acc[r][u];
                    float v = (a.x + a.y) + (a.z + a.w);
                    for (uint d = uint(LANES) >> 1u; d > 0u; d >>= 1u) { v += simd_shuffle_xor(v, ushort(d)); }
                    if (sub == 0u && row0 + r < rows) {
                        const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(row0 + r));
                        y[ulong(u) * ulong(width) + ulong(out0) + ulong(row0 + r)] = v * sc_out;
                    }
                }
            }
        }
        """,
        ntExpr: "uint(NT)",
        hasT0Part: false
    )

    static let denseStageMPPSource = denseStageHeader(
        tileDecl: """
        LAMQ_TG_FITS(sizeof(table4) + sizeof(half4) * ((M_TILE * K_TILE) / 4 + (T_TILE * K_TILE) / 4));
        threadgroup half4 ws[(M_TILE * K_TILE) / 4];
        threadgroup half4 xs[(T_TILE * K_TILE) / 4];
        constexpr auto desc = matmul2d_descriptor(M_TILE, T_TILE, K_TILE, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto desc_ow = matmul2d_descriptor(M_TILE, T_TILE, K_TILE, false, true, false);
        matmul2d<desc, execution_simdgroups<SG>> op;
        matmul2d<desc_ow, execution_simdgroups<SG>> op_ow;
        using EW = metal::extents<int, K_TILE, M_TILE>;
        using EX = metal::extents<int, K_TILE, T_TILE>;
        auto wt = metal::tensor<threadgroup half, EW, metal::tensor_inline>((threadgroup half*)ws, EW());
        auto xt = metal::tensor<threadgroup half, EX, metal::tensor_inline>((threadgroup half*)xs, EX());
        auto dst = op.template get_destination_cooperative_tensor<decltype(wt), decltype(xt), float>();
        for (uint16_t i = 0u; i < dst.get_capacity(); ++i) { if (dst.is_valid_element(i)) { dst[i] = 0.0f; } }
        const uint base = block * uint(M_TILE), steps = uint(N) / uint(K_TILE);
        const uint s_beg = (part * steps) / uint(SPLITS), s_end = ((part + 1u) * steps) / uint(SPLITS);
        for (uint s = s_beg; s < s_end; ++s) {
            for (uint j = tid; j < uint((M_TILE * K_TILE) / 16); j += uint(32 * SG)) {
                const uint row = min(base + j / uint(K_TILE / 16), rows - 1u);
                const uint c = s * uint(K_TILE / 16) + (j % uint(K_TILE / 16));
                const LAMQChunk16 w = lamq_unpack_chunk(
                    code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                    tab, fid, c, uint(N), group_size);
                for (uint q = 0u; q < 4u; ++q) { ws[4u * j + q] = w.q[q]; }
            }
            for (uint j = tid; j < uint((T_TILE * K_TILE) / 4); j += uint(32 * SG)) {
                const uint u = t0 + j / uint(K_TILE / 4);
                const ulong x_off = ulong(u) * ulong(N) + ulong(s * uint(K_TILE)) + ulong(4u * (j % uint(K_TILE / 4)));
                xs[j] = (u < tokens) ? ((const device half4*)(xin + x_off))[0] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (TWO_LEVEL_SUM) {
                auto p = op_ow.template get_destination_cooperative_tensor<decltype(wt), decltype(xt), float>();
                op_ow.run(wt, xt, p);
                for (uint16_t i = 0u; i < p.get_capacity(); ++i) { if (p.is_valid_element(i)) { dst[i] += p[i]; } }
            } else { op.run(wt, xt, dst); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint16_t i = 0u; i < dst.get_capacity(); ++i) {
            if (dst.is_valid_element(i)) {
                auto p = dst.get_multidimensional_index(i);
                const uint u = t0 + uint(p[0]), r = base + uint(p[1]);
                if (u < tokens && r < rows) {
                    const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(r));
                    y[(ulong(part) * ulong(tokens) + ulong(u)) * ulong(width) + ulong(out0) + ulong(r)] = dst[i] * sc_out;
                }
            }
        }
        """,
        ntExpr: "uint(32 * SG)",
        hasT0Part: true
    ).replacingOccurrences(of: "const uint tid = thread_position_in_threadgroup.x;", with: "constexpr uint LIMIT = 0u;\n        const uint tid = thread_position_in_threadgroup.x;")

    static let denseStageSIMDSource = denseStageHeader(
        tileDecl: """
        threadgroup half4 ws[32 * 8];
        threadgroup half4 xs[16 * 8];
        const uint base = block * 32u, r_loc = tid >> 2u, t_grp = (tid & 3u) * 4u;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint steps = uint(N) / 32u;
        const uint s_beg = (part * steps) / uint(SPLITS), s_end = ((part + 1u) * steps) / uint(SPLITS);
        for (uint s = s_beg; s < s_end; ++s) {
            for (uint j = tid; j < 64u; j += 128u) {
                const uint row = min(base + (j >> 1u), rows - 1u);
                const LAMQChunk16 w = lamq_unpack_chunk(
                    code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                    tab, fid, s * 2u + (j & 1u), uint(N), group_size);
                for (uint q = 0u; q < 4u; ++q) { ws[4u * j + q] = w.q[q]; }
            }
            const uint u = t0 + (tid >> 3u);
            const ulong x_off = ulong(u) * ulong(N) + ulong(s * 32u) + ulong(4u * (tid & 7u));
            xs[tid] = (u < tokens) ? ((const device half4*)(xin + x_off))[0] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k4 = 0u; k4 < 8u; ++k4) {
                const float4 wv = float4(ws[r_loc * 8u + k4]);
                for (uint dt = 0u; dt < 4u; ++dt) { acc[dt] += dot(wv, float4(xs[(t_grp + dt) * 8u + k4])); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint r = base + r_loc;
        if (r < rows) {
            const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(r));
            for (uint dt = 0u; dt < 4u; ++dt) {
                const uint u = t0 + t_grp + dt;
                if (u < tokens) { y[(ulong(part) * ulong(tokens) + ulong(u)) * ulong(width) + ulong(out0) + ulong(r)] = acc[dt] * sc_out; }
            }
        }
        """,
        ntExpr: "128u",
        hasT0Part: true
    ).replacingOccurrences(of: "const uint tid = thread_position_in_threadgroup.x;", with: "constexpr uint M_TILE = 32u, T_TILE = 16u, K_TILE = 32u, LIMIT = 0u;\n        const uint tid = thread_position_in_threadgroup.x;")
}

extension LAMQMetal4MSL {
    private static func moeSlotAssign(direct: Bool, ntExpr: String, vSpan: Int) -> String {
        if direct {
            return """
            const uint e = lamq_load_u32(ids, ulong(unit));
            if (e >= uint(SENTINEL)) {
                for (uint j = tid; j < uint(MT); j += uint(\(ntExpr))) {
                    const uint r = rb + j;
                    if (r < uint(R)) { y[ulong(unit) * ulong(M) + ulong(rg) * ulong(R) + ulong(r)] = 0.0f; }
                }
                return;
            }
            """
        }
        return """
        if (unit >= lamq_load_u32(desc, 0ul)) { return; }
        const uint pk = lamq_load_u32(desc, 1ul + ulong(unit));
        const uint e = (SENTINEL <= 128) ? (pk & 255u) : (pk & 0xFFFu);
        const uint cnt = (SENTINEL <= 128) ? (pk >> 8u) : (pk >> 12u);
        if (e == uint(SENTINEL)) {
            for (uint i = tid; i < cnt * uint(MT); i += uint(\(ntExpr))) {
                const uint slot = lamq_load_u32(order, ulong(unit) * ulong(\(vSpan)) + ulong(i / uint(MT)));
                const uint r = rb + (i % uint(MT));
                if (r < uint(R)) { y[ulong(slot) * ulong(M) + ulong(rg) * ulong(R) + ulong(r)] = 0.0f; }
            }
            return;
        }
        threadgroup uint os[\(vSpan)], xr[\(vSpan)];
        if (tid < uint(\(vSpan))) {
            const uint slot = lamq_load_u32(order, ulong(unit) * ulong(\(vSpan)) + ulong(min(tid, max(cnt, 1u) - 1u)));
            os[tid] = slot; xr[tid] = slot / uint(DIV);
        }
        """
    }

    private static func moeSetup(direct: Bool, ntExpr: String, vSpan: Int, hasStore: Bool) -> String {
        let slots = moeSlotAssign(direct: direct, ntExpr: ntExpr, vSpan: vSpan)
        let extraBuf = hasStore ? "threadgroup half4 wstore[1024], xstore[512];\n" : ""
        return """
            const uint tid = thread_position_in_threadgroup.x;
            const uint block = threadgroup_position_in_grid.x, unit = threadgroup_position_in_grid.y;
            const uint group_size = lamq_load_u32(meta, 4ul);
            const uint blocks_per_rg = (uint(R) + uint(MT - 1)) / uint(MT);
            const uint rg = block / blocks_per_rg, rb = (block % blocks_per_rg) * uint(MT);
            \(slots)
            const ulong idx = ulong(e) * ulong(GROUPS) + ulong(rg);
            const uint fid = lamq_load_u32(kf, idx);
            auto ec = codes + lamq_load_u64(co, idx);
            const ulong so_base = lamq_load_u64(so, idx), lo_base = lamq_load_u64(lo, idx);
            threadgroup half4 store[1024];
            threadgroup half* lt = (threadgroup half*)store;
            \(extraBuf)if (fid < 7u) {
                const uint lut_halves = (fid < 3u) ? 2048u : 4096u;
                for (uint j = tid; j < lut_halves; j += uint(\(ntExpr))) { lt[j] = lamq_load_h(luts, lo_base + ulong(j)); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k_bits = (fid == 7u) ? 4u : ((fid < 3u) ? (fid + 1u) : (fid - 2u));
            const uint wpr = (uint(N) * k_bits) >> 5u;
            const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
            """
    }

    private static func moeGroupedLoop(blockT: Int) -> String {
        """
        const uint h = tid % uint(LPR), r0 = rb + (tid / uint(LPR)) * 4u;
        float acc[\(blockT)][4];
        for (uint t = 0u; t < \(blockT)u; ++t) { for (uint j = 0u; j < 4u; ++j) { acc[t][j] = 0.0f; } }
        for (uint c = h; c < uint(N / 16); c += uint(LPR)) {
            half4 xx[\(blockT)][4];
            for (uint t = 0u; t < \(blockT)u; ++t) {
                const device half4* p = ((const device half4*)x) + ulong(xr[t]) * ulong(N / 4) + ulong(4u * c);
                for (uint q = 0u; q < 4u; ++q) { xx[t][q] = p[q]; }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const uint r = min(r0 + j, uint(R - 1));
                const LAMQChunk16 w = lamq_unpack_chunk(
                    ec + ulong(r) * ulong(wpr), scales + so_base + ulong(r) * scale_stride,
                    lt, fid, c, uint(N), group_size);
                for (uint t = 0u; t < \(blockT)u; ++t) {
                    const float4 s0 = fma(float4(w.q[1]), float4(xx[t][1]), float4(w.q[0]) * float4(xx[t][0]));
                    const float4 s1 = fma(float4(w.q[3]), float4(xx[t][3]), float4(w.q[2]) * float4(xx[t][2]));
                    const float4 s = s0 + s1;
                    acc[t][j] += (s.x + s.y) + (s.z + s.w);
                }
            }
        }
        for (uint t = 0u; t < \(blockT)u; ++t) {
            for (uint j = 0u; j < 4u; ++j) {
                float v = acc[t][j];
                for (uint d = uint(LPR) >> 1u; d > 0u; d >>= 1u) { v += simd_shuffle_xor(v, ushort(d)); }
                if (h == 0u && t < cnt && r0 + j < uint(R)) {
                    const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r0 + j));
                    y[ulong(os[t]) * ulong(M) + ulong(rg) * ulong(R) + ulong(r0 + j)] = v * sc_out;
                }
            }
        }
        """
    }

    static let moeDirectSource = moeSetup(direct: true, ntExpr: "NT", vSpan: 1, hasStore: false) + """
        const uint h = tid % uint(LPR), r0 = rb + (tid / uint(LPR)) * 4u, x_row = unit / uint(DIV);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = h; c < uint(N / 16); c += uint(LPR)) {
            half4 xx[4];
            const device half4* p = ((const device half4*)x) + ulong(x_row) * ulong(N / 4) + ulong(4u * c);
            for (uint q = 0u; q < 4u; ++q) { xx[q] = p[q]; }
            for (uint j = 0u; j < 4u; ++j) {
                const uint r = min(r0 + j, uint(R - 1));
                const LAMQChunk16 w = lamq_unpack_chunk(
                    ec + ulong(r) * ulong(wpr), scales + so_base + ulong(r) * scale_stride,
                    lt, fid, c, uint(N), group_size);
                acc[j] += dot(float4(w.q[0]), float4(xx[0])) + dot(float4(w.q[1]), float4(xx[1]))
                    + dot(float4(w.q[2]), float4(xx[2])) + dot(float4(w.q[3]), float4(xx[3]));
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            float v = acc[j];
            for (uint d = uint(LPR) >> 1u; d > 0u; d >>= 1u) { v += simd_shuffle_xor(v, ushort(d)); }
            if (h == 0u && r0 + j < uint(R)) {
                const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r0 + j));
                y[ulong(unit) * ulong(M) + ulong(rg) * ulong(R) + ulong(r0 + j)] = v * sc_out;
            }
        }
        """

    static let moeGroupedSource = moeSetup(direct: false, ntExpr: "NT", vSpan: 4, hasStore: false)
        + "if (cnt == 1u) {\n" + moeGroupedLoop(blockT: 1)
        + "\n} else if (cnt == 2u) {\n" + moeGroupedLoop(blockT: 2)
        + "\n} else {\n" + moeGroupedLoop(blockT: 4) + "\n}"

    static let moeLargeMPPSource = moeSetup(direct: false, ntExpr: "128", vSpan: 32, hasStore: true)
        .replacingOccurrences(of: "uint(MT - 1)", with: "63u")
        .replacingOccurrences(of: "uint(MT)", with: "64u") + """
        LAMQ_TG_FITS(sizeof(store) + sizeof(wstore) + sizeof(xstore) + sizeof(os) + sizeof(xr));
        if (cnt <= 16u) {
            lamq_moe_mpp_run<TWO_LEVEL_SUM, 16, N, R, M>(tid, rb, rg, cnt, fid, group_size, x, ec, scales, so_base, lt, os, xr, y, wstore, xstore);
        } else {
            lamq_moe_mpp_run<TWO_LEVEL_SUM, 32, N, R, M>(tid, rb, rg, cnt, fid, group_size, x, ec, scales, so_base, lt, os, xr, y, wstore, xstore);
        }
        """

    static let moeLargeSIMDSource = moeSetup(direct: false, ntExpr: "128", vSpan: 32, hasStore: true)
        .replacingOccurrences(of: "uint(MT - 1)", with: "63u")
        .replacingOccurrences(of: "uint(MT)", with: "64u") + """
        float acc[16];
        for (uint dt = 0u; dt < 16u; ++dt) { acc[dt] = 0.0f; }
        const uint r_load = min(rb + (tid >> 1u), uint(R - 1)), c0 = tid & 1u;
        const uint r_loc = tid >> 1u, t_off = (tid & 1u) * 16u;
        for (uint step = 0u; step < uint(N) / 32u; ++step) {
            const LAMQChunk16 w = lamq_unpack_chunk(
                ec + ulong(r_load) * ulong(wpr), scales + so_base + ulong(r_load) * scale_stride,
                lt, fid, step * 2u + c0, uint(N), group_size);
            for (uint q = 0u; q < 4u; ++q) { wstore[4u * tid + q] = w.q[q]; }
            for (uint j = 0u; j < 2u; ++j) {
                const uint idx_x = tid + j * 128u;
                const ulong x_off = ulong(xr[idx_x >> 3u]) * ulong(N / 4) + ulong(step) * 8ul + ulong(idx_x & 7u);
                xstore[idx_x] = ((const device half4*)x)[x_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k4 = 0u; k4 < 8u; ++k4) {
                const float4 wv = float4(wstore[r_loc * 8u + k4]);
                for (uint dt = 0u; dt < 16u; ++dt) {
                    if (t_off + dt < cnt) { acc[dt] += dot(wv, float4(xstore[(t_off + dt) * 8u + k4])); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint r_out = rb + r_loc;
        if (r_out < uint(R)) {
            const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r_out));
            for (uint dt = 0u; dt < 16u; ++dt) {
                if (t_off + dt < cnt) { y[ulong(os[t_off + dt]) * ulong(M) + ulong(rg) * ulong(R) + ulong(r_out)] = acc[dt] * sc_out; }
            }
        }
        """
}
