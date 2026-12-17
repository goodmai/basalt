import Foundation

enum StrataSKMetalShaders {
    static let fwhtHeader = """
        inline void strata_fwht128_simd(thread float* v, uint lane) {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
        #pragma unroll
            for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
                const bool upper = (lane & mask) != 0u;
        #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = simd_shuffle_xor(v[i], ushort(mask));
                    v[i] = upper ? (p - v[i]) : (v[i] + p);
                }
            }
        #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] *= 0.08838834764831845f;
            }
        }
        """

    static let unrotateDenseSource = """
        const uint tid = thread_position_in_grid.x;
        const uint lane = tid & 31u;
        const ulong base = ulong(tid) * 4ul;
        if (base >= ulong(N)) { return; }
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < 4u && (base + ulong(i)) < ulong(N); ++i) {
            v[i] = float(w[base + ulong(i)]);
        }
        strata_fwht128_simd(v, lane);
        for (uint i = 0u; i < 4u && (base + ulong(i)) < ulong(N); ++i) {
            out[base + ulong(i)] = float(v[i]);
        }
        """

    static let moeActSxdFWHTSource = """
        const uint rows = uint(dims[0]);
        const uint hidden_dim = uint(dims[1]);
        const uint has_sxd = uint(dims[2]);
        const uint apply_fwht = uint(dims[3]);
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint pair = threadgroup_position_in_grid.y;
        const uint blk128 = threadgroup_position_in_grid.x * 4u + sg;
        if (pair >= rows || blk128 * 128u >= hidden_dim) { return; }
        const ulong base = ulong(pair) * ulong(hidden_dim) + ulong(blk128) * 128ul + ulong(lane) * 4ul;
        if (base >= ulong(N)) { return; }
        float v[4];
        const int eid = int(expert_ids[pair]);
        for (uint i = 0u; i < 4u; ++i) {
            const float g_val = float(gate[base + ulong(i)]);
            const float u_val = float(up[base + ulong(i)]);
            const float sig = 1.0f / (1.0f + metal::precise::exp(-g_val));
            float a = (g_val * sig) * u_val;
            if (has_sxd != 0u && eid >= 0) {
                const uint h = blk128 * 128u + lane * 4u + i;
                const float sd = float(sxd[ulong(eid) * ulong(hidden_dim) + ulong(h)]);
                a = (sd != 0.0f) ? (a / sd) : 0.0f;
            }
            v[i] = a;
        }
        if (apply_fwht != 0u) {
            strata_fwht128_simd(v, lane);
        }
        for (uint i = 0u; i < 4u && (base + ulong(i)) < ulong(N); ++i) {
            out[base + ulong(i)] = float(v[i]);
        }
        (void)tid;
        """

    static let rotatedDenseMatvecSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint tab[768];
        sk_load_tab(tab, tid, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rows = uint(dims[0]);
        const uint cols = uint(dims[1]);
        const int code = int(dims[2]);
        const uint tok = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.x * 4u + sg;
        if (row >= rows) { return; }
        const ulong out_idx = ulong(tok) * ulong(rows) + ulong(row);
        if (out_idx >= ulong(N)) { return; }

        const int nsb = int(cols >> 8u);
        const ulong row_bytes = ulong(nsb) * ulong(sk_sb_bytes(code));
        device const uchar* rowp = weights + ulong(row) * row_bytes;
        device const float* x_row = x + ulong(tok) * ulong(cols);
        const float sum = sk_dot_dispatch(code, rowp, nsb, x_row, lane, tab);
        if (lane == 0u) {
            out[out_idx] = OutT(sum);
        }
        """
}
