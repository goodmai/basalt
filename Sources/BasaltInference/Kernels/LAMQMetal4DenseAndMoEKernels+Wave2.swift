import BasaltCore
import Foundation
import MLX

public struct LAMQRangeProbeResult {
    public let output: MLXArray
    public let maxAbsWeight: Float
    public let maxAbsActivation: Float
}

extension LAMQMetal4DenseAndMoEKernels {
    private static let denseRangeProbeKernel = MLXFast.metalKernel(
        name: "lamq_dense_stage_range_probe",
        inputNames: ["x", "codes", "scales", "luts", "dims", "offsets", "meta"],
        outputNames: ["y", "range_bits"],
        source: LAMQWave2MSL.denseRangeProbeSource,
        header: LAMQMetal4MSL.commonHeader,
        ensureRowContiguous: true
    )

    private static let moePagedArenaKernel = MLXFast.metalKernel(
        name: "lamq_moe_paged_arena",
        inputNames: ["x", "w0", "w1", "w2", "w3", "scales", "luts", "kf", "co", "so", "lo", "smap", "ids", "meta"],
        outputNames: ["y"],
        source: LAMQWave2MSL.moePagedArenaSource,
        header: LAMQMetal4MSL.commonHeader + "\n" + PagedExpertArenaMSL.header + "\n" + BasaltMetalSubstrate.wave2Header + "\n",
        ensureRowContiguous: true
    )

    public static func saturateActivationsFP16(_ x: MLXArray, useMetal: Bool = true) -> MLXArray {
        BasaltMetalSubstrate.saturateFP16(x, useMetal: useMetal)
    }

    public static func denseStageWithRangeProbe(
        _ request: LAMQDenseStageRequest,
        probeRange: Bool = true
    ) -> LAMQRangeProbeResult {
        let tokens = request.x.ndim == 3 ? request.x.dim(1) : (request.inFeatures > 0 ? request.x.size / request.inFeatures : 0)
        guard tokens > 0, request.totalOut > 0, !request.slices.isEmpty else {
            return LAMQRangeProbeResult(
                output: MLXArray.zeros([max(0, tokens), max(0, request.totalOut)], dtype: .float32),
                maxAbsWeight: 0, maxAbsActivation: 0)
        }
        guard Device.defaultDevice() == .gpu, request.inFeatures >= 32,
              request.inFeatures.isMultiple(of: 32), request.backend != .reference
        else {
            let out = referenceDenseStage(request, tokens: tokens)
            return LAMQRangeProbeResult(output: out, maxAbsWeight: 0, maxAbsActivation: 0)
        }
        let dims = MLXArray(request.slices.flatMap { s in
            [
                s.format.rawValue, UInt32(s.rows), UInt32(s.format.wordsPerRow(inFeatures: request.inFeatures)),
                UInt32(s.offsets.lut), UInt32(s.offsets.out), UInt32(s.offsets.xIndex), 0, 0,
            ]
        })
        let offsets = padMin8Wave2(MLXArray(request.slices.flatMap { [$0.offsets.code, $0.offsets.scale] }), dtype: .uint64)
        let meta = MLXArray([UInt32(request.totalOut), UInt32(request.slices.count), UInt32(tokens), UInt32(request.weights.groupSize), 0, 0, 0, 0])
        let totalBlocks = request.slices.reduce(0) { $0 + ($1.rows + 15) / 16 }
        let res = denseRangeProbeKernel(
            [
                contiguous(request.x.dtype == .float16 ? request.x : request.x.asType(.float16)).reshaped(-1),
                padMin8Wave2(request.weights.codes, dtype: .uint32),
                padMin8Wave2(request.weights.scales, dtype: .float16),
                padMin8Wave2(request.weights.luts, dtype: .float16),
                dims, offsets, meta,
            ],
            template: [("N", request.inFeatures), ("T_TOK", tokens), ("PROBE_RANGE", probeRange)],
            grid: (totalBlocks * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[tokens, request.totalOut], [max(8, totalBlocks * 2)]],
            outputDTypes: [.float32, .uint32]
        )
        var maxW: Float = 0
        var maxX: Float = 0
        if probeRange {
            let bits = res[1]
            eval(bits)
            let arr = bits.asArray(UInt32.self)
            for b in 0 ..< totalBlocks {
                maxW = max(maxW, Float(bitPattern: arr[2 * b]))
                maxX = max(maxX, Float(bitPattern: arr[2 * b + 1]))
            }
        }
        return LAMQRangeProbeResult(output: res[0], maxAbsWeight: maxW, maxAbsActivation: maxX)
    }

    public static func unifiedMoEForwardPagedArena(
        _ request: LAMQUnifiedMoERequest,
        arenaChunks: [MLXArray],
        smap: MLXArray,
        pagedArena: Bool = true
    ) -> MLXArray {
        let g = request.geometry
        let ns = request.expertIndices.size
        guard ns > 0, g.outFeatures > 0, arenaChunks.count == 4 else {
            return referenceUnifiedMoE(request)
        }
        guard Device.defaultDevice() == .gpu, canUseUnifiedMoEEvolved(geometry: g, slotCount: ns) else {
            return referenceUnifiedMoE(request)
        }
        let rowsPerGroup = g.outFeatures / g.rowGroups
        let mt = 32
        let totalBlocks = ((rowsPerGroup + mt - 1) / mt) * g.rowGroups
        let meta = MLXArray([
            UInt32(g.outFeatures), UInt32(g.inFeatures), UInt32(g.xDivisor),
            UInt32(g.rowGroups), UInt32(request.weights.groupSize), UInt32(ns), 0, 0,
        ])
        let numExperts = max(1, request.expertMap.formatIDs.size / max(1, g.rowGroups))
        let i32 = (request.expertIndices.dtype == .int32 ? request.expertIndices : request.expertIndices.asType(.int32)).reshaped(-1)
        let safeIDs = padMin8Wave2(
            MLX.where((i32 .>= Int32(0)) .&& (i32 .< Int32(numExperts)), i32.asType(.uint32), MLXArray(UInt32(numExperts))),
            dtype: .uint32)
        return moePagedArenaKernel(
            [
                contiguous(request.x.dtype == .float16 ? request.x : request.x.asType(.float16)).reshaped(-1),
                padMin8Wave2(arenaChunks[0], dtype: .uint32),
                padMin8Wave2(arenaChunks[1], dtype: .uint32),
                padMin8Wave2(arenaChunks[2], dtype: .uint32),
                padMin8Wave2(arenaChunks[3], dtype: .uint32),
                padMin8Wave2(request.weights.scales, dtype: .float16),
                padMin8Wave2(request.weights.luts, dtype: .float16),
                padMin8Wave2(request.expertMap.formatIDs, dtype: .uint32),
                padMin8Wave2(request.expertMap.codeOffsets, dtype: .uint64),
                padMin8Wave2(request.expertMap.scaleOffsets, dtype: .uint64),
                padMin8Wave2(request.expertMap.lutOffsets, dtype: .uint64),
                padMin8Wave2(smap, dtype: .uint32),
                safeIDs,
                meta,
            ],
            template: [
                ("M", g.outFeatures), ("R", rowsPerGroup), ("N", g.inFeatures),
                ("DIV", g.xDivisor), ("GROUPS", g.rowGroups), ("PAGED_ARENA", pagedArena),
                ("SENTINEL", numExperts),
            ],
            grid: (totalBlocks * 128, ns, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[ns, g.outFeatures]],
            outputDTypes: [.float32]
        )[0]
    }

    private static func padMin8Wave2(_ array: MLXArray, dtype: DType) -> MLXArray {
        let flat = contiguous(array.dtype == dtype ? array : array.asType(dtype)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let padCount = 8 - flat.size
        let padVal: MLXArray = switch dtype {
        case .float16: MLXArray.zeros([padCount], dtype: .float16)
        case .uint64: MLXArray.zeros([padCount], dtype: .uint64)
        default: MLXArray.zeros([padCount], dtype: .uint32)
        }
        return flat.size == 0 ? padVal : concatenated([flat, padVal], axis: 0)
    }
}

private enum LAMQWave2MSL {
    static let denseRangeProbeSource = """
        const uint tid = thread_position_in_threadgroup.x;
        uint block = threadgroup_position_in_grid.x;
        const uint block_id = block;
        const uint width = lamq_load_u32(meta, 0ul), nm = lamq_load_u32(meta, 1ul);
        const uint tokens = lamq_load_u32(meta, 2ul), group_size = lamq_load_u32(meta, 3ul);
        uint mi = 0u, nb = 0u;
        for (; mi < nm; ++mi) {
            nb = (lamq_load_u32(dims, ulong(8u * mi + 1u)) + 15u) / 16u;
            if (block < nb) { break; }
            block -= nb;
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
            for (uint j = tid; j < lut_halves; j += 64u) { tab[j] = lamq_load_h(luts, lut_off + ulong(j)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint row0 = block * 16u + (tid / 16u) * 4u, sub = tid % 16u;
        float4 acc[4][T_TOK];
        for (uint r = 0u; r < 4u; ++r) {
            for (uint u = 0u; u < uint(T_TOK); ++u) { acc[r][u] = float4(0.0f); }
        }
        float mw = 0.0f, mx = 0.0f;
        for (uint c = sub; c < uint(N / 16); c += 16u) {
            float4 xx[T_TOK][4];
            for (uint u = 0u; u < uint(T_TOK); ++u) {
                const device half4* xp = (const device half4*)(xin + ulong(u) * ulong(N) + ulong(16u * c));
                for (uint j = 0u; j < 4u; ++j) {
                    xx[u][j] = float4(xp[j]);
                    if (PROBE_RANGE) {
                        const float4 m = fabs(xx[u][j]);
                        mx = max(mx, max(max(m.x, m.y), max(m.z, m.w)));
                    }
                }
            }
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = min(row0 + r, rows - 1u);
                const LAMQChunk16 w = lamq_unpack_chunk(
                    code + ulong(row) * ulong(wpr), scale + ulong(row) * scale_stride,
                    tab, fid, c, uint(N), group_size);
                const float sc_probe = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(row));
                for (uint j = 0u; j < 4u; ++j) {
                    const float4 ww = float4(w.q[j]);
                    if (PROBE_RANGE) {
                        const float4 m = fabs(ww * sc_probe);
                        mw = max(mw, max(max(m.x, m.y), max(m.z, m.w)));
                    }
                    for (uint u = 0u; u < uint(T_TOK); ++u) { acc[r][u] = fma(ww, xx[u][j], acc[r][u]); }
                }
            }
        }
        if (PROBE_RANGE) {
            threadgroup uint tg_mw, tg_mx;
            if (tid == 0u) { tg_mw = 0u; tg_mx = 0u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float smw = simd_max(mw);
            const float smx = simd_max(mx);
            if ((tid & 31u) == 0u) {
                atomic_fetch_max_explicit((threadgroup atomic_uint*)&tg_mw, as_type<uint>(smw), memory_order_relaxed);
                atomic_fetch_max_explicit((threadgroup atomic_uint*)&tg_mx, as_type<uint>(smx), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                range_bits[ulong(block_id) * 2ul] = tg_mw;
                range_bits[ulong(block_id) * 2ul + 1ul] = tg_mx;
            }
        }
        for (uint r = 0u; r < 4u; ++r) {
            for (uint u = 0u; u < uint(T_TOK); ++u) {
                const float4 a = acc[r][u];
                float v = (a.x + a.y) + (a.z + a.w);
                for (uint d = 8u; d > 0u; d >>= 1u) { v += simd_shuffle_xor(v, ushort(d)); }
                if (sub == 0u && row0 + r < rows) {
                    const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scale, ulong(row0 + r));
                    y[ulong(u) * ulong(width) + ulong(out0) + ulong(row0 + r)] = v * sc_out;
                }
            }
        }
        """

    static let moePagedArenaSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint block = threadgroup_position_in_grid.x, unit = threadgroup_position_in_grid.y;
        const uint group_size = lamq_load_u32(meta, 4ul);
        const uint blocks_per_rg = (uint(R) + 31u) / 32u;
        const uint rg = block / blocks_per_rg, rb = (block % blocks_per_rg) * 32u;
        const uint e = lamq_load_u32(ids, ulong(unit));
        const bool bad_e = (e >= uint(SENTINEL));
        const uint slot_v = (!bad_e && PAGED_ARENA) ? lamq_load_u32(smap, ulong(e)) : 0u;
        if (bad_e || (PAGED_ARENA && slot_v == 0xFFFFFFFFu)) {
            for (uint j = tid; j < 32u; j += 128u) {
                const uint r = rb + j;
                if (r < uint(R)) { y[ulong(unit) * ulong(M) + ulong(rg) * ulong(R) + ulong(r)] = 0.0f; }
            }
            return;
        }
        const ulong idx = ulong(e) * ulong(GROUPS) + ulong(rg);
        const uint fid = lamq_load_u32(kf, idx);
        const ulong code_off = lamq_load_u64(co, idx);
        auto ec = (PAGED_ARENA ? arena_slot_t(slot_v, w0, w1, w2, w3) : w0) + (PAGED_ARENA ? 0ul : code_off);
        const ulong so_base = lamq_load_u64(so, idx), lo_base = lamq_load_u64(lo, idx);
        threadgroup half4 store[1024];
        threadgroup half* lt = (threadgroup half*)store;
        if (fid < 7u) {
            const uint lut_halves = (fid < 3u) ? 2048u : 4096u;
            for (uint j = tid; j < lut_halves; j += 128u) { lt[j] = lamq_load_h(luts, lo_base + ulong(j)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_bits = (fid == 7u) ? 4u : ((fid < 3u) ? (fid + 1u) : (fid - 2u));
        const uint wpr = (uint(N) * k_bits) >> 5u;
        const ulong scale_stride = (fid == 7u) ? ulong(uint(N) / max(group_size, 16u)) : 1ul;
        const uint h = tid % 8u, r0 = rb + (tid / 8u) * 4u, x_row = unit / uint(DIV);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = h; c < uint(N / 16); c += 8u) {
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
            for (uint d = 4u; d > 0u; d >>= 1u) { v += simd_shuffle_xor(v, ushort(d)); }
            if (h == 0u && r0 + j < uint(R)) {
                const float sc_out = (fid == 7u) ? 1.0f : lamq_load_f(scales, so_base + ulong(r0 + j));
                y[ulong(unit) * ulong(M) + ulong(rg) * ulong(R) + ulong(r0 + j)] = v * sc_out;
            }
        }
        """
}
