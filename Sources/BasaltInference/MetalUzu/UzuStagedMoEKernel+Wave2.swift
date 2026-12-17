import Foundation
import MLX

extension UzuStagedMoEKernel {
    private static let stagedGateUpPagedArenaKernel = MLXFast.metalKernel(
        name: "uzu_moe_staged_gate_up_paged_arena",
        inputNames: ["x", "w0", "w1", "w2", "w3", "smap", "chunks", "chunk_count", "bucketed_pairs", "dims"],
        outputNames: ["hidden"],
        source: UzuStagedMoEWave2MSL.stagedGateUpPagedArenaSource,
        header: UzuStagedMoEMSL.header + "\n" + PagedExpertArenaMSL.header + "\n",
        ensureRowContiguous: true
    )

    public static func stagedGateUpPagedArena(
        x: MLXArray,
        plan: UzuMoeBucketPlan,
        arenaChunks: [MLXArray],
        smap: MLXArray,
        hiddenDim: Int,
        pagedArena: Bool = true
    ) -> MLXArray {
        let batch = x.dim(0)
        let modelDim = x.dim(1)
        let topK = plan.expertIds.dim(1)
        guard Device.defaultDevice() == .gpu, arenaChunks.count == 4, batch > 0, hiddenDim > 0 else {
            return MLXArray.zeros([max(0, batch), max(1, topK), max(1, hiddenDim)], dtype: x.dtype)
        }
        let dims = MLXArray([UInt32(modelDim), UInt32(hiddenDim), UInt32(topK), 0, 0, 0, 0, 0])
        let hGroups = (hiddenDim + 3) / 4
        return stagedGateUpPagedArenaKernel(
            [
                contiguous(x).reshaped(batch, modelDim),
                padMin8U32(arenaChunks[0]),
                padMin8U32(arenaChunks[1]),
                padMin8U32(arenaChunks[2]),
                padMin8U32(arenaChunks[3]),
                padMin8U32(smap),
                plan.chunkTable.chunks,
                plan.chunkTable.chunkCount,
                plan.bucketedPairs,
                dims,
            ],
            template: [("T", x.dtype), ("PAGED_ARENA", pagedArena)],
            grid: (hGroups * 128, plan.chunkTable.maxChunks, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[batch, topK, hiddenDim]],
            outputDTypes: [x.dtype],
            initValue: 0
        )[0]
    }

    private static func padMin8U32(_ a: MLXArray) -> MLXArray {
        let flat = contiguous(a.dtype == .uint32 ? a : a.asType(.uint32)).reshaped(-1)
        return flat.size < 8 ? concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: .uint32)], axis: 0) : flat
    }
}

private enum UzuStagedMoEWave2MSL {
    static let stagedGateUpPagedArenaSource = """
        const uint model_dim = uzu_moe_u32(dims, 0ul);
        const uint hidden_dim = uzu_moe_u32(dims, 1ul);
        const uint top_k = uzu_moe_u32(dims, 2ul);
        const uint chunk_idx = threadgroup_position_in_grid.y;
        const uint active_chunks = uzu_moe_u32(chunk_count, 0ul);
        if (chunk_idx >= active_chunks) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint h = threadgroup_position_in_grid.x * 4u + sg;
        if (h >= hidden_dim) { return; }

        const uint expert = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul);
        const uint pair_start = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 1ul);
        const uint count = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 2ul);

        const uint slot_v = PAGED_ARENA ? uzu_moe_u32(smap, ulong(expert)) : 0u;
        if (PAGED_ARENA && slot_v == 0xFFFFFFFFu) { return; }
        device const uchar* exp_bytes = PAGED_ARENA
            ? arena_slot(slot_v, (device const uchar*)w0, (device const uchar*)w1, (device const uchar*)w2, (device const uchar*)w3)
            : ((device const uchar*)w0 + ulong(expert) * 2ul * ulong(hidden_dim) * ulong(model_dim) * sizeof(float));
        device const float* gate_base = (device const float*)exp_bytes;
        device const float* up_base = gate_base + ulong(hidden_dim) * ulong(model_dim);
        const ulong row_off = ulong(h) * ulong(model_dim);

        for (uint t0 = 0u; t0 < count; t0 += 8u) {
            const uint tb = min(8u, count - t0);
            uint tok[8], slot[8];
            float g_acc[8], u_acc[8];
            for (uint t = 0u; t < tb; ++t) {
                const uint packed_pair = uzu_moe_u32(bucketed_pairs, ulong(pair_start + t0 + t));
                tok[t] = packed_pair >> 8u;
                slot[t] = packed_pair & 0xFFu;
                g_acc[t] = 0.0f;
                u_acc[t] = 0.0f;
            }
            for (uint d = lane; d < model_dim; d += 32u) {
                const float gw = gate_base[row_off + ulong(d)];
                const float uw = up_base[row_off + ulong(d)];
                for (uint t = 0u; t < tb; ++t) {
                    const float xv = uzu_moe_f(x, ulong(tok[t]) * ulong(model_dim) + ulong(d));
                    g_acc[t] = fma(xv, gw, g_acc[t]);
                    u_acc[t] = fma(xv, uw, u_acc[t]);
                }
            }
            for (uint t = 0u; t < tb; ++t) {
                const float g_sum = simd_sum(g_acc[t]);
                const float u_sum = simd_sum(u_acc[t]);
                if (lane == 0u) {
                    const ulong dst = (ulong(tok[t]) * ulong(top_k) + ulong(slot[t])) * ulong(hidden_dim) + ulong(h);
                    hidden[dst] = uzu_moe_sat<T>(uzu_moe_silu(g_sum) * u_sum);
                }
            }
        }
        """
}
