import Foundation
import MLX

extension FusedMoERouterKernel {
    private static let deterministicRouterKernel = MLXFast.metalKernel(
        name: "basalt_moe_router_topk_det",
        inputNames: ["logits"],
        outputNames: ["out_indices", "out_weights"],
        source: FusedMoERouterWave2MSL.source,
        header: BasaltMetalSubstrate.noContractPragma
            + "#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + FusedMoERouterWave2MSL.header,
        ensureRowContiguous: true
    )

    private static let fastRouterKernel = MLXFast.metalKernel(
        name: "basalt_moe_router_topk_fast",
        inputNames: ["logits"],
        outputNames: ["out_indices", "out_weights"],
        source: FusedMoERouterWave2MSL.source,
        header: "#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + FusedMoERouterWave2MSL.header,
        ensureRowContiguous: true
    )

    public static func routeDeterministic(
        _ logits: MLXArray,
        k: Int,
        normTopkProb: Bool = true,
        softmaxBeforeTopK: Bool = true,
        deterministic: Bool = true,
        reverseButterflyProbe: Bool = false
    ) -> FusedMoERouterOutput {
        let experts = logits.ndim > 0 ? logits.dim(-1) : 0
        let clampedK = min(max(0, k), experts)
        let leading = Array(logits.shape.dropLast())
        let rows = experts > 0 ? logits.size / experts : 0
        let outShape = leading + [clampedK]
        let outType: DType = dtypes.contains(logits.dtype) ? logits.dtype : .float32
        guard rows > 0, clampedK > 0, supports(logits, k: clampedK) else {
            return reference(
                logits, k: clampedK, normTopkProb: normTopkProb,
                softmaxBeforeTopK: softmaxBeforeTopK, weightDType: outType)
        }
        let rowsPerGroup = min(rows, 4)
        let paddedRows = ((rows + rowsPerGroup - 1) / rowsPerGroup) * rowsPerGroup
        let kernel = deterministic ? deterministicRouterKernel : fastRouterKernel
        let raw = kernel(
            [logits.reshaped(rows, experts)],
            template: [
                ("OUT_T", outType),
                ("K", clampedK),
                ("NORM_TOPK", normTopkProb),
                ("SOFTMAX_FIRST", softmaxBeforeTopK),
                ("PER_LANE", perLane(experts)),
                ("REV_BUTTERFLY", reverseButterflyProbe),
            ],
            grid: (32, paddedRows, 1),
            threadGroup: (32, rowsPerGroup, 1),
            outputShapes: [[rows, clampedK], [rows, clampedK]],
            outputDTypes: [.int32, outType]
        )
        return FusedMoERouterOutput(indices: raw[0].reshaped(outShape), weights: raw[1].reshaped(outShape))
    }
}

private enum FusedMoERouterWave2MSL {
    static let header = """
        inline float det_simd_max(float v) {
            for (ushort o = 16; o > 0; o >>= 1) {
                v = metal::max(v, simd_shuffle_xor(v, o));
            }
            return v;
        }
        inline int det_simd_min(int v) {
            for (ushort o = 16; o > 0; o >>= 1) {
                v = metal::min(v, simd_shuffle_xor(v, o));
            }
            return v;
        }
        """

    static let source = """
        constexpr int MAX_IDX = 2147483647;
        const int lane = int(thread_index_in_simdgroup);
        const int row = int(thread_position_in_grid.y);
        const int M_rows = int(logits_shape[0]);
        const int V = int(logits_shape[1]);
        if (row >= M_rows) { return; }

        float vals[PER_LANE];
        uint active_mask = 0u;
        float lane_max = -INFINITY;
        const size_t base = size_t(row) * size_t(V);
        #pragma unroll
        for (int slot = 0; slot < PER_LANE; slot++) {
            const int col = lane + 32 * slot;
            if (col < V) {
                const float raw = float(logits[base + size_t(col)]);
                const float clean = isnan(raw) ? -INFINITY : raw;
                vals[slot] = clean;
                active_mask |= (1u << uint(slot));
                lane_max = max(lane_max, clean);
            } else {
                vals[slot] = -INFINITY;
            }
        }

        float row_max = -INFINITY;
        float row_sum = 0.0f;
        if (SOFTMAX_FIRST) {
            row_max = det_simd_max(lane_max);
            float lane_exp = 0.0f;
            if (row_max == INFINITY) {
                #pragma unroll
                for (int slot = 0; slot < PER_LANE; slot++) {
                    if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] == INFINITY) {
                        lane_exp += 1.0f;
                    }
                }
            } else if (row_max > -INFINITY) {
                #pragma unroll
                for (int slot = 0; slot < PER_LANE; slot++) {
                    if (((active_mask >> uint(slot)) & 1u) != 0u) {
                        lane_exp += metal::precise::exp(vals[slot] - row_max);
                    }
                }
            }
            row_sum = basalt_det_simd_sum(lane_exp, REV_BUTTERFLY);
        }

        float top_max = -INFINITY;
        float my_top_val = -INFINITY;
        int my_top_idx = MAX_IDX;
        for (int r = 0; r < K; r++) {
            float lane_best = -INFINITY;
            #pragma unroll
            for (int slot = 0; slot < PER_LANE; slot++) {
                if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] > lane_best) {
                    lane_best = vals[slot];
                }
            }
            const float win_val = det_simd_max(lane_best);
            int lane_win_idx = MAX_IDX;
            #pragma unroll
            for (int slot = 0; slot < PER_LANE; slot++) {
                if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] == win_val) {
                    const int col = lane + 32 * slot;
                    if (col < lane_win_idx) { lane_win_idx = col; }
                }
            }
            const int win_idx = det_simd_min(lane_win_idx);
            if (win_idx < V && lane == (win_idx & 31)) {
                active_mask &= ~(1u << uint(win_idx >> 5));
            }
            if (r == 0) { top_max = win_val; }
            if (lane == r) { my_top_val = win_val; my_top_idx = win_idx; }
        }

        float my_prob = 0.0f;
        if (SOFTMAX_FIRST) {
            if (lane < K) {
                if (row_max == INFINITY) {
                    my_prob = (my_top_val == INFINITY && row_sum > 0.0f) ? metal::precise::divide(1.0f, row_sum) : 0.0f;
                } else if (row_max > -INFINITY && row_sum > 0.0f) {
                    my_prob = metal::precise::divide(metal::precise::exp(my_top_val - row_max), row_sum);
                } else {
                    my_prob = metal::precise::divide(1.0f, float(V));
                }
            }
            if (NORM_TOPK) {
                const float p_sum = basalt_det_simd_sum(my_prob, REV_BUTTERFLY);
                if (lane < K) {
                    my_prob = (p_sum > 0.0f) ? metal::precise::divide(my_prob, p_sum) : 0.0f;
                }
            }
        } else {
            if (lane < K) {
                if (top_max == INFINITY) {
                    my_prob = (my_top_val == INFINITY) ? 1.0f : 0.0f;
                } else if (top_max > -INFINITY) {
                    my_prob = metal::precise::exp(my_top_val - top_max);
                } else {
                    my_prob = 1.0f;
                }
            }
            const float top_sum = basalt_det_simd_sum(my_prob, REV_BUTTERFLY);
            if (lane < K) {
                my_prob = (top_sum > 0.0f) ? metal::precise::divide(my_prob, top_sum) : 0.0f;
            }
        }

        if (lane < K) {
            const size_t out_idx = size_t(row) * size_t(K) + size_t(lane);
            out_indices[out_idx] = my_top_idx;
            out_weights[out_idx] = static_cast<OUT_T>(my_prob);
        }
        """
}
