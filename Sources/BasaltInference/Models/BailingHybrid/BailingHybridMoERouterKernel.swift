import BasaltCore
import Foundation
import MLX

package enum BailingHybridMoERouterKernel {
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package static let maxExperts = 256
    package static let maxGroups = 16
    package static let maxTopK = 16

    package static func canUse(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: BailingHybridRouter.Config,
        expertMask: MLXArray?
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              expertMask == nil,
              logits.ndim >= 2,
              supportedDTypes.contains(logits.dtype)
        else { return false }
        let experts = logits.dim(-1)
        let rows = experts > 0 ? logits.size / experts : 0
        guard rows > 0, rows <= Int(Int32.max),
              experts >= 1, experts <= maxExperts,
              config.nGroup >= 1, config.nGroup <= maxGroups,
              experts.isMultiple(of: config.nGroup),
              config.topkGroup >= 1, config.topkGroup <= config.nGroup,
              config.topK >= 1, config.topK <= min(maxTopK, config.topkGroup * (experts / config.nGroup))
        else { return false }
        if config.enableExpertBias, let expertBias {
            return expertBias.shape == [experts] && supportedDTypes.contains(expertBias.dtype)
        }
        return true
    }

    package static func makeParams(_ config: BailingHybridRouter.Config, hasBias: Bool) -> MLXArray {
        let arr = MLXArray([
            config.routedScalingFactor,
            config.normTopkProb ? Float(1) : Float(0),
            (config.enableExpertBias && hasBias) ? Float(1) : Float(0),
            0, 0, 0, 0, 0,
        ])
        eval(arr)
        return arr
    }

    package static func run(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: BailingHybridRouter.Config,
        params: MLXArray? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        let experts = logits.dim(-1)
        let leading = Array(logits.shape.dropLast())
        let rows = logits.size / experts
        let useBias = config.enableExpertBias && expertBias != nil
        let resolvedBias: MLXArray = if useBias, let expertBias {
            expertBias
        } else {
            MLXArray.zeros([8], dtype: .float32)
        }
        let resolvedParams = params ?? MLXArray([
            config.routedScalingFactor,
            config.normTopkProb ? Float(1) : Float(0),
            useBias ? Float(1) : Float(0),
            0, 0, 0, 0, 0,
        ])
        let out = bailingMoERouterKernel(
            [logits.reshaped(rows, experts), resolvedBias, resolvedParams],
            template: [
                ("T", logits.dtype),
                ("TB", resolvedBias.dtype),
                ("E", experts),
                ("K", config.topK),
                ("NG", config.nGroup),
                ("TKG", config.topkGroup),
            ],
            grid: (32, rows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, config.topK], [rows, config.topK]],
            outputDTypes: [.int32, .float32]
        )
        let outShape = leading + [config.topK]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape))
    }
}

private enum BailingHybridMoERouterMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline bool basalt_bhr_is_nan(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        }
        """

    static let source = """
        const int lane = int(thread_index_in_simdgroup);
        const int64_t row = int64_t(thread_position_in_grid.y);
        constexpr int N_PER_LANE = (E + 31) / 32;
        constexpr int EPG = E / NG;
        const bool use_bias = (params[2] > 0.5f);

        float orig[N_PER_LANE];
        float biased[N_PER_LANE];
        uint active_mask = 0u;
        for (int j = 0; j < N_PER_LANE; ++j) {
            const int e = lane + j * 32;
            if (e < E) {
                const float x = float(logits[row * int64_t(E) + int64_t(e)]);
                const bool x_nan = basalt_bhr_is_nan(x);
                const float clamped_abs = metal::min(metal::abs(x), 88.0f);
                const float small = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(clamped_abs));
                const float sig = x_nan ? 0.0f : ((x < 0.0f) ? small : 1.0f - small);
                const float b_val = use_bias ? float(bias[e]) : 0.0f;
                const bool b_nan = basalt_bhr_is_nan(b_val);
                orig[j] = sig;
                biased[j] = (x_nan || b_nan) ? -INFINITY : (sig + b_val);
                active_mask |= (1u << uint(j));
            } else {
                orig[j] = 0.0f;
                biased[j] = -INFINITY;
            }
        }

        if (NG > TKG) {
            float g_scores[NG];
            for (int g = 0; g < NG; ++g) {
                const int g_lo = g * EPG;
                const int g_hi = g_lo + EPG;
                float best1 = -INFINITY;
                int best1_e = 2147483647;
                for (int j = 0; j < N_PER_LANE; ++j) {
                    const int e = lane + j * 32;
                    if (e >= g_lo && e < g_hi && (best1_e == 2147483647 || biased[j] > best1)) {
                        best1 = biased[j];
                        best1_e = e;
                    }
                }
                const float max1 = simd_max(best1);
                const int cand1 = (best1_e < 2147483647 && best1 == max1) ? best1_e : 2147483647;
                const int win1 = simd_min(cand1);
                float score_g = max1;
                if (EPG >= 2) {
                    float best2 = -INFINITY;
                    bool has2 = false;
                    for (int j = 0; j < N_PER_LANE; ++j) {
                        const int e = lane + j * 32;
                        if (e >= g_lo && e < g_hi && e != win1 && (!has2 || biased[j] > best2)) {
                            best2 = biased[j];
                            has2 = true;
                        }
                    }
                    const float max2 = simd_max(best2);
                    score_g = (max1 == -INFINITY || max2 == -INFINITY) ? -INFINITY : (max1 + max2);
                }
                g_scores[g] = score_g;
            }
            uint kept_groups = 0u;
            for (int sel = 0; sel < TKG; ++sel) {
                float best_g = -INFINITY;
                int best_idx = -1;
                for (int g = 0; g < NG; ++g) {
                    if (((kept_groups >> uint(g)) & 1u) == 0u && (best_idx < 0 || g_scores[g] > best_g)) {
                        best_g = g_scores[g];
                        best_idx = g;
                    }
                }
                if (best_idx >= 0) {
                    kept_groups |= (1u << uint(best_idx));
                }
            }
            for (int j = 0; j < N_PER_LANE; ++j) {
                const int e = lane + j * 32;
                if (e < E && ((kept_groups >> uint(e / EPG)) & 1u) == 0u) {
                    biased[j] = -INFINITY;
                    active_mask &= ~(1u << uint(j));
                }
            }
        }

        int picked_idx[K];
        float picked_w[K];
        float sum_w = 0.0f;
        for (int slot = 0; slot < K; ++slot) {
            float best_v = -INFINITY;
            int best_e = 2147483647;
            int best_j = -1;
            for (int j = 0; j < N_PER_LANE; ++j) {
                if (((active_mask >> uint(j)) & 1u) != 0u) {
                    const int e = lane + j * 32;
                    if (best_j < 0 || biased[j] > best_v) {
                        best_v = biased[j];
                        best_e = e;
                        best_j = j;
                    }
                }
            }
            const float global_max = simd_max(best_v);
            const int cand_e = (best_j >= 0 && as_type<uint>(best_v) == as_type<uint>(global_max)) ? best_e : 2147483647;
            const int raw_win = simd_min(cand_e);
            const int win_e = (raw_win >= 0 && raw_win < E) ? raw_win : slot;
            const float contrib = (best_j >= 0 && best_e == win_e) ? orig[best_j] : 0.0f;
            const float win_w = simd_sum(contrib);
            if (best_j >= 0 && best_e == win_e) {
                active_mask &= ~(1u << uint(best_j));
                biased[best_j] = -INFINITY;
            }
            if (lane == 0) {
                picked_idx[slot] = win_e;
                picked_w[slot] = win_w;
                sum_w += win_w;
            }
        }

        if (lane == 0) {
            const float scale = params[0];
            const bool renorm = (params[1] > 0.5f) && (K > 1);
            const float divisor = renorm ? (sum_w + 1e-20f) : 1.0f;
            for (int slot = 0; slot < K; ++slot) {
                const int64_t idx = row * int64_t(K) + int64_t(slot);
                out_indices[idx] = picked_idx[slot];
                out_weights[idx] = metal::precise::divide(picked_w[slot], divisor) * scale;
            }
        }
        """
}

private let bailingMoERouterKernel = MLXFast.metalKernel(
    name: "bailing_hybrid_moe_router_noaux_tc",
    inputNames: ["logits", "bias", "params"],
    outputNames: ["out_indices", "out_weights"],
    source: BailingHybridMoERouterMSL.source,
    header: BailingHybridMoERouterMSL.header,
    ensureRowContiguous: true
)
