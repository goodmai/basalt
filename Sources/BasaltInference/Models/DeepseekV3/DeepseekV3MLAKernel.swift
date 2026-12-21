import Foundation
import MLX

package enum DeepseekV3MoEGateKernel {
    package static let disableEnvKey = "BASALT_DISABLE_DEEPSEEK_V3_FAST_DECODE"
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package static let isDisabled: Bool = ProcessInfo.processInfo.environment[disableEnvKey] == "1"
    private static let topKKernel = makeTopKKernel()

    package static func canUse(logits: MLXArray, bias: MLXArray, nGroup: Int, topK: Int) -> Bool {
        guard !isDisabled,
              Device.defaultDevice() == .gpu,
              nGroup <= 1,
              logits.ndim >= 2,
              supportedDTypes.contains(logits.dtype),
              supportedDTypes.contains(bias.dtype)
        else { return false }
        let experts = logits.dim(-1)
        let rows = logits.size / max(1, experts)
        return rows > 0 && experts >= 8 && experts <= 128 && bias.shape == [experts] && topK >= 1 && topK <= 8 && topK <= experts
    }

    package static func makeParams(routedScalingFactor: Float, normTopkProb: Bool) -> MLXArray {
        let arr = MLXArray([routedScalingFactor, normTopkProb ? Float(1) : Float(0), 0, 0, 0, 0, 0, 0])
        eval(arr)
        return arr
    }

    package static func run(
        logits: MLXArray,
        bias: MLXArray,
        topK: Int,
        normTopkProb: Bool,
        routedScalingFactor: Float,
        params: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let experts = logits.dim(-1)
        let leading = Array(logits.shape.dropLast())
        let rows = logits.size / experts
        let resolvedParams = params ?? MLXArray([routedScalingFactor, normTopkProb ? Float(1) : Float(0), 0, 0, 0, 0, 0, 0])
        let out = topKKernel(
            [logits.reshaped(rows, experts), bias, resolvedParams],
            template: [("T", logits.dtype), ("TB", bias.dtype), ("E", experts), ("K", topK)],
            grid: (32, rows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, topK], [rows, topK]],
            outputDTypes: [.uint32, .float32]
        )
        let outShape = leading + [topK]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape))
    }

    private static func makeTopKKernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "deepseek_v3_moe_gate_topk",
            inputNames: ["logits", "bias", "params"],
            outputNames: ["out_indices", "out_scores"],
            source: DeepseekV3MoEMetal.topKSource,
            header: "#include <metal_math>\n",
            ensureRowContiguous: true
        )
    }
}

private enum DeepseekV3MoEMetal {
    static let topKSource = """
        const int lane = int(thread_index_in_simdgroup);
        const int64_t row = int64_t(thread_position_in_grid.y);
        constexpr int N_PER_LANE = (E + 31) / 32;

        float orig[N_PER_LANE];
        float biased[N_PER_LANE];
        for (int j = 0; j < N_PER_LANE; ++j) {
          const int e = lane + j * 32;
          if (e < E) {
            const float x = float(logits[row * int64_t(E) + int64_t(e)]);
            const float small = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            const float sig = (x < 0.0f) ? small : 1.0f - small;
            orig[j] = sig;
            biased[j] = sig + float(bias[e]);
          } else {
            orig[j] = 0.0f;
            biased[j] = -INFINITY;
          }
        }

        uint picked_idx[K];
        float picked_w[K];
        float sum_w = 0.0f;

        for (int slot = 0; slot < K; ++slot) {
          float best_v = -INFINITY;
          uint best_e = 0xFFFFFFFFu;
          int best_j = -1;
          for (int j = 0; j < N_PER_LANE; ++j) {
            const int e = lane + j * 32;
            if (e < E && biased[j] > best_v) {
              best_v = biased[j];
              best_e = uint(e);
              best_j = j;
            }
          }
          const float global_max = simd_max(best_v);
          const uint cand_e = (best_j >= 0 && best_v == global_max) ? best_e : 0xFFFFFFFFu;
          const uint win_e = simd_min(cand_e);
          const float contrib = (best_j >= 0 && best_e == win_e) ? orig[best_j] : 0.0f;
          const float win_w = simd_sum(contrib);
          if (best_j >= 0 && best_e == win_e) {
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
          const float divisor = renorm && sum_w > 0.0f ? sum_w : 1.0f;
          for (int slot = 0; slot < K; ++slot) {
            out_indices[row * int64_t(K) + int64_t(slot)] = picked_idx[slot];
            out_scores[row * int64_t(K) + int64_t(slot)] = (picked_w[slot] / divisor) * scale;
          }
        }
        """
}
