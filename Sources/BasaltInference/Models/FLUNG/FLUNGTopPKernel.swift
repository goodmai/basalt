import Foundation
import MLX

package enum FLUNGTopPKernel {
    package static let topK = 64
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let kernel = makeKernel()

    package static func canUse(logits: MLXArray) -> Bool {
        guard Device.defaultDevice() == .gpu,
              logits.ndim == 3,
              logits.dim(0) == 1,
              logits.dim(1) > 0,
              logits.dim(2) >= topK * 2,
              supportedDTypes.contains(logits.dtype)
        else { return false }
        return true
    }

    package struct Output {
        package let topIndices: MLXArray
        package let topWeights: MLXArray
        package let argmaxIds: MLXArray
        package let top1Probs: MLXArray
        package let overflow: MLXArray
    }

    package static func run(logits: MLXArray, temperature: Float, topP: Float) -> Output {
        let length = logits.dim(1)
        let vocab = logits.dim(2)
        let safeTemp = Swift.max(temperature, Float(1e-4))
        let effectiveTopP: Float = (topP > 0 && topP < 1.0) ? topP : 1.0
        let params = MLXArray([Float(1.0) / safeTemp, effectiveTopP, 0, 0, 0, 0, 0, 0])
        let out = kernel(
            [logits.reshaped(length, vocab), params],
            template: [("T", logits.dtype), ("K", topK)],
            grid: (length * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, length, topK], [1, length, topK], [length], [length], [length]],
            outputDTypes: [.uint32, .float32, .uint32, .float32, .uint32]
        )
        return Output(
            topIndices: out[0],
            topWeights: out[1],
            argmaxIds: out[2],
            top1Probs: out[3],
            overflow: out[4]
        )
    }

    private static func makeKernel() -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "flung_topp_sparse_confidence",
            inputNames: ["logits", "params"],
            outputNames: ["top_idx", "top_w", "argmax_id", "top1_prob", "overflow"],
            source: FLUNGTopPMetal.source,
            header: "#include <metal_math>\n",
            ensureRowContiguous: true
        )
    }
}

private enum FLUNGTopPMetal {
    static let source = """
        const int64_t row = int64_t(threadgroup_position_in_grid.x);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int64_t V = int64_t(logits_shape[1]);
        const float inv_temp = params[0];
        const float top_p = params[1];
        constexpr float kLog2E = 1.4426950408889634f;
        const device T* row_ptr = logits + row * V;

        float local_max = -INFINITY;
        uint local_arg = 0;
        for (int64_t i = tid; i < V; i += 256) {
          float v = float(row_ptr[i]);
          if (v > local_max) { local_max = v; local_arg = uint(i); }
        }
        float sg_max = simd_max(local_max);
        uint sg_arg = simd_min(local_max == sg_max ? local_arg : 0xFFFFFFFFu);
        threadgroup float sh_max[8];
        threadgroup uint sh_arg[8];
        if (lane == 0) { sh_max[sg] = sg_max; sh_arg[sg] = sg_arg; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_max = -INFINITY;
        uint g_arg = 0;
        for (int s = 0; s < 8; ++s) {
          if (sh_max[s] > g_max || (sh_max[s] == g_max && sh_arg[s] < g_arg)) {
            g_max = sh_max[s]; g_arg = sh_arg[s];
          }
        }
        if (tid == 0) { argmax_id[row] = g_arg; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_sum = 0.0f;
        uint local_eligible = 0u;
        float top_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint top_i[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        float evicted_max = -INFINITY;
        for (int64_t i = tid; i < V; i += 256) {
          float v = float(row_ptr[i]);
          float scaled = (v - g_max) * inv_temp;
          if (scaled > -80.0f) {
            local_eligible += 1u;
            local_sum += exp2(scaled * kLog2E);
            if (v > top_v[3]) {
              evicted_max = max(evicted_max, top_v[3]);
              top_v[3] = v; top_i[3] = uint(i);
              for (int k = 3; k > 0 && (top_v[k] > top_v[k - 1] || (top_v[k] == top_v[k - 1] && top_i[k] < top_i[k - 1])); --k) {
                float tv = top_v[k - 1]; top_v[k - 1] = top_v[k]; top_v[k] = tv;
                uint ti = top_i[k - 1]; top_i[k - 1] = top_i[k]; top_i[k] = ti;
              }
            } else {
              evicted_max = max(evicted_max, v);
            }
          }
        }
        float sg_sum = simd_sum(local_sum);
        float sg_evicted = simd_max(evicted_max);
        uint sg_eligible = simd_sum(local_eligible);
        threadgroup float sh_evicted[8];
        threadgroup uint sh_eligible[8];
        if (lane == 0) {
          sh_max[sg] = sg_sum;
          sh_evicted[sg] = sg_evicted;
          sh_eligible[sg] = sg_eligible;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_exp = 0.0f;
        float g_evicted = -INFINITY;
        uint g_eligible = 0u;
        for (int s = 0; s < 8; ++s) {
          total_exp += sh_max[s];
          g_evicted = max(g_evicted, sh_evicted[s]);
          g_eligible += sh_eligible[s];
        }
        float inv_total = total_exp > 0.0f ? metal::precise::divide(1.0f, total_exp) : 0.0f;
        if (tid == 0) { top1_prob[row] = inv_total; }

        threadgroup float cand_v[8];
        threadgroup uint cand_i[8];
        threadgroup float out_w_buf[K];
        threadgroup uint out_i_buf[K];
        threadgroup float sh_kept_sum;
        threadgroup uint done_flag;
        if (tid < K) {
          out_i_buf[tid] = g_arg;
          out_w_buf[tid] = 0.0f;
        }
        if (tid == 0) { done_flag = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int ptr = 0;
        float cum = 0.0f;
        float kept_sum = 0.0f;
        float cutoff_val = -INFINITY;
        bool reached_top_p = false;
        bool exhausted = false;
        for (int slot = 0; slot < K; ++slot) {
          bool has_cand = (ptr < 4 && top_i[ptr] != 0xFFFFFFFFu);
          float bv = has_cand ? top_v[ptr] : -INFINITY;
          uint bi = has_cand ? top_i[ptr] : 0xFFFFFFFFu;
          float sm = simd_max(bv);
          uint si = simd_min(bv == sm ? bi : 0xFFFFFFFFu);
          if (lane == 0) { cand_v[sg] = sm; cand_i[sg] = si; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float bm = -INFINITY;
          uint wi = 0xFFFFFFFFu;
          for (int s = 0; s < 8; ++s) {
            if (cand_v[s] > bm || (cand_v[s] == bm && cand_i[s] < wi)) {
              bm = cand_v[s]; wi = cand_i[s];
            }
          }
          if (has_cand && top_i[ptr] == wi) { ptr += 1; }
          if (tid == 0) {
            if (wi == 0xFFFFFFFFu) {
              exhausted = true;
              done_flag = 1u;
            } else if (top_p < 1.0f && reached_top_p && bm < cutoff_val) {
              done_flag = 1u;
            } else {
              float p = exp2(((bm - g_max) * inv_temp) * kLog2E) * inv_total;
              out_i_buf[slot] = wi;
              out_w_buf[slot] = p;
              kept_sum += p;
              cum += p;
              cutoff_val = bm;
              if (top_p < 1.0f && cum >= top_p) {
                reached_top_p = true;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (done_flag != 0u) { break; }
        }
        if (tid == 0) {
          bool all_fit = (exhausted || g_eligible <= uint(K)) && (g_evicted == -INFINITY);
          bool covered = (top_p >= 1.0f)
              ? all_fit
              : (all_fit || (reached_top_p && done_flag != 0u && (g_evicted == -INFINITY || cutoff_val > g_evicted)));
          sh_kept_sum = kept_sum;
          overflow[row] = covered ? 0u : 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < K) {
          float total_kept = sh_kept_sum;
          float norm = total_kept > 1e-12f ? metal::precise::divide(1.0f, total_kept) : 1.0f;
          top_idx[row * int64_t(K) + int64_t(tid)] = out_i_buf[tid];
          top_w[row * int64_t(K) + int64_t(tid)] = out_w_buf[tid] * norm;
        }
        """
}
