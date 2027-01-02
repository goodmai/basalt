import Foundation
import MLX

public enum MoEWeightedSumKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let denseKernel = MLXFast.metalKernel(
        name: "basalt_moe_weighted_sum",
        inputNames: ["experts", "weights", "dims"],
        outputNames: ["out"],
        source: MoEWeightedSumMSL.denseSource,
        header: MoEWeightedSumMSL.header,
        ensureRowContiguous: true
    )

    private static let indexedKernel = MLXFast.metalKernel(
        name: "basalt_moe_weighted_sum_indexed",
        inputNames: ["expert_table", "indices", "weights", "dims"],
        outputNames: ["out"],
        source: MoEWeightedSumMSL.indexedSource,
        header: MoEWeightedSumMSL.header,
        ensureRowContiguous: true
    )

    public static func combine(
        expertOutputs: MLXArray,
        weights: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        guard expertOutputs.ndim >= 3,
              weights.ndim == expertOutputs.ndim - 1,
              expertOutputs.size > 0,
              weights.size > 0
        else {
            NativeKernelStatus.recordFallback(.moeWeightedSum, reason: "invalid_rank_or_empty")
            return referenceCombine(expertOutputs: expertOutputs, weights: weights)
        }
        let d = expertOutputs.dim(-1)
        let k = expertOutputs.dim(-2)
        let batch = expertOutputs.size / max(1, k * d)
        let leading = Array(expertOutputs.shape.dropLast(2))
        guard useMetal,
              Device.defaultDevice() == .gpu,
              batch > 0, k > 0, d > 0,
              weights.dim(-1) == k,
              weights.size == batch * k,
              supportedDTypes.contains(expertOutputs.dtype),
              supportedDTypes.contains(weights.dtype)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_shape_or_dtype" : "cpu_device"
            NativeKernelStatus.recordFallback(.moeWeightedSum, reason: reason)
            return referenceCombine(expertOutputs: expertOutputs, weights: weights)
        }
        let dims = MLXArray([Int32(batch), Int32(k), Int32(d), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let threads = 256
        let groupsX = (d + threads - 1) / threads
        let out = denseKernel(
            [expertOutputs.reshaped(batch, k, d), weights.reshaped(batch, k), dims],
            template: [("T", expertOutputs.dtype)],
            grid: (groupsX * threads, batch, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, d]],
            outputDTypes: [expertOutputs.dtype]
        )[0]
        NativeKernelStatus.recordMetalHit(.moeWeightedSum)
        return out.reshaped(leading + [d])
    }

    public static func combineIndexed(
        expertTable: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        guard expertTable.ndim == 2,
              indices.ndim >= 2,
              indices.shape == weights.shape,
              expertTable.size > 0,
              indices.size > 0
        else {
            NativeKernelStatus.recordFallback(.moeWeightedSum, reason: "invalid_indexed_shape")
            return referenceCombineIndexed(expertTable: expertTable, indices: indices, weights: weights)
        }
        let numExperts = expertTable.dim(0)
        let d = expertTable.dim(1)
        let k = indices.dim(-1)
        let batch = indices.size / max(1, k)
        let leading = Array(indices.shape.dropLast())
        guard useMetal,
              Device.defaultDevice() == .gpu,
              batch > 0, k > 0, d > 0,
              supportedDTypes.contains(expertTable.dtype),
              supportedDTypes.contains(weights.dtype)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_indexed_dtype" : "cpu_device"
            NativeKernelStatus.recordFallback(.moeWeightedSum, reason: reason)
            return referenceCombineIndexed(expertTable: expertTable, indices: indices, weights: weights)
        }
        let dims = MLXArray([Int32(batch), Int32(k), Int32(d), Int32(numExperts), Int32(0), Int32(0), Int32(0), Int32(0)])
        let threads = 256
        let groupsX = (d + threads - 1) / threads
        let out = indexedKernel(
            [expertTable, indices.reshaped(batch, k).asType(.int32), weights.reshaped(batch, k), dims],
            template: [("T", expertTable.dtype)],
            grid: (groupsX * threads, batch, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, d]],
            outputDTypes: [expertTable.dtype]
        )[0]
        NativeKernelStatus.recordMetalHit(.moeWeightedSum)
        return out.reshaped(leading + [d])
    }

    public static func referenceCombine(expertOutputs: MLXArray, weights: MLXArray) -> MLXArray {
        let w = expandedDimensions(weights.asType(.float32), axis: -1)
        let e = expertOutputs.asType(.float32)
        let finite = isFinite(e) .&& isFinite(w)
        let terms = MLX.where(finite, e * w, MLXArray(Float(0)))
        return sum(terms, axis: -2).asType(expertOutputs.dtype)
    }

    public static func referenceCombineIndexed(
        expertTable: MLXArray,
        indices: MLXArray,
        weights: MLXArray
    ) -> MLXArray {
        let gathered = expertTable.take(indices.asType(.int32), axis: 0)
        return referenceCombine(expertOutputs: gathered, weights: weights)
    }

    public static func combineAndRMSNorm(
        expertOutputs: MLXArray,
        weights: MLXArray,
        residual: MLXArray,
        normWeight: MLXArray,
        eps: Float = 1e-6,
        useMetal: Bool = true
    ) -> BasaltMoECombineRMSNormOutput {
        BasaltGemvRMSNormKernel.moeCombineAndRMSNorm(
            expertOutputs: expertOutputs, weights: weights, residual: residual,
            normWeight: normWeight, eps: eps, useMetal: useMetal
        )
    }
}

enum MoEWeightedSumMSL {
    static let header = """
        #include <metal_math>

        template <typename P>
        inline float mws_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int mws_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        inline bool mws_is_finite(float x) {
            return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
        }
        """

    static let denseSource = """
        const ulong d = ulong(thread_position_in_grid.x);
        const ulong b = ulong(threadgroup_position_in_grid.y);
        const int K = mws_load_i(dims, 1ul);
        const int D = mws_load_i(dims, 2ul);
        if (d >= ulong(D)) { return; }

        const ulong d_u = ulong(D);
        const ulong k_u = ulong(K);
        const ulong w_base = b * k_u;
        const ulong e_batch_base = b * k_u * d_u;

        float acc = 0.0f;
        for (int base = 0; base < K; base += 16) {
            const int chunk = min(16, K - base);
            float wk_buf[16];
            float ev_buf[16];
            for (int j = 0; j < chunk; ++j) {
                const ulong ku = ulong(base + j);
                wk_buf[j] = mws_load_f(weights, w_base + ku);
                ev_buf[j] = mws_load_f(experts, e_batch_base + ku * d_u + d);
            }
            for (int j = 0; j < chunk; ++j) {
                if (mws_is_finite(wk_buf[j]) && mws_is_finite(ev_buf[j])) {
                    acc = fma(wk_buf[j], ev_buf[j], acc);
                }
            }
        }
        out[b * d_u + d] = static_cast<T>(acc);
        """

    static let indexedSource = """
        const ulong d = ulong(thread_position_in_grid.x);
        const ulong b = ulong(threadgroup_position_in_grid.y);
        const int K = mws_load_i(dims, 1ul);
        const int D = mws_load_i(dims, 2ul);
        const int E = mws_load_i(dims, 3ul);
        if (d >= ulong(D)) { return; }

        const ulong d_u = ulong(D);
        const ulong k_u = ulong(K);
        const ulong bk_base = b * k_u;

        float acc = 0.0f;
        for (int base = 0; base < K; base += 16) {
            const int chunk = min(16, K - base);
            int idx_buf[16];
            float wk_buf[16];
            float ev_buf[16];
            for (int j = 0; j < chunk; ++j) {
                const ulong ku = ulong(base + j);
                idx_buf[j] = mws_load_i(indices, bk_base + ku);
                wk_buf[j] = mws_load_f(weights, bk_base + ku);
            }
            for (int j = 0; j < chunk; ++j) {
                const int e_idx = idx_buf[j];
                ev_buf[j] = (e_idx >= 0 && e_idx < E) ? mws_load_f(expert_table, ulong(e_idx) * d_u + d) : 0.0f;
            }
            for (int j = 0; j < chunk; ++j) {
                if (idx_buf[j] >= 0 && idx_buf[j] < E && mws_is_finite(wk_buf[j]) && mws_is_finite(ev_buf[j])) {
                    acc = fma(wk_buf[j], ev_buf[j], acc);
                }
            }
        }
        out[b * d_u + d] = static_cast<T>(acc);
        """
}
