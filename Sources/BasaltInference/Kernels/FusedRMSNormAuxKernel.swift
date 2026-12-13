import Foundation
import MLX

public struct FusedRMSNormAuxOutput {
    public let normalized: MLXArray
    public let preNormHidden: MLXArray
}

public enum FusedRMSNormAuxKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_fused_rmsnorm_aux",
        inputNames: ["x", "residual", "weight", "params", "dims"],
        outputNames: ["normalized", "pre_norm_hidden"],
        source: FusedRMSNormAuxMSL.source,
        header: FusedRMSNormAuxMSL.header,
        ensureRowContiguous: true
    )

    public static func forward(
        _ x: MLXArray,
        residual: MLXArray? = nil,
        weight: MLXArray,
        eps: Float = 1e-5,
        useMetal: Bool = true
    ) -> FusedRMSNormAuxOutput {
        let d = x.ndim > 0 ? x.dim(-1) : 0
        let rows = d > 0 ? x.size / d : 0
        let residualOK = residual.map { $0.shape == x.shape && $0.dtype == x.dtype } ?? true
        guard useMetal,
              Device.defaultDevice() == .gpu,
              rows > 0, d > 0,
              residualOK,
              weight.ndim == 1,
              weight.dim(0) == d,
              supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(weight.dtype),
              eps.isFinite, eps >= 0
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_rmsnorm_aux" : "cpu_device"
            NativeKernelStatus.recordFallback(.fusedRMSNormAux, reason: reason)
            return reference(x, residual: residual, weight: weight, eps: eps)
        }
        let hasResidual: Int32 = residual != nil ? 1 : 0
        let resInput = (residual ?? x).reshaped(rows, d)
        let params = MLXArray([eps, Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0)])
        let dims = MLXArray([Int32(rows), Int32(d), hasResidual, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = kernel(
            [x.reshaped(rows, d), resInput, weight, params, dims],
            template: [("T", x.dtype)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, d], [rows, d]],
            outputDTypes: [x.dtype, x.dtype]
        )
        NativeKernelStatus.recordMetalHit(.fusedRMSNormAux)
        return FusedRMSNormAuxOutput(
            normalized: out[0].reshaped(x.shape),
            preNormHidden: out[1].reshaped(x.shape)
        )
    }

    public static func reference(
        _ x: MLXArray,
        residual: MLXArray? = nil,
        weight: MLXArray,
        eps: Float = 1e-5
    ) -> FusedRMSNormAuxOutput {
        let preNorm = residual.map { (x.asType(.float32) + $0.asType(.float32)).asType(x.dtype) } ?? x
        let preF = preNorm.asType(.float32)
        let invRms = rsqrt(mean(preF * preF, axis: -1, keepDims: true) + eps)
        let normed = (preF * invRms * weight.asType(.float32)).asType(x.dtype)
        return FusedRMSNormAuxOutput(normalized: normed, preNormHidden: preNorm)
    }
}

enum FusedRMSNormAuxMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float rna_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int rna_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }
        """

    static let source = """
        constexpr int THREADS = 256;
        constexpr int SIMDGROUPS = 8;

        const ulong row = ulong(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);

        const int D = rna_load_i(dims, 1ul);
        const int has_res = rna_load_i(dims, 2ul);
        const float eps = rna_load_f(params, 0ul);
        const ulong row_base = row * ulong(D);

        float local_sq = 0.0f;
        for (ulong col = ulong(tid); col < ulong(D); col += ulong(THREADS)) {
            const ulong idx = row_base + col;
            float h = rna_load_f(x, idx);
            if (has_res != 0) { h += rna_load_f(residual, idx); }
            const T stored = static_cast<T>(h);
            pre_norm_hidden[idx] = stored;
            const float hf = float(stored);
            local_sq = fma(hf, hf, local_sq);
        }

        const float sg_sq = simd_sum(local_sq);
        threadgroup float tg_sq[SIMDGROUPS];
        if (lane == 0) { tg_sq[sg] = sg_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float total = 0.0f;
            for (int s = 0; s < SIMDGROUPS; ++s) { total += tg_sq[s]; }
            const float denom = total / float(max(D, 1)) + eps;
            tg_sq[0] = (denom > 0.0f) ? metal::precise::rsqrt(denom) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = tg_sq[0];
        for (ulong col = ulong(tid); col < ulong(D); col += ulong(THREADS)) {
            const ulong idx = row_base + col;
            const float h = float(pre_norm_hidden[idx]);
            const float w = rna_load_f(weight, col);
            normalized[idx] = static_cast<T>(h * inv_rms * w);
        }
        """
}
