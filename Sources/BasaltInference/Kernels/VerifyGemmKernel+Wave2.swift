import Foundation
import MLX
import MLXNN

extension VerifyGemmKernel {
    public static let deterministicRowRange = 1 ... 16

    private static let quantizedDetKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_q_det",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: VerifyGemmWave2MSL.quantizedSource,
        header: BasaltMetalSubstrate.noContractPragma
            + "#include <metal_math>\n#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + VerifyGemmWave2MSL.header,
        ensureRowContiguous: true
    )

    private static let quantizedFastKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_q_fast",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: VerifyGemmWave2MSL.quantizedSource,
        header: "#include <metal_math>\n#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + VerifyGemmWave2MSL.header,
        ensureRowContiguous: true
    )

    private static let denseDetKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_dense_det",
        inputNames: ["x", "w", "dims"],
        outputNames: ["out"],
        source: VerifyGemmWave2MSL.denseSource,
        header: BasaltMetalSubstrate.noContractPragma
            + "#include <metal_math>\n#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + VerifyGemmWave2MSL.header,
        ensureRowContiguous: true
    )

    private static let denseFastKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_dense_fast",
        inputNames: ["x", "w", "dims"],
        outputNames: ["out"],
        source: VerifyGemmWave2MSL.denseSource,
        header: "#include <metal_math>\n#include <metal_simdgroup>\n"
            + BasaltMetalSubstrate.wave2Header + "\n"
            + VerifyGemmWave2MSL.header,
        ensureRowContiguous: true
    )

    public static func matmulQuantizedDeterministic(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        deterministic: Bool = true,
        reverseButterflyProbe: Bool = false,
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        guard useMetal, Device.defaultDevice() == .gpu,
              deterministicRowRange.contains(rows),
              let biases = weights.biases,
              supportsQuantized(rows: max(2, rows), columns: k, weights: weights, dtype: x.dtype)
        else {
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        let n = weights.scales.dim(0)
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), 0, 0, 0, 0, 0])
        let kernel = deterministic ? quantizedDetKernel : quantizedFastKernel
        let out = kernel(
            [x.reshaped(rows, k), weights.weight, weights.scales, biases, dims],
            template: [
                ("T", outDType),
                ("M", rows),
                ("B", weights.bits),
                ("G", weights.groupSize),
                ("REV_BUTTERFLY", reverseButterflyProbe),
            ],
            grid: (32, 4 * ((n + 7) / 8), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return weights.bias.map { shaped + $0 } ?? shaped
    }

    public static func matmulDenseDeterministic(
        _ x: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        deterministic: Bool = true,
        reverseButterflyProbe: Bool = false,
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        guard useMetal, Device.defaultDevice() == .gpu,
              x.ndim >= 2, weight.ndim == 2,
              deterministicRowRange.contains(rows),
              weight.dim(1) == k, weight.dim(0) > 0,
              supportedDTypes.contains(x.dtype), supportedDTypes.contains(weight.dtype)
        else {
            let ref = matmul(x, weight.swappedAxes(-1, -2))
            return bias.map { ref + $0 } ?? ref
        }
        let n = weight.dim(0)
        let outDType: DType = x.dtype == weight.dtype ? x.dtype : .float32
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), 0, 0, 0, 0, 0])
        let kernel = deterministic ? denseDetKernel : denseFastKernel
        let out = kernel(
            [x.reshaped(rows, k), weight, dims],
            template: [("T", outDType), ("M", rows), ("REV_BUTTERFLY", reverseButterflyProbe)],
            grid: (32, 4 * ((n + 7) / 8), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return bias.map { shaped + $0 } ?? shaped
    }
}

private enum VerifyGemmWave2MSL {
    static let header = """
        template <typename P>
        inline float vgw2_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P>
        inline uint32_t vgw2_load_u32(P ptr, ulong idx) { return uint32_t(ptr[idx]); }
        template <typename P>
        inline int vgw2_load_i(P ptr, ulong idx) { return int(ptr[idx]); }
        """

    static let quantizedSource = """
        constexpr int SIMD_W = 32, SG_COUNT = 4, THREADS = 128;
        constexpr int COLS_PER_SG = 2, COLS_PER_TG = 8, TILE_K = 256, TILE_STRIDE = 257;
        constexpr int PACK = 32 / B;
        const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane, col_base = int(threadgroup_position_in_grid.y) * COLS_PER_TG;
        const int K = vgw2_load_i(dims, 0ul), N = vgw2_load_i(dims, 1ul);
        const ulong k_u = ulong(K), n_u = ulong(N), kg_u = ulong(K / G), kw_u = ulong(K / PACK);
        float acc0[M], acc1[M];
        for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        threadgroup float x_tile[M * TILE_STRIDE];
        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                const ulong kg = ulong(k_base + t);
                for (int m = 0; m < M; ++m) { x_tile[m * TILE_STRIDE + t] = vgw2_load_f(x, ulong(m) * k_u + kg); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int k_local = lane * 8;
            if (k_local < tile_len) {
                const int k_global = k_base + k_local;
                const ulong g_idx = ulong(k_global / G);
                for (int r = 0; r < COLS_PER_SG; ++r) {
                    const int col = col_base + sg * COLS_PER_SG + r;
                    if (col < N) {
                        const ulong col_u = ulong(col), sb_off = col_u * kg_u + g_idx;
                        const float sc = vgw2_load_f(scales, sb_off), bi = vgw2_load_f(biases, sb_off);
                        float w_deq[8];
                        if (B == 4) {
                            const uint32_t word = vgw2_load_u32(w, col_u * kw_u + ulong(k_global / 8));
                            for (int j = 0; j < 8; ++j) { w_deq[j] = sc * float((word >> uint(4 * j)) & 0xFu) + bi; }
                        } else {
                            const ulong w_off = col_u * kw_u + ulong(k_global / 4);
                            const uint32_t w0 = vgw2_load_u32(w, w_off), w1 = vgw2_load_u32(w, w_off + 1ul);
                            for (int j = 0; j < 4; ++j) {
                                w_deq[j] = sc * float((w0 >> uint(8 * j)) & 0xFFu) + bi;
                                w_deq[j + 4] = sc * float((w1 >> uint(8 * j)) & 0xFFu) + bi;
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float dot = 0.0f;
                            const int xb = m * TILE_STRIDE + k_local;
                            for (int j = 0; j < 8; ++j) { dot += w_deq[j] * x_tile[xb + j]; }
                            if (r == 0) { acc0[m] += dot; } else { acc1[m] += dot; }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int col0 = col_base + sg * COLS_PER_SG, col1 = col0 + 1;
        for (int m = 0; m < M; ++m) {
            const float sum0 = basalt_det_simd_sum(acc0[m], REV_BUTTERFLY);
            const float sum1 = basalt_det_simd_sum(acc1[m], REV_BUTTERFLY);
            if (lane == 0) {
                const ulong row_off = ulong(m) * n_u;
                if (col0 < N) { out[row_off + ulong(col0)] = static_cast<T>(sum0); }
                if (col1 < N) { out[row_off + ulong(col1)] = static_cast<T>(sum1); }
            }
        }
        """

    static let denseSource = """
        constexpr int SIMD_W = 32, SG_COUNT = 4, THREADS = 128;
        constexpr int COLS_PER_SG = 2, COLS_PER_TG = 8, TILE_K = 64, TILE_STRIDE = 65;
        const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane, col_base = int(threadgroup_position_in_grid.y) * COLS_PER_TG;
        const int K = vgw2_load_i(dims, 0ul), N = vgw2_load_i(dims, 1ul);
        const ulong k_u = ulong(K), n_u = ulong(N);
        float acc0[M], acc1[M];
        for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        threadgroup float x_tile[M * TILE_STRIDE];
        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                const ulong kg = ulong(k_base + t);
                for (int m = 0; m < M; ++m) { x_tile[m * TILE_STRIDE + t] = vgw2_load_f(x, ulong(m) * k_u + kg); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int step = 0; step < 2; ++step) {
                const int k_local = lane + step * SIMD_W;
                if (k_local < tile_len) {
                    const ulong kg = ulong(k_base + k_local);
                    for (int r = 0; r < COLS_PER_SG; ++r) {
                        const int col = col_base + sg * COLS_PER_SG + r;
                        if (col < N) {
                            const float wv = vgw2_load_f(w, ulong(col) * k_u + kg);
                            for (int m = 0; m < M; ++m) {
                                const float xv = x_tile[m * TILE_STRIDE + k_local];
                                if (r == 0) { acc0[m] += wv * xv; } else { acc1[m] += wv * xv; }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int col0 = col_base + sg * COLS_PER_SG, col1 = col0 + 1;
        for (int m = 0; m < M; ++m) {
            const float sum0 = basalt_det_simd_sum(acc0[m], REV_BUTTERFLY);
            const float sum1 = basalt_det_simd_sum(acc1[m], REV_BUTTERFLY);
            if (lane == 0) {
                const ulong row_off = ulong(m) * n_u;
                if (col0 < N) { out[row_off + ulong(col0)] = static_cast<T>(sum0); }
                if (col1 < N) { out[row_off + ulong(col1)] = static_cast<T>(sum1); }
            }
        }
        """
}
