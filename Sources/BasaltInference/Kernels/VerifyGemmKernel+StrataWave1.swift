import Foundation
import MLX
import MLXNN

struct VerifyGemmDims: Sendable, Equatable {
    let rows: Int
    let k: Int
    let n: Int
}

public struct VerifyHeadStrides: Sendable, Equatable {
    public let wWords: Int
    public let sbElems: Int
    public let xElems: Int
    public let yElems: Int

    public init(wWords: Int, sbElems: Int, xElems: Int, yElems: Int) {
        (self.wWords, self.sbElems, self.xElems, self.yElems) = (wWords, sbElems, xElems, yElems)
    }
}

private enum VerifyGemmWave1Kernels {
    static let mmaHeader = "#include <metal_simdgroup_matrix>\n" + VerifyGemmMSL.header

    static let q8StreamKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_q8_stream",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: q8StreamSource,
        header: VerifyGemmMSL.header,
        ensureRowContiguous: true
    )

    static let mmaQuantizedKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_mma_q",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: mmaQuantizedSource,
        header: mmaHeader,
        ensureRowContiguous: true
    )

    static let q8StreamSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int COLS_PER_SG = 2;
        constexpr int COLS_PER_TG = SG_COUNT * COLS_PER_SG;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int col_base = int(threadgroup_position_in_grid.y) * COLS_PER_TG;
        const int head = HAS_HEADS ? int(threadgroup_position_in_grid.z) : 0;
        const int K = vg_load_i(dims, 0ul);
        const int N = vg_load_i(dims, 1ul);
        const ulong k_u = ulong(K), n_u = ulong(N), kg_u = ulong(K / G), kw_u = ulong(K / 4);
        const ulong x_head = ulong(head) * ulong(HEAD_X);
        const ulong w_head = ulong(head) * ulong(HEAD_W);
        const ulong sb_head = ulong(head) * ulong(HEAD_SB);
        const ulong y_head = ulong(head) * ulong(HEAD_Y);
        float acc[COLS_PER_SG][M];
        for (int r = 0; r < COLS_PER_SG; ++r) {
            for (int m = 0; m < M; ++m) { acc[r][m] = 0.0f; }
        }
        for (int k_base = lane * 8; k_base < K; k_base += SIMD_W * 8) {
            const ulong g_idx = ulong(k_base / G);
            ushort raw[COLS_PER_SG][4];
            float sc[COLS_PER_SG], bi[COLS_PER_SG];
            for (int r = 0; r < COLS_PER_SG; ++r) {
                const int col = min(col_base + sg * COLS_PER_SG + r, N - 1);
                const ulong col_u = ulong(col);
                const ulong sb_off = sb_head + col_u * kg_u + g_idx;
                sc[r] = vg_load_f(scales, sb_off);
                bi[r] = vg_load_f(biases, sb_off);
                const ulong w_off = w_head + col_u * kw_u + ulong(k_base / 4);
                const uint32_t w0 = vg_load_u32(w, w_off);
                const uint32_t w1 = vg_load_u32(w, w_off + 1ul);
                raw[r][0] = ushort(w0 & 0xFFFFu); raw[r][1] = ushort(w0 >> 16u);
                raw[r][2] = ushort(w1 & 0xFFFFu); raw[r][3] = ushort(w1 >> 16u);
            }
            if (M <= 2) {
                float4 xa[2], xb[2];
                for (int m = 0; m < M; ++m) {
                    const ulong xb_off = x_head + ulong(m) * k_u + ulong(k_base);
                    xa[m] = float4(vg_load_f(x, xb_off), vg_load_f(x, xb_off + 1ul), vg_load_f(x, xb_off + 2ul), vg_load_f(x, xb_off + 3ul));
                    xb[m] = float4(vg_load_f(x, xb_off + 4ul), vg_load_f(x, xb_off + 5ul), vg_load_f(x, xb_off + 6ul), vg_load_f(x, xb_off + 7ul));
                }
                for (int r = 0; r < COLS_PER_SG; ++r) {
                    const float q0 = float(raw[r][0] & 255u), q1 = float(raw[r][0] >> 8u);
                    const float q2 = float(raw[r][1] & 255u), q3 = float(raw[r][1] >> 8u);
                    const float q4 = float(raw[r][2] & 255u), q5 = float(raw[r][2] >> 8u);
                    const float q6 = float(raw[r][3] & 255u), q7 = float(raw[r][3] >> 8u);
                    for (int m = 0; m < M; ++m) {
                        float c0 = fma(q0, xa[m].x, 0.0f), c1 = fma(q1, xa[m].y, 0.0f);
                        float c2 = fma(q4, xb[m].x, 0.0f), c3 = fma(q5, xb[m].y, 0.0f);
                        c0 = fma(q2, xa[m].z, c0); c1 = fma(q3, xa[m].w, c1);
                        c2 = fma(q6, xb[m].z, c2); c3 = fma(q7, xb[m].w, c3);
                        const float xsum = (xa[m].x + xa[m].y + xa[m].z + xa[m].w) + (xb[m].x + xb[m].y + xb[m].z + xb[m].w);
                        acc[r][m] += fma(sc[r], (c0 + c1) + (c2 + c3), bi[r] * xsum);
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    const ulong xb_off = x_head + ulong(m) * k_u + ulong(k_base);
                    const float4 xa = float4(vg_load_f(x, xb_off), vg_load_f(x, xb_off + 1ul), vg_load_f(x, xb_off + 2ul), vg_load_f(x, xb_off + 3ul));
                    const float4 xb = float4(vg_load_f(x, xb_off + 4ul), vg_load_f(x, xb_off + 5ul), vg_load_f(x, xb_off + 6ul), vg_load_f(x, xb_off + 7ul));
                    const float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
                    for (int r = 0; r < COLS_PER_SG; ++r) {
                        float c0 = fma(float(raw[r][0] & 255u), xa.x, 0.0f), c1 = fma(float(raw[r][0] >> 8u), xa.y, 0.0f);
                        float c2 = fma(float(raw[r][2] & 255u), xb.x, 0.0f), c3 = fma(float(raw[r][2] >> 8u), xb.y, 0.0f);
                        c0 = fma(float(raw[r][1] & 255u), xa.z, c0); c1 = fma(float(raw[r][1] >> 8u), xa.w, c1);
                        c2 = fma(float(raw[r][3] & 255u), xb.z, c2); c3 = fma(float(raw[r][3] >> 8u), xb.w, c3);
                        acc[r][m] += fma(sc[r], (c0 + c1) + (c2 + c3), bi[r] * xsum);
                    }
                }
            }
        }
        for (int r = 0; r < COLS_PER_SG; ++r) {
            const int col = col_base + sg * COLS_PER_SG + r;
            for (int m = 0; m < M; ++m) {
                const float s = simd_sum(acc[r][m]);
                if (lane == 0 && col < N) { out[y_head + ulong(m) * n_u + ulong(col)] = static_cast<T>(s); }
            }
        }
        """

    static let mmaQuantizedSource = """
        constexpr int PACK = 32 / B;
        constexpr int TB = (M + 7) / 8;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lane;
        const int col0 = (int(threadgroup_position_in_grid.y) * 2 + sg) * 8;
        const int head = HAS_HEADS ? int(threadgroup_position_in_grid.z) : 0;
        const int K = vg_load_i(dims, 0ul);
        const int N = vg_load_i(dims, 1ul);
        const ulong k_u = ulong(K), n_u = ulong(N), kg_u = ulong(K / G), kw_u = ulong(K / PACK);
        const ulong x_head = ulong(head) * ulong(HEAD_X);
        const ulong w_head = ulong(head) * ulong(HEAD_W);
        const ulong sb_head = ulong(head) * ulong(HEAD_SB);
        const ulong y_head = ulong(head) * ulong(HEAD_Y);
        threadgroup float wt[2][8 * 128];
        threadgroup float xt[16 * 128];
        threadgroup float ct[2][64];
        static_assert(sizeof(wt) + sizeof(xt) + sizeof(ct) <= 32768, "TG > 32KB");
        simdgroup_float8x8 mC[TB];
        for (int tb = 0; tb < TB; ++tb) { mC[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
        threadgroup float* w8 = wt[sg];
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int it = tid; it < TB * 8 * 128; it += 64) {
                const int m = it >> 7, k_loc = it & 127;
                xt[it] = (m < M) ? vg_load_f(x, x_head + ulong(m) * k_u + ulong(k0 + k_loc)) : 0.0f;
            }
            for (int it = lane; it < 128; it += 32) {
                const int r = it >> 4, c = it & 15;
                const int col = min(col0 + r, N - 1);
                const int k_global = k0 + c * 8;
                const ulong col_u = ulong(col);
                const ulong sb_off = sb_head + col_u * kg_u + ulong(k_global / G);
                const float sc = vg_load_f(scales, sb_off);
                const float bi = vg_load_f(biases, sb_off);
                threadgroup float* dst = w8 + r * 128 + c * 8;
                if (B == 4) {
                    const uint32_t word = vg_load_u32(w, w_head + col_u * kw_u + ulong(k_global / 8));
                    for (int j = 0; j < 8; ++j) { dst[j] = fma(sc, float((word >> uint(4 * j)) & 0xFu), bi); }
                } else {
                    const ulong w_off = w_head + col_u * kw_u + ulong(k_global / 4);
                    const uint32_t w0 = vg_load_u32(w, w_off), w1 = vg_load_u32(w, w_off + 1ul);
                    for (int j = 0; j < 4; ++j) {
                        dst[j] = fma(sc, float((w0 >> uint(8 * j)) & 0xFFu), bi);
                        dst[j + 4] = fma(sc, float((w1 >> uint(8 * j)) & 0xFFu), bi);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k8 = 0; k8 < 128; k8 += 8) {
                simdgroup_float8x8 mA;
                simdgroup_load(mA, w8 + k8, 128ul);
                for (int tb = 0; tb < TB; ++tb) {
                    simdgroup_float8x8 mB;
                    simdgroup_load(mB, xt + tb * 1024 + k8, 128ul, ulong2(0ul, 0ul), true);
                    simdgroup_multiply_accumulate(mC[tb], mA, mB, mC[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int tb = 0; tb < TB; ++tb) {
            simdgroup_store(mC[tb], ct[sg], 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = lane; e < 64; e += 32) {
                const int r = e >> 3, t = tb * 8 + (e & 7);
                if (t < M && col0 + r < N) {
                    out[y_head + ulong(t) * n_u + ulong(col0 + r)] = static_cast<T>(ct[sg][e]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}

extension VerifyGemmKernel {
    static func dispatchWave1Quantized(
        _ x: MLXArray, weights: AffineQuantizedWeights, dims: VerifyGemmDims,
        outDType: DType, headCount: Int = 1, headStrides: VerifyHeadStrides? = nil
    ) -> MLXArray? {
        guard let biases = weights.biases else { return nil }
        let strides = headStrides ?? VerifyHeadStrides(wWords: 0, sbElems: 0, xElems: 0, yElems: 0)
        let dimsArr = MLXArray([Int32(dims.k), Int32(dims.n), Int32(dims.rows), 0, 0, 0, 0, 0])
        let baseTemplate: [(String, any KernelTemplateArg)] = [
            ("T", outDType), ("M", dims.rows), ("B", weights.bits), ("G", weights.groupSize),
            ("HAS_HEADS", headCount > 1), ("HEAD_X", strides.xElems),
            ("HEAD_W", strides.wWords), ("HEAD_SB", strides.sbElems), ("HEAD_Y", strides.yElems),
        ]
        let inputs = [x, weights.weight, weights.scales, biases, dimsArr]
        if dims.rows >= 4 && dims.k.isMultiple(of: 128) {
            let outShape = headCount > 1 ? [headCount, dims.rows, dims.n] : [dims.rows, dims.n]
            return VerifyGemmWave1Kernels.mmaQuantizedKernel(
                inputs, template: baseTemplate,
                grid: (32, 2 * ((dims.n + 15) / 16), headCount),
                threadGroup: (32, 2, 1),
                outputShapes: [outShape],
                outputDTypes: [outDType]
            )[0]
        }
        if weights.bits == 8 {
            let outShape = headCount > 1 ? [headCount, dims.rows, dims.n] : [dims.rows, dims.n]
            return VerifyGemmWave1Kernels.q8StreamKernel(
                inputs, template: baseTemplate,
                grid: (32, 4 * ((dims.n + 7) / 8), headCount),
                threadGroup: (32, 4, 1),
                outputShapes: [outShape],
                outputDTypes: [outDType]
            )[0]
        }
        return nil
    }

    public static func matmulQuantizedPerHead(
        _ x: MLXArray, weights: AffineQuantizedWeights,
        headStrides: VerifyHeadStrides? = nil, useMetal: Bool = true
    ) -> MLXArray {
        guard x.ndim == 3, weights.weight.ndim == 3, weights.scales.ndim == 3,
              let biases = weights.biases, biases.ndim == 3,
              x.dim(0) == weights.weight.dim(0)
        else {
            return MLXArray.zeros([0], dtype: x.dtype)
        }
        let (heads, rows, k) = (x.dim(0), x.dim(1), x.dim(2))
        let n = weights.scales.dim(1)
        let wWordsPerHead = n * weights.weight.dim(2)
        let sbElemsPerHead = n * weights.scales.dim(2)
        let strides = headStrides ?? VerifyHeadStrides(
            wWords: wWordsPerHead, sbElems: sbElemsPerHead, xElems: rows * k, yElems: rows * n
        )
        let slice0 = AffineQuantizedWeights(
            weight: weights.weight[0], scales: weights.scales[0], biases: biases[0],
            groupSize: weights.groupSize, bits: weights.bits
        )
        guard useMetal, heads > 0, weights.mode == .affine, weights.globalScale == nil,
              supportsQuantized(rows: rows, columns: k, weights: slice0, dtype: x.dtype) else {
            let parts = (0 ..< heads).map { h in
                let slice = AffineQuantizedWeights(
                    weight: weights.weight[h], scales: weights.scales[h], biases: biases[h],
                    groupSize: weights.groupSize, bits: weights.bits
                )
                return FusedTransformerKernels.stockMatmul(x[h], weights: slice)
            }
            return stacked(parts, axis: 0)
        }
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        if let out = dispatchWave1Quantized(
            contiguous(x), weights: weights, dims: VerifyGemmDims(rows: rows, k: k, n: n),
            outDType: outDType, headCount: heads, headStrides: strides
        ) {
            NativeKernelStatus.recordMetalHit(.verifyGemm)
            return out
        }
        let parts = (0 ..< heads).map { h in
            let slice = AffineQuantizedWeights(
                weight: weights.weight[h], scales: weights.scales[h], biases: biases[h],
                groupSize: weights.groupSize, bits: weights.bits
            )
            return matmulQuantized(x[h], weights: slice, useMetal: true)
        }
        return stacked(parts, axis: 0)
    }
}
