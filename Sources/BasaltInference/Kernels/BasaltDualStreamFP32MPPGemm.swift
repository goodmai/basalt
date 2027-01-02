import BasaltCore
import Foundation
import MLX

public enum BasaltDualStreamFP32MPPGemm {
    private static let dualStreamKernel = MLXFast.metalKernel(
        name: "basalt_gemm_f32_ws_64_64_4",
        inputNames: ["a0", "a1", "b", "dims"],
        outputNames: ["y"],
        source: dualStreamSource,
        header: mppHeader
    )

    private static let singleStreamKernel = MLXFast.metalKernel(
        name: "basalt_gemm_f32_64_64_4",
        inputNames: ["a", "b", "dims"],
        outputNames: ["y"],
        source: singleStreamSource,
        header: mppHeader
    )

    private static let permDequantU4B8Kernel = MLXFast.metalKernel(
        name: "basalt_dq_f16_perm_u4b8",
        inputNames: ["codes", "scales", "dims"],
        outputNames: ["out"],
        source: permDequantSource,
        header: LAMQMetal4MSL.commonHeader
    )

    public static func dualStreamGEMM(
        a0: MLXArray, a1: MLXArray, b: MLXArray, useMetal: Bool = true
    ) -> MLXArray {
        guard a0.ndim == 2, a1.ndim == 2, b.ndim == 2,
              a0.shape == a1.shape,
              a0.dim(1) > 0, b.dim(0) > 0,
              b.dim(1) == 2 * a0.dim(1)
        else {
            return MLXArray.zeros([a0.ndim == 2 ? a0.dim(0) : 0, b.ndim == 2 ? b.dim(0) : 0], dtype: .float32)
        }
        let (m, k, n) = (a0.dim(0), a0.dim(1), b.dim(0))
        guard useMetal, Device.defaultDevice() == .gpu, LAMQMetal4DenseAndMoEKernels.supportsMetal4,
              k.isMultiple(of: 32)
        else {
            let b0 = b[0..., ..<k].asType(.float32)
            let b1 = b[0..., k...].asType(.float32)
            return matmul(a0.asType(.float32), b0.T) + matmul(a1.asType(.float32), b1.T)
        }
        let dims = MLXArray([Int32(m), Int32(n), Int32(k), 0, 0, 0, 0, 0])
        let gx = (n + 63) / 64
        let gy = (m + 63) / 64
        return dualStreamKernel(
            [contiguous(a0.asType(.float32)), contiguous(a1.asType(.float32)), contiguous(b.asType(.float32)), dims],
            grid: (gx * 128, gy, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [.float32]
        )[0]
    }

    public static func gemmFP32(a: MLXArray, b: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard a.ndim == 2, b.ndim == 2, a.dim(1) == b.dim(1), a.dim(0) > 0, b.dim(0) > 0, a.dim(1) > 0 else {
            return MLXArray.zeros([a.ndim == 2 ? a.dim(0) : 0, b.ndim == 2 ? b.dim(0) : 0], dtype: .float32)
        }
        let (m, k, n) = (a.dim(0), a.dim(1), b.dim(0))
        guard useMetal, Device.defaultDevice() == .gpu, LAMQMetal4DenseAndMoEKernels.supportsMetal4,
              a.size >= 8, b.size >= 8 else {
            return matmul(a.asType(.float32), b.asType(.float32).T)
        }
        let dims = MLXArray([Int32(m), Int32(n), Int32(k), 0, 0, 0, 0, 0])
        let gx = (n + 63) / 64
        let gy = (m + 63) / 64
        return singleStreamKernel(
            [contiguous(a.asType(.float32)), contiguous(b.asType(.float32)), dims],
            grid: (gx * 128, gy, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [.float32]
        )[0]
    }

    public static func interleaveStreamsDequantU4B8(
        codes: MLXArray, scales: MLXArray, groupSize: Int = 128, streams: Int = 1, useMetal: Bool = true
    ) -> MLXArray {
        let deq = LAMQMetal4DenseAndMoEKernels.dequantizeU16ToH4(
            codes: codes, scales: scales, groupSize: groupSize, useMetal: useMetal
        )
        let rows = deq.dim(0)
        let cols = deq.dim(1)
        guard streams > 1, rows > 0, cols > 0, rows.isMultiple(of: streams) else { return deq }
        let q = rows / streams
        guard useMetal, Device.defaultDevice() == .gpu, cols.isMultiple(of: 16) else {
            return deq.reshaped(streams, q, cols).transposed(1, 0, 2).reshaped(rows, cols)
        }
        let wpr = codes.dim(1)
        let gpr = max(1, cols / max(groupSize, 16))
        let dims = MLXArray([UInt32(rows), UInt32(cols), UInt32(wpr), UInt32(gpr), UInt32(groupSize), UInt32(streams), 0, 0])
        return permDequantU4B8Kernel(
            [LAMQMetal4DenseAndMoEKernels.padMin8(codes, dtype: .uint32),
             LAMQMetal4DenseAndMoEKernels.padMin8(scales, dtype: .float16), dims],
            grid: (cols / 4, rows, 1),
            threadGroup: (min(64, max(1, cols / 4)), 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [.float16]
        )[0]
    }
}

extension BasaltDualStreamFP32MPPGemm {
    private static let mppHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        template <typename P> inline int dsm_load_i(P ptr, ulong idx) { return int(ptr[idx]); }
        """

    private static let dualStreamSource = """
        const int M = dsm_load_i(dims, 0ul);
        const int N = dsm_load_i(dims, 1ul);
        const int K = dsm_load_i(dims, 2ul);
        const int m0 = int(threadgroup_position_in_grid.y) * 64;
        const int n0 = int(threadgroup_position_in_grid.x) * 64;
        if (m0 >= M || n0 >= N) { return; }
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tA0(
            (device float*)a0, metal::dextents<int32_t, 2>(K, M));
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tA1(
            (device float*)a1, metal::dextents<int32_t, 2>(K, M));
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
            (device float*)b, metal::dextents<int32_t, 2>(2 * K, N));
        constexpr auto desc = matmul2d_descriptor(
            64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA0.slice<32, 64>(0, m0);
        auto sB = tB.slice<32, 64>(0, n0);
        auto acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
        }
        for (int k0 = 0; k0 < K; k0 += 32) {
            auto sA0 = tA0.slice<32, 64>(k0, m0);
            auto sB0 = tB.slice<32, 64>(k0, n0);
            op.run(sA0, sB0, acc);
            auto sA1 = tA1.slice<32, 64>(k0, m0);
            auto sB1 = tB.slice<32, 64>(K + k0, n0);
            op.run(sA1, sB1, acc);
        }
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);
                const int col = n0 + int(ix[0]), row = m0 + int(ix[1]);
                if (row < M && col < N) { y[ulong(row) * ulong(N) + ulong(col)] = acc[i]; }
            }
        }
        """

    private static let singleStreamSource = """
        const int M = dsm_load_i(dims, 0ul);
        const int N = dsm_load_i(dims, 1ul);
        const int K = dsm_load_i(dims, 2ul);
        const int m0 = int(threadgroup_position_in_grid.y) * 64;
        const int n0 = int(threadgroup_position_in_grid.x) * 64;
        if (m0 >= M || n0 >= N) { return; }
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tA(
            (device float*)a, metal::dextents<int32_t, 2>(K, M));
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
            (device float*)b, metal::dextents<int32_t, 2>(K, N));
        metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline> tY(
            y, metal::dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        auto sY = tY.slice(n0, m0);
        op.run(sA, sB, sY);
        """

    private static let permDequantSource = """
        const uint rows = lamq_load_u32(dims, 0ul), cols = lamq_load_u32(dims, 1ul);
        const uint wpr = lamq_load_u32(dims, 2ul), gpr = lamq_load_u32(dims, 3ul);
        const uint gs = max(lamq_load_u32(dims, 4ul), 16u), perm = lamq_load_u32(dims, 5ul);
        const uint row = thread_position_in_grid.y, col0 = thread_position_in_grid.x * 4u;
        if (row >= rows || col0 >= cols) { return; }
        const uint word = lamq_load_u32(codes, ulong(row) * ulong(wpr) + ulong(col0 >> 3u));
        const uint w16 = ((col0 & 4u) != 0u) ? (word >> 16u) : word;
        const half sc = lamq_load_h(scales, ulong(row) * ulong(gpr) + ulong(col0 / gs));
        const half4 vals = u16_to_h4(w16, sc);
        const uint q = (perm > 1u) ? (rows / perm) : 1u;
        const uint ro = (perm > 1u) ? ((row % q) * perm + row / q) : row;
        const ulong out_base = ulong(ro) * ulong(cols) + ulong(col0);
        for (uint k = 0u; k < 4u && (col0 + k) < cols; ++k) { out[out_base + ulong(k)] = vals[k]; }
        """
}
