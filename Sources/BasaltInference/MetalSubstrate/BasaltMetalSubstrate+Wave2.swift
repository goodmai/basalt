import Foundation
import MLX

extension BasaltMetalSubstrate {
    package static let noContractPragma = "#pragma METAL fp contract(off)\n"

    package static let wave2Header = """
        inline half basalt_hsat(float v) {
            return half(clamp(v, -65504.0f, 65504.0f));
        }

        template <typename T>
        inline T basalt_sat_cast_impl(float v, T) {
            return static_cast<T>(v);
        }

        inline half basalt_sat_cast_impl(float v, half) {
            return basalt_hsat(v);
        }

        template <typename T>
        inline T basalt_sat_cast(float v) {
            return basalt_sat_cast_impl(v, T{});
        }

        inline float basalt_det_simd_sum(float v, bool rev = false) {
            if (rev) {
                for (ushort o = 1; o < 32; o <<= 1) {
                    v += simd_shuffle_xor(v, o);
                }
                return v;
            }
            for (ushort o = 16; o > 0; o >>= 1) {
                v += simd_shuffle_xor(v, o);
            }
            return v;
        }

        template <int LPR>
        inline float basalt_det_lane_sum(float v, bool rev = false) {
            if (rev) {
                for (ushort o = 1; o < LPR; o <<= 1) {
                    v += simd_shuffle_xor(v, o);
                }
                return v;
            }
            for (ushort o = LPR / 2; o > 0; o >>= 1) {
                v += simd_shuffle_xor(v, o);
            }
            return v;
        }

        inline void basalt_fwht128_simd(thread float* v, uint lane) {
            const float a0 = v[0] + v[1];
            const float a1 = v[0] - v[1];
            const float a2 = v[2] + v[3];
            const float a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[1] = a1 + a3;
            v[2] = a0 - a2;
            v[3] = a1 - a3;
            #pragma unroll
            for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
                const bool upper = (lane & mask) != 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = simd_shuffle_xor(v[i], ushort(mask));
                    v[i] = upper ? (p - v[i]) : (v[i] + p);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] *= 0.08838834764831845f;
            }
        }
        """

    private static let fwht128Kernel = MLXFast.metalKernel(
        name: "basalt_fwht128",
        inputNames: ["x", "dims"],
        outputNames: ["y"],
        source: """
            const int n = int(dims[0]);
            const int blk = int(threadgroup_position_in_grid.x) * 4 + int(thread_index_in_threadgroup >> 5u);
            if (blk * 128 >= n) { return; }
            const uint lane = thread_index_in_threadgroup & 31u;
            const ulong at = ulong(threadgroup_position_in_grid.y) * ulong(n) + ulong(blk) * 128ul + ulong(lane) * 4ul;
            float v[4] = {
                float(x[at]),
                float(x[at + 1ul]),
                float(x[at + 2ul]),
                float(x[at + 3ul])
            };
            basalt_fwht128_simd(v, lane);
            y[at] = static_cast<OutT>(v[0]);
            y[at + 1ul] = static_cast<OutT>(v[1]);
            y[at + 2ul] = static_cast<OutT>(v[2]);
            y[at + 3ul] = static_cast<OutT>(v[3]);
            """,
        header: "#include <metal_simdgroup>\n" + wave2Header + "\n",
        ensureRowContiguous: true
    )

    private static let hsatKernel = MLXFast.metalKernel(
        name: "basalt_hsat_fp16",
        inputNames: ["x", "dims"],
        outputNames: ["y"],
        source: """
            const ulong n = ulong(dims[0]);
            const ulong idx = ulong(thread_position_in_grid.x);
            if (idx >= n) { return; }
            y[idx] = basalt_hsat(float(x[idx]));
            """,
        header: wave2Header + "\n",
        ensureRowContiguous: true
    )

    package static func saturateHalf(_ value: Float) -> Float16 {
        Float16(min(max(value, -65504.0), 65504.0))
    }

    package static func saturateFP16(_ x: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard x.size > 0 else { return MLXArray.zeros(x.shape, dtype: .float16) }
        guard useMetal, Device.defaultDevice() == .gpu,
              x.dtype == .float32 || x.dtype == .bfloat16 || x.dtype == .float16
        else {
            return clip(x.asType(.float32), min: -65504.0, max: 65504.0).asType(.float16)
        }
        let n = x.size
        let dims = MLXArray([Int32(n), 0, 0, 0, 0, 0, 0, 0])
        let threads = min(256, max(1, n))
        let groups = (n + threads - 1) / threads
        return hsatKernel(
            [contiguous(x).reshaped(-1), dims],
            grid: (groups * threads, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[n]],
            outputDTypes: [.float16]
        )[0].reshaped(x.shape)
    }

    package static func fwht128(_ x: MLXArray, useMetal: Bool = true) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) > 0 && x.dim(-1).isMultiple(of: 128), "fwht128 requires last dim multiple of 128")
        let n = x.dim(-1)
        let rows = x.size / n
        guard rows > 0 else { return MLXArray.zeros(x.shape, dtype: x.dtype) }
        guard useMetal, Device.defaultDevice() == .gpu,
              x.dtype == .float32 || x.dtype == .float16 || x.dtype == .bfloat16
        else {
            let f32 = contiguous(x.asType(.float32))
            eval(f32)
            let out = cpuHadamardBlock(f32.asArray(Float.self), scale: [1.0], blockSize: 128)
            return MLXArray(out, x.shape).asType(x.dtype)
        }
        let blocks = n / 128
        let gx = (blocks + 3) / 4
        let dims = MLXArray([Int32(n), Int32(rows), 0, 0, 0, 0, 0, 0])
        return fwht128Kernel(
            [contiguous(x).reshaped(rows, n), dims],
            template: [("OutT", x.dtype)],
            grid: (gx * 128, rows, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [x.dtype]
        )[0].reshaped(x.shape)
    }
}
