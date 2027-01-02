import BasaltCore
import Foundation
import MLX

package struct FP8NativeKernelStatus: Sendable, Equatable {
    package let gpuAvailable: Bool
    package let kernelsRegistered: [String]
}

package enum FP8MetalKernels {
    package static let kernelNames = [
        "basalt_fp8_dequant",
        "basalt_fp8_gemv",
        "basalt_mxfp8_dequant",
        "basalt_mxfp8_gemv",
    ]

    package static func nativeKernelStatus() -> FP8NativeKernelStatus {
        FP8NativeKernelStatus(
            gpuAvailable: Device.defaultDevice() == .gpu,
            kernelsRegistered: kernelNames
        )
    }

    private static func isSupportedFloatDType(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    private static func validFP8Scales(
        _ scales: MLXArray,
        rows: Int,
        granularity: FP8ScaleGranularity
    ) -> Bool {
        switch granularity {
        case .perTensor: scales.size == 1
        case .perChannel: scales.size == rows
        }
    }

    package static func dequantizeFP8(
        codes: MLXArray,
        scales: MLXArray,
        granularity: FP8ScaleGranularity,
        format: FP8Format,
        outputDType: DType = .float32
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              codes.dtype == .uint8,
              codes.ndim == 2,
              isSupportedFloatDType(outputDType) else {
            return nil
        }
        let rows = codes.dim(0)
        let cols = codes.dim(1)
        guard rows > 0, cols > 0, validFP8Scales(scales, rows: rows, granularity: granularity) else {
            return nil
        }
        let tgX = min(256, max(32, ((cols + 31) / 32) * 32))
        let gridX = ((cols + tgX - 1) / tgX) * tgX
        let meta = MLXArray([UInt32(rows), UInt32(cols), 0, 0])
        return fp8DequantKernel(
            [contiguous(codes), contiguous(scales.asType(.float32, stream: scales.dtype == .float64 ? .cpu : .default).reshaped([-1])), meta],
            template: [
                ("T", outputDType),
                ("FMT", format.templateCode),
                ("GRAN", granularity.templateCode),
            ],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [outputDType]
        )[0]
    }

    package static func gemvFP8(
        x: MLXArray,
        codes: MLXArray,
        scales: MLXArray,
        granularity: FP8ScaleGranularity,
        format: FP8Format
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              codes.dtype == .uint8,
              codes.ndim == 2,
              x.ndim >= 1,
              isSupportedFloatDType(x.dtype) else {
            return nil
        }
        let rows = codes.dim(0)
        let cols = codes.dim(1)
        guard rows > 0, cols > 0, x.dim(-1) == cols,
              validFP8Scales(scales, rows: rows, granularity: granularity) else {
            return nil
        }
        let batch = x.size / cols
        guard batch > 0 else { return nil }
        let rowsPerTG = 4
        let gridY = ((rows + rowsPerTG - 1) / rowsPerTG) * rowsPerTG
        let meta = MLXArray([UInt32(rows), UInt32(cols), UInt32(batch), 0])
        let y = fp8GemvKernel(
            [
                contiguous(x.reshaped([batch, cols])),
                contiguous(codes),
                contiguous(scales.asType(.float32, stream: scales.dtype == .float64 ? .cpu : .default).reshaped([-1])),
                meta,
            ],
            template: [
                ("T", x.dtype),
                ("FMT", format.templateCode),
                ("GRAN", granularity.templateCode),
                ("ROWS_PER_TG", rowsPerTG),
            ],
            grid: (32, gridY, batch),
            threadGroup: (32, rowsPerTG, 1),
            outputShapes: [[batch, rows]],
            outputDTypes: [x.dtype]
        )[0]
        return y.reshaped(Array(x.shape.dropLast()) + [rows])
    }

    package static func dequantizeMXFP8(
        codes: MLXArray,
        e8m0Scales: MLXArray,
        format: FP8Format = .e4m3fn,
        outputDType: DType = .float32
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              codes.dtype == .uint8,
              e8m0Scales.dtype == .uint8,
              codes.ndim == 2,
              e8m0Scales.ndim == 2,
              isSupportedFloatDType(outputDType) else {
            return nil
        }
        let rows = codes.dim(0)
        let cols = codes.dim(1)
        let blockSize = FP8CodecCore.mxfp8BlockSize
        guard rows > 0, cols > 0, cols.isMultiple(of: blockSize),
              e8m0Scales.dim(0) == rows, e8m0Scales.dim(1) == cols / blockSize else {
            return nil
        }
        let tgX = min(256, max(32, ((cols + 31) / 32) * 32))
        let gridX = ((cols + tgX - 1) / tgX) * tgX
        let meta = MLXArray([UInt32(rows), UInt32(cols), UInt32(cols / blockSize), 0])
        return mxfp8DequantKernel(
            [contiguous(codes), contiguous(e8m0Scales), meta],
            template: [("T", outputDType), ("FMT", format.templateCode)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [outputDType]
        )[0]
    }

    package static func gemvMXFP8(
        x: MLXArray,
        codes: MLXArray,
        e8m0Scales: MLXArray,
        format: FP8Format = .e4m3fn
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              codes.dtype == .uint8,
              e8m0Scales.dtype == .uint8,
              codes.ndim == 2,
              e8m0Scales.ndim == 2,
              x.ndim >= 1,
              isSupportedFloatDType(x.dtype) else {
            return nil
        }
        let rows = codes.dim(0)
        let cols = codes.dim(1)
        let blockSize = FP8CodecCore.mxfp8BlockSize
        guard rows > 0, cols > 0, cols.isMultiple(of: blockSize),
              x.dim(-1) == cols,
              e8m0Scales.dim(0) == rows, e8m0Scales.dim(1) == cols / blockSize else {
            return nil
        }
        let batch = x.size / cols
        guard batch > 0 else { return nil }
        let rowsPerTG = 4
        let gridY = ((rows + rowsPerTG - 1) / rowsPerTG) * rowsPerTG
        let meta = MLXArray([UInt32(rows), UInt32(cols), UInt32(batch), UInt32(cols / blockSize)])
        let y = mxfp8GemvKernel(
            [
                contiguous(x.reshaped([batch, cols])),
                contiguous(codes),
                contiguous(e8m0Scales),
                meta,
            ],
            template: [
                ("T", x.dtype),
                ("FMT", format.templateCode),
                ("ROWS_PER_TG", rowsPerTG),
            ],
            grid: (32, gridY, batch),
            threadGroup: (32, rowsPerTG, 1),
            outputShapes: [[batch, rows]],
            outputDTypes: [x.dtype]
        )[0]
        return y.reshaped(Array(x.shape.dropLast()) + [rows])
    }
}

private enum FP8MetalSource {
    static let header = """
    #include <metal_simdgroup>
    #include <metal_math>

    template <typename P>
    inline uint fp8_load_u32(P ptr, uint idx) {
        return uint(ptr[idx]);
    }

    template <typename P>
    inline float fp8_load_f32(P ptr, ulong idx) {
        return float(ptr[idx]);
    }

    template <typename P>
    inline uint fp8_load_u8(P ptr, ulong idx) {
        return uint(ptr[idx]) & 0xFFu;
    }

    inline float fp8_e4m3fn_to_f32(uint b) {
        uint sign = (b & 0x80u) << 24;
        uint exp = (b >> 3) & 0x0Fu;
        uint mant = b & 0x07u;
        if (exp == 15u && mant == 7u) {
            return as_type<float>(sign | 0x7FC00000u);
        }
        if (exp == 0u) {
            if (mant == 0u) {
                return as_type<float>(sign);
            }
            uint s = clz(mant) - 29u;
            uint f_exp = (120u - s) << 23;
            uint f_mant = (mant << (21u + s)) & 0x007FFFFFu;
            return as_type<float>(sign | f_exp | f_mant);
        }
        return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
    }

    inline float fp8_e5m2_to_f32(uint b) {
        uint sign = (b & 0x80u) << 24;
        uint exp = (b >> 2) & 0x1Fu;
        uint mant = b & 0x03u;
        if (exp == 31u) {
            return (mant == 0u)
                ? as_type<float>(sign | 0x7F800000u)
                : as_type<float>(sign | 0x7FC00000u | (mant << 20));
        }
        if (exp == 0u) {
            if (mant == 0u) {
                return as_type<float>(sign);
            }
            uint s = clz(mant) - 30u;
            uint f_exp = (112u - s) << 23;
            uint f_mant = (mant << (22u + s)) & 0x007FFFFFu;
            return as_type<float>(sign | f_exp | f_mant);
        }
        return as_type<float>(sign | ((exp + 112u) << 23) | (mant << 21));
    }

    inline float fp8_decode(uint b, int fmt) {
        return (fmt == 0) ? fp8_e4m3fn_to_f32(b) : fp8_e5m2_to_f32(b);
    }

    inline float fp8_scale_by_e8m0(float v, uint e) {
        if (e == 255u) {
            return as_type<float>(0x7FC00000u);
        }
        if (e == 0u) {
            return (v * 0.5f) * as_type<float>(0x00800000u);
        }
        return v * as_type<float>(e << 23);
    }
    """

    static let fp8Dequant = """
    uint rows = fp8_load_u32(meta, 0u);
    uint cols = fp8_load_u32(meta, 1u);
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (row >= rows || col >= cols) {
        return;
    }
    ulong idx = ulong(row) * ulong(cols) + ulong(col);
    float w = fp8_decode(fp8_load_u8(codes, idx), FMT);
    float s = fp8_load_f32(scales, (GRAN == 0) ? 0ul : ulong(row));
    out[idx] = T(w * s);
    """

    static let fp8Gemv = """
    uint rows = fp8_load_u32(meta, 0u);
    uint cols = fp8_load_u32(meta, 1u);
    uint batch = fp8_load_u32(meta, 2u);
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.z;
    if (row >= rows || b >= batch) {
        return;
    }
    ulong rowBase = ulong(row) * ulong(cols);
    ulong xBase = ulong(b) * ulong(cols);
    float acc = 0.0f;
    for (uint col = lane; col < cols; col += 32u) {
        float w = fp8_decode(fp8_load_u8(codes, rowBase + ulong(col)), FMT);
        float xv = fp8_load_f32(x, xBase + ulong(col));
        acc = fma(w, xv, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        float s = fp8_load_f32(scales, (GRAN == 0) ? 0ul : ulong(row));
        out[ulong(b) * ulong(rows) + ulong(row)] = T(total * s);
    }
    """

    static let mxfp8Dequant = """
    uint rows = fp8_load_u32(meta, 0u);
    uint cols = fp8_load_u32(meta, 1u);
    uint blocks = fp8_load_u32(meta, 2u);
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (row >= rows || col >= cols) {
        return;
    }
    ulong idx = ulong(row) * ulong(cols) + ulong(col);
    ulong sIdx = ulong(row) * ulong(blocks) + ulong(col >> 5);
    float w = fp8_decode(fp8_load_u8(codes, idx), FMT);
    uint e = fp8_load_u8(scales, sIdx);
    out[idx] = T(fp8_scale_by_e8m0(w, e));
    """

    static let mxfp8Gemv = """
    uint rows = fp8_load_u32(meta, 0u);
    uint cols = fp8_load_u32(meta, 1u);
    uint batch = fp8_load_u32(meta, 2u);
    uint blocks = fp8_load_u32(meta, 3u);
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.z;
    if (row >= rows || b >= batch) {
        return;
    }
    ulong rowBase = ulong(row) * ulong(cols);
    ulong sBase = ulong(row) * ulong(blocks);
    ulong xBase = ulong(b) * ulong(cols);
    float rowAcc = 0.0f;
    for (uint blk = 0u; blk < blocks; ++blk) {
        uint col = (blk << 5) + lane;
        float w = fp8_decode(fp8_load_u8(codes, rowBase + ulong(col)), FMT);
        float xv = fp8_load_f32(x, xBase + ulong(col));
        float blkDot = simd_sum(w * xv);
        if (lane == 0u) {
            uint e = fp8_load_u8(scales, sBase + ulong(blk));
            rowAcc += fp8_scale_by_e8m0(blkDot, e);
        }
    }
    if (lane == 0u) {
        out[ulong(b) * ulong(rows) + ulong(row)] = T(rowAcc);
    }
    """
}

private let fp8DequantKernel = MLXFast.metalKernel(
    name: "basalt_fp8_dequant",
    inputNames: ["codes", "scales", "meta"],
    outputNames: ["out"],
    source: FP8MetalSource.fp8Dequant,
    header: FP8MetalSource.header
)

private let fp8GemvKernel = MLXFast.metalKernel(
    name: "basalt_fp8_gemv",
    inputNames: ["x", "codes", "scales", "meta"],
    outputNames: ["out"],
    source: FP8MetalSource.fp8Gemv,
    header: FP8MetalSource.header
)

private let mxfp8DequantKernel = MLXFast.metalKernel(
    name: "basalt_mxfp8_dequant",
    inputNames: ["codes", "scales", "meta"],
    outputNames: ["out"],
    source: FP8MetalSource.mxfp8Dequant,
    header: FP8MetalSource.header
)

private let mxfp8GemvKernel = MLXFast.metalKernel(
    name: "basalt_mxfp8_gemv",
    inputNames: ["x", "codes", "scales", "meta"],
    outputNames: ["out"],
    source: FP8MetalSource.mxfp8Gemv,
    header: FP8MetalSource.header
)
