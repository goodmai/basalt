import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct MXFP6Buffers {
    package let packed: MLXArray
    package let scales: MLXArray
    package let rows: Int
    package let cols: Int
    package let format: MXFP6Format

    package init(
        packed: MLXArray,
        scales: MLXArray,
        rows: Int,
        cols: Int,
        format: MXFP6Format
    ) {
        self.packed = packed
        self.scales = scales
        self.rows = rows
        self.cols = cols
        self.format = format
    }

    package var numBlocksPerRow: Int {
        cols / MXFP6Constants.blockSize
    }

    package var groupsPerRow: Int {
        cols / MXFP6Constants.elementsPerPack
    }

    package var packedRowBytes: Int {
        groupsPerRow * MXFP6Constants.bytesPerPack
    }
}

package enum MXFP6MetalKernels {
    package static var isGPUActive: Bool {
        Device.defaultDevice() == .gpu
    }

    package static func quantize(
        _ weight: MLXArray,
        format: MXFP6Format
    ) throws(MXFP6Error) -> MXFP6Buffers {
        guard weight.ndim == 2 else {
            let r = weight.ndim >= 1 ? weight.dim(0) : 0
            let c = weight.ndim >= 2 ? weight.dim(-1) : 0
            throw .invalidDimensions(rows: r, cols: c)
        }
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        let floats = contiguous(weight.asType(.float32)).asArray(Float.self)
        let encoded = try MXFP6FormatCore.quantize(
            values: floats, rows: rows, cols: cols, format: format
        )
        let packed = MLXArray(encoded.packed, [rows, encoded.packedRowBytes])
        let scales = MLXArray(encoded.scales, [rows, encoded.scalesPerRow])
        return MXFP6Buffers(
            packed: packed, scales: scales, rows: rows, cols: cols, format: format
        )
    }

    package static func validateBuffers(_ buffers: MXFP6Buffers) throws(MXFP6Error) {
        let (rows, cols) = (buffers.rows, buffers.cols)
        guard rows > 0, cols > 0, cols.isMultiple(of: MXFP6Constants.blockSize),
              rows <= Int(UInt32.max), cols <= Int(UInt32.max) else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
        let (_, elemOverflow) = rows.multipliedReportingOverflow(by: cols)
        guard !elemOverflow else { throw .invalidDimensions(rows: rows, cols: cols) }
        let expectedPackedCols = (cols / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
        let expectedScaleCols = cols / MXFP6Constants.blockSize
        guard expectedPackedCols <= Int(UInt32.max),
              buffers.packed.dtype == .uint8,
              buffers.packed.shape == [rows, expectedPackedCols] else {
            throw .invalidPackedSize(expected: rows * expectedPackedCols, actual: buffers.packed.size)
        }
        guard buffers.scales.dtype == .uint8,
              buffers.scales.shape == [rows, expectedScaleCols] else {
            throw .invalidScaleSize(expected: rows * expectedScaleCols, actual: buffers.scales.size)
        }
    }

    package static func isValid(_ buffers: MXFP6Buffers) -> Bool {
        (try? validateBuffers(buffers)) != nil
    }

    package static func dequantize(
        _ buffers: MXFP6Buffers,
        outputDType: DType = .float32
    ) -> MLXArray {
        do throws(MXFP6Error) {
            try validateBuffers(buffers)
        } catch {
            preconditionFailure(error.localizedDescription)
        }
        let outType = supportedFloatDType(outputDType)
        guard isGPUActive else {
            let out = cpuDequantize(buffers)
            return out.dtype == outputDType ? out : out.asType(outputDType)
        }
        let tgX = min(32, buffers.groupsPerRow)
        let gridX = ((buffers.groupsPerRow + tgX - 1) / tgX) * tgX
        let meta = MLXArray([
            UInt32(buffers.rows),
            UInt32(buffers.cols),
            UInt32(buffers.numBlocksPerRow),
            UInt32(buffers.groupsPerRow),
            UInt32(buffers.packedRowBytes),
            0,
            0,
            0,
        ])
        let res = mxfp6DequantKernel(
            [
                contiguous(buffers.packed.asType(.uint8)),
                contiguous(buffers.scales.asType(.uint8)),
                meta,
            ],
            template: [
                ("T", outType),
                ("IS_E2M3", buffers.format == .e2m3),
            ],
            grid: (gridX, buffers.rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[buffers.rows, buffers.cols]],
            outputDTypes: [outType]
        )[0]
        return res.dtype == outputDType ? res : res.asType(outputDType)
    }

    package static func matmul(
        _ x: MLXArray,
        buffers: MXFP6Buffers
    ) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) == buffers.cols)
        do throws(MXFP6Error) {
            try validateBuffers(buffers)
        } catch {
            preconditionFailure(error.localizedDescription)
        }
        let leading = Array(x.shape.dropLast())
        let tokens = x.size / buffers.cols
        if tokens == 0 {
            return MLXArray.zeros(leading + [buffers.rows], dtype: x.dtype)
        }
        let (gridYBound, gridOverflow) = buffers.rows.addingReportingOverflow(3)
        precondition(tokens <= Int(UInt32.max) && !gridOverflow && gridYBound <= Int(UInt32.max))
        let outType = supportedFloatDType(x.dtype)
        guard isGPUActive else {
            let out = cpuMatmul(x, buffers: buffers, tokens: tokens, leading: leading)
            return out.dtype == x.dtype ? out : out.asType(x.dtype)
        }
        let xClean = contiguous((x.dtype == outType ? x : x.asType(outType)).reshaped(tokens, buffers.cols))
        let meta = MLXArray([
            UInt32(buffers.rows),
            UInt32(buffers.cols),
            UInt32(buffers.numBlocksPerRow),
            UInt32(buffers.groupsPerRow),
            UInt32(buffers.packedRowBytes),
            UInt32(tokens),
            0,
            0,
        ])
        let gridY = ((buffers.rows + 3) / 4) * 4
        let rawOut = mxfp6GemvKernel(
            [
                xClean,
                contiguous(buffers.packed.asType(.uint8)),
                contiguous(buffers.scales.asType(.uint8)),
                meta,
            ],
            template: [
                ("T", outType),
                ("IS_E2M3", buffers.format == .e2m3),
            ],
            grid: (32, gridY, tokens),
            threadGroup: (32, 4, 1),
            outputShapes: [[tokens, buffers.rows]],
            outputDTypes: [outType]
        )[0]
        return (rawOut.dtype == x.dtype ? rawOut : rawOut.asType(x.dtype)).reshaped(leading + [buffers.rows])
    }

    private static func supportedFloatDType(_ dtype: DType) -> DType {
        (dtype == .float16 || dtype == .bfloat16 || dtype == .float32) ? dtype : .float32
    }

    private static func cpuDequantize(_ buffers: MXFP6Buffers) -> MLXArray {
        let packed = contiguous(buffers.packed.asType(.uint8)).asArray(UInt8.self)
        let scales = contiguous(buffers.scales.asType(.uint8)).asArray(UInt8.self)
        do {
            let decoded = try MXFP6FormatCore.dequantize(
                packed: packed,
                scales: scales,
                rows: buffers.rows,
                cols: buffers.cols,
                format: buffers.format
            )
            return MLXArray(decoded, [buffers.rows, buffers.cols])
        } catch {
            preconditionFailure(error.localizedDescription)
        }
    }

    private static func cpuMatmul(
        _ x: MLXArray,
        buffers: MXFP6Buffers,
        tokens: Int,
        leading: [Int]
    ) -> MLXArray {
        let packed = contiguous(buffers.packed.asType(.uint8)).asArray(UInt8.self)
        let scales = contiguous(buffers.scales.asType(.uint8)).asArray(UInt8.self)
        do {
            let matrix = try MXFP6QuantizedMatrix(
                rows: buffers.rows,
                cols: buffers.cols,
                format: buffers.format,
                packed: packed,
                scales: scales
            )
            let xVals = contiguous(x.asType(.float32)).reshaped(tokens, buffers.cols).asArray(Float.self)
            var out = [Float]()
            out.reserveCapacity(tokens * buffers.rows)
            for t in 0 ..< tokens {
                let slice = Array(xVals[(t * buffers.cols) ..< ((t + 1) * buffers.cols)])
                let row = try MXFP6FormatCore.cpuGEMVReference(input: slice, matrix: matrix)
                out.append(contentsOf: row)
            }
            return MLXArray(out, leading + [buffers.rows])
        } catch {
            preconditionFailure(error.localizedDescription)
        }
    }
}

package final class MXFP6Linear: Linear, Quantized {
    @ParameterInfo(key: "weight") package var packed: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "bias") package var biasParam: MLXArray?

    package let rows: Int
    package let cols: Int
    package let format: MXFP6Format

    package var groupSize: Int { MXFP6Constants.blockSize }
    package var bits: Int { 6 }
    package var mode: QuantizationMode { .affine }

    package init(buffers: MXFP6Buffers, bias: MLXArray? = nil) {
        self._packed.wrappedValue = buffers.packed
        self._scales.wrappedValue = buffers.scales
        self._biasParam.wrappedValue = bias
        self.rows = buffers.rows
        self.cols = buffers.cols
        self.format = buffers.format
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
    }

    package var buffers: MXFP6Buffers {
        MXFP6Buffers(packed: packed, scales: scales, rows: rows, cols: cols, format: format)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = MXFP6MetalKernels.matmul(x, buffers: buffers)
        if let biasParam {
            y = y + biasParam.asType(y.dtype)
        }
        return y
    }

    package static func fromWeight(
        _ weight: MLXArray,
        format: MXFP6Format = .e3m2,
        bias: MLXArray? = nil
    ) throws(MXFP6Error) -> MXFP6Linear {
        let buffers = try MXFP6MetalKernels.quantize(weight, format: format)
        return MXFP6Linear(buffers: buffers, bias: bias)
    }
}

private enum MXFP6MetalSource {
    static let header = """
    #include <metal_simdgroup>

    template <typename P>
    inline uint mxfp6_load_meta(P ptr, uint idx) {
        return uint(ptr[idx]);
    }

    inline float mxfp6_decode_e3m2(uint c) {
        const uint s = (c >> 5) & 1u;
        const uint e = (c >> 2) & 0x7u;
        const uint m = c & 0x3u;
        const float mag = (e == 0u)
            ? (float(m) * 0.0625f)
            : as_type<float>(((e + 124u) << 23) | (m << 21));
        return (s != 0u) ? -mag : mag;
    }

    inline float mxfp6_decode_e2m3(uint c) {
        const uint s = (c >> 5) & 1u;
        const uint e = (c >> 3) & 0x3u;
        const uint m = c & 0x7u;
        const float mag = (e == 0u)
            ? (float(m) * 0.125f)
            : as_type<float>(((e + 126u) << 23) | (m << 20));
        return (s != 0u) ? -mag : mag;
    }

    inline float mxfp6_decode_elem(uint c, bool is_e2m3) {
        return is_e2m3 ? mxfp6_decode_e2m3(c) : mxfp6_decode_e3m2(c);
    }

    inline float mxfp6_apply_e8m0(float v, uint sc_byte) {
        if (sc_byte == 255u) {
            return as_type<float>(0x7FC00000u);
        }
        if (sc_byte == 0u) {
            return (v * 0.5f) * as_type<float>(0x00800000u);
        }
        return v * as_type<float>(sc_byte << 23);
    }
    """

    static let dequantSource = """
        const uint g = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint rows = mxfp6_load_meta(meta, 0u);
        const uint cols = mxfp6_load_meta(meta, 1u);
        const uint num_blocks = mxfp6_load_meta(meta, 2u);
        const uint groups_per_row = mxfp6_load_meta(meta, 3u);
        const uint packed_row_bytes = mxfp6_load_meta(meta, 4u);
        if (row >= rows || g >= groups_per_row) {
            return;
        }
        const ulong pack_off = ulong(row) * ulong(packed_row_bytes) + ulong(g) * 3ul;
        const uint b0 = uint(packed[pack_off]);
        const uint b1 = uint(packed[pack_off + 1ul]);
        const uint b2 = uint(packed[pack_off + 2ul]);
        const uint w24 = b0 | (b1 << 8) | (b2 << 16);
        const uint sc_byte = uint(scales[ulong(row) * ulong(num_blocks) + ulong(g >> 3)]);
        const ulong out_off = ulong(row) * ulong(cols) + ulong(g) * 4ul;
        out[out_off] = static_cast<T>(mxfp6_apply_e8m0(mxfp6_decode_elem(w24 & 0x3Fu, IS_E2M3), sc_byte));
        out[out_off + 1ul] = static_cast<T>(mxfp6_apply_e8m0(mxfp6_decode_elem((w24 >> 6) & 0x3Fu, IS_E2M3), sc_byte));
        out[out_off + 2ul] = static_cast<T>(mxfp6_apply_e8m0(mxfp6_decode_elem((w24 >> 12) & 0x3Fu, IS_E2M3), sc_byte));
        out[out_off + 3ul] = static_cast<T>(mxfp6_apply_e8m0(mxfp6_decode_elem((w24 >> 18) & 0x3Fu, IS_E2M3), sc_byte));
    """

    static let gemvSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y;
        const uint tok = thread_position_in_grid.z;
        const uint rows = mxfp6_load_meta(meta, 0u);
        const uint cols = mxfp6_load_meta(meta, 1u);
        const uint num_blocks = mxfp6_load_meta(meta, 2u);
        const uint groups_per_row = mxfp6_load_meta(meta, 3u);
        const uint packed_row_bytes = mxfp6_load_meta(meta, 4u);
        const uint tokens = mxfp6_load_meta(meta, 5u);
        if (row >= rows || tok >= tokens) {
            return;
        }
        const ulong row_pack_off = ulong(row) * ulong(packed_row_bytes);
        const ulong row_scale_off = ulong(row) * ulong(num_blocks);
        const ulong x_tok_off = ulong(tok) * ulong(cols);
        float acc = 0.0f;
        bool has_nan = false;
        for (uint g = lane; g < groups_per_row; g += 32u) {
            const ulong p_off = row_pack_off + ulong(g) * 3ul;
            const uint b0 = uint(packed[p_off]);
            const uint b1 = uint(packed[p_off + 1ul]);
            const uint b2 = uint(packed[p_off + 2ul]);
            const uint w24 = b0 | (b1 << 8) | (b2 << 16);
            const float d0 = mxfp6_decode_elem(w24 & 0x3Fu, IS_E2M3);
            const float d1 = mxfp6_decode_elem((w24 >> 6) & 0x3Fu, IS_E2M3);
            const float d2 = mxfp6_decode_elem((w24 >> 12) & 0x3Fu, IS_E2M3);
            const float d3 = mxfp6_decode_elem((w24 >> 18) & 0x3Fu, IS_E2M3);
            const ulong x_off = x_tok_off + ulong(g) * 4ul;
            float dot4 = d0 * float(x[x_off]);
            dot4 = fma(d1, float(x[x_off + 1ul]), dot4);
            dot4 = fma(d2, float(x[x_off + 2ul]), dot4);
            dot4 = fma(d3, float(x[x_off + 3ul]), dot4);
            const uint sc_byte = uint(scales[row_scale_off + ulong(g >> 3)]);
            if (sc_byte == 255u) {
                has_nan = true;
            } else {
                acc += mxfp6_apply_e8m0(dot4, sc_byte);
            }
        }
        float total = simd_sum(acc);
        const bool any_nan = simd_any(has_nan);
        if (lane == 0u) {
            y[ulong(tok) * ulong(rows) + ulong(row)] = any_nan
                ? static_cast<T>(as_type<float>(0x7FC00000u))
                : static_cast<T>(total);
        }
    """
}

private let mxfp6DequantKernel = MLXFast.metalKernel(
    name: "mxfp6_dequant",
    inputNames: ["packed", "scales", "meta"],
    outputNames: ["out"],
    source: MXFP6MetalSource.dequantSource,
    header: MXFP6MetalSource.header
)

private let mxfp6GemvKernel = MLXFast.metalKernel(
    name: "mxfp6_gemv",
    inputNames: ["x", "packed", "scales", "meta"],
    outputNames: ["y"],
    source: MXFP6MetalSource.gemvSource,
    header: MXFP6MetalSource.header
)
