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

    static func flattenedRows(for shape: [Int]) -> Int? {
        guard (2 ... 3).contains(shape.count), let cols = shape.last,
              cols > 0, cols <= Int(Int32.max), cols.isMultiple(of: MXFP6Constants.blockSize) else { return nil }
        let experts = shape.count == 3 ? shape[0] : 1
        let rows = shape[shape.count - 2]
        guard experts > 0, rows > 0, rows <= Int(Int32.max) / experts else { return nil }
        return experts * rows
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

    package var packedRowWords: Int {
        numBlocksPerRow * 6
    }
}

package enum MXFP6MetalKernels {
    package static let gemvKernelName = "basalt_mxfp6_gemv"
    package static let kernelCategory = "mxfp6"
    @TaskLocal package static var registry: NativeKernelStatusRegistry = .shared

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
        guard MXFP6Buffers.flattenedRows(for: [rows, cols]) != nil else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
        let expectedPackedCols = (cols / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
        let expectedScaleCols = cols / MXFP6Constants.blockSize
        guard buffers.packed.dtype == .uint8,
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
        let tgGroupsY = (buffers.rows - 1) / 16 + 1
        let gridY = tgGroupsY * 4
        precondition(tokens <= Int(Int32.max) && gridY <= Int(Int32.max))
        let outType = supportedFloatDType(x.dtype)
        guard isGPUActive else {
            registry.recordKernelFallback(gemvKernelName, category: kernelCategory, reason: "cpu_device")
            let out = MLX.matmul(x.asType(.float32), cpuDequantize(buffers).T)
            return out.dtype == x.dtype ? out : out.asType(x.dtype)
        }
        let xClean = contiguous((x.dtype == outType ? x : x.asType(outType)).reshaped(tokens, buffers.cols))
        let packedWords = contiguous(buffers.packed).view(dtype: .uint32)
        let rawOut = mxfp6GemvKernel(
            [
                xClean,
                packedWords,
                contiguous(buffers.scales),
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
        registry.recordKernelHit(gemvKernelName, category: kernelCategory, uses64BitOffsets: true)
        return (rawOut.dtype == x.dtype ? rawOut : rawOut.asType(x.dtype)).reshaped(leading + [buffers.rows])
    }

    private static func supportedFloatDType(_ dtype: DType) -> DType {
        (dtype == .float16 || dtype == .bfloat16 || dtype == .float32) ? dtype : .float32
    }

    private static func cpuDequantize(_ buffers: MXFP6Buffers) -> MLXArray {
        let bytes = buffers.packed.reshaped(-1, MXFP6Constants.bytesPerPack).asType(.int32)
        let words = bytes[0..., 0] | (bytes[0..., 1] << 8) | (bytes[0..., 2] << 16)
        let shifts = MLXArray([Int32(0), 6, 12, 18])
        let codes = (words.expandedDimensions(axis: 1) >> shifts) & Int32(MXFP6Constants.codeMask)
        let lut = MLXArray(MXFP6FormatCore.table(for: buffers.format))
        let scaleLUT = MLXArray((UInt8.min ... UInt8.max).map(MXFP6FormatCore.decodeE8M0))
        let scales = MLX.take(scaleLUT, buffers.scales, axis: 0).reshaped(-1, 1)
        let values = MLX.take(lut, codes, axis: 0).reshaped(-1, MXFP6Constants.blockSize)
        return (values * scales).reshaped(buffers.rows, buffers.cols)
    }
}

package final class MXFP6Linear: Linear, Quantized {
    @ParameterInfo(key: "scales") package var scales: MLXArray

    package let rows: Int
    package let cols: Int
    package let format: MXFP6Format

    package override var shape: (Int, Int) { (rows, cols) }
    package var packed: MLXArray { weight }
    package var groupSize: Int { MXFP6Constants.blockSize }
    package var bits: Int { 6 }
    package var mode: QuantizationMode { .affine }

    package init(buffers: MXFP6Buffers, bias: MLXArray? = nil) {
        self._scales.wrappedValue = buffers.scales
        self.rows = buffers.rows
        self.cols = buffers.cols
        self.format = buffers.format
        super.init(weight: buffers.packed, bias: bias)
    }

    package var buffers: MXFP6Buffers {
        MXFP6Buffers(packed: packed, scales: scales, rows: rows, cols: cols, format: format)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = MXFP6MetalKernels.matmul(x, buffers: buffers)
        if let bias {
            y = y + bias.asType(y.dtype)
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
    private static func lutLiteral(_ values: [Float]) -> String {
        values.map { String($0) + "f" }.joined(separator: ", ")
    }

    static let header: String = """
    #include <metal_simdgroup>

    constant float MXFP6_E3M2_LUT[64] = { \(lutLiteral(MXFP6FormatCore.e3m2Table)) };
    constant float MXFP6_E2M3_LUT[64] = { \(lutLiteral(MXFP6FormatCore.e2m3Table)) };

    template <typename P>
    inline uint mxfp6_load_meta(P ptr, uint idx) {
        return uint(ptr[idx]);
    }

    inline float mxfp6_decode_elem(uint c, bool is_e2m3) {
        return is_e2m3 ? MXFP6_E2M3_LUT[c] : MXFP6_E3M2_LUT[c];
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

    inline ulong mxfp6_clamp_row(ulong r, ulong last_row) {
        return (r < last_row) ? r : last_row;
    }

    inline uint mxfp6_extract_w24(uint word, uint q, ushort prev_lane) {
        const uint prev = simd_shuffle(word, prev_lane);
        const uint sh_lo = q << 3u;
        const uint sh_hi = (32u - sh_lo) & 31u;
        return (q == 0u) ? word : ((prev >> sh_hi) | (word << sh_lo));
    }

    inline void mxfp6_accum_row(
        uint w24,
        uint sc_byte,
        bool valid_blk,
        float x0,
        float x1,
        float x2,
        float x3,
        bool is_e2m3,
        thread float& acc,
        thread bool& has_nan
    ) {
        if (!valid_blk) {
            return;
        }
        if (sc_byte == 255u) {
            has_nan = true;
            return;
        }
        const float d0 = mxfp6_decode_elem(w24 & 0x3Fu, is_e2m3);
        const float d1 = mxfp6_decode_elem((w24 >> 6u) & 0x3Fu, is_e2m3);
        const float d2 = mxfp6_decode_elem((w24 >> 12u) & 0x3Fu, is_e2m3);
        const float d3 = mxfp6_decode_elem((w24 >> 18u) & 0x3Fu, is_e2m3);
        const float dot4 = fma(d3, x3, fma(d2, x2, fma(d1, x1, d0 * x0)));
        const float scaled = (sc_byte == 0u) ? (dot4 * 0.5f) : dot4;
        const uint exp_byte = (sc_byte == 0u) ? 1u : sc_byte;
        acc = fma(scaled, as_type<float>(exp_byte << 23), acc);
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
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong row0 = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * 4ul;
        const uint tok = thread_position_in_grid.z;
        const uint rows = uint(packed_shape[0]);
        const uint cols = uint(x_shape[1]);
        const uint num_blocks = uint(scales_shape[1]);
        const uint packed_row_words = uint(packed_shape[1]);
        const uint tokens = uint(x_shape[0]);
        if (row0 >= ulong(rows) || tok >= tokens) {
            return;
        }
        const ulong last_row = ulong(rows - 1u);
        const ulong row_w0 = mxfp6_clamp_row(row0, last_row) * ulong(packed_row_words);
        const ulong row_w1 = mxfp6_clamp_row(row0 + 1ul, last_row) * ulong(packed_row_words);
        const ulong row_w2 = mxfp6_clamp_row(row0 + 2ul, last_row) * ulong(packed_row_words);
        const ulong row_w3 = mxfp6_clamp_row(row0 + 3ul, last_row) * ulong(packed_row_words);
        const ulong sc_row_off = mxfp6_clamp_row(row0 + ulong(lane >> 2u), last_row) * ulong(num_blocks);
        const ulong x_tok_off = ulong(tok) * ulong(cols);
        const uint lane_blk = lane >> 3u;
        const uint lane_grp = lane & 7u;
        const uint q = lane & 3u;
        const ushort prev_lane = ushort((lane > 0u) ? (lane - 1u) : 0u);
        const ulong grp_word_off = ulong(lane_grp >> 2u) * 3ul + ulong(q);
        const ulong grp_col_off = ulong(lane_grp) * 4ul;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        bool nan0 = false;
        bool nan1 = false;
        bool nan2 = false;
        bool nan3 = false;
        for (uint blk_base = 0u; blk_base < num_blocks; blk_base += 4u) {
            const uint blk = blk_base + lane_blk;
            const bool valid_blk = blk < num_blocks;
            float x0 = 0.0f;
            float x1 = 0.0f;
            float x2 = 0.0f;
            float x3 = 0.0f;
            if (valid_blk) {
                const ulong x_off = x_tok_off + ulong(blk) * 32ul + grp_col_off;
                x0 = float(x[x_off]);
                x1 = float(x[x_off + 1ul]);
                x2 = float(x[x_off + 2ul]);
                x3 = float(x[x_off + 3ul]);
            }
            const uint blk_sc = blk_base + q;
            const uint sc_loaded = (lane < 16u && blk_sc < num_blocks)
                ? uint(scales[sc_row_off + ulong(blk_sc)])
                : 0u;
            const bool load_w = valid_blk && (q < 3u);
            const ulong local_word = ulong(blk) * 6ul + grp_word_off;
            const uint w0 = load_w ? packed[row_w0 + local_word] : 0u;
            const uint w1 = load_w ? packed[row_w1 + local_word] : 0u;
            const uint w2 = load_w ? packed[row_w2 + local_word] : 0u;
            const uint w3 = load_w ? packed[row_w3 + local_word] : 0u;
            const uint w24_0 = mxfp6_extract_w24(w0, q, prev_lane);
            const uint sc0 = simd_shuffle(sc_loaded, ushort(lane_blk));
            mxfp6_accum_row(w24_0, sc0, valid_blk, x0, x1, x2, x3, IS_E2M3, acc0, nan0);
            const uint w24_1 = mxfp6_extract_w24(w1, q, prev_lane);
            const uint sc1 = simd_shuffle(sc_loaded, ushort(4u | lane_blk));
            mxfp6_accum_row(w24_1, sc1, valid_blk, x0, x1, x2, x3, IS_E2M3, acc1, nan1);
            const uint w24_2 = mxfp6_extract_w24(w2, q, prev_lane);
            const uint sc2 = simd_shuffle(sc_loaded, ushort(8u | lane_blk));
            mxfp6_accum_row(w24_2, sc2, valid_blk, x0, x1, x2, x3, IS_E2M3, acc2, nan2);
            const uint w24_3 = mxfp6_extract_w24(w3, q, prev_lane);
            const uint sc3 = simd_shuffle(sc_loaded, ushort(12u | lane_blk));
            mxfp6_accum_row(w24_3, sc3, valid_blk, x0, x1, x2, x3, IS_E2M3, acc3, nan3);
        }
        const float sum0 = simd_sum(acc0);
        const float sum1 = simd_sum(acc1);
        const float sum2 = simd_sum(acc2);
        const float sum3 = simd_sum(acc3);
        const bool any_nan0 = simd_any(nan0);
        const bool any_nan1 = simd_any(nan1);
        const bool any_nan2 = simd_any(nan2);
        const bool any_nan3 = simd_any(nan3);
        if (lane == 0u) {
            const ulong y_base = ulong(tok) * ulong(rows) + row0;
            const T nan_val = static_cast<T>(as_type<float>(0x7FC00000u));
            y[y_base] = any_nan0 ? nan_val : static_cast<T>(sum0);
            if (row0 + 1ul < ulong(rows)) {
                y[y_base + 1ul] = any_nan1 ? nan_val : static_cast<T>(sum1);
            }
            if (row0 + 2ul < ulong(rows)) {
                y[y_base + 2ul] = any_nan2 ? nan_val : static_cast<T>(sum2);
            }
            if (row0 + 3ul < ulong(rows)) {
                y[y_base + 3ul] = any_nan3 ? nan_val : static_cast<T>(sum3);
            }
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
    name: MXFP6MetalKernels.gemvKernelName,
    inputNames: ["x", "packed", "scales"],
    outputNames: ["y"],
    source: MXFP6MetalSource.gemvSource,
    header: MXFP6MetalSource.header
)
