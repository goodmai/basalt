import BasaltCore
import Foundation
import MLX

package struct KIVI2BitQuantizedSlice {
    package let packed: MLXArray
    package let mins: MLXArray
    package let scales: MLXArray
}

package enum KIVI2BitQuantKernel {
    private static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package static func encodeKeys(
        _ slice: MLXArray,
        precision: KIVIScalePrecision
    ) -> KIVI2BitQuantizedSlice? {
        guard canRun(slice) else { return nil }
        let (batch, heads, tokens, dim) = (slice.dim(0), slice.dim(1), slice.dim(2), slice.dim(3))
        let packedCols = (dim + 3) / 4
        let scaleDType: DType = precision == .fp16 ? .float16 : .float32
        let shapes = MLXArray([Int32(batch), Int32(heads), Int32(tokens), Int32(dim), Int32(packedCols), 0, 0, 0])
        let out = kivi2QuantKeysKernel(
            [slice, shapes],
            template: [("T", slice.dtype), ("S", scaleDType)],
            grid: (packedCols, heads, batch),
            threadGroup: (min(32, packedCols), 1, 1),
            outputShapes: [[batch, heads, tokens, packedCols], [batch, heads, 1, dim], [batch, heads, 1, dim]],
            outputDTypes: [.uint8, scaleDType, scaleDType]
        )
        return KIVI2BitQuantizedSlice(packed: out[0], mins: out[1], scales: out[2])
    }

    package static func encodeValues(
        _ slice: MLXArray,
        precision: KIVIScalePrecision
    ) -> KIVI2BitQuantizedSlice? {
        guard canRun(slice) else { return nil }
        let (batch, heads, tokens, dim) = (slice.dim(0), slice.dim(1), slice.dim(2), slice.dim(3))
        let bt = batch.multipliedReportingOverflow(by: tokens)
        guard !bt.overflow, bt.partialValue <= Int(Int32.max) else { return nil }
        let packedCols = (dim + 3) / 4
        let scaleDType: DType = precision == .fp16 ? .float16 : .float32
        let shapes = MLXArray([Int32(batch), Int32(heads), Int32(tokens), Int32(dim), Int32(packedCols), 0, 0, 0])
        let out = kivi2QuantValuesKernel(
            [slice, shapes],
            template: [("T", slice.dtype), ("S", scaleDType)],
            grid: (32, heads, bt.partialValue),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, heads, tokens, packedCols], [batch, heads, tokens], [batch, heads, tokens]],
            outputDTypes: [.uint8, scaleDType, scaleDType]
        )
        return KIVI2BitQuantizedSlice(packed: out[0], mins: out[1], scales: out[2])
    }

    private static func canRun(_ slice: MLXArray) -> Bool {
        guard Device.defaultDevice() == .gpu,
              slice.ndim == 4,
              supportedDTypes.contains(slice.dtype)
        else { return false }
        let (batch, heads, tokens, dim) = (slice.dim(0), slice.dim(1), slice.dim(2), slice.dim(3))
        let limit = Int(Int32.max)
        return batch > 0 && heads > 0 && tokens > 0 && dim > 0
            && dim <= KIVI2BitFlashDecodeKernel.maxHeadDim
            && batch <= limit && heads <= limit && tokens <= limit
    }
}

private enum KIVI2BitQuantMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline bool basalt_kiviq_is_finite(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7F800000u) != 0x7F800000u;
        }

        inline uint basalt_kiviq_code(float scaled) {
            return (scaled >= 0.5f ? 1u : 0u)
                 + (scaled >= 1.5f ? 1u : 0u)
                 + (scaled >= 2.5f ? 1u : 0u);
        }
        """

    static let quantKeysSource = """
        const int pc = int(thread_position_in_grid.x);
        const int h = int(thread_position_in_grid.y);
        const int b = int(thread_position_in_grid.z);
        const int B = int(shapes[0]);
        const int H = int(shapes[1]);
        const int L = int(shapes[2]);
        const int D = int(shapes[3]);
        const int PC = int(shapes[4]);
        if (pc >= PC || h >= H || b >= B) { return; }

        const int d0 = pc * 4;
        const size_t bh = size_t(b) * size_t(H) + size_t(h);
        const size_t x_head = bh * size_t(L) * size_t(D);
        const size_t p_head = bh * size_t(L) * size_t(PC);
        const size_t m_head = bh * size_t(D);

        float lo[4];
        float hi[4];
        bool bad[4];
        for (int j = 0; j < 4; ++j) {
            lo[j] = INFINITY;
            hi[j] = -INFINITY;
            bad[j] = false;
        }
        for (int t = 0; t < L; ++t) {
            const size_t row = x_head + size_t(t) * size_t(D);
            for (int j = 0; j < 4; ++j) {
                const int d = d0 + j;
                if (d < D) {
                    const float v = float(x_in[row + size_t(d)]);
                    if (!basalt_kiviq_is_finite(v)) {
                        bad[j] = true;
                    } else {
                        lo[j] = metal::min(lo[j], v);
                        hi[j] = metal::max(hi[j], v);
                    }
                }
            }
        }

        S min_s[4];
        S sc_s[4];
        float min_f[4];
        float sc_f[4];
        for (int j = 0; j < 4; ++j) {
            const int d = d0 + j;
            if (d < D && !bad[j]) {
                const float raw_sc = metal::precise::divide(hi[j] - lo[j], 3.0f);
                min_s[j] = static_cast<S>(lo[j]);
                sc_s[j] = static_cast<S>(raw_sc);
                min_f[j] = float(min_s[j]);
                sc_f[j] = float(sc_s[j]);
                if (!basalt_kiviq_is_finite(min_f[j]) || !basalt_kiviq_is_finite(sc_f[j])) {
                    bad[j] = true;
                }
            } else {
                min_s[j] = static_cast<S>(0.0f);
                sc_s[j] = static_cast<S>(0.0f);
                min_f[j] = 0.0f;
                sc_f[j] = 0.0f;
            }
        }

        for (int t = 0; t < L; ++t) {
            const size_t row = x_head + size_t(t) * size_t(D);
            uchar packed_byte = 0u;
            for (int j = 0; j < 4; ++j) {
                const int d = d0 + j;
                if (d < D && !bad[j] && sc_f[j] > 0.0f) {
                    const float v = float(x_in[row + size_t(d)]);
                    const float scaled = metal::precise::divide(v - min_f[j], sc_f[j]);
                    if (!basalt_kiviq_is_finite(scaled)) {
                        bad[j] = true;
                    } else {
                        packed_byte |= uchar(basalt_kiviq_code(scaled) << uint(j * 2));
                    }
                }
            }
            packed_out[p_head + size_t(t) * size_t(PC) + size_t(pc)] = packed_byte;
        }

        for (int j = 0; j < 4; ++j) {
            const int d = d0 + j;
            if (d < D) {
                mins_out[m_head + size_t(d)] = bad[j] ? static_cast<S>(NAN) : min_s[j];
                scales_out[m_head + size_t(d)] = bad[j] ? static_cast<S>(NAN) : sc_s[j];
            }
        }
        """

    static let quantValuesSource = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y);
        const int bt = int(threadgroup_position_in_grid.z);
        const int B = int(shapes[0]);
        const int H = int(shapes[1]);
        const int L = int(shapes[2]);
        const int D = int(shapes[3]);
        const int PC = int(shapes[4]);
        if (h >= H || bt >= B * L) { return; }

        const int b = bt / L;
        const int t = bt - b * L;
        const size_t bh = size_t(b) * size_t(H) + size_t(h);
        const size_t tok_idx = bh * size_t(L) + size_t(t);
        const size_t x_row = tok_idx * size_t(D);
        const size_t p_row = tok_idx * size_t(PC);

        float local_min = INFINITY;
        float local_max = -INFINITY;
        float local_bad = 0.0f;
        for (int d = lane; d < D; d += 32) {
            const float v = float(x_in[x_row + size_t(d)]);
            if (!basalt_kiviq_is_finite(v)) {
                local_bad = 1.0f;
            } else {
                local_min = metal::min(local_min, v);
                local_max = metal::max(local_max, v);
            }
        }
        const float lo = simd_min(local_min);
        const float hi = simd_max(local_max);
        bool row_bad = simd_max(local_bad) > 0.5f;

        const float raw_sc = metal::precise::divide(hi - lo, 3.0f);
        const S min_s = static_cast<S>(lo);
        const S sc_s = static_cast<S>(raw_sc);
        const float min_f = float(min_s);
        const float sc_f = float(sc_s);
        if (!basalt_kiviq_is_finite(min_f) || !basalt_kiviq_is_finite(sc_f)) {
            row_bad = true;
        }

        float scaled_bad = 0.0f;
        for (int pc = lane; pc < PC; pc += 32) {
            const int d0 = pc * 4;
            uchar packed_byte = 0u;
            if (!row_bad && sc_f > 0.0f) {
                for (int j = 0; j < 4; ++j) {
                    const int d = d0 + j;
                    if (d < D) {
                        const float v = float(x_in[x_row + size_t(d)]);
                        const float scaled = metal::precise::divide(v - min_f, sc_f);
                        if (!basalt_kiviq_is_finite(scaled)) {
                            scaled_bad = 1.0f;
                        } else {
                            packed_byte |= uchar(basalt_kiviq_code(scaled) << uint(j * 2));
                        }
                    }
                }
            }
            packed_out[p_row + size_t(pc)] = packed_byte;
        }

        const bool any_bad = row_bad || (simd_max(scaled_bad) > 0.5f);
        if (lane == 0) {
            mins_out[tok_idx] = any_bad ? static_cast<S>(NAN) : min_s;
            scales_out[tok_idx] = any_bad ? static_cast<S>(NAN) : sc_s;
        }
        """
}

private let kivi2QuantKeysKernel = MLXFast.metalKernel(
    name: "basalt_kivi2_quantize_k",
    inputNames: ["x_in", "shapes"],
    outputNames: ["packed_out", "mins_out", "scales_out"],
    source: KIVI2BitQuantMSL.quantKeysSource,
    header: KIVI2BitQuantMSL.header,
    ensureRowContiguous: true
)

private let kivi2QuantValuesKernel = MLXFast.metalKernel(
    name: "basalt_kivi2_quantize_v",
    inputNames: ["x_in", "shapes"],
    outputNames: ["packed_out", "mins_out", "scales_out"],
    source: KIVI2BitQuantMSL.quantValuesSource,
    header: KIVI2BitQuantMSL.header,
    ensureRowContiguous: true
)
