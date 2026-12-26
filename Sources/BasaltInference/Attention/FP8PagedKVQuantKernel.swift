import BasaltCore
import Foundation
import MLX

package enum FP8PagedKVQuantKernel {
    private static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package static func quantize(_ tensor: MLXArray, format: FP8KVFormat) -> (codes: MLXArray, scales: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              tensor.ndim == 4,
              supportedDTypes.contains(tensor.dtype)
        else { return nil }
        let (batch, kvHeads, seqLen, headDim) = (tensor.dim(0), tensor.dim(1), tensor.dim(2), tensor.dim(3))
        let limit = Int(Int32.max)
        let bt = batch.multipliedReportingOverflow(by: seqLen)
        guard batch > 0, kvHeads > 0, seqLen > 0, headDim > 0,
              batch <= limit, kvHeads <= limit, seqLen <= limit,
              headDim <= FP8PagedKVMetaKernels.maxHeadDim,
              !bt.overflow, bt.partialValue <= limit
        else { return nil }
        let shapes = MLXArray([Int32(batch), Int32(kvHeads), Int32(seqLen), Int32(headDim)])
        let outputs = fp8QuantizeKernel(
            [contiguous(tensor), shapes],
            template: [("T", tensor.dtype), ("IS_E5M2", format == .e5m2)],
            grid: (32, kvHeads, bt.partialValue),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, seqLen, kvHeads, headDim], [batch, seqLen, kvHeads]],
            outputDTypes: [.uint8, .float32]
        )
        return (outputs[0], outputs[1])
    }
}

private let fp8QuantizeHeader = """
    #include <metal_math>
    #include <metal_simdgroup>

    inline bool basalt_fp8q_is_finite(float v) {
        const uint bits = as_type<uint>(v);
        return (bits & 0x7F800000u) != 0x7F800000u;
    }

    inline uchar basalt_fp8q_encode_e4m3fn(float scaled) {
        const uint bits = as_type<uint>(scaled);
        const uchar sign = uchar((bits >> 24) & 0x80u);
        const uint abs_bits = bits & 0x7FFFFFFFu;
        if (abs_bits > 0x7F800000u) { return sign | 0x7Fu; }
        if (abs_bits >= 0x43E00000u) { return sign | 0x7Eu; }
        if (abs_bits < 0x3C800000u) {
            const uint sub = uint(metal::rint(metal::abs(scaled) * 512.0f));
            return sign | uchar(min(sub, 8u));
        }
        int e4_exp = int((abs_bits >> 23) & 0xFFu) - 120;
        const uint f_mant = abs_bits & 0x007FFFFFu;
        uint q = f_mant >> 20;
        const uint rem = f_mant & 0x000FFFFFu;
        if (rem > 0x00080000u || (rem == 0x00080000u && (q & 1u) == 1u)) {
            q += 1u;
        }
        if (q == 8u) {
            q = 0u;
            e4_exp += 1;
        }
        if (e4_exp == 15 && q >= 7u) { return sign | 0x7Eu; }
        return sign | uchar((uint(e4_exp) << 3) | q);
    }

    inline uchar basalt_fp8q_encode_e5m2(float scaled) {
        const uint bits = as_type<uint>(scaled);
        const uchar sign = uchar((bits >> 24) & 0x80u);
        const uint abs_bits = bits & 0x7FFFFFFFu;
        if (abs_bits > 0x7F800000u) { return sign | 0x7Eu; }
        if (abs_bits == 0x7F800000u) { return sign | 0x7Cu; }
        if (abs_bits >= 0x47700000u) { return sign | 0x7Bu; }
        if (abs_bits < 0x38800000u) {
            const uint sub = uint(metal::rint(metal::abs(scaled) * 65536.0f));
            return sign | uchar(min(sub, 4u));
        }
        int e5_exp = int((abs_bits >> 23) & 0xFFu) - 112;
        const uint f_mant = abs_bits & 0x007FFFFFu;
        uint q = f_mant >> 21;
        const uint rem = f_mant & 0x001FFFFFu;
        if (rem > 0x00100000u || (rem == 0x00100000u && (q & 1u) == 1u)) {
            q += 1u;
        }
        if (q == 4u) {
            q = 0u;
            e5_exp += 1;
        }
        if (e5_exp >= 31) { return sign | 0x7Bu; }
        return sign | uchar((uint(e5_exp) << 2) | q);
    }
    """

private let fp8QuantizeSource = """
    const int lane = int(thread_index_in_simdgroup);
    const int h = int(threadgroup_position_in_grid.y);
    const int bt = int(threadgroup_position_in_grid.z);
    const int B = int(shapes[0]);
    const int H = int(shapes[1]);
    const int L = int(shapes[2]);
    const int D = int(shapes[3]);
    if (h >= H || bt >= B * L) { return; }

    const int b = bt / L;
    const int t = bt - b * L;
    const size_t in_base = ((size_t(b) * size_t(H) + size_t(h)) * size_t(L) + size_t(t)) * size_t(D);
    const size_t scale_idx = (size_t(b) * size_t(L) + size_t(t)) * size_t(H) + size_t(h);
    const size_t out_base = scale_idx * size_t(D);

    float local_max = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = float(x_in[in_base + size_t(d)]);
        if (basalt_fp8q_is_finite(v)) {
            local_max = metal::max(local_max, metal::abs(v));
        }
    }
    const float amax = simd_max(local_max);
    const float max_finite = IS_E5M2 ? 57344.0f : 448.0f;
    const float raw_scale = metal::precise::divide(amax, max_finite);
    const float scale = (amax > 0.0f) ? metal::max(raw_scale, 1.17549435e-38f) : 1.0f;
    if (lane == 0) {
        scales_out[scale_idx] = scale;
    }
    for (int d = lane; d < D; d += 32) {
        const float v = float(x_in[in_base + size_t(d)]);
        const float scaled = metal::precise::divide(v, scale);
        codes_out[out_base + size_t(d)] = IS_E5M2
            ? basalt_fp8q_encode_e5m2(scaled)
            : basalt_fp8q_encode_e4m3fn(scaled);
    }
    """

private let fp8QuantizeKernel = MLXFast.metalKernel(
    name: "basalt_fp8_quantize_kv",
    inputNames: ["x_in", "shapes"],
    outputNames: ["codes_out", "scales_out"],
    source: fp8QuantizeSource,
    header: fp8QuantizeHeader
)
