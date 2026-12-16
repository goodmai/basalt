import Foundation
import MLX

package enum Qwen4UzuActivation: Int {
    case silu = 0
    case gelu = 1
    case sigmoid = 2
    case identity = 3
}

package struct Qwen4BlockAttnResInputs {
    package let sources: MLXArray
    package let queries: MLXArray
    package let eps: Float
    package let normalizeValues: Bool

    package init(sources: MLXArray, queries: MLXArray, eps: Float = 1e-6, normalizeValues: Bool = true) {
        self.sources = sources
        self.queries = queries
        self.eps = eps
        self.normalizeValues = normalizeValues
    }
}

package enum Qwen4FusedGatedOpsKernel {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    package static func gatedActMul(
        gate: MLXArray,
        value: MLXArray,
        activation: Qwen4UzuActivation = .silu
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(gate.dtype),
              gate.dtype == value.dtype,
              gate.shape == value.shape,
              gate.size > 0
        else { return nil }
        let total = gate.size
        let params = MLXArray([UInt32(total), UInt32(activation.rawValue), 0, 0, 0, 0, 0, 0])
        let tgX = min(256, max(32, (((total + 3) / 4 + 31) / 32) * 32))
        let gridX = (((total + 3) / 4 + tgX - 1) / tgX) * tgX
        let out = qwen4UzuGatedActMulKernel(
            [contiguous(gate.reshaped(total)), contiguous(value.reshaped(total)), params],
            template: [("T", gate.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [gate.dtype]
        )[0]
        return out.reshaped(gate.shape)
    }

    package static func gatedResidualExpand(_ input: MLXArray, hcCount: Int) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(input.dtype),
              input.ndim >= 2,
              input.size > 0,
              hcCount > 0
        else { return nil }
        let modelDim = input.dim(-1)
        let rows = input.size / max(1, modelDim)
        let total = rows * hcCount * modelDim
        guard rows > 0, modelDim > 0, total <= Int(Int32.max) else { return nil }
        let params = MLXArray([UInt32(rows), UInt32(hcCount), UInt32(modelDim), UInt32(total), 0, 0, 0, 0])
        let tgX = min(256, max(32, ((total + 31) / 32) * 32))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let out = qwen4UzuGatedResidualExpandKernel(
            [contiguous(input.reshaped(rows, modelDim)), params],
            template: [("T", input.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, hcCount * modelDim]],
            outputDTypes: [input.dtype]
        )[0]
        return out.reshaped(Array(input.shape.dropLast()) + [hcCount * modelDim])
    }

    package static func gatedResidualMix(
        streams: MLXArray,
        logits: MLXArray,
        hcCount: Int,
        hiddenSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(streams.dtype),
              streams.dtype == logits.dtype,
              streams.shape == logits.shape,
              streams.ndim >= 2,
              streams.size > 0,
              hcCount > 0,
              hiddenSize > 0,
              streams.dim(-1) == hcCount * hiddenSize
        else { return nil }
        let rows = streams.size / (hcCount * hiddenSize)
        guard rows > 0, rows <= 65_535 else { return nil }
        let params = MLXArray([UInt32(rows), UInt32(hcCount), UInt32(hiddenSize), 0, 0, 0, 0, 0])
        let tgX = min(256, max(32, ((hiddenSize + 31) / 32) * 32))
        let gridX = ((hiddenSize + tgX - 1) / tgX) * tgX
        let out = qwen4UzuGatedResidualMixKernel(
            [contiguous(streams.reshaped(rows, hcCount, hiddenSize)), contiguous(logits.reshaped(rows, hcCount, hiddenSize)), params],
            template: [("T", streams.dtype)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, hiddenSize]],
            outputDTypes: [streams.dtype]
        )[0]
        return out.reshaped(Array(streams.shape.dropLast()) + [hiddenSize])
    }

    package static func gatedResidualUpdate(
        streams: MLXArray,
        injectionLogits: MLXArray,
        update: MLXArray,
        hcCount: Int,
        rawInjection: Bool = true
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(streams.dtype),
              supported.contains(injectionLogits.dtype),
              supported.contains(update.dtype),
              streams.ndim == 3,
              update.ndim == 3,
              injectionLogits.ndim == 3,
              hcCount > 0,
              streams.size > 0
        else { return nil }
        let (b, s, hcH) = (streams.dim(0), streams.dim(1), streams.dim(2))
        let modelDim = update.dim(2)
        guard modelDim > 0, hcCount * modelDim == hcH,
              update.shape == [b, s, modelDim],
              injectionLogits.shape == [b, s, hcCount],
              b * s <= 65_535
        else { return nil }
        let rows = b * s
        let total = rows * hcH
        let params = MLXArray([UInt32(rows), UInt32(hcCount), UInt32(modelDim), UInt32(total), rawInjection ? 1 : 0, 0, 0, 0])
        let tgX = min(256, max(32, ((hcH + 31) / 32) * 32))
        let gridX = ((hcH + tgX - 1) / tgX) * tgX
        let out = qwen4UzuGatedResidualUpdateKernel(
            [
                contiguous(streams.reshaped(rows, hcH)),
                contiguous(injectionLogits.reshaped(rows, hcCount)),
                contiguous(update.reshaped(rows, modelDim)),
                params,
            ],
            template: [("T", streams.dtype), ("TI", injectionLogits.dtype), ("TU", update.dtype)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, hcH]],
            outputDTypes: [streams.dtype]
        )[0]
        return out.reshaped(b, s, hcH)
    }

    package static func blockAttnRes(_ inp: Qwen4BlockAttnResInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.sources.dtype),
              supported.contains(inp.queries.dtype),
              inp.sources.ndim == 3,
              inp.queries.ndim == 2,
              inp.eps.isFinite, inp.eps >= 0
        else { return nil }
        let (sourceCount, numRows, modelDim) = (inp.sources.dim(0), inp.sources.dim(1), inp.sources.dim(2))
        let queryCount = inp.queries.dim(0)
        guard sourceCount >= 1, sourceCount <= 32,
              queryCount >= 1, queryCount <= 8,
              numRows >= 1, numRows <= 65_535,
              modelDim >= 1, inp.queries.dim(1) == modelDim
        else { return nil }
        let params = MLXArray([
            UInt32(sourceCount), UInt32(numRows), UInt32(modelDim),
            UInt32(queryCount), inp.eps.bitPattern, inp.normalizeValues ? 1 : 0, 0, 0,
        ])
        return qwen4UzuBlockAttnResKernel(
            [contiguous(inp.sources), contiguous(inp.queries.asType(.float32)), params],
            template: [("T", inp.sources.dtype)],
            grid: (256, numRows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[queryCount, numRows, modelDim]],
            outputDTypes: [inp.sources.dtype]
        )[0]
    }
}

private let fusedGatedOpsHeader = """
    #include <metal_simdgroup>
    #include <metal_math>

    template <typename P>
    inline uint q4fg_u32(P ptr, int idx) {
        return uint(ptr[idx]);
    }

    inline float q4fg_act(float v, uint act_type) {
        if (act_type == 0u) {
            return (v < -88.0f) ? 0.0f : (v / (1.0f + metal::precise::exp(-v)));
        }
        if (act_type == 1u) {
            const float c = 0.7978845608f * (v + 0.044715f * v * v * v);
            return 0.5f * v * (1.0f + metal::precise::tanh(metal::clamp(c, -20.0f, 20.0f)));
        }
        if (act_type == 2u) {
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-v));
        }
        return v;
    }
    """

private let qwen4UzuGatedActMulKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gated_act_mul",
    inputNames: ["gate", "val", "params"],
    outputNames: ["out"],
    source: """
        const uint total = q4fg_u32(params, 0);
        const uint act_type = q4fg_u32(params, 1);
        const uint base = uint(thread_position_in_grid.x) * 4u;
        if (base >= total) { return; }
        const uint valid = min(4u, total - base);
        for (uint i = 0u; i < valid; ++i) {
            const uint idx = base + i;
            const float g = float(gate[idx]);
            const float v = float(val[idx]);
            out[idx] = static_cast<T>(q4fg_act(g, act_type) * v);
        }
        """,
    header: fusedGatedOpsHeader
)

private let qwen4UzuGatedResidualExpandKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gated_residual_expand",
    inputNames: ["inp", "params"],
    outputNames: ["out"],
    source: """
        const uint hc_count = q4fg_u32(params, 1);
        const uint model_dim = q4fg_u32(params, 2);
        const uint total = q4fg_u32(params, 3);
        const uint pos = uint(thread_position_in_grid.x);
        if (pos >= total) { return; }
        const uint row = pos / (hc_count * model_dim);
        const uint col = pos - (pos / model_dim) * model_dim;
        out[pos] = inp[ulong(row) * ulong(model_dim) + ulong(col)];
        """,
    header: fusedGatedOpsHeader
)

private let qwen4UzuGatedResidualMixKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gated_residual_mix",
    inputNames: ["streams", "logits", "params"],
    outputNames: ["out"],
    source: """
        const uint rows = q4fg_u32(params, 0);
        const uint hc_count = q4fg_u32(params, 1);
        const uint hidden_size = q4fg_u32(params, 2);
        const uint col = uint(thread_position_in_grid.x);
        const uint row = uint(thread_position_in_grid.y);
        if (col >= hidden_size || row >= rows) { return; }
        const ulong base = ulong(row) * ulong(hc_count) * ulong(hidden_size) + ulong(col);
        float acc = 0.0f;
        for (uint s = 0u; s < hc_count; ++s) {
            const ulong idx = base + ulong(s) * ulong(hidden_size);
            const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(logits[idx])));
            acc = fma(sig, float(streams[idx]), acc);
        }
        out[ulong(row) * ulong(hidden_size) + ulong(col)] = static_cast<T>(acc / float(hc_count));
        """,
    header: fusedGatedOpsHeader
)

private let qwen4UzuGatedResidualUpdateKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_gated_residual_update",
    inputNames: ["streams", "inj", "upd", "params"],
    outputNames: ["out"],
    source: """
        const uint rows = q4fg_u32(params, 0);
        const uint hc_count = q4fg_u32(params, 1);
        const uint model_dim = q4fg_u32(params, 2);
        const uint col = uint(thread_position_in_grid.x);
        const uint row = uint(thread_position_in_grid.y);
        const uint raw_inj = q4fg_u32(params, 4);
        const uint hc_hidden = hc_count * model_dim;
        if (col >= hc_hidden || row >= rows) { return; }
        const uint s_idx = col / model_dim;
        const uint c = col - s_idx * model_dim;
        float iw = float(inj[ulong(row) * ulong(hc_count) + ulong(s_idx)]);
        if (raw_inj != 0u) {
            const float scaled = iw / float(hc_count);
            iw = float(static_cast<TI>(metal::precise::divide(2.0f, 1.0f + metal::precise::exp(-scaled))));
        }
        const ulong out_idx = ulong(row) * ulong(hc_hidden) + ulong(col);
        const float uv = float(upd[ulong(row) * ulong(model_dim) + ulong(c)]);
        out[out_idx] = static_cast<T>(fma(uv, iw, float(streams[out_idx])));
        """,
    header: fusedGatedOpsHeader
)

private let qwen4UzuBlockAttnResKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_block_attn_res",
    inputNames: ["sources", "queries", "params"],
    outputNames: ["out"],
    source: """
        const uint S = q4fg_u32(params, 0);
        const uint R = q4fg_u32(params, 1);
        const uint D = q4fg_u32(params, 2);
        const uint Q = q4fg_u32(params, 3);
        const float eps = metal::max(as_type<float>(q4fg_u32(params, 4)), 1e-12f);
        const uint norm_vals = q4fg_u32(params, 5);
        const uint row = uint(threadgroup_position_in_grid.y);
        if (row >= R) { return; }
        const uint tid = uint(thread_index_in_threadgroup);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const ulong src_stride = ulong(R) * ulong(D);

        threadgroup float sg_red[9][8];
        threadgroup float w_mat[8 * 32];
        threadgroup float s_scales[32];

        for (uint src = 0u; src < S; ++src) {
            const ulong s_base = ulong(src) * src_stride + ulong(row) * ulong(D);
            float ss = 0.0f;
            float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c = tid; c < D; c += 256u) {
                const float v = float(sources[s_base + ulong(c)]);
                ss = fma(v, v, ss);
                for (uint q = 0u; q < Q; ++q) {
                    dots[q] = fma(v, float(queries[ulong(q) * ulong(D) + ulong(c)]), dots[q]);
                }
            }
            ss = simd_sum(ss);
            if (lane == 0u) { sg_red[0][sg] = ss; }
            for (uint q = 0u; q < Q; ++q) {
                const float dq = simd_sum(dots[q]);
                if (lane == 0u) { sg_red[1u + q][sg] = dq; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot_ss = simd_sum(lane < 8u ? sg_red[0][lane] : 0.0f);
                const float inv = metal::precise::rsqrt(tot_ss / float(D) + eps);
                if (lane == 0u) { s_scales[src] = inv; }
                for (uint q = 0u; q < Q; ++q) {
                    const float tot_d = simd_sum(lane < 8u ? sg_red[1u + q][lane] : 0.0f);
                    if (lane == 0u) { w_mat[q * 32u + src] = tot_d * inv; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg == 0u && lane < Q) {
            threadgroup float* qw = w_mat + lane * 32u;
            float mx = -INFINITY;
            for (uint s = 0u; s < S; ++s) { mx = metal::max(mx, qw[s]); }
            float tot = 0.0f;
            if (mx > -INFINITY) {
                for (uint s = 0u; s < S; ++s) {
                    const float ew = metal::precise::exp(qw[s] - mx);
                    qw[s] = ew;
                    tot += ew;
                }
            }
            const float inv_tot = (tot > 0.0f) ? metal::precise::divide(1.0f, tot) : 0.0f;
            for (uint s = 0u; s < S; ++s) {
                qw[s] = qw[s] * inv_tot * (norm_vals != 0u ? s_scales[s] : 1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < D; c += 256u) {
            for (uint q = 0u; q < Q; ++q) {
                float mixed = 0.0f;
                for (uint s = 0u; s < S; ++s) {
                    mixed = fma(w_mat[q * 32u + s], float(sources[ulong(s) * src_stride + ulong(row) * ulong(D) + ulong(c)]), mixed);
                }
                out[(ulong(q) * ulong(R) + ulong(row)) * ulong(D) + ulong(c)] = static_cast<T>(mixed);
            }
        }
        """,
    header: fusedGatedOpsHeader
)
