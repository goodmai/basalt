import Foundation
import MLX

package struct Qwen4NGramGateInputs {
    package let keys: MLXArray
    package let stream: MLXArray
    package let values: MLXArray
    package let keyScales: MLXArray
    package let queryScales: MLXArray
    package let convScales: MLXArray
    package let hcCount: Int
    package let hiddenSize: Int
    package let eps: Float
    package var scaleOffset: Float = 1.0
}

package enum Qwen4NGramInjectionKernel {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    package static func hashRowIndicesGPU(
        tokenIds: MLXArray,
        gpuHistory: MLXArray?,
        previousToken: Int32 = 0,
        pleVocabSize: Int,
        pleNGramSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              pleVocabSize > 0,
              pleNGramSize <= 16,
              tokenIds.size > 0
        else { return nil }
        let normalized = contiguous((tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds).asType(.int32))
        let batch = normalized.dim(0)
        let steps = normalized.dim(1)
        guard batch > 0, steps > 0 else { return nil }
        let hasHistory: Bool
        let histBuf: MLXArray
        let histLen: Int
        if let gpuHistory, gpuHistory.ndim == 2, gpuHistory.dim(0) == batch, gpuHistory.dim(1) > 0 {
            hasHistory = true
            histBuf = contiguous(gpuHistory.asType(.int32))
            histLen = gpuHistory.dim(1)
        } else {
            hasHistory = false
            histBuf = MLXArray.zeros([1, 1], dtype: .int32)
            histLen = 0
        }
        let params = MLXArray([
            UInt32(batch),
            UInt32(steps),
            UInt32(pleVocabSize),
            UInt32(max(1, pleNGramSize)),
            UInt32(histLen),
            UInt32(bitPattern: previousToken),
            UInt32(hasHistory ? 1 : 0),
            UInt32(0),
        ])
        let total = batch * steps
        let tg = min(256, max(32, ((total + 31) / 32) * 32))
        let gridX = ((total + tg - 1) / tg) * tg
        return qwen4PLENGramHashKernel(
            [normalized, histBuf, params],
            grid: (gridX, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [.int32]
        )[0]
    }

    package static func ngramGate(_ inp: Qwen4NGramGateInputs) -> (gated: MLXArray, convIn: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.keys.dtype),
              inp.keys.dtype == inp.stream.dtype,
              inp.keys.dtype == inp.values.dtype,
              supported.contains(inp.keyScales.dtype),
              supported.contains(inp.queryScales.dtype),
              supported.contains(inp.convScales.dtype),
              inp.hcCount > 0,
              inp.hiddenSize > 0,
              inp.eps.isFinite,
              inp.eps > 0,
              inp.scaleOffset.isFinite,
              inp.stream.ndim == 3,
              inp.values.ndim == 3
        else { return nil }
        let (batch, steps) = (inp.stream.dim(0), inp.stream.dim(1))
        let hcHidden = inp.hcCount * inp.hiddenSize
        guard batch > 0, steps > 0,
              inp.stream.dim(2) == hcHidden,
              inp.keys.size == batch * steps * hcHidden,
              inp.values.shape == [batch, steps, inp.hiddenSize],
              inp.keyScales.size == hcHidden,
              inp.queryScales.size == hcHidden,
              inp.convScales.size == hcHidden
        else { return nil }
        let totalRows = batch * steps * inp.hcCount
        guard totalRows <= Int(Int32.max) else { return nil }
        let params = MLXArray([
            UInt32(batch * steps),
            UInt32(inp.hcCount),
            UInt32(inp.hiddenSize),
            inp.eps.bitPattern,
            inp.scaleOffset.bitPattern,
            0, 0, 0,
        ])
        let outs = qwen4NGramGateKernel(
            [
                contiguous(inp.keys.reshaped(totalRows, inp.hiddenSize)),
                contiguous(inp.stream.reshaped(totalRows, inp.hiddenSize)),
                contiguous(inp.values.reshaped(batch * steps, inp.hiddenSize)),
                contiguous(inp.keyScales.reshaped(hcHidden)),
                contiguous(inp.queryScales.reshaped(hcHidden)),
                contiguous(inp.convScales.reshaped(hcHidden)),
                params,
            ],
            template: [
                ("T", inp.stream.dtype),
                ("TKS", inp.keyScales.dtype),
                ("TQS", inp.queryScales.dtype),
                ("TCS", inp.convScales.dtype),
            ],
            grid: (256, totalRows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[totalRows, inp.hiddenSize], [totalRows, inp.hiddenSize]],
            outputDTypes: [inp.stream.dtype, inp.stream.dtype]
        )
        return (outs[0].reshaped(batch, steps, hcHidden), outs[1].reshaped(batch, steps, hcHidden))
    }
}

private let ngramKernelHeader = """
    #include <metal_simdgroup>
    #include <metal_math>

    template <typename P>
    inline uint q4ng_u32(P ptr, int idx) {
        return uint(ptr[idx]);
    }

    template <typename P>
    inline int q4ng_i32(P ptr, int idx) {
        return int(ptr[idx]);
    }
    """

private let qwen4PLENGramHashKernel = MLXFast.metalKernel(
    name: "qwen4_ple_ngram_hash",
    inputNames: ["tokens", "hist", "params"],
    outputNames: ["row_indices"],
    source: """
        const int B = int(q4ng_u32(params, 0));
        const int S = int(q4ng_u32(params, 1));
        const int VOCAB = int(q4ng_u32(params, 2));
        const int NGRAM = int(q4ng_u32(params, 3));
        const int HIST_LEN = int(q4ng_u32(params, 4));
        const int PREV_TOK = q4ng_i32(params, 5);
        const int HAS_HIST = int(q4ng_u32(params, 6));
        const int tid = int(thread_position_in_grid.x);
        const int total = B * S;
        if (tid >= total) { return; }
        const int b = tid / S;
        const int t = tid - b * S;
        if (NGRAM <= 1) {
            const long signed_tok = long(q4ng_i32(tokens, tid));
            const long v = long(VOCAB);
            row_indices[tid] = int(((signed_tok % v) + v) % v);
            return;
        }
        ulong h = 0xcbf29ce484222325UL;
        for (int offset = -(NGRAM - 1); offset <= 0; ++offset) {
            const int pos = t + offset;
            int tok;
            if (pos >= 0) {
                tok = q4ng_i32(tokens, b * S + pos);
            } else if (HAS_HIST != 0) {
                const int hIdx = HIST_LEN + pos;
                tok = (hIdx >= 0) ? q4ng_i32(hist, b * HIST_LEN + hIdx) : 0;
            } else {
                tok = PREV_TOK;
            }
            h ^= as_type<ulong>(long(tok));
            h *= 0x00000100000001b3UL;
        }
        row_indices[tid] = int(h % ulong(VOCAB));
        """,
    header: ngramKernelHeader
)

private let qwen4NGramGateKernel = MLXFast.metalKernel(
    name: "qwen4_ngram_gate",
    inputNames: ["keys", "stream", "values", "key_scales", "query_scales", "conv_scales", "params"],
    outputNames: ["gated", "conv_input"],
    source: """
        const uint num_tokens = q4ng_u32(params, 0);
        const uint stream_count = q4ng_u32(params, 1);
        const uint model_dim = q4ng_u32(params, 2);
        const float epsilon = as_type<float>(q4ng_u32(params, 3));
        const float scale_offset = as_type<float>(q4ng_u32(params, 4));
        const uint row = uint(threadgroup_position_in_grid.y);
        if (row >= num_tokens * stream_count) { return; }
        const uint tid = uint(thread_index_in_threadgroup);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint token = row / stream_count;
        const uint stream_index = row - token * stream_count;
        const ulong row_offset = ulong(row) * ulong(model_dim);
        const ulong value_offset = ulong(token) * ulong(model_dim);
        const ulong scale_offset_idx = ulong(stream_index) * ulong(model_dim);
        const float dim = float(model_dim);

        float key_sq = 0.0f;
        float query_sq = 0.0f;
        float scaled_dot = 0.0f;
        float value_sq = 0.0f;
        for (uint i = tid; i < model_dim; i += 256u) {
            const float k = float(keys[row_offset + ulong(i)]);
            const float q = float(stream[row_offset + ulong(i)]);
            const float v = float(values[value_offset + ulong(i)]);
            const float ks = float(key_scales[scale_offset_idx + ulong(i)]) + scale_offset;
            const float qs = float(query_scales[scale_offset_idx + ulong(i)]) + scale_offset;
            key_sq = fma(k, k, key_sq);
            query_sq = fma(q, q, query_sq);
            scaled_dot = fma(k * ks, q * qs, scaled_dot);
            value_sq = fma(v, v, value_sq);
        }

        key_sq = simd_sum(key_sq);
        query_sq = simd_sum(query_sq);
        scaled_dot = simd_sum(scaled_dot);
        value_sq = simd_sum(value_sq);
        threadgroup float shared[4][8];
        if (lane == 0u) {
            shared[0][sg] = key_sq;
            shared[1][sg] = query_sq;
            shared[2][sg] = scaled_dot;
            shared[3][sg] = value_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tk = simd_sum(lane < 8u ? shared[0][lane] : 0.0f);
            const float tq = simd_sum(lane < 8u ? shared[1][lane] : 0.0f);
            const float td = simd_sum(lane < 8u ? shared[2][lane] : 0.0f);
            const float tv = simd_sum(lane < 8u ? shared[3][lane] : 0.0f);
            if (lane == 0u) {
                const float k_inv = metal::precise::rsqrt(tk / dim + epsilon);
                const float q_inv = metal::precise::rsqrt(tq / dim + epsilon);
                const float logit = k_inv * q_inv * td * metal::precise::rsqrt(dim);
                const float sgn = logit > 0.0f ? 1.0f : (logit < 0.0f ? -1.0f : 0.0f);
                const float sroot = (logit == 0.0f) ? 0.0f : (sgn * metal::precise::sqrt(metal::max(metal::abs(logit), 1e-6f)));
                const float gate = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-sroot));
                const float c_inv = metal::precise::rsqrt((gate * gate * tv) / dim + epsilon);
                shared[0][0] = gate;
                shared[1][0] = c_inv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gate = shared[0][0];
        const float conv_rms_inv = shared[1][0];
        for (uint i = tid; i < model_dim; i += 256u) {
            const float gv = gate * float(values[value_offset + ulong(i)]);
            const float cs = float(conv_scales[scale_offset_idx + ulong(i)]) + scale_offset;
            const T g_cast = static_cast<T>(gv);
            gated[row_offset + ulong(i)] = g_cast;
            conv_input[row_offset + ulong(i)] = static_cast<T>(float(g_cast) * conv_rms_inv * cs);
        }
        """,
    header: ngramKernelHeader
)
