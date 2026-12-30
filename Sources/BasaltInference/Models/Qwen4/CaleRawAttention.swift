import BasaltCore
import MLX
import MLXNN

extension CaleRawWeights {
    private static let compiledDecay: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { al, a, bias in
        exp(-exp(al.asType(.float32)) * softplus(a + bias))
    }

    static func activateDepthwise(_ window: MLXArray, weight: MLXArray) -> MLXArray {
        let raw: MLXArray
        if window.dim(1) == weight.dim(1) {
            let kernel = weight.squeezed(axis: 2).T.asType(.float32)
            raw = (window.asType(.float32) * kernel).sum(axis: 1, keepDims: true)
        } else {
            raw = conv1d(window, weight, groups: weight.dim(0)).asType(.float32)
        }
        return silu(raw).asType(window.dtype)
    }

    func linearAttention(_ x: MLXArray, _ p: String, cache: inout CaleRawCoreModel.Cache) throws(BasaltError) -> MLXArray {
        let t = x.dim(0)
        let qkv = try project(x, p + "in_proj_qkv").reshaped([1, t, 8192])
        let window = concatenated([cache.convolution ?? MLXArray.zeros([1, 3, 8192], dtype: x.dtype), qkv], axis: 1)
        cache.convolution = window[0..., (-3)..., 0...]
        let taps = try self(p + "conv1d.weight")
        let qkvOut = Self.activateDepthwise(window, weight: taps.swappedAxes(1, 2)).reshaped([1, t, 64, 128])
        let q = Self.unit(qkvOut[0..., 0..., ..<16, 0...]) * (1 / Float(128).squareRoot())
        let k = Self.unit(qkvOut[0..., 0..., 16 ..< 32, 0...])
        let v = qkvOut[0..., 0..., 32..., 0...]
        let a = try project(x, p + "in_proj_a").reshaped([1, t, 32])
        let b = try project(x, p + "in_proj_b").reshaped([1, t, 32])
        let gate = try Qwen35GatedDeltaGate(a: a, b: b, aLog: self(p + "A_log"), dtBias: self(p + "dt_bias"))
        let gamma = Self.compiledDecay(gate.aLog, a, gate.dtBias)
        let inputs = GatedDeltaInputs(queries: q, keys: k, values: v, gamma: gamma, beta: gate.resolvedBeta())
        let (out, state) = try GatedDeltaFastPath.update(inputs.withInitialState(cache.recurrent))
        cache.recurrent = state
        let f = out.asType(.float32)
        let normalized = (f * rsqrt((f * f).mean(axis: -1, keepDims: true) + 1e-6)).asType(out.dtype)
        let weighted = try normalized * self(p + "norm.weight").asType(out.dtype)
        let z = try factored(x, p + "in_proj_z").reshaped(out.shape)
        let gated = (weighted.asType(.float32) * sigmoid(z.asType(.float32))).asType(x.dtype)
        return try project(gated.reshaped([t, 4096]), p + "out_proj")
    }

    private static func unit(_ input: MLXArray) -> MLXArray {
        let f = input.asType(.float32)
        return (f * rsqrt((f * f).sum(axis: -1, keepDims: true) + 1e-6)).asType(input.dtype)
    }

    func fullAttention(_ x: MLXArray, _ p: String, offset: Int, cache: inout CaleRawCoreModel.Cache) throws(BasaltError) -> MLXArray {
        let t = x.dim(0)
        let (query, gate) = try project(x, p + "q_proj").reshaped([t, 16, 512]).split(axis: -1)
        let key = try project(x, p + "k_proj").reshaped([t, 2, 256])
        let value = try project(x, p + "v_proj").reshaped([1, t, 2, 256]).swappedAxes(1, 2)
        let positions = MLXArray(offset ..< offset + t).asType(.float32).reshaped([t, 1])
        let inverse = 1 / pow(Float(10_000_000), MLXArray(0 ..< 32).asType(.float32) / 32)
        let angles = positions * inverse
        let phase = concatenated([angles, angles], axis: -1)
        func rotate(_ x: MLXArray) -> MLXArray {
            let heads = x.swappedAxes(0, 1).expandedDimensions(axis: 0)
            let part = heads[.ellipsis, ..<64].asType(.float32)
            let (a, b) = part.split(axis: -1)
            let rotated = part * cos(phase) + concatenated([-b, a], axis: -1) * sin(phase)
            return concatenated([rotated.asType(x.dtype), heads[.ellipsis, 64...]], axis: -1)
        }
        let q = try rotate(norm(query, p + "q_norm"))
        let k = try rotate(norm(key, p + "k_norm"))
        let keys = cache.keys.map { concatenated([$0, k], axis: 2) } ?? k
        let values = cache.values.map { concatenated([$0, value], axis: 2) } ?? value
        cache.keys = keys
        cache.values = values
        let attended = Self.attend(q, keys, values)
        let flat = attended.swappedAxes(1, 2).reshaped([t, 4096]).asType(.float32)
        let gated = flat * sigmoid(gate.reshaped([t, 4096]).asType(.float32))
        return try project(gated.asType(x.dtype), p + "o_proj")
    }
}

extension CaleRawWeights {
    static func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        guard CaleRawRouter.supportsMetal, q.shape == [1, 16, 1, 256], k.ndim == 4, (1 ... 32).contains(k.dim(2)),
              k.shape == [1, 2, k.dim(2), 256], v.shape == k.shape,
              q.dtype == .bfloat16, k.dtype == .bfloat16, v.dtype == .bfloat16 else {
            return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 0.0625, mask: q.dim(2) > 1 ? .causal : .none)
        }
        return singleTileDecode([contiguous(q), contiguous(k), contiguous(v)],
                                grid: (256 * 16, 1, 1), threadGroup: (256, 1, 1),
                                outputShapes: [q.shape], outputDTypes: [.bfloat16])[0]
    }

    private static let singleTileDecode = MLXFast.metalKernel(
        name: "cale_raw_single_tile_decode", inputNames: ["q", "k", "v"], outputNames: ["y"], source: """
        ulong head = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        threadgroup float logits[32];
        uint n = k_shape[2];
        ulong kv = (head / 8) * n * 256;
        for (uint row = group; row < n; row += 8) {
            float score = 0;
            for (uint j = 8 * lane; j < 8 * lane + 8; ++j)
                score += float(q[head * 256 + j]) * float(k[kv + row * 256 + j]);
            score = simd_sum(score) * 0.0625f;
            if (lane == 0) logits[row] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = lane < n ? logits[lane] : logits[0];
        float peak = simd_max(score);
        float prob = lane < n ? fast::exp(score - peak) : 0.0f;
        float denom = simd_sum(prob);
        for (uint j = group; j < 256; j += 8) {
            float val = lane < n ? float(v[kv + lane * 256 + j]) : 0.0f;
            float out = simd_sum(prob * val) / denom;
            if (lane == 0) y[head * 256 + j] = bfloat(out);
        }
        """)
}
