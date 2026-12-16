import Foundation
import MLX

extension Qwen4FusedOps {
    private static let supportedTypes: Set<DType> = [.float32, .float16, .bfloat16]

    static func siluScaleGPU(_ x: MLXArray, scale: Float) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(x.dtype), x.size > 0 else { return nil }
        let total = x.size
        let tgX = min(total, 256)
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let out = qwen4SiluScaleKernel(
            [x.reshaped(total)],
            template: [("T", x.dtype), ("SCALE_BITS", Int(scale.bitPattern))],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func scaledTwoSigmoidGPU(_ x: MLXArray, scale: Float) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supportedTypes.contains(x.dtype), x.size > 0 else { return nil }
        let total = x.size
        let tgX = min(total, 256)
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let out = qwen4ScaledTwoSigmoidKernel(
            [x.reshaped(total)],
            template: [("T", x.dtype), ("SCALE_BITS", Int(scale.bitPattern))],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[total]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    static func moeReduceAddSharedGPU(
        expertOut: MLXArray,
        weights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(expertOut.dtype),
              supportedTypes.contains(weights.dtype),
              expertOut.ndim >= 2,
              expertOut.size > 0,
              Array(expertOut.shape.dropLast()) == weights.shape
        else { return nil }
        let k = expertOut.dim(-2)
        let d = expertOut.dim(-1)
        let rows = expertOut.size / max(1, k * d)
        guard k > 0, d > 0, rows > 0 else { return nil }
        let outShape = Array(expertOut.shape.dropLast(2)) + [d]
        if let sharedOut {
            guard sharedOut.shape == outShape, sharedOut.dtype == expertOut.dtype else { return nil }
        }
        if let sharedGate {
            guard sharedOut != nil, sharedGate.size == rows, supportedTypes.contains(sharedGate.dtype) else { return nil }
        }
        let shArr = sharedOut?.reshaped(rows, d) ?? weights.reshaped(rows, k)
        let sgArr = sharedGate?.reshaped(rows) ?? weights.reshaped(rows, k)
        let tgX = min(d, 256)
        let gridX = ((d + tgX - 1) / tgX) * tgX
        let out = qwen4MoEReduceAddSharedKernel(
            [expertOut.reshaped(rows, k, d), weights.reshaped(rows, k), shArr, sgArr],
            template: [
                ("T", expertOut.dtype),
                ("TW", weights.dtype),
                ("TSH", shArr.dtype),
                ("TSG", sgArr.dtype),
                ("HAS_SHARED", sharedOut != nil),
                ("HAS_GATE", sharedGate != nil),
            ],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, d]],
            outputDTypes: [expertOut.dtype]
        )[0]
        return out.reshaped(outShape)
    }

    static func depthwiseConv1dStepGPU(
        prior: MLXArray?,
        stepInput: MLXArray,
        weight: MLXArray,
        kernelSize: Int,
        dilation: Int,
        applySilu: Bool
    ) -> (out: MLXArray, nextState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(stepInput.dtype),
              supportedTypes.contains(weight.dtype),
              stepInput.ndim == 3,
              stepInput.dim(1) == 1,
              kernelSize >= 2,
              dilation >= 1,
              stepInput.size > 0
        else { return nil }
        let (batch, c) = (stepInput.dim(0), stepInput.dim(2))
        let stateLen = (kernelSize - 1) * dilation
        guard batch > 0, c > 0, weight.shape == [c, kernelSize, 1] else { return nil }
        if let prior, prior.shape != [batch, stateLen, c] || prior.dtype != stepInput.dtype {
            return nil
        }
        let priorIn = prior?.reshaped(batch, stateLen, c) ?? stepInput.reshaped(batch, 1, c)
        let tgX = min(c, 256)
        let gridX = ((c + tgX - 1) / tgX) * tgX
        let outputs = qwen4DepthwiseConv1dStepKernel(
            [priorIn, stepInput.reshaped(batch, c), weight.reshaped(c, kernelSize)],
            template: [
                ("T", stepInput.dtype),
                ("TW", weight.dtype),
                ("KS", kernelSize),
                ("DILATION", dilation),
                ("STATE_LEN", stateLen),
                ("HAS_PRIOR", prior != nil),
                ("APPLY_SILU", applySilu),
            ],
            grid: (gridX, batch, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[batch, 1, c], [batch, stateLen, c]],
            outputDTypes: [stepInput.dtype, stepInput.dtype]
        )
        return (outputs[0], outputs[1])
    }
}

extension Qwen4FusedOps {
    struct GDNConvNormSpec {
        let numKHeads: Int
        let headKDim: Int
        let numVHeads: Int
        let headVDim: Int
        let kernelSize: Int
    }

    static func gdnConvL2NormStepGPU(
        prior: MLXArray?,
        qkv: MLXArray,
        weight: MLXArray,
        spec: GDNConvNormSpec
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, nextState: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supportedTypes.contains(qkv.dtype),
              supportedTypes.contains(weight.dtype),
              qkv.ndim == 3,
              qkv.dim(0) == 1,
              qkv.dim(1) == 1,
              spec.headKDim == spec.headVDim,
              spec.headKDim > 0,
              spec.headKDim <= 128,
              spec.kernelSize >= 2
        else { return nil }
        let keyDim = spec.numKHeads * spec.headKDim
        let valDim = spec.numVHeads * spec.headVDim
        let convDim = keyDim * 2 + valDim
        let stateLen = spec.kernelSize - 1
        guard qkv.dim(2) == convDim, weight.shape == [convDim, spec.kernelSize, 1] else { return nil }
        if let prior, prior.shape != [1, stateLen, convDim] || prior.dtype != qkv.dtype {
            return nil
        }
        let priorIn = prior?.reshaped(stateLen, convDim) ?? qkv.reshaped(1, convDim)
        let totalHeads = spec.numKHeads * 2 + spec.numVHeads
        let qScale = pow(Float(spec.headKDim), -0.5)
        let outputs = qwen4GDNConvL2NormStepKernel(
            [priorIn, qkv.reshaped(convDim), weight.reshaped(convDim, spec.kernelSize)],
            template: [
                ("T", qkv.dtype),
                ("TW", weight.dtype),
                ("KS", spec.kernelSize),
                ("NK", spec.numKHeads),
                ("HD", spec.headKDim),
                ("HAS_PRIOR", prior != nil),
                ("Q_SCALE_BITS", Int(qScale.bitPattern)),
            ],
            grid: (32, totalHeads, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [1, 1, spec.numKHeads, spec.headKDim],
                [1, 1, spec.numKHeads, spec.headKDim],
                [1, 1, spec.numVHeads, spec.headVDim],
                [1, stateLen, convDim],
            ],
            outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype, qkv.dtype]
        )
        return (outputs[0], outputs[1], outputs[2], outputs[3])
    }
}

private let qwen4SiluScaleKernel = MLXFast.metalKernel(
    name: "qwen4_silu_scale",
    inputNames: ["x"],
    outputNames: ["out"],
    source: """
        const int total = int(x_shape[0]);
        const float scale = as_type<float>(uint(SCALE_BITS));
        const int idx = int(thread_position_in_grid.x);
        if (idx >= total) { return; }
        const float v = float(x[idx]) * scale;
        out[idx] = static_cast<T>(v / (1.0f + exp(-v)));
        """
)

private let qwen4ScaledTwoSigmoidKernel = MLXFast.metalKernel(
    name: "qwen4_scaled_two_sigmoid",
    inputNames: ["x"],
    outputNames: ["out"],
    source: """
        const int total = int(x_shape[0]);
        const float scale = as_type<float>(uint(SCALE_BITS));
        const int idx = int(thread_position_in_grid.x);
        if (idx >= total) { return; }
        const float v = float(x[idx]) * scale;
        out[idx] = static_cast<T>(2.0f / (1.0f + exp(-v)));
        """
)

private let qwen4MoEReduceAddSharedKernel = MLXFast.metalKernel(
    name: "qwen4_moe_reduce_add_shared",
    inputNames: ["expert_out", "weights", "shared", "shared_gate"],
    outputNames: ["out"],
    source: """
        const int rows = int(expert_out_shape[0]);
        const int K = int(expert_out_shape[1]);
        const int D = int(expert_out_shape[2]);
        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        if (col >= D || row >= rows) { return; }
        const size_t wRow = size_t(row) * size_t(K);
        const size_t eRow = wRow * size_t(D) + size_t(col);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fma(float(expert_out[eRow + size_t(k) * size_t(D)]), float(weights[wRow + size_t(k)]), acc);
        }
        if (HAS_SHARED) {
            float sh = float(shared[size_t(row) * size_t(D) + size_t(col)]);
            if (HAS_GATE) {
                const float g = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(shared_gate[row])));
                sh = float(static_cast<T>(g)) * sh;
            }
            acc += sh;
        }
        out[size_t(row) * size_t(D) + size_t(col)] = static_cast<T>(acc);
        """,
    header: "#include <metal_math>\n"
)

private let qwen4DepthwiseConv1dStepKernel = MLXFast.metalKernel(
    name: "qwen4_depthwise_conv1d_step",
    inputNames: ["prior", "step_in", "w"],
    outputNames: ["out", "next_state"],
    source: """
        const int B = int(step_in_shape[0]);
        const int C = int(step_in_shape[1]);
        const int c = int(thread_position_in_grid.x);
        const int b = int(thread_position_in_grid.y);
        if (c >= C || b >= B) { return; }
        const size_t wOff = size_t(c) * size_t(KS);
        const size_t priorBase = size_t(b) * size_t(STATE_LEN) * size_t(C) + size_t(c);
        const float xCur = float(step_in[size_t(b) * size_t(C) + size_t(c)]);
        float acc = 0.0f;
        for (int k = 0; k < KS - 1; ++k) {
            const float pv = HAS_PRIOR ? float(prior[priorBase + size_t(k * DILATION) * size_t(C)]) : 0.0f;
            acc = fma(pv, float(w[wOff + size_t(k)]), acc);
        }
        acc = fma(xCur, float(w[wOff + size_t(KS - 1)]), acc);
        if (APPLY_SILU) {
            acc = acc / (1.0f + exp(-acc));
        }
        out[size_t(b) * size_t(C) + size_t(c)] = static_cast<T>(acc);
        for (int t = 0; t < STATE_LEN - 1; ++t) {
            const float nv = HAS_PRIOR ? float(prior[priorBase + size_t(t + 1) * size_t(C)]) : 0.0f;
            next_state[priorBase + size_t(t) * size_t(C)] = static_cast<T>(nv);
        }
        next_state[priorBase + size_t(STATE_LEN - 1) * size_t(C)] = static_cast<T>(xCur);
        """
)

private let qwen4GDNConvL2NormStepKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_conv_l2norm_step",
    inputNames: ["prior", "step_in", "w"],
    outputNames: ["q_out", "k_out", "v_out", "next_state"],
    source: """
        const int C = int(step_in_shape[0]);
        const int S = KS - 1;
        const int head = int(threadgroup_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        const int cBase = head * HD;
        const bool isQ = head < NK;
        const bool isK = head >= NK && head < 2 * NK;
        float vals[4];
        float ss = 0.0f;
        int count = 0;
        for (int d = lane; d < HD; d += 32) {
            const int c = cBase + d;
            const size_t wOff = size_t(c) * size_t(KS);
            const float xCur = float(step_in[c]);
            float acc = 0.0f;
            for (int k = 0; k < S; ++k) {
                const float pv = HAS_PRIOR ? float(prior[size_t(k) * size_t(C) + size_t(c)]) : 0.0f;
                acc = fma(pv, float(w[wOff + size_t(k)]), acc);
            }
            acc = fma(xCur, float(w[wOff + size_t(S)]), acc);
            const T siluVal = static_cast<T>(acc / (1.0f + exp(-acc)));
            const float fv = float(siluVal);
            vals[count] = fv;
            ss = fma(fv, fv, ss);
            for (int t = 0; t < S - 1; ++t) {
                const float nv = HAS_PRIOR ? float(prior[size_t(t + 1) * size_t(C) + size_t(c)]) : 0.0f;
                next_state[size_t(t) * size_t(C) + size_t(c)] = static_cast<T>(nv);
            }
            next_state[size_t(S - 1) * size_t(C) + size_t(c)] = static_cast<T>(xCur);
            ++count;
        }
        if (isQ || isK) {
            const float total = simd_sum(ss);
            const float scale = isQ ? as_type<float>(uint(Q_SCALE_BITS)) : 1.0f;
            const float factor = rsqrt(total + 1e-6f) * scale;
            const size_t outBase = size_t(isQ ? head : (head - NK)) * size_t(HD);
            int idx = 0;
            for (int d = lane; d < HD; d += 32) {
                const T nv = static_cast<T>(vals[idx] * factor);
                if (isQ) { q_out[outBase + size_t(d)] = nv; } else { k_out[outBase + size_t(d)] = nv; }
                ++idx;
            }
        } else {
            const size_t outBase = size_t(head - 2 * NK) * size_t(HD);
            int idx = 0;
            for (int d = lane; d < HD; d += 32) {
                v_out[outBase + size_t(d)] = static_cast<T>(vals[idx]);
                ++idx;
            }
        }
        """
)
