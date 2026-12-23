import Foundation
import MLX
import MLXNN

package enum NemotronFastNorm {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]

    package static func rmsNormGated(
        _ x: MLXArray,
        gate: MLXArray? = nil,
        weight: MLXArray,
        groupSize: Int,
        eps: Float = 1e-5
    ) -> MLXArray {
        if let fused = rmsNormGatedGPU(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps) {
            return fused
        }
        return referenceRMSNormGated(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
    }

    package static func rmsNormGatedGPU(
        _ x: MLXArray,
        gate: MLXArray?,
        weight: MLXArray,
        groupSize: Int,
        eps: Float
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(weight.dtype),
              x.ndim >= 1,
              x.size > 0,
              groupSize > 0,
              eps.isFinite,
              eps >= 0
        else { return nil }
        let lastDim = x.dim(-1)
        guard lastDim > 0,
              lastDim % groupSize == 0,
              weight.ndim == 1,
              weight.dim(0) == lastDim
        else { return nil }
        let hasGate = gate != nil
        let gateTensor = gate ?? x
        guard gateTensor.shape == x.shape,
              supported.contains(gateTensor.dtype)
        else { return nil }
        let numGroups = lastDim / groupSize
        let totalGroups = (x.size / lastDim) * numGroups
        guard totalGroups > 0 else { return nil }
        let tgSize = groupSize <= 256 ? 32 : 128
        let out = nemotronRMSNormGatedKernel(
            [
                x.reshaped(totalGroups, groupSize),
                gateTensor.reshaped(totalGroups, groupSize),
                weight.reshaped(lastDim),
            ],
            template: [
                ("T", x.dtype),
                ("TGATE", gateTensor.dtype),
                ("TW", weight.dtype),
                ("HAS_GATE", hasGate),
                ("TG", tgSize),
                ("GROUPS", numGroups),
                ("EPS_BITS", Int(eps.bitPattern)),
            ],
            grid: (tgSize, totalGroups, 1),
            threadGroup: (tgSize, 1, 1),
            outputShapes: [[totalGroups, groupSize]],
            outputDTypes: [x.dtype]
        )[0]
        return out.reshaped(x.shape)
    }

    package static func referenceRMSNormGated(
        _ x: MLXArray,
        gate: MLXArray?,
        weight: MLXArray,
        groupSize: Int,
        eps: Float
    ) -> MLXArray {
        let dtype = x.dtype
        var states = x.asType(.float32)
        if let gate {
            states = states * silu(gate.asType(.float32))
        }
        let shape = states.shape
        let lastDim = shape[shape.count - 1]
        let weightF32 = weight.asType(.float32)
        if groupSize == lastDim {
            return MLXFast.rmsNorm(states, weight: weightF32, eps: eps).asType(dtype)
        }
        var groupedShape = Array(shape.dropLast())
        groupedShape.append(-1)
        groupedShape.append(groupSize)
        let unflattened = states.reshaped(groupedShape)
        let normed = MLXFast.rmsNorm(unflattened, weight: nil, eps: eps)
        let flattened = normed.reshaped(shape)
        return (weightF32 * flattened).asType(dtype)
    }
}

package final class NemotronFastRMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    package let eps: Float
    package let groupSize: Int

    package init(dimensions: Int, eps: Float, groupSize: Int) {
        self.eps = eps
        self.groupSize = groupSize
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        NemotronFastNorm.rmsNormGated(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
    }

    package func referenceForward(_ x: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        NemotronFastNorm.referenceRMSNormGated(x, gate: gate, weight: weight, groupSize: groupSize, eps: eps)
    }
}

package enum NemotronFastRouter {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let weightDType: DType

        package init(
            topK: Int,
            nGroup: Int = 1,
            topkGroup: Int = 1,
            normTopkProb: Bool = true,
            routedScalingFactor: Float = 1.0,
            weightDType: DType = .float32
        ) {
            self.topK = topK
            self.nGroup = nGroup
            self.topkGroup = topkGroup
            self.normTopkProb = normTopkProb
            self.routedScalingFactor = routedScalingFactor
            self.weightDType = weightDType
        }
    }

    package static func route(
        _ logits: MLXArray,
        expertBias: MLXArray,
        config: Config,
        training: Bool = false
    ) -> FusedMoERouterOutput {
        if config.nGroup <= 1 {
            let shouldNormalize = config.topK > 1 && config.normTopkProb
            let routed = (!training && FlintRouterKernel.supports(logits, expertBias: expertBias, k: config.topK))
                ? FlintRouterKernel.route(
                    logits,
                    expertBias: expertBias,
                    k: config.topK,
                    normTopkProb: shouldNormalize,
                    scoreFunction: "sigmoid",
                    weightDType: config.weightDType
                )
                : FlintRouterKernel.referenceSigmoid(
                    logits,
                    expertBias: expertBias,
                    k: config.topK,
                    normTopkProb: shouldNormalize,
                    weightDType: config.weightDType
                )
            return applyScale(routed, scale: config.routedScalingFactor, weightDType: config.weightDType)
        }
        return groupedSigmoidReference(logits, expertBias: expertBias, config: config)
    }

    package static func groupedSigmoidReference(
        _ logits: MLXArray,
        expertBias: MLXArray,
        config: Config
    ) -> FusedMoERouterOutput {
        if Device.defaultDevice() == .gpu,
           (logits.dtype == .float64 || expertBias.dtype == .float64 || config.weightDType == .float64) {
            return Device.withDefaultDevice(.cpu) {
                groupedSigmoidReference(logits, expertBias: expertBias, config: config)
            }
        }
        let experts = logits.ndim > 0 ? logits.dim(-1) : 0
        let clampedK = min(max(0, config.topK), experts)
        let outShape = Array(logits.shape.dropLast()) + [clampedK]
        guard experts > 0, clampedK > 0, logits.size > 0 else {
            return FusedMoERouterOutput(
                indices: MLXArray.zeros(outShape, type: Int32.self),
                weights: MLXArray.zeros(outShape, dtype: config.weightDType)
            )
        }
        let z = logits.asType(.float32)
        let safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity), z)
        let origScores = sigmoid(safeZ)
        var scores = origScores + sanitizedBias(expertBias)
        scores = maskDroppedGroups(scores, experts: experts, config: config)
        let indices = stopGradient(argSort(-scores, axis: -1)[.ellipsis, ..<clampedK]).asType(.int32)
        var selected = takeAlong(origScores, indices, axis: -1)
        if clampedK > 1 && config.normTopkProb {
            selected = selected / (sum(selected, axis: -1, keepDims: true) + MLXArray(Float(1e-20)))
        }
        let scaled = config.routedScalingFactor == 1.0 ? selected : (selected * config.routedScalingFactor)
        return FusedMoERouterOutput(indices: indices, weights: scaled.asType(config.weightDType))
    }

    private static func maskDroppedGroups(
        _ scores: MLXArray,
        experts: Int,
        config: Config
    ) -> MLXArray {
        guard config.nGroup > 1, experts % config.nGroup == 0, config.topkGroup > 0 else {
            return scores
        }
        let dropCount = config.nGroup - config.topkGroup
        guard dropCount > 0 else { return scores }
        let expertsPerGroup = experts / config.nGroup
        let unflat = scores.reshaped(Array(scores.shape.dropLast()) + [config.nGroup, expertsPerGroup])
        let groupScores = sum(MLX.top(unflat, k: min(2, expertsPerGroup), axis: -1), axis: -1, keepDims: true)
        let dropIdx = stopGradient(
            argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...]
        )
        return putAlong(unflat, dropIdx, values: MLXArray(-Float.infinity), axis: -2).reshaped(scores.shape)
    }

    private static func applyScale(
        _ routed: FusedMoERouterOutput,
        scale: Float,
        weightDType: DType
    ) -> FusedMoERouterOutput {
        guard scale != 1.0 else { return routed }
        return FusedMoERouterOutput(
            indices: routed.indices,
            weights: (routed.weights * scale).asType(weightDType)
        )
    }

    private static func sanitizedBias(_ expertBias: MLXArray) -> MLXArray {
        let bias = expertBias.asType(.float32)
        return MLX.where(isFinite(bias), bias, MLXArray(Float(0)))
    }
}

private enum NemotronRMSNormGatedMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float nng_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        inline float nng_silu(float v) {
            if (v < -88.0f) { return 0.0f; }
            return metal::precise::divide(v, 1.0f + metal::precise::exp(-v));
        }
        """

    static let source = """
        const ulong total_groups = ulong(x_shape[0]);
        const ulong G = ulong(x_shape[1]);
        const ulong num_groups = ulong(GROUPS);
        const float eps = as_type<float>(uint(EPS_BITS));
        const ulong row = ulong(threadgroup_position_in_grid.y);
        if (row >= total_groups) { return; }
        const int tid = int(thread_index_in_threadgroup);
        const ulong g = (num_groups == 1ul) ? 0ul : (row % num_groups);
        const ulong row_base = row * G;
        const ulong w_base = g * G;
        threadgroup float partial[4];

        float ss = 0.0f;
        for (ulong col = ulong(tid); col < G; col += ulong(TG)) {
            const ulong idx = row_base + col;
            const float xv = nng_load_f(x, idx);
            const float v = HAS_GATE ? (xv * nng_silu(nng_load_f(gate, idx))) : xv;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (TG > 32) {
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            if (lane == 0) { partial[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float s = (lane < (TG >> 5)) ? partial[lane] : 0.0f;
                partial[0] = simd_sum(s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = partial[0];
        }
        const float denom = ss / (G > 0ul ? float(G) : 1.0f) + eps;
        const float inv = denom > 0.0f ? metal::precise::rsqrt(denom) : 0.0f;
        for (ulong col = ulong(tid); col < G; col += ulong(TG)) {
            const ulong idx = row_base + col;
            const float xv = nng_load_f(x, idx);
            const float v = HAS_GATE ? (xv * nng_silu(nng_load_f(gate, idx))) : xv;
            const float w = nng_load_f(weight, w_base + col);
            out[idx] = static_cast<T>(v * inv * w);
        }
        """
}

private let nemotronRMSNormGatedKernel = MLXFast.metalKernel(
    name: "nemotron_rmsnorm_gated",
    inputNames: ["x", "gate", "weight"],
    outputNames: ["out"],
    source: NemotronRMSNormGatedMSL.source,
    header: NemotronRMSNormGatedMSL.header,
    ensureRowContiguous: true
)
