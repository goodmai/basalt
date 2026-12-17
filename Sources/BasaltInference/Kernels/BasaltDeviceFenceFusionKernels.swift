import Foundation
import MLX

public struct BasaltRouterRoutePlanOutput {
    public let logits: MLXArray
    public let indices: MLXArray
    public let weights: MLXArray
    public let plan: LAMQMoEWorkPlan

    public init(logits: MLXArray, indices: MLXArray, weights: MLXArray, plan: LAMQMoEWorkPlan) {
        (self.logits, self.indices, self.weights, self.plan) = (logits, indices, weights, plan)
    }
}

public struct BasaltGemvRMSNormOutput {
    public let projection: MLXArray
    public let residual: MLXArray
    public let normalized: MLXArray

    public init(projection: MLXArray, residual: MLXArray, normalized: MLXArray) {
        (self.projection, self.residual, self.normalized) = (projection, residual, normalized)
    }
}

public struct BasaltMoECombineRMSNormOutput {
    public let residual: MLXArray
    public let normalized: MLXArray

    public init(residual: MLXArray, normalized: MLXArray) {
        (self.residual, self.normalized) = (residual, normalized)
    }
}

public enum BasaltRouterGemvRoutePlanKernel {
    public static let maxBatchRows = 16
    public static let maxExperts = 1024
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_router_gemv_route_plan",
        inputNames: ["x", "w", "dims"],
        outputNames: ["logits", "indices", "weights", "plan_desc", "plan_order", "counter"],
        source: BasaltDeviceFenceFusionMSL.routerGemvRoutePlanSource,
        header: BasaltDeviceFenceFusionMSL.header,
        ensureRowContiguous: true,
        atomicOutputs: true
    )

    public static func routeAndPlan(
        x: MLXArray,
        routerWeight: MLXArray,
        topK: Int,
        normTopkProb: Bool = true,
        softmaxBeforeTopK: Bool = true,
        useMetal: Bool = true
    ) -> BasaltRouterRoutePlanOutput {
        let rows = x.ndim >= 2 ? x.size / max(1, x.dim(-1)) : (x.size > 0 ? 1 : 0)
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let experts = routerWeight.ndim == 2 ? routerWeight.dim(0) : 0
        let clampedK = min(max(1, topK), max(1, experts))
        let leading = x.ndim > 1 ? Array(x.shape.dropLast()) : []
        let bucketSpan = rows * clampedK <= 256 ? 4 : 32
        guard useMetal,
              Device.defaultDevice() == .gpu,
              rows >= 1, rows <= maxBatchRows,
              k > 0, routerWeight.ndim == 2, routerWeight.dim(1) == k,
              experts >= 1, experts <= maxExperts,
              clampedK <= FusedMoERouterKernel.maxTopK,
              supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(routerWeight.dtype)
        else {
            return reference(
                x: x, routerWeight: routerWeight, topK: clampedK,
                normTopkProb: normTopkProb, softmaxBeforeTopK: softmaxBeforeTopK, bucketSpan: bucketSpan
            )
        }
        let config = MetalDispatchConfig(
            rows: rows, k: k, experts: experts, topK: clampedK, bucketSpan: bucketSpan,
            leading: leading, normTopkProb: normTopkProb, softmaxBeforeTopK: softmaxBeforeTopK
        )
        return dispatchMetal(x: x, routerWeight: routerWeight, config: config)
    }

    private struct MetalDispatchConfig {
        let rows, k, experts, topK, bucketSpan: Int
        let leading: [Int]
        let normTopkProb, softmaxBeforeTopK: Bool
    }

    private static func dispatchMetal(
        x: MLXArray, routerWeight: MLXArray, config: MetalDispatchConfig
    ) -> BasaltRouterRoutePlanOutput {
        let (rows, k, experts, topK) = (config.rows, config.k, config.experts, config.topK)
        let ns = rows * topK
        let sentinel = experts <= 128 ? 128 : 1024
        let cap = min(ns, (ns + (sentinel + 1) * (config.bucketSpan - 1)) / config.bucketSpan)
        let ngx = (experts + 15) / 16
        let dims = MLXArray([
            UInt32(rows), UInt32(k), UInt32(experts), UInt32(topK),
            UInt32(config.normTopkProb ? 1 : 0), UInt32(config.softmaxBeforeTopK ? 1 : 0),
            UInt32(config.bucketSpan), 0,
        ])
        let x2d = padMin8F(x.reshaped(rows, k))
        let w2d = padMin8F(routerWeight)
        let out = kernel(
            [x2d, w2d, dims],
            template: [("PER_LANE", FusedMoERouterKernel.perLane(experts))],
            grid: (ngx * 512, 1, 1),
            threadGroup: (512, 1, 1),
            outputShapes: [[rows, experts], [rows, topK], [rows, topK], [cap + 1], [cap * config.bucketSpan], [1]],
            outputDTypes: [.float32, .int32, .float32, .uint32, .uint32, .uint32],
            initValue: 0
        )
        let plan = LAMQMoEWorkPlan(desc: out[3], order: out[4], capacity: cap, bucketSpan: config.bucketSpan, slotCount: ns)
        return BasaltRouterRoutePlanOutput(
            logits: out[0].reshaped(config.leading + [experts]),
            indices: out[1].reshaped(config.leading + [topK]),
            weights: out[2].reshaped(config.leading + [topK]),
            plan: plan
        )
    }

    public static func reference(
        x: MLXArray, routerWeight: MLXArray, topK: Int,
        normTopkProb: Bool = true, softmaxBeforeTopK: Bool = true, bucketSpan: Int? = nil
    ) -> BasaltRouterRoutePlanOutput {
        let logits = matmul(x.asType(.float32), routerWeight.asType(.float32).T)
        let routed = FusedMoERouterKernel.reference(
            logits, k: topK, normTopkProb: normTopkProb,
            softmaxBeforeTopK: softmaxBeforeTopK, weightDType: .float32
        )
        let experts = routerWeight.dim(0)
        let ns = routed.indices.size
        let span = bucketSpan ?? (ns <= 256 ? 4 : 32)
        let safeIDs = LAMQMetal4DenseAndMoEKernels.sanitizeExpertIDs(routed.indices, numExperts: experts)
        let cap = max(1, min(ns, (ns + (experts <= 128 ? 129 : 1025) * (span - 1)) / span))
        let plan = LAMQMetal4DenseAndMoEKernels.cpuPlanUnifiedMoE(
            safeIDs: safeIDs, numExperts: experts, capacity: cap, bucketSpan: span, slotCount: ns
        )
        return BasaltRouterRoutePlanOutput(logits: logits, indices: routed.indices, weights: routed.weights, plan: plan)
    }

    private static func padMin8F(_ arr: MLXArray) -> MLXArray {
        let flat = contiguous(arr)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], dtype: flat.dtype)
        return flat.size == 0 ? pad : concatenated([flat.reshaped(-1), pad], axis: 0)
    }
}

public enum BasaltGemvRMSNormKernel {
    public static let maxBatchRows = 16
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let gemvNormKernel = MLXFast.metalKernel(
        name: "basalt_gemv_hcf_rmsnorm",
        inputNames: ["x", "w", "residual", "norm_w", "gate", "scalars", "dims"],
        outputNames: ["y", "r_out", "xn", "counter"],
        source: BasaltDeviceFenceFusionMSL.gemvRMSNormSource,
        header: BasaltDeviceFenceFusionMSL.header,
        ensureRowContiguous: true,
        atomicOutputs: true
    )

    private static let moeCombineNormKernel = MLXFast.metalKernel(
        name: "basalt_moe_combine_hcf_rmsnorm",
        inputNames: ["experts", "weights", "residual", "norm_w", "scalars", "dims"],
        outputNames: ["r_out", "xn", "counter"],
        source: BasaltDeviceFenceFusionMSL.moeCombineRMSNormSource,
        header: BasaltDeviceFenceFusionMSL.header,
        ensureRowContiguous: true,
        atomicOutputs: true
    )

    public struct Options {
        public let gate: MLXArray?
        public let injectionScale: Float
        public let eps: Float
        public let useMetal: Bool

        public init(gate: MLXArray? = nil, injectionScale: Float = 1.0, eps: Float = 1e-6, useMetal: Bool = true) {
            self.gate = gate
            self.injectionScale = injectionScale
            self.eps = eps
            self.useMetal = useMetal
        }
    }

    public static func gemvAndRMSNorm(
        x: MLXArray, weight: MLXArray, residual: MLXArray, normWeight: MLXArray,
        options: Options = .init()
    ) -> BasaltGemvRMSNormOutput {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        let n = weight.ndim == 2 ? weight.dim(0) : 0
        let leading = x.ndim > 1 ? Array(x.shape.dropLast()) : []
        guard options.useMetal, Device.defaultDevice() == .gpu,
              rows >= 1, rows <= maxBatchRows, k > 0, n > 0,
              weight.ndim == 2, weight.dim(1) == k,
              residual.size == rows * n, normWeight.size == n,
              (options.gate.map({ $0.size == rows }) ?? true),
              supportedDTypes.contains(x.dtype), supportedDTypes.contains(weight.dtype),
              supportedDTypes.contains(residual.dtype), supportedDTypes.contains(normWeight.dtype)
        else {
            return referenceGemvAndRMSNorm(
                x: x, weight: weight, residual: residual, normWeight: normWeight, options: options
            )
        }
        let ngx = (n + 7) / 8
        let gateArr = options.gate.map { padMin8F($0.reshaped(-1)) } ?? MLXArray.zeros([8], dtype: .float32)
        let dims = MLXArray([UInt32(rows), UInt32(k), UInt32(n), 0, 0, 0, 0, 0])
        let scalars = MLXArray([options.eps, options.injectionScale, 0, 0, 0, 0, 0, 0])
        let out = gemvNormKernel(
            [padMin8F(x.reshaped(rows, k)), padMin8F(weight), padMin8F(residual.reshaped(rows, n)),
             padMin8F(normWeight.reshaped(n)), gateArr, scalars, dims],
            template: [("HAS_GATE", options.gate != nil)],
            grid: (ngx * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, n], [rows, n], [rows, n], [1]],
            outputDTypes: [.float32, .float32, .float32, .uint32],
            initValue: 0
        )
        return BasaltGemvRMSNormOutput(
            projection: out[0].reshaped(leading + [n]),
            residual: out[1].reshaped(residual.shape),
            normalized: out[2].reshaped(residual.shape)
        )
    }

    public static func referenceGemvAndRMSNorm(
        x: MLXArray, weight: MLXArray, residual: MLXArray, normWeight: MLXArray,
        options: Options = .init()
    ) -> BasaltGemvRMSNormOutput {
        let proj = matmul(x.asType(.float32), weight.asType(.float32).T)
        let scale = options.gate.map {
            ($0.asType(.float32) * options.injectionScale).expandedDimensions(axis: -1)
        } ?? MLXArray(options.injectionScale)
        let res = residual.asType(.float32) + proj * scale
        let invRms = rsqrt(mean(res * res, axis: -1, keepDims: true) + options.eps)
        let normed = res * invRms * normWeight.asType(.float32)
        return BasaltGemvRMSNormOutput(projection: proj, residual: res, normalized: normed)
    }

    public static func moeCombineAndRMSNorm(
        expertOutputs: MLXArray, weights: MLXArray, residual: MLXArray, normWeight: MLXArray,
        eps: Float = 1e-6, useMetal: Bool = true
    ) -> BasaltMoECombineRMSNormOutput {
        let d = expertOutputs.ndim >= 3 ? expertOutputs.dim(-1) : 0
        let k = expertOutputs.ndim >= 3 ? expertOutputs.dim(-2) : 0
        let batch = k > 0 && d > 0 ? expertOutputs.size / (k * d) : 0
        guard useMetal, Device.defaultDevice() == .gpu,
              batch >= 1, k >= 1, d >= 1,
              weights.size == batch * k, residual.size == batch * d, normWeight.size == d,
              supportedDTypes.contains(expertOutputs.dtype), supportedDTypes.contains(weights.dtype),
              supportedDTypes.contains(residual.dtype), supportedDTypes.contains(normWeight.dtype)
        else {
            return referenceMoECombineAndRMSNorm(
                expertOutputs: expertOutputs, weights: weights, residual: residual, normWeight: normWeight, eps: eps
            )
        }
        let ngx = (batch * d + 255) / 256
        let dims = MLXArray([UInt32(batch), UInt32(k), UInt32(d), 0, 0, 0, 0, 0])
        let scalars = MLXArray([eps, 0, 0, 0, 0, 0, 0, 0])
        let out = moeCombineNormKernel(
            [padMin8F(expertOutputs.reshaped(batch, k, d)), padMin8F(weights.reshaped(batch, k)),
             padMin8F(residual.reshaped(batch, d)), padMin8F(normWeight.reshaped(d)), scalars, dims],
            grid: (ngx * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[batch, d], [batch, d], [1]],
            outputDTypes: [.float32, .float32, .uint32],
            initValue: 0
        )
        return BasaltMoECombineRMSNormOutput(
            residual: out[0].reshaped(residual.shape),
            normalized: out[1].reshaped(residual.shape)
        )
    }

    public static func referenceMoECombineAndRMSNorm(
        expertOutputs: MLXArray, weights: MLXArray, residual: MLXArray, normWeight: MLXArray, eps: Float = 1e-6
    ) -> BasaltMoECombineRMSNormOutput {
        let combined = MoEWeightedSumKernel.referenceCombine(expertOutputs: expertOutputs, weights: weights).asType(.float32)
        let res = residual.asType(.float32) + combined
        let invRms = rsqrt(mean(res * res, axis: -1, keepDims: true) + eps)
        return BasaltMoECombineRMSNormOutput(residual: res, normalized: res * invRms * normWeight.asType(.float32))
    }

    private static func padMin8F(_ arr: MLXArray) -> MLXArray {
        let flat = contiguous(arr)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], dtype: flat.dtype)
        return flat.size == 0 ? pad : concatenated([flat.reshaped(-1), pad], axis: 0)
    }
}
