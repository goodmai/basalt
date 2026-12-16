import Foundation
import MLX

public enum UzuMoeRoutingMode: UInt32, Sendable, CaseIterable {
    case softmax = 0
    case sigmoid = 1
    case sigmoidBiasGating = 2
    case sigmoidBiasWeights = 3
    case sigmoidBiasBoth = 4
}

public struct UzuMoeRouterConfig: Sendable, Equatable {
    public let topK: Int
    public let routingMode: UzuMoeRoutingMode
    public let normTopkProb: Bool
    public let weightScale: Float
    public let chunkSize: Int

    public init(
        topK: Int,
        routingMode: UzuMoeRoutingMode = .softmax,
        normTopkProb: Bool = true,
        weightScale: Float = 1.0,
        chunkSize: Int = 16
    ) {
        self.topK = topK
        self.routingMode = routingMode
        self.normTopkProb = normTopkProb
        self.weightScale = weightScale
        self.chunkSize = max(1, chunkSize)
    }
}

public struct UzuMoeChunkTable {
    public let chunks: MLXArray
    public let chunkCount: MLXArray
    public let maxChunks: Int
    public let chunkSize: Int

    public init(chunks: MLXArray, chunkCount: MLXArray, maxChunks: Int, chunkSize: Int) {
        self.chunks = chunks
        self.chunkCount = chunkCount
        self.maxChunks = maxChunks
        self.chunkSize = chunkSize
    }
}

public struct UzuMoeBucketPlan {
    public let expertIds: MLXArray
    public let expertScores: MLXArray
    public let expertCounts: MLXArray
    public let expertOffsets: MLXArray
    public let bucketedPairs: MLXArray
    public let chunkTable: UzuMoeChunkTable

    public init(
        expertIds: MLXArray,
        expertScores: MLXArray,
        expertCounts: MLXArray,
        expertOffsets: MLXArray,
        bucketedPairs: MLXArray,
        chunkTable: UzuMoeChunkTable
    ) {
        self.expertIds = expertIds
        self.expertScores = expertScores
        self.expertCounts = expertCounts
        self.expertOffsets = expertOffsets
        self.bucketedPairs = bucketedPairs
        self.chunkTable = chunkTable
    }
}

public struct UzuMoeSharedExpertWeights {
    public let gateWeight: MLXArray
    public let upWeight: MLXArray
    public let downWeight: MLXArray
    public let routerGateWeight: MLXArray?

    public init(
        gateWeight: MLXArray,
        upWeight: MLXArray,
        downWeight: MLXArray,
        routerGateWeight: MLXArray? = nil
    ) {
        self.gateWeight = gateWeight
        self.upWeight = upWeight
        self.downWeight = downWeight
        self.routerGateWeight = routerGateWeight
    }
}

public struct UzuMoeDenseWeights {
    public let gateWeight: MLXArray
    public let upWeight: MLXArray
    public let downWeight: MLXArray
    public let shared: UzuMoeSharedExpertWeights?

    public init(
        gateWeight: MLXArray,
        upWeight: MLXArray,
        downWeight: MLXArray,
        shared: UzuMoeSharedExpertWeights? = nil
    ) {
        self.gateWeight = gateWeight
        self.upWeight = upWeight
        self.downWeight = downWeight
        self.shared = shared
    }
}

public enum UzuStagedMoEKernel {
    public static let maxExperts = 1024
    public static let maxTopK = 32
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let prepareRouterKernel = MLXFast.metalKernel(
        name: "uzu_moe_prepare_router",
        inputNames: ["source", "dims"],
        outputNames: ["packed"],
        source: UzuStagedMoEMSL.prepareRouterSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let prepareExpertsKernel = MLXFast.metalKernel(
        name: "uzu_moe_prepare_experts",
        inputNames: ["source", "dims"],
        outputNames: ["packed"],
        source: UzuStagedMoEMSL.prepareExpertsSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let selectExpertsKernel = MLXFast.metalKernel(
        name: "uzu_moe_select_experts",
        inputNames: ["logits", "expert_bias", "dims"],
        outputNames: ["expert_ids", "expert_scores"],
        source: UzuStagedMoEMSL.selectExpertsSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let bucketPlanKernel = MLXFast.metalKernel(
        name: "uzu_moe_bucket_plan",
        inputNames: ["expert_ids", "dims"],
        outputNames: ["expert_counts", "expert_offsets", "bucketed_pairs", "chunks", "chunk_count"],
        source: UzuStagedMoEMSL.bucketPlanSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let stagedGateUpDenseKernel = MLXFast.metalKernel(
        name: "uzu_moe_staged_gate_up_dense",
        inputNames: ["x", "gate_w", "up_w", "bucketed_pairs", "chunks", "chunk_count", "dims"],
        outputNames: ["hidden"],
        source: UzuStagedMoEMSL.stagedGateUpDenseSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let stagedDownDenseKernel = MLXFast.metalKernel(
        name: "uzu_moe_staged_down_dense",
        inputNames: ["hidden", "down_w", "bucketed_pairs", "chunks", "chunk_count", "expert_scores", "dims"],
        outputNames: ["accum"],
        source: UzuStagedMoEMSL.stagedDownDenseSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )

    private static let reduceOutputKernel = MLXFast.metalKernel(
        name: "uzu_moe_reduce_output",
        inputNames: ["accum", "dims"],
        outputNames: ["output"],
        source: UzuStagedMoEMSL.reduceOutputSource,
        header: UzuStagedMoEMSL.header,
        ensureRowContiguous: true
    )
}

extension UzuStagedMoEKernel {
    public static func prepareRouterWeights(_ source: MLXArray, useMetal: Bool = true) -> MLXArray {
        guard source.ndim == 2,
              source.dim(0) > 0,
              source.dim(1) > 0,
              source.dim(1).isMultiple(of: 8)
        else { return source }
        let experts = source.dim(0)
        let modelDim = source.dim(1)
        let rowPackets = modelDim / 8
        guard useMetal,
              Device.defaultDevice() == .gpu,
              supportedDTypes.contains(source.dtype)
        else {
            return referencePrepareRouterWeights(source)
        }
        let dims = MLXArray([UInt32(modelDim), UInt32(experts), 0, 0, 0, 0, 0, 0])
        let totalPackets = experts * rowPackets
        let out = prepareRouterKernel(
            [source, dims],
            template: [("T", source.dtype)],
            grid: (totalPackets, 1, 1),
            threadGroup: (min(256, totalPackets), 1, 1),
            outputShapes: [[source.size]],
            outputDTypes: [source.dtype]
        )[0]
        return out.reshaped(source.shape)
    }

    public static func prepareExpertWeights(
        _ source: MLXArray,
        packInt8: Bool = false,
        useMetal: Bool = true
    ) -> MLXArray {
        guard source.ndim == 3,
              source.dim(0) > 0,
              source.dim(1) > 0,
              source.dim(1).isMultiple(of: 16),
              source.dim(2) > 0,
              source.dim(2).isMultiple(of: 4),
              source.dtype == .uint32
        else { return source }
        let experts = source.dim(0)
        let outputDim = source.dim(1)
        let inputDim = source.dim(2) * 8
        guard useMetal, Device.defaultDevice() == .gpu else {
            return referencePrepareExpertWeights(source, packInt8: packInt8)
        }
        let dims = MLXArray([UInt32(inputDim), UInt32(outputDim), UInt32(experts), 0, 0, 0, 0, 0])
        let groups = (inputDim + 63) / 64
        let tiles = outputDim / 16
        return prepareExpertsKernel(
            [source, dims],
            template: [("PACK_INT8", packInt8)],
            grid: (32 * groups, tiles, experts),
            threadGroup: (32, 1, 1),
            outputShapes: [source.shape],
            outputDTypes: [.uint32]
        )[0]
    }

    public static func bucketTokens(
        logits: MLXArray,
        expertBias: MLXArray? = nil,
        config: UzuMoeRouterConfig,
        useMetal: Bool = true
    ) -> UzuMoeBucketPlan {
        let numExperts = logits.ndim > 0 ? logits.dim(-1) : 0
        let batch = numExperts > 0 ? logits.size / numExperts : 0
        let topK = min(max(1, config.topK), max(1, numExperts))
        let biasOK = expertBias.map { $0.size == numExperts } ?? true
        guard useMetal,
              Device.defaultDevice() == .gpu,
              batch >= 1,
              numExperts >= 1,
              numExperts <= maxExperts,
              topK <= min(maxTopK, numExperts),
              supportedDTypes.contains(logits.dtype),
              biasOK
        else {
            return referenceBucketTokens(logits: logits, expertBias: expertBias, config: config)
        }
        let biasArr = expertBias?.asType(.float32).reshaped(numExperts)
            ?? MLXArray.zeros([max(8, numExperts)], dtype: .float32)
        let selectDims = MLXArray([UInt32(batch), UInt32(numExperts), 0, 0, 0, 0, 0, 0])
        let routed = selectExpertsKernel(
            [logits.reshaped(batch, numExperts), biasArr, selectDims],
            template: [
                ("TOP_K", topK),
                ("MODE", Int(config.routingMode.rawValue)),
                ("NORM_TOPK", config.normTopkProb),
                ("W_SCALE", config.weightScale),
            ],
            grid: (32, batch, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, topK], [batch, topK]],
            outputDTypes: [.int32, .float32]
        )
        return buildBucketPlan(
            expertIds: routed[0],
            expertScores: routed[1],
            lead: Array(logits.shape.dropLast()),
            numExperts: numExperts,
            chunkSize: config.chunkSize
        )
    }

    private static func buildBucketPlan(
        expertIds: MLXArray,
        expertScores: MLXArray,
        lead: [Int],
        numExperts: Int,
        chunkSize: Int
    ) -> UzuMoeBucketPlan {
        let batch = expertIds.dim(0)
        let topK = expertIds.dim(1)
        let totalPairs = batch * topK
        let maxChunks = totalPairs + numExperts
        let planDims = MLXArray([
            UInt32(batch), UInt32(topK), UInt32(numExperts),
            UInt32(chunkSize), UInt32(maxChunks), 0, 0, 0,
        ])
        let planRaw = bucketPlanKernel(
            [expertIds, planDims],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[numExperts], [numExperts + 1], [totalPairs], [maxChunks, 3], [8]],
            outputDTypes: [.uint32, .uint32, .uint32, .uint32, .uint32]
        )
        return UzuMoeBucketPlan(
            expertIds: expertIds.reshaped(lead + [topK]),
            expertScores: expertScores.reshaped(lead + [topK]),
            expertCounts: planRaw[0],
            expertOffsets: planRaw[1],
            bucketedPairs: planRaw[2],
            chunkTable: UzuMoeChunkTable(
                chunks: planRaw[3],
                chunkCount: planRaw[4],
                maxChunks: maxChunks,
                chunkSize: chunkSize
            )
        )
    }
}

extension UzuStagedMoEKernel {
    public static func stagedForwardDense(
        _ x: MLXArray,
        plan: UzuMoeBucketPlan,
        weights: UzuMoeDenseWeights,
        useMetal: Bool = true
    ) -> MLXArray {
        let modelDim = x.ndim > 0 ? x.dim(-1) : 0
        let batch = modelDim > 0 ? x.size / modelDim : 0
        let topK = plan.expertIds.dim(-1)
        let numExperts = weights.gateWeight.dim(0)
        let hiddenDim = weights.gateWeight.dim(1)
        guard useMetal,
              Device.defaultDevice() == .gpu,
              batch >= 1,
              modelDim >= 1,
              hiddenDim >= 1,
              supportedDTypes.contains(x.dtype),
              weights.gateWeight.shape == [numExperts, hiddenDim, modelDim],
              weights.upWeight.shape == [numExperts, hiddenDim, modelDim],
              weights.downWeight.shape == [numExperts, modelDim, hiddenDim]
        else {
            return referenceForwardDense(x, plan: plan, weights: weights)
        }
        let routedOut = dispatchStagedDensePasses(
            x: x,
            plan: plan,
            weights: weights,
            hiddenDim: hiddenDim
        )
        return applySharedExpert(x: x, routedOut: routedOut, shared: weights.shared)
    }

    private static func dispatchStagedDensePasses(
        x: MLXArray,
        plan: UzuMoeBucketPlan,
        weights: UzuMoeDenseWeights,
        hiddenDim: Int
    ) -> MLXArray {
        let modelDim = x.dim(-1)
        let batch = x.size / modelDim
        let topK = plan.expertIds.dim(-1)
        let maxChunks = max(1, plan.chunkTable.maxChunks)
        let gateW = weights.gateWeight.dtype == x.dtype ? weights.gateWeight : weights.gateWeight.asType(x.dtype)
        let upW = weights.upWeight.dtype == x.dtype ? weights.upWeight : weights.upWeight.asType(x.dtype)
        let downW = weights.downWeight.dtype == x.dtype ? weights.downWeight : weights.downWeight.asType(x.dtype)
        let guDims = MLXArray([UInt32(modelDim), UInt32(hiddenDim), UInt32(topK), 0, 0, 0, 0, 0])
        let hidden = stagedGateUpDenseKernel(
            [
                x.reshaped(batch, modelDim), gateW, upW,
                plan.bucketedPairs, plan.chunkTable.chunks, plan.chunkTable.chunkCount, guDims,
            ],
            template: [("T", x.dtype)],
            grid: (32 * ((hiddenDim + 3) / 4), maxChunks, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[batch * topK, hiddenDim]],
            outputDTypes: [x.dtype]
        )[0]
        let dnDims = MLXArray([UInt32(modelDim), UInt32(hiddenDim), UInt32(topK), 0, 0, 0, 0, 0])
        let accum = stagedDownDenseKernel(
            [
                hidden, downW,
                plan.bucketedPairs, plan.chunkTable.chunks, plan.chunkTable.chunkCount,
                plan.expertScores.asType(.float32).reshaped(batch * topK), dnDims,
            ],
            grid: (32 * ((modelDim + 3) / 4), maxChunks, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[batch * topK, modelDim]],
            outputDTypes: [.float32]
        )[0]
        let redDims = MLXArray([UInt32(batch), UInt32(modelDim), UInt32(topK), 0, 0, 0, 0, 0])
        return reduceOutputKernel(
            [accum, redDims],
            template: [("T", x.dtype)],
            grid: (modelDim, batch, 1),
            threadGroup: (min(256, modelDim), 1, 1),
            outputShapes: [[batch, modelDim]],
            outputDTypes: [x.dtype]
        )[0].reshaped(x.shape)
    }
}

extension UzuStagedMoEKernel {
    static func applySharedExpert(
        x: MLXArray,
        routedOut: MLXArray,
        shared: UzuMoeSharedExpertWeights?
    ) -> MLXArray {
        guard let shared else { return routedOut }
        let g = MLX.matmul(x, shared.gateWeight.T)
        let u = MLX.matmul(x, shared.upWeight.T)
        let h = silu(g.asType(.float32)).asType(x.dtype) * u
        let sharedOut = MLX.matmul(h, shared.downWeight.T)
        if let routerGate = shared.routerGateWeight {
            let gateVal = sigmoid(MLX.matmul(x, routerGate.T).asType(.float32)).asType(x.dtype)
            return routedOut + gateVal * sharedOut
        }
        return routedOut + sharedOut
    }
}
