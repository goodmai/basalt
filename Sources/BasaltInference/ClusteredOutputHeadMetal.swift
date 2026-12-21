import BasaltCore
import MLX
import Synchronization

public struct ClusteredOutputHeadKernelStatus: Sendable, Equatable, Codable {
    public let gpuAvailable: Bool
    public let quantizedKernelActive: Bool
    public let denseKernelActive: Bool
    public let slotExpandKernelActive: Bool
    public let quantizedMetalHits: UInt64
    public let denseMetalHits: UInt64
    public let slotExpandMetalHits: UInt64
    public let fallbackHits: UInt64
    public let lastFallbackReason: String?

    public var isActive: Bool {
        gpuAvailable && quantizedKernelActive && denseKernelActive && slotExpandKernelActive
    }
}

public enum ClusteredOutputHeadMetal {
    private struct CounterState: Sendable {
        var quantizedHits: UInt64 = 0
        var denseHits: UInt64 = 0
        var slotExpandHits: UInt64 = 0
        var fallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    static let maxFusedExpandProbes = 256

    private static let counters = Mutex<CounterState>(CounterState())

    private static let qgemvKernel = MLXFast.metalKernel(
        name: "basalt_clustered_indexed_qgemv",
        inputNames: ["x", "token_ids", "weight", "scales", "biases", "params"],
        outputNames: ["out"],
        source: ClusteredOutputHeadMSL.quantizedSource,
        header: ClusteredOutputHeadMSL.header
    )

    private static let denseGemvKernel = MLXFast.metalKernel(
        name: "basalt_clustered_indexed_dense_gemv",
        inputNames: ["x", "token_ids", "weight", "params"],
        outputNames: ["out"],
        source: ClusteredOutputHeadMSL.denseSource,
        header: ClusteredOutputHeadMSL.header
    )

    private static let expandSlotTokensKernel = MLXFast.metalKernel(
        name: "basalt_clustered_expand_slot_tokens",
        inputNames: ["top_order", "cluster_first_slot", "cluster_slots", "slot_tokens", "params"],
        outputNames: ["out_tokens"],
        source: ClusteredOutputHeadMSL.expandSlotTokensSource,
        header: ClusteredOutputHeadMSL.header
    )

    public static func nativeKernelStatus() -> ClusteredOutputHeadKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock { box in
            ClusteredOutputHeadKernelStatus(
                gpuAvailable: gpu,
                quantizedKernelActive: gpu,
                denseKernelActive: gpu,
                slotExpandKernelActive: gpu,
                quantizedMetalHits: box.quantizedHits,
                denseMetalHits: box.denseHits,
                slotExpandMetalHits: box.slotExpandHits,
                fallbackHits: box.fallbackHits,
                lastFallbackReason: box.lastFallbackReason
            )
        }
    }

    public static func resetKernelStatus() {
        counters.withLock { box in
            box = CounterState()
        }
    }

    enum DispatchPath: Sendable, Equatable {
        case empty
        case quantizedMetal
        case denseMetal
        case fallback(String)
    }

    static func indexedLogits(
        weight: ClusteredHeadWeight,
        hidden: MLXArray,
        tokens: MLXArray,
        outputDType: DType = .float32
    ) -> MLXArray {
        indexedLogitsWithPath(weight: weight, hidden: hidden, tokens: tokens, outputDType: outputDType).logits
    }

    static func indexedLogitsWithPath(
        weight: ClusteredHeadWeight,
        hidden: MLXArray,
        tokens: MLXArray,
        outputDType: DType = .float32
    ) -> (logits: MLXArray, path: DispatchPath) {
        let flatTokens = tokens.ndim == 1 ? tokens : tokens.reshaped(-1)
        let count = flatTokens.dim(0)
        guard count > 0 else {
            return (MLXArray.zeros([0], dtype: outputDType), .empty)
        }
        guard Device.defaultDevice() == .gpu else {
            recordFallback("cpu_device")
            return (stockIndexedLogits(weight: weight, hidden: hidden, tokens: flatTokens, outputDType: outputDType), .fallback("cpu_device"))
        }
        guard supportedDTypes.contains(outputDType), supportedDTypes.contains(hidden.dtype), flatTokens.dtype == .int32 else {
            recordFallback("unsupported_dtype")
            return (stockIndexedLogits(weight: weight, hidden: hidden, tokens: flatTokens, outputDType: outputDType), .fallback("unsupported_dtype"))
        }
        if let scales = weight.scales {
            let result = runQuantized(
                weight: weight, scales: scales, hidden: hidden, tokens: flatTokens, outputDType: outputDType
            )
            switch result {
            case .success(let out):
                return (out, .quantizedMetal)
            case .failure(let reason):
                return (stockIndexedLogits(weight: weight, hidden: hidden, tokens: flatTokens, outputDType: outputDType), .fallback(reason.reason))
            }
        }
        let result = runDense(weight: weight, hidden: hidden, tokens: flatTokens, outputDType: outputDType)
        switch result {
        case .success(let out):
            return (out, .denseMetal)
        case .failure(let reason):
            return (stockIndexedLogits(weight: weight, hidden: hidden, tokens: flatTokens, outputDType: outputDType), .fallback(reason.reason))
        }
    }

    static func stockIndexedLogits(
        weight: ClusteredHeadWeight,
        hidden: MLXArray,
        tokens: MLXArray,
        outputDType: DType = .float32
    ) -> MLXArray {
        let flatTokens = tokens.ndim == 1 ? tokens : tokens.reshaped(-1)
        guard flatTokens.dim(0) > 0 else {
            return MLXArray.zeros([0], dtype: outputDType)
        }
        let x = hidden.ndim == 2 ? hidden : hidden.reshaped(1, -1)
        let vocab = Int32(weight.rows)
        let valid = (flatTokens .>= MLXArray(Int32(0))) .&& (flatTokens .< MLXArray(vocab))
        let maxValid = Int32(max(0, weight.rows - 1))
        let clamped = clip(flatTokens, min: MLXArray(Int32(0)), max: MLXArray(maxValid))
        let raw = weight.gathered(clamped).logits(x).reshaped(-1)
        let typed = raw.dtype == outputDType ? raw : raw.asType(outputDType)
        let negInf = MLXArray(-Float.infinity).asType(outputDType)
        return which(valid, typed, negInf)
    }

    static func expandSlotTokens(
        topOrder: MLXArray,
        clusterFirstSlot: MLXArray,
        clusterSlots: MLXArray,
        slotTokens: MLXArray,
        probeCount: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              probeCount > 0, probeCount <= maxFusedExpandProbes,
              topOrder.ndim == 1, topOrder.dim(0) > 0,
              topOrder.dtype == .uint32 || topOrder.dtype == .int32,
              clusterFirstSlot.ndim == 1, clusterFirstSlot.dtype == .int32,
              clusterSlots.ndim == 1, clusterSlots.dtype == .int32,
              clusterSlots.dim(0) == clusterFirstSlot.dim(0),
              slotTokens.ndim == 2, slotTokens.dim(0) > 0, slotTokens.dim(1) > 0,
              slotTokens.dtype == .int32
        else { return nil }
        let totalTokens = probeCount * slotTokens.dim(1)
        let params = MLXArray([Int32(probeCount)])
        let result = expandSlotTokensKernel(
            [topOrder, clusterFirstSlot, clusterSlots, slotTokens, params],
            grid: (128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[totalTokens]],
            outputDTypes: [.int32]
        )[0]
        counters.withLock { $0.slotExpandHits &+= 1 }
        NativeKernelStatusRegistry.shared.recordKernelHit(
            "basalt_clustered_expand_slot_tokens", category: "clustered_head", uses64BitOffsets: true
        )
        return result
    }
}

private extension ClusteredOutputHeadMetal {
    struct FallbackReasonError: Error {
        let reason: String
    }

    static func runQuantized(
        weight: ClusteredHeadWeight,
        scales: MLXArray,
        hidden: MLXArray,
        tokens: MLXArray,
        outputDType: DType
    ) -> Result<MLXArray, FallbackReasonError> {
        if let reason = quantizedIncompatibility(weight: weight, scales: scales, hidden: hidden) {
            recordFallback(reason)
            return .failure(FallbackReasonError(reason: reason))
        }
        guard let biases = weight.biases,
              let scaleParam = scalarGlobalScaleParam(weight: weight)
        else {
            recordFallback("per_row_global_scale")
            return .failure(FallbackReasonError(reason: "per_row_global_scale"))
        }
        let dim = weight.dimensions
        let count = tokens.dim(0)
        let xFlat = hidden.reshaped(dim)
        let computeDType = scales.dtype
        let alignedX = xFlat.dtype == computeDType ? xFlat : xFlat.asType(computeDType)
        let numTG = (count + 7) / 8
        let raw = qgemvKernel(
            [alignedX, tokens, weight.weight, scales, biases, scaleParam],
            template: [("T", computeDType), ("B", weight.bits), ("G", weight.groupSize)],
            grid: (32, 4 * numTG, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[count]],
            outputDTypes: [computeDType]
        )[0]
        counters.withLock { $0.quantizedHits &+= 1 }
        NativeKernelStatusRegistry.shared.recordKernelHit(
            "basalt_clustered_indexed_qgemv", category: "clustered_head", uses64BitOffsets: true
        )
        let out = computeDType == outputDType ? raw : raw.asType(outputDType)
        return .success(out)
    }

    static func quantizedIncompatibility(
        weight: ClusteredHeadWeight,
        scales: MLXArray,
        hidden: MLXArray
    ) -> String? {
        guard weight.mode == .affine else { return "non_affine_mode" }
        guard supportedBits.contains(weight.bits) else { return "unsupported_bits" }
        guard supportedGroupSizes.contains(weight.groupSize) else { return "unsupported_group_size" }
        guard weight.weight.ndim == 2, weight.weight.dtype == .uint32,
              scales.ndim == 2, supportedDTypes.contains(scales.dtype),
              let biases = weight.biases, biases.ndim == 2, supportedDTypes.contains(biases.dtype)
        else { return "unsupported_quant_layout" }
        let rows = weight.weight.dim(0)
        let dim = weight.dimensions
        guard rows > 0, dim > 0, hidden.size == dim,
              dim.isMultiple(of: weight.groupSize),
              weight.weight.dim(1) == (dim * weight.bits) / 32,
              scales.shape == [rows, dim / weight.groupSize],
              biases.shape == scales.shape
        else { return "shape_mismatch" }
        return nil
    }

    static func runDense(
        weight: ClusteredHeadWeight,
        hidden: MLXArray,
        tokens: MLXArray,
        outputDType: DType
    ) -> Result<MLXArray, FallbackReasonError> {
        guard weight.weight.ndim == 2,
              supportedDTypes.contains(weight.weight.dtype),
              weight.weight.dim(0) > 0,
              weight.weight.dim(1) > 0,
              hidden.size == weight.weight.dim(1)
        else {
            recordFallback("unsupported_dense_layout")
            return .failure(FallbackReasonError(reason: "unsupported_dense_layout"))
        }
        let dim = weight.weight.dim(1)
        let count = tokens.dim(0)
        let xFlat = hidden.reshaped(dim)
        let computeDType = xFlat.dtype == weight.weight.dtype ? xFlat.dtype : DType.float32
        let params = MLXArray([Float(1.0)])
        let numTG = (count + 7) / 8
        let raw = denseGemvKernel(
            [xFlat, tokens, weight.weight, params],
            template: [("T", computeDType)],
            grid: (32, 4 * numTG, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[count]],
            outputDTypes: [computeDType]
        )[0]
        counters.withLock { $0.denseHits &+= 1 }
        NativeKernelStatusRegistry.shared.recordKernelHit(
            "basalt_clustered_indexed_dense_gemv", category: "clustered_head", uses64BitOffsets: true
        )
        let out = computeDType == outputDType ? raw : raw.asType(outputDType)
        return .success(out)
    }

    static func scalarGlobalScaleParam(weight: ClusteredHeadWeight) -> MLXArray? {
        guard let globalScale = weight.globalScale else {
            return MLXArray([Float(1.0)])
        }
        guard globalScale.size == 1, globalScale.dtype.isFloatingPoint, globalScale.dtype != .float64 else {
            return nil
        }
        let f32 = globalScale.asType(.float32).reshaped(1)
        return weight.directGlobalScale ? f32 : (f32 / Float(448 * 6))
    }

    static func recordFallback(_ reason: String) {
        counters.withLock { box in
            box.fallbackHits &+= 1
            box.lastFallbackReason = reason
        }
        NativeKernelStatusRegistry.shared.recordKernelFallback(
            "basalt_clustered_indexed_gemv", category: "clustered_head", reason: reason
        )
    }
}
