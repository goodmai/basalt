import BasaltCore
import Foundation
import MLX
import MLXNN

public enum BucketedRaggedDispatchMode: String, Sendable, Equatable {
    case oneShotDecode
    case sortedPrefill
}

public enum BucketedRaggedError: Error, Sendable, Equatable {
    case negativeExpertCount(bucket: Int, count: Int)
    case expertOffsetOverflow(bucket: Int, count: Int)
    case nonIntegerRoutingDType(String)
}

public enum BucketedRaggedPlan {
    public static let oneShotMaxTokens = 32
    public static let telemetryKernelName = "cale_bucketed_ragged_switch_glu"
    public static let telemetryCategory = "cale_moe"
    public static let supportedBits: Set<Int> = [2, 3, 4, 6, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedIntegerDTypes: Set<DType> = [
        .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64,
    ]

    public static func dispatchMode(
        tokenCount: Int,
        oneShotMaxTokens: Int = Self.oneShotMaxTokens
    ) -> BucketedRaggedDispatchMode {
        tokenCount <= oneShotMaxTokens ? .oneShotDecode : .sortedPrefill
    }

    public static func validateIntegerDType(_ dtype: DType, label: String) throws(BucketedRaggedError) {
        guard supportedIntegerDTypes.contains(dtype) else {
            throw .nonIntegerRoutingDType("\(label) requires integer dtype, got \(dtype)")
        }
    }

    public static func expertOffsets(bucketExpertCounts: [Int]) throws(BucketedRaggedError) -> [Int32] {
        var offsets: [Int32] = []
        offsets.reserveCapacity(bucketExpertCounts.count + 1)
        var running: Int32 = 0
        for (bucketIndex, count) in bucketExpertCounts.enumerated() {
            guard count >= 0 else {
                throw .negativeExpertCount(bucket: bucketIndex, count: count)
            }
            guard let count32 = Int32(exactly: count) else {
                throw .expertOffsetOverflow(bucket: bucketIndex, count: count)
            }
            offsets.append(running)
            let (next, overflow) = running.addingReportingOverflow(count32)
            guard !overflow else {
                throw .expertOffsetOverflow(bucket: bucketIndex, count: count)
            }
            running = next
        }
        offsets.append(running)
        return offsets
    }

    static func validateAndNarrowIndices(
        _ array: MLXArray,
        upperBound: Int,
        label: String
    ) -> (indices: MLXArray, inRange: MLXArray) {
        precondition(
            supportedIntegerDTypes.contains(array.dtype),
            "\(label) requires integer dtype, got \(array.dtype)"
        )
        let boundedUpper = max(0, min(upperBound, Int(Int32.max)))
        let inRange: MLXArray
        switch array.dtype {
        case .uint8, .uint16, .uint32, .uint64:
            let wide = array.asType(.uint64)
            inRange = wide .< UInt64(boundedUpper)
        default:
            let wide = array.asType(.int64)
            inRange = (wide .>= Int64(0)) .&& (wide .< Int64(boundedUpper))
        }
        let sentinel = MLXArray(Int32(-1))
        let safeForCast = MLX.where(inRange, array, MLXArray(Int32(0)).asType(array.dtype))
        let narrowed = MLX.where(inRange, safeForCast.asType(.int32), sentinel)
        return (narrowed, inRange)
    }
}

public struct RaggedAffineQuantParams {
    public let scales: MLXArray
    public let biases: MLXArray
    public let bits: Int
    public let groupSize: Int

    public init(scales: MLXArray, biases: MLXArray, bits: Int = 4, groupSize: Int = 64) {
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.groupSize = groupSize
    }
}

public final class RaggedExpertBucket: Module {
    @ParameterInfo(key: "gate_up_weight") public var gateUpWeight: MLXArray
    @ParameterInfo(key: "gate_up_scales") public var gateUpScales: MLXArray?
    @ParameterInfo(key: "gate_up_biases") public var gateUpBiases: MLXArray?
    @ParameterInfo(key: "down_weight") public var downWeight: MLXArray
    @ParameterInfo(key: "down_scales") public var downScales: MLXArray?
    @ParameterInfo(key: "down_biases") public var downBiases: MLXArray?
    @ParameterInfo(key: "active_mask") public var activeMask: MLXArray

    public let bucketExperts: Int
    public let bucketWidth: Int
    public let hiddenSize: Int
    public let bits: Int?
    public let groupSize: Int?
    public let downTranspose: Bool

    public var isQuantized: Bool {
        gateUpScales != nil && gateUpBiases != nil && downScales != nil && downBiases != nil
    }

    public init(
        gateUpWeight: MLXArray,
        downWeight: MLXArray,
        activeMask: MLXArray,
        downTranspose: Bool = true
    ) {
        precondition(activeMask.ndim == 2, "activeMask must have shape [bucketExperts, bucketWidth]")
        let (experts, width) = (activeMask.dim(0), activeMask.dim(1))
        precondition(width > 0, "bucketWidth must be positive")
        precondition(
            gateUpWeight.ndim == 3 && gateUpWeight.dim(0) == experts && gateUpWeight.dim(1) == 2 * width,
            "gateUpWeight must have shape [bucketExperts, 2 * bucketWidth, hiddenSize]"
        )
        let hidden = gateUpWeight.dim(2)
        precondition(hidden > 0, "hiddenSize must be positive")
        let expectedDown = downTranspose ? [experts, hidden, width] : [experts, width, hidden]
        precondition(downWeight.shape == expectedDown, "downWeight shape mismatch")
        (self.bucketExperts, self.bucketWidth, self.hiddenSize) = (experts, width, hidden)
        (self.bits, self.groupSize, self.downTranspose) = (nil, nil, downTranspose)
        self._gateUpWeight.wrappedValue = gateUpWeight
        self._gateUpScales.wrappedValue = nil
        self._gateUpBiases.wrappedValue = nil
        self._downWeight.wrappedValue = downWeight
        self._downScales.wrappedValue = nil
        self._downBiases.wrappedValue = nil
        self._activeMask.wrappedValue = activeMask.asType(.bool)
        super.init()
    }

    public init(
        gateUpWeight: MLXArray,
        gateUpQuant: RaggedAffineQuantParams,
        downWeight: MLXArray,
        downQuant: RaggedAffineQuantParams,
        activeMask: MLXArray,
        downTranspose: Bool = false
    ) {
        precondition(activeMask.ndim == 2, "activeMask must have shape [bucketExperts, bucketWidth]")
        let (experts, width) = (activeMask.dim(0), activeMask.dim(1))
        let layout = QuantizedLayout(experts: experts, width: width, downTranspose: downTranspose)
        let hidden = Self.validateQuantizedGeometry(
            gateUpWeight: gateUpWeight,
            gateUpQuant: gateUpQuant,
            downWeight: downWeight,
            downQuant: downQuant,
            layout: layout
        )
        (self.bucketExperts, self.bucketWidth, self.hiddenSize) = (experts, width, hidden)
        (self.bits, self.groupSize, self.downTranspose) = (gateUpQuant.bits, gateUpQuant.groupSize, downTranspose)
        self._gateUpWeight.wrappedValue = gateUpWeight
        self._gateUpScales.wrappedValue = gateUpQuant.scales
        self._gateUpBiases.wrappedValue = gateUpQuant.biases
        self._downWeight.wrappedValue = downWeight
        self._downScales.wrappedValue = downQuant.scales
        self._downBiases.wrappedValue = downQuant.biases
        self._activeMask.wrappedValue = activeMask.asType(.bool)
        super.init()
        self.freeze()
    }
}

public extension RaggedExpertBucket {
    static func quantizeFromDense(
        gateUpWeight: MLXArray,
        downWeight: MLXArray,
        activeMask: MLXArray,
        bits: Int = 4,
        groupSize: Int = 64,
        downTranspose: Bool? = nil
    ) -> RaggedExpertBucket {
        precondition(activeMask.ndim == 2, "activeMask must have shape [bucketExperts, bucketWidth]")
        let resolvedTranspose = downTranspose ?? activeMask.dim(1).isMultiple(of: groupSize)
        let (guW, guS, guBOpt) = MLX.quantized(gateUpWeight, groupSize: groupSize, bits: bits, mode: .affine)
        let downSource = resolvedTranspose ? downWeight : downWeight.swappedAxes(-1, -2)
        let (dW, dS, dBOpt) = MLX.quantized(downSource, groupSize: groupSize, bits: bits, mode: .affine)
        guard let guB = guBOpt, let dB = dBOpt else {
            preconditionFailure("Affine quantization requires biases")
        }
        return RaggedExpertBucket(
            gateUpWeight: guW,
            gateUpQuant: RaggedAffineQuantParams(scales: guS, biases: guB, bits: bits, groupSize: groupSize),
            downWeight: dW,
            downQuant: RaggedAffineQuantParams(scales: dS, biases: dB, bits: bits, groupSize: groupSize),
            activeMask: activeMask,
            downTranspose: resolvedTranspose
        )
    }

    func dequantizedWeights() -> (gateUp: MLXArray, down: MLXArray) {
        if let guS = gateUpScales, let guB = gateUpBiases,
           let dS = downScales, let dB = downBiases,
           let bits, let groupSize
        {
            let gateUp = MLX.dequantized(gateUpWeight, scales: guS, biases: guB, groupSize: groupSize, bits: bits, mode: .affine)
            let rawDown = MLX.dequantized(downWeight, scales: dS, biases: dB, groupSize: groupSize, bits: bits, mode: .affine)
            return (gateUp, downTranspose ? rawDown : rawDown.swappedAxes(-1, -2))
        }
        return (gateUpWeight, downTranspose ? downWeight : downWeight.swappedAxes(-1, -2))
    }
}

fileprivate extension RaggedExpertBucket {
    struct QuantizedLayout {
        let experts: Int
        let width: Int
        let downTranspose: Bool
    }

    func projectGateUp(_ x: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        if let scales = gateUpScales, let biases = gateUpBiases, let bits, let groupSize {
            return MLX.gatherQuantizedMM(
                x, gateUpWeight, scales: scales, biases: biases,
                rhsIndices: indices, transpose: true, groupSize: groupSize, bits: bits,
                mode: .affine, sortedIndices: sorted
            )
        }
        return MLX.gatherMM(x, gateUpWeight.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }

    func projectDown(_ hidden: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        if let scales = downScales, let biases = downBiases, let bits, let groupSize {
            return MLX.gatherQuantizedMM(
                hidden, downWeight, scales: scales, biases: biases,
                rhsIndices: indices, transpose: downTranspose, groupSize: groupSize, bits: bits,
                mode: .affine, sortedIndices: sorted
            )
        }
        let weightMat = downTranspose ? downWeight.swappedAxes(-1, -2) : downWeight
        return MLX.gatherMM(hidden, weightMat, rhsIndices: indices, sortedIndices: sorted)
    }

    static func validateQuantizedGeometry(
        gateUpWeight: MLXArray,
        gateUpQuant: RaggedAffineQuantParams,
        downWeight: MLXArray,
        downQuant: RaggedAffineQuantParams,
        layout: QuantizedLayout
    ) -> Int {
        let (bits, groupSize) = (gateUpQuant.bits, gateUpQuant.groupSize)
        precondition(layout.width > 0, "bucketWidth must be positive")
        precondition(bits == downQuant.bits && groupSize == downQuant.groupSize, "Quantization params must match")
        precondition(BucketedRaggedPlan.supportedBits.contains(bits), "Unsupported quantization bits")
        precondition(BucketedRaggedPlan.supportedGroupSizes.contains(groupSize), "Unsupported quantization groupSize")
        precondition(gateUpWeight.dtype == .uint32 && downWeight.dtype == .uint32, "Quantized weights must be uint32")
        precondition(
            gateUpWeight.ndim == 3 && gateUpWeight.dim(0) == layout.experts && gateUpWeight.dim(1) == 2 * layout.width,
            "Quantized gateUpWeight shape mismatch"
        )
        let hidden = (gateUpWeight.dim(2) * 32) / bits
        precondition(hidden > 0 && hidden.isMultiple(of: groupSize), "hiddenSize must be divisible by groupSize")
        let guGroupShape = [layout.experts, 2 * layout.width, hidden / groupSize]
        precondition(gateUpQuant.scales.shape == guGroupShape && gateUpQuant.biases.shape == guGroupShape, "gateUp quant shape mismatch")
        precondition(!layout.downTranspose || layout.width.isMultiple(of: groupSize), "Transposed quantized downWeight requires bucketWidth % groupSize == 0")
        let downOuter = layout.downTranspose ? hidden : layout.width
        let downInner = layout.downTranspose ? layout.width : hidden
        precondition(downWeight.shape == [layout.experts, downOuter, (downInner * bits) / 32], "Quantized downWeight shape mismatch")
        let downGroupShape = [layout.experts, downOuter, downInner / groupSize]
        precondition(downQuant.scales.shape == downGroupShape && downQuant.biases.shape == downGroupShape, "down quant shape mismatch")
        return hidden
    }
}

public final class BucketedRaggedSwitchGLU: Module {
    @TaskLocal public static var telemetryRegistry: NativeKernelStatusRegistry = .shared

    @ModuleInfo(key: "buckets") public var buckets: [RaggedExpertBucket]
    @ParameterInfo(key: "bias") public var bias: MLXArray?
    @ParameterInfo(key: "expert_bucket_index") public var expertBucketIndex: MLXArray
    @ParameterInfo(key: "expert_remap") public var expertRemap: MLXArray

    public let numExperts: Int
    public let hiddenSize: Int
    public let oneShotMaxTokens: Int

    public init(
        buckets: [RaggedExpertBucket],
        expertBucketIndex: MLXArray,
        expertRemap: MLXArray,
        hiddenSize: Int,
        bias: MLXArray? = nil,
        oneShotMaxTokens: Int = BucketedRaggedPlan.oneShotMaxTokens
    ) {
        precondition(hiddenSize > 0, "BucketedRaggedSwitchGLU requires hiddenSize > 0")
        precondition(expertBucketIndex.ndim == 1 && expertRemap.ndim == 1, "Routing maps must be 1D")
        precondition(expertBucketIndex.dim(0) == expertRemap.dim(0), "Routing map sizes must match")
        precondition(oneShotMaxTokens >= 0, "oneShotMaxTokens must be non-negative")
        for bucket in buckets {
            precondition(bucket.hiddenSize == hiddenSize, "Bucket hiddenSize mismatch")
        }
        if let bias {
            precondition(bias.ndim == 1 && bias.dim(0) == hiddenSize, "Layer bias must have shape [hiddenSize]")
        }
        let maxBucketExperts = buckets.map(\.bucketExperts).max() ?? 0
        let (normBucket, bucketOK) = BucketedRaggedPlan.validateAndNarrowIndices(
            expertBucketIndex, upperBound: buckets.count, label: "expertBucketIndex"
        )
        let (normLocal, localOK) = BucketedRaggedPlan.validateAndNarrowIndices(
            expertRemap, upperBound: maxBucketExperts, label: "expertRemap"
        )
        let pairValid = bucketOK .&& localOK
        let safeBucket = MLX.where(pairValid, normBucket, MLXArray(Int32(-1)))
        let safeLocal = MLX.where(pairValid, normLocal, MLXArray(Int32(-1)))
        (self.numExperts, self.hiddenSize, self.oneShotMaxTokens) = (expertBucketIndex.dim(0), hiddenSize, oneShotMaxTokens)
        self._buckets.wrappedValue = buckets
        self._bias.wrappedValue = bias
        self._expertBucketIndex.wrappedValue = safeBucket
        self._expertRemap.wrappedValue = safeLocal
        super.init()
    }
}

public extension BucketedRaggedSwitchGLU {
    static func withTelemetryRegistry<R>(
        _ registry: NativeKernelStatusRegistry,
        _ body: () throws -> R
    ) rethrows -> R {
        try $telemetryRegistry.withValue(registry, operation: body)
    }

    func callAsFunction(_ x: MLXArray, topkIndices: MLXArray, topkWeights: MLXArray) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) == hiddenSize, "Input last dimension must match hiddenSize")
        let leading = Array(x.shape.dropLast())
        let origDType = x.dtype
        let tokenCount = leading.reduce(1, *)
        precondition(
            topkIndices.ndim >= 1 && Array(topkIndices.shape.dropLast()) == leading,
            "topkIndices leading shape must match input"
        )
        precondition(topkWeights.shape == topkIndices.shape, "topkWeights shape must match topkIndices")
        let topK = topkIndices.dim(-1)
        guard tokenCount > 0 else { return MLXArray.zeros(leading + [hiddenSize], dtype: origDType) }
        guard topK > 0, !buckets.isEmpty, numExperts > 0 else {
            return finalizeOutput(MLXArray.zeros([tokenCount, hiddenSize], dtype: .float32), leading: leading, dtype: origDType)
        }
        let xFlat = x.reshaped(tokenCount, hiddenSize)
        let assignments = tokenCount * topK
        let routing = resolveRouting(flatExpert: topkIndices.reshaped(assignments))
        let flatWeight = topkWeights.reshaped(assignments)
        let mode = BucketedRaggedPlan.dispatchMode(tokenCount: tokenCount, oneShotMaxTokens: oneShotMaxTokens)
        let acc: MLXArray = switch mode {
        case .oneShotDecode:
            forwardOneShot(xFlat: xFlat, flatWeight: flatWeight, routing: routing, tokenCount: tokenCount, topK: topK)
        case .sortedPrefill:
            forwardSortedPrefill(xFlat: xFlat, flatWeight: flatWeight, routing: routing, tokenCount: tokenCount, topK: topK)
        }
        return finalizeOutput(acc, leading: leading, dtype: origDType)
    }
}

private extension BucketedRaggedSwitchGLU {
    struct ResolvedRouting {
        let assignBucket: MLXArray
        let assignLocal: MLXArray
        let assignValid: MLXArray
    }

    struct SortedPrefillContext {
        let xFlat: MLXArray
        let flatWeight: MLXArray
        let topK: Int
    }

    func recordDispatchTelemetry() {
        let registry = Self.telemetryRegistry
        if Device.defaultDevice() == .gpu {
            registry.recordKernelHit(
                BucketedRaggedPlan.telemetryKernelName,
                category: BucketedRaggedPlan.telemetryCategory,
                uses64BitOffsets: false
            )
        } else {
            registry.recordKernelFallback(
                BucketedRaggedPlan.telemetryKernelName,
                category: BucketedRaggedPlan.telemetryCategory,
                reason: "cpu_device"
            )
        }
    }

    func finalizeOutput(_ acc: MLXArray, leading: [Int], dtype: DType) -> MLXArray {
        let withBias = bias.map { acc + $0.asType(.float32) } ?? acc
        return withBias.reshaped(leading + [hiddenSize]).asType(dtype)
    }

    func resolveRouting(flatExpert: MLXArray) -> ResolvedRouting {
        let (safeExpert, inRange) = BucketedRaggedPlan.validateAndNarrowIndices(
            flatExpert, upperBound: numExperts, label: "topkIndices"
        )
        let safeGlobal = MLX.where(inRange, safeExpert, MLXArray(Int32(0)))
        let (normBucket, bucketInBounds) = BucketedRaggedPlan.validateAndNarrowIndices(
            expertBucketIndex.take(safeGlobal, axis: 0), upperBound: buckets.count, label: "expertBucketIndex"
        )
        let maxExperts = buckets.map(\.bucketExperts).max() ?? 0
        let (normLocal, localInBounds) = BucketedRaggedPlan.validateAndNarrowIndices(
            expertRemap.take(safeGlobal, axis: 0), upperBound: maxExperts, label: "expertRemap"
        )
        let bucketValid = inRange .&& bucketInBounds
        let bucketCounts = MLXArray(buckets.map { Int32($0.bucketExperts) })
        let safeBucket = MLX.where(bucketValid, normBucket, MLXArray(Int32(0)))
        let maxLocal = bucketCounts.take(safeBucket, axis: 0)
        let assignValid = bucketValid .&& localInBounds .&& (normLocal .< maxLocal)
        return ResolvedRouting(
            assignBucket: MLX.where(assignValid, normBucket, MLXArray(Int32(-1))),
            assignLocal: MLX.where(assignValid, normLocal, MLXArray(Int32(-1))),
            assignValid: assignValid
        )
    }
}

private extension BucketedRaggedSwitchGLU {
    func forwardOneShot(
        xFlat: MLXArray,
        flatWeight: MLXArray,
        routing: ResolvedRouting,
        tokenCount: Int,
        topK: Int
    ) -> MLXArray {
        let anyValid = routing.assignValid.any()
        eval(anyValid)
        guard anyValid.item(Bool.self) else {
            return MLXArray.zeros([tokenCount, hiddenSize], dtype: .float32)
        }
        let xExpanded = xFlat.reshaped(tokenCount, 1, 1, hiddenSize)
        let routerWeightsF32 = flatWeight.reshaped(tokenCount, topK, 1).asType(.float32)
        var acc = MLXArray.zeros([tokenCount, hiddenSize], dtype: .float32)
        var didExecuteGather = false
        for (bucketIdx, bucket) in buckets.enumerated() where bucket.bucketExperts > 0 {
            let inBucket = routing.assignValid .&& (routing.assignBucket .== Int32(bucketIdx))
            let safeLocal = MLX.where(inBucket, routing.assignLocal, MLXArray(Int32(0))).asType(.uint32)
            let localGrid = safeLocal.reshaped(tokenCount, topK)
            let (gate, up) = bucket.projectGateUp(xExpanded, indices: localGrid, sorted: false).split(axis: -1)
            let maskRows = bucket.activeMask.take(safeLocal, axis: 0).asType(.bool)
            let active = maskRows.reshaped(tokenCount, topK, 1, bucket.bucketWidth)
                .&& inBucket.reshaped(tokenCount, topK, 1, 1)
            let activated = MLXNN.silu(gate) * up
            let hidden = MLX.where(active, activated, MLXArray(Float(0), dtype: activated.dtype))
            let downOut = bucket.projectDown(hidden, indices: localGrid, sorted: false).squeezed(axis: -2)
            let weighted = MLX.where(
                inBucket.reshaped(tokenCount, topK, 1),
                downOut.asType(.float32) * routerWeightsF32,
                MLXArray(Float(0))
            )
            acc = acc + weighted.sum(axis: -2)
            didExecuteGather = true
        }
        if didExecuteGather { recordDispatchTelemetry() }
        return acc
    }

    func forwardSortedPrefill(
        xFlat: MLXArray,
        flatWeight: MLXArray,
        routing: ResolvedRouting,
        tokenCount: Int,
        topK: Int
    ) -> MLXArray {
        let offsets: [Int32]
        do {
            offsets = try BucketedRaggedPlan.expertOffsets(bucketExpertCounts: buckets.map(\.bucketExperts))
        } catch {
            preconditionFailure("Invalid bucket expert counts for sorted prefill: \(error)")
        }
        let totalPacked = offsets[buckets.count]
        let safeBucket = MLX.where(routing.assignValid, routing.assignBucket, MLXArray(Int32(buckets.count)))
        let baseOffset = MLXArray(offsets).take(safeBucket, axis: 0)
        let packedIds = MLX.where(routing.assignValid, baseOffset + routing.assignLocal, MLXArray(totalPacked))
        let hist = MLXArray.zeros([buckets.count + 1], dtype: .int32).at[safeBucket].add(MLXArray(Int32(1)))
        let order = MLX.argSort(packedIds)
        let sortedPacked = packedIds[order]
        eval(hist)
        let bucketCounts = hist.asArray(Int32.self)
        var acc = MLXArray.zeros([tokenCount, hiddenSize], dtype: .float32)
        let context = SortedPrefillContext(xFlat: xFlat, flatWeight: flatWeight, topK: topK)
        var cursor = 0
        var didExecuteGather = false
        for (bucketIdx, bucket) in buckets.enumerated() {
            let count = Int(bucketCounts[bucketIdx])
            guard count > 0, bucket.bucketExperts > 0 else {
                cursor += count
                continue
            }
            let slice = cursor ..< (cursor + count)
            cursor += count
            let localIndices = (sortedPacked[slice] - MLXArray(offsets[bucketIdx])).asType(.uint32)
            acc = accumulateSortedBucket(
                acc: acc, bucket: bucket, orderSlice: order[slice], localIndices: localIndices, context: context
            )
            didExecuteGather = true
        }
        if didExecuteGather { recordDispatchTelemetry() }
        return acc
    }

    func accumulateSortedBucket(
        acc: MLXArray,
        bucket: RaggedExpertBucket,
        orderSlice: MLXArray,
        localIndices: MLXArray,
        context: SortedPrefillContext
    ) -> MLXArray {
        let tokenIndices = orderSlice.floorDivide(context.topK).asType(.int32)
        let xBucket = context.xFlat.take(tokenIndices, axis: 0).expandedDimensions(axis: -2)
        let (gate, up) = bucket.projectGateUp(xBucket, indices: localIndices, sorted: true).split(axis: -1)
        let active = bucket.activeMask.take(localIndices, axis: 0).asType(.bool).expandedDimensions(axis: -2)
        let activated = MLXNN.silu(gate) * up
        let hidden = MLX.where(active, activated, MLXArray(Float(0), dtype: activated.dtype))
        let downOut = bucket.projectDown(hidden, indices: localIndices, sorted: true).squeezed(axis: -2)
        let routerW = context.flatWeight.take(orderSlice, axis: 0).asType(.float32).expandedDimensions(axis: -1)
        return acc.at[tokenIndices].add(downOut.asType(.float32) * routerW)
    }
}
