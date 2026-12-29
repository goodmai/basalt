import BasaltCore
import MLX
import MLXNN
import Synchronization

public struct CaleRaggedBucketWeights {
    public let guWeight: MLXArray
    public let dnWeight: MLXArray
    public let remap: MLXArray
    public let active: MLXArray
    public let downTranspose: Bool

    public init(
        guWeight: MLXArray,
        dnWeight: MLXArray,
        remap: MLXArray,
        active: MLXArray,
        downTranspose: Bool = true
    ) {
        self.guWeight = guWeight
        self.dnWeight = dnWeight
        self.remap = remap
        self.active = active
        self.downTranspose = downTranspose
    }
}

public struct CaleRaggedRouting {
    public let expertIds: MLXArray
    public let routingWeights: MLXArray

    public init(expertIds: MLXArray, routingWeights: MLXArray) {
        self.expertIds = expertIds
        self.routingWeights = routingWeights
    }
}

public struct CaleBucketedRaggedKernelStatus: Sendable, Equatable {
    public var oneShotDecodeHits: Int
    public var fallbackHits: Int
    public var totalMetalHits: Int { oneShotDecodeHits }

    public init(oneShotDecodeHits: Int = 0, fallbackHits: Int = 0) {
        self.oneShotDecodeHits = oneShotDecodeHits
        self.fallbackHits = fallbackHits
    }
}

public enum CaleBucketedRaggedKernelTelemetry {
    private final class CounterBox: Sendable {
        let mutex = Synchronization::Mutex<CaleBucketedRaggedKernelStatus>(CaleBucketedRaggedKernelStatus())
        let registry: NativeKernelStatusRegistry?
        init(registry: NativeKernelStatusRegistry? = nil) { self.registry = registry }
    }

    private static let globalBox = CounterBox(registry: nil)
    @TaskLocal private static var scopedBox: CounterBox?

    public static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> T
    ) rethrows -> (result: T, status: CaleBucketedRaggedKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try $scopedBox.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> T
    ) async rethrows -> (result: T, status: CaleBucketedRaggedKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try await $scopedBox.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func currentStatus() -> CaleBucketedRaggedKernelStatus {
        (scopedBox ?? globalBox).mutex.withLock { $0 }
    }

    static func recordNativeHit() {
        let box = scopedBox ?? globalBox
        box.mutex.withLock { $0.oneShotDecodeHits += 1 }
        let registry = box.registry ?? BucketedRaggedSwitchGLU.telemetryRegistry
        registry.recordKernelHit(
            BucketedRaggedPlan.telemetryKernelName,
            category: BucketedRaggedPlan.telemetryCategory,
            uses64BitOffsets: true
        )
    }

    static func recordFallback(reason: String) {
        let box = scopedBox ?? globalBox
        box.mutex.withLock { $0.fallbackHits += 1 }
        let registry = box.registry ?? BucketedRaggedSwitchGLU.telemetryRegistry
        registry.recordKernelFallback(
            BucketedRaggedPlan.telemetryKernelName,
            category: BucketedRaggedPlan.telemetryCategory,
            reason: reason
        )
    }
}

public enum CaleBucketedRaggedMetalKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let maxOneShotTokens = BucketedRaggedPlan.oneShotMaxTokens

    public static func oneShotDecodeBucket(
        x: MLXArray,
        bucket: CaleRaggedBucketWeights,
        routing: CaleRaggedRouting,
        outputDType: DType? = nil,
        oneShotMaxTokens: Int = BucketedRaggedPlan.oneShotMaxTokens,
        useMetal: Bool = true
    ) -> MLXArray {
        let resolvedOutDType = outputDType ?? x.dtype
        if let empty = emptyBucketResultIfNoOp(
            x: x, bucket: bucket, routing: routing, outDType: resolvedOutDType
        ) { return empty }
        guard useMetal else {
            CaleBucketedRaggedKernelTelemetry.recordFallback(reason: "metal_disabled")
            return referenceOneShotDecodeBucket(
                x: x, bucket: bucket, routing: routing, outputDType: resolvedOutDType
            )
        }
        switch resolveBucketPlan(
            x: x, bucket: bucket, routing: routing,
            outDType: resolvedOutDType, oneShotMaxTokens: oneShotMaxTokens
        ) {
        case .eligible(let plan):
            let (safeIds, _) = BucketedRaggedPlan.validateAndNarrowIndices(
                routing.expertIds.reshaped(plan.tokenCount, plan.topK),
                upperBound: plan.numExperts, label: "expertIds"
            )
            let (safeRemap, _) = BucketedRaggedPlan.validateAndNarrowIndices(
                bucket.remap, upperBound: plan.bucketExperts, label: "remap"
            )
            let safeBucket = CaleRaggedBucketWeights(
                guWeight: bucket.guWeight, dnWeight: bucket.dnWeight,
                remap: safeRemap, active: bucket.active, downTranspose: bucket.downTranspose
            )
            let out2D = dispatchSingleBucket(
                xFlat: x.reshaped(plan.tokenCount, plan.hiddenSize),
                bucket: safeBucket,
                safeExpertIds: safeIds,
                rwFlat: routing.routingWeights.reshaped(plan.tokenCount, plan.topK),
                plan: plan
            )
            return out2D.reshaped(plan.leading + [plan.hiddenSize])
        case .fallback(let reason):
            CaleBucketedRaggedKernelTelemetry.recordFallback(reason: reason)
            return referenceOneShotDecodeBucket(
                x: x, bucket: bucket, routing: routing, outputDType: resolvedOutDType
            )
        }
    }

    public static func oneShotDecode(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        if let empty = emptyModuleResultIfNoOp(
            module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights
        ) { return empty }
        guard useMetal else {
            CaleBucketedRaggedKernelTelemetry.recordFallback(reason: "metal_disabled")
            return stockModuleFallback(module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights)
        }
        switch resolveModulePlan(
            module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights
        ) {
        case .eligible(let plan):
            return executeModuleMetal(
                module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights, plan: plan
            )
        case .fallback(let reason):
            CaleBucketedRaggedKernelTelemetry.recordFallback(reason: reason)
            return stockModuleFallback(module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights)
        }
    }

    public static func supportsOneShotDecode(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray
    ) -> Bool {
        guard emptyModuleResultIfNoOp(
            module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights
        ) == nil else { return false }
        switch resolveModulePlan(module: module, x: x, topkIndices: topkIndices, topkWeights: topkWeights) {
        case .eligible: return true
        case .fallback: return false
        }
    }
}

public extension CaleBucketedRaggedMetalKernel {
    static func referenceOneShotDecodeBucket(
        x: MLXArray,
        bucket: CaleRaggedBucketWeights,
        routing: CaleRaggedRouting,
        outputDType: DType? = nil
    ) -> MLXArray {
        let outDType = outputDType ?? x.dtype
        guard x.ndim >= 1, routing.expertIds.ndim >= 1, bucket.active.ndim == 2, bucket.remap.ndim == 1 else {
            return MLXArray.zeros(x.shape, dtype: outDType)
        }
        let (leading, hidden) = (Array(x.shape.dropLast()), x.dim(-1))
        let (tokenCount, topK) = (leading.reduce(1, *), routing.expertIds.dim(-1))
        let (eBucket, width, numExperts) = (bucket.active.dim(0), bucket.active.dim(1), bucket.remap.dim(0))
        guard tokenCount > 0, hidden > 0, topK > 0, eBucket > 0, width > 0, numExperts > 0 else {
            return MLXArray.zeros(leading + [hidden], dtype: outDType)
        }
        let xFlat = x.reshaped(tokenCount, hidden).asType(.float32)
        let (safeEID, eidValid) = BucketedRaggedPlan.validateAndNarrowIndices(
            routing.expertIds.reshaped(tokenCount * topK), upperBound: numExperts, label: "expertIds"
        )
        let safeLookup = MLX.where(eidValid, safeEID, MLXArray(Int32(0)))
        let (normLocal, localValid) = BucketedRaggedPlan.validateAndNarrowIndices(
            bucket.remap.take(safeLookup, axis: 0), upperBound: eBucket, label: "remap"
        )
        let inBucket = eidValid .&& localValid
        let safeLocal = MLX.where(inBucket, normLocal, MLXArray(Int32(0))).asType(.uint32)
        let localGrid = safeLocal.reshaped(tokenCount, topK)
        let gu = bucket.guWeight.asType(.float32).swappedAxes(-1, -2)
        let (gate, up) = MLX.gatherMM(
            xFlat.reshaped(tokenCount, 1, 1, hidden), gu, rhsIndices: localGrid, sortedIndices: false
        ).split(axis: -1)
        let actMask = bucket.active.asType(.bool).take(safeLocal, axis: 0)
            .reshaped(tokenCount, topK, 1, width) .&& inBucket.reshaped(tokenCount, topK, 1, 1)
        let maskedHidden = MLX.where(actMask, MLXNN.silu(gate) * up, MLXArray(Float(0)))
        let dnMat = (bucket.downTranspose ? bucket.dnWeight.swappedAxes(-1, -2) : bucket.dnWeight).asType(.float32)
        let downOut = MLX.gatherMM(
            maskedHidden, dnMat, rhsIndices: localGrid, sortedIndices: false
        ).squeezed(axis: -2)
        let rw = routing.routingWeights.reshaped(tokenCount, topK, 1).asType(.float32)
        let weighted = MLX.where(inBucket.reshaped(tokenCount, topK, 1), downOut * rw, MLXArray(Float(0)))
        return narrowToDType(weighted.sum(axis: -2).reshaped(leading + [hidden]), dtype: outDType)
    }
}

public extension BucketedRaggedSwitchGLU {
    func callAsFunctionFusedOneShot(
        _ x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        CaleBucketedRaggedMetalKernel.oneShotDecode(
            module: self, x: x, topkIndices: topkIndices, topkWeights: topkWeights, useMetal: useMetal
        )
    }
}

private extension CaleBucketedRaggedMetalKernel {
    struct BucketPlan {
        let tokenCount, topK, hiddenSize, bucketExperts, bucketWidth, numExperts, dBlocks: Int
        let downTranspose: Bool
        let leading: [Int]
        let outputDType: DType

        var dims: MLXArray {
            MLXArray([
                UInt32(tokenCount), UInt32(topK), UInt32(hiddenSize), UInt32(bucketExperts),
                UInt32(bucketWidth), UInt32(numExperts), UInt32(downTranspose ? 1 : 0), UInt32(0),
            ])
        }
    }

    struct ModulePlan {
        let tokenCount, topK, hiddenSize, numExperts: Int
        let leading: [Int]
        let origDType: DType
        let bucketPlans: [(index: Int, plan: BucketPlan)]
    }

    enum DispatchDecision<Plan> {
        case eligible(Plan)
        case fallback(String)
    }

    static func validateDTypes(
        x: MLXArray, bucket: CaleRaggedBucketWeights, routing: CaleRaggedRouting, outDType: DType
    ) -> String? {
        let floatsValid = supportedDTypes.contains(x.dtype)
            && supportedDTypes.contains(bucket.guWeight.dtype)
            && supportedDTypes.contains(bucket.dnWeight.dtype)
            && supportedDTypes.contains(routing.routingWeights.dtype)
            && supportedDTypes.contains(outDType)
        guard floatsValid else { return "unsupported_dtype" }
        let intsValid = BucketedRaggedPlan.supportedIntegerDTypes.contains(bucket.remap.dtype)
            && BucketedRaggedPlan.supportedIntegerDTypes.contains(routing.expertIds.dtype)
        guard intsValid else { return "unsupported_routing_dtype" }
        let activeValid = bucket.active.dtype == .bool
            || BucketedRaggedPlan.supportedIntegerDTypes.contains(bucket.active.dtype)
        return activeValid ? nil : "unsupported_active_dtype"
    }

    static func validateOverflow(
        tokenCount: Int, topK: Int, hidden: Int, eBucket: Int, width: Int, numExperts: Int
    ) -> Int? {
        let limit = Int(UInt32.max)
        let inU32 = tokenCount <= limit && topK <= limit && hidden <= limit
            && eBucket <= limit && width <= limit && numExperts <= limit
        guard inU32 else { return nil }
        let (twoW, o1) = width.multipliedReportingOverflow(by: 2)
        let (guRows, o2) = eBucket.multipliedReportingOverflow(by: twoW)
        let (_, o3) = guRows.multipliedReportingOverflow(by: hidden)
        let (_, o4) = tokenCount.multipliedReportingOverflow(by: hidden)
        let (_, o5) = tokenCount.multipliedReportingOverflow(by: topK)
        let (dSum, o6) = hidden.addingReportingOverflow(CaleBucketedRaggedMetalMSL.blockHidden - 1)
        guard !o1, !o2, !o3, !o4, !o5, !o6 else { return nil }
        let dBlocks = dSum / CaleBucketedRaggedMetalMSL.blockHidden
        return (dBlocks > 0 && dBlocks <= limit) ? dBlocks : nil
    }

    static func resolveBucketPlan(
        x: MLXArray,
        bucket: CaleRaggedBucketWeights,
        routing: CaleRaggedRouting,
        outDType: DType,
        oneShotMaxTokens: Int
    ) -> DispatchDecision<BucketPlan> {
        guard Device.defaultDevice() == .gpu else { return .fallback("cpu_device") }
        if let err = validateDTypes(x: x, bucket: bucket, routing: routing, outDType: outDType) {
            return .fallback(err)
        }
        guard x.ndim >= 1, routing.expertIds.ndim >= 1, bucket.active.ndim == 2, bucket.remap.ndim == 1 else {
            return .fallback("invalid_geometry")
        }
        let leading = Array(x.shape.dropLast())
        guard Array(routing.expertIds.shape.dropLast()) == leading,
              routing.routingWeights.shape == routing.expertIds.shape
        else { return .fallback("invalid_geometry") }
        let tokenCount = leading.reduce(1, *)
        let cap = min(oneShotMaxTokens, maxOneShotTokens)
        guard cap > 0, tokenCount > 0, tokenCount <= cap else {
            return .fallback("token_count_exceeds_one_shot_max")
        }
        return finalizeBucketGeometry(
            x: x, bucket: bucket, routing: routing,
            leading: leading, tokenCount: tokenCount, outDType: outDType
        )
    }

    static func finalizeBucketGeometry(
        x: MLXArray,
        bucket: CaleRaggedBucketWeights,
        routing: CaleRaggedRouting,
        leading: [Int],
        tokenCount: Int,
        outDType: DType
    ) -> DispatchDecision<BucketPlan> {
        let (hidden, topK) = (x.dim(-1), routing.expertIds.dim(-1))
        let (eBucket, width, numExperts) = (bucket.active.dim(0), bucket.active.dim(1), bucket.remap.dim(0))
        guard hidden > 0, topK > 0, eBucket > 0, width > 0, numExperts > 0 else {
            return .fallback("invalid_geometry")
        }
        let expectedDn = bucket.downTranspose ? [eBucket, hidden, width] : [eBucket, width, hidden]
        guard bucket.guWeight.shape == [eBucket, 2 * width, hidden],
              bucket.dnWeight.shape == expectedDn,
              let dBlocks = validateOverflow(
                tokenCount: tokenCount, topK: topK, hidden: hidden,
                eBucket: eBucket, width: width, numExperts: numExperts
              )
        else { return .fallback("invalid_geometry") }
        return .eligible(BucketPlan(
            tokenCount: tokenCount, topK: topK, hiddenSize: hidden, bucketExperts: eBucket,
            bucketWidth: width, numExperts: numExperts, dBlocks: dBlocks,
            downTranspose: bucket.downTranspose, leading: leading, outputDType: outDType
        ))
    }
}

private extension CaleBucketedRaggedMetalKernel {
    static func resolveModulePlan(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray
    ) -> DispatchDecision<ModulePlan> {
        guard Device.defaultDevice() == .gpu else { return .fallback("cpu_device") }
        guard !module.training else { return .fallback("training_mode") }
        guard x.ndim >= 1, x.dim(-1) == module.hiddenSize, topkIndices.ndim >= 1,
              module.expertBucketIndex.shape == [module.numExperts],
              module.expertRemap.shape == [module.numExperts]
        else { return .fallback("invalid_geometry") }
        let leading = Array(x.shape.dropLast())
        guard Array(topkIndices.shape.dropLast()) == leading, topkWeights.shape == topkIndices.shape else {
            return .fallback("invalid_geometry")
        }
        let tokenCount = leading.reduce(1, *)
        let cap = min(module.oneShotMaxTokens, maxOneShotTokens)
        guard cap > 0, tokenCount > 0, tokenCount <= cap else {
            return .fallback("token_count_exceeds_one_shot_max")
        }
        guard supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(topkWeights.dtype),
              module.bias.map({ $0.shape == [module.hiddenSize] && supportedDTypes.contains($0.dtype) }) ?? true
        else { return .fallback("unsupported_dtype") }
        guard BucketedRaggedPlan.supportedIntegerDTypes.contains(topkIndices.dtype),
              BucketedRaggedPlan.supportedIntegerDTypes.contains(module.expertBucketIndex.dtype),
              BucketedRaggedPlan.supportedIntegerDTypes.contains(module.expertRemap.dtype)
        else { return .fallback("unsupported_routing_dtype") }
        return buildModuleBucketPlans(
            module: module, x: x, topkIndices: topkIndices, leading: leading, tokenCount: tokenCount
        )
    }

    static func buildModuleBucketPlans(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        leading: [Int],
        tokenCount: Int
    ) -> DispatchDecision<ModulePlan> {
        let topK = topkIndices.dim(-1)
        var plans: [(index: Int, plan: BucketPlan)] = []
        plans.reserveCapacity(module.buckets.count)
        for (idx, bucket) in module.buckets.enumerated() where bucket.bucketExperts > 0 {
            guard !bucket.isQuantized else { return .fallback("quantized_bucket_unsupported") }
            guard supportedDTypes.contains(bucket.gateUpWeight.dtype),
                  supportedDTypes.contains(bucket.downWeight.dtype)
            else { return .fallback("unsupported_dtype") }
            let expectedDn = bucket.downTranspose
                ? [bucket.bucketExperts, module.hiddenSize, bucket.bucketWidth]
                : [bucket.bucketExperts, bucket.bucketWidth, module.hiddenSize]
            guard bucket.gateUpWeight.shape == [bucket.bucketExperts, 2 * bucket.bucketWidth, module.hiddenSize],
                  bucket.downWeight.shape == expectedDn,
                  bucket.activeMask.shape == [bucket.bucketExperts, bucket.bucketWidth],
                  let dBlocks = validateOverflow(
                    tokenCount: tokenCount, topK: topK, hidden: module.hiddenSize,
                    eBucket: bucket.bucketExperts, width: bucket.bucketWidth, numExperts: module.numExperts
                  )
            else { return .fallback("invalid_geometry") }
            plans.append((idx, BucketPlan(
                tokenCount: tokenCount, topK: topK, hiddenSize: module.hiddenSize,
                bucketExperts: bucket.bucketExperts, bucketWidth: bucket.bucketWidth,
                numExperts: module.numExperts, dBlocks: dBlocks,
                downTranspose: bucket.downTranspose, leading: leading, outputDType: .float32
            )))
        }
        return .eligible(ModulePlan(
            tokenCount: tokenCount, topK: topK, hiddenSize: module.hiddenSize,
            numExperts: module.numExperts, leading: leading, origDType: x.dtype, bucketPlans: plans
        ))
    }

    static func dispatchSingleBucket(
        xFlat: MLXArray,
        bucket: CaleRaggedBucketWeights,
        safeExpertIds: MLXArray,
        rwFlat: MLXArray,
        plan: BucketPlan
    ) -> MLXArray {
        let activeU8 = bucket.active.dtype == .uint8 ? bucket.active : bucket.active.asType(.bool).asType(.uint8)
        let out2D = CaleBucketedRaggedMetalMSL.oneShotDecodeKernel(
            [xFlat, bucket.guWeight, bucket.dnWeight, bucket.remap, activeU8, safeExpertIds, rwFlat, plan.dims],
            template: [("T", plan.outputDType)],
            grid: (CaleBucketedRaggedMetalMSL.threadsPerGroup, plan.dBlocks, plan.tokenCount),
            threadGroup: (CaleBucketedRaggedMetalMSL.threadsPerGroup, 1, 1),
            outputShapes: [[plan.tokenCount, plan.hiddenSize]],
            outputDTypes: [plan.outputDType]
        )[0]
        CaleBucketedRaggedKernelTelemetry.recordNativeHit()
        return out2D
    }

    static func executeModuleMetal(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray,
        plan: ModulePlan
    ) -> MLXArray {
        let xFlat = x.reshaped(plan.tokenCount, plan.hiddenSize)
        let rwFlat = topkWeights.reshaped(plan.tokenCount, plan.topK)
        let (safeIds, _) = BucketedRaggedPlan.validateAndNarrowIndices(
            topkIndices.reshaped(plan.tokenCount, plan.topK), upperBound: plan.numExperts, label: "topkIndices"
        )
        let (normBucket, bucketOK) = BucketedRaggedPlan.validateAndNarrowIndices(
            module.expertBucketIndex, upperBound: module.buckets.count, label: "expertBucketIndex"
        )
        var acc = MLXArray.zeros([plan.tokenCount, plan.hiddenSize], dtype: .float32)
        for item in plan.bucketPlans {
            let bucket = module.buckets[item.index]
            let (normLocal, localOK) = BucketedRaggedPlan.validateAndNarrowIndices(
                module.expertRemap, upperBound: bucket.bucketExperts, label: "expertRemap"
            )
            let inBucket = bucketOK .&& localOK .&& (normBucket .== Int32(item.index))
            let bucketRemap = MLX.where(inBucket, normLocal, MLXArray(Int32(-1)))
            let weights = CaleRaggedBucketWeights(
                guWeight: bucket.gateUpWeight, dnWeight: bucket.downWeight,
                remap: bucketRemap, active: bucket.activeMask, downTranspose: bucket.downTranspose
            )
            acc = acc + dispatchSingleBucket(
                xFlat: xFlat, bucket: weights, safeExpertIds: safeIds, rwFlat: rwFlat, plan: item.plan
            )
        }
        return finalizeModuleOutput(acc, bias: module.bias, leading: plan.leading, dtype: plan.origDType)
    }
}

private extension CaleBucketedRaggedMetalKernel {
    static func stockModuleFallback(
        module: BucketedRaggedSwitchGLU,
        x: MLXArray,
        topkIndices: MLXArray,
        topkWeights: MLXArray
    ) -> MLXArray {
        BucketedRaggedSwitchGLU.withTelemetryRegistry(NativeKernelStatusRegistry()) {
            module(x, topkIndices: topkIndices, topkWeights: topkWeights)
        }
    }

    static func emptyBucketResultIfNoOp(
        x: MLXArray, bucket: CaleRaggedBucketWeights, routing: CaleRaggedRouting, outDType: DType
    ) -> MLXArray? {
        guard x.ndim >= 1, routing.expertIds.ndim >= 1 else { return nil }
        let leading = Array(x.shape.dropLast())
        guard Array(routing.expertIds.shape.dropLast()) == leading,
              routing.routingWeights.shape == routing.expertIds.shape
        else { return nil }
        let (tokenCount, topK) = (leading.reduce(1, *), routing.expertIds.dim(-1))
        let isEmptyBucket = bucket.active.ndim == 2 && (bucket.active.dim(0) == 0 || bucket.active.dim(1) == 0)
        let isEmptyRemap = bucket.remap.ndim == 1 && bucket.remap.dim(0) == 0
        guard tokenCount == 0 || topK == 0 || isEmptyBucket || isEmptyRemap else { return nil }
        return MLXArray.zeros(leading + [x.dim(-1)], dtype: outDType)
    }

    static func emptyModuleResultIfNoOp(
        module: BucketedRaggedSwitchGLU, x: MLXArray, topkIndices: MLXArray, topkWeights: MLXArray
    ) -> MLXArray? {
        guard x.ndim >= 1, x.dim(-1) == module.hiddenSize, topkIndices.ndim >= 1 else { return nil }
        let leading = Array(x.shape.dropLast())
        guard Array(topkIndices.shape.dropLast()) == leading, topkWeights.shape == topkIndices.shape else { return nil }
        let tokenCount = leading.reduce(1, *)
        if tokenCount == 0 { return MLXArray.zeros(leading + [module.hiddenSize], dtype: x.dtype) }
        let hasActiveBucket = module.buckets.contains { $0.bucketExperts > 0 }
        guard topkIndices.dim(-1) == 0 || !hasActiveBucket || module.numExperts == 0 else { return nil }
        return finalizeModuleOutput(
            MLXArray.zeros([tokenCount, module.hiddenSize], dtype: .float32),
            bias: module.bias, leading: leading, dtype: x.dtype
        )
    }

    static func finalizeModuleOutput(
        _ acc: MLXArray, bias: MLXArray?, leading: [Int], dtype: DType
    ) -> MLXArray {
        let withBias = bias.map { acc + $0.asType(.float32) } ?? acc
        return narrowToDType(withBias.reshaped(leading + [acc.dim(-1)]), dtype: dtype)
    }

    static func narrowToDType(_ value: MLXArray, dtype: DType) -> MLXArray {
        guard dtype == .float16 else { return value.asType(dtype) }
        let clamped = clip(value, min: Float(-65504.0), max: Float(65504.0))
        return MLX.where(isNaN(value), value, clamped).asType(.float16)
    }
}
