import BasaltCore
import Foundation
import MLX
import Synchronization

public struct DFlash2DraftKernelTelemetry: Sendable, Equatable {
    public var dynamicConvHits: UInt64 = 0
    public var proposalQKVHits: UInt64 = 0
    public var ringCommitHits: UInt64 = 0
    public var fallbackHits: UInt64 = 0

    public var totalMetalHits: UInt64 {
        dynamicConvHits &+ proposalQKVHits &+ ringCommitHits
    }

    public init() {}
}

public struct DFlash2ProposalQKVConfig: Sendable, Equatable {
    public let numQHeads: Int
    public let numKVHeads: Int
    public let headDim: Int
    public let rmsNormEps: Float

    public init(
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        rmsNormEps: Float = 1e-6
    ) {
        self.numQHeads = numQHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.rmsNormEps = rmsNormEps
    }

    fileprivate var dimensions: (heads: Int, columns: Int)? {
        let (twoKV, kvOverflow) = numKVHeads.multipliedReportingOverflow(by: 2)
        let (heads, headOverflow) = numQHeads.addingReportingOverflow(twoKV)
        let (columns, columnOverflow) = heads.multipliedReportingOverflow(by: headDim)
        guard !kvOverflow, !headOverflow, !columnOverflow else { return nil }
        return (heads, columns)
    }
}

public struct DFlash2RingKVState {
    public let keys: MLXArray
    public let values: MLXArray

    public init(keys: MLXArray, values: MLXArray) {
        self.keys = keys
        self.values = values
    }
}

public struct DFlash2RingCommitConfig: Sendable, Equatable {
    public let startPosition: Int
    public let validRows: Int
    public let rmsNormEps: Float

    public init(
        startPosition: Int,
        validRows: Int,
        rmsNormEps: Float = 1e-6
    ) {
        self.startPosition = startPosition
        self.validRows = validRows
        self.rmsNormEps = rmsNormEps
    }
}

public enum DFlash2MetalDraftKernels {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    static let telemetryCategory = "dflash2_draft"
    static let dynamicConvKernelName = "df2_draft_dynamic_conv2tap"
    static let proposalQKVKernelName = "df2_draft_proposal_qkv_norm_rope"
    static let ringCommitKernelName = "df2_draft_commit_ring_context_kv"

    private final class TelemetryBox: Sendable {
        let mutex = Synchronization::Mutex<DFlash2DraftKernelTelemetry>(DFlash2DraftKernelTelemetry())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?

    public static func telemetrySnapshot() -> DFlash2DraftKernelTelemetry {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 }
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: DFlash2DraftKernelTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: DFlash2DraftKernelTelemetry) {
        let local = TelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    static func recordHit(_ name: String, _ update: (inout DFlash2DraftKernelTelemetry) -> Void) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { update(&$0) }
        box.registry.recordKernelHit(name, category: telemetryCategory, uses64BitOffsets: true)
    }

    static func recordFallback(_ name: String, reason: String) {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { $0.fallbackHits &+= 1 }
        box.registry.recordKernelFallback(name, category: telemetryCategory, reason: reason)
    }
}

extension DFlash2MetalDraftKernels {
    public static func dynamicConv2Tap(
        input: MLXArray,
        dynamicWeights: MLXArray,
        baseWeights: MLXArray,
        residual: MLXArray? = nil,
        groupSize: Int,
        isFinishStage: Bool
    ) -> MLXArray {
        let validated = validateConv(
            input: input, dynamicWeights: dynamicWeights, baseWeights: baseWeights,
            residual: residual, groupSize: groupSize, isFinishStage: isFinishStage
        )
        guard let layout = validated.layout else {
            recordFallback(dynamicConvKernelName, reason: validated.reason)
            return referenceDynamicConv2Tap(
                input: input, dynamicWeights: dynamicWeights, baseWeights: baseWeights,
                residual: residual, groupSize: groupSize, isFinishStage: isFinishStage
            )
        }
        let residArg = (layout.useResidual ? residual : nil) ?? MLXArray.zeros([8], dtype: input.dtype)
        let meta = MLXArray([
            UInt32(layout.rows), UInt32(layout.hidden), UInt32(layout.groupSize), UInt32(layout.groups),
            UInt32(layout.stage), UInt32(layout.baseHasStages ? 1 : 0), UInt32(layout.useResidual ? 1 : 0), 0,
        ])
        let gridX = ((layout.hidden + 255) / 256) * 256
        let out = dynamicConv2TapKernel(
            [input, dynamicWeights, baseWeights, residArg, meta],
            template: [("T", input.dtype)],
            grid: (gridX, layout.rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[layout.rows, layout.hidden]],
            outputDTypes: [input.dtype]
        )[0]
        recordHit(dynamicConvKernelName) { $0.dynamicConvHits &+= 1 }
        return out
    }

    public static func proposalQKVNormRoPE(
        qkv: MLXArray,
        qNorm: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        config: DFlash2ProposalQKVConfig
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let validated = validateProposalQKV(
            qkv: qkv, qNorm: qNorm, kNorm: kNorm, ropeCos: ropeCos, ropeSin: ropeSin, config: config
        )
        guard let layout = validated.layout else {
            recordFallback(proposalQKVKernelName, reason: validated.reason)
            return referenceProposalQKVNormRoPE(
                qkv: qkv, qNorm: qNorm, kNorm: kNorm, ropeCos: ropeCos, ropeSin: ropeSin, config: config
            )
        }
        let meta = MLXArray([
            UInt32(layout.rows), UInt32(layout.numQHeads), UInt32(layout.numKVHeads), UInt32(layout.headDim),
            UInt32(layout.ropeStride), config.rmsNormEps.bitPattern, 0, 0,
        ])
        let totalHeads = layout.numQHeads + 2 * layout.numKVHeads
        let outs = proposalQKVNormRoPEKernel(
            [qkv, qNorm, kNorm, ropeCos, ropeSin, meta],
            template: [("T", qkv.dtype)],
            grid: (128, layout.rows, totalHeads),
            threadGroup: (128, 1, 1),
            outputShapes: [
                [layout.numQHeads, layout.rows, layout.headDim],
                [layout.numKVHeads, layout.rows, layout.headDim],
                [layout.numKVHeads, layout.rows, layout.headDim],
            ],
            outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype]
        )
        recordHit(proposalQKVKernelName) { $0.proposalQKVHits &+= 1 }
        return (outs[0], outs[1], outs[2])
    }

    public static func commitRingContextKV(
        contextKV: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        ring: DFlash2RingKVState,
        config: DFlash2RingCommitConfig
    ) -> (keys: MLXArray, values: MLXArray) {
        if config.validRows == 0,
           ring.keys.ndim == 3,
           ring.keys.shape == ring.values.shape,
           config.startPosition >= 0
        {
            return (ring.keys, ring.values)
        }
        let validated = validateRingCommit(
            contextKV: contextKV, kNorm: kNorm, ropeCos: ropeCos, ropeSin: ropeSin, ring: ring, config: config
        )
        guard let layout = validated.layout else {
            recordFallback(ringCommitKernelName, reason: validated.reason)
            return referenceCommitRingContextKV(
                contextKV: contextKV, kNorm: kNorm, ropeCos: ropeCos, ropeSin: ropeSin, ring: ring, config: config
            )
        }
        let meta = MLXArray([
            UInt32(layout.ringCapacity), UInt32(layout.numKVHeads), UInt32(layout.headDim), UInt32(layout.startSlot),
            UInt32(layout.validRows), UInt32(layout.ropeStride), config.rmsNormEps.bitPattern, 0,
        ])
        let outs = commitRingContextKVKernel(
            [contextKV, kNorm, ropeCos, ropeSin, ring.keys, ring.values, meta],
            template: [("T", ring.keys.dtype)],
            grid: (128, layout.ringCapacity, layout.numKVHeads),
            threadGroup: (128, 1, 1),
            outputShapes: [ring.keys.shape, ring.values.shape],
            outputDTypes: [ring.keys.dtype, ring.values.dtype]
        )
        recordHit(ringCommitKernelName) { $0.ringCommitHits &+= 1 }
        return (outs[0], outs[1])
    }
}

private extension DFlash2MetalDraftKernels {
    struct ConvLayout {
        let rows: Int
        let hidden: Int
        let groupSize: Int
        let groups: Int
        let stage: Int
        let baseHasStages: Bool
        let useResidual: Bool
    }

    struct ProposalQKVLayout {
        let rows: Int
        let numQHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let ropeStride: Int
    }

    struct RingCommitLayout {
        let ringCapacity: Int
        let numKVHeads: Int
        let headDim: Int
        let startSlot: Int
        let validRows: Int
        let ropeStride: Int
    }

    static func fitsU32(_ values: [Int]) -> Bool {
        values.allSatisfy { $0 >= 0 && $0 <= Int(UInt32.max) }
    }

    static func allSupportedDTypes(_ arrays: [MLXArray]) -> Bool {
        arrays.allSatisfy { supportedDTypes.contains($0.dtype) }
    }

    static func validatedRoPEStride(
        cos: MLXArray, sin: MLXArray, minRows: Int, headDim: Int
    ) -> Int? {
        guard cos.ndim == 2, sin.ndim == 2, cos.shape == sin.shape else { return nil }
        guard cos.dim(0) >= minRows else { return nil }
        let stride = cos.dim(1)
        let halfDim = headDim / 2
        return (stride == halfDim || stride == headDim) ? stride : nil
    }

    static func validateConv(
        input: MLXArray,
        dynamicWeights: MLXArray,
        baseWeights: MLXArray,
        residual: MLXArray?,
        groupSize: Int,
        isFinishStage: Bool
    ) -> (layout: ConvLayout?, reason: String) {
        guard Device.defaultDevice() == .gpu else { return (nil, "cpu_device") }
        guard input.ndim == 2, groupSize > 0 else { return (nil, "invalid_input_rank") }
        let (rows, hidden) = (input.dim(0), input.dim(1))
        guard rows > 0, hidden > 0, hidden.isMultiple(of: groupSize) else { return (nil, "invalid_conv_dims") }
        let groups = hidden / groupSize
        let validDyn = dynamicWeights.shape == [rows, 2, 2, groups] || dynamicWeights.shape == [rows, 4 * groups]
        let baseHasStages = baseWeights.shape == [2, 2, hidden]
        let validBase = baseHasStages || baseWeights.shape == [2, hidden]
        guard validDyn, validBase else { return (nil, "invalid_weight_shape") }
        let useResidual = isFinishStage && residual != nil
        if useResidual, let res = residual {
            guard res.shape == [rows, hidden], supportedDTypes.contains(res.dtype) else {
                return (nil, "invalid_residual")
            }
        }
        guard allSupportedDTypes([input, dynamicWeights, baseWeights]) else { return (nil, "unsupported_dtype") }
        let (_, totalOverflow) = UInt64(rows).multipliedReportingOverflow(by: UInt64(hidden))
        guard !totalOverflow, fitsU32([rows, hidden, groupSize, groups]), hidden <= Int(Int32.max) - 256 else {
            return (nil, "dim_overflow")
        }
        return (
            ConvLayout(
                rows: rows,
                hidden: hidden,
                groupSize: groupSize,
                groups: groups,
                stage: isFinishStage ? 1 : 0,
                baseHasStages: baseHasStages,
                useResidual: useResidual
            ),
            ""
        )
    }
}

private extension DFlash2MetalDraftKernels {
    static func validateProposalQKV(
        qkv: MLXArray,
        qNorm: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        config: DFlash2ProposalQKVConfig
    ) -> (layout: ProposalQKVLayout?, reason: String) {
        guard Device.defaultDevice() == .gpu else { return (nil, "cpu_device") }
        guard qkv.ndim == 2, config.numQHeads > 0, config.numKVHeads > 0 else { return (nil, "invalid_heads") }
        guard config.headDim >= 2, config.headDim.isMultiple(of: 2) else { return (nil, "invalid_head_dim") }
        guard config.rmsNormEps.isFinite, config.rmsNormEps >= 0 else { return (nil, "invalid_eps") }
        let rows = qkv.dim(0)
        guard rows > 0, let (totalHeads, expectedCols) = config.dimensions, qkv.dim(1) == expectedCols else {
            return (nil, "invalid_qkv_shape")
        }
        guard qNorm.shape == [config.headDim], kNorm.shape == [config.headDim] else { return (nil, "invalid_norm_shape") }
        guard let ropeStride = validatedRoPEStride(
            cos: ropeCos, sin: ropeSin, minRows: rows, headDim: config.headDim
        ) else { return (nil, "invalid_rope_shape") }
        guard allSupportedDTypes([qkv, qNorm, kNorm, ropeCos, ropeSin]) else { return (nil, "unsupported_dtype") }
        let (_, elemOv) = UInt64(rows).multipliedReportingOverflow(by: UInt64(expectedCols))
        guard !elemOv, fitsU32([rows, config.numQHeads, config.numKVHeads, config.headDim, ropeStride]),
              totalHeads <= Int(Int32.max)
        else { return (nil, "dim_overflow") }
        return (
            ProposalQKVLayout(
                rows: rows,
                numQHeads: config.numQHeads,
                numKVHeads: config.numKVHeads,
                headDim: config.headDim,
                ropeStride: ropeStride
            ),
            ""
        )
    }

    static func validateRingCommit(
        contextKV: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        ring: DFlash2RingKVState,
        config: DFlash2RingCommitConfig
    ) -> (layout: RingCommitLayout?, reason: String) {
        guard Device.defaultDevice() == .gpu else { return (nil, "cpu_device") }
        guard ring.keys.ndim == 3, ring.keys.shape == ring.values.shape else { return (nil, "invalid_ring_shape") }
        guard ring.keys.dtype == ring.values.dtype else { return (nil, "ring_dtype_mismatch") }
        let (ringCap, numKV, headDim) = (ring.keys.dim(0), ring.keys.dim(1), ring.keys.dim(2))
        guard ringCap > 0, numKV > 0, headDim >= 2, headDim.isMultiple(of: 2) else { return (nil, "invalid_ring_dims") }
        guard config.startPosition >= 0, config.validRows > 0, config.rmsNormEps.isFinite, config.rmsNormEps >= 0 else {
            return (nil, "invalid_commit_config")
        }
        let (twoKV, twoOv) = numKV.multipliedReportingOverflow(by: 2)
        let (kvCols, colOv) = twoKV.multipliedReportingOverflow(by: headDim)
        guard !twoOv, !colOv, contextKV.ndim == 2, contextKV.dim(0) >= config.validRows, contextKV.dim(1) == kvCols else {
            return (nil, "invalid_context_shape")
        }
        guard kNorm.shape == [headDim] else { return (nil, "invalid_norm_shape") }
        guard let ropeStride = validatedRoPEStride(
            cos: ropeCos, sin: ropeSin, minRows: config.validRows, headDim: headDim
        ) else { return (nil, "invalid_rope_shape") }
        guard allSupportedDTypes([contextKV, kNorm, ropeCos, ropeSin, ring.keys, ring.values]) else {
            return (nil, "unsupported_dtype")
        }
        let (headElems, headOv) = UInt64(numKV).multipliedReportingOverflow(by: UInt64(headDim))
        let (_, ringOv) = UInt64(ringCap).multipliedReportingOverflow(by: headElems)
        guard !headOv, !ringOv, fitsU32([ringCap, numKV, headDim, config.validRows, ropeStride]),
              ringCap <= Int(Int32.max), numKV <= Int(Int32.max)
        else { return (nil, "dim_overflow") }
        return (
            RingCommitLayout(
                ringCapacity: ringCap,
                numKVHeads: numKV,
                headDim: headDim,
                startSlot: config.startPosition % ringCap,
                validRows: config.validRows,
                ropeStride: ropeStride
            ),
            ""
        )
    }
}

private extension DFlash2MetalDraftKernels {
    static func narrowReference(_ value: MLXArray, to dtype: DType) -> MLXArray {
        if dtype == .float16 {
            return clip(value, min: Float(-65504.0), max: Float(65504.0)).asType(.float16)
        }
        return value.asType(dtype)
    }

    static func rmsNormF32(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let f = x.asType(.float32)
        let denom = mean(f * f, axis: -1, keepDims: true) + eps
        let inv = MLX.where(denom .> 0, rsqrt(maximum(denom, MLXArray(Float(1e-38)))), MLXArray(Float(0)))
        return f * inv * weight.asType(.float32)
    }

    static func applySplitHalfRoPEF32(
        _ x: MLXArray,
        cosVals: MLXArray,
        sinVals: MLXArray
    ) -> MLXArray {
        let halfDim = x.dim(-1) / 2
        let x0 = x[.ellipsis, 0 ..< halfDim]
        let x1 = x[.ellipsis, halfDim ..< (2 * halfDim)]
        let r0 = x0 * cosVals - x1 * sinVals
        let r1 = x0 * sinVals + x1 * cosVals
        return concatenated([r0, r1], axis: -1)
    }

    static func referenceDynamicConv2Tap(
        input: MLXArray,
        dynamicWeights: MLXArray,
        baseWeights: MLXArray,
        residual: MLXArray?,
        groupSize: Int,
        isFinishStage: Bool
    ) -> MLXArray {
        guard input.ndim == 2, input.dim(0) > 0, input.dim(1) > 0, groupSize > 0 else { return input }
        let (rows, hidden) = (input.dim(0), input.dim(1))
        guard hidden.isMultiple(of: groupSize) else { return input }
        let groups = hidden / groupSize
        let (count, overflow) = (4 * groups).multipliedReportingOverflow(by: rows)
        guard !overflow, dynamicWeights.size == count,
              baseWeights.shape == [2, 2, hidden] || baseWeights.shape == [2, hidden]
        else { return input }
        let stage = isFinishStage ? 1 : 0
        let baseStage = (baseWeights.ndim == 3 ? baseWeights[stage] : baseWeights).asType(.float32)
        let dynStage = dynamicWeights.reshaped(rows, 2, 2, groups)[0..., stage, 0..., 0...]
            .reshaped(rows, 2, groups, 1)
        let dynExpanded = MLX.broadcast(dynStage, to: [rows, 2, groups, groupSize])
            .reshaped(rows, 2, hidden)
            .asType(.float32)
        let kernel = baseStage.reshaped(1, 2, hidden) + dynExpanded
        let xF32 = input.asType(.float32)
        var acc = xF32 * kernel[0..., 0, 0...]
        if rows > 1 {
            let shifted = concatenated([
                MLXArray.zeros([1, hidden], dtype: .float32),
                xF32[..<(rows - 1), 0...],
            ], axis: 0)
            acc = acc + shifted * kernel[0..., 1, 0...]
        }
        if isFinishStage, let residual, residual.shape == [rows, hidden] {
            acc = acc + residual.asType(.float32)
        }
        return narrowReference(acc, to: input.dtype)
    }
}

private extension DFlash2MetalDraftKernels {
    static func referenceProposalQKVNormRoPE(
        qkv: MLXArray,
        qNorm: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        config: DFlash2ProposalQKVConfig
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let (hq, hkv, headDim) = (config.numQHeads, config.numKVHeads, config.headDim)
        let rows = qkv.ndim == 2 ? qkv.dim(0) : 0
        guard rows > 0, hq > 0, hkv > 0, headDim >= 2, headDim.isMultiple(of: 2),
              config.rmsNormEps.isFinite, config.rmsNormEps >= 0,
              config.dimensions?.columns == qkv.dim(1)
        else {
            let empty = MLXArray.zeros([0, 0, 0], dtype: qkv.dtype)
            return (empty, empty, empty)
        }
        guard qNorm.shape == [headDim], kNorm.shape == [headDim],
              validatedRoPEStride(cos: ropeCos, sin: ropeSin, minRows: rows, headDim: headDim) != nil
        else {
            return (
                MLXArray.zeros([hq, rows, headDim], dtype: qkv.dtype),
                MLXArray.zeros([hkv, rows, headDim], dtype: qkv.dtype),
                MLXArray.zeros([hkv, rows, headDim], dtype: qkv.dtype)
            )
        }
        let halfDim = headDim / 2
        let qEnd = hq * headDim
        let kEnd = qEnd + hkv * headDim
        let rawQ = qkv[0..., 0 ..< qEnd].reshaped(rows, hq, headDim)
        let rawK = qkv[0..., qEnd ..< kEnd].reshaped(rows, hkv, headDim)
        let rawV = qkv[0..., kEnd...].reshaped(rows, hkv, headDim)
        let cosSlice = ropeCos[0 ..< rows, 0 ..< halfDim].asType(.float32).reshaped(rows, 1, halfDim)
        let sinSlice = ropeSin[0 ..< rows, 0 ..< halfDim].asType(.float32).reshaped(rows, 1, halfDim)
        let normQ = rmsNormF32(rawQ, weight: qNorm.reshaped(1, 1, headDim), eps: config.rmsNormEps)
        let normK = rmsNormF32(rawK, weight: kNorm.reshaped(1, 1, headDim), eps: config.rmsNormEps)
        let outQ = narrowReference(applySplitHalfRoPEF32(normQ, cosVals: cosSlice, sinVals: sinSlice), to: qkv.dtype)
            .transposed(1, 0, 2)
        let outK = narrowReference(applySplitHalfRoPEF32(normK, cosVals: cosSlice, sinVals: sinSlice), to: qkv.dtype)
            .transposed(1, 0, 2)
        return (outQ, outK, rawV.transposed(1, 0, 2).asType(qkv.dtype))
    }

    static func referenceCommitRingContextKV(
        contextKV: MLXArray,
        kNorm: MLXArray,
        ropeCos: MLXArray,
        ropeSin: MLXArray,
        ring: DFlash2RingKVState,
        config: DFlash2RingCommitConfig
    ) -> (keys: MLXArray, values: MLXArray) {
        guard config.validRows > 0, ring.keys.ndim == 3, ring.keys.shape == ring.values.shape,
              ring.keys.dim(0) > 0, config.startPosition >= 0,
              config.rmsNormEps.isFinite, config.rmsNormEps >= 0
        else { return (ring.keys, ring.values) }
        let (ringCap, numKV, headDim) = (ring.keys.dim(0), ring.keys.dim(1), ring.keys.dim(2))
        guard numKV > 0, headDim >= 2, headDim.isMultiple(of: 2),
              contextKV.ndim == 2, contextKV.dim(0) >= config.validRows, contextKV.dim(1) == 2 * numKV * headDim,
              kNorm.shape == [headDim],
              validatedRoPEStride(cos: ropeCos, sin: ropeSin, minRows: config.validRows, headDim: headDim) != nil
        else { return (ring.keys, ring.values) }
        let halfDim = headDim / 2
        let effectiveCount = min(config.validRows, ringCap)
        let rowStart = config.validRows - effectiveCount
        let slice = contextKV[rowStart ..< config.validRows, 0...]
        let kWidth = numKV * headDim
        let rawK = slice[0..., 0 ..< kWidth].reshaped(effectiveCount, numKV, headDim)
        let rawV = slice[0..., kWidth...].reshaped(effectiveCount, numKV, headDim)
        let cosSlice = ropeCos[rowStart ..< config.validRows, 0 ..< halfDim].asType(.float32)
            .reshaped(effectiveCount, 1, halfDim)
        let sinSlice = ropeSin[rowStart ..< config.validRows, 0 ..< halfDim].asType(.float32)
            .reshaped(effectiveCount, 1, halfDim)
        let normK = rmsNormF32(rawK, weight: kNorm.reshaped(1, 1, headDim), eps: config.rmsNormEps)
        let finalK = narrowReference(applySplitHalfRoPEF32(normK, cosVals: cosSlice, sinVals: sinSlice), to: ring.keys.dtype)
        let finalV = narrowReference(rawV.asType(.float32), to: ring.values.dtype)
        let startSlot = (config.startPosition % ringCap + rowStart) % ringCap
        let outKeys = scatterCircularSlice(existing: ring.keys, updates: finalK, startSlot: startSlot)
        let outValues = scatterCircularSlice(existing: ring.values, updates: finalV, startSlot: startSlot)
        return (outKeys, outValues)
    }

    static func scatterCircularSlice(existing: MLXArray, updates: MLXArray, startSlot: Int) -> MLXArray {
        let ringCap = existing.dim(0)
        let count = updates.dim(0)
        let tailLen = min(count, ringCap - startSlot)
        let wrapLen = count - tailLen
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(4)
        if wrapLen > 0 {
            pieces.append(updates[tailLen ..< count])
        }
        if wrapLen < startSlot {
            pieces.append(existing[wrapLen ..< startSlot])
        }
        pieces.append(updates[0 ..< tailLen])
        if startSlot + tailLen < ringCap {
            pieces.append(existing[(startSlot + tailLen) ..< ringCap])
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
    }
}
