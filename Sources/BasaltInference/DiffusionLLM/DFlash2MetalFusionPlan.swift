import BasaltCore
import Foundation
import MLX

public struct DFlash2DispatchGrid: Sendable, Codable, Equatable {
    public let gridX: Int
    public let gridY: Int
    public let gridZ: Int
    public let tgX: Int
    public let tgY: Int
    public let tgZ: Int

    public init(gridX: Int, gridY: Int, gridZ: Int, tgX: Int, tgY: Int, tgZ: Int) {
        self.gridX = gridX; self.gridY = gridY; self.gridZ = gridZ
        self.tgX = tgX; self.tgY = tgY; self.tgZ = tgZ
    }
}

public struct DFlash2AttentionGeometry: Sendable, Codable, Equatable {
    public let qHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let rmsNormEps: Float

    public var gqaGroupRatio: Int { kvHeads > 0 ? (qHeads / kvHeads) : 0 }

    public init(qHeads: Int, kvHeads: Int, headDim: Int, rmsNormEps: Float = 1e-6) {
        self.qHeads = qHeads; self.kvHeads = kvHeads
        self.headDim = headDim; self.rmsNormEps = rmsNormEps
    }
}

public struct DFlash2RingSegment: Sendable, Codable, Equatable {
    public let ringStartSlot: Int
    public let length: Int
    public let logicalStartPosition: Int

    public var isEmpty: Bool { length == 0 }
    public var ringEndSlot: Int { ringStartSlot + length }
    public var logicalEndPosition: Int { logicalStartPosition + length }

    public init(ringStartSlot: Int, length: Int, logicalStartPosition: Int) {
        self.ringStartSlot = ringStartSlot; self.length = length
        self.logicalStartPosition = logicalStartPosition
    }
}

public struct DFlash2RingWindowState: Sendable, Codable, Equatable {
    public let ringCapacity: Int
    public let window: Int
    public let anchorPosition: Int
    public let floorPosition: Int
    public let logicalLowerBound: Int
    public let prefixLength: Int

    public init(
        ringCapacity: Int, window: Int, anchorPosition: Int,
        floorPosition: Int, logicalLowerBound: Int, prefixLength: Int
    ) {
        self.ringCapacity = ringCapacity; self.window = window; self.anchorPosition = anchorPosition
        self.floorPosition = floorPosition; self.logicalLowerBound = logicalLowerBound
        self.prefixLength = prefixLength
    }
}

public struct DFlash2FusedQKVNormRoPEPlan: Sendable, Codable, Equatable {
    public let geometry: DFlash2AttentionGeometry
    public let draftLength: Int
    public let ropeStartPosition: Int
    public let qkvRowStride: UInt64
    public let dispatchGrid: DFlash2DispatchGrid

    public init(
        geometry: DFlash2AttentionGeometry, draftLength: Int,
        ropeStartPosition: Int, qkvRowStride: UInt64, dispatchGrid: DFlash2DispatchGrid
    ) {
        self.geometry = geometry; self.draftLength = draftLength
        self.ropeStartPosition = ropeStartPosition; self.qkvRowStride = qkvRowStride
        self.dispatchGrid = dispatchGrid
    }
}

public struct DFlash2RingSplitKVPlan: Sendable, Codable, Equatable {
    public let geometry: DFlash2AttentionGeometry
    public let ringWindow: DFlash2RingWindowState
    public let draftLength: Int
    public let causalWithinBlock: Bool
    public let firstRingSegment: DFlash2RingSegment
    public let secondRingSegment: DFlash2RingSegment

    public var isWrapped: Bool { secondRingSegment.length > 0 }
    public var totalKeyCount: Int { ringWindow.prefixLength + draftLength }

    public init(
        geometry: DFlash2AttentionGeometry, ringWindow: DFlash2RingWindowState,
        draftLength: Int, causalWithinBlock: Bool,
        firstRingSegment: DFlash2RingSegment, secondRingSegment: DFlash2RingSegment
    ) {
        self.geometry = geometry; self.ringWindow = ringWindow; self.draftLength = draftLength
        self.causalWithinBlock = causalWithinBlock
        self.firstRingSegment = firstRingSegment; self.secondRingSegment = secondRingSegment
    }
}

public struct DFlash2SplitKVDispatchMetrics: Sendable, Codable, Equatable {
    public let qHeadsPerThreadgroup: Int
    public let chunkSize: Int
    public let totalChunks: Int
    public let partGrid: DFlash2DispatchGrid
    public let mergeGrid: DFlash2DispatchGrid
    public let ringByteStride: UInt64

    public init(
        qHeadsPerThreadgroup: Int, chunkSize: Int, totalChunks: Int,
        partGrid: DFlash2DispatchGrid, mergeGrid: DFlash2DispatchGrid, ringByteStride: UInt64
    ) {
        self.qHeadsPerThreadgroup = qHeadsPerThreadgroup; self.chunkSize = chunkSize
        self.totalChunks = totalChunks; self.partGrid = partGrid
        self.mergeGrid = mergeGrid; self.ringByteStride = ringByteStride
    }
}

public struct DFlash2MetalFusionDescriptor: Sendable, Codable, Equatable {
    public let qkvNormRoPE: DFlash2FusedQKVNormRoPEPlan
    public let splitKVAttention: DFlash2RingSplitKVPlan
    public let dispatch: DFlash2SplitKVDispatchMetrics
    public let ringCommitStartSlot: Int
    public let ringCommitWrapsBoundary: Bool

    public init(
        qkvNormRoPE: DFlash2FusedQKVNormRoPEPlan, splitKVAttention: DFlash2RingSplitKVPlan,
        dispatch: DFlash2SplitKVDispatchMetrics, ringCommitStartSlot: Int, ringCommitWrapsBoundary: Bool
    ) {
        self.qkvNormRoPE = qkvNormRoPE; self.splitKVAttention = splitKVAttention
        self.dispatch = dispatch; self.ringCommitStartSlot = ringCommitStartSlot
        self.ringCommitWrapsBoundary = ringCommitWrapsBoundary
    }
}

public struct DFlash2MetalFusionPlanRequest: Sendable, Codable, Equatable {
    public let geometry: DFlash2AttentionGeometry
    public let ringCapacity: Int
    public let window: Int
    public let anchorPosition: Int
    public let draftLength: Int
    public let causalWithinBlock: Bool
    public var floorPosition: Int
    public var elementBytes: Int

    public init(
        geometry: DFlash2AttentionGeometry, ringCapacity: Int, window: Int,
        anchorPosition: Int, draftLength: Int, causalWithinBlock: Bool = false
    ) {
        self.geometry = geometry; self.ringCapacity = ringCapacity; self.window = window
        self.anchorPosition = anchorPosition; self.draftLength = draftLength
        self.causalWithinBlock = causalWithinBlock; self.floorPosition = 0; self.elementBytes = 2
    }

    public init(
        config: DFlash2Config, anchorPosition: Int, floorPosition: Int = 0,
        draftLength: Int? = nil, elementBytes: Int = 2
    ) {
        let headDim = config.headDimOverride ?? (config.hiddenSize / max(1, config.numAttentionHeads))
        self.geometry = DFlash2AttentionGeometry(
            qHeads: config.numAttentionHeads, kvHeads: config.numKeyValueHeads,
            headDim: headDim, rmsNormEps: config.rmsNormEps
        )
        self.ringCapacity = config.ringSize; self.window = config.attentionWindow
        self.anchorPosition = anchorPosition; self.draftLength = draftLength ?? config.blockSize
        self.causalWithinBlock = config.causalWithinBlock; self.floorPosition = floorPosition
        self.elementBytes = elementBytes
    }

    public func with(floorPosition: Int? = nil, elementBytes: Int? = nil) -> DFlash2MetalFusionPlanRequest {
        var copy = self
        if let floorPosition { copy.floorPosition = floorPosition }
        if let elementBytes { copy.elementBytes = elementBytes }
        return copy
    }
}

public enum DFlash2MetalFusionRejectReason: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidGeometry
    case invalidRingWindow
    case invalidPosition
    case invalidDraftLength
    case invalidElementBytes
    case strideOverflow
}

public enum DFlash2MetalFusionDecision: Sendable, Codable, Equatable {
    case ready(DFlash2MetalFusionDescriptor)
    case rejected(DFlash2MetalFusionRejectReason)

    public var descriptor: DFlash2MetalFusionDescriptor? {
        if case .ready(let value) = self { return value }
        return nil
    }

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

public enum DFlash2MetalFusionPlan {
    public static let attentionChunkSize = 64
    public static let qkvThreadgroupSize = 128
    public static let maxHeadDim = 256

    public static func plan(_ request: DFlash2MetalFusionPlanRequest) -> DFlash2MetalFusionDecision {
        if let reason = validate(request) { return .rejected(reason) }
        guard let qkvPlan = buildQKVPlan(request),
              let ringByteStride = computeRingByteStride(request)
        else { return .rejected(.strideOverflow) }

        let windowState = computeRingWindow(request)
        let (firstSeg, secondSeg) = splitRingSegments(windowState)
        let splitPlan = DFlash2RingSplitKVPlan(
            geometry: request.geometry, ringWindow: windowState, draftLength: request.draftLength,
            causalWithinBlock: request.causalWithinBlock, firstRingSegment: firstSeg, secondRingSegment: secondSeg
        )
        guard let metrics = buildDispatchMetrics(splitPlan, ringByteStride: ringByteStride) else {
            return .rejected(.strideOverflow)
        }
        let commitSlot = request.anchorPosition % request.ringCapacity
        return .ready(
            DFlash2MetalFusionDescriptor(
                qkvNormRoPE: qkvPlan, splitKVAttention: splitPlan, dispatch: metrics,
                ringCommitStartSlot: commitSlot,
                ringCommitWrapsBoundary: commitSlot + request.draftLength > request.ringCapacity
            )
        )
    }

    private static func validate(_ request: DFlash2MetalFusionPlanRequest) -> DFlash2MetalFusionRejectReason? {
        let g = request.geometry
        guard g.qHeads > 0, g.kvHeads > 0, g.qHeads.isMultiple(of: g.kvHeads),
              g.headDim >= 2, g.headDim <= maxHeadDim, g.headDim.isMultiple(of: 2),
              g.rmsNormEps.isFinite, g.rmsNormEps >= 0
        else { return .invalidGeometry }
        guard request.ringCapacity >= 2, request.ringCapacity <= DFlashRingKVCache.maxRingSize,
              request.window >= 1, request.window < request.ringCapacity
        else { return .invalidRingWindow }
        guard request.anchorPosition >= 0, request.floorPosition >= 0,
              request.floorPosition <= request.anchorPosition,
              request.anchorPosition <= Int(Int32.max / 2)
        else { return .invalidPosition }
        guard request.draftLength >= 1, request.draftLength <= Int(Int32.max / 2) else { return .invalidDraftLength }
        guard request.elementBytes == 2 || request.elementBytes == 4 else { return .invalidElementBytes }
        return nil
    }

    private static func buildQKVPlan(_ request: DFlash2MetalFusionPlanRequest) -> DFlash2FusedQKVNormRoPEPlan? {
        let g = request.geometry
        let (twoKV, ov1) = g.kvHeads.multipliedReportingOverflow(by: 2)
        let (totalHeads, ov2) = g.qHeads.addingReportingOverflow(twoKV)
        let (rowElems, ov3) = UInt64(totalHeads).multipliedReportingOverflow(by: UInt64(g.headDim))
        let (rowStride, ov4) = rowElems.multipliedReportingOverflow(by: UInt64(request.elementBytes))
        let (_, ov5) = rowStride.multipliedReportingOverflow(by: UInt64(request.draftLength))
        guard !ov1, !ov2, !ov3, !ov4, !ov5, totalHeads <= Int(Int32.max) else { return nil }
        let grid = DFlash2DispatchGrid(
            gridX: qkvThreadgroupSize, gridY: request.draftLength, gridZ: totalHeads,
            tgX: qkvThreadgroupSize, tgY: 1, tgZ: 1
        )
        return DFlash2FusedQKVNormRoPEPlan(
            geometry: g, draftLength: request.draftLength,
            ropeStartPosition: request.anchorPosition, qkvRowStride: rowStride, dispatchGrid: grid
        )
    }

    private static func computeRingByteStride(_ request: DFlash2MetalFusionPlanRequest) -> UInt64? {
        let g = request.geometry
        let (headElems, ov1) = UInt64(g.kvHeads).multipliedReportingOverflow(by: UInt64(g.headDim))
        let (ringElems, ov2) = UInt64(request.ringCapacity).multipliedReportingOverflow(by: headElems)
        let (ringBytes, ov3) = ringElems.multipliedReportingOverflow(by: UInt64(request.elementBytes))
        return (!ov1 && !ov2 && !ov3) ? ringBytes : nil
    }

    private static func computeRingWindow(_ request: DFlash2MetalFusionPlanRequest) -> DFlash2RingWindowState {
        let windowBound = max(0, request.anchorPosition - (request.window - 1))
        let ringBound = max(0, request.anchorPosition - request.ringCapacity)
        let lowerBound = max(max(windowBound, ringBound), request.floorPosition)
        return DFlash2RingWindowState(
            ringCapacity: request.ringCapacity, window: request.window,
            anchorPosition: request.anchorPosition, floorPosition: request.floorPosition,
            logicalLowerBound: lowerBound, prefixLength: max(0, request.anchorPosition - lowerBound)
        )
    }

    private static func splitRingSegments(_ state: DFlash2RingWindowState) -> (DFlash2RingSegment, DFlash2RingSegment) {
        guard state.prefixLength > 0 else {
            let slot = state.anchorPosition % state.ringCapacity
            return (
                DFlash2RingSegment(ringStartSlot: slot, length: 0, logicalStartPosition: state.anchorPosition),
                DFlash2RingSegment(ringStartSlot: 0, length: 0, logicalStartPosition: state.anchorPosition)
            )
        }
        let startSlot = state.logicalLowerBound % state.ringCapacity
        let firstLen = min(state.prefixLength, state.ringCapacity - startSlot)
        let first = DFlash2RingSegment(ringStartSlot: startSlot, length: firstLen, logicalStartPosition: state.logicalLowerBound)
        let second = DFlash2RingSegment(
            ringStartSlot: 0, length: state.prefixLength - firstLen,
            logicalStartPosition: state.logicalLowerBound + firstLen
        )
        return (first, second)
    }

    private static func buildDispatchMetrics(
        _ plan: DFlash2RingSplitKVPlan,
        ringByteStride: UInt64
    ) -> DFlash2SplitKVDispatchMetrics? {
        let g = plan.geometry
        let qhPerTG = (g.qHeads >= 4 * g.kvHeads && g.qHeads.isMultiple(of: 4)) ? 4 : 1
        let groups = g.qHeads / qhPerTG
        let totalChunks = max(1, (plan.ringWindow.prefixLength + plan.draftLength + attentionChunkSize - 1) / attentionChunkSize)
        let mergeTG = min(128, max(32, ((g.headDim + 31) / 32) * 32))
        let (partX, ov1) = groups.multipliedReportingOverflow(by: attentionChunkSize)
        let (gRows, ov2) = groups.multipliedReportingOverflow(by: plan.draftLength)
        let (gQ, ov3) = gRows.multipliedReportingOverflow(by: qhPerTG)
        let (mergeX, ov4) = gQ.multipliedReportingOverflow(by: mergeTG)
        guard !ov1, !ov2, !ov3, !ov4 else { return nil }
        return DFlash2SplitKVDispatchMetrics(
            qHeadsPerThreadgroup: qhPerTG, chunkSize: attentionChunkSize, totalChunks: totalChunks,
            partGrid: DFlash2DispatchGrid(gridX: partX, gridY: totalChunks, gridZ: 1, tgX: attentionChunkSize, tgY: 1, tgZ: 1),
            mergeGrid: DFlash2DispatchGrid(gridX: mergeX, gridY: 1, gridZ: 1, tgX: mergeTG, tgY: 1, tgZ: 1),
            ringByteStride: ringByteStride
        )
    }
}

public struct DFlash2SplitKVAttentionInputs {
    public let queries: MLXArray
    public let prefixRing: DFlash2RingKVState
    public let draftKeys: MLXArray
    public let draftValues: MLXArray

    public init(queries: MLXArray, prefixRing: DFlash2RingKVState, draftKeys: MLXArray, draftValues: MLXArray) {
        self.queries = queries; self.prefixRing = prefixRing
        self.draftKeys = draftKeys; self.draftValues = draftValues
    }
}

public enum DFlash2RingSplitKVReference {
    fileprivate struct SegmentStats {
        let maxLogit: MLXArray
        let sumExp: MLXArray
        let weightedValue: MLXArray
    }

    public static func writeRingBlock(
        ring: DFlash2RingKVState, keys: MLXArray, values: MLXArray, startPosition: Int
    ) -> DFlash2RingKVState {
        guard keys.ndim == 3, values.ndim == 3, keys.shape == values.shape,
              ring.keys.ndim == 3, ring.keys.shape == ring.values.shape
        else { return ring }
        let count = keys.dim(0)
        let cap = ring.keys.dim(0)
        guard count > 0, cap > 0, startPosition >= 0 else { return ring }
        let effectiveCount = min(count, cap)
        let skip = count - effectiveCount
        let kUpd = skip > 0 ? keys[skip ..< count] : keys
        let vUpd = skip > 0 ? values[skip ..< count] : values
        let slot = (startPosition + skip) % cap
        return DFlash2RingKVState(
            keys: scatterCircular(existing: ring.keys, updates: kUpd, startSlot: slot),
            values: scatterCircular(existing: ring.values, updates: vUpd, startSlot: slot)
        )
    }

    public static func splitKVAttention(_ inputs: DFlash2SplitKVAttentionInputs, plan: DFlash2RingSplitKVPlan) -> MLXArray {
        let qF32 = inputs.queries.asType(.float32)
        let scale = Float(1.0) / Float(plan.geometry.headDim).squareRoot()
        var segments: [SegmentStats] = []
        segments.reserveCapacity(3)
        if !plan.firstRingSegment.isEmpty {
            segments.append(ringSegmentStats(qF32: qF32, ring: inputs.prefixRing, segment: plan.firstRingSegment, plan: plan, scale: scale))
        }
        if !plan.secondRingSegment.isEmpty {
            segments.append(ringSegmentStats(qF32: qF32, ring: inputs.prefixRing, segment: plan.secondRingSegment, plan: plan, scale: scale))
        }
        segments.append(draftSegmentStats(qF32: qF32, inputs: inputs, plan: plan, scale: scale))
        return mergeSegments(segments, shape: qF32.shape)
    }

    public static func concatenatedAttention(_ inputs: DFlash2SplitKVAttentionInputs, plan: DFlash2RingSplitKVPlan) -> MLXArray {
        let qF32 = inputs.queries.asType(.float32)
        let scale = Float(1.0) / Float(plan.geometry.headDim).squareRoot()
        let fullK: MLXArray
        let fullV: MLXArray
        if plan.ringWindow.prefixLength > 0 {
            let lo = plan.ringWindow.logicalLowerBound
            let cap = plan.ringWindow.ringCapacity
            let slots = MLXArray((lo ..< plan.ringWindow.anchorPosition).map { Int32($0 % cap) })
            let prefixK = inputs.prefixRing.keys.take(slots, axis: 0).transposed(1, 0, 2).asType(.float32)
            let prefixV = inputs.prefixRing.values.take(slots, axis: 0).transposed(1, 0, 2).asType(.float32)
            fullK = MLX.concatenated([prefixK, inputs.draftKeys.asType(.float32)], axis: 1)
            fullV = MLX.concatenated([prefixV, inputs.draftValues.asType(.float32)], axis: 1)
        } else {
            fullK = inputs.draftKeys.asType(.float32)
            fullV = inputs.draftValues.asType(.float32)
        }
        let kExp = expandKVHeads(fullK, qHeads: plan.geometry.qHeads)
        let vExp = expandKVHeads(fullV, qHeads: plan.geometry.qHeads)
        let stats = segmentStats(qF32: qF32, keys: kExp, values: vExp, mask: fullAttentionMask(plan: plan), scale: scale)
        return MLX.where(
            stats.sumExp .> MLXArray(Float(0)),
            stats.weightedValue / MLX.maximum(stats.sumExp, MLXArray(Float(1e-38))),
            MLXArray(Float(0))
        )
    }

    public static func maxAbsDifference(_ inputs: DFlash2SplitKVAttentionInputs, plan: DFlash2RingSplitKVPlan) -> Float {
        let diff = MLX.abs(splitKVAttention(inputs, plan: plan) - concatenatedAttention(inputs, plan: plan)).max()
        eval(diff)
        return diff.item(Float.self)
    }
}

private extension DFlash2RingSplitKVReference {
    static func scatterCircular(existing: MLXArray, updates: MLXArray, startSlot: Int) -> MLXArray {
        let cap = existing.dim(0)
        let count = updates.dim(0)
        let tailLen = min(count, cap - startSlot)
        let wrapLen = count - tailLen
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(4)
        if wrapLen > 0 { pieces.append(updates[tailLen ..< count]) }
        if wrapLen < startSlot { pieces.append(existing[wrapLen ..< startSlot]) }
        pieces.append(updates[0 ..< tailLen])
        if startSlot + tailLen < cap { pieces.append(existing[(startSlot + tailLen) ..< cap]) }
        return pieces.count == 1 ? pieces[0] : MLX.concatenated(pieces, axis: 0)
    }

    static func expandKVHeads(_ kv: MLXArray, qHeads: Int) -> MLXArray {
        let kvHeads = kv.dim(0)
        guard kvHeads != qHeads else { return kv }
        return MLX.broadcast(
            kv.expandedDimensions(axis: 1),
            to: [kvHeads, qHeads / kvHeads, kv.dim(1), kv.dim(2)]
        ).reshaped(qHeads, kv.dim(1), kv.dim(2))
    }

    static func ringSegmentStats(
        qF32: MLXArray, ring: DFlash2RingKVState, segment: DFlash2RingSegment,
        plan: DFlash2RingSplitKVPlan, scale: Float
    ) -> SegmentStats {
        let kSlice = ring.keys[segment.ringStartSlot ..< segment.ringEndSlot, 0..., 0...].transposed(1, 0, 2).asType(.float32)
        let vSlice = ring.values[segment.ringStartSlot ..< segment.ringEndSlot, 0..., 0...].transposed(1, 0, 2).asType(.float32)
        let rows = MLXArray(Int32(0) ..< Int32(plan.draftLength)).reshaped(1, plan.draftLength, 1)
        let kPos = MLXArray(Int32(segment.logicalStartPosition) ..< Int32(segment.logicalEndPosition)).reshaped(1, 1, segment.length)
        let minAllowed = Int32(plan.ringWindow.anchorPosition - plan.ringWindow.window) + rows
        let mask = (kPos .>= Int32(plan.ringWindow.floorPosition)) .&& (kPos .> minAllowed)
        return segmentStats(
            qF32: qF32, keys: expandKVHeads(kSlice, qHeads: plan.geometry.qHeads),
            values: expandKVHeads(vSlice, qHeads: plan.geometry.qHeads), mask: mask, scale: scale
        )
    }

    static func draftSegmentStats(
        qF32: MLXArray, inputs: DFlash2SplitKVAttentionInputs, plan: DFlash2RingSplitKVPlan, scale: Float
    ) -> SegmentStats {
        let mask: MLXArray
        if plan.causalWithinBlock {
            let rows = MLXArray(Int32(0) ..< Int32(plan.draftLength)).reshaped(1, plan.draftLength, 1)
            let cols = MLXArray(Int32(0) ..< Int32(plan.draftLength)).reshaped(1, 1, plan.draftLength)
            mask = cols .<= rows
        } else {
            mask = MLX.broadcast(MLXArray(true), to: [1, plan.draftLength, plan.draftLength])
        }
        return segmentStats(
            qF32: qF32, keys: expandKVHeads(inputs.draftKeys.asType(.float32), qHeads: plan.geometry.qHeads),
            values: expandKVHeads(inputs.draftValues.asType(.float32), qHeads: plan.geometry.qHeads),
            mask: mask, scale: scale
        )
    }

    static func fullAttentionMask(plan: DFlash2RingSplitKVPlan) -> MLXArray {
        let prefixLen = plan.ringWindow.prefixLength
        let totalLen = prefixLen + plan.draftLength
        let rows = MLXArray(Int32(0) ..< Int32(plan.draftLength)).reshaped(1, plan.draftLength, 1)
        let cols = MLXArray(Int32(0) ..< Int32(totalLen)).reshaped(1, 1, totalLen)
        let isPrefix = cols .< Int32(prefixLen)
        let absPos = Int32(plan.ringWindow.logicalLowerBound) + cols
        let minAllowed = Int32(plan.ringWindow.anchorPosition - plan.ringWindow.window) + rows
        let prefixOk = (absPos .>= Int32(plan.ringWindow.floorPosition)) .&& (absPos .> minAllowed)
        let draftOk: MLXArray = plan.causalWithinBlock
            ? ((cols - Int32(prefixLen)) .<= rows)
            : MLX.broadcast(MLXArray(true), to: [1, plan.draftLength, totalLen])
        return MLX.where(isPrefix, prefixOk, draftOk)
    }

    static func segmentStats(
        qF32: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray, scale: Float
    ) -> SegmentStats {
        let scores = MLX.matmul(qF32, keys.transposed(0, 2, 1)) * scale
        let safeScores = MLX.where(mask, scores, MLXArray(Float(-1e30)))
        let hasAny = mask.any(axis: -1, keepDims: true)
        let rawMax = safeScores.max(axis: -1, keepDims: true)
        let maxLogit = MLX.where(hasAny, rawMax, MLXArray(-Float.infinity))
        let safeMax = MLX.where(hasAny, rawMax, MLXArray(Float(0)))
        let shifted = MLX.where(mask, scores - safeMax, MLXArray(Float(0)))
        let probs = MLX.where(mask, MLX.exp(shifted), MLXArray(Float(0)))
        return SegmentStats(
            maxLogit: maxLogit, sumExp: MLX.sum(probs, axis: -1, keepDims: true),
            weightedValue: MLX.matmul(probs, values)
        )
    }

    static func mergeSegments(_ segments: [SegmentStats], shape: [Int]) -> MLXArray {
        guard let first = segments.first else { return MLXArray.zeros(shape, dtype: .float32) }
        var globalMax = first.maxLogit
        for seg in segments.dropFirst() { globalMax = MLX.maximum(globalMax, seg.maxLogit) }
        var totalL = MLXArray.zeros([shape[0], shape[1], 1], dtype: .float32)
        var totalO = MLXArray.zeros(shape, dtype: .float32)
        for seg in segments {
            let bothValid = MLX.isFinite(seg.maxLogit) .&& MLX.isFinite(globalMax)
            let safeSegMax = MLX.where(bothValid, seg.maxLogit, MLXArray(Float(0)))
            let safeGlobalMax = MLX.where(bothValid, globalMax, MLXArray(Float(0)))
            let alpha = MLX.where(bothValid, MLX.exp(safeSegMax - safeGlobalMax), MLXArray(Float(0)))
            totalL = totalL + seg.sumExp * alpha
            totalO = totalO + seg.weightedValue * alpha
        }
        return MLX.where(
            totalL .> MLXArray(Float(0)),
            totalO / MLX.maximum(totalL, MLXArray(Float(1e-38))),
            MLXArray(Float(0))
        )
    }
}
