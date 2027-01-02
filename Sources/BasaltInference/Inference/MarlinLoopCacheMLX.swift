import BasaltCore
import Foundation
import MLX

public enum MarlinCausalMaskMLX {
    public static func makeCausal4DMask(
        attentionMask: MLXArray,
        dtype: DType = .float32,
        maskedValue: Float? = nil
    ) throws(BasaltError) -> MLXArray {
        guard attentionMask.ndim == 2 else {
            throw .invalidRequestStructure(
                details: "marlin makeCausal4DMask expects 2D [B, L] attentionMask, got ndim=\(attentionMask.ndim)"
            )
        }
        let batch = attentionMask.dim(0)
        let seqLen = attentionMask.dim(1)
        let (sq, sqOv) = seqLen.multipliedReportingOverflow(by: seqLen)
        let (total, totOv) = batch.multipliedReportingOverflow(by: sq)
        guard batch > 0, seqLen > 0, seqLen <= Int(Int32.max), !sqOv, !totOv, total <= Int(Int32.max) else {
            throw .invalidRequestStructure(details: "marlin makeCausal4DMask requires positive [B, L] dimensions within Int32 bounds")
        }
        let coreDType = try maskDType(for: dtype)
        let fill = try MarlinCausalMaskCore.resolveMaskedValue(maskedValue, dtype: coreDType)
        let idx = MLX.arange(seqLen, dtype: .int32)
        let queryIdx = idx.reshaped(1, 1, seqLen, 1)
        let keyIdx = idx.reshaped(1, 1, 1, seqLen)
        let causal = keyIdx .<= queryIdx
        let keyValid = (attentionMask.asType(.float32) .> Float(0)).reshaped(batch, 1, 1, seqLen)
        let visible = causal .&& keyValid
        let rowHasVisible = visible.any(axis: -1, keepDims: true)
        let diag = keyIdx .== queryIdx
        let zero = MLXArray(Float(0), dtype: .float32).asType(dtype)
        let masked = MLXArray(fill, dtype: .float32).asType(dtype)
        let rawMask = MLX.where(visible, zero, masked)
        let diagMask = MLX.where(diag, zero, masked)
        return MLX.where(rowHasVisible, rawMask, diagMask)
    }

    private static func maskDType(for dtype: DType) throws(BasaltError) -> MarlinMaskDType {
        switch dtype {
        case .float32: .float32
        case .float16: .float16
        case .bfloat16: .bfloat16
        default:
            throw .invalidRequestStructure(
                details: "marlin makeCausal4DMask supports float32, float16, or bfloat16, got \(dtype)"
            )
        }
    }
}

public final class MarlinLoopCacheMLX {
    public struct LayerKV {
        public let keys: MLXArray
        public let values: MLXArray

        public init(keys: MLXArray, values: MLXArray) {
            self.keys = keys
            self.values = values
        }
    }

    private var layers: [LayerKV?]
    private var state: MarlinLoopCacheState

    public init(
        numLayers: Int,
        bosCount: Int = 1,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots
    ) throws(BasaltError) {
        self.state = try MarlinLoopCacheState(
            numLayers: numLayers,
            bosCount: bosCount,
            virtualSlots: virtualSlots
        )
        self.layers = Array(repeating: nil, count: numLayers)
    }

    private init(layers: [LayerKV?], state: MarlinLoopCacheState) {
        self.layers = layers
        self.state = state
    }

    public var numLayers: Int { state.numLayers }
    public var bosCount: Int { state.bosCount }
    public var virtualSlots: Int { state.virtualSlots }
    public var virtualSlotRange: Range<Int> { state.virtualSlotRange }
    public var sequenceLength: Int { state.sequenceLength }
    public var telemetrySnapshot: MarlinLoopTelemetrySnapshot { state.telemetrySnapshot }

    public var memoryBytes: Int {
        innerState().reduce(0) { $0 + $1.nbytes }
    }

    public func sequenceLength(layerIndex: Int) throws(BasaltError) -> Int {
        try state.validateLayerIndex(layerIndex)
        return state.layerSequenceLengths[layerIndex]
    }

    public func layer(_ layerIndex: Int) throws(BasaltError) -> LayerKV? {
        try state.validateLayerIndex(layerIndex)
        return layers[layerIndex]
    }

    public func virtualSlotsSlice(layerIndex: Int) throws(BasaltError) -> LayerKV {
        try state.validateOverwrite(layerIndex: layerIndex, incomingSlots: state.virtualSlots)
        guard let existing = layers[layerIndex] else {
            throw .invalidRequestStructure(details: "marlin loop cache layer \(layerIndex) is uninitialized")
        }
        let range = state.virtualSlotRange
        return LayerKV(
            keys: existing.keys[0..., 0..., range, 0...],
            values: existing.values[0..., 0..., range, 0...]
        )
    }

    public func innerState() -> [MLXArray] {
        var arrays: [MLXArray] = []
        arrays.reserveCapacity(layers.count * 2)
        for entry in layers {
            guard let entry else { continue }
            arrays.append(entry.keys)
            arrays.append(entry.values)
        }
        return arrays
    }

    @discardableResult
    public func update(
        layerIndex: Int,
        keys: MLXArray,
        values: MLXArray
    ) throws(BasaltError) -> LayerKV {
        try state.validateLayerIndex(layerIndex)
        try Self.validate4DKV(keys: keys, values: values)
        if let existing = layers[layerIndex] {
            try Self.validateCompatibleGeometry(existing: existing, incomingKeys: keys)
            guard existing.keys.dim(2) <= Int(Int32.max) - keys.dim(2) else {
                throw .invalidRequestStructure(details: "marlin loop cache sequence length exceeds Int32.max")
            }
            let mergedK = concatenated([existing.keys, keys.asType(existing.keys.dtype)], axis: 2)
            let mergedV = concatenated([existing.values, values.asType(existing.values.dtype)], axis: 2)
            let entry = LayerKV(keys: mergedK, values: mergedV)
            try state.recordUpdate(layerIndex: layerIndex, newSequenceLength: mergedK.dim(2))
            layers[layerIndex] = entry
            return entry
        }
        let entry = LayerKV(keys: keys, values: values)
        try state.recordUpdate(layerIndex: layerIndex, newSequenceLength: keys.dim(2))
        layers[layerIndex] = entry
        return entry
    }

    @discardableResult
    public func overwriteVirtualSlots(
        layerIndex: Int,
        keys: MLXArray,
        values: MLXArray
    ) throws(BasaltError) -> LayerKV {
        let existing = try validateVirtualSlotOverwrite(layerIndex: layerIndex, keys: keys, values: values)
        let updated = LayerKV(
            keys: replaceSlotSlice(existing: existing.keys, replacement: keys),
            values: replaceSlotSlice(existing: existing.values, replacement: values)
        )
        layers[layerIndex] = updated
        try state.recordOverwrite(layerIndex: layerIndex)
        return updated
    }

    public func overwriteAllLayers(
        keys: [MLXArray],
        values: [MLXArray],
        rmsScalingRatio: Double? = nil,
        prefillLatencyMs: Double? = nil
    ) throws(BasaltError) {
        guard keys.count == state.numLayers, values.count == state.numLayers else {
            throw .invalidRequestStructure(
                details: "marlin overwriteAllLayers expects \(state.numLayers) layer tensors, got \(keys.count)/\(values.count)"
            )
        }
        try state.validateLoopMetrics(rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs)
        var staged: [LayerKV] = []
        staged.reserveCapacity(state.numLayers)
        for layerIndex in 0 ..< state.numLayers {
            let existing = try validateVirtualSlotOverwrite(
                layerIndex: layerIndex,
                keys: keys[layerIndex],
                values: values[layerIndex]
            )
            staged.append(
                LayerKV(
                    keys: replaceSlotSlice(existing: existing.keys, replacement: keys[layerIndex]),
                    values: replaceSlotSlice(existing: existing.values, replacement: values[layerIndex])
                )
            )
        }
        for layerIndex in 0 ..< state.numLayers {
            layers[layerIndex] = staged[layerIndex]
            try state.recordOverwrite(layerIndex: layerIndex)
        }
        try state.recordLoop(rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs)
    }

    public func recordLoop(
        rmsScalingRatio: Double? = nil,
        prefillLatencyMs: Double? = nil
    ) throws(BasaltError) {
        try state.recordLoop(rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs)
    }

    public func reset() {
        layers = Array(repeating: nil, count: state.numLayers)
        state.reset()
    }

    public func copy() -> MarlinLoopCacheMLX {
        MarlinLoopCacheMLX(layers: layers, state: state)
    }
}

extension MarlinLoopCacheMLX {
    public static func computeRMSScalingRatio(
        slotTensor: MLXArray,
        referenceRMS: Float,
        eps: Float = 1e-12
    ) throws(BasaltError) -> Double {
        guard slotTensor.size > 0, slotTensor.ndim >= 1,
              MarlinManifoldProjection.isRealInferenceFloat(slotTensor.dtype) else {
            throw .invalidRequestStructure(details: "marlin computeRMSScalingRatio requires non-empty real-float slotTensor")
        }
        guard referenceRMS.isFinite, referenceRMS > 0 else {
            throw .invalidRequestStructure(details: "marlin referenceRMS must be finite and > 0")
        }
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "marlin eps must be finite and > 0")
        }
        let slot32 = slotTensor.asType(.float32)
        let allFinite = MLX.all(MLX.isFinite(slot32))
        let meanSq = slot32.square().mean(axis: -1)
        let slotRMS = MLX.sqrt(MLX.maximum(meanSq, MLXArray(eps))).mean()
        eval(allFinite, slotRMS)
        let value = slotRMS.item(Float.self)
        guard allFinite.item(Bool.self), value.isFinite else {
            throw .nonFiniteLogits
        }
        return Double(value) / Double(referenceRMS)
    }

    private func validateVirtualSlotOverwrite(
        layerIndex: Int,
        keys: MLXArray,
        values: MLXArray
    ) throws(BasaltError) -> LayerKV {
        try Self.validate4DKV(keys: keys, values: values)
        try state.validateOverwrite(layerIndex: layerIndex, incomingSlots: keys.dim(2))
        guard let existing = layers[layerIndex] else {
            throw .invalidRequestStructure(details: "marlin loop cache layer \(layerIndex) is uninitialized")
        }
        try Self.validateCompatibleGeometry(existing: existing, incomingKeys: keys)
        return existing
    }

    private func replaceSlotSlice(existing: MLXArray, replacement: MLXArray) -> MLXArray {
        let seqLen = existing.dim(2)
        let slotStart = state.bosCount
        let slotEnd = slotStart + state.virtualSlots
        let typed = replacement.asType(existing.dtype)
        var parts: [MLXArray] = []
        if slotStart > 0 { parts.append(existing[0..., 0..., ..<slotStart, 0...]) }
        parts.append(typed)
        if slotEnd < seqLen { parts.append(existing[0..., 0..., slotEnd..., 0...]) }
        return parts.count == 1 ? typed : concatenated(parts, axis: 2)
    }

    private static func validate4DKV(keys: MLXArray, values: MLXArray) throws(BasaltError) {
        guard keys.ndim == 4, values.ndim == 4, keys.shape == values.shape else {
            throw .invalidRequestStructure(
                details: "marlin loop cache expects matching 4D [B, H, L, D] keys and values"
            )
        }
        guard keys.shape.allSatisfy({ $0 > 0 }) else {
            throw .invalidRequestStructure(
                details: "marlin loop cache expects strictly positive [B, H, L, D] dimensions, got \(keys.shape)"
            )
        }
    }

    private static func validateCompatibleGeometry(
        existing: LayerKV,
        incomingKeys: MLXArray
    ) throws(BasaltError) {
        guard existing.keys.dim(0) == incomingKeys.dim(0),
              existing.keys.dim(1) == incomingKeys.dim(1),
              existing.keys.dim(3) == incomingKeys.dim(3)
        else {
            throw .invalidRequestStructure(
                details: "marlin loop cache batch/head/dim mismatch: cached \(existing.keys.shape) vs incoming \(incomingKeys.shape)"
            )
        }
    }
}
