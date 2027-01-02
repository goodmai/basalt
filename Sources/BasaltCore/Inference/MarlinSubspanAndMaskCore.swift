import Foundation

public struct MarlinStrippedText: Sendable, Equatable {
    public let scalars: [Unicode.Scalar]
    public let scalarToOriginalIndex: [Int]

    public init(scalars: [Unicode.Scalar], scalarToOriginalIndex: [Int]) {
        self.scalars = scalars
        self.scalarToOriginalIndex = scalarToOriginalIndex
    }
}

public enum MarlinSubspanFinder: Sendable {
    public static func isCombiningMark(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .nonspacingMark, .spacingMark, .enclosingMark: true
        default: false
        }
    }

    public static func stripCombiningWithMap(_ text: String, caseInsensitive: Bool = false) -> MarlinStrippedText {
        var stripped: [Unicode.Scalar] = []
        var indexMap: [Int] = []
        stripped.reserveCapacity(text.unicodeScalars.count)
        indexMap.reserveCapacity(text.unicodeScalars.count)
        for (origIdx, scalar) in text.unicodeScalars.enumerated() {
            let piece = caseInsensitive ? String(scalar).lowercased() : String(scalar)
            for decomposed in piece.decomposedStringWithCanonicalMapping.unicodeScalars where !isCombiningMark(decomposed) {
                stripped.append(decomposed)
                indexMap.append(origIdx)
            }
        }
        return MarlinStrippedText(scalars: stripped, scalarToOriginalIndex: indexMap)
    }

    public static func findSubspanScalarRange(
        prompt: String,
        substring: String,
        requireWordBoundary: Bool = false,
        caseInsensitive: Bool = false
    ) -> Range<Int>? {
        let origScalars = Array(prompt.unicodeScalars)
        guard !origScalars.isEmpty, !substring.unicodeScalars.isEmpty else { return nil }
        let rawPrompt = rawWithMap(prompt, caseInsensitive: caseInsensitive)
        let rawNeedle = rawWithMap(substring, caseInsensitive: caseInsensitive).scalars
        let strippedPrompt = stripCombiningWithMap(prompt, caseInsensitive: caseInsensitive)
        let strippedNeedle = stripCombiningWithMap(substring, caseInsensitive: caseInsensitive).scalars
        let extendRaw = rawNeedle.last.map { !isCombiningMark($0) } ?? false
        var passes: [(MarlinStrippedText, [Unicode.Scalar], Bool, Bool)] = [
            (rawPrompt, rawNeedle, true, extendRaw),
            (strippedPrompt, strippedNeedle, true, true),
        ]
        if !requireWordBoundary {
            passes.append((rawPrompt, rawNeedle, false, extendRaw))
            passes.append((strippedPrompt, strippedNeedle, false, true))
        }
        for (haystack, needle, wordBoundary, extendTrailing) in passes {
            if let match = matchScalars(
                haystack: haystack, needle: needle, origScalars: origScalars,
                wordBoundary: wordBoundary, extendTrailingMarks: extendTrailing
            ) {
                return match
            }
        }
        return nil
    }

    public static func findSubspanTokenIndices(
        prompt: String,
        substring: String,
        tokenOffsets: [Range<Int>],
        requireWordBoundary: Bool = false,
        caseInsensitive: Bool = false
    ) throws(BasaltError) -> Range<Int>? {
        for (idx, offset) in tokenOffsets.enumerated() where offset.lowerBound < 0 {
            throw .invalidRequestStructure(details: "marlin tokenOffsets[\(idx)] negative lowerBound \(offset.lowerBound)")
        }
        guard !tokenOffsets.isEmpty,
              let span = findSubspanScalarRange(
                  prompt: prompt, substring: substring,
                  requireWordBoundary: requireWordBoundary, caseInsensitive: caseInsensitive
              )
        else { return nil }
        var firstToken: Int?
        var lastToken: Int?
        for (idx, offset) in tokenOffsets.enumerated() {
            guard !offset.isEmpty, offset.lowerBound < span.upperBound, offset.upperBound > span.lowerBound else { continue }
            if firstToken == nil { firstToken = idx }
            lastToken = idx
        }
        guard let start = firstToken, let end = lastToken else { return nil }
        return start ..< (end + 1)
    }

    public static func findSubspanTokenIndices(
        prompt: String,
        substring: String,
        tokenOffsets: [(Int, Int)],
        requireWordBoundary: Bool = false,
        caseInsensitive: Bool = false
    ) throws(BasaltError) -> Range<Int>? {
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(tokenOffsets.count)
        for (idx, pair) in tokenOffsets.enumerated() {
            guard pair.0 >= 0, pair.1 >= pair.0 else {
                throw .invalidRequestStructure(details: "marlin tokenOffsets[\(idx)] invalid interval (\(pair.0), \(pair.1))")
            }
            ranges.append(pair.0 ..< pair.1)
        }
        return try findSubspanTokenIndices(
            prompt: prompt, substring: substring, tokenOffsets: ranges,
            requireWordBoundary: requireWordBoundary, caseInsensitive: caseInsensitive
        )
    }
}

extension MarlinSubspanFinder {
    private static func rawWithMap(_ text: String, caseInsensitive: Bool) -> MarlinStrippedText {
        var scalars: [Unicode.Scalar] = []
        var indexMap: [Int] = []
        scalars.reserveCapacity(text.unicodeScalars.count)
        indexMap.reserveCapacity(text.unicodeScalars.count)
        for (origIdx, scalar) in text.unicodeScalars.enumerated() {
            if caseInsensitive {
                for folded in String(scalar).lowercased().unicodeScalars {
                    scalars.append(folded)
                    indexMap.append(origIdx)
                }
            } else {
                scalars.append(scalar)
                indexMap.append(origIdx)
            }
        }
        return MarlinStrippedText(scalars: scalars, scalarToOriginalIndex: indexMap)
    }

    private static func isWordScalar(_ scalar: Unicode.Scalar) -> Bool {
        scalar == "_" || scalar.properties.isAlphabetic || scalar.properties.numericType != nil || isCombiningMark(scalar)
    }

    private static func hasWordBoundary(in haystack: [Unicode.Scalar], start: Int, end: Int) -> Bool {
        if isWordScalar(haystack[start]), start > 0, isWordScalar(haystack[start - 1]) { return false }
        if isWordScalar(haystack[end - 1]), end < haystack.count, isWordScalar(haystack[end]) { return false }
        return true
    }

    private static func matchScalars(
        haystack: MarlinStrippedText,
        needle: [Unicode.Scalar],
        origScalars: [Unicode.Scalar],
        wordBoundary: Bool,
        extendTrailingMarks: Bool
    ) -> Range<Int>? {
        let hCount = haystack.scalars.count
        let nCount = needle.count
        guard nCount > 0, nCount <= hCount else { return nil }
        for start in 0 ... (hCount - nCount) {
            guard matchesAt(haystack.scalars, start: start, needle: needle) else { continue }
            let end = start + nCount
            if wordBoundary, !hasWordBoundary(in: haystack.scalars, start: start, end: end) { continue }
            let origStart = haystack.scalarToOriginalIndex[start]
            var origEnd = haystack.scalarToOriginalIndex[end - 1] + 1
            if extendTrailingMarks {
                while origEnd < origScalars.count, isCombiningMark(origScalars[origEnd]) { origEnd += 1 }
            }
            return origStart ..< origEnd
        }
        return nil
    }

    private static func matchesAt(_ haystack: [Unicode.Scalar], start: Int, needle: [Unicode.Scalar]) -> Bool {
        for offset in 0 ..< needle.count where haystack[start + offset] != needle[offset] { return false }
        return true
    }
}

public enum MarlinMaskDType: String, Sendable, Codable, Equatable, CaseIterable {
    case float32
    case float16
    case bfloat16

    public var defaultMaskedValue: Float {
        switch self {
        case .float32: -1e9
        case .float16: -65504.0
        case .bfloat16: MarlinCausalMaskCore.roundToBFloat16(-1e9)
        }
    }
}

public enum MarlinCausalMaskCore: Sendable {
    public static func roundToBFloat16(_ value: Float) -> Float {
        guard value.isFinite else { return value }
        let bits = value.bitPattern
        let lsb = (bits >> 16) & 1
        return Float(bitPattern: (bits &+ (0x7FFF &+ lsb)) & 0xFFFF_0000)
    }

    public static func quantizeMaskValue(_ value: Float, dtype: MarlinMaskDType) -> Float {
        switch dtype {
        case .float32: value
        case .float16: Float(Float16(value))
        case .bfloat16: roundToBFloat16(value)
        }
    }

    public static func resolveMaskedValue(_ maskedValue: Float?, dtype: MarlinMaskDType) throws(BasaltError) -> Float {
        guard let explicit = maskedValue else { return dtype.defaultMaskedValue }
        guard !explicit.isNaN, explicit <= 0 else {
            throw .invalidRequestStructure(details: "marlin causal mask maskedValue must be non-NaN and <= 0, got \(explicit)")
        }
        return quantizeMaskValue(explicit, dtype: dtype)
    }

    public static func makeCausal4DMask(
        attentionMask: [[Int]],
        dtype: MarlinMaskDType = .float32,
        maskedValue: Float? = nil
    ) throws(BasaltError) -> [[[[Float]]]] {
        guard !attentionMask.isEmpty, let seqLen = attentionMask.first?.count, seqLen > 0 else {
            throw .invalidRequestStructure(details: "marlin makeCausal4DMask requires non-empty [B, L] attentionMask")
        }
        let fill = try resolveMaskedValue(maskedValue, dtype: dtype)
        var result: [[[[Float]]]] = []
        result.reserveCapacity(attentionMask.count)
        for (batchIdx, rowMask) in attentionMask.enumerated() {
            guard rowMask.count == seqLen else {
                throw .invalidRequestStructure(details: "marlin makeCausal4DMask ragged row at batch \(batchIdx)")
            }
            result.append([buildCausalMatrix(rowMask: rowMask, fill: fill)])
        }
        return result
    }

    public static func makeCausal4DMaskFlat(
        attentionMask: [[Int]],
        dtype: MarlinMaskDType = .float32,
        maskedValue: Float? = nil
    ) throws(BasaltError) -> (shape: [Int], values: [Float]) {
        let mask4D = try makeCausal4DMask(attentionMask: attentionMask, dtype: dtype, maskedValue: maskedValue)
        let batch = mask4D.count
        let seqLen = attentionMask[0].count
        var flat: [Float] = []
        flat.reserveCapacity(batch * seqLen * seqLen)
        for b in 0 ..< batch {
            for i in 0 ..< seqLen { flat.append(contentsOf: mask4D[b][0][i]) }
        }
        return ([batch, 1, seqLen, seqLen], flat)
    }

    private static func buildCausalMatrix(rowMask: [Int], fill: Float) -> [[Float]] {
        let seqLen = rowMask.count
        var matrix: [[Float]] = []
        matrix.reserveCapacity(seqLen)
        for i in 0 ..< seqLen {
            var hasVisible = false
            for j in 0 ... i where rowMask[j] > 0 { hasVisible = true; break }
            var row = [Float](repeating: fill, count: seqLen)
            if hasVisible {
                for j in 0 ... i where rowMask[j] > 0 { row[j] = 0.0 }
            } else {
                row[i] = 0.0
            }
            matrix.append(row)
        }
        return matrix
    }
}

public struct MarlinLoopTelemetrySnapshot: Sendable, Codable, Equatable, Hashable {
    public let loopCount: Int
    public let slotCount: Int
    public let registerOverwriteCount: Int
    public let rmsScalingRatio: Double
    public let prefillLatencyMs: Double
    public let sequenceLength: Int

    public init(
        loopCount: Int,
        slotCount: Int,
        registerOverwriteCount: Int,
        rmsScalingRatio: Double = 1.0,
        prefillLatencyMs: Double = 0.0,
        sequenceLength: Int = 0
    ) {
        self.loopCount = loopCount
        self.slotCount = slotCount
        self.registerOverwriteCount = registerOverwriteCount
        self.rmsScalingRatio = rmsScalingRatio
        self.prefillLatencyMs = prefillLatencyMs
        self.sequenceLength = sequenceLength
    }

    enum CodingKeys: String, CodingKey {
        case loopCount = "loop_count"
        case slotCount = "slot_count"
        case registerOverwriteCount = "register_overwrite_count"
        case rmsScalingRatio = "rms_scaling_ratio"
        case prefillLatencyMs = "prefill_latency_ms"
        case sequenceLength = "sequence_length"
    }

    public func validated() throws(BasaltError) -> MarlinLoopTelemetrySnapshot {
        guard loopCount >= 0, slotCount >= 0, registerOverwriteCount >= 0, sequenceLength >= 0 else {
            throw .invalidRequestStructure(details: "marlin telemetry counts and sequenceLength must be >= 0")
        }
        guard rmsScalingRatio.isFinite, rmsScalingRatio >= 0 else {
            throw .invalidRequestStructure(details: "marlin telemetry rmsScalingRatio must be finite and >= 0")
        }
        guard prefillLatencyMs.isFinite, prefillLatencyMs >= 0 else {
            throw .invalidRequestStructure(details: "marlin telemetry prefillLatencyMs must be finite and >= 0")
        }
        return self
    }
}

public struct MarlinLoopCacheState: Sendable, Equatable {
    public let numLayers: Int
    public let bosCount: Int
    public let virtualSlots: Int
    public private(set) var layerSequenceLengths: [Int]
    public private(set) var loopCount: Int
    public private(set) var registerOverwriteCount: Int
    public private(set) var rmsScalingRatio: Double
    public private(set) var prefillLatencyMs: Double

    public init(
        numLayers: Int,
        bosCount: Int = 1,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots
    ) throws(BasaltError) {
        guard numLayers >= 1 else {
            throw .invalidRequestStructure(details: "marlin loop cache numLayers must be >= 1, got \(numLayers)")
        }
        guard bosCount >= 0 else {
            throw .invalidRequestStructure(details: "marlin loop cache bosCount must be >= 0, got \(bosCount)")
        }
        let validSlots = MarlinLoopedMemoryConfig.minVirtualSlots ... MarlinLoopedMemoryConfig.maxVirtualSlots
        guard validSlots.contains(virtualSlots) else {
            throw .invalidRequestStructure(details: "marlin loop cache virtualSlots must be in \(validSlots), got \(virtualSlots)")
        }
        guard bosCount <= Int(Int32.max) - virtualSlots else {
            throw .invalidRequestStructure(details: "marlin loop cache bosCount + virtualSlots exceeds Int32.max")
        }
        (self.numLayers, self.bosCount, self.virtualSlots) = (numLayers, bosCount, virtualSlots)
        self.layerSequenceLengths = Array(repeating: 0, count: numLayers)
        (self.loopCount, self.registerOverwriteCount, self.rmsScalingRatio, self.prefillLatencyMs) = (0, 0, 1.0, 0.0)
    }

    public var virtualSlotRange: Range<Int> { bosCount ..< (bosCount + virtualSlots) }
    public var sequenceLength: Int { layerSequenceLengths.max() ?? 0 }

    public var telemetrySnapshot: MarlinLoopTelemetrySnapshot {
        MarlinLoopTelemetrySnapshot(
            loopCount: loopCount, slotCount: virtualSlots, registerOverwriteCount: registerOverwriteCount,
            rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs, sequenceLength: sequenceLength
        )
    }

    public func validateLayerIndex(_ layerIndex: Int) throws(BasaltError) {
        guard (0 ..< numLayers).contains(layerIndex) else {
            throw .invalidRequestStructure(details: "marlin loop cache layerIndex \(layerIndex) out of bounds 0..<\(numLayers)")
        }
    }

    public func validateOverwrite(layerIndex: Int, incomingSlots: Int) throws(BasaltError) {
        try validateLayerIndex(layerIndex)
        let currentLen = layerSequenceLengths[layerIndex]
        guard currentLen > 0 else {
            throw .invalidRequestStructure(details: "marlin loop cache layer \(layerIndex) is uninitialized")
        }
        guard incomingSlots == virtualSlots else {
            throw .invalidRequestStructure(details: "marlin loop cache overwrite expects \(virtualSlots) slots, got \(incomingSlots)")
        }
        guard bosCount + virtualSlots <= currentLen else {
            throw .invalidRequestStructure(details: "marlin loop cache length \(currentLen) < bosCount \(bosCount) + slots \(virtualSlots)")
        }
    }

    public func validateLoopMetrics(rmsScalingRatio: Double?, prefillLatencyMs: Double?) throws(BasaltError) {
        if let ratio = rmsScalingRatio, !ratio.isFinite || ratio < 0 {
            throw .invalidRequestStructure(details: "marlin loop cache rmsScalingRatio must be finite and >= 0")
        }
        if let latency = prefillLatencyMs {
            guard latency.isFinite, latency >= 0, (self.prefillLatencyMs + latency).isFinite else {
                throw .invalidRequestStructure(details: "marlin loop cache prefillLatencyMs must be finite and >= 0")
            }
        }
    }

    public mutating func recordUpdate(layerIndex: Int, newSequenceLength: Int) throws(BasaltError) {
        try validateLayerIndex(layerIndex)
        guard newSequenceLength > 0 else {
            throw .invalidRequestStructure(details: "marlin loop cache sequence length must be > 0")
        }
        layerSequenceLengths[layerIndex] = newSequenceLength
    }

    public mutating func recordOverwrite(layerIndex: Int) throws(BasaltError) {
        try validateLayerIndex(layerIndex)
        registerOverwriteCount += 1
    }

    public mutating func recordLoop(rmsScalingRatio: Double? = nil, prefillLatencyMs: Double? = nil) throws(BasaltError) {
        try validateLoopMetrics(rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs)
        loopCount += 1
        if let ratio = rmsScalingRatio { self.rmsScalingRatio = ratio }
        if let latency = prefillLatencyMs { self.prefillLatencyMs += latency }
    }

    public mutating func reset() {
        layerSequenceLengths = Array(repeating: 0, count: numLayers)
        (loopCount, registerOverwriteCount, rmsScalingRatio, prefillLatencyMs) = (0, 0, 1.0, 0.0)
    }
}

public struct MarlinCPULoopCache: Sendable, Equatable {
    public struct LayerKV: Sendable, Equatable {
        public let shape: [Int]
        public var keys: [Float]
        public var values: [Float]

        public init(shape: [Int], keys: [Float], values: [Float]) {
            (self.shape, self.keys, self.values) = (shape, keys, values)
        }
    }

    private var layers: [LayerKV?]
    public private(set) var state: MarlinLoopCacheState

    public init(
        numLayers: Int,
        bosCount: Int = 1,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots
    ) throws(BasaltError) {
        self.state = try MarlinLoopCacheState(numLayers: numLayers, bosCount: bosCount, virtualSlots: virtualSlots)
        self.layers = Array(repeating: nil, count: numLayers)
    }

    public var telemetrySnapshot: MarlinLoopTelemetrySnapshot { state.telemetrySnapshot }

    public func layer(_ layerIndex: Int) throws(BasaltError) -> LayerKV? {
        try state.validateLayerIndex(layerIndex)
        return layers[layerIndex]
    }

    @discardableResult
    public mutating func update(layerIndex: Int, keys: [Float], values: [Float], shape: [Int]) throws(BasaltError) -> LayerKV {
        try state.validateLayerIndex(layerIndex)
        try Self.validateTensor(keys: keys, values: values, shape: shape)
        if let existing = layers[layerIndex] {
            let merged = try Self.concatAxis2(existing: existing, keys: keys, values: values, shape: shape)
            layers[layerIndex] = merged
            try state.recordUpdate(layerIndex: layerIndex, newSequenceLength: merged.shape[2])
            return merged
        }
        let fresh = LayerKV(shape: shape, keys: keys, values: values)
        layers[layerIndex] = fresh
        try state.recordUpdate(layerIndex: layerIndex, newSequenceLength: shape[2])
        return fresh
    }

    @discardableResult
    public mutating func overwriteVirtualSlots(layerIndex: Int, keys: [Float], values: [Float], shape: [Int]) throws(BasaltError) -> LayerKV {
        try Self.validateTensor(keys: keys, values: values, shape: shape)
        try state.validateOverwrite(layerIndex: layerIndex, incomingSlots: shape[2])
        guard var existing = layers[layerIndex] else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache layer \(layerIndex) is uninitialized")
        }
        guard existing.shape[0] == shape[0], existing.shape[1] == shape[1], existing.shape[3] == shape[3] else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache overwrite batch/head/dim mismatch")
        }
        Self.writeSlotSlice(into: &existing, slotKeys: keys, slotValues: values, bosCount: state.bosCount, slotCount: state.virtualSlots)
        layers[layerIndex] = existing
        try state.recordOverwrite(layerIndex: layerIndex)
        return existing
    }

    public mutating func recordLoop(rmsScalingRatio: Double? = nil, prefillLatencyMs: Double? = nil) throws(BasaltError) {
        try state.recordLoop(rmsScalingRatio: rmsScalingRatio, prefillLatencyMs: prefillLatencyMs)
    }
}

extension MarlinCPULoopCache {
    private static func checkedProduct(_ shape: [Int]) throws(BasaltError) -> Int {
        var total = 1
        for dim in shape {
            guard dim > 0 else {
                throw .invalidRequestStructure(details: "marlin cpu loop cache expects positive 4D [B, H, L, D] shape")
            }
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidRequestStructure(details: "marlin cpu loop cache shape product overflow for \(shape)")
            }
            total = next
        }
        return total
    }

    private static func validateTensor(keys: [Float], values: [Float], shape: [Int]) throws(BasaltError) {
        guard shape.count == 4 else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache expects positive 4D [B, H, L, D] shape")
        }
        let expected = try checkedProduct(shape)
        guard keys.count == expected, values.count == expected else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache element count mismatch for shape \(shape)")
        }
    }

    private static func concatAxis2(existing: LayerKV, keys: [Float], values: [Float], shape: [Int]) throws(BasaltError) -> LayerKV {
        guard existing.shape[0] == shape[0], existing.shape[1] == shape[1], existing.shape[3] == shape[3] else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache append batch/head/dim mismatch")
        }
        let (batch, heads, oldLen, dim) = (existing.shape[0], existing.shape[1], existing.shape[2], existing.shape[3])
        let (newLen, lenOverflow) = oldLen.addingReportingOverflow(shape[2])
        guard !lenOverflow else {
            throw .invalidRequestStructure(details: "marlin cpu loop cache sequence length overflow")
        }
        let mergedCount = try checkedProduct([batch, heads, newLen, dim])
        var mergedK = [Float](repeating: 0, count: mergedCount)
        var mergedV = [Float](repeating: 0, count: mergedCount)
        let oldStride = oldLen * dim
        let addStride = shape[2] * dim
        for bh in 0 ..< (batch * heads) {
            let dstBase = bh * newLen * dim
            for idx in 0 ..< oldStride {
                mergedK[dstBase + idx] = existing.keys[bh * oldStride + idx]
                mergedV[dstBase + idx] = existing.values[bh * oldStride + idx]
            }
            for idx in 0 ..< addStride {
                mergedK[dstBase + oldStride + idx] = keys[bh * addStride + idx]
                mergedV[dstBase + oldStride + idx] = values[bh * addStride + idx]
            }
        }
        return LayerKV(shape: [batch, heads, newLen, dim], keys: mergedK, values: mergedV)
    }

    private static func writeSlotSlice(into existing: inout LayerKV, slotKeys: [Float], slotValues: [Float], bosCount: Int, slotCount: Int) {
        let (batch, heads, seqLen, dim) = (existing.shape[0], existing.shape[1], existing.shape[2], existing.shape[3])
        let copyCount = slotCount * dim
        for bh in 0 ..< (batch * heads) {
            let srcBase = bh * copyCount
            let dstBase = (bh * seqLen + bosCount) * dim
            for idx in 0 ..< copyCount {
                existing.keys[dstBase + idx] = slotKeys[srcBase + idx]
                existing.values[dstBase + idx] = slotValues[srcBase + idx]
            }
        }
    }
}
