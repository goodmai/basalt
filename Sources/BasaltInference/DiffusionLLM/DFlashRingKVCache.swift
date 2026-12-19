import Foundation
import MLX
import MLXLMCommon

public final class DFlashRingKVCache: KVCache, Evaluatable {
    public static let defaultRingSize = 2064
    public static let defaultWindow = 2048

    public let layerCount: Int
    public let ringSize: Int
    public let kvHeads: Int
    public let headDim: Int
    public let hiddenSize: Int
    public let window: Int

    public private(set) var keysRing: [MLXArray]
    public private(set) var valuesRing: [MLXArray]
    public private(set) var compactRowLog: MLXArray
    private var linearKeys: [MLXArray?]
    private var linearValues: [MLXArray?]
    private var linearStarts: [Int]
    private var pendingRowLog: [(startPos: Int, rows: MLXArray)] = []
    public var floor: Int
    public var offset: Int
    public var nextPosition: Int { offset }
    public var maxSize: Int? { window }
    public var isTrimmable: Bool { true }

    public struct Configuration: Sendable {
        public let layers: Int
        public let ringSize: Int
        public let kvHeads: Int
        public let headDim: Int
        public let hiddenSize: Int
        public let window: Int
        public var floor: Int = 0
        public var offset: Int = 0

        public init(
            layers: Int,
            ringSize: Int = DFlashRingKVCache.defaultRingSize,
            kvHeads: Int,
            headDim: Int = 128,
            hiddenSize: Int = 2048,
            window: Int = DFlashRingKVCache.defaultWindow
        ) {
            self.layers = layers
            self.ringSize = ringSize
            self.kvHeads = kvHeads
            self.headDim = headDim
            self.hiddenSize = hiddenSize
            self.window = window
        }
    }

    public convenience init(
        layers: Int,
        ringSize: Int = DFlashRingKVCache.defaultRingSize,
        kvHeads: Int,
        headDim: Int = 128,
        hiddenSize: Int = 2048,
        window: Int = DFlashRingKVCache.defaultWindow
    ) {
        self.init(Configuration(
            layers: layers,
            ringSize: ringSize,
            kvHeads: kvHeads,
            headDim: headDim,
            hiddenSize: hiddenSize,
            window: window
        ))
    }

    public init(_ config: Configuration) {
        let safeLayers = max(1, config.layers)
        let safeRing = max(2, config.ringSize)
        let safeHeads = max(1, config.kvHeads)
        let safeDim = max(1, config.headDim)
        let safeHidden = max(1, config.hiddenSize)
        let safeWindow = max(1, min(config.window, safeRing - 1))
        self.layerCount = safeLayers
        self.ringSize = safeRing
        self.kvHeads = safeHeads
        self.headDim = safeDim
        self.hiddenSize = safeHidden
        self.window = safeWindow
        self.floor = max(0, config.floor)
        self.offset = max(0, config.offset)
        self.keysRing = (0 ..< safeLayers).map { _ in
            MLXArray.zeros([safeRing, safeHeads, safeDim], dtype: .float32)
        }
        self.valuesRing = (0 ..< safeLayers).map { _ in
            MLXArray.zeros([safeRing, safeHeads, safeDim], dtype: .float32)
        }
        self.compactRowLog = MLXArray.zeros([safeRing, safeHidden], dtype: .float16)
        self.linearKeys = Array(repeating: nil, count: safeLayers)
        self.linearValues = Array(repeating: nil, count: safeLayers)
        self.linearStarts = Array(repeating: 0, count: safeLayers)
    }

    var liveArraysWithoutFlushing: [MLXArray] {
        var out: [MLXArray] = []
        out.reserveCapacity(layerCount * 2 + pendingRowLog.count)
        for idx in 0 ..< layerCount {
            if let k = linearKeys[idx], let v = linearValues[idx] {
                out.append(k)
                out.append(v)
            } else {
                out.append(keysRing[idx])
                out.append(valuesRing[idx])
            }
        }
        for item in pendingRowLog { out.append(item.rows) }
        return out
    }

    public var state: [MLXArray] {
        get {
            flushAllToRing()
            return keysRing + valuesRing + [compactRowLog]
        }
        set {
            guard newValue.count >= layerCount * 2 + 1 else { return }
            clearFastLinearState()
            keysRing = Array(newValue[0 ..< layerCount])
            valuesRing = Array(newValue[layerCount ..< (2 * layerCount)])
            compactRowLog = newValue[2 * layerCount]
        }
    }

    public var metaState: [String] {
        get { ["\(ringSize)", "\(window)", "\(floor)", "\(offset)", "\(hiddenSize)"] }
        set {
            if newValue.count >= 4 {
                floor = Int(newValue[2]) ?? floor
                offset = Int(newValue[3]) ?? offset
            }
        }
    }

    public func innerState() -> [MLXArray] {
        var out: [MLXArray] = []
        out.reserveCapacity(layerCount * 2 + pendingRowLog.count)
        var anyLinear = false
        for idx in 0 ..< layerCount {
            if let k = linearKeys[idx], let v = linearValues[idx] {
                out.append(k)
                out.append(v)
                anyLinear = true
            }
        }
        if anyLinear {
            for item in pendingRowLog { out.append(item.rows) }
            return out
        }
        return state
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let len = keys.dim(-2)
        let start = offset
        writeSlotRows(layer: 0, keys: keys[0].transposed(1, 0, 2), values: values[0].transposed(1, 0, 2), startPos: start)
        offset += len
        return readWindowedKV(layer: 0, anchorPos: offset)
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        let clamped = max(0, min(n, max(0, offset - floor)))
        offset -= clamped
        return clamped
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    public func copy() -> any KVCache {
        flushAllToRing()
        var cfg = Configuration(
            layers: layerCount,
            ringSize: ringSize,
            kvHeads: kvHeads,
            headDim: headDim,
            hiddenSize: hiddenSize,
            window: window
        )
        cfg.floor = floor
        cfg.offset = offset
        let cloned = DFlashRingKVCache(cfg)
        cloned.keysRing = keysRing.map { contiguous($0) }
        cloned.valuesRing = valuesRing.map { contiguous($0) }
        cloned.compactRowLog = contiguous(compactRowLog)
        return cloned
    }
}

extension DFlashRingKVCache {
    private func clearFastLinearState() {
        for idx in 0 ..< layerCount {
            linearKeys[idx] = nil
            linearValues[idx] = nil
            linearStarts[idx] = 0
        }
        pendingRowLog.removeAll(keepingCapacity: true)
    }

    private func flushLayerToRing(_ layer: Int) {
        guard let linK = linearKeys[layer], let linV = linearValues[layer] else { return }
        let startPos = linearStarts[layer]
        let kRows = linK[0].transposed(1, 0, 2)
        let vRows = linV[0].transposed(1, 0, 2)
        linearKeys[layer] = nil
        linearValues[layer] = nil
        writeSlotRowsToRing(layer: layer, keys: kRows, values: vRows, startPos: startPos)
    }

    func flushRowLogToRing() {
        guard !pendingRowLog.isEmpty else { return }
        let items = pendingRowLog
        pendingRowLog.removeAll(keepingCapacity: true)
        for item in items {
            writeRowLogToRing(rowsF16: item.rows, startPos: item.startPos)
        }
    }

    private func flushAllToRing() {
        for idx in 0 ..< layerCount { flushLayerToRing(idx) }
        flushRowLogToRing()
    }

    public func writeLinearRows(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        guard layer >= 0, layer < layerCount else { return }
        let count = keys.dim(2)
        guard count > 0 else { return }
        if count > ringSize {
            let skip = count - ringSize
            writeLinearRows(
                layer: layer,
                keys: keys[0..., 0..., skip..., 0...],
                values: values[0..., 0..., skip..., 0...],
                startPos: startPos + skip
            )
            return
        }
        if let curK = linearKeys[layer], let curV = linearValues[layer] {
            let base = linearStarts[layer]
            let end = base + curK.dim(2)
            if startPos >= base, startPos <= end {
                let prefixLen = startPos - base
                var nextK = prefixLen == curK.dim(2) ? concatenated([curK, keys], axis: 2)
                    : (prefixLen > 0 ? concatenated([curK[0..., 0..., ..<prefixLen, 0...], keys], axis: 2) : keys)
                var nextV = prefixLen == curV.dim(2) ? concatenated([curV, values], axis: 2)
                    : (prefixLen > 0 ? concatenated([curV[0..., 0..., ..<prefixLen, 0...], values], axis: 2) : values)
                if nextK.dim(2) > ringSize {
                    let drop = nextK.dim(2) - ringSize
                    linearStarts[layer] = base + drop
                    nextK = nextK[0..., 0..., drop..., 0...]
                    nextV = nextV[0..., 0..., drop..., 0...]
                }
                linearKeys[layer] = nextK
                linearValues[layer] = nextV
                return
            }
            flushLayerToRing(layer)
        } else if startPos >= floor, offset == 0 || startPos == floor {
            linearStarts[layer] = startPos
            linearKeys[layer] = keys
            linearValues[layer] = values
            return
        }
        writeSlotRowsToRing(
            layer: layer,
            keys: keys[0].transposed(1, 0, 2),
            values: values[0].transposed(1, 0, 2),
            startPos: startPos
        )
    }

    public func writeSlotRows(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        guard layer >= 0, layer < layerCount else { return }
        let count = keys.dim(0)
        guard count > 0 else { return }
        if count > ringSize {
            let skip = count - ringSize
            writeSlotRows(layer: layer, keys: keys[skip...], values: values[skip...], startPos: startPos + skip)
            return
        }
        let keyRows = keys.reshaped(count, kvHeads, headDim).transposed(1, 0, 2).expandedDimensions(axis: 0)
        let valueRows = values.reshaped(count, kvHeads, headDim).transposed(1, 0, 2).expandedDimensions(axis: 0)
        writeLinearRows(layer: layer, keys: keyRows, values: valueRows, startPos: startPos)
    }

    private func writeSlotRowsToRing(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        let count = keys.dim(0)
        guard count > 0 else { return }
        let posArray = MLXArray((startPos ..< (startPos + count)).map { Int32($0) })
        let kF32 = keys.asType(.float32).reshaped(count, kvHeads, headDim)
        let vF32 = values.asType(.float32).reshaped(count, kvHeads, headDim)
        if let scatteredK = DFlash2MetalKernels.scatterRingRows(
            existing: keysRing[layer], updates: kF32, positions: posArray, ringSize: ringSize
        ), let scatteredV = DFlash2MetalKernels.scatterRingRows(
            existing: valuesRing[layer], updates: vF32, positions: posArray, ringSize: ringSize
        ) {
            keysRing[layer] = scatteredK
            valuesRing[layer] = scatteredV
            return
        }
        let slots = (0 ..< count).map { Int32((startPos + $0) % ringSize) }
        let slotIdx = MLXArray(slots)
        let zeroK = MLXArray.zeros([count, kvHeads, headDim], dtype: .float32)
        let zeroV = MLXArray.zeros([count, kvHeads, headDim], dtype: .float32)
        let clearedK = keysRing[layer].at[slotIdx].multiply(zeroK)
        let clearedV = valuesRing[layer].at[slotIdx].multiply(zeroV)
        keysRing[layer] = clearedK.at[slotIdx].add(kF32)
        valuesRing[layer] = clearedV.at[slotIdx].add(vF32)
    }
}

extension DFlashRingKVCache {
    public func writeRowLog(hiddenNormRows: MLXArray, startPos: Int) {
        let count = hiddenNormRows.dim(0)
        guard count > 0, hiddenNormRows.dim(-1) == hiddenSize else { return }
        let skip = max(0, count - ringSize)
        let rowsF16 = hiddenNormRows[skip...].asType(.float16).reshaped(count - skip, hiddenSize)
        pendingRowLog.append((startPos: startPos + skip, rows: rowsF16))
        if pendingRowLog.count > 256 {
            flushRowLogToRing()
        }
    }

    private func writeRowLogToRing(rowsF16: MLXArray, startPos: Int) {
        let count = rowsF16.dim(0)
        let posArray = MLXArray((startPos ..< (startPos + count)).map { Int32($0) })
        if let scattered = DFlash2MetalKernels.scatterRingRows(
            existing: compactRowLog, updates: rowsF16, positions: posArray, ringSize: ringSize
        ) {
            compactRowLog = scattered
            return
        }
        let slots = MLXArray((0 ..< count).map { Int32((startPos + $0) % ringSize) })
        let zeros = MLXArray.zeros([count, hiddenSize], dtype: .float16)
        compactRowLog = compactRowLog.at[slots].multiply(zeros).at[slots].add(rowsF16)
    }

    public func gatherRowLog(startPos: Int, count: Int) -> MLXArray {
        flushRowLogToRing()
        guard count > 0 else { return MLXArray.zeros([0, hiddenSize], dtype: .float16) }
        let posArray = MLXArray((startPos ..< (startPos + count)).map { Int32($0) })
        if let gathered = DFlash2MetalKernels.gatherRingRows(
            log: compactRowLog, positions: posArray, ringSize: ringSize
        ) {
            return gathered
        }
        let slots = MLXArray((0 ..< count).map { Int32((startPos + $0) % ringSize) })
        return compactRowLog.take(slots, axis: 0)
    }

    public func validLowerBound(anchorPos: Int, floorOverride: Int? = nil) -> Int {
        let activeFloor = max(floor, floorOverride ?? 0)
        return max(max(0, anchorPos - (window - 1)), activeFloor)
    }

    public func readWindowedKV(
        layer: Int,
        anchorPos: Int,
        floorOverride: Int? = nil
    ) -> (keys: MLXArray, values: MLXArray) {
        guard layer >= 0, layer < layerCount else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32),
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32)
            )
        }
        let lo = validLowerBound(anchorPos: anchorPos, floorOverride: floorOverride)
        let nctx = max(0, anchorPos - lo)
        guard nctx > 0 else {
            return (
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32),
                MLXArray.zeros([1, kvHeads, 0, headDim], dtype: .float32)
            )
        }
        if let linK = linearKeys[layer], let linV = linearValues[layer] {
            let base = linearStarts[layer]
            let end = base + linK.dim(2)
            if lo >= base, anchorPos <= end {
                return (
                    linK[0..., 0..., (lo - base) ..< (anchorPos - base), 0...],
                    linV[0..., 0..., (lo - base) ..< (anchorPos - base), 0...]
                )
            }
            flushLayerToRing(layer)
        }
        let posArray = MLXArray((lo ..< anchorPos).map { Int32($0) })
        let kFlat = DFlash2MetalKernels.gatherRingRows(log: keysRing[layer], positions: posArray, ringSize: ringSize)
            ?? keysRing[layer].take(MLXArray((lo ..< anchorPos).map { Int32($0 % ringSize) }), axis: 0)
        let vFlat = DFlash2MetalKernels.gatherRingRows(log: valuesRing[layer], positions: posArray, ringSize: ringSize)
            ?? valuesRing[layer].take(MLXArray((lo ..< anchorPos).map { Int32($0 % ringSize) }), axis: 0)
        let kRows = kFlat.reshaped(nctx, kvHeads, headDim)
        let vRows = vFlat.reshaped(nctx, kvHeads, headDim)
        return (
            kRows.transposed(1, 0, 2).expandedDimensions(axis: 0),
            vRows.transposed(1, 0, 2).expandedDimensions(axis: 0)
        )
    }

    public func advancePosition(to newPosition: Int) {
        offset = max(offset, newPosition)
    }

    public func resetForLineage(floor: Int, position: Int) {
        self.floor = max(0, floor)
        self.offset = max(0, position)
    }

    public static func ropeTable(positions: [Int], headDim: Int, theta: Float) -> MLXArray {
        let half = max(1, headDim / 2)
        var table = [Float](repeating: 0, count: positions.count * 2 * half)
        let twoPi = 2.0 * Double.pi
        for (r, pos) in positions.enumerated() {
            for i in 0 ..< half {
                let inv = pow(Double(theta), -Double(2 * i) / Double(headDim))
                var ang = Double(pos) * inv
                ang -= twoPi * (ang / twoPi).rounded()
                table[(r * 2) * half + i] = Float(cos(ang))
                table[(r * 2 + 1) * half + i] = Float(sin(ang))
            }
        }
        return MLXArray(table, [positions.count, 2, half])
    }
}
