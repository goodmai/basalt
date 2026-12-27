import Foundation
import MLX
import MLXLMCommon

public final class DFlashRingKVCache: KVCache, Evaluatable {
    public static let defaultRingSize = 2064
    public static let defaultWindow = 2048
    package static let maxRingSize = 1_048_576
    static let growthStep = 256
    static let tailReserve = 32

    public let layerCount: Int
    public let ringSize: Int
    public let kvHeads: Int
    public let headDim: Int
    public let hiddenSize: Int
    public let window: Int
    public let fullAttentionLayers: Set<Int>

    var keysRingStorage: [MLXArray]?
    var valuesRingStorage: [MLXArray]?
    var compactRowLogStorage: MLXArray?
    var linearKeysBuf: [MLXArray?]
    var linearValuesBuf: [MLXArray?]
    var linearStarts: [Int]
    var linearLengths: [Int]
    var pendingFullStarts: [Int: Int] = [:]
    var pendingRowLog: [(startPos: Int, rows: MLXArray)] = []
    public var floor: Int
    public var offset: Int
    public var nextPosition: Int { offset }
    public var maxSize: Int? { fullAttentionLayers.count == layerCount ? nil : window }
    public var isTrimmable: Bool { true }

    public var keysRing: [MLXArray] { ensureKeysRing() }
    public var valuesRing: [MLXArray] { ensureValuesRing() }
    public var compactRowLog: MLXArray { ensureCompactRowLog() }

    public struct Configuration: Sendable {
        public let layers: Int
        public let ringSize: Int
        public let kvHeads: Int
        public let headDim: Int
        public let hiddenSize: Int
        public let window: Int
        public var floor: Int = 0
        public var offset: Int = 0
        public var fullAttentionLayers: Set<Int> = []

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
        let safeRing = max(2, min(config.ringSize, Self.maxRingSize))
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
        self.fullAttentionLayers = Set(config.fullAttentionLayers.filter { $0 >= 0 && $0 < safeLayers })
        self.floor = max(0, config.floor)
        self.offset = max(0, config.offset)
        self.linearKeysBuf = Array(repeating: nil, count: safeLayers)
        self.linearValuesBuf = Array(repeating: nil, count: safeLayers)
        self.linearStarts = Array(repeating: 0, count: safeLayers)
        self.linearLengths = Array(repeating: 0, count: safeLayers)
    }

    var liveArraysWithoutFlushing: [MLXArray] {
        var out: [MLXArray] = []
        out.reserveCapacity(layerCount * 2 + pendingRowLog.count)
        for idx in 0 ..< layerCount {
            if let k = linearKeysBuf[idx], let v = linearValuesBuf[idx] {
                out.append(k)
                out.append(v)
            } else if let kRing = keysRingStorage, let vRing = valuesRingStorage {
                out.append(kRing[idx])
                out.append(vRing[idx])
            }
        }
        for item in pendingRowLog { out.append(item.rows) }
        return out
    }

    public var state: [MLXArray] {
        get {
            serializeStateArrays()
        }
        set {
            restoreStateArrays(newValue)
        }
    }

    public var metaState: [String] {
        get {
            ["\(ringSize)", "\(window)", "\(floor)", "\(offset)", "\(hiddenSize)", encodedFullStarts()]
        }
        set {
            if newValue.count >= 4 {
                floor = Int(newValue[2]) ?? floor
                offset = Int(newValue[3]) ?? offset
            }
            if newValue.count >= 6 {
                applyEncodedFullStarts(newValue[5])
            }
        }
    }

    public func innerState() -> [MLXArray] {
        liveArraysWithoutFlushing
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
        cfg.fullAttentionLayers = fullAttentionLayers
        let cloned = DFlashRingKVCache(cfg)
        cloned.linearKeysBuf = linearKeysBuf.map { $0.map { contiguous($0) } }
        cloned.linearValuesBuf = linearValuesBuf.map { $0.map { contiguous($0) } }
        cloned.linearStarts = linearStarts
        cloned.linearLengths = linearLengths
        cloned.pendingFullStarts = pendingFullStarts
        cloned.keysRingStorage = keysRingStorage?.map { contiguous($0) }
        cloned.valuesRingStorage = valuesRingStorage?.map { contiguous($0) }
        cloned.compactRowLogStorage = compactRowLogStorage.map { contiguous($0) }
        cloned.pendingRowLog = pendingRowLog.map { (startPos: $0.startPos, rows: contiguous($0.rows)) }
        return cloned
    }
}

extension DFlashRingKVCache {
    func ensureKeysRing() -> [MLXArray] {
        if let existing = keysRingStorage { return existing }
        let created = (0 ..< layerCount).map { _ in
            MLXArray.zeros([ringSize, kvHeads, headDim], dtype: .float32)
        }
        keysRingStorage = created
        return created
    }

    func ensureValuesRing() -> [MLXArray] {
        if let existing = valuesRingStorage { return existing }
        let created = (0 ..< layerCount).map { _ in
            MLXArray.zeros([ringSize, kvHeads, headDim], dtype: .float32)
        }
        valuesRingStorage = created
        return created
    }

    func ensureCompactRowLog() -> MLXArray {
        if let existing = compactRowLogStorage { return existing }
        let created = MLXArray.zeros([ringSize, hiddenSize], dtype: .float16)
        compactRowLogStorage = created
        return created
    }

    func clearFastLinearState() {
        for idx in 0 ..< layerCount {
            linearKeysBuf[idx] = nil
            linearValuesBuf[idx] = nil
            linearStarts[idx] = 0
            linearLengths[idx] = 0
        }
        pendingRowLog.removeAll(keepingCapacity: true)
    }

    func flushLayerToRing(_ layer: Int) {
        guard let bufK = linearKeysBuf[layer], let bufV = linearValuesBuf[layer] else { return }
        let len = linearLengths[layer]
        let base = linearStarts[layer]
        linearKeysBuf[layer] = nil
        linearValuesBuf[layer] = nil
        linearStarts[layer] = 0
        linearLengths[layer] = 0
        guard len > 0 else { return }
        let keepStart = max(0, len - ringSize)
        let kRows = bufK[0, 0..., keepStart ..< len, 0...].transposed(1, 0, 2)
        let vRows = bufV[0, 0..., keepStart ..< len, 0...].transposed(1, 0, 2)
        writeSlotRowsToRing(layer: layer, keys: kRows, values: vRows, startPos: base + keepStart)
    }

    func flushRowLogToRing() {
        guard !pendingRowLog.isEmpty else { return }
        let merged = Self.coalesceRowLogRuns(pendingRowLog)
        pendingRowLog.removeAll(keepingCapacity: true)
        for item in merged {
            writeRowLogToRing(rowsF16: item.rows, startPos: item.startPos)
        }
    }

    func flushAllToRing() {
        for idx in 0 ..< layerCount { flushLayerToRing(idx) }
        flushRowLogToRing()
    }

    public func writeSlotRows(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        guard layer >= 0, layer < layerCount else { return }
        let count = keys.dim(0)
        guard count > 0 else { return }
        if !fullAttentionLayers.contains(layer), count > ringSize {
            let skip = count - ringSize
            writeSlotRows(layer: layer, keys: keys[skip...], values: values[skip...], startPos: startPos + skip)
            return
        }
        let keyRows = keys.reshaped(count, kvHeads, headDim).transposed(1, 0, 2).expandedDimensions(axis: 0)
        let valueRows = values.reshaped(count, kvHeads, headDim).transposed(1, 0, 2).expandedDimensions(axis: 0)
        writeLinearRows(layer: layer, keys: keyRows, values: valueRows, startPos: startPos)
    }

    func writeSlotRowsToRing(layer: Int, keys: MLXArray, values: MLXArray, startPos: Int) {
        let count = keys.dim(0)
        guard count > 0 else { return }
        var kRing = ensureKeysRing()
        var vRing = ensureValuesRing()
        let posArray = MLXArray((startPos ..< (startPos + count)).map { Int32($0) })
        let kF32 = keys.asType(.float32).reshaped(count, kvHeads, headDim)
        let vF32 = values.asType(.float32).reshaped(count, kvHeads, headDim)
        if let scatteredK = DFlash2MetalKernels.scatterRingRows(
            existing: kRing[layer], updates: kF32, positions: posArray, ringSize: ringSize
        ), let scatteredV = DFlash2MetalKernels.scatterRingRows(
            existing: vRing[layer], updates: vF32, positions: posArray, ringSize: ringSize
        ) {
            kRing[layer] = scatteredK
            vRing[layer] = scatteredV
            keysRingStorage = kRing
            valuesRingStorage = vRing
            return
        }
        let slots = (0 ..< count).map { Int32((startPos + $0) % ringSize) }
        let slotIdx = MLXArray(slots)
        let zeroK = MLXArray.zeros([count, kvHeads, headDim], dtype: .float32)
        let zeroV = MLXArray.zeros([count, kvHeads, headDim], dtype: .float32)
        kRing[layer] = kRing[layer].at[slotIdx].multiply(zeroK).at[slotIdx].add(kF32)
        vRing[layer] = vRing[layer].at[slotIdx].multiply(zeroV).at[slotIdx].add(vF32)
        keysRingStorage = kRing
        valuesRingStorage = vRing
    }
}

extension DFlashRingKVCache {
    public func writeRowLog(hiddenNormRows: MLXArray, startPos: Int) {
        let count = hiddenNormRows.dim(0)
        guard count > 0, hiddenNormRows.dim(-1) == hiddenSize else { return }
        let skip = max(0, count - ringSize)
        let kept = count - skip
        let rowsF16 = hiddenNormRows[skip...].asType(.float16).reshaped(kept, hiddenSize)
        let itemStart = startPos + skip
        pendingRowLog.append((startPos: itemStart, rows: rowsF16))
        let cutoff = itemStart + kept - ringSize
        if cutoff > 0 {
            trimPendingRowLog(cutoff: cutoff)
        }
        let totalPending = pendingRowLog.reduce(0) { $0 + $1.rows.dim(0) }
        if pendingRowLog.count > 64 || totalPending > ringSize {
            pendingRowLog = Self.coalesceRowLogRuns(pendingRowLog)
            if cutoff > 0 {
                trimPendingRowLog(cutoff: cutoff)
            }
            if pendingRowLog.reduce(0, { $0 + $1.rows.dim(0) }) > ringSize || pendingRowLog.count > 64 {
                flushRowLogToRing()
            }
        }
    }

    private func trimPendingRowLog(cutoff: Int) {
        var kept: [(startPos: Int, rows: MLXArray)] = []
        kept.reserveCapacity(pendingRowLog.count)
        for item in pendingRowLog {
            let len = item.rows.dim(0)
            let end = item.startPos + len
            if end <= cutoff { continue }
            if item.startPos < cutoff {
                let trim = cutoff - item.startPos
                kept.append((startPos: cutoff, rows: contiguous(item.rows[trim...])))
            } else {
                kept.append(item)
            }
        }
        pendingRowLog = kept
    }

    static func coalesceRowLogRuns(
        _ items: [(startPos: Int, rows: MLXArray)]
    ) -> [(startPos: Int, rows: MLXArray)] {
        guard items.count > 1 else { return items }
        var runs: [(startPos: Int, parts: [MLXArray], endPos: Int)] = []
        for item in items {
            let len = item.rows.dim(0)
            if let lastIdx = runs.indices.last, runs[lastIdx].endPos == item.startPos {
                runs[lastIdx].parts.append(item.rows)
                runs[lastIdx].endPos += len
            } else {
                runs.append((startPos: item.startPos, parts: [item.rows], endPos: item.startPos + len))
            }
        }
        return runs.map { run in
            let merged = run.parts.count == 1 ? run.parts[0] : concatenated(run.parts, axis: 0)
            return (startPos: run.startPos, rows: merged)
        }
    }

    func writeRowLogToRing(rowsF16: MLXArray, startPos: Int) {
        let count = rowsF16.dim(0)
        let skip = max(0, count - ringSize)
        let sliced = skip > 0 ? rowsF16[skip...] : rowsF16
        let effStart = startPos + skip
        let effCount = sliced.dim(0)
        guard effCount > 0 else { return }
        let log = ensureCompactRowLog()
        let posArray = MLXArray((effStart ..< (effStart + effCount)).map { Int32($0) })
        if let scattered = DFlash2MetalKernels.scatterRingRows(
            existing: log, updates: sliced, positions: posArray, ringSize: ringSize
        ) {
            compactRowLogStorage = scattered
            return
        }
        let slots = MLXArray((0 ..< effCount).map { Int32((effStart + $0) % ringSize) })
        let zeros = MLXArray.zeros([effCount, hiddenSize], dtype: .float16)
        compactRowLogStorage = log.at[slots].multiply(zeros).at[slots].add(sliced)
    }

    public func gatherRowLog(startPos: Int, count: Int) -> MLXArray {
        flushRowLogToRing()
        guard count > 0 else { return MLXArray.zeros([0, hiddenSize], dtype: .float16) }
        let log = ensureCompactRowLog()
        let posArray = MLXArray((startPos ..< (startPos + count)).map { Int32($0) })
        if let gathered = DFlash2MetalKernels.gatherRingRows(
            log: log, positions: posArray, ringSize: ringSize
        ) {
            return gathered
        }
        let slots = MLXArray((0 ..< count).map { Int32((startPos + $0) % ringSize) })
        return log.take(slots, axis: 0)
    }

    public func validLowerBound(anchorPos: Int, floorOverride: Int? = nil) -> Int {
        let activeFloor = max(floor, floorOverride ?? 0)
        return max(max(0, anchorPos - (window - 1)), activeFloor)
    }

    package func lowerBound(layer: Int, anchorPos: Int, floorOverride: Int? = nil) -> Int {
        if fullAttentionLayers.contains(layer),
           layer >= 0, layer < layerCount,
           linearKeysBuf[layer] != nil
        {
            return max(linearStarts[layer], max(0, max(floor, floorOverride ?? 0)))
        }
        return validLowerBound(anchorPos: anchorPos, floorOverride: floorOverride)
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
