import BasaltCore
import MLX
import MLXLMCommon

final class BatchRotatingKVCache: KVCache {
    private var keys: MLXArray?
    private var values: MLXArray?
    private(set) var leftPadding: [Int] = []
    private(set) var positions: [Int] = []
    private(set) var idx = 0
    private(set) var wrapped = false
    let window: Int
    let step = 256
    private static let maximumInitialPosition = Int(Int32.max) - GenerationRequest.maximumTokens

    init(window: Int) {
        self.window = min(max(1, window), Int(Int32.max))
    }

    static func admits(_ layer: KVCache) -> Bool {
        type(of: layer) == RotatingKVCache.self && layer.metaState.first == "0"
            && (0 ... maximumInitialPosition).contains(layer.offset)
    }

    var offset: Int { positions.max() ?? 0 }
    var maxSize: Int? { window }
    var isTrimmable: Bool { false }

    var ropeOffset: RoPEOffset {
        guard let first = positions.first else { return .scalar(0) }
        if positions.allSatisfy({ $0 == first }) { return .scalar(first) }
        return .batch(MLXArray(positions.map(Int32.init)))
    }

    private var live: Int { wrapped ? keys?.dim(2) ?? 0 : idx }

    func innerState() -> [MLXArray] { [keys, values].compactMap { $0 } }

    private var pendingRestore: BatchCacheSnapshot.Part?

    var state: [MLXArray] {
        get { innerState().map { $0[.ellipsis, ..<live, 0...] } }
        set { restore(.tensors(newValue)) }
    }

    var metaState: [String] {
        get {
            ["rotating", String(live), String(window), String(idx), String(wrapped)]
                + leftPadding.map(String.init) + positions.map(String.init)
        }
        set { restore(.metadata(newValue)) }
    }

    func trim(_ n: Int) -> Int { 0 }

    func copy() -> any KVCache {
        let copy = BatchRotatingKVCache(window: window)
        copy.keys = keys?[.ellipsis, ..<live, 0...]
        copy.values = values?[.ellipsis, ..<live, 0...]
        copy.leftPadding = leftPadding
        copy.positions = positions
        copy.idx = idx
        copy.wrapped = wrapped
        return copy
    }

    private func restore(_ part: BatchCacheSnapshot.Part) {
        guard let snapshot = BatchCacheSnapshot.receive(part, pending: &pendingRestore), snapshot.dense else { return }
        if snapshot.tensors.isEmpty && snapshot.metadata.isEmpty {
            filter(rows: [])
            return
        }
        let length = snapshot.length
        let metadata = snapshot.metadata
        guard metadata.count >= 5, let cursor = Int(metadata[3]), let rotated = Bool(metadata[4]),
              rotated ? (length == window && (1 ... window).contains(cursor)) : cursor == length,
              let padding = snapshot.padding(
                  after: ["rotating", String(length), String(window), String(cursor), String(rotated)],
                  withPositions: true)
        else { return }
        let absolute = metadata.suffix(snapshot.rows).compactMap(Int.init)
        guard absolute.count == snapshot.rows, zip(absolute, padding).allSatisfy({
            $0 >= length - $1 && $0 <= Self.maximumInitialPosition
        }) else { return }
        keys = snapshot.tensors.first
        values = snapshot.tensors.last
        leftPadding = padding
        positions = absolute
        idx = cursor
        wrapped = rotated
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n > 1 {
            return makeMultiTokenMask(n: n, windowSize: windowSize)
        }
        let excess = (!wrapped && idx > window) ? (idx - window) : 0
        let wraps = wrapped || idx >= window
        let rows = leftPadding.isEmpty ? [0] : leftPadding
        let padding = wraps ? rows.map { max($0 - excess - 1, 0) } : rows
        guard returnArray || padding.contains(where: { $0 > 0 }) else { return .none }
        let length = wraps ? window : idx + 1
        let oldest = wraps ? (((idx >= window ? 0 : idx) + 1) % window) : 0
        let age = MLXArray((0 ..< length).map { Int32(($0 - oldest + length) % length) })
        return .array(age .>= MLXArray(padding.map(Int32.init)).reshaped(-1, 1, 1, 1))
    }

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        pendingRestore = nil
        let count = newKeys.dim(2)
        guard count > 0 else {
            guard let keys, let values else { return (newKeys, newValues) }
            return (keys[.ellipsis, ..<live, 0...], values[.ellipsis, ..<live, 0...])
        }
        guard var keys, var values else {
            let kept = min(count, window)
            let batch = newKeys.dim(0)
            self.keys = newKeys[.ellipsis, (count - kept)..., 0...]
            self.values = newValues[.ellipsis, (count - kept)..., 0...]
            leftPadding = Array(repeating: 0, count: batch)
            positions = Array(repeating: count, count: batch)
            idx = kept
            wrapped = count > window
            return (newKeys, newValues)
        }
        if count > 1 {
            return updateMultiToken(keys: keys, values: values, newKeys: newKeys, newValues: newValues)
        }
        if !wrapped, idx > window {
            let excess = idx - window
            keys = keys[.ellipsis, excess..., 0...]
            values = values[.ellipsis, excess..., 0...]
            leftPadding = leftPadding.map { max($0 - excess, 0) }
            idx = window
        }
        if !wrapped, idx == keys.dim(2), idx < window {
            let room = min(step, window - idx)
            keys = Self.padded(keys, left: 0, right: room)
            values = Self.padded(values, left: 0, right: room)
        }
        if idx == window {
            idx = 0
            wrapped = true
        }
        if wrapped { leftPadding = leftPadding.map { max($0 - 1, 0) } }
        keys[.ellipsis, idx ..< idx + 1, 0...] = newKeys
        values[.ellipsis, idx ..< idx + 1, 0...] = newValues
        idx += 1
        positions = positions.map { $0 + 1 }
        self.keys = keys
        self.values = values
        guard !wrapped, idx < keys.dim(2) else { return (keys, values) }
        return (keys[.ellipsis, ..<idx, 0...], values[.ellipsis, ..<idx, 0...])
    }

    func append(_ joining: [RotatingKVCache]) {
        pendingRestore = nil
        guard !joining.isEmpty else { return }
        var rows: [[MLXArray]] = []
        var joinedPositions: [Int] = []
        if let keys, let values { rows.append(Self.temporal([keys, values], idx: idx, wrapped: wrapped)) }
        for row in joining {
            let meta = row.metaState
            let state = row.state
            guard meta.count >= 5, state.count == 2, let index = Int(meta[4]) else { return }
            let ordered = Self.temporal(state, idx: index, wrapped: meta.count > 6 && meta[6] == "true")
            let kept = min(ordered[0].dim(2), window)
            rows.append(ordered.map { $0[.ellipsis, ($0.dim(2) - kept)..., 0...] })
            joinedPositions.append(row.offset)
        }
        positions += joinedPositions
        let lengths = rows.map { $0[0].dim(2) }
        let width = lengths.max() ?? 0
        if keys != nil { leftPadding = leftPadding.map { $0 + width - lengths[0] } }
        leftPadding += lengths.suffix(joining.count).map { width - $0 }
        keys = concatenated(zip(rows, lengths).map { Self.padded($0[0], left: width - $1, right: 0) }, axis: 0)
        values = concatenated(zip(rows, lengths).map { Self.padded($0[1], left: width - $1, right: 0) }, axis: 0)
        idx = width
        wrapped = false
    }

    func filter(rows kept: [Int]) {
        pendingRestore = nil
        guard let keys, let values, !kept.isEmpty else {
            self.keys = nil
            self.values = nil
            leftPadding = []
            positions = []
            idx = 0
            wrapped = false
            return
        }
        let index = MLXArray(kept.map(Int32.init))
        leftPadding = kept.map { leftPadding[$0] }
        positions = kept.map { positions[$0] }
        let unused = leftPadding.min() ?? 0
        guard unused > 0 else {
            self.keys = keys[index]
            self.values = values[index]
            return
        }
        let ordered = Self.temporal([keys[index], values[index]], idx: idx, wrapped: wrapped)
        idx = live - unused
        self.keys = ordered[0][.ellipsis, unused..., 0...]
        self.values = ordered[1][.ellipsis, unused..., 0...]
        wrapped = false
        leftPadding = leftPadding.map { $0 - unused }
    }

    private static func temporal(_ arrays: [MLXArray], idx: Int, wrapped: Bool) -> [MLXArray] {
        guard wrapped else { return arrays.map { $0[.ellipsis, ..<idx, 0...] } }
        guard idx < arrays[0].dim(2) else { return arrays }
        return arrays.map { concatenated([$0[.ellipsis, idx..., 0...], $0[.ellipsis, ..<idx, 0...]], axis: 2) }
    }

    private static func padded(_ array: MLXArray, left: Int, right: Int) -> MLXArray {
        guard left > 0 || right > 0 else { return array }
        return MLX.padded(array, widths: [0, 0, IntOrPair((left, right)), 0])
    }
}

extension BatchRotatingKVCache {
    func makeMultiTokenMask(n: Int, windowSize: Int?) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let currentLive = live
        let kept = min(max(0, window - 1), currentLive)
        let trimSize = max(0, currentLive - kept)
        let totalKeys = kept + n
        let actualWindow = min(totalKeys, max(1, windowSize ?? window))
        let padding = leftPadding.isEmpty ? [0] : leftPadding.map { max($0 - trimSize, 0) }
        let qPos = MLXArray(Int32(kept) ..< Int32(kept + n)).reshaped(1, 1, n, 1)
        let kPos = MLXArray(Int32(0) ..< Int32(totalKeys)).reshaped(1, 1, 1, totalKeys)
        let padArr = MLXArray(padding.map(Int32.init)).reshaped(-1, 1, 1, 1)
        let mask = (kPos .<= qPos) & (kPos .> (qPos - Int32(actualWindow))) & (kPos .>= padArr)
        return .array(mask)
    }

    func updateMultiToken(
        keys: MLXArray, values: MLXArray, newKeys: MLXArray, newValues: MLXArray
    ) -> (MLXArray, MLXArray) {
        let ordered = Self.temporal([keys, values], idx: idx, wrapped: wrapped)
        let currentLive = ordered[0].dim(2)
        let maxKept = max(0, window - 1)
        let trimSize = max(0, currentLive - maxKept)
        let keptK = trimSize > 0 ? ordered[0][.ellipsis, trimSize..., 0...] : ordered[0]
        let keptV = trimSize > 0 ? ordered[1][.ellipsis, trimSize..., 0...] : ordered[1]
        let combinedK = concatenated([keptK, newKeys], axis: 2)
        let combinedV = concatenated([keptV, newValues], axis: 2)
        leftPadding = leftPadding.map { max($0 - trimSize, 0) }
        let added = newKeys.dim(2)
        positions = positions.map { $0 + added }
        self.keys = combinedK
        self.values = combinedV
        idx = combinedK.dim(2)
        wrapped = false
        return (combinedK, combinedV)
    }
}
