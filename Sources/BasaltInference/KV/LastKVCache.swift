import BasaltCore
import MLX
import MLXLMCommon

package final class LastKVSequenceCache {
    private static let maxLayers = 1 << 16

    private struct TrimBroadcast {
        let requested: Int
        let trimmed: Int
        var layers: Set<Int>
    }

    private struct CopyBroadcast {
        weak var clone: LastKVSequenceCache?
        var nextLayer: Int
    }

    package let numLayers: Int
    package let chunkSize: Int
    package private(set) var seenTokens: Int = 0
    package private(set) var deepKeys: MLXArray?
    package private(set) var deepValues: MLXArray?
    package private(set) var previousKeys: [MLXArray?]
    package private(set) var previousValues: [MLXArray?]
    package private(set) var currentKeys: [MLXArray?]
    package private(set) var currentValues: [MLXArray?]

    private var activeTrim: TrimBroadcast?
    private var activeCopy: CopyBroadcast?

    private init(uncheckedNumLayers: Int, chunkSize: Int) {
        self.numLayers = uncheckedNumLayers
        self.chunkSize = chunkSize
        self.previousKeys = Array(repeating: nil, count: uncheckedNumLayers)
        self.previousValues = Array(repeating: nil, count: uncheckedNumLayers)
        self.currentKeys = Array(repeating: nil, count: uncheckedNumLayers)
        self.currentValues = Array(repeating: nil, count: uncheckedNumLayers)
    }

    package init(configuration: LastKVConfiguration) {
        let layers = configuration.numHiddenLayers
        self.numLayers = layers
        self.chunkSize = configuration.chunkSize
        self.previousKeys = Array(repeating: nil, count: layers)
        self.previousValues = Array(repeating: nil, count: layers)
        self.currentKeys = Array(repeating: nil, count: layers)
        self.currentValues = Array(repeating: nil, count: layers)
    }

    package init(numLayers: Int, chunkSize: Int) throws(BasaltError) {
        guard (1 ... Self.maxLayers).contains(numLayers),
              (1 ... Int(Int32.max)).contains(chunkSize) else {
            throw .invalidRequestStructure(
                details: "LastKVSequenceCache requires numLayers in 1...\(Self.maxLayers) and chunkSize in 1...\(Int32.max)"
            )
        }
        self.numLayers = numLayers
        self.chunkSize = chunkSize
        self.previousKeys = Array(repeating: nil, count: numLayers)
        self.previousValues = Array(repeating: nil, count: numLayers)
        self.currentKeys = Array(repeating: nil, count: numLayers)
        self.currentValues = Array(repeating: nil, count: numLayers)
    }

    package func appendCurrent(
        layerIndex: Int,
        keys: MLXArray,
        values: MLXArray
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray) {
        try validateIncoming(layerIndex: layerIndex, keys: keys, values: values)
        invalidateBroadcasts()
        let updatedKeys: MLXArray
        let updatedValues: MLXArray
        if let existingKeys = currentKeys[layerIndex], let existingValues = currentValues[layerIndex] {
            updatedKeys = concatenated([existingKeys, keys], axis: 2)
            updatedValues = concatenated([existingValues, values], axis: 2)
        } else {
            updatedKeys = keys
            updatedValues = values
        }
        currentKeys[layerIndex] = updatedKeys
        currentValues[layerIndex] = updatedValues
        return (keys: updatedKeys, values: updatedValues)
    }

    package func advanceAndCommitIfBoundary(tokens: Int) throws(BasaltError) -> Bool {
        let activeBefore = seenTokens % chunkSize
        guard tokens > 0,
              tokens <= chunkSize - activeBefore,
              seenTokens <= Int.max - tokens else {
            throw .invalidRequestStructure(
                details: "LastKV advance \(tokens) invalid for seenTokens=\(seenTokens), chunkSize=\(chunkSize)"
            )
        }
        let expectedActive = activeBefore + tokens
        try validateCurrentChunkLength(expectedActive)
        let commitsBoundary = expectedActive == chunkSize
        if commitsBoundary {
            try validateBoundaryCommitShapes()
        }
        invalidateBroadcasts()
        seenTokens += tokens
        guard commitsBoundary else { return false }
        commitBoundaryChunk()
        return true
    }

    package func olderDeepSlice() -> (keys: MLXArray, values: MLXArray)? {
        guard let deepK = deepKeys, let deepV = deepValues else { return nil }
        let deepLen = deepK.dim(2)
        guard deepLen > chunkSize else { return nil }
        let olderLen = deepLen - chunkSize
        return (
            keys: deepK[0..., 0..., 0 ..< olderLen, 0...],
            values: deepV[0..., 0..., 0 ..< olderLen, 0...]
        )
    }

    package func previousDeepSlice() -> (keys: MLXArray, values: MLXArray)? {
        guard let deepK = deepKeys, let deepV = deepValues else { return nil }
        let deepLen = deepK.dim(2)
        guard deepLen >= chunkSize else { return nil }
        if deepLen == chunkSize {
            return (keys: deepK, values: deepV)
        }
        let start = deepLen - chunkSize
        return (
            keys: deepK[0..., 0..., start ..< deepLen, 0...],
            values: deepV[0..., 0..., start ..< deepLen, 0...]
        )
    }

    @discardableResult
    package func trimWithinActiveChunk(_ count: Int) -> Int {
        let active = seenTokens % chunkSize
        guard count > 0, count <= active, hasConsistentActiveChunk(length: active) else { return 0 }
        invalidateBroadcasts()
        let remaining = active - count
        if remaining == 0 {
            currentKeys = Array(repeating: nil, count: numLayers)
            currentValues = Array(repeating: nil, count: numLayers)
        } else {
            for layer in 0 ..< numLayers {
                if let curK = currentKeys[layer], let curV = currentValues[layer] {
                    currentKeys[layer] = curK[0..., 0..., 0 ..< remaining, 0...]
                    currentValues[layer] = curV[0..., 0..., 0 ..< remaining, 0...]
                }
            }
        }
        seenTokens -= count
        return count
    }

    package func reorder(beamIndices: MLXArray) throws(BasaltError) {
        guard let reference = deepKeys ?? currentKeys.lazy.compactMap({ $0 }).first else { return }
        let batch = Int64(reference.dim(0))
        guard beamIndices.ndim == 1, beamIndices.size > 0, beamIndices.dtype.isInteger,
              beamIndices.asArray(Int64.self).allSatisfy({ (0 ..< batch).contains($0) }) else {
            throw .invalidRequestStructure(details: "LastKV beam indices must be a non-empty vector of valid batch rows")
        }
        invalidateBroadcasts()
        if let deepK = deepKeys { deepKeys = deepK.take(beamIndices, axis: 0) }
        if let deepV = deepValues { deepValues = deepV.take(beamIndices, axis: 0) }
        for layer in 0 ..< numLayers {
            if let prevK = previousKeys[layer] { previousKeys[layer] = prevK.take(beamIndices, axis: 0) }
            if let prevV = previousValues[layer] { previousValues[layer] = prevV.take(beamIndices, axis: 0) }
            if let curK = currentKeys[layer] { currentKeys[layer] = curK.take(beamIndices, axis: 0) }
            if let curV = currentValues[layer] { currentValues[layer] = curV.take(beamIndices, axis: 0) }
        }
    }

    package func physicalRowCount(aliasedLastPrevious: Bool = false) -> Int {
        let deepRows = deepKeys?.dim(2) ?? 0
        let previousLimit = aliasedLastPrevious ? max(0, numLayers - 1) : numLayers
        var previousRows = 0
        for layer in 0 ..< previousLimit {
            previousRows += previousKeys[layer]?.dim(2) ?? 0
        }
        var currentRows = 0
        for layer in 0 ..< numLayers {
            currentRows += currentKeys[layer]?.dim(2) ?? 0
        }
        return deepRows + previousRows + currentRows
    }

    package func copy() -> LastKVSequenceCache {
        let cloned = LastKVSequenceCache(uncheckedNumLayers: numLayers, chunkSize: chunkSize)
        cloned.seenTokens = seenTokens
        cloned.deepKeys = deepKeys
        cloned.deepValues = deepValues
        cloned.previousKeys = previousKeys
        cloned.previousValues = previousValues
        cloned.currentKeys = currentKeys
        cloned.currentValues = currentValues
        return cloned
    }

    package func makeLayerAdapters() -> [LastKVLayerCacheAdapter] {
        (0 ..< numLayers).map { LastKVLayerCacheAdapter(sequence: self, layerIndex: $0) }
    }
}

extension LastKVSequenceCache {
    func validateForForward(configuration: LastKVConfiguration) throws(BasaltError) {
        guard numLayers == configuration.numHiddenLayers, chunkSize == configuration.chunkSize else {
            throw .invalidRequestStructure(details: "LastKV cache geometry does not match model configuration")
        }
        try validateCurrentChunkLength(seenTokens % chunkSize)
    }

    private static func isValidKVShape(keys: MLXArray, values: MLXArray) -> Bool {
        guard keys.ndim == 4, values.ndim == 4 else { return false }
        let kShape = keys.shape
        let vShape = values.shape
        return kShape.allSatisfy { $0 > 0 } && vShape[3] > 0 && kShape[0 ..< 3] == vShape[0 ..< 3]
    }

    private static func matchesNonSequenceDims(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        lhs.dtype == rhs.dtype && lhs.dim(0) == rhs.dim(0) && lhs.dim(1) == rhs.dim(1) && lhs.dim(3) == rhs.dim(3)
    }

    private func invalidateBroadcasts() {
        activeTrim = nil
        activeCopy = nil
    }

    private func validateIncoming(layerIndex: Int, keys: MLXArray, values: MLXArray) throws(BasaltError) {
        guard (0 ..< numLayers).contains(layerIndex) else {
            throw .invalidRequestStructure(details: "LastKV layer index \(layerIndex) out of 0..<\(numLayers)")
        }
        guard Self.isValidKVShape(keys: keys, values: values) else {
            throw .invalidRequestStructure(details: "LastKV keys \(keys.shape) and values \(values.shape) shapes are incompatible")
        }
        let existingLen = currentKeys[layerIndex]?.dim(2) ?? 0
        guard keys.dim(2) <= chunkSize - existingLen else {
            throw .invalidRequestStructure(details: "LastKV current chunk overflow on layer \(layerIndex)")
        }
        let first = currentKeys.firstIndex { $0 != nil } ?? layerIndex
        if let refK = previousKeys[layerIndex] ?? currentKeys[first],
           let refV = previousValues[layerIndex] ?? currentValues[first] {
            guard Self.matchesNonSequenceDims(refK, keys), Self.matchesNonSequenceDims(refV, values) else {
                throw .invalidRequestStructure(details: "LastKV append shape mismatch on layer \(layerIndex)")
            }
        }
    }

    private func validateCurrentChunkLength(_ expectedLength: Int) throws(BasaltError) {
        guard hasConsistentActiveChunk(length: expectedLength) else {
            throw .invalidRequestStructure(details: "LastKV layers disagree with active length \(expectedLength)")
        }
    }

    private func validateBoundaryCommitShapes() throws(BasaltError) {
        guard let lastK = currentKeys[numLayers - 1], let lastV = currentValues[numLayers - 1] else {
            throw .invalidRequestStructure(details: "LastKV missing final-layer KV at chunk boundary")
        }
        if let deepK = deepKeys, let deepV = deepValues {
            guard Self.matchesNonSequenceDims(deepK, lastK), Self.matchesNonSequenceDims(deepV, lastV) else {
                throw .invalidRequestStructure(details: "LastKV deep history shape mismatch at chunk boundary")
            }
        }
    }

    private func hasConsistentActiveChunk(length: Int) -> Bool {
        for layer in 0 ..< numLayers {
            guard (currentKeys[layer]?.dim(2) ?? 0) == length,
                  (currentValues[layer]?.dim(2) ?? 0) == length else {
                return false
            }
        }
        return true
    }

    private func commitBoundaryChunk() {
        guard let lastK = currentKeys[numLayers - 1], let lastV = currentValues[numLayers - 1] else { return }
        if let deepK = deepKeys, let deepV = deepValues {
            deepKeys = concatenated([deepK, lastK], axis: 2)
            deepValues = concatenated([deepV, lastV], axis: 2)
        } else {
            deepKeys = lastK
            deepValues = lastV
        }
        previousKeys = currentKeys
        previousValues = currentValues
        currentKeys = Array(repeating: nil, count: numLayers)
        currentValues = Array(repeating: nil, count: numLayers)
    }

    func trimFromLayerAdapter(layerIndex: Int, count: Int) -> Int {
        guard (0 ..< numLayers).contains(layerIndex) else { return 0 }
        if var broadcast = activeTrim,
           broadcast.requested == count,
           layerIndex != 0 || broadcast.layers.count == numLayers - 1,
           !broadcast.layers.contains(layerIndex) {
            broadcast.layers.insert(layerIndex)
            activeTrim = broadcast.layers.count == numLayers ? nil : broadcast
            return broadcast.trimmed
        }
        activeTrim = nil
        let trimmed = trimWithinActiveChunk(count)
        if trimmed > 0, numLayers > 1 {
            activeTrim = TrimBroadcast(requested: count, trimmed: trimmed, layers: [layerIndex])
        }
        return trimmed
    }

    func copyForLayerAdapter(layerIndex: Int) -> LastKVLayerCacheAdapter {
        guard (0 ..< numLayers).contains(layerIndex) else {
            return LastKVLayerCacheAdapter(sequence: copy(), layerIndex: layerIndex)
        }
        if var broadcast = activeCopy,
           broadcast.nextLayer == layerIndex,
           let sharedClone = broadcast.clone {
            broadcast.nextLayer += 1
            activeCopy = broadcast.nextLayer == numLayers ? nil : broadcast
            return LastKVLayerCacheAdapter(sequence: sharedClone, layerIndex: layerIndex)
        }
        let cloned = copy()
        activeCopy = layerIndex == 0 && numLayers > 1 ? CopyBroadcast(clone: cloned, nextLayer: 1) : nil
        return LastKVLayerCacheAdapter(sequence: cloned, layerIndex: layerIndex)
    }
}

package final class LastKVLayerCacheAdapter: KVCache {
    package let sequence: LastKVSequenceCache
    package let layerIndex: Int

    package init(sequence: LastKVSequenceCache, layerIndex: Int) {
        self.sequence = sequence
        self.layerIndex = layerIndex
    }

    package var offset: Int { sequence.seenTokens }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { sequence.seenTokens % sequence.chunkSize > 0 }

    package func isTrimmable(after positions: Int) -> Bool {
        guard positions >= 0 else { return false }
        if positions == 0 { return isTrimmable }
        let active = sequence.seenTokens % sequence.chunkSize
        return positions < sequence.chunkSize - active
    }

    package func innerState() -> [MLXArray] {
        guard (0 ..< sequence.numLayers).contains(layerIndex) else { return [] }
        var arrays: [MLXArray] = []
        if layerIndex == sequence.numLayers - 1 {
            if let deepK = sequence.deepKeys { arrays.append(deepK) }
            if let deepV = sequence.deepValues { arrays.append(deepV) }
        }
        if let prevK = sequence.previousKeys[layerIndex] { arrays.append(prevK) }
        if let prevV = sequence.previousValues[layerIndex] { arrays.append(prevV) }
        if let curK = sequence.currentKeys[layerIndex] { arrays.append(curK) }
        if let curV = sequence.currentValues[layerIndex] { arrays.append(curV) }
        return arrays
    }

    package var state: [MLXArray] {
        get { innerState() }
        set {}
    }

    package var metaState: [String] {
        get {
            [
                "lastkv-v1",
                String(layerIndex),
                String(sequence.numLayers),
                String(sequence.chunkSize),
                String(sequence.seenTokens),
            ]
        }
        set {}
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        guard let updated = try? sequence.appendCurrent(layerIndex: layerIndex, keys: keys, values: values) else {
            return (keys, values)
        }
        return (updated.keys, updated.values)
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        sequence.trimFromLayerAdapter(layerIndex: layerIndex, count: n)
    }

    package func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    package func copy() -> any KVCache {
        sequence.copyForLayerAdapter(layerIndex: layerIndex)
    }
}
