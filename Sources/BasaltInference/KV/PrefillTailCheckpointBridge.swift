import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum PrefillTailBridgeError: Error, Sendable, Equatable {
    case emptyCache, noCheckpointStored, storePolicyDenied, unsupportedModelState
    case invalidBoundaryOffset(expected: Int, actual: Int)
    case invalidStride(Int)
    case unalignedBoundary(offset: Int, stride: Int)
    case layerCountMismatch(expected: Int, actual: Int)
    case layerKindMismatch(layer: Int, expected: String, actual: String)
    case layerOffsetMismatch(layer: Int, expected: Int, actual: Int)
    case layerShapeMismatch(layer: Int, expected: [[Int]], actual: [[Int]])
    case sparseArraysSlotCountMismatch(layer: Int, expected: PrefillTailSparseLayout?, actual: PrefillTailSparseLayout?)
    case missingLayerState(layer: Int)
    case generationMismatch(expected: UInt64, actual: UInt64)
    case budgetExceeded(neededBytes: Int, availableBytes: Int)
    case promptShorterThanCheckpoint(promptLength: Int, checkpointOffset: Int)
    case prefixMismatch(checkpointOffset: Int)
}

public struct PrefillTailBoundary: Sendable, Codable, Equatable {
    public let offset, stride: Int
    public init(offset: Int, stride: Int) { (self.offset, self.stride) = (offset, stride) }
}

public struct PrefillTailSparseLayout: Sendable, Codable, Equatable {
    public let slotCount: Int
    public let presentSlots: [Int]
    public init(slotCount: Int, presentSlots: [Int]) { (self.slotCount, self.presentSlots) = (slotCount, presentSlots) }
}

public struct PrefillTailLayerSignature: Sendable, Codable, Equatable {
    public let kind: String
    public let offset: Int
    public let maxSize: Int?
    public let shapes: [[Int]]
    public let dtypes: [String]
    public let sparseLayout: PrefillTailSparseLayout?

    public init(kind: String, offset: Int, maxSize: Int? = nil, shapes: [[Int]], dtypes: [String], sparseLayout: PrefillTailSparseLayout? = nil) {
        (self.kind, self.offset, self.maxSize) = (kind, offset, maxSize)
        (self.shapes, self.dtypes, self.sparseLayout) = (shapes, dtypes, sparseLayout)
    }
}

public struct PrefillTailCapturePolicy: Sendable, Codable, Equatable {
    public var budget: PrefillTailBudget
    public var allowStore: Bool
    public var maxBytes: Int?

    public init(budget: PrefillTailBudget, allowStore: Bool = true, maxBytes: Int? = nil) {
        (self.budget, self.allowStore, self.maxBytes) = (budget, allowStore, maxBytes)
    }

    public init(budget: PrefillTailBudget, storePolicy: PromptCacheStorePolicy, maxBytes: Int? = nil) {
        (self.budget, self.allowStore, self.maxBytes) = (budget, storePolicy.allowsBoundaryStore, maxBytes)
    }
}

public struct PrefillTailCaptureRequest {
    public let identity: PrefillTailSlotIdentity
    public let promptTokens: [Int]
    public let boundary: PrefillTailBoundary
    public let cache: [any KVCache]
    public let modelState: LMOutput.State?

    public init(identity: PrefillTailSlotIdentity, promptTokens: [Int], boundary: PrefillTailBoundary, cache: [any KVCache], modelState: LMOutput.State? = nil) {
        (self.identity, self.promptTokens, self.boundary, self.cache, self.modelState) = (identity, promptTokens, boundary, cache, modelState)
    }
}

public struct PrefillTailCheckpointReceipt: Sendable, Codable, Equatable {
    public let generationID: UInt64
    public let metadata: PrefillTailSlotMetadata
    public let layerSignatures: [PrefillTailLayerSignature]

    public init(generationID: UInt64, metadata: PrefillTailSlotMetadata, layerSignatures: [PrefillTailLayerSignature]) {
        (self.generationID, self.metadata, self.layerSignatures) = (generationID, metadata, layerSignatures)
    }
}

public struct PrefillTailRestoreExpectation: Sendable, Equatable {
    public var expectedLayerCount, expectedOffset: Int?
    public var expectedLayerKinds: [String]?
    public var expectedLayerShapes: [[[Int]]]?
    public var expectedGenerationID: UInt64?

    public init(expectedLayerCount: Int? = nil, expectedLayerKinds: [String]? = nil, expectedLayerShapes: [[[Int]]]? = nil, expectedOffset: Int? = nil, expectedGenerationID: UInt64? = nil) {
        (self.expectedLayerCount, self.expectedLayerKinds, self.expectedLayerShapes, self.expectedOffset, self.expectedGenerationID) = (
            expectedLayerCount, expectedLayerKinds, expectedLayerShapes, expectedOffset, expectedGenerationID
        )
    }

    public init(matchingTemplate layers: [any KVCache], expectedOffset: Int? = nil, expectedGenerationID: UInt64? = nil) {
        (self.expectedLayerCount, self.expectedLayerKinds, self.expectedLayerShapes, self.expectedOffset, self.expectedGenerationID) = (
            layers.count, layers.map { String(describing: type(of: $0)) }, nil, expectedOffset, expectedGenerationID
        )
    }
}

public struct PrefillTailRestoreResult {
    public let layers: [any KVCache]
    public let modelState: LMOutput.State?
    public let receipt: PrefillTailCheckpointReceipt
    public let deltaSuffixTokens: [Int]

    public var generationID: UInt64 { receipt.generationID }
    public var metadata: PrefillTailSlotMetadata { receipt.metadata }
    public var layerSignatures: [PrefillTailLayerSignature] { receipt.layerSignatures }
    public var reusedTokens: Int { receipt.metadata.offset }

    public init(layers: [any KVCache], modelState: LMOutput.State?, receipt: PrefillTailCheckpointReceipt, deltaSuffixTokens: [Int]) {
        (self.layers, self.modelState, self.receipt, self.deltaSuffixTokens) = (layers, modelState, receipt, deltaSuffixTokens)
    }
}

public struct PrefillTailBridgeTelemetry: Sendable, Codable, Equatable {
    public let hits, misses, evictions, tailBytes, tailSnapshotBytes: Int
    public let activeGenerationID: UInt64?
}

public final class PrefillTailCheckpointBridge {
    fileprivate struct StoredCheckpoint {
        let receipt: PrefillTailCheckpointReceipt
        let layers: [any KVCache]
    }

    fileprivate struct ClonedLayer {
        let cache: any KVCache
        let signature: PrefillTailLayerSignature
        let bytes, snapshotBytes: Int
    }

    private var reducer: PrefillTailSlotReducer
    private var stored: StoredCheckpoint?
    private var nextGenerationID: UInt64 = 1

    public init(reducer: PrefillTailSlotReducer = PrefillTailSlotReducer()) { self.reducer = reducer }

    public var coreReducer: PrefillTailSlotReducer { reducer }
    public var currentGenerationID: UInt64? { stored?.receipt.generationID }
    public var activeMetadata: PrefillTailSlotMetadata? { stored?.receipt.metadata }
    public var activeSignatures: [PrefillTailLayerSignature] { stored?.receipt.layerSignatures ?? [] }
    public var byteCount: ByteCount { ByteCount(Int64(reducer.tailBytes)) }

    public var telemetry: PrefillTailBridgeTelemetry {
        PrefillTailBridgeTelemetry(
            hits: reducer.hits, misses: reducer.misses, evictions: reducer.evictions,
            tailBytes: reducer.tailBytes, tailSnapshotBytes: reducer.tailSnapshotBytes,
            activeGenerationID: currentGenerationID
        )
    }

    public static func detachedTensor(_ tensor: MLXArray) -> MLXArray { stopGradient(contiguous(tensor)) }

    public static func planCaptureBoundary(
        promptLength: Int, hasExistingCut: Bool = false,
        schedule: PrefillTailScheduleOptions = PrefillTailScheduleOptions(),
        family: PrefillTailModelFamily, slidingWindow: Int? = nil
    ) -> PrefillTailBoundary? {
        guard promptLength >= family.minimumPromptLength(slidingWindow: slidingWindow),
              let planned = PrefillTailScheduleCore.captureBoundary(
                  promptLength: promptLength, hasExistingCut: hasExistingCut, schedule: schedule
              )
        else { return nil }
        return PrefillTailBoundary(offset: planned.offset, stride: planned.stride)
    }

    public static func deltaSuffixTokens(
        for promptTokens: [Int], checkpointOffset: Int, checkpointPrefix: [Int]
    ) throws(PrefillTailBridgeError) -> [Int] {
        guard checkpointOffset > 0, checkpointPrefix.count == checkpointOffset else {
            throw .invalidBoundaryOffset(expected: checkpointPrefix.count, actual: checkpointOffset)
        }
        guard promptTokens.count > checkpointOffset else {
            throw .promptShorterThanCheckpoint(promptLength: promptTokens.count, checkpointOffset: checkpointOffset)
        }
        guard promptTokens.prefix(checkpointOffset).elementsEqual(checkpointPrefix) else {
            throw .prefixMismatch(checkpointOffset: checkpointOffset)
        }
        return Array(promptTokens[checkpointOffset...])
    }

    @discardableResult
    public func capture(
        _ request: PrefillTailCaptureRequest, policy: PrefillTailCapturePolicy
    ) throws(PrefillTailBridgeError) -> PrefillTailCheckpointReceipt {
        guard policy.allowStore else { throw .storePolicyDenied }
        guard request.modelState == nil else { throw .unsupportedModelState }
        guard !request.cache.isEmpty else { throw .emptyCache }
        guard request.boundary.stride > 0 else { throw .invalidStride(request.boundary.stride) }
        guard request.boundary.offset > 0, request.boundary.offset <= request.promptTokens.count else {
            throw .invalidBoundaryOffset(expected: request.promptTokens.count, actual: request.boundary.offset)
        }
        guard request.boundary.offset.isMultiple(of: request.boundary.stride) else {
            throw .unalignedBoundary(offset: request.boundary.offset, stride: request.boundary.stride)
        }
        let cloned = try Self.captureLayers(request.cache, boundaryOffset: request.boundary.offset)
        let metadata = PrefillTailSlotMetadata(
            identity: request.identity, tokens: Array(request.promptTokens.prefix(request.boundary.offset)),
            offset: request.boundary.offset, stride: request.boundary.stride,
            bytes: cloned.totalBytes, snapshotBytes: cloned.snapshotBytes
        )
        guard reducer.install(metadata, budget: policy.budget, allowStore: policy.allowStore, maxBytes: policy.maxBytes) else {
            let room = reducer.availableTailRoom(budget: policy.budget, replacingExisting: true)
            throw .budgetExceeded(neededBytes: cloned.totalBytes, availableBytes: policy.maxBytes.map { min(room, $0) } ?? room)
        }
        let generationID = nextGenerationID
        nextGenerationID += 1
        let receipt = PrefillTailCheckpointReceipt(
            generationID: generationID, metadata: metadata, layerSignatures: cloned.signatures
        )
        stored = StoredCheckpoint(receipt: receipt, layers: cloned.layers)
        return receipt
    }

    public func restore(
        for request: PrefillTailLookupRequest,
        expectation: PrefillTailRestoreExpectation = PrefillTailRestoreExpectation()
    ) throws(PrefillTailBridgeError) -> PrefillTailRestoreResult? {
        guard let matched = reducer.lookupCandidate(request) else {
            reducer.recordResolvedAccess(tailHit: false)
            return nil
        }
        guard let snapshot = stored, snapshot.receipt.metadata == matched else {
            reducer.recordResolvedAccess(tailHit: false)
            throw .noCheckpointStored
        }
        do throws(PrefillTailBridgeError) {
            try Self.validateStoredIntegrity(snapshot)
            try Self.validateExpectation(expectation, against: snapshot)
            let suffix = try Self.deltaSuffixTokens(
                for: request.promptTokens,
                checkpointOffset: snapshot.receipt.metadata.offset,
                checkpointPrefix: snapshot.receipt.metadata.tokens
            )
            let restored = try Self.captureLayers(snapshot.layers, boundaryOffset: snapshot.receipt.metadata.offset)
            try Self.validateStoredIntegrity(
                StoredCheckpoint(receipt: snapshot.receipt, layers: restored.layers)
            )
            reducer.recordResolvedAccess(tailHit: true)
            return PrefillTailRestoreResult(
                layers: restored.layers, modelState: nil,
                receipt: snapshot.receipt, deltaSuffixTokens: suffix
            )
        } catch {
            reducer.recordResolvedAccess(tailHit: false)
            throw error
        }
    }
}

extension PrefillTailCheckpointBridge {
    private func syncAfterEvict(_ freed: Int) -> Int {
        if reducer.slot == nil { stored = nil }
        return freed
    }

    @discardableResult
    public func evictSlot() -> Int { syncAfterEvict(reducer.evictSlot()) }

    @discardableResult
    public func evictNamespace(_ namespace: String) -> Int { syncAfterEvict(reducer.evictNamespace(namespace)) }

    @discardableResult
    public func evictPrefix(_ prefix: [Int], in namespace: String) -> Int {
        syncAfterEvict(reducer.evictPrefix(prefix, in: namespace))
    }

    @discardableResult
    public func applyHeadroomPolicy(
        newTokensIfMiss: Int,
        longContextThreshold: Int = MemoryDirective.longContextTokens,
        isTightHeadroom: Bool
    ) -> Int {
        syncAfterEvict(reducer.applyHeadroomPolicy(
            newTokensIfMiss: newTokensIfMiss, longContextThreshold: longContextThreshold, isTightHeadroom: isTightHeadroom
        ))
    }

    public func clear() {
        reducer.clear()
        stored = nil
    }
}

private extension PrefillTailCheckpointBridge {
    static func captureLayers(
        _ layers: [any KVCache], boundaryOffset: Int
    ) throws(PrefillTailBridgeError) -> (
        layers: [any KVCache], signatures: [PrefillTailLayerSignature], totalBytes: Int, snapshotBytes: Int
    ) {
        var clonedLayers: [any KVCache] = []
        var signatures: [PrefillTailLayerSignature] = []
        var toEval: [MLXArray] = []
        var totalBytes = 0
        var snapshotBytes = 0
        clonedLayers.reserveCapacity(layers.count)
        signatures.reserveCapacity(layers.count)
        let allowsOffsetSlice = !layers.contains { $0.isSnapshotOnly && !$0.isIndexedSnapshotLayer }
        for index in layers.indices {
            let entry = try cloneAndDetachLayer(
                layers[index], index: index, boundaryOffset: boundaryOffset, allowsOffsetSlice: allowsOffsetSlice
            )
            clonedLayers.append(entry.cache)
            signatures.append(entry.signature)
            toEval.append(contentsOf: entry.cache.innerState())
            totalBytes += entry.bytes
            snapshotBytes += entry.snapshotBytes
        }
        guard totalBytes > 0, !toEval.isEmpty else { throw .missingLayerState(layer: 0) }
        eval(toEval)
        return (clonedLayers, signatures, totalBytes, snapshotBytes)
    }

    static func cloneAndDetachLayer(
        _ layer: any KVCache, index: Int, boundaryOffset: Int, allowsOffsetSlice: Bool
    ) throws(PrefillTailBridgeError) -> ClonedLayer {
        if type(of: layer) == KVCacheSimple.self, let simple = layer as? KVCacheSimple {
            return try cloneSimpleLayer(simple, index: index, boundaryOffset: boundaryOffset, allowGreater: allowsOffsetSlice)
        }
        if type(of: layer) == RotatingKVCache.self {
            return try cloneMetaStateLayer(layer, index: index, boundaryOffset: boundaryOffset, snapshotOnly: true)
        }
        if layer is ArraysCache || layer is NemotronMambaCache {
            return try cloneSparseArraysBackedLayer(layer, index: index, boundaryOffset: boundaryOffset)
        }
        if let gdn = layer as? Qwen4GDNCache { return try cloneQwen4GDNLayer(gdn, index: index, boundaryOffset: boundaryOffset) }
        if let dsa = layer as? DSALatentKVCache {
            return try cloneDSALatentLayer(dsa, index: index, boundaryOffset: boundaryOffset, allowGreater: allowsOffsetSlice)
        }
        if let row = layer as? KEqVRowKVCache {
            return try cloneKEqVRowLayer(row, index: index, boundaryOffset: boundaryOffset, allowGreater: allowsOffsetSlice)
        }
        return try cloneFallbackLayer(layer, index: index, boundaryOffset: boundaryOffset)
    }

    static func requireOffset(_ actual: Int, matches expected: Int, at index: Int, allowZero: Bool = false, allowGreater: Bool = false) throws(PrefillTailBridgeError) {
        let valid = actual == expected || (allowZero && actual == 0) || (allowGreater && actual > expected)
        guard valid else { throw .layerOffsetMismatch(layer: index, expected: expected, actual: actual) }
    }

    static func typedCopy<T: KVCache>(_ layer: any KVCache, as targetType: T.Type, index: Int) throws(PrefillTailBridgeError) -> T {
        let copied = layer.copy()
        guard let typed = copied as? T else {
            throw .layerKindMismatch(layer: index, expected: String(describing: targetType), actual: String(describing: type(of: copied)))
        }
        return typed
    }

    static func cloneSimpleLayer(
        _ layer: KVCacheSimple, index: Int, boundaryOffset: Int, allowGreater: Bool
    ) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowGreater: allowGreater)
        let raw = layer.state
        guard raw.count == 2, raw.allSatisfy({ $0.ndim >= 3 && $0.dim(2) >= boundaryOffset }) else { throw .missingLayerState(layer: index) }
        let copied = try typedCopy(layer, as: KVCacheSimple.self, index: index)
        copied.state = raw.map { detachedTensor($0.dim(2) == boundaryOffset ? $0 : $0[.ellipsis, ..<boundaryOffset, 0...]) }
        try requireOffset(copied.offset, matches: boundaryOffset, at: index)
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: nil, snapshotOnly: false)
    }

    static func cloneMetaStateLayer(_ layer: any KVCache, index: Int, boundaryOffset: Int, snapshotOnly: Bool) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index)
        var copied = layer.copy()
        if let rotating = copied as? RotatingKVCache {
            HybridTailCheckpointAdapter.compactRotatingSnapshot(rotating)
        }
        let raw = copied.state
        guard !raw.isEmpty else { throw .missingLayerState(layer: index) }
        let savedMeta = copied.metaState
        copied.state = raw.map(detachedTensor)
        copied.metaState = savedMeta
        if let chunked = copied as? ChunkedKVCache { chunked.offset = boundaryOffset }
        try requireOffset(copied.offset, matches: boundaryOffset, at: index)
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: nil, snapshotOnly: snapshotOnly)
    }

    static func cloneSparseArraysBackedLayer(_ layer: any KVCache, index: Int, boundaryOffset: Int) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowZero: true)
        guard !layer.innerState().isEmpty, let layout = currentSparseLayout(of: layer) else { throw .missingLayerState(layer: index) }
        let copied = layer.copy()
        let target: ArraysCache
        if let arrays = copied as? ArraysCache { target = arrays }
        else if let mamba = copied as? NemotronMambaCache { target = mamba.inner }
        else { throw .layerKindMismatch(layer: index, expected: String(describing: type(of: layer)), actual: String(describing: type(of: copied))) }
        target.finalize()
        let present = detachArraysSlots(target, slotCount: layout.slotCount, boundaryOffset: boundaryOffset)
        guard present == layout.presentSlots else {
            throw .sparseArraysSlotCountMismatch(layer: index, expected: layout, actual: PrefillTailSparseLayout(slotCount: layout.slotCount, presentSlots: present))
        }
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: layout, snapshotOnly: true)
    }
}

private extension PrefillTailCheckpointBridge {
    static func cloneQwen4GDNLayer(_ layer: Qwen4GDNCache, index: Int, boundaryOffset: Int) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowZero: true)
        guard !layer.innerState().isEmpty else { throw .missingLayerState(layer: index) }
        let copied = try typedCopy(layer, as: Qwen4GDNCache.self, index: index)
        var present: [Int] = []
        for slot in 0 ..< 4 {
            guard let tensor = copied[slot] else { continue }
            let detached = detachedTensor(tensor)
            if slot == 3, let hostHistory = copied.engramHostHistory {
                copied.setEngramSlot(detached, hostHistory: hostHistory)
            } else {
                copied[slot] = detached
            }
            present.append(slot)
        }
        if copied.offset == 0 { copied.offset = boundaryOffset }
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: PrefillTailSparseLayout(slotCount: 4, presentSlots: present), snapshotOnly: true)
    }

    static func cloneDSALatentLayer(
        _ layer: DSALatentKVCache, index: Int, boundaryOffset: Int, allowGreater: Bool
    ) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowGreater: allowGreater)
        guard !layer.innerState().isEmpty else { throw .missingLayerState(layer: index) }
        let copied = try typedCopy(layer, as: DSALatentKVCache.self, index: index)
        if copied.offset > boundaryOffset { _ = copied.trim(copied.offset - boundaryOffset) }
        let raw = copied.state
        copied.state = raw.map(detachedTensor)
        try requireOffset(copied.offset, matches: boundaryOffset, at: index)
        guard copied.innerState().count == raw.count else { throw .missingLayerState(layer: index) }
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: nil, snapshotOnly: true)
    }

    static func cloneKEqVRowLayer(
        _ layer: KEqVRowKVCache, index: Int, boundaryOffset: Int, allowGreater: Bool
    ) throws(PrefillTailBridgeError) -> ClonedLayer {
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowGreater: allowGreater)
        let raw = layer.state
        guard raw.count == 1, raw[0].ndim >= 3, raw[0].dim(2) >= boundaryOffset else { throw .missingLayerState(layer: index) }
        let copied = layer.emptied()
        let bounded = raw[0].dim(2) == boundaryOffset ? raw[0] : raw[0][.ellipsis, ..<boundaryOffset, 0...]
        copied.state = [detachedTensor(bounded)]
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: nil, snapshotOnly: false)
    }

    static func cloneFallbackLayer(_ layer: any KVCache, index: Int, boundaryOffset: Int) throws(PrefillTailBridgeError) -> ClonedLayer {
        if layer is QuantizedKVCache || layer is ChunkedKVCache {
            return try cloneMetaStateLayer(layer, index: index, boundaryOffset: boundaryOffset, snapshotOnly: false)
        }
        let allowsUnset = layer is GigaChat4LinearCache || layer is AliceAIKDACache || layer is Qwen4QSACache || layer is PHOTONLevelCache
        try requireOffset(layer.offset, matches: boundaryOffset, at: index, allowZero: allowsUnset)
        guard !layer.innerState().isEmpty else { throw .missingLayerState(layer: index) }
        let copied = layer.copy()
        copied.finalize()
        if copied.offset == 0 { syncCustomLayerOffset(copied, to: boundaryOffset) }
        try requireOffset(copied.offset, matches: boundaryOffset, at: index)
        return makeClonedLayer(copied, boundaryOffset: boundaryOffset, sparseLayout: nil, snapshotOnly: copied.isSnapshotOnly)
    }

    static func detachArraysSlots(_ cache: ArraysCache, slotCount: Int, boundaryOffset: Int) -> [Int] {
        var present: [Int] = []
        present.reserveCapacity(slotCount)
        for slot in 0 ..< slotCount {
            guard let tensor = cache[slot] else { continue }
            cache[slot] = detachedTensor(tensor)
            present.append(slot)
        }
        if cache.offset == 0 { cache.offset = boundaryOffset }
        return present
    }

    static func parseArraysSparseLayout(from metaState: [String]) -> PrefillTailSparseLayout? {
        guard metaState.count >= 2, let slotCount = Int(metaState[0]), slotCount > 0 else { return nil }
        let present = metaState[1].isEmpty ? [] : metaState[1].split(separator: ",").compactMap { Int($0) }
        return PrefillTailSparseLayout(slotCount: slotCount, presentSlots: present)
    }

    static func currentSparseLayout(of layer: any KVCache) -> PrefillTailSparseLayout? {
        if let arrays = layer as? ArraysCache { return parseArraysSparseLayout(from: arrays.metaState) }
        if let mamba = layer as? NemotronMambaCache { return parseArraysSparseLayout(from: mamba.inner.metaState) }
        if let gdn = layer as? Qwen4GDNCache {
            return PrefillTailSparseLayout(slotCount: 4, presentSlots: (0 ..< 4).filter { gdn[$0] != nil })
        }
        return nil
    }

    static func syncCustomLayerOffset(_ layer: any KVCache, to offset: Int) {
        if let linear = layer as? GigaChat4LinearCache { linear.offset = offset; return }
        if let kda = layer as? AliceAIKDACache { kda.offset = offset; return }
        if let qsa = layer as? Qwen4QSACache { qsa.offset = offset; return }
        if let photon = layer as? PHOTONLevelCache { photon.offset = offset }
    }

    static func makeClonedLayer(
        _ cache: any KVCache, boundaryOffset: Int, sparseLayout: PrefillTailSparseLayout?, snapshotOnly: Bool
    ) -> ClonedLayer {
        let arrays = cache.innerState()
        let bytes = arrays.reduce(0) { $0 + $1.nbytes }
        let signature = PrefillTailLayerSignature(
            kind: String(describing: type(of: cache)), offset: boundaryOffset, maxSize: cache.maxSize,
            shapes: arrays.map(\.shape), dtypes: arrays.map { "\($0.dtype)" }, sparseLayout: sparseLayout
        )
        return ClonedLayer(cache: cache, signature: signature, bytes: bytes, snapshotBytes: snapshotOnly ? bytes : 0)
    }
}

private extension PrefillTailCheckpointBridge {
    static func validateStoredIntegrity(_ snapshot: StoredCheckpoint) throws(PrefillTailBridgeError) {
        let signatures = snapshot.receipt.layerSignatures
        guard !snapshot.layers.isEmpty else { throw .emptyCache }
        guard snapshot.layers.count == signatures.count else {
            throw .layerCountMismatch(expected: signatures.count, actual: snapshot.layers.count)
        }
        for index in snapshot.layers.indices {
            try validateLayer(snapshot.layers[index], index: index, against: signatures[index])
        }
    }

    static func validateLayer(
        _ layer: any KVCache, index: Int, against expected: PrefillTailLayerSignature
    ) throws(PrefillTailBridgeError) {
        let actualKind = String(describing: type(of: layer))
        guard actualKind == expected.kind else {
            throw .layerKindMismatch(layer: index, expected: expected.kind, actual: actualKind)
        }
        try requireOffset(layer.offset, matches: expected.offset, at: index)
        let actualShapes = layer.innerState().map(\.shape)
        guard !actualShapes.isEmpty else { throw .missingLayerState(layer: index) }
        guard actualShapes == expected.shapes else {
            throw .layerShapeMismatch(layer: index, expected: expected.shapes, actual: actualShapes)
        }
        let actualSparse = currentSparseLayout(of: layer)
        guard actualSparse == expected.sparseLayout else {
            throw .sparseArraysSlotCountMismatch(layer: index, expected: expected.sparseLayout, actual: actualSparse)
        }
    }

    static func validateExpectation(
        _ expectation: PrefillTailRestoreExpectation, against snapshot: StoredCheckpoint
    ) throws(PrefillTailBridgeError) {
        let signatures = snapshot.receipt.layerSignatures
        if let expectedGen = expectation.expectedGenerationID, expectedGen != snapshot.receipt.generationID {
            throw .generationMismatch(expected: expectedGen, actual: snapshot.receipt.generationID)
        }
        if let expectedCount = expectation.expectedLayerCount, expectedCount != signatures.count {
            throw .layerCountMismatch(expected: expectedCount, actual: signatures.count)
        }
        if let expectedOffset = expectation.expectedOffset, expectedOffset != snapshot.receipt.metadata.offset {
            throw .invalidBoundaryOffset(expected: expectedOffset, actual: snapshot.receipt.metadata.offset)
        }
        if let expectedKinds = expectation.expectedLayerKinds {
            guard expectedKinds.count == signatures.count else {
                throw .layerCountMismatch(expected: expectedKinds.count, actual: signatures.count)
            }
            for index in signatures.indices where expectedKinds[index] != signatures[index].kind {
                throw .layerKindMismatch(layer: index, expected: expectedKinds[index], actual: signatures[index].kind)
            }
        }
        if let expectedShapes = expectation.expectedLayerShapes {
            guard expectedShapes.count == signatures.count else {
                throw .layerCountMismatch(expected: expectedShapes.count, actual: signatures.count)
            }
            for index in signatures.indices where expectedShapes[index] != signatures[index].shapes {
                throw .layerShapeMismatch(layer: index, expected: expectedShapes[index], actual: signatures[index].shapes)
            }
        }
    }
}
