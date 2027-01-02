import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct LastKVSelectiveRetentionConfig: Sendable, Codable, Equatable, Hashable {
    public let sinkCount: Int
    public let recentWindow: Int
    public let maxBudget: Int
    public let observationWindow: Int

    public var middleBudget: Int { maxBudget - sinkCount - recentWindow }

    public init(
        sinkCount: Int = 4,
        recentWindow: Int = 64,
        maxBudget: Int = 256,
        observationWindow: Int = 1
    ) throws(BasaltError) {
        guard sinkCount >= 0, recentWindow >= 0 else {
            throw .invalidRequestStructure(details: "LastKVSelectiveRetentionConfig requires non-negative sinkCount and recentWindow")
        }
        guard (1 ... Int(Int32.max)).contains(maxBudget) else {
            throw .invalidRequestStructure(details: "LastKVSelectiveRetentionConfig maxBudget \(maxBudget) must be in 1...\(Int32.max)")
        }
        guard sinkCount <= maxBudget - recentWindow else {
            throw .invalidRequestStructure(
                details: "LastKVSelectiveRetentionConfig requires sinkCount (\(sinkCount)) + recentWindow (\(recentWindow)) <= maxBudget (\(maxBudget))"
            )
        }
        guard (1 ... Int(Int32.max)).contains(observationWindow) else {
            throw .invalidRequestStructure(details: "LastKVSelectiveRetentionConfig observationWindow \(observationWindow) must be in 1...\(Int32.max)")
        }
        self.sinkCount = sinkCount
        self.recentWindow = recentWindow
        self.maxBudget = maxBudget
        self.observationWindow = observationWindow
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let sink = try c.decode(Int.self, forKey: .sinkCount)
        let recent = try c.decode(Int.self, forKey: .recentWindow)
        let budget = try c.decode(Int.self, forKey: .maxBudget)
        let obs = try c.decodeIfPresent(Int.self, forKey: .observationWindow) ?? 1
        do {
            try self.init(sinkCount: sink, recentWindow: recent, maxBudget: budget, observationWindow: obs)
        } catch {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "\(error)"))
        }
    }

    public static func forLastKV(
        _ configuration: LastKVConfiguration,
        sinkCount: Int = 4,
        recentWindow: Int? = nil,
        maxBudget: Int? = nil,
        observationWindow: Int = 1
    ) throws(BasaltError) -> Self {
        let doubled = configuration.chunkSize <= Int(Int32.max) / 2
            ? configuration.chunkSize * 2
            : configuration.maxPositionEmbeddings
        let resolvedBudget = maxBudget ?? max(1, min(configuration.maxPositionEmbeddings, doubled))
        let remaining = max(0, resolvedBudget) - max(0, sinkCount)
        let resolvedRecent = recentWindow ?? min(configuration.chunkSize, max(0, remaining))
        return try Self(sinkCount: sinkCount, recentWindow: resolvedRecent, maxBudget: resolvedBudget, observationWindow: observationWindow)
    }
}

public struct LastKVSelectiveRetentionPlan: Sendable, Equatable {
    public let preCompactionTokens: Int
    public let postCompactionTokens: Int
    public let evictedTokenCount: Int
    public let keptBufferIndices: [Int]
    public let keptLogicalPositions: [Int]
    public let evictedLogicalPositions: [Int]
    public let sinkPositions: [Int]
    public let middlePositions: [Int]
    public let recentPositions: [Int]
}

public enum LastKVSelectiveRetentionPlanner: Sendable {
    public static func plan(
        residentPositions: [Int],
        middleImportanceScores: [Float],
        config: LastKVSelectiveRetentionConfig
    ) -> LastKVSelectiveRetentionPlan? {
        let total = residentPositions.count
        guard total > config.maxBudget else { return nil }
        let sinkLen = min(config.sinkCount, total)
        let recentLen = min(config.recentWindow, total - sinkLen)
        let middleEnd = total - recentLen
        let keepMiddle = min(config.middleBudget, max(0, middleEnd - sinkLen))
        let selectedMiddle = selectTopMiddleIndices(
            residentPositions: residentPositions,
            scores: middleImportanceScores,
            middleRange: sinkLen ..< middleEnd,
            keepCount: keepMiddle
        )
        let sinkIndices = Array(0 ..< sinkLen)
        let recentIndices = Array(middleEnd ..< total)
        let keptIndices = sinkIndices + selectedMiddle + recentIndices
        let keptSet = Set(keptIndices)
        return LastKVSelectiveRetentionPlan(
            preCompactionTokens: total,
            postCompactionTokens: keptIndices.count,
            evictedTokenCount: total - keptIndices.count,
            keptBufferIndices: keptIndices,
            keptLogicalPositions: keptIndices.map { residentPositions[$0] },
            evictedLogicalPositions: (0 ..< total).compactMap { keptSet.contains($0) ? nil : residentPositions[$0] },
            sinkPositions: sinkIndices.map { residentPositions[$0] },
            middlePositions: selectedMiddle.map { residentPositions[$0] },
            recentPositions: recentIndices.map { residentPositions[$0] }
        )
    }

    static func ranksHigher(lhsScore: Float, lhsPos: Int, rhsScore: Float, rhsPos: Int) -> Bool {
        let lhsNaN = lhsScore.isNaN
        let rhsNaN = rhsScore.isNaN
        if lhsNaN != rhsNaN { return !lhsNaN }
        if !lhsNaN, lhsScore != rhsScore { return lhsScore > rhsScore }
        return lhsPos > rhsPos
    }

    static func contiguousTailLength(retainedPositions: [Int], totalSeenTokens: Int) -> Int {
        var matched = 0
        var index = retainedPositions.count - 1
        var expected = totalSeenTokens - 1
        while index >= 0, retainedPositions[index] == expected {
            matched += 1
            index -= 1
            expected -= 1
        }
        return matched
    }

    private static func selectTopMiddleIndices(
        residentPositions: [Int],
        scores: [Float],
        middleRange: Range<Int>,
        keepCount: Int
    ) -> [Int] {
        guard keepCount > 0, !middleRange.isEmpty else { return [] }
        let count = middleRange.count
        var ranked: [(bufferIndex: Int, logicalPos: Int, score: Float)] = []
        ranked.reserveCapacity(count)
        for localIndex in 0 ..< count {
            let bufferIndex = middleRange.lowerBound + localIndex
            let score = localIndex < scores.count ? scores[localIndex] : -.infinity
            ranked.append((bufferIndex, residentPositions[bufferIndex], score))
        }
        ranked.sort { ranksHigher(lhsScore: $0.score, lhsPos: $0.logicalPos, rhsScore: $1.score, rhsPos: $1.logicalPos) }
        var chosen = ranked.prefix(keepCount).map(\.bufferIndex)
        chosen.sort()
        return chosen
    }
}

enum LastKVSelectiveRetentionScorer {
    static func scoreMiddleFromImportance(_ importance: MLXArray, totalLength: Int, middleRange: Range<Int>) -> [Float]? {
        let middleCount = middleRange.count
        guard middleCount > 0, importance.ndim >= 1 else { return nil }
        let lastDim = importance.dim(-1)
        let slice: MLXArray
        if lastDim == totalLength {
            slice = importance[.ellipsis, middleRange].asType(.float32)
        } else if lastDim == middleCount {
            slice = importance.asType(.float32)
        } else {
            return nil
        }
        return reduceLeadingAxesMeanFP32(slice)
    }

    static func scoreMiddleFromQueries(
        queries: MLXArray,
        keys: MLXArray,
        middleRange: Range<Int>,
        observationWindow: Int,
        scale: Float?
    ) -> [Float]? {
        guard !middleRange.isEmpty, queries.ndim == 4, keys.ndim == 4 else { return nil }
        let (batchQ, qHeads, qLen, qDim) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let (batchK, kvHeads, totalLen, kDim) = (keys.dim(0), keys.dim(1), keys.dim(2), keys.dim(3))
        guard batchQ == batchK, qDim == kDim, qDim > 0, qLen > 0, kvHeads > 0,
              qHeads >= kvHeads, qHeads.isMultiple(of: kvHeads), middleRange.upperBound <= totalLen else {
            return nil
        }
        let obs = min(max(1, observationWindow), min(qLen, totalLen))
        let qTail = queries[0..., 0..., (qLen - obs) ..< qLen, 0...].asType(.float32)
        let kAll = keys.asType(.float32)
        let attnScale = (scale.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }) ?? (1.0 / Float(kDim).squareRoot())
        let logits = computeScaledLogitsFP32(queries: qTail, keys: kAll, qHeads: qHeads, kvHeads: kvHeads, scale: attnScale)
        let masked = obs > 1 ? which(createCausalMask(n: obs, offset: totalLen - obs), logits, MLXArray(-Float.infinity)) : logits
        let probs = softmax(masked, axis: -1, precise: true)
        return reduceLeadingAxesMeanFP32(probs[.ellipsis, middleRange])
    }

    static func scoreMiddleFromTailKeys(
        keys: MLXArray,
        middleRange: Range<Int>,
        recentWindow: Int,
        observationWindow: Int
    ) -> [Float] {
        let totalLen = keys.dim(2)
        guard totalLen > 0, !middleRange.isEmpty else { return [] }
        let obs = min(max(1, observationWindow), recentWindow > 0 ? min(recentWindow, totalLen) : 1)
        let tailQueries = keys[0..., 0..., (totalLen - obs) ..< totalLen, 0...]
        return scoreMiddleFromQueries(queries: tailQueries, keys: keys, middleRange: middleRange, observationWindow: obs, scale: nil)
            ?? Array(repeating: 0, count: middleRange.count)
    }

    private static func computeScaledLogitsFP32(
        queries: MLXArray,
        keys: MLXArray,
        qHeads: Int,
        kvHeads: Int,
        scale: Float
    ) -> MLXArray {
        if qHeads == kvHeads {
            return matmul(queries, keys.transposed(0, 1, 3, 2)) * scale
        }
        let groupSize = qHeads / kvHeads
        let groupedQ = queries.reshaped(queries.dim(0), kvHeads, groupSize, queries.dim(2), queries.dim(3))
        let expandedK = expandedDimensions(keys, axis: 2)
        return matmul(groupedQ, expandedK.transposed(0, 1, 2, 4, 3)) * scale
    }

    private static func reduceLeadingAxesMeanFP32(_ tensor: MLXArray) -> [Float] {
        let reduced = tensor.ndim == 1 ? tensor : tensor.mean(axes: Array(0 ..< (tensor.ndim - 1)))
        let flat = MLX.contiguous(reduced)
        eval(flat)
        return flat.asArray(Float.self)
    }
}

public final class LastKVSelectiveRetentionCache: KVCacheAttentionProtocol {
    private static let metaVersion = "lastkv-retention-v1"

    public let config: LastKVSelectiveRetentionConfig
    private var exact: KVCacheSimple
    private var keptPositions: [Int] = []
    private var totalSeenTokens: Int = 0
    private var evictedTokens: Int = 0
    private var compactions: Int = 0
    private var latestPlan: LastKVSelectiveRetentionPlan?
    private var pendingQuery: MLXArray?
    private var pendingImportance: MLXArray?
    private var pendingScale: Float?
    private var pendingRestoredMeta: (seen: Int, evicted: Int, compactions: Int, positions: [Int])?
    private var justSetStateCount: Int?

    public init(config: LastKVSelectiveRetentionConfig) {
        self.config = config
        self.exact = KVCacheSimple()
    }

    public var retainedPositions: [Int] { keptPositions }
    public var compactionCount: Int { compactions }
    public var lastPlan: LastKVSelectiveRetentionPlan? { latestPlan }
    public var storedCount: Int { keptPositions.count }
    public var evictedCount: Int { evictedTokens }
    public var offset: Int { totalSeenTokens }
    public var ropeOffset: RoPEOffset { .scalar(totalSeenTokens) }
    public var maxSize: Int? { config.maxBudget }
    public var isTrimmable: Bool { evictedTokens == 0 }
    public var sinkCount: Int { min(config.sinkCount, storedCount) }
    public var recentCount: Int { min(config.recentWindow, max(0, storedCount - sinkCount)) }
    public var middleCount: Int { max(0, storedCount - sinkCount - recentCount) }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && evictedTokens == 0 && positions <= config.maxBudget - totalSeenTokens
    }

    public func innerState() -> [MLXArray] {
        storedCount > 0 ? exact.innerState() : []
    }

    public func recordLastQuery(_ queries: MLXArray, scale: Float? = nil) {
        pendingQuery = stopGradient(MLX.contiguous(queries))
        pendingScale = scale
    }

    public func recordLastLayerImportance(_ scores: MLXArray) {
        pendingImportance = stopGradient(MLX.contiguous(scores))
    }

    public func clearPendingImportanceSignals() {
        pendingQuery = nil
        pendingImportance = nil
        pendingScale = nil
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        performUpdate(keys: keys, values: values, queries: nil, scale: nil, importance: nil)
    }

    public func update(keys: MLXArray, values: MLXArray, queries: MLXArray, scale: Float? = nil) -> (MLXArray, MLXArray) {
        performUpdate(keys: keys, values: values, queries: queries, scale: scale, importance: nil)
    }

    public func update(keys: MLXArray, values: MLXArray, importanceScores: MLXArray) -> (MLXArray, MLXArray) {
        performUpdate(keys: keys, values: values, queries: nil, scale: nil, importance: importanceScores)
    }

    public func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (allKeys, allValues) = update(keys: keys, values: values, queries: queries, scale: scale)
        return MLXFast.scaledDotProductAttention(queries: queries, keys: allKeys, values: allValues, scale: scale, mask: mask)
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: storedCount, windowSize: windowSize))
        }
        return .causal
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, storedCount > 0 else { return 0 }
        let trimmable = evictedTokens == 0
            ? storedCount
            : LastKVSelectiveRetentionPlanner.contiguousTailLength(retainedPositions: keptPositions, totalSeenTokens: totalSeenTokens)
        let removed = exact.trim(min(n, trimmable))
        guard removed > 0 else { return 0 }
        totalSeenTokens -= removed
        keptPositions.removeLast(removed)
        if keptPositions.isEmpty { exact = KVCacheSimple() }
        clearRestoreStaging()
        clearPendingImportanceSignals()
        return removed
    }

    public func copy() -> any KVCache {
        let cloned = LastKVSelectiveRetentionCache(config: config)
        if storedCount > 0 {
            let snap = exact.state
            if snap.count == 2, snap[0].dim(2) > 0 {
                let kClone = stopGradient(MLX.contiguous(snap[0]))
                let vClone = stopGradient(MLX.contiguous(snap[1]))
                eval(kClone, vClone)
                cloned.exact.state = [kClone, vClone]
            }
        }
        cloned.keptPositions = keptPositions
        cloned.totalSeenTokens = totalSeenTokens
        cloned.evictedTokens = evictedTokens
        cloned.compactions = compactions
        cloned.latestPlan = latestPlan
        cloned.pendingQuery = pendingQuery.map { stopGradient(MLX.contiguous($0)) }
        cloned.pendingImportance = pendingImportance.map { stopGradient(MLX.contiguous($0)) }
        cloned.pendingScale = pendingScale
        cloned.pendingRestoredMeta = pendingRestoredMeta
        cloned.justSetStateCount = justSetStateCount
        return cloned
    }
}

extension LastKVSelectiveRetentionCache {
    public convenience init(
        configuration: LastKVConfiguration,
        sinkCount: Int = 4,
        recentWindow: Int? = nil,
        maxBudget: Int? = nil,
        observationWindow: Int = 1
    ) throws(BasaltError) {
        let resolved = try LastKVSelectiveRetentionConfig.forLastKV(
            configuration,
            sinkCount: sinkCount,
            recentWindow: recentWindow,
            maxBudget: maxBudget,
            observationWindow: observationWindow
        )
        self.init(config: resolved)
    }

    public static func replacingFullAttention(
        _ caches: [any KVCache],
        config: LastKVSelectiveRetentionConfig
    ) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? LastKVSelectiveRetentionCache(config: config) : $0 }
    }

    public var state: [MLXArray] {
        get {
            guard storedCount > 0 else { return [] }
            let snap = exact.state
            guard snap.count == 2, snap[0].dim(2) > 0 else { return [] }
            return snap
        }
        set {
            if newValue.isEmpty {
                let emptyMeta = pendingRestoredMeta.flatMap { $0.positions.isEmpty ? $0 : nil }
                resetToEmpty()
                if let emptyMeta {
                    (totalSeenTokens, evictedTokens, compactions) = (emptyMeta.seen, emptyMeta.evicted, emptyMeta.compactions)
                }
                return
            }
            guard newValue.count == 2, newValue[0].ndim == 4, newValue[1].ndim == 4,
                  newValue[0].shape[0 ..< 3] == newValue[1].shape[0 ..< 3],
                  newValue[0].dim(0) > 0, newValue[0].dim(1) > 0,
                  newValue[0].dim(3) > 0, newValue[1].dim(3) > 0 else { return }
            let count = newValue[0].dim(2)
            if count == 0 { resetToEmpty(); return }
            guard count <= config.maxBudget else { return }
            let fresh = KVCacheSimple()
            let kCopy = stopGradient(MLX.contiguous(newValue[0]))
            let vCopy = stopGradient(MLX.contiguous(newValue[1]))
            eval(kCopy, vCopy)
            fresh.state = [kCopy, vCopy]
            exact = fresh
            clearPendingImportanceSignals()
            latestPlan = nil
            if let pending = pendingRestoredMeta, pending.positions.count == count {
                applyMeta(pending)
            } else {
                (keptPositions, totalSeenTokens, evictedTokens, compactions) = (Array(0 ..< count), count, 0, 0)
                (pendingRestoredMeta, justSetStateCount) = (nil, count)
            }
        }
    }

    public var metaState: [String] {
        get {
            [
                Self.metaVersion, String(config.sinkCount), String(config.recentWindow),
                String(config.maxBudget), String(config.observationWindow), String(totalSeenTokens),
                String(evictedTokens), String(compactions), keptPositions.map(String.init).joined(separator: ","),
            ]
        }
        set {
            guard let parsed = parseMetaState(newValue) else { clearRestoreStaging(); return }
            if let awaitingCount = justSetStateCount, parsed.positions.count == awaitingCount {
                applyMeta(parsed)
            } else if exact.offset == 0, parsed.positions.isEmpty {
                applyMeta(parsed)
            } else {
                (pendingRestoredMeta, justSetStateCount) = (parsed, nil)
            }
        }
    }

    private func applyMeta(_ meta: (seen: Int, evicted: Int, compactions: Int, positions: [Int])) {
        (keptPositions, totalSeenTokens, evictedTokens, compactions) = (meta.positions, meta.seen, meta.evicted, meta.compactions)
        clearRestoreStaging()
    }

    private func clearRestoreStaging() {
        (pendingRestoredMeta, justSetStateCount) = (nil, nil)
    }

    private func resetToEmpty() {
        exact = KVCacheSimple()
        (keptPositions, totalSeenTokens, evictedTokens, compactions) = ([], 0, 0, 0)
        latestPlan = nil
        clearRestoreStaging()
        clearPendingImportanceSignals()
    }

    private func parseMetaState(_ raw: [String]) -> (seen: Int, evicted: Int, compactions: Int, positions: [Int])? {
        guard raw.count == 9, raw[0] == Self.metaVersion,
              Int(raw[1]) == config.sinkCount, Int(raw[2]) == config.recentWindow,
              Int(raw[3]) == config.maxBudget, Int(raw[4]) == config.observationWindow,
              let seen = Int(raw[5]), seen >= 0,
              let evicted = Int(raw[6]), evicted >= 0,
              let compactions = Int(raw[7]), (0 ... evicted).contains(compactions),
              (evicted == 0) == (compactions == 0) else {
            return nil
        }
        let positions = decodeAscendingPositions(raw[8], maxCount: config.maxBudget, upperBound: seen)
        guard let positions, positions.count <= seen, seen - positions.count == evicted else { return nil }
        return (seen, evicted, compactions, positions)
    }

    private func decodeAscendingPositions(_ encoded: String, maxCount: Int, upperBound: Int) -> [Int]? {
        if encoded.isEmpty { return [] }
        let parts = encoded.split(separator: ",", omittingEmptySubsequences: false)
        guard parts.count <= maxCount else { return nil }
        var decoded: [Int] = []
        decoded.reserveCapacity(parts.count)
        for part in parts {
            guard let pos = Int(part), pos >= 0, pos < upperBound else { return nil }
            if let prev = decoded.last, pos <= prev { return nil }
            decoded.append(pos)
        }
        return decoded
    }
}

private extension LastKVSelectiveRetentionCache {
    func performUpdate(
        keys: MLXArray,
        values: MLXArray,
        queries: MLXArray?,
        scale: Float?,
        importance: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let (queuedQ, queuedImp, queuedScale) = (pendingQuery, pendingImportance, pendingScale)
        clearRestoreStaging()
        clearPendingImportanceSignals()
        guard Self.hasValidUpdateShape(keys: keys, values: values, currentOffset: totalSeenTokens) else {
            let snap = state
            return snap.count == 2 ? (snap[0], snap[1]) : (keys, values)
        }
        let incoming = keys.dim(2)
        let handed = exact.update(keys: keys, values: values)
        let startPos = totalSeenTokens
        totalSeenTokens += incoming
        keptPositions.reserveCapacity(keptPositions.count + incoming)
        for delta in 0 ..< incoming {
            keptPositions.append(startPos + delta)
        }
        guard keptPositions.count > config.maxBudget else { return handed }
        compactResident(
            handedKeys: handed.0,
            handedValues: handed.1,
            queries: queries ?? queuedQ,
            scale: scale ?? queuedScale,
            importance: importance ?? queuedImp
        )
        return handed
    }

    func compactResident(
        handedKeys: MLXArray,
        handedValues: MLXArray,
        queries: MLXArray?,
        scale: Float?,
        importance: MLXArray?
    ) {
        let total = keptPositions.count
        let sinkLen = min(config.sinkCount, total)
        let recentLen = min(config.recentWindow, total - sinkLen)
        let middleRange = sinkLen ..< (total - recentLen)
        let scores = resolveMiddleScores(
            handedKeys: handedKeys,
            middleRange: middleRange,
            queries: queries,
            scale: scale,
            importance: importance
        )
        guard let plan = LastKVSelectiveRetentionPlanner.plan(
            residentPositions: keptPositions,
            middleImportanceScores: scores,
            config: config
        ) else { return }
        let indices = MLXArray(plan.keptBufferIndices.map(Int32.init))
        let compactedK = stopGradient(MLX.contiguous(handedKeys.take(indices, axis: 2)))
        let compactedV = stopGradient(MLX.contiguous(handedValues.take(indices, axis: 2)))
        eval(compactedK, compactedV)
        let replacement = KVCacheSimple()
        replacement.state = [compactedK, compactedV]
        exact = replacement
        keptPositions = plan.keptLogicalPositions
        evictedTokens += plan.evictedTokenCount
        compactions += 1
        latestPlan = plan
    }

    func resolveMiddleScores(
        handedKeys: MLXArray,
        middleRange: Range<Int>,
        queries: MLXArray?,
        scale: Float?,
        importance: MLXArray?
    ) -> [Float] {
        guard config.middleBudget > 0, !middleRange.isEmpty else { return [] }
        let total = handedKeys.dim(2)
        if let importance, let scored = LastKVSelectiveRetentionScorer.scoreMiddleFromImportance(
            importance, totalLength: total, middleRange: middleRange
        ) {
            return scored
        }
        if let queries, let scored = LastKVSelectiveRetentionScorer.scoreMiddleFromQueries(
            queries: queries, keys: handedKeys, middleRange: middleRange, observationWindow: config.observationWindow, scale: scale
        ) {
            return scored
        }
        return LastKVSelectiveRetentionScorer.scoreMiddleFromTailKeys(
            keys: handedKeys, middleRange: middleRange, recentWindow: config.recentWindow, observationWindow: config.observationWindow
        )
    }

    static func hasValidUpdateShape(keys: MLXArray, values: MLXArray, currentOffset: Int) -> Bool {
        keys.ndim == 4 && values.ndim == 4
            && keys.dim(0) > 0 && keys.dim(1) > 0 && keys.dim(2) > 0
            && keys.dim(3) > 0 && values.dim(3) > 0
            && keys.shape[0 ..< 3] == values.shape[0 ..< 3]
            && keys.dim(2) <= Int.max - currentOffset
    }
}
