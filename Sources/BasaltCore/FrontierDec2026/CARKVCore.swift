import Foundation

public struct CARKVBlockTelemetry: Sendable, Equatable {
    public let activeSessionCount: Int
    public let lastAccessTick: UInt64
    public let recomputeCostMs: Double

    public init(activeSessionCount: Int, lastAccessTick: UInt64, recomputeCostMs: Double) {
        self.activeSessionCount = max(0, activeSessionCount)
        self.lastAccessTick = lastAccessTick
        self.recomputeCostMs = recomputeCostMs.isFinite ? max(0, recomputeCostMs) : 0
    }
}

public struct CARKVBlockMeta: Sendable, Equatable {
    public let blockID: UInt64
    public let contentDigest: Data
    public let byteSize: Int
    public let isPinnedSystemPrefix: Bool
    public let telemetry: CARKVBlockTelemetry

    public init(
        blockID: UInt64,
        contentDigest: Data,
        byteSize: Int,
        isPinnedSystemPrefix: Bool,
        telemetry: CARKVBlockTelemetry
    ) {
        self.blockID = blockID
        self.contentDigest = contentDigest
        self.byteSize = max(0, byteSize)
        self.isPinnedSystemPrefix = isPinnedSystemPrefix
        self.telemetry = telemetry
    }
}

public struct CARKVPriorityConfig: Sendable, Equatable {
    public let contentionWeight: Double
    public let recencyWeight: Double
    public let recomputeWeight: Double

    public init(
        contentionWeight: Double = 3.0,
        recencyWeight: Double = 1.0,
        recomputeWeight: Double = 0.5
    ) {
        self.contentionWeight = max(0, contentionWeight)
        self.recencyWeight = max(0, recencyWeight)
        self.recomputeWeight = max(0, recomputeWeight)
    }
}

public struct CARKVEvictionPlan: Sendable, Equatable {
    public let retainedBlockIDs: [UInt64]
    public let evictedBlockIDs: [UInt64]
    public let retainedBytes: Int

    public init(retainedBlockIDs: [UInt64], evictedBlockIDs: [UInt64], retainedBytes: Int) {
        self.retainedBlockIDs = retainedBlockIDs
        self.evictedBlockIDs = evictedBlockIDs
        self.retainedBytes = retainedBytes
    }
}

public enum CARKVBlockScheduler {
    public static func priorityScore(
        block: CARKVBlockMeta,
        currentTick: UInt64,
        config: CARKVPriorityConfig = CARKVPriorityConfig()
    ) -> Double {
        let age = currentTick >= block.telemetry.lastAccessTick
            ? Double(currentTick - block.telemetry.lastAccessTick)
            : 0.0
        let recency = 1.0 / (1.0 + age)
        let contention = log1p(Double(block.telemetry.activeSessionCount))
        let cost = log1p(block.telemetry.recomputeCostMs)
        return config.contentionWeight * contention
            + config.recencyWeight * recency
            + config.recomputeWeight * cost
    }

    public static func planEviction(
        blocks: [CARKVBlockMeta],
        byteBudget: Int,
        currentTick: UInt64,
        config: CARKVPriorityConfig = CARKVPriorityConfig()
    ) -> CARKVEvictionPlan {
        let safeBudget = max(0, byteBudget)
        let scored: [(meta: CARKVBlockMeta, score: Double)] = blocks.map {
            ($0, priorityScore(block: $0, currentTick: currentTick, config: config))
        }
        let ordered = scored.sorted { lhs, rhs in
            if lhs.meta.isPinnedSystemPrefix != rhs.meta.isPinnedSystemPrefix {
                return lhs.meta.isPinnedSystemPrefix
            }
            if lhs.score != rhs.score {
                return lhs.score > rhs.score
            }
            return lhs.meta.blockID < rhs.meta.blockID
        }
        var retained: [UInt64] = []
        var evicted: [UInt64] = []
        var usedBytes = 0
        for item in ordered {
            if item.meta.isPinnedSystemPrefix || usedBytes + item.meta.byteSize <= safeBudget {
                retained.append(item.meta.blockID)
                usedBytes += item.meta.byteSize
            } else {
                evicted.append(item.meta.blockID)
            }
        }
        return CARKVEvictionPlan(
            retainedBlockIDs: retained,
            evictedBlockIDs: evicted,
            retainedBytes: usedBytes
        )
    }

    public static func missingBlockDigests(
        required: [Data],
        availableOnTarget: Set<Data>
    ) -> [Data] {
        var seen: Set<Data> = []
        var missing: [Data] = []
        for digest in required where !availableOnTarget.contains(digest) {
            if seen.insert(digest).inserted {
                missing.append(digest)
            }
        }
        return missing
    }
}

public struct CARKVCompactedState: Sendable, Equatable {
    public let basisCoefficients: [Float]
    public let residualInt8: [Int8]
    public let residualScale: Float

    public init(basisCoefficients: [Float], residualInt8: [Int8], residualScale: Float) {
        self.basisCoefficients = basisCoefficients
        self.residualInt8 = residualInt8
        self.residualScale = residualScale
    }
}

public enum CARKVBasisCompactor {
    public static func compact(
        vector: [Float],
        orthonormalBasis: [[Float]]
    ) -> CARKVCompactedState {
        let dim = vector.count
        guard dim > 0 else {
            return CARKVCompactedState(basisCoefficients: [], residualInt8: [], residualScale: 1)
        }
        var coeffs: [Float] = []
        coeffs.reserveCapacity(orthonormalBasis.count)
        var approx = Array(repeating: Float(0), count: dim)
        for basisVec in orthonormalBasis where basisVec.count == dim {
            var dot = 0.0
            for index in 0 ..< dim {
                let v = vector[index].isFinite ? Double(vector[index]) : 0.0
                let b = basisVec[index].isFinite ? Double(basisVec[index]) : 0.0
                dot += v * b
            }
            let c = Float(dot)
            coeffs.append(c)
            for index in 0 ..< dim {
                approx[index] += c * basisVec[index]
            }
        }
        var residual = Array(repeating: Float(0), count: dim)
        var maxAbs: Float = 0
        for index in 0 ..< dim {
            let r = (vector[index].isFinite ? vector[index] : 0) - approx[index]
            residual[index] = r
            maxAbs = max(maxAbs, abs(r))
        }
        let scale = max(maxAbs / 127.0, 1e-6)
        let quantized: [Int8] = residual.map { r in
            let q = Int(round(min(max(r / scale, -127.0), 127.0)))
            return Int8(q)
        }
        return CARKVCompactedState(
            basisCoefficients: coeffs,
            residualInt8: quantized,
            residualScale: scale
        )
    }

    public static func reconstruct(
        _ state: CARKVCompactedState,
        orthonormalBasis: [[Float]]
    ) -> [Float] {
        let dim = state.residualInt8.count
        guard dim > 0 else { return [] }
        var out = state.residualInt8.map { Float($0) * state.residualScale }
        let usable = min(state.basisCoefficients.count, orthonormalBasis.count)
        for idx in 0 ..< usable {
            let basisVec = orthonormalBasis[idx]
            guard basisVec.count == dim else { continue }
            let coeff = state.basisCoefficients[idx]
            for j in 0 ..< dim {
                out[j] += coeff * basisVec[j]
            }
        }
        return out
    }
}
