import Foundation

public struct MiniMeshSSRConfig: Sendable, Equatable {
    public let maxDraftSteps: Int
    public let keepWarmIdleThresholdMs: Double
    public let keepWarmMatrixDim: Int
    public let maxHopsPerLink: Int

    public init(
        maxDraftSteps: Int = 8,
        keepWarmIdleThresholdMs: Double = 5.5,
        keepWarmMatrixDim: Int = 768,
        maxHopsPerLink: Int = 1
    ) {
        self.maxDraftSteps = max(1, maxDraftSteps)
        self.keepWarmIdleThresholdMs = max(0.5, keepWarmIdleThresholdMs)
        self.keepWarmMatrixDim = max(64, keepWarmMatrixDim)
        self.maxHopsPerLink = max(1, maxHopsPerLink)
    }
}

public struct MiniMeshSSRSnapshotMeta: Sendable, Equatable {
    public let stepIndex: Int
    public let tokenID: Int32
    public let generationID: UInt64
    public let byteSize: Int

    public init(stepIndex: Int, tokenID: Int32, generationID: UInt64, byteSize: Int) {
        self.stepIndex = stepIndex
        self.tokenID = tokenID
        self.generationID = generationID
        self.byteSize = max(0, byteSize)
    }
}

public enum MiniMeshSSRError: Error, Sendable, Equatable {
    case invalidAcceptedCount(requested: Int, available: Int)
    case invalidExpertCount(Int)
    case invalidRankCount(Int)
}

public struct MiniMeshSSRJournal: Sendable, Equatable {
    public private(set) var snapshots: [MiniMeshSSRSnapshotMeta]
    public private(set) var nextGenerationID: UInt64
    public private(set) var rollbackCount: Int

    public init(initialGenerationID: UInt64 = 1) {
        self.snapshots = []
        self.nextGenerationID = max(1, initialGenerationID)
        self.rollbackCount = 0
    }

    public mutating func recordSnapshot(tokenID: Int32, byteSize: Int) -> MiniMeshSSRSnapshotMeta {
        let meta = MiniMeshSSRSnapshotMeta(
            stepIndex: snapshots.count,
            tokenID: tokenID,
            generationID: nextGenerationID,
            byteSize: byteSize
        )
        nextGenerationID &+= 1
        snapshots.append(meta)
        return meta
    }

    public mutating func rollback(keepingAcceptedCount acceptedCount: Int) throws(MiniMeshSSRError) -> MiniMeshSSRSnapshotMeta? {
        guard acceptedCount >= 0, acceptedCount <= snapshots.count else {
            throw .invalidAcceptedCount(requested: acceptedCount, available: snapshots.count)
        }
        if acceptedCount < snapshots.count {
            snapshots.removeSubrange(acceptedCount ..< snapshots.count)
            rollbackCount += 1
        }
        return snapshots.last
    }

    public var totalBytes: Int {
        snapshots.reduce(0) { $0 + $1.byteSize }
    }
}

public struct MiniMesh3DSliceSpec: Sendable, Equatable {
    public let rank: Int
    public let expertRange: Range<Int>
    public let estimatedBytes: Int64

    public init(rank: Int, expertRange: Range<Int>, estimatedBytes: Int64) {
        self.rank = rank
        self.expertRange = expertRange
        self.estimatedBytes = estimatedBytes
    }
}

public struct MiniMeshKeepWarmDecision: Sendable, Equatable {
    public let shouldPulse: Bool
    public let matrixDim: Int
    public let estimatedBufferBytes: Int

    public init(shouldPulse: Bool, matrixDim: Int, estimatedBufferBytes: Int) {
        self.shouldPulse = shouldPulse
        self.matrixDim = matrixDim
        self.estimatedBufferBytes = estimatedBufferBytes
    }
}

public enum MiniMeshPlanner {
    public static func planKeepWarm(
        isDecodePhase: Bool,
        idleMilliseconds: Double,
        config: MiniMeshSSRConfig = MiniMeshSSRConfig()
    ) -> MiniMeshKeepWarmDecision {
        guard isDecodePhase, idleMilliseconds.isFinite, idleMilliseconds >= config.keepWarmIdleThresholdMs else {
            return MiniMeshKeepWarmDecision(shouldPulse: false, matrixDim: 0, estimatedBufferBytes: 0)
        }
        let dim = config.keepWarmMatrixDim
        let bytes = dim * dim * 4
        return MiniMeshKeepWarmDecision(shouldPulse: true, matrixDim: dim, estimatedBufferBytes: bytes)
    }

    public static func plan3DMoESlices(
        expertCount: Int,
        rankCount: Int,
        bytesPerExpert: Int64
    ) throws(MiniMeshSSRError) -> [MiniMesh3DSliceSpec] {
        guard expertCount > 0 else { throw .invalidExpertCount(expertCount) }
        guard rankCount > 0 else { throw .invalidRankCount(rankCount) }
        let safeBytes = max(0, bytesPerExpert)
        let base = expertCount / rankCount
        let remainder = expertCount % rankCount
        var slices: [MiniMesh3DSliceSpec] = []
        slices.reserveCapacity(rankCount)
        var cursor = 0
        for rank in 0 ..< rankCount {
            let count = base + (rank < remainder ? 1 : 0)
            let end = cursor + count
            let (total, overflow) = Int64(count).multipliedReportingOverflow(by: safeBytes)
            slices.append(MiniMesh3DSliceSpec(
                rank: rank,
                expertRange: cursor ..< end,
                estimatedBytes: overflow ? Int64.max : total
            ))
            cursor = end
        }
        return slices
    }
}
