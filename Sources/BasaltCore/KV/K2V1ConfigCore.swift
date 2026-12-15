import Foundation

public enum K2V1StorageMode: String, Sendable, Codable, CaseIterable, Equatable {
    case unifiedMemory = "k2v1"
    case diskSpill = "k2v1_disk"
}

public struct K2V1TwoTierPolicy: Sendable, Codable, Equatable {
    public var topKRefinement: Int
    public var sinkTokens: Int
    public var recentProtectTokens: Int
    public var exactThresholdTokens: Int

    public init(
        topKRefinement: Int = 512,
        sinkTokens: Int = 4,
        recentProtectTokens: Int = 64,
        exactThresholdTokens: Int = 1024
    ) {
        self.topKRefinement = topKRefinement
        self.sinkTokens = sinkTokens
        self.recentProtectTokens = recentProtectTokens
        self.exactThresholdTokens = exactThresholdTokens
    }
}

public struct K2V1DiskPolicy: Sendable, Codable, Equatable {
    public var lruSlots: Int
    public var lookaheadLayers: Int
    public var prefetchTopK: Int

    public init(
        lruSlots: Int = 4096,
        lookaheadLayers: Int = 2,
        prefetchTopK: Int = 512
    ) {
        self.lruSlots = lruSlots
        self.lookaheadLayers = lookaheadLayers
        self.prefetchTopK = prefetchTopK
    }
}

public struct K2V1Config: Sendable, Codable, Equatable {
    public var mode: K2V1StorageMode
    public var policy: K2V1TwoTierPolicy
    public var disk: K2V1DiskPolicy

    public static let defaultTopKRefinement = 512
    public static let defaultLRUSlots = 4096
    public static let defaultSinkTokens = 4
    public static let defaultRecentProtectTokens = 64
    public static let defaultExactThresholdTokens = 1024
    public static let defaultLookaheadLayers = 2
    public static let defaultPrefetchTopK = 512

    public static let defaultUnified = K2V1Config(mode: .unifiedMemory)
    public static let defaultDisk = K2V1Config(mode: .diskSpill)

    public init(
        mode: K2V1StorageMode = .unifiedMemory,
        policy: K2V1TwoTierPolicy = K2V1TwoTierPolicy(),
        disk: K2V1DiskPolicy = K2V1DiskPolicy()
    ) {
        self.mode = mode
        self.policy = policy
        self.disk = disk
    }

    public var topKRefinement: Int { policy.topKRefinement }
    public var sinkTokens: Int { policy.sinkTokens }
    public var recentProtectTokens: Int { policy.recentProtectTokens }
    public var exactThresholdTokens: Int { policy.exactThresholdTokens }
    public var lruSlots: Int { disk.lruSlots }
    public var lookaheadLayers: Int { disk.lookaheadLayers }
    public var prefetchTopK: Int { disk.prefetchTopK }

    public func validated() throws(BasaltError) -> K2V1Config {
        guard policy.topKRefinement >= 1 else {
            throw .invalidRequestStructure(details: "k2v1 topKRefinement must be >= 1, got \(policy.topKRefinement)")
        }
        guard policy.sinkTokens >= 0, policy.recentProtectTokens >= 0 else {
            throw .invalidRequestStructure(details: "k2v1 sinkTokens and recentProtectTokens must be non-negative")
        }
        let minSlots = policy.sinkTokens + policy.recentProtectTokens + 16
        guard disk.lruSlots >= minSlots else {
            throw .invalidRequestStructure(details: "k2v1 lruSlots (\(disk.lruSlots)) must be >= \(minSlots)")
        }
        guard disk.lookaheadLayers >= 1, disk.prefetchTopK >= 1 else {
            throw .invalidRequestStructure(details: "k2v1 lookaheadLayers and prefetchTopK must be >= 1")
        }
        return self
    }
}

public struct K2V1TokenRecordLayout: Sendable, Equatable {
    public static let q8BlockSize = 32
    public static let scaleByteCount = 2

    public let kvHeads: Int
    public let headDim: Int
    public let groupsPerHead: Int
    public let i8BytesPerToken: Int
    public let scaleBytesPerToken: Int
    public let tokenRecordBytes: Int

    public init(kvHeads: Int, headDim: Int) {
        precondition(kvHeads > 0 && headDim > 0 && headDim.isMultiple(of: Self.q8BlockSize))
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.groupsPerHead = headDim / Self.q8BlockSize
        self.i8BytesPerToken = 2 * kvHeads * headDim
        self.scaleBytesPerToken = 2 * kvHeads * groupsPerHead * Self.scaleByteCount
        self.tokenRecordBytes = i8BytesPerToken + scaleBytesPerToken
    }
}

public enum K2V1ByteBudget {
    public static let q8BytesPerElement = 1.0 + 2.0 / Double(K2V1TokenRecordLayout.q8BlockSize)

    public static func k2BytesPerElement(headDim: Int) -> Double {
        2.0 / 8.0 + Double(K2V1TokenRecordLayout.scaleByteCount) / Double(max(32, headDim))
    }

    public static func v1BytesPerElement(headDim: Int) -> Double {
        1.0 / 8.0 + Double(K2V1TokenRecordLayout.scaleByteCount) / Double(max(32, headDim))
    }

    public static func residentRAMBytes(
        tokens: Int,
        fullLayers: Int,
        kvHeads: Int,
        headDim: Int,
        config: K2V1Config
    ) -> Int64 {
        let t = max(0, tokens)
        let layers = max(0, fullLayers)
        let elemsPerLayerToken = Double(kvHeads * headDim)
        let k2v1PerLayerToken = elemsPerLayerToken * (k2BytesPerElement(headDim: headDim) + v1BytesPerElement(headDim: headDim))
        switch config.mode {
        case .unifiedMemory:
            let q8PerLayerToken = 2.0 * elemsPerLayerToken * q8BytesPerElement
            return Int64(Double(t * layers) * (k2v1PerLayerToken + q8PerLayerToken))
        case .diskSpill:
            let layout = K2V1TokenRecordLayout(kvHeads: kvHeads, headDim: headDim)
            let lruPerLayer = Int64(config.lruSlots) * Int64(layout.tokenRecordBytes)
            let growing = Int64(Double(t * layers) * k2v1PerLayerToken)
            return Int64(layers) * lruPerLayer + growing
        }
    }

    public static func diskSpillBytes(tokens: Int, fullLayers: Int, kvHeads: Int, headDim: Int, mode: K2V1StorageMode) -> Int64 {
        guard mode == .diskSpill else { return 0 }
        let layout = K2V1TokenRecordLayout(kvHeads: kvHeads, headDim: headDim)
        return Int64(max(0, tokens)) * Int64(max(0, fullLayers)) * Int64(layout.tokenRecordBytes)
    }
}

public enum K2V1LookaheadPlanner {
    public static func targetLayer(
        after currentLayer: Int,
        lookaheadLayers: Int = K2V1Config.defaultLookaheadLayers,
        isFullAttention: [Bool]
    ) -> Int? {
        let candidate = currentLayer + max(1, lookaheadLayers)
        guard isFullAttention.indices.contains(candidate), isFullAttention[candidate] else {
            return nil
        }
        return candidate
    }
}
