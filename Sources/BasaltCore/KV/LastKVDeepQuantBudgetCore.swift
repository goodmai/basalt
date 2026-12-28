public struct LastKVDeepQuantSpec: Sendable, Codable, Equatable, Hashable {
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let defaultBits = 4
    public static let defaultGroupSize = 64

    public let bits: Int
    public let groupSize: Int

    public init(bits: Int = defaultBits, groupSize: Int = defaultGroupSize) throws(BasaltError) {
        guard Self.supportedBits.contains(bits) else {
            throw .invalidRequestStructure(details: "LastKV deep KV quantization supports only 4-bit or 8-bit, got \(bits)")
        }
        guard Self.supportedGroupSizes.contains(groupSize) else {
            throw .invalidRequestStructure(details: "LastKV deep KV groupSize must be one of 32, 64, or 128, got \(groupSize)")
        }
        self.bits = bits
        self.groupSize = groupSize
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let bits = try container.decode(Int.self, forKey: .bits)
        let groupSize = try container.decode(Int.self, forKey: .groupSize)
        do {
            try self.init(bits: bits, groupSize: groupSize)
        } catch {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "\(error)")
            )
        }
    }

    public func validateHeadDim(_ headDim: Int) throws(BasaltError) {
        guard (1 ... KVCacheGeometry.maxDimension).contains(headDim),
              headDim.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(
                details: "LastKV headDim \(headDim) must be in 1...\(KVCacheGeometry.maxDimension) and divisible by groupSize \(groupSize)"
            )
        }
    }

    public func packedWords(forHeadDim headDim: Int) throws(BasaltError) -> Int {
        try validateHeadDim(headDim)
        return (headDim * bits) / 32
    }

    public func groupCount(forHeadDim headDim: Int) throws(BasaltError) -> Int {
        try validateHeadDim(headDim)
        return headDim / groupSize
    }
}

public struct LastKVDeepQuantBudgetCore: Sendable, Codable, Equatable {
    public static let activeElementBytes: Int64 = 2
    public static let scaleElementBytes: Int64 = 2
    public static let target500MiB = ByteCount(500 * (1 << 20))

    public let geometry: Geometry
    public let spec: LastKVDeepQuantSpec
    public let fullPrecisionBytesPerRow: Int64
    public let deepPackedBytesPerRow: Int64
    public let deepGroupParamBytesPerRow: Int64
    public let deepQuantizedBytesPerRow: Int64
    public let oneChunkRingBytes: Int64
    public let twoChunkRingReservedBytes: Int64

    public var bits: Int { spec.bits }
    public var groupSize: Int { spec.groupSize }
    public var chunkSize: Int { geometry.chunkSize }
    public var numHiddenLayers: Int { geometry.numHiddenLayers }
    public var numKeyValueHeads: Int { geometry.numKeyValueHeads }
    public var headDim: Int { geometry.headDim }
    public var maxPositionEmbeddings: Int { geometry.maxPositionEmbeddings }

    public init(geometry: Geometry, spec: LastKVDeepQuantSpec) throws(BasaltError) {
        let validatedGeometry = try Geometry(
            numHiddenLayers: geometry.numHiddenLayers,
            numKeyValueHeads: geometry.numKeyValueHeads,
            headDim: geometry.headDim,
            chunkSize: geometry.chunkSize,
            maxPositionEmbeddings: geometry.maxPositionEmbeddings
        )
        let validatedSpec = try LastKVDeepQuantSpec(bits: spec.bits, groupSize: spec.groupSize)
        try validatedSpec.validateHeadDim(validatedGeometry.headDim)
        let kvHeads = Int128(validatedGeometry.numKeyValueHeads)
        let dim = Int128(validatedGeometry.headDim)
        let layers = Int128(validatedGeometry.numHiddenLayers)
        let chunk = Int128(validatedGeometry.chunkSize)
        let fullRow = 2 * kvHeads * dim * Int128(Self.activeElementBytes)
        let packedRow = (2 * kvHeads * dim * Int128(validatedSpec.bits)) / 8
        let groupRow = 2 * kvHeads * (dim / Int128(validatedSpec.groupSize)) * (2 * Int128(Self.scaleElementBytes))
        let quantRow = packedRow + groupRow
        let oneChunkRing = layers * chunk * fullRow
        let twoChunkRing = 2 * oneChunkRing
        let maxDeepBF16 = Int128(validatedGeometry.maxPositionEmbeddings) * fullRow + twoChunkRing
        let maxDeepQuant = Int128(validatedGeometry.maxPositionEmbeddings) * quantRow + twoChunkRing
        _ = try Self.checkedInt64(maxDeepBF16, label: "maxBF16ReservedBytes")
        _ = try Self.checkedInt64(maxDeepQuant, label: "maxQuantizedReservedBytes")

        self.geometry = validatedGeometry
        self.spec = validatedSpec
        self.fullPrecisionBytesPerRow = try Self.checkedInt64(fullRow, label: "fullPrecisionBytesPerRow")
        self.deepPackedBytesPerRow = try Self.checkedInt64(packedRow, label: "deepPackedBytesPerRow")
        self.deepGroupParamBytesPerRow = try Self.checkedInt64(groupRow, label: "deepGroupParamBytesPerRow")
        self.deepQuantizedBytesPerRow = try Self.checkedInt64(quantRow, label: "deepQuantizedBytesPerRow")
        self.oneChunkRingBytes = try Self.checkedInt64(oneChunkRing, label: "oneChunkRingBytes")
        self.twoChunkRingReservedBytes = try Self.checkedInt64(twoChunkRing, label: "twoChunkRingReservedBytes")
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let geometry = try container.decode(Geometry.self, forKey: .geometry)
        let spec = try container.decode(LastKVDeepQuantSpec.self, forKey: .spec)
        let rebuilt: LastKVDeepQuantBudgetCore
        do {
            rebuilt = try LastKVDeepQuantBudgetCore(geometry: geometry, spec: spec)
        } catch {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "\(error)")
            )
        }
        let checks: [(CodingKeys, Int64)] = [
            (.fullPrecisionBytesPerRow, rebuilt.fullPrecisionBytesPerRow),
            (.deepPackedBytesPerRow, rebuilt.deepPackedBytesPerRow),
            (.deepGroupParamBytesPerRow, rebuilt.deepGroupParamBytesPerRow),
            (.deepQuantizedBytesPerRow, rebuilt.deepQuantizedBytesPerRow),
            (.oneChunkRingBytes, rebuilt.oneChunkRingBytes),
            (.twoChunkRingReservedBytes, rebuilt.twoChunkRingReservedBytes),
        ]
        for (key, expected) in checks {
            if let decoded = try container.decodeIfPresent(Int64.self, forKey: key), decoded != expected {
                throw DecodingError.dataCorruptedError(
                    forKey: key, in: container, debugDescription: "derived field mismatch"
                )
            }
        }
        self = rebuilt
    }
}

extension LastKVDeepQuantBudgetCore {
    public struct Geometry: Sendable, Codable, Equatable {
        public let numHiddenLayers: Int
        public let numKeyValueHeads: Int
        public let headDim: Int
        public let chunkSize: Int
        public let maxPositionEmbeddings: Int

        public init(
            numHiddenLayers: Int,
            numKeyValueHeads: Int,
            headDim: Int,
            chunkSize: Int,
            maxPositionEmbeddings: Int
        ) throws(BasaltError) {
            let maxDim = KVCacheGeometry.maxDimension
            let maxSeq = Int(Int32.max)
            guard (1 ... maxDim).contains(numHiddenLayers),
                  (1 ... maxDim).contains(numKeyValueHeads),
                  (1 ... maxDim).contains(headDim),
                  (1 ... maxSeq).contains(chunkSize),
                  (1 ... maxSeq).contains(maxPositionEmbeddings) else {
                throw .invalidRequestStructure(details: "LastKV deep quantization geometry dimensions are out of range")
            }
            self.numHiddenLayers = numHiddenLayers
            self.numKeyValueHeads = numKeyValueHeads
            self.headDim = headDim
            self.chunkSize = chunkSize
            self.maxPositionEmbeddings = maxPositionEmbeddings
        }

        public init(_ configuration: LastKVConfiguration) throws(BasaltError) {
            try self.init(
                numHiddenLayers: configuration.numHiddenLayers,
                numKeyValueHeads: configuration.numKeyValueHeads,
                headDim: configuration.headDim,
                chunkSize: configuration.chunkSize,
                maxPositionEmbeddings: configuration.maxPositionEmbeddings
            )
        }

        public init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let layers = try c.decode(Int.self, forKey: .numHiddenLayers)
            let kvHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
            let dim = try c.decode(Int.self, forKey: .headDim)
            let chunk = try c.decode(Int.self, forKey: .chunkSize)
            let maxPos = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
            do {
                try self.init(
                    numHiddenLayers: layers,
                    numKeyValueHeads: kvHeads,
                    headDim: dim,
                    chunkSize: chunk,
                    maxPositionEmbeddings: maxPos
                )
            } catch let err as BasaltError {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "\(err)")
                )
            }
        }
    }

    public struct Footprint: Sendable, Codable, Equatable {
        public let seenTokens: Int
        public let deepTokens: Int
        public let deepReservedTokens: Int
        public let previousTokens: Int
        public let currentTokens: Int
        public let deepPackedLiveBytes: ByteCount
        public let deepGroupParamLiveBytes: ByteCount
        public let deepLiveBytes: ByteCount
        public let ringPreviousLiveBytes: ByteCount
        public let ringCurrentLiveBytes: ByteCount
        public let ringLiveBytes: ByteCount
        public let liveTotalBytes: ByteCount
        public let deepReservedBytes: ByteCount
        public let ringReservedBytes: ByteCount
        public let reservedTotalBytes: ByteCount
        public let chunkQuantizeWorkspaceBytes: ByteCount
        public let chunkDequantizeWorkspaceBytes: ByteCount
        public let transientWorkspaceBytes: ByteCount
        public let fullDequantizeWorkspaceBytes: ByteCount
        public let bf16DeepLiveBytes: ByteCount
        public let bf16LiveTotalBytes: ByteCount
        public let bf16ReservedTotalBytes: ByteCount

        public var deepCompressionRatio: Double {
            guard deepLiveBytes.rawValue > 0 else { return 1.0 }
            return Double(bf16DeepLiveBytes.rawValue) / Double(deepLiveBytes.rawValue)
        }

        public var liveSavingsBytes: ByteCount {
            bf16LiveTotalBytes - liveTotalBytes
        }

        public var reservedSavingsBytes: ByteCount {
            bf16ReservedTotalBytes - reservedTotalBytes
        }

        public var livePeakWorkingBytes: ByteCount {
            ByteCount(Int64(clamping: Int128(liveTotalBytes.rawValue) + Int128(transientWorkspaceBytes.rawValue)))
        }

        public var reservedPeakWorkingBytes: ByteCount {
            ByteCount(Int64(clamping: Int128(reservedTotalBytes.rawValue) + Int128(transientWorkspaceBytes.rawValue)))
        }
    }
}

extension LastKVDeepQuantBudgetCore {
    private struct TokenBreakdown {
        let seen: Int
        let deep: Int
        let reservedDeep: Int
        let previous: Int
        let current: Int
    }

    public func footprint(
        seenTokens: Int,
        deepCapacityTokens: Int? = nil
    ) throws(BasaltError) -> Footprint {
        guard (0 ... geometry.maxPositionEmbeddings).contains(seenTokens) else {
            throw .invalidRequestStructure(
                details: "LastKV seenTokens \(seenTokens) exceeds maxPositionEmbeddings \(geometry.maxPositionEmbeddings)"
            )
        }
        let current = seenTokens % geometry.chunkSize
        let deep = seenTokens - current
        let tokens = TokenBreakdown(
            seen: seenTokens,
            deep: deep,
            reservedDeep: try resolveDeepReservedTokens(seenTokens: seenTokens, deepTokens: deep, override: deepCapacityTokens),
            previous: deep == 0 ? 0 : geometry.chunkSize,
            current: current
        )
        return try assembleFootprint(tokens)
    }

    public func deepBankBytes(tokens: Int) throws(BasaltError) -> ByteCount {
        guard (0 ... Int(Int32.max)).contains(tokens) else {
            throw .invalidRequestStructure(details: "LastKV deep bank token count \(tokens) is out of range")
        }
        return try Self.checkedByteCount(Int128(tokens) * Int128(deepQuantizedBytesPerRow), label: "deepBankBytes")
    }

    public func maxTokens(fitting budget: ByteCount) -> TokenCount {
        guard budget.rawValue > twoChunkRingReservedBytes else { return .zero }
        let available = Int128(budget.rawValue) - Int128(twoChunkRingReservedBytes)
        let fitting = available / Int128(deepQuantizedBytesPerRow)
        let capped = min(fitting, Int128(geometry.maxPositionEmbeddings))
        return TokenCount(Int(capped))
    }

    private func assembleFootprint(_ t: TokenBreakdown) throws(BasaltError) -> Footprint {
        let layers = Int128(geometry.numHiddenLayers)
        let deep128 = Int128(t.deep)
        let deepPacked = deep128 * Int128(deepPackedBytesPerRow)
        let deepGroup = deep128 * Int128(deepGroupParamBytesPerRow)
        let deepLive = deepPacked + deepGroup
        let ringPrev = layers * Int128(t.previous) * Int128(fullPrecisionBytesPerRow)
        let ringCur = layers * Int128(t.current) * Int128(fullPrecisionBytesPerRow)
        let ringLive = ringPrev + ringCur
        let deepReserved = Int128(t.reservedDeep) * Int128(deepQuantizedBytesPerRow)
        let ringReserved = Int128(twoChunkRingReservedBytes)
        let chunkQuant = t.seen > 0 ? Int128(geometry.chunkSize) * Int128(deepQuantizedBytesPerRow) : 0
        let chunkDequant = t.deep > 0 ? Int128(geometry.chunkSize) * Int128(fullPrecisionBytesPerRow) : 0
        let fullDequant = deep128 * Int128(fullPrecisionBytesPerRow)
        let bf16Reserved = Int128(t.reservedDeep) * Int128(fullPrecisionBytesPerRow) + ringReserved
        return Footprint(
            seenTokens: t.seen, deepTokens: t.deep, deepReservedTokens: t.reservedDeep,
            previousTokens: t.previous, currentTokens: t.current,
            deepPackedLiveBytes: try Self.checkedByteCount(deepPacked, label: "deepPackedLiveBytes"),
            deepGroupParamLiveBytes: try Self.checkedByteCount(deepGroup, label: "deepGroupParamLiveBytes"),
            deepLiveBytes: try Self.checkedByteCount(deepLive, label: "deepLiveBytes"),
            ringPreviousLiveBytes: try Self.checkedByteCount(ringPrev, label: "ringPreviousLiveBytes"),
            ringCurrentLiveBytes: try Self.checkedByteCount(ringCur, label: "ringCurrentLiveBytes"),
            ringLiveBytes: try Self.checkedByteCount(ringLive, label: "ringLiveBytes"),
            liveTotalBytes: try Self.checkedByteCount(deepLive + ringLive, label: "liveTotalBytes"),
            deepReservedBytes: try Self.checkedByteCount(deepReserved, label: "deepReservedBytes"),
            ringReservedBytes: try Self.checkedByteCount(ringReserved, label: "ringReservedBytes"),
            reservedTotalBytes: try Self.checkedByteCount(deepReserved + ringReserved, label: "reservedTotalBytes"),
            chunkQuantizeWorkspaceBytes: try Self.checkedByteCount(chunkQuant, label: "chunkQuantizeWorkspaceBytes"),
            chunkDequantizeWorkspaceBytes: try Self.checkedByteCount(chunkDequant, label: "chunkDequantizeWorkspaceBytes"),
            transientWorkspaceBytes: try Self.checkedByteCount(chunkQuant + chunkDequant, label: "transientWorkspaceBytes"),
            fullDequantizeWorkspaceBytes: try Self.checkedByteCount(fullDequant, label: "fullDequantizeWorkspaceBytes"),
            bf16DeepLiveBytes: try Self.checkedByteCount(fullDequant, label: "bf16DeepLiveBytes"),
            bf16LiveTotalBytes: try Self.checkedByteCount(fullDequant + ringLive, label: "bf16LiveTotalBytes"),
            bf16ReservedTotalBytes: try Self.checkedByteCount(bf16Reserved, label: "bf16ReservedTotalBytes")
        )
    }

    private func resolveDeepReservedTokens(
        seenTokens: Int,
        deepTokens: Int,
        override: Int?
    ) throws(BasaltError) -> Int {
        if let override {
            guard override >= deepTokens, override <= Int(Int32.max) else {
                throw .invalidRequestStructure(
                    details: "LastKV deepCapacityTokens \(override) must be in \(deepTokens)...\(Int(Int32.max))"
                )
            }
            return override
        }
        guard seenTokens > 0 else { return 0 }
        let chunk = Int128(geometry.chunkSize)
        let chunks = (Int128(seenTokens) + chunk - 1) / chunk
        let aligned = chunks * chunk
        guard aligned <= Int128(Int.max) else {
            throw .invalidRequestStructure(details: "LastKV aligned deep token capacity exceeds Int capacity")
        }
        return Int(aligned)
    }

    private static func checkedInt64(_ value: Int128, label: String) throws(BasaltError) -> Int64 {
        guard value >= 0, value <= Int128(Int64.max) else {
            throw .invalidRequestStructure(details: "LastKV \(label) exceeds Int64 capacity")
        }
        return Int64(value)
    }

    private static func checkedByteCount(_ value: Int128, label: String) throws(BasaltError) -> ByteCount {
        ByteCount(try checkedInt64(value, label: label))
    }
}

extension LastKVDeepQuantBudgetCore {
    public init(_ configuration: LastKVConfiguration, spec: LastKVDeepQuantSpec) throws(BasaltError) {
        try self.init(geometry: try Geometry(configuration), spec: spec)
    }

    public init(
        _ configuration: LastKVConfiguration,
        bits: Int = LastKVDeepQuantSpec.defaultBits,
        groupSize: Int = LastKVDeepQuantSpec.defaultGroupSize
    ) throws(BasaltError) {
        let validatedSpec = try LastKVDeepQuantSpec(bits: bits, groupSize: groupSize)
        try self.init(geometry: try Geometry(configuration), spec: validatedSpec)
    }
}
