public struct LastKVChunkPlanCore: Equatable, Sendable {
    public struct Slice: Equatable, Sendable {
        public let start: Int
        public let absoluteStart: Int
        public let take: Int
        public let olderDeep: Int
        public let prevBlended: Int
        public let activeCurrent: Int
        public let commitsBoundary: Bool
    }

    public struct Slices: Sequence, IteratorProtocol, Sendable {
        let seen: Int
        let incoming: Int
        let chunkSize: Int
        var start = 0

        public mutating func next() -> Slice? {
            guard start < incoming else { return nil }
            let offset = seen + start
            let active = offset % chunkSize
            let take = Swift.min(incoming - start, chunkSize - active)
            let previous = offset >= chunkSize ? chunkSize : 0
            defer { start += take }
            return Slice(
                start: start, absoluteStart: offset, take: take, olderDeep: offset - active - previous,
                prevBlended: previous, activeCurrent: active + take, commitsBoundary: active + take == chunkSize
            )
        }
    }

    public struct Footprint: Equatable, Sendable {
        public let deepTokens: Int
        public let previousTokens: Int
        public let currentTokens: Int
        public let noAliasBytes: ByteCount
        public let aliasedBytes: ByteCount
        public let reservedBytes: ByteCount
    }

    public let chunkSize: Int
    public let numHiddenLayers: Int
    public let maxPositionEmbeddings: Int
    public let bytesPerRow: Int64
    public let ringBytes: Int64

    public init(_ config: LastKVConfiguration) {
        chunkSize = config.chunkSize
        numHiddenLayers = config.numHiddenLayers
        maxPositionEmbeddings = config.maxPositionEmbeddings
        bytesPerRow = Int64(config.numKeyValueHeads * config.headDim * 4)
        ringBytes = Int64(2 * numHiddenLayers * chunkSize) * bytesPerRow
    }

    public func slices(seenTokens: Int, incomingLength: Int) throws(BasaltError) -> Slices {
        guard (0 ... maxPositionEmbeddings).contains(seenTokens),
              (0 ... maxPositionEmbeddings - seenTokens).contains(incomingLength) else {
            throw .invalidRequestStructure(details: "LastKV slice exceeds the allowed context")
        }
        return Slices(seen: seenTokens, incoming: incomingLength, chunkSize: chunkSize)
    }

    public func footprint(seenTokens: Int) throws(BasaltError) -> Footprint {
        guard (0 ... maxPositionEmbeddings).contains(seenTokens) else {
            throw .invalidRequestStructure(details: "LastKV offset exceeds the allowed context")
        }
        let current = seenTokens % chunkSize
        let deep = seenTokens - current
        let previous = deep == 0 ? 0 : chunkSize
        let rows = deep + numHiddenLayers * (previous + current)
        return Footprint(
            deepTokens: deep, previousTokens: previous, currentTokens: current,
            noAliasBytes: ByteCount(Int64(rows) * bytesPerRow),
            aliasedBytes: ByteCount(Int64(rows - previous) * bytesPerRow),
            reservedBytes: reservedBytes(tokens: TokenCount(seenTokens))
        )
    }

    func reservedBytes(tokens: TokenCount) -> ByteCount {
        let bytes = Int128(max(0, tokens.rawValue)) * Int128(bytesPerRow) + Int128(ringBytes)
        return ByteCount(Int64(clamping: bytes))
    }

    func maxTokens(fitting budget: ByteCount) -> TokenCount {
        guard budget.rawValue > ringBytes else { return 0 }
        return TokenCount(min(Int((budget.rawValue - ringBytes) / bytesPerRow), maxPositionEmbeddings))
    }
}
