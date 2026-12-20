import Foundation

public enum PHOTONParallelL0Mode: String, CaseIterable, Codable, Sendable {
    case off
    case verify
    case direct
}

public enum PHOTONTrunkQuantMode: String, CaseIterable, Codable, Sendable {
    case none
    case lamqRTR2 = "lamq:rtr2"
}

public struct PHOTONDecodeBoostOptions: Sendable, Equatable, Codable {
    public var lmHeadShortlistSize: Int?
    public var parallelL0: PHOTONParallelL0Mode
    public var trunkQuant: PHOTONTrunkQuantMode
    public var useFusedTop2Argmax: Bool

    public static let disabled = PHOTONDecodeBoostOptions()

    enum CodingKeys: String, CodingKey {
        case lmHeadShortlistSize
        case parallelL0
        case trunkQuant
        case useFusedTop2Argmax
    }

    public init(
        lmHeadShortlistSize: Int? = nil,
        parallelL0: PHOTONParallelL0Mode = .off,
        trunkQuant: PHOTONTrunkQuantMode = .none,
        useFusedTop2Argmax: Bool = false
    ) {
        self.lmHeadShortlistSize = lmHeadShortlistSize
        self.parallelL0 = parallelL0
        self.trunkQuant = trunkQuant
        self.useFusedTop2Argmax = useFusedTop2Argmax
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        lmHeadShortlistSize = try c.decodeIfPresent(Int.self, forKey: .lmHeadShortlistSize)
        parallelL0 = try c.decodeIfPresent(PHOTONParallelL0Mode.self, forKey: .parallelL0) ?? .off
        trunkQuant = try c.decodeIfPresent(PHOTONTrunkQuantMode.self, forKey: .trunkQuant) ?? .none
        useFusedTop2Argmax = try c.decodeIfPresent(Bool.self, forKey: .useFusedTop2Argmax) ?? false
    }

    public var isActive: Bool {
        lmHeadShortlistSize != nil || parallelL0 != .off || trunkQuant != .none || useFusedTop2Argmax
    }

    public var requiresCustomIterator: Bool {
        lmHeadShortlistSize != nil || parallelL0 != .off || useFusedTop2Argmax
    }

    public func validated() throws(BasaltError) -> PHOTONDecodeBoostOptions {
        if let shortlist = lmHeadShortlistSize, shortlist <= 0 {
            throw .invalidRequestStructure(
                details: "PHOTON lm_head shortlist size must be positive, got \(shortlist)"
            )
        }
        return self
    }
}

public struct PHOTONDecodeBoostTelemetry: Sendable, Equatable, Codable {
    public struct Shortlist: Sendable, Equatable, Codable {
        public var requestedSize: Int?
        public var activeSize: Int?
        public var requestsTotal: Int
        public var fallbackRequests: Int
        public var promptOOVTokens: Int

        public init(
            requestedSize: Int? = nil,
            activeSize: Int? = nil,
            requestsTotal: Int = 0,
            fallbackRequests: Int = 0,
            promptOOVTokens: Int = 0
        ) {
            self.requestedSize = requestedSize
            self.activeSize = activeSize
            self.requestsTotal = requestsTotal
            self.fallbackRequests = fallbackRequests
            self.promptOOVTokens = promptOOVTokens
        }
    }

    public struct ParallelL0: Sendable, Equatable, Codable {
        public var mode: PHOTONParallelL0Mode
        public var chunksAttempted: Int
        public var draftedTokens: Int
        public var acceptedTokens: Int
        public var verifyPasses: Int

        public init(
            mode: PHOTONParallelL0Mode = .off,
            chunksAttempted: Int = 0,
            draftedTokens: Int = 0,
            acceptedTokens: Int = 0,
            verifyPasses: Int = 0
        ) {
            self.mode = mode
            self.chunksAttempted = chunksAttempted
            self.draftedTokens = draftedTokens
            self.acceptedTokens = acceptedTokens
            self.verifyPasses = verifyPasses
        }
    }

    public struct TrunkQuant: Sendable, Equatable, Codable {
        public var mode: PHOTONTrunkQuantMode
        public var layersReplaced: Int
        public var bytesBefore: Int64
        public var bytesAfter: Int64

        public init(
            mode: PHOTONTrunkQuantMode = .none,
            layersReplaced: Int = 0,
            bytesBefore: Int64 = 0,
            bytesAfter: Int64 = 0
        ) {
            self.mode = mode
            self.layersReplaced = layersReplaced
            self.bytesBefore = bytesBefore
            self.bytesAfter = bytesAfter
        }
    }

    public var shortlist: Shortlist
    public var parallel: ParallelL0
    public var trunk: TrunkQuant

    public init(
        shortlist: Shortlist = Shortlist(),
        parallel: ParallelL0 = ParallelL0(),
        trunk: TrunkQuant = TrunkQuant()
    ) {
        self.shortlist = shortlist
        self.parallel = parallel
        self.trunk = trunk
    }

    public var shortlistRequestedSize: Int? { shortlist.requestedSize }
    public var shortlistActiveSize: Int? { shortlist.activeSize }
    public var shortlistRequestsTotal: Int { shortlist.requestsTotal }
    public var shortlistFallbackRequests: Int { shortlist.fallbackRequests }
    public var shortlistPromptOOVTokens: Int { shortlist.promptOOVTokens }
    public var parallelMode: PHOTONParallelL0Mode { parallel.mode }
    public var parallelChunksAttempted: Int { parallel.chunksAttempted }
    public var parallelDraftedTokens: Int { parallel.draftedTokens }
    public var parallelAcceptedTokens: Int { parallel.acceptedTokens }
    public var parallelVerifyPasses: Int { parallel.verifyPasses }
    public var trunkQuantMode: PHOTONTrunkQuantMode { trunk.mode }
    public var trunkLayersReplaced: Int { trunk.layersReplaced }
    public var trunkBytesBefore: Int64 { trunk.bytesBefore }
    public var trunkBytesAfter: Int64 { trunk.bytesAfter }

    public var parallelAcceptanceRate: Double {
        guard parallel.draftedTokens > 0 else { return 0 }
        return Double(parallel.acceptedTokens) / Double(parallel.draftedTokens)
    }

    public var trunkCompressionRatio: Double {
        guard trunk.bytesAfter > 0 else { return 0 }
        return Double(trunk.bytesBefore) / Double(trunk.bytesAfter)
    }
}
