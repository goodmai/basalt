import Foundation

public enum LAMQSplitFormatID: Int, Sendable, Codable, Equatable, CaseIterable {
    case ht1 = 0
    case ht2 = 1
    case ht3 = 2
    case rtr1 = 3
    case rtr2 = 4
    case rtr3 = 5
    case rtr4 = 6
    case nvfp4 = 7
    case rtr1p5 = 8
    case rtr2p25 = 9
    case rtr2p5 = 10
    case rtr2p75 = 11
    case rtr3p5 = 12
    case rtr5 = 13

    public static let fibonacciHashMultiplier: UInt32 = 0x9E37_79B1

    private struct Metadata {
        let name: String
        let avgBPW: Double
        let weightsPerState: Int
        let lutEntries: Int
        let hashMult: UInt32
    }

    private static let metadataByID: [Metadata] = [
        Metadata(name: "ht1", avgBPW: 1.0, weightsPerState: 4, lutEntries: 512, hashMult: fibonacciHashMultiplier),
        Metadata(name: "ht2", avgBPW: 2.0, weightsPerState: 4, lutEntries: 512, hashMult: fibonacciHashMultiplier),
        Metadata(name: "ht3", avgBPW: 3.0, weightsPerState: 2, lutEntries: 1024, hashMult: fibonacciHashMultiplier),
        Metadata(name: "rtr1", avgBPW: 1.0, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr2", avgBPW: 2.0, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr3", avgBPW: 3.0, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr4", avgBPW: 4.0, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "nvfp4", avgBPW: 4.0, weightsPerState: 1, lutEntries: 16, hashMult: 0),
        Metadata(name: "rtr1p5", avgBPW: 1.5, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr2p25", avgBPW: 2.25, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr2p5", avgBPW: 2.5, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr2p75", avgBPW: 2.75, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr3p5", avgBPW: 3.5, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
        Metadata(name: "rtr5", avgBPW: 5.0, weightsPerState: 1, lutEntries: 4096, hashMult: 0),
    ]

    public init?(formatName: String) {
        guard let index = Self.metadataByID.firstIndex(where: { $0.name == formatName }) else { return nil }
        self.init(rawValue: index)
    }

    public var formatName: String { Self.metadataByID[rawValue].name }
    public var isNVFP4: Bool { self == .nvfp4 }
    public var isTrellis: Bool { !isNVFP4 }
    public var weightsPerState: Int { Self.metadataByID[rawValue].weightsPerState }
    public var lutEntries: Int { Self.metadataByID[rawValue].lutEntries }
    public var hashMultiplier: UInt32 { Self.metadataByID[rawValue].hashMult }
    public var averageBitsPerWeight: Double { Self.metadataByID[rawValue].avgBPW }
}

public enum LAMQRouterMode: String, Sendable, Codable, Equatable {
    case auto
    case highEffort = "he"
    case effort0
}

public struct LAMQFlashSplitSide: Sendable, Codable, Equatable {
    public var fid: Int
    public var loc: Int?
    public var codes: Int?
    public var scales: Int?
    public var outer: Float?

    public init(fid: Int, loc: Int? = nil, codes: Int? = nil, scales: Int? = nil, outer: Float? = nil) {
        self.fid = fid
        self.loc = loc
        self.codes = codes
        self.scales = scales
        self.outer = outer
    }
}

public struct LAMQFlashSplitExpert: Sendable, Codable, Equatable {
    public var kept: Bool
    public var gu: LAMQFlashSplitSide
    public var dn: LAMQFlashSplitSide
    public var off: Int?
    public var len: Int?

    public init(kept: Bool, gu: LAMQFlashSplitSide, dn: LAMQFlashSplitSide, off: Int? = nil, len: Int? = nil) {
        self.kept = kept
        self.gu = gu
        self.dn = dn
        self.off = off
        self.len = len
    }
}

public struct LAMQFlashSplitLayer: Sendable, Codable, Equatable {
    public var coldFile: String
    public var experts: [LAMQFlashSplitExpert]

    enum CodingKeys: String, CodingKey {
        case experts
        case coldFile = "cold_file"
    }

    public init(coldFile: String, experts: [LAMQFlashSplitExpert]) {
        self.coldFile = coldFile
        self.experts = experts
    }
}

public struct LAMQFlashSplitEmbed: Sendable, Codable, Equatable {
    public var file: String
    public var rows: Int
    public var dim: Int
    public var scalesOffset: Int

    enum CodingKeys: String, CodingKey {
        case file, rows, dim
        case scalesOffset = "scales_offset"
    }

    public init(file: String, rows: Int, dim: Int, scalesOffset: Int) {
        self.file = file
        self.rows = rows
        self.dim = dim
        self.scalesOffset = scalesOffset
    }
}

public struct LAMQFlashSplitL18PKM: Sendable, Codable, Equatable {
    public var subK: Int
    public var nHeads: Int
    public var keyDim: Int
    public var topK: Int
    public var embDim: Int
    public var silenceMargin: Float
    public var offset: Int
    public var packedBytes: Int
    public var scaleBytes: Int
    public var numRows: Int

    enum CodingKeys: String, CodingKey {
        case offset
        case subK = "sub_k"
        case nHeads = "n_heads"
        case keyDim = "key_dim"
        case topK = "top_k"
        case embDim = "emb_dim"
        case silenceMargin = "silence_margin"
        case packedBytes = "packed_bytes"
        case scaleBytes = "scale_bytes"
        case numRows = "num_rows"
    }
}

public struct LAMQFlashSplitL18TreeSpec: Sendable, Codable, Equatable {
    public var numNodes: Int
    public var numLeaves: Int
    public var maxDepth: Int
    public var offset: Int
    public var packedBytes: Int
    public var scaleBytes: Int

    enum CodingKeys: String, CodingKey {
        case offset
        case numNodes = "num_nodes"
        case numLeaves = "num_leaves"
        case maxDepth = "max_depth"
        case packedBytes = "packed_bytes"
        case scaleBytes = "scale_bytes"
    }
}

public struct LAMQFlashSplitL18Tree: Sendable, Codable, Equatable {
    public var rank: Int
    public var routeDim: Int
    public var silenceMargin: Float
    public var trees: [LAMQFlashSplitL18TreeSpec]

    enum CodingKeys: String, CodingKey {
        case rank, trees
        case routeDim = "route_dim"
        case silenceMargin = "silence_margin"
    }
}

public struct LAMQFlashSplitL18: Sendable, Codable, Equatable {
    public var layerIdx: Int
    public var flashFile: String
    public var ramFile: String
    public var specialIds: [Int]
    public var pkm: LAMQFlashSplitL18PKM
    public var tree: LAMQFlashSplitL18Tree

    enum CodingKeys: String, CodingKey {
        case pkm, tree
        case layerIdx = "layer_idx"
        case flashFile = "flash_file"
        case ramFile = "ram_file"
        case specialIds = "special_ids"
    }
}

public struct LAMQFlashSplitDualRouters: Sendable, Codable, Equatable {
    public var effort0File: String
    public var heFile: String
    public var effort0MarkerIds: [Int]
    public var bypassL18OnEffort0: Bool?

    enum CodingKeys: String, CodingKey {
        case effort0File = "effort0_file"
        case heFile = "he_file"
        case effort0MarkerIds = "effort0_marker_ids"
        case bypassL18OnEffort0 = "bypass_l18_on_effort0"
    }

    public init(effort0File: String, heFile: String, effort0MarkerIds: [Int], bypassL18OnEffort0: Bool? = nil) {
        self.effort0File = effort0File
        self.heFile = heFile
        self.effort0MarkerIds = effort0MarkerIds
        self.bypassL18OnEffort0 = bypassL18OnEffort0
    }
}

public struct LAMQFlashSplitManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "split.json"
    public static let v1FormatIdentifier = "inkling2-split-v1"
    public static let v2FormatIdentifier = "inkling2-split-v2"
    public static let defaultEffort0MarkerIds: [Int] = [
        200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
    ]
    public static let tokMsgUser = 200000

    public var format: String?
    public var cacheBytes: Int
    public var keptExperts: Int
    public var keptBytes: Int
    public var coldExperts: Int
    public var coldBytes: Int
    public var page: Int
    public var embed: LAMQFlashSplitEmbed
    public var l18: LAMQFlashSplitL18?
    public var dualRouters: LAMQFlashSplitDualRouters?
    public var layers: [LAMQFlashSplitLayer]

    enum CodingKeys: String, CodingKey {
        case format, page, embed, l18, layers
        case cacheBytes = "cache_bytes"
        case keptExperts = "kept_experts"
        case keptBytes = "kept_bytes"
        case coldExperts = "cold_experts"
        case coldBytes = "cold_bytes"
        case dualRouters = "dual_routers"
    }

    public init(
        format: String? = LAMQFlashSplitManifest.v2FormatIdentifier,
        cacheBytes: Int,
        page: Int,
        embed: LAMQFlashSplitEmbed,
        layers: [LAMQFlashSplitLayer]
    ) {
        self.format = format
        self.cacheBytes = cacheBytes
        self.keptExperts = layers.reduce(0) { $0 + $1.experts.count(where: \.kept) }
        self.keptBytes = 0
        self.coldExperts = layers.reduce(0) { $0 + $1.experts.count(where: { !$0.kept }) }
        self.coldBytes = layers.reduce(0) { $0 + $1.experts.compactMap(\.len).reduce(0, +) }
        self.page = page
        self.embed = embed
        self.layers = layers
    }
}

extension LAMQFlashSplitManifest {
    public static func parse(data: Data, path: String = manifestFileName) throws(BasaltError) -> LAMQFlashSplitManifest {
        _ = try LAMQFormatDetector.decodeJSONObject(data, path: path)
        let decoded: LAMQFlashSplitManifest
        do { decoded = try JSONDecoder().decode(LAMQFlashSplitManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid split.json: \(error.localizedDescription)") }
        try decoded.validate(path: path)
        return decoded
    }

    public func validate(path: String = manifestFileName) throws(BasaltError) {
        if let format, format != Self.v1FormatIdentifier, format != Self.v2FormatIdentifier {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported split format '\(format)'")
        }
        guard page > 0, (page & (page - 1)) == 0, cacheBytes >= 0, keptExperts >= 0, coldExperts >= 0,
              keptBytes >= 0, coldBytes >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid split page or budget metadata")
        }
        try validateEmbed(path: path)
        try validateSidecars(path: path)
        guard !layers.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "split.json layers must not be empty")
        }
        for (layerIndex, layer) in layers.enumerated() {
            try validateLayer(layer, index: layerIndex, path: path)
        }
    }

    private func validateEmbed(path: String) throws(BasaltError) {
        guard LAMQFormatDetector.isSafeRelativeFilename(embed.file), embed.rows > 0, embed.dim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid split embed descriptor")
        }
        let (tableBytes, ov) = embed.rows.multipliedReportingOverflow(by: embed.dim)
        guard !ov, embed.scalesOffset >= tableBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid split embed scales_offset")
        }
    }

    private func validateSidecars(path: String) throws(BasaltError) {
        if let l18 {
            guard LAMQFormatDetector.isSafeRelativeFilename(l18.flashFile),
                  LAMQFormatDetector.isSafeRelativeFilename(l18.ramFile), l18.layerIdx >= 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid split l18 descriptor")
            }
        }
        if let dualRouters {
            guard LAMQFormatDetector.isSafeRelativeFilename(dualRouters.effort0File),
                  LAMQFormatDetector.isSafeRelativeFilename(dualRouters.heFile) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid dual_routers filename")
            }
        }
    }

    private func validateLayer(_ layer: LAMQFlashSplitLayer, index: Int, path: String) throws(BasaltError) {
        guard LAMQFormatDetector.isSafeRelativeFilename(layer.coldFile), !layer.experts.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid split layer \(index)")
        }
        for (eid, expert) in layer.experts.enumerated() {
            try validateExpert(expert, layer: index, eid: eid, path: path)
        }
    }

    private func validateExpert(_ expert: LAMQFlashSplitExpert, layer: Int, eid: Int, path: String) throws(BasaltError) {
        guard LAMQSplitFormatID(rawValue: expert.gu.fid) != nil, LAMQSplitFormatID(rawValue: expert.dn.fid) != nil else {
            throw .modelConfigurationInvalid(path: path, reason: "unknown split format id at layer \(layer) expert \(eid)")
        }
        if expert.kept {
            guard let guLoc = expert.gu.loc, let dnLoc = expert.dn.loc, guLoc >= 0, dnLoc >= 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "kept expert missing loc at layer \(layer) expert \(eid)")
            }
            return
        }
        guard let off = expert.off, let len = expert.len, off >= 0, len > 0, off.isMultiple(of: page) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid cold expert record alignment at layer \(layer) expert \(eid)")
        }
        let guBytes = try validateColdSide(expert.gu, layer: layer, eid: eid, sideName: "gu", path: path)
        let dnBytes = try validateColdSide(expert.dn, layer: layer, eid: eid, sideName: "dn", path: path)
        let (total, ov) = guBytes.addingReportingOverflow(dnBytes)
        guard !ov, total <= len else {
            throw .modelConfigurationInvalid(path: path, reason: "cold expert payload exceeds record len at layer \(layer) expert \(eid)")
        }
    }

    private func validateColdSide(
        _ side: LAMQFlashSplitSide, layer: Int, eid: Int, sideName: String, path: String
    ) throws(BasaltError) -> Int {
        guard let codes = side.codes, let scales = side.scales, codes > 0, scales > 0, codes.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid cold \(sideName) byte sizes at layer \(layer) expert \(eid)")
        }
        if side.fid == LAMQSplitFormatID.nvfp4.rawValue {
            guard side.outer != nil else {
                throw .modelConfigurationInvalid(path: path, reason: "nvfp4 cold \(sideName) missing outer scale at layer \(layer) expert \(eid)")
            }
        } else if !scales.isMultiple(of: 2) {
            throw .modelConfigurationInvalid(path: path, reason: "fp16 cold \(sideName) scales must be even bytes at layer \(layer) expert \(eid)")
        }
        let (sum, ov) = codes.addingReportingOverflow(scales)
        guard !ov else {
            throw .modelConfigurationInvalid(path: path, reason: "cold \(sideName) byte size overflow at layer \(layer) expert \(eid)")
        }
        return sum
    }

    public static func detectRouterMode(
        promptIds: [Int], dualRouters: LAMQFlashSplitDualRouters?, override: LAMQRouterMode = .auto
    ) -> LAMQRouterMode {
        guard let dualRouters else { return .highEffort }
        if override == .highEffort || override == .effort0 { return override }
        let marker = dualRouters.effort0MarkerIds.isEmpty ? defaultEffort0MarkerIds : dualRouters.effort0MarkerIds
        let scanEnd = promptIds.firstIndex(of: tokMsgUser) ?? promptIds.count
        guard !marker.isEmpty, scanEnd >= marker.count else { return .highEffort }
        let first = marker[0]
        for index in 0 ... (scanEnd - marker.count) where promptIds[index] == first {
            if Array(promptIds[index ..< (index + marker.count)]) == marker { return .effort0 }
        }
        return .highEffort
    }

    public static func bypassL18(for mode: LAMQRouterMode, dualRouters: LAMQFlashSplitDualRouters?) -> Bool {
        guard let dualRouters, mode == .effort0 else { return false }
        return dualRouters.bypassL18OnEffort0 ?? true
    }
}

public struct LAMQFlashSplitStats: Sendable, Equatable {
    public var calls: Int = 0
    public var kept: Int = 0
    public var cached: Int = 0
    public var reads: Int = 0
    public var bytesRead: Int = 0
    public var readSeconds: Double = 0
    public var moeCalls: Int = 0
    public var l18Calls: Int = 0
    public var l18BytesRead: Int = 0
    public var l18Seconds: Double = 0
    public var routerSwitches: Int = 0

    public init(calls: Int = 0, kept: Int = 0, cached: Int = 0, reads: Int = 0, bytesRead: Int = 0, readSeconds: Double = 0) {
        self.calls = calls
        self.kept = kept
        self.cached = cached
        self.reads = reads
        self.bytesRead = bytesRead
        self.readSeconds = readSeconds
    }

    public static func - (lhs: Self, rhs: Self) -> Self {
        var delta = Self(
            calls: lhs.calls - rhs.calls, kept: lhs.kept - rhs.kept, cached: lhs.cached - rhs.cached,
            reads: lhs.reads - rhs.reads, bytesRead: lhs.bytesRead - rhs.bytesRead, readSeconds: lhs.readSeconds - rhs.readSeconds
        )
        delta.moeCalls = lhs.moeCalls - rhs.moeCalls
        delta.l18Calls = lhs.l18Calls - rhs.l18Calls
        delta.l18BytesRead = lhs.l18BytesRead - rhs.l18BytesRead
        delta.l18Seconds = lhs.l18Seconds - rhs.l18Seconds
        delta.routerSwitches = lhs.routerSwitches - rhs.routerSwitches
        return delta
    }
}

public struct LAMQColdExpertKey: Hashable, Sendable, Equatable {
    public let layer: Int
    public let expertID: Int

    public init(layer: Int, expertID: Int) {
        self.layer = layer
        self.expertID = expertID
    }
}

public enum LAMQExpertRoute: Sendable, Equatable {
    case resident(guLoc: Int, dnLoc: Int, guFid: Int, dnFid: Int)
    case coldCached(offset: Int, length: Int)
    case coldDiskMiss(offset: Int, length: Int)
}

public struct LAMQColdExpertLRUTable: Sendable, Equatable {
    public struct Entry: Sendable, Equatable {
        public let bytes: Int
        public var lastAccessTick: UInt64
    }

    public let capacityBytes: Int
    public private(set) var usedBytes: Int = 0
    public private(set) var peakBytes: Int = 0
    public private(set) var epoch: UInt64 = 1
    public private(set) var tick: UInt64 = 0
    public private(set) var entries: [LAMQColdExpertKey: Entry] = [:]
    public var stats = LAMQFlashSplitStats()

    public init(capacityBytes: Int) {
        self.capacityBytes = max(0, capacityBytes)
    }

    public mutating func route(
        layer: Int, expertID: Int, manifest: LAMQFlashSplitManifest
    ) throws(BasaltError) -> LAMQExpertRoute {
        guard layer >= 0, layer < manifest.layers.count else {
            throw .modelConfigurationInvalid(path: LAMQFlashSplitManifest.manifestFileName, reason: "layer \(layer) out of bounds")
        }
        let experts = manifest.layers[layer].experts
        guard expertID >= 0, expertID < experts.count else {
            throw .modelConfigurationInvalid(path: LAMQFlashSplitManifest.manifestFileName, reason: "expert \(expertID) out of bounds for layer \(layer)")
        }
        let info = experts[expertID]
        stats.calls += 1
        if info.kept {
            stats.kept += 1
            return .resident(guLoc: info.gu.loc ?? 0, dnLoc: info.dn.loc ?? 0, guFid: info.gu.fid, dnFid: info.dn.fid)
        }
        let key = LAMQColdExpertKey(layer: layer, expertID: expertID)
        let offset = info.off ?? 0
        let length = info.len ?? 0
        if touch(key) {
            stats.cached += 1
            return .coldCached(offset: offset, length: length)
        }
        return .coldDiskMiss(offset: offset, length: length)
    }

    public mutating func touch(_ key: LAMQColdExpertKey) -> Bool {
        guard var existing = entries[key] else { return false }
        tick &+= 1
        existing.lastAccessTick = tick
        entries[key] = existing
        return true
    }

    public mutating func recordDiskRead(bytes: Int, seconds: Double) {
        stats.reads += 1
        stats.bytesRead += bytes
        stats.readSeconds += seconds
    }

    public mutating func admit(
        _ key: LAMQColdExpertKey, bytes: Int, pinnedInLayer: Set<Int> = [], expectedEpoch: UInt64? = nil
    ) -> (admitted: Bool, evicted: [LAMQColdExpertKey]) {
        if let expectedEpoch, expectedEpoch != epoch { return (false, []) }
        guard bytes >= 0, bytes <= capacityBytes else { return (false, []) }
        if let existing = entries[key] {
            usedBytes -= existing.bytes
            entries.removeValue(forKey: key)
        }
        var evicted: [LAMQColdExpertKey] = []
        while usedBytes + bytes > capacityBytes {
            guard let victimKey = oldestEvictableKey(excludingLayer: key.layer, pinned: pinnedInLayer),
                  let removed = entries.removeValue(forKey: victimKey) else { break }
            usedBytes -= removed.bytes
            evicted.append(victimKey)
        }
        guard usedBytes + bytes <= capacityBytes else { return (false, evicted) }
        tick &+= 1
        entries[key] = Entry(bytes: bytes, lastAccessTick: tick)
        usedBytes += bytes
        peakBytes = max(peakBytes, usedBytes)
        return (true, evicted)
    }

    public mutating func clearCache() {
        epoch &+= 1
        entries.removeAll()
        usedBytes = 0
    }

    public mutating func resetStats() {
        stats = LAMQFlashSplitStats()
    }

    private func oldestEvictableKey(excludingLayer layer: Int, pinned: Set<Int>) -> LAMQColdExpertKey? {
        var bestKey: LAMQColdExpertKey?
        var bestTick: UInt64 = .max
        for (candidateKey, entry) in entries {
            if candidateKey.layer == layer && pinned.contains(candidateKey.expertID) { continue }
            if entry.lastAccessTick < bestTick {
                bestTick = entry.lastAccessTick
                bestKey = candidateKey
            }
        }
        return bestKey
    }
}
