import Foundation

public struct ArenaSlotCode: RawRepresentable, Sendable, Equatable, Hashable, Codable {
    public static let empty = ArenaSlotCode(rawValue: 0xFFFF_FFFF)
    public static let pageShift = 28
    public static let pageMask: UInt32 = 0x0FFF_FFFF

    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public init(chunkIndex: Int, pageOffset16KiB: Int) {
        let c = UInt32(max(0, min(15, chunkIndex))) << Self.pageShift
        let p = UInt32(max(0, pageOffset16KiB)) & Self.pageMask
        self.rawValue = c | p
    }

    public var isEmpty: Bool { rawValue == Self.empty.rawValue }
    public var chunkIndex: Int { Int(rawValue >> Self.pageShift) }
    public var pageOffset16KiB: Int { Int(rawValue & Self.pageMask) }
}

public struct ExpertSizeClassPlanner: Sendable {
    public static let defaultPageSize = 16_384
    public static let defaultMaxWaste = 0.15
    public static let maxChunkBuffers = 4

    public struct SizeClass: Sendable, Equatable {
        public let id: Int
        public let pageCount: Int
        public let layers: [Int]
        public let pageSize: Int

        public init(id: Int, pageCount: Int, layers: [Int], pageSize: Int = ExpertSizeClassPlanner.defaultPageSize) {
            self.id = id
            self.pageCount = pageCount
            self.layers = layers
            self.pageSize = pageSize
        }

        public var slotBytes: Int { pageCount * pageSize }
    }

    public struct ChunkPlan: Sendable, Equatable {
        public let chunkByteSizes: [Int64]
        public let slotCodes: [ArenaSlotCode]
        public let classSlotCounts: [Int]
        public let classBaseSlots: [Int]

        public var totalBytes: Int64 { chunkByteSizes.reduce(0, +) }
        public var totalSlots: Int { slotCodes.count }
    }

    public static func build(
        layerBytes: [Int],
        pageSize: Int = defaultPageSize,
        maxWaste: Double = defaultMaxWaste
    ) -> [SizeClass] {
        guard !layerBytes.isEmpty, pageSize > 0 else { return [] }
        let clampedWaste = maxWaste.isFinite ? min(0.95, max(0.0, maxWaste)) : defaultMaxWaste
        let pages = layerBytes.map { max(1, (max(1, $0) + pageSize - 1) / pageSize) }
        let uniqueDesc = Array(Set(pages)).sorted(by: >)
        var tops: [Int] = []
        for pageCount in uniqueDesc {
            if tops.isEmpty || Double(pageCount) < (1.0 - clampedWaste) * Double(tops[tops.count - 1]) {
                tops.append(pageCount)
            }
        }
        return tops.enumerated().map { idx, top in
            let memberLayers = pages.indices.filter { layer in
                tops.last { $0 >= pages[layer] } == top
            }
            return SizeClass(id: idx, pageCount: top, layers: memberLayers, pageSize: pageSize)
        }
    }

    public static func allocateSlotCounts(
        classes: [SizeClass],
        rankedLayers: [Int],
        activeExpertsPerClass: [Int],
        minSlots: Int,
        budgetBytes: Int64
    ) -> [Int] {
        guard !classes.isEmpty else { return [] }
        var layerToClass = [Int: Int]()
        for cls in classes {
            for layer in cls.layers { layerToClass[layer] = cls.id }
        }
        var counts = [Int](repeating: 0, count: classes.count)
        var usedBytes: Int64 = 0
        for idx in classes.indices {
            let active = idx < activeExpertsPerClass.count ? max(0, activeExpertsPerClass[idx]) : 0
            let floor = min(max(0, minSlots), active)
            usedBytes += Int64(floor) * Int64(classes[idx].slotBytes)
        }
        for layer in rankedLayers {
            guard let ci = layerToClass[layer] else { continue }
            let active = ci < activeExpertsPerClass.count ? max(0, activeExpertsPerClass[ci]) : 0
            let floor = min(max(0, minSlots), active)
            let cost = counts[ci] < floor ? 0 : Int64(classes[ci].slotBytes)
            if usedBytes + cost > max(0, budgetBytes) { break }
            usedBytes += cost
            counts[ci] += 1
        }
        for idx in classes.indices {
            let active = idx < activeExpertsPerClass.count ? max(0, activeExpertsPerClass[idx]) : 0
            counts[idx] = max(counts[idx], min(max(0, minSlots), active))
        }
        return counts
    }

    public static func planChunks(
        classes: [SizeClass],
        slotCounts: [Int],
        maxChunkBytes: Int64,
        maxChunks: Int = maxChunkBuffers,
        pageSize: Int = defaultPageSize
    ) -> ChunkPlan? {
        guard classes.count == slotCounts.count, maxChunkBytes >= Int64(pageSize), pageSize > 0 else { return nil }
        let totalSlots = slotCounts.reduce(0) { $0 + max(0, $1) }
        var bases = [Int](repeating: 0, count: classes.count)
        var cursor = 0
        for idx in classes.indices {
            bases[idx] = cursor
            cursor += max(0, slotCounts[idx])
        }
        var chunkSizes: [Int64] = []
        var codes = [ArenaSlotCode](repeating: .empty, count: totalSlots)
        var currentBytes: Int64 = 0
        for idx in classes.indices {
            let slotBytes = Int64(classes[idx].slotBytes)
            guard slotBytes <= maxChunkBytes else { return nil }
            let count = max(0, slotCounts[idx])
            for offset in 0 ..< count {
                if chunkSizes.isEmpty || currentBytes + slotBytes > maxChunkBytes {
                    if !chunkSizes.isEmpty { chunkSizes[chunkSizes.count - 1] = currentBytes }
                    chunkSizes.append(0)
                    currentBytes = 0
                }
                let chunkIdx = chunkSizes.count - 1
                guard chunkIdx < maxChunks else { return nil }
                codes[bases[idx] + offset] = ArenaSlotCode(
                    chunkIndex: chunkIdx,
                    pageOffset16KiB: Int(currentBytes / Int64(pageSize))
                )
                currentBytes += slotBytes
            }
        }
        if !chunkSizes.isEmpty { chunkSizes[chunkSizes.count - 1] = currentBytes }
        return ChunkPlan(
            chunkByteSizes: chunkSizes,
            slotCodes: codes,
            classSlotCounts: slotCounts,
            classBaseSlots: bases
        )
    }
}
