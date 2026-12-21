import Foundation

public struct ElasticVRAMConfig: Sendable, Codable, Equatable {
    public static let defaultSegmentMiB = 512
    public static let minSegmentMiB = 64
    package static let maxReserveMiB = Int(Int64.max >> 20)

    package static func validate(reserveMiB: Int?, device: Int?, borrowingMiB: Int = 0) throws(BasaltError) {
        guard (0...maxReserveMiB).contains(borrowingMiB), (0...(maxReserveMiB - borrowingMiB)).contains(reserveMiB ?? 0) else {
            throw .invalidRequestStructure(details: "reserve_mib and vision borrowing must be non-negative and fit in a signed byte count")
        }
        if let device {
            guard reserveMiB != nil else {
                throw .invalidRequestStructure(details: "device requires an explicit reserve_mib")
            }
            guard device >= 0 else {
                throw .invalidRequestStructure(details: "device must be non-negative")
            }
        }
    }

    package static func byteCount(mib: Int) -> Int64 {
        Int64(min(maxReserveMiB, max(0, mib))) << 20
    }

    public static let floorSlots = 128
    public static let floorPromptChunkTokens = 256
    public static let defaultVisionBorrowMiB = 2048
    public static let defaultIdleRegrowSeconds: Double = 120

    public var enabled: Bool
    public var segmentMiB: Int
    public var initialReserveMiB: Int
    public var visionBorrowMiB: Int
    public var idleRegrowSeconds: Double

    public init(
        enabled: Bool = false,
        segmentMiB: Int = Self.defaultSegmentMiB,
        initialReserveMiB: Int = 0,
        visionBorrowMiB: Int = Self.defaultVisionBorrowMiB,
        idleRegrowSeconds: Double = Self.defaultIdleRegrowSeconds
    ) {
        self.enabled = enabled
        self.segmentMiB = max(Self.minSegmentMiB, segmentMiB)
        self.initialReserveMiB = max(0, initialReserveMiB)
        self.visionBorrowMiB = max(0, visionBorrowMiB)
        self.idleRegrowSeconds = idleRegrowSeconds.isFinite ? max(1, idleRegrowSeconds) : Self.defaultIdleRegrowSeconds
    }
}

public struct ElasticSlotSnapshotEntry: Sendable, Codable, Equatable {
    public let module: Int
    public let slot: Int
    public let layer: Int
    public let expert: Int

    public init(module: Int, slot: Int, layer: Int, expert: Int) {
        (self.module, self.slot, self.layer, self.expert) = (module, slot, layer, expert)
    }
}

public struct ElasticVRAMStatus: Sendable, Codable, Equatable {
    public struct CacheMetrics: Sendable, Equatable {
        public let expertSlots: Int
        public let expertSlotsFull: Int
        public let expertCacheMiB: Int
        public let expertCacheFullMiB: Int
        public let vramFreeMiB: Int

        public static let zero = CacheMetrics(
            expertSlots: 0,
            expertSlotsFull: 0,
            expertCacheMiB: 0,
            expertCacheFullMiB: 0,
            vramFreeMiB: 0
        )

        public init(
            expertSlots: Int = 0,
            expertSlotsFull: Int = 0,
            expertCacheMiB: Int = 0,
            expertCacheFullMiB: Int = 0,
            vramFreeMiB: Int = 0
        ) {
            self.expertSlots = expertSlots
            self.expertSlotsFull = expertSlotsFull
            self.expertCacheMiB = expertCacheMiB
            self.expertCacheFullMiB = expertCacheFullMiB
            self.vramFreeMiB = vramFreeMiB
        }
    }

    public struct SegmentMetrics: Sendable, Equatable {
        public let promptChunk: Int
        public let segmentMiB: Int
        public let activeSegments: Int
        public let totalSegments: Int
        public let exactSlotRefills: Int

        public static let `default` = SegmentMetrics(
            promptChunk: ElasticVRAMConfig.floorPromptChunkTokens,
            segmentMiB: ElasticVRAMConfig.defaultSegmentMiB,
            activeSegments: 0,
            totalSegments: 0,
            exactSlotRefills: 0
        )

        public init(
            promptChunk: Int = ElasticVRAMConfig.floorPromptChunkTokens,
            segmentMiB: Int = ElasticVRAMConfig.defaultSegmentMiB,
            activeSegments: Int = 0,
            totalSegments: Int = 0,
            exactSlotRefills: Int = 0
        ) {
            self.promptChunk = promptChunk
            self.segmentMiB = segmentMiB
            self.activeSegments = activeSegments
            self.totalSegments = totalSegments
            self.exactSlotRefills = exactSlotRefills
        }
    }

    public let status: String
    public let reserveMiB: Int?
    public let expertSlots: Int
    public let expertSlotsFull: Int
    public let expertCacheMiB: Int
    public let expertCacheFullMiB: Int
    public let vramFreeMiB: Int
    public let promptChunk: Int
    public let segmentMiB: Int
    public let activeSegments: Int
    public let totalSegments: Int
    public let exactSlotRefills: Int
    public let note: String?

    public init(
        status: String = "ok",
        reserveMiB: Int? = nil,
        cache: CacheMetrics = .zero,
        segments: SegmentMetrics = .default,
        note: String? = nil
    ) {
        self.status = status
        self.reserveMiB = reserveMiB
        self.expertSlots = cache.expertSlots
        self.expertSlotsFull = cache.expertSlotsFull
        self.expertCacheMiB = cache.expertCacheMiB
        self.expertCacheFullMiB = cache.expertCacheFullMiB
        self.vramFreeMiB = cache.vramFreeMiB
        self.promptChunk = segments.promptChunk
        self.segmentMiB = segments.segmentMiB
        self.activeSegments = segments.activeSegments
        self.totalSegments = segments.totalSegments
        self.exactSlotRefills = segments.exactSlotRefills
        self.note = note
    }

    enum CodingKeys: String, CodingKey {
        case status, note
        case reserveMiB = "reserve_mib"
        case expertSlots = "expert_slots"
        case expertSlotsFull = "expert_slots_full"
        case expertCacheMiB = "expert_cache_mib"
        case expertCacheFullMiB = "expert_cache_full_mib"
        case vramFreeMiB = "vram_free_mib"
        case promptChunk = "prompt_chunk"
        case segmentMiB = "segment_mib"
        case activeSegments = "active_segments"
        case totalSegments = "total_segments"
        case exactSlotRefills = "exact_slot_refills"
    }
}

public struct ElasticVisionBorrowState: Sendable, Equatable {
    public var baseReserveMiB: Int
    public private(set) var visionActive = false
    public private(set) var activeBorrowMiB = 0
    public let defaultBorrowMiB: Int
    public let idleTimeoutSeconds: Double
    public private(set) var lastVisionUseNanos: UInt64?

    public init(
        baseReserveMiB: Int = 0,
        defaultBorrowMiB: Int = ElasticVRAMConfig.defaultVisionBorrowMiB,
        idleTimeoutSeconds: Double = ElasticVRAMConfig.defaultIdleRegrowSeconds
    ) {
        self.baseReserveMiB = max(0, baseReserveMiB)
        self.defaultBorrowMiB = max(0, defaultBorrowMiB)
        self.idleTimeoutSeconds = idleTimeoutSeconds.isFinite ? max(1, idleTimeoutSeconds) : ElasticVRAMConfig.defaultIdleRegrowSeconds
    }

    public var effectiveReserveMiB: Int {
        let maximum = ElasticVRAMConfig.maxReserveMiB
        let base = min(maximum, max(0, baseReserveMiB))
        return base + min(maximum - base, visionActive ? activeBorrowMiB : 0)
    }

    public mutating func beginVisionEncode(nowNanos: UInt64, borrowMiB: Int? = nil) -> Int {
        let borrow = max(0, borrowMiB ?? defaultBorrowMiB)
        visionActive = borrow > 0
        activeBorrowMiB = borrow
        lastVisionUseNanos = nowNanos
        return effectiveReserveMiB
    }

    public mutating func setBaseReserve(_ reserveMiB: Int) -> Int {
        baseReserveMiB = max(0, reserveMiB)
        return effectiveReserveMiB
    }

    public mutating func tickIdle(nowNanos: UInt64) -> Int? {
        guard visionActive, let last = lastVisionUseNanos, nowNanos >= last else { return nil }
        let elapsedSeconds = Double(nowNanos - last) / 1_000_000_000.0
        guard elapsedSeconds >= idleTimeoutSeconds else { return nil }
        visionActive = false
        activeBorrowMiB = 0
        lastVisionUseNanos = nil
        return effectiveReserveMiB
    }
}

public enum ElasticSegmentPlanner {
    public static func targetSegments(
        currentActive: Int,
        totalSegments: Int,
        segmentBytes: Int64,
        minFloorSegments: Int,
        freeBytes: Int64,
        reserveBytes: Int64
    ) -> Int {
        guard totalSegments > 0, segmentBytes > 0 else { return 0 }
        let floorSegs = min(totalSegments, max(1, minFloorSegments))
        let clampedActive = min(totalSegments, max(floorSegs, currentActive))
        let available = max(0, freeBytes)
        let requested = max(0, reserveBytes)
        if available < requested {
            let (whole, extra) = (requested - available).quotientAndRemainder(dividingBy: segmentBytes)
            let toRelease = Int(whole) + (extra == 0 ? 0 : 1)
            return clampedActive - min(clampedActive - floorSegs, toRelease)
        }
        let canAdd = Int((available - requested) / segmentBytes)
        return clampedActive + min(totalSegments - clampedActive, canAdd)
    }
}
