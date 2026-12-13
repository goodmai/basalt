import Darwin
import Foundation

public struct GDNScratchSpec: Sendable, Equatable, Codable {
    public let layerCount: Int
    public let valueHeads: Int
    public let keyDim: Int
    public let valueDim: Int
    public let convKernelSize: Int
    public let batchSlots: Int

    public init(
        layerCount: Int,
        valueHeads: Int,
        keyDim: Int,
        valueDim: Int,
        convKernelSize: Int = 4,
        batchSlots: Int = 1
    ) {
        self.layerCount = max(0, layerCount)
        self.valueHeads = max(0, valueHeads)
        self.keyDim = max(0, keyDim)
        self.valueDim = max(0, valueDim)
        self.convKernelSize = max(1, convKernelSize)
        self.batchSlots = max(1, batchSlots)
    }

    public var scratchBytes: Int64 {
        guard layerCount > 0, valueHeads > 0, keyDim > 0, valueDim > 0 else { return 0 }
        let recurrentState = Int64(valueHeads) * Int64(keyDim) * Int64(valueDim) * 4
        let convWidth = Int64(2 * valueHeads * keyDim + valueHeads * valueDim)
        let convBuffer = Int64(max(1, convKernelSize)) * convWidth * 2
        let workspacePerLayer = recurrentState + convBuffer * 2
        let (layerTotal, overflow1) = workspacePerLayer.multipliedReportingOverflow(by: Int64(layerCount))
        guard !overflow1 else { return Int64.max }
        let (total, overflow2) = layerTotal.multipliedReportingOverflow(by: Int64(batchSlots))
        return overflow2 ? Int64.max : total
    }
}

public struct TightKVEvictionDecision: Sendable, Equatable {
    public let budgetBytes: Int64
    public let evictedIDs: [String]
    public let retainedIDs: [String]
    public let retainedBytes: Int64
    public let corrupted: Bool
}

public struct TightKVEntry: Sendable, Equatable {
    public let id: String
    public let bytes: Int64
    public let lastAccessTick: UInt64
    public let pinned: Bool

    public init(id: String, bytes: Int64, lastAccessTick: UInt64, pinned: Bool = false) {
        self.id = id
        self.bytes = max(0, bytes)
        self.lastAccessTick = lastAccessTick
        self.pinned = pinned
    }
}

public struct IOGPUMemoryAssessment: Sendable, Equatable {
    public let wiredLimitBytes: Int64
    public let hardCeilingBytes: Int64
    public let activeNonEvictableBytes: Int64
    public let evictableHotCacheBytes: Int64
    public let gdnScratchBytes: Int64
    public let requestedBytes: Int64
    public let effectiveHeadroomBytes: Int64
    public let admitted: Bool
    public let requiresCacheEviction: Bool
    public let requiresClearCache: Bool
    public let refusalReason: String?
}

public struct IOGPUMemoryGuard: Sendable, Equatable {
    public static let maxWiredFraction: Double = 0.80
    public static let tightKVBudgetBytes: Int64 = 16 * 1_048_576

    public let ceilingFraction: Double
    public let wiredLimitBytes: Int64

    public init(wiredLimitBytes: Int64, ceilingFraction: Double = IOGPUMemoryGuard.maxWiredFraction) {
        self.wiredLimitBytes = max(0, wiredLimitBytes)
        let safeFraction = ceilingFraction.isFinite ? min(Self.maxWiredFraction, max(0.10, ceilingFraction)) : Self.maxWiredFraction
        self.ceilingFraction = safeFraction
    }

    public static func live(ceilingFraction: Double = IOGPUMemoryGuard.maxWiredFraction) -> IOGPUMemoryGuard {
        let wiredBytes = querySysctlWiredLimitBytes() ?? fallbackWiredLimitBytes()
        return IOGPUMemoryGuard(wiredLimitBytes: wiredBytes, ceilingFraction: ceilingFraction)
    }

    public static func querySysctlWiredLimitBytes() -> Int64? {
        var megabytes: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        if sysctlbyname("iogpu.wired_limit_mb", &megabytes, &size, nil, 0) == 0, megabytes > 0 {
            let (bytes, overflow) = Int64(clamping: megabytes).multipliedReportingOverflow(by: 1_048_576)
            return overflow ? Int64.max : bytes
        }
        var mb32: UInt32 = 0
        var size32 = MemoryLayout<UInt32>.size
        if sysctlbyname("iogpu.wired_limit_mb", &mb32, &size32, nil, 0) == 0, mb32 > 0 {
            return Int64(mb32) * 1_048_576
        }
        return nil
    }

    private static func fallbackWiredLimitBytes() -> Int64 {
        Int64(Double(ProcessInfo.processInfo.physicalMemory) * 0.75)
    }

    public var hardCeilingBytes: Int64 {
        Int64(Double(wiredLimitBytes) * ceilingFraction)
    }

    public func evaluate(
        activeTotalBytes: Int64,
        evictableHotCacheBytes: Int64,
        requestedBytes: Int64,
        gdnScratch: GDNScratchSpec? = nil
    ) -> IOGPUMemoryAssessment {
        let ceiling = hardCeilingBytes
        let safeActive = max(0, activeTotalBytes)
        let safeEvictable = min(safeActive, max(0, evictableHotCacheBytes))
        let nonEvictable = max(0, safeActive - safeEvictable)
        let scratch = gdnScratch?.scratchBytes ?? 0
        let safeRequested = max(0, requestedBytes)
        let projectedNonEvictable = saturatingAdd(saturatingAdd(nonEvictable, scratch), safeRequested)
        let headroom = ceiling - projectedNonEvictable
        let admitted = ceiling > 0 && projectedNonEvictable <= ceiling
        let projectedWithHot = saturatingAdd(projectedNonEvictable, safeEvictable)
        let requiresEviction = admitted && projectedWithHot > ceiling
        let requiresClear = requiresEviction || (ceiling > 0 && Double(projectedNonEvictable) >= Double(ceiling) * 0.90)
        let reason: String? = admitted ? nil :
            "IOGPU MemoryGuard refused allocation: projected \(projectedNonEvictable >> 20) MB exceeds 80% wired ceiling \(ceiling >> 20) MB (gdn_scratch=\(scratch >> 20) MB)"
        return IOGPUMemoryAssessment(
            wiredLimitBytes: wiredLimitBytes,
            hardCeilingBytes: ceiling,
            activeNonEvictableBytes: nonEvictable,
            evictableHotCacheBytes: safeEvictable,
            gdnScratchBytes: scratch,
            requestedBytes: safeRequested,
            effectiveHeadroomBytes: headroom,
            admitted: admitted,
            requiresCacheEviction: requiresEviction,
            requiresClearCache: requiresClear,
            refusalReason: reason
        )
    }

    public static func evictForTightKV(
        entries: [TightKVEntry],
        incomingBytes: Int64,
        budgetBytes: Int64 = IOGPUMemoryGuard.tightKVBudgetBytes
    ) -> TightKVEvictionDecision {
        let safeBudget = max(0, budgetBytes)
        let safeIncoming = max(0, incomingBytes)
        let targetRemaining = max(0, safeBudget - safeIncoming)
        let sorted = entries.sorted { lhs, rhs in
            if lhs.pinned != rhs.pinned { return !lhs.pinned }
            if lhs.lastAccessTick != rhs.lastAccessTick { return lhs.lastAccessTick < rhs.lastAccessTick }
            return lhs.id < rhs.id
        }
        var currentBytes = entries.reduce(Int64(0)) { $0 + $1.bytes }
        var evicted: [String] = []
        var retained: [TightKVEntry] = []
        for entry in sorted {
            if !entry.pinned && currentBytes > targetRemaining {
                currentBytes -= entry.bytes
                evicted.append(entry.id)
            } else {
                retained.append(entry)
            }
        }
        let recomputed = retained.reduce(Int64(0)) { $0 + $1.bytes }
        let corrupted = recomputed != currentBytes || recomputed < 0
        return TightKVEvictionDecision(
            budgetBytes: safeBudget,
            evictedIDs: evicted,
            retainedIDs: retained.map(\.id),
            retainedBytes: recomputed,
            corrupted: corrupted
        )
    }

    private func saturatingAdd(_ a: Int64, _ b: Int64) -> Int64 {
        let (sum, overflow) = a.addingReportingOverflow(b)
        return overflow ? Int64.max : sum
    }
}
