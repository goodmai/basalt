import Darwin
import Foundation

public struct FileCacheAwareAvailability: Sendable, Equatable {
    public static let fileCacheHeadroomBytes: Int64 = 12_000_000_000

    public static func sysctlFileCacheMinBytes(pageSize: Int64 = Int64(getpagesize())) -> Int64 {
        guard pageSize > 0 else { return 0 }
        var pages: UInt64 = 0
        var len = MemoryLayout<UInt64>.size
        guard sysctlbyname("vm.vm_page_filecache_min", &pages, &len, nil, 0) == 0 else {
            return 0
        }
        let (bytes, overflow) = Int64(clamping: pages).multipliedReportingOverflow(by: pageSize)
        return overflow ? Int64.max : bytes
    }

    public static func cleanAvailableBytes(vm: vm_statistics64, pageSize: Int64) -> Int64 {
        cleanAvailableBytes(
            freePages: Int64(vm.free_count),
            purgeablePages: Int64(vm.purgeable_count),
            inactivePages: Int64(vm.inactive_count),
            speculativePages: Int64(vm.speculative_count),
            externalPages: Int64(vm.external_page_count),
            pageSize: pageSize
        )
    }

    public static func cleanAvailableBytes(
        freePages: Int64,
        purgeablePages: Int64,
        inactivePages: Int64,
        speculativePages: Int64,
        externalPages: Int64,
        pageSize: Int64
    ) -> Int64 {
        guard pageSize > 0 else { return 0 }
        let clampedFree = max(0, freePages)
        let clampedPurge = max(0, purgeablePages)
        let clampedInactive = max(0, inactivePages)
        let clampedSpeculative = max(0, speculativePages)
        let clampedExternal = max(0, externalPages)
        let (freeAndPurge, ov1) = clampedFree.addingReportingOverflow(clampedPurge)
        let (inactivePlusSpec, ov2) = clampedInactive.addingReportingOverflow(clampedSpeculative)
        let cleanFile = ov2 ? clampedExternal : min(inactivePlusSpec, clampedExternal)
        let (totalPages, ov3) = (ov1 ? Int64.max : freeAndPurge).addingReportingOverflow(cleanFile)
        if ov3 { return Int64.max }
        let (bytes, ov4) = totalPages.multipliedReportingOverflow(by: pageSize)
        return ov4 ? Int64.max : bytes
    }

    public static func fileCacheProtectedLeaveBytes(
        totalRAMBytes: Int64,
        baseReserveBytes: Int64,
        fileCacheMinBytes: Int64,
        leaveShare: Double = 0.40
    ) -> Int64 {
        let base = max(0, baseReserveBytes)
        guard totalRAMBytes >= ExpertArenaPlanner.tier64GB.rawValue else {
            return base
        }
        let shareRatio = leaveShare.isFinite && leaveShare > 0 ? leaveShare : 0.40
        let shareDouble = (Double(totalRAMBytes) * shareRatio).rounded(.towardZero)
        let shareLeave = shareDouble < Double(Int64.max) ? Int64(shareDouble) : Int64.max
        let floorBytes: Int64
        if fileCacheMinBytes > 0 {
            let (sum, overflow) = fileCacheMinBytes.addingReportingOverflow(fileCacheHeadroomBytes)
            floorBytes = overflow ? Int64.max : sum
        } else {
            floorBytes = 0
        }
        return max(base, max(shareLeave, floorBytes))
    }

    public static func liveCleanAvailableBytes(totalRAM: Int64) -> Int64 {
        guard let vm = DarwinSysctl.hostVMStatistics64() else {
            return max(0, totalRAM / 2)
        }
        return cleanAvailableBytes(vm: vm, pageSize: Int64(getpagesize()))
    }
}
