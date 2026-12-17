import Darwin
import Foundation

public struct SwapUsageReading: Sendable, Equatable, Codable {
    public let totalBytes: UInt64
    public let usedBytes: UInt64
    public let availableBytes: UInt64
    public let pageSizeBytes: UInt64

    public init(
        totalBytes: UInt64 = 0,
        usedBytes: UInt64 = 0,
        availableBytes: UInt64 = 0,
        pageSizeBytes: UInt64 = 16_384
    ) {
        self.totalBytes = totalBytes
        self.usedBytes = usedBytes
        self.availableBytes = availableBytes
        self.pageSizeBytes = max(1, pageSizeBytes)
    }

    public init(sysctlUsage: xsw_usage) {
        self.init(
            totalBytes: sysctlUsage.xsu_total,
            usedBytes: sysctlUsage.xsu_used,
            availableBytes: sysctlUsage.xsu_avail,
            pageSizeBytes: UInt64(max(1, sysctlUsage.xsu_pagesize))
        )
    }
}

public struct MemoryReconciliationInput: Sendable, Equatable {
    public let totalRAMBytes: Int64
    public let pageSizeBytes: Int64
    public let pages: ExpertArenaHost.VMPageCounts
    public let snapshot: MachVMSnapshot
    public var pressure: MemoryPressure
    public var wiredLimitBytes: Int64
    public var processWiredBytes: Int64
    public var previousSwapUsedBytes: UInt64?
    public var previousSwapouts: UInt64?

    public init(
        totalRAMBytes: Int64,
        pageSizeBytes: Int64,
        pages: ExpertArenaHost.VMPageCounts,
        snapshot: MachVMSnapshot,
        pressure: MemoryPressure = .normal
    ) {
        self.totalRAMBytes = totalRAMBytes
        self.pageSizeBytes = pageSizeBytes
        self.pages = pages
        self.snapshot = snapshot
        self.pressure = pressure
        self.wiredLimitBytes = 0
        self.processWiredBytes = 0
        self.previousSwapUsedBytes = nil
        self.previousSwapouts = nil
    }

    public func withWiredGrant(limitBytes: Int64, processWiredBytes: Int64 = 0) -> MemoryReconciliationInput {
        var copy = self
        copy.wiredLimitBytes = limitBytes
        copy.processWiredBytes = processWiredBytes
        return copy
    }

    public func withSwapBaseline(previousSwapUsedBytes: UInt64?, previousSwapouts: UInt64? = nil) -> MemoryReconciliationInput {
        var copy = self
        copy.previousSwapUsedBytes = previousSwapUsedBytes
        copy.previousSwapouts = previousSwapouts
        return copy
    }
}

public struct CompressorReconciliation: Sendable, Equatable, Codable {
    public let admittedBytes: Int64
    public let ownCompressedBytes: Int64
    public let hostCompressedBytes: Int64
    public let swapUsedBytes: UInt64
    public let swapGrowthDetected: Bool
    public let compressorAdmitted: Bool
}

public struct MemoryReconciliationResult: Sendable, Equatable, Codable {
    public let availableRAMBytes: Int64
    public let metalHeadroomBytes: Int64
    public let effectiveHeadroomBytes: Int64
    public let unwiredShortfallBytes: Int64
    public let compressor: CompressorReconciliation

    public var admittedCompressorBytes: Int64 { compressor.admittedBytes }
    public var ownCompressedBytes: Int64 { compressor.ownCompressedBytes }
    public var hostCompressedBytes: Int64 { compressor.hostCompressedBytes }
    public var swapUsedBytes: UInt64 { compressor.swapUsedBytes }
    public var swapGrowthDetected: Bool { compressor.swapGrowthDetected }
    public var compressorAdmitted: Bool { compressor.compressorAdmitted }
}

public enum MacOSMemoryReconciler {
    public static func reconcileLiveHost(
        totalRAM: Int64,
        pageSize: Int64,
        pages: ExpertArenaHost.VMPageCounts
    ) -> Int64 {
        let baseAvail: Int64
        if let snapshot = MachVMSampler().sample() {
            let pressure = SystemMemoryPressure.currentKernelPressure()
            let wiredLimit = IOGPUMemoryGuard.querySysctlWiredLimitBytes() ?? 0
            let input = MemoryReconciliationInput(
                totalRAMBytes: totalRAM,
                pageSizeBytes: pageSize,
                pages: pages,
                snapshot: snapshot,
                pressure: pressure
            ).withWiredGrant(limitBytes: wiredLimit)
            baseAvail = reconcile(input).availableRAMBytes
        } else {
            baseAvail = ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: pages)
        }
        if let vm = DarwinSysctl.hostVMStatistics64() {
            let cleanAvail = FileCacheAwareAvailability.cleanAvailableBytes(vm: vm, pageSize: pageSize)
            return min(baseAvail, cleanAvail)
        }
        return baseAvail
    }

    public static func readSwapUsage() -> SwapUsageReading? {
        try? readSwapUsageChecked()
    }

    public static func readSwapUsageChecked() throws(MachVMSamplerError) -> SwapUsageReading {
        try readSwapUsage { ptr, size in
            sysctlbyname("vm.swapusage", ptr, &size, nil, 0)
        }
    }

    package static func readSwapUsage(
        using reader: (UnsafeMutableRawPointer, inout Int) -> Int32
    ) throws(MachVMSamplerError) -> SwapUsageReading {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let status = withUnsafeMutableBytes(of: &usage) { raw -> Int32 in
            guard let base = raw.baseAddress else { return EINVAL }
            return reader(base, &size)
        }
        guard status == 0, size >= MemoryLayout<xsw_usage>.size else {
            throw .hostStatisticsFailed(kernReturn: KERN_FAILURE)
        }
        return SwapUsageReading(sysctlUsage: usage)
    }

    public static func reconcile(_ input: MemoryReconciliationInput) -> MemoryReconciliationResult {
        let total = max(0, input.totalRAMBytes)
        let pageSize = input.pageSizeBytes
        let swapUsed = input.snapshot.swapUsedBytes
        let swapGrowth = isSwapGrowing(input)
        let compressorAdmitted = input.pressure == .normal && swapUsed == 0 && !swapGrowth
        guard total > 0, pageSize > 0 else {
            return zeroResult(swapUsed: swapUsed, swapGrowth: swapGrowth, compressorAdmitted: compressorAdmitted)
        }

        let anonNonPurgeable = max(0, max(0, input.pages.internalPages) - max(0, input.pages.purgeablePages))
        let wired = max(0, input.pages.wiredPages)
        let (basePages, ovBase) = anonNonPurgeable.addingReportingOverflow(wired)
        let (baseUsedBytes, ovBaseBytes) = basePages.multipliedReportingOverflow(by: pageSize)
        let (hostCompressedBytes, ovComp) = max(0, input.pages.compressedPages).multipliedReportingOverflow(by: pageSize)
        if ovBase || ovBaseBytes || ovComp {
            return zeroResult(swapUsed: swapUsed, swapGrowth: swapGrowth, compressorAdmitted: compressorAdmitted)
        }

        let ownCompressed = min(hostCompressedBytes, Int64(clamping: input.snapshot.compressedBytes))
        let otherCompressed = max(0, hostCompressedBytes - ownCompressed)
        let admittedCompressor = compressorAdmitted ? otherCompressed : 0
        let accountedCompressor = compressorAdmitted ? ownCompressed : hostCompressedBytes
        let (usedBytes, ovUsed) = baseUsedBytes.addingReportingOverflow(accountedCompressor)
        if ovUsed {
            return zeroResult(swapUsed: swapUsed, swapGrowth: swapGrowth, compressorAdmitted: compressorAdmitted)
        }

        let wiredLimit = max(0, input.wiredLimitBytes)
        let processWired = max(0, input.processWiredBytes)
        let unwiredShortfall = wiredLimit > 0 ? max(0, processWired - wiredLimit) : 0
        let rawAvail = max(0, total - usedBytes)
        let availableRAM = max(0, rawAvail - unwiredShortfall)
        let metalHeadroom = wiredLimit > 0 ? max(0, wiredLimit - min(processWired, wiredLimit)) : availableRAM
        let effectiveHeadroom = wiredLimit > 0 ? min(availableRAM, metalHeadroom) : availableRAM

        return MemoryReconciliationResult(
            availableRAMBytes: availableRAM,
            metalHeadroomBytes: metalHeadroom,
            effectiveHeadroomBytes: effectiveHeadroom,
            unwiredShortfallBytes: unwiredShortfall,
            compressor: CompressorReconciliation(
                admittedBytes: admittedCompressor,
                ownCompressedBytes: ownCompressed,
                hostCompressedBytes: hostCompressedBytes,
                swapUsedBytes: swapUsed,
                swapGrowthDetected: swapGrowth,
                compressorAdmitted: compressorAdmitted
            )
        )
    }

    private static func isSwapGrowing(_ input: MemoryReconciliationInput) -> Bool {
        let swapUsedGrew = input.previousSwapUsedBytes.map { input.snapshot.swapUsedBytes > $0 } ?? false
        let swapoutsGrew = input.previousSwapouts.map { input.snapshot.swapouts > $0 } ?? false
        return swapUsedGrew || swapoutsGrew
    }

    private static func zeroResult(
        swapUsed: UInt64,
        swapGrowth: Bool,
        compressorAdmitted: Bool
    ) -> MemoryReconciliationResult {
        MemoryReconciliationResult(
            availableRAMBytes: 0,
            metalHeadroomBytes: 0,
            effectiveHeadroomBytes: 0,
            unwiredShortfallBytes: 0,
            compressor: CompressorReconciliation(
                admittedBytes: 0,
                ownCompressedBytes: 0,
                hostCompressedBytes: 0,
                swapUsedBytes: swapUsed,
                swapGrowthDetected: swapGrowth,
                compressorAdmitted: compressorAdmitted
            )
        )
    }
}
