import Foundation
import Metal

public struct ExpertArenaHost: Sendable, Equatable, Codable {
    public var totalRAMBytes: ByteCount
    public var availableMemoryBytes: ByteCount
    public var metalWorkingSetBytes: ByteCount
    public var fileCacheMinBytes: ByteCount

    public init(
        totalRAMBytes: ByteCount,
        availableMemoryBytes: ByteCount,
        metalWorkingSetBytes: ByteCount,
        fileCacheMinBytes: ByteCount = .zero
    ) {
        self.totalRAMBytes = totalRAMBytes
        self.availableMemoryBytes = availableMemoryBytes
        self.metalWorkingSetBytes = metalWorkingSetBytes
        self.fileCacheMinBytes = max(.zero, fileCacheMinBytes)
    }

    public init(resources: SystemProfiler.SystemResources) {
        self.init(
            totalRAMBytes: ByteCount(resources.totalRAM),
            availableMemoryBytes: ByteCount(resources.availableRAM),
            metalWorkingSetBytes: ByteCount(resources.gpuMemory)
        )
    }

    public static func current() -> ExpertArenaHost {
        let total = Int64(clamping: ProcessInfo.processInfo.physicalMemory)
        let available = availableMemoryIncludingPurgeable(totalRAM: total)
        let metal = MTLCreateSystemDefaultDevice().map { Int64(clamping: $0.recommendedMaxWorkingSetSize) } ?? 0
        let fileCacheMin = FileCacheAwareAvailability.sysctlFileCacheMinBytes()
        return ExpertArenaHost(
            totalRAMBytes: ByteCount(total),
            availableMemoryBytes: ByteCount(available),
            metalWorkingSetBytes: ByteCount(metal),
            fileCacheMinBytes: ByteCount(fileCacheMin)
        )
    }

    public struct VMPageCounts: Sendable, Equatable {
        public var internalPages: Int64
        public var purgeablePages: Int64
        public var wiredPages: Int64
        public var compressedPages: Int64

        public init(internalPages: Int64, purgeablePages: Int64, wiredPages: Int64, compressedPages: Int64) {
            self.internalPages = internalPages
            self.purgeablePages = purgeablePages
            self.wiredPages = wiredPages
            self.compressedPages = compressedPages
        }
    }

    public static func availableMemoryIncludingPurgeable(totalRAM: Int64) -> Int64 {
        guard let vmStats = DarwinSysctl.hostVMStatistics64() else {
            return max(0, totalRAM / 2)
        }
        let pages = VMPageCounts(
            internalPages: Int64(vmStats.internal_page_count),
            purgeablePages: Int64(vmStats.purgeable_count),
            wiredPages: Int64(vmStats.wire_count),
            compressedPages: Int64(vmStats.compressor_page_count)
        )
        return MacOSMemoryReconciler.reconcileLiveHost(totalRAM: totalRAM, pageSize: Int64(getpagesize()), pages: pages)
    }

    public static func reconciledReclaimableBytes(_ input: MemoryReconciliationInput) -> MemoryReconciliationResult {
        MacOSMemoryReconciler.reconcile(input)
    }

    public static func reclaimableBytes(totalRAM: Int64, pageSize: Int64, pages: VMPageCounts) -> Int64 {
        let clampedTotal = max(0, totalRAM)
        guard clampedTotal > 0, pageSize > 0 else { return 0 }
        let anonymousNonPurgeable = max(0, max(0, pages.internalPages) - max(0, pages.purgeablePages))
        let wired = max(0, pages.wiredPages)
        let compressed = max(0, pages.compressedPages)
        let (anonPlusWired, ov1) = anonymousNonPurgeable.addingReportingOverflow(wired)
        let (nonReclaimablePages, ov2) = anonPlusWired.addingReportingOverflow(compressed)
        if ov1 || ov2 { return 0 }
        let (usedBytes, ov3) = nonReclaimablePages.multipliedReportingOverflow(by: pageSize)
        if ov3 || usedBytes >= clampedTotal { return 0 }
        return clampedTotal - usedBytes
    }
}

public struct ExpertArenaWorkload: Sendable, Equatable, Codable {
    public var denseWeightsBytes: ByteCount
    public var kvCacheBytes: ByteCount
    public var scratchOverheadBytes: ByteCount
    public var expertBytesTotal: ByteCount
    public var ngramRowCacheBytes: ByteCount

    public init(
        denseWeightsBytes: ByteCount,
        kvCacheBytes: ByteCount = .zero,
        scratchOverheadBytes: ByteCount = .zero,
        expertBytesTotal: ByteCount,
        ngramRowCacheBytes: ByteCount = .zero
    ) {
        self.denseWeightsBytes = denseWeightsBytes
        self.kvCacheBytes = kvCacheBytes
        self.scratchOverheadBytes = scratchOverheadBytes
        self.expertBytesTotal = expertBytesTotal
        self.ngramRowCacheBytes = ngramRowCacheBytes
    }

    public func effectiveBaseBytes(mlxActiveBytes: Int64, taskPhysFootprintBytes: Int64) -> ByteCount {
        ByteCount(max(max(0, mlxActiveBytes), max(0, taskPhysFootprintBytes)))
    }
}

public enum ExpertArenaSizingPolicy: String, Sendable, Equatable, Codable {
    case conservative
    case dynamicWorkingSet
}

public struct ExpertArenaInput: Sendable, Equatable, Codable {
    public var host: ExpertArenaHost
    public var workload: ExpertArenaWorkload
    public var explicitOverrideGB: Double?
    public var sizingPolicy: ExpertArenaSizingPolicy

    public init(
        host: ExpertArenaHost,
        workload: ExpertArenaWorkload,
        explicitOverrideGB: Double? = nil,
        sizingPolicy: ExpertArenaSizingPolicy = .conservative
    ) {
        self.host = host
        self.workload = workload
        self.explicitOverrideGB = explicitOverrideGB
        self.sizingPolicy = sizingPolicy
    }

    enum CodingKeys: String, CodingKey {
        case host, workload, explicitOverrideGB, sizingPolicy
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        host = try container.decode(ExpertArenaHost.self, forKey: .host)
        workload = try container.decode(ExpertArenaWorkload.self, forKey: .workload)
        explicitOverrideGB = try container.decodeIfPresent(Double.self, forKey: .explicitOverrideGB)
        sizingPolicy = try container.decodeIfPresent(ExpertArenaSizingPolicy.self, forKey: .sizingPolicy) ?? .conservative
    }

    public var totalRAMBytes: ByteCount { host.totalRAMBytes }
    public var availableMemoryBytes: ByteCount { host.availableMemoryBytes }
    public var metalWorkingSetBytes: ByteCount { host.metalWorkingSetBytes }
    public var denseWeightsBytes: ByteCount { workload.denseWeightsBytes }
    public var kvCacheBytes: ByteCount { workload.kvCacheBytes }
    public var scratchOverheadBytes: ByteCount { workload.scratchOverheadBytes }
    public var expertBytesTotal: ByteCount { workload.expertBytesTotal }
    public var ngramRowCacheBytes: ByteCount { workload.ngramRowCacheBytes }
}

public struct ExpertArenaPlan: Sendable, Equatable, Codable {
    public enum Mode: String, Sendable, Equatable, Codable {
        case resident
        case streaming
    }

    public let mode: Mode
    public let arenaBytes: ByteCount
    public let workingSetCapBytes: ByteCount
    public let macOSReserveBytes: ByteCount
    public let fixedFootprintBytes: ByteCount
    public let projectedFootprintBytes: ByteCount
    public let recommendedPromptChunkTokens: Int
    public let usedExplicitOverride: Bool
    public let overrideWasClamped: Bool
    public let fitsBudget: Bool
}

public enum ExpertArenaPlanner {
    public static let gib: Int64 = 1_073_741_824
    public static let stepBytes = ByteCount(3 * (1 << 29))
    public static let macOSMinimumReserve = ByteCount(7 * gib)
    public static let macOSReserveShare = 0.15
    public static let appsHeadroomBelow64GB = ByteCount(5 * gib)
    public static let cap24GB = ByteCount(14 * gib)
    public static let residentShareAt64GBPlus = 0.70
    public static let streamingShareAt64GBPlus = 0.60
    public static let tier24GB = ByteCount(24 * gib)
    public static let tier64GB = ByteCount(64 * gib)
    public static let tier96GB = ByteCount(96 * gib)
    public static let streamingChunkBelow96GB = 1024
    public static let streamingChunkAt96GBPlus = 4096
    public static let residentChunkTokens = 2048

    private struct PlanContext {
        let total: ByteCount
        let reserve: ByteCount
        let residentBudget: ByteCount
        let streamingBudget: ByteCount
        let fixed: ByteCount
        let experts: ByteCount
        let fillStepBytes: ByteCount
    }

    public static func plan(_ input: ExpertArenaInput) -> ExpertArenaPlan {
        let total = max(.zero, input.totalRAMBytes)
        let reserve = macOSReserve(for: total)
        let ramMinusOS = clampedSubtract(total, reserve)
        let cap24 = capFor24GBTier(total: total, metalWorkingSet: input.metalWorkingSetBytes, ramMinusOS: ramMinusOS, policy: input.sizingPolicy)
        let residentTierCap = residentCap(total: total, ramMinusOS: ramMinusOS, cap24: cap24)
        let streamingTierCap = streamingCap(
            total: total, ramMinusOS: ramMinusOS, residentCap: residentTierCap, cap24: cap24, fileCacheMin: input.host.fileCacheMinBytes
        )
        let metalCap = input.metalWorkingSetBytes > .zero ? input.metalWorkingSetBytes : ramMinusOS
        let availCap = min(total, max(.zero, input.availableMemoryBytes))
        let fixed = saturatingSum([
            max(.zero, input.denseWeightsBytes),
            max(.zero, input.kvCacheBytes),
            max(.zero, input.scratchOverheadBytes),
            max(.zero, input.ngramRowCacheBytes),
        ])
        let context = PlanContext(
            total: total,
            reserve: reserve,
            residentBudget: min(residentTierCap, min(metalCap, availCap)),
            streamingBudget: min(streamingTierCap, min(metalCap, availCap)),
            fixed: fixed,
            experts: max(.zero, input.expertBytesTotal),
            fillStepBytes: stepBytes(for: input.sizingPolicy)
        )
        if let overrideGB = input.explicitOverrideGB, overrideGB.isFinite, overrideGB > 0 {
            return planExplicitOverride(overrideGB: overrideGB, context: context)
        }
        return planAutomatic(context: context)
    }

    public static func planForCurrentHost(
        workload: ExpertArenaWorkload,
        explicitOverrideGB: Double? = nil,
        sizingPolicy: ExpertArenaSizingPolicy = .dynamicWorkingSet
    ) -> ExpertArenaPlan {
        plan(ExpertArenaInput(host: .current(), workload: workload, explicitOverrideGB: explicitOverrideGB, sizingPolicy: sizingPolicy))
    }

    public static func macOSReserve(for totalRAM: ByteCount) -> ByteCount {
        let clampedTotal = max(.zero, totalRAM)
        let shareBytes = scaleBytes(clampedTotal, by: macOSReserveShare)
        return max(macOSMinimumReserve, shareBytes)
    }

    public static func recommendedPromptChunkTokens(mode: ExpertArenaPlan.Mode, totalRAM: ByteCount) -> Int {
        switch mode {
        case .resident:
            residentChunkTokens
        case .streaming:
            totalRAM >= tier96GB ? streamingChunkAt96GBPlus : streamingChunkBelow96GB
        }
    }

    private static func planExplicitOverride(overrideGB: Double, context: PlanContext) -> ExpertArenaPlan {
        let scaled = (overrideGB * Double(gib)).rounded(.towardZero)
        let requestedBytes = scaled < Double(Int64.max) ? ByteCount(Int64(scaled)) : ByteCount(Int64.max)
        let ceiling = min(context.total, context.experts)
        let arena = min(requestedBytes, ceiling)
        let clamped = requestedBytes > ceiling
        let mode: ExpertArenaPlan.Mode = (context.experts == .zero || arena >= context.experts) ? .resident : .streaming
        let cap = mode == .resident ? context.residentBudget : context.streamingBudget
        let projected = saturatingSum([context.fixed, arena])
        return ExpertArenaPlan(
            mode: mode,
            arenaBytes: arena,
            workingSetCapBytes: cap,
            macOSReserveBytes: context.reserve,
            fixedFootprintBytes: context.fixed,
            projectedFootprintBytes: projected,
            recommendedPromptChunkTokens: recommendedPromptChunkTokens(mode: mode, totalRAM: context.total),
            usedExplicitOverride: true,
            overrideWasClamped: clamped,
            fitsBudget: projected <= cap
        )
    }

    private static func planAutomatic(context: PlanContext) -> ExpertArenaPlan {
        let fitsResident = context.experts == .zero
            || (context.fixed <= context.residentBudget && context.experts <= clampedSubtract(context.residentBudget, context.fixed))
        if fitsResident {
            let projected = saturatingSum([context.fixed, context.experts])
            return ExpertArenaPlan(
                mode: .resident,
                arenaBytes: context.experts,
                workingSetCapBytes: context.residentBudget,
                macOSReserveBytes: context.reserve,
                fixedFootprintBytes: context.fixed,
                projectedFootprintBytes: projected,
                recommendedPromptChunkTokens: recommendedPromptChunkTokens(mode: .resident, totalRAM: context.total),
                usedExplicitOverride: false,
                overrideWasClamped: false,
                fitsBudget: projected <= context.residentBudget
            )
        }
        let headroom = clampedSubtract(context.streamingBudget, context.fixed)
        let fillStep = max(Int64(1), context.fillStepBytes.rawValue)
        let stepped = ByteCount((headroom.rawValue / fillStep) * fillStep)
        let arena = min(stepped, context.experts)
        let projected = saturatingSum([context.fixed, arena])
        return ExpertArenaPlan(
            mode: .streaming,
            arenaBytes: arena,
            workingSetCapBytes: context.streamingBudget,
            macOSReserveBytes: context.reserve,
            fixedFootprintBytes: context.fixed,
            projectedFootprintBytes: projected,
            recommendedPromptChunkTokens: recommendedPromptChunkTokens(mode: .streaming, totalRAM: context.total),
            usedExplicitOverride: false,
            overrideWasClamped: false,
            fitsBudget: projected <= context.streamingBudget
        )
    }

    private static func residentCap(total: ByteCount, ramMinusOS: ByteCount, cap24: ByteCount) -> ByteCount {
        if total <= tier24GB {
            return cap24
        }
        return min(scaleBytes(total, by: residentShareAt64GBPlus), ramMinusOS)
    }

    private static func streamingCap(
        total: ByteCount,
        ramMinusOS: ByteCount,
        residentCap: ByteCount,
        cap24: ByteCount,
        fileCacheMin: ByteCount = .zero
    ) -> ByteCount {
        if total <= tier24GB {
            return cap24
        }
        if total < tier64GB {
            return min(residentCap, clampedSubtract(ramMinusOS, appsHeadroomBelow64GB))
        }
        let shareCap = scaleBytes(total, by: streamingShareAt64GBPlus)
        guard fileCacheMin > .zero else {
            return min(shareCap, ramMinusOS)
        }
        let protectedLeave = FileCacheAwareAvailability.fileCacheProtectedLeaveBytes(
            totalRAMBytes: total.rawValue,
            baseReserveBytes: macOSReserve(for: total).rawValue,
            fileCacheMinBytes: fileCacheMin.rawValue,
            leaveShare: 1.0 - streamingShareAt64GBPlus
        )
        return min(shareCap, min(clampedSubtract(total, ByteCount(protectedLeave)), ramMinusOS))
    }

    private static func scaleBytes(_ value: ByteCount, by ratio: Double) -> ByteCount {
        guard value.rawValue > 0, ratio.isFinite, ratio > 0 else { return .zero }
        let scaled = (Double(value.rawValue) * ratio).rounded(.towardZero)
        guard scaled < Double(Int64.max) else { return ByteCount(Int64.max) }
        return ByteCount(Int64(scaled))
    }

    private static func clampedSubtract(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        lhs.rawValue > rhs.rawValue ? ByteCount(lhs.rawValue - rhs.rawValue) : .zero
    }

    private static func saturatingSum(_ values: [ByteCount]) -> ByteCount {
        var total: Int64 = 0
        for value in values where value.rawValue > 0 {
            let (next, overflow) = total.addingReportingOverflow(value.rawValue)
            total = overflow ? Int64.max : next
        }
        return ByteCount(total)
    }
}

extension ExpertArenaPlanner {
    public static let dynamicStepBytes = ByteCount(512 << 20)
    public static let dynamicWorkingSetReserve = ByteCount(2 * gib)
    public static let dynamicPhysicalReserve24GB = ByteCount(6 * gib)

    public static func stepBytes(for policy: ExpertArenaSizingPolicy) -> ByteCount {
        switch policy {
        case .conservative: stepBytes
        case .dynamicWorkingSet: dynamicStepBytes
        }
    }

    public static func dynamicCap24GB(
        total: ByteCount,
        metalWorkingSet: ByteCount,
        ramMinusOS: ByteCount
    ) -> ByteCount {
        guard metalWorkingSet > .zero else {
            return min(cap24GB, ramMinusOS)
        }
        let workingSetCap = clampedSubtract(metalWorkingSet, dynamicWorkingSetReserve)
        let physicalCap = clampedSubtract(total, dynamicPhysicalReserve24GB)
        return min(ramMinusOS, min(workingSetCap, physicalCap))
    }

    public static func planDynamic(_ input: ExpertArenaInput) -> ExpertArenaPlan {
        var dynamicInput = input
        dynamicInput.sizingPolicy = .dynamicWorkingSet
        return plan(dynamicInput)
    }

    private static func capFor24GBTier(
        total: ByteCount,
        metalWorkingSet: ByteCount,
        ramMinusOS: ByteCount,
        policy: ExpertArenaSizingPolicy
    ) -> ByteCount {
        switch policy {
        case .conservative:
            return min(cap24GB, ramMinusOS)
        case .dynamicWorkingSet:
            return dynamicCap24GB(total: total, metalWorkingSet: metalWorkingSet, ramMinusOS: ramMinusOS)
        }
    }

    public static func arenaShrink(
        planned: ByteCount,
        input: ExpertArenaInput,
        availableNow: ByteCount
    ) -> ByteCount {
        if input.explicitOverrideGB != nil { return planned }
        var shrunkHost = input.host
        shrunkHost.availableMemoryBytes = max(.zero, availableNow)
        let updated = plan(ExpertArenaInput(
            host: shrunkHost,
            workload: input.workload,
            explicitOverrideGB: nil,
            sizingPolicy: input.sizingPolicy
        ))
        return min(planned, updated.arenaBytes)
    }
}
