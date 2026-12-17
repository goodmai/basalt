import BasaltCore
import Foundation

struct PostFillCapAudit: Sendable, Equatable {
    let physFootprintBytes: ByteCount
    let workingSetCapBytes: ByteCount
    let overCap: Bool
}

extension ExpertStreamingLoader {
    struct ShrinkRetryPolicy: Sendable {
        let maxRetries: Int
        let toleranceBytes: Int64

        init(maxRetries: Int = 4, toleranceBytes: Int64 = 64 << 20) {
            self.maxRetries = maxRetries
            self.toleranceBytes = toleranceBytes
        }
    }

    static func recheckBudgetWithRetries(
        initialPlan: ExpertCacheBudgetPlan,
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        host: ExpertArenaHost,
        policy: ShrinkRetryPolicy = ShrinkRetryPolicy(),
        availableNowProvider: () -> ByteCount
    ) -> ExpertCacheBudgetPlan {
        guard !initialPlan.usedExplicitOverride else { return initialPlan }
        var plan = initialPlan
        let workload = makeWorkload(inputs: inputs, streaming: streaming, host: host)
        for _ in 0 ..< max(0, policy.maxRetries) {
            let availNow = max(.zero, availableNowProvider())
            let projected = plan.projectedFootprintBytes.rawValue
            guard availNow.rawValue + policy.toleranceBytes < projected else { break }
            let shrunk = ExpertArenaPlanner.arenaShrink(
                planned: plan.cacheBytes,
                input: ExpertArenaInput(host: host, workload: workload, explicitOverrideGB: nil),
                availableNow: availNow
            )
            if shrunk >= plan.cacheBytes { break }
            plan = ExpertCacheBudget.plan(
                ExpertCacheBudgetInput(
                    host: ExpertArenaHost(
                        totalRAMBytes: host.totalRAMBytes,
                        availableMemoryBytes: availNow,
                        metalWorkingSetBytes: host.metalWorkingSetBytes,
                        fileCacheMinBytes: host.fileCacheMinBytes
                    ),
                    workload: workload,
                    explicitCacheBytes: shrunk == .zero ? .zero : shrunk
                )
            )
        }
        return plan
    }

    static func auditPostFillCap(
        workingSetCapBytes: ByteCount,
        sampledPhysFootprintBytes: UInt64? = nil
    ) -> PostFillCapAudit {
        let sampled = sampledPhysFootprintBytes ?? MachVMSampler().sample()?.physFootprintBytes ?? 0
        let footprint = ByteCount(Int64(clamping: sampled))
        let over = workingSetCapBytes > .zero && footprint.rawValue > workingSetCapBytes.rawValue + 1_000_000
        return PostFillCapAudit(
            physFootprintBytes: footprint,
            workingSetCapBytes: workingSetCapBytes,
            overCap: over
        )
    }

    static func makeWorkload(
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        host: ExpertArenaHost
    ) -> ExpertArenaWorkload {
        let scratch = streaming.aliasesPromptScratch
            ? .zero
            : ExpertStreaming.derivedScratchBytes(
                denseWeights: inputs.denseWeights,
                expertBytes: inputs.expertBytes,
                host: host,
                maxLayerExpertBytes: inputs.maxLayerExpertBytes
            )
        let ngramBytes = inputs.ssdResident > .zero ? ModelFitAnalyzer.defaultNGramRowCacheBytes : .zero
        return ExpertArenaWorkload(
            denseWeightsBytes: max(.zero, inputs.denseWeights),
            kvCacheBytes: max(.zero, inputs.kvBytes),
            scratchOverheadBytes: scratch,
            expertBytesTotal: max(.zero, inputs.expertBytes),
            ngramRowCacheBytes: ngramBytes
        )
    }
}
