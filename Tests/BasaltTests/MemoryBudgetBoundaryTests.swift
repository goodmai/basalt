import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GPU and prompt cache budget boundaries")
struct MemoryBudgetBoundaryTests {
    @Test(arguments: [
        (MemoryDirective.relaxed, 1), (.restoring, 2), (.tight, 4), (.critical, 8)
    ])
    func exactScale(directive: MemoryDirective, divisor: Int) {
        #expect(directive.cacheLimitShare == 1 / Double(divisor))
        #expect(directive.promptCacheShare == (directive == .critical ? 0 : 1 / Double(divisor)))
        for limit in [Int.min, -1, 0, 7, (1 << 53) + 3, Int.max - 1, Int.max] {
            let expected = max(0, limit) / divisor
            let policy = HeadroomPolicy(
                workingSet: ByteCount(Int64.max), activeMemory: 0, promptCacheBytes: 0,
                fullPromptCacheBudget: ByteCount(limit), configuredGPUCacheLimit: limit,
                configuredHybridAnchors: 0, wiresWorkingSet: false, coordinatorDirective: directive,
                currentDirective: .relaxed, observedSnapshotBytes: 0)
            #expect(policy.effectiveDirective == directive)
            #expect(policy.cacheLimitBytes == expected)
            #expect(policy.promptCacheByteBudget == ByteCount(directive == .critical ? 0 : expected))
        }
    }

    @Test
    func initialBudgetsNeverWrap() {
        var config = EngineConfiguration()
        let gib = ByteCount(1 << 30)
        config.wiresWorkingSet = true
        config.gpuCacheLimit = .max
        let tiny = PromptCacheBudget.initial(
            workingSet: 0, activeMemory: 0, expertReserve: 0, configuration: config)
        #expect(tiny.kv == 0 && tiny.prompt == 0)
        config.promptCacheBytes = .max
        let requested = PromptCacheBudget.initial(
            workingSet: gib, activeMemory: ByteCount(Int64.max), expertReserve: ByteCount(Int64.max), configuration: config)
        #expect(requested.kv == 0 && requested.prompt == ByteCount(Int64.max))
        config.promptCacheBytes = nil
        config.gpuCacheLimit = 512 << 20
        let wired = PromptCacheBudget.initial(
            workingSet: gib * 10, activeMemory: gib * 4, expertReserve: gib, configuration: config)
        #expect(wired.prompt == gib * 2 && wired.kv == gib * 5 / 2)
        config.wiresWorkingSet = false
        let roomy = PromptCacheBudget.initial(
            workingSet: gib * 10, activeMemory: gib * 4, expertReserve: gib, configuration: config)
        #expect(roomy.prompt == gib * 5 / 2 && roomy.kv == gib * 5 / 2)
    }

    @Test
    func oversubscribedAndInvalidBudgets() {
        var config = EngineConfiguration()
        config.promptCacheBytes = .min
        config.gpuCacheLimit = -1
        #expect(config.normalized.promptCacheBytes == 0 && config.normalized.gpuCacheLimit == 0)
        config.promptCacheBytes = nil
        config.gpuCacheLimit = nil
        #expect(config.normalized.promptCacheBytes == nil && config.normalized.gpuCacheLimit == nil)
        let policy = HeadroomPolicy(
            workingSet: ByteCount(3 << 30), activeMemory: 0, promptCacheBytes: 0,
            fullPromptCacheBudget: ByteCount(Int64.max), configuredGPUCacheLimit: .max,
            configuredHybridAnchors: 1, wiresWorkingSet: true, coordinatorDirective: .relaxed,
            currentDirective: .relaxed, observedSnapshotBytes: 0)
        #expect(policy.cacheLimitBytes == Int.max)
        #expect(policy.promptCacheByteBudget == 0)
        #expect(ByteCount(Int64.min).remaining(after: 1) == 0)
        #expect(ByteCount(1).remaining(after: ByteCount(Int64.min)) == 1)
    }
}
