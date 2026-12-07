import Foundation
import BasaltCore

extension GraphQLReadModelProjection {
    static func projectSLO(_ s: ServingSLOSnapshot) -> [String: any Sendable] {
        [
            "sampleCount": s.sampleCount,
            "itlSampleCount": s.itlSampleCount,
            "ttftP50Seconds": s.ttftP50Seconds,
            "ttftP95Seconds": s.ttftP95Seconds,
            "ttftP99Seconds": s.ttftP99Seconds,
            "itlP50Seconds": s.itlP50Seconds,
            "itlP95Seconds": s.itlP95Seconds,
            "itlP99Seconds": s.itlP99Seconds,
            "tpotMeanSeconds": s.tpotMeanSeconds,
            "prefillTokensPerSecond": s.prefillTokensPerSecond,
            "decodeTokensPerSecond": s.decodeTokensPerSecond,
            "queueWaitP50Seconds": s.queueWaitP50Seconds,
            "queueWaitP95Seconds": s.queueWaitP95Seconds,
            "achievedMemoryBandwidthGBps": s.achievedMemoryBandwidthGBps,
            "peakMemoryBandwidthGBps": s.peakMemoryBandwidthGBps,
            "memoryBandwidthUtilization": s.memoryBandwidthUtilization,
            "bandwidthAbovePeakRequests": s.bandwidthAbovePeakRequests,
            "regime": s.regime.rawValue,
        ]
    }

    static func projectCache(_ c: CacheTelemetry) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "hits": c.hits,
            "misses": c.misses,
            "evictions": c.evictions,
            "cachedEntries": c.cachedEntries,
            "cachedTokens": c.cachedTokens,
            "cachedBytes": Double(c.cachedBytes),
        ]
        if let hitRatio = c.hitRatio { out["hitRatio"] = hitRatio }
        if let mismatches = c.retokenizedPrefixMismatches { out["retokenizedPrefixMismatches"] = mismatches }
        if let tiered = c.tiered { out["tiered"] = projectTieredKV(tiered) }
        if let shared = c.sharedALoRA { out["sharedALoRA"] = projectSharedALoRA(shared) }
        return out
    }

    private static func projectTieredKV(_ t: TieredKVMetrics) -> [String: any Sendable] {
        [
            "l0Hits": t.l0Hits,
            "l1Hits": t.l1Hits,
            "l2Hits": t.l2Hits,
            "misses": t.misses,
            "demotions": t.demotions,
            "evictions": t.evictions,
            "l0Bytes": Double(t.l0Bytes),
            "l1Bytes": Double(t.l1Bytes),
            "l2Bytes": Double(t.l2Bytes),
            "zeroCopyPromotions": t.zeroCopyPromotions,
            "hitRate": t.hitRate,
        ]
    }

    private static func projectSharedALoRA(_ s: SharedALoRACacheMetrics) -> [String: any Sendable] {
        [
            "hits": s.hits,
            "misses": s.misses,
            "sharedEntries": s.sharedEntries,
            "sharedBytes": s.sharedBytes,
            "perTenantSavedBytes": s.perTenantSavedBytes,
            "evictions": s.evictions,
            "rejectedMismatches": s.rejectedMismatches,
        ]
    }

    static func projectExperts(_ e: ExpertTelemetry) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "cache": [
                "hits": e.cache.hits,
                "misses": e.cache.misses,
                "evictions": e.cache.evictions,
                "warmed": e.cache.warmed,
                "prefetched": e.cache.prefetched,
                "prefetchHits": e.cache.prefetchHits,
                "bytesRead": Double(e.cache.bytesRead.rawValue),
                "hitRate": e.cache.hitRate,
                "prefetchHitRate": e.cache.prefetchHitRate,
            ] as [String: any Sendable],
            "capacityBytes": Double(e.capacityBytes),
            "layers": e.layers.map(projectExpertLayer) as [any Sendable],
        ]
        if let p = e.placement {
            out["placement"] = [
                "steps": p.steps,
                "swaps": p.swaps,
                "swapsPerStep": p.swapsPerStep,
                "hitRate": p.hitRate,
                "profileLoaded": p.profileLoaded,
                "profileWarmed": p.profileWarmed,
                "profileSaved": p.profileSaved,
            ] as [String: any Sendable]
        }
        return out
    }

    private static func projectExpertLayer(_ layer: ExpertLayerRouting) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "layer": layer.layer,
            "routed": layer.routed,
            "distinct": layer.distinct,
            "top": layer.top.map { ["expert": $0.expert, "count": $0.count] as [String: any Sendable] } as [any Sendable],
            "topShare": layer.topShare,
        ]
        if let lb = layer.loadBalance {
            out["loadBalance"] = [
                "expertCount": lb.expertCount,
                "totalDispatches": lb.totalDispatches,
                "routerEntropy": lb.routerEntropy,
                "normalizedRouterEntropy": lb.normalizedRouterEntropy,
                "cvSquared": lb.cvSquared,
                "gini": lb.gini,
                "maxToMeanRatio": lb.maxToMeanRatio,
                "deadExpertCount": lb.deadExpertCount,
                "deadExpertFraction": lb.deadExpertFraction,
                "collapseAlert": lb.collapseAlert,
            ] as [String: any Sendable]
        }
        return out
    }
}

extension GraphQLReadModelProjection {
    static func projectStateHealth(_ s: RecurrentStateHealthSnapshot) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "layerCount": s.layerCount,
            "recurrentLayerCount": s.recurrentLayerCount,
            "maxFrobeniusNorm": s.maxFrobeniusNorm,
            "maxAbsEntry": s.maxAbsEntry,
            "totalNonFiniteCount": s.totalNonFiniteCount,
            "saturatedLayerCount": s.saturatedLayerCount,
            "layers": s.layers.map(projectLayerStateHealth) as [any Sendable],
        ]
        if let mean = s.meanBetaGuardRate { out["meanBetaGuardRate"] = mean }
        return out
    }

    private static func projectLayerStateHealth(_ l: LayerStateHealth) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "layerIndex": l.layerIndex,
            "cacheKind": l.cacheKind,
            "stateTensorCount": l.stateTensorCount,
            "frobeniusNorm": l.frobeniusNorm,
            "maxAbsEntry": l.maxAbsEntry,
            "nonFiniteCount": l.nonFiniteCount,
            "saturated": l.saturated,
        ]
        if let growth = l.relativeGrowthVsBaseline { out["relativeGrowthVsBaseline"] = growth }
        if let rate = l.betaGuardTriggerRate { out["betaGuardTriggerRate"] = rate }
        return out
    }

    static func projectReasoning(_ r: ReasoningTelemetrySnapshot) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "sampleCount": r.sampleCount,
            "meanNGramLoopRate": r.meanNGramLoopRate,
            "budgetTruncationRate": r.budgetTruncationRate,
            "totalThinkingTokens": r.totalThinkingTokens,
            "totalAnswerTokens": r.totalAnswerTokens,
        ]
        if let ratio = r.thinkingToAnswerRatio { out["thinkingToAnswerRatio"] = ratio }
        if let drop = r.meanPostThinkEntropyDrop { out["meanPostThinkEntropyDrop"] = drop }
        return out
    }

    static func projectMemory(_ m: MemoryTelemetry) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "pressure": m.pressure.rawValue,
            "availableBytes": Double(m.availableBytes),
            "step": m.step.rawValue,
            "refusedAdmissions": m.refusedAdmissions,
        ]
        if let limits = m.limits {
            var limitsMap: [String: any Sendable] = [
                "promptCacheBudgetBytes": limits.promptCacheBudgetBytes,
                "promptCacheBytes": limits.promptCacheBytes,
                "promptCacheEvictions": limits.promptCacheEvictions,
            ]
            if let cacheLimit = limits.cacheLimitBytes { limitsMap["cacheLimitBytes"] = cacheLimit }
            out["limits"] = limitsMap
        }
        return out
    }

    static func projectHealth(_ h: HealthTelemetry) -> [String: any Sendable] {
        let formatter = ISO8601DateFormatter()
        let degenerate = h.degenerateOutputs.keys.sorted().map { key in
            ["key": key, "value": h.degenerateOutputs[key] ?? 0] as [String: any Sendable]
        }
        var out: [String: any Sendable] = [
            "degenerateOutputs": degenerate as [any Sendable],
            "belnap": [
                "neither": h.belnap.neither,
                "trueCount": h.belnap.trueCount,
                "falseCount": h.belnap.falseCount,
                "both": h.belnap.both,
            ] as [String: any Sendable],
        ]
        if let c = h.canary {
            var canaryMap: [String: any Sendable] = ["passed": c.passed, "failed": c.failed]
            if let lastPassed = c.lastPassed { canaryMap["lastPassed"] = lastPassed }
            if let lastRun = c.lastRun { canaryMap["lastRun"] = formatter.string(from: lastRun) }
            out["canary"] = canaryMap
        }
        return out
    }
}
