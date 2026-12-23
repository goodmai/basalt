import BasaltCore
import Foundation
import MLX

struct FrontPassSession: Sendable, Equatable {
    private(set) var acceptanceEMA: Double
    private(set) var ssdBandwidthBytesPerSecond: Double
    private(set) var issuedVerdicts = 0
    private(set) var prefetchedExperts = 0

    init(
        initialAcceptanceRate: Double = 0.55,
        initialBandwidthBytesPerSecond: Double = 4_000_000_000
    ) {
        self.acceptanceEMA = min(1, max(0, initialAcceptanceRate))
        self.ssdBandwidthBytesPerSecond = max(1, initialBandwidthBytesPerSecond)
    }

    mutating func observeStep(
        acceptedDrafts: Int,
        proposedDrafts: Int,
        promotedBytes: Int,
        promotionSeconds: Double
    ) {
        if proposedDrafts > 0 {
            let sample = min(1, max(0, Double(acceptedDrafts) / Double(proposedDrafts)))
            acceptanceEMA = acceptanceEMA * 0.8 + sample * 0.2
        }
        if promotedBytes > 0, promotionSeconds > 1e-6, promotionSeconds.isFinite {
            let instantBW = Double(promotedBytes) / promotionSeconds
            ssdBandwidthBytesPerSecond = ssdBandwidthBytesPerSecond * 0.7 + instantBW * 0.3
        }
    }

    mutating func recordScheduled(_ verdicts: [AheadVerdict]) {
        issuedVerdicts += verdicts.count
        prefetchedExperts += verdicts.reduce(0) { $0 + $1.expertIDs.count }
    }

    func makePlan(
        expertBytesPerStep: Int,
        stepComputeSeconds: Double,
        maxDraftDepth: Int,
        availableSlotHeadroom: Int
    ) -> FrontPassPlan {
        FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: acceptanceEMA,
            ssdBandwidthBytesPerSecond: ssdBandwidthBytesPerSecond,
            expertBytesPerStep: expertBytesPerStep,
            stepComputeSeconds: stepComputeSeconds,
            maxDraftDepth: maxDraftDepth,
            availableSlotHeadroom: availableSlotHeadroom
        ))
    }
}

extension ExpertStore {
    func frontPassSlotHeadroom(for groupIndex: Int, topK: Int) -> Int {
        guard groupIndex >= 0, groupIndex < groups.count else { return 0 }
        let entry = groups[groupIndex].entry
        return max(0, modules[entry].table.capacity - max(0, topK))
    }

    func collectAheadVerdicts(
        from state: LayerState,
        frontHiddenRows: [MLXArray],
        topK: Int,
        plan: FrontPassPlan
    ) -> [AheadVerdict] {
        guard plan.admitSpeculativeStreaming, plan.frontDepth > 0, topK > 0, !frontHiddenRows.isEmpty else {
            return []
        }
        let maxSteps = min(plan.frontDepth, frontHiddenRows.count)
        var rawVerdicts: [AheadVerdict] = []
        rawVerdicts.reserveCapacity(maxSteps * 2)
        for stepOffset in 1 ... maxSteps {
            let hidden = frontHiddenRows[stepOffset - 1]
            guard let hiddens = lookaheadHiddens(for: hidden) else { continue }
            let baseGroup = state.group
            let nextGroup = min(groups.count - 1, baseGroup + 1)
            for g in baseGroup ... nextGroup {
                let target = groups[g]
                guard let router = target.router,
                      !hiddens.requiresHyperRouter || router.expectsHyperInput,
                      modules[target.entry].table.capacity >= topK * 2
                else { continue }
                let input = router.expectsHyperInput
                    ? hiddens.hyper
                    : (target.normWeight.map { LayerRouter.unnormForLookahead(hiddens.standard, weight: $0) } ?? hiddens.standard)
                guard let scores = router.scores(input) else { continue }
                let k = min(topK, scores.dim(-1))
                guard k > 0 else { continue }
                let idx = FusedMoERouterKernel.supports(scores, k: k)
                    ? FusedMoERouterKernel.route(scores, k: k).indices
                    : MLX.argSort(-scores, axis: -1)[0..., ..<k].asType(.int32)
                eval(idx)
                let ids = idx.asArray(Int32.self).map(Int.init)
                let confidence = max(0.1, 1.0 - 0.15 * Double(stepOffset - 1))
                rawVerdicts.append(AheadVerdict(
                    layer: target.layer,
                    group: g,
                    stepOffset: stepOffset,
                    expertIDs: ids,
                    confidence: confidence
                ))
            }
        }
        return FrontPassPlan.filterAheadVerdicts(rawVerdicts, plan: plan) { groupIndex, expertID in
            let entry = groups[groupIndex].entry
            return modules[entry].table.slot(of: expertID) != nil
        }
    }

    @discardableResult
    func scheduleAheadVerdicts(_ verdicts: [AheadVerdict]) -> Int {
        var byGroup: [Int: [Int]] = [:]
        for verdict in verdicts where verdict.group >= 0 && verdict.group < groups.count {
            var current = byGroup[verdict.group, default: []]
            for id in verdict.expertIDs where !current.contains(id) {
                current.append(id)
            }
            byGroup[verdict.group] = current
        }
        var scheduledCount = 0
        for (group, experts) in byGroup.sorted(by: { $0.key < $1.key }) where !experts.isEmpty {
            startPrefetch(group: group, predicted: experts)
            scheduledCount += experts.count
        }
        return scheduledCount
    }

    func warmFromPrefill() {
        hasPrefill = false
        let skipping = skipsNextWarmStart
        skipsNextWarmStart = false
        var loadRequests: [ExpertReader.Request] = []
        var dirtyModules: [Int] = []
        var seenDirty: Set<Int> = []
        for state in groups {
            defer { state.prefillCounts.removeAll(keepingCapacity: true) }
            guard warmStart, !skipping, !state.prefillCounts.isEmpty else { continue }
            let sortedCounts = state.prefillCounts.sorted { ($0.value, -$0.key) > ($1.value, -$1.key) }
            let ranked = sortedCounts.map(\.key)
            let hotCap = min(64, max(16, modules[state.entry].table.capacity / 4))
            let hot = sortedCounts.prefix(hotCap).compactMap { $0.value >= 2 ? $0.key : nil }
            for member in state.modules {
                let placement = modules[member].table.warmPrefill(ranked, hot: hot)
                if !placement.loads.isEmpty, seenDirty.insert(member).inserted { dirtyModules.append(member) }
                let remaining = resolveLoadsThroughRAMTier(module: member, loads: placement.loads)
                loadRequests += requests(module: member, remaining)
                stats.warmed += placement.loads.count
                stats.evictions += placement.evictions
                recordCarryoverWaste(module: member, wastedSlots: placement.carryoverWasted)
            }
        }
        synchronizeSlotWrites(modules: dirtyModules)
        if loadRequests.count >= 24 {
            do {
                try ExpertReader.readBatchedDMA(loadRequests)
            } catch {
                ExpertReader.read(loadRequests)
            }
        } else if !loadRequests.isEmpty {
            ExpertReader.read(loadRequests)
        }
        let warmedBytes = loadRequests.reduce(Int64(0)) { $0 + Int64($1.count) }
        stats.reqBytesHidden += ByteCount(warmedBytes)
    }

    func observePrediction(on state: LayerState, actual: [Int]) {
        guard !state.lastPredicted.isEmpty else { return }
        if state.gate.scores.isEmpty { state.gate = ExpertPrefetchGate(topK: state.lastPredicted.count) }
        let actualSet = Set(actual)
        let hitCount = state.lastPredicted.reduce(0) { $0 + (actualSet.contains($1) ? 1 : 0) }
        let hadHit = hitCount * 3 >= max(1, state.lastPredicted.count)
        state.gate.observe(predicted: state.lastPredicted, actual: actualSet)
        state.lastPredicted.removeAll(keepingCapacity: true)
        if hadHit {
            state.speculativeMissStreak = 0
            state.speculativeCooldown = 0
        } else {
            state.speculativeMissStreak += 1
            if state.speculativeMissStreak >= 3 {
                state.speculativeCooldown = min(16, 1 << min(4, state.speculativeMissStreak - 2))
            }
        }
    }
}

extension ExpertStore {
    func startPrefetch(group: Int, predicted: [Int]) {
        guard group >= 0, group < groups.count else { return }
        let next = groups[group]
        finishInFlight(next)
        if next.speculativeCooldown > 0 {
            next.speculativeCooldown -= 1
            return
        }
        let candidates = validatedPrefetchCandidates(for: next, predicted: predicted)
        guard !candidates.isEmpty else { return }
        var aheadByModule: [(module: Int, loads: [ExpertSlotTable.Load])] = []
        for member in next.modules {
            guard let ahead = modules[member].table.place(candidates, prefetch: true, speculative: true) else { continue }
            aheadByModule.append((member, ahead.loads))
            stats.prefetched += ahead.loads.count
            stats.evictions += ahead.evictions
            recordCarryoverWaste(module: member, wastedSlots: ahead.carryoverWasted)
        }
        guard !aheadByModule.allSatisfy(\.loads.isEmpty) else { return }
        synchronizeSlotWrites(modules: aheadByModule.compactMap { $0.loads.isEmpty ? nil : $0.module })
        let diskByModule = aheadByModule.compactMap { item -> (module: Int, loads: [ExpertSlotTable.Load])? in
            let remaining = resolveLoadsThroughRAMTier(module: item.module, loads: item.loads)
            return remaining.isEmpty ? nil : (item.module, remaining)
        }
        guard !diskByModule.isEmpty else { return }
        if startPackPrefetch(group: group, experts: candidates, aheadByModule: diskByModule) {
            return
        }
        let loadRequests = diskByModule.flatMap { requests(module: $0.module, $0.loads) }
        guard !loadRequests.isEmpty else { return }
        let prefetchedBytes = loadRequests.reduce(Int64(0)) { $0 + Int64($1.count) }
        stats.reqBytesHidden += ByteCount(prefetchedBytes)
        next.inFlight = ExpertReader.InFlight(loadRequests)
    }

    private func validatedPrefetchCandidates(for next: LayerState, predicted: [Int]) -> [Int] {
        let numExperts = layouts[next.entry].numExperts
        let validPredicted = predicted.filter { $0 >= 0 && $0 < numExperts }
        guard !validPredicted.isEmpty else { return [] }
        if next.gate.scores.isEmpty { next.gate = ExpertPrefetchGate(topK: validPredicted.count) }
        next.lastPredicted = validPredicted
        return next.gate.select(validPredicted).filter { id in
            next.modules.contains { modules[$0].table.slot(of: id) == nil }
        }
    }

    func drainAllInFlight() {
        for state in groups {
            finishInFlight(state)
            state.cachedStep = nil
            state.lastPredicted.removeAll(keepingCapacity: true)
        }
    }

    func recordCarryoverWaste(module: Int, wastedSlots: Int) {
        guard wastedSlots > 0 else { return }
        stats.reqCarryoverWasted += layouts[module].expertBytes * Int64(wastedSlots)
    }

    func requests(module: Int, _ loads: [ExpertSlotTable.Load]) -> [ExpertReader.Request] {
        var batch: [ExpertReader.Request] = []
        stats.bytesRead += modules[module].appendRequests(for: loads, files: files, into: &batch)
        return batch
    }
}
