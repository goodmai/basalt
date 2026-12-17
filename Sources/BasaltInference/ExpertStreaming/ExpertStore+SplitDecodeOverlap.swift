import BasaltCore
import Foundation
import MLX

struct SplitDecodePlan {
    let cachedPos: [Int32]
    let missingPos: [Int32]
    let cachedExperts: [Int]
    let missingExperts: [Int]
    let combInv: [Int32]
    let kAxis: Int
}

private struct SplitCutRequest {
    let input: StreamedForwardInput
    let routedCount: Int
    let split: SplitDecodePlan
    let positions: [Int32]
    let slots: [UInt32]
    let experts: [Int]
    let arrays: ExpertArrays
}

extension ExpertStore {
    func ensureIOPool() -> PriorityExpertIOPool {
        if let existing = ioPool { return existing }
        let pool = PriorityExpertIOPool()
        ioPool = pool
        return pool
    }

    func canUseSplitDecodeOverlap(
        input: StreamedForwardInput,
        routed: [Int],
        ids: [Int]
    ) -> SplitDecodePlan? {
        let cap = modules[input.module].table.capacity
        guard input.allowsSplitDecode,
              packSource == nil,
              cap > 0,
              ids.count <= cap,
              !routed.isEmpty,
              routed.count == input.indices.size,
              input.indices.ndim >= 1,
              input.x.ndim == input.indices.ndim + 2,
              input.indices.ndim == 1 || input.indices.shape.dropLast().reduce(1, *) == 1,
              modules[input.module].arrays != nil
        else { return nil }
        let kAxis = input.indices.ndim - 1
        let xK = input.x.dim(kAxis)
        guard xK == 1 || xK == routed.count else { return nil }
        return buildSplitDecodePlan(module: input.module, routed: routed, kAxis: kAxis)
    }

    private func buildSplitDecodePlan(module: Int, routed: [Int], kAxis: Int) -> SplitDecodePlan? {
        var cachedPos: [Int32] = []
        var missingPos: [Int32] = []
        var cachedExperts: [Int] = []
        var missingExperts: [Int] = []
        let table = modules[module].table
        for (idx, expert) in routed.enumerated() {
            if table.slot(of: expert) != nil {
                cachedPos.append(Int32(idx))
                cachedExperts.append(expert)
            } else {
                missingPos.append(Int32(idx))
                missingExperts.append(expert)
            }
        }
        guard !cachedPos.isEmpty, !missingPos.isEmpty else { return nil }
        var combInv = [Int32](repeating: 0, count: routed.count)
        let cachedCount = cachedPos.count
        for (idx, pos) in cachedPos.enumerated() { combInv[Int(pos)] = Int32(idx) }
        for (idx, pos) in missingPos.enumerated() { combInv[Int(pos)] = Int32(cachedCount + idx) }
        return SplitDecodePlan(
            cachedPos: cachedPos,
            missingPos: missingPos,
            cachedExperts: cachedExperts,
            missingExperts: missingExperts,
            combInv: combInv,
            kAxis: kAxis
        )
    }

    private struct SplitWaitContext {
        let pool: PriorityExpertIOPool
        let state: LayerState
        let module: Int
        let loads: [ExpertSlotTable.Load]
        let submitted: (poolSlots: [Int], siblingRequests: [ExpertReader.Request])
        let mode: ExpertIOMode
    }

    func executeSplitDecodeOverlap(
        input: StreamedForwardInput,
        routed: [Int],
        ids: [Int],
        split: SplitDecodePlan,
        project: @escaping (StreamedProjectCall) -> MLXArray
    ) -> MLXArray? {
        let state = groups[groupIndex(module: input.module)]
        finishInFlight(state)
        guard let placement = modules[input.module].table.place(ids) else { return nil }
        let mode: ExpertIOMode = state.singleToken ? .decode : .prefill
        let siblingLoads = placeSiblingPrefetches(state: state, module: input.module, ids: ids, hasMisses: !placement.loads.isEmpty)
        let slotOfExpert = Dictionary(uniqueKeysWithValues: zip(ids, placement.slots))
        let cachedSlots = split.cachedExperts.map { UInt32(slotOfExpert[$0]!) }
        let missingSlots = split.missingExperts.map { UInt32(slotOfExpert[$0]!) }
        guard let arrays = slotArrays(module: input.module) else { return nil }
        synchronizeDirtySplitModules(module: input.module, entryLoads: placement.loads, siblingLoads: siblingLoads)
        let pool = ensureIOPool()
        let submitted = submitSplitAsyncReads(pool: pool, module: input.module, entryLoads: placement.loads, siblingLoads: siblingLoads, mode: mode)
        let outCached = dispatchSplitCut(
            SplitCutRequest(input: input, routedCount: routed.count, split: split, positions: split.cachedPos, slots: cachedSlots, experts: split.cachedExperts, arrays: arrays),
            project: project
        )
        asyncEval(outCached)
        awaitAndCompleteSplitReads(SplitWaitContext(pool: pool, state: state, module: input.module, loads: placement.loads, submitted: submitted, mode: mode))
        let refreshed = slotArrays(module: input.module) ?? arrays
        let outMissing = dispatchSplitCut(
            SplitCutRequest(input: input, routedCount: routed.count, split: split, positions: split.missingPos, slots: missingSlots, experts: split.missingExperts, arrays: refreshed),
            project: project
        )
        let merged = concatenated([outCached, outMissing], axis: split.kAxis).take(MLXArray(split.combInv), axis: split.kAxis)
        pendingSlotReads[input.module] = merged
        advanceLayerFenceHandshake(module: input.module, pinnedSlots: placement.slots)
        recordSplitStats(module: input.module, idsCount: ids.count, placement: placement, mode: mode)
        return merged
    }
}

extension ExpertStore {
    private func synchronizeDirtySplitModules(
        module: Int,
        entryLoads: [ExpertSlotTable.Load],
        siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])]
    ) {
        let allMissing = [(module: module, loads: entryLoads)] + siblingLoads
        let dirtyModules = allMissing.compactMap { $0.loads.isEmpty ? nil : $0.module }
        if !dirtyModules.isEmpty { synchronizeSlotWrites(modules: dirtyModules) }
    }
    private func placeSiblingPrefetches(
        state: LayerState,
        module: Int,
        ids: [Int],
        hasMisses: Bool
    ) -> [(module: Int, loads: [ExpertSlotTable.Load])] {
        guard module == state.entry || hasMisses else { return [] }
        var siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])] = []
        for sibling in state.modules where sibling != module {
            if let ahead = modules[sibling].table.place(ids, prefetch: true) {
                siblingLoads.append((sibling, ahead.loads))
                stats.evictions += ahead.evictions
                recordCarryoverWaste(module: sibling, wastedSlots: ahead.carryoverWasted)
            }
        }
        return siblingLoads
    }

    private func dispatchSplitCut(
        _ req: SplitCutRequest,
        project: (StreamedProjectCall) -> MLXArray
    ) -> MLXArray {
        var shape = req.input.indices.shape
        shape[req.split.kAxis] = req.slots.count
        let sliceX = req.input.x.dim(req.split.kAxis) == req.routedCount
        let slicedX = sliceX ? req.input.x.take(MLXArray(req.positions), axis: req.split.kAxis) : req.input.x
        let expertIdx = req.input.needsOriginalExpertIndices ? MLXArray(req.experts.map(UInt32.init), shape) : nil
        return project(StreamedProjectCall(
            x: slicedX,
            experts: req.arrays,
            slotIndices: MLXArray(req.slots, shape),
            expertIndices: expertIdx,
            sorted: false
        ))
    }

    private func awaitAndCompleteSplitReads(_ ctx: SplitWaitContext) {
        let waitStart = DispatchTime.now().uptimeNanoseconds
        if !ctx.submitted.poolSlots.isEmpty { ctx.pool.waitSync(slots: ctx.submitted.poolSlots) }
        let waitMs = Double(DispatchTime.now().uptimeNanoseconds - waitStart) / 1_000_000.0
        completeSplitAsyncReads(pool: ctx.pool, module: ctx.module, loads: ctx.loads, mode: ctx.mode, waitMs: waitMs)
        if !ctx.submitted.siblingRequests.isEmpty {
            let siblingBytes = Int64(ctx.submitted.siblingRequests.reduce(0) { $0 + $1.count })
            stats.reqBytesHidden += ByteCount(siblingBytes)
            if ctx.mode == .decode { stats.decodeSSDDeliveredBytes += ByteCount(siblingBytes) }
            ctx.state.inFlight = ExpertReader.InFlight(ctx.submitted.siblingRequests)
        }
    }

    private func recordSplitStats(
        module: Int,
        idsCount: Int,
        placement: ExpertSlotTable.Placement,
        mode: ExpertIOMode
    ) {
        stats.hits += idsCount - placement.misses
        stats.misses += placement.misses
        stats.evictions += placement.evictions
        stats.prefetchHits += placement.prefetchHits
        if mode == .decode {
            let expBytes = layouts[module].expertBytes.rawValue
            stats.recordDecodeDemand(demandedBytes: Int64(idsCount) * expBytes, demandMissBytes: Int64(placement.misses) * expBytes)
        }
        recordCarryoverWaste(module: module, wastedSlots: placement.carryoverWasted)
    }

    private func submitSplitAsyncReads(
        pool: PriorityExpertIOPool,
        module: Int,
        entryLoads: [ExpertSlotTable.Load],
        siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])],
        mode: ExpertIOMode
    ) -> (poolSlots: [Int], siblingRequests: [ExpertReader.Request]) {
        let filteredEntry = resolveLoadsThroughRAMTier(module: module, loads: entryLoads)
        var poolSlots: [Int] = []
        var exposedBytes: Int64 = 0
        for load in filteredEntry {
            gpuSlotMaps.reserveSlot(module: module, expert: load.expert, slot: load.slot)
            if module < fenceTrackers.count { fenceTrackers[module].setIOState(slot: load.slot, state: .queued) }
            if let expertGlobalScales = modules[module].expertGlobalScales, load.slot < modules[module].slotGlobalScales.count {
                modules[module].slotGlobalScales[load.slot] = expertGlobalScales[load.expert]
            }
            var slices: [PriorityIOReadSlice] = []
            for bufIdx in 0 ..< modules[module].buffers.count {
                let tensor = modules[module].buffers[bufIdx].tensor
                let loc = tensor.location(expert: load.expert)
                let dst = modules[module].buffers[bufIdx].destination(slot: load.slot)
                slices.append(PriorityIOReadSlice(descriptor: files[loc.file].fileDescriptor, offset: loc.offset, destination: dst, count: tensor.expertBytes))
                exposedBytes += Int64(tensor.expertBytes)
            }
            let poolKey = module * 1_000_000 + load.slot
            poolSlots.append(poolKey)
            pool.submit(PriorityIOSubmitRequest(slot: poolKey, layer: module, expert: load.expert, ranges: slices, urgent: true, mode: mode))
        }
        stats.reqBytesExposed += ByteCount(exposedBytes)
        let filteredSiblings = siblingLoads.compactMap { item -> (module: Int, loads: [ExpertSlotTable.Load])? in
            let remaining = resolveLoadsThroughRAMTier(module: item.module, loads: item.loads)
            return remaining.isEmpty ? nil : (item.module, remaining)
        }
        let siblingRequests = filteredSiblings.flatMap { requests(module: $0.module, $0.loads) }
        return (poolSlots, siblingRequests)
    }

    private func completeSplitAsyncReads(
        pool: PriorityExpertIOPool,
        module: Int,
        loads: [ExpertSlotTable.Load],
        mode: ExpertIOMode,
        waitMs: Double
    ) {
        let deliveries = pool.takeCompletedDeliveries()
        var deliveredTotal: Int64 = 0
        for delivery in deliveries {
            deliveredTotal += delivery.bytes
            gpuSlotMaps.publishSlot(module: delivery.layer, expert: delivery.expert)
        }
        for load in loads {
            gpuSlotMaps.publishSlot(module: module, expert: load.expert)
            if module < fenceTrackers.count { fenceTrackers[module].setIOState(slot: load.slot, state: .idle) }
        }
        if deliveredTotal > 0 { stats.recordIOCompletion(mode: mode, deliveredBytes: deliveredTotal) }
        if !loads.isEmpty { stats.recordWaitCut(mode: mode, waitMs: waitMs, hadDemandMiss: true) }
    }
}
