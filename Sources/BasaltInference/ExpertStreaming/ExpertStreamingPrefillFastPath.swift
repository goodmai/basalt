import BasaltCore
import Foundation
import MLX

struct ExpertStepMemo {
    let indices: MLXArray
    let routed: [Int]
    let ids: [Int]
    var lastMappedSlots: [UInt32]? = nil
    var lastSlotArray: MLXArray? = nil
}

struct SlotSortPlan {
    let mappedSlots: [UInt32]
    let hasOrigExperts: Bool
    let order: MLXArray
    let inv: MLXArray
    let sortedSlots: MLXArray
    let sortedOrig: MLXArray?
}

struct StreamedForwardInput {
    let module: Int
    let x: MLXArray
    let indices: MLXArray
    let sortedIndices: Bool
    let quantized: Bool
    let needsOriginalExpertIndices: Bool
    var allowsSplitDecode: Bool = true

    init(
        module: Int,
        x: MLXArray,
        indices: MLXArray,
        sortedIndices: Bool,
        quantized: Bool,
        needsOriginalExpertIndices: Bool = false
    ) {
        self.module = module
        self.x = x
        self.indices = indices
        self.sortedIndices = sortedIndices
        self.quantized = quantized
        self.needsOriginalExpertIndices = needsOriginalExpertIndices
    }

    func disablingSplitDecode() -> StreamedForwardInput {
        var copy = self
        copy.allowsSplitDecode = false
        return copy
    }
}

struct StreamedProjectCall {
    let x: MLXArray
    let experts: ExpertArrays
    let slotIndices: MLXArray
    let expertIndices: MLXArray?
    let sorted: Bool
}

private struct ExpertProjector {
    let run: (StreamedProjectCall) -> MLXArray
}

private struct SlotSortCall {
    let x: MLXArray
    let indicesShape: [Int]
    let arrays: ExpertArrays
    let mappedSlots: [UInt32]
    let origExperts: [UInt32]?
    let rawIndices: MLXArray?
    let sorted: Bool
    let projector: ExpertProjector
}

private struct OverflowBatch {
    let input: StreamedForwardInput
    let routed: [Int]
    let ids: [Int]
}

private struct OverflowDispatchSpec {
    let input: StreamedForwardInput
    let arrays: ExpertArrays
    let routed: [Int]
    let ids: [Int]
}

private struct OverflowPartition {
    let cachedPos: [Int]
    let cachedSlots: [UInt32]
    let cachedExperts: [UInt32]
    let missingPos: [Int]
    let missingExperts: [Int]
    let missingIdSet: Set<Int>

    func preservesKernel(for input: StreamedForwardInput, store: ExpertStore, capacity: Int) -> Bool {
        guard !cachedPos.isEmpty, !missingPos.isEmpty else { return false }
        let layout = store.layouts[input.module]
        guard input.quantized, layout.ggmlType == nil, input.x.dim(1) == 1,
              input.sortedIndices, usesSortedQMM(input.indices.size, experts: layout.numExperts) else {
            return true
        }
        if let macaq = layout.macaq {
            let shared = store.macaqShared[input.module]
            guard macaq.levels == nil, macaq.codebook == nil,
                  shared?.levels == nil, shared?.codebook == nil else { return true }
        }
        return usesSortedQMM(cachedPos.count, experts: capacity)
            && usesSortedQMM(missingPos.count, experts: missingIdSet.count)
    }

    private func usesSortedQMM(_ assignments: Int, experts: Int) -> Bool {
        assignments >= 16 && StreamedSwitchLinear.residentKernel(
            sorted: true, assignments: assignments, experts: experts, quantized: true
        )
    }
}

extension ExpertStore {
    func stepRouted(
        module: Int,
        x: MLXArray,
        indices: MLXArray,
        sortedIndices: Bool = false
    ) -> (routed: [Int], ids: [Int]) {
        let state = groups[groupIndex(module: module)]
        if module != state.entry {
            if let memo = state.cachedStep, memo.indices === indices {
                finishInFlightTimed(state)
                if module == state.exit { state.cachedStep = nil }
                return (memo.routed, memo.ids)
            }
            finishInFlightTimed(state)
            let routed = indices.asType(.int32).asArray(Int32.self).map(Int.init)
            let ids = Array(Set(routed)).sorted()
            return (routed, ids)
        }
        let routed = computeEntryStep(state: state, x: x, indices: indices, sortedIndices: sortedIndices)
        let ids = Array(Set(routed)).sorted()
        state.cachedStep = state.modules.count > 1 ? ExpertStepMemo(indices: indices, routed: routed, ids: ids) : nil
        return (routed, ids)
    }

    func forwardStreamed(
        _ input: StreamedForwardInput,
        project: @escaping (StreamedProjectCall) -> MLXArray
    ) -> MLXArray {
        let hostStart = DispatchTime.now().uptimeNanoseconds
        let projector = ExpertProjector(run: project)
        let layout = layouts[input.module]
        let (routed, ids) = stepRouted(
            module: input.module,
            x: input.x,
            indices: input.indices,
            sortedIndices: input.sortedIndices
        )
        let state = groups[groupIndex(module: input.module)]
        let mode: ExpertIOMode = state.singleToken ? .decode : .prefill
        defer {
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - hostStart) / 1_000_000.0
            stats.recordHostTime(mode: mode, hostMs: elapsedMs)
            if input.module == state.exit { state.cachedSort = nil }
        }
        if mode == .prefill && input.module == state.entry && input.module == groups[0].entry {
            stats.prefillChunks += 1
        }
        if layout.affineZeroPoint != nil {
            return forwardOffsetAffine(input, routed: routed, ids: ids, project: project)
        }
        if let split = canUseSplitDecodeOverlap(input: input, routed: routed, ids: ids),
           let splitOutput = executeSplitDecodeOverlap(input: input, routed: routed, ids: ids, split: split, project: project) {
            if state.inFlight != nil || input.module == state.exit { asyncEval(splitOutput) }
            return splitOutput
        }
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices,
            assignments: input.indices.size,
            experts: layout.numExperts,
            quantized: input.quantized
        )
        let output: MLXArray
        if let slots = slots(module: input.module, ids), let arrays = slotArrays(module: input.module) {
            let mapped = mapRouted(module: input.module, routed, ids: ids, slots: slots)
            let origExperts = (input.needsOriginalExpertIndices && sorted) ? routed.map(UInt32.init) : nil
            let rawIndices = (input.needsOriginalExpertIndices && !sorted) ? input.indices : nil
            output = dispatchWithOptionalSlotSort(SlotSortCall(
                x: input.x,
                indicesShape: input.indices.shape,
                arrays: arrays,
                mappedSlots: mapped,
                origExperts: origExperts,
                rawIndices: rawIndices,
                sorted: sorted,
                projector: projector
            ), state: state)
            pendingSlotReads[input.module] = output
            advanceLayerFenceHandshake(module: input.module, pinnedSlots: slots)
        } else {
            let batch = OverflowBatch(input: input, routed: routed, ids: ids)
            output = forwardOverflow(batch: batch, projector: projector)
        }
        if state.inFlight != nil || input.module == state.exit { asyncEval(output) }
        return output
    }

    func loadSlotDemand(
        state: LayerState,
        module: Int,
        entryLoads: [ExpertSlotTable.Load],
        siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])]
    ) {
        let mode: ExpertIOMode = state.singleToken ? .decode : .prefill
        let allLoads = [(module: module, loads: entryLoads)] + siblingLoads
        let dirty = allLoads.compactMap { $0.loads.isEmpty ? nil : $0.module }
        guard !dirty.isEmpty else { return }
        synchronizeSlotWrites(modules: dirty)
        let filteredEntry = resolveLoadsThroughRAMTier(module: module, loads: entryLoads)
        let filteredSiblings = siblingLoads.compactMap { item -> (module: Int, loads: [ExpertSlotTable.Load])? in
            let remaining = resolveLoadsThroughRAMTier(module: item.module, loads: item.loads)
            return remaining.isEmpty ? nil : (item.module, remaining)
        }
        let diskLoads = (filteredEntry.isEmpty ? [] : [(module: module, loads: filteredEntry)]) + filteredSiblings
        guard !diskLoads.isEmpty else { return }
        if loadDemandFromPack(group: state.group, loadsByModule: diskLoads) { return }
        let overlapSiblings = module == state.entry && !filteredSiblings.isEmpty
        if !overlapSiblings {
            let loadRequests = diskLoads.flatMap { requests(module: $0.module, $0.loads) }
            readAndRecordWait(loadRequests, mode: mode, hadDemandMiss: !filteredEntry.isEmpty)
            return
        }
        let entryRequests = filteredEntry.isEmpty ? [] : requests(module: module, filteredEntry)
        if !entryRequests.isEmpty {
            readAndRecordWait(entryRequests, mode: mode, hadDemandMiss: true)
        }
        let siblingRequests = filteredSiblings.flatMap { requests(module: $0.module, $0.loads) }
        if !siblingRequests.isEmpty {
            let hiddenBytes = siblingRequests.reduce(Int64(0)) { $0 + Int64($1.count) }
            stats.reqBytesHidden += ByteCount(hiddenBytes)
            if mode == .decode { stats.decodeSSDDeliveredBytes += ByteCount(hiddenBytes) }
            state.inFlight = ExpertReader.InFlight(siblingRequests)
        }
    }

    private func finishInFlightTimed(_ state: LayerState) {
        guard state.inFlight != nil || state.packFlight != nil else { return }
        let waitStart = DispatchTime.now().uptimeNanoseconds
        finishInFlight(state)
        let waitMs = Double(DispatchTime.now().uptimeNanoseconds - waitStart) / 1_000_000.0
        stats.recordWaitCut(mode: state.singleToken ? .decode : .prefill, waitMs: waitMs, hadDemandMiss: false)
    }

    private func readAndRecordWait(_ loadRequests: [ExpertReader.Request], mode: ExpertIOMode, hadDemandMiss: Bool) {
        guard !loadRequests.isEmpty else { return }
        let waitStart = DispatchTime.now().uptimeNanoseconds
        if loadRequests.count >= 24 {
            do {
                try ExpertReader.readBatchedDMA(loadRequests)
            } catch {
                ExpertReader.read(loadRequests)
            }
        } else {
            ExpertReader.read(loadRequests)
        }
        let waitMs = Double(DispatchTime.now().uptimeNanoseconds - waitStart) / 1_000_000.0
        let readBytes = loadRequests.reduce(Int64(0)) { $0 + Int64($1.count) }
        stats.reqBytesExposed += ByteCount(readBytes)
        if mode == .decode { stats.decodeSSDDeliveredBytes += ByteCount(readBytes) }
        stats.recordWaitCut(mode: mode, waitMs: waitMs, hadDemandMiss: hadDemandMiss)
    }
}

extension ExpertStore {
    func shouldRunNextLayerPrediction(next: LayerState) -> Bool {
        let table = modules[next.entry].table
        let numExperts = layouts[next.entry].numExperts
        if table.capacity >= numExperts && table.residentCount >= numExperts {
            return false
        }
        if next.router?.expectsHyperInput == true && table.capacity * 2 >= numExperts {
            return false
        }
        if !next.gate.scores.isEmpty && next.gate.budget == 0 {
            if next.prefetchProbeCountdown > 0 {
                next.prefetchProbeCountdown -= 1
                return false
            }
            next.prefetchProbeCountdown = 63
        } else {
            next.prefetchProbeCountdown = 0
        }
        return true
    }
}

private extension ExpertStore {
    func forwardOverflow(batch: OverflowBatch, projector: ExpertProjector) -> MLXArray {
        let input = batch.input
        let cap = modules[input.module].table.capacity
        guard cap > 0, input.x.ndim == 3, input.indices.ndim == 1, input.x.dim(0) == batch.routed.count,
              !batch.routed.isEmpty, let arrays = slotArrays(module: input.module) else {
            return dispatchFullOverflowRead(batch: batch, projector: projector)
        }
        let split = partitionOverflow(module: input.module, routed: batch.routed)
        guard split.preservesKernel(for: input, store: self, capacity: cap) else {
            return dispatchFullOverflowRead(batch: batch, projector: projector)
        }
        let spec = OverflowDispatchSpec(input: input, arrays: arrays, routed: batch.routed, ids: batch.ids)
        return runSplitOverflow(spec: spec, split: split, projector: projector)
    }

    func dispatchFullOverflowRead(batch: OverflowBatch, projector: ExpertProjector) -> MLXArray {
        let input = batch.input
        let mapped = mapRouted(module: input.module, batch.routed, ids: batch.ids, slots: nil)
        let readArrays = read(module: input.module, batch.ids)
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices,
            assignments: batch.routed.count,
            experts: layouts[input.module].numExperts,
            quantized: input.quantized
        )
        let origExperts = (input.needsOriginalExpertIndices && sorted) ? batch.routed.map(UInt32.init) : nil
        let rawIndices = (input.needsOriginalExpertIndices && !sorted) ? input.indices : nil
        return dispatchWithOptionalSlotSort(SlotSortCall(
            x: input.x,
            indicesShape: input.indices.shape,
            arrays: readArrays,
            mappedSlots: mapped,
            origExperts: origExperts,
            rawIndices: rawIndices,
            sorted: sorted,
            projector: projector
        ))
    }

    func runSplitOverflow(
        spec: OverflowDispatchSpec,
        split: OverflowPartition,
        projector: ExpertProjector
    ) -> MLXArray {
        let module = spec.input.module
        let cachedArrayIdx = MLXArray(split.cachedPos.map(Int32.init))
        let useSorted = StreamedSwitchLinear.residentKernel(
            sorted: spec.input.sortedIndices,
            assignments: spec.routed.count,
            experts: layouts[module].numExperts,
            quantized: spec.input.quantized
        )
        let outCached = dispatchWithOptionalSlotSort(SlotSortCall(
            x: spec.input.x[cachedArrayIdx],
            indicesShape: [split.cachedPos.count],
            arrays: spec.arrays,
            mappedSlots: split.cachedSlots,
            origExperts: spec.input.needsOriginalExpertIndices ? split.cachedExperts : nil,
            rawIndices: nil,
            sorted: useSorted && split.cachedPos.count / max(1, modules[module].table.capacity) >= 2,
            projector: projector
        ))
        pendingSlotReads[module] = outCached
        asyncEval(outCached)
        let missingIds = split.missingIdSet.sorted()
        var rankOf: [Int: UInt32] = Dictionary(minimumCapacity: missingIds.count)
        for (rank, id) in missingIds.enumerated() { rankOf[id] = UInt32(rank) }
        let missingMapped = split.missingExperts.map { rankOf[$0]! }
        let missingArrayIdx = MLXArray(split.missingPos.map(Int32.init))
        let missingArrays = read(module: module, missingIds)
        let outMissing = dispatchWithOptionalSlotSort(SlotSortCall(
            x: spec.input.x[missingArrayIdx],
            indicesShape: [split.missingPos.count],
            arrays: missingArrays,
            mappedSlots: missingMapped,
            origExperts: spec.input.needsOriginalExpertIndices ? split.missingExperts.map(UInt32.init) : nil,
            rawIndices: nil,
            sorted: useSorted && split.missingPos.count / max(1, missingIds.count) >= 2,
            projector: projector
        ))
        var combInv = [Int32](repeating: 0, count: spec.routed.count)
        let cachedCount = split.cachedPos.count
        for (idx, pos) in split.cachedPos.enumerated() { combInv[pos] = Int32(idx) }
        for (idx, pos) in split.missingPos.enumerated() { combInv[pos] = Int32(cachedCount + idx) }
        return concatenated([outCached, outMissing], axis: 0)[MLXArray(combInv)]
    }
}

private extension ExpertStore {
    func dispatchWithOptionalSlotSort(_ call: SlotSortCall, state: LayerState? = nil) -> MLXArray {
        let slots = call.mappedSlots
        let orig = call.origExperts
        if !call.sorted || zip(slots, slots.dropFirst()).allSatisfy(<=) {
            let slotArray = reusableSlotArray(slots: slots, shape: call.indicesShape, state: state)
            return call.projector.run(StreamedProjectCall(
                x: call.x,
                experts: call.arrays,
                slotIndices: slotArray,
                expertIndices: call.rawIndices ?? orig.map { MLXArray($0, call.indicesShape) },
                sorted: call.sorted
            ))
        }
        guard call.x.ndim == 3, call.indicesShape.count == 1, call.x.dim(0) == slots.count else {
            return call.projector.run(StreamedProjectCall(
                x: call.x,
                experts: call.arrays,
                slotIndices: MLXArray(slots, call.indicesShape),
                expertIndices: call.rawIndices ?? orig.map { MLXArray($0, call.indicesShape) },
                sorted: false
            ))
        }
        let plan = resolveSlotSortPlan(slots: slots, orig: orig, state: state)
        let outSorted = call.projector.run(StreamedProjectCall(
            x: call.x[plan.order],
            experts: call.arrays,
            slotIndices: plan.sortedSlots,
            expertIndices: plan.sortedOrig,
            sorted: true
        ))
        return outSorted[plan.inv]
    }

    private func reusableSlotArray(slots: [UInt32], shape: [Int], state: LayerState?) -> MLXArray {
        if let memo = state?.cachedStep,
           let cachedSlots = memo.lastMappedSlots,
           let cachedArray = memo.lastSlotArray,
           cachedSlots == slots,
           cachedArray.shape == shape
        {
            return cachedArray
        }
        let created = MLXArray(slots, shape)
        if state?.cachedStep != nil {
            state?.cachedStep?.lastMappedSlots = slots
            state?.cachedStep?.lastSlotArray = created
        }
        return created
    }

    private func resolveSlotSortPlan(slots: [UInt32], orig: [UInt32]?, state: LayerState?) -> SlotSortPlan {
        let hasOrig = orig != nil
        if let cached = state?.cachedSort, cached.hasOrigExperts == hasOrig, cached.mappedSlots == slots {
            return cached
        }
        let count = slots.count
        var order = Array(0 ..< count)
        order.sort { slots[$0] < slots[$1] }
        var inv = [Int32](repeating: 0, count: count)
        var sortedSlots: [UInt32] = []
        sortedSlots.reserveCapacity(count)
        var sortedOrig: [UInt32]? = hasOrig ? [] : nil
        sortedOrig?.reserveCapacity(count)
        for (idx, pos) in order.enumerated() {
            inv[pos] = Int32(idx)
            sortedSlots.append(slots[pos])
            if let orig { sortedOrig?.append(orig[pos]) }
        }
        let plan = SlotSortPlan(
            mappedSlots: slots,
            hasOrigExperts: hasOrig,
            order: MLXArray(order.map(Int32.init)),
            inv: MLXArray(inv),
            sortedSlots: MLXArray(sortedSlots, [count]),
            sortedOrig: sortedOrig.map { MLXArray($0, [count]) }
        )
        state?.cachedSort = plan
        return plan
    }

    func partitionOverflow(module: Int, routed: [Int]) -> OverflowPartition {
        var cachedPos: [Int] = []
        var cachedSlots: [UInt32] = []
        var cachedExperts: [UInt32] = []
        var cachedIds: Set<Int> = []
        var missingPos: [Int] = []
        var missingExperts: [Int] = []
        var missingIds: Set<Int> = []
        cachedPos.reserveCapacity(routed.count)
        cachedSlots.reserveCapacity(routed.count)
        cachedExperts.reserveCapacity(routed.count)
        for (pos, expert) in routed.enumerated() {
            if let slot = modules[module].table.slot(of: expert) {
                cachedPos.append(pos)
                cachedSlots.append(UInt32(slot))
                cachedExperts.append(UInt32(expert))
                cachedIds.insert(expert)
            } else {
                missingPos.append(pos)
                missingExperts.append(expert)
                missingIds.insert(expert)
            }
        }
        if !cachedIds.isEmpty, let placed = modules[module].table.place(Array(cachedIds)) {
            stats.hits += cachedIds.count - placed.misses
        }
        return OverflowPartition(
            cachedPos: cachedPos,
            cachedSlots: cachedSlots,
            cachedExperts: cachedExperts,
            missingPos: missingPos,
            missingExperts: missingExperts,
            missingIdSet: missingIds
        )
    }
}
