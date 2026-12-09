import BasaltCore
import Foundation
import MLX

struct ExpertStepMemo {
    let indicesID: ObjectIdentifier
    let routed: [Int]
    let ids: [Int]
}

struct StreamedForwardInput {
    let module: Int
    let x: MLXArray
    let indices: MLXArray
    let sortedIndices: Bool
    let quantized: Bool
}

private struct ExpertProjector {
    let run: (MLXArray, ExpertArrays, MLXArray, Bool) -> MLXArray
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
    let missingPos: [Int]
    let missingExperts: [Int]
    let missingIdSet: Set<Int>
}

extension ExpertStore {
    func stepRouted(
        module: Int,
        x: MLXArray,
        indices: MLXArray,
        sortedIndices: Bool = false
    ) -> (routed: [Int], ids: [Int]) {
        let state = groups[groupIndex(module: module)]
        let idxID = ObjectIdentifier(indices)
        if module != state.entry {
            if let memo = state.cachedStep, memo.indicesID == idxID {
                finishInFlight(state)
                if module == state.exit { state.cachedStep = nil }
                return (memo.routed, memo.ids)
            }
            finishInFlight(state)
            let routed = indices.asType(.int32).asArray(Int32.self).map(Int.init)
            let ids = Array(Set(routed)).sorted()
            return (routed, ids)
        }
        let routed = computeEntryStep(state: state, x: x, indices: indices, sortedIndices: sortedIndices)
        let ids = Array(Set(routed)).sorted()
        state.cachedStep = state.modules.count > 1 ? ExpertStepMemo(indicesID: idxID, routed: routed, ids: ids) : nil
        return (routed, ids)
    }

    func forwardStreamed(
        _ input: StreamedForwardInput,
        project: @escaping (MLXArray, ExpertArrays, MLXArray, Bool) -> MLXArray
    ) -> MLXArray {
        let projector = ExpertProjector(run: project)
        let layout = layouts[input.module]
        let (routed, ids) = stepRouted(
            module: input.module,
            x: input.x,
            indices: input.indices,
            sortedIndices: input.sortedIndices
        )
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices,
            assignments: input.indices.size,
            experts: layout.numExperts,
            quantized: input.quantized
        )
        let output: MLXArray
        if let slots = slots(module: input.module, ids), let arrays = slotArrays(module: input.module) {
            let mapped = mapRouted(module: input.module, routed, ids: ids, slots: slots)
            output = dispatchWithOptionalSlotSort(
                x: input.x,
                indicesShape: input.indices.shape,
                arrays: arrays,
                mappedSlots: mapped,
                sorted: sorted,
                projector: projector
            )
        } else {
            let batch = OverflowBatch(input: input, routed: routed, ids: ids)
            output = forwardOverflow(batch: batch, projector: projector)
        }
        if isSingleTokenExit(module: input.module) { asyncEval(output) }
        return output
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
        guard !split.cachedPos.isEmpty && !split.missingPos.isEmpty else {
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
        return dispatchWithOptionalSlotSort(
            x: input.x,
            indicesShape: input.indices.shape,
            arrays: readArrays,
            mappedSlots: mapped,
            sorted: sorted,
            projector: projector
        )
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
        let outCached = dispatchWithOptionalSlotSort(
            x: spec.input.x[cachedArrayIdx],
            indicesShape: [split.cachedPos.count],
            arrays: spec.arrays,
            mappedSlots: split.cachedSlots,
            sorted: useSorted && split.cachedPos.count / max(1, modules[module].table.capacity) >= 2,
            projector: projector
        )
        let missingIds = split.missingIdSet.sorted()
        var rankOf: [Int: UInt32] = Dictionary(minimumCapacity: missingIds.count)
        for (rank, id) in missingIds.enumerated() { rankOf[id] = UInt32(rank) }
        let missingMapped = split.missingExperts.map { rankOf[$0]! }
        let missingArrayIdx = MLXArray(split.missingPos.map(Int32.init))
        let missingArrays = read(module: module, missingIds)
        let outMissing = dispatchWithOptionalSlotSort(
            x: spec.input.x[missingArrayIdx],
            indicesShape: [split.missingPos.count],
            arrays: missingArrays,
            mappedSlots: missingMapped,
            sorted: useSorted && split.missingPos.count / max(1, missingIds.count) >= 2,
            projector: projector
        )
        var combInv = [Int32](repeating: 0, count: spec.routed.count)
        let cachedCount = split.cachedPos.count
        for (idx, pos) in split.cachedPos.enumerated() { combInv[pos] = Int32(idx) }
        for (idx, pos) in split.missingPos.enumerated() { combInv[pos] = Int32(cachedCount + idx) }
        return concatenated([outCached, outMissing], axis: 0)[MLXArray(combInv)]
    }

    func dispatchWithOptionalSlotSort(
        x: MLXArray,
        indicesShape: [Int],
        arrays: ExpertArrays,
        mappedSlots: [UInt32],
        sorted: Bool,
        projector: ExpertProjector
    ) -> MLXArray {
        if !sorted || zip(mappedSlots, mappedSlots.dropFirst()).allSatisfy(<=) {
            return projector.run(x, arrays, MLXArray(mappedSlots, indicesShape), sorted)
        }
        guard x.ndim == 3, indicesShape.count == 1, x.dim(0) == mappedSlots.count else {
            return projector.run(x, arrays, MLXArray(mappedSlots, indicesShape), false)
        }
        let count = mappedSlots.count
        var order = Array(0 ..< count)
        order.sort { mappedSlots[$0] < mappedSlots[$1] }
        var inv = [Int32](repeating: 0, count: count)
        var sortedSlots = [UInt32]()
        sortedSlots.reserveCapacity(count)
        for (idx, pos) in order.enumerated() {
            inv[pos] = Int32(idx)
            sortedSlots.append(mappedSlots[pos])
        }
        let xSorted = x[MLXArray(order.map(Int32.init))]
        let outSorted = projector.run(xSorted, arrays, MLXArray(sortedSlots, [count]), true)
        return outSorted[MLXArray(inv)]
    }

    func partitionOverflow(module: Int, routed: [Int]) -> OverflowPartition {
        var cachedPos: [Int] = []
        var cachedSlots: [UInt32] = []
        var cachedIds: Set<Int> = []
        var missingPos: [Int] = []
        var missingExperts: [Int] = []
        var missingIds: Set<Int> = []
        cachedPos.reserveCapacity(routed.count)
        cachedSlots.reserveCapacity(routed.count)
        for (pos, expert) in routed.enumerated() {
            if let slot = modules[module].table.slot(of: expert) {
                cachedPos.append(pos)
                cachedSlots.append(UInt32(slot))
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
            missingPos: missingPos,
            missingExperts: missingExperts,
            missingIdSet: missingIds
        )
    }
}
