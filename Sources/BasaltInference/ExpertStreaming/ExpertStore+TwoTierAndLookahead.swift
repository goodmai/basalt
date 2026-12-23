import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

struct ModuleRAMTier: ~Copyable {
    var table: ExpertSlotTable
    var buffers: UniqueArray<RAMSlabBuffer>
    var gpuResidents: [Int?]

    init(layout: ExpertLayout, gpuSlots: Int, ramSlots: Int, buffers moduleBuffers: borrowing UniqueArray<SlotBuffer>, policy: ExpertEvictionPolicy) {
        let clampedRAM = layout.numExperts > gpuSlots ? min(layout.numExperts, max(0, ramSlots)) : 0
        self.table = ExpertSlotTable(slots: clampedRAM, evictionPolicy: policy)
        self.gpuResidents = [Int?](repeating: nil, count: max(0, gpuSlots))
        var built = UniqueArray<RAMSlabBuffer>()
        if clampedRAM > 0 {
            built.reserveCapacity(moduleBuffers.count)
            for index in 0 ..< moduleBuffers.count {
                built.append(RAMSlabBuffer(slots: clampedRAM, stride: moduleBuffers[index].tensor.expertBytes))
            }
        }
        self.buffers = built
    }

    var byteCount: Int {
        var total = 0
        for index in 0 ..< buffers.count { total += buffers[index].byteCount }
        return total
    }
}

extension ExpertStore {
    var allocatedRAMTierBytes: ByteCount {
        var total: Int64 = 0
        for index in 0 ..< ramTiers.count { total += Int64(ramTiers[index].byteCount) }
        return ByteCount(total)
    }

    func configureRAMTier(_ bytes: ByteCount) {
        ramTierBytes = max(.zero, bytes)
        rebuildRAMTiers()
    }

    func rebuildRAMTiers() {
        guard ramTierBytes > .zero else {
            ramTiers = UniqueArray()
            return
        }
        let perExpert = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
        let maxExperts = layouts.map(\.numExperts).max() ?? 0
        let ramSlots = perExpert > .zero ? min(maxExperts, Int(ramTierBytes.rawValue / perExpert.rawValue)) : 0
        var built = UniqueArray<ModuleRAMTier>()
        built.reserveCapacity(layouts.count)
        for index in 0 ..< layouts.count {
            built.append(ModuleRAMTier(
                layout: layouts[index],
                gpuSlots: modules[index].table.capacity,
                ramSlots: ramSlots,
                buffers: modules[index].buffers,
                policy: evictionPolicy
            ))
        }
        ramTiers = built
    }

    func resolveLoadsThroughRAMTier(module: Int, loads: [ExpertSlotTable.Load]) -> [ExpertSlotTable.Load] {
        guard !loads.isEmpty, ramTiers.count == layouts.count, ramTiers[module].table.capacity > 0 else {
            return loads
        }
        synchronizeSlotWrites(modules: [module])
        var diskLoads: [ExpertSlotTable.Load] = []
        diskLoads.reserveCapacity(loads.count)
        for load in loads {
            if handleSingleLoadInRAM(module: module, load: load) {
                diskLoads.append(load)
            }
        }
        return diskLoads
    }

    private func handleSingleLoadInRAM(module: Int, load: ExpertSlotTable.Load) -> Bool {
        let gpuSlot = load.slot
        guard gpuSlot >= 0, gpuSlot < ramTiers[module].gpuResidents.count else { return true }
        let incoming = load.expert
        let evicted = ramTiers[module].gpuResidents[gpuSlot]
        if let ramSlot = ramTiers[module].table.slot(of: incoming) {
            promoteFromRAM(module: module, incoming: incoming, ramSlot: ramSlot, gpuSlot: gpuSlot, evicted: evicted)
            ramTiers[module].gpuResidents[gpuSlot] = incoming
            return false
        }
        if let evicted, evicted != incoming, ramTiers[module].table.slot(of: evicted) == nil {
            demoteToRAM(module: module, expert: evicted, gpuSlot: gpuSlot)
        }
        ramTiers[module].gpuResidents[gpuSlot] = incoming
        return true
    }

    private func promoteFromRAM(module: Int, incoming: Int, ramSlot: Int, gpuSlot: Int, evicted: Int?) {
        stats.ramHits += 1
        stats.ramPromotions += 1
        _ = ramTiers[module].table.remove(incoming)
        guard let evicted, evicted != incoming, ramTiers[module].table.slot(of: evicted) == nil else {
            if !rotateRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot) {
                copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
            }
            return
        }
        guard let demoteSlot = ramTiers[module].table.place([evicted])?.loads.first?.slot else {
            if !rotateRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot) {
                copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
            }
            return
        }
        stats.ramDemotions += 1
        if rotateExchangeBetweenTiers(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot, demoteSlot: demoteSlot) {
            return
        }
        if demoteSlot == ramSlot {
            swapGPUAndRAM(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot)
        } else {
            copyGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot)
            copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
        }
    }

    private func demoteToRAM(module: Int, expert: Int, gpuSlot: Int) {
        guard let demoteSlot = ramTiers[module].table.place([expert])?.loads.first?.slot else { return }
        if !rotateGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot) {
            copyGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot)
        }
        stats.ramDemotions += 1
    }

    private func copyGPUToRAM(module: Int, gpuSlot: Int, ramSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            memcpy(ramTiers[module].buffers[index].address(slot: ramSlot), modules[module].buffers[index].destination(slot: gpuSlot), bytes)
        }
    }

    private func copyRAMToGPU(module: Int, ramSlot: Int, gpuSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            memcpy(modules[module].buffers[index].destination(slot: gpuSlot), ramTiers[module].buffers[index].address(slot: ramSlot), bytes)
        }
    }

    private func swapGPUAndRAM(module: Int, gpuSlot: Int, ramSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            Self.swapMemory(modules[module].buffers[index].destination(slot: gpuSlot), ramTiers[module].buffers[index].address(slot: ramSlot), count: bytes)
        }
    }

    private static func swapMemory(_ lhs: UnsafeMutableRawPointer, _ rhs: UnsafeMutableRawPointer, count: Int) {
        withUnsafeTemporaryAllocation(byteCount: min(4096, count), alignment: 16) { temp in
            guard let tmp = temp.baseAddress else { return }
            var offset = 0
            while offset < count {
                let chunk = min(4096, count - offset)
                memcpy(tmp, lhs + offset, chunk)
                memcpy(lhs + offset, rhs + offset, chunk)
                memcpy(rhs + offset, tmp, chunk)
                offset += chunk
            }
        }
    }
}

extension ExpertStore {
    func lookaheadHiddens(for x: MLXArray) -> (hyper: MLXArray, standard: MLXArray, requiresHyperRouter: Bool)? {
        let width = x.dim(-1)
        guard x.size > 0, width > 0 else { return nil }
        if x.size == width {
            let flat = x.reshaped(1, width)
            return (flat, flat, false)
        }
        guard x.ndim >= 2, x.shape.dropLast(2).reduce(1, *) == 1, x.dim(-2) > 1 else {
            return nil
        }
        let hyper = x.reshaped(1, x.size)
        let standard = x.mean(axis: -2).reshaped(1, width)
        return (hyper, standard, true)
    }

    func lookaheadPredictions(from state: LayerState, x: MLXArray, topK: Int) -> [(group: Int, indices: MLXArray)] {
        guard nextLayerPrefetch || routingSteering.prefetchSteeredRouting,
              topK > 0,
              let hiddens = lookaheadHiddens(for: x)
        else { return [] }
        let depth = max(1, min(4, routingSteering.prefetchDepth))
        let unnormedHidden = state.normWeight.map { LayerRouter.unnormForLookahead(hiddens.standard, weight: $0) } ?? hiddens.standard
        var predictions: [(group: Int, indices: MLXArray)] = []
        predictions.reserveCapacity(depth)
        for offset in 1 ... depth {
            let nextGroup = state.group + offset
            guard nextGroup < groups.count else { break }
            let next = groups[nextGroup]
            guard next.layer > state.layer else { break }
            guard next.inFlight == nil, next.packFlight == nil,
                  next.speculativeCooldown == 0,
                  let router = next.router,
                  !hiddens.requiresHyperRouter || router.expectsHyperInput,
                  modules[next.entry].table.capacity >= topK * 2,
                  shouldRunNextLayerPrediction(next: next)
            else {
                continue
            }
            let inputHidden = router.expectsHyperInput ? hiddens.hyper : unnormedHidden
            guard let scores = router.scores(inputHidden) else { continue }
            let count = min(topK, scores.dim(-1))
            guard count > 0 else { continue }
            let idx = FusedMoERouterKernel.supports(scores, k: count)
                ? FusedMoERouterKernel.route(scores, k: count).indices
                : MLX.argSort(-scores, axis: -1)[0..., ..<count].asType(.int32)
            predictions.append((group: nextGroup, indices: idx))
        }
        return predictions
    }

    func evaluateIndicesWithLookahead(
        group: Int,
        x: MLXArray,
        indices: MLXArray
    ) -> (routed: [Int], predictions: [(group: Int, indices: MLXArray)]) {
        let predictions = lookaheadPredictions(from: groups[group], x: x, topK: indices.dim(-1))
        if !predictions.isEmpty {
            eval([indices] + predictions.map(\.indices))
        } else {
            eval(indices)
        }
        return (indices.asType(.int32).asArray(Int32.self).map(Int.init), predictions)
    }

    func scheduleLookaheadPrefetches(_ predictions: [(group: Int, indices: MLXArray)]) {
        for prediction in predictions where prediction.group >= 0 && prediction.group < groups.count {
            let predicted = prediction.indices.asArray(Int32.self).map(Int.init)
            guard !predicted.isEmpty else { continue }
            startPrefetch(group: prediction.group, predicted: predicted)
        }
    }
}
