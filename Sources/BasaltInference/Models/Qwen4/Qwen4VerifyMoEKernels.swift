import Foundation
import MLX
import MLXNN
import Synchronization

package struct Qwen4VerifyExpertSlots {
    package let up, gate, down: Int
}

package struct Qwen4VerifyExpertGroupPlan {
    package static let maxGPUPairs = 256
    package let uniqueCount, pairCount: Int
    package let pairTok, pairExp, pairOut, upGateMeta, downMeta: MLXArray
    package let stats: MLXArray?

    package static func build(
        routed: [Int], topK: Int, numExperts: Int = 256, slots: (Int) -> Qwen4VerifyExpertSlots?
    ) -> Qwen4VerifyExpertGroupPlan? {
        guard !routed.isEmpty, topK > 0 else { return nil }
        return buildSubset(routed: routed, pairIndices: Array(0 ..< routed.count), topK: topK, numExperts: numExperts, slots: slots)
    }

    package static func buildSubset(
        routed: [Int], pairIndices: [Int], topK: Int, numExperts: Int = 256, slots: (Int) -> Qwen4VerifyExpertSlots?
    ) -> Qwen4VerifyExpertGroupPlan? {
        let pairCount = pairIndices.count
        guard pairCount > 0, topK > 0 else { return nil }
        let maxExp = max(numExperts, (pairIndices.map { routed[$0] }.max() ?? 0) + 1)
        var counts = [Int](repeating: 0, count: maxExp)
        var uniqueExperts: [Int] = []
        uniqueExperts.reserveCapacity(min(pairCount, 64))
        for pIdx in pairIndices {
            let e = routed[pIdx]
            if counts[e] == 0 { uniqueExperts.append(e) }
            counts[e] += 1
        }
        guard let packed = packMeta(uniqueExperts: uniqueExperts, counts: counts, maxExp: maxExp, slots: slots) else { return nil }
        let paddedP = max(8, pairCount)
        var (pairTok, pairExp, pairOut) = ([Int32](repeating: 0, count: paddedP), [Int32](repeating: 0, count: paddedP), [Int32](repeating: 0, count: paddedP))
        var offsets = packed.offsets
        for (localIdx, pIdx) in pairIndices.enumerated() {
            let expId = routed[pIdx]
            let pos = offsets[expId]
            offsets[expId] = pos + 1
            (pairTok[pos], pairExp[pos], pairOut[pos]) = (Int32(pIdx / topK), Int32(expId), Int32(localIdx))
        }
        return Qwen4VerifyExpertGroupPlan(
            uniqueCount: uniqueExperts.count, pairCount: pairCount,
            pairTok: MLXArray(pairTok, [paddedP]), pairExp: MLXArray(pairExp, [paddedP]), pairOut: MLXArray(pairOut, [paddedP]),
            upGateMeta: packed.upGateMeta, downMeta: packed.downMeta, stats: nil
        )
    }

    private struct GPUPlanSlotMaps {
        let up, gate, down: MLXArray
    }

    package static func buildOnGPU(
        indices: MLXArray, topK: Int, upSlotMap: MLXArray, gateSlotMap: MLXArray, downSlotMap: MLXArray
    ) -> Qwen4VerifyExpertGroupPlan? {
        guard Device.defaultDevice() == .gpu,
              upSlotMap.ndim == 1, gateSlotMap.ndim == 1, downSlotMap.ndim == 1,
              upSlotMap.dim(0) > 0, upSlotMap.dim(0) == gateSlotMap.dim(0), upSlotMap.dim(0) == downSlotMap.dim(0)
        else {
            Qwen4VerifyMoEKernels.recordFallback(Device.defaultDevice() == .gpu ? "invalid_gpu_plan_maps" : "cpu_device")
            return nil
        }
        let maps = GPUPlanSlotMaps(up: upSlotMap, gate: gateSlotMap, down: downSlotMap)
        return dispatchGPUPlan(indices: indices, topK: topK, numExperts: upSlotMap.dim(0), maps: maps, identitySlots: false)
    }

    package static func buildIdentityOnGPU(indices: MLXArray, topK: Int, numExperts: Int) -> Qwen4VerifyExpertGroupPlan? {
        guard Device.defaultDevice() == .gpu, numExperts > 0 else {
            Qwen4VerifyMoEKernels.recordFallback(Device.defaultDevice() == .gpu ? "invalid_identity_plan" : "cpu_device")
            return nil
        }
        let dummy = MLXArray.zeros([8], dtype: .int32)
        return dispatchGPUPlan(indices: indices, topK: topK, numExperts: numExperts, maps: GPUPlanSlotMaps(up: dummy, gate: dummy, down: dummy), identitySlots: true)
    }

    private static func dispatchGPUPlan(
        indices: MLXArray, topK: Int, numExperts: Int, maps: GPUPlanSlotMaps, identitySlots: Bool
    ) -> Qwen4VerifyExpertGroupPlan? {
        let pairCount = indices.size
        guard pairCount > 0, pairCount <= maxGPUPairs, topK > 0, pairCount.isMultiple(of: topK), numExperts > 0 else {
            Qwen4VerifyMoEKernels.recordFallback("gpu_plan_pair_bounds")
            return nil
        }
        let maxUnique = min(pairCount, numExperts + 1)
        let (paddedP, paddedMeta) = (max(8, pairCount), max(8, maxUnique * 4))
        let flatIdx = contiguous((indices.dtype == .int32 ? indices : indices.asType(.int32)).reshaped(pairCount))
        let upM = contiguous(maps.up.dtype == .int32 ? maps.up : maps.up.asType(.int32))
        let gateM = contiguous(maps.gate.dtype == .int32 ? maps.gate : maps.gate.asType(.int32))
        let downM = contiguous(maps.down.dtype == .int32 ? maps.down : maps.down.asType(.int32))
        let params = MLXArray([UInt32(pairCount), UInt32(topK), UInt32(maxUnique), UInt32(numExperts), UInt32(paddedP), UInt32(paddedMeta), 0, 0])
        let outs = qwen4VerifyBuildGroupPlanKernel(
            [flatIdx, upM, gateM, downM, params], template: [("IDENTITY_SLOTS", identitySlots ? 1 : 0)],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[paddedP], [paddedP], [paddedP], [paddedMeta], [paddedMeta], [8]],
            outputDTypes: [.int32, .int32, .int32, .int32, .int32, .int32]
        )
        Qwen4VerifyMoEKernels.recordGPUPlanHit()
        return Qwen4VerifyExpertGroupPlan(
            uniqueCount: maxUnique, pairCount: pairCount,
            pairTok: outs[0], pairExp: outs[1], pairOut: outs[2], upGateMeta: outs[3], downMeta: outs[4], stats: outs[5]
        )
    }

    private static func packMeta(
        uniqueExperts: [Int], counts: [Int], maxExp: Int, slots: (Int) -> Qwen4VerifyExpertSlots?
    ) -> (upGateMeta: MLXArray, downMeta: MLXArray, offsets: [Int])? {
        let paddedMeta = max(8, uniqueExperts.count * 4)
        var (upGateMeta, downMeta, offsets) = ([Int32](repeating: 0, count: paddedMeta), [Int32](repeating: 0, count: paddedMeta), [Int](repeating: 0, count: maxExp))
        var cursor = 0
        for (u, expId) in uniqueExperts.enumerated() {
            guard let s = slots(expId) else { return nil }
            let (cnt, base) = (counts[expId], u * 4)
            (upGateMeta[base], upGateMeta[base + 1], upGateMeta[base + 2], upGateMeta[base + 3]) = (Int32(s.up), Int32(s.gate), Int32(cursor), Int32(cnt))
            (downMeta[base], downMeta[base + 1], downMeta[base + 2], downMeta[base + 3]) = (Int32(s.down), Int32(expId), Int32(cursor), Int32(cnt))
            offsets[expId] = cursor
            cursor += cnt
        }
        return (MLXArray(upGateMeta, [paddedMeta]), MLXArray(downMeta, [paddedMeta]), offsets)
    }
}

package struct Qwen4VerifyUpGateInputs {
    package let x: MLXArray
    package let plan: Qwen4VerifyExpertGroupPlan
    package let upPreScale, gatePreScale: MLXArray
    package let up, gate: MACaQPackedWeights
}

package struct Qwen4VerifyDownInputs {
    package let act: MLXArray
    package let plan: Qwen4VerifyExpertGroupPlan
    package let preScale: MLXArray
    package let down: MACaQPackedWeights
    package let steps, topK: Int
}

package struct Qwen4VerifyMoEKernelStatus: Sendable, Equatable {
    package let gpuAvailable: Bool
    package let gpuPlanHits, upGateHits, downHits, splitReduceHits, fallbackHits: UInt64
    package let lastFallbackReason: String?
}

package enum Qwen4VerifyMoEKernels {
    private struct CounterState: Sendable {
        var gpuPlanHits: UInt64 = 0
        var upGateHits: UInt64 = 0
        var downHits: UInt64 = 0
        var splitReduceHits: UInt64 = 0
        var fallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    private static let supported: Set<DType> = [.bfloat16, .float16, .float32]
    private static let counters = Mutex<CounterState>(CounterState())

    package static func nativeKernelStatus() -> Qwen4VerifyMoEKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock {
            Qwen4VerifyMoEKernelStatus(
                gpuAvailable: gpu, gpuPlanHits: $0.gpuPlanHits, upGateHits: $0.upGateHits,
                downHits: $0.downHits, splitReduceHits: $0.splitReduceHits,
                fallbackHits: $0.fallbackHits, lastFallbackReason: $0.lastFallbackReason
            )
        }
    }

    package static func resetKernelStatus() { counters.withLock { $0 = CounterState() } }
    static func recordGPUPlanHit() { counters.withLock { $0.gpuPlanHits &+= 1 } }
    static func recordFallback(_ reason: String) { counters.withLock { $0.fallbackHits &+= 1; $0.lastFallbackReason = reason } }

    package static func upGateQ3SiluGrouped(_ inp: Qwen4VerifyUpGateInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supported.contains(inp.x.dtype),
              let upBiases = inp.up.biases, let gateBiases = inp.gate.biases,
              inp.x.ndim == 3, inp.x.dim(0) == 1,
              inp.up.weight.ndim == 3, inp.up.weight.shape == inp.gate.weight.shape,
              inp.upPreScale.ndim == inp.gatePreScale.ndim, inp.upPreScale.dtype == inp.gatePreScale.dtype,
              inp.up.scales.dtype == inp.gate.scales.dtype
        else {
            recordFallback(Device.defaultDevice() == .gpu ? "invalid_upgate_inputs" : "cpu_device")
            return nil
        }
        let (s, k, n, p, u) = (inp.x.dim(1), inp.x.dim(2), inp.up.weight.dim(1), inp.plan.pairCount, inp.plan.uniqueCount)
        guard s >= 1, s <= 16, p > 0, u > 0, n > 0, k >= 64, k.isMultiple(of: 64),
              inp.up.weight.dim(2) == (k * 3) / 32, inp.up.scales.dim(2) == k / 64
        else { recordFallback("invalid_upgate_dims"); return nil }
        let blocks = k / 64
        let simdPerTG = blocks.isMultiple(of: 4) ? 4 : (blocks.isMultiple(of: 2) ? 2 : 1)
        let rotated = qwen4VerifyMoEDualWHT64Kernel(
            [inp.x.reshaped(s, k), inp.plan.pairTok, inp.plan.pairExp, inp.upPreScale, inp.gatePreScale],
            template: [("T", inp.x.dtype), ("TP", inp.upPreScale.dtype), ("PER_EXPERT_PRE", inp.upPreScale.ndim == 2)],
            grid: (32, blocks, p), threadGroup: (32, simdPerTG, 1),
            outputShapes: [[p, k], [p, k], [p, blocks], [p, blocks]], outputDTypes: [.float32, .float32, .float32, .float32]
        )
        let out = qwen4VerifyMoEUpGateQ3GroupedKernel(
            [rotated[0], rotated[1], rotated[2], rotated[3], inp.plan.upGateMeta,
             inp.up.weight, inp.up.scales, upBiases, inp.gate.weight, inp.gate.scales, gateBiases],
            template: [("T", inp.x.dtype), ("TS", inp.up.scales.dtype)],
            grid: (32, ((n + 7) / 8) * 4, u), threadGroup: (32, 4, 1),
            outputShapes: [[p, n]], outputDTypes: [inp.x.dtype]
        )[0]
        counters.withLock { $0.upGateHits &+= 1 }
        return out
    }

    package static func downQ3GroupedFlat(_ inp: Qwen4VerifyDownInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supported.contains(inp.act.dtype),
              let biases = inp.down.biases, inp.down.weight.ndim == 3
        else {
            recordFallback(Device.defaultDevice() == .gpu ? "invalid_down_inputs" : "cpu_device")
            return nil
        }
        let (p, u, k, n) = (inp.plan.pairCount, inp.plan.uniqueCount, inp.act.dim(-1), inp.down.weight.dim(1))
        guard k == 512, p > 0, u > 0, n > 0, inp.act.shape == [p, k], inp.down.weight.dim(2) == 48, inp.down.scales.dim(2) == 8
        else { recordFallback("invalid_down_dims"); return nil }
        let out = qwen4VerifyMoEDownQ3GroupedKernel(
            [inp.act, inp.plan.downMeta, inp.plan.pairOut, inp.preScale, inp.down.weight, inp.down.scales, biases],
            template: [("T", inp.act.dtype), ("TS", inp.down.scales.dtype), ("TP", inp.preScale.dtype), ("PER_EXPERT_PRE", inp.preScale.ndim == 2)],
            grid: (128, (n + 15) / 16, u), threadGroup: (128, 1, 1),
            outputShapes: [[p, n]], outputDTypes: [inp.act.dtype]
        )[0]
        counters.withLock { $0.downHits &+= 1 }
        return out
    }

    package static func downQ3Grouped(_ inp: Qwen4VerifyDownInputs) -> MLXArray? {
        guard inp.plan.pairCount == inp.steps * inp.topK, let flat = downQ3GroupedFlat(inp) else { return nil }
        return flat.reshaped(1, inp.steps, inp.topK, inp.down.weight.dim(1))
    }

    package static func splitReduceGPU(
        yeRes: MLXArray, yeMiss: MLXArray, combineInv: [Int32],
        weights: MLXArray, sharedOut: MLXArray?, sharedGate: MLXArray?
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, supported.contains(yeRes.dtype), yeRes.dtype == yeMiss.dtype,
              yeRes.ndim == 2, yeMiss.ndim == 2, yeRes.dim(1) == yeMiss.dim(1), weights.ndim == 3, weights.dim(0) == 1
        else { recordFallback(Device.defaultDevice() == .gpu ? "invalid_split_reduce" : "cpu_device"); return nil }
        let (s, k, n, resCount, missCount) = (weights.dim(1), weights.dim(2), yeRes.dim(1), yeRes.dim(0), yeMiss.dim(0))
        guard s > 0, k > 0, n > 0, combineInv.count == s * k else { return nil }
        var paddedInv = combineInv
        if paddedInv.count < 8 { paddedInv.append(contentsOf: repeatElement(Int32(0), count: 8 - paddedInv.count)) }
        let hasShared: Int32 = sharedOut != nil ? 1 : 0
        let hasGate: Int32 = (sharedOut != nil && sharedGate != nil) ? 1 : 0
        let shOutArr = sharedOut.map { contiguous($0.asType(yeRes.dtype).reshaped(-1)) } ?? MLXArray.zeros([8], dtype: yeRes.dtype)
        let shGateArr = sharedGate.map { contiguous($0.asType(.float32).reshaped(-1)) } ?? MLXArray.zeros([8], dtype: .float32)
        let meta = MLXArray([Int32(s), Int32(k), Int32(n), Int32(resCount), Int32(missCount), hasShared, hasGate, Int32(0)])
        let out = qwen4VerifyMoESplitReduceKernel(
            [yeRes, yeMiss, MLXArray(paddedInv, [paddedInv.count]), contiguous(weights.asType(.float32).reshaped(-1)), shOutArr, shGateArr, meta],
            template: [("T", yeRes.dtype)], grid: (n, s, 1), threadGroup: (min(256, n), 1, 1),
            outputShapes: [[1, s, n]], outputDTypes: [yeRes.dtype]
        )[0]
        counters.withLock { $0.splitReduceHits &+= 1 }
        return out
    }
}

private struct VerifyStreamedTriple {
    let up, gate, down: MACaQStreamedSwitchLinear
}

private struct VerifyTriplePack {
    let up, gate, down: MACaQStreamedSwitchLinear
    let upPacked, gatePacked, downPacked: MACaQPackedWeights
    let upPre, gatePre, downPre: MLXArray
}

private struct VerifyMoECall {
    let x, weights: MLXArray
    let routed, predIds: [Int]
    let loadResult: VerifySplitLoadResult
    let pack: VerifyTriplePack
    let store: ExpertStore
    let sharedOut, sharedGate: MLXArray?
    let nextGroup: Int?
}

extension Qwen4ExpSparseMoeBlock {
    var supportsFusedVerifyStreaming: Bool {
        guard !training, Device.defaultDevice() == .gpu, let triple = streamedMACaQVerifyTriple() else { return false }
        let store = triple.up.store
        return !store.routingSteering.isActive && Self.supportsVerifyGroupedQ3(triple: triple, store: store, topK: topK)
    }

    func forwardVerifyWithNextGate(_ x: MLXArray, nextGate: Linear?) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu, x.ndim == 3, x.dim(0) == 1,
              x.dim(1) >= 2, x.dim(1) <= 16, supportsFusedVerifyStreaming
        else { return nil }
        let rawLogits = gate(x)
        let (indices, weights): (MLXArray, MLXArray)
        if FusedMoERouterKernel.supports(rawLogits, k: topK) {
            let r = FusedMoERouterKernel.route(rawLogits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
            (indices, weights) = (r.indices, r.weights)
        } else {
            let r = LatentMoEReduction.routeSoftmax(logits: rawLogits, topK: topK, normTopkProb: normTopkProb)
            (indices, weights) = (r.indices, r.weights)
        }
        var nextPred: MLXArray? = nil
        if let nextGate {
            let predLogits = nextGate(x)
            if FusedMoERouterKernel.supports(predLogits, k: topK) {
                nextPred = FusedMoERouterKernel.route(predLogits, k: topK, normTopkProb: false, softmaxBeforeTopK: false, weightDType: .float32).indices
            }
        }
        return fusedVerifyForward(x, indices: indices, weights: weights, nextPredicted: nextPred)
    }

    func fusedVerifyForward(_ x: MLXArray, indices: MLXArray, weights: MLXArray, nextPredicted: MLXArray? = nil) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu, x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 2, x.dim(1) <= 16 else { return nil }
        guard let triple = streamedMACaQVerifyTriple() else {
            return runZeroSyncResidentVerify(x: x, indices: indices, weights: weights) ?? residentFusedVerifyForward(x, indices: indices, weights: weights)
        }
        let store = triple.up.store
        guard !store.routingSteering.isActive else { return nil }
        let group = store.groupIndex(module: triple.up.module)
        guard Self.supportsVerifyGroupedQ3(triple: triple, store: store, topK: topK) else { return nil }
        if store.hasPrefill { store.warmFromPrefill() }
        store.setStreamingMode(.decode)
        if Self.isGroupFullyResident(store: store, group: group),
           let out = runZeroSyncStreamedVerify(x: x, indices: indices, weights: weights, triple: triple, store: store)
        {
            store.recordPendingSlotReads(modules: [triple.up.module, triple.gate.module, triple.down.module], output: out)
            return out
        }
        return runSplitStreamedVerify(x: x, indices: indices, weights: weights, nextPredicted: nextPredicted, triple: triple, group: group)
    }
}

extension Qwen4ExpSparseMoeBlock {
    private static func isGroupFullyResident(store: ExpertStore, group: Int) -> Bool {
        guard group >= 0, group < store.groups.count else { return false }
        let state = store.groups[group]
        guard state.inFlight == nil, state.packFlight == nil else { return false }
        return state.modules.allSatisfy { member in
            let numExperts = store.layouts[member].numExperts
            let table = store.modules[member].table
            return table.capacity >= numExperts && table.residentCount >= numExperts
        }
    }

    private func runZeroSyncResidentVerify(x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray? {
        guard let views = residentExpertViews(slotMapProvider: { _ in MLXArray.zeros([8], dtype: .int32) }) else { return nil }
        let numExperts = views.up.packed.weight.dim(0)
        guard let plan = Qwen4VerifyExpertGroupPlan.buildIdentityOnGPU(indices: indices, topK: topK, numExperts: numExperts),
              let act = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
                  x: x, plan: plan, upPreScale: views.up.preScale, gatePreScale: views.gate.preScale, up: views.up.packed, gate: views.gate.packed
              )),
              let flat = Qwen4VerifyMoEKernels.downQ3GroupedFlat(Qwen4VerifyDownInputs(
                  act: act, plan: plan, preScale: views.down.preScale, down: views.down.packed, steps: x.dim(1), topK: topK
              ))
        else { return nil }
        let ye4D = flat.reshaped(1, x.dim(1), topK, views.down.packed.weight.dim(1))
        let sharedOut = sharedExpert?(x)
        let sharedGate = sharedOut != nil ? sharedExpertGate?(x) : nil
        return reduceVerifyOutput(ye: ye4D, weights: weights, sharedOut: sharedOut, sharedGate: sharedGate, dtype: x.dtype)
    }

    private func runZeroSyncStreamedVerify(
        x: MLXArray, indices: MLXArray, weights: MLXArray, triple: VerifyStreamedTriple, store: ExpertStore
    ) -> MLXArray? {
        guard let pack = resolveVerifyPack(triple: triple, store: store, dtype: x.dtype),
              let plan = Qwen4VerifyExpertGroupPlan.buildOnGPU(
                  indices: indices, topK: topK,
                  upSlotMap: store.gpuSlotMap(module: triple.up.module),
                  gateSlotMap: store.gpuSlotMap(module: triple.gate.module),
                  downSlotMap: store.gpuSlotMap(module: triple.down.module)
              ),
              let ye = runGroupedPair(x: x, plan: plan, pack: pack)
        else { return nil }
        let ye4D = ye.reshaped(1, x.dim(1), topK, pack.downPacked.weight.dim(1))
        let sharedOut = sharedExpert?(x)
        return reduceVerifyOutput(ye: ye4D, weights: weights, sharedOut: sharedOut, sharedGate: sharedOut != nil ? sharedExpertGate?(x) : nil, dtype: x.dtype)
    }

    private func runSplitStreamedVerify(
        x: MLXArray, indices: MLXArray, weights: MLXArray, nextPredicted: MLXArray?, triple: VerifyStreamedTriple, group: Int
    ) -> MLXArray? {
        let store = triple.up.store
        if let nextPredicted { eval([indices, nextPredicted]) } else { eval(indices) }
        let (routed, predIds) = (Self.readIntIndices(indices), nextPredicted.map(Self.readIntIndices) ?? [])
        guard let loadResult = store.beginSplitVerifyLoad(group: group, routed: routed) else { return nil }
        guard let pack = resolveVerifyPack(triple: triple, store: store, dtype: x.dtype) else {
            store.finishSplitVerifyLoad(loadResult)
            return nil
        }
        let nextGroup = loadResult.group + 1
        let prefetchGroup: Int? = (!predIds.isEmpty && nextGroup < store.groups.count
            && store.groups[nextGroup].layer == store.groups[loadResult.group].layer + 1) ? nextGroup : nil
        let sharedOut = sharedExpert?(x)
        let call = VerifyMoECall(
            x: x, weights: weights, routed: routed, predIds: predIds, loadResult: loadResult, pack: pack, store: store,
            sharedOut: sharedOut, sharedGate: sharedOut != nil ? sharedExpertGate?(x) : nil, nextGroup: prefetchGroup
        )
        guard let out = (call.loadResult.hasSplit ? runVerifyMoESplit(call) : runVerifyMoESingle(call)) else { return nil }
        store.recordPendingSlotReads(modules: [triple.up.module, triple.gate.module, triple.down.module], output: out)
        asyncEval(out)
        return out
    }

    private static func readIntIndices(_ array: MLXArray) -> [Int] {
        switch array.dtype {
        case .uint32: array.asArray(UInt32.self).map(Int.init)
        case .int32: array.asArray(Int32.self).map(Int.init)
        default: array.asType(.int32).asArray(Int32.self).map(Int.init)
        }
    }

    private func resolveVerifyPack(triple: VerifyStreamedTriple, store: ExpertStore, dtype: DType) -> VerifyTriplePack? {
        guard let upA = store.slotArrays(module: triple.up.module), let gateA = store.slotArrays(module: triple.gate.module),
              let downA = store.slotArrays(module: triple.down.module),
              let upS = upA.scales, let gateS = gateA.scales, let downS = downA.scales,
              upA.preScale == nil, gateA.preScale == nil, downA.preScale == nil
        else { return nil }
        let (kIn, kDown) = (store.layouts[triple.up.module].dimensions.input, store.layouts[triple.down.module].dimensions.input)
        return VerifyTriplePack(
            up: triple.up, gate: triple.gate, down: triple.down,
            upPacked: MACaQPackedWeights(weight: upA.weight, scales: upS, biases: upA.biases),
            gatePacked: MACaQPackedWeights(weight: gateA.weight, scales: gateS, biases: gateA.biases),
            downPacked: MACaQPackedWeights(weight: downA.weight, scales: downS, biases: downA.biases),
            upPre: triple.up.sharedPreScale ?? MLXArray.ones([kIn], dtype: dtype),
            gatePre: triple.gate.sharedPreScale ?? MLXArray.ones([kIn], dtype: dtype),
            downPre: triple.down.sharedPreScale ?? MLXArray.ones([kDown], dtype: dtype)
        )
    }
}

extension Qwen4ExpSparseMoeBlock {
    private func runVerifyMoESingle(_ call: VerifyMoECall) -> MLXArray? {
        call.store.finishSplitVerifyLoad(call.loadResult)
        if let nextGroup = call.nextGroup {
            call.store.beginNextLayerVerifyPrefetch(group: nextGroup, predicted: call.predIds, maxMissing: 2, minVotes: 2)
        }
        let numExp = call.store.layouts[call.pack.up.module].numExperts
        guard let plan = Qwen4VerifyExpertGroupPlan.build(routed: call.routed, topK: topK, numExperts: numExp, slots: Self.slotResolver(call)),
              let ye = runGroupedPair(x: call.x, plan: plan, pack: call.pack)
        else { return nil }
        let ye4D = ye.reshaped(1, call.x.dim(1), topK, call.pack.downPacked.weight.dim(1))
        return reduceVerifyOutput(ye: ye4D, weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate, dtype: call.x.dtype)
    }

    private func runVerifyMoESplit(_ call: VerifyMoECall) -> MLXArray? {
        let (numExp, resolver) = (call.store.layouts[call.pack.up.module].numExperts, Self.slotResolver(call))
        guard let resPlan = Qwen4VerifyExpertGroupPlan.buildSubset(
            routed: call.routed, pairIndices: call.loadResult.residentPairs, topK: topK, numExperts: numExp, slots: resolver
        ), let yeRes = runGroupedPair(x: call.x, plan: resPlan, pack: call.pack) else {
            call.store.finishSplitVerifyLoad(call.loadResult)
            return nil
        }
        if let sh = call.sharedOut { asyncEval(yeRes, sh) } else { asyncEval(yeRes) }
        call.store.finishSplitVerifyLoad(call.loadResult)
        if let nextGroup = call.nextGroup {
            call.store.beginNextLayerVerifyPrefetch(group: nextGroup, predicted: call.predIds, maxMissing: 2, minVotes: 2)
        }
        guard let missPlan = Qwen4VerifyExpertGroupPlan.buildSubset(
            routed: call.routed, pairIndices: call.loadResult.missingPairs, topK: topK, numExperts: numExp, slots: resolver
        ), let yeMiss = runGroupedPair(x: call.x, plan: missPlan, pack: call.pack) else { return nil }
        if let fused = Qwen4VerifyMoEKernels.splitReduceGPU(
            yeRes: yeRes, yeMiss: yeMiss, combineInv: call.loadResult.combineInv,
            weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate
        ) { return fused }
        let combined = concatenated([yeRes, yeMiss], axis: 0)[MLXArray(call.loadResult.combineInv)]
        let ye4D = combined.reshaped(1, call.x.dim(1), topK, call.pack.downPacked.weight.dim(1))
        return reduceVerifyOutput(ye: ye4D, weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate, dtype: call.x.dtype)
    }

    private static func slotResolver(_ call: VerifyMoECall) -> (Int) -> Qwen4VerifyExpertSlots? {
        let (uTab, gTab, dTab) = (call.store.modules[call.pack.up.module].table, call.store.modules[call.pack.gate.module].table, call.store.modules[call.pack.down.module].table)
        return { expId in
            guard let u = uTab.slot(of: expId), let g = gTab.slot(of: expId), let d = dTab.slot(of: expId) else { return nil }
            return Qwen4VerifyExpertSlots(up: u, gate: g, down: d)
        }
    }

    private func runGroupedPair(x: MLXArray, plan: Qwen4VerifyExpertGroupPlan, pack: VerifyTriplePack) -> MLXArray? {
        guard let act = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
            x: x, plan: plan, upPreScale: pack.upPre, gatePreScale: pack.gatePre, up: pack.upPacked, gate: pack.gatePacked
        )) else { return nil }
        return Qwen4VerifyMoEKernels.downQ3GroupedFlat(Qwen4VerifyDownInputs(
            act: act, plan: plan, preScale: pack.downPre, down: pack.downPacked, steps: x.dim(1), topK: topK
        ))
    }

    private func reduceVerifyOutput(ye: MLXArray, weights: MLXArray, sharedOut: MLXArray?, sharedGate: MLXArray?, dtype: DType) -> MLXArray {
        if let reduced = Qwen4FusedOps.moeReduceAddSharedGPU(expertOut: ye, weights: weights, sharedOut: sharedOut, sharedGate: sharedGate) { return reduced }
        let sum = (ye.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(dtype)
        guard let sharedOut else { return sum }
        if let sharedGate { return sum + sigmoid(sharedGate.asType(.float32)).asType(sharedOut.dtype) * sharedOut }
        return sum + sharedOut
    }

    private func streamedMACaQVerifyTriple() -> VerifyStreamedTriple? {
        let kids = switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"], case .value(let gateMod)? = kids["gate_proj"], case .value(let downMod)? = kids["down_proj"],
              let up = upMod as? MACaQStreamedSwitchLinear, let gate = gateMod as? MACaQStreamedSwitchLinear, let down = downMod as? MACaQStreamedSwitchLinear
        else { return nil }
        return VerifyStreamedTriple(up: up, gate: gate, down: down)
    }

    private static func supportsVerifyGroupedQ3(triple: VerifyStreamedTriple, store: ExpertStore, topK: Int) -> Bool {
        guard store.layouts[triple.down.module].dimensions.input == 512, triple.down.supportsFusedDownReduce(topK: topK) else { return false }
        for mod in [triple.up, triple.gate] {
            let layout = store.layouts[mod.module]
            guard let macaq = layout.macaq, let quant = layout.quantization,
                  macaq.hadamardBlock == 64, quant.bits == 3, quant.groupSize == 64, quant.mode == .affine,
                  layout.dimensions.input >= 64, layout.dimensions.input <= 2048, layout.dimensions.input.isMultiple(of: 64),
                  layout.bias == nil, macaq.levels == nil, mod.sharedLevels == nil, macaq.codebook == nil, mod.sharedCodebook == nil
            else { return false }
        }
        return true
    }
}

private let qwen4VerifyBuildGroupPlanKernel = MLXFast.metalKernel(
    name: "qwen4_verify_build_group_plan",
    inputNames: ["indices", "up_slot_map", "gate_slot_map", "down_slot_map", "params"],
    outputNames: ["pair_tok", "pair_exp", "pair_out", "up_gate_meta", "down_meta", "plan_stats"],
    source: """
        const uint P = q4v_u32(params, 0u), TOPK = q4v_u32(params, 1u), MAX_U = q4v_u32(params, 2u);
        const int E_MAP = int(q4v_u32(params, 3u));
        const uint PAD_P = q4v_u32(params, 4u), PAD_M = q4v_u32(params, 5u);
        const uint sg = uint(simdgroup_index_in_threadgroup), lane = uint(thread_index_in_simdgroup), tid = sg * 32u + lane;
        threadgroup int tg_exp[256];
        threadgroup uint tg_first_cursor[256], sm_u[8], sm_c[8], sm_m[8], sm_tot_u;
        for (uint i = tid; i < PAD_P; i += 256u) { pair_tok[i] = 0; pair_exp[i] = 0; pair_out[i] = 0; }
        for (uint i = tid; i < PAD_M; i += 256u) { up_gate_meta[i] = 0; down_meta[i] = 0; }
        if (tid < 8u) { plan_stats[tid] = 0; }
        if (tid < P) { const int raw_e = q4v_i32(indices, tid); tg_exp[tid] = (raw_e >= 0 && raw_e < E_MAP) ? raw_e : -1; }
        tg_first_cursor[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        int my_e = -1;
        uint first_idx = tid, rank_in_exp = 0u, exp_count = 0u, is_first = 0u;
        if (tid < P) {
            my_e = tg_exp[tid];
            for (uint j = 0u; j < P; ++j) {
                if (tg_exp[j] == my_e) {
                    if (j < first_idx) { first_idx = j; }
                    if (j < tid) { rank_in_exp += 1u; }
                    exp_count += 1u;
                }
            }
            is_first = (first_idx == tid) ? 1u : 0u;
        }
        const uint val_u = is_first, val_c = (is_first != 0u) ? exp_count : 0u;
        const uint sg_ex_u = simd_prefix_exclusive_sum(val_u), sg_tot_u = simd_sum(val_u);
        const uint sg_ex_c = simd_prefix_exclusive_sum(val_c), sg_tot_c = simd_sum(val_c);
        if (lane == 0u) { sm_u[sg] = sg_tot_u; sm_c[sg] = sg_tot_c; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint bu = (lane < 8u) ? sm_u[lane] : 0u, pu = simd_prefix_exclusive_sum(bu), tu = simd_sum(bu);
            const uint bc = (lane < 8u) ? sm_c[lane] : 0u, pc = simd_prefix_exclusive_sum(bc);
            if (lane < 8u) { sm_u[lane] = pu; sm_c[lane] = pc; }
            if (lane == 0u) { sm_tot_u = tu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint is_miss = 0u;
        if (tid < P) {
            const bool ok_e = (my_e >= 0 && my_e < E_MAP);
            const int u_slot = ok_e ? (IDENTITY_SLOTS ? my_e : q4v_i32(up_slot_map, uint(my_e))) : -1;
            const int g_slot = ok_e ? (IDENTITY_SLOTS ? my_e : q4v_i32(gate_slot_map, uint(my_e))) : -1;
            const int d_slot = ok_e ? (IDENTITY_SLOTS ? my_e : q4v_i32(down_slot_map, uint(my_e))) : -1;
            if (u_slot < 0 || g_slot < 0 || d_slot < 0) { is_miss = 1u; }
            if (is_first != 0u) {
                const uint u_idx = sm_u[sg] + sg_ex_u, cursor = sm_c[sg] + sg_ex_c;
                tg_first_cursor[tid] = cursor;
                if (u_idx < MAX_U) {
                    const ulong base = ulong(u_idx) * 4ul;
                    up_gate_meta[base + 0ul] = u_slot; up_gate_meta[base + 1ul] = g_slot;
                    up_gate_meta[base + 2ul] = int(cursor); up_gate_meta[base + 3ul] = int(exp_count);
                    down_meta[base + 0ul] = d_slot; down_meta[base + 1ul] = my_e;
                    down_meta[base + 2ul] = int(cursor); down_meta[base + 3ul] = int(exp_count);
                }
            }
        }
        const uint sg_tot_m = simd_sum(is_miss);
        if (lane == 0u) { sm_m[sg] = sg_tot_m; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < P) {
            const uint pos = tg_first_cursor[first_idx] + rank_in_exp;
            if (pos < PAD_P) { pair_tok[pos] = int(tid / TOPK); pair_exp[pos] = my_e; pair_out[pos] = int(tid); }
        }
        if (sg == 0u) {
            const uint bm = (lane < 8u) ? sm_m[lane] : 0u, tm = simd_sum(bm);
            if (lane == 0u) { plan_stats[0] = int(sm_tot_u); plan_stats[1] = int(P); plan_stats[2] = int(tm); }
        }
        """,
    header: """
        #include <metal_simdgroup>
        template <typename P> inline int q4v_i32(P ptr, uint idx) { return int(ptr[idx]); }
        template <typename P> inline uint q4v_u32(P ptr, uint idx) { return uint(ptr[idx]); }
        """
)
