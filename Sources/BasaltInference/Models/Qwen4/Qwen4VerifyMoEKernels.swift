import Foundation
import MLX
import MLXNN

package struct Qwen4VerifyExpertSlots {
    package let up: Int
    package let gate: Int
    package let down: Int
}

package struct Qwen4VerifyExpertGroupPlan {
    package let uniqueCount: Int
    package let pairCount: Int
    package let pairTok: MLXArray
    package let pairExp: MLXArray
    package let pairOut: MLXArray
    package let upGateMeta: MLXArray
    package let downMeta: MLXArray

    package static func build(
        routed: [Int],
        topK: Int,
        numExperts: Int = 256,
        slots: (Int) -> Qwen4VerifyExpertSlots?
    ) -> Qwen4VerifyExpertGroupPlan? {
        let pairCount = routed.count
        guard pairCount > 0, topK > 0 else { return nil }
        return buildSubset(routed: routed, pairIndices: Array(0 ..< pairCount), topK: topK, numExperts: numExperts, slots: slots)
    }

    package static func buildSubset(
        routed: [Int],
        pairIndices: [Int],
        topK: Int,
        numExperts: Int = 256,
        slots: (Int) -> Qwen4VerifyExpertSlots?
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
        guard let packed = packMeta(uniqueExperts: uniqueExperts, counts: counts, maxExp: maxExp, slots: slots) else {
            return nil
        }
        let paddedP = max(8, pairCount)
        var pairTok = [Int32](repeating: 0, count: paddedP)
        var pairExp = [Int32](repeating: 0, count: paddedP)
        var pairOut = [Int32](repeating: 0, count: paddedP)
        var offsets = packed.offsets
        for (localIdx, pIdx) in pairIndices.enumerated() {
            let expId = routed[pIdx]
            let pos = offsets[expId]
            offsets[expId] = pos + 1
            pairTok[pos] = Int32(pIdx / topK)
            pairExp[pos] = Int32(expId)
            pairOut[pos] = Int32(localIdx)
        }
        return Qwen4VerifyExpertGroupPlan(
            uniqueCount: uniqueExperts.count,
            pairCount: pairCount,
            pairTok: MLXArray(pairTok, [paddedP]),
            pairExp: MLXArray(pairExp, [paddedP]),
            pairOut: MLXArray(pairOut, [paddedP]),
            upGateMeta: packed.upGateMeta,
            downMeta: packed.downMeta
        )
    }

    private static func packMeta(
        uniqueExperts: [Int],
        counts: [Int],
        maxExp: Int,
        slots: (Int) -> Qwen4VerifyExpertSlots?
    ) -> (upGateMeta: MLXArray, downMeta: MLXArray, offsets: [Int])? {
        let paddedMeta = max(8, uniqueExperts.count * 4)
        var upGateMeta = [Int32](repeating: 0, count: paddedMeta)
        var downMeta = [Int32](repeating: 0, count: paddedMeta)
        var offsets = [Int](repeating: 0, count: maxExp)
        var cursor = 0
        for (u, expId) in uniqueExperts.enumerated() {
            guard let s = slots(expId) else { return nil }
            let cnt = counts[expId]
            let base = u * 4
            upGateMeta[base] = Int32(s.up)
            upGateMeta[base + 1] = Int32(s.gate)
            upGateMeta[base + 2] = Int32(cursor)
            upGateMeta[base + 3] = Int32(cnt)
            downMeta[base] = Int32(s.down)
            downMeta[base + 1] = Int32(expId)
            downMeta[base + 2] = Int32(cursor)
            downMeta[base + 3] = Int32(cnt)
            offsets[expId] = cursor
            cursor += cnt
        }
        return (MLXArray(upGateMeta, [paddedMeta]), MLXArray(downMeta, [paddedMeta]), offsets)
    }
}

package struct Qwen4VerifyUpGateInputs {
    package let x: MLXArray
    package let plan: Qwen4VerifyExpertGroupPlan
    package let upPreScale: MLXArray
    package let gatePreScale: MLXArray
    package let up: MACaQPackedWeights
    package let gate: MACaQPackedWeights
}

package struct Qwen4VerifyDownInputs {
    package let act: MLXArray
    package let plan: Qwen4VerifyExpertGroupPlan
    package let preScale: MLXArray
    package let down: MACaQPackedWeights
    package let steps: Int
    package let topK: Int
}

package enum Qwen4VerifyMoEKernels {
    private static let supported: Set<DType> = [.bfloat16, .float16, .float32]

    package static func upGateQ3SiluGrouped(_ inp: Qwen4VerifyUpGateInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype),
              let upBiases = inp.up.biases,
              let gateBiases = inp.gate.biases,
              inp.x.ndim == 3, inp.x.dim(0) == 1,
              inp.up.weight.ndim == 3,
              inp.up.weight.shape == inp.gate.weight.shape,
              inp.upPreScale.ndim == inp.gatePreScale.ndim,
              inp.upPreScale.dtype == inp.gatePreScale.dtype,
              inp.up.scales.dtype == inp.gate.scales.dtype
        else { return nil }
        let s = inp.x.dim(1)
        let k = inp.x.dim(2)
        let n = inp.up.weight.dim(1)
        let p = inp.plan.pairCount
        let u = inp.plan.uniqueCount
        guard s >= 2, s <= 16, p > 0, u > 0, n > 0, k >= 64, k.isMultiple(of: 64),
              inp.up.weight.dim(2) == (k * 3) / 32,
              inp.up.scales.dim(2) == k / 64
        else { return nil }
        let blocks = k / 64
        let simdPerTG = blocks.isMultiple(of: 4) ? 4 : (blocks.isMultiple(of: 2) ? 2 : 1)
        let rotated = qwen4VerifyMoEDualWHT64Kernel(
            [inp.x.reshaped(s, k), inp.plan.pairTok, inp.plan.pairExp, inp.upPreScale, inp.gatePreScale],
            template: [
                ("T", inp.x.dtype),
                ("TP", inp.upPreScale.dtype),
                ("PER_EXPERT_PRE", inp.upPreScale.ndim == 2),
            ],
            grid: (32, blocks, p),
            threadGroup: (32, simdPerTG, 1),
            outputShapes: [[p, k], [p, k], [p, blocks], [p, blocks]],
            outputDTypes: [.float32, .float32, .float32, .float32]
        )
        let numTGs = (n + 7) / 8
        return qwen4VerifyMoEUpGateQ3GroupedKernel(
            [
                rotated[0], rotated[1], rotated[2], rotated[3], inp.plan.upGateMeta,
                inp.up.weight, inp.up.scales, upBiases,
                inp.gate.weight, inp.gate.scales, gateBiases,
            ],
            template: [("T", inp.x.dtype), ("TS", inp.up.scales.dtype)],
            grid: (32, numTGs * 4, u),
            threadGroup: (32, 4, 1),
            outputShapes: [[p, n]],
            outputDTypes: [inp.x.dtype]
        )[0]
    }

    package static func downQ3GroupedFlat(_ inp: Qwen4VerifyDownInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.act.dtype),
              let biases = inp.down.biases,
              inp.down.weight.ndim == 3
        else { return nil }
        let p = inp.plan.pairCount
        let u = inp.plan.uniqueCount
        let k = inp.act.dim(-1)
        let n = inp.down.weight.dim(1)
        guard k == 512, p > 0, u > 0, n > 0,
              inp.act.shape == [p, k],
              inp.down.weight.dim(2) == 48, inp.down.scales.dim(2) == 8
        else { return nil }
        return qwen4VerifyMoEDownQ3GroupedKernel(
            [
                inp.act, inp.plan.downMeta, inp.plan.pairOut,
                inp.preScale, inp.down.weight, inp.down.scales, biases,
            ],
            template: [
                ("T", inp.act.dtype),
                ("TS", inp.down.scales.dtype),
                ("TP", inp.preScale.dtype),
                ("PER_EXPERT_PRE", inp.preScale.ndim == 2),
            ],
            grid: (128, (n + 15) / 16, u),
            threadGroup: (128, 1, 1),
            outputShapes: [[p, n]],
            outputDTypes: [inp.act.dtype]
        )[0]
    }

    package static func downQ3Grouped(_ inp: Qwen4VerifyDownInputs) -> MLXArray? {
        guard inp.plan.pairCount == inp.steps * inp.topK,
              let flat = downQ3GroupedFlat(inp)
        else { return nil }
        return flat.reshaped(1, inp.steps, inp.topK, inp.down.weight.dim(1))
    }

    package static func splitReduceGPU(
        yeRes: MLXArray,
        yeMiss: MLXArray,
        combineInv: [Int32],
        weights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(yeRes.dtype),
              yeRes.dtype == yeMiss.dtype,
              yeRes.ndim == 2, yeMiss.ndim == 2,
              yeRes.dim(1) == yeMiss.dim(1),
              weights.ndim == 3, weights.dim(0) == 1
        else { return nil }
        let s = weights.dim(1)
        let k = weights.dim(2)
        let n = yeRes.dim(1)
        let resCount = yeRes.dim(0)
        let missCount = yeMiss.dim(0)
        guard s > 0, k > 0, n > 0, combineInv.count == s * k else { return nil }
        var paddedInv = combineInv
        if paddedInv.count < 8 { paddedInv.append(contentsOf: repeatElement(Int32(0), count: 8 - paddedInv.count)) }
        let hasShared: Int32 = sharedOut != nil ? 1 : 0
        let hasGate: Int32 = (sharedOut != nil && sharedGate != nil) ? 1 : 0
        let shOutArr = sharedOut.map { contiguous($0.asType(yeRes.dtype).reshaped(-1)) } ?? MLXArray.zeros([8], dtype: yeRes.dtype)
        let shGateArr = sharedGate.map { contiguous($0.asType(.float32).reshaped(-1)) } ?? MLXArray.zeros([8], dtype: .float32)
        let meta = MLXArray([Int32(s), Int32(k), Int32(n), Int32(resCount), Int32(missCount), hasShared, hasGate, Int32(0)])
        let tgX = min(256, n)
        return qwen4VerifyMoESplitReduceKernel(
            [
                yeRes, yeMiss, MLXArray(paddedInv, [paddedInv.count]),
                contiguous(weights.asType(.float32).reshaped(-1)),
                shOutArr, shGateArr, meta,
            ],
            template: [("T", yeRes.dtype)],
            grid: (n, s, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[1, s, n]],
            outputDTypes: [yeRes.dtype]
        )[0]
    }
}

private struct VerifyTriplePack {
    let up: MACaQStreamedSwitchLinear
    let gate: MACaQStreamedSwitchLinear
    let down: MACaQStreamedSwitchLinear
    let upPacked: MACaQPackedWeights
    let gatePacked: MACaQPackedWeights
    let downPacked: MACaQPackedWeights
    let upPre: MLXArray
    let gatePre: MLXArray
    let downPre: MLXArray
}

private struct VerifyMoECall {
    let x: MLXArray
    let weights: MLXArray
    let routed: [Int]
    let predIds: [Int]
    let loadResult: VerifySplitLoadResult
    let pack: VerifyTriplePack
    let store: ExpertStore
    let sharedOut: MLXArray?
    let sharedGate: MLXArray?
    let nextGroup: Int?
}

extension Qwen4ExpSparseMoeBlock {
    var supportsFusedVerifyStreaming: Bool {
        guard !training, Device.defaultDevice() == .gpu,
              let triple = streamedMACaQVerifyTriple()
        else { return false }
        let store = triple.up.store
        return !store.routingSteering.isActive && Self.supportsVerifyGroupedQ3(triple: triple, store: store, topK: topK)
    }

    func forwardVerifyWithNextGate(_ x: MLXArray, nextGate: Linear?) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu,
              x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 2, x.dim(1) <= 16,
              supportsFusedVerifyStreaming
        else { return nil }
        let rawLogits = gate(x)
        let (indices, weights): (MLXArray, MLXArray)
        if FusedMoERouterKernel.supports(rawLogits, k: topK) {
            let r = FusedMoERouterKernel.route(
                rawLogits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
            )
            (indices, weights) = (r.indices, r.weights)
        } else {
            let r = LatentMoEReduction.routeSoftmax(logits: rawLogits, topK: topK, normTopkProb: normTopkProb)
            (indices, weights) = (r.indices, r.weights)
        }
        var nextPred: MLXArray? = nil
        if let nextGate {
            let predLogits = nextGate(x)
            if FusedMoERouterKernel.supports(predLogits, k: topK) {
                nextPred = FusedMoERouterKernel.route(
                    predLogits, k: topK, normTopkProb: false, softmaxBeforeTopK: false, weightDType: .float32
                ).indices
            }
        }
        return fusedVerifyForward(x, indices: indices, weights: weights, nextPredicted: nextPred)
    }

    func fusedVerifyForward(
        _ x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        nextPredicted: MLXArray? = nil
    ) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu,
              x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 2, x.dim(1) <= 16
        else { return nil }
        guard let triple = streamedMACaQVerifyTriple() else {
            return residentFusedVerifyForward(x, indices: indices, weights: weights)
        }
        let store = triple.up.store
        guard !store.routingSteering.isActive else { return nil }
        let group = store.groupIndex(module: triple.up.module)
        guard Self.supportsVerifyGroupedQ3(triple: triple, store: store, topK: topK) else { return nil }
        if store.hasPrefill { store.warmFromPrefill() }
        store.setStreamingMode(.decode)
        if let nextPredicted { eval([indices, nextPredicted]) } else { eval(indices) }
        let routed = Self.readIntIndices(indices)
        let predIds = nextPredicted.map(Self.readIntIndices) ?? []
        guard let loadResult = store.beginSplitVerifyLoad(group: group, routed: routed) else { return nil }
        guard let pack = resolveVerifyPack(triple: triple, store: store, dtype: x.dtype) else {
            store.finishSplitVerifyLoad(loadResult)
            return nil
        }
        let nextGroup = loadResult.group + 1
        let prefetchGroup: Int? = (!predIds.isEmpty
            && nextGroup < store.groups.count
            && store.groups[nextGroup].layer == store.groups[loadResult.group].layer + 1) ? nextGroup : nil
        let sharedOut = sharedExpert?(x)
        let sharedGate = sharedOut != nil ? sharedExpertGate?(x) : nil
        let call = VerifyMoECall(
            x: x, weights: weights, routed: routed, predIds: predIds,
            loadResult: loadResult, pack: pack, store: store,
            sharedOut: sharedOut, sharedGate: sharedGate, nextGroup: prefetchGroup
        )
        guard let out = runVerifyMoEBody(call) else { return nil }
        store.recordPendingSlotReads(modules: [triple.up.module, triple.gate.module, triple.down.module], output: out)
        asyncEval(out)
        return out
    }
}

extension Qwen4ExpSparseMoeBlock {
    private static func readIntIndices(_ array: MLXArray) -> [Int] {
        switch array.dtype {
        case .uint32: array.asArray(UInt32.self).map(Int.init)
        case .int32: array.asArray(Int32.self).map(Int.init)
        default: array.asType(.int32).asArray(Int32.self).map(Int.init)
        }
    }

    private func resolveVerifyPack(
        triple: (up: MACaQStreamedSwitchLinear, gate: MACaQStreamedSwitchLinear, down: MACaQStreamedSwitchLinear),
        store: ExpertStore,
        dtype: DType
    ) -> VerifyTriplePack? {
        guard let upA = store.slotArrays(module: triple.up.module),
              let gateA = store.slotArrays(module: triple.gate.module),
              let downA = store.slotArrays(module: triple.down.module),
              let upS = upA.scales, let gateS = gateA.scales, let downS = downA.scales,
              upA.preScale == nil, gateA.preScale == nil, downA.preScale == nil
        else { return nil }
        let kIn = store.layouts[triple.up.module].dimensions.input
        let kDown = store.layouts[triple.down.module].dimensions.input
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

    private func runVerifyMoEBody(_ call: VerifyMoECall) -> MLXArray? {
        if !call.loadResult.hasSplit {
            return runVerifyMoESingle(call)
        }
        return runVerifyMoESplit(call)
    }

    private func runVerifyMoESingle(_ call: VerifyMoECall) -> MLXArray? {
        call.store.finishSplitVerifyLoad(call.loadResult)
        if let nextGroup = call.nextGroup {
            call.store.beginNextLayerVerifyPrefetch(group: nextGroup, predicted: call.predIds, maxMissing: 2, minVotes: 2)
        }
        let numExp = call.store.layouts[call.pack.up.module].numExperts
        guard let plan = Qwen4VerifyExpertGroupPlan.build(
            routed: call.routed, topK: topK, numExperts: numExp, slots: Self.slotResolver(call)
        ),
        let ye = runGroupedPair(x: call.x, plan: plan, pack: call.pack)
        else { return nil }
        let ye4D = ye.reshaped(1, call.x.dim(1), topK, call.pack.downPacked.weight.dim(1))
        return reduceVerifyOutput(
            ye: ye4D, weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate, dtype: call.x.dtype
        )
    }

    private func runVerifyMoESplit(_ call: VerifyMoECall) -> MLXArray? {
        let numExp = call.store.layouts[call.pack.up.module].numExperts
        let resolver = Self.slotResolver(call)
        guard let resPlan = Qwen4VerifyExpertGroupPlan.buildSubset(
            routed: call.routed, pairIndices: call.loadResult.residentPairs, topK: topK, numExperts: numExp, slots: resolver
        ),
        let yeRes = runGroupedPair(x: call.x, plan: resPlan, pack: call.pack)
        else {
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
        ),
        let yeMiss = runGroupedPair(x: call.x, plan: missPlan, pack: call.pack)
        else { return nil }
        if let fused = Qwen4VerifyMoEKernels.splitReduceGPU(
            yeRes: yeRes, yeMiss: yeMiss, combineInv: call.loadResult.combineInv,
            weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate
        ) {
            return fused
        }
        let combined = concatenated([yeRes, yeMiss], axis: 0)[MLXArray(call.loadResult.combineInv)]
        let ye4D = combined.reshaped(1, call.x.dim(1), topK, call.pack.downPacked.weight.dim(1))
        return reduceVerifyOutput(
            ye: ye4D, weights: call.weights, sharedOut: call.sharedOut, sharedGate: call.sharedGate, dtype: call.x.dtype
        )
    }

    private static func slotResolver(_ call: VerifyMoECall) -> (Int) -> Qwen4VerifyExpertSlots? {
        let uTab = call.store.modules[call.pack.up.module].table
        let gTab = call.store.modules[call.pack.gate.module].table
        let dTab = call.store.modules[call.pack.down.module].table
        return { expId in
            guard let u = uTab.slot(of: expId), let g = gTab.slot(of: expId), let d = dTab.slot(of: expId) else {
                return nil
            }
            return Qwen4VerifyExpertSlots(up: u, gate: g, down: d)
        }
    }
}

extension Qwen4ExpSparseMoeBlock {

    private func runGroupedPair(x: MLXArray, plan: Qwen4VerifyExpertGroupPlan, pack: VerifyTriplePack) -> MLXArray? {
        guard let act = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
            x: x, plan: plan, upPreScale: pack.upPre, gatePreScale: pack.gatePre,
            up: pack.upPacked, gate: pack.gatePacked
        )) else { return nil }
        return Qwen4VerifyMoEKernels.downQ3GroupedFlat(Qwen4VerifyDownInputs(
            act: act, plan: plan, preScale: pack.downPre, down: pack.downPacked,
            steps: x.dim(1), topK: topK
        ))
    }

    private func reduceVerifyOutput(
        ye: MLXArray,
        weights: MLXArray,
        sharedOut: MLXArray?,
        sharedGate: MLXArray?,
        dtype: DType
    ) -> MLXArray {
        if let reduced = Qwen4FusedOps.moeReduceAddSharedGPU(
            expertOut: ye, weights: weights, sharedOut: sharedOut, sharedGate: sharedGate
        ) {
            return reduced
        }
        let sum = (ye.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(dtype)
        guard let sharedOut else { return sum }
        if let sharedGate {
            return sum + sigmoid(sharedGate.asType(.float32)).asType(sharedOut.dtype) * sharedOut
        }
        return sum + sharedOut
    }

    private func streamedMACaQVerifyTriple() -> (
        up: MACaQStreamedSwitchLinear,
        gate: MACaQStreamedSwitchLinear,
        down: MACaQStreamedSwitchLinear
    )? {
        let kids = switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"],
              case .value(let gateMod)? = kids["gate_proj"],
              case .value(let downMod)? = kids["down_proj"],
              let up = upMod as? MACaQStreamedSwitchLinear,
              let gate = gateMod as? MACaQStreamedSwitchLinear,
              let down = downMod as? MACaQStreamedSwitchLinear
        else { return nil }
        return (up, gate, down)
    }

    private static func supportsVerifyGroupedQ3(
        triple: (up: MACaQStreamedSwitchLinear, gate: MACaQStreamedSwitchLinear, down: MACaQStreamedSwitchLinear),
        store: ExpertStore,
        topK: Int
    ) -> Bool {
        let downLayout = store.layouts[triple.down.module]
        guard downLayout.dimensions.input == 512,
              triple.down.supportsFusedDownReduce(topK: topK)
        else { return false }
        for mod in [triple.up, triple.gate] {
            let layout = store.layouts[mod.module]
            guard let macaq = layout.macaq,
                  let quant = layout.quantization,
                  macaq.hadamardBlock == 64,
                  quant.bits == 3,
                  quant.groupSize == 64,
                  quant.mode == .affine,
                  layout.dimensions.input >= 64,
                  layout.dimensions.input <= 2048,
                  layout.dimensions.input.isMultiple(of: 64),
                  layout.bias == nil,
                  macaq.levels == nil, mod.sharedLevels == nil,
                  macaq.codebook == nil, mod.sharedCodebook == nil
            else { return false }
        }
        return true
    }
}
