import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class Qwen4ResidentDecodeCache: CompiledTraceInvalidating {
    private var identitySlotMaps: [Int: MLXArray] = [:]
    private var gdnSegments: [Range<Int>: ([MLXArray]) -> [MLXArray]] = [:]
    private var qsaPostSteps: [Int: ([MLXArray]) -> [MLXArray]] = [:]
    package private(set) var compiledSegmentExecutions = 0
    package private(set) var compiledQSAPostExecutions = 0

    package init() {}

    package func invalidate() {
        identitySlotMaps.removeAll()
        gdnSegments.removeAll()
        qsaPostSteps.removeAll()
    }

    func recordSegmentExecution() { compiledSegmentExecutions += 1 }
    func recordQSAPostExecution() { compiledQSAPostExecutions += 1 }

    package func identitySlotMap(numExperts: Int) -> MLXArray {
        if let cached = identitySlotMaps[numExperts] {
            return cached
        }
        let map = MLXArray((0 ..< numExperts).map(Int32.init), [numExperts])
        identitySlotMaps[numExperts] = map
        return map
    }

    func segmentCompiled(
        for range: Range<Int>,
        build: () -> (([MLXArray]) -> [MLXArray])?
    ) -> (([MLXArray]) -> [MLXArray])? {
        if let cached = gdnSegments[range] { return cached }
        guard let built = build() else { return nil }
        gdnSegments[range] = built
        return built
    }

    func qsaPostCompiled(
        for layerIdx: Int,
        build: () -> (([MLXArray]) -> [MLXArray])?
    ) -> (([MLXArray]) -> [MLXArray])? {
        if let cached = qsaPostSteps[layerIdx] { return cached }
        guard let built = build() else { return nil }
        qsaPostSteps[layerIdx] = built
        return built
    }
}

package struct Qwen4ResidentDecodeInputs {
    let initialHyper: MLXArray
    let cos: MLXArray
    let sin: MLXArray
    let tokenIds: MLXArray?
    let cache: [KVCache]?
    let prefetchedPLELayers: Set<Int>
}

extension Qwen4ExpSparseMoeBlock {
    package func residentMACaQTriple() -> (
        up: MACaQSwitchLinear,
        gate: MACaQSwitchLinear,
        down: MACaQSwitchLinear
    )? {
        let kids = switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"],
              case .value(let gateMod)? = kids["gate_proj"],
              case .value(let downMod)? = kids["down_proj"],
              let up = upMod as? MACaQSwitchLinear,
              let gate = gateMod as? MACaQSwitchLinear,
              let down = downMod as? MACaQSwitchLinear
        else { return nil }
        return (up, gate, down)
    }

    package func residentExpertViews(
        slotMapProvider: (Int) -> MLXArray
    ) -> Qwen4ExpertViewsTriple? {
        guard !training, Device.defaultDevice() == .gpu,
              let triple = residentMACaQTriple(),
              Self.supportsResidentQ3Triple(triple),
              let upPacked = Self.extractResidentPacked(triple.up),
              let gatePacked = Self.extractResidentPacked(triple.gate),
              let downPacked = Self.extractResidentPacked(triple.down)
        else { return nil }
        let candidate = ResidentQ3Candidate(
            upLayer: triple.up, gateLayer: triple.gate, downLayer: triple.down,
            up: upPacked, gate: gatePacked, down: downPacked
        )
        guard Self.matchesResidentQ3Geometry(candidate, routerShape: gate.shape) else { return nil }
        let slotMap = slotMapProvider(upPacked.weight.dim(0))
        return Qwen4ExpertViewsTriple(
            up: Qwen4ExpertProjView(slotMap: slotMap, preScale: triple.up.preScale, packed: upPacked),
            gate: Qwen4ExpertProjView(slotMap: slotMap, preScale: triple.gate.preScale, packed: gatePacked),
            down: Qwen4ExpertProjView(slotMap: slotMap, preScale: triple.down.preScale, packed: downPacked)
        )
    }

    private static func supportsResidentQ3Triple(
        _ triple: (up: MACaQSwitchLinear, gate: MACaQSwitchLinear, down: MACaQSwitchLinear)
    ) -> Bool {
        for layer in [triple.up, triple.gate, triple.down] {
            guard layer.bits == 3, layer.groupSize == 64, layer.mode == .affine,
                  layer.hadamardBlock == 64, layer.biases != nil,
                  layer.levels == nil, layer.codebook == nil
            else { return false }
        }
        return true
    }

    private struct ResidentQ3Candidate {
        let upLayer: MACaQSwitchLinear
        let gateLayer: MACaQSwitchLinear
        let downLayer: MACaQSwitchLinear
        let up: MACaQPackedWeights
        let gate: MACaQPackedWeights
        let down: MACaQPackedWeights
    }

    private static let supportedResidentFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static func matchesResidentQ3Geometry(
        _ c: ResidentQ3Candidate,
        routerShape: (Int, Int)
    ) -> Bool {
        guard hasValidQ3RankAndWeightDType(c) else { return false }
        let numExperts = c.up.weight.dim(0)
        let kIn = c.up.scales.dim(2) * 64
        guard numExperts >= 8, numExperts == routerShape.0,
              kIn >= 64, kIn <= 2048, kIn.isMultiple(of: 64), kIn == routerShape.1
        else { return false }
        return hasMatchingQ3Shapes(c, experts: numExperts, kIn: kIn)
            && hasMatchingQ3DTypesAndPreScales(c, experts: numExperts, kIn: kIn)
    }

    private static func hasValidQ3RankAndWeightDType(_ c: ResidentQ3Candidate) -> Bool {
        for packed in [c.up, c.gate, c.down] {
            guard packed.weight.ndim == 3, packed.weight.dtype == .uint32,
                  packed.scales.ndim == 3, packed.biases?.ndim == 3
            else { return false }
        }
        return true
    }

    private static func hasMatchingQ3Shapes(
        _ c: ResidentQ3Candidate,
        experts: Int,
        kIn: Int
    ) -> Bool {
        let upW = [experts, 512, (kIn * 3) / 32]
        let upS = [experts, 512, kIn / 64]
        let dnW = [experts, kIn, 48]
        let dnS = [experts, kIn, 8]
        let upShapes = [c.up.weight.shape, c.gate.weight.shape]
        let upScaleShapes = [c.up.scales.shape, c.gate.scales.shape, c.up.biases?.shape ?? [], c.gate.biases?.shape ?? []]
        let dnScaleShapes = [c.down.scales.shape, c.down.biases?.shape ?? []]
        return upShapes.allSatisfy { $0 == upW }
            && upScaleShapes.allSatisfy { $0 == upS }
            && c.down.weight.shape == dnW
            && dnScaleShapes.allSatisfy { $0 == dnS }
    }

    private static func hasMatchingQ3DTypesAndPreScales(
        _ c: ResidentQ3Candidate,
        experts: Int,
        kIn: Int
    ) -> Bool {
        let upDType = c.up.scales.dtype
        let dnDType = c.down.scales.dtype
        let upDTypes = [c.gate.scales.dtype, c.up.biases?.dtype, c.gate.biases?.dtype]
        let preOK = c.upLayer.preScale.ndim == c.gateLayer.preScale.ndim
            && c.upLayer.preScale.dtype == c.gateLayer.preScale.dtype
            && [upDType, dnDType, c.upLayer.preScale.dtype, c.downLayer.preScale.dtype]
                .allSatisfy { supportedResidentFloatDTypes.contains($0) }
        let preShapesOK = validResidentPreScale(c.upLayer.preScale, experts: experts, width: kIn)
            && validResidentPreScale(c.gateLayer.preScale, experts: experts, width: kIn)
            && validResidentPreScale(c.downLayer.preScale, experts: experts, width: 512)
        return preOK && preShapesOK && c.down.biases?.dtype == dnDType && upDTypes.allSatisfy { $0 == upDType }
    }

    private static func extractResidentPacked(_ layer: MACaQSwitchLinear) -> MACaQPackedWeights? {
        let params = layer.parameters()
        let hasBias: Bool = if case .value(_)? = params["bias"] { true } else { false }
        guard case .value(let weight)? = params["weight"],
              !hasBias,
              weight.ndim == 3,
              let biases = layer.biases
        else { return nil }
        return MACaQPackedWeights(weight: weight, scales: layer.scales, biases: biases)
    }

    private static func validResidentPreScale(_ preScale: MLXArray, experts: Int, width: Int) -> Bool {
        (preScale.ndim == 1 && preScale.dim(0) == width)
            || (preScale.ndim == 2 && preScale.dim(0) >= experts && preScale.dim(1) == width)
    }
}

extension Qwen4ExpSparseMoeBlock {
    package func residentMoEPure(
        _ x: MLXArray,
        views: Qwen4ExpertViewsTriple
    ) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1 else { return nil }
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
        return runResidentTierB2(x: x, indices: indices, weights: weights, views: views)
    }

    package func residentFusedDecodeForward(
        _ x: MLXArray,
        indices: MLXArray,
        weights: MLXArray
    ) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu,
              x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1,
              indices.size < 64,
              let views = residentExpertViews(slotMapProvider: { n in
                  MLXArray((0 ..< n).map(Int32.init), [n])
              })
        else { return nil }
        return runResidentTierB2(x: x, indices: indices, weights: weights, views: views)
    }

    package func residentFusedVerifyForward(
        _ x: MLXArray,
        indices: MLXArray,
        weights: MLXArray
    ) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu,
              x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 2, x.dim(1) <= 16,
              let views = residentExpertViews(slotMapProvider: { n in
                  MLXArray((0 ..< n).map(Int32.init), [n])
              })
        else { return nil }
        let flatIndices = indices.asType(.int32)
        eval(flatIndices)
        let routed = flatIndices.asArray(Int32.self).map(Int.init)
        guard routed.count == x.dim(1) * topK else { return nil }
        let numExperts = views.up.packed.weight.dim(0)
        guard let plan = Qwen4VerifyExpertGroupPlan.build(
            routed: routed, topK: topK, numExperts: numExperts,
            slots: { expId in
                guard expId >= 0, expId < numExperts else { return nil }
                return Qwen4VerifyExpertSlots(up: expId, gate: expId, down: expId)
            }
        ),
        let act = Qwen4VerifyMoEKernels.upGateQ3SiluGrouped(Qwen4VerifyUpGateInputs(
            x: x, plan: plan,
            upPreScale: views.up.preScale, gatePreScale: views.gate.preScale,
            up: views.up.packed, gate: views.gate.packed
        )),
        let flat = Qwen4VerifyMoEKernels.downQ3GroupedFlat(Qwen4VerifyDownInputs(
            act: act, plan: plan,
            preScale: views.down.preScale, down: views.down.packed,
            steps: x.dim(1), topK: topK
        ))
        else { return nil }
        let ye = flat.reshaped(1, x.dim(1), topK, views.down.packed.weight.dim(1))
        return reduceResidentVerifyOutput(x: x, expertOut: ye, weights: weights)
    }

    private func runResidentTierB2(
        x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        views: Qwen4ExpertViewsTriple
    ) -> MLXArray? {
        guard let upGate = Qwen4TierB2Kernels.moeUpGateQ3Silu(Qwen4MoEUpGateInputs(
            x: x, expertIndices: indices, up: views.up, gate: views.gate
        )) else { return nil }
        let sharedInputs = computeSharedExpertInputs(x)
        guard let down = Qwen4TierB2Kernels.moeDownQ3ReduceAct(Qwen4MoEDownActInputs(
            act: upGate.act,
            expertIndices: indices,
            routerWeights: weights,
            down: views.down,
            shared: sharedInputs
        )) else { return nil }
        return down.out
    }

    private func reduceResidentVerifyOutput(
        x: MLXArray,
        expertOut: MLXArray,
        weights: MLXArray
    ) -> MLXArray {
        let sharedOut = sharedExpert?(x)
        let sharedGateLogit = sharedOut != nil ? sharedExpertGate?(x) : nil
        if let fused = Qwen4FusedOps.moeReduceAddSharedGPU(
            expertOut: expertOut, weights: weights, sharedOut: sharedOut, sharedGate: sharedGateLogit
        ) {
            return fused
        }
        let sum = (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        guard let sharedOut else { return sum }
        if let sharedGateLogit {
            return sum + sigmoid(sharedGateLogit.asType(.float32)).asType(sharedOut.dtype) * sharedOut
        }
        return sum + sharedOut
    }
}

extension Qwen4ExpTextModel {
    func forwardSingleTokenResidentCompiled(_ inputs: Qwen4ResidentDecodeInputs) -> MLXArray? {
        guard !training,
              Device.defaultDevice() == .gpu,
              let cache = inputs.cache,
              cache.count >= layers.count,
              resolveStreamingExpertStore() == nil,
              allGDNCachesInitialized(cache)
        else { return nil }
        var hyper = inputs.initialHyper
        var cursor = 0
        while cursor < layers.count {
            if cursor > 0, inputs.prefetchedPLELayers.contains(cursor) {
                flushPrefixBeforePLEPrefetch(hyper: hyper, cache: cache, beforeLayer: cursor)
            }
            let layer = layers[cursor]
            if layer.isLinear, layer.ple == nil {
                let runEnd = contiguousGDNRunEnd(from: cursor, prefetchedPLELayers: inputs.prefetchedPLELayers)
                if let next = runCompiledResidentGDNSegment(range: cursor ..< runEnd, hyper: hyper, cache: cache) {
                    hyper = next
                    cursor = runEnd
                    continue
                }
                hyper = layer(hyper, cos: inputs.cos, sin: inputs.sin, tokenIds: inputs.tokenIds, cache: cache[cursor], probe: nil)
                cursor += 1
                continue
            }
            if layer.isLinear {
                hyper = runResidentLinearLayerWithPLE(layer: layer, hyper: hyper, inputs: inputs, layerCache: cache[cursor], cache: cache)
                cursor += 1
                continue
            }
            hyper = runResidentQSALayer(layer: layer, hyper: hyper, inputs: inputs, layerCache: cache[cursor])
            cursor += 1
        }
        return hyper
    }

    private func allGDNCachesInitialized(_ cache: [KVCache]) -> Bool {
        for (idx, layer) in layers.enumerated() where layer.isLinear {
            guard let gdn = cache[idx] as? Qwen4GDNCache, gdn[0] != nil, gdn[1] != nil else {
                return false
            }
        }
        return true
    }

    private func contiguousGDNRunEnd(from start: Int, prefetchedPLELayers: Set<Int>) -> Int {
        var end = start + 1
        while end < layers.count {
            let next = layers[end]
            guard next.isLinear, next.ple == nil, !prefetchedPLELayers.contains(end) else { break }
            end += 1
        }
        return end
    }

    private func runResidentLinearLayerWithPLE(
        layer: Qwen4ExpDecoderLayer,
        hyper: MLXArray,
        inputs: Qwen4ResidentDecodeInputs,
        layerCache: KVCache,
        cache: [KVCache]
    ) -> MLXArray {
        let afterPLE = layer.applyPLE(hyper, tokenIds: inputs.tokenIds, dtype: hyper.dtype, cache: layerCache)
        if let next = runCompiledResidentGDNSegment(
            range: layer.layerIdx ..< (layer.layerIdx + 1), hyper: afterPLE, cache: cache
        ) {
            return next
        }
        guard let linearAttn = layer.linearAttn else { return afterPLE }
        let attnMix = layer.attnHyperConnection.mixRawInjection(afterPLE)
        let attnOut = linearAttn(attnMix.mixed, cache: layerCache, layerIdx: layer.layerIdx, probe: nil)
        guard let rawInj = attnMix.rawInjection else { return afterPLE }
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: afterPLE, sublayerOutput: attnOut, rawInjection: rawInj, hcCount: hcCount
        )
        return layer.applyMLP(afterAttn, probe: nil)
    }

    private func runResidentQSALayer(
        layer: Qwen4ExpDecoderLayer,
        hyper: MLXArray,
        inputs: Qwen4ResidentDecodeInputs,
        layerCache: KVCache
    ) -> MLXArray {
        guard let selfAttn = layer.selfAttn else {
            return layer(hyper, cos: inputs.cos, sin: inputs.sin, tokenIds: inputs.tokenIds, cache: layerCache, probe: nil)
        }
        let current = layer.applyPLE(hyper, tokenIds: inputs.tokenIds, dtype: hyper.dtype, cache: layerCache)
        let attnMix = layer.attnHyperConnection.mixRawInjection(current)
        let attnOut = selfAttn(attnMix.mixed, cos: inputs.cos, sin: inputs.sin, cache: layerCache, layerIdx: layer.layerIdx, probe: nil)
        guard let rawInj = attnMix.rawInjection else { return current }
        if let compiled = runCompiledResidentQSAPostStep(
            layerIdx: layer.layerIdx, current: current, attnOut: attnOut, rawInjection: rawInj
        ) {
            return compiled
        }
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: current, sublayerOutput: attnOut, rawInjection: rawInj, hcCount: hcCount
        )
        return layer.applyMLP(afterAttn, probe: nil)
    }
}

private extension Qwen4ExpTextModel {
    func runCompiledResidentGDNSegment(
        range: Range<Int>,
        hyper: MLXArray,
        cache: [KVCache]
    ) -> MLXArray? {
        guard let step = residentDecode.segmentCompiled(for: range, build: {
            buildCompiledResidentGDNSegment(range: range)
        }) else { return nil }
        var args: [MLXArray] = [hyper]
        args.reserveCapacity(1 + range.count * 2)
        for idx in range {
            guard let gdn = cache[idx] as? Qwen4GDNCache,
                  let conv = gdn[0], let rec = gdn[1]
            else { return nil }
            args.append(conv)
            args.append(rec)
        }
        let outputs = step(args)
        guard outputs.count == 1 + range.count * 2 else { return nil }
        residentDecode.recordSegmentExecution()
        for (offset, idx) in range.enumerated() {
            guard let gdn = cache[idx] as? Qwen4GDNCache else { return nil }
            if !gdn.hasCheckpoints {
                gdn.resetCheckpoints(savingCurrent: true)
            }
            gdn[0] = outputs[1 + offset * 2]
            gdn[1] = outputs[2 + offset * 2]
            gdn.advance(1)
            gdn.pushCheckpoint()
        }
        return outputs[0]
    }

    func runCompiledResidentQSAPostStep(
        layerIdx: Int,
        current: MLXArray,
        attnOut: MLXArray,
        rawInjection: MLXArray
    ) -> MLXArray? {
        guard let step = residentDecode.qsaPostCompiled(for: layerIdx, build: {
            buildCompiledResidentQSAPostStep(layerIdx: layerIdx)
        }) else { return nil }
        let outputs = step([current, attnOut, rawInjection])
        if outputs.first != nil {
            residentDecode.recordQSAPostExecution()
        }
        return outputs.first
    }

    func buildCompiledResidentGDNSegment(range: Range<Int>) -> (([MLXArray]) -> [MLXArray])? {
        var traceWeights: [MLXArray] = []
        var layerSlotMaps: [MLXArray?] = []
        layerSlotMaps.reserveCapacity(range.count)
        for idx in range {
            let layer = layers[idx]
            guard let linearAttn = layer.linearAttn,
                  linearAttn.supportsFusedConvKernel,
                  layer.attnHyperConnection.blockInjectWeight != nil,
                  layer.mlpHyperConnection.blockInjectWeight != nil,
                  layer.mlp is Qwen4ExpSparseMoeBlock || layer.mlp is Qwen4MLP
            else { return nil }
            let mods: [Module] = [layer.attnHyperConnection, linearAttn, layer.mlpHyperConnection, layer.mlp]
            guard !Qwen4ExpDecoderLayer.hasUntraced(mods) else { return nil }
            traceWeights.append(contentsOf: mods.flatMap { $0.innerState() })
            let slotMap = (layer.mlp as? Qwen4ExpSparseMoeBlock)?.residentExpertViews(slotMapProvider: { n in
                residentDecode.identitySlotMap(numExperts: n)
            })?.up.slotMap
            if let slotMap { traceWeights.append(slotMap) }
            layerSlotMaps.append(slotMap)
        }
        return MLX.compile(inputs: [traceWeights]) { [unowned self] args in
            var h = args[0]
            var nextStates: [MLXArray] = []
            nextStates.reserveCapacity(range.count * 2)
            for (offset, idx) in range.enumerated() {
                let layer = self.layers[idx]
                guard let linearAttn = layer.linearAttn else { return [] }
                let attnMix = layer.attnHyperConnection.mixRawInjection(h)
                guard let rawAttnInj = attnMix.rawInjection,
                      let gdn = linearAttn.compiledSingleTokenStep(
                          attnMix.mixed, convState: args[1 + offset * 2], recState: args[2 + offset * 2]
                      )
                else { return [] }
                let afterAttn = Qwen4GatedResidual.combineRaw(
                    hyperInput: h, sublayerOutput: gdn.out, rawInjection: rawAttnInj, hcCount: layer.hcCount
                )
                let mlpMix = layer.mlpHyperConnection.mixRawInjection(afterAttn)
                guard let rawMlpInj = mlpMix.rawInjection else { return [] }
                let mlpOut = self.forwardResidentMLPInTrace(
                    layer: layer, input: mlpMix.mixed, slotMap: layerSlotMaps[offset]
                )
                h = Qwen4GatedResidual.combineRaw(
                    hyperInput: afterAttn, sublayerOutput: mlpOut, rawInjection: rawMlpInj, hcCount: layer.hcCount
                )
                nextStates.append(gdn.nextConv)
                nextStates.append(gdn.nextRec)
            }
            return [h] + nextStates
        }
    }

    func buildCompiledResidentQSAPostStep(layerIdx: Int) -> (([MLXArray]) -> [MLXArray])? {
        let layer = layers[layerIdx]
        guard layer.mlpHyperConnection.blockInjectWeight != nil,
              layer.mlp is Qwen4ExpSparseMoeBlock || layer.mlp is Qwen4MLP
        else { return nil }
        let mods: [Module] = [layer.mlpHyperConnection, layer.mlp]
        guard !Qwen4ExpDecoderLayer.hasUntraced(mods) else { return nil }
        var traceWeights = mods.flatMap { $0.innerState() }
        let slotMap = (layer.mlp as? Qwen4ExpSparseMoeBlock)?.residentExpertViews(slotMapProvider: { n in
            residentDecode.identitySlotMap(numExperts: n)
        })?.up.slotMap
        if let slotMap { traceWeights.append(slotMap) }
        return MLX.compile(inputs: [traceWeights]) { [unowned self, unowned layer] args in
            let afterAttn = Qwen4GatedResidual.combineRaw(
                hyperInput: args[0], sublayerOutput: args[1], rawInjection: args[2], hcCount: layer.hcCount
            )
            let mlpMix = layer.mlpHyperConnection.mixRawInjection(afterAttn)
            guard let rawMlpInj = mlpMix.rawInjection else { return [] }
            let mlpOut = self.forwardResidentMLPInTrace(layer: layer, input: mlpMix.mixed, slotMap: slotMap)
            let nextHyper = Qwen4GatedResidual.combineRaw(
                hyperInput: afterAttn, sublayerOutput: mlpOut, rawInjection: rawMlpInj, hcCount: layer.hcCount
            )
            return [nextHyper]
        }
    }

    func forwardResidentMLPInTrace(
        layer: Qwen4ExpDecoderLayer,
        input: MLXArray,
        slotMap: MLXArray?
    ) -> MLXArray {
        if let slotMap,
           let moe = layer.mlp as? Qwen4ExpSparseMoeBlock,
           let views = moe.residentExpertViews(slotMapProvider: { _ in slotMap }),
           let fused = moe.residentMoEPure(input, views: views)
        {
            return fused
        }
        return Qwen4ForwardProbe.forwardMLP(layer.mlp, input: input, layerIdx: layer.layerIdx, probe: nil)
    }
}
