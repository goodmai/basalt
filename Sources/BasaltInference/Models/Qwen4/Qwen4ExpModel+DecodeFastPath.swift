import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private enum Qwen4CacheSnapshot {
    case gdn(Qwen4GDNCache, Qwen4GDNCache.DecodeSnapshot)
    case qsa(Qwen4QSACache, Qwen4QSACache.DecodeSnapshot)

    static func capture(_ cache: KVCache?) -> Qwen4CacheSnapshot? {
        if let gdn = cache as? Qwen4GDNCache {
            return .gdn(gdn, gdn.takeDecodeSnapshot())
        }
        if let qsa = cache as? Qwen4QSACache {
            return .qsa(qsa, qsa.takeDecodeSnapshot())
        }
        return nil
    }

    func restore() {
        switch self {
        case .gdn(let cache, let snap):
            cache.restoreDecodeSnapshot(snap)
        case .qsa(let cache, let snap):
            cache.restoreDecodeSnapshot(snap)
        }
    }
}

private struct OptimisticMoERecord {
    let layerIdx: Int
    let group: Int
    let topK: Int
    let routed: MLXArray
    let missed: MLXArray
}

private struct OptimisticWindowContext {
    let cos: MLXArray
    let sin: MLXArray
    let tokenIds: MLXArray?
    let cache: [KVCache]
    let store: ExpertStore
    let allFullyResident: Bool
}

private struct OptimisticWindowRun {
    let hyper: MLXArray
    let layerInputs: [MLXArray]
    let snapshots: [Qwen4CacheSnapshot?]
    let records: [OptimisticMoERecord]
    let end: Int
}

extension Qwen4ExpTextModel {
    func forwardSingleTokenOptimistic(
        initialHyper: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        tokenIds: MLXArray?,
        cache: [KVCache]?
    ) -> MLXArray? {
        guard !training,
              let cache,
              cache.count >= layers.count,
              let store = resolveStreamingExpertStore(),
              !store.routingSteering.isActive
        else { return nil }
        store.prepareForOptimisticDecode()
        let allResident = store.allGroupsFullyResident
        let ctx = OptimisticWindowContext(
            cos: cos,
            sin: sin,
            tokenIds: tokenIds,
            cache: cache,
            store: store,
            allFullyResident: allResident
        )
        var hyper = initialHyper
        var cursor = 0
        var preloadedLayer = -1
        while cursor < layers.count {
            let winLen = store.optimisticTracker.recommendedWindow(
                remainingLayers: layers.count - cursor,
                allFullyResident: allResident
            )
            if !allResident && winLen == 1 {
                let beforeMisses = store.stats.misses
                hyper = layers[cursor](
                    hyper, cos: cos, sin: sin, tokenIds: tokenIds, cache: cache[cursor], probe: nil
                )
                store.optimisticTracker.observe(hadMiss: store.stats.misses > beforeMisses, cleanLayers: 1)
                cursor += 1
                preloadedLayer = -1
                continue
            }
            let run = runOptimisticWindow(from: cursor, limit: min(layers.count, cursor + winLen), hyper: hyper, ctx: ctx)
            let next = advanceOptimisticWindow(run: run, cursor: cursor, preloadedLayer: &preloadedLayer, ctx: ctx)
            hyper = next.hyper
            cursor = next.cursor
        }
        return hyper
    }

    private func advanceOptimisticWindow(
        run: OptimisticWindowRun,
        cursor: Int,
        preloadedLayer: inout Int,
        ctx: OptimisticWindowContext
    ) -> (hyper: MLXArray, cursor: Int) {
        if run.records.isEmpty {
            var hyper = run.hyper
            var nextCursor = run.end
            if nextCursor < layers.count {
                hyper = layers[nextCursor](
                    hyper, cos: ctx.cos, sin: ctx.sin, tokenIds: ctx.tokenIds, cache: ctx.cache[nextCursor], probe: nil
                )
                nextCursor += 1
                preloadedLayer = -1
            }
            return (hyper, nextCursor)
        }
        if ctx.allFullyResident {
            recordFullyResidentHits(records: run.records, store: ctx.store)
            preloadedLayer = -1
            return (run.hyper, run.end)
        }
        return settlePartialWindow(run: run, start: cursor, preloadedLayer: &preloadedLayer, ctx: ctx)
    }

    private func resolveStreamingExpertStore() -> ExpertStore? {
        for layer in layers {
            guard let moe = layer.mlp as? Qwen4ExpSparseMoeBlock else { continue }
            let kids = moe.switchMLP.children()
            if case .value(let mod)? = kids["up_proj"],
               let streamed = mod as? MACaQStreamedSwitchLinear
            {
                return streamed.store
            }
            return nil
        }
        return nil
    }

    private func runOptimisticWindow(
        from start: Int,
        limit: Int,
        hyper initialHyper: MLXArray,
        ctx: OptimisticWindowContext
    ) -> OptimisticWindowRun {
        var hyper = initialHyper
        var layerInputs: [MLXArray] = []
        var snapshots: [Qwen4CacheSnapshot?] = []
        var records: [OptimisticMoERecord] = []
        let count = limit - start
        layerInputs.reserveCapacity(count)
        snapshots.reserveCapacity(count)
        records.reserveCapacity(count)
        var end = start
        for idx in start ..< limit {
            let layer = layers[idx]
            let layerCache = ctx.cache[idx]
            let snap = Qwen4CacheSnapshot.capture(layerCache)
            if !ctx.allFullyResident, snap == nil, layer.mlp is Qwen4ExpSparseMoeBlock {
                break
            }
            layerInputs.append(hyper)
            snapshots.append(snap)
            guard let step = layer.optimisticSingleTokenForward(
                hyper,
                cos: ctx.cos,
                sin: ctx.sin,
                tokenIds: ctx.tokenIds,
                cache: layerCache,
                store: ctx.store
            ) else {
                snap?.restore()
                _ = layerInputs.popLast()
                _ = snapshots.popLast()
                break
            }
            hyper = step.hyper
            if let rec = step.record {
                records.append(rec)
            }
            end = idx + 1
        }
        return OptimisticWindowRun(
            hyper: hyper,
            layerInputs: layerInputs,
            snapshots: snapshots,
            records: records,
            end: end
        )
    }

    private func recordFullyResidentHits(records: [OptimisticMoERecord], store: ExpertStore) {
        for rec in records {
            let modCount = store.groups[rec.group].modules.count
            store.stats.hits += modCount * rec.topK
        }
    }
}

private extension Qwen4ExpTextModel {
    func settlePartialWindow(
        run: OptimisticWindowRun,
        start: Int,
        preloadedLayer: inout Int,
        ctx: OptimisticWindowContext
    ) -> (hyper: MLXArray, cursor: Int) {
        let missedAll = concatenated(run.records.map(\.missed), axis: 0)
        let routedAll = concatenated(run.records.map(\.routed), axis: 0)
        var toEval: [MLXArray] = [missedAll, routedAll, run.hyper]
        toEval.append(contentsOf: run.layerInputs)
        eval(toEval)
        let missedHost = missedAll.asArray(Int32.self)
        let routedHost = routedAll.asArray(Int32.self)
        if let badOffset = missedHost.firstIndex(where: { $0 != 0 }) {
            return handleWindowMiss(
                badOffset: badOffset,
                routedHost: routedHost,
                run: run,
                start: start,
                preloadedLayer: &preloadedLayer,
                ctx: ctx
            )
        }
        commitHits(records: run.records, count: run.records.count, routedHost: routedHost, skipLayer: preloadedLayer, store: ctx.store)
        ctx.store.optimisticTracker.observe(hadMiss: false, cleanLayers: run.end - start)
        preloadedLayer = -1
        return (run.hyper, run.end)
    }

    func handleWindowMiss(
        badOffset: Int,
        routedHost: [Int32],
        run: OptimisticWindowRun,
        start: Int,
        preloadedLayer: inout Int,
        ctx: OptimisticWindowContext
    ) -> (hyper: MLXArray, cursor: Int) {
        let missRecIdx = locateRecordIndex(offset: badOffset, records: run.records)
        let missRec = run.records[missRecIdx]
        let missLayer = missRec.layerIdx
        commitHits(records: run.records, count: missRecIdx, routedHost: routedHost, skipLayer: preloadedLayer, store: ctx.store)
        for idx in missLayer ..< run.end {
            run.snapshots[idx - start]?.restore()
        }
        let replayInput = run.layerInputs[missLayer - start]
        ctx.store.optimisticTracker.observe(hadMiss: true, cleanLayers: missLayer - start)
        let missRouted = sliceRouted(records: run.records, index: missRecIdx, routedHost: routedHost)
        if preloadedLayer != missLayer, ctx.store.preloadGroupForMiss(group: missRec.group, routed: missRouted) {
            preloadedLayer = missLayer
            return (replayInput, missLayer)
        }
        let synced = layers[missLayer](
            replayInput,
            cos: ctx.cos,
            sin: ctx.sin,
            tokenIds: ctx.tokenIds,
            cache: ctx.cache[missLayer],
            probe: nil
        )
        preloadedLayer = -1
        return (synced, missLayer + 1)
    }

    func locateRecordIndex(offset: Int, records: [OptimisticMoERecord]) -> Int {
        var acc = 0
        for (idx, rec) in records.enumerated() {
            if offset < acc + rec.topK { return idx }
            acc += rec.topK
        }
        return max(0, records.count - 1)
    }

    func sliceRouted(records: [OptimisticMoERecord], index: Int, routedHost: [Int32]) -> [Int] {
        var offset = 0
        for i in 0 ..< index { offset += records[i].topK }
        let count = records[index].topK
        var out: [Int] = []
        out.reserveCapacity(count)
        for j in 0 ..< count { out.append(Int(routedHost[offset + j])) }
        return out
    }

    func commitHits(
        records: [OptimisticMoERecord],
        count: Int,
        routedHost: [Int32],
        skipLayer: Int,
        store: ExpertStore
    ) {
        var offset = 0
        for idx in 0 ..< count {
            let rec = records[idx]
            if rec.layerIdx != skipLayer {
                var routed: [Int] = []
                routed.reserveCapacity(rec.topK)
                for j in 0 ..< rec.topK { routed.append(Int(routedHost[offset + j])) }
                store.recordOptimisticLayerHits(group: rec.group, routed: routed)
            }
            offset += rec.topK
        }
    }
}

extension Qwen4ExpDecoderLayer {
    fileprivate func optimisticSingleTokenForward(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        tokenIds: MLXArray?,
        cache: KVCache?,
        store: ExpertStore
    ) -> (hyper: MLXArray, record: OptimisticMoERecord?)? {
        let moe = mlp as? Qwen4ExpSparseMoeBlock
        if let moe {
            guard moe.canRunOptimisticDecode(store: store) else { return nil }
        }
        let current = applyOptimisticPLE(hyperStates, tokenIds: tokenIds, cache: cache)
        if let moe,
           let views = moe.resolveExpertViews(store: store, dtype: current.dtype),
           let group = moe.expertGroupIndex(store: store)
        {
            if let gdnCache = cache as? Qwen4GDNCache,
               let compiled = runCompiledGDNStep(current: current, gdnCache: gdnCache, moe: moe, views: views)
            {
                let rec = OptimisticMoERecord(
                    layerIdx: layerIdx, group: group, topK: moe.topK,
                    routed: compiled.routed, missed: compiled.missed
                )
                return (compiled.hyper, rec)
            }
            if let selfAttn {
                let attnMix = attnHyperConnection.mixRawInjection(current)
                let attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: nil)
                if let rawInj = attnMix.rawInjection,
                   let compiled = runCompiledQSAPostStep(
                       current: current, attnOut: attnOut, rawInjection: rawInj, moe: moe, views: views
                   )
                {
                    let rec = OptimisticMoERecord(
                        layerIdx: layerIdx, group: group, topK: moe.topK,
                        routed: compiled.routed, missed: compiled.missed
                    )
                    return (compiled.hyper, rec)
                }
            }
        }
        return optimisticEagerFallback(current: current, cos: cos, sin: sin, cache: cache, store: store)
    }

    private func applyOptimisticPLE(
        _ hyperStates: MLXArray,
        tokenIds: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        if let engramPLE = ple as? Qwen4MoePLEBlock, let tokenIds {
            if let gdnCache = cache as? Qwen4GDNCache, !gdnCache.hasCheckpoints {
                gdnCache.resetCheckpoints(savingCurrent: true)
            }
            return hyperStates + engramPLE(hyperStates, tokenIds: tokenIds, cache: cache)
        }
        if let legacyPLE = ple as? Qwen4ExpPLEBlock, let tokenIds {
            let pleHistory = (cache as? any Qwen4PLEHistoryCache)?.pleHistory
            let prev = legacyPLE.hasAttachedRowStore ? (pleHistory?.rows ?? []) : []
            let gpuHist = legacyPLE.hasAttachedRowStore ? nil : pleHistory?.gpuHistoryArray()
            return hyperStates + MLX.tiled(legacyPLE(tokenIds, previousTokens: prev, gpuHistory: gpuHist, dtype: hyperStates.dtype), repetitions: [1, 1, hcCount])
        }
        return hyperStates
    }

    private func optimisticEagerFallback(
        current: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        store: ExpertStore
    ) -> (hyper: MLXArray, record: OptimisticMoERecord?)? {
        let attnMix = attnHyperConnection.mixRawInjection(current)
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache, layerIdx: layerIdx, probe: nil)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: nil)
        } else {
            return nil
        }
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: current, sublayerOutput: attnOut,
            rawInjection: attnMix.rawInjection!, hcCount: hcCount
        )
        let mlpMix = mlpHyperConnection.mixRawInjection(afterAttn)
        let mlpOut: MLXArray
        var record: OptimisticMoERecord? = nil
        if let moe = mlp as? Qwen4ExpSparseMoeBlock {
            guard let views = moe.resolveExpertViews(store: store, dtype: mlpMix.mixed.dtype),
                  let group = moe.expertGroupIndex(store: store),
                  let opt = moe.optimisticMoEPure(mlpMix.mixed, views: views)
            else { return nil }
            mlpOut = opt.out
            record = OptimisticMoERecord(
                layerIdx: layerIdx, group: group, topK: moe.topK,
                routed: opt.routed, missed: opt.missed
            )
        } else {
            mlpOut = Qwen4ForwardProbe.forwardMLP(mlp, input: mlpMix.mixed, layerIdx: layerIdx, probe: nil)
        }
        let out = Qwen4GatedResidual.combineRaw(
            hyperInput: afterAttn, sublayerOutput: mlpOut,
            rawInjection: mlpMix.rawInjection!, hcCount: hcCount
        )
        return (out, record)
    }
}

extension Qwen4ExpSparseMoeBlock {
    package func fusedSyncUpGateDown(
        x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        shared: Qwen4DecodeKernels.MoESharedInputs?
    ) -> MLXArray? {
        guard let triple = streamedMACaQTriple() else { return nil }
        let store = triple.up.store
        let group = store.groupIndex(module: triple.up.module)
        guard store.supportsOptimisticDecode(forGroup: group, topK: topK),
              Self.supportsFusedUpGateQ3(triple.up, topK: topK),
              Self.supportsFusedUpGateQ3(triple.gate, topK: topK),
              triple.down.supportsFusedDownReduce(topK: topK)
        else { return nil }
        let prepared = store.evaluateIndicesWithLookahead(group: group, x: x, indices: indices)
        guard store.preloadGroupForMiss(group: group, routed: prepared.routed),
              let views = resolveExpertViews(store: store, dtype: x.dtype),
              let upGate = Qwen4TierB2Kernels.moeUpGateQ3Silu(Qwen4MoEUpGateInputs(
                  x: x, expertIndices: indices, up: views.up, gate: views.gate
              )),
              let down = Qwen4TierB2Kernels.moeDownQ3ReduceAct(Qwen4MoEDownActInputs(
                  act: upGate.act, expertIndices: indices, routerWeights: weights,
                  down: views.down, shared: shared
              ))
        else { return nil }
        store.observePrediction(on: store.groups[group], actual: prepared.routed)
        store.scheduleLookaheadPrefetches(prepared.predictions)
        return down.out
    }

    func expertGroupIndex(store: ExpertStore) -> Int? {
        guard let triple = streamedMACaQTriple() else { return nil }
        return store.groupIndex(module: triple.up.module)
    }

    func resolveExpertViews(store: ExpertStore, dtype: DType) -> Qwen4ExpertViewsTriple? {
        guard let triple = streamedMACaQTriple(),
              let up = Self.makeExpertProjView(triple.up, store: store, dtype: dtype),
              let gate = Self.makeExpertProjView(triple.gate, store: store, dtype: dtype),
              let down = Self.makeExpertProjView(triple.down, store: store, dtype: dtype)
        else { return nil }
        return Qwen4ExpertViewsTriple(up: up, gate: gate, down: down)
    }

    func optimisticMoEPure(
        _ x: MLXArray,
        views: Qwen4ExpertViewsTriple
    ) -> (out: MLXArray, routed: MLXArray, missed: MLXArray)? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1 else { return nil }
        let rawLogits = gate(x)
        guard FusedMoERouterKernel.supports(rawLogits, k: topK) else { return nil }
        let routed = FusedMoERouterKernel.route(
            rawLogits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
        )
        guard let upGate = Qwen4TierB2Kernels.moeUpGateQ3Silu(Qwen4MoEUpGateInputs(
            x: x, expertIndices: routed.indices, up: views.up, gate: views.gate
        )) else { return nil }
        let sharedInputs = computeSharedExpertInputs(x)
        guard let down = Qwen4TierB2Kernels.moeDownQ3ReduceAct(Qwen4MoEDownActInputs(
            act: upGate.act,
            expertIndices: routed.indices,
            routerWeights: routed.weights,
            down: views.down,
            shared: sharedInputs
        )) else { return nil }
        return (down.out, routed.indices.reshaped(topK), maximum(upGate.missed, down.missed))
    }

    fileprivate func canRunOptimisticDecode(store: ExpertStore) -> Bool {
        guard !training, Device.defaultDevice() == .gpu,
              let triple = streamedMACaQTriple()
        else { return false }
        let group = store.groupIndex(module: triple.up.module)
        guard store.supportsOptimisticDecode(forGroup: group, topK: topK),
              triple.down.supportsFusedDownReduce(topK: topK),
              Self.supportsFusedUpGateQ3(triple.up, topK: topK),
              Self.supportsFusedUpGateQ3(triple.gate, topK: topK)
        else { return false }
        return true
    }

    private func computeSharedExpertInputs(_ x: MLXArray) -> Qwen4DecodeKernels.MoESharedInputs? {
        guard let sharedExpert else { return nil }
        if let fused = sharedExpert.fusedDecodeWithSharedGate(x, sharedGate: sharedExpertGate) {
            return Qwen4DecodeKernels.MoESharedInputs(output: fused.output, gate: fused.gateLogit)
        }
        let sharedOut = sharedExpert(x)
        let sharedGateLogit = sharedExpertGate?(x)
        return Qwen4DecodeKernels.MoESharedInputs(output: sharedOut, gate: sharedGateLogit)
    }

    private func streamedMACaQTriple() -> (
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

    private static func supportsFusedUpGateQ3(_ mod: MACaQStreamedSwitchLinear, topK: Int) -> Bool {
        let layout = mod.store.layouts[mod.module]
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
              macaq.codebook == nil, mod.sharedCodebook == nil,
              mod.store.modules[mod.module].table.capacity >= topK
        else { return false }
        return true
    }

    private static func makeExpertProjView(
        _ mod: MACaQStreamedSwitchLinear,
        store: ExpertStore,
        dtype: DType
    ) -> Qwen4ExpertProjView? {
        guard let arrays = store.slotArrays(module: mod.module),
              let scales = arrays.scales,
              let biases = arrays.biases
        else { return nil }
        let layout = store.layouts[mod.module]
        let preScale = arrays.preScale ?? mod.sharedPreScale ?? MLXArray.ones([layout.dimensions.input], dtype: dtype)
        guard arrays.preScale == nil else { return nil }
        let slotMap = store.gpuSlotMap(module: mod.module)
        let packed = MACaQPackedWeights(weight: arrays.weight, scales: scales, biases: biases)
        return Qwen4ExpertProjView(slotMap: slotMap, preScale: preScale, packed: packed)
    }
}
