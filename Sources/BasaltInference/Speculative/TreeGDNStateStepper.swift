import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct GDN2TreeLayerStates {
    package let qConv: MLXArray
    package let kConv: MLXArray
    package let vConv: MLXArray
    package let recStates: MLXArray

    package func commit(winnerNode: Int, committedCount: Int, into cache: ArraysCache) {
        cache[0] = contiguous(qConv[winnerNode ..< (winnerNode + 1), 0..., 0...])
        cache[1] = contiguous(kConv[winnerNode ..< (winnerNode + 1), 0..., 0...])
        cache[2] = contiguous(vConv[winnerNode ..< (winnerNode + 1), 0..., 0...])
        cache[3] = contiguous(recStates[winnerNode ..< (winnerNode + 1), 0..., 0..., 0...])
        cache.offset += committedCount
        cache.advance(committedCount)
    }
}

package struct HybridCacheCheckpoint {
    private enum Entry {
        case arrays(slots: [MLXArray?], offset: Int)
        case qwen4GDN(Qwen4GDNCache.DecodeSnapshot)
        case kvSimple(state: [MLXArray], offset: Int)
        case trimmable(offset: Int)
        case passthrough
    }

    private let entries: [Entry]

    private init(entries: [Entry]) {
        self.entries = entries
    }

    package static func capture(_ caches: [any KVCache]) -> HybridCacheCheckpoint {
        let entries = caches.map { cache -> Entry in
            if let q4 = cache as? Qwen4GDNCache {
                return .qwen4GDN(q4.takeDecodeSnapshot())
            }
            if let arrays = (cache as? NemotronMambaCache)?.inner ?? (cache as? ArraysCache) {
                let count = slotCount(for: arrays)
                let slots = (0 ..< count).map { arrays[$0].map { contiguous($0) } }
                return .arrays(slots: slots, offset: arrays.offset)
            }
            if cache is KVCacheSimple {
                let state = cache.state.map { contiguous($0) }
                return .kvSimple(state: state, offset: cache.offset)
            }
            if cache.isTrimmable {
                return .trimmable(offset: cache.offset)
            }
            return .passthrough
        }
        return HybridCacheCheckpoint(entries: entries)
    }

    package func restore(into caches: [any KVCache]) {
        for (cache, entry) in zip(caches, entries) {
            switch entry {
            case .arrays(let slots, let offset):
                guard let arrays = (cache as? NemotronMambaCache)?.inner ?? (cache as? ArraysCache) else { continue }
                for (index, value) in slots.enumerated() {
                    arrays[index] = value
                }
                arrays.offset = offset
                arrays.finalize()
                if let nemotron = cache as? NemotronMambaCache {
                    nemotron.resetCheckpoints(savingCurrent: true)
                }
            case .qwen4GDN(let snapshot):
                (cache as? Qwen4GDNCache)?.restoreDecodeSnapshot(snapshot)
            case .kvSimple(let state, let offset):
                if state.count == 2 {
                    var mutableCache = cache
                    mutableCache.state = state.map { $0[.ellipsis] }
                } else if cache.offset > offset, cache.isTrimmable {
                    cache.trim(cache.offset - offset)
                }
            case .trimmable(let offset):
                if cache.offset > offset {
                    cache.trim(cache.offset - offset)
                }
            case .passthrough:
                break
            }
        }
    }

    private static func slotCount(for arrays: ArraysCache) -> Int {
        if arrays is MambaCache {
            return 2
        }
        return arrays.metaState.first.flatMap(Int.init) ?? arrays.state.count
    }
}

package enum TreeGDNStateStepper {
    package static func stepLayer(
        _ layer: GatedDeltaNet2Attention,
        hidden: MLXArray,
        topology: DynamicTreeTopology,
        priorCache: ArraysCache?,
        useMetal: Bool = true
    ) -> (output: MLXArray, nodeStates: GDN2TreeLayerStates) {
        let batch = hidden.dim(0)
        let steps = hidden.dim(1)
        let dtype = hidden.dtype
        guard steps > 0 else {
            let emptyOut = MLXArray.zeros([batch, 0, hidden.dim(2)], dtype: dtype)
            let emptyConv = MLXArray.zeros([0, 0, 0], dtype: dtype)
            let emptyRec = MLXArray.zeros([0, layer.numHeads, layer.headVDim, layer.headDim], dtype: .float32)
            return (emptyOut, GDN2TreeLayerStates(qConv: emptyConv, kConv: emptyConv, vConv: emptyConv, recStates: emptyRec))
        }

        let (qOut, kOut, vOut, qStates, kStates, vStates) = projectAndConvTree(
            layer: layer,
            hidden: hidden,
            topology: topology,
            priorCache: priorCache
        )

        let q = BailingHybridKDAOps.l2Normalize(qOut.reshaped(batch, steps, layer.kvHeads, layer.headDim)) * layer.scale
        let k = BailingHybridKDAOps.l2Normalize(kOut.reshaped(batch, steps, layer.kvHeads, layer.headDim))
        let v = vOut.reshaped(batch, steps, layer.numHeads, layer.headVDim).asType(.float32)

        let aIn = layer.aProj(hidden).reshaped(batch, steps, layer.numHeads, layer.headDim).asType(.float32)
        let gLog = -MLX.exp(layer.aLog.asType(.float32)).reshaped(1, 1, layer.numHeads, 1)
            * softplus(aIn + layer.dtBias.asType(.float32))
        let eraseScale: Float = layer.allowNegEigval ? 2.0 : 1.0
        let erase = sigmoid(layer.bProj(hidden).reshaped(batch, steps, layer.numHeads, layer.headDim).asType(.float32)) * eraseScale
        let write = sigmoid(layer.wProj(hidden).reshaped(batch, steps, layer.numHeads, layer.headVDim).asType(.float32))

        let inputs = GatedDeltaNet2Inputs(
            q: q, k: k, v: v, gLog: gLog, erase: erase, write: write
        ).withBetaGuard(layer.betaGuard)

        let (recurrenceOut, recStates) = stepRecurrenceByDepth(
            inputs: inputs,
            priorRecState: priorCache?[3],
            topology: topology,
            useMetal: useMetal
        )

        let gate = silu(layer.gProj(hidden).reshaped(batch, steps, layer.numHeads, layer.headVDim).asType(.float32)).asType(dtype)
        let rawGated = layer.oNorm(recurrenceOut.asType(dtype)) * gate
        let output = layer.oProj(rawGated.reshaped(batch, steps, -1))
        let states = GDN2TreeLayerStates(qConv: qStates, kConv: kStates, vConv: vStates, recStates: recStates)
        return (output, states)
    }

    package static func stepShortConvTree(
        _ conv1d: BailingHybridShortConv1d,
        input: MLXArray,
        priorState: MLXArray?,
        topology: DynamicTreeTopology
    ) -> (out: MLXArray, nodeStates: MLXArray) {
        let nodeCount = topology.nodeCount
        let channels = input.dim(2)
        let kernelSize = conv1d.kernelSize
        let stateLen = max(0, kernelSize - 1)
        guard stateLen > 0 else {
            let out = silu(conv1d.conv(input))
            return (out, MLXArray.zeros([nodeCount, 0, channels], dtype: input.dtype))
        }

        let previous = priorState ?? MLXArray.zeros([1, stateLen, channels], dtype: input.dtype)
        let combined = concatenated([previous, input], axis: 1)
        let flat = combined[0]
        let ancTable = topology.convAncestors(kernelSize: kernelSize)

        var windowIndices: [Int32] = []
        var stateIndices: [Int32] = []
        windowIndices.reserveCapacity(nodeCount * kernelSize)
        stateIndices.reserveCapacity(nodeCount * stateLen)

        for node in 0 ..< nodeCount {
            let anc = ancTable[node]
            for idx in anc {
                windowIndices.append(Int32(stateLen + idx))
            }
            windowIndices.append(Int32(stateLen + node))
            for idx in anc.dropFirst() {
                stateIndices.append(Int32(stateLen + idx))
            }
            stateIndices.append(Int32(stateLen + node))
        }

        let windows = flat[MLXArray(windowIndices)].reshaped(nodeCount, kernelSize, channels)
        let out = silu(conv1d.conv(windows)).reshaped(1, nodeCount, channels)
        let nodeStates = contiguous(flat[MLXArray(stateIndices)].reshaped(nodeCount, stateLen, channels))
        return (out, nodeStates)
    }

    package static func stepRecurrenceByDepth(
        inputs: GatedDeltaNet2Inputs,
        priorRecState: MLXArray?,
        topology: DynamicTreeTopology,
        useMetal: Bool = true
    ) -> (output: MLXArray, nodeRecStates: MLXArray) {
        let nodeCount = topology.nodeCount
        let hv = inputs.v.dim(2)
        let dv = inputs.v.dim(3)
        let dk = inputs.k.dim(3)
        let rootParent = contiguous(
            (priorRecState ?? MLXArray.zeros([1, hv, dv, dk], dtype: .float32)).asType(.float32)
        )
        let qNodes = inputs.q[0]
        let kNodes = inputs.k[0]
        let vNodes = inputs.v[0]
        let gNodes = inputs.gLog[0]
        let eNodes = inputs.erase[0]
        let wNodes = inputs.write[0]

        var perNodeState = Array<MLXArray?>(repeating: nil, count: nodeCount)
        var orderedOuts: [MLXArray] = []
        var orderedNodes: [Int] = []
        orderedNodes.reserveCapacity(nodeCount)

        for (depth, nodes) in topology.depthBuckets().enumerated() where !nodes.isEmpty {
            let idxArr = MLXArray(nodes.map(Int32.init))
            let parentStates = depth == 0
                ? rootParent
                : concatenated(nodes.map { perNodeState[topology.parentOf[$0]] ?? rootParent }, axis: 0)
            let levelInputs = GatedDeltaNet2Inputs(
                q: qNodes[idxArr].expandedDimensions(axis: 1),
                k: kNodes[idxArr].expandedDimensions(axis: 1),
                v: vNodes[idxArr].expandedDimensions(axis: 1),
                gLog: gNodes[idxArr].expandedDimensions(axis: 1),
                erase: eNodes[idxArr].expandedDimensions(axis: 1),
                write: wNodes[idxArr].expandedDimensions(axis: 1)
            ).withBetaGuard(inputs.betaGuard)
            let (levelOut, levelState) = GatedDeltaNet2Ops.forward(
                levelInputs, state: parentStates, mask: nil, chunkSize: 1, useMetal: useMetal
            )
            orderedOuts.append(levelOut.squeezed(axis: 1))
            orderedNodes.append(contentsOf: nodes)
            for (row, node) in nodes.enumerated() {
                perNodeState[node] = levelState[row ..< (row + 1), 0..., 0..., 0...]
            }
        }

        var inverse = Array(repeating: 0, count: nodeCount)
        for (pos, node) in orderedNodes.enumerated() {
            inverse[node] = pos
        }
        let stackedOuts = orderedOuts.count == 1 ? orderedOuts[0] : concatenated(orderedOuts, axis: 0)
        let output = stackedOuts[MLXArray(inverse)].expandedDimensions(axis: 0)
        let nodeRecStates = contiguous(concatenated((0 ..< nodeCount).map { perNodeState[$0] ?? rootParent }, axis: 0))
        return (output, nodeRecStates)
    }

    package static func commitMambaBranch(
        _ branchCache: MambaCache,
        winningBranch: Int,
        acceptedCount: Int,
        totalPathLength: Int,
        into targetCache: MambaCache
    ) -> Bool {
        guard acceptedCount == totalPathLength else {
            return false
        }
        let row = winningBranch ..< (winningBranch + 1)
        if let conv = branchCache[0] {
            targetCache[0] = contiguous(conv[row, 0..., 0...])
        }
        if let rec = branchCache[1] {
            targetCache[1] = contiguous(rec[row, 0..., 0..., 0...])
        }
        targetCache.advance(acceptedCount)
        return true
    }

    private static func projectAndConvTree(
        layer: GatedDeltaNet2Attention,
        hidden: MLXArray,
        topology: DynamicTreeTopology,
        priorCache: ArraysCache?
    ) -> (qOut: MLXArray, kOut: MLXArray, vOut: MLXArray, qStates: MLXArray, kStates: MLXArray, vStates: MLXArray) {
        let qIn = layer.qProj(hidden)
        let kIn = layer.kProj(hidden)
        let vIn = layer.vProj(hidden)
        if layer.useShortConv, let qConv = layer.qConv1d, let kConv = layer.kConv1d, let vConv = layer.vConv1d {
            let (qOut, qStates) = stepShortConvTree(qConv, input: qIn, priorState: priorCache?[0], topology: topology)
            let (kOut, kStates) = stepShortConvTree(kConv, input: kIn, priorState: priorCache?[1], topology: topology)
            let (vOut, vStates) = stepShortConvTree(vConv, input: vIn, priorState: priorCache?[2], topology: topology)
            return (qOut, kOut, vOut, qStates, kStates, vStates)
        }
        let emptyQ = MLXArray.zeros([topology.nodeCount, 0, layer.kvHeads * layer.headDim], dtype: hidden.dtype)
        let emptyV = MLXArray.zeros([topology.nodeCount, 0, layer.numHeads * layer.headVDim], dtype: hidden.dtype)
        return (silu(qIn), silu(kIn), silu(vIn), emptyQ, emptyQ, emptyV)
    }
}
