import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package enum HybridTreeVerificationMode: Sendable {
    case greedy
    case stochastic(temperature: Float, seed: UInt64, draftProbs: [Int: [Float]] = [:])
    case stochasticChildProbs(temperature: Float, seed: UInt64, childDraftProbs: [Float])
    case philoxStochastic(temperature: Float, seed: UInt64, basePosition: UInt32 = 0)
}

package struct HybridTreeVerificationOutcome {
    package let verification: DynamicTreeVerificationResult
    package let targetLogits: MLXArray

    package var acceptedCount: Int {
        verification.acceptedDraftCount
    }

    package var committedNodeCount: Int {
        verification.committedNodeCount
    }

    package var emittedTokens: [Int] {
        verification.emittedTokens
    }
}

package enum HybridTreeVerifier {
    package static func verify(
        model: GatedDeltaNet2Model,
        topology: DynamicTreeTopology,
        cache: [any KVCache],
        mode: HybridTreeVerificationMode = .greedy,
        useMetal: Bool = true
    ) throws(BasaltError) -> HybridTreeVerificationOutcome {
        try validateVerificationMode(mode)
        let nodeCount = topology.nodeCount
        let tokenIds = MLXArray(topology.tokens.map(Int32.init)).reshaped(1, nodeCount)
        var hidden = model.model.embedTokens(tokenIds)

        var gdnCaptures: [(layerIndex: Int, states: GDN2TreeLayerStates)] = []
        var attnCaptures: [(layerIndex: Int, treeKeys: MLXArray, treeValues: MLXArray)] = []

        for (index, layer) in model.model.layers.enumerated() {
            let layerCache = index < cache.count ? cache[index] : nil
            let normed = layer.inputLayerNorm(hidden)
            let mixed: MLXArray
            if let full = layer.attn as? GDN2SelfAttention {
                let (attnOut, treeK, treeV) = runTreeAttention(
                    full,
                    normed: normed,
                    topology: topology,
                    layerCache: layerCache,
                    slidingWindow: layer.isSliding ? model.configuration.slidingWindow : nil
                )
                mixed = attnOut
                attnCaptures.append((index, treeK, treeV))
            } else if let linear = layer.attn as? GatedDeltaNet2Attention {
                let (linearOut, nodeStates) = TreeGDNStateStepper.stepLayer(
                    linear,
                    hidden: normed,
                    topology: topology,
                    priorCache: layerCache as? ArraysCache,
                    useMetal: useMetal
                )
                mixed = linearOut
                gdnCaptures.append((index, nodeStates))
            } else {
                throw BasaltError.inferenceError("Unsupported attention module in GatedDeltaNet2Model layer \(index)")
            }
            let h = hidden + mixed
            hidden = h + layer.mlp(layer.postAttentionLayerNorm(h))
        }

        let finalHidden = model.model.norm(hidden)
        let logits = model.lmHead.map { $0(finalHidden) } ?? model.model.embedTokens.asLinear(finalHidden)
        eval(logits)

        let verification = try verifyLogits(logits, topology: topology, mode: mode, useMetal: useMetal)
        commitGDN2Captures(
            gdnCaptures: gdnCaptures,
            attnCaptures: attnCaptures,
            acceptedPath: verification.acceptedNodePath,
            cache: cache
        )
        return HybridTreeVerificationOutcome(verification: verification, targetLogits: logits)
    }

    package static func verify(
        model: any LanguageModel,
        topology: DynamicTreeTopology,
        cache: [any KVCache],
        mode: HybridTreeVerificationMode = .greedy,
        useMetal: Bool = true
    ) throws(BasaltError) -> HybridTreeVerificationOutcome {
        try validateVerificationMode(mode)
        if let gdn2 = model as? GatedDeltaNet2Model {
            return try verify(model: gdn2, topology: topology, cache: cache, mode: mode, useMetal: useMetal)
        }
        return try verifyBatchedBranches(model: model, topology: topology, cache: cache, mode: mode, useMetal: useMetal)
    }

    package static func validateVerificationMode(_ mode: HybridTreeVerificationMode) throws(BasaltError) {
        switch mode {
        case .greedy:
            return
        case .stochastic(let temperature, _, _),
             .stochasticChildProbs(let temperature, _, _),
             .philoxStochastic(let temperature, _, _):
            guard temperature.isFinite, temperature >= 0 else {
                throw BasaltError.inferenceError("Invalid verification temperature: \(temperature)")
            }
        }
    }

    package static func validateSingleTokenMode(_ mode: HybridTreeVerificationMode) throws(BasaltError) {
        try validateVerificationMode(mode)
        switch mode {
        case .greedy, .philoxStochastic:
            return
        case .stochastic(_, _, let draftProbs):
            guard draftProbs.isEmpty else {
                throw BasaltError.inferenceError("Single-token continuation does not support explicit draftProbs")
            }
        case .stochasticChildProbs:
            throw BasaltError.inferenceError("Single-token continuation does not support stochasticChildProbs")
        }
    }

    package static func sampleSingleToken(
        logits: MLXArray,
        mode: HybridTreeVerificationMode,
        useMetal: Bool = true
    ) throws(BasaltError) -> Int {
        try validateSingleTokenMode(mode)
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        guard vocab > 0, logits.size == vocab else {
            throw BasaltError.inferenceError("Single-token sampling expects one logits row, got shape \(logits.shape)")
        }
        let topology: DynamicTreeTopology
        do {
            topology = try DynamicTreeTopology.compile(parentOf: [-1], tokens: [0])
        } catch {
            throw BasaltError.inferenceError("Failed to compile single-token topology: \(error)")
        }
        let outcome = try verifyLogits(logits.reshaped(1, 1, vocab), topology: topology, mode: mode, useMetal: useMetal)
        return outcome.bonusToken
    }
    package static func chronologicalPrefixState(from layerCache: (any KVCache)?) -> (MLXArray?, MLXArray?) {
        let priorState = layerCache?.state ?? []
        guard priorState.count == 2 else { return (nil, nil) }
        let (priorK, priorV) = (priorState[0], priorState[1])
        guard let rotating = layerCache as? RotatingKVCache else { return (priorK, priorV) }
        let meta = rotating.metaState
        guard meta.count >= 5, let keep = Int(meta[0]), let idx = Int(meta[4]) else { return (priorK, priorV) }
        let length = priorK.dim(2)
        let wrapped = meta.count >= 7 ? (meta[6] == "true") : (idx < length && rotating.offset > idx)
        guard wrapped, idx > keep, idx < length else { return (priorK, priorV) }
        let reorder: (MLXArray) -> MLXArray = { arr in
            let parts = keep > 0
                ? [arr[.ellipsis, ..<keep, 0...], arr[.ellipsis, idx..., 0...], arr[.ellipsis, keep ..< idx, 0...]]
                : [arr[.ellipsis, idx..., 0...], arr[.ellipsis, ..<idx, 0...]]
            return concatenated(parts, axis: 2)
        }
        return (reorder(priorK), reorder(priorV))
    }
}

private extension HybridTreeVerifier {
    static func runTreeAttention(
        _ attn: GDN2SelfAttention,
        normed: MLXArray,
        topology: DynamicTreeTopology,
        layerCache: (any KVCache)?,
        slidingWindow: Int?
    ) -> (output: MLXArray, treeKeys: MLXArray, treeValues: MLXArray) {
        let nodeCount = topology.nodeCount
        var queries = attn.qNorm(attn.qProj(normed).reshaped(1, nodeCount, attn.heads, attn.headDim))
            .transposed(0, 2, 1, 3)
        var keys = attn.kNorm(attn.kProj(normed).reshaped(1, nodeCount, attn.kvHeads, attn.headDim))
            .transposed(0, 2, 1, 3)
        let values = attn.vProj(normed).reshaped(1, nodeCount, attn.kvHeads, attn.headDim)
            .transposed(0, 2, 1, 3)

        let baseOffset = layerCache?.offset ?? 0
        let offsets = MLXArray(topology.positionOffsets(baseOffset: baseOffset).map(Int32.init))
        queries = applyTreeRoPE(attn.rope, to: queries, offsets: offsets)
        keys = applyTreeRoPE(attn.rope, to: keys, offsets: offsets)

        let (priorK, priorV) = chronologicalPrefixState(from: layerCache)
        let prefixLen = priorK?.dim(2) ?? 0
        let allK = priorK.map { concatenated([$0, keys], axis: 2) } ?? keys
        let allV = priorV.map { concatenated([$0, values], axis: 2) } ?? values

        let prefixStart = max(0, baseOffset - prefixLen)
        let flatMask = topology.causalFullAttentionBoolMask(
            prefixLength: prefixLen,
            slidingWindow: slidingWindow,
            prefixStartOffset: prefixStart
        )
        let maskArray = MLXArray(flatMask).reshaped(1, 1, nodeCount, prefixLen + nodeCount)
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: allK,
            values: allV,
            scale: attn.scale,
            mask: .array(maskArray)
        )
        let output = attn.oProj(attended.transposed(0, 2, 1, 3).reshaped(1, nodeCount, -1))
        return (output, keys, values)
    }

    static func applyTreeRoPE(_ rope: RoPE, to tensor: MLXArray, offsets: MLXArray) -> MLXArray {
        let perNode = tensor.squeezed(axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 2)
        let rotated = rope(perNode, offset: offsets)
        return rotated.squeezed(axis: 2).transposed(1, 0, 2).expandedDimensions(axis: 0)
    }

    static func commitGDN2Captures(
        gdnCaptures: [(layerIndex: Int, states: GDN2TreeLayerStates)],
        attnCaptures: [(layerIndex: Int, treeKeys: MLXArray, treeValues: MLXArray)],
        acceptedPath: [Int],
        cache: [any KVCache]
    ) {
        let winnerNode = acceptedPath.last ?? 0
        let gatherIdx = MLXArray(acceptedPath.map(Int32.init))
        for (layerIndex, states) in gdnCaptures where layerIndex < cache.count {
            if let arraysCache = cache[layerIndex] as? ArraysCache {
                states.commit(winnerNode: winnerNode, committedCount: acceptedPath.count, into: arraysCache)
            }
        }
        for (layerIndex, treeKeys, treeValues) in attnCaptures where layerIndex < cache.count {
            let acceptedK = contiguous(treeKeys[0..., 0..., gatherIdx, 0...])
            let acceptedV = contiguous(treeValues[0..., 0..., gatherIdx, 0...])
            _ = cache[layerIndex].update(keys: acceptedK, values: acceptedV)
        }
        eval(cache)
    }
}

private extension HybridTreeVerifier {
    static func verifyBatchedBranches(
        model: any LanguageModel,
        topology: DynamicTreeTopology,
        cache: [any KVCache],
        mode: HybridTreeVerificationMode, useMetal: Bool
    ) throws(BasaltError) -> HybridTreeVerificationOutcome {
        let branchCount = topology.branchCount
        let maxLen = topology.maxDepth + 1
        let lengths = topology.rootToLeafPaths.map(\.count)
        let replayOnly = cache.contains { $0 is RotatingKVCache }
        let checkpoint = replayOnly ? nil : HybridCacheCheckpoint.capture(cache)

        var flatPaths: [Int32] = []
        flatPaths.reserveCapacity(branchCount * maxLen)
        for row in topology.paddedPathNodes {
            for node in row {
                let token = (node >= 0 && node < topology.nodeCount) ? topology.tokens[node] : 0
                flatPaths.append(Int32(token))
            }
        }
        let batchedTokens = MLXArray(flatPaths).reshaped(branchCount, maxLen)
        let branchCaches = try makeBatchedCaches(from: cache, branchCount: branchCount, lengths: lengths)

        let branchLogits = model(batchedTokens, cache: branchCaches)

        let nodeLogits = gatherUniqueNodeLogits(from: branchLogits, topology: topology)
        eval(nodeLogits)

        let verification = try verifyLogits(nodeLogits, topology: topology, mode: mode, useMetal: useMetal)
        commitBranchResult(BranchCommitContext(
            model: model,
            topology: topology,
            verification: verification,
            maxPathLength: maxLen,
            branchCaches: branchCaches,
            checkpoint: checkpoint,
            targetCache: cache
        ))
        return HybridTreeVerificationOutcome(verification: verification, targetLogits: nodeLogits)
    }

    static func makeBatchedCaches(
        from cache: [any KVCache],
        branchCount: Int,
        lengths: [Int]
    ) throws(BasaltError) -> [any KVCache] {
        var result: [any KVCache] = []
        result.reserveCapacity(cache.count)
        for entry in cache {
            if entry is MambaCache {
                let cloned = MambaCache()
                if let mamba = entry as? MambaCache {
                    for slot in 0 ..< 2 {
                        if let arr = mamba[slot] {
                            cloned[slot] = tileBatch(arr, count: branchCount)
                        }
                    }
                    cloned.offset = mamba.offset
                }
                cloned.prepare(lengths: lengths)
                result.append(cloned)
            } else if let arrays = entry as? ArraysCache {
                let count = arrays.metaState.first.flatMap(Int.init) ?? arrays.state.count
                let cloned = ArraysCache(size: max(1, count))
                for slot in 0 ..< count {
                    if let arr = arrays[slot] {
                        cloned[slot] = tileBatch(arr, count: branchCount)
                    }
                }
                cloned.offset = arrays.offset
                cloned.prepare(lengths: lengths)
                result.append(cloned)
            } else if entry is KVCacheSimple {
                let cloned = KVCacheSimple()
                let state = entry.state
                if state.count == 2 {
                    cloned.state = [tileBatch(state[0], count: branchCount), tileBatch(state[1], count: branchCount)]
                }
                result.append(cloned)
            } else if let rotating = entry as? RotatingKVCache {
                var cloned = rotating.copy()
                let state = rotating.state
                if state.count == 2 {
                    cloned.state = state.map { tileBatch($0, count: branchCount) }
                }
                result.append(cloned)
            } else if branchCount == 1 {
                result.append(entry.copy())
            } else {
                throw BasaltError.inferenceError("HybridTreeVerifier does not support branching on \(type(of: entry))")
            }
        }
        return result
    }

    static func tileBatch(_ array: MLXArray, count: Int) -> MLXArray {
        guard count > 1 else { return contiguous(array) }
        var reps = Array(repeating: 1, count: array.ndim)
        reps[0] = count
        return contiguous(MLX.tiled(array, repetitions: reps))
    }

    static func gatherUniqueNodeLogits(from branchLogits: MLXArray, topology: DynamicTreeTopology) -> MLXArray {
        let coords = topology.firstVisitCoordinates()
        let rows = coords.map { coord in
            branchLogits[coord.branch, coord.step, 0...]
        }
        return MLX.stacked(rows, axis: 0).expandedDimensions(axis: 0)
    }

    private struct BranchCommitContext {
        let model: any LanguageModel
        let topology: DynamicTreeTopology
        let verification: DynamicTreeVerificationResult
        let maxPathLength: Int
        let branchCaches: [any KVCache]
        let checkpoint: HybridCacheCheckpoint?
        let targetCache: [any KVCache]
    }

    private static func commitBranchResult(_ context: BranchCommitContext) {
        let winBranch = context.verification.winningBranchIndex
        let acceptedCount = context.verification.committedNodeCount
        let row = winBranch ..< (winBranch + 1)

        var allFastCommitted = context.checkpoint != nil && context.targetCache.count == context.branchCaches.count
        for (targetEntry, branchEntry) in zip(context.targetCache, context.branchCaches) where allFastCommitted {
            if let targetMamba = targetEntry as? MambaCache, let branchMamba = branchEntry as? MambaCache {
                let ok = TreeGDNStateStepper.commitMambaBranch(
                    branchMamba,
                    winningBranch: winBranch,
                    acceptedCount: acceptedCount,
                    totalPathLength: context.maxPathLength,
                    into: targetMamba
                )
                if !ok {
                    allFastCommitted = false
                    break
                }
            } else if targetEntry is KVCacheSimple && branchEntry is KVCacheSimple {
                let baseOffset = targetEntry.offset
                let state = branchEntry.state
                if state.count == 2 {
                    let kSlice = contiguous(state[0][row, 0..., baseOffset ..< (baseOffset + acceptedCount), 0...])
                    let vSlice = contiguous(state[1][row, 0..., baseOffset ..< (baseOffset + acceptedCount), 0...])
                    _ = targetEntry.update(keys: kSlice, values: vSlice)
                }
            } else {
                allFastCommitted = false
                break
            }
        }

        if !allFastCommitted {
            context.checkpoint?.restore(into: context.targetCache)
            let acceptedTokens = context.verification.acceptedNodePath.map { Int32(context.topology.tokens[$0]) }
            let input = MLXArray(acceptedTokens).reshaped(1, acceptedTokens.count)
            _ = context.model(input, cache: context.targetCache)
        }
        eval(context.targetCache)
    }
}

private extension HybridTreeVerifier {
    static func verifyLogits(
        _ logits: MLXArray,
        topology: DynamicTreeTopology,
        mode: HybridTreeVerificationMode,
        useMetal: Bool = true
    ) throws(BasaltError) -> DynamicTreeVerificationResult {
        try validateVerificationMode(mode)
        let rows = logits[0]
        do {
            switch mode {
            case .greedy:
                return try verifyGreedyRows(rows, topology: topology)
            case .stochastic(let temperature, let seed, let draftProbs):
                if temperature == 0 {
                    return try verifyGreedyRows(rows, topology: topology)
                }
                let probs = hostProbabilities(rows: rows, temperature: temperature)
                var rng = SplitMix64(seed: seed)
                return try DynamicTreeVerifierCore.verifyStochastic(
                    topology: topology,
                    targetProbs: probs,
                    draftProbs: draftProbs,
                    rng: &rng
                )
            case .stochasticChildProbs(let temperature, let seed, let childDraftProbs):
                if temperature == 0 {
                    return try verifyGreedyRows(rows, topology: topology)
                }
                let probs = hostProbabilities(rows: rows, temperature: temperature)
                var rng = SplitMix64(seed: seed)
                return try DynamicTreeVerifierCore.verifyStochastic(
                    topology: topology,
                    targetProbs: probs,
                    childDraftProbs: childDraftProbs,
                    rng: &rng
                )
            case .philoxStochastic(let temperature, let seed, let basePosition):
                return try verifyPhiloxGumbel(
                    rows: rows, topology: topology, temperature: temperature,
                    seed: seed, basePosition: basePosition, useMetal: useMetal
                )
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw BasaltError.inferenceError("Dynamic tree verification error: \(error)")
        }
    }

    static func verifyGreedyRows(
        _ rows: MLXArray,
        topology: DynamicTreeTopology
    ) throws -> DynamicTreeVerificationResult {
        let argmaxTokens = argMax(rows, axis: -1).asArray(Int.self)
        return try DynamicTreeVerifierCore.verifyGreedy(
            topology: topology,
            targetArgmaxTokens: argmaxTokens
        )
    }

    static func verifyPhiloxGumbel(
        rows: MLXArray,
        topology: DynamicTreeTopology,
        temperature: Float,
        seed: UInt64,
        basePosition: UInt32,
        useMetal: Bool
    ) throws -> DynamicTreeVerificationResult {
        let sampler = PhiloxGumbelSampler(requestSeed: seed, temperature: temperature, domain: .verify)
        let nodeCount = rows.dim(0)
        let seeds = MLXArray([UInt64](repeating: seed, count: nodeCount))
        let positions = MLXArray((0 ..< nodeCount).map { basePosition &+ UInt32(topology.depths[$0]) })
        let picked = try sampler.sampleBatch(logits: rows, seeds: seeds, positions: positions, domain: .verify, useMetal: useMetal)
        eval(picked)
        return try DynamicTreeVerifierCore.verifyGreedy(
            topology: topology,
            targetArgmaxTokens: picked.asArray(Int32.self).map(Int.init)
        )
    }

    static func hostProbabilities(rows: MLXArray, temperature: Float) -> [[Float]] {
        let safeTemp = max(temperature, 1e-6)
        let probsArray = MLX.softmax(rows.asType(.float32) / safeTemp, axis: -1)
        eval(probsArray)
        let nodeCount = probsArray.dim(0)
        let vocab = probsArray.dim(1)
        let flat = probsArray.asArray(Float.self)
        return (0 ..< nodeCount).map { node in
            let start = node * vocab
            return Array(flat[start ..< (start + vocab)])
        }
    }
}
