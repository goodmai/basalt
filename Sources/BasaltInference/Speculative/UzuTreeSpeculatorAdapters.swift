import BasaltCore
import Foundation
import MLX
import MLXNN

public struct UzuConfidenceHead {
    public let config: UzuConfidenceHeadConfig
    public let entryWeights: MLXArray
    public let entryBiases: MLXArray
    public let readoutWeights: MLXArray
    public let readoutBias: MLXArray

    public init(
        config: UzuConfidenceHeadConfig,
        entryWeights: MLXArray,
        entryBiases: MLXArray,
        readoutWeights: MLXArray,
        readoutBias: MLXArray
    ) {
        self.config = config
        self.entryWeights = entryWeights
        self.entryBiases = entryBiases
        self.readoutWeights = readoutWeights
        self.readoutBias = readoutBias
    }

    public static func makeRandom(config: UzuConfidenceHeadConfig, seed: UInt64 = 17) -> UzuConfidenceHead {
        let key = MLXRandom.key(seed)
        let k1 = MLXRandom.normal([3, config.edgeHiddenDim], key: key) * Float(0.05)
        let b1 = MLXArray.zeros([config.edgeHiddenDim], dtype: .float32)
        let k2 = MLXRandom.normal([config.edgeHiddenDim, 1], key: key) * Float(0.05)
        let b2 = MLXArray.zeros([1], dtype: .float32)
        return UzuConfidenceHead(
            config: config,
            entryWeights: k1,
            entryBiases: b1,
            readoutWeights: k2,
            readoutBias: b2
        )
    }

    public func poolFeatures(
        candidateLogits: MLXArray,
        candidateIDs: MLXArray,
        depthSeeds: [UInt64],
        noiseScale: Float
    ) -> MLXArray {
        let depths = candidateLogits.dim(0)
        let candidates = candidateLogits.dim(1)
        let f32 = candidateLogits.asType(.float32)
        let idsU32 = candidateIDs.asType(.uint32)
        eval(f32, idsU32)
        let logitHost = f32.asArray(Float.self)
        let idHost = idsU32.asArray(UInt32.self)
        var out = [Float](repeating: 0, count: depths * 3 * candidates)
        for d in 0 ..< depths {
            let rowStart = d * candidates
            let rowSlice = Array(logitHost[rowStart ..< (rowStart + candidates)])
            let maxLogit = rowSlice.max() ?? -Float.infinity
            let sumExp = rowSlice.reduce(Float(0)) { $0 + Foundation.exp($1 - maxLogit) }
            let logSum = Foundation.log(max(sumExp, Float.leastNormalMagnitude)) + maxLogit
            let seed = d < depthSeeds.count ? depthSeeds[d] : 0
            for c in 0 ..< candidates {
                let l = rowSlice[c]
                let rank = rowSlice.reduce(0) { $0 + ($1 > l ? 1 : 0) }
                let logProb = max(l - logSum, -20.0)
                let key = PhiloxCounterKey(vocabID: idHost[rowStart + c], requestSeed: seed, position: 0, domain: .target)
                let gumbel = noiseScale * Philox4x32_10.gumbel(key)
                let featBase = d * 3 * candidates
                out[featBase + c] = logProb
                out[featBase + candidates + c] = gumbel
                out[featBase + 2 * candidates + c] = Foundation.log(1.0 + Float(rank))
            }
        }
        return MLXArray(out, [depths, 3, candidates])
    }

    public func scoreEdges(poolFeatures: MLXArray) -> MLXArray {
        let depths = poolFeatures.dim(0)
        let candidates = poolFeatures.dim(2)
        let x = poolFeatures.transposed(0, 2, 1).reshaped(depths * candidates, 3)
        let hidden = silu(matmul(x, entryWeights) + entryBiases)
        let rawDelta = (matmul(hidden, readoutWeights) + readoutBias).reshaped(depths, candidates)
        let logProbFeat = poolFeatures[0..., 0, 0...]
        let combined = clip(logProbFeat + rawDelta, min: -config.logitCap, max: config.logitCap)
        return logSoftmax(combined, axis: -1)
    }
}

public struct UzuWeaverSlot: Sendable, Equatable {
    public let tokenID: Int
    public let parentSlot: Int
    public let depth: Int
    public let edgeLogprob: Float
    public let valid: Bool

    public init(tokenID: Int, parentSlot: Int, depth: Int, edgeLogprob: Float, valid: Bool = true) {
        self.tokenID = tokenID
        self.parentSlot = parentSlot
        self.depth = depth
        self.edgeLogprob = edgeLogprob
        self.valid = valid
    }
}

public struct UzuLinearizedTreeNode: Sendable, Equatable {
    public let trieStart: Int
    public let trieEnd: Int
    public let depth: Int
    public let parent: Int
    public let tokenID: Int
    public let seed: UInt64

    public init(trieStart: Int, trieEnd: Int, depth: Int, parent: Int, tokenID: Int, seed: UInt64) {
        self.trieStart = trieStart
        self.trieEnd = trieEnd
        self.depth = depth
        self.parent = parent
        self.tokenID = tokenID
        self.seed = seed
    }

    public var isValid: Bool { trieStart >= 0 }
}

public enum UzuWeaverTreeLinearizer {
    public static let maxSlots = 512

    private static let linearizeKernel = MLXFast.metalKernel(
        name: "basalt_uzu_linearize_tree",
        inputNames: [
            "slot_tokens", "slot_parents", "slot_depths",
            "slot_edge_logprobs", "slot_valid", "meta", "seed_in",
        ],
        outputNames: ["out_nodes", "out_tokens", "out_seeds_lo", "out_seeds_hi"],
        source: UzuTreeSpeculatorMSL.linearizeTreeSource,
        header: UzuTreeSpeculatorMSL.header,
        ensureRowContiguous: true
    )

    public static func prngDerive(seed: UInt64, index: UInt64) -> UInt64 {
        var h = seed &+ index
        h ^= h >> 33
        h &*= 0xFF51_AFD7_ED55_8CCD
        h ^= h >> 33
        h &*= 0xC4CE_B9FE_1A85_EC53
        h ^= h >> 33
        return h
    }

    public static func linearize(
        slots: [UzuWeaverSlot],
        budget: Int,
        rootPosition: Int = 0,
        prngSeed: UInt64? = nil,
        useMetal: Bool = true
    ) throws(BasaltError) -> [UzuLinearizedTreeNode] {
        guard !slots.isEmpty, budget > 0 else {
            throw .inferenceError("UzuWeaverTreeLinearizer requires non-empty slots and positive budget")
        }
        if useMetal, Device.defaultDevice() == .gpu, slots.count <= maxSlots {
            return dispatchMetal(
                slots: slots,
                budget: budget,
                rootPosition: max(0, rootPosition),
                prngSeed: prngSeed
            )
        }
        return cpuLinearize(
            slots: slots,
            budget: budget,
            rootPosition: max(0, rootPosition),
            prngSeed: prngSeed
        )
    }

    public static func compileTopology(from nodes: [UzuLinearizedTreeNode]) throws(DynamicTreeTopologyError) -> DynamicTreeTopology {
        let validNodes = nodes.filter(\.isValid)
        return try DynamicTreeTopology.compile(
            parentOf: validNodes.map(\.parent),
            tokens: validNodes.map(\.tokenID)
        )
    }
}

extension UzuWeaverTreeLinearizer {
    private static func dispatchMetal(
        slots: [UzuWeaverSlot],
        budget: Int,
        rootPosition: Int,
        prngSeed: UInt64?
    ) -> [UzuLinearizedTreeNode] {
        let total = slots.count
        let tokens = padMin8U32(MLXArray(slots.map { UInt32(max(0, $0.tokenID)) }))
        let parents = padMin8I32(MLXArray(slots.map { Int32($0.parentSlot) }))
        let depths = padMin8U32(MLXArray(slots.map { UInt32(max(0, $0.depth)) }))
        let edgeLPs = padMin8F32(MLXArray(slots.map(\.edgeLogprob)))
        let valid = padMin8U32(MLXArray(slots.map { $0.valid ? UInt32(1) : UInt32(0) }))
        let meta = MLXArray([UInt32(total), UInt32(budget), UInt32(rootPosition), 0, 0, 0, 0, 0])
        let seedVal = prngSeed ?? 0
        let seedIn = MLXArray([
            UInt32(truncatingIfNeeded: seedVal),
            UInt32(truncatingIfNeeded: seedVal >> 32),
            0, 0, 0, 0, 0, 0,
        ])
        let outs = linearizeKernel(
            [tokens, parents, depths, edgeLPs, valid, meta, seedIn],
            template: [("WITH_SEEDS", prngSeed != nil)],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[budget, 4], [budget], [budget], [budget]],
            outputDTypes: [.int32, .uint32, .uint32, .uint32]
        )
        eval(outs[0], outs[1], outs[2], outs[3])
        let nodesArr = outs[0].asArray(Int32.self)
        let tokArr = outs[1].asArray(UInt32.self)
        let loArr = outs[2].asArray(UInt32.self)
        let hiArr = outs[3].asArray(UInt32.self)
        return (0 ..< budget).map { idx in
            let base = idx * 4
            let seed = UInt64(loArr[idx]) | (UInt64(hiArr[idx]) << 32)
            return UzuLinearizedTreeNode(
                trieStart: Int(nodesArr[base]),
                trieEnd: Int(nodesArr[base + 1]),
                depth: Int(nodesArr[base + 2]),
                parent: Int(nodesArr[base + 3]),
                tokenID: Int(tokArr[idx]),
                seed: seed
            )
        }
    }

    private static func padMin8U32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array).reshaped(-1)
        return flat.size >= 8 ? flat : concatenated([flat, MLXArray.zeros([8 - flat.size], type: UInt32.self)], axis: 0)
    }

    private static func padMin8I32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array).reshaped(-1)
        return flat.size >= 8 ? flat : concatenated([flat, MLXArray.zeros([8 - flat.size], type: Int32.self)], axis: 0)
    }

    private static func padMin8F32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array).reshaped(-1)
        return flat.size >= 8 ? flat : concatenated([flat, MLXArray.zeros([8 - flat.size], type: Float.self)], axis: 0)
    }
}

extension UzuWeaverTreeLinearizer {
    private static func cpuLinearize(
        slots: [UzuWeaverSlot],
        budget: Int,
        rootPosition: Int,
        prngSeed: UInt64?
    ) -> [UzuLinearizedTreeNode] {
        var scores = slots.map(\.edgeLogprob)
        var open = Set<Int>()
        var keptSet: Set<Int> = [0]
        var selected = [0]
        for idx in 1 ..< slots.count where slots[idx].valid && slots[idx].parentSlot == 0 {
            scores[idx] = slots[0].edgeLogprob + slots[idx].edgeLogprob
            open.insert(idx)
        }
        while selected.count < budget, !open.isEmpty {
            let best = pickBestOpen(open: open, scores: scores)
            guard let best else { break }
            keptSet.insert(best)
            selected.append(best)
            open.remove(best)
            for idx in 1 ..< slots.count where slots[idx].valid && slots[idx].parentSlot == best && !keptSet.contains(idx) {
                scores[idx] = scores[best] + slots[idx].edgeLogprob
                open.insert(idx)
            }
        }
        return emitLinearizedDFS(
            slots: slots,
            selected: selected,
            budget: budget,
            rootPosition: rootPosition,
            prngSeed: prngSeed
        )
    }

    private static func pickBestOpen(open: Set<Int>, scores: [Float]) -> Int? {
        let ordered = open.sorted()
        if let first = ordered.first, scores[first].isNaN {
            return first
        }
        return ordered.max { lhs, rhs in
            let lv = scores[lhs]
            let rv = scores[rhs]
            if lv != rv { return lv < rv }
            return lhs > rhs
        }
    }

    private static func emitLinearizedDFS(
        slots: [UzuWeaverSlot],
        selected: [Int],
        budget: Int,
        rootPosition: Int,
        prngSeed: UInt64?
    ) -> [UzuLinearizedTreeNode] {
        var flatOfSlot: [Int: Int] = [:]
        var ranges: [Int: (start: Int, end: Int)] = [:]
        for slot in selected {
            let range = lcaRange(slot: slot, selected: selected, slots: slots)
            ranges[slot] = range
            flatOfSlot[slot] = range.start
        }
        var out = Array(
            repeating: UzuLinearizedTreeNode(trieStart: -1, trieEnd: 0, depth: 0, parent: -1, tokenID: 0, seed: 0),
            count: budget
        )
        for slot in selected where flatOfSlot[slot] != nil {
            let range = ranges[slot]!
            let parentSlot = slots[slot].parentSlot
            let flatParent = parentSlot < 0 ? -1 : (flatOfSlot[parentSlot] ?? -1)
            let depth = slots[slot].depth
            let seed = prngSeed.map { prngDerive(seed: $0, index: UInt64(rootPosition + depth)) } ?? 0
            out[range.start] = UzuLinearizedTreeNode(
                trieStart: range.start,
                trieEnd: range.end,
                depth: depth,
                parent: flatParent,
                tokenID: slots[slot].tokenID,
                seed: seed
            )
        }
        return out
    }

    private static func lcaRange(
        slot: Int,
        selected: [Int],
        slots: [UzuWeaverSlot]
    ) -> (start: Int, end: Int) {
        var before = 0
        var descendants = 0
        for other in selected {
            var ax = slot
            var ay = other
            var cx = slot
            var cy = other
            while ax != ay {
                if ax < ay {
                    cy = ay
                    ay = slots[ay].parentSlot
                } else {
                    cx = ax
                    ax = slots[ax].parentSlot
                }
            }
            descendants += ax == slot ? 1 : 0
            if ax != slot, ax == other || cy < cx {
                before += 1
            }
        }
        return (before, before + descendants - 1)
    }
}

public struct UzuDFlareDraftAdapter {
    public let config: UzuDFlareDraftConfig
    public let contextProjection: Linear
    public let contextNorm: RMSNorm
    public let outputNorm: RMSNorm
    public let lmHead: Linear

    public init(config: UzuDFlareDraftConfig, targetHiddenDim: Int) {
        self.config = config
        let inputDim = max(1, config.numTargetLayers) * targetHiddenDim
        self.contextProjection = Linear(inputDim, config.modelDim, bias: false)
        self.contextNorm = RMSNorm(dimensions: config.modelDim, eps: config.rmsNormEps)
        self.outputNorm = RMSNorm(dimensions: config.modelDim, eps: config.rmsNormEps)
        self.lmHead = Linear(config.modelDim, config.vocabSize, bias: false)
    }

    public func draftLogits(targetHiddenTaps: [MLXArray], draftTokenEmbeddings: MLXArray) -> MLXArray {
        let fusedTaps = concatenated(targetHiddenTaps, axis: -1)
        let context = contextNorm(contextProjection(fusedTaps))
        let tailContext = context[0..., (-1)..., 0...]
        let combined = draftTokenEmbeddings + tailContext
        return lmHead(outputNorm(combined))
    }
}

public struct UzuDSparkMarkovAdapter {
    public let config: UzuDSparkConfig
    public let contextProjection: Linear
    public let hiddenNorm: RMSNorm
    public let transitionDown: Linear
    public let transitionUp: Linear
    public let lmHead: Linear

    public init(config: UzuDSparkConfig) {
        self.config = config
        let tapDim = config.numContextTaps * config.modelDim
        self.contextProjection = Linear(tapDim, config.modelDim, bias: false)
        self.hiddenNorm = RMSNorm(dimensions: config.modelDim, eps: config.rmsNormEps)
        self.transitionDown = Linear(config.modelDim, config.markovRank, bias: false)
        self.transitionUp = Linear(config.markovRank, config.modelDim, bias: false)
        self.lmHead = Linear(config.modelDim, config.vocabSize, bias: false)
    }

    public func step(
        contextTaps: [MLXArray],
        previousRNNState: MLXArray?
    ) -> (logits: MLXArray, nextRNNState: MLXArray) {
        let fused = concatenated(contextTaps, axis: -1)
        let projected = contextProjection(fused)
        let prev = previousRNNState ?? MLXArray.zeros(like: projected)
        let recurrentDelta = transitionUp(tanh(transitionDown(prev)))
        let nextState = hiddenNorm(projected + recurrentDelta)
        var logits = lmHead(nextState)
        if let cap = config.logitSoftCap, cap > 0 {
            logits = cap * tanh(logits / cap)
        }
        return (logits, nextState)
    }
}
