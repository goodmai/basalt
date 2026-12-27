import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum PHOTONWeaverSampling: Sendable {
    case greedy
    case philox(temperature: Float, seed: UInt64, basePosition: UInt32, domain: SelectionDomain = .target)
    case stochastic(temperature: Float, seed: UInt64, childDraftProbs: [Float]? = nil)
    case stochasticFullDraft(temperature: Float, seed: UInt64, draftProbs: [Int: [Float]])
}

public struct PHOTONWeaverDraft {
    public let topology: DynamicTreeTopology
    public let linearizedNodes: [UzuLinearizedTreeNode]
    public let childEdgeLogProbs: [Float]
    public let marginalLogits: MLXArray?
    public let budget: PHOTONWeaverTreeBudget

    public init(
        topology: DynamicTreeTopology,
        linearizedNodes: [UzuLinearizedTreeNode],
        childEdgeLogProbs: [Float],
        marginalLogits: MLXArray?,
        budget: PHOTONWeaverTreeBudget
    ) {
        self.topology = topology
        self.linearizedNodes = linearizedNodes
        self.childEdgeLogProbs = childEdgeLogProbs
        self.marginalLogits = marginalLogits
        self.budget = budget
    }
}

public struct PHOTONWeaverVerificationResult: Sendable, Equatable {
    public let treeNodeCount: Int
    public let acceptedNodePath: [Int]
    public let acceptedDraftTokens: [Int]
    public let nextPendingToken: Int?
    public let winningBranchIndex: Int
    public let chunkCompleted: Bool

    public var acceptedDraftCount: Int { acceptedDraftTokens.count }
    public var committedNodeCount: Int { acceptedNodePath.count }
    public var bonusToken: Int? { acceptedNodePath.isEmpty ? nil : nextPendingToken }

    public var emittedTokens: [Int] {
        if chunkCompleted || acceptedNodePath.isEmpty { return acceptedDraftTokens }
        return nextPendingToken.map { acceptedDraftTokens + [$0] } ?? acceptedDraftTokens
    }

    public init(
        treeNodeCount: Int,
        acceptedNodePath: [Int],
        acceptedDraftTokens: [Int],
        nextPendingToken: Int?,
        winningBranchIndex: Int,
        chunkCompleted: Bool
    ) {
        self.treeNodeCount = treeNodeCount
        self.acceptedNodePath = acceptedNodePath
        self.acceptedDraftTokens = acceptedDraftTokens
        self.nextPendingToken = nextPendingToken
        self.winningBranchIndex = winningBranchIndex
        self.chunkCompleted = chunkCompleted
    }
}

private struct WeaverVerifyOptions {
    let remainingCapacity: Int
    let caches: [PHOTONLevelCache]
    let mode: PHOTONDecodingMode
    let sampling: PHOTONWeaverSampling
    let completeBoundary: Bool
}

extension PHOTONModel {
    public func draftWeaverTree(
        anchorToken: Int,
        drafter: PHOTONLevel0DFlashDrafter,
        weaver: PHOTONWeaverModule? = nil,
        caches: [PHOTONLevelCache],
        config: PHOTONWeaverConfig = PHOTONWeaverConfig(),
        prefixTokens: [Int] = []
    ) throws(BasaltError) -> PHOTONWeaverDraft {
        let validConfig = try config.validated()
        try validateWeaverCaches(caches)
        try validateWeaverTokenIDs([anchorToken] + prefixTokens)
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        let remainingCapacity = level0RemainingCapacity(caches[0])
        let budget = PHOTONWeaverCore.computeBudget(
            config: validConfig, remainingCapacity: remainingCapacity, availableSlots: drafter.config.chunkFactor
        )
        if budget.maxDepth == 0 {
            return try makeRootOnlyWeaverDraft(
                anchorToken: anchorToken, remainingCapacity: remainingCapacity,
                rootPosition: caches[0].offset, prngSeed: validConfig.prngSeed
            )
        }
        let effectivePrefix = prefixTokens.isEmpty ? [anchorToken] : prefixTokens
        let prefixArray = MLXArray(effectivePrefix.map(Int32.init)).reshaped(1, effectivePrefix.count)
        let latent = caches[0].activeLatent ?? MLXArray.zeros([1, 1, configuration.hiddenDim], dtype: embedDType)
        let marginalLogits = drafter.draftLogits(
            model: self, activeLatent: latent, prefixTokens: prefixArray, draftCount: budget.maxDepth
        )
        return try draftWeaverTree(
            anchorToken: anchorToken, marginalLogits: marginalLogits,
            weaver: weaver, caches: caches, config: validConfig
        )
    }

    public func draftWeaverTree(
        anchorToken: Int,
        marginalLogits: MLXArray,
        weaver: PHOTONWeaverModule? = nil,
        caches: [PHOTONLevelCache],
        config: PHOTONWeaverConfig = PHOTONWeaverConfig()
    ) throws(BasaltError) -> PHOTONWeaverDraft {
        let validConfig = try config.validated()
        try validateWeaverCaches(caches)
        try validateWeaverTokenIDs([anchorToken])
        try validateWeaverMarginalLogits(marginalLogits)
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        let remainingCapacity = level0RemainingCapacity(caches[0])
        let availableSteps = marginalLogits.ndim == 3 ? marginalLogits.dim(1) : marginalLogits.dim(0)
        let budget = PHOTONWeaverCore.computeBudget(
            config: validConfig, remainingCapacity: remainingCapacity, availableSlots: availableSteps
        )
        if budget.maxDepth == 0 {
            return try makeRootOnlyWeaverDraft(
                anchorToken: anchorToken, remainingCapacity: remainingCapacity,
                rootPosition: caches[0].offset, prngSeed: validConfig.prngSeed
            )
        }
        let stepCandidates = extractTopKMarginalsMLX(
            marginalLogits: marginalLogits, stepCount: budget.maxDepth,
            topK: validConfig.topKPerSlot, temperature: validConfig.edgeTemperature
        )
        let slots = PHOTONWeaverCore.buildCandidateSlots(
            rootToken: anchorToken, stepCandidates: stepCandidates,
            budget: budget, maxSlots: UzuWeaverTreeLinearizer.maxSlots
        )
        let calibrated = scoreWeaverSlots(slots: slots, weaver: weaver, cache0: caches[0], config: validConfig)
        return try compileWeaverDraft(
            slots: slots, calibratedScores: calibrated, budget: budget,
            marginalLogits: marginalLogits, rootPosition: caches[0].offset, config: validConfig
        )
    }
}

extension PHOTONModel {
    private func scoreWeaverSlots(
        slots: [PHOTONWeaverCandidateSlot],
        weaver: PHOTONWeaverModule?,
        cache0: PHOTONLevelCache,
        config: PHOTONWeaverConfig
    ) -> [Float] {
        if let weaver {
            let latent = cache0.activeLatent ?? MLXArray.zeros([1, 1, configuration.hiddenDim], dtype: embedDType)
            return weaver.scoreCandidateSlots(
                slots: slots,
                activeLatent: latent,
                model: self,
                edgeTemperature: config.edgeTemperature,
                minEdgeLogProb: config.minEdgeLogProb
            )
        }
        return PHOTONWeaverModule.zeroShotEdgeLogProbs(
            slots: slots,
            edgeTemperature: config.edgeTemperature,
            minEdgeLogProb: config.minEdgeLogProb
        )
    }

    private func compileWeaverDraft(
        slots: [PHOTONWeaverCandidateSlot],
        calibratedScores: [Float],
        budget: PHOTONWeaverTreeBudget,
        marginalLogits: MLXArray,
        rootPosition: Int,
        config: PHOTONWeaverConfig
    ) throws(BasaltError) -> PHOTONWeaverDraft {
        let uzuSlots = slots.enumerated().map { idx, slot in
            UzuWeaverSlot(
                tokenID: slot.tokenID,
                parentSlot: slot.parentSlot,
                depth: slot.depth,
                edgeLogprob: idx < calibratedScores.count ? calibratedScores[idx] : slot.edgeLogProb,
                valid: slot.valid
            )
        }
        let linearized = try UzuWeaverTreeLinearizer.linearize(
            slots: uzuSlots,
            budget: budget.nodeBudget,
            rootPosition: rootPosition,
            prngSeed: config.prngSeed,
            useMetal: config.useMetalLinearizer
        )
        let topology: DynamicTreeTopology
        do {
            topology = try UzuWeaverTreeLinearizer.compileTopology(from: linearized)
        } catch {
            throw .inferenceError("PHOTON Weaver topology compilation failed: \(error)")
        }
        let nodeEdgeLPs = PHOTONWeaverCore.calibratedNodeEdgeLogProbs(
            topology: topology, slots: slots, calibratedScores: calibratedScores
        )
        return PHOTONWeaverDraft(
            topology: topology, linearizedNodes: linearized,
            childEdgeLogProbs: nodeEdgeLPs, marginalLogits: marginalLogits, budget: budget
        )
    }

    private func makeRootOnlyWeaverDraft(
        anchorToken: Int,
        remainingCapacity: Int,
        rootPosition: Int,
        prngSeed: UInt64?
    ) throws(BasaltError) -> PHOTONWeaverDraft {
        let seed = prngSeed.map { UzuWeaverTreeLinearizer.prngDerive(seed: $0, index: UInt64(Swift.max(0, rootPosition))) } ?? 0
        let node = UzuLinearizedTreeNode(trieStart: 0, trieEnd: 0, depth: 0, parent: -1, tokenID: anchorToken, seed: seed)
        let topology: DynamicTreeTopology
        do {
            topology = try DynamicTreeTopology.compile(parentOf: [-1], tokens: [anchorToken])
        } catch {
            throw .inferenceError("PHOTON Weaver root-only topology failed: \(error)")
        }
        return PHOTONWeaverDraft(
            topology: topology,
            linearizedNodes: [node],
            childEdgeLogProbs: [0.0],
            marginalLogits: nil,
            budget: PHOTONWeaverTreeBudget(remainingCapacity: remainingCapacity, maxDepth: 0, nodeBudget: 1, maxBranching: 1)
        )
    }
}

extension PHOTONModel {
    public func verifyWeaverTree(
        draft: PHOTONWeaverDraft,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        sampling: PHOTONWeaverSampling = .greedy,
        completeBoundary: Bool = false
    ) throws(BasaltError) -> PHOTONWeaverVerificationResult {
        let resolvedSampling: PHOTONWeaverSampling
        switch sampling {
        case .stochastic(let temperature, let seed, nil):
            resolvedSampling = .stochastic(
                temperature: temperature,
                seed: seed,
                childDraftProbs: draft.childEdgeLogProbs.map { Foundation.exp($0) }
            )
        case .greedy, .philox, .stochastic(_, _, .some), .stochasticFullDraft:
            resolvedSampling = sampling
        }
        return try verifyWeaverTree(
            topology: draft.topology,
            caches: caches,
            mode: mode,
            sampling: resolvedSampling,
            completeBoundary: completeBoundary
        )
    }

    public func verifyWeaverTree(
        topology: DynamicTreeTopology,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        sampling: PHOTONWeaverSampling = .greedy,
        completeBoundary: Bool = false
    ) throws(BasaltError) -> PHOTONWeaverVerificationResult {
        guard !requiresSequentialVerification else {
            throw .inferenceError("PHOTON Weaver tree verification does not support Engram or sparse copy histories")
        }
        try validateWeaverCaches(caches)
        try validateWeaverTokenIDs(topology.tokens)
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        let remainingCapacity = level0RemainingCapacity(caches[0])
        guard topology.maxDepth < remainingCapacity else {
            throw .inferenceError(
                "PHOTON Weaver tree maxDepth \(topology.maxDepth) must be < remainingCapacity \(remainingCapacity)"
            )
        }
        let effectiveMode: PHOTONDecodingMode = configuration.levels == 1 ? .hierGen : (mode ?? configuration.decodingMode)
        let options = WeaverVerifyOptions(
            remainingCapacity: remainingCapacity,
            caches: caches,
            mode: effectiveMode,
            sampling: sampling,
            completeBoundary: completeBoundary
        )
        if remainingCapacity == 1 {
            return try handleBoundaryOnlyTree(topology: topology, options: options)
        }
        let tokenIDs = MLXArray(topology.tokens.map(Int32.init)).reshaped(1, topology.nodeCount)
        let treeOut = levels[0].decoder.decodeTree(scaledEmbeddings(decoderEmbedTokens(tokenIDs)), topology: topology, cache: caches[0])
        let targetLogits = projectLogits(treeOut.hidden)
        var stochasticRNG = makeWeaverRNG(for: sampling)
        let verification = try evaluateWeaverLogits(targetLogits, topology: topology, sampling: sampling, rng: &stochasticRNG)
        return try commitAndFinalizeWeaver(
            topology: topology,
            captures: treeOut.captures,
            verification: verification,
            options: options,
            rng: &stochasticRNG
        )
    }

    private func handleBoundaryOnlyTree(
        topology: DynamicTreeTopology,
        options: WeaverVerifyOptions
    ) throws(BasaltError) -> PHOTONWeaverVerificationResult {
        let anchor = topology.tokens[0]
        guard options.completeBoundary else {
            return PHOTONWeaverVerificationResult(
                treeNodeCount: topology.nodeCount, acceptedNodePath: [], acceptedDraftTokens: [],
                nextPendingToken: anchor, winningBranchIndex: 0, chunkCompleted: false
            )
        }
        var rng = makeWeaverRNG(for: options.sampling)
        let hidden = forwardSingleStepHidden(token: anchor, caches: options.caches, mode: options.mode)
        let nextTok = try sampleWeaverBoundaryToken(hidden: hidden, sampling: options.sampling, depthOffset: 0, rng: &rng)
        return PHOTONWeaverVerificationResult(
            treeNodeCount: topology.nodeCount, acceptedNodePath: [0], acceptedDraftTokens: [],
            nextPendingToken: nextTok, winningBranchIndex: 0, chunkCompleted: true
        )
    }
}

extension PHOTONModel {
    private func commitAndFinalizeWeaver(
        topology: DynamicTreeTopology,
        captures: [PHOTONTreeLayerKVCapture],
        verification: DynamicTreeVerificationResult,
        options: WeaverVerifyOptions,
        rng: inout SplitMix64
    ) throws(BasaltError) -> PHOTONWeaverVerificationResult {
        let reachedChunkEnd = verification.acceptedNodePath.count == options.remainingCapacity
        let commitPath = reachedChunkEnd ? Array(verification.acceptedNodePath.dropLast()) : verification.acceptedNodePath
        levels[0].decoder.commitTreeCaptures(captures, acceptedNodePath: commitPath, into: options.caches[0])
        let committedTokens = commitPath.map { topology.tokens[$0] }
        if options.mode == .hierGen, !committedTokens.isEmpty {
            let ids = MLXArray(committedTokens.map(Int32.init)).reshaped(1, committedTokens.count)
            options.caches[0].appendEncoderBuffer(scaledEmbeddings(encoderEmbedTokens(ids)))
        }
        advanceCacheOffsets(options.caches, by: commitPath.count)
        if reachedChunkEnd {
            return try finalizeWeaverChunkBoundary(topology: topology, verification: verification, options: options, rng: &rng)
        }
        return PHOTONWeaverVerificationResult(
            treeNodeCount: topology.nodeCount,
            acceptedNodePath: verification.acceptedNodePath,
            acceptedDraftTokens: verification.acceptedDraftTokens,
            nextPendingToken: verification.bonusToken,
            winningBranchIndex: verification.winningBranchIndex,
            chunkCompleted: false
        )
    }

    private func finalizeWeaverChunkBoundary(
        topology: DynamicTreeTopology,
        verification: DynamicTreeVerificationResult,
        options: WeaverVerifyOptions,
        rng: inout SplitMix64
    ) throws(BasaltError) -> PHOTONWeaverVerificationResult {
        guard options.completeBoundary, let lastNode = verification.acceptedNodePath.last else {
            return PHOTONWeaverVerificationResult(
                treeNodeCount: topology.nodeCount,
                acceptedNodePath: verification.acceptedNodePath,
                acceptedDraftTokens: verification.acceptedDraftTokens,
                nextPendingToken: nil,
                winningBranchIndex: verification.winningBranchIndex,
                chunkCompleted: false
            )
        }
        let boundaryHidden = forwardSingleStepHidden(token: topology.tokens[lastNode], caches: options.caches, mode: options.mode)
        let nextTok = try sampleWeaverBoundaryToken(
            hidden: boundaryHidden,
            sampling: options.sampling,
            depthOffset: options.remainingCapacity - 1,
            rng: &rng
        )
        return PHOTONWeaverVerificationResult(
            treeNodeCount: topology.nodeCount,
            acceptedNodePath: verification.acceptedNodePath,
            acceptedDraftTokens: verification.acceptedDraftTokens,
            nextPendingToken: nextTok,
            winningBranchIndex: verification.winningBranchIndex,
            chunkCompleted: true
        )
    }

    private func validateWeaverCaches(_ caches: [PHOTONLevelCache]) throws(BasaltError) {
        guard caches.count == configuration.levels else {
            throw .inferenceError("PHOTON Weaver expected \(configuration.levels) level caches, got \(caches.count)")
        }
    }

    private func validateWeaverTokenIDs(_ tokens: [Int]) throws(BasaltError) {
        let vocab = vocabularySize
        for token in tokens where !(0 ..< vocab).contains(token) || Int32(exactly: token) == nil {
            throw .inferenceError("Invalid Weaver token ID \(token) outside 0..<\(vocab)")
        }
    }

    private func validateWeaverMarginalLogits(_ logits: MLXArray) throws(BasaltError) {
        let validShape = logits.ndim == 2 || (logits.ndim == 3 && logits.dim(0) == 1)
        let vocab = logits.ndim == 3 ? logits.dim(2) : (logits.ndim == 2 ? logits.dim(1) : -1)
        guard validShape, vocab == vocabularySize else {
            throw .inferenceError("PHOTON Weaver marginal logits shape \(logits.shape) does not match vocabulary \(vocabularySize)")
        }
    }

    private func level0RemainingCapacity(_ cache0: PHOTONLevelCache) -> Int {
        let chunkSize = Swift.max(1, configuration.chunkFactors[0])
        return Swift.max(1, chunkSize - (cache0.offset % chunkSize))
    }
}

extension PHOTONModel {
    private func extractTopKMarginalsMLX(
        marginalLogits: MLXArray,
        stepCount: Int,
        topK: Int,
        temperature: Float
    ) -> [[PHOTONWeaverMarginalCandidate]] {
        let rows2D = (marginalLogits.ndim == 3 ? marginalLogits[0] : marginalLogits)[..<stepCount, 0...].asType(.float32)
        let vocab = rows2D.dim(1)
        guard stepCount > 0, vocab > 0 else { return [] }
        let safeTemp = temperature.isFinite && temperature > 0 ? temperature : 1.0
        let scaled = rows2D / safeTemp
        let logProbs = scaled - logSumExp(scaled, axis: -1, keepDims: true)
        let k = Swift.min(Swift.max(1, topK), vocab)
        if k < vocab {
            let topIdx = MLX.argPartition(-logProbs, kth: k - 1, axis: -1)[0..., ..<k].asType(.int32)
            let topVals = MLX.takeAlong(logProbs, topIdx, axis: -1)
            eval(topIdx, topVals)
            return rankExtractedTopK(ids: topIdx.asArray(Int32.self), logProbs: topVals.asArray(Float.self), stepCount: stepCount, k: k)
        }
        eval(logProbs)
        let flat = logProbs.asArray(Float.self)
        let allIDs = (0 ..< stepCount).flatMap { _ in (0 ..< vocab).map(Int32.init) }
        return rankExtractedTopK(ids: allIDs, logProbs: flat, stepCount: stepCount, k: vocab)
    }

    private func rankExtractedTopK(
        ids: [Int32],
        logProbs: [Float],
        stepCount: Int,
        k: Int
    ) -> [[PHOTONWeaverMarginalCandidate]] {
        (0 ..< stepCount).map { step in
            let base = step * k
            var pairs = (0 ..< k).map { (token: Int(ids[base + $0]), lp: logProbs[base + $0]) }
            pairs.sort { lhs, rhs in lhs.lp != rhs.lp ? lhs.lp > rhs.lp : lhs.token < rhs.token }
            return pairs.enumerated().map { PHOTONWeaverMarginalCandidate(tokenID: $1.token, logProbability: $1.lp, rank: $0) }
        }
    }

    private func makeWeaverRNG(for sampling: PHOTONWeaverSampling) -> SplitMix64 {
        switch sampling {
        case .stochastic(_, let seed, _), .stochasticFullDraft(_, let seed, _): SplitMix64(seed: seed)
        case .greedy, .philox: SplitMix64(seed: 0)
        }
    }

    private func evaluateWeaverLogits(
        _ targetLogits: MLXArray,
        topology: DynamicTreeTopology,
        sampling: PHOTONWeaverSampling,
        rng: inout SplitMix64
    ) throws(BasaltError) -> DynamicTreeVerificationResult {
        let rows = targetLogits[0]
        switch sampling {
        case .greedy:
            return try verifyWeaverGreedy(rows: rows, topology: topology)
        case .philox(let temperature, let seed, let basePosition, let domain):
            return try verifyWeaverPhilox(
                rows: rows, topology: topology, temperature: temperature,
                seed: seed, basePosition: basePosition, domain: domain
            )
        case .stochastic(let temperature, _, let childDraftProbs):
            return try verifyWeaverStochastic(
                rows: rows, topology: topology, temperature: temperature,
                childDraftProbs: childDraftProbs, fullDraftProbs: nil, rng: &rng
            )
        case .stochasticFullDraft(let temperature, _, let draftProbs):
            return try verifyWeaverStochastic(
                rows: rows, topology: topology, temperature: temperature,
                childDraftProbs: nil, fullDraftProbs: draftProbs, rng: &rng
            )
        }
    }
}

extension PHOTONModel {
    private func verifyWeaverGreedy(rows: MLXArray, topology: DynamicTreeTopology) throws(BasaltError) -> DynamicTreeVerificationResult {
        let greedy = MLX.argMax(rows, axis: -1)
        eval(greedy)
        do {
            return try DynamicTreeVerifierCore.verifyGreedy(
                topology: topology,
                targetArgmaxTokens: greedy.asArray(Int32.self).map(Int.init)
            )
        } catch {
            throw .inferenceError("PHOTON Weaver greedy verification error: \(error)")
        }
    }

    private func verifyWeaverStochastic(
        rows: MLXArray,
        topology: DynamicTreeTopology,
        temperature: Float,
        childDraftProbs: [Float]?,
        fullDraftProbs: [Int: [Float]]?,
        rng: inout SplitMix64
    ) throws(BasaltError) -> DynamicTreeVerificationResult {
        guard temperature.isFinite, temperature > 0 else { return try verifyWeaverGreedy(rows: rows, topology: topology) }
        let probs = weaverHostProbabilities(rows: rows, temperature: temperature)
        do {
            if let fullDraftProbs {
                return try DynamicTreeVerifierCore.verifyStochastic(
                    topology: topology, targetProbs: probs, draftProbs: fullDraftProbs, rng: &rng
                )
            }
            let childProbs = childDraftProbs ?? Array(repeating: Float(1.0), count: topology.nodeCount)
            return try DynamicTreeVerifierCore.verifyStochastic(
                topology: topology, targetProbs: probs, childDraftProbs: childProbs, rng: &rng
            )
        } catch {
            throw .inferenceError("PHOTON Weaver stochastic verification error: \(error)")
        }
    }

    private func verifyWeaverPhilox(
        rows: MLXArray,
        topology: DynamicTreeTopology,
        temperature: Float,
        seed: UInt64,
        basePosition: UInt32,
        domain: SelectionDomain
    ) throws(BasaltError) -> DynamicTreeVerificationResult {
        let sampler = PhiloxGumbelSampler(requestSeed: seed, temperature: temperature, domain: domain)
        let nodeCount = rows.dim(0)
        let seeds = MLXArray([UInt64](repeating: seed, count: nodeCount))
        let positions = MLXArray((0 ..< nodeCount).map { basePosition &+ UInt32(topology.depths[$0]) })
        let picked = try sampler.sampleBatch(logits: rows, seeds: seeds, positions: positions, domain: domain)
        eval(picked)
        do {
            return try DynamicTreeVerifierCore.verifyGreedy(
                topology: topology,
                targetArgmaxTokens: picked.asArray(Int32.self).map(Int.init)
            )
        } catch {
            throw .inferenceError("PHOTON Weaver Philox verification error: \(error)")
        }
    }

    private func sampleWeaverBoundaryToken(
        hidden: MLXArray,
        sampling: PHOTONWeaverSampling,
        depthOffset: Int,
        rng: inout SplitMix64
    ) throws(BasaltError) -> Int {
        let rowLogits = projectLogits(hidden)[0, -1, 0...]
        switch sampling {
        case .greedy:
            return greedyTokenID(rowLogits)
        case .philox(let temperature, let seed, let basePosition, let domain):
            let sampler = PhiloxGumbelSampler(requestSeed: seed, temperature: temperature, domain: domain)
            let picked = try sampler.sample(
                logits: rowLogits,
                position: basePosition &+ UInt32(Swift.max(0, depthOffset)),
                domain: domain
            )
            eval(picked)
            return Int(picked.item(Int32.self))
        case .stochastic(let temperature, _, _), .stochasticFullDraft(let temperature, _, _):
            guard temperature.isFinite, temperature > 0 else { return greedyTokenID(rowLogits) }
            let probs = MLX.softmax(rowLogits.asType(.float32) / temperature, axis: -1)
            eval(probs)
            return DynamicTreeVerifierCore.sample(probabilities: probs.asArray(Float.self), rng: &rng)
        }
    }

    private func greedyTokenID(_ rowLogits: MLXArray) -> Int {
        let picked = MLX.argMax(rowLogits, axis: -1)
        eval(picked)
        return Int(picked.item(Int32.self))
    }

    private func weaverHostProbabilities(rows: MLXArray, temperature: Float) -> [[Float]] {
        let probsArray = MLX.softmax(rows.asType(.float32) / Swift.max(temperature, 1e-6), axis: -1)
        eval(probsArray)
        let (nodeCount, vocab) = (probsArray.dim(0), probsArray.dim(1))
        let flat = probsArray.asArray(Float.self)
        return (0 ..< nodeCount).map { Array(flat[($0 * vocab) ..< (($0 + 1) * vocab)]) }
    }
}
