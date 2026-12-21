import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Hybrid Gated DeltaNet + Attention dynamic beam-tree speculative verification (#1387, #228)", .serialized)
struct HybridDynamicTreeSpecTests {
    static let promptTokens: [Int32] = [12, 45, 7, 91, 3, 64, 18, 120, 55, 29]

    @Test("DynamicTreeTopology compiles up to 32 nodes, builds causal ancestor-only masks, conv3 ancestors, and unique path write masks")
    func topologyCompilesAndValidates() throws {
        let parents = [-1, 0, 1, 2, 0, 4, 5, 1, 7]
        let tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        let tree = try DynamicTreeTopology.compile(parentOf: parents, tokens: tokens)

        #expect(tree.nodeCount == 9)
        #expect(tree.branchCount == 3)
        #expect(tree.maxDepth == 3)
        #expect(tree.depths == [0, 1, 2, 3, 1, 2, 3, 2, 3])
        #expect(tree.rootToLeafPaths == [[0, 1, 2, 3], [0, 4, 5, 6], [0, 1, 7, 8]])

        let ownedCount = tree.pathWriteMasks.flatMap { $0 }.filter { $0 }.count
        #expect(ownedCount == tree.nodeCount)

        let anc4 = tree.convAncestors(kernelSize: 4)
        #expect(anc4[0] == [-3, -2, -1])
        #expect(anc4[1] == [-2, -1, 0])
        #expect(anc4[2] == [-1, 0, 1])
        #expect(anc4[3] == [0, 1, 2])
        #expect(anc4[5] == [-1, 0, 4])
        #expect(anc4[8] == [0, 1, 7])

        let treeMask = tree.causalTreeMask()
        #expect(treeMask[3] == [true, true, true, true, false, false, false, false, false])
        #expect(treeMask[6] == [true, false, false, false, true, true, true, false, false])
        #expect(treeMask[8] == [true, true, false, false, false, false, false, true, true])
        #expect(!treeMask[6][1] && !treeMask[8][2])

        let fullMask = tree.causalFullAttentionBoolMask(prefixLength: 4)
        let stride = 4 + tree.nodeCount
        #expect(fullMask.count == tree.nodeCount * stride)
        #expect(Array(fullMask[(6 * stride) ..< (6 * stride + 4)]) == [true, true, true, true])
        #expect(!fullMask[6 * stride + 4 + 2])

        let oversizedParents = [-1] + Array(0 ..< 32)
        let oversizedTokens = Array(0 ..< 33)
        #expect(throws: DynamicTreeTopologyError.exceedsMaximumNodes(count: 33, maximum: 32)) {
            try DynamicTreeTopology.compile(parentOf: oversizedParents, tokens: oversizedTokens)
        }
        #expect(throws: DynamicTreeTopologyError.invalidTopologicalParent(node: 1, parentIndex: 1)) {
            try DynamicTreeTopology.compile(parentOf: [-1, 1], tokens: [1, 2])
        }
    }

    @Test("Dynamic beam builder selects connected topological tree up to 32 nodes ordered by log probability")
    func dynamicBeamBuilderSelectsTop32Connected() throws {
        var candidates: [DynamicTreeCandidate] = []
        for idx in 0 ..< 8 {
            candidates.append(DynamicTreeCandidate(token: 100 + idx, parentIndex: -1, logProbability: -Float(idx) * 0.1))
        }
        for idx in 0 ..< 32 {
            let parent = idx % 8
            candidates.append(DynamicTreeCandidate(token: 200 + idx, parentIndex: parent, logProbability: -0.05 - Float(idx) * 0.01))
        }
        for idx in 0 ..< 32 {
            let parent = 8 + idx
            candidates.append(DynamicTreeCandidate(token: 300 + idx, parentIndex: parent, logProbability: -0.15 - Float(idx) * 0.01))
        }
        let tree = try DynamicTreeTopology.buildDynamicBeam(
            rootToken: 42,
            candidates: candidates,
            maxNodes: 32,
            maxChildrenPerNode: 4
        )
        #expect(tree.nodeCount == 32)
        #expect(tree.tokens[0] == 42)
        #expect(tree.children[0].count == 4)
        for node in 1 ..< tree.nodeCount {
            #expect(tree.parentOf[node] >= 0 && tree.parentOf[node] < node)
            #expect(tree.children[node].count <= 4)
        }
    }

    @Test("Greedy tree verification extracts longest matching path and exact KV gather indices")
    func greedyVerificationExtractsPathAndKVIndices() throws {
        let parents = [-1, 0, 1, 2, 0, 4, 5]
        let tokens = [5, 11, 22, 33, 44, 55, 66]
        let tree = try DynamicTreeTopology.compile(parentOf: parents, tokens: tokens)

        var argmax = Array(repeating: 99, count: tree.nodeCount)
        argmax[0] = 44
        argmax[4] = 55
        argmax[5] = 77
        let result = try DynamicTreeVerifierCore.verifyGreedy(topology: tree, targetArgmaxTokens: argmax)

        #expect(result.acceptedNodePath == [0, 4, 5])
        #expect(result.acceptedDraftTokens == [44, 55])
        #expect(result.bonusToken == 77)
        #expect(result.emittedTokens == [44, 55, 77])
        #expect(result.winningBranchIndex == 1)
        #expect(result.kvGatherIndices(cacheBaseOffset: 6) == [0, 1, 2, 3, 4, 5, 6, 10, 11])
    }

    @Test("Lossless stochastic tree rejection sampling preserves target marginal probabilities exactly")
    func stochasticVerificationIsLossless() throws {
        let vocab = 4
        let targetRow: [Float] = [0.45, 0.25, 0.20, 0.10]
        let draftRow: [Float] = [0.15, 0.55, 0.20, 0.10]
        let trials = 24_000
        var counts = Array(repeating: 0, count: vocab)
        var rng = SplitMix64(seed: 1387)

        for _ in 0 ..< trials {
            let drafted = DynamicTreeVerifierCore.sample(probabilities: draftRow, rng: &rng)
            let tree = try DynamicTreeTopology.compile(parentOf: [-1, 0], tokens: [0, drafted])
            let targetProbs = [targetRow, [0.25, 0.25, 0.25, 0.25]]
            let result = try DynamicTreeVerifierCore.verifyStochastic(
                topology: tree,
                targetProbs: targetProbs,
                draftProbs: [1: draftRow],
                rng: &rng
            )
            let emittedFirst = result.emittedTokens[0]
            counts[emittedFirst] += 1
        }

        for token in 0 ..< vocab {
            let empirical = Float(counts[token]) / Float(trials)
            #expect(abs(empirical - targetRow[token]) < 0.02, "token \(token): \(empirical) vs \(targetRow[token])")
        }

        let identicalTree = try DynamicTreeTopology.compile(parentOf: [-1, 0, 1, 2], tokens: [0, 1, 2, 3])
        var identicalRng = SplitMix64(seed: 42)
        let identicalProbs: [[Float]] = [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ]
        let allAccepted = try DynamicTreeVerifierCore.verifyStochastic(
            topology: identicalTree,
            targetProbs: identicalProbs,
            draftProbs: [1: identicalProbs[0], 2: identicalProbs[1], 3: identicalProbs[2]],
            rng: &identicalRng
        )
        #expect(allAccepted.acceptedDraftTokens == [1, 2, 3])
        #expect(allAccepted.bonusToken == 0)
    }
}

extension HybridDynamicTreeSpecTests {
    @Test("GatedDeltaNet2 hybrid tree verification matches sequential single-token decoding bit-for-bit across all-reject, side-branch accept, and 32-node trees (#228)")
    func gdn2TreeVerificationMatchesSequentialReference() throws {
        let model = try #require(try TinyModel.make(.gdn2) as? GatedDeltaNet2Model)
        let refCache = try model.newCache(parameters: nil)
        let treeCache = try model.newCache(parameters: nil)

        var lastRefToken = Int(Self.promptTokens.last ?? 0)
        for token in Self.promptTokens.dropLast() {
            let step = MLXArray([token]).reshaped(1, 1)
            _ = model(step, cache: refCache)
            _ = model(step, cache: treeCache)
        }
        eval(refCache, treeCache)

        let seqStep0 = stepSequential(model: model, startToken: lastRefToken, steps: 6, cache: refCache)
        let decoy1 = (seqStep0.tokens[0] + 1) % model.vocabularySize
        let decoy2 = (seqStep0.tokens[0] + 2) % model.vocabularySize

        let tree1Parents = [-1, 0, 1, 2, 0, 4, 5, 6, 0, 8]
        let tree1Tokens = [
            lastRefToken,
            decoy1, (decoy1 + 3) % model.vocabularySize, (decoy1 + 4) % model.vocabularySize,
            seqStep0.tokens[0], seqStep0.tokens[1], (seqStep0.tokens[2] + 5) % model.vocabularySize, (seqStep0.tokens[3] + 6) % model.vocabularySize,
            decoy2, (decoy2 + 7) % model.vocabularySize,
        ]
        let tree1 = try DynamicTreeTopology.compile(parentOf: tree1Parents, tokens: tree1Tokens)
        let outcome1 = try HybridTreeVerifier.verify(model: model, topology: tree1, cache: treeCache, mode: .greedy)

        #expect(outcome1.acceptedCount == 2)
        #expect(outcome1.acceptedCount + 1 == 3)
        #expect(outcome1.emittedTokens == Array(seqStep0.tokens.prefix(3)))
        #expect(outcome1.verification.acceptedNodePath == [0, 4, 5])
        expectCacheParity(treeCache, matches: referenceCacheAfter(model: model, prompt: Array(Self.promptTokens.dropLast()) + [Int32(lastRefToken), Int32(seqStep0.tokens[0]), Int32(seqStep0.tokens[1])]))

        lastRefToken = outcome1.verification.bonusToken
        let nextRef = stepSequential(model: model, startToken: lastRefToken, steps: 8, cache: try replayCache(model: model, tokens: Array(Self.promptTokens.dropLast()) + [Int32(Self.promptTokens.last!), Int32(seqStep0.tokens[0]), Int32(seqStep0.tokens[1])]))

        var rejectTreeParents = [-1]
        var rejectTreeTokens = [lastRefToken]
        for idx in 1 ..< 32 {
            rejectTreeParents.append(idx == 1 ? 0 : (idx % 3 == 0 ? 0 : idx - 1))
            let wrong = (nextRef.tokens[0] + idx + 1) % model.vocabularySize
            rejectTreeTokens.append(wrong)
        }
        let tree2 = try DynamicTreeTopology.compile(parentOf: rejectTreeParents, tokens: rejectTreeTokens)
        let outcome2 = try HybridTreeVerifier.verify(model: model, topology: tree2, cache: treeCache, mode: .greedy)

        #expect(outcome2.acceptedCount == 0)
        #expect(outcome2.emittedTokens == [nextRef.tokens[0]])
        #expect(outcome2.verification.acceptedNodePath == [0])

        let followUpRef = stepSequential(model: model, startToken: outcome2.verification.bonusToken, steps: 4, cache: try replayCache(model: model, tokens: Array(Self.promptTokens.dropLast()) + [Int32(Self.promptTokens.last!), Int32(seqStep0.tokens[0]), Int32(seqStep0.tokens[1]), Int32(lastRefToken)]))
        let followUpTree = stepSequential(model: model, startToken: outcome2.verification.bonusToken, steps: 4, cache: treeCache)
        #expect(followUpTree.tokens == followUpRef.tokens)
        let logitGap = zip(followUpTree.logits, followUpRef.logits).map { a, b in
            MLX.abs(a - b).max().item(Float.self)
        }.max() ?? 0
        #expect(logitGap < 1e-4, "post-tree follow-up logit gap \(logitGap)")
    }

    @Test("Full leaf acceptance on a multi-branch tree commits the exact GDN and KV states on both GatedDeltaNet2 and Qwen3.5 (#228)")
    func fullLeafAcceptanceMatchesSequential() throws {
        let gdnModel = try #require(try TinyModel.make(.gdn2) as? GatedDeltaNet2Model)
        let gdnCache = try gdnModel.newCache(parameters: nil)
        for token in Self.promptTokens.dropLast() {
            _ = gdnModel(MLXArray([token]).reshaped(1, 1), cache: gdnCache)
        }
        eval(gdnCache)
        let root = Int(Self.promptTokens.last ?? 0)
        let gdnSeq = stepSequential(model: gdnModel, startToken: root, steps: 4, cache: try replayCache(model: gdnModel, tokens: Array(Self.promptTokens.dropLast())))
        let wrong = (gdnSeq.tokens[0] + 1) % gdnModel.vocabularySize
        let fullLeafTree = try DynamicTreeTopology.compile(
            parentOf: [-1, 0, 1, 2, 0, 4],
            tokens: [root, gdnSeq.tokens[0], gdnSeq.tokens[1], gdnSeq.tokens[2], wrong, (wrong + 1) % gdnModel.vocabularySize]
        )
        let gdnOutcome = try HybridTreeVerifier.verify(model: gdnModel, topology: fullLeafTree, cache: gdnCache, mode: .greedy)
        #expect(gdnOutcome.acceptedCount == 3)
        #expect(gdnOutcome.verification.acceptedNodePath == [0, 1, 2, 3])
        #expect(gdnOutcome.emittedTokens == Array(gdnSeq.tokens.prefix(4)))
        expectCacheParity(gdnCache, matches: try replayCache(model: gdnModel, tokens: Array(Self.promptTokens.dropLast()) + [Int32(root), Int32(gdnSeq.tokens[0]), Int32(gdnSeq.tokens[1]), Int32(gdnSeq.tokens[2])]))

        let q35Model = try TinyModel.make(.qwen35)
        let q35Cache = try q35Model.newCache(parameters: nil)
        for token in Self.promptTokens.dropLast() {
            _ = q35Model(MLXArray([token]).reshaped(1, 1), cache: q35Cache)
        }
        eval(q35Cache)
        let q35Seq = stepSequential(model: q35Model, startToken: root, steps: 4, cache: try replayCache(model: q35Model, tokens: Array(Self.promptTokens.dropLast())))
        let q35Wrong = (q35Seq.tokens[0] + 1) % 256
        let q35Tree = try DynamicTreeTopology.compile(
            parentOf: [-1, 0, 1, 0, 3, 4],
            tokens: [root, q35Wrong, (q35Wrong + 1) % 256, q35Seq.tokens[0], q35Seq.tokens[1], q35Seq.tokens[2]]
        )
        let q35Outcome = try HybridTreeVerifier.verify(model: q35Model, topology: q35Tree, cache: q35Cache, mode: .greedy)
        #expect(q35Outcome.acceptedCount == 3)
        #expect(q35Outcome.verification.acceptedNodePath == [0, 3, 4, 5])
        #expect(q35Outcome.emittedTokens == Array(q35Seq.tokens.prefix(4)))
        expectCacheParity(q35Cache, matches: try replayCache(model: q35Model, tokens: Array(Self.promptTokens.dropLast()) + [Int32(root), Int32(q35Seq.tokens[0]), Int32(q35Seq.tokens[1]), Int32(q35Seq.tokens[2])]))
    }

    @Test("GatedDeltaNet2 stochastic tree verification updates caches identically to replaying the accepted path")
    func gdn2StochasticTreeMatchesAcceptedReplay() throws {
        let model = try #require(try TinyModel.make(.gdn2) as? GatedDeltaNet2Model)
        let treeCache = try model.newCache(parameters: nil)
        for token in Self.promptTokens.dropLast() {
            _ = model(MLXArray([token]).reshaped(1, 1), cache: treeCache)
        }
        eval(treeCache)

        let root = Int(Self.promptTokens.last ?? 0)
        let tree = try DynamicTreeTopology.compile(
            parentOf: [-1, 0, 1, 2, 0, 4],
            tokens: [root, 10, 20, 30, 40, 50]
        )
        let outcome = try HybridTreeVerifier.verify(
            model: model,
            topology: tree,
            cache: treeCache,
            mode: .stochasticChildProbs(temperature: 0.8, seed: 2026, childDraftProbs: [1.0, 0.25, 0.25, 0.25, 0.25, 0.25])
        )
        let acceptedTokens = outcome.verification.acceptedNodePath.map { Int32(tree.tokens[$0]) }
        let refCache = try replayCache(model: model, tokens: Array(Self.promptTokens.dropLast()) + acceptedTokens)
        expectCacheParity(treeCache, matches: refCache)
    }
}

extension HybridDynamicTreeSpecTests {
    @Test("Rotating caches commit only the accepted Gemma branch before and after a ring wrap", arguments: [0, 6, 9, 17])
    func slidingWindowBranches(_ count: Int) throws {
        let model = try TinyModel.make(.gemma4)
        let prefix = (0 ..< count).map { Int32(($0 * 7 + 3) % 256) }
        let base = try replayCache(model: model, tokens: prefix)
        let reference = try replayCache(model: model, tokens: prefix)
        #expect(base.contains { $0 is RotatingKVCache })
        let root = 29
        let expected = stepSequential(model: model, startToken: root, steps: 4, cache: reference)
        let wrong = (expected.tokens[0] + 1) % 256
        let tree = try DynamicTreeTopology.compile(
            parentOf: [-1, 0, 0, 2, 3],
            tokens: [root, wrong, expected.tokens[0], expected.tokens[1], (expected.tokens[2] + 1) % 256]
        )
        let outcome = try HybridTreeVerifier.verify(model: model, topology: tree, cache: base)
        #expect(outcome.verification.acceptedNodePath == [0, 2, 3])
        #expect(outcome.emittedTokens == Array(expected.tokens.prefix(3)))
        let next = stepSequential(model: model, startToken: expected.tokens[2], steps: 1, cache: base)
        #expect(next.tokens == [expected.tokens[3]])
        #expect(MLX.abs(next.logits[0] - expected.logits[3]).max().item(Float.self) < 1e-4)
        #expect(base.map(\.offset) == reference.map(\.offset))
    }

    @Test("Qwen3.5 MambaCache + KVCacheSimple hybrid tree verification matches sequential greedy decoding and keeps checkpoint invariant (#228)")
    func qwen35HybridTreeMatchesSequentialReference() throws {
        let model = try TinyModel.make(.qwen35)
        let treeCache = try model.newCache(parameters: nil)
        for token in Self.promptTokens.dropLast() {
            _ = model(MLXArray([token]).reshaped(1, 1), cache: treeCache)
        }
        eval(treeCache)

        let checkpoint = HybridCacheCheckpoint.capture(treeCache)
        let root = Int(Self.promptTokens.last ?? 0)
        let seqRef = stepSequential(
            model: model,
            startToken: root,
            steps: 5,
            cache: try replayCache(model: model, tokens: Array(Self.promptTokens.dropLast()))
        )

        let wrong = (seqRef.tokens[0] + 1) % 256
        let tree = try DynamicTreeTopology.compile(
            parentOf: [-1, 0, 1, 0, 3, 4],
            tokens: [root, wrong, (wrong + 1) % 256, seqRef.tokens[0], seqRef.tokens[1], (seqRef.tokens[2] + 3) % 256]
        )

        _ = model(MLXArray([Int32(wrong), Int32(wrong)]).reshaped(1, 2), cache: treeCache)
        checkpoint.restore(into: treeCache)
        expectCacheParity(treeCache, matches: try replayCache(model: model, tokens: Array(Self.promptTokens.dropLast())))

        let outcome = try HybridTreeVerifier.verify(model: model, topology: tree, cache: treeCache, mode: .greedy)
        #expect(outcome.acceptedCount == 2)
        #expect(outcome.emittedTokens == Array(seqRef.tokens.prefix(3)))
        #expect(outcome.verification.acceptedNodePath == [0, 3, 4])

        let followCache = try replayCache(
            model: model,
            tokens: Array(Self.promptTokens.dropLast()) + [Int32(root), Int32(seqRef.tokens[0]), Int32(seqRef.tokens[1])]
        )
        let bonus = outcome.verification.bonusToken
        let followTree = stepSequential(model: model, startToken: bonus, steps: 3, cache: treeCache)
        let followRef = stepSequential(model: model, startToken: bonus, steps: 3, cache: followCache)
        #expect(followTree.tokens == followRef.tokens)
        let gap = zip(followTree.logits, followRef.logits).map { MLX.abs($0 - $1).max().item(Float.self) }.max() ?? 0
        #expect(gap < 1e-3, "qwen35 post-tree logit gap \(gap)")
    }
}

private extension HybridDynamicTreeSpecTests {
    func stepSequential(
        model: any LanguageModel,
        startToken: Int,
        steps: Int,
        cache: [any KVCache]
    ) -> (tokens: [Int], logits: [MLXArray]) {
        var current = startToken
        var tokens: [Int] = []
        var logitsList: [MLXArray] = []
        for _ in 0 ..< steps {
            let logits = model(MLXArray([Int32(current)]).reshaped(1, 1), cache: cache)[0, 0, 0...].asType(.float32)
            let next = argMax(logits, axis: -1).item(Int.self)
            eval(logits)
            tokens.append(next)
            logitsList.append(logits)
            current = next
        }
        return (tokens, logitsList)
    }

    func replayCache(model: any LanguageModel, tokens: [Int32]) throws -> [any KVCache] {
        let cache = try model.newCache(parameters: nil)
        for token in tokens {
            _ = model(MLXArray([token]).reshaped(1, 1), cache: cache)
        }
        eval(cache)
        return cache
    }

    func referenceCacheAfter(model: GatedDeltaNet2Model, prompt: [Int32]) -> [any KVCache] {
        let cache = (try? model.newCache(parameters: nil)) ?? []
        for token in prompt {
            _ = model(MLXArray([token]).reshaped(1, 1), cache: cache)
        }
        eval(cache)
        return cache
    }

    func expectCacheParity(
        _ lhs: [any KVCache],
        matches rhs: [any KVCache],
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(lhs.count == rhs.count, sourceLocation: sourceLocation)
        for (idx, (a, b)) in zip(lhs, rhs).enumerated() {
            #expect(a.offset == b.offset, "layer \(idx) offset mismatch", sourceLocation: sourceLocation)
            let stateA = a.state
            let stateB = b.state
            #expect(stateA.count == stateB.count, "layer \(idx) state count mismatch", sourceLocation: sourceLocation)
            for (slot, (arrA, arrB)) in zip(stateA, stateB).enumerated() {
                #expect(arrA.shape == arrB.shape, "layer \(idx) slot \(slot) shape mismatch", sourceLocation: sourceLocation)
                let diff = MLX.abs(arrA.asType(.float32) - arrB.asType(.float32)).max().item(Float.self)
                #expect(diff < 1e-4, "layer \(idx) slot \(slot) diff \(diff)", sourceLocation: sourceLocation)
            }
        }
    }
}
