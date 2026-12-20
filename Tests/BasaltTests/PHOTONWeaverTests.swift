import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON Weaver Tree-Weaving Speculative Decoder (#1483)")
struct PHOTONWeaverTests {
    private static func makePhotonVariant(
        from base: PHOTONModel,
        chunkFactors: [Int] = [4, 2],
        mode: PHOTONDecodingMode = .hierGen,
        gemma4Style: Bool = false
    ) -> PHOTONModel {
        var cfg = base.configuration
        cfg.chunkFactors = chunkFactors
        cfg.decodingMode = mode
        if gemma4Style {
            cfg.qkNorm = true
            cfg.gemma4.fourNormBlock = true
            cfg.gemma4.attentionKEqV = true
            cfg.gemma4.vNorm = true
            cfg.gemma4.layerScalar = true
            cfg.gemma4.fullPartialRotaryFactor = 0.5
        }
        let model = PHOTONModel(cfg)
        model.train(false)
        return model
    }

    private static func sequentialGreedyTokens(
        model: PHOTONModel,
        prompt: [Int],
        count: Int,
        mode: PHOTONDecodingMode
    ) throws -> [Int] {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let logits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: mode)
        let first = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(first)
        var next = Int(first.item(Int32.self))
        var out: [Int] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            out.append(next)
            let hidden = model.forwardSingleStepHidden(token: next, caches: caches, mode: mode)
            let nextID = MLX.argMax(model.projectLogits(hidden)[0, -1, 0...], axis: -1)
            eval(nextID)
            next = Int(nextID.item(Int32.self))
        }
        return out
    }

    private static func sequentialPhiloxTokens(
        model: PHOTONModel,
        prompt: [Int],
        count: Int,
        temperature: Float,
        seed: UInt64,
        mode: PHOTONDecodingMode
    ) throws -> [Int] {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let sampler = PhiloxGumbelSampler(requestSeed: seed, temperature: temperature, domain: .target)
        let logits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: mode)
        let first = try sampler.sample(logits: logits[0, -1, 0...], position: 0, domain: .target)
        eval(first)
        var next = Int(first.item(Int32.self))
        var out: [Int] = []
        out.reserveCapacity(count)
        for step in 0 ..< count {
            out.append(next)
            let hidden = model.forwardSingleStepHidden(token: next, caches: caches, mode: mode)
            let stepLogits = model.projectLogits(hidden)
            let sampled = try sampler.sample(logits: stepLogits[0, -1, 0...], position: UInt32(step + 1), domain: .target)
            eval(sampled)
            next = Int(sampled.item(Int32.self))
        }
        return out
    }

    @Test("PHOTONWeaverCore config validation, chunk-bounded tree budgets, top-K marginals, and slot normalization")
    func valueCoreBudgetAndMarginalExtraction() throws {
        var config = PHOTONWeaverConfig(maxNodes: 16, topKPerSlot: 3, maxBranchingPerParent: 2, maxDepth: 4)
        config.useMetalLinearizer = false
        config.prngSeed = 99
        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(PHOTONWeaverConfig.self, from: encoded)
        #expect(decoded == config)
        _ = try decoded.validated()

        #expect(throws: BasaltError.self) { _ = try PHOTONWeaverConfig(maxNodes: 0).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONWeaverConfig(maxNodes: 33).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONWeaverConfig(topKPerSlot: 0).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONWeaverConfig(edgeTemperature: 0).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONWeaverConfig(minEdgeLogProb: 0.5).validated() }

        let budget = PHOTONWeaverCore.computeBudget(config: config, remainingCapacity: 4, availableSlots: 8)
        #expect(budget.maxDepth == 3)
        #expect(budget.maxDepth < budget.remainingCapacity)
        #expect(budget.nodeBudget <= DynamicTreeTopology.maximumNodes)

        let boundaryBudget = PHOTONWeaverCore.computeBudget(config: config, remainingCapacity: 1, availableSlots: 4)
        #expect(boundaryBudget.maxDepth == 0)
        #expect(boundaryBudget.nodeBudget == 1)

        let rows: [[Float]] = [
            [0.1, 2.5, 2.5, -1.0, 0.4],
            [-0.5, 0.2, 3.0, 1.5, -2.0],
            [1.2, 0.8, 0.3, 4.0, 2.0],
        ]
        let marginals = PHOTONWeaverCore.extractTopKMarginals(logitsRows: rows, topK: 3)
        #expect(marginals.count == 3)
        #expect(marginals[0][0].tokenID == 1)
        #expect(marginals[0][1].tokenID == 2)
        #expect(marginals[1][0].tokenID == 2)

        let slots = PHOTONWeaverCore.buildCandidateSlots(rootToken: 7, stepCandidates: marginals, budget: budget)
        #expect(slots.first?.parentSlot == -1)
        #expect(slots.first?.depth == 0)
        for idx in 1 ..< slots.count {
            #expect(slots[idx].parentSlot >= 0 && slots[idx].parentSlot < idx)
            #expect(slots[idx].depth < budget.remainingCapacity)
        }

        let normLPs = PHOTONWeaverCore.normalizeSiblingEdgeLogProbs(slots: slots, rawScores: slots.map(\.edgeLogProb))
        #expect(normLPs[0] == 0.0)
        let depth1Sum = zip(slots, normLPs)
            .filter { $0.0.parentSlot == 0 }
            .reduce(Float(0)) { $0 + Foundation.exp($1.1) }
        #expect(Swift.abs(depth1Sum - 1.0) < 1e-4)
    }
}

extension PHOTONWeaverTests {
    @Test("PHOTONWeaverModule shares vocab, matches zero-shot fallback at init, and round-trips safetensors")
    func weaverModuleZeroShotAndSafetensorsRoundTrip() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let weaver = PHOTONWeaverModule(photonConfig: model.configuration, modelDim: 32, numLayers: 2, numHeads: 4)
        weaver.train(false)

        let hasDuplicateVocab = weaver.parameters().flattened().contains { _, tensor in
            tensor.shape.contains(model.vocabularySize)
        }
        #expect(!hasDuplicateVocab)

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4), cache: caches, mode: .hierGen)
        let latent = try #require(caches[0].activeLatent)

        let slots = [
            PHOTONWeaverCandidateSlot(tokenID: 5, parentSlot: -1, depth: 0, edgeLogProb: 0.0, rank: 0),
            PHOTONWeaverCandidateSlot(tokenID: 6, parentSlot: 0, depth: 1, edgeLogProb: -0.3, rank: 0),
            PHOTONWeaverCandidateSlot(tokenID: 7, parentSlot: 0, depth: 1, edgeLogProb: -1.1, rank: 1),
            PHOTONWeaverCandidateSlot(tokenID: 8, parentSlot: 1, depth: 2, edgeLogProb: -0.5, rank: 0),
            PHOTONWeaverCandidateSlot(tokenID: 9, parentSlot: 1, depth: 2, edgeLogProb: -1.4, rank: 1),
        ]

        let zeroShot = PHOTONWeaverModule.zeroShotEdgeLogProbs(slots: slots)
        let initScores = weaver.scoreCandidateSlots(slots: slots, activeLatent: latent, model: model)
        for (lhs, rhs) in zip(zeroShot, initScores) {
            #expect(Swift.abs(lhs - rhs) < 1e-5)
        }

        try weaver.update(parameters: ModuleParameters.unflattened(["residual_scale": MLXArray([Float(0.5)])]), verify: .noUnusedKeys)
        weaver.invalidateCompiledTraces()
        let calibrated = weaver.scoreCandidateSlots(slots: slots, activeLatent: latent, model: model)
        #expect(calibrated.allSatisfy { $0.isFinite && $0 <= 0.0 })
        #expect(calibrated[0] == 0.0)

        let tempDir = FileManager.default.temporaryDirectory.appending(path: "photon-weaver-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try weaver.save(to: tempDir)
        let loadedFromDir = try PHOTONWeaverModule.load(from: tempDir, rmsNormEps: model.configuration.rmsNormEps)
        let dirScores = loadedFromDir.scoreCandidateSlots(slots: slots, activeLatent: latent, model: model)
        for (lhs, rhs) in zip(calibrated, dirScores) {
            #expect(Swift.abs(lhs - rhs) < 1e-6)
        }

        let singleFileURL = tempDir.appending(component: "single_adapter.safetensors")
        try weaver.save(to: singleFileURL)
        let loadedFromFile = try PHOTONWeaverModule.load(from: singleFileURL, rmsNormEps: model.configuration.rmsNormEps)
        let fileScores = loadedFromFile.scoreCandidateSlots(slots: slots, activeLatent: latent, model: model)
        for (lhs, rhs) in zip(calibrated, fileScores) {
            #expect(Swift.abs(lhs - rhs) < 1e-6)
        }
    }

    @Test("PHOTONChunkLocalDecoder.decodeTree matches serial L0 branch outputs rollback-free and commits winning KV",
          arguments: [false, true])
    func treeAttentionRollbackFreeAndBranchParity(gemma4Style: Bool) throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [4, 2], mode: .hierGen, gemma4Style: gemma4Style)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]

        let treeCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: treeCaches, mode: .hierGen)
        let savedKVPos = treeCaches[0].decoderWindowPositions

        let parents = [-1, 0, 0, 1, 2, 2, 4]
        let tokens = [10, 11, 12, 13, 14, 15, 16]
        let topology = try DynamicTreeTopology.compile(parentOf: parents, tokens: tokens)
        let treeEmb = model.scaledEmbeddings(model.decoderEmbedTokens(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)))
        let treeResult = model.levels[0].decoder.decodeTree(treeEmb, topology: topology, cache: treeCaches[0])
        eval(treeResult.hidden)

        #expect(treeCaches[0].decoderWindowPositions == savedKVPos)

        for branch in topology.rootToLeafPaths {
            let refCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
            _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: refCaches, mode: .hierGen)
            let branchTokens = branch.map { topology.tokens[$0] }
            let branchEmb = model.scaledEmbeddings(
                model.decoderEmbedTokens(MLXArray(branchTokens.map(Int32.init)).reshaped(1, branchTokens.count))
            )
            let serialHidden = model.levels[0].decoder(branchEmb, caches: refCaches[0].decoderCaches())
            eval(serialHidden)

            for (step, nodeIdx) in branch.enumerated() {
                let treeSlice = treeResult.hidden[0, nodeIdx, 0...].asType(.float32)
                let serialSlice = serialHidden[0, step, 0...].asType(.float32)
                let maxDiff = MLX.max(MLX.abs(treeSlice - serialSlice)).item(Float.self)
                #expect(maxDiff < 1e-4)
            }
        }

        let winningPath = [0, 2, 4]
        model.levels[0].decoder.commitTreeCaptures(treeResult.captures, acceptedNodePath: winningPath, into: treeCaches[0])
        #expect(treeCaches[0].decoderWindowPositions == savedKVPos + winningPath.count)

        let refWinCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: refWinCaches, mode: .hierGen)
        let winTokens = winningPath.map { topology.tokens[$0] }
        let winEmb = model.scaledEmbeddings(model.decoderEmbedTokens(MLXArray(winTokens.map(Int32.init)).reshaped(1, winTokens.count)))
        _ = model.levels[0].decoder(winEmb, caches: refWinCaches[0].decoderCaches())

        for layerIdx in 0 ..< treeCaches[0].decoderLayers {
            let kSlot = 2 * treeCaches[0].encoderLayers + layerIdx
            let vSlot = kSlot + treeCaches[0].decoderLayers
            let treeK = try #require(treeCaches[0][kSlot])
            let refK = try #require(refWinCaches[0][kSlot])
            let treeV = try #require(treeCaches[0][vSlot])
            let refV = try #require(refWinCaches[0][vSlot])
            eval(treeK, refK, treeV, refV)
            #expect(MLX.max(MLX.abs(treeK.asType(.float32) - refK.asType(.float32))).item(Float.self) < 1e-4)
            #expect(MLX.max(MLX.abs(treeV.asType(.float32) - refV.asType(.float32))).item(Float.self) < 1e-4)
        }
    }
}

extension PHOTONWeaverTests {
    private static func runWeaverGreedyTokens(
        model: PHOTONModel,
        drafter: PHOTONLevel0DFlashDrafter,
        weaver: PHOTONWeaverModule?,
        prompt: [Int],
        count: Int,
        mode: PHOTONDecodingMode
    ) throws -> [Int] {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let logits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: mode)
        let first = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(first)
        var pending = Int(first.item(Int32.self))
        var out: [Int] = []
        let chunkSize = model.configuration.chunkFactors[0]
        var weaverCfg = PHOTONWeaverConfig(maxNodes: 12, topKPerSlot: 3, maxBranchingPerParent: 2)
        weaverCfg.useMetalLinearizer = false

        while out.count < count {
            out.append(pending)
            if out.count >= count { break }
            let remaining = chunkSize - (caches[0].offset % chunkSize)
            if remaining >= 2, out.count + (remaining - 1) <= count {
                let draft = try model.draftWeaverTree(
                    anchorToken: pending,
                    drafter: drafter,
                    weaver: weaver,
                    caches: caches,
                    config: weaverCfg
                )
                #expect(draft.topology.maxDepth < remaining)
                #expect(draft.topology.nodeCount <= DynamicTreeTopology.maximumNodes)
                let res = try model.verifyWeaverTree(
                    draft: draft,
                    caches: caches,
                    mode: mode,
                    sampling: .greedy,
                    completeBoundary: true
                )
                let committed = res.chunkCompleted ? res.emittedTokens.count : res.acceptedDraftCount
                out.append(contentsOf: res.emittedTokens.prefix(Swift.min(committed, count - out.count)))
                guard out.count < count, let nxt = res.nextPendingToken else { break }
                pending = nxt
                continue
            }
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: mode)
            let nextID = MLX.argMax(model.projectLogits(hidden)[0, -1, 0...], axis: -1)
            eval(nextID)
            pending = Int(nextID.item(Int32.self))
        }
        return out
    }

    @Test("PHOTON Weaver greedy parity vs serial L0 across modes/chunkFactors, alternate-branch hit, and zero L1 calls",
          arguments: [PHOTONDecodingMode.hierGen, .recGen], [2, 4])
    func weaverGreedyParityAndAlternateBranchRecovery(mode: PHOTONDecodingMode, chunkFactor0: Int) throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [chunkFactor0, 2], mode: mode)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 2)
        let weaver = PHOTONWeaverModule(photonConfig: model.configuration, modelDim: 32, numLayers: 1, numHeads: 4)
        drafter.train(false)
        weaver.train(false)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]

        let expected = try Self.sequentialGreedyTokens(model: model, prompt: prompt, count: 16, mode: mode)
        let zeroShotOut = try Self.runWeaverGreedyTokens(
            model: model, drafter: drafter, weaver: nil, prompt: prompt, count: 16, mode: mode
        )
        let adapterOut = try Self.runWeaverGreedyTokens(
            model: model, drafter: drafter, weaver: weaver, prompt: prompt, count: 16, mode: mode
        )
        #expect(zeroShotOut == expected)
        #expect(adapterOut == expected)

        let altCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: altCaches, mode: mode)
        let l1EncBefore = altCaches[1].encoderKVPositions
        let l1DecBefore = altCaches[1].decoderWindowPositions

        let wrong1 = (expected[1] + 5) % model.vocabularySize
        let altTopology: DynamicTreeTopology
        if chunkFactor0 == 4 {
            altTopology = try DynamicTreeTopology.compile(
                parentOf: [-1, 0, 0, 1, 2, 4],
                tokens: [expected[0], wrong1, expected[1], (expected[2] + 3) % model.vocabularySize, expected[2], expected[3]]
            )
        } else {
            altTopology = try DynamicTreeTopology.compile(
                parentOf: [-1, 0, 0],
                tokens: [expected[0], wrong1, expected[1]]
            )
        }
        let altRes = try model.verifyWeaverTree(
            topology: altTopology,
            caches: altCaches,
            mode: mode,
            sampling: .greedy,
            completeBoundary: false
        )
        #expect(altRes.acceptedDraftCount == chunkFactor0 - 1)
        #expect(altRes.acceptedDraftTokens == Array(expected[1 ..< chunkFactor0]))
        #expect(altRes.winningBranchIndex > 0)
        #expect(altRes.chunkCompleted == false)
        #expect(altCaches[1].encoderKVPositions == l1EncBefore)
        #expect(altCaches[1].decoderWindowPositions == l1DecBefore)
    }
}

extension PHOTONWeaverTests {
    @Test("PHOTON Weaver Philox verification achieves bit-exact parity with serial PhiloxGumbelSampler across chunks")
    func weaverPhiloxBitExactParity() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 2)
        drafter.train(false)
        let prompt = [2, 4, 6, 8, 10, 12, 14, 16]
        let temperature: Float = 0.8
        let seed: UInt64 = 4242
        let count = 16

        let expected = try Self.sequentialPhiloxTokens(
            model: model, prompt: prompt, count: count, temperature: temperature, seed: seed, mode: .hierGen
        )

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let sampler = PhiloxGumbelSampler(requestSeed: seed, temperature: temperature, domain: .target)
        let promptLogits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: .hierGen)
        let first = try sampler.sample(logits: promptLogits[0, -1, 0...], position: 0, domain: .target)
        eval(first)
        var pending = Int(first.item(Int32.self))
        var out: [Int] = []
        var pos: UInt32 = 1
        let chunkSize = model.configuration.chunkFactors[0]
        var weaverCfg = PHOTONWeaverConfig(maxNodes: 16, topKPerSlot: 4, maxBranchingPerParent: 2)
        weaverCfg.useMetalLinearizer = false

        while out.count < count {
            out.append(pending)
            if out.count >= count { break }
            let remaining = chunkSize - (caches[0].offset % chunkSize)
            if remaining >= 2, out.count + (remaining - 1) <= count {
                let draft = try model.draftWeaverTree(
                    anchorToken: pending,
                    drafter: drafter,
                    weaver: nil,
                    caches: caches,
                    config: weaverCfg
                )
                let res = try model.verifyWeaverTree(
                    draft: draft,
                    caches: caches,
                    mode: .hierGen,
                    sampling: .philox(temperature: temperature, seed: seed, basePosition: pos, domain: .target),
                    completeBoundary: true
                )
                let committed = res.chunkCompleted ? res.emittedTokens.count : res.acceptedDraftCount
                out.append(contentsOf: res.emittedTokens.prefix(Swift.min(committed, count - out.count)))
                pos &+= UInt32(res.chunkCompleted ? remaining : res.committedNodeCount)
                guard out.count < count, let nxt = res.nextPendingToken else { break }
                pending = nxt
                continue
            }
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: .hierGen)
            let sampled = try sampler.sample(logits: model.projectLogits(hidden)[0, -1, 0...], position: pos, domain: .target)
            eval(sampled)
            pending = Int(sampled.item(Int32.self))
            pos &+= 1
        }
        #expect(out == expected)
    }

    @Test("PHOTON Weaver stochastic rejection sampling, boundary-only capacity, and depth bound enforcement")
    func weaverStochasticRejectionAndBoundaryGuards() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        let oracle = try Self.sequentialGreedyTokens(model: model, prompt: prompt, count: 5, mode: .hierGen)

        let refCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: refCaches, mode: .hierGen)
        let chainTokens = Array(oracle[0 ..< 4])
        let chainTopology = try DynamicTreeTopology.compile(parentOf: [-1, 0, 1, 2], tokens: chainTokens)
        let emb = model.scaledEmbeddings(model.decoderEmbedTokens(MLXArray(chainTokens.map(Int32.init)).reshaped(1, 4)))
        let treeOut = model.levels[0].decoder.decodeTree(emb, topology: chainTopology, cache: refCaches[0])
        let targetLogits = model.projectLogits(treeOut.hidden)
        let targetProbs = MLX.softmax(targetLogits[0].asType(.float32) / Float(0.7), axis: -1)
        eval(targetProbs)
        let vocab = model.vocabularySize
        let flat = targetProbs.asArray(Float.self)
        var exactDraftDists: [Int: [Float]] = [:]
        for node in 1 ..< 4 {
            let parentStart = (node - 1) * vocab
            exactDraftDists[node] = Array(flat[parentStart ..< (parentStart + vocab)])
        }

        let acceptCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: acceptCaches, mode: .hierGen)
        let acceptRes = try model.verifyWeaverTree(
            topology: chainTopology,
            caches: acceptCaches,
            mode: .hierGen,
            sampling: .stochasticFullDraft(temperature: 0.7, seed: 123, draftProbs: exactDraftDists),
            completeBoundary: true
        )
        #expect(acceptRes.acceptedDraftCount == 3)
        #expect(acceptRes.chunkCompleted == true)
        #expect(acceptRes.nextPendingToken != nil)

        let boundaryCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray([Int32(1), 2, 3]).reshaped(1, 3), cache: boundaryCaches, mode: .hierGen)
        let kvBeforeGuard = boundaryCaches[0].decoderWindowPositions
        let oversize = try DynamicTreeTopology.compile(parentOf: [-1, 0], tokens: [4, 5])
        #expect(throws: BasaltError.self) {
            _ = try model.verifyWeaverTree(topology: oversize, caches: boundaryCaches, mode: .hierGen, sampling: .greedy)
        }
        #expect(boundaryCaches[0].decoderWindowPositions == kvBeforeGuard)

        let rootOnly = try DynamicTreeTopology.compile(parentOf: [-1], tokens: [4])
        let deferred = try model.verifyWeaverTree(
            topology: rootOnly, caches: boundaryCaches, mode: .hierGen, sampling: .greedy, completeBoundary: false
        )
        #expect(deferred.chunkCompleted == false)
        #expect(deferred.nextPendingToken == 4)
        #expect(boundaryCaches[0].decoderWindowPositions == kvBeforeGuard)

        let completed = try model.verifyWeaverTree(
            topology: rootOnly, caches: boundaryCaches, mode: .hierGen, sampling: .greedy, completeBoundary: true
        )
        #expect(completed.chunkCompleted == true)
        #expect(completed.nextPendingToken != nil)
    }
}

extension PHOTONWeaverTests {
    @Test("PHOTON Weaver rejects out-of-range token IDs and mismatched marginal logits without mutating caches")
    func weaverRejectsInvalidTokenIDsAndVocabMismatch() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makePhotonVariant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 1)
        let vocab = model.vocabularySize
        let invalidIDs = [-1, vocab, Int.max]
        let validMarginals = MLXArray.zeros([1, 2, vocab], dtype: .float32)
        let badMarginals = MLXArray.zeros([1, 2, Swift.max(1, vocab - 1)], dtype: .float32)

        for bad in invalidIDs {
            let fresh = model.resolveLevelCaches(try model.newCache(parameters: nil))
            #expect(throws: BasaltError.self) {
                _ = try model.draftWeaverTree(anchorToken: bad, drafter: drafter, caches: fresh)
            }
            #expect(fresh[0].offset == 0 && fresh[0].activeLatent == nil)

            #expect(throws: BasaltError.self) {
                _ = try model.draftWeaverTree(anchorToken: 1, drafter: drafter, caches: fresh, prefixTokens: [1, bad])
            }
            #expect(fresh[0].offset == 0 && fresh[0].activeLatent == nil)

            #expect(throws: BasaltError.self) {
                _ = try model.draftWeaverTree(anchorToken: bad, marginalLogits: validMarginals, caches: fresh)
            }
            #expect(fresh[0].offset == 0 && fresh[0].activeLatent == nil)

            let badRoot = try DynamicTreeTopology.compile(parentOf: [-1, 0], tokens: [bad, 1])
            #expect(throws: BasaltError.self) {
                _ = try model.verifyWeaverTree(topology: badRoot, caches: fresh, mode: .hierGen, sampling: .greedy)
            }
            #expect(fresh[0].offset == 0 && fresh[0].activeLatent == nil)

            let badChild = try DynamicTreeTopology.compile(parentOf: [-1, 0], tokens: [1, bad])
            #expect(throws: BasaltError.self) {
                _ = try model.verifyWeaverTree(topology: badChild, caches: fresh, mode: .hierGen, sampling: .greedy)
            }
            #expect(fresh[0].offset == 0 && fresh[0].activeLatent == nil)
        }

        let vocabFresh = model.resolveLevelCaches(try model.newCache(parameters: nil))
        #expect(throws: BasaltError.self) {
            _ = try model.draftWeaverTree(anchorToken: 1, marginalLogits: badMarginals, caches: vocabFresh)
        }
        #expect(vocabFresh[0].offset == 0 && vocabFresh[0].activeLatent == nil)

        let boundaryCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray([Int32(1), 2, 3]).reshaped(1, 3), cache: boundaryCaches, mode: .hierGen)
        let kvBefore = boundaryCaches[0].decoderWindowPositions
        for bad in invalidIDs {
            let badBoundary = try DynamicTreeTopology.compile(parentOf: [-1], tokens: [bad])
            for complete in [false, true] {
                #expect(throws: BasaltError.self) {
                    _ = try model.verifyWeaverTree(
                        topology: badBoundary, caches: boundaryCaches, mode: .hierGen, sampling: .greedy, completeBoundary: complete
                    )
                }
                #expect(boundaryCaches[0].offset == 3 && boundaryCaches[0].decoderWindowPositions == kvBefore)
            }
        }
    }
}
