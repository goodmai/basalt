import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON Level-0 DFlash-4 & Ultra-Fast Stack (#1419, #1421)")
struct PHOTONLevel0DFlashAndUltraFastTests {
    private static func makeDFlash4Variant(
        from base: PHOTONModel,
        chunkFactors: [Int] = [4, 2],
        mode: PHOTONDecodingMode = .hierGen
    ) -> PHOTONModel {
        var cfg = base.configuration
        cfg.chunkFactors = chunkFactors
        cfg.decodingMode = mode
        return PHOTONModel(cfg)
    }

    private static func sequentialGreedyStepTokens(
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

    private static func runDFlash4GreedyTokens(
        model: PHOTONModel,
        drafter: PHOTONLevel0DFlashDrafter,
        prompt: [Int],
        count: Int,
        mode: PHOTONDecodingMode,
        forceBadDrafts: Bool = false
    ) throws -> (tokens: [Int], trimmedTotal: Int) {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let logits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: mode)
        let first = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(first)
        var pending = Int(first.item(Int32.self))
        var out: [Int] = []
        var trimmedTotal = 0
        let chunkSize = model.configuration.chunkFactors[0]
        while out.count < count {
            out.append(pending)
            if out.count >= count { break }
            if chunkSize >= 2, (caches[0].offset % chunkSize) == 0, out.count + (chunkSize - 1) <= count {
                let drafts = forceBadDrafts
                    ? Array(repeating: (pending + 17) % model.vocabularySize, count: chunkSize - 1)
                    : drafter.draftChunk(model: model, caches: caches, prefixTokens: [pending], draftCount: chunkSize - 1).tokens
                let res = model.verifyDFlash4Chunk(
                    anchorToken: pending,
                    draftTokens: drafts,
                    caches: caches,
                    mode: mode,
                    sampling: .greedy,
                    completeBoundary: true
                )
                trimmedTotal += res.trimmedKVPositions
                let committed = res.chunkCompleted ? res.emittedTokens.count : res.acceptedDraftCount
                out.append(contentsOf: res.emittedTokens.prefix(min(committed, count - out.count)))
                guard out.count < count, let nxt = res.nextPendingToken else { break }
                pending = nxt
                continue
            }
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: mode)
            let nextID = MLX.argMax(model.projectLogits(hidden)[0, -1, 0...], axis: -1)
            eval(nextID)
            pending = Int(nextID.item(Int32.self))
        }
        return (out, trimmedTotal)
    }

    @Test("DFlash-4 drafter shares PHOTONModel embeddings/lm_head with zero duplicate vocab tables and predicts C_1 tokens")
    func drafterSharesVocabAndPredictsChunk() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let config = PHOTONLevel0DFlashConfig(photonConfig: model.configuration, numLayers: 2)
        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(PHOTONLevel0DFlashConfig.self, from: encoded)
        #expect(decoded == config)
        #expect(decoded.chunkFactor == 4)

        let drafter = PHOTONLevel0DFlashDrafter(config)
        let vocab = model.vocabularySize
        let hasDuplicateVocab = drafter.parameters().flattened().contains { _, array in
            array.shape.contains(vocab)
        }
        #expect(!hasDuplicateVocab)

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4), cache: caches, mode: .hierGen)
        let proposal = drafter.draftChunk(model: model, caches: caches, prefixTokens: [5])
        #expect(proposal.tokens.count == 4)
        #expect(proposal.logits.shape == [1, 4, vocab])
        #expect(proposal.tokens.allSatisfy { $0 >= 0 && $0 < vocab })
        eval(proposal.logits)
        let allFinite = proposal.logits.asArray(Float.self).allSatisfy { $0.isFinite }
        #expect(allFinite)
    }
}

extension PHOTONLevel0DFlashAndUltraFastTests {
    @Test("verifyDFlash4Chunk greedy parity vs unspeculated PHOTONModel, L0 KV rewind, and zero L1 calls",
          arguments: [PHOTONDecodingMode.hierGen, .recGen], [2, 4])
    func verifyDFlash4GreedyParityAndZeroL1Calls(mode: PHOTONDecodingMode, chunkFactor0: Int) throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = chunkFactor0 == 2
            ? Self.makeDFlash4Variant(from: base, chunkFactors: [2, 2], mode: mode)
            : Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: mode)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 2)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]

        let expected = try Self.sequentialGreedyStepTokens(model: model, prompt: prompt, count: 16, mode: mode)
        let specNormal = try Self.runDFlash4GreedyTokens(model: model, drafter: drafter, prompt: prompt, count: 16, mode: mode)
        let specForcedMismatch = try Self.runDFlash4GreedyTokens(
            model: model, drafter: drafter, prompt: prompt, count: 16, mode: mode, forceBadDrafts: true
        )
        #expect(specNormal.tokens == expected)
        #expect(specForcedMismatch.tokens == expected)
        if chunkFactor0 > 2 {
            #expect(specForcedMismatch.trimmedTotal > 0)
        } else {
            #expect(specForcedMismatch.trimmedTotal == 0)
        }

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: mode)
        let l1EncBefore = caches[1].encoderKVPositions
        let l1DecBefore = caches[1].decoderWindowPositions
        let l1EncBufBefore = caches[1].bufferedEncoderCount
        let l1RecBufBefore = caches[1].bufferedDecoderReconstructionCount

        let intraDrafts = Array(repeating: (expected[1] + 1) % model.vocabularySize, count: chunkFactor0)
        let intraRes = model.verifyDFlash4Chunk(
            anchorToken: expected[0],
            draftTokens: intraDrafts,
            caches: caches,
            mode: mode,
            sampling: .greedy,
            completeBoundary: false
        )
        #expect(intraRes.chunkCompleted == false)
        #expect(intraRes.acceptedDraftCount == 0)
        #expect(intraRes.trimmedKVPositions == max(0, chunkFactor0 - 2))
        #expect(caches[1].encoderKVPositions == l1EncBefore)
        #expect(caches[1].decoderWindowPositions == l1DecBefore)
        #expect(caches[1].bufferedEncoderCount == l1EncBufBefore)
        #expect(caches[1].bufferedDecoderReconstructionCount == l1RecBufBefore)
    }

    private static func makeRejectionFixture(
        model: PHOTONModel,
        prompt: [Int]
    ) throws -> (anchor: Int, perfectDrafts: [Int], targetLogits: MLXArray) {
        let refCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let refPromptLogits = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: refCaches, mode: .hierGen)
        let anchorID = MLX.argMax(refPromptLogits[0, -1, 0...], axis: -1)
        eval(anchorID)
        let anchor = Int(anchorID.item(Int32.self))
        let oracleTokens = try sequentialGreedyStepTokens(model: model, prompt: prompt, count: 4, mode: .hierGen)
        let perfectDrafts = Array(oracleTokens[1 ..< 4])
        let perfectHidden = model.levels[0].decoder(
            model.scaledEmbeddings(model.decoderEmbedTokens(MLXArray(([anchor] + perfectDrafts).map(Int32.init)).reshaped(1, 4))),
            caches: refCaches[0].decoderCaches()
        )
        let targetLogits = model.projectLogits(perfectHidden[0..., ..<3, 0...])
        return (anchor, perfectDrafts, targetLogits)
    }

    @Test("verifyDFlash4Chunk stochastic rejection sampling matches exact target acceptance & residual distribution")
    func verifyDFlash4RejectionSamplingParity() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let prompt = [2, 4, 6, 8, 10, 12, 14, 16]
        let fixture = try Self.makeRejectionFixture(model: model, prompt: prompt)

        let acceptCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: acceptCaches, mode: .hierGen)
        let acceptRes = model.verifyDFlash4Chunk(
            anchorToken: fixture.anchor,
            draftTokens: fixture.perfectDrafts,
            caches: acceptCaches,
            mode: .hierGen,
            sampling: .rejection(
                temperature: 0.7,
                draftLogits: fixture.targetLogits,
                acceptanceUniforms: [0.95, 0.95, 0.95],
                resampleUniforms: [0.25, 0.25, 0.25, 0.25]
            ),
            completeBoundary: false
        )
        #expect(acceptRes.acceptedDraftCount == 3)
        #expect(acceptRes.trimmedKVPositions == 0)
        #expect(acceptRes.emittedTokens == fixture.perfectDrafts)

        let rejectCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: rejectCaches, mode: .hierGen)
        let savedKV = rejectCaches[0].decoderWindowPositions
        let badDraft = (fixture.perfectDrafts[0] + 13) % model.vocabularySize
        var skewedDraft = [Float](repeating: -20.0, count: 3 * model.vocabularySize)
        for row in 0 ..< 3 { skewedDraft[row * model.vocabularySize + badDraft] = 20.0 }
        let rejectRes = model.verifyDFlash4Chunk(
            anchorToken: fixture.anchor,
            draftTokens: [badDraft, fixture.perfectDrafts[1], fixture.perfectDrafts[2]],
            caches: rejectCaches,
            mode: .hierGen,
            sampling: .rejection(
                temperature: 0.8,
                draftLogits: MLXArray(skewedDraft, [1, 3, model.vocabularySize]),
                acceptanceUniforms: [0.9999, 0.9999, 0.9999],
                resampleUniforms: [0.0, 0.0, 0.0, 0.0]
            ),
            completeBoundary: false
        )
        #expect(rejectRes.acceptedDraftCount == 0)
        #expect(rejectRes.trimmedKVPositions == 2)
        #expect(rejectCaches[0].decoderWindowPositions == savedKV + 1)
        #expect(rejectRes.emittedTokens.count == 1)
        #expect(rejectRes.emittedTokens[0] != badDraft)
    }
}

extension PHOTONLevel0DFlashAndUltraFastTests {
    @Test("PHOTONUltraFastStack matches LAMQFusedTop2ArgmaxKernel, VocabCodecCore, and unspeculated greedy decode")
    func ultraFastStackFusedTop2AndVocabCodecParity() throws {
        let model = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4)

        let fullConfig = PHOTONUltraFastConfig(vocabCodec: .full, useFusedTop2Argmax: true, enableDFlash4: true)
        let fullEval = try PHOTONUltraFastEvaluator(model: model, config: fullConfig)
        #expect(fullEval.vocabPlan == nil)
        #expect(fullEval.telemetry().activeVocabSize == model.vocabularySize)

        let hidden = MLXRandom.normal([1, 2, model.configuration.hiddenDim]) * 0.25
        let top2 = fullEval.selectTop2(hidden: hidden)
        let qHead = try #require(model.lmHead as? QuantizedLinear)
        let refTop2 = LAMQFusedTop2ArgmaxKernel.referenceTop2(hidden, weights: AffineQuantizedWeights(qHead))
        eval(top2.ids, refTop2.ids)
        #expect(top2.top1Id.asArray(UInt32.self) == refTop2.top1Id.asArray(UInt32.self))
        #expect(top2.top2Id.asArray(UInt32.self) == refTop2.top2Id.asArray(UInt32.self))

        let greedyIDs = try #require(fullEval.selectGreedyTokens(hidden: hidden, temperature: 0))
        eval(greedyIDs)
        #expect(greedyIDs.asArray(Int32.self) == refTop2.top1Id.asType(.int32).asArray(Int32.self))
        #expect(fullEval.selectGreedyTokens(hidden: hidden, temperature: 0.7) == nil)
        if Device.defaultDevice() == .gpu {
            #expect(fullEval.telemetry().fusedTop2Calls >= 2)
        }

        let latinPlan = VocabCodecCore.buildPlan(codec: .latin, vocabSize: model.vocabularySize) { id in
            id.isMultiple(of: 3) ? "t\(id)" : "\u{4E00}"
        }
        var latinConfig = PHOTONUltraFastConfig(vocabCodec: .latin, useFusedTop2Argmax: true, enableDFlash4: false)
        latinConfig.drafterLayers = 1
        let latinEval = try PHOTONUltraFastEvaluator(model: model, config: latinConfig, vocabPlan: latinPlan)
        let sliced = try #require(latinEval.slicedHead)
        let latinTop2 = latinEval.selectTop2(hidden: hidden)
        let slicedGreedy = sliced.argmaxCanonical(hidden)
        eval(latinTop2.top1Id, slicedGreedy)
        #expect(latinTop2.top1Id.asArray(UInt32.self) == slicedGreedy.asType(.uint32).asArray(UInt32.self))
        #expect(latinEval.telemetry().activeVocabSize == latinPlan.compactVocabSize)

        let prompt = [1, 5, 9, 13, 17, 21]
        let expected = try Self.sequentialGreedyStepTokens(model: model, prompt: prompt, count: 10, mode: .hierGen)
        let ultraGenerated = try fullEval.generateGreedy(promptTokens: prompt, maxTokens: 10, mode: .hierGen)
        #expect(ultraGenerated == expected)
    }

    @Test("Vectorized hierGen prefill with releaseLowerEncoders: false matches serial streaming and preserves L0 encoder")
    func vectorizedHierGenPrefillParity() throws {
        let model = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        for length in [8, 11] {
            let promptIDs = (1 ... length).map { ($0 * 7) % model.vocabularySize }
            let promptTensor = MLXArray(promptIDs.map(Int32.init)).reshaped(1, length)

            let serialCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
            let serialLogits = model.forward(promptTensor, cache: serialCaches, mode: .hierGen)
            let serialLast = serialLogits[0..., (length - 1) ..< length, 0...]
            eval(serialLast)

            let vecCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
            let prepared = try model.prefillVectorizedHierGen(
                text: LMInput.Text(tokens: promptTensor),
                total: length,
                levelCaches: vecCaches,
                state: nil,
                prefill: PrefillParameters(),
                releaseLowerEncoders: false
            )
            let vecLast: MLXArray
            switch prepared {
            case .logits(let output): vecLast = output.logits
            case .tokens(let remaining): vecLast = model.forward(remaining.batchedForForward.tokens, cache: vecCaches, mode: .hierGen)
            }
            eval(vecLast)

            let maxDiff = MLX.max(MLX.abs(serialLast.asType(.float32) - vecLast.asType(.float32))).item(Float.self)
            #expect(maxDiff < 1e-4)
            #expect(vecCaches[0].encoderReleased == false)
            #expect(vecCaches[0].encoderKVPositions == serialCaches[0].encoderKVPositions)
            #expect(vecCaches[1].encoderKVPositions == serialCaches[1].encoderKVPositions)

            let firstSer = MLX.argMax(serialLast[0, -1, 0...], axis: -1)
            let firstVec = MLX.argMax(vecLast[0, -1, 0...], axis: -1)
            eval(firstSer, firstVec)
            var tokSer = Int(firstSer.item(Int32.self))
            var tokVec = Int(firstVec.item(Int32.self))
            for _ in 0 ..< 8 {
                #expect(tokVec == tokSer)
                let hSer = model.forwardSingleStepHidden(token: tokSer, caches: serialCaches, mode: .hierGen)
                let hVec = model.forwardSingleStepHidden(token: tokVec, caches: vecCaches, mode: .hierGen)
                let nextSer = MLX.argMax(model.projectLogits(hSer)[0, -1, 0...], axis: -1)
                let nextVec = MLX.argMax(model.projectLogits(hVec)[0, -1, 0...], axis: -1)
                eval(nextSer, nextVec)
                tokSer = Int(nextSer.item(Int32.self))
                tokVec = Int(nextVec.item(Int32.self))
            }
        }
    }
}

extension PHOTONLevel0DFlashAndUltraFastTests {
    @Test("Unanchored verifyDFlash4Chunk verifies all T = C_1 drafted tokens from boundary latent")
    func unanchoredFullChunkVerifyParity() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        let expected = try Self.sequentialGreedyStepTokens(model: model, prompt: prompt, count: 5, mode: .hierGen)

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: .hierGen)
        let res = model.verifyDFlash4Chunk(
            anchorToken: nil,
            draftTokens: Array(expected[0 ..< 4]),
            caches: caches,
            mode: .hierGen,
            sampling: .greedy,
            completeBoundary: true
        )
        #expect(res.acceptedDraftCount == 4)
        #expect(res.trimmedKVPositions == 0)
        #expect(res.emittedTokens == Array(expected[0 ..< 4]))
        #expect(res.chunkCompleted == true)
        #expect(res.nextPendingToken == expected[4])
    }

    @Test("PHOTONLevel0DFlashConfig decodes snake_case and nested dflash_l0 Gemma-4 16x config.json")
    func dflashConfigSnakeCaseAndNestedDecode() throws {
        let gemma16xJSON = """
        {
          "dflash_l0": {
            "hidden_dim": 3840,
            "chunk_factor": 4,
            "num_layers": 2,
            "num_heads": 16,
            "num_kv_heads": 8,
            "head_dim": 256,
            "intermediate_dim": 7680,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "qk_norm": true,
            "use_gelu_tanh": true
          }
        }
        """
        let decoded = try PHOTONLevel0DFlashConfig.decode(from: Data(gemma16xJSON.utf8)).validated()
        #expect(decoded.hiddenDim == 3840)
        #expect(decoded.headDim == 256)
        #expect(decoded.numHeads == 16)
        #expect(decoded.numKVHeads == 8)
        #expect(decoded.intermediateDim == 7680)
        #expect(decoded.qkNorm == true)
        #expect(decoded.useGeluTanh == true)
        let roundTrip = try JSONDecoder().decode(PHOTONLevel0DFlashConfig.self, from: try JSONEncoder().encode(decoded))
        #expect(roundTrip == decoded)
    }
}

extension PHOTONLevel0DFlashAndUltraFastTests {
    @Test("PHOTONLevel0DFlashDrafter round-trips dense and 4-bit quantized photon_l0_draft safetensors sidecars")
    func dflashSafetensorsSidecarRoundTrip() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let config = PHOTONLevel0DFlashConfig(photonConfig: model.configuration, numLayers: 2)
        let drafter = PHOTONLevel0DFlashDrafter(config)
        let latent = MLXRandom.normal([1, 1, config.hiddenDim]) * 0.2
        let prefix = MLXArray([Int32(3)]).reshaped(1, 1)
        let expectedLogits = drafter.draftLogits(model: model, activeLatent: latent, prefixTokens: prefix, draftCount: 3)
        eval(expectedLogits)

        let rootDir = FileManager.default.temporaryDirectory.appending(component: "photon-dflash-sidecar-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        let sidecarDir = rootDir.appending(component: "photon_l0_draft")
        try FileManager.default.createDirectory(at: sidecarDir, withIntermediateDirectories: true)
        try JSONEncoder().encode(config).write(to: sidecarDir.appending(component: "config.json"))
        let weights = Dictionary(
            drafter.parameters().flattened().map { ("dflash_l0.\($0)", $1) },
            uniquingKeysWith: { _, latest in latest }
        )
        try MLX.save(arrays: weights, metadata: ["format": "mlx"], url: sidecarDir.appending(component: "model.safetensors"))

        let reloaded = try #require(try PHOTONLevel0DFlashDrafter.loadSidecar(in: rootDir))
        let reloadedLogits = reloaded.draftLogits(model: model, activeLatent: latent, prefixTokens: prefix, draftCount: 3)
        eval(reloadedLogits)
        #expect(MLX.max(MLX.abs(expectedLogits.asType(.float32) - reloadedLogits.asType(.float32))).item(Float.self) < 1e-5)

        let qDrafter = PHOTONLevel0DFlashDrafter(config)
        MLXNN.quantize(model: qDrafter, groupSize: 32, bits: 4)
        let qLogits = qDrafter.draftLogits(model: model, activeLatent: latent, prefixTokens: prefix, draftCount: 3)
        eval(qLogits)
        let qDir = rootDir.appending(component: "q4_sidecar")
        try FileManager.default.createDirectory(at: qDir, withIntermediateDirectories: true)
        try JSONEncoder().encode(config).write(to: qDir.appending(component: "config.json"))
        let qWeights = Dictionary(qDrafter.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        try MLX.save(arrays: qWeights, metadata: ["format": "mlx"], url: qDir.appending(component: "model.safetensors"))
        let qReloaded = try PHOTONLevel0DFlashDrafter.load(from: qDir)
        let qReloadedLogits = qReloaded.draftLogits(model: model, activeLatent: latent, prefixTokens: prefix, draftCount: 3)
        eval(qReloadedLogits)
        #expect(MLX.max(MLX.abs(qLogits.asType(.float32) - qReloadedLogits.asType(.float32))).item(Float.self) < 1e-5)
    }

    @Test("Partial mismatch rewind keeps L0 KV, lastDecoderOutput, and stochastic draftChunkSampled consistent across split chunks")
    func partialMismatchAndMidChunkConsistency() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let model = Self.makeDFlash4Variant(from: base, chunkFactors: [4, 2], mode: .hierGen)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 2)
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        let expected = try Self.sequentialGreedyStepTokens(model: model, prompt: prompt, count: 6, mode: .hierGen)

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: .hierGen)
        let savedKV = caches[0].decoderWindowPositions
        let badAtTwo = (expected[2] + 5) % model.vocabularySize
        let part1 = model.verifyDFlash4Chunk(
            anchorToken: expected[0],
            draftTokens: [expected[1], badAtTwo, expected[3]],
            caches: caches,
            mode: .hierGen,
            sampling: .greedy,
            completeBoundary: true
        )
        #expect(part1.acceptedDraftCount == 1)
        #expect(part1.emittedTokens == [expected[1], expected[2]])
        #expect(part1.nextPendingToken == expected[2])
        #expect(part1.trimmedKVPositions == 1)
        #expect(caches[0].decoderWindowPositions == savedKV + 2)
        #expect(caches[0].offset == prompt.count + 2)

        let part2 = model.verifyDFlash4Chunk(
            anchorToken: nil,
            draftTokens: [expected[2], expected[3]],
            caches: caches,
            mode: .hierGen,
            sampling: .greedy,
            completeBoundary: true
        )
        #expect(part2.acceptedDraftCount == 2)
        #expect(part2.chunkCompleted == true)
        #expect(part2.emittedTokens == [expected[2], expected[3]])
        #expect(part2.nextPendingToken == expected[4])

        let sampled = drafter.draftChunkSampled(
            model: model,
            activeLatent: try #require(caches[0].activeLatent),
            prefixTokens: [expected[4]],
            draftCount: 3,
            temperature: 0.7,
            uniforms: [0.15, 0.55, 0.85]
        )
        #expect(sampled.tokens.count == 3)
        #expect(sampled.tokens.allSatisfy { $0 >= 0 && $0 < model.vocabularySize })
    }
}
