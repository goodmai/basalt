import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON configuration and chunk schedule (#1229)")
struct PHOTONScheduleAndGeometryTests {
    @Test("Validates levels 1...4, variants, MoE specs, and JSON5 decoding")
    func configurationValidationAndDecoding() throws {
        for levels in 1 ... 4 {
            var cfg = PHOTONConfiguration(
                vocabSize: 64,
                levels: levels,
                chunkFactors: Array(repeating: 2, count: levels),
                conditioningLengths: Array(repeating: 2, count: levels),
                decodingMode: levels.isMultiple(of: 2) ? .recGen : .hierGen,
                recursiveLossAlpha: 0.25
            )
            cfg.hiddenDim = 32
            cfg.intermediateDim = 64
            cfg.numLayers = 1
            cfg.numHeads = 4
            cfg.numKVHeads = 2
            cfg.headDim = 8
            cfg.moeSpecs = Array(repeating: nil, count: levels - 1) + [
                PHOTONSparseMoELevelSpec(numExperts: 4, numExpertsPerToken: 2, moeIntermediateDim: 32)
            ]
            let validated = try cfg.validated()
            #expect(validated.levels == levels)
            #expect(validated.moeSpec(at: levels - 1)?.numExperts == 4)
        }

        let json = """
        {
            "model_type": "photon",
            "vocab_size": 128,
            "levels": 2,
            "chunk_factors": [4, 4],
            "conditioning_lengths": [2, 2],
            "hidden_dim": 64,
            "encoder_embed_dim": 32,
            "intermediate_dim": 128,
            "num_layers": 2,
            "num_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "chunker_type": "conv1d",
            "converter_type": "mlp",
            "decoding_mode": "rec_gen",
            "recursive_loss_alpha": 0.4
        }
        """
        let decoded = try JSONDecoder.json5().decode(PHOTONConfiguration.self, from: Data(json.utf8)).validated()
        #expect(decoded.modelType == "photon")
        #expect(decoded.resolvedEncoderEmbedDim == 32)
        #expect(decoded.chunkerType == .conv1d)
        #expect(decoded.converterType == .mlp)
        #expect(decoded.decodingMode == .recGen)
    }

    @Test("Rejects out-of-range levels, divisors, bounds, overflow, and MoE errors")
    func configurationRejectsInvalidBounds() throws {
        var zeroLevels = PHOTONConfiguration(levels: 0, chunkFactors: [], conditioningLengths: [])
        #expect(throws: BasaltError.self) { try zeroLevels.validated() }

        zeroLevels = PHOTONConfiguration(levels: 5, chunkFactors: Array(repeating: 2, count: 5), conditioningLengths: Array(repeating: 2, count: 5))
        #expect(throws: BasaltError.self) { try zeroLevels.validated() }

        let badCount = PHOTONConfiguration(levels: 2, chunkFactors: [4], conditioningLengths: [2, 2])
        #expect(throws: BasaltError.self) { try badCount.validated() }

        let zeroChunk = PHOTONConfiguration(levels: 2, chunkFactors: [0, 4], conditioningLengths: [2, 2])
        #expect(throws: BasaltError.self) { try zeroChunk.validated() }

        var badHeads = PHOTONConfiguration()
        badHeads.numHeads = 6
        badHeads.numKVHeads = 4
        #expect(throws: BasaltError.self) { try badHeads.validated() }

        var oddHeadDim = PHOTONConfiguration()
        oddHeadDim.headDim = 7
        #expect(throws: BasaltError.self) { try oddHeadDim.validated() }

        var badAlpha = PHOTONConfiguration(recursiveLossAlpha: -0.01)
        #expect(throws: BasaltError.self) { try badAlpha.validated() }
        badAlpha.recursiveLossAlpha = .nan
        #expect(throws: BasaltError.self) { try badAlpha.validated() }

        var badEps = PHOTONConfiguration()
        badEps.rmsNormEps = 0
        #expect(throws: BasaltError.self) { try badEps.validated() }

        var outOfRangeChunk = PHOTONConfiguration(levels: 2, chunkFactors: [4097, 2], conditioningLengths: [2, 2])
        #expect(throws: BasaltError.self) { try outOfRangeChunk.validated() }
        outOfRangeChunk = PHOTONConfiguration(levels: 2, chunkFactors: [4096, 4096], conditioningLengths: [2, 2])
        #expect(throws: BasaltError.self) { try outOfRangeChunk.validated() }

        var badMoE = PHOTONConfiguration()
        badMoE.moeSpecs = [nil, PHOTONSparseMoELevelSpec(numExperts: 2, numExpertsPerToken: 3)]
        #expect(throws: BasaltError.self) { try badMoE.validated() }
    }

    @Test("Computes exact I_g^(l) ranges, M_l counts, and non-divisible remainder schedules")
    func chunkScheduleAndArbitraryRemainders() {
        let cfg = PHOTONConfiguration(
            vocabSize: 64,
            levels: 3,
            chunkFactors: [2, 3, 2],
            conditioningLengths: [2, 2, 1]
        )
        #expect(PHOTONChunkScheduleCore.cumulativeChunkFactor(cfg, upToLevel: 1) == 2)
        #expect(PHOTONChunkScheduleCore.cumulativeChunkFactor(cfg, upToLevel: 2) == 6)
        #expect(PHOTONChunkScheduleCore.metaContextFactor(cfg) == 12)
        #expect(PHOTONChunkScheduleCore.chunkRange1Based(cfg, level: 2, groupOneBased: 2) == 4 ... 6)
        #expect(PHOTONChunkScheduleCore.chunkRange0Based(cfg, level: 2, groupZeroBased: 1) == 3 ..< 6)
        #expect(PHOTONChunkScheduleCore.metaContextRange0Based(cfg, groupZeroBased: 1) == 12 ..< 24)
        #expect(PHOTONChunkScheduleCore.unitCount(cfg, sequenceLength: 29, level: 1) == 14)
        #expect(PHOTONChunkScheduleCore.unitCount(cfg, sequenceLength: 29, level: 2) == 4)
        #expect(PHOTONChunkScheduleCore.unitCount(cfg, sequenceLength: 29, level: 3) == 2)

        for t in [0, 1, 3, 5, 7, 13, 29] {
            let schedule = PHOTONChunkScheduleCore.promptSchedule(cfg, tokenCount: t)
            #expect(schedule.metaContextFactor == 12)
            #expect(schedule.alignedPrefixTokens + schedule.trailingRemainderTokens == t)
            #expect(schedule.isExactlyDivisible == (t % 12 == 0))
            #expect(schedule.levelSchedules.count == 3)
            #expect(schedule.levelSchedules[2].completeUnits == t / 12)
        }

        let boundary2 = PHOTONChunkScheduleCore.stepTransition(cfg, processedTokenCount: 2)
        #expect(boundary2.topCompletedLevel == 1)
        let boundary6 = PHOTONChunkScheduleCore.stepTransition(cfg, processedTokenCount: 6)
        #expect(boundary6.topCompletedLevel == 2)
        let boundary12 = PHOTONChunkScheduleCore.stepTransition(cfg, processedTokenCount: 12)
        #expect(boundary12.topCompletedLevel == 3)
        let midStep = PHOTONChunkScheduleCore.stepTransition(cfg, processedTokenCount: 7)
        #expect(midStep.topCompletedLevel == nil)
    }

    @Test("Analytical RecGen KV achieves ~C_<=L reduction over flat baseline and HierGen")
    func analyticalKVFootprintAndGeometry() {
        var cfg = PHOTONConfiguration(levels: 2, chunkFactors: [4, 4], conditioningLengths: [2, 2])
        cfg.numLayers = 2
        cfg.numKVHeads = 4
        cfg.headDim = 64

        let est = PHOTONChunkScheduleCore.kvFootprint(cfg, tokens: TokenCount(4096))
        #expect(est.metaContextFactor == 16)
        #expect(est.recGenGlobalPositions == 256)
        #expect(est.hierGenGlobalPositions == 1024 + 256)
        #expect(est.localDecoderWindowPositions == 12)
        #expect(est.recGenGlobalRatio >= 15.9)
        #expect(est.recGenVsFlatPerModuleRatio >= 14.0)
        #expect(est.recGenTotalBytes < est.hierGenTotalBytes)
        #expect(est.recGenGlobalReadUnits < est.hierGenGlobalReadUnits)

        let rawConfig: [String: Any] = [
            "model_type": "photon",
            "levels": 2,
            "chunk_factors": [4, 4],
            "conditioning_lengths": [2, 2],
            "num_layers": 2,
            "num_kv_heads": 4,
            "head_dim": 64,
            "decoding_mode": "rec_gen",
        ]
        var recCfg = cfg
        recCfg.decodingMode = .recGen
        let geoJSON = PHOTONChunkScheduleCore.kvCacheGeometry(fromConfigJSON: rawConfig)
        let geoHier = PHOTONChunkScheduleCore.kvCacheGeometry(for: cfg)
        let geoRec = PHOTONChunkScheduleCore.kvCacheGeometry(for: recCfg)
        #expect(geoJSON == geoRec)
        #expect(geoHier.bytes(tokens: TokenCount(4096)).rawValue == est.hierGenTotalBytes)
        #expect(geoRec.bytes(tokens: TokenCount(4096)).rawValue == est.recGenTotalBytes)
    }
}

@Suite("PHOTON streaming parity and RecGen bounded KV (#1229)", .serialized)
struct PHOTONInferenceAndCacheTests {
    private func makeTinyConfig(
        levels: Int = 2,
        chunks: [Int] = [2, 2],
        conds: [Int] = [2, 2],
        mode: PHOTONDecodingMode = .hierGen
    ) -> PHOTONConfiguration {
        var cfg = PHOTONConfiguration(
            vocabSize: 32,
            levels: levels,
            chunkFactors: chunks,
            conditioningLengths: conds,
            decodingMode: mode,
            recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 32
        cfg.intermediateDim = 64
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 8
        return cfg
    }

    private func makeModel(_ config: PHOTONConfiguration, seed: UInt64 = 101) -> PHOTONModel {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = PHOTONModel(config)
            eval(model)
            return model
        }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    @Test("HierGen single-shot forward matches token-by-token streaming on remainder lengths", arguments: [5, 7, 9])
    func hierGenArbitraryLengthParity(promptLength: Int) throws {
        let model = makeModel(makeTinyConfig(), seed: 42)
        let ids = (0 ..< promptLength).map { Int32(($0 * 5 + 3) % 32) }
        let tokens2D = MLXArray(ids).reshaped(1, promptLength)

        let batchCache = try model.newCache(parameters: nil)
        let batchLogits = model.forward(tokens2D, cache: batchCache, mode: .hierGen)

        let streamCache = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        for idx in 0 ..< promptLength {
            stepLogits.append(model.forward(tokens2D[0..., idx ..< (idx + 1)], cache: streamCache, mode: .hierGen))
        }
        let combinedStream = concatenated(stepLogits, axis: 1)

        #expect(batchLogits.shape == [1, promptLength, 32])
        #expect(maxAbsDiff(batchLogits, combinedStream) < 1e-4)
        let snap = model.cacheFootprintSnapshot(in: batchCache)
        #expect(snap.decoderWindowPositionsPerLevel.allSatisfy { $0 <= 4 })
        #expect(snap.encoderKVPositionsPerLevel == [promptLength / 2, promptLength / 4])
    }

    @Test("Three-level sparse MoE hierarchy maintains streaming parity on remainder T=11")
    func threeLevelMoEStreamingParity() throws {
        var cfg = makeTinyConfig(levels: 3, chunks: [2, 2, 2], conds: [1, 2, 2], mode: .hierGen)
        cfg.moeSpecs = [
            nil,
            nil,
            PHOTONSparseMoELevelSpec(
                numExperts: 4,
                numExpertsPerToken: 2,
                moeIntermediateDim: 32,
                sharedExpertIntermediateDim: 16,
                scoreFunction: .sigmoid
            ),
        ]
        let model = makeModel(cfg, seed: 77)
        let prompt = MLXArray((0 ..< 11).map { Int32(($0 * 7 + 1) % 32) }).reshaped(1, 11)
        let batchCache = try model.newCache(parameters: nil)
        let streamCache = try model.newCache(parameters: nil)

        let fullLogits = model.forward(prompt, cache: batchCache, mode: .hierGen)
        let stepped = (0 ..< 11).map { i in
            model.forward(prompt[0..., i ..< (i + 1)], cache: streamCache, mode: .hierGen)
        }
        let streamLogits = concatenated(stepped, axis: 1)

        #expect(fullLogits.shape == [1, 11, 32])
        #expect(maxAbsDiff(fullLogits, streamLogits) < 1e-4)
        let snap = model.cacheFootprintSnapshot(in: batchCache)
        #expect(snap.encoderKVPositionsPerLevel == [5, 2, 1])
        #expect(snap.decoderWindowPositionsPerLevel[0] <= 3)
        #expect(snap.decoderWindowPositionsPerLevel[1] <= 4)
        #expect(snap.decoderWindowPositionsPerLevel[2] <= 4)
    }

    @Test("All chunker and converter combinations evaluate cleanly on non-divisible length")
    func chunkerConverterVariantsSmoke() throws {
        let prompt = MLXArray([Int32(2), 7, 11, 19, 23]).reshaped(1, 5)
        for chunker in PHOTONChunkerType.allCases {
            for converter in PHOTONConverterType.allCases {
                var cfg = makeTinyConfig()
                cfg.chunkerType = chunker
                cfg.converterType = converter
                cfg.encoderEmbedDim = chunker == .conv1d ? 16 : nil
                let model = makeModel(cfg, seed: 19)
                let cache = try model.newCache(parameters: nil)
                let logits = model(prompt, cache: cache)
                eval(logits)
                #expect(logits.shape == [1, 5, 32])
                #expect(isFinite(logits).all().item(Bool.self))
            }
        }
    }

    @Test("RecGen releases lower encoder caches, retains only KV^(L), and runs TokenIterator")
    func recGenParityAndBoundedKV() throws {
        let model = makeModel(makeTinyConfig(mode: .recGen), seed: 123)
        let promptIds = (0 ..< 5).map { ($0 * 3 + 2) % 32 }
        let input = LMInput(tokens: MLXArray(promptIds.map(Int32.init)))

        let recCache = try model.newCache(parameters: nil)
        let recIter = try TokenIterator(
            input: input,
            model: model,
            cache: recCache,
            processor: nil,
            sampler: ArgMaxSampler(),
            prefill: PrefillParameters(stepSize: 4),
            maxTokens: 8
        )
        let recGenerated = Array(recIter)
        #expect(recGenerated.count == 8)

        let recSnap = model.cacheFootprintSnapshot(in: recCache)
        #expect(recSnap.lowerEncoderLevelsReleased == true)
        #expect(recSnap.encoderKVPositionsPerLevel[0] == 0)
        #expect(recSnap.encoderKVBytesPerLevel[0] == 0)
        #expect(recSnap.encoderKVPositionsPerLevel[1] >= 2)
        #expect(recSnap.decoderWindowPositionsPerLevel.allSatisfy { $0 <= 4 })

        let fullPrompt = MLXArray((0 ..< 12).map { Int32(($0 * 5 + 1) % 32) }).reshaped(1, 12)
        let hierCache = try model.newCache(parameters: nil)
        let hierLogits = model.forward(fullPrompt, cache: hierCache, mode: .hierGen)

        let hybridCache = try model.newCache(parameters: nil)
        let prefillLogits = model.forward(fullPrompt[0..., ..<4], cache: hybridCache, mode: .hierGen)
        #expect(maxAbsDiff(prefillLogits, hierLogits[0..., ..<4, 0...]) < 1e-4)
        model.releaseLowerEncoderCaches(in: hybridCache)
        let intraChunkLogit = model.forward(fullPrompt[0..., 4 ..< 5], cache: hybridCache, mode: .recGen)
        #expect(maxAbsDiff(intraChunkLogit, hierLogits[0..., 4 ..< 5, 0...]) < 1e-4)

        for pos in 5 ..< 12 {
            _ = model.forward(fullPrompt[0..., pos ..< (pos + 1)], cache: hybridCache, mode: .recGen)
        }
        let hierEnd = model.cacheFootprintSnapshot(in: hierCache)
        let recEnd = model.cacheFootprintSnapshot(in: hybridCache)
        #expect(hierEnd.encoderKVPositionsPerLevel == [6, 3])
        #expect(recEnd.encoderKVPositionsPerLevel == [0, 3])
        #expect(recEnd.encoderKVBytesPerLevel[0] == 0)
        #expect(recEnd.totalBytes < hierEnd.totalBytes)
    }

    @Test("RecGen matches HierGen across chunk boundaries under zero-error consistency")
    func theoremA6RecGenExactEquivalence() throws {
        let fullPrompt = MLXArray((0 ..< 12).map { Int32(($0 * 5 + 1) % 32) }).reshaped(1, 12)
        let thmModel = makeModel(makeTinyConfig(mode: .hierGen), seed: 124)
        thmModel.update(parameters: ModuleParameters.unflattened([
            ("levels.0.encoder.norm.weight", MLXArray.zeros([32], dtype: .float32)),
            ("levels.1.decoder.norm.weight", MLXArray.zeros([32], dtype: .float32)),
        ]))
        eval(thmModel)
        let exactHierCache = try thmModel.newCache(parameters: nil)
        let exactHierLogits = thmModel.forward(fullPrompt, cache: exactHierCache, mode: .hierGen)
        let exactRecCache = try thmModel.newCache(parameters: nil)
        let exactPrefill = thmModel.forward(fullPrompt[0..., ..<4], cache: exactRecCache, mode: .hierGen)
        thmModel.releaseLowerEncoderCaches(in: exactRecCache)
        let exactTail = thmModel.forward(fullPrompt[0..., 4 ..< 12], cache: exactRecCache, mode: .recGen)
        let combinedExactRec = concatenated([exactPrefill, exactTail], axis: 1)
        #expect(maxAbsDiff(exactHierLogits, combinedExactRec) < 1e-4)
    }

    @Test("Parallel training forward matches sequential HierGen inference across remainder lengths")
    func parallelTrainingVsInferenceParity() throws {
        for (levels, chunks, conds, len) in [(2, [2, 2], [2, 2], 5), (3, [2, 2, 2], [2, 2, 2], 10)] {
            let cfg = makeTinyConfig(levels: levels, chunks: chunks, conds: conds, mode: .hierGen)
            let model = makeModel(cfg, seed: 55)
            let tokens = MLXArray((0 ..< len).map { Int32(($0 * 11 + 3) % 32) }).reshaped(1, len)
            let seqLogits = model.forward(tokens, cache: nil, mode: .hierGen)[0..., ..<(len - 1), 0...]
            let encStates = PHOTONUpcycler.encodeAllLevels(model: model, tokens: tokens)
            let decoded = PHOTONUpcycler.decodeAllLevelsForLoss(
                model: model, tokens: tokens, encoderStates: encStates, dtype: encStates[0].dtype
            )
            let trainLogits = model.projectLogits(decoded.tokenHidden[0..., 1 ..< len, 0...])
            #expect(maxAbsDiff(seqLogits, trainLogits) < 1e-4)
        }
    }
}

@Suite("PHOTON Transformer upcycling and recursive consistency (#1229)", .serialized)
struct PHOTONUpcyclerTests {
    private func makeLlamaAndPhoton(encoderEmbedDim: Int? = nil) -> (LlamaModel, PHOTONConfiguration) {
        let llamaConfig = LlamaConfiguration(
            hiddenSize: 32,
            hiddenLayers: 2,
            intermediateSize: 64,
            attentionHeads: 4,
            headDimensions: 8,
            rmsNormEps: 1e-5,
            vocabularySize: 48,
            kvHeads: 2,
            tieWordEmbeddings: false
        )
        let llama = withRandomState(MLXRandom.RandomState(seed: 314)) {
            let model = LlamaModel(llamaConfig)
            eval(model)
            return model
        }
        var photonCfg = PHOTONConfiguration(
            vocabSize: 48,
            levels: 2,
            chunkFactors: [2, 2],
            conditioningLengths: [2, 2],
            decodingMode: .hierGen,
            recursiveLossAlpha: 0.5
        )
        photonCfg.hiddenDim = 32
        photonCfg.encoderEmbedDim = encoderEmbedDim
        photonCfg.intermediateDim = 64
        photonCfg.numLayers = 2
        photonCfg.numHeads = 4
        photonCfg.numKVHeads = 2
        photonCfg.headDim = 8
        photonCfg.tieWordEmbeddings = false
        return (llama, photonCfg)
    }

    @Test("Upcycles Llama Transformer weights and folded bridge projections cleanly")
    func upcyclesFromLlamaModel() throws {
        let (llama, cfg) = makeLlamaAndPhoton(encoderEmbedDim: 16)
        let (photon, report) = try PHOTONUpcycler.upcycle(from: llama, configuration: cfg)
        #expect(report.copiedTensorCount > 0)
        #expect(report.initializedBridgeTensorCount > 0)
        #expect(report.sourceLayerCount == 2)
        #expect(report.targetBlockCount == 8)
        #expect(report.missingSourceKeys.isEmpty)
        #expect(photon.encoderEmbedTokens.weight.shape == [48, 16])
        #expect(photon.decoderEmbedTokens.weight.shape == [48, 32])
        let out = photon.forward(MLXArray([Int32(1), 5, 9, 12, 15]).reshaped(1, 5), cache: nil, mode: .hierGen)
        eval(out)
        #expect(out.shape == [1, 5, 48])
        #expect(isFinite(out).all().item(Bool.self))
    }

    @Test("Evaluates L_total = L_ce + alpha * L_rec and optimizes across train steps")
    func recursiveLossAndTrainStep() throws {
        let (llama, cfg) = makeLlamaAndPhoton()
        let (photon, _) = try PHOTONUpcycler.upcycle(from: llama, configuration: cfg)
        let batch = MLXArray([
            Int32(1), 2, 3, 4, 5, 6, 7,
            7, 6, 5, 4, 3, 2, 1,
        ]).reshaped(2, 7)

        let baseline = try PHOTONUpcycler.evaluateLoss(model: photon, tokens: batch, alpha: 0.5)
        #expect(baseline.matchedLevelCount == 1)
        #expect(baseline.crossEntropyLoss > 0)
        #expect(baseline.recursiveLoss >= 0)
        #expect(abs(baseline.totalLoss - (baseline.crossEntropyLoss + 0.5 * baseline.recursiveLoss)) < 1e-4)

        let optimizer = AdamW(learningRate: 1e-2)
        var latest = baseline
        for _ in 0 ..< 4 {
            latest = try PHOTONUpcycler.trainStep(model: photon, optimizer: optimizer, tokens: batch, alpha: 0.5)
        }
        #expect(latest.totalLoss.isFinite)
        #expect(latest.crossEntropyLoss.isFinite)
        #expect(latest.recursiveLoss.isFinite)
        #expect(latest.totalLoss < baseline.totalLoss)
    }

    @Test("Rejects invalid training sequence length, negative alpha, and missing weights")
    func rejectsInvalidLossInputs() throws {
        let (llama, cfg) = makeLlamaAndPhoton()
        let (photon, _) = try PHOTONUpcycler.upcycle(from: llama, configuration: cfg)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.evaluateLoss(model: photon, tokens: MLXArray([Int32(1)]))
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.evaluateLoss(model: photon, tokens: MLXArray([Int32(1), 2]), alpha: -0.2)
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.upcycleWeights(from: [:], into: photon)
        }
    }
}
