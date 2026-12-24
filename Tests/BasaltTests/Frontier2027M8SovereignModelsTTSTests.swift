import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Frontier 2027 M8 Sovereign Models and TinyTTS Core Tests")
struct Frontier2027M8SovereignModelsCoreTests {
    @Test("SovereignModelProfile validates repoId, quantization spec, family detection, and config JSON")
    func sovereignProfileValidationAndDetection() throws {
        let minerva = try SovereignModelProfile(family: .minervaE, repoId: "sapienzanlp/MinervaE")
        let villanova = try SovereignModelProfile(family: .villanova2B, repoId: "villanova/Villanova-2B", quantizationSpec: "mxfp4")
        let bielik = try SovereignModelProfile(family: .bielik11Bv32, repoId: "speakleash/Bielik-11B-v3.2-Instruct")
        #expect(minerva.family.isMoE && minerva.pivotRouting != nil)
        #expect(villanova.quantizationTarget == .mxfp4 && villanova.pivotRouting == nil)
        #expect(bielik.family.primaryLanguageCode == "pl" && bielik.thinkingMarkers.open.isEmpty)
        #expect(SovereignModelProfile.detect(repoIdOrPath: "sapienzanlp/MinervaE") == .minervaE)
        #expect(SovereignModelProfile.detect(repoIdOrPath: "villanova/Villanova-2B") == .villanova2B)
        #expect(SovereignModelProfile.detect(repoIdOrPath: "speakleash/Bielik-11B-v3.2-Instruct") == .bielik11Bv32)
        #expect(SovereignModelProfile.detect(modelType: "llama") == nil)

        for badRepo in ["", "noslash", "a/b/c", "../evil/repo", "owner/repo..x", "owner/bad space", "https://hf.co/a/b"] {
            #expect(throws: BasaltError.self) {
                _ = try SovereignModelProfile(family: .villanova2B, repoId: badRepo)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile(family: .bielik11Bv32, repoId: "speakleash/Bielik-11B-v3.2-Instruct", quantizationSpec: "invalid:99")
        }
        let bogusPivot = SovereignPivotRoutingSpec(expertCount: 4, topK: 2)
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile(family: .villanova2B, repoId: "villanova/Villanova-2B", pivotRouting: bogusPivot)
        }
        let configJSON = Data(#"{"model_type":"minerva_e","max_position_embeddings":4096,"num_experts":8,"num_experts_per_tok":2,"pivot_language_codes":["en","it"],"pivot_expert_bias":0.5,"pivot_expert_indices":[2,5]}"#.utf8)
        let parsed = try SovereignModelProfile.fromConfigJSON(configJSON, repoId: "sapienzanlp/MinervaE", quantizationSpec: "affine:4:64")
        #expect(parsed.defaultMaxTokens == 4096 && parsed.pivotRouting?.pivotExpertIndices == [2, 5])
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile.fromConfigJSON(Data(#"{"model_type":"unknown_arch"}"#.utf8), repoId: "org/model")
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile.fromConfigJSON(Data(#"{"model_type":"minerva_e","pivot_expert_indices":[0,"bad"]}"#.utf8), repoId: "sapienzanlp/MinervaE")
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile.fromConfigJSON(Data(#"{"model_type":"minerva_e","max_position_embeddings":0}"#.utf8), repoId: "sapienzanlp/MinervaE")
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile.fromConfigJSON(Data(#"{"model_type":"minerva_e","num_experts":8,"pivot_expert_bias":"bad"}"#.utf8), repoId: "sapienzanlp/MinervaE")
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignModelProfile.fromConfigJSON(Data(#"{"model_type":"minerva_e","num_experts":8,"pivot_language_codes":[123]}"#.utf8), repoId: "sapienzanlp/MinervaE")
        }
    }

    @Test("MinervaE dual-pivot routing resolves exact ties by lowest expert ID across input permutations")
    func minervaELowestIDTieBreak() throws {
        let spec = SovereignPivotRoutingSpec(
            pivotLanguageCodes: ["en", "it"],
            expertCount: 6,
            topK: 3,
            pivotExpertBias: 0.25,
            pivotExpertIndices: [4]
        )
        let tied = try spec.selectTopKExperts(logits: [1.0, 1.0, 1.0, 1.0, 0.75, 1.0], applyPivotBias: true)
        #expect(tied == [0, 1, 2])
        let boosted = try spec.selectTopKExperts(logits: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], applyPivotBias: true)
        #expect(boosted == [4, 0, 1])
        let unbiased = try spec.selectTopKExperts(logits: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], applyPivotBias: false)
        #expect(unbiased == [0, 1, 2])
        #expect(throws: BasaltError.self) {
            _ = try spec.selectTopKExperts(logits: [0.1, .nan, 0.1, 0.1, 0.1, 0.1])
        }
        #expect(throws: BasaltError.self) {
            _ = try SovereignPivotRoutingSpec(pivotLanguageCodes: ["EN"], expertCount: 4, topK: 2).validate()
        }
    }

    @Test("TinyTTSCodecConfig and TinyTTSStreamPlanner reject bad sample rates, sample caps, overflow, and param caps atomically")
    func tinyTTSConfigAndAtomicPlannerRollback() throws {
        let defaultConfig = TinyTTSCodecConfig()
        #expect(defaultConfig.sampleRate == 24_000 && defaultConfig.hopSamples == 240)
        #expect(try defaultConfig.estimatedParameterCount() <= TinyTTSCodecConfig.maxParameters)

        let overParam = TinyTTSCodecConfig(
            architecture: TinyTTSCodecArchitecture(numQuantizers: 8, codebookSize: 2048, codeDim: 512, hiddenChannels: 128, kernelSize: 3, numResidualBlocks: 2)
        )
        #expect(throws: BasaltError.self) { try overParam.validate() }

        let overflowConfig = TinyTTSCodecConfig(
            architecture: TinyTTSCodecArchitecture(numQuantizers: 2, codebookSize: Int.max, codeDim: 4, hiddenChannels: 8, kernelSize: 3, numResidualBlocks: 0)
        )
        #expect(throws: BasaltError.self) { _ = try overflowConfig.estimatedParameterCount() }

        for badRate in [0, AudioChunk.validSampleRateRange.lowerBound - 1, AudioChunk.validSampleRateRange.upperBound + 1] {
            #expect(throws: BasaltError.self) {
                try TinyTTSCodecConfig(sampleRate: badRate).validate()
            }
        }

        let cappedConfig = TinyTTSCodecConfig(
            sampleRate: 24_000,
            hopSamples: 240,
            architecture: TinyTTSCodecArchitecture(numQuantizers: 2, codebookSize: 8, codeDim: 4, hiddenChannels: 8, kernelSize: 3, numResidualBlocks: 1),
            maxChunkFrames: 4,
            maxStreamFrames: 6
        )
        var planner = try TinyTTSStreamPlanner(config: cappedConfig)
        let first = try planner.planNextChunk(frameCount: 3, targetSampleRate: 48_000, isFinal: false)
        #expect(first.frameRange == 0 ..< 3 && first.projectedOutputSamples == 1440)
        let snapshot = planner
        #expect(throws: BasaltError.self) { _ = try planner.planNextChunk(frameCount: 4) }
        #expect(throws: BasaltError.self) { _ = try planner.planNextChunk(frameCount: 1, targetSampleRate: 7_999) }
        #expect(throws: BasaltError.self) { _ = try planner.planNextChunk(frameCount: 0) }
        #expect(planner == snapshot)

        let hugeResample = TinyTTSCodecConfig(
            sampleRate: 8_000,
            hopSamples: 192_000,
            architecture: TinyTTSCodecArchitecture(numQuantizers: 1, codebookSize: 4, codeDim: 4, hiddenChannels: 4, kernelSize: 1, numResidualBlocks: 0),
            maxChunkFrames: 64,
            maxStreamFrames: 64
        )
        var ampPlanner = try TinyTTSStreamPlanner(config: hugeResample)
        let ampSnap = ampPlanner
        #expect(throws: BasaltError.self) { _ = try ampPlanner.planNextChunk(frameCount: 10, targetSampleRate: 192_000) }
        #expect(ampPlanner == ampSnap)

        let finalPlan = try planner.planNextChunk(frameCount: 3, isFinal: true)
        #expect(finalPlan.isFinal && planner.isClosed)
        let closedSnap = planner
        #expect(throws: BasaltError.self) { _ = try planner.planNextChunk(frameCount: 1) }
        #expect(planner == closedSnap)
        let batchPlans = try planner.planAllChunks(totalFrames: 5, chunkFrames: 2)
        #expect(batchPlans.count == 3 && batchPlans.last?.isFinal == true)
        planner.reset()
        #expect(!planner.isClosed && planner.emittedFrames == 0)
    }

    @Test("TinyTTSReferenceCodec rejects OOB RVQ indices atomically and matches batch vs streaming exactly")
    func referenceCodecAtomicRollbackAndStreaming() throws {
        let cfg = TinyTTSCodecConfig(
            sampleRate: 24_000,
            hopSamples: 4,
            architecture: TinyTTSCodecArchitecture(numQuantizers: 2, codebookSize: 8, codeDim: 4, hiddenChannels: 6, kernelSize: 3, numResidualBlocks: 2),
            maxChunkFrames: 4,
            maxStreamFrames: 16
        )
        let weights = try TinyTTSCodecWeights.seeded(config: cfg, seed: 1734)
        let codec = try TinyTTSReferenceCodec(weights: weights)
        let full = [[0, 3, 7, 2, 5, 1], [7, 4, 1, 6, 0, 2]]
        let batch = try codec.decodeBatch(indices: full)
        var state = try TinyTTSReferenceStreamState.initial(config: cfg)
        let part1 = try codec.decodeChunk(indices: [Array(full[0][0 ..< 2]), Array(full[1][0 ..< 2])], state: &state)
        let beforeFault = state
        #expect(throws: BasaltError.self) { _ = try codec.decodeChunk(indices: [[-1], [0]], state: &state) }
        #expect(throws: BasaltError.self) { _ = try codec.decodeChunk(indices: [[8], [0]], state: &state) }
        #expect(throws: BasaltError.self) { _ = try codec.decodeChunk(indices: [[0, 1], [0]], state: &state) }
        #expect(state == beforeFault)
        let part2 = try codec.decodeChunk(indices: [Array(full[0][2 ..< 6]), Array(full[1][2 ..< 6])], state: &state)
        let streamed = part1 + part2
        #expect(streamed.count == batch.count)
        for i in 0 ..< batch.count {
            #expect(abs(streamed[i] - batch[i]) <= 1e-6)
        }
    }
}

@Suite("Frontier 2027 M8 Sovereign Models and TinyTTS MLX Tests", .serialized)
struct Frontier2027M8SovereignModelsMLXTests {
    private static func tinyConfig(maxStreamFrames: Int = 16) -> TinyTTSCodecConfig {
        TinyTTSCodecConfig(
            sampleRate: 24_000,
            hopSamples: 4,
            architecture: TinyTTSCodecArchitecture(numQuantizers: 2, codebookSize: 8, codeDim: 4, hiddenChannels: 8, kernelSize: 3, numResidualBlocks: 2),
            maxChunkFrames: 4,
            maxStreamFrames: maxStreamFrames
        )
    }

    @Test("TinyTTSStreamingCodecMLX has non-aliased parameters, honors 4.6M cap, and matches batch vs streaming and CPU reference")
    func mlxParityAndParameterIsolation() throws {
        let cfg = Self.tinyConfig()
        let weights = try TinyTTSCodecWeights.seeded(config: cfg, seed: 2612)
        let cpuCodec = try TinyTTSReferenceCodec(weights: weights)
        let mlxFP32 = try TinyTTSStreamingCodecMLX(weights: weights, dtype: .float32)
        let paramCount = try mlxFP32.parameterCount()
        #expect(paramCount == weights.totalParameterCount && paramCount <= TinyTTSCodecConfig.maxParameters)

        let ctxIDs = mlxFP32.parameters().flattenedValues().map { ObjectIdentifier($0) }
        #expect(Set(ctxIDs).count == ctxIDs.count)

        let full = [[1, 6, 0, 4, 7, 2, 3], [5, 2, 7, 1, 0, 6, 4]]
        let cpuOut = try cpuCodec.decodeBatch(indices: full)
        let mlxBatch = try TinyTTSCodecRunnerMLX.decodeBatch(model: mlxFP32, indices: full)
        eval(mlxBatch)
        let batchValues = mlxBatch.asArray(Float.self)
        #expect(batchValues.count == cpuOut.count)
        for i in 0 ..< cpuOut.count {
            #expect(abs(batchValues[i] - cpuOut[i]) <= 1e-4)
        }

        var state = try TinyTTSStreamingState.initial(config: cfg, dtype: .float32)
        var planner = try TinyTTSStreamPlanner(config: cfg)
        let forked = state.forked()
        let (chunk1, plan1) = try TinyTTSCodecRunnerMLX.decodeStreaming(
            model: mlxFP32,
            indices: [Array(full[0][0 ..< 3]), Array(full[1][0 ..< 3])],
            state: &state,
            planner: &planner
        )
        #expect(plan1.frameRange == 0 ..< 3 && forked.processedFrames == 0)

        let savedFrames = state.processedFrames
        let savedPlanner = planner
        #expect(throws: BasaltError.self) {
            _ = try TinyTTSCodecRunnerMLX.decodeStreaming(model: mlxFP32, indices: [[99], [0]], state: &state, planner: &planner)
        }
        #expect(throws: BasaltError.self) {
            _ = try TinyTTSCodecRunnerMLX.decodeStreaming(model: mlxFP32, indices: [[-1], [0]], state: &state, planner: &planner)
        }
        #expect(state.processedFrames == savedFrames && planner == savedPlanner)

        let (chunk2, plan2) = try TinyTTSCodecRunnerMLX.decodeStreaming(
            model: mlxFP32,
            indices: [Array(full[0][3 ..< 7]), Array(full[1][3 ..< 7])],
            state: &state,
            planner: &planner,
            isFinal: true
        )
        #expect(plan2.isFinal && planner.isClosed)
        eval(chunk1, chunk2)
        let streamedValues = chunk1.asArray(Float.self) + chunk2.asArray(Float.self)
        for i in 0 ..< batchValues.count {
            #expect(abs(streamedValues[i] - batchValues[i]) <= 1e-5)
        }

        for dtype in [DType.float16, DType.bfloat16] {
            let mlxLow = try TinyTTSStreamingCodecMLX(weights: weights, dtype: dtype)
            let outLow = try TinyTTSCodecRunnerMLX.decodeBatch(model: mlxLow, indices: full).asType(.float32)
            eval(outLow)
            let lowVals = outLow.asArray(Float.self)
            for i in 0 ..< cpuOut.count {
                #expect(abs(lowVals[i] - cpuOut[i]) <= 2e-2)
            }
        }
    }

    @Test("TinyTTSCodecRunnerMLX enforces dual-pivot lowest-ID tie-break and validates TinyModel MoE and dense profile compatibility")
    func dualPivotMLXAndTinyModelProfileSmoke() throws {
        let spec = SovereignPivotRoutingSpec(
            pivotLanguageCodes: ["en", "it"],
            expertCount: 8,
            topK: 2,
            pivotExpertBias: 0.5,
            pivotExpertIndices: [6]
        )
        let tiedLogits = MLXArray([Float(1.0), 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0])
        let res = try TinyTTSCodecRunnerMLX.dualPivotExpertBias(logits: tiedLogits, spec: spec, applyPivotBias: true)
        #expect(res.topKIndices == [0, 1])

        let boostedLogits = MLXArray([Float(0.2), 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        let boosted = try TinyTTSCodecRunnerMLX.dualPivotExpertBias(logits: boostedLogits, spec: spec, applyPivotBias: true)
        #expect(boosted.topKIndices == [6, 0])

        let moeConfigData = Data(TinyModel.Family.qwen3Moe.config.utf8)
        let minerva = try SovereignModelProfile.fromConfigJSON(moeConfigData, repoId: "sapienzanlp/MinervaE")
        let moeModel = try TinyModel.make(.qwen3Moe)
        (moeModel as Module).train(false)
        #expect(minerva.isCompatible(modelType: "qwen3_moe", numExperts: 8))
        #expect(!minerva.isCompatible(modelType: "bogus", numExperts: 8))
        #expect(minerva.pivotRouting?.expertCount == 8 && minerva.pivotRouting?.topK == 2)

        let denseConfigData = Data(TinyModel.Family.qwen3Small.config.utf8)
        let villanova = try SovereignModelProfile.fromConfigJSON(denseConfigData, repoId: "villanova/Villanova-2B")
        let bielik = try SovereignModelProfile.fromConfigJSON(denseConfigData, repoId: "speakleash/Bielik-11B-v3.2-Instruct")
        let denseModel = try TinyModel.make(.qwen3Small)
        (denseModel as Module).train(false)
        #expect(villanova.isCompatible(modelType: "villanova_2b", numExperts: 0))
        #expect(!villanova.isCompatible(modelType: "qwen3", numExperts: 0))
        #expect(bielik.isCompatible(modelType: "bielik_11b_v3_2", numExperts: 0))

        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        let moeOut = moeModel(tokens, cache: nil)
        let denseOut = denseModel(tokens, cache: nil)
        eval(moeOut, denseOut)
        #expect(moeOut.dim(-1) == 256 && denseOut.dim(-1) == 256)
    }
}

@Suite("Frontier 2027 M8-3 Codable Validation Tests")
struct Frontier2027M8W3CodableValidationTests {
    @Test("All 13 M8-3 Codable structs reject malformed JSON via validating init")
    func rejectsMalformedJSONForAllHardenedStructs() {
        let dec = JSONDecoder()
        #expect(throws: (any Error).self) { _ = try dec.decode(CurationCascadeConfig.self, from: Data(#"{"minWordCount":0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(IRTItemParameters.self, from: Data(#"{"discrimination":0,"difficulty":0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(PhysicalHarmAuditConfig.self, from: Data(#"{"maxBarrierViolations":-1}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(CameraRayPose.self, from: Data(#"{"origin":{"x":0,"y":0,"z":0},"direction":{"x":0,"y":0,"z":0}}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(MemoryRoPEConfig.self, from: Data(#"{"spatialDim":2}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(W4MemConfig.self, from: Data(#"{"capacity":0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(W4MemObservation.self, from: Data(#"{"id":"","timestamp":0,"reliability":0.5,"embedding":[1],"position":{"x":0,"y":0,"z":0}}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(OmniSkillTrackerState.self, from: Data(#"{"capacity":0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(SARPConfig.self, from: Data(#"{"stdFloor":0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(SovereignModelProfile.self, from: Data(#"{"family":"bielik","repoId":"bad"}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(LanguageSteeringConfig.self, from: Data(#"{"suppressEnglishStrength":2.0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(MTArtifactFilterConfig.self, from: Data(#"{"minLengthRatio":5.0,"maxLengthRatio":1.0}"#.utf8)) }
        #expect(throws: (any Error).self) { _ = try dec.decode(HaakkimBradleyTerryConfig.self, from: Data(#"{"maxModels":1}"#.utf8)) }
    }
}
