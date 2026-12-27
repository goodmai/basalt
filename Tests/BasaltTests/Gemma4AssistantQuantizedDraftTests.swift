import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class RecordingArgMaxSampler: LogitSampler {
    private(set) var capturedLogits: [MLXArray] = []

    func sample(logits: MLXArray) -> MLXArray {
        capturedLogits.append(logits)
        return argMax(logits, axis: -1)
    }
}

private enum Gemma4QuantizedDraftFixtures {
    static let quantizableConfig = """
        {"model_type": "gemma4_unified_assistant", "backbone_hidden_size": 64, "tie_word_embeddings": true, "use_ordered_embeddings": false,
         "text_config": {"model_type": "gemma4_unified_text", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
          "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
          "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 0, "vocab_size": 256, "sliding_window": \(TinyModel.slidingWindow),
          "attention_k_eq_v": true, "use_double_wide_mlp": false, "layer_types": ["sliding_attention", "full_attention"], "tie_word_embeddings": true}}
        """

    static let orderedQuantizableConfig = """
        {"model_type": "gemma4_assistant", "backbone_hidden_size": 64, "tie_word_embeddings": true, "use_ordered_embeddings": true,
         "num_centroids": 64, "centroid_intermediate_top_k": 8,
         "text_config": {"model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
          "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
          "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 0, "vocab_size": 256, "sliding_window": \(TinyModel.slidingWindow),
          "attention_k_eq_v": true, "use_double_wide_mlp": false, "layer_types": ["sliding_attention", "full_attention"], "tie_word_embeddings": true}}
        """

    static func withQuantizationConfig(_ base: String = quantizableConfig, bits: Int, groupSize: Int = 64) -> String {
        base.replacingOccurrences(
            of: "\"use_ordered_embeddings\": false,",
            with: "\"use_ordered_embeddings\": false, \"quantization\": {\"bits\": \(bits), \"group_size\": \(groupSize)},"
        )
    }

    static func makeBF16Assistant(
        _ config: String = quantizableConfig,
        seed: UInt64 = 1214,
        peakedEmbeddings: Bool = false
    ) throws -> Gemma4AssistantDraftModel {
        let parsed = try JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: Data(config.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: seed)) { Gemma4AssistantDraftModel(parsed) }
        if parsed.useOrderedEmbeddings {
            let order = MLXArray(Array(0 ..< Int32(parsed.textConfiguration.vocabularySize)))
            try model.update(
                parameters: ModuleParameters.unflattened(["masked_embedding.token_ordering": order]),
                verify: .noUnusedKeys)
        }
        if peakedEmbeddings {
            try applyClusteredEmbeddingSignal(to: model, config: parsed.textConfiguration)
        }
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 })
        eval(model)
        return model
    }

    private static func applyClusteredEmbeddingSignal(
        to model: Gemma4AssistantDraftModel,
        config: MLXVLM.Gemma4TextConfiguration
    ) throws {
        let rows = config.vocabularySize
        let cols = config.hiddenSize
        var signal = [Float](repeating: 0, count: rows * cols)
        let clusters = min(8, cols / 8)
        for cluster in 0 ..< clusters {
            for offset in 0 ..< 8 {
                signal[cluster * cols + cluster * 8 + offset] = 3.0
            }
        }
        let boosted = MLXArray(signal).reshaped([rows, cols])
        if let existing = Dictionary(uniqueKeysWithValues: model.parameters().flattened())["model.embed_tokens.weight"] {
            try model.update(
                parameters: ModuleParameters.unflattened(["model.embed_tokens.weight": existing + boosted]),
                verify: .noUnusedKeys)
        }
    }

    static func parameterBytes(of module: Module) -> Int64 {
        module.parameters().flattened().reduce(Int64(0)) { $0 + Int64($1.1.nbytes) }
    }

    static func makeProbe(seed: UInt64, token: Int32) -> MTPDraftInput {
        let kvSliding = (MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(seed &+ 1)) * Float(0.25)).asType(.bfloat16)
        let kvFull = (MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(seed &+ 2)) * Float(0.25)).asType(.bfloat16)
        let hidden = (MLXRandom.normal([1, 1, 64], key: MLXRandom.key(seed &+ 3)) * Float(0.5)).asType(.bfloat16)
        return MTPDraftInput(
            lastToken: MLXArray([token]),
            lastHidden: hidden,
            sharedKV: [
                "sliding_attention": (kvSliding, kvSliding),
                "full_attention": (kvFull, kvFull),
            ],
            queryOffset: 4,
            blockSize: 4
        )
    }

    static func cosineSimilarity(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let a = lhs.asType(.float32).flattened()
        let b = rhs.asType(.float32).flattened()
        let denom = sqrt((a * a).sum()) * sqrt((b * b).sum())
        return ((a * b).sum() / maximum(denom, MLXArray(Float(1e-8)))).item(Float.self)
    }

    static func writeCheckpoint(
        config: String,
        model: Gemma4AssistantDraftModel,
        to directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, url: directory.appending(component: "model.safetensors"))
    }

    static func temporaryDirectory(_ label: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "gemma4-assist-q4-\(label)-\(UUID().uuidString)")
    }
}

@Suite("Gemma 4 assistant 4-bit load-time quantization and resident byte budgeting (#1214)", .serialized)
struct Gemma4AssistantQuantizedDraftTests {
    @Test("quantizeAssistantAtLoad shrinks BF16 assistant parameters by more than 2.5x while preserving finite draftBlock logits and high BF16 agreement")
    func quantizesBF16AssistantAndPreservesDraftAgreement() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let reference = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 1214)
        let quantized = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 1214)
        let beforeBytes = Gemma4QuantizedDraftFixtures.parameterBytes(of: quantized)

        let count = try Gemma4AssistantDrafter.quantizeAssistantAtLoad(quantized)
        eval(quantized)
        let afterBytes = Gemma4QuantizedDraftFixtures.parameterBytes(of: quantized)

        #expect(count == 13)
        #expect(Double(beforeBytes) / Double(afterBytes) > 2.5)
        #expect(quantized.preProjection is QuantizedLinear)
        #expect(quantized.postProjection is QuantizedLinear)
        #expect(quantized.leafModules().flattened().contains { $0.0 == "model.embed_tokens" && $0.1 is QuantizedEmbedding })
        #expect(try Gemma4AssistantDrafter.quantizeAssistantAtLoad(quantized) == 0)

        var cosineSum: Float = 0
        for idx in 0 ..< 8 {
            let probe = Gemma4QuantizedDraftFixtures.makeProbe(seed: UInt64(9000 + idx * 17), token: Int32((idx * 13) % 256))
            let refSampler = RecordingArgMaxSampler()
            let quantSampler = RecordingArgMaxSampler()
            let refTokens = reference.draftBlock(target: target, input: probe, sampler: refSampler)
            let quantTokens = quantized.draftBlock(target: target, input: probe, sampler: quantSampler)
            eval(refTokens, quantTokens)
            #expect(quantTokens.shape == [1, 3])
            try #require(refSampler.capturedLogits.count == quantSampler.capturedLogits.count)
            let refFirst = try #require(refSampler.capturedLogits.first)
            let quantFirst = try #require(quantSampler.capturedLogits.first)
            for logit in quantSampler.capturedLogits {
                #expect(!(isNaN(logit) .|| isInf(logit)).any().item(Bool.self))
            }
            cosineSum += Gemma4QuantizedDraftFixtures.cosineSimilarity(refFirst, quantFirst)
        }
        #expect(cosineSum / 8 > 0.90)
    }

    @Test("quantizeAssistantAtLoad preserves high exact step-0 token agreement against BF16 reference on structured embeddings")
    func quantizedDraftBlockMatchesBF16TokensWithHighAgreement() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let peakedRef = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 4242, peakedEmbeddings: true)
        let peakedQuant = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 4242, peakedEmbeddings: true)
        #expect(try Gemma4AssistantDrafter.quantizeAssistantAtLoad(peakedQuant) == 13)
        eval(peakedQuant)

        var matches = 0
        for idx in 0 ..< 12 {
            let probe = Gemma4QuantizedDraftFixtures.makeProbe(seed: UInt64(12_000 + idx * 31), token: Int32((idx * 7) % 256))
            let refTok = peakedRef.draftBlock(target: target, input: probe, sampler: ArgMaxSampler())
            let quantTok = peakedQuant.draftBlock(target: target, input: probe, sampler: ArgMaxSampler())
            eval(refTok, quantTok)
            try #require(refTok.shape == [1, 3] && quantTok.shape == [1, 3])
            let refId = refTok[0, 0].asType(.int32).item(Int32.self)
            let quantId = quantTok[0, 0].asType(.int32).item(Int32.self)
            #expect((0 ..< 256).contains(quantId))
            if refId == quantId { matches += 1 }
        }
        #expect(matches >= 7)
    }

    @Test("Gemma4AssistantDrafter.load quantizes unquantized BF16 checkpoints, preserves lossless speculative parity, and never double-quantizes already-quantized checkpoints")
    func loadQuantizesUnquantizedAndSkipsAlreadyQuantized() throws {
        let unifiedTarget = try TinyModel.make(.gemma4Unified)
        let bf16Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("load-bf16")
        defer { try? FileManager.default.removeItem(at: bf16Dir) }
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig,
            model: try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 2214),
            to: bf16Dir)

        let loadedDrafter = try #require(try Gemma4AssistantDrafter.load(directory: bf16Dir, target: unifiedTarget) as? GreedySharedKVDrafter)
        let loadedAssistant = try #require(loadedDrafter.inner as? Gemma4AssistantDraftModel)
        let quantizedLeaves = loadedAssistant.leafModules().flattened().compactMap { $0.1 as? any Quantized }
        #expect(quantizedLeaves.count == 13 && quantizedLeaves.allSatisfy { $0.bits == 4 && $0.groupSize == 64 })

        let prompt = Gemma4AssistantMTPTests.prompt
        let params = Gemma4AssistantMTPTests.parameters(0)
        let expected = Array(IteratorSequence(try TokenIterator(input: prompt, model: unifiedTarget, parameters: params)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: unifiedTarget, drafter: loadedDrafter, parameters: params, blockSize: 4)
        var drafted: [Int] = []
        while let token = iterator.next() { drafted.append(token) }
        expectTokenSequence(drafted, expected)
        #expect(iterator.passthroughReason == nil && iterator.proposedCount > 0)

        let q8Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("load-q8")
        defer { try? FileManager.default.removeItem(at: q8Dir) }
        let q8Source = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 4414)
        #expect(try Gemma4AssistantDrafter.quantizeAssistantAtLoad(q8Source, bits: 8, groupSize: 64) == 13)
        eval(q8Source)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.withQuantizationConfig(bits: 8),
            model: q8Source,
            to: q8Dir)
        let q8Loaded = try #require(try Gemma4AssistantDrafter.load(directory: q8Dir, target: unifiedTarget) as? GreedySharedKVDrafter)
        let q8Assistant = try #require(q8Loaded.inner as? Gemma4AssistantDraftModel)
        let q8Leaves = q8Assistant.leafModules().flattened().compactMap { $0.1 as? any Quantized }
        #expect(q8Leaves.count == 13 && q8Leaves.allSatisfy { $0.bits == 8 && $0.groupSize == 64 })
    }

    @Test("Gemma4AssistantDrafter.load quantizes ordered-embedding assistants including centroids and preserves lossless parity on Gemma 4 VLM targets")
    func loadQuantizesOrderedEmbeddingAssistantLosslessly() throws {
        let visionTarget = try TinyModel.make(.gemma4Vision)
        let orderedDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("load-ordered-bf16")
        defer { try? FileManager.default.removeItem(at: orderedDir) }
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.orderedQuantizableConfig,
            model: try Gemma4QuantizedDraftFixtures.makeBF16Assistant(Gemma4QuantizedDraftFixtures.orderedQuantizableConfig, seed: 3314),
            to: orderedDir)
        let drafter = try #require(try Gemma4AssistantDrafter.load(directory: orderedDir, target: visionTarget) as? GreedySharedKVDrafter)
        let assistant = try #require(drafter.inner as? Gemma4AssistantDraftModel)
        let quantLeaves = assistant.leafModules().flattened().compactMap { $0.1 as? any Quantized }
        #expect(quantLeaves.count == 14)

        let prompt = Gemma4AssistantMTPTests.prompt
        let params = Gemma4AssistantMTPTests.parameters(0)
        let expected = Array(IteratorSequence(try TokenIterator(input: prompt, model: visionTarget, parameters: params)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: visionTarget, drafter: drafter, parameters: params, blockSize: 4)
        var drafted: [Int] = []
        while let token = iterator.next() { drafted.append(token) }
        expectTokenSequence(drafted, expected)
        #expect(iterator.passthroughReason == nil && iterator.proposedCount > 0)
    }
}

extension Gemma4AssistantQuantizedDraftTests {
    @Test("estimatedResidentBytes predicts 0.28x to 0.40x for BF16 headers including genuine Hub blob symlinks")
    func estimatedResidentBytesMatchesQuantizedAndUnquantizedHeaders() throws {
        let bf16Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-bf16")
        let hubRepoRoot = Gemma4QuantizedDraftFixtures.temporaryDirectory("models--test--assist")
        defer {
            for dir in [bf16Dir, hubRepoRoot] {
                try? FileManager.default.removeItem(at: dir)
            }
        }

        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 5514)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: bf16Dir)
        let bf16Shard = bf16Dir.appending(component: "model.safetensors")
        let bf16RawSize = try #require(FileManager.default.attributesOfItem(atPath: bf16Shard.path)[.size] as? Int64)
        let bf16Estimate = Gemma4AssistantDrafter.estimatedResidentBytes(for: bf16Dir)
        let ratio = Double(bf16Estimate.rawValue) / Double(bf16RawSize)
        #expect(ratio >= 0.28 && ratio <= 0.40)
        #expect(MLXInferenceEngine.drafterBytes([bf16Dir]) == bf16Estimate)

        let blobsDir = hubRepoRoot.appending(component: "blobs")
        let snapshotDir = hubRepoRoot.appending(path: "snapshots/main")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshotDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: bf16Dir.appending(component: "config.json"), to: blobsDir.appending(component: "cfgblob"))
        try FileManager.default.copyItem(at: bf16Shard, to: blobsDir.appending(component: "shardblob"))
        try FileManager.default.createSymbolicLink(
            atPath: snapshotDir.appending(component: "config.json").path,
            withDestinationPath: "../../blobs/cfgblob")
        try FileManager.default.createSymbolicLink(
            atPath: snapshotDir.appending(component: "model.safetensors").path,
            withDestinationPath: "../../blobs/shardblob")
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: snapshotDir) == bf16Estimate)
    }

    @Test("estimatedResidentBytes rejects isolated external config, shard, and index symlinks")
    func estimatedResidentBytesRejectsIsolatedExternalSymlinks() throws {
        let bf16Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-ext-base")
        let externalConfigDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-ext-cfg")
        let externalShardDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-ext-shard")
        let extIndexDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-external-index")
        let extIndexTarget = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-external-index-target")
        defer {
            for dir in [bf16Dir, externalConfigDir, externalShardDir, extIndexDir, extIndexTarget] {
                try? FileManager.default.removeItem(at: dir)
            }
        }

        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 5514)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: bf16Dir)
        let bf16Shard = bf16Dir.appending(component: "model.safetensors")
        let bf16RawSize = try #require(FileManager.default.attributesOfItem(atPath: bf16Shard.path)[.size] as? Int64)

        try FileManager.default.createDirectory(at: externalConfigDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: externalConfigDir.appending(component: "config.json"),
            withDestinationURL: bf16Dir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: bf16Shard, to: externalConfigDir.appending(component: "model.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: externalConfigDir) == ByteCount(bf16RawSize))

        try FileManager.default.createDirectory(at: externalShardDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: bf16Dir.appending(component: "config.json"),
            to: externalShardDir.appending(component: "config.json"))
        try FileManager.default.createSymbolicLink(
            at: externalShardDir.appending(component: "model.safetensors"),
            withDestinationURL: bf16Shard)
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: externalShardDir) == ByteCount(bf16RawSize))

        try FileManager.default.createDirectory(at: extIndexDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: extIndexTarget, withIntermediateDirectories: true)
        try Data(Gemma4QuantizedDraftFixtures.quantizableConfig.utf8).write(to: extIndexDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: bf16Shard, to: extIndexDir.appending(component: "model.safetensors"))
        let extIndexFile = extIndexTarget.appending(component: "model.safetensors.index.json")
        try Data("{\"weight_map\":{\"model.embed_tokens.weight\":\"model.safetensors\"}}".utf8).write(to: extIndexFile)
        try FileManager.default.createSymbolicLink(
            at: extIndexDir.appending(component: "model.safetensors.index.json"),
            withDestinationURL: extIndexFile)
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: extIndexDir) == ByteCount(bf16RawSize))
    }
}

extension Gemma4AssistantQuantizedDraftTests {
    @Test("estimatedResidentBytes guards malformed tiny headers against overflow and quantizeAssistantAtLoad propagates late failures")
    func estimatedResidentBytesOverflowGuardAndLateQuantizationFailure() throws {
        let bogusSpanDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-bogus-span")
        let q4Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-q4")
        let scalesOnlyDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("est-scales-only")
        defer {
            for dir in [bogusSpanDir, q4Dir, scalesOnlyDir] { try? FileManager.default.removeItem(at: dir) }
        }

        try FileManager.default.createDirectory(at: bogusSpanDir, withIntermediateDirectories: true)
        try Data(Gemma4QuantizedDraftFixtures.quantizableConfig.utf8).write(to: bogusSpanDir.appending(component: "config.json"))
        let bogusHeader = """
            {"a.weight":{"dtype":"BF16","shape":[64,36028797018963968],"data_offsets":[0,2]},
             "b.weight":{"dtype":"BF16","shape":[64,36028797018963968],"data_offsets":[2,4]},
             "c.weight":{"dtype":"BF16","shape":[64,36028797018963968],"data_offsets":[4,6]}}
            """
        let bogusHeaderData = Data(bogusHeader.utf8)
        var bogusLen = UInt64(bogusHeaderData.count).littleEndian
        var bogusFile = Data(bytes: &bogusLen, count: 8)
        bogusFile.append(bogusHeaderData)
        bogusFile.append(Data(repeating: 0, count: 6))
        try bogusFile.write(to: bogusSpanDir.appending(component: "model.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: bogusSpanDir) == ByteCount(Int64(bogusFile.count)))

        let q4Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 5514)
        #expect(try Gemma4AssistantDrafter.quantizeAssistantAtLoad(q4Model, bits: 4, groupSize: 64) == 13)
        eval(q4Model)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.withQuantizationConfig(bits: 4), model: q4Model, to: q4Dir)
        let q4RawSize = try #require(FileManager.default.attributesOfItem(atPath: q4Dir.appending(component: "model.safetensors").path)[.size] as? Int64)
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: q4Dir) == ByteCount(q4RawSize))

        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: q4Model, to: scalesOnlyDir)
        let scalesOnlyRawSize = try #require(
            FileManager.default.attributesOfItem(atPath: scalesOnlyDir.appending(component: "model.safetensors").path)[.size] as? Int64)
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: scalesOnlyDir) == ByteCount(scalesOnlyRawSize))

        let failingModel = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 7714)
        #expect(throws: BasaltError.self) {
            _ = try Gemma4AssistantDrafter.quantizeAssistantAtLoad(failingModel) { _, _ in
                throw BasaltError.inferenceError("simulated late quantization failure")
            }
        }
    }

    @Test("estimatedResidentBytes falls back conservatively to raw shard size on malformed headers, missing config, or empty directories")
    func estimatedResidentBytesConservativeFallbacks() throws {
        let bf16Dir = Gemma4QuantizedDraftFixtures.temporaryDirectory("fb-bf16")
        let corruptDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("fb-corrupt")
        let missingConfigDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("fb-no-config")
        let emptyDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("fb-empty")
        defer {
            for dir in [bf16Dir, corruptDir, missingConfigDir, emptyDir] { try? FileManager.default.removeItem(at: dir) }
        }

        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 6614)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: bf16Dir)
        let bf16Shard = bf16Dir.appending(component: "model.safetensors")
        let bf16RawSize = try #require(FileManager.default.attributesOfItem(atPath: bf16Shard.path)[.size] as? Int64)

        try FileManager.default.createDirectory(at: corruptDir, withIntermediateDirectories: true)
        try Data(Gemma4QuantizedDraftFixtures.quantizableConfig.utf8).write(to: corruptDir.appending(component: "config.json"))
        let corruptPayload = Data(repeating: 0xAB, count: 4096)
        try corruptPayload.write(to: corruptDir.appending(component: "model.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: corruptDir) == ByteCount(Int64(corruptPayload.count)))

        try FileManager.default.createDirectory(at: missingConfigDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: bf16Shard, to: missingConfigDir.appending(component: "model.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: missingConfigDir) == ByteCount(bf16RawSize))

        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: emptyDir) == .zero)
    }

    @Test("Gemma4AssistantAdmission admits a 26B-A4B MoE target with a ~240 MB quantized assistant inside a 19.1 GB working set while refusing an ~800 MB unquantized assistant (#967, #1214)")
    func admissionAdmitsQuantizedAndRefusesOversizedOn26BA4BBudget() throws {
        let moeFixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appending(path: "Fixtures/ReferenceLogits/qwen3_moe/model.safetensors")
        let moeDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("admission-26b")
        defer { try? FileManager.default.removeItem(at: moeDir) }
        try FileManager.default.createDirectory(at: moeDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: moeFixture, to: moeDir.appending(component: "model.safetensors"))
        let moeConfig = """
            {"model_type": "qwen3_moe", "hidden_size": 2816, "num_hidden_layers": 22,
             "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 400,
             "num_experts": 4, "num_experts_per_tok": 2}
            """
        try Data(moeConfig.utf8).write(to: moeDir.appending(component: "config.json"))

        let workingSet = ByteCount(19_100_000_000)
        #expect(ModelFitAnalyzer.autoExpertStreaming(directory: moeDir, workingSetBudget: workingSet, environment: [:]) == nil)

        let quantizedBytes = ByteCount(240_000_000)
        let admitted = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: moeDir, isMoE: true, drafterBytes: quantizedBytes, explicitModel: true,
            workingSet: workingSet, kvBytes: .zero, explicitStreaming: nil, disableStreaming: false, environment: [:]))
        #expect(admitted == .admitMoEExplicit(reserving: quantizedBytes))
        #expect(admitted.admitsDrafter && admitted.reserveBytes == quantizedBytes)

        let oversizedBytes = ByteCount(839_426_048)
        let refused = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: moeDir, isMoE: true, drafterBytes: oversizedBytes, explicitModel: true,
            workingSet: workingSet, kvBytes: .zero, explicitStreaming: nil, disableStreaming: false, environment: [:]))
        #expect(refused == .skipPushesIntoExpertStreaming(drafterBytes: oversizedBytes, workingSet: workingSet))
        #expect(!refused.admitsDrafter && refused.reserveBytes == .zero)
        #expect(refused.warning(modelPath: "gemma-4-26B-A4B")?.contains("SSD expert streaming") == true)

        let autoMoE = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: moeDir, isMoE: true, drafterBytes: quantizedBytes, explicitModel: false,
            workingSet: workingSet, kvBytes: .zero, explicitStreaming: nil, disableStreaming: false, environment: [:]))
        #expect(autoMoE == .skipMoEAuto)
    }
}

extension Gemma4AssistantQuantizedDraftTests {
    @Test("estimatedResidentBytes resolves nested-only indexed shards matching flat estimate and honors model* priority over distractors")
    func estimatedResidentBytesNestedIndexAndDistractorShards() throws {
        let flatDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("h3-flat")
        let nestedDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("h3-nested")
        let flatDistractorDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("h3-flat-distractor")
        defer {
            for dir in [flatDir, nestedDir, flatDistractorDir] { try? FileManager.default.removeItem(at: dir) }
        }
        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 8814)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: flatDir)
        let flatShard = flatDir.appending(component: "model.safetensors")
        let flatEstimate = Gemma4AssistantDrafter.estimatedResidentBytes(for: flatDir)
        #expect(flatEstimate.rawValue > 0)

        let subDir = nestedDir.appending(component: "sub")
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: flatDir.appending(component: "config.json"), to: nestedDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: flatShard, to: subDir.appending(component: "model.safetensors"))
        let indexJSON = "{\"weight_map\":{\"model.embed_tokens.weight\":\"sub/model.safetensors\"}}"
        try Data(indexJSON.utf8).write(to: nestedDir.appending(component: "model.safetensors.index.json"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: nestedDir) == flatEstimate)
        #expect(MLXInferenceEngine.drafterBytes([nestedDir]) == flatEstimate)

        try Data(repeating: 0xCC, count: 65_536).write(to: nestedDir.appending(component: "extra_distractor.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: nestedDir) == flatEstimate)

        try FileManager.default.createDirectory(at: flatDistractorDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: flatDir.appending(component: "config.json"), to: flatDistractorDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: flatShard, to: flatDistractorDir.appending(component: "model.safetensors"))
        try Data(repeating: 0xDD, count: 65_536).write(to: flatDistractorDir.appending(component: "zzz_distractor.safetensors"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: flatDistractorDir) == flatEstimate)
    }

    @Test("R4 H1: load fails closed before loadWeights on external-symlink or oversized index with nested-only shard and distractor")
    func loadFailsClosedOnExternalAndOversizedIndexEvenWithDistractor() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let baseDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-base")
        let extTargetDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-ext-idx-target")
        let nestedExtDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-nested-ext")
        let oversizedDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-oversized-idx")
        defer {
            for dir in [baseDir, extTargetDir, nestedExtDir, oversizedDir] { try? FileManager.default.removeItem(at: dir) }
        }
        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 9114)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: baseDir)
        let shard = baseDir.appending(component: "model.safetensors")
        let indexJSON = "{\"weight_map\":{\"model.embed_tokens.weight\":\"sub/model.safetensors\"}}"

        try FileManager.default.createDirectory(at: extTargetDir, withIntermediateDirectories: true)
        let extIndex = extTargetDir.appending(component: "model.safetensors.index.json")
        try Data(indexJSON.utf8).write(to: extIndex)

        let subDir = nestedExtDir.appending(component: "sub")
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: baseDir.appending(component: "config.json"), to: nestedExtDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: shard, to: subDir.appending(component: "model.safetensors"))
        try FileManager.default.createSymbolicLink(
            at: nestedExtDir.appending(component: "model.safetensors.index.json"), withDestinationURL: extIndex)

        #expect(throws: MTPSidecarError.self) { _ = try Gemma4AssistantDrafter.load(directory: nestedExtDir, target: target) }
        #expect(throws: MTPSidecarError.self) { _ = try Gemma4AssistantDrafter.load(from: [nestedExtDir], strict: true, target: target) }
        #expect(try Gemma4AssistantDrafter.load(from: [nestedExtDir], strict: false, target: target) == nil)

        try Data(repeating: 0xAA, count: 16).write(to: nestedExtDir.appending(component: "weight.safetensors"))
        #expect(throws: MTPSidecarError.self) { _ = try Gemma4AssistantDrafter.load(directory: nestedExtDir, target: target) }
        #expect(throws: MTPSidecarError.self) { _ = try Gemma4AssistantDrafter.load(from: [nestedExtDir], strict: true, target: target) }

        let overSub = oversizedDir.appending(component: "sub")
        try FileManager.default.createDirectory(at: overSub, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: baseDir.appending(component: "config.json"), to: oversizedDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: shard, to: overSub.appending(component: "model.safetensors"))
        try Data(indexJSON.utf8).write(to: oversizedDir.appending(component: "model.safetensors.index.json"))
        #expect(throws: MTPSidecarError.self) {
            _ = try Gemma4AssistantDrafter.load(directory: oversizedDir, target: target, maxIndexBytes: 32)
        }
    }

    @Test("R4 H1: legitimate missing-shard index fallback and Hub blob indexed snapshot remain supported for estimation and load")
    func missingShardIndexFallbackAndHubBlobIndexRemainSupported() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let flatDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-flat")
        let missingShardDir = Gemma4QuantizedDraftFixtures.temporaryDirectory("r4-missing-shard")
        let hubRoot = Gemma4QuantizedDraftFixtures.temporaryDirectory("models--test--r4-hub-idx")
        defer {
            for dir in [flatDir, missingShardDir, hubRoot] { try? FileManager.default.removeItem(at: dir) }
        }
        let bf16Model = try Gemma4QuantizedDraftFixtures.makeBF16Assistant(seed: 9214)
        try Gemma4QuantizedDraftFixtures.writeCheckpoint(
            config: Gemma4QuantizedDraftFixtures.quantizableConfig, model: bf16Model, to: flatDir)
        let flatShard = flatDir.appending(component: "model.safetensors")
        let flatEstimate = Gemma4AssistantDrafter.estimatedResidentBytes(for: flatDir)

        try FileManager.default.createDirectory(at: missingShardDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: flatDir.appending(component: "config.json"), to: missingShardDir.appending(component: "config.json"))
        try FileManager.default.copyItem(at: flatShard, to: missingShardDir.appending(component: "model.safetensors"))
        let missingIndex = "{\"weight_map\":{\"model.embed_tokens.weight\":\"absent.safetensors\"}}"
        try Data(missingIndex.utf8).write(to: missingShardDir.appending(component: "model.safetensors.index.json"))
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: missingShardDir) == flatEstimate)
        _ = try Gemma4AssistantDrafter.load(directory: missingShardDir, target: target)

        let blobsDir = hubRoot.appending(component: "blobs")
        let snapDir = hubRoot.appending(path: "snapshots/main")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: flatDir.appending(component: "config.json"), to: blobsDir.appending(component: "cfg"))
        try FileManager.default.copyItem(at: flatShard, to: blobsDir.appending(component: "shard"))
        try Data("{\"weight_map\":{\"model.embed_tokens.weight\":\"model.safetensors\"}}".utf8)
            .write(to: blobsDir.appending(component: "idx"))
        try FileManager.default.createSymbolicLink(atPath: snapDir.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfg")
        try FileManager.default.createSymbolicLink(atPath: snapDir.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/shard")
        try FileManager.default.createSymbolicLink(atPath: snapDir.appending(component: "model.safetensors.index.json").path, withDestinationPath: "../../blobs/idx")
        #expect(Gemma4AssistantDrafter.estimatedResidentBytes(for: snapDir) == flatEstimate)
        _ = try Gemma4AssistantDrafter.load(directory: snapDir, target: target)
    }
}
