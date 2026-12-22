import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Training LongLoRA on a resident base", .serialized, TrainingScratch())
struct LongLoRARecoveryTests {
    private static func bits(_ model: Module) -> [String: [UInt32]] {
        Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { key, tensor in
            (key, tensor.asType(.float32).asArray(Float.self).map(\.bitPattern))
        })
    }

    private static var prompt: MLXArray {
        MLXArray((0 ..< 16).map { Int32(($0 * 7 + 3) % 200) }).reshaped(1, 16)
    }

    @Test("Restores every base tensor after saving or cancelling, including norms and trainable embeddings",
          arguments: [false, true], [false, true])
    func restore(_ embeddings: Bool, _ abort: Bool) throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let before = Self.bits(model)
        let config = LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: embeddings)
        let directory = try TrainingScratch.make()
        do {
            try MLXInferenceEngine.withResidentLongLoRA(
                on: model, rank: 2, type: embeddings ? .dora : .lora, config: config
            ) { adapter in
                let result = try LongLoRATrainer.train(
                    model: model, sequences: [Self.prompt], config: config, learningRate: 3e-3, steps: 2)
                #expect(result.normParamsUnfrozen > 0)
                #expect((result.embeddingParamsUnfrozen > 0) == embeddings)
                if abort {
                    model.train(true)
                    throw CancellationError()
                }
                try MLXInferenceEngine.saveLongLoRAAdapter(adapter, model: model, to: directory)
            }
            #expect(!abort)
            let file = directory.appending(component: LongLoRAAdapterContainer.extraWeightsFile)
            let extra = try MLX.loadArrays(url: file)
            let changed = extra.filter { key, tensor in
                before[key] != tensor.asType(.float32).asArray(Float.self).map(\.bitPattern)
            }
            #expect(changed.keys.contains { $0.contains("norm") })
            #expect(changed.keys.contains { $0.contains("embed_tokens") } == embeddings)
        } catch is CancellationError {
            #expect(abort)
        }
        let after = Self.bits(model)
        #expect(before.keys == after.keys)
        #expect(before.allSatisfy { after[$0.key] == $0.value })
        #expect(!model.training)
        #expect(model.namedModules().allSatisfy { !$0.1.training })
        #expect(!model.namedModules().contains { $0.1 is LoRALayer })
    }

    @Test("A checkpoint may not target frozen base tensors or omit trainable weights", arguments: [false, true])
    func mismatchedCheckpoint(_ frozen: Bool) throws {
        let model = try TinyModel.make(.qwen3)
        let before = Self.bits(model)
        let directory = try TrainingScratch.make()
        let config = LongLoRAConfig(groupSize: 8, unfreezeNorms: true, unfreezeEmbeddings: false)
        try MLXInferenceEngine.withResidentLongLoRA(on: model, rank: 2, type: .lora, config: config) { _ in
            let optimizer = TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3)
            try LongLoRATrainer.saveCheckpoint(step: 1, losses: [0.5], module: model, optimizer: optimizer, directory: directory)
            var trainable = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
            let name = try #require(trainable.keys.sorted().first)
            trainable.removeValue(forKey: name)
            if frozen {
                let (key, tensor) = try #require(model.parameters().flattened().first { $0.0.contains("embed_tokens") })
                trainable[key] = MLXArray.zeros(like: tensor)
            }
            try MLX.save(arrays: trainable, url: directory.appending(component: "longlora_trainable.safetensors"))
            let failure = #expect(throws: BasaltError.self) {
                _ = try LongLoRATrainer.train(
                    model: model, sequences: [Self.prompt], config: config,
                    schedule: LongLoRATrainSchedule(learningRate: 1e-3, steps: 2, resume: true),
                    checkpointDirectory: directory)
            }
            #expect(failure?.localizedDescription.contains("trainable tensors") == true)
        }
        let after = Self.bits(model)
        #expect(before.allSatisfy { after[$0.key] == $0.value })
    }

    @Test("A completed run leaves unrelated files in the checkpoint directory untouched")
    func ownedFilesOnly() throws {
        let model = try TinyModel.make(.qwen3)
        let directory = try TrainingScratch.make()
        let sibling = directory.appending(component: "notes.md")
        try Data("keep".utf8).write(to: sibling)
        let config = LongLoRAConfig(groupSize: 8)
        try MLXInferenceEngine.withResidentLongLoRA(on: model, rank: 2, type: .lora, config: config) { _ in
            _ = try LongLoRATrainer.train(
                model: model, sequences: [Self.prompt], config: config,
                schedule: LongLoRATrainSchedule(learningRate: 1e-3, steps: 2, checkpointEvery: 1),
                checkpointDirectory: directory)
        }
        #expect(try Data(contentsOf: sibling) == Data("keep".utf8))
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == ["notes.md"])
    }
}
