import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference

@Suite("Format A macaq-lv universal converter target, MACaQRefiner conversion, and strict reload (#929, #546)", .serialized)
struct MACaQLearnedLevelsConverterTests {
    @Test("QuantizationTarget, MACaQTargetMode, and ConversionDraft parse and round-trip macaq-lv specs (#929, #546)")
    func targetParsingAndAppDraft() throws {
        #expect(try QuantizationTarget.parse("macaq-lv") == .macaqLearnedLevels(groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-lv:32") == .macaqLearnedLevels(groupSize: 32))
        #expect(try QuantizationTarget.parse("macaq-lv:4:64") == .macaqLearnedLevels(groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-lv:4:128") == .macaqLearnedLevels(groupSize: 128))
        #expect(QuantizationTarget.macaqLearnedLevels(groupSize: 64).specString == "macaq-lv:4:64")
        #expect(QuantizationTarget.macaqLearnedLevels(groupSize: 64).suggestedTag == "MACaQ-LV-g64")
        #expect(QuantizationTarget.standardCatalogSpecs.contains("macaq-lv:4:64"))
        #expect(try MACaQTargetMode.parse("lv:4:64") == .learnedLevels(groupSize: 64))
        #expect(try MACaQTargetMode.parse("macaq-lv:32") == .learnedLevels(groupSize: 32))

        var draft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 1_000_000)
        draft.family = .macaqLearnedLevels
        draft.groupSize = 64
        draft.hadamardBlock = 32
        #expect(draft.resolvedTarget == .macaqLearnedLevels(groupSize: 64))
        let req = draft.toRequest()
        #expect(req.target == .macaqLearnedLevels(groupSize: 64))
        #expect(req.hadamardBlock == 32)
        #expect(!req.pvTune)
    }

    @Test("MACaQRefiner.quantizeModel with .learnedLevels converts TinyModel(.qwen3) and reloads strictly with exact logits (#929, #228)")
    func convertAndStrictReloadDense() throws {
        let model = try TinyModel.make(.qwen3)
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 4
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21], [11, 22, 33, 44, 55, 66, 77, 88]]
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            model, targetMode: .learnedLevels(groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        #expect(summary.refinedLayers > 0)
        #expect(!manifest.isEmpty)
        let allLV = manifest.values.allSatisfy { spec in spec.levels == true && spec.bits == 4 && spec.groupSize == 32 }
        #expect(allLV)

        let reloaded = try TinyModel.make(.qwen3)
        try MACaQNativeLoader.install(manifest, in: reloaded)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try reloaded.update(parameters: ModuleParameters.unflattened(flat), verify: .all)
        model.train(false)
        reloaded.train(false)
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let refLogits = model(tokens, cache: nil).asType(.float32)
        let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
        eval(refLogits, gotLogits)
        let gap = abs(gotLogits - refLogits).max().item(Float.self)
        #expect(gap < 1e-4, "macaq-lv dense reload max logit gap \(gap)")
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("MACaQRefiner.quantizeModel with .learnedLevels converts TinyModel(.qwen3Moe) with per_expert_levels and reloads strictly (#929, #228)")
    func convertAndStrictReloadMoE() throws {
        let model = try TinyModel.make(.qwen3Moe)
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 2
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            model, targetMode: .learnedLevels(groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        #expect(summary.refinedLayers > 0)
        #expect(manifest.values.contains { $0.perExpertLevels == true })

        let reloaded = try TinyModel.make(.qwen3Moe)
        try MACaQNativeLoader.install(manifest, in: reloaded)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try reloaded.update(parameters: ModuleParameters.unflattened(flat), verify: .all)
        model.train(false)
        reloaded.train(false)
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let refLogits = model(tokens, cache: nil).asType(.float32)
        let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
        eval(refLogits, gotLogits)
        let gap = abs(gotLogits - refLogits).max().item(Float.self)
        #expect(gap < 1e-4, "macaq-lv MoE reload max logit gap \(gap)")
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }
}
