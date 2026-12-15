import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum MultiLayerPrefetchFixtures {
    static func writeSafetensorsExpertStore(
        numExperts: Int = 8,
        dim: Int = 16,
        gpuSlots: Int = 2,
        ramSlots: Int = 4
    ) throws -> (dir: URL, store: ExpertStore, reference: [MLXArray], handleURL: URL) {
        let dir = FileManager.default.temporaryDirectory.appending(component: "two-tier-1378-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var slices: [MLXArray] = []
        for e in 0 ..< numExperts {
            slices.append(MLXArray.full([dim, dim], values: MLXArray(Float32(e + 1) * 0.25)).asType(.bfloat16))
        }
        let bank = MLX.stacked(slices, axis: 0)
        eval(bank)
        let url = dir.appending(component: "experts.safetensors")
        try MLX.save(arrays: ["model.layers.0.mlp.switch_mlp.up_proj.weight": bank], url: url)
        let rawData = try Data(contentsOf: url)
        let headerLen = rawData.withUnsafeBytes { $0.load(as: UInt64.self) }
        let dataOffset = Int64(8 + headerLen)
        let oneExpertBytes = dim * dim * 2
        let tensor = ExpertTensor(
            file: 0,
            offset: dataOffset,
            expertBytes: oneExpertBytes,
            shape: [dim, dim],
            dtype: .bfloat16
        )
        let layout = ExpertLayout(path: "model.layers.0.mlp.switch_mlp.up_proj", numExperts: numExperts, weight: tensor)
        let store = try ExpertStore(files: [url], layouts: [layout], capacity: ByteCount(Int64(gpuSlots * oneExpertBytes)))
        if ramSlots > 0 {
            store.configureRAMTier(ByteCount(Int64(ramSlots * oneExpertBytes)))
        }
        return (dir, store, slices, url)
    }

    static func saveTinyDFlash2Sidecar(target: GigaChat4Model, in dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let draftDir = dir.appending(component: "dflash_draft")
        try FileManager.default.createDirectory(at: draftDir, withIntermediateDirectories: true)
        let dflashCfg: [String: Any] = [
            "target_layer_ids": [1, 3],
            "block_size": 4,
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
            "final_logit_softcapping": 30.0,
        ]
        var draftJSON = try JSONSerialization.jsonObject(with: Data(GigaChat4Model.tinyFixtureConfig.utf8)) as! [String: Any]
        draftJSON["num_hidden_layers"] = 1
        draftJSON["dflash_config"] = dflashCfg
        let draftData = try JSONSerialization.data(withJSONObject: draftJSON)
        try draftData.write(to: draftDir.appending(component: "config.json"))
        let cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: draftData)
        let draftModel = GigaChat4DFlash2DraftModel(
            draftConfig: cfg,
            dflash: cfg.dflashConfig!,
            targetHiddenSize: target.configuration.hiddenSize
        )
        var arrays: [String: MLXArray] = [:]
        for (k, v) in draftModel.parameters().flattened() {
            arrays[k.replacingOccurrences(of: ".self_attn.g_proj.", with: ".self_attn.gate_proj.")] = v
        }
        eval(Array(arrays.values))
        try MLX.save(arrays: arrays, url: draftDir.appending(component: "model.safetensors"))
    }
}

@Suite("Multi-layer lookahead, Two-Tier RAM warm slab, and GigaChat4 DFlash2 sidecar (#1378)")
struct MultiLayerPrefetchTwoTierDFlashTests {
    @Test("CLI, YAML compose, ServeConfigFile, and Steering validate prefetch_depth in 1...4 and ram_tier_gb")
    func cliAndComposeParity() throws {
        let baseYAML = """
            version: 1
            name: dflash-1378
            models:
              chat:
                source: mlx-community/Qwen3-4B-4bit
            pipeline:
              answer: chat
            experimental:
              expert_streaming: true
              expert_ram_tier_gb: 6.5
              expert_prefetch_depth: 3
            """
        let spec = try ComposeFile.parse(baseYAML, file: "desk.yaml")
        #expect(spec.experimental.expertRamTierGB == 6.5)
        #expect(spec.experimental.expertPrefetchDepth == 3)

        let cmd = try ServeCommand.parse(spec.serveArguments)
        #expect(cmd.expertStreaming.ramTierGB == 6.5)
        #expect(cmd.expertStreaming.prefetchDepth == 3)
        let streaming = try #require(cmd.expertStreaming.setting)
        #expect(streaming.ramTierBytes == ByteCount(Int64(6.5 * 1_073_741_824)))
        #expect(streaming.routingSteering.prefetchDepth == 3)

        let tokens = try ServeConfigFile.tokens(
            yaml: "version: 1\ndefaults:\n  serve:\n    expert_streaming:\n      enabled: true\n      ram_tier_gb: 6.5\n      prefetch_depth: 3\n",
            file: "serve.yaml",
            cli: []
        )
        #expect(tokens.contains("--expert-ram-tier-gb=6.5"))
        #expect(tokens.contains("--expert-prefetch-depth=3"))

        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["-m", "x", "--experimental-expert-streaming", "--expert-prefetch-depth", "0"])
        }
        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["-m", "x", "--experimental-expert-streaming", "--expert-prefetch-depth", "5"])
        }
        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["-m", "x", "--experimental-expert-streaming", "--expert-ram-tier-gb", "0"])
        }
    }

    @Test("ExpertStore Two-Tier GPU+RAM warm slab demotes evicted experts to RAM and promotes back with zero extra disk bytes")
    func twoTierRAMWarmSlabPromotesWithZeroDiskIO() throws {
        let fixture = try MultiLayerPrefetchFixtures.writeSafetensorsExpertStore()
        defer { try? FileManager.default.removeItem(at: fixture.dir) }
        let store = fixture.store
        let perExpert = store.layouts[0].expertBytes

        let s01 = store.slots(module: 0, [0, 1])
        #expect(s01 != nil)
        #expect(store.stats.misses == 2)
        #expect(store.stats.ramHits == 0)
        #expect(store.stats.bytesRead == perExpert * 2)

        _ = store.slots(module: 0, [2, 3])
        #expect(store.stats.misses == 4)
        #expect(store.stats.ramDemotions == 2)
        #expect(store.stats.bytesRead == perExpert * 4)

        let bytesBeforeHit = store.stats.bytesRead
        let promotedSlots = try #require(store.slots(module: 0, [0, 1]))
        #expect(store.stats.ramHits == 2)
        #expect(store.stats.ramPromotions == 2)
        #expect(store.stats.bytesRead == bytesBeforeHit)

        let slotIndices = MLXArray(promotedSlots.map(Int32.init))
        let weightOpt = store.modules[0].arrays?.weight
        #expect(weightOpt != nil)
        guard let weight = weightOpt else { return }
        let gpuBank = weight[slotIndices].asType(.float32)
        let ref0 = fixture.reference[0].asType(.float32)
        let ref1 = fixture.reference[1].asType(.float32)
        eval(gpuBank, ref0, ref1)
        let diff0 = abs(gpuBank[0] - ref0).max().item(Float.self)
        let diff1 = abs(gpuBank[1] - ref1).max().item(Float.self)
        #expect(diff0 == 0 && diff1 == 0)
    }

    @Test("Multi-layer lookahead returns 1...depth groups and LayerRouter avoids zero-centered division explosion")
    func multiLayerLookaheadAndGigaChat4NormInversion() throws {
        let target = try TinyModel.make(.gigachat4) as! GigaChat4Model
        let dir = FileManager.default.temporaryDirectory.appending(component: "lookahead-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layouts = (1 ... 3).map { layer in
            ExpertLayout(
                path: "model.layers.\(layer).mlp.switch_mlp.up_proj",
                numExperts: 8,
                weight: ExpertTensor(file: 0, offset: 0, expertBytes: 128, shape: [8, 8], dtype: .bfloat16)
            )
        }
        let dummy = dir.appending(component: "dummy.safetensors")
        try Data(repeating: 0, count: 4096).write(to: dummy)
        let store = try ExpertStore(files: [dummy], layouts: layouts, capacity: ByteCount(8 * 128 * 4))
        store.attachRouters(in: target)

        let hidden = MLXArray.ones([target.configuration.hiddenSize], dtype: .float32)
        store.routingSteering.prefetchDepth = 1
        let d1 = store.lookaheadPredictions(from: store.groups[0], x: hidden, topK: 2)
        #expect(d1.map(\.group) == [1])

        store.routingSteering.prefetchDepth = 3
        let d3 = store.lookaheadPredictions(from: store.groups[0], x: hidden, topK: 2)
        #expect(d3.map(\.group) == [1, 2])

        let nearZeroWeight = MLXArray([Float(0.0), Float(0.5), Float(-0.5), Float(1e-7)])
        let inverted = LayerRouter.unnormForLookahead(MLXArray.ones([1, 4]), weight: nearZeroWeight)
        eval(inverted)
        let invertedValues = inverted.asArray(Float.self)
        let allFinite = invertedValues.allSatisfy(\.isFinite)
        #expect(allFinite)
    }

    @Test("TinyModel GigaChat4 loads dflash_draft/ sidecar via MTPSidecar and matches greedy decode tokens exactly (#228)")
    func gigachat4DFlash2SidecarGreedyParity() throws {
        let model = try TinyModel.make(.gigachat4) as! GigaChat4Model
        let dir = FileManager.default.temporaryDirectory.appending(component: "g4-dflash2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try MultiLayerPrefetchFixtures.saveTinyDFlash2Sidecar(target: model, in: dir)

        let loaded = try #require(try MTPSidecar.loadWithSource(directory: dir, target: model))
        #expect(model.dflashTargetLayerIds == [1, 3])
        let prompt = [1, 7, 13, 29]
        let maxTokens = 8

        let cacheSolo = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt.map(Int32.init))[.newAxis], cache: cacheSolo)[0, -1].asType(.float32)
        eval(logits)
        var soloTokens: [Int] = []
        for step in 0 ..< maxTokens {
            let next = Int(argMax(logits, axis: -1).item(Int32.self))
            soloTokens.append(next)
            if step == maxTokens - 1 { break }
            logits = model(MLXArray([Int32(next)])[.newAxis], cache: cacheSolo)[0, -1].asType(.float32)
            eval(logits)
        }

        let params = GenerateParameters(maxTokens: maxTokens, temperature: 0)
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            mainModel: model,
            drafter: loaded.drafter,
            parameters: params,
            blockSize: 4
        )
        var speculativeTokens: [Int] = []
        while let tok = iterator.next() { speculativeTokens.append(tok) }
        #expect(speculativeTokens == soloTokens)
    }
}
