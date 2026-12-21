import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum FWEMTestFixture {
    static func makeAdapterDirectory(
        for model: any LanguageModel,
        hiddenSize: Int = 64,
        expansion: Int = 2,
        gateBias: Float = 2.0,
        includeLoRA: Bool = true
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fwem-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let modelCfg = FWEMModelConfig(
            lm: "tiny-qwen35",
            expansion: expansion,
            writer: FWEMWriterDimensions(
                embHidden: hiddenSize,
                headHidden: hiddenSize * 2,
                headLayers: 2,
                layerHeads: 4,
                layerHidden: hiddenSize * 2
            ),
            reads: FWEMReadLimits(maxReads: 2, answerReads: 4),
            lora: includeLoRA ? FWEMLoRASpec(rank: 4, alpha: 8, targets: ["in_proj_a", "q_proj"]) : .disabled
        )
        let checkpoint = FWEMCheckpointConfig(format: FWEMCheckpointConfig.supportedFormat, step: 400, model: modelCfg)
        let configData = try JSONEncoder().encode(checkpoint)
        try configData.write(to: dir.appendingPathComponent("config.json"))

        let geometry = try checkpoint.validated(hiddenSize: hiddenSize)
        var tensors: [String: MLXArray] = [:]
        withRandomState(MLXRandom.RandomState(seed: 42)) {
            let writer = FWEMWriterModule(config: modelCfg, geometry: geometry)
            let reader = FWEMReaderModule(hiddenSize: hiddenSize)
            for (k, v) in writer.parameters().flattened() {
                let mapped = checkpointWriterKey(k)
                tensors[mapped] = v.asType(.float32) * MLXArray(Float(0.05))
            }
            for (k, v) in reader.parameters().flattened() {
                tensors["reader.\(k)"] = v.asType(.float32) * MLXArray(Float(0.05))
            }
            tensors["reader.gate.bias"] = MLXArray([gateBias], [1]).asType(.float32)

            if includeLoRA {
                for (path, module) in model.namedModules() {
                    guard let linear = module as? Linear,
                          path.hasSuffix(".in_proj_a") || path.hasSuffix(".q_proj") else { continue }
                    let (outDim, inDim) = linear.shape
                    let slashPath = path.replacingOccurrences(of: ".", with: "/")
                    tensors["lora.\(slashPath)/lora_A/default/weight"] = MLXRandom.normal([4, inDim], scale: 0.02).asType(.float32)
                    tensors["lora.\(slashPath)/lora_B/default/weight"] = MLXRandom.normal([outDim, 4], scale: 0.02).asType(.float32)
                }
            }
        }
        try save(arrays: tensors, url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    private static func checkpointWriterKey(_ key: String) -> String {
        if key.hasPrefix("emb0.") { return "writer.emb.0." + key.dropFirst("emb0.".count) }
        if key.hasPrefix("emb2.") { return "writer.emb.2." + key.dropFirst("emb2.".count) }
        if key.hasPrefix("head0.") { return "writer.head.0." + key.dropFirst("head0.".count) }
        if key.hasPrefix("head2.") { return "writer.head.2." + key.dropFirst("head2.".count) }
        return "writer." + key
    }
}

@Suite("FWEM Real TinyModel Qwen35 Integration and Isolation", .serialized)
struct FWEMIntegrationTests {
    @Test("Loads fwem-safetensors-v1 onto TinyModel Qwen35, evicts chunks, reads memory, matches FWEMTokenIterator, and detaches cleanly")
    func tinyQwen35FullLifecycleAndIteratorParity() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, gateBias: 3.0)
        defer { try? FileManager.default.removeItem(at: dir) }

        let options = FWEMRuntimeOptions(
            adapterPath: dir.path,
            activeWindow: 8,
            evictChunkSize: 4,
            gateThreshold: 0.0,
            statePrecision: .bfloat16
        )
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: options)
        #expect(FWEMRuntime.attached(to: model) === runtime)
        #expect(runtime.loraApplied)
        #expect(runtime.tokenEmbeddingRMS > 0)

        let prompt = Array(1 ... 14)
        let gen = try runtime.prepareAndGenerate(
            on: model,
            promptTokens: prompt,
            namespace: "session-main",
            maxNewTokens: 4,
            allowStore: true
        )
        #expect(gen.memoryWrites == 2)
        #expect(gen.evictedTokens == 6)
        #expect(gen.memoryReads >= 2)
        #expect(gen.tokenIDs.count == 4)

        runtime.sessionStore.reset(namespace: "session-main")
        var iterator = try FWEMTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model,
            runtime: runtime,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0.0),
            requestContext: FWEMRequestContext(namespace: "session-main", allowStore: true)
        )
        var iterTokens: [Int] = []
        while let tok = iterator.next() {
            iterTokens.append(tok)
        }
        #expect(iterTokens == gen.tokenIDs)

        let snap = runtime.telemetrySnapshot()
        #expect(snap.activeSessions == 1)
        #expect(snap.allWeightsFinite)
        #expect(snap.maxWeightFrobeniusNorm > 0)

        runtime.detach(from: model)
        #expect(FWEMRuntime.attached(to: model) == nil)
    }

    @Test("Quantized 4-bit TinyModel Qwen35 supports FWEM attach, LoRA, write, and read without touching packed weights directly")
    func quantizedQwen35AttachWriteRead() throws {
        let model = try TinyModel.make(.qwen35)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, gateBias: 3.0)
        defer { try? FileManager.default.removeItem(at: dir) }

        let options = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 6, evictChunkSize: 4)
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: options)
        defer { runtime.detach(from: model) }
        #expect(runtime.tokenEmbeddingRMS > 0 && runtime.tokenEmbeddingRMS.isFinite)
        #expect(runtime.loraApplied)

        let result = try runtime.prepareAndGenerate(
            on: model,
            promptTokens: Array(2 ... 13),
            namespace: "quant-session",
            maxNewTokens: 3,
            allowStore: true
        )
        #expect(result.memoryWrites == 2)
        #expect(result.memoryReads >= 1)
        #expect(result.tokenIDs.count == 3)
        #expect(runtime.telemetrySnapshot().allWeightsFinite)
    }

    @Test("Cross-session isolation keeps tenant A and tenant B fast weights disjoint and honors allowStore false")
    func crossSessionIsolationAndNoStorePolicy() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, gateBias: -5.0, includeLoRA: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        let options = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 4, evictChunkSize: 4, statePrecision: .float32)
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: options)
        defer { runtime.detach(from: model) }

        try runtime.writeChunk(on: model, tokenIds: [11, 12, 13, 14], namespace: "tenant-alpha", allowStore: false)
        #expect(runtime.sessionStore.activeSessionCount == 0)

        try runtime.writeChunk(on: model, tokenIds: [11, 12, 13, 14], namespace: "tenant-alpha", allowStore: true)
        try runtime.writeChunk(on: model, tokenIds: [91, 92, 93, 94], namespace: "tenant-beta", allowStore: true)
        #expect(runtime.sessionStore.activeSessionCount == 2)

        let stateAlpha = runtime.sessionStore.readState(for: "tenant-alpha", allowStore: true)
        let stateBeta = runtime.sessionStore.readState(for: "tenant-beta", allowStore: true)
        let diffAB = max(abs(stateAlpha.w1 - stateBeta.w1))
        eval(diffAB)
        #expect(diffAB.item(Float.self) > 1e-6)

        let noStoreState = runtime.sessionStore.readState(for: "tenant-alpha", allowStore: false)
        let w2Norm = sum(abs(noStoreState.w2))
        eval(w2Norm)
        #expect(w2Norm.item(Float.self) == 0.0)
    }

    @Test("Memory snapshot round-trip preserves weights and loader rejects symlinks or corrupt safetensors")
    func snapshotPersistenceAndSecurityGuards() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, includeLoRA: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        let options = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 4, evictChunkSize: 4, statePrecision: .float32)
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: options)
        defer { runtime.detach(from: model) }
        try runtime.writeChunk(on: model, tokenIds: [5, 6, 7, 8], namespace: "snap", allowStore: true)
        let original = runtime.sessionStore.readState(for: "snap", allowStore: true)

        let snapURL = dir.appendingPathComponent("session.fwem.safetensors")
        try FWEMLoader.saveMemoryState(original, to: snapURL)
        let restored = try FWEMLoader.loadMemoryState(from: snapURL, geometry: runtime.geometry, precision: .float32)
        let maxDiff = max(abs(original.w1 - restored.w1)) + max(abs(original.w2 - restored.w2))
        eval(maxDiff)
        #expect(maxDiff.item(Float.self) == 0.0)
        #expect(restored.writeCount == original.writeCount)
        #expect(restored.evictedTokens == original.evictedTokens)

        let symlinkDir = FileManager.default.temporaryDirectory.appendingPathComponent("fwem-sym-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: symlinkDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: symlinkDir) }
        try FileManager.default.createSymbolicLink(
            at: symlinkDir.appendingPathComponent("config.json"),
            withDestinationURL: dir.appendingPathComponent("config.json")
        )
        try FileManager.default.copyItem(
            at: dir.appendingPathComponent("model.safetensors"),
            to: symlinkDir.appendingPathComponent("model.safetensors")
        )
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.inspectDirectory(at: symlinkDir) }

        let corruptDir = FileManager.default.temporaryDirectory.appendingPathComponent("fwem-bad-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: corruptDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: corruptDir) }
        try FileManager.default.copyItem(
            at: dir.appendingPathComponent("config.json"),
            to: corruptDir.appendingPathComponent("config.json")
        )
        try Data([0xFF, 0x00, 0x01, 0x02]).write(to: corruptDir.appendingPathComponent("model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.inspectDirectory(at: corruptDir) }
    }

    @Test(
        "Real FWEM-Qwen3.5-4B-v1 adapter inspection and load when BASALT_E2E_FWEM_ADAPTER_PATH is configured",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_E2E"] == "1" && ProcessInfo.processInfo.environment["BASALT_E2E_FWEM_ADAPTER_PATH"] != nil)
    )
    func realCheckpointInspectionGate() throws {
        let adapterPath = try #require(ProcessInfo.processInfo.environment["BASALT_E2E_FWEM_ADAPTER_PATH"])
        let inspection = try FWEMLoader.inspectDirectory(at: URL(fileURLWithPath: adapterPath))
        #expect(inspection.config.format == FWEMCheckpointConfig.supportedFormat)
        #expect(inspection.tensorCount >= 26)
        let geom = try inspection.config.validated(hiddenSize: 2560)
        #expect(geom.neuronCount == 10240)
    }
}
