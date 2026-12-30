import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Live CALE cartridge verification and transaction boundaries", .serialized)
struct W50LiveCartridgeSafetyTests {
    @Test
    func verifiedFileSelectsOnlyItsOwnLayout() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "layout").resolvingSymlinksInPath()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        _ = try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: root, from: model, pleMode: "v2")
        let layout = try CaleNativeLoader.inspectLayout(at: root)
        let first = try #require(layout.weightFileURLs.first)
        let sub = root.appending(component: "separate")
        try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: false)
        let other = sub.appending(component: first.lastPathComponent)
        try FileManager.default.copyItem(at: first, to: other)
        let unrelated = try CaleNativeLoader.cartridgeLayout(for: other, under: root)
        #expect(unrelated == nil)
        #expect(throws: BasaltError.self) {
            _ = try CaleNativeLoader.cartridgeLayout(for: first, under: root)
        }
    }

    @Test
    func expertSwapPreservesResidentPLEAndRouter() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "ple-swap")
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        _ = try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: root, from: model, pleMode: "v2")
        let layout = try CaleNativeLoader.inspectLayout(at: root)
        let empty = CaleLoadedPayload(layout: layout, bucketedLayers: [:])
        #expect(throws: BasaltError.self) { _ = try model.applyCalePayload(empty, scope: .cartridge) }
        #expect(model.attachedCaleLayerIndices.isEmpty)
        model.train(false)
        let resident = try #require(model.model.layers[1].ple)
        let previous = try #require(model.model.layers[1].mlp as? Qwen4ExpSparseMoeBlock)
        let payload = try CaleNativeLoader.loadBucketedLayers(from: root, layout: layout, scope: .cartridge)
        defer { payload.close() }
        #expect(payload.pleRowStore == nil)
        #expect(payload.backboneWeights.isEmpty)
        let outcome = try model.applyCalePayload(payload, scope: .cartridge)
        #expect(outcome.attachedLayerIndices == [0, 1, 2, 3])
        #expect(outcome.pleAttachedLayerIndices.isEmpty && outcome.pleDetachedLayerIndices.isEmpty)
        #expect(model.model.layers[1].ple === resident)
        #expect(!model.model.layers[1].mlp.training)
        _ = try model.applyCalePayload(payload, scope: .cartridge)
        #expect(!model.model.layers[1].mlp.training)
        let restored = Qwen4ExpSparseMoeBlock(model.configuration)
        let children = try restored.caleRouterChildren(from: model.model.layers[1].mlp)
        restored.update(modules: children)
        model.invalidateCompiledTraces()
        #expect(restored.gate === previous.gate)
        #expect(restored.sharedExpert === previous.sharedExpert)
        #expect(restored.sharedExpertGate === previous.sharedExpertGate)
    }

    @Test
    func staleCommitAndConcurrentApplyLeavePendingRollbackIntact() async throws {
        let root = try W49CaleFixture.makeTempDir(tag: "rollback")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen3Small, promptCacheBytes: 64 * 1024 * 1024)
        let tensors = try await engine.tensors(matching: "down_proj.weight")
        let target = try #require(tensors.first)
        let path = root.appending(component: "draft.safetensors")
        let values = Array(repeating: Float(0.0625), count: target.shape.reduce(1, *))
        let file = try CaleSafetensorsIO.writeAtomic([target.name: CaleTensorBuffer(shape: target.shape, values: values)], to: path)
        let entry = CaleCartridgeEntry(
            alias: "test", kind: .specialist, relativePath: path.lastPathComponent, sha256: file.sha256, sizeBytes: file.sizeBytes
        )
        let before = await engine.activeCaleCartridgeState()
        let first = try await engine.applyCaleCartridge(entry: entry, fileURL: path, checkpointRoot: root)
        await engine.commitCaleCartridgeSwap(token: first.rollbackToken &+ 1, fence: "stale")
        let pending = await engine.activeCaleCartridgeState()
        #expect(pending.fence == before.fence)
        await #expect(throws: BasaltError.self) {
            _ = try await engine.applyCaleCartridge(entry: entry, fileURL: path, checkpointRoot: root)
        }
        await engine.rollbackCaleCartridgeSwap(token: first.rollbackToken)
        let restored = await engine.activeCaleCartridgeState()
        #expect(restored.alias == before.alias && restored.fence == before.fence)
        let next = try await engine.applyCaleCartridge(entry: entry, fileURL: path, checkpointRoot: root)
        await engine.commitCaleCartridgeSwap(token: next.rollbackToken, fence: "current")
        await engine.commitCaleCartridgeSwap(token: first.rollbackToken, fence: "stale")
        let committed = await engine.activeCaleCartridgeState()
        #expect(committed.fence == "current" && committed.alias == "test")
    }
}
