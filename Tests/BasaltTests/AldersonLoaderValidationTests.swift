import BasaltCore
import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Alderson loader strict coverage and session boundary validation (#1859)", .serialized)
struct AldersonLoaderValidationTests {
    @Test("Loader rejects duplicate raw keys across shards and canonical alias collisions")
    func rejectsDuplicateRawAndAliasCollision() throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-dup")
        defer { try? FileManager.default.removeItem(at: root) }

        let dupDir = root.appending(component: "dup-shards")
        try writeDenseDir(model: model, to: dupDir)
        let dupExtra: [String: MLXArray] = ["encoder.max_mix": model.encoder.maxMix]
        try MLX.save(arrays: dupExtra, url: dupDir.appending(component: "extra.safetensors"))
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: dupDir) }

        let aliasDir = root.appending(component: "alias-collision")
        try writeDenseDir(model: model, to: aliasDir, extra: ["core.log_tau_base": model.core.logTauBase])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: aliasDir) }

        let seqAliasDir = root.appending(component: "seq-alias-collision")
        try writeDenseDir(model: model, to: seqAliasDir, extra: ["core.fuse.0.weight": model.core.fuse.fc1.weight])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: seqAliasDir) }
    }

    @Test("Loader rejects unknown tensors and missing/wrong-shaped dense weights while permitting derived RoPE buffers")
    func denseCoverageShapesAndDerivedBuffers() throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-dense")
        defer { try? FileManager.default.removeItem(at: root) }

        let derivedDir = root.appending(component: "derived-ok")
        try writeDenseDir(
            model: model,
            to: derivedDir,
            extra: ["encoder.cos_cache": MLXArray.zeros([16, model.configuration.headDim / 2], dtype: .float32)])
        let loaded = try AldersonLoader.loadModel(from: derivedDir)
        #expect(loaded.configuration.hiddenSize == model.configuration.hiddenSize)

        let unknownDir = root.appending(component: "unknown-key")
        try writeDenseDir(model: model, to: unknownDir, extra: ["encoder.bogus_tensor": MLXArray.zeros([1], dtype: .float32)])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: unknownDir) }

        let missingDir = root.appending(component: "missing-key")
        try writeDenseDir(model: model, to: missingDir, omitting: ["core.stage_head.weight"])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: missingDir) }

        let shapeDir = root.appending(component: "bad-shape")
        try writeDenseDir(
            model: model,
            to: shapeDir,
            overrides: ["core.stage_head.bias": MLXArray.zeros([4], dtype: .float32)])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: shapeDir) }
    }

    @Test("Quantized loader rejects missing untouched weight, missing packed MACaQ weight, and shape mismatch")
    func quantizedStrictCoverageAndShapes() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-quant-strict")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "source")
        let qDir = root.appending(component: "macaq-4bit")
        try writeDenseDir(model: model, to: srcDir)

        let req = ModelConversionRequest(
            source: srcDir.path,
            outputId: "test/alderson-strict-q4",
            target: .macaqAffine(bits: 4, groupSize: 64))
        _ = try await UniversalModelConverter.convertToDirectory(
            request: req, sourceURL: srcDir, outputURL: qDir) { _ in }

        let missingUntouched = root.appending(component: "q-missing-untouched")
        try copyMutatedQuantDir(from: qDir, to: missingUntouched, omitting: ["core.stage_head.weight"])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: missingUntouched) }

        let missingPacked = root.appending(component: "q-missing-packed")
        try copyMutatedQuantDir(from: qDir, to: missingPacked, omitting: ["encoder.l0_Wo.pre_scale"])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: missingPacked) }

        let missingEmb = root.appending(component: "q-missing-emb-scales")
        try copyMutatedQuantDir(from: qDir, to: missingEmb, omitting: ["encoder.emb.scales"])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: missingEmb) }

        let badPackedShape = root.appending(component: "q-bad-shape")
        try copyMutatedQuantDir(
            from: qDir,
            to: badPackedShape,
            overrides: ["encoder.l0_Wo.pre_scale": MLXArray.ones([4], dtype: .float16)])
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: badPackedShape) }
    }

    @Test("AldersonSessionActor rejects out-of-range tokens and invalid metadata without mutating entity state")
    func sessionRejectsInvalidTokensAndMetadataBeforeMutation() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let session = AldersonSessionActor(model: model)
        let vocab = model.configuration.vocabSize

        let validMeta = AldersonEventMetadata(entityId: "actor-ok", surface: "http_waf", timestamp: 10.0, httpStatus: 200, assetCriticality: 0.5)
        let ok = try await session.scoreTokens([1, 2, 3], textForContext: "GET /ok", meta: validMeta)
        #expect(ok.baseLogit.isFinite)
        #expect(await session.activeEntityCount() == 1)

        for badTokens: [Int32] in [[-1], [Int32(vocab)], [1, Int32(vocab + 10)]] {
            await #expect(throws: BasaltError.self) {
                _ = try await session.scoreTokens(
                    badTokens, textForContext: "GET /bad-tok",
                    meta: AldersonEventMetadata(entityId: "bad-tok-entity", timestamp: 20.0))
            }
        }

        let badMetas: [AldersonEventMetadata] = [
            AldersonEventMetadata(entityId: "   ", timestamp: 20.0),
            AldersonEventMetadata(entityId: "bad-surf", surface: "not_a_surface", timestamp: 20.0),
            AldersonEventMetadata(entityId: "bad-ts-nan", timestamp: .nan),
            AldersonEventMetadata(entityId: "bad-ts-neg", timestamp: -1.0),
            AldersonEventMetadata(entityId: "bad-http", timestamp: 20.0, httpStatus: 99),
            AldersonEventMetadata(entityId: "bad-crit-nan", timestamp: 20.0, assetCriticality: .nan),
            AldersonEventMetadata(entityId: "bad-crit-hi", timestamp: 20.0, assetCriticality: 1.5),
        ]
        for badMeta in badMetas {
            await #expect(throws: BasaltError.self) {
                _ = try await session.scoreTokens([1, 2, 3], textForContext: "GET /bad-meta", meta: badMeta)
            }
        }
        await #expect(throws: BasaltError.self) {
            _ = try await session.scoreTokens(
                [1, 2, 3], textForContext: "GET /huge-dt",
                meta: AldersonEventMetadata(entityId: "actor-ok", timestamp: 1e40))
        }
        #expect(await session.activeEntityCount() == 1)
    }

    @Test("AldersonSessionActor rejects non-finite stage logits without storing entity state")
    func sessionRejectsNonFiniteStageLogitsBeforeMutation() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        var nanBias = Array(repeating: Float(0), count: model.configuration.numStages)
        nanBias[0] = .nan
        try model.core.stageHead.update(
            parameters: ModuleParameters.unflattened(["bias": MLXArray(nanBias)]),
            verify: .noUnusedKeys)
        let session = AldersonSessionActor(model: model)
        do {
            _ = try await session.scoreTokens(
                [1, 2, 3], textForContext: "GET /nan-stage",
                meta: AldersonEventMetadata(entityId: "nan-actor", timestamp: 10.0))
            Issue.record("expected nonFiniteLogits error")
        } catch BasaltError.nonFiniteLogits {}
        #expect(await session.activeEntityCount() == 0)
    }
}

private extension AldersonLoaderValidationTests {
    func makeTempRoot(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    func writeDenseDir(
        model: AldersonModel,
        to directory: URL,
        omitting: Set<String> = [],
        extra: [String: MLXArray] = [:],
        overrides: [String: MLXArray] = [:]
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        for (key, arr) in model.parameters().flattened() {
            if omitting.contains(key) { continue }
            let saveKey = key == "core.log_tau_base" ? "core.onnx::Add_578" : key
            arrays[saveKey] = overrides[key] ?? arr
        }
        for (k, v) in extra { arrays[k] = v }
        try MLX.save(arrays: arrays, url: directory.appending(component: "model.safetensors"))
        try JSONEncoder().encode(model.configuration).write(to: directory.appending(component: "config.json"))
    }

    func copyMutatedQuantDir(
        from source: URL,
        to destination: URL,
        omitting: Set<String> = [],
        overrides: [String: MLXArray] = [:]
    ) throws {
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        let fm = FileManager.default
        let items = try fm.contentsOfDirectory(atPath: source.path)
        var merged: [String: MLXArray] = [:]
        for name in items {
            let src = source.appending(component: name)
            if name.hasSuffix(".safetensors") {
                for (k, v) in try MLX.loadArrays(url: src) { merged[k] = v }
            } else {
                try fm.copyItem(at: src, to: destination.appending(component: name))
            }
        }
        for key in omitting { merged.removeValue(forKey: key) }
        for (k, v) in overrides { merged[k] = v }
        try MLX.save(arrays: merged, url: destination.appending(component: "model.safetensors"))
    }
}
