import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltInference

private struct OverflowingAldersonTokenizer: MLXLMCommon.Tokenizer, Sendable {
    let tokenIds: [Int]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { tokenIds }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1] }
}

private struct ValidStubAldersonTokenizerLoader: TokenizerLoader, Sendable {
    let tokenIds: [Int]

    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        OverflowingAldersonTokenizer(tokenIds: tokenIds)
    }
}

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

extension AldersonLoaderValidationTests {
    @Test("AldersonSessionActor and CLI reject non-finite prefilter scores and overflowing Int token IDs without mutation")
    func rejectsNonFinitePrefilterAndOverflowingTokenIds() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let hugeFinite = Float.greatestFiniteMagnitude
        let overflowingPrefilter = try AldersonStage1PrefilterCore(
            dim: 4,
            bias: -hugeFinite,
            safeThreshold: 0.0,
            weights: Array(repeating: hugeFinite, count: 4)
        )
        #expect(!overflowingPrefilter.score("GET /overflow-alpf-score HTTP/1.1").isFinite)
        let sessionWithPF = AldersonSessionActor(model: model, prefilter: overflowingPrefilter)
        for allowBypass in [false, true] {
            do {
                _ = try await sessionWithPF.scoreTokens(
                    [1, 2, 3],
                    textForContext: "GET /overflow-alpf-score HTTP/1.1",
                    meta: AldersonEventMetadata(entityId: "pf-overflow", timestamp: 10.0),
                    allowPrefilterBypass: allowBypass
                )
                Issue.record("expected nonFiniteLogits error for non-finite prefilter score")
            } catch BasaltError.nonFiniteLogits {}
        }
        #expect(await sessionWithPF.activeEntityCount() == 0)

        let event = AldersonValidatedEvent(
            text: "GET /overflow-alpf-score HTTP/1.1",
            meta: AldersonEventMetadata(entityId: "pf-cli", timestamp: 10.0)
        )
        do {
            _ = try GuardrailCommand.Prefilter.runPrefilter(prefilter: overflowingPrefilter, events: [event])
            Issue.record("expected nonFiniteLogits error in CLI prefilter")
        } catch BasaltError.nonFiniteLogits {}

        let overflowModel = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let overflowSession = AldersonSessionActor(
            model: overflowModel,
            tokenizer: OverflowingAldersonTokenizer(tokenIds: [Int.max])
        )
        await #expect(throws: BasaltError.self) {
            _ = try await overflowSession.scoreText(
                "GET /overflow-token",
                meta: AldersonEventMetadata(entityId: "tok-overflow", timestamp: 10.0)
            )
        }
        #expect(await overflowSession.activeEntityCount() == 0)
    }

    @Test("Alderson loader permits local nested onnx/ sidecars")
    func permitsLocalNestedOnnxSidecars() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-nested-onnx")
        defer { try? FileManager.default.removeItem(at: root) }
        let nestedDir = root.appending(component: "nested-onnx")
        try writeDenseDir(model: model, to: nestedDir)
        let onnxDir = nestedDir.appending(component: "onnx")
        try FileManager.default.createDirectory(at: onnxDir, withIntermediateDirectories: true)
        try Data(#"{"schema_version":"alderson.v3","version":"3.0.0"}"#.utf8)
            .write(to: onnxDir.appending(component: "manifest.json"))
        try Data("{}".utf8).write(to: onnxDir.appending(component: "tokenizer.json"))
        try makeALPFData(dim: 16).write(to: onnxDir.appending(component: "stage1_prefilter.bin"))
        let nestedSession = try await AldersonSessionActor.load(
            from: nestedDir,
            tokenizerLoader: ValidStubAldersonTokenizerLoader(tokenIds: [1, 2, 3]),
            requireTokenizer: true
        )
        let nestedScore = try await nestedSession.scoreText("GET /nested-ok HTTP/1.1")
        #expect(nestedScore.baseLogit.isFinite)
    }

    @Test("Alderson loader, CLI prefilter, and MACaQ converter permit pinned extensionless HF Hub blobs")
    func permitsPinnedExtensionlessHubBlobs() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-hub-blobs")
        defer { try? FileManager.default.removeItem(at: root) }
        let snapDir = try writePinnedHubSnapshotFixture(model: model, under: root)
        let hubSession = try await AldersonSessionActor.load(
            from: snapDir,
            tokenizerLoader: ValidStubAldersonTokenizerLoader(tokenIds: [1, 2, 3]),
            requireTokenizer: true
        )
        let hubScore = try await hubSession.scoreText("GET /hub-blob-ok HTTP/1.1")
        #expect(hubScore.baseLogit.isFinite)
        let hubPF = try GuardrailCommand.Prefilter.loadPrefilter(modelSpec: snapDir.path, safeThresholdOverride: nil)
        #expect(hubPF.dim == 16)

        let outDir = root.appending(component: "converted-from-hub")
        _ = try await AldersonMACaQConverter.convertDirectory(
            source: snapDir,
            output: outDir,
            targetMode: .affine(bits: 4, groupSize: 64)
        )
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "stage1_prefilter.bin").path))
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "manifest.json").path))
    }
}

extension AldersonLoaderValidationTests {
    @Test("Alderson loader, CLI prefilter, and MACaQ converter reject external symlink escapes")
    func rejectsExternalSymlinkEscapesAcrossAllArtifacts() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-containment-reject")
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default
        let outside = try writeOutsideFixture(model: model, under: root)

        let badCfg = root.appending(component: "bad-cfg")
        try writeDenseDir(model: model, to: badCfg)
        try fm.removeItem(at: badCfg.appending(component: "config.json"))
        try fm.createSymbolicLink(at: badCfg.appending(component: "config.json"), withDestinationURL: outside.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { _ = try AldersonConfiguration.load(from: badCfg) }
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: badCfg) }

        let badShard = root.appending(component: "bad-shard")
        try writeDenseDir(model: model, to: badShard)
        try fm.removeItem(at: badShard.appending(component: "model.safetensors"))
        try fm.createSymbolicLink(at: badShard.appending(component: "model.safetensors"), withDestinationURL: outside.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.loadModel(from: badShard) }

        let badManifest = root.appending(component: "bad-manifest")
        try fm.createDirectory(at: badManifest, withIntermediateDirectories: true)
        try fm.createSymbolicLink(at: badManifest.appending(component: "manifest.json"), withDestinationURL: outside.appending(component: "manifest.json"))
        #expect(!AldersonConfiguration.isUpstreamDirectory(badManifest))
        #expect(throws: BasaltError.self) { _ = try AldersonConfiguration.load(from: badManifest) }

        let badOnnxDir = root.appending(component: "bad-onnx-symlink")
        try writeDenseDir(model: model, to: badOnnxDir)
        try fm.createSymbolicLink(at: badOnnxDir.appending(component: "onnx"), withDestinationURL: outside)
        await #expect(throws: BasaltError.self) { _ = try await AldersonSessionActor.load(from: badOnnxDir) }
    }

    @Test("Alderson prefilter and MACaQ converter reject escaping prefilter and tokenizer_config symlinks")
    func rejectsEscapingPrefilterAndTokenizerConfigSymlinks() async throws {
        let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
        let root = makeTempRoot("alderson-sidecar-reject")
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default
        let outside = try writeOutsideFixture(model: model, under: root)

        let badPF = root.appending(component: "bad-pf")
        try writeDenseDir(model: model, to: badPF)
        try fm.createSymbolicLink(at: badPF.appending(component: "stage1_prefilter.bin"), withDestinationURL: outside.appending(component: "stage1_prefilter.bin"))
        await #expect(throws: BasaltError.self) { _ = try await AldersonSessionActor.load(from: badPF) }
        #expect(throws: BasaltError.self) {
            _ = try GuardrailCommand.Prefilter.loadPrefilter(modelSpec: badPF.path, safeThresholdOverride: nil)
        }
        await #expect(throws: (any Error).self) {
            _ = try await AldersonMACaQConverter.convertDirectory(
                source: badPF,
                output: root.appending(component: "out-bad-pf"),
                targetMode: .affine(bits: 4, groupSize: 64)
            )
        }

        let badTokCfg = root.appending(component: "bad-tok-cfg")
        try writeDenseDir(model: model, to: badTokCfg)
        try Data("{}".utf8).write(to: badTokCfg.appending(component: "tokenizer.json"))
        try fm.createSymbolicLink(at: badTokCfg.appending(component: "tokenizer_config.json"), withDestinationURL: outside.appending(component: "tokenizer_config.json"))
        #expect(throws: BasaltError.self) { _ = try AldersonLoader.verifiedTokenizerDirectory(in: badTokCfg) }
        await #expect(throws: (any Error).self) {
            _ = try await AldersonMACaQConverter.convertDirectory(
                source: badTokCfg,
                output: root.appending(component: "out-bad-tok-cfg"),
                targetMode: .affine(bits: 4, groupSize: 64)
            )
        }
    }
}

private extension AldersonLoaderValidationTests {
    func makeTempRoot(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    func writeOutsideFixture(model: AldersonModel, under root: URL) throws -> URL {
        let outside = root.appending(component: "outside")
        try writeDenseDir(model: model, to: outside)
        let minimalTokenizerJSON = """
        {"version":"1.0","model":{"type":"BPE","vocab":{"[UNK]":0,"a":1,"b":2,"ab":3},"merges":["a b"],"unk_token":"[UNK]"}}
        """
        let minimalTokenizerCfg = """
        {"tokenizer_class":"PreTrainedTokenizer","unk_token":"[UNK]","model_max_length":256}
        """
        try Data(minimalTokenizerJSON.utf8).write(to: outside.appending(component: "tokenizer.json"))
        try Data(minimalTokenizerCfg.utf8).write(to: outside.appending(component: "tokenizer_config.json"))
        try Data(#"{"schema_version":"alderson.v3","version":"3.0.0"}"#.utf8)
            .write(to: outside.appending(component: "manifest.json"))
        try makeALPFData(dim: 16).write(to: outside.appending(component: "stage1_prefilter.bin"))
        return outside
    }

    func writePinnedHubSnapshotFixture(model: AldersonModel, under root: URL) throws -> URL {
        let fm = FileManager.default
        let repoRoot = root.appending(path: "models--test--alderson")
        let blobsDir = repoRoot.appending(component: "blobs")
        let snapDir = repoRoot.appending(path: "snapshots/rev1")
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)
        let seedDir = try writeOutsideFixture(model: model, under: root)
        let hubFiles: [(name: String, oid: String)] = [
            ("config.json", String(repeating: "a", count: 64)),
            ("model.safetensors", String(repeating: "b", count: 64)),
            ("tokenizer.json", String(repeating: "c", count: 64)),
            ("tokenizer_config.json", String(repeating: "d", count: 64)),
            ("manifest.json", String(repeating: "e", count: 64)),
            ("stage1_prefilter.bin", String(repeating: "f", count: 64)),
        ]
        for entry in hubFiles {
            let blobURL = blobsDir.appending(component: entry.oid)
            try fm.copyItem(at: seedDir.appending(component: entry.name), to: blobURL)
            try fm.createSymbolicLink(
                atPath: snapDir.appending(component: entry.name).path,
                withDestinationPath: "../../blobs/\(entry.oid)"
            )
        }
        return snapDir
    }

    func makeALPFData(dim: Int, bias: Float = -2.0, threshold: Float = -1.65) -> Data {
        var data = Data("ALPF".utf8)
        var d = UInt32(dim).littleEndian
        var b = bias.bitPattern.littleEndian
        var t = threshold.bitPattern.littleEndian
        data.append(Data(bytes: &d, count: 4))
        data.append(Data(bytes: &b, count: 4))
        data.append(Data(bytes: &t, count: 4))
        for _ in 0 ..< dim {
            var bits = Float16(0.0).bitPattern.littleEndian
            data.append(Data(bytes: &bits, count: 2))
        }
        return data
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
