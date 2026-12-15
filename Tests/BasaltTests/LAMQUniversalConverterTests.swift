import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXNN
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("LookAtMyQuant Universal Converter, CLI, REST, Reducer & BasaltMac Parity (#1389, #546)", .serialized)
struct LAMQUniversalConverterTests {
    @Test("QuantizationTarget parses, validates, and round-trips all lamq:rtr2..4, lamq:ht2..3, and lamq:lm4..8 specs")
    func targetParsingAndRoundTrip() throws {
        let expected: [(String, QuantizationTarget, String)] = [
            ("lamq:rtr0p5", .lamqRowTrellis05, "LAMQ-RTR0P5"),
            ("lamq:rtr2", .lamqTrellis(bits: 2, variant: .rtr), "LAMQ-RTR2"),
            ("lamq:rtr3", .lamqTrellis(bits: 3, variant: .rtr), "LAMQ-RTR3"),
            ("lamq:rtr4", .lamqTrellis(bits: 4, variant: .rtr), "LAMQ-RTR4"),
            ("lamq:ht2", .lamqTrellis(bits: 2, variant: .ht), "LAMQ-HT2"),
            ("lamq:ht3", .lamqTrellis(bits: 3, variant: .ht), "LAMQ-HT3"),
            ("lamq:lm4", .lamqLloydMax(bits: 4), "LAMQ-LM4"),
            ("lamq:lm5", .lamqLloydMax(bits: 5), "LAMQ-LM5"),
            ("lamq:lm6", .lamqLloydMax(bits: 6), "LAMQ-LM6"),
            ("lamq:lm8", .lamqLloydMax(bits: 8), "LAMQ-LM8"),
        ]
        for (spec, target, tag) in expected {
            let parsed = try QuantizationTarget.parse(" \(spec.uppercased()) ")
            #expect(parsed == target)
            #expect(parsed.specString == spec)
            #expect(parsed.suggestedTag == tag)
            #expect(parsed.isLAMQ && !parsed.isDense && !parsed.supportsPVTune && !parsed.supportsQAT)
            #expect(QuantizationTarget.standardCatalogSpecs.contains(spec))
            if target == .lamqRowTrellis05 {
                #expect(abs(parsed.effectiveBitsPerWeight - 0.55) < 1e-6)
            }
            let encoded = try JSONEncoder().encode(parsed)
            let decoded = try JSONDecoder().decode(QuantizationTarget.self, from: encoded)
            #expect(decoded == target)
        }
        for bad in ["lamq", "lamq:rtr1", "lamq:rtr5", "lamq:ht1", "lamq:ht4", "lamq:lm2", "lamq:lm3", "lamq:lm7", "lamq:unknown"] {
            #expect(throws: BasaltError.self) {
                _ = try QuantizationTarget.parse(bad)
            }
        }
    }

    @Test("LAMQConversionOptions and ModelConversionRequest decode accuracyFirst and reject invalid combinations")
    func requestContractsAndValidation() throws {
        let json = """
        {
          "source": "org/model",
          "output_id": "local/model-lamq",
          "target": "lamq:rtr3",
          "quant_plan": "accuracyFirst",
          "embed_buckets": true,
          "flash_split_hot_fraction": 0.25,
          "stream": false
        }
        """
        let req = try JSONDecoder().decode(ModelConversionRequest.self, from: Data(json.utf8))
        #expect(req.target == .lamqTrellis(bits: 3, variant: .rtr))
        #expect(req.quantPlan == .accuracyFirst)
        #expect(req.embedBuckets)
        #expect(req.flashSplitHotFraction == 0.25)
        try req.validateLAMQ()

        let rtr05JSON = """
        {
          "source": "org/model",
          "output_id": "local/model-rtr0p5",
          "target": "lamq:rtr0p5",
          "stream": false
        }
        """
        let rtr05Req = try JSONDecoder().decode(ModelConversionRequest.self, from: Data(rtr05JSON.utf8))
        #expect(rtr05Req.target == .lamqRowTrellis05)
        try rtr05Req.validateLAMQ()

        var badTarget = ModelConversionRequest(source: "org/m", outputId: "local/m", target: .affine(bits: 4, groupSize: 64))
        badTarget.quantPlan = .knapsack
        #expect(throws: BasaltError.self) { try badTarget.validateLAMQ() }

        var badSplit = ModelConversionRequest(source: "org/m", outputId: "local/m", target: .lamqLloydMax(bits: 6))
        badSplit.flashSplitHotFraction = 1.5
        #expect(throws: BasaltError.self) { try badSplit.validateLAMQ() }
        badSplit.flashSplitHotFraction = 0.0
        #expect(throws: BasaltError.self) { try badSplit.validateLAMQ() }
    }

    @Test("CLI ConvertSubcommand parses and validates --to lamq:* with --quant-plan, --embed-buckets, and --flash-split")
    func cliValidation() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "lamq-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let cmd = try ConvertSubcommand.parse([
            root.path, "--to", "lamq:rtr3", "--quant-plan", "knapsack",
            "--embed-buckets", "--flash-split", "0.25", "--out", root.appending(component: "out").path,
        ])
        #expect(cmd.lamq.quantPlan == .knapsack)
        #expect(cmd.lamq.embedBuckets)
        #expect(cmd.lamq.flashSplit == 0.25)

        let rtr05Cmd = try ConvertSubcommand.parse([
            root.path, "--to", "lamq:rtr0p5", "--out", root.appending(component: "out-rtr05").path,
        ])
        #expect(rtr05Cmd.to == "lamq:rtr0p5")

        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([root.path, "--to", "affine:4:64", "--quant-plan", "knapsack", "--out", root.path])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([root.path, "--to", "lamq:ht2", "--flash-split", "1.2", "--out", root.path])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([root.path, "--quantize", "affine:4:64", "--embed-buckets", "--out", root.path])
        }
    }

    @Test("REST /v1/models/convert/plan and /v1/models/convert validate LAMQ targets and reject invalid options")
    func restConvertValidation() async throws {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=lamq:rtr3&quant_plan=knapsack&embed_buckets=true&flash_split_hot_fraction=0.25",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.target == "lamq:rtr3" && plan.supportedTargets.contains("lamq:lm6"))
            }

            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=affine:4:64&quant_plan=knapsack",
                method: .get
            ) { res in
                #expect(res.status == .badRequest)
            }

            var req = ModelConversionRequest(
                source: "org/model", outputId: "local/model-lamq",
                target: .lamqLloydMax(bits: 6), stream: true)
            req.quantPlan = .accuracyFirst
            req.embedBuckets = true
            req.flashSplitHotFraction = 0.3
            let okBody = try JSONEncoder().encode(req)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)
            ) { res in
                #expect(res.status == .ok)
                #expect(String(buffer: res.body).contains("event: done"))
            }

            var badReq = ModelConversionRequest(
                source: "org/model", outputId: "local/model-bad",
                target: .mxfp4, stream: false)
            badReq.embedBuckets = true
            let badBody = try JSONEncoder().encode(badReq)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: badBody)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    @Test("REST /v1/models/convert/plan and /v1/models/convert validate lamq:rtr0p5 JSON decode")
    func restConvertRTR05Validation() async throws {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=lamq:rtr0p5",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.target == "lamq:rtr0p5" && plan.supportedTargets.contains("lamq:rtr0p5"))
            }

            let rtr05Body = Data("""
            {"source":"org/model","output_id":"local/model-rtr0p5","target":"lamq:rtr0p5","stream":false}
            """.utf8)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: rtr05Body)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(ModelConversionResult.self, from: Data(res.body.readableBytesView))
                #expect(decoded.outputId == "local/model-rtr0p5")
            }
        }
    }

    @Test("LAMQCodebooks bit-packing round-trips all bit-widths 2, 3, 4, 5, 6, 8 exactly")
    func bitPackRoundTrip() {
        for bits in [2, 3, 4, 5, 6, 8] {
            let maxCode = 1 << bits
            let vals = (0 ..< 64).map { UInt8(($0 * 7 + 3) % maxCode) }
            let raw = MLXArray(vals, [2, 32])
            let packed = LAMQCodebooks.packBits(raw, bits: bits)
            #expect(packed.shape == [2, 4, bits])
            let unpacked = LAMQCodebooks.unpackBits(packed, bits: bits, width: 32)
            eval(unpacked)
            #expect(unpacked.shape == [2, 32])
            #expect(unpacked.asArray(Int32.self) == vals.map(Int32.init))
        }
    }
}

@Suite("LookAtMyQuant Synthetic End-to-End & BasaltMac UI Tests (#1389, #546)", .serialized)
struct LAMQUniversalConverterE2ETests {
    @Test("End-to-end synthetic BF16 -> lamq:rtr3 (knapsack + embed-buckets + flash-split) -> BF16 roundtrip")
    func endToEndTrellisRoundTrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "lamq-e2e-rtr-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let lamqDir = root.appending(component: "lamq-rtr3")
        let backDir = root.appending(component: "back-bf16")
        try makeTinyQwen3Directory(at: srcDir)
        defer { try? FileManager.default.removeItem(at: root) }

        let origWeights = try loadArrays(url: srcDir.appending(component: "model.safetensors"))
        var req1 = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-lamq-rtr3", target: .lamqTrellis(bits: 3, variant: .rtr), stream: false)
        req1.quantPlan = .knapsack
        req1.embedBuckets = true
        req1.flashSplitHotFraction = 0.25
        let res1 = try await UniversalModelConverter.convertToDirectory(request: req1, sourceURL: srcDir, outputURL: lamqDir) { _ in }
        #expect(res1.shards >= 1 && res1.bytesAfter > 0 && res1.bytesAfter < res1.bytesBefore)

        let detLAMQ = try UniversalSourceReader.detect(at: lamqDir)
        #expect(detLAMQ.format == "lamq:rtr3" && detLAMQ.requiresCanonicalDecode)

        let manifestData = try Data(contentsOf: lamqDir.appending(component: "lamq.json"))
        let manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: manifestData)
        #expect(manifest.target == "lamq:rtr3" && manifest.quantPlan == "knapsack" && manifest.embedBuckets)
        #expect(manifest.splitFile == "split.json")
        #expect(!(manifest.embeddingBuckets ?? [:]).isEmpty)
        #expect(!manifest.layers.isEmpty)

        let splitData = try Data(contentsOf: lamqDir.appending(component: "split.json"))
        let split = try JSONDecoder().decode(LAMQSplitManifest.self, from: splitData)
        #expect(split.hotFraction == 0.25 && !split.hotTensors.isEmpty && !split.coldTensors.isEmpty)

        let req2 = ModelConversionRequest(source: lamqDir.path, outputId: "local/tiny-bf16", target: .denseBF16, stream: false)
        let res2 = try await UniversalModelConverter.convertToDirectory(request: req2, sourceURL: lamqDir, outputURL: backDir) { _ in }
        #expect(res2.shards >= 1 && res2.bytesAfter > 0)
        let detDense = try UniversalSourceReader.detect(at: backDir)
        #expect(detDense.format == "dense:bf16" && !detDense.requiresCanonicalDecode)
        #expect(!FileManager.default.fileExists(atPath: backDir.appending(component: "lamq.json").path))
        #expect(!FileManager.default.fileExists(atPath: backDir.appending(component: "split.json").path))

        let backWeights = try loadArrays(url: backDir.appending(component: "model.safetensors"))
        #expect(Set(backWeights.keys) == Set(origWeights.keys))
        var totalRelErr = 0.0
        for (key, orig) in origWeights {
            let rec = try #require(backWeights[key])
            #expect(rec.shape == orig.shape && rec.dtype == .bfloat16)
            let relErr = relativeL2Error(original: orig, reconstructed: rec)
            #expect(relErr.isFinite && relErr < 0.40, "\(key) shape=\(orig.shape) relErr=\(relErr)")
            totalRelErr += relErr
        }
        #expect(totalRelErr / Double(max(1, origWeights.count)) < 0.28)

        let badDir = root.appending(component: "bad-lamq")
        try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: badDir.appending(component: "config.json"))
        try Data("{not-valid".utf8).write(to: badDir.appending(component: "lamq.json"))
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.detect(at: badDir)
        }
    }

    @Test("End-to-end synthetic BF16 -> lamq:lm6 -> affine:4:64 and BF16 -> lamq:ht2 -> BF16 any-to-any conversion")
    func endToEndLloydMaxAndHashTrellis() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "lamq-e2e-lm-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let lmDir = root.appending(component: "lamq-lm6")
        let affineDir = root.appending(component: "affine-4-64")
        let htDir = root.appending(component: "lamq-ht2")
        let htBackDir = root.appending(component: "ht-bf16")
        try makeTinyQwen3Directory(at: srcDir)
        defer { try? FileManager.default.removeItem(at: root) }

        let reqLM = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-lm6", target: .lamqLloydMax(bits: 6), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqLM, sourceURL: srcDir, outputURL: lmDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: lmDir).format == "lamq:lm6")

        let reqAffine = ModelConversionRequest(source: lmDir.path, outputId: "local/tiny-affine", target: .affine(bits: 4, groupSize: 64), stream: false)
        let affineRes = try await UniversalModelConverter.convertToDirectory(request: reqAffine, sourceURL: lmDir, outputURL: affineDir) { _ in }
        #expect(affineRes.shards >= 1 && affineRes.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: affineDir).format == "affine:4:64")

        var reqHT = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-ht2", target: .lamqTrellis(bits: 2, variant: .ht), stream: false)
        reqHT.quantPlan = .accuracyFirst
        _ = try await UniversalModelConverter.convertToDirectory(request: reqHT, sourceURL: srcDir, outputURL: htDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: htDir).format == "lamq:ht2")

        let reqHTBack = ModelConversionRequest(source: htDir.path, outputId: "local/tiny-ht-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqHTBack, sourceURL: htDir, outputURL: htBackDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: htBackDir).format == "dense:bf16")
    }

    @Test("End-to-end synthetic BF16 -> lamq:rtr0p5 -> BF16 roundtrip")
    func endToEndRTR05RoundTrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "lamq-e2e-rtr05-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let rtr05Dir = root.appending(component: "lamq-rtr0p5")
        let backDir = root.appending(component: "back-bf16")
        try makeTinyQwen3Directory(at: srcDir)
        defer { try? FileManager.default.removeItem(at: root) }

        let origWeights = try loadArrays(url: srcDir.appending(component: "model.safetensors"))
        let req = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-rtr05", target: .lamqRowTrellis05, stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: rtr05Dir) { _ in }
        #expect(res.shards >= 1 && res.bytesAfter > 0 && res.bytesAfter < res.bytesBefore)

        let det = try UniversalSourceReader.detect(at: rtr05Dir)
        #expect(det.format == "lamq:rtr0p5" && det.requiresCanonicalDecode && det.effectiveBPW < 1.0)

        let manifestData = try Data(contentsOf: rtr05Dir.appending(component: "lamq.json"))
        let manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: manifestData)
        #expect(manifest.target == "lamq:rtr0p5" && manifest.method == "rtr0p5" && manifest.bits == 0)
        #expect(!manifest.layers.isEmpty)

        let backReq = ModelConversionRequest(source: rtr05Dir.path, outputId: "local/tiny-rtr05-bf16", target: .denseBF16, stream: false)
        let backRes = try await UniversalModelConverter.convertToDirectory(request: backReq, sourceURL: rtr05Dir, outputURL: backDir) { _ in }
        #expect(backRes.shards >= 1 && backRes.bytesAfter > 0)

        let backWeights = try loadArrays(url: backDir.appending(component: "model.safetensors"))
        #expect(Set(backWeights.keys) == Set(origWeights.keys))
        for (key, orig) in origWeights {
            let rec = try #require(backWeights[key])
            #expect(rec.shape == orig.shape && rec.dtype == .bfloat16)
            let relErr = relativeL2Error(original: orig, reconstructed: rec)
            #expect(relErr.isFinite && relErr < 0.90, "\(key) shape=\(orig.shape) relErr=\(relErr)")
        }
    }

    @Test("ModelConvertReducer clamps LAMQ variant bits and populates request LAMQ fields")
    func reducerAndDraftState() {
        var state = LibraryState()
        let model = LibraryModel(id: "Qwen/Qwen3-4B-BF16", sizeBytes: 8_000_000_000, isLoaded: false)
        _ = LibraryReducer.reduce(&state, .openConvert(model))
        var draft = state.convertDraft!

        draft.family = .lamqTrellis
        draft.lamqTrellisVariant = .rtr
        draft.bits = 4
        draft.lamqQuantPlan = .knapsack
        draft.lamqEmbedBuckets = true
        draft.lamqFlashSplit = true
        draft.lamqFlashSplitHotFraction = 0.35
        draft.refreshSuggestedOutputId()
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(draft))
        #expect(state.convertDraft?.resolvedTarget == .lamqTrellis(bits: 4, variant: .rtr))
        #expect(state.convertDraft?.outputId.contains("LAMQ-RTR4") == true)

        var htDraft = state.convertDraft!
        htDraft.lamqTrellisVariant = .ht
        htDraft.refreshSuggestedOutputId()
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(htDraft))
        #expect(state.convertDraft?.bits == 3)
        #expect(state.convertDraft?.resolvedTarget == .lamqTrellis(bits: 3, variant: .ht))

        let req = state.convertDraft!.toRequest()
        #expect(req.quantPlan == .knapsack && req.embedBuckets && req.flashSplitHotFraction == 0.35)

        var rtr05Draft = state.convertDraft!
        rtr05Draft.lamqTrellisVariant = .rtr0p5
        rtr05Draft.refreshSuggestedOutputId()
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(rtr05Draft))
        #expect(state.convertDraft?.bits == 0)
        #expect(state.convertDraft?.resolvedTarget == .lamqRowTrellis05)
        #expect(state.convertDraft?.outputId.contains("LAMQ-RTR0P5") == true)

        var restoredRTR = state.convertDraft!
        restoredRTR.lamqTrellisVariant = .rtr
        restoredRTR.refreshSuggestedOutputId()
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(restoredRTR))
        #expect(state.convertDraft?.bits == 4)
        #expect(state.convertDraft?.resolvedTarget == .lamqTrellis(bits: 4, variant: .rtr))

        var lmDraft = state.convertDraft!
        lmDraft.family = .lamqLloydMax
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(lmDraft))
        #expect(state.convertDraft?.bits == 4)
        #expect(state.convertDraft?.resolvedTarget == .lamqLloydMax(bits: 4))
    }

    @MainActor
    @Test("ConvertModelSheet renders LAMQ Trellis and Lloyd-Max panels cleanly in Light, Dark, and Russian")
    func renderLAMQSheet() throws {
        var state = LibraryState()
        state.models = [LibraryModel(id: "Qwen/Qwen3-4B-BF16", sizeBytes: 8_000_000_000, isLoaded: false)]
        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        for family in [ConversionTargetFamily.lamqTrellis, .lamqLloydMax] {
            var draft = ConversionDraft(sourceId: "Qwen/Qwen3-4B-BF16", sourceBytes: 8_000_000_000)
            draft.family = family
            if family == .lamqTrellis {
                draft.lamqTrellisVariant = .rtr0p5
            }
            draft.lamqFlashSplit = true
            draft.lamqEmbedBuckets = true
            draft.lamqQuantPlan = .knapsack
            draft.refreshSuggestedOutputId()
            state.convertDraft = draft
            let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
            for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
                let bmp = try OffscreenSceneRenderer.render(
                    ConvertModelSheet(store: store), spec: .init(id: .libraryMixed, width: 580, height: 670), variant: variant)
                #expect(bmp.width == 1_160 && bmp.height == 1_340 && !bmp.png.isEmpty)
            }
        }
    }

    private func makeTinyQwen3Directory(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as! [String: Any]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
    }

    private func relativeL2Error(original: MLXArray, reconstructed: MLXArray) -> Double {
        let origF = original.asType(.float32)
        let recF = reconstructed.asType(.float32)
        let diffNorm = sqrt(sum(square(origF - recF)))
        let origNorm = sqrt(sum(square(origF)))
        eval(diffNorm, origNorm)
        let denom = Double(origNorm.item(Float.self))
        guard denom > 1e-8 else { return 0 }
        return Double(diffNorm.item(Float.self)) / denom
    }
}
