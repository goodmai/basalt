import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Wave 40 MACaQ-VQ v2 Universal Converter, CLI, REST & ConvertModelSheet Parity (#1802, #546)", .serialized)
struct W40MACaQV2UniversalParityTests {
    private static let v2AliasPairs: [(layout: MACaQVQLayout, alias: String)] = [
        (.singleU8, "u8"),
        (.residual2x8, "r2"),
        (.dim2U8, "d2"),
        (.sign4U8, "s8"),
        (.sign4U9, "s9"),
    ]

    @Test("QuantizationTarget parses canonical specs, aliases, colon forms, single_u16 legacy mapping, BPW, and rejects invalid v2 inputs (#1802, #546)")
    func parseAndRoundTripV2LayoutsAndAliases() throws {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        for (layout, alias) in Self.v2AliasPairs {
            let expectedDefault = QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: 64)
            #expect(try QuantizationTarget.parse("macaq-vq:\(layout.rawValue)") == expectedDefault)
            #expect(try QuantizationTarget.parse("macaq-vq:\(alias)") == expectedDefault)
            #expect(try QuantizationTarget.parse("macaq:vq:\(layout.rawValue)") == expectedDefault)
            #expect(try QuantizationTarget.parse("macaq:vq:\(alias)") == expectedDefault)
            #expect(try QuantizationTarget.parse("MACAQ-VQ:\(alias.uppercased()):64") == expectedDefault)
            #expect(QuantizationTarget.standardCatalogSpecs.contains("macaq-vq:\(layout.rawValue):64"))
            #expect(QuantizationTarget.supportedTargetSpecs.contains("macaq-vq:\(layout.rawValue):64"))
            for groupSize in [32, 64, 128] {
                let target = QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: groupSize)
                let canonical = "macaq-vq:\(layout.rawValue):\(groupSize)"
                #expect(target.specString == canonical)
                #expect(try QuantizationTarget.parse(canonical) == target)
                #expect(try QuantizationTarget.parse("macaq-vq:\(alias):\(groupSize)") == target)
                #expect(try QuantizationTarget.parse("macaq:vq:\(alias):\(groupSize)") == target)
                let json = try encoder.encode(target)
                #expect(try decoder.decode(QuantizationTarget.self, from: json) == target)
                let expectedBPW = layout.idealIndexBitsPerWeight + 16.0 / Double(groupSize) + 0.04
                #expect(abs(target.effectiveBitsPerWeight - expectedBPW) < 1e-9)
                #expect(abs(target.estimatedBPW - expectedBPW) < 1e-9)
                #expect(target.isMACaQ && target.isMACaQVQV2 && !target.isDense && !target.isLAMQ)
                #expect(!target.supportsPVTune && !target.supportsQAT && !target.supportsZeroDequant)
                #expect(target.displayName.contains(layout.rawValue))
                #expect(LibraryReducer.isRepoID("local/demo-\(target.suggestedTag)"))
            }
        }
        try Self.assertLegacyAndRejectionContracts()
    }

    private static func assertLegacyAndRejectionContracts() throws {
        #expect(try QuantizationTarget.parse("macaq-vq") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:65536:64") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:single_u16") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:single_u16:32") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 32))
        #expect(try QuantizationTarget.parse("macaq:vq:single_u16:128") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 128))
        let r2 = QuantizationTarget.macaqVectorCodebookV2(layout: .residual2x8, groupSize: 64)
        for supported in [QuantizationRecipe.rtn, .sinq, .asinq, .moeRW] {
            #expect(supported.supports(target: r2))
        }
        for unsupported in [QuantizationRecipe.loftq, .qpissa, .irQLoRA, .autoRound, .omniQuant, .spinQuant] {
            #expect(!unsupported.supports(target: r2))
        }
        #expect(throws: BasaltError.self) { _ = try QATGridSpec.from(target: r2) }
        for bad in [
            "macaq-vq:r2:48", "macaq-vq:residual_2x8:16", "macaq-vq:single_u16:48",
            "macaq-vq:s8:64:1", "macaq-vq:bogus:64", "macaq:vq:unknown", "macaq:vq:s9:96",
        ] {
            #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse(bad) }
        }
        #expect(throws: BasaltError.self) {
            try QuantizationTarget.macaqVectorCodebookV2(layout: .singleU16, groupSize: 64).validateMACaQV2()
        }
        #expect(throws: BasaltError.self) {
            try QuantizationTarget.macaqVectorCodebookV2(layout: .sign4U8, groupSize: 48).validateMACaQV2()
        }
    }

    @Test("CLI --to and --experimental-macaq accept all MACaQ-VQ v2 layouts and aliases and reject conflicting flags (#1802, #546)")
    func cliToAndExperimentalMACaQValidation() throws {
        for spec in [
            "macaq-vq:residual_2x8:64", "macaq-vq:r2:64", "macaq-vq:s8:64",
            "macaq-vq:s9:64", "macaq-vq:u8:64", "macaq-vq:d2:64",
            "macaq:vq:r2:32", "macaq:vq:s8",
        ] {
            _ = try ConvertSubcommand.parse(["src", "--out", "/tmp/vq-v2-out", "--to", spec])
        }
        for expSpec in [
            "vq:residual_2x8:64", "vq:r2:32", "macaq-vq:s8:64",
            "macaq:vq:s9:128", "vq:u8", "vq:d2", "vq:single_u16:64",
        ] {
            _ = try ConvertSubcommand.parse(["src", "--out", "/tmp/vq-v2-exp", "--experimental-macaq", expSpec])
        }
        for badArgs in [
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--pv-tune"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:s8:64", "--qat-refine"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--experimental-macaq-refine"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--quant-recipe", "loftq"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--quant-recipe", "autoround"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--text-only"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--macaq-block", "17"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:r2:64", "--macaq-alpha", "1.5"],
            ["src", "--out", "/tmp/x", "--experimental-macaq", "vq:r2:64", "--pv-tune"],
            ["src", "--out", "/tmp/x", "--experimental-macaq", "vq:r2:48"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ConvertSubcommand.parse(badArgs)
            }
        }
    }
}

extension W40MACaQV2UniversalParityTests {
    @Test("ConversionDraft and EN/RU Localizable.strings wire all MACaQ-VQ v2 layouts while preserving legacy v1 defaults (#1802, #546)")
    func conversionDraftAndL10nParity() throws {
        var legacyDraft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 2_000_000)
        legacyDraft.family = .macaqVectorCodebook
        #expect(legacyDraft.vqLayout == .singleU16)
        #expect(legacyDraft.resolvedTarget == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))

        for layout in MACaQVQLayout.v2Cases {
            var draft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 2_000_000)
            draft.family = .macaqVectorCodebook
            draft.vqLayout = layout
            draft.groupSize = 32
            draft.hadamardBlock = 32
            draft.refreshSuggestedOutputId()
            let clamped = draft.clampingBits()
            let expected = QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: 32)
            #expect(clamped.resolvedTarget == expected)
            #expect(LibraryReducer.isRepoID(clamped.outputId))
            let req = clamped.toRequest()
            #expect(req.target == expected && req.hadamardBlock == 32 && !req.pvTune && !req.qatRefine)
        }

        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        #expect(en["VQ Layout"]?.isEmpty == false && ru["VQ Layout"]?.isEmpty == false)
        for layout in MACaQVQLayout.allCases {
            #expect(en[layout.pickerTitle]?.isEmpty == false && ru[layout.pickerTitle]?.isEmpty == false)
            #expect(en[layout.summaryCaption]?.isEmpty == false && ru[layout.summaryCaption]?.isEmpty == false)
        }
    }

    @Test("REST /v1/models/convert/plan and POST /v1/models/convert validate and route MACaQ-VQ v2 targets (#1802, #546)")
    func restPlanAndConvertValidation() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            for (querySpec, canonical) in [
                ("macaq-vq:residual_2x8:64", "macaq-vq:residual_2x8:64"),
                ("macaq-vq:r2:64", "macaq-vq:residual_2x8:64"),
                ("macaq-vq:s8:64", "macaq-vq:sign4_u8:64"),
                ("macaq:vq:s9:64", "macaq-vq:sign4_u9:64"),
                ("macaq-vq:u8:32", "macaq-vq:single_u8:32"),
                ("macaq-vq:d2:128", "macaq-vq:dim2_u8:128"),
            ] {
                try await client.execute(
                    uri: "/v1/models/convert/plan?source=goodmai/demo-bf16&target=\(querySpec)",
                    method: .get
                ) { res in
                    #expect(res.status == .ok)
                    let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                    #expect(plan.target == canonical && !plan.supportsPVTune && !plan.supportsQAT)
                    #expect(plan.supportedTargets.contains("macaq-vq:residual_2x8:64"))
                    #expect(plan.supportedTargets.contains("macaq-vq:sign4_u8:64"))
                }
            }
            try await Self.assertRESTConvertPostMatrix(client: client)
        }
    }

    private static func assertRESTConvertPostMatrix(client: some TestClientProtocol) async throws {
        for rawTarget in ["macaq-vq:residual_2x8:64", "macaq-vq:s8:64"] {
            let body = #"{"source":"goodmai/demo-bf16","output_id":"local/demo-v2","target":"\#(rawTarget)","stream":false}"#
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: body)
            ) { res in
                #expect(res.status == .ok)
            }
        }
        let invalidPayloads = [
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:48","stream":false}"#,
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:64","qat_refine":true,"stream":false}"#,
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:64","macaq_refine":true,"stream":false}"#,
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:64","recipe":"loftq","stream":false}"#,
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:64","hadamard_block":17,"stream":false}"#,
            #"{"source":"goodmai/demo-bf16","output_id":"local/bad","target":"macaq-vq:r2:64","text_only":true,"stream":false}"#,
        ]
        for payload in invalidPayloads {
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: payload)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }
}

extension W40MACaQV2UniversalParityTests {
    private static func manifestConfig(
        modules: [String: [String: Any]],
        topLayout: String? = nil
    ) -> [String: Any] {
        var body: [String: Any] = ["version": 1, "alpha": 0.75, "modules": modules]
        if let topLayout { body["vq_layout"] = topLayout }
        return [MACaQNativeLoader.configKey: body]
    }

    @Test("MACaQConverterV2VQ manifest validator enforces exact v2 fields and fails closed on conflicts (#1802)")
    func manifestValidationRejectsConflictsAndMalformedFields() throws {
        let r2Module: [String: Any] = [
            "bits": 4, "group_size": 64, "mode": "affine", "hadamard_block": 64,
            "codebook_size": 256, "vq_layout": "residual_2x8", "vector_dim": 4, "num_codebooks": 2,
        ]
        try MACaQConverterV2VQ.validateManifestJSON(
            Self.manifestConfig(modules: ["l0": r2Module]),
            layout: .residual2x8, groupSize: 64, path: "cfg")

        let s8Module: [String: Any] = [
            "bits": 3, "group_size": 64, "mode": "affine", "hadamard_block": 64,
            "codebook_size": 256, "vq_layout": "sign4_u8", "vector_dim": 4, "num_codebooks": 1, "vq_sign_bits": 4,
        ]
        try MACaQConverterV2VQ.validateManifestJSON(
            Self.manifestConfig(modules: ["l0": s8Module]),
            layout: .sign4U8, groupSize: 64, path: "cfg")

        let badConfigs: [([String: Any], MACaQVQLayout)] = [
            (Self.manifestConfig(modules: ["l0": r2Module], topLayout: "sign4_u8"), .residual2x8),
            (Self.manifestConfig(modules: ["l0": r2Module.merging(["vq_sign_bits": 4]) { _, n in n }]), .residual2x8),
            (Self.manifestConfig(modules: ["l0": s8Module.filter { $0.key != "vq_sign_bits" }]), .sign4U8),
            (Self.manifestConfig(modules: ["l0": r2Module.merging(["num_codebooks": true]) { _, n in n }]), .residual2x8),
            (Self.manifestConfig(modules: ["l0": r2Module.merging(["vector_dim": 4.5]) { _, n in n }]), .residual2x8),
            (Self.manifestConfig(modules: [:]), .residual2x8),
        ]
        for (bad, layout) in badConfigs {
            #expect(throws: BasaltError.self) {
                try MACaQConverterV2VQ.validateManifestJSON(bad, layout: layout, groupSize: 64, path: "cfg")
            }
        }
    }

    @Test("UniversalModelConverter converts TinyModel(.qwen3) dense -> residual_2x8 -> sign4_u8 -> dense:bf16 with detect and native reload parity (#1802, #546)")
    func endToEndTinyQwen3ConvertDetectAndRoundTrip() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "w40-v2-e2e-\(UUID().uuidString)")
        let srcDir = rootDir.appending(component: "dense-src")
        let r2Dir = rootDir.appending(component: "macaq-vq-r2")
        let s8Dir = rootDir.appending(component: "macaq-vq-s8")
        let backDense = rootDir.appending(component: "dense-recovered")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.writeTinyQwen3Checkpoint(to: srcDir)

        let calText = String(repeating: "a b ab ", count: 160)
        var r2Req = ModelConversionRequest(
            source: srcDir.path, outputId: "local/tiny-r2",
            target: .macaqVectorCodebookV2(layout: .residual2x8, groupSize: 64), stream: false)
        r2Req.hadamardBlock = 64
        r2Req.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: r2Req, sourceURL: srcDir, outputURL: r2Dir) { _ in }
        try MACaQConverterV2VQ.validateEmittedManifest(at: r2Dir, layout: .residual2x8, groupSize: 64)
        let detR2 = try UniversalSourceReader.detect(at: r2Dir)
        #expect(detR2.format.contains("residual_2x8") && detR2.requiresCanonicalDecode)
        try await Self.assertV2ContainerReloadParity(at: r2Dir)
        let r2Report = await ModelInspector().inspect(modelIdOrPath: r2Dir.path)
        #expect(r2Report.intact && r2Report.detectedBitWidth == 4)

        var s8Req = ModelConversionRequest(
            source: r2Dir.path, outputId: "local/tiny-s8",
            target: .macaqVectorCodebookV2(layout: .sign4U8, groupSize: 64), stream: false)
        s8Req.hadamardBlock = 64
        s8Req.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: s8Req, sourceURL: r2Dir, outputURL: s8Dir) { _ in }
        try MACaQConverterV2VQ.validateEmittedManifest(at: s8Dir, layout: .sign4U8, groupSize: 64)
        let detS8 = try UniversalSourceReader.detect(at: s8Dir)
        #expect(detS8.format.contains("sign4_u8") && detS8.requiresCanonicalDecode)
        try await Self.assertV2ContainerReloadParity(at: s8Dir)
        let s8Report = await ModelInspector().inspect(modelIdOrPath: s8Dir.path)
        #expect(s8Report.intact && s8Report.detectedBitWidth == 3)

        let denseReq = ModelConversionRequest(
            source: s8Dir.path, outputId: "local/tiny-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: denseReq, sourceURL: s8Dir, outputURL: backDense) { _ in }
        let detDense = try UniversalSourceReader.detect(at: backDense)
        #expect(detDense.format == "dense:bf16" && !detDense.requiresCanonicalDecode)
    }

    @MainActor
    @Test("ConvertModelSheet renders MACaQ-VQ v2 layouts cleanly in Light, Dark, and Russian appearances (#1802, #546)")
    func convertModelSheetRendersV2Layouts() throws {
        var state = LibraryState()
        state.models = [LibraryModel(id: "Qwen/Qwen3-4B-BF16", sizeBytes: 8_000_000_000, isLoaded: false)]
        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        for layout in [MACaQVQLayout.residual2x8, .sign4U8] {
            var draft = ConversionDraft(sourceId: "Qwen/Qwen3-4B-BF16", sourceBytes: 8_000_000_000)
            draft.family = .macaqVectorCodebook
            draft.vqLayout = layout
            draft.refreshSuggestedOutputId()
            state.convertDraft = draft
            let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
            for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
                let bmp = try OffscreenSceneRenderer.render(
                    ConvertModelSheet(store: store),
                    spec: .init(id: .libraryMixed, width: 580, height: 670),
                    variant: variant)
                #expect(bmp.width == 1_160 && !bmp.png.isEmpty)
            }
        }
    }

    private static func writeTinyQwen3Checkpoint(to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: directory.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3.config.utf8)) as? [String: Any] ?? [:]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: directory.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    private static func assertV2ContainerReloadParity(at directory: URL) async throws {
        let loaded = try #require(try await MACaQNativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        let (relGap, sameArgMax, allFinite) = await loaded.perform { ctx -> (Float, Bool, Bool) in
            let prompt = MLXArray([Int32(1), 2, 3, 4], [1, 4])
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: false)
            let ref = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: true)
            let gpu = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            eval(ref, gpu)
            let maxGap = abs(gpu - ref).max().item(Float.self)
            let maxMag = max(Float(1.0), abs(ref).max().item(Float.self))
            let same = argMax(gpu, axis: -1).asArray(Int32.self) == argMax(ref, axis: -1).asArray(Int32.self)
            let finite = gpu.asArray(Float.self).allSatisfy(\.isFinite)
            return (maxGap / maxMag, same, finite)
        }
        #expect(allFinite && sameArgMax && relGap <= 5e-2, "v2 container kernel relGap=\(relGap)")
    }
}
