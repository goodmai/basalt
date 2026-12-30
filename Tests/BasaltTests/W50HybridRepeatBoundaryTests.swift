import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum W50QuantCase: String, Sendable, CaseIterable {
    case affine3G32
    case affine4G32
    case affine4G64
    case affine8G32
    case mxfp4
    case nvfp4
    case macaq
    case nf4
    case gguf

    var expectedQuantization: HybridRepeatBoundaryQuantization {
        switch self {
        case .affine3G32, .affine4G32, .affine4G64, .affine8G32: .affine
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .macaq: .macaq
        case .nf4: .nf4
        case .gguf: .gguf
        }
    }

    func replace(_ linear: Linear) -> Module {
        switch self {
        case .affine3G32:
            QuantizedLinear(linear, groupSize: 32, bits: 3, mode: .affine)
        case .affine4G32:
            QuantizedLinear(linear, groupSize: 32, bits: 4, mode: .affine)
        case .affine4G64:
            QuantizedLinear(linear, groupSize: 64, bits: 4, mode: .affine)
        case .affine8G32:
            QuantizedLinear(linear, groupSize: 32, bits: 8, mode: .affine)
        case .mxfp4:
            QuantizedLinear(
                weight: linear.weight.asType(.bfloat16),
                bias: linear.bias?.asType(.bfloat16),
                groupSize: 32,
                bits: 4,
                mode: .mxfp4
            )
        case .nvfp4:
            QuantizedLinear(
                weight: linear.weight.asType(.bfloat16),
                bias: linear.bias?.asType(.bfloat16),
                groupSize: 16,
                bits: 4,
                mode: .nvfp4
            )
        case .macaq:
            MACaQQuantizedLinear(
                replacing: linear,
                spec: MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
            )
        case .nf4:
            NF4Linear(dense: linear.weight, bias: linear.bias, groupSize: 32)
        case .gguf:
            GGUFLinear(type: .q4_0, outputs: linear.shape.0, inputs: linear.shape.1, bias: linear.bias)
        }
    }
}

struct W50FamilyExpectation: Sendable, CustomTestStringConvertible {
    let fixture: TinyModel.Family
    let family: HybridRepeatBoundaryFamily

    var testDescription: String { "\(fixture.rawValue) (\(family.rawValue))" }
}

private struct W50StreamedSwitchSpec: Sendable {
    let quantization: (groupSize: Int, bits: Int, mode: QuantizationMode)?
    let macaq: MACaQExpertLayout?
    let useMACaQClass: Bool
    let expectedPreserves: Bool
    let expectedQuantization: HybridRepeatBoundaryQuantization?
}

@Suite("Same-cache-config repeat-boundary template preservation policy across quantized hybrid and recurrent families (#1848)", .serialized)
struct W50HybridRepeatBoundaryTests {
    private static let qwen4GatePath = "model.layers.0.mlp.shared_expert.gate_proj"
    private static let qwen4SwitchPath = "model.layers.0.mlp.switch_mlp.gate_proj"
    private static let qwen4VLGatePath = "model.language_model.layers.0.mlp.shared_expert.gate_proj"

    private static let hybridAndRecurrentFamilies: [W50FamilyExpectation] = [
        W50FamilyExpectation(fixture: .prism, family: .qwen35),
        W50FamilyExpectation(fixture: .qwen35, family: .qwen35),
        W50FamilyExpectation(fixture: .qwen3Next, family: .qwen3Next),
        W50FamilyExpectation(fixture: .gdn2, family: .gatedDeltaNet),
        W50FamilyExpectation(fixture: .gatedDeltaNet, family: .gatedDeltaNet),
        W50FamilyExpectation(fixture: .nemotronH, family: .nemotron),
        W50FamilyExpectation(fixture: .sigmoidMoe, family: .nemotron),
        W50FamilyExpectation(fixture: .gigachat4, family: .gigachat4),
        W50FamilyExpectation(fixture: .aliceAI, family: .aliceAI),
        W50FamilyExpectation(fixture: .bailingHybrid, family: .bailingHybrid),
        W50FamilyExpectation(fixture: .lfm2, family: .lfm),
        W50FamilyExpectation(fixture: .lfm2Moe, family: .lfm),
        W50FamilyExpectation(fixture: .lfm3, family: .lfm),
        W50FamilyExpectation(fixture: .rwkv7, family: .rwkv7),
        W50FamilyExpectation(fixture: .mamba3Siso, family: .mamba3),
        W50FamilyExpectation(fixture: .xlstm, family: .xlstm),
    ]

    private static let nonRecurrentControls: [TinyModel.Family] = [
        .gemma4,
        .gemma3,
        .museGlimmerText,
        .museGlimmer,
        .qwen3,
        .qwen3Moe,
    ]

    @Test(
        "Qwen4ExpModel enables template-boundary preservation for same-cache-config repeats across affine bit widths, MXFP4, NVFP4, MACaQ, NF4, and GGUF backbone projections",
        arguments: W50QuantCase.allCases
    )
    func qwen4ExpQuantizationMatrix(quantCase: W50QuantCase) throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let baseline = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!baseline.preservesTemplateBoundary)
        #expect(baseline.reason == .unquantizedLanguageBackbone(family: .qwen4))
        #expect(!HybridRepeatBoundaryPolicy.preservesTemplateBoundary(model))

        let linear = try Self.findLinear(at: Self.qwen4GatePath, in: model)
        try FlintModel.applyLeafModuleUpdatesChecked([(Self.qwen4GatePath, quantCase.replace(linear))], in: model)
        eval(model)

        let classified = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(classified.preservesTemplateBoundary)
        #expect(HybridRepeatBoundaryPolicy.preservesTemplateBoundary(model))
        #expect(classified.family == .qwen4)
        #expect(classified.quantization == quantCase.expectedQuantization)
        #expect(classified.matchedPath == Self.qwen4GatePath)
        #expect(classified.telemetryLabel == "preserve_template_boundary:qwen4:\(quantCase.expectedQuantization.rawValue)")
    }

    @Test("Qwen4ExpModel enables template-boundary preservation for quantized and MACaQ streamed switches while excluding dense streamed switches, lm_head-only, and embed_tokens-only quantization")
    func qwen4ExpStreamedAndExcludedControls() throws {
        let headAndEmbedOnly = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Self.quantizeHeadAndEmbeddings(in: headAndEmbedOnly, headPath: "lm_head", embedPath: "model.embed_tokens")
        let headResult = HybridRepeatBoundaryPolicy.classification(for: headAndEmbedOnly)
        #expect(!headResult.preservesTemplateBoundary)
        #expect(headResult.reason == .unquantizedLanguageBackbone(family: .qwen4))

        let dir = FileManager.default.temporaryDirectory.appending(component: "w50-streamed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let backingURL = dir.appending(component: "experts.bin")
        try Data(repeating: 0, count: 4096).write(to: backingURL)

        let cases: [W50StreamedSwitchSpec] = [
            W50StreamedSwitchSpec(
                quantization: nil, macaq: nil, useMACaQClass: false,
                expectedPreserves: false, expectedQuantization: nil
            ),
            W50StreamedSwitchSpec(
                quantization: (groupSize: 32, bits: 4, mode: .affine), macaq: nil, useMACaQClass: false,
                expectedPreserves: true, expectedQuantization: .streamedQuantized
            ),
            W50StreamedSwitchSpec(
                quantization: (groupSize: 32, bits: 4, mode: .affine),
                macaq: MACaQExpertLayout(
                    hadamardBlock: 32, preScale: nil, levels: nil, codebook: nil, scalesDTypeIsBFloat16: true
                ),
                useMACaQClass: true,
                expectedPreserves: true,
                expectedQuantization: .macaq
            ),
        ]
        for spec in cases {
            try Self.verifyStreamedCase(backingURL: backingURL, spec: spec)
        }
    }
}

extension W50HybridRepeatBoundaryTests {
    @Test("Qwen4MoeVLModel excludes vision-merger, lm_head, and embed_tokens quantization while enabling template-boundary preservation for MACaQ and affine language-backbone projections")
    func qwen4MoeVLMergerHeadEmbedNegativeAndBackbonePositive() throws {
        let negativeControl = try Qwen4TestFixtures.makeMoeVL()
        #expect(!HybridRepeatBoundaryPolicy.preservesTemplateBoundary(negativeControl))

        let fc1 = try Self.findLinear(at: "model.visual.merger.linear_fc1", in: negativeControl)
        let fc2 = try Self.findLinear(at: "model.visual.merger.linear_fc2", in: negativeControl)
        let head = try Self.findLinear(at: "lm_head", in: negativeControl)
        let embed = try Self.findEmbedding(at: "model.language_model.embed_tokens", in: negativeControl)
        try FlintModel.applyLeafModuleUpdatesChecked([
            ("model.visual.merger.linear_fc1", W50QuantCase.affine4G32.replace(fc1)),
            ("model.visual.merger.linear_fc2", W50QuantCase.macaq.replace(fc2)),
            ("lm_head", W50QuantCase.affine4G32.replace(head)),
            ("model.language_model.embed_tokens", QuantizedEmbedding(embed, groupSize: 32, bits: 4, mode: .affine)),
        ], in: negativeControl)
        eval(negativeControl)

        let negativeResult = HybridRepeatBoundaryPolicy.classification(for: negativeControl)
        #expect(!negativeResult.preservesTemplateBoundary)
        #expect(negativeResult.reason == .unquantizedLanguageBackbone(family: .qwen4))

        for quantCase in [W50QuantCase.macaq, .affine4G32] {
            let model = try Qwen4TestFixtures.makeMoeVL()
            let gate = try Self.findLinear(at: Self.qwen4VLGatePath, in: model)
            try FlintModel.applyLeafModuleUpdatesChecked([(Self.qwen4VLGatePath, quantCase.replace(gate))], in: model)
            eval(model)

            let result = HybridRepeatBoundaryPolicy.classification(for: model)
            #expect(result.preservesTemplateBoundary)
            #expect(result.family == .qwen4)
            #expect(result.quantization == quantCase.expectedQuantization)
            #expect(result.matchedPath == Self.qwen4VLGatePath)
        }
    }

    @Test("MLXVLM.Qwen35 excludes vision_tower, lm_head, and embed_tokens quantization while enabling template-boundary preservation for quantized language-backbone projections")
    func qwen35VLMNegativeAndBackbonePositive() throws {
        let model = try TinyModel.makeQwen35VLMUntied()
        #expect(HybridRepeatBoundaryPolicy.classification(for: model).reason == .unquantizedLanguageBackbone(family: .qwen35))

        let visionTarget = try Self.firstLinear(in: model, matching: { path, linear in
            path.hasPrefix("vision_tower.") && linear.shape.1.isMultiple(of: 32)
        })
        let head = try Self.findLinear(at: "language_model.lm_head", in: model)
        let embed = try Self.findEmbedding(at: "language_model.model.embed_tokens", in: model)
        try FlintModel.applyLeafModuleUpdatesChecked([
            (visionTarget.path, W50QuantCase.affine4G32.replace(visionTarget.linear)),
            ("language_model.lm_head", W50QuantCase.affine4G32.replace(head)),
            ("language_model.model.embed_tokens", QuantizedEmbedding(embed, groupSize: 32, bits: 4, mode: .affine)),
        ], in: model)
        eval(model)

        let negativeResult = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!negativeResult.preservesTemplateBoundary)
        #expect(negativeResult.reason == .unquantizedLanguageBackbone(family: .qwen35))

        let backboneTarget = try Self.firstLinear(in: model, matching: { path, linear in
            path.hasPrefix("language_model.model.layers.") && linear.shape.1.isMultiple(of: 32)
        })
        try FlintModel.applyLeafModuleUpdatesChecked([
            (backboneTarget.path, W50QuantCase.affine4G32.replace(backboneTarget.linear)),
        ], in: model)
        eval(model)

        let positiveResult = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(positiveResult.preservesTemplateBoundary)
        #expect(positiveResult.family == .qwen35)
        #expect(positiveResult.quantization == .affine)
        #expect(positiveResult.matchedPath == backboneTarget.path)
    }
}

extension W50HybridRepeatBoundaryTests {
    @Test(
        "Hybrid and pure-recurrent language backbones enable template-boundary preservation when quantized while unquantized and head-or-embedding-only controls stay false",
        arguments: hybridAndRecurrentFamilies
    )
    func hybridAndRecurrentBackboneMatrix(expectation: W50FamilyExpectation) throws {
        let model = try TinyModel.make(expectation.fixture)
        let unquantized = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!unquantized.preservesTemplateBoundary)
        #expect(unquantized.reason == .unquantizedLanguageBackbone(family: expectation.family))

        try Self.quantizeNonBackboneControlsIfPresent(in: model)
        let afterNonBackbone = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!afterNonBackbone.preservesTemplateBoundary)
        #expect(afterNonBackbone.reason == .unquantizedLanguageBackbone(family: expectation.family))

        let target = try Self.firstBackboneLayerLinear(in: model, groupSize: 32)
        try FlintModel.applyLeafModuleUpdatesChecked([(target.path, W50QuantCase.affine4G32.replace(target.linear))], in: model)
        eval(model)

        let quantized = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(quantized.preservesTemplateBoundary)
        #expect(quantized.family == expectation.family)
        #expect(quantized.quantization == .affine)
        #expect(quantized.matchedPath == target.path)
    }

    @Test("NemotronLightningModel enables template-boundary preservation for quantized Mamba-2 backbone projections while excluding unquantized, lm_head-only, and embedding-only controls")
    func nemotronLightningQuantizedVsControls() throws {
        let untiedConfig = TinyModel.Family.nemotronH.config.replacingOccurrences(
            of: "\"tie_word_embeddings\": true",
            with: "\"tie_word_embeddings\": false"
        )
        let model = try NemotronLightningModel(configurationData: Data(untiedConfig.utf8))
        eval(model)
        #expect(HybridRepeatBoundaryPolicy.classification(for: model).reason == .unquantizedLanguageBackbone(family: .nemotron))

        try Self.quantizeHeadAndEmbeddings(in: model, headPath: "lm_head", embedPath: "backbone.embeddings")
        #expect(!HybridRepeatBoundaryPolicy.preservesTemplateBoundary(model))

        let target = try Self.firstBackboneLayerLinear(in: model, groupSize: 32)
        try FlintModel.applyLeafModuleUpdatesChecked([(target.path, W50QuantCase.mxfp4.replace(target.linear))], in: model)
        eval(model)

        let classified = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(classified.preservesTemplateBoundary)
        #expect(classified.family == .nemotron)
        #expect(classified.quantization == .mxfp4)
        #expect(classified.matchedPath == target.path)
    }

    @Test(
        "Pure full-attention and sliding-window models stay excluded from hybrid repeat-boundary template preservation even with quantized backbone projections",
        arguments: nonRecurrentControls
    )
    func nonRecurrentModelsStayExcludedWhenQuantized(fixture: TinyModel.Family) throws {
        let model = try TinyModel.make(fixture)
        let unquantized = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!unquantized.preservesTemplateBoundary)
        #expect(unquantized.reason == .nonRecurrentOrUnsupportedArchitecture)

        let target = try Self.firstBackboneLayerLinear(in: model, groupSize: 32)
        try FlintModel.applyLeafModuleUpdatesChecked([(target.path, W50QuantCase.affine4G32.replace(target.linear))], in: model)
        eval(model)

        let afterAffine = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(!afterAffine.preservesTemplateBoundary)
        #expect(afterAffine.reason == .nonRecurrentOrUnsupportedArchitecture)

        let macaqTarget = try Self.firstBackboneLayerLinear(in: model, groupSize: 32)
        try FlintModel.applyLeafModuleUpdatesChecked([(macaqTarget.path, W50QuantCase.macaq.replace(macaqTarget.linear))], in: model)
        eval(model)

        #expect(!HybridRepeatBoundaryPolicy.preservesTemplateBoundary(model))
    }
}

extension W50HybridRepeatBoundaryTests {
    private static func verifyStreamedCase(backingURL: URL, spec: W50StreamedSwitchSpec) throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let weight = ExpertTensor(
            file: 0,
            offset: 0,
            expertBytes: spec.quantization == nil ? 32 * 64 * 2 : 32 * 8 * 4,
            shape: spec.quantization == nil ? [32, 64] : [32, 8],
            dtype: spec.quantization == nil ? .float16 : .uint32
        )
        let layout = ExpertLayout(
            path: Self.qwen4SwitchPath,
            numExperts: 8,
            weight: weight,
            quantization: spec.quantization,
            macaq: spec.macaq
        )
        let store = try ExpertStore(files: [backingURL], layouts: [layout], capacity: .zero)
        let replacement: Module = spec.useMACaQClass
            ? MACaQStreamedSwitchLinear(store: store, module: 0)
            : StreamedSwitchLinear(store: store, module: 0)
        try FlintModel.applyLeafModuleUpdatesChecked([(Self.qwen4SwitchPath, replacement)], in: model)

        let result = HybridRepeatBoundaryPolicy.classification(for: model)
        #expect(result.preservesTemplateBoundary == spec.expectedPreserves)
        #expect(result.family == .qwen4)
        #expect(result.quantization == spec.expectedQuantization)
    }

    private static func findLinear(at path: String, in model: Module) throws -> Linear {
        let found = model.leafModules().flattened().first { $0.0 == path }?.1 as? Linear
        return try #require(found, "expected Linear at \(path)")
    }

    private static func findEmbedding(at path: String, in model: Module) throws -> Embedding {
        let found = model.leafModules().flattened().first { $0.0 == path }?.1 as? Embedding
        return try #require(found, "expected Embedding at \(path)")
    }

    private static func firstLinear(
        in model: Module,
        matching predicate: (String, Linear) -> Bool
    ) throws -> (path: String, linear: Linear) {
        let matches = model.leafModules().flattened().compactMap { path, module -> (String, Linear)? in
            guard type(of: module) == Linear.self, let linear = module as? Linear, predicate(path, linear) else {
                return nil
            }
            return (path, linear)
        }.sorted { $0.0 < $1.0 }
        let selected = try #require(matches.first, "expected matching dense Linear")
        return (selected.0, selected.1)
    }

    private static func firstBackboneLayerLinear(
        in model: Module,
        groupSize: Int
    ) throws -> (path: String, linear: Linear) {
        try firstLinear(in: model) { path, linear in
            let parts = path.split(separator: ".")
            let inLayer = parts.contains("layers") || parts.contains("blocks")
            let isVisualOrAudio = parts.contains("visual") || parts.contains("vision_tower") || parts.contains("audio_tower")
            return inLayer && !isVisualOrAudio && linear.shape.1.isMultiple(of: groupSize)
        }
    }

    private static func quantizeHeadAndEmbeddings(
        in model: Module,
        headPath: String,
        embedPath: String
    ) throws {
        let head = try findLinear(at: headPath, in: model)
        let embed = try findEmbedding(at: embedPath, in: model)
        try FlintModel.applyLeafModuleUpdatesChecked([
            (headPath, W50QuantCase.affine4G32.replace(head)),
            (embedPath, QuantizedEmbedding(embed, groupSize: 32, bits: 4, mode: .affine)),
        ], in: model)
        eval(model)
    }

    private static func quantizeNonBackboneControlsIfPresent(in model: Module) throws {
        let embedNames: Set<Substring> = ["embed_tokens", "embeddings", "word_embeddings"]
        var updates: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            guard let leaf = path.split(separator: ".").last else { continue }
            if leaf == "lm_head", let linear = module as? Linear, type(of: module) == Linear.self, linear.shape.1.isMultiple(of: 32) {
                updates.append((path, W50QuantCase.affine4G32.replace(linear)))
            } else if embedNames.contains(leaf), let embed = module as? Embedding, type(of: module) == Embedding.self,
                      embed.weight.ndim == 2, embed.weight.dim(1).isMultiple(of: 32)
            {
                updates.append((path, QuantizedEmbedding(embed, groupSize: 32, bits: 4, mode: .affine)))
            }
        }
        guard !updates.isEmpty else { return }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
        eval(model)
    }
}
