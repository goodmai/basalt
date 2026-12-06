import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("MACaQ e-means codebooks (macaq-lv + macaq-vq): Metal kernels, PV polish, TinyModel end-to-end, and #546 converter parity (#929, #228)", .serialized)
struct MACaQCodebookTests {
    static func detMatrix(rows: Int, cols: Int, scale: Float = 0.35, offset: Float = 0.04) -> MLXArray {
        let vals = (0 ..< rows * cols).map { i in sin(Float(i * 19 + 5) * 0.017) * scale + offset }
        return MLXArray(vals, [rows, cols])
    }

    static func sampleCodebook(size: Int, dtype: DType) -> MLXArray {
        let vals = (0 ..< size * 4).map { i in cos(Float(i * 11 + 3) * 0.031) * 1.1 }
        return MLXArray(vals, [size, 4]).asType(dtype)
    }

    @Test("macaq-vq dense gather-qmv (M=1) and tiled gather-qmm (M>=2, M>16) match dequantized reference across dtypes, group sizes, unaligned N=37, and uint16/uint32 codes (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func vqDenseKernelParity(dtype: DType) {
        let outputs = 37
        let inputs = 256
        let cb = Self.sampleCodebook(size: 128, dtype: dtype)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        for groupSize in [32, 64, 128] {
            let w = Self.detMatrix(rows: outputs, cols: inputs)
            let raw = VectorCodebookMetal.quantized(w, codebook: cb, groupSize: groupSize)
            let packed = VectorCodebookWeights(
                codes: raw.codes, scales: raw.scales.asType(dtype), codebook: cb, groupSize: groupSize)
            let unpacked16 = VectorCodebookWeights(
                codes: VectorCodebookMetal.unpackCodes(raw.codes),
                scales: raw.scales.asType(dtype), codebook: cb, groupSize: groupSize)
            #expect(unpacked16.codes.dtype == .uint16 && unpacked16.codes.shape == [outputs, inputs / 4])
            #expect(VectorCodebookMetal.packCodes(unpacked16.codes).asArray(UInt32.self) == raw.codes.asArray(UInt32.self))
            for m in [1, 2, 5, 8, 9, 17, 25] {
                let x = Self.detMatrix(rows: m, cols: inputs, scale: 0.35, offset: -0.02).asType(dtype)
                let gpu = VectorCodebookMetal.matmul(x, weights: packed, training: false)
                let gpu16 = VectorCodebookMetal.matmul(x, weights: unpacked16, training: false)
                let ref = VectorCodebookMetal.matmul(x, weights: packed, training: true)
                eval(gpu, gpu16, ref)
                #expect(gpu.shape == [m, outputs] && gpu.dtype == dtype)
                let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let gap16 = abs(gpu16.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(gap <= tol, "vq dense \(dtype) G=\(groupSize) M=\(m) gap=\(gap)")
                #expect(gap16 <= tol, "vq dense u16 \(dtype) G=\(groupSize) M=\(m) gap=\(gap16)")
            }
        }
    }

    @Test("macaq-vq MoE gatherMatmul matches dequantized reference across dtypes, M=1/5/17, unaligned N=37, shared/per-expert codebooks, and invalid indices (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func vqMoEGatherParity(dtype: DType) {
        let experts = 4
        let outputs = 37
        let inputs = 128
        let sharedCB = Self.sampleCodebook(size: 64, dtype: dtype)
        let perExpertCB = stacked((0 ..< experts).map { e in
            (Self.sampleCodebook(size: 64, dtype: .float32) * (0.85 + 0.08 * Float(e))).asType(dtype)
        }, axis: 0)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        let indices = MLXArray([Int32(2), Int32(0), Int32(3), Int32(-1), Int32(99)])
        for groupSize in [32, 64, 128] {
            let slices = (0 ..< experts).map { e in
                VectorCodebookMetal.quantized(
                    Self.detMatrix(rows: outputs, cols: inputs, scale: 0.3, offset: Float(e) * 0.02),
                    codebook: sharedCB, groupSize: groupSize)
            }
            let codes = stacked(slices.map(\.codes), axis: 0)
            let scales = stacked(slices.map { $0.scales.asType(dtype) }, axis: 0)
            let variants: [(VectorCodebookWeights, String)] = [
                (VectorCodebookWeights(codes: codes, scales: scales, codebook: sharedCB, groupSize: groupSize), "shared"),
                (VectorCodebookWeights(codes: codes, scales: scales, codebook: perExpertCB, groupSize: groupSize), "perExpert"),
            ]
            for (weights, label) in variants {
                for m in [1, 5, 17] {
                    let x = Self.detMatrix(rows: 5 * m, cols: inputs, scale: 0.3, offset: 0.01)
                        .reshaped(5, m, inputs).asType(dtype)
                    let gpu = VectorCodebookMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: false)
                    let ref = VectorCodebookMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: true)
                    eval(gpu, ref)
                    #expect(gpu.shape == [5, m, outputs] && gpu.dtype == dtype)
                    let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    #expect(gap <= tol, "vq moe \(dtype) G=\(groupSize) M=\(m) \(label) gap=\(gap)")
                }
            }
        }
    }

    @Test("macaq-lv tiled qmm/gatherQmm handles M>16 and unaligned N=37 across dtypes, and PV polish improves or preserves MSE (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func lvTiledPrefillAndPVPolish(dtype: DType) {
        let outputs = 37
        let inputs = 128
        let w = Self.detMatrix(rows: outputs, cols: inputs, scale: 0.4, offset: 0.03)
        let levels = LearnedLevelsMetal.fitLevels(w, groupSize: 32, seed: 7)
        let raw = LearnedLevelsMetal.quantized(w, levels: levels, groupSize: 32)
        let polished = LearnedLevelsMetal.pvPolish(w, initial: raw, steps: 2)
        let mse0 = mean((LearnedLevelsMetal.dequantized(raw, dtype: .float32) - w).square()).item(Float.self)
        let mse1 = mean((LearnedLevelsMetal.dequantized(polished, dtype: .float32) - w).square()).item(Float.self)
        #expect(mse1.isFinite && mse1 <= mse0 * 1.0001 + 1e-9, "lv pvPolish mse1=\(mse1) mse0=\(mse0)")

        let weights = LearnedLevelsWeights(
            codes: polished.codes, scales: polished.scales.asType(dtype),
            biases: polished.biases?.asType(dtype), levels: polished.levels.asType(dtype), groupSize: 32)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        let x = Self.detMatrix(rows: 25, cols: inputs, scale: 0.3, offset: -0.01).asType(dtype)
        let gpu = LearnedLevelsMetal.matmul(x, weights: weights, training: false)
        let ref = LearnedLevelsMetal.matmul(x, weights: weights, training: true)
        eval(gpu, ref)
        let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(gpu.shape == [25, outputs] && gap <= tol, "lv M=25 N=37 \(dtype) gap=\(gap)")
    }
}

extension MACaQCodebookTests {
    @Test("macaq-vq EMeans trainer + PV polish reduces MSE and preserves MACaQQuantizedLinear bias!=nil parity (#929, #228)")
    func vqTrainerPolishAndBiasedLayerParity() {
        let rows = 64
        let cols = 128
        let w = Self.detMatrix(rows: rows, cols: cols, scale: 0.45, offset: -0.02)
        let cb = VectorCodebookMetal.fitCodebook(w, groupSize: 32, codebookSize: 64, seed: 11)
        #expect(cb.shape == [64, 4] && cb.dtype == .bfloat16)
        let initQ = VectorCodebookMetal.quantized(w, codebook: cb, groupSize: 32)
        let polished = VectorCodebookMetal.pvPolish(w, initial: initQ, steps: 2)
        let mse0 = mean((VectorCodebookMetal.dequantized(initQ, dtype: .float32) - w).square()).item(Float.self)
        let mse1 = mean((VectorCodebookMetal.dequantized(polished, dtype: .float32) - w).square()).item(Float.self)
        #expect(mse1.isFinite && mse1 <= mse0 * 1.0001 + 1e-9, "vq pvPolish mse1=\(mse1) mse0=\(mse0)")

        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.codebookSize = polished.codebook.dim(0)
        spec.hasBias = true
        let bias = MLXArray((0 ..< rows).map { Float($0) * 0.01 - 0.3 }).asType(.bfloat16)
        let preScale = MLXArray((0 ..< cols).map { 0.8 + 0.003 * Float($0) }).asType(.bfloat16)
        let layer = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: polished.codes, scales: polished.scales, codebook: polished.codebook),
            bias: bias, preScale: preScale, spec: spec)
        layer.train(false)
        let x = Self.detMatrix(rows: 17, cols: cols, scale: 0.3, offset: 0.02).asType(.bfloat16)
        layer.useVectorCodebookKernel = false
        let refY = layer(x).asType(.float32)
        layer.useVectorCodebookKernel = true
        let gpuY = layer(x).asType(.float32)
        let denseY = (matmul(x.asType(.float32), layer.unrotatedDenseWeight().T) + bias.asType(.float32))
        eval(refY, gpuY, denseY)
        let kernelGap = abs(gpuY - refY).max().item(Float.self)
        let unrotGap = abs(gpuY - denseY).max().item(Float.self)
        #expect(kernelGap < 0.05, "vq biased layer kernelGap=\(kernelGap)")
        #expect(unrotGap < 0.12, "vq biased layer unrotatedGap=\(unrotGap)")
    }

    @Test("MACaQRefiner and MoERWPipeline quantize TinyModel(.qwen3) and TinyModel(.qwen3Moe) to macaq-vq with strict reload and forward parity (#929, #228)")
    func tinyModelsVQConvertAndStrictReload() throws {
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.pvPolishSteps = 2

        let dense = try TinyModel.make(.qwen3)
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            dense, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        #expect(summary.refinedLayers > 0 && !manifest.isEmpty)
        #expect(manifest.values.allSatisfy { ($0.codebookSize ?? 0) > 0 && $0.bits == 4 && $0.groupSize == 32 })
        dense.train(false)
        let refLogits = dense(tokens, cache: nil).asType(.float32)
        eval(refLogits)
        let refFinite = refLogits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(refFinite)

        let reloaded = try TinyModel.make(.qwen3)
        try MACaQNativeLoader.install(manifest, in: reloaded)
        try reloaded.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: dense.parameters().flattened())), verify: .all)
        reloaded.train(false)
        let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
        eval(gotLogits)
        #expect(abs(gotLogits - refLogits).max().item(Float.self) < 1e-4)
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))

        for useMoERW in [false, true] {
            let moe = try TinyModel.make(.qwen3Moe)
            let (mSum, mMan) = useMoERW
                ? try MoERWPipeline.quantizeUniformMACaQ(
                    moe, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), batches: cal,
                    estimator: MoERouterWeightedHessian(), config: cfg, onStep: nil)
                : try MACaQRefiner.quantizeModel(
                    moe, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
            #expect(mSum.refinedLayers > 0 && mMan.values.allSatisfy { ($0.codebookSize ?? 0) > 0 })
            moe.train(false)
            let moeRef = moe(tokens, cache: nil).asType(.float32)
            let moeReload = try TinyModel.make(.qwen3Moe)
            try MACaQNativeLoader.install(mMan, in: moeReload)
            try moeReload.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: moe.parameters().flattened())), verify: .all)
            moeReload.train(false)
            let moeGot = moeReload(tokens, cache: nil).asType(.float32)
            eval(moeRef, moeGot)
            #expect(abs(moeGot - moeRef).max().item(Float.self) < 1e-4)
            #expect(argMax(moeGot, axis: -1).asArray(Int32.self) == argMax(moeRef, axis: -1).asArray(Int32.self))
        }
    }

    @Test("End-to-end UniversalModelConverter converts TinyModel through dense -> macaq-vq -> macaq-lv -> dense:bf16 with intact models inspect and native reload parity (#929, #546)")
    func endToEndUniversalConvertInspectAndReload() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "macaq-cb-e2e-\(UUID().uuidString)")
        let srcDir = rootDir.appending(component: "dense-src")
        let vqDir = rootDir.appending(component: "macaq-vq")
        let lvDir = rootDir.appending(component: "macaq-lv")
        let backDense = rootDir.appending(component: "dense-recovered")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.writeTinyCheckpoint(to: srcDir)

        let calText = String(repeating: "a b ab ", count: 160)
        var vqReq = ModelConversionRequest(
            source: srcDir.path, outputId: "local/tiny-vq",
            target: .macaqVectorCodebook(codebookSize: 64, groupSize: 32), stream: false)
        vqReq.hadamardBlock = 32
        vqReq.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: vqReq, sourceURL: srcDir, outputURL: vqDir) { _ in }

        let inspector = ModelInspector()
        let vqInspect = await inspector.inspect(modelIdOrPath: vqDir.path)
        #expect(vqInspect.intact && vqInspect.errors.isEmpty && vqInspect.detectedBitWidth == 4, "vq inspect errors=\(vqInspect.errors)")
        let detVQ = try UniversalSourceReader.detect(at: vqDir)
        #expect(detVQ.format.hasPrefix("macaq-vq:") && detVQ.requiresCanonicalDecode)
        try await Self.assertMACaQContainerKernelParity(at: vqDir)

        var lvReq = ModelConversionRequest(
            source: vqDir.path, outputId: "local/tiny-lv",
            target: .macaqLearnedLevels(groupSize: 32), stream: false)
        lvReq.hadamardBlock = 32
        lvReq.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: lvReq, sourceURL: vqDir, outputURL: lvDir) { _ in }

        let lvInspect = await inspector.inspect(modelIdOrPath: lvDir.path)
        #expect(lvInspect.intact && lvInspect.errors.isEmpty && lvInspect.detectedBitWidth == 4, "lv inspect errors=\(lvInspect.errors)")
        let detLV = try UniversalSourceReader.detect(at: lvDir)
        #expect(detLV.format == "macaq-lv:4:32" && detLV.requiresCanonicalDecode)
        try await Self.assertMACaQContainerKernelParity(at: lvDir)

        let denseReq = ModelConversionRequest(source: lvDir.path, outputId: "local/tiny-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: denseReq, sourceURL: lvDir, outputURL: backDense) { _ in }
        let detDense = try UniversalSourceReader.detect(at: backDense)
        #expect(detDense.format == "dense:bf16" && !detDense.requiresCanonicalDecode)
    }
}

extension MACaQCodebookTests {
    @Test("QuantizationTarget, MACaQTargetMode, CLI, REST, GUI draft, L10n, and Compose wire macaq-vq/macaq-lv and enforce conflicts (#929, #546)")
    func universalSurfaceAndConflictMatrix() async throws {
        try Self.assertParsingAndDraft()
        try Self.assertCLIConflictsAndCompose()
        try await Self.assertRESTPlanAndConflicts()
        try Self.assertL10nAndDiTRefusal()
    }

    private static func assertParsingAndDraft() throws {
        #expect(try QuantizationTarget.parse("macaq-vq") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:32") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 32))
        #expect(try QuantizationTarget.parse("macaq-vq:4096") == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:4096:128") == .macaqVectorCodebook(codebookSize: 4096, groupSize: 128))
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).specString == "macaq-vq:65536:64")
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).suggestedTag == "MACaQ-VQ-g64")
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 4096, groupSize: 64).suggestedTag == "MACaQ-VQ-4096-g64")
        #expect(QuantizationTarget.standardCatalogSpecs.contains("macaq-vq:65536:64"))
        #expect(!QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).supportsPVTune)
        #expect(!QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).supportsQAT)
        #expect(abs(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).effectiveBitsPerWeight - 4.33) < 1e-6)
        for bad in ["macaq-vq:0:64", "macaq-vq:65537:64", "macaq-vq:256:48", "macaq-vq:4:64:1"] {
            #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse(bad) }
        }
        #expect(try MACaQTargetMode.parse("vq") == .vectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try MACaQTargetMode.parse("macaq-vq:4096:32") == .vectorCodebook(codebookSize: 4096, groupSize: 32))

        var draft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 1_000_000)
        draft.bits = 2
        draft.family = .macaqVectorCodebook
        draft.vqCodebookSize = 4096
        draft.groupSize = 64
        draft.hadamardBlock = 32
        #expect(draft.supportedBits == [4])
        #expect(draft.resolvedTarget == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        let req = draft.toRequest()
        #expect(req.target == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        #expect(req.hadamardBlock == 32 && !req.pvTune && !req.qatRefine)
    }

    private static func assertCLIConflictsAndCompose() throws {
        _ = try ConvertSubcommand.parse(["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64"])
        for badArgs in [
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--pv-tune"],
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--qat-refine"],
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--quant-recipe", "loftq"],
            ["src", "--out", "/tmp/lv-out", "--to", "macaq-lv:4:64", "--pv-tune"],
            ["src", "--out", "/tmp/lv-out", "--to", "macaq-lv:4:64", "--quant-recipe", "loftq"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ConvertSubcommand.parse(badArgs)
            }
        }

        let serveOpts = try ExperimentalServeOptions.parse(["--experimental-vector-codebook-kernel", "--experimental-learned-levels-kernel"])
        #expect(serveOpts.vectorCodebookKernel && serveOpts.learnedLevelsKernel)
        let baseSpec = ComposeSpec(name: "test", models: ["m": .init(source: .local("a"))], answer: "m")
        var spec = baseSpec
        spec.experimental.vectorCodebookKernel = true
        #expect(spec.optionArguments.contains("--experimental-vector-codebook-kernel"))
        #expect(spec.experimentalRestartReason(to: baseSpec)?.contains("vector_codebook_kernel") == true)
    }

    private static func assertRESTPlanAndConflicts() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            for spec in ["macaq-vq:4096:64", "macaq-lv:4:64"] {
                try await client.execute(uri: "/v1/models/convert/plan?source=goodmai/demo-bf16&target=\(spec)", method: .get) { res in
                    #expect(res.status == .ok)
                    let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                    #expect(plan.target == spec && !plan.supportsPVTune)
                }
            }
            var badQAT = ModelConversionRequest(
                source: "goodmai/demo-bf16", outputId: "local/demo-vq",
                target: .macaqVectorCodebook(codebookSize: 4096, groupSize: 64), stream: false)
            badQAT.qatRefine = true
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(badQAT))
            ) { res in
                #expect(res.status == .badRequest)
            }
            let badRecipe = ModelConversionRequest(
                source: "goodmai/demo-bf16", outputId: "local/demo-vq",
                target: .macaqVectorCodebook(codebookSize: 4096, groupSize: 64), recipe: "loftq", stream: false)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(badRecipe))
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    private static func assertL10nAndDiTRefusal() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        for key in ["MACaQ Learned Levels (16-LUT)", "MACaQ Vector Codebook (4D VQ)", "Codebook Size"] {
            #expect(en[key]?.isEmpty == false && ru[key]?.isEmpty == false)
        }
        let tmp = FileManager.default.temporaryDirectory
        #expect(throws: BasaltError.self) {
            _ = try DiTBlockQuantizer.convertMACaQDirectory(
                source: tmp, output: tmp.appending(component: "dit-vq-out-\(UUID().uuidString)"),
                targetMode: .vectorCodebook(codebookSize: 4096, groupSize: 64))
        }
    }

    private static func writeTinyCheckpoint(to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: directory.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any] ?? [:]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: directory.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    private static func assertMACaQContainerKernelParity(at directory: URL) async throws {
        let loaded = try #require(try await MACaQNativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        let (gap, relGap, sameArgMax, allFinite) = await loaded.perform { ctx -> (Float, Float, Bool, Bool) in
            let prompt = MLXArray([Int32(1), 2, 3, 4], [1, 4])
            _ = LearnedLevelsMetal.install(in: ctx.model, enabled: false)
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: false)
            let ref = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            _ = LearnedLevelsMetal.install(in: ctx.model, enabled: true)
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: true)
            let gpu = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            eval(ref, gpu)
            let maxGap = abs(gpu - ref).max().item(Float.self)
            let maxMag = max(Float(1.0), abs(ref).max().item(Float.self))
            let same = argMax(gpu, axis: -1).asArray(Int32.self) == argMax(ref, axis: -1).asArray(Int32.self)
            let finite = gpu.asArray(Float.self).allSatisfy(\.isFinite)
            return (maxGap, maxGap / maxMag, same, finite)
        }
        #expect(allFinite && sameArgMax && relGap <= 5e-2, "native container kernel gap=\(gap) relGap=\(relGap)")
    }
}
