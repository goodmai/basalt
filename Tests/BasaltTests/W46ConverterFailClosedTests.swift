@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Wave 46 Pairwise Negative Converter Fail-Closed Guards (#1779, #546)", .serialized)
struct W46ConverterFailClosedTests {
    @Test("Dense targets reject all non-RTN recipes in value core and CLI while accepting RTN")
    func denseRejectsNonRTNRecipesInCoreAndCLI() throws {
        for denseTarget in [QuantizationTarget.denseBF16, .denseFP16] {
            #expect(QuantizationRecipe.rtn.supports(target: denseTarget))
            for recipe in QuantizationRecipe.allCases where recipe != .rtn {
                #expect(!recipe.supports(target: denseTarget), "\(recipe.rawValue) must not support \(denseTarget.specString)")
            }
        }
        let rejectedCLIArgs: [[String]] = [
            ["/tmp/src", "--to", "dense:bf16", "--quant-recipe", "sinq", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:bf16", "--sinq", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:bf16", "--a-sinq", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:f16", "--quant-recipe", "sinq", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:f16", "--quant-recipe", "moe-rw", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:bf16", "--quant-recipe", "autoround", "--out", "/tmp/out"],
            ["/tmp/src", "--to", "dense:bf16", "--quant-recipe", "loftq", "--out", "/tmp/out"],
        ]
        for args in rejectedCLIArgs {
            #expect(throws: (any Error).self, "\(args.joined(separator: " "))") {
                _ = try ConvertSubcommand.parse(args)
            }
        }
        let defaultDense = try ConvertSubcommand.parse(["/tmp/src", "--to", "dense:bf16", "--out", "/tmp/out"])
        #expect(defaultDense.quantRecipe == nil && !defaultDense.sinq && !defaultDense.aSinq)
        let explicitRTN = try ConvertSubcommand.parse(["/tmp/src", "--to", "dense:f16", "--quant-recipe", "rtn", "--out", "/tmp/out"])
        #expect(explicitRTN.quantRecipe == .rtn)
    }

    @Test("UniversalModelConverter fails closed on non-RTN dense recipes with zero stray files and succeeds on RTN dense")
    func converterDenseRecipeFailClosedAndControl() async throws {
        let root = try Self.makeTempRoot("dense-recipe")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        try Self.writeTinyQwen3Checkpoint(to: src)

        for target in [QuantizationTarget.denseBF16, .denseFP16] {
            for recipe in ["sinq", "a-sinq", "moe-rw", "autoround", "loftq"] {
                let badOut = root.appending(component: "bad-\(target.suggestedTag)-\(recipe)")
                let req = ModelConversionRequest(
                    source: src.path, outputId: "local/bad-dense", target: target, recipe: recipe, stream: false)
                await #expect(throws: BasaltError.self) {
                    _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: badOut) { _ in }
                }
                #expect(!FileManager.default.fileExists(atPath: badOut.path))
            }
        }

        let okOut = root.appending(component: "ok-dense-bf16")
        let okReq = ModelConversionRequest(source: src.path, outputId: "local/ok-dense", target: .denseBF16, stream: false)
        let result = try await UniversalModelConverter.convertToDirectory(request: okReq, sourceURL: src, outputURL: okOut) { _ in }
        #expect(result.shards >= 1 && result.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: okOut).format == "dense:bf16")
    }

    @Test("BSLT allowlist matches native BSLTQuantScheme and rejects unsupported targets in core and CLI --out .bslt")
    func bsltAllowlistCoreAndCLISuffixChecks() throws {
        let supportedTargets: [QuantizationTarget] = [
            .denseBF16, .denseFP16, .affine(bits: 4, groupSize: 64), .mixed(lowBits: 3, highBits: 4, groupSize: 64),
            .mxfp4, .nvfp4, .nf4(groupSize: 64), .macaqAffine(bits: 4, groupSize: 64),
            .macaqLearnedLevels(groupSize: 64), .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64),
            .macaqVectorCodebookV2(layout: .residual2x8, groupSize: 64), .macaqMXFP4, .macaqMoEBudget(bpw: 2.8),
            .flatQuant(bits: 4, groupSize: 64), .lirQuant(bits: 4, groupSize: 64, subspaceDim: 128),
        ]
        for target in supportedTargets {
            #expect(target.supportsBSLTContainer && target.supports(container: .bslt), "\(target.specString)")
            #expect(UniversalModelConverter.bsltScheme(for: target) != nil, "\(target.specString)")
        }
        let unsupportedTargets: [QuantizationTarget] = [
            .fp8(format: .e4m3fn, granularity: .perChannel), .fp8(format: .e4m3fn, granularity: .perTensor),
            .fp8(format: .e5m2, granularity: .perChannel), .fp8(format: .e5m2, granularity: .perTensor),
            .mxfp8, .mxfp6(format: .e3m2), .mxfp6(format: .e2m3), .ggufKQuant(.q4_k_m), .ggufQ2_0,
            .gsqRCO(bpw: 3.0), .qtip(bpw: 2.0), .qtipBudget(bpw: 2.5), .d4s4, .hiFloat4, .tfq(rateX2: 6),
            .strataSK(bpw: 3.0), .lamqLloydMax(bits: 4), .lamqNested4, .gaugeRoPE,
            .tucker3dGaugeRoPE(latentHeads: 2, ropeRank: nil, valueRank: nil),
        ]
        for target in unsupportedTargets {
            #expect(!target.supportsBSLTContainer && !target.supports(container: .bslt), "\(target.specString)")
            #expect(UniversalModelConverter.bsltScheme(for: target) == nil, "\(target.specString)")
        }
        try Self.assertCLIBSLTSuffixValidation()
    }

    @Test("UniversalModelConverter rejects .bslt suffix bypass on FP8, GGUF, and Strata-SK with zero stray files while valid .bslt succeeds")
    func converterBSLTSuffixBypassFailClosedAndControl() async throws {
        let root = try Self.makeTempRoot("bslt-bypass")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        try Self.writeTinyQwen3Checkpoint(to: src)

        let badCases: [(QuantizationTarget, ModelContainerFormat, String)] = [
            (.fp8(format: .e4m3fn, granularity: .perChannel), .safetensors, "fp8-suffix.bslt"),
            (.fp8(format: .e5m2, granularity: .perTensor), .bslt, "fp8-explicit-bslt"),
            (.mxfp8, .safetensors, "mxfp8-suffix.BSLT"),
            (.mxfp6(format: .e3m2), .safetensors, "mxfp6-suffix.bslt"),
            (.ggufKQuant(.q4_k_m), .safetensors, "gguf-suffix.bslt"),
            (.strataSK(bpw: 3.0), .bslt, "strata-in-bslt"),
        ]
        for (target, container, name) in badCases {
            let badOut = root.appending(component: name)
            var req = ModelConversionRequest(source: src.path, outputId: "local/bad-bslt", target: target, stream: false)
            req.containerFormat = container
            await #expect(throws: BasaltError.self, "\(target.specString) -> \(name)") {
                _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: badOut) { _ in }
            }
            #expect(!FileManager.default.fileExists(atPath: badOut.path), "stray output created at \(name)")
        }

        let validBSLT = root.appending(component: "valid-dense.bslt")
        let validReq = ModelConversionRequest(source: src.path, outputId: "local/valid-bslt", target: .denseBF16, stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: validReq, sourceURL: src, outputURL: validBSLT) { _ in }
        #expect(res.shards == 1 && res.bytesAfter > 0 && FileManager.default.fileExists(atPath: validBSLT.path))
        #expect(try UniversalSourceReader.detect(at: validBSLT).format == "bslt:dense:bf16")

        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: validReq, sourceURL: src, outputURL: validBSLT) { _ in }
        }
    }

    @Test("Strata-SK fails closed on existing non-empty directory, file, symlink, or source overlap without clobbering sentinels")
    func strataSKRefusesExistingNonEmptyOutput() async throws {
        let root = try Self.makeTempRoot("strata-guard")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        try Self.writeTinyQwen3Checkpoint(to: src)

        let nonEmptyDir = root.appending(component: "existing-non-empty")
        try FileManager.default.createDirectory(at: nonEmptyDir, withIntermediateDirectories: true)
        let sentinelURL = nonEmptyDir.appending(component: "sentinel.txt")
        try Data("do-not-clobber".utf8).write(to: sentinelURL)

        let safetensorsReq = ModelConversionRequest(
            source: src.path, outputId: "local/strata-clobber", target: .strataSK(bpw: 3.0), stream: false)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: safetensorsReq, sourceURL: src, outputURL: nonEmptyDir) { _ in }
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: nonEmptyDir.path) == ["sentinel.txt"])
        #expect(try String(contentsOf: sentinelURL, encoding: .utf8) == "do-not-clobber")

        var packagedReq = safetensorsReq
        packagedReq.containerFormat = .strata
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: packagedReq, sourceURL: src, outputURL: nonEmptyDir) { _ in }
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: nonEmptyDir.path) == ["sentinel.txt"])

        let regularFile = root.appending(component: "existing-file")
        try Data("keep".utf8).write(to: regularFile)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: safetensorsReq, sourceURL: src, outputURL: regularFile) { _ in }
        }
        #expect(try String(contentsOf: regularFile, encoding: .utf8) == "keep")

        let symlinkTarget = root.appending(component: "symlink-target")
        try FileManager.default.createDirectory(at: symlinkTarget, withIntermediateDirectories: true)
        let symlinkOut = root.appending(component: "symlink-out")
        try FileManager.default.createSymbolicLink(at: symlinkOut, withDestinationURL: symlinkTarget)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: safetensorsReq, sourceURL: src, outputURL: symlinkOut) { _ in }
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: symlinkTarget.path).isEmpty)

        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.validateEmptyOrNewOutputDirectory(src.appending(component: "nested"), sourceURL: src)
        }
    }

    @Test("Strata-SK succeeds on both existing empty and brand-new output directories")
    func strataSKAllowsEmptyAndNewOutputDirectories() async throws {
        let root = try Self.makeTempRoot("strata-valid")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        try Self.writeTinyQwen3Checkpoint(to: src)

        let emptyDir = root.appending(component: "existing-empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        let req = ModelConversionRequest(
            source: src.path, outputId: "local/strata-ok", target: .strataSK(bpw: 3.0), stream: false)
        let emptyRes = try await UniversalModelConverter.convertToDirectory(
            request: req, sourceURL: src, outputURL: emptyDir) { _ in }
        #expect(emptyRes.shards >= 1 && emptyRes.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: emptyDir).format == "strata-sk:3.00")

        let newDir = root.appending(component: "brand-new")
        let newRes = try await UniversalModelConverter.convertToDirectory(
            request: req, sourceURL: src, outputURL: newDir) { _ in }
        #expect(newRes.shards >= 1 && newRes.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: newDir).format == "strata-sk:3.00")
    }
}

extension W46ConverterFailClosedTests {
    private static func assertCLIBSLTSuffixValidation() throws {
        let rejectedArgs: [[String]] = [
            ["/tmp/src", "--to", "fp8:e4m3:channel", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "fp8:e5m2:tensor", "--out", "/tmp/foo.BSLT"],
            ["/tmp/src", "--to", "mxfp8", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "mxfp6:e3m2", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "gguf:q4_k_m", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "q2_0", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "d4s4", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "hifloat4", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "tfq:3.0", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "strata-sk:3.0", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "qtip:2.0", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "lamq:lm4", "--out", "/tmp/foo.bslt"],
            ["/tmp/src", "--to", "fp8:e4m3:channel", "--out", "/tmp/foo.strata"],
            ["/tmp/src", "--to", "dense:bf16", "--container", "bslt", "--out", "/tmp/foo.strata"],
        ]
        for args in rejectedArgs {
            #expect(throws: (any Error).self, "\(args.joined(separator: " "))") {
                _ = try ConvertSubcommand.parse(args)
            }
        }
        let okDense = try ConvertSubcommand.parse(["/tmp/src", "--to", "dense:bf16", "--out", "/tmp/ok.bslt"])
        #expect(try okDense.resolvedContainerFormat() == .bslt)
        let okAffine = try ConvertSubcommand.parse(["/tmp/src", "--to", "affine:4:64", "--out", "/tmp/ok.bslt"])
        #expect(try okAffine.resolvedContainerFormat() == .bslt)
    }

    private static func makeTempRoot(_ slug: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-w46-\(slug)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func writeTinyQwen3Checkpoint(to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        var cfg = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])
            .write(to: dir.appending(component: "config.json"))
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
    }
}
