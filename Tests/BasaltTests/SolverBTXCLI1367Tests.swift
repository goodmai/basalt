import ArgumentParser
@testable import BasaltCLI
import BasaltCore
import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Solver BTX Upcycle & V4 Verify CLI Subcommands (#1367)", TrainingScratch())
struct SolverBTXCLI1367Tests {
    static func tinyConfig(condLayers: Int = 2, expertCount: Int = 4) -> TSV4DualRouterConfig {
        var cfg = TSV4DualRouterConfig(
            latentDimensions: 32,
            operatorDimensions: 16,
            attentionHeads: 4,
            condLayers: condLayers,
            goalLayers: 1,
            moeIntermediateSize: 48
        )
        cfg.numRoutedExperts = expertCount
        cfg.tokenTopK = 2
        cfg.routerLoadBias = [Float](repeating: 0, count: expertCount)
        return cfg
    }

    static func writeTeacher(
        to directory: URL,
        spec: SolverBTXAdapterSpec,
        config: TSV4DualRouterConfig,
        seed: UInt64
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(spec).write(to: directory.appending(path: SolverBTXCLIHelpers.adapterSpecFilename), options: .atomic)
        var tensors: [String: MLXArray] = [:]
        let h = config.latentDimensions
        let inter = config.moeIntermediateSize
        for layerIdx in 0 ..< config.condLayers {
            let specs: [(String, Int, Int, UInt64)] = [
                ("blocks.\(layerIdx).gate_proj", inter, h, seed &+ UInt64(layerIdx * 100 + 1)),
                ("blocks.\(layerIdx).up_proj", inter, h, seed &+ UInt64(layerIdx * 100 + 11)),
                ("blocks.\(layerIdx).down_proj", h, inter, seed &+ UInt64(layerIdx * 100 + 21)),
            ]
            for (prefix, outDim, inDim, s) in specs {
                tensors["\(prefix).lora_a"] = MLXRandom.normal([spec.rank, inDim], dtype: .float32, key: MLXRandom.key(s)) * Float(0.05)
                tensors["\(prefix).lora_b"] = MLXRandom.normal([outDim, spec.rank], dtype: .float32, key: MLXRandom.key(s &+ 1)) * Float(0.05)
                if spec.useDoRA {
                    tensors["\(prefix).dora_m"] = MLX.abs(MLXRandom.normal([outDim], dtype: .float32, key: MLXRandom.key(s &+ 2))) * Float(0.4) + Float(0.2)
                }
            }
        }
        try MLX.save(arrays: tensors, url: directory.appending(path: SolverBTXCLIHelpers.adapterWeightsFilename))
    }

    static func makeFixture(
        root: URL,
        expertCount: Int = 4
    ) throws -> (baseDir: URL, teachers: [URL], outDir: URL, config: TSV4DualRouterConfig) {
        let cfg = tinyConfig(condLayers: 2, expertCount: expertCount)
        let baseDir = root.appending(path: "base_v4")
        let model = SolverDualRouterV4Model(config: cfg, seed: 17)
        try SolverDualRouterV4Loader.save(model: model, to: baseDir)
        let chessDir = root.appending(path: "teacher_chess")
        let bgDir = root.appending(path: "teacher_backgammon")
        try writeTeacher(
            to: chessDir,
            spec: SolverBTXAdapterSpec(domain: .chess, adapterName: "teacher_chess", rank: 4, alpha: 8, useDoRA: true, useRsLoRA: false),
            config: cfg,
            seed: 100
        )
        try writeTeacher(
            to: bgDir,
            spec: SolverBTXAdapterSpec(domain: .backgammon, adapterName: "teacher_bg", rank: 4, alpha: 8, useDoRA: false, useRsLoRA: true),
            config: cfg,
            seed: 500
        )
        return (baseDir, [chessDir, bgDir], root.appending(path: "out_v4"), cfg)
    }

    @Test("Multi-teacher btx-upcycle calibrates Router 2, saves monolithic v4, passes v4-verify, and round-trips JSON")
    func multiTeacherUpcycleVerifyAndJSONRoundTrip() throws {
        let root = try TrainingScratch.make()
        let fixture = try Self.makeFixture(root: root, expertCount: 4)
        let opts = SolverBTXVerifyOptions(parityTolerance: 1e-4, balanceTolerance: 0.9, allowDeadExperts: false)
        let summary = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: fixture.outDir.path, calibrationSteps: 6, skipVerify: false, verifyOptions: opts
        ))
        #expect(summary.schemaVersion == 4 && summary.architecture == "TS-LAJEPA-MoE-v4")
        #expect(!summary.requiresExternalAdapters && summary.teacherCount == 2 && summary.routedExpertCount == 4)
        #expect(summary.layerCount == 2 && summary.calibrationSteps == 6)
        #expect(summary.maxBiasResidual <= 1e-4 && summary.totalDeadExperts == 0)
        #expect(summary.verificationStatus == "passed" && summary.verificationPassed)
        #expect(try #require(summary.maxTeacherParityDiff) <= 1e-4)
        #expect(FileManager.default.fileExists(atPath: summary.outputManifestPath))
        #expect(!FileManager.default.fileExists(atPath: fixture.outDir.appending(path: SolverDomainAdapterMerger.configFilename).path))

        let summaryJSON = try SolverBTXCLIHelpers.encodeJSON(summary)
        #expect(try JSONDecoder().decode(SolverBTXUpcycleSummary.self, from: summaryJSON) == summary)
        let rawSummary = try #require(try JSONSerialization.jsonObject(with: summaryJSON) as? [String: Any])
        #expect(rawSummary["schema_version"] as? Int == 4 && rawSummary["teacher_count"] as? Int == 2)
        #expect(rawSummary["verification_status"] as? String == "passed")
        #expect(rawSummary["output_manifest_path"] as? String == summary.outputManifestPath)

        let report = try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(
            checkpointPath: fixture.outDir.path, basePath: fixture.baseDir.path,
            teacherPaths: fixture.teachers.map(\.path), verifyOptions: opts
        ))
        #expect(report.passed && report.forwardFinite && report.shapesValid && report.biasValid)
        #expect(report.teacherParityChecked && report.teacherParityPassed && report.totalDeadExperts == 0)
        #expect(report.perLayerTelemetry.count == 2)

        let reportJSON = try SolverBTXCLIHelpers.encodeJSON(report)
        #expect(try JSONDecoder().decode(SolverV4VerifyReport.self, from: reportJSON) == report)
        let rawReport = try #require(try JSONSerialization.jsonObject(with: reportJSON) as? [String: Any])
        #expect(rawReport["teacher_parity_checked"] as? Bool == true && rawReport["total_dead_experts"] as? Int == 0)
    }
}

extension SolverBTXCLI1367Tests {
    @Test("v4-verify catches perturbed expert weights via zero-forgetting parity gate")
    func verifyFailsOnPerturbedTeacherWeight() throws {
        let root = try TrainingScratch.make()
        let fixture = try Self.makeFixture(root: root, expertCount: 4)
        _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: fixture.outDir.path, skipVerify: true
        ))
        let weightsURL = fixture.outDir.appending(path: SolverDualRouterV4Loader.defaultWeightsFilename)
        var arrays = try MLX.loadArrays(url: weightsURL)
        let key = "blocks.0.moe.switch_mlp.gate_proj.weight"
        arrays[key] = try #require(arrays[key]) + MLXArray(Float(0.25))
        try MLX.save(arrays: arrays, url: weightsURL)

        let report = try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(
            checkpointPath: fixture.outDir.path, basePath: fixture.baseDir.path,
            teacherPaths: fixture.teachers.map(\.path),
            verifyOptions: SolverBTXVerifyOptions(parityTolerance: 1e-4, allowDeadExperts: true)
        ))
        #expect(!report.passed && report.teacherParityChecked && !report.teacherParityPassed)
        #expect(try #require(report.maxTeacherParityDiff) > 0.1 && !report.failures.isEmpty)
    }

    @Test("btx-upcycle and v4-verify reject schema v3, legacy adapter manifests, missing files, and truncated safetensors")
    func rejectSchemaV3LegacyCorruptAndTruncated() throws {
        let root = try TrainingScratch.make()
        let fixture = try Self.makeFixture(root: root, expertCount: 4)
        _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: fixture.outDir.path, skipVerify: true
        ))

        let v3Dir = root.appending(path: "v3_dir")
        try FileManager.default.copyItem(at: fixture.outDir, to: v3Dir)
        let v3ManifestURL = v3Dir.appending(path: SolverDualRouterV4Loader.manifestFilename)
        let rawManifest = String(decoding: try Data(contentsOf: v3ManifestURL), as: UTF8.self)
        let downgraded = rawManifest.replacingOccurrences(of: "\"schema_version\" : 4", with: "\"schema_version\" : 3")
        #expect(downgraded != rawManifest)
        try Data(downgraded.utf8).write(to: v3ManifestURL, options: .atomic)
        #expect(throws: (any Error).self) {
            try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: v3Dir.path))
        }
        #expect(throws: (any Error).self) {
            try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: v3Dir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: root.appending(path: "out_bad_v3").path
            ))
        }

        let legacyDir = root.appending(path: "legacy_dir")
        try FileManager.default.copyItem(at: fixture.outDir, to: legacyDir)
        try Data("{}".utf8).write(to: legacyDir.appending(path: SolverDomainAdapterMerger.configFilename), options: .atomic)
        #expect(throws: TSV4CheckpointError.unexpectedExternalAdapters(schemaVersion: 4)) {
            try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: legacyDir.path))
        }

        let truncatedDir = root.appending(path: "truncated_dir")
        try FileManager.default.copyItem(at: fixture.outDir, to: truncatedDir)
        try Data([0x01, 0x02, 0x03, 0x04]).write(
            to: truncatedDir.appending(path: SolverDualRouterV4Loader.defaultWeightsFilename), options: .atomic
        )
        #expect(throws: (any Error).self) {
            try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: truncatedDir.path))
        }

        let missingDir = root.appending(path: "does_not_exist")
        do {
            _ = try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: missingDir.path))
            Issue.record("Expected ValidationError for missing directory")
        } catch let err as ValidationError {
            #expect(String(describing: err).contains("Unable to open checkpoint directory"))
        }
    }
}

extension SolverBTXCLI1367Tests {
    @Test("v4-verify detects non-finite weights, Router 2 dead experts, and rejects invalid CLI flags")
    func detectNonFiniteDeadExpertsAndInvalidFlags() throws {
        let root = try TrainingScratch.make()
        let fixture = try Self.makeFixture(root: root, expertCount: 4)
        _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: fixture.outDir.path, skipVerify: true
        ))

        let nanDir = root.appending(path: "nan_dir")
        try FileManager.default.copyItem(at: fixture.outDir, to: nanDir)
        let nanWeightsURL = nanDir.appending(path: SolverDualRouterV4Loader.defaultWeightsFilename)
        var nanArrays = try MLX.loadArrays(url: nanWeightsURL)
        let biasKey = "blocks.0.moe.router_load_bias"
        nanArrays[biasKey] = MLXArray([Float.nan, 0, 0, 0])
        try MLX.save(arrays: nanArrays, url: nanWeightsURL)
        #expect(throws: TSV4CheckpointError.nonFiniteTensor(biasKey)) {
            try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: nanDir.path))
        }

        let deadDir = root.appending(path: "dead_dir")
        let deadCfg = Self.tinyConfig(condLayers: 1, expertCount: 4)
        let deadModel = SolverDualRouterV4Model(config: deadCfg, seed: 5)
        let d = deadCfg.latentDimensions
        deadModel.blocks[0].moe.gate.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([4, d], dtype: .float32)])
        )
        deadModel.macroRouter.slotBiasProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([4, deadCfg.macroFamilyCount], dtype: .float32)])
        )
        deadModel.blocks[0].moe.setLoadBias([0.5, 0.5, -0.5, -0.5])
        try SolverDualRouterV4Loader.save(model: deadModel, to: deadDir)
        let deadReport = try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(checkpointPath: deadDir.path))
        #expect(!deadReport.passed && deadReport.totalDeadExperts == 2)
        let allowedReport = try SolverCommand.V4VerifySubcommand.execute(SolverV4VerifyRequest(
            checkpointPath: deadDir.path, verifyOptions: SolverBTXVerifyOptions(allowDeadExperts: true)
        ))
        #expect(allowedReport.passed && allowedReport.totalDeadExperts == 2)

        #expect(throws: Error.self) {
            try SolverCommand.BTXUpcycleSubcommand.parse(["--base", fixture.baseDir.path, "--output", fixture.outDir.path])
        }
        #expect(throws: Error.self) {
            try SolverCommand.V4VerifySubcommand.parse(["--checkpoint", fixture.outDir.path, "--base", fixture.baseDir.path])
        }
        #expect(throws: Error.self) {
            try SolverCommand.V4VerifySubcommand.parse(["--checkpoint", "../escape"])
        }
        #expect(throws: ValidationError.self) {
            try SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: fixture.outDir.path, calibrationSteps: -1
            ).validate()
        }
        #expect(throws: ValidationError.self) {
            try SolverBTXVerifyOptions(parityTolerance: 0).validate()
        }
        #expect(throws: ValidationError.self) {
            try SolverBTXVerifyOptions(balanceTolerance: 1.5).validate()
        }
        #expect(throws: ValidationError.self) {
            try SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: fixture.outDir.path, calibrationSteps: 10_001
            ).validate()
        }
        let tightBalance = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: root.appending(path: "out_tight").path,
            verifyOptions: SolverBTXVerifyOptions(balanceTolerance: 0.0001)
        ))
        #expect(!tightBalance.verificationPassed && tightBalance.verificationStatus == "failed")
    }

    @Test("btx-upcycle rejects output aliasing teachers, ancestors, descendants, or non-empty dirs while preserving sentinels")
    func rejectUnsafeOutputOverlapAndNonEmptyDirs() throws {
        let root = try TrainingScratch.make()
        let fixture = try Self.makeFixture(root: root, expertCount: 4)
        let sentinel = root.appending(path: "sentinel.txt")
        try Data("keep".utf8).write(to: sentinel)

        let teacherAlias = fixture.teachers[0]
        #expect(throws: ValidationError.self) {
            _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: teacherAlias.path, skipVerify: true
            ))
        }
        #expect(FileManager.default.fileExists(atPath: teacherAlias.appending(path: SolverBTXCLIHelpers.adapterSpecFilename).path))

        #expect(throws: ValidationError.self) {
            _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: root.path, skipVerify: true
            ))
        }
        #expect((try? String(contentsOf: sentinel, encoding: .utf8)) == "keep")
        #expect(FileManager.default.fileExists(atPath: fixture.baseDir.appending(path: SolverDualRouterV4Loader.manifestFilename).path))

        let insideBase = fixture.baseDir.appending(path: "nested_out")
        #expect(throws: ValidationError.self) {
            _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: insideBase.path, skipVerify: true
            ))
        }

        let insideTeacher = fixture.teachers[1].appending(path: "nested_out")
        #expect(throws: ValidationError.self) {
            _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: insideTeacher.path, skipVerify: true
            ))
        }

        let nonEmpty = root.appending(path: "non_empty_out")
        try FileManager.default.createDirectory(at: nonEmpty, withIntermediateDirectories: true)
        let outSentinel = nonEmpty.appending(path: "existing.txt")
        try Data("do-not-delete".utf8).write(to: outSentinel)
        #expect(throws: ValidationError.self) {
            _ = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
                basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
                outputPath: nonEmpty.path, skipVerify: true
            ))
        }
        #expect((try? String(contentsOf: outSentinel, encoding: .utf8)) == "do-not-delete")

        let emptyOut = root.appending(path: "empty_out")
        try FileManager.default.createDirectory(at: emptyOut, withIntermediateDirectories: true)
        let ok = try SolverCommand.BTXUpcycleSubcommand.execute(SolverBTXUpcycleRequest(
            basePath: fixture.baseDir.path, teacherPaths: fixture.teachers.map(\.path),
            outputPath: emptyOut.path, skipVerify: true
        ))
        #expect(ok.verificationPassed && FileManager.default.fileExists(atPath: ok.outputManifestPath))
    }
}
