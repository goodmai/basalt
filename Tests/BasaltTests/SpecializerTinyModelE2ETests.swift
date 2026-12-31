import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI

@Suite("Specializer TinyModel(.qwen3) end-to-end promotion, sealed-test invariance, and baseline retention (#1658)", .serialized)
struct SpecializerTinyModelE2ETests {
    private static func makeConsistentRecords(count: Int = 20, testTarget: String = "Answer is blue.") -> [SpecializerRecord] {
        (0 ..< count).map { i in
            let isSealedTest = i >= count - 4
            var rec = SpecializerRecord(
                rowIndex: i,
                prompt: "Item \(i) color?",
                target: isSealedTest ? testTarget : "Answer is blue.",
                label: "blue",
                groupKey: "grp_\(i)"
            )
            rec.preassignedSplit = isSealedTest ? "test" : nil
            return rec
        }
    }

    private static func makeConflictingValidationRecords(count: Int = 20) throws -> [SpecializerRecord] {
        let base = (0 ..< count).map { i -> SpecializerRecord in
            let isSealedTest = i >= count - 4
            var rec = SpecializerRecord(
                rowIndex: i, prompt: "Query \(i)?", target: "placeholder_\(i)", label: "A", groupKey: "cgrp_\(i)"
            )
            rec.preassignedSplit = isSealedTest ? "test" : nil
            return rec
        }
        var opts = SplitExecutionOptions()
        opts.seed = 42
        opts.groupColumn = "group_id"
        let preview = try CorpusSplitter.split(records: base, options: opts)
        let trainIDs = Set(preview.manifest.admittedTrainIDs)
        return (0 ..< count).map { i in
            let isSealedTest = i >= count - 4
            let id = "row_\(i)"
            let isTrain = trainIDs.contains(id)
            var rec = SpecializerRecord(
                rowIndex: i,
                prompt: isTrain ? "Alpha \(i):" : "Omega \(i):",
                target: isTrain ? String(repeating: "a", count: 40) : "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcd",
                label: isTrain ? "A" : "B",
                groupKey: "cgrp_\(i)"
            )
            rec.preassignedSplit = isSealedTest ? "test" : nil
            return rec
        }
    }

    private struct RunOptions {
        let iterations: Int
        let learningRate: Float
        let method: AdapterMethod
    }

    private static func makePipelineInputs(
        runID: String,
        records: [SpecializerRecord],
        scratch: URL,
        options: RunOptions
    ) throws -> (SpecializerGPUInput, SpecializerRunContext, URL, URL) {
        let stagingDir = scratch.appendingPathComponent("stage-\(runID)", isDirectory: true)
        let outDir = scratch.appendingPathComponent("out-\(runID)", isDirectory: true)
        let reportFile = scratch.appendingPathComponent("report-\(runID).json")
        let opts = try SpecializerTrainingOptions.parse(["--specialize", "--specialize-report-out", reportFile.path])
        let config = try opts.buildConfiguration(seed: 42, maxSeqLen: 128)
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "local-specializer", maxRows: records.count))
        req.method = options.method
        req.iterations = options.iterations
        req.batchSize = 2
        req.learningRate = options.learningRate
        req.maxSeqLen = 128
        req.checkpointEvery = 0
        req.applyOverlay = false
        req.output = stagingDir.path
        let input = SpecializerGPUInput(
            runID: runID, modelID: "tiny-qwen3", modelPath: scratch.path, rawRecords: records,
            detectedGroup: "group_id", baseLR: options.learningRate, request: req, config: config, stagingDir: stagingDir
        )
        let ctx = SpecializerRunContext(
            runID: runID, modelPath: scratch.path, dataset: "local-specializer", iterations: options.iterations,
            output: outDir.path, options: opts, config: config, stagingDirectory: stagingDir.path
        )
        return (input, ctx, outDir, reportFile)
    }

    private static func assertFiniteReceipts(_ receipts: SpecializerStageReceipts, expectedGroups: Int, expectedTestCount: Int) throws {
        let split = try #require(receipts.splitSummary)
        #expect(split.trainCount > 0 && split.validationCount > 0 && split.testCount == expectedTestCount)
        #expect(split.overlapCount == 0 && split.independentGroupCount == expectedGroups && split.externalHoldoutPreserved)
        let val = try #require(receipts.validationSelectionComparison)
        let sealed = try #require(receipts.sealedComparison)
        let ci = try #require(receipts.bootstrapCI)
        #expect(val.baseline.isFinite && val.candidate.isFinite && val.orientedDelta.isFinite)
        #expect(sealed.baseline.isFinite && sealed.candidate.isFinite && sealed.orientedDelta.isFinite)
        #expect(ci.ciLower.isFinite && ci.ciUpper.isFinite && ci.validDrawCount == ci.draws && ci.independentGroupCount == expectedTestCount)
    }

    @Test("TinyModel(.qwen3) promotes improved adapter, keeps base weights intact, and keeps validation selection invariant to sealed test targets")
    func tinyModelPromotionAndSealedTestInvariance() async throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("spec-e2e-prom-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine1 = try await TinyModel.engine(.qwen3)
        let container1 = try #require(await engine1.container)
        let before1 = await DistillTests.baseWeights(container1)
        let (in1, ctx1, out1, rep1) = try Self.makePipelineInputs(
            runID: "e2e-prom-1", records: Self.makeConsistentRecords(testTarget: "Answer is blue."),
            scratch: scratch, options: RunOptions(iterations: 8, learningRate: 2e-2, method: .ia3(IA3Config()))
        )
        let r1 = try await TrainSubcommand.executeSpecializedPipeline(
            engine: engine1, input: in1, ctx: ctx1, sampler: CorpusTrainingFixture.stableSample
        )
        try Self.assertFiniteReceipts(r1, expectedGroups: 20, expectedTestCount: 4)
        #expect(r1.testUnsealed && !r1.retainedBaseline && (r1.validationSelectionComparison?.orientedDelta ?? 0) > 0)
        #expect(FileManager.default.fileExists(atPath: out1.appendingPathComponent("adapters.safetensors").path))
        #expect(FileManager.default.fileExists(atPath: out1.appendingPathComponent("specializer-receipts.json").path))
        #expect(FileManager.default.fileExists(atPath: rep1.path) && !FileManager.default.fileExists(atPath: in1.stagingDir.path))
        #expect(await DistillTests.baseWeights(container1) == before1)

        let engine2 = try await TinyModel.engine(.qwen3)
        let container2 = try #require(await engine2.container)
        let before2 = await DistillTests.baseWeights(container2)
        let (in2, ctx2, _, _) = try Self.makePipelineInputs(
            runID: "e2e-prom-2", records: Self.makeConsistentRecords(testTarget: "Completely mutated sealed answer 98765."),
            scratch: scratch, options: RunOptions(iterations: 8, learningRate: 2e-2, method: .ia3(IA3Config()))
        )
        let r2 = try await TrainSubcommand.executeSpecializedPipeline(
            engine: engine2, input: in2, ctx: ctx2, sampler: CorpusTrainingFixture.stableSample
        )
        try Self.assertFiniteReceipts(r2, expectedGroups: 20, expectedTestCount: 4)
        #expect(r2.plan == r1.plan && r2.retainedBaseline == r1.retainedBaseline)
        #expect(r2.splitSummary?.validationSHA256 == r1.splitSummary?.validationSHA256)
        #expect(r2.splitSummary?.holdoutSHA256 != r1.splitSummary?.holdoutSHA256)
        #expect(r2.sealedComparison?.baseline != r1.sealedComparison?.baseline)
        #expect(abs((r2.validationSelectionComparison?.baseline ?? 0) - (r1.validationSelectionComparison?.baseline ?? 0)) < 1e-4)
        #expect(abs((r2.validationSelectionComparison?.candidate ?? 0) - (r1.validationSelectionComparison?.candidate ?? 0)) < 1e-4)
        #expect(await DistillTests.baseWeights(container2) == before2)

        let scopedExpiresAt = try await engine1.withScopedStagedAdapter(adapterDirectory: out1, request: in1.request) { $0.expiresAt }
        #expect(scopedExpiresAt == nil)
        let pubVerdict = try await engine1.applyAdapter(.directory(out1.path), gate: nil)
        let pubOverlay = try #require(pubVerdict.overlay)
        #expect(pubOverlay.expiresAt != nil)
        try await engine1.undo(pubOverlay.id)
        #expect(await DistillTests.baseWeights(container1) == before1)
    }

    @Test("TinyModel(.qwen3) retains baseline, discards staged adapter, writes 0600 receipts, and leaves base weights untouched when validation regresses")
    func tinyModelBaselineRetention() async throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("spec-e2e-ret-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)
        let conflictRecords = try Self.makeConflictingValidationRecords()
        let (input, ctx, outDir, reportFile) = try Self.makePipelineInputs(
            runID: "e2e-retain", records: conflictRecords,
            scratch: scratch, options: RunOptions(iterations: 12, learningRate: 5e-2, method: .ia3(IA3Config()))
        )
        let receipts = try await TrainSubcommand.executeSpecializedPipeline(
            engine: engine, input: input, ctx: ctx, sampler: CorpusTrainingFixture.stableSample
        )
        try Self.assertFiniteReceipts(receipts, expectedGroups: 20, expectedTestCount: 4)
        let manifest = try #require(receipts.manifest)
        let byID = Dictionary(uniqueKeysWithValues: conflictRecords.map { ($0.exampleID, $0) })
        #expect(manifest.admittedTrainIDs.allSatisfy { byID[$0]?.label == "A" })
        #expect(manifest.admittedValidationIDs.allSatisfy { byID[$0]?.label == "B" })
        let valComp = try #require(receipts.validationSelectionComparison)
        #expect(receipts.testUnsealed && receipts.retainedBaseline && valComp.retainedBaseline && valComp.orientedDelta < 0)
        #expect(!FileManager.default.fileExists(atPath: input.stagingDir.path) && !FileManager.default.fileExists(atPath: outDir.path))
        #expect(FileManager.default.fileExists(atPath: reportFile.path))
        let attrs = try FileManager.default.attributesOfItem(atPath: reportFile.path)
        #expect((attrs[.posixPermissions] as? NSNumber)?.intValue == 0o600)
        let persisted = try JSONDecoder().decode(SpecializerStageReceipts.self, from: Data(contentsOf: reportFile))
        #expect(persisted.retainedBaseline && persisted.testUnsealed && persisted.sealedComparison != nil)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)
    }
}
