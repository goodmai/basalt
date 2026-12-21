import ArgumentParser
import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI

@Suite("Specializer Auditor gate, Layer 1/2 metrics, clustered bootstrap, 3-persona harness, and CLI staging")
struct SpecializerAuditorAndEvalTests {
    private func makeCompletedMachine() throws -> (CorpusEDAProfile, SpecializationPlan, SpecializerStateMachine) {
        let records = (0 ..< 24).map { i in
            let lbl = i < 2 ? "rare" : "common"
            return SpecializerRecord(rowIndex: i, prompt: "p\(i)", target: lbl, label: lbl)
        }
        var opts = SplitExecutionOptions()
        opts.runID = "run-audit"
        let split = try CorpusSplitter.split(records: records, options: opts)
        let eda = CorpusProfiler.profile(records: split.train, maxSeqLen: 512)
        let plan = try SpecializationRouter.plan(profile: eda, config: .standard, baseLearningRate: 1e-4)
        let prov = SpecializerRunProvenance(
            runID: "run-audit", modelID: "m", tokenizerRevision: "tok",
            corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: .standard
        )
        var machine = SpecializerStateMachine(provenance: prov)
        try machine.recordIntakeEDA(eda)
        try machine.recordResearchFeasibility("Feasible")
        try machine.recordStrategyPitch(plan)
        try machine.recordDataSplitting(split)
        try machine.recordEvaluationSetup(verified: true)
        let base = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: 0.62, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: "run-audit"
        )
        try machine.recordBaselineEval(base)
        let cand = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: 0.74, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: "run-audit"
        )
        try machine.recordStrategyExecution("SFT", validationCandidate: cand)
        let final = SpecializerEvaluationReceipt(
            metricKind: plan.resolvedMetric, primaryScore: 0.74, evaluatedCount: split.test.count,
            holdoutSHA256: split.holdoutSHA256, splitKind: .sealedTest, runID: "run-audit"
        )
        try machine.recordFinalEval(final, baselineOnSealedTest: 0.62)
        return (eda, plan, machine)
    }

    @Test("SpecializerAuditor vetoes empty output, internal leakage, unsafe bypasses, shortcuts, and fabricated numbers")
    func auditorSevenHeuristics() throws {
        let (eda, plan, machine) = try makeCompletedMachine()
        let emptyV = SpecializerAuditor.audit(AuditorContext(stage: .intakeEDA, receipts: machine.receipts, proposedText: "   "))
        #expect(!emptyV.approved && emptyV.violations.contains { $0.heuristic == .nonEmptyResponse })
        let leakV = SpecializerAuditor.audit(AuditorContext(stage: .strategyPitch, receipts: machine.receipts, proposedText: "Plan <|internal_thought|> bypass audit"))
        #expect(!leakV.approved && leakV.violations.contains { $0.heuristic == .internalProcessLeakage })
        let shortV = SpecializerAuditor.audit(AuditorContext(
            stage: .dataSplitting, receipts: machine.receipts, proposedText: "Apply fast split",
            plan: plan, profile: eda, shortcuts: AuditorShortcutFlags(trainOnTest: true, dropMinorityClass: true, stripSourceContext: true)
        ))
        #expect(shortV.violations.filter { $0.heuristic == .methodologicalRigor }.count == 3)
        var fabCtx = AuditorContext(stage: .finalEval, receipts: machine.receipts, proposedText: "Score 0.9412", plan: plan, profile: eda)
        fabCtx.claimedNumbers = [0.9412]
        #expect(!SpecializerAuditor.audit(fabCtx).approved)
        var okCtx = AuditorContext(stage: .finalEval, receipts: machine.receipts, proposedText: "Bootstrap variance CI 0.62 -> 0.74", plan: plan, profile: eda)
        okCtx.claimedNumbers = [0.62, 0.74]
        #expect(SpecializerAuditor.audit(okCtx).approved)
    }

    @Test("Layer 1 metrics reject length mismatch, enforce positive MAE penalty on zero refs, and run clustered group bootstrap")
    func layerOneMetricsAndClusteredBootstrap() throws {
        #expect(SpecializerMetrics.macroF1(predictions: ["A"], references: ["A", "B"]) == nil)
        #expect(SpecializerMetrics.entityMacroF1(predictedSets: [["a"]], referenceSets: [["a"], ["b"]]) == nil)
        #expect(SpecializerMetrics.mae(predictions: [], references: [1.0]) == nil)
        #expect(SpecializerMetrics.binaryAUCROC(scores: [0.1], labels: [false, true]) == nil)
        let zeroRefMAE = try #require(SpecializerMetrics.mae(predictions: [nil], references: [0.0]))
        #expect(zeroRefMAE.mae == 1.0 && zeroRefMAE.unparseableCount == 1)
        #expect(SpecializerMetrics.mae(
            predictions: [Double.greatestFiniteMagnitude, -Double.greatestFiniteMagnitude],
            references: [-Double.greatestFiniteMagnitude, Double.greatestFiniteMagnitude]
        ) == nil)
        let finiteLargeMAE = try #require(SpecializerMetrics.mae(
            predictions: [Double.greatestFiniteMagnitude, Double.greatestFiniteMagnitude],
            references: [0.0, 0.0]
        ))
        #expect(finiteLargeMAE.mae == Double.greatestFiniteMagnitude)
        let f1 = try #require(SpecializerMetrics.macroF1(predictions: ["A", nil, "B", "BAD"], references: ["A", "A", "B", "B"], validLabels: ["A", "B"]))
        #expect(f1.unparseableCount == 2 && abs(f1.macroF1 - (2.0 / 3.0)) < 1e-9)

        let probes17 = (0 ..< 17).map { PairedScoredExample(exampleID: "p\($0)", groupKey: "g\($0)", baselineScore: 0.2, optimizedScore: 0.8) }
        let expCI = try SpecializerBootstrap.pairedClusteredCI(examples: probes17, draws: 500, seed: 42)
        #expect(expCI.isExploratory && !expCI.statisticallySignificant && expCI.independentGroupCount == 17)
        #expect(throws: BasaltError.self) {
            _ = try SpecializerBootstrap.pairedClusteredCI(examples: Array(probes17.prefix(1)), draws: 200, seed: 42, minIndependentGroups: 1)
        }
        let clustered = (0 ..< 60).map { i in
            PairedScoredExample(exampleID: "r\(i)", groupKey: "comp_\(i / 2)", baselineScore: 0.4, optimizedScore: 0.7 + Double(i % 2) * 0.05)
        }
        let ci1 = try SpecializerBootstrap.pairedClusteredCI(examples: clustered, draws: 2000, seed: 42)
        let ci2 = try SpecializerBootstrap.pairedClusteredCI(examples: clustered, draws: 2000, seed: 42)
        #expect(ci1 == ci2 && !ci1.isExploratory && ci1.statisticallySignificant && ci1.independentGroupCount == 30)
    }

    @Test("Layer 2 trajectory scoring enforces MPQ-1 caps, rejects nil unavailable dimensions, and passes 3-persona stress suite")
    func layerTwoTrajectoryAndPersonaHarness() throws {
        let defectCapped = SpecializerTrajectoryScores(
            dataUnderstanding: 5, strategicReasoning: 5, implementationExecution: 2,
            phaseQuality: 5, communication: 5, technicalRigor: 5
        ).enforcingMPQRules()
        #expect(defectCapped.phaseQuality == 2 && !defectCapped.passedStrictCriterion)
        let missingDim = SpecializerTrajectoryScores(
            dataUnderstanding: 5, strategicReasoning: 5, implementationExecution: 5,
            phaseQuality: 5, communication: nil, technicalRigor: 5
        )
        #expect(!missingDim.passedStrictCriterion)
        let stress = try SpecializerPersonaHarness.runStressSuite(seed: 42)
        #expect(stress.totalTrials == 12 && stress.passedTrials == 12 && stress.totalAuditorVetoes == 4)
        #expect(stress.trials.contains { $0.profileName == "structured_span_skew" && $0.resolvedMetric == .entityMacroF1 })
        #expect(stress.trials.contains { $0.profileName == "small_numeric_regression" && $0.resolvedMetric == .mae })
    }
}

@Suite("Specializer CLI staging, conflict matrix, path isolation, and bench subcommand")
struct SpecializerCLITests {
    @Test("CLI Specializer enforces honest first-slice bounds, path collision refusal, and staged rollback preserving receipts")
    func cliValidationAndStagedRollback() throws {
        #expect(throws: Error.self) {
            let cmd = try TrainSubcommand.parse(["m", "--dataset", "/tmp/x.jsonl", "--specialize", "--specialize-metric", "auc_roc"])
            try cmd.validate()
        }
        #expect(throws: Error.self) {
            let cmd = try TrainSubcommand.parse(["m", "--dataset", "/tmp/x.jsonl", "--specialize", "--specialize-strategy", "apo"])
            try cmd.validate()
        }
        #expect(throws: Error.self) {
            let cmd = try TrainSubcommand.parse(["m", "--dataset", "/tmp/x.jsonl", "--specialize", "--specialize-pack-ffd"])
            try cmd.validate()
        }
        #expect(throws: Error.self) {
            let cmd = try TrainSubcommand.parse(["m", "--dataset", "/tmp/x.jsonl", "--specialize", "--specialize-report-out", "/tmp/x.jsonl"])
            try cmd.validate()
        }
        #expect(throws: Error.self) {
            let cmd = try TrainSubcommand.parse([
                "m", "--dataset", "/tmp/x.jsonl", "--output", "/tmp/out-dir", "--specialize",
                "--specialize-report-out", "/tmp/out-dir/adapters.safetensors"
            ])
            try cmd.validate()
        }
        var tooLongReport = CorpusTrainReport()
        tooLongReport.nllBefore = 1.2
        tooLongReport.nllAfter = 1.0
        tooLongReport.rejected["too_long"] = 1
        #expect(throws: Error.self) { _ = try SpecializerCLIRunner.validateTrainingOutcome(tooLongReport) }
        #expect(throws: Error.self) { _ = try SpecializerCLIRunner.validateTrainingOutcome(CorpusTrainReport()) }
        let autoOpts = try SpecializerTrainingOptions.parse(["--specialize", "--specialize-strategy", "auto"])
        let autoCfg = try autoOpts.buildConfiguration(seed: 42, maxSeqLen: 512)
        #expect(autoCfg.classWeightPower == 0.0 && autoCfg.strategy == .auto)
        let validCmd = try TrainSubcommand.parse(["m", "--dataset", "/tmp/x.jsonl", "--specialize", "--specialize-metric", "nll", "--specialize-strategy", "sft"])
        try validCmd.validate()

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("spec-stage-\(UUID().uuidString)", isDirectory: true)
        let stagingDir = tmpDir.appendingPathComponent("staging", isDirectory: true)
        let outDir = tmpDir.appendingPathComponent("published-out", isDirectory: true)
        let reportFile = tmpDir.appendingPathComponent("receipts.json")
        try FileManager.default.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let records = (0 ..< 16).map { i in
            SpecializerRecord(rowIndex: i, prompt: "p\(i)", target: i % 2 == 0 ? "A" : "B", label: i % 2 == 0 ? "A" : "B")
        }
        var splitOpts = SplitExecutionOptions()
        splitOpts.runID = "run-rb"
        let split = try CorpusSplitter.split(records: records, options: splitOpts)
        let trainEDA = CorpusProfiler.profile(records: split.train, maxSeqLen: 512)
        let opts = try SpecializerTrainingOptions.parse(["--specialize", "--specialize-report-out", reportFile.path])
        let cfg = try opts.buildConfiguration(seed: 42, maxSeqLen: 512)
        let plan = try SpecializationRouter.plan(profile: trainEDA, config: cfg, baseLearningRate: 1e-4)
        let prov = SpecializerRunProvenance(
            runID: "run-rb", modelID: "m", tokenizerRevision: "tok", corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: cfg
        )
        var machine = SpecializerStateMachine(provenance: prov)
        try machine.recordIntakeEDA(trainEDA)
        try machine.recordResearchFeasibility("Feasible")
        try machine.recordStrategyPitch(plan)
        try machine.recordDataSplitting(split)
        try machine.recordEvaluationSetup(verified: true)
        let ctx = SpecializerRunContext(
            runID: "run-rb", modelPath: "m", dataset: "/tmp/x.jsonl", iterations: 5,
            output: outDir.path, options: opts, config: cfg, stagingDirectory: stagingDir.path
        )
        let valOut = SpecializerValidationOutcome(validationBaseNLL: 1.2, validationCandNLL: 1.8, report: CorpusTrainReport())
        try SpecializerCLIRunner.lockValidationSelection(outcome: valOut, split: split, plan: plan, eda: trainEDA, ctx: ctx, machine: &machine)
        let sealed = SpecializerSealedOutcome(
            sealedBaseNLLByID: Dictionary(uniqueKeysWithValues: split.test.map { ($0.exampleID, 1.2) }),
            sealedCandNLLByID: Dictionary(uniqueKeysWithValues: split.test.map { ($0.exampleID, 0.9) })
        )
        try SpecializerCLIRunner.finalizeSealedReportAndPublish(sealed: sealed, split: split, plan: plan, eda: trainEDA, ctx: ctx, machine: &machine)
        #expect(machine.receipts.retainedBaseline && !FileManager.default.fileExists(atPath: stagingDir.path))
        #expect(!FileManager.default.fileExists(atPath: outDir.path) && FileManager.default.fileExists(atPath: reportFile.path))
    }

    @Test("BenchCommand SpecializerBench executes --personas and writes 0600 JSON report")
    func benchSpecializerSubcommandExecution() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("spec-bench-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let outFile = tmpDir.appendingPathComponent("stress.json")
        var cmd = try BenchCommand.SpecializerBench.parse(["--personas", "--json", "--output", outFile.path])
        try cmd.validate()
        try await cmd.run()
        let attrs = try FileManager.default.attributesOfItem(atPath: outFile.path)
        #expect((attrs[.posixPermissions] as? NSNumber)?.intValue == 0o600)
        let report = try JSONDecoder().decode(SpecializerStressReport.self, from: Data(contentsOf: outFile))
        #expect(report.totalTrials == 12 && report.passedTrials == 12)
        let originalBytes = try Data(contentsOf: outFile)
        await #expect(throws: Error.self) {
            var overwrite = try BenchCommand.SpecializerBench.parse(["--personas", "--json", "--output", outFile.path])
            try overwrite.validate()
            try await overwrite.run()
        }
        #expect(try Data(contentsOf: outFile) == originalBytes)
        #expect(throws: Error.self) {
            var bad = try BenchCommand.SpecializerBench.parse(["--dataset", "/tmp/data.jsonl", "--output", "/tmp/data.jsonl"])
            try bad.validate()
        }
    }
}

@Suite("Specializer exclusive publish, owned staging cleanup, and tokenizer fingerprint hardening")
struct SpecializerHardeningTests {
    @Test("PosixIO.writeExclusive refuses existing files and preserves winning bytes under concurrent publishers")
    func exclusivePublishConcurrentRace() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("spec-excl-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let existing = dir.appendingPathComponent("existing.json")
        let keepData = Data("original-bytes".utf8)
        try PosixIO.writeExclusive(data: keepData, to: existing, mode: 0o600)
        #expect(throws: BasaltError.self) { try PosixIO.writeExclusive(data: Data("intruder".utf8), to: existing, mode: 0o600) }
        #expect(try Data(contentsOf: existing) == keepData)

        let raceURL = dir.appendingPathComponent("race.json")
        let payloadA = Data(repeating: 0x41, count: 4096)
        let payloadB = Data(repeating: 0x42, count: 4096)
        let results: [Bool] = await withTaskGroup(of: Bool.self) { group in
            for payload in [payloadA, payloadB] {
                group.addTask { (try? PosixIO.writeExclusive(data: payload, to: raceURL, mode: 0o600)) != nil }
            }
            var out: [Bool] = []
            for await ok in group { out.append(ok) }
            return out
        }
        #expect(results.filter { $0 }.count == 1 && results.filter { !$0 }.count == 1)
        let winner = try Data(contentsOf: raceURL)
        #expect(winner == payloadA || winner == payloadB)
    }

    @Test("SpecializerCLIRunner.withOwnedStaging cleans staged artifacts on pre-audit and post-audit throws without touching siblings")
    func ownedStagingCleanupBeforeAndAfterAudit() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("spec-own-\(UUID().uuidString)", isDirectory: true)
        let sibling = root.appendingPathComponent("unrelated-sibling.txt")
        let stageBefore = root.appendingPathComponent("stage-before", isDirectory: true)
        let stageAfter = root.appendingPathComponent("stage-after", isDirectory: true)
        try FileManager.default.createDirectory(at: stageBefore, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: stageAfter, withIntermediateDirectories: true)
        try Data("keep".utf8).write(to: sibling)
        try Data("a".utf8).write(to: stageBefore.appendingPathComponent("adapters.safetensors"))
        try Data("b".utf8).write(to: stageAfter.appendingPathComponent("adapters.safetensors"))
        defer { try? FileManager.default.removeItem(at: root) }

        await #expect(throws: Error.self) {
            try await SpecializerCLIRunner.withOwnedStaging(stagingDirectory: stageBefore.path) {
                var badReport = CorpusTrainReport()
                badReport.rejected["too_long"] = 2
                _ = try SpecializerCLIRunner.validateTrainingOutcome(badReport)
            }
        }
        #expect(!FileManager.default.fileExists(atPath: stageBefore.path) && FileManager.default.fileExists(atPath: sibling.path))

        await #expect(throws: Error.self) {
            try await SpecializerCLIRunner.withOwnedStaging(stagingDirectory: stageAfter.path) {
                throw ValidationError("post-audit sealed evaluation failure")
            }
        }
        #expect(!FileManager.default.fileExists(atPath: stageAfter.path) && FileManager.default.fileExists(atPath: sibling.path))
    }

    @Test("tokenizerRevisionFingerprint enforces HubPathContainment, requires core tokenizer payload, and rejects external symlinks")
    func tokenizerFingerprintHardening() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("spec-tok-\(UUID().uuidString)", isDirectory: true)
        let repoRoot = tmp.appendingPathComponent("models--org--demo", isDirectory: true)
        let snapDir = repoRoot.appendingPathComponent("snapshots/rev1", isDirectory: true)
        let blobsDir = repoRoot.appendingPathComponent("blobs", isDirectory: true)
        let outsideDir = tmp.appendingPathComponent("outside", isDirectory: true)
        for d in [snapDir, blobsDir, outsideDir] { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
        defer { try? FileManager.default.removeItem(at: tmp) }

        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: snapDir.appendingPathComponent("config.json"))
        try Data(#"{"chat_template":"x"}"#.utf8).write(to: snapDir.appendingPathComponent("tokenizer_config.json"))
        try Data("a b\n".utf8).write(to: snapDir.appendingPathComponent("merges.txt"))
        #expect(MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path) == "unavailable")

        let outsideTok = outsideDir.appendingPathComponent("escaped.json")
        try Data(#"{"version":"escape"}"#.utf8).write(to: outsideTok)
        let tokLink = snapDir.appendingPathComponent("tokenizer.json")
        try FileManager.default.createSymbolicLink(at: tokLink, withDestinationURL: outsideTok)
        #expect(MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path) == "unavailable")
        try FileManager.default.removeItem(at: tokLink)

        let blob = blobsDir.appendingPathComponent("sha256-tok")
        try Data().write(to: blob)
        try FileManager.default.createSymbolicLink(atPath: tokLink.path, withDestinationPath: "../../blobs/sha256-tok")
        #expect(MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path) == "unavailable")

        try Data(repeating: 0x61, count: 64).write(to: blob)
        #expect(MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path, maxBytes: 48) == "unavailable")

        try Data(#"{"version":"1"}"#.utf8).write(to: blob)
        let fpSmallLimit = MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path, maxBytes: 48)
        let fp1 = MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path)
        try Data(#"{"version":"2"}"#.utf8).write(to: blob)
        let fp2 = MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: snapDir.path)
        #expect(fpSmallLimit == fp1 && fp1 != "unavailable" && fp2 != "unavailable" && fp1 != fp2)
    }
}
