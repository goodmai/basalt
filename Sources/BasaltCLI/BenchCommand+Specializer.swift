import ArgumentParser
import BasaltCore
import Foundation

struct SpecializerCorpusAuditOutput: Sendable, Codable, Equatable {
    let profile: CorpusEDAProfile
    let plan: SpecializationPlan
    let splitSummary: SplitReceiptSummary
    let auditorVerdict: AuditorVerdict
}

extension BenchCommand {
    struct SpecializerBench: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "specializer",
            abstract: "Audit a local JSONL corpus with the arXiv:2612.25603v2 pipeline or run the 3-persona adversarial stress suite (#1658)"
        )

        @Option(name: .customLong("dataset"), help: "Optional local .jsonl corpus path to profile, split, plan, and audit offline")
        var dataset: String?

        @Option(name: .customLong("group-col"), help: "Optional explicit entity group column for GroupShuffleSplit")
        var groupColumn: String?

        @Option(name: .customLong("max-seq-len"), help: "Maximum sequence length for truncation profiling (default: 2048)")
        var maxSeqLen: Int = 2048

        @Option(name: .customLong("seed"), help: "Deterministic SplitMix64 seed (default: 42)")
        var seed: UInt64 = 42

        @Flag(name: .customLong("personas"), help: "Run the 3-persona (Novice, Skeptical Expert, Confused Expert) synthetic stress suite")
        var personas = false

        @Flag(name: .customLong("json"), help: "Emit structured JSON output")
        var json = false

        @Option(name: .customLong("output"), help: "Optional path to write JSON report (0600 permissions)")
        var outputPath: String?

        mutating func validate() throws {
            if dataset == nil && !personas {
                throw ValidationError("Provide --dataset <path.jsonl> or --personas")
            }
            guard (16 ... 131_072).contains(maxSeqLen) else {
                throw ValidationError("--max-seq-len must lie in 16...131072")
            }
            if let outputPath, let dataset, SpecializerCLIRunner.pathsOverlapOrNest(outputPath, dataset) {
                throw ValidationError("--output must not equal, nest inside, or contain --dataset")
            }
        }

        func run() async throws {
            if let dataset {
                try runDatasetAudit(path: dataset)
                return
            }
            try runPersonaStressSuite()
        }

        private func runDatasetAudit(path: String) throws {
            var config = SpecializerConfiguration.standard
            config.seed = seed
            config.maxSeqLen = maxSeqLen
            config.explicitGroupColumn = groupColumn
            let expanded = (path as NSString).expandingTildeInPath
            let (records, detected) = try CorpusProfiler.loadJSONL(
                at: URL(fileURLWithPath: expanded),
                maxBytes: config.maxCorpusBytes,
                explicitGroupColumn: groupColumn
            )
            var splitOpts = SplitExecutionOptions()
            splitOpts.ratios = config.splitRatios
            splitOpts.seed = seed
            splitOpts.groupColumn = detected
            splitOpts.dedupThreshold = config.dedupThreshold
            splitOpts.runID = "offline-audit-\(seed)"
            let split = try CorpusSplitter.split(records: records, options: splitOpts)
            let eda = CorpusProfiler.profile(records: split.train, maxSeqLen: maxSeqLen, groupColumn: detected)
            let plan = try SpecializationRouter.plan(profile: eda, config: config, baseLearningRate: 1e-4)
            let prov = SpecializerRunProvenance(
                runID: splitOpts.runID, modelID: "offline-audit", tokenizerRevision: "offline",
                corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: config
            )
            var machine = SpecializerStateMachine(provenance: prov)
            try machine.recordIntakeEDA(eda)
            try machine.recordResearchFeasibility("Offline audit complete")
            try machine.recordStrategyPitch(plan)
            try machine.recordDataSplitting(split)
            let audit = SpecializerAuditor.audit(AuditorContext(
                stage: .dataSplitting,
                receipts: machine.receipts,
                proposedText: "Offline corpus audit: strategy=\(plan.resolvedStrategy.rawValue) metric=\(plan.resolvedMetric.rawValue)",
                plan: plan,
                profile: eda
            ))
            let output = SpecializerCorpusAuditOutput(
                profile: eda, plan: plan, splitSummary: SplitReceiptSummary(from: split), auditorVerdict: audit
            )
            try emit(output) {
                print("Specializer Corpus Audit: rows=\(eda.totalRows) clean=\(eda.cleanRows) hazards=\(eda.hazards.count)")
                print("  strategy=\(plan.resolvedStrategy.rawValue) metric=\(plan.resolvedMetric.rawValue) lr=\(plan.effectiveLearningRate) epochs=\(plan.recommendedEpochs)")
                print("  split: train=\(split.train.count) val=\(split.validation.count) test=\(split.test.count) group=\(split.groupColumn ?? "none") overlap=\(split.overlapCount)")
                print("  auditor: \(audit.approved ? "APPROVED" : "VETOED (\(audit.violations.count))")")
            }
        }

        private func runPersonaStressSuite() throws {
            let report = try SpecializerPersonaHarness.runStressSuite(seed: seed)
            try emit(report) {
                print("Specializer 3-Persona Stress Suite: \(report.passedTrials)/\(report.totalTrials) passed (\(String(format: "%.1f", report.passRate * 100))%), auditor_vetoes=\(report.totalAuditorVetoes)")
                for trial in report.trials {
                    let status = trial.passed ? "PASS" : "FAIL"
                    print("  [\(status)] \(trial.profileName) / \(trial.persona.rawValue) -> \(trial.resolvedStrategy.rawValue) (\(trial.resolvedMetric.rawValue)), hazards=\(trial.detectedHazards.count), vetoes=\(trial.auditorVetoCount)")
                }
            }
        }

        private func emit<T: Encodable>(_ value: T, textRender: () -> Void) throws {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(value)
            if let outputPath {
                let expanded = (outputPath as NSString).expandingTildeInPath
                let url = URL(fileURLWithPath: expanded).standardizedFileURL
                try PosixIO.writeExclusive(data: data, to: url, mode: 0o600)
            }
            if json {
                print(String(decoding: data, as: UTF8.self))
            } else {
                textRender()
            }
        }
    }
}
