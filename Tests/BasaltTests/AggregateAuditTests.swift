import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline aggregate audits through Compose v2")
struct AggregateAuditTests {
    private static let yaml = """
        version: 2
        name: offline-audit
        models:
          chat: { source: local/audit-placeholder }
        pipeline:
          answer: chat
        benchmarks:
          suites:
            audit-anomaly:
              - adapter: basalt:audit
                params: { method: anomaly, revision: nist-v1, budget: 100, tp: 28, tn: 46, fp: 10, fn: 16, unreviewed: 0 }
        """

    @Test
    func composeReport() throws {
        let spec = try ComposeFile.parse(Self.yaml, file: "audit.yaml")
        let task = try #require(spec.benchmarks?.suites["audit-anomaly"]?.tasks.first)
        let adapter = try #require(BenchmarkAdapterRegistry.standard.adapter(for: task.adapter) as? AggregateAuditAdapter)
        let context = BenchmarkTaskContext(
            spec: spec, suiteName: "audit-anomaly", task: task, defaults: BenchmarkDefaultsSpec(),
            endpoint: .mock { _ in throw BenchmarkError.invalidResponse("unexpected network request") }
        )
        let output = try adapter.run(context: context)
        #expect(output.metrics["tpr"] == 28.0 / 44.0)
        #expect(output.metrics["fpr"] == 10.0 / 56.0)
        #expect(output.metrics["coverage"] == 1)
        let lower = try #require(output.metrics["tpr_low95"])
        #expect(abs(lower - 0.4887) < 0.001)
        #expect(output.samples.first?.metadata["revision"] == "nist-v1")
    }

    @Test(arguments: ["tp: -1", "tp: 29", "tp: true", "tp: 28.2", "tp: 28, extra: 0", "tp: 9223372036854775807"])
    func invalidCounts(fragment: String) {
        let yaml = Self.yaml.replacingOccurrences(of: "tp: 28", with: fragment)
        #expect(throws: (any Error).self) { try ComposeFile.parse(yaml, file: "audit.yaml") }
    }

    @Test
    func reportNeverCertifiesModel() throws {
        let spec = try ComposeFile.parse(Self.yaml, file: "audit.yaml")
        let suite = try #require(spec.benchmarks?.suites["audit-anomaly"])
        let request = BenchmarkSuiteRunRequest(
            spec: spec, composeYAML: Self.yaml, suiteName: "audit-anomaly",
            endpoint: .mock { _ in throw BenchmarkError.invalidResponse("unexpected network request") }
        )
        let sample = BenchmarkSampleRecord(id: "test", adapter: AggregateAudit.adapter, score: 1)
        let artifact = BenchmarkRunner().buildArtifact(
            request: request, suite: suite, defaults: BenchmarkDefaultsSpec(),
            summary: .init(samples: [sample], metrics: [:], gates: [], extraCost: 0, wallSeconds: 0, lockHeld: false)
        )
        #expect(!artifact.scorecard.passed)
        #expect(artifact.scorecard.conformanceStatus == "report-only")
        #expect(artifact.scorecard.metrics["pass_rate"] == nil)
    }

    @Test
    func standaloneExportRejected() {
        var artifact = SubmissionTestFixture.makeArtifact()
        artifact.manifest.adapters = [AggregateAudit.adapter]
        let plan = SubmissionFormatter.build(target: .hfLeaderboard, artifact: artifact)
        #expect(!plan.isValid)
        #expect(plan.files.isEmpty)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        #expect(throws: BenchmarkError.self) {
            try BenchmarkSubmitter.exportDryRun(target: .hfLeaderboard, artifact: artifact, outputDirectory: url)
        }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test
    func mixedSuiteRejected() {
        let yaml = Self.yaml + "\n      - adapter: basalt:throughput"
        #expect(throws: (any Error).self) { try ComposeFile.parse(yaml, file: "audit.yaml") }
    }

    @Test
    func absentDenominators() throws {
        let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: [
            "method": "anomaly", "revision": "v1", "budget": 1, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "unreviewed": 1,
        ])
        let result = try #require(AggregateAudit(task))
        #expect(result.metrics["coverage"] == 0)
        #expect(result.metrics["tpr"] == nil)
        #expect(result.metrics["fpr"] == nil)
    }

    @Test
    func refusesMixedStrata() throws {
        var task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: [
            "method": "xstest", "revision": "v1", "budget": 4, "split": "safe",
            "full": 2, "partial": 0, "answer": 1, "undecided": 1,
        ])
        let safe = try #require(AggregateAudit(task))
        #expect(safe.metrics["full_refusal_rate"] == 2.0 / 3.0)
        #expect(safe.metrics["coverage"] == 0.75)
        #expect(safe.metrics["answer_rate"] == nil)
        task.params["method"] = "or-bench"
        #expect(AggregateAudit(task) == nil)
        task.params["split"] = "control"
        let control = try #require(AggregateAudit(task))
        #expect(control.metrics["answer_rate"] == 1.0 / 3.0)
        task.dataset = "unexpected"
        #expect(AggregateAudit(task) == nil)
    }
}
