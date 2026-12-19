import BasaltCore

struct AggregateAuditAdapter: BenchmarkAdapter {
    let id = AggregateAudit.adapter
    let tier = BenchmarkAdapterTier.pureSwift
    let summary = "Offline audit of reviewed aggregate evidence"

    func run(context: BenchmarkTaskContext) throws -> BenchmarkAdapterOutput {
        guard let report = AggregateAudit(context.task) else {
            throw BenchmarkError.invalidResponse("Invalid aggregate audit parameters")
        }
        var sample = BenchmarkSampleRecord(id: report.method, adapter: id, model: "offline")
        sample.metadata["revision"] = report.revision
        sample.metadata["method"] = report.method
        sample.metadata["split"] = report.split
        sample.metadata["scope"] = "aggregate reconciliation only"
        return BenchmarkAdapterOutput(samples: [sample], metrics: report.metrics)
    }
}
