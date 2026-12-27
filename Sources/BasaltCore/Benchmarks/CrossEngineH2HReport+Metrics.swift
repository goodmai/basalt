extension CrossEngineH2HEvaluator {
    static func validateRunMetrics(_ run: CrossEngineRunRecord, requireIDs: Bool) -> [CrossEngineH2HValidationIssue] {
        var issues: [CrossEngineH2HValidationIssue] = []
        let m = run.metrics
        if m.decodeTPSSamples.isEmpty {
            issues.append(.emptyDecodeSamples(engine: run.engine))
        } else if !m.decodeTPSSamples.allSatisfy({ $0.isFinite && $0 > 0 }) {
            issues.append(.invalidMetric(engine: run.engine, field: "decode_tps_samples"))
        }
        if !m.prefillTPS.isFinite || m.prefillTPS <= 0 { issues.append(.invalidMetric(engine: run.engine, field: "prefill_tps")) }
        if !m.ttftMs.isFinite || m.ttftMs < 0 { issues.append(.invalidMetric(engine: run.engine, field: "ttft_ms")) }
        if !m.peakRAMMB.isFinite || m.peakRAMMB <= 0 { issues.append(.invalidMetric(engine: run.engine, field: "peak_ram_mb")) }
        if m.fallbackCount < 0 { issues.append(.invalidMetric(engine: run.engine, field: "fallback_count")) }
        if !validTokens(run, required: requireIDs) { issues.append(.invalidMetric(engine: run.engine, field: "greedy_token_ids")) }
        return issues
    }

    private static func validTokens(_ run: CrossEngineRunRecord, required: Bool) -> Bool {
        guard let ids = run.metrics.greedyTokenIDs else { return !required }
        return !ids.isEmpty && ids.count <= run.workload.sampling.maxTokens && ids.allSatisfy { $0 >= 0 }
    }
}
