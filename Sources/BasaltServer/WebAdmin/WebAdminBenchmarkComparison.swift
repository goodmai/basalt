import BasaltCore
import Foundation

extension WebAdminBenchmarkReport {
    private var validMetrics: Bool {
        [prefillTPS, decodeTPS, ttftMs].allSatisfy { $0.isFinite && $0 >= 0 }
            && (0...1).contains(prefixHitRatio) && accuracyScore.map { (0...1).contains($0) } != false
    }

    private func incompatibility(with other: Self) -> BenchmarkHistory.Comparison.Reason? {
        guard validMetrics, other.validMetrics else { return .invalid }
        guard let a = execution, let b = other.execution,
              a.runtimeModel != nil, b.runtimeModel != nil, a.maxTokens != nil, b.maxTokens != nil,
              a.cachePolicy != nil, b.cachePolicy != nil else { return .identity }
        guard suite == other.suite, a.workloadRevision == b.workloadRevision,
              a.contextLength == b.contextLength, a.iterations == b.iterations,
              a.maxTokens == b.maxTokens, a.cachePolicy == b.cachePolicy else { return .workload }
        return nil
    }

    private var cachePercent: Double? {
        execution?.measuredCache == true ? prefixHitRatio * 100 : nil
    }

    func compare(to candidate: Self) -> BenchmarkHistory.Comparison {
        let reason = incompatibility(with: candidate)
        guard reason != .invalid else { return .init(reason: reason, metrics: []) }
        let comparable = reason == nil
        var rows: [BenchmarkHistory.Metric] = [
            .init(.prefill, prefillTPS, candidate.prefillTPS, comparable: comparable),
            .init(.decode, decodeTPS, candidate.decodeTPS, comparable: comparable),
            .init(.latency, ttftMs, candidate.ttftMs, comparable: comparable),
            .init(.cache, cachePercent, candidate.cachePercent, comparable: comparable),
        ]
        if accuracyScore != nil || candidate.accuracyScore != nil {
            rows.append(.init(.nonempty, accuracyScore.map { $0 * 100 }, candidate.accuracyScore.map { $0 * 100 }, comparable: comparable))
        }
        return .init(reason: reason, metrics: rows)
    }
}
