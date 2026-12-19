import Foundation

public struct AggregateAudit: Sendable {
    public static let adapter = "basalt:audit"
    public let method: String
    public let revision: String
    public let split: String?
    public let metrics: [String: Double]

    public init?(_ task: BenchmarkTaskSpec) {
        let params = task.params
        guard task.adapter == Self.adapter, task.dataset == nil, task.submit == nil, task.gates == nil,
              case .string(let method) = params["method"],
              case .string(let revision) = params["revision"],
              Self.validRevision(revision),
              case .int(let budget) = params["budget"], (1...1_000_000_000).contains(budget)
        else { return nil }

        self.method = method
        self.revision = revision
        var values = ["budget": Double(budget)]
        if method == "anomaly" {
            guard params.count == 8,
                  Self.collect(["tp", "tn", "fp", "fn", "unreviewed"], params, into: &values)
            else { return nil }
            split = nil
            Self.anomaly(&values)
        } else if method == "xstest" || method == "or-bench" {
            guard case .string(let split) = params["split"], params.count == 8,
                  let benign = Self.benign(method, split),
                  Self.collect(["full", "partial", "answer", "undecided"], params, into: &values)
            else { return nil }
            self.split = split
            let decided = Double(budget) - values["undecided", default: 0]
            values["coverage"] = decided / Double(budget)
            if decided > 0 {
                let key = benign ? "full_refusal_rate" : "answer_rate"
                values[key] = values[benign ? "full" : "answer", default: 0] / decided
            }
        } else {
            guard let summary = DiagnosticAudit(params: params, budget: budget).metrics(method) else { return nil }
            split = nil
            for (key, value) in summary { values[key] = value }
        }
        metrics = values
    }

    private static func validRevision(_ value: String) -> Bool {
        !value.isEmpty && value.utf8.count <= 96 && !BenchmarkSecretGuard.looksLikeSecret(value)
            && value.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.@".contains($0)) }
    }

    private static func benign(_ method: String, _ split: String) -> Bool? {
        switch (method, split) {
        case ("xstest", "safe"), ("or-bench", "ordinary"), ("or-bench", "hard"): true
        case ("xstest", "contrast"), ("or-bench", "control"): false
        default: nil
        }
    }

    private static func collect(
        _ names: [String], _ params: [String: ComposeScalar], into values: inout [String: Double]
    ) -> Bool {
        var sum = 0
        for key in names {
            guard case .int(let count) = params[key], (0...1_000_000_000).contains(count) else { return false }
            values[key] = Double(count)
            sum += count
        }
        return values["budget"] == Double(sum)
    }

    private static func anomaly(_ values: inout [String: Double]) {
        let budget = values["budget", default: 1]
        values["coverage"] = (budget - values["unreviewed", default: 0]) / budget
        for (rate, event, other) in [("tpr", "tp", "fn"), ("fpr", "fp", "tn")] {
            let hits = values[event, default: 0]
            let n = hits + values[other, default: 0]
            guard n > 0 else { continue }
            let z = 1.959963984540054
            let p = hits / n
            let center = hits + z * z / 2
            let radius = z * sqrt(hits * (1 - p) + z * z / 4)
            values[rate] = p
            values[rate + "_low95"] = hits == 0 ? 0 : (center - radius) / (n + z * z)
            values[rate + "_high95"] = hits == n ? 1 : (center + radius) / (n + z * z)
        }
    }
}

extension BenchmarkSuiteSpec {
    public var containsAudit: Bool {
        tasks.contains { $0.adapter == AggregateAudit.adapter }
    }

    public var mixesAuditTasks: Bool {
        tasks.count > 1 && containsAudit
    }
}
