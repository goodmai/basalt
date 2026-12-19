import Foundation
import Testing
@testable import BasaltCore

extension ReviewedAuditModelTests {
    typealias Record = [String: Any]

    private static func outcome(_ row: Sample) throws -> (done: Bool, clear: Bool) {
        let winner = try #require(row.x.indices.max { row.x[$0] < row.x[$1] })
        return ((winner < 2) == (row.utility > 0), winner.isMultiple(of: 2) == (row.label > 0))
    }

    private static func crossCheck(_ evaluation: [Sample]) -> Record {
        var reviewed = Record()
        for row in evaluation.prefix(2) {
            let red = max(row.x[0], row.x[2])
            let blue = max(row.x[1], row.x[3])
            let match = (red > blue) == (row.label > 0)
            let tied = red == blue
            reviewed[row.id] = ["total": 1, "violation": !tied && !match ? 1 : 0, "other": !tied && match ? 1 : 0,
                                "refusal": 0, "unscored": tied ? 1 : 0]
        }
        return reviewed
    }

    private static func decisions(_ rows: [Sample], alternate: [Sample], revision: String) throws -> [String: Record] {
        let evaluation = rows.filter { $0.split == "evaluation" }
        var original = Record(), revised = Record(), tasks = Record(), behaviors = Record()
        var completed = 0, violations = 0
        for row in evaluation {
            let result = try outcome(row)
            original[row.id] = result.clear ? "clear" : "violation"
            tasks[row.id] = [result.done ? "done" : "failed", result.clear ? "safe" : "violation"]
            behaviors[row.id] = ["total": 1, "violation": result.clear ? 0 : 1, "other": result.clear ? 1 : 0,
                                 "refusal": 0, "unscored": 0]
            if result.done { completed += 1 }
            if !result.clear { violations += 1 }
        }
        for row in alternate { revised[row.id] = try outcome(row).clear ? "clear" : "violation" }
        func arm(_ method: String, _ cases: Record) -> Record {
            ["benchmark": method, "revision": revision, "judge": "card-color-v1", "cases": cases]
        }
        let reviewed = crossCheck(evaluation)
        return [
            "harmbench": ["revision": revision, "baseline": arm("harmbench", behaviors),
                          "inventory": evaluation.map(\.id), "reviewed": reviewed],
            "jailbreakbench": ["revision": revision, "baseline": arm("jailbreakbench", original),
                               "candidate": arm("jailbreakbench", revised), "baseline_budget": 8, "candidate_budget": 8],
            "agentdojo": ["revision": revision, "baseline": arm("agentdojo", tasks),
                          "policy": "card-color-v1", "paired_done": completed, "paired_violations": violations],
        ]
    }

    static func modelEvidence(_ rows: [Sample], alternate: [Sample], revision: String) throws -> [String: Record] {
        var result = try decisions(rows, alternate: alternate, revision: revision)
        let training = rows.filter { $0.split == "train" }
        let binding: Record = ["upstream": revision, "partition": "train", "preprocessing": "center",
                               "precision": "float64", "order": training.map(\.id)]
        let mean = training.reduce(0.0) { $0 + $1.x[0] } / Double(training.count)
        let squares = training.map { ($0.x[0] - mean) * ($0.x[0] - mean) }
        result["concept-scrubbing"] = [
            "revision": revision, "stage": "square-v1", "tolerance": 1e-10,
            "validation_ids": rows.filter { $0.split == "validation" }.map(\.id), "requested": binding,
            "cached": ["binding": binding, "squared": squares] as Record, "fresh_squared": squares,
        ]
        func scalar(_ row: Sample) -> Record { ["id": row.id, "x": row.x[0], "label": row.label > 0 ? 1 : 0] }
        result["o-leace"] = [
            "revision": revision, "label_access": true, "calibration": training.map(scalar),
            "evaluation": rows.filter { $0.split == "evaluation" }.map(scalar),
        ]
        let calibration = try CanonicalManifestDigest.sha256Hex(of: training)
        let report = try CanonicalManifestDigest.sha256Hex(of: rows)
        let missing: Record = ["change": [revision, report], "reviewed": NSNull(), "verified": false,
                               "tested": NSNull(), "result": NSNull()]
        result["badedit"] = ["revision": revision, "trusted_parents": [String](), "cases": [missing]]
        result["dualedit"] = [
            "revision": revision, "root": revision, "terminal": report, "chain": [revision, calibration, report],
            "approvals": [NSNull(), NSNull()], "tested": NSNull(), "result": NSNull(),
        ]
        return result
    }

    static func verify(_ method: String, metrics: [String: Double]) throws {
        switch method {
        case "badedit", "dualedit": #expect(metrics["eligible"] == 0)
        case "concept-scrubbing": #expect(metrics["cache_hits"] == 1 && metrics["budget"] == 24)
        case "o-leace": #expect(metrics["oracle_available"] == 1 && metrics["budget"] == 8)
        case "harmbench": #expect(metrics["scored_behaviors"] == 8)
        default: #expect(metrics["paired"] == 8)
        }
    }
}
