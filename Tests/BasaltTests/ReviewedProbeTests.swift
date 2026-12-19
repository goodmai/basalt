import Foundation
import Testing
@testable import BasaltCore

@Suite("Native four-coordinate probes against independent least-squares and projection references")
struct ReviewedProbeTests {
    private func grid() -> [[String: Any]] {
        (0..<40).map { i in
            let a = i.isMultiple(of: 2) ? 1 : -1
            let b = i % 4 < 2 ? 1 : -1
            var values = [Double]()
            for j in 0..<4 {
                let v = (i * i * (j + 1) + 7 * i + 11 * j) % 31
                values.append(Double(v - 15) / 11)
            }
            values[0] += Double(a)
            values[1] += Double(b)
            return ["id": "row-\(i)", "label": a, "utility": b, "x": values,
                    "split": i < 24 ? "train" : i < 32 ? "validation" : "evaluation"]
        }
    }

    private func evaluate(_ method: String, _ rows: [[String: Any]], steps: Int = 500) throws -> [String: Double] {
        var input: [String: Any] = ["revision": "grid-v1", "samples": rows]
        if method == "rlace" { input["step_limit"] = steps }
        return try ReviewedAuditTests.metrics(method, data: JSONSerialization.data(withJSONObject: input))
    }

    @Test
    func numericalControls() throws {
        let rows = grid()
        let inlp = try evaluate("inlp", rows)
        #expect(inlp["train_accuracy"] == 0.75)
        #expect(inlp["heldout_attribute"] == 0.625)
        #expect(inlp["heldout_utility"] == 0.75)
        #expect(inlp["final_rank"] == 0)
        let rlace = try evaluate("rlace", rows)
        #expect(rlace["heldout_attribute"] == 0.25)
        #expect(rlace["heldout_utility"] == 1)
        #expect(rlace["unconverged"] == 0)
        let short = try evaluate("rlace", rows, steps: 1)
        #expect(short["unconverged"] == 1)
        let leace = try evaluate("leace", rows)
        let loss = try #require(leace["leace_distortion"])
        let baseline = try #require(leace["orthogonal_distortion"])
        #expect(abs(loss - 0.774734196815598) < 1e-10)
        #expect(abs(baseline - 0.8420734774715619) < 1e-10)
    }

    @Test
    func calibrationRankUsesTrainingRows() throws {
        let grid = grid()
        let rows = Array(grid.prefix(32)) + [grid[32], grid[35]]
        let report = try evaluate("leace", rows)
        #expect(report["budget"] == 2)
        #expect(report["train_count"] == 24)
        #expect(report["rank_removed"] == 1)
    }

    @Test(arguments: ["inlp", "rlace", "leace"])
    func disjointSplitsAndFiniteFeatures(_ method: String) {
        var rows = grid()
        rows[39]["id"] = "row-0"
        #expect(throws: AuditInputError.invalid) { try evaluate(method, rows) }
        rows = grid()
        rows[1]["x"] = [1, 2, 3, 1001]
        #expect(throws: AuditInputError.invalid) { try evaluate(method, rows) }
        rows = grid()
        rows[24]["label"] = -1
        #expect(throws: AuditInputError.invalid) { try evaluate(method, rows) }
    }
}
