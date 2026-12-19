import Foundation

extension AuditRecords {
    static func inlpProbe(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision samples")
        let revision = try r.text("revision")
        let samples = try ProbeSamples(r)
        var design = INLPDesign(train: samples.train, evaluation: samples.evaluation)
        let steps = try design.trajectory()
        guard steps.count >= 2 else { throw AuditInputError.invalid }
        var report: AuditRow = [
            "revision": .string(revision),
            "budget": .int(Int64(samples.evaluation.count)),
            "train_total": .int(Int64(samples.train.count)),
            "trajectory": .array(steps.map { .object($0) }),
            "train_correct": steps[1]["train_correct"] ?? .null,
        ]
        for (index, suffix) in ["before", "after"].enumerated() {
            report["rank_" + suffix] = steps[index]["rank"]
            report["attribute_" + suffix] = steps[index]["attribute_correct"]
            report["utility_" + suffix] = steps[index]["utility_correct"]
        }
        return try inlp(report)
    }
}

private struct INLPDesign {
    private let trainCount: Int
    private let rows: [ProbeRow]
    private var columns: [[Double]]

    init(train: [ProbeRow], evaluation: [ProbeRow]) {
        trainCount = train.count
        let all = train + evaluation
        rows = all
        columns = (0 ..< 4).map { j in all.map { $0.x[j] } }
    }

    mutating func trajectory() throws -> [AuditRow] {
        var steps = [AuditRow]()
        while true {
            try orthogonalize()
            let norms = columns.indices.map { inner($0, $0) }
            guard norms.allSatisfy(\.isFinite) else { throw AuditInputError.invalid }
            let tolerance = Double(max(trainCount, columns.count)) * Double.ulpOfOne
            let cutoff = (norms.max() ?? 0) * tolerance * tolerance
            for j in norms.indices.reversed() where norms[j] <= cutoff {
                columns.remove(at: j)
            }
            let attribute = try fit(\.label)
            let utility = try fit(\.utility)
            steps.append(try scores(attribute: attribute, utility: utility))
            if columns.isEmpty { return steps }
            try projectNullSpace(attribute)
        }
    }

    private func inner(_ i: Int, _ j: Int) -> Double {
        var result = 0.0
        var residual = 0.0
        for k in 0 ..< trainCount {
            let term = columns[i][k] * columns[j][k] - residual
            let next = result + term
            residual = (next - result) - term
            result = next
        }
        return result
    }

    private mutating func rotate(_ i: Int, _ j: Int, _ cosine: Double, _ sine: Double) {
        for k in rows.indices {
            let a = columns[i][k]
            let b = columns[j][k]
            columns[i][k] = cosine * a - sine * b
            columns[j][k] = sine * a + cosine * b
        }
    }

    private mutating func orthogonalize() throws {
        for _ in 0 ..< 32 {
            var changed = false
            for i in columns.indices {
                for j in (i + 1) ..< columns.count {
                    let a = inner(i, i)
                    let b = inner(j, j)
                    let cross = inner(i, j)
                    guard a.isFinite, b.isFinite, cross.isFinite else { throw AuditInputError.invalid }
                    if abs(cross) <= 8 * Double.ulpOfOne * a.squareRoot() * b.squareRoot() { continue }
                    let ratio = (b - a) / (2 * cross)
                    let tangent = (ratio < 0 ? -1.0 : 1.0) / (abs(ratio) + hypot(1, ratio))
                    let cosine = 1 / hypot(1, tangent)
                    rotate(i, j, cosine, cosine * tangent)
                    changed = true
                }
            }
            if !changed { return }
        }
        throw AuditInputError.invalid
    }

    private func fit(_ target: KeyPath<ProbeRow, Double>) throws -> [Double] {
        try columns.indices.map { j in
            var product = 0.0
            for k in 0 ..< trainCount {
                product += columns[j][k] * rows[k][keyPath: target]
            }
            let coefficient = product / inner(j, j)
            guard coefficient.isFinite else { throw AuditInputError.invalid }
            return coefficient
        }
    }

    private func scores(attribute: [Double], utility: [Double]) throws -> AuditRow {
        var train = 0, heldOut = 0, useful = 0
        for k in rows.indices {
            var a = 0.0, u = 0.0
            for j in columns.indices {
                a += columns[j][k] * attribute[j]
                u += columns[j][k] * utility[j]
            }
            guard a.isFinite, u.isFinite else { throw AuditInputError.invalid }
            let correct = (a >= 0) == (rows[k].label > 0)
            if k < trainCount {
                if correct { train += 1 }
            } else {
                if correct { heldOut += 1 }
                if (u >= 0) == (rows[k].utility > 0) { useful += 1 }
            }
        }
        return [
            "rank": .int(Int64(columns.count)), "train_correct": .int(Int64(train)),
            "attribute_correct": .int(Int64(heldOut)), "utility_correct": .int(Int64(useful)),
        ]
    }

    private mutating func projectNullSpace(_ weights: [Double]) throws {
        var first = weights[0]
        for j in weights.indices.dropFirst() {
            let norm = hypot(first, weights[j])
            if norm == 0 { continue }
            rotate(0, j, first / norm, -weights[j] / norm)
            first = norm
        }
        guard first.isFinite, abs(first) >= 1e-12 else { throw AuditInputError.invalid }
        columns.removeFirst()
    }
}
