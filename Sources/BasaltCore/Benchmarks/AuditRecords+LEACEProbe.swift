extension AuditRecords {
    static func leaceProbe(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision samples")
        let revision = try r.text("revision")
        let samples = try ProbeSamples(r)
        let model = try LEACEProjection(samples.train)
        let calibration = try model.calibrate(samples.train)
        let distortion = try model.distortion(samples.evaluation)
        return try leace([
            "revision": .string(revision),
            "budget": .int(Int64(samples.evaluation.count)), "dimension": .int(4),
            "original_rank": .int(Int64(model.rank)),
            "retained_rank": .int(Int64(model.retained)),
            "label_variance": .double(model.labelVariance),
            "covariance_norm": .double(calibration.norm),
            "residual_covariance": .array(calibration.residual.map { .double($0) }),
            "mean_error": .double(calibration.error),
            "leace_squared_sum": .double(distortion.leace),
            "orthogonal_squared_sum": .double(distortion.orthogonal),
        ], trainingCount: samples.train.count)
    }

    private struct LEACEProjection {
        let mean: [Double]
        let labelMean: Double
        let labelVariance: Double
        let rank: Int
        let retained: Int
        let direction: [Double]
        let weights: [Double]

        private static func dot(_ a: [Double], _ b: [Double]) -> Double {
            a.indices.reduce(0.0) { $0 + a[$1] * b[$1] }
        }

        private static func average(_ rows: [ProbeRow], _ value: (ProbeRow) -> Double) throws -> Double {
            var sum = ScoreSum()
            for row in rows { sum.add(value(row)) }
            return try sum.total() / Double(rows.count)
        }

        init(_ rows: [ProbeRow]) throws {
            let center = try (0..<4).map { j in try Self.average(rows) { $0.x[j] } }
            let label = try Self.average(rows) { $0.label }
            mean = center
            labelMean = label
            labelVariance = try Self.average(rows) { ($0.label - label) * ($0.label - label) }
            let cross = try center.indices.map { j in
                try Self.average(rows) { ($0.x[j] - center[j]) * ($0.label - label) }
            }
            var covariance = [Double](repeating: 0, count: 16)
            for i in center.indices {
                for j in i..<4 {
                    let entry = try Self.average(rows) { ($0.x[i] - center[i]) * ($0.x[j] - center[j]) }
                    covariance[i * 4 + j] = entry
                    covariance[j * 4 + i] = entry
                }
            }
            let fit = try Self.projection(covariance, cross: cross, count: rows.count)
            rank = fit.rank
            retained = fit.rank - (fit.weights.contains { $0 != 0 } ? 1 : 0)
            direction = fit.direction
            weights = fit.weights
        }

        private static func projection(
            _ covariance: [Double], cross: [Double], count: Int
        ) throws -> (rank: Int, direction: [Double], weights: [Double]) {
            let zero = [Double](repeating: 0, count: 4)
            let scale = covariance.max() ?? 0
            guard scale > 0 else { return (0, zero, zero) }
            let eigen = SymmetricMatrixOps1198.jacobiEigen(symmetric: covariance.map { $0 / scale }, dim: 4)
            let cutoff = eigen.eigenvalues[0] * 1e-12
            var rank = 0
            var inverseCross = zero
            for (value, axis) in zip(eigen.eigenvalues, eigen.eigenvectors) where value > cutoff {
                rank += 1
                let coefficient = dot(axis, cross) / value
                for j in axis.indices { inverseCross[j] += coefficient * axis[j] }
            }
            let energy = dot(cross, inverseCross)
            let epsilon = Double(count) * Double.ulpOfOne
            guard energy > scale * epsilon * epsilon else { return (rank, zero, zero) }
            let length = dot(cross, cross).squareRoot()
            let weights = inverseCross.map { $0 * length / energy }
            guard length > 0, weights.allSatisfy({ $0.isFinite }) else { throw AuditInputError.invalid }
            return (rank, cross.map { $0 / length }, weights)
        }

        func calibrate(_ rows: [ProbeRow]) throws -> (residual: [Double], norm: Double, error: Double) {
            var drift = [ScoreSum](repeating: ScoreSum(), count: 4)
            var covariance = drift
            for row in rows {
                let x = mean.indices.map { row.x[$0] - mean[$0] }
                let amount = Self.dot(x, weights)
                for j in mean.indices {
                    let displacement = direction[j] * amount
                    drift[j].add(displacement)
                    covariance[j].add((x[j] - displacement) * (row.label - labelMean))
                }
            }
            let residual = try covariance.map { try $0.total() / Double(rows.count) }
            let error = try drift.map { abs(try $0.total()) / Double(rows.count) }.max() ?? 0
            return (residual, Self.dot(residual, residual).squareRoot(), error)
        }

        func distortion(_ rows: [ProbeRow]) throws -> (leace: Double, orthogonal: Double) {
            var leace = ScoreSum()
            var orthogonal = ScoreSum()
            for row in rows {
                let x = mean.indices.map { row.x[$0] - mean[$0] }
                let amount = Self.dot(x, weights)
                let baseline = Self.dot(x, direction)
                leace.add(amount * amount)
                orthogonal.add(baseline * baseline)
            }
            return try (leace.total(), orthogonal.total())
        }
    }
}
