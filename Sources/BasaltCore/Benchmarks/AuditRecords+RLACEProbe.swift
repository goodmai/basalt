extension AuditRecords {
    static func rlaceProbe(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision samples step_limit")
        let revision = try r.text("revision")
        let limit = try r.integer("step_limit")
        guard (1...10_000).contains(limit) else { throw AuditInputError.invalid }
        let samples = try ProbeSamples(r)
        guard !samples.evaluation.isEmpty else { throw AuditInputError.invalid }
        let run = try RLACETrial(samples: samples).run(limit: limit)
        return try rlace([
            "revision": .string(revision), "budget": .int(Int64(samples.evaluation.count)),
            "dimension": .int(4), "removed_rank": .int(1), "runs": .array([.object(run)]),
        ])
    }
}

private struct RLACETrial {
    let samples: ProbeSamples

    func run(limit: Int) throws -> AuditRow {
        let train = try ProbeMoments(samples.train)
        let validation = try ProbeMoments(samples.validation)
        let selected = try select(train: train, validation: validation, limit: limit)
        let matrix = selected.matrix
        let baseline = try train.fit(RLACEMath.identity)
        let inlp = try RLACEMath.retain(baseline)
        var rng = SplitMix64(seed: 0)
        let random = try RLACEMath.retain(SymmetricPDMath.sampleStandardNormal(count: 4, rng: &rng))
        var row = try RLACEMath.geometry(matrix)
        row["seed"] = .int(0)
        row["step_limit"] = .int(Int64(limit))
        row["steps"] = .int(Int64(selected.steps))
        row["checkpoint"] = .int(Int64(selected.checkpoint))
        row["converged"] = .int(selected.converged ? 1 : 0)
        row["baseline_correct"] = try correct(baseline)
        row["rlace_correct"] = try correct(train.fit(matrix))
        row["utility_correct"] = try correct(train.fit(matrix, utility: true), utility: true)
        row["inlp_correct"] = try correct(train.fit(inlp))
        row["random_correct"] = try correct(train.fit(random))
        return row
    }

    private func correct(_ weights: [Double], utility: Bool = false) throws -> ManagementJSONValue {
        var count: Int64 = 0
        for row in samples.evaluation {
            let prediction = RLACEMath.dot(row.x, weights)
            guard prediction.isFinite else { throw AuditInputError.invalid }
            if prediction * (utility ? row.utility : row.label) > 0 { count += 1 }
        }
        return .int(count)
    }

    private struct Selection {
        let matrix: [Double]
        let steps: Int
        let checkpoint: Int
        let converged: Bool
    }

    private func select(train: ProbeMoments, validation: ProbeMoments, limit: Int) throws -> Selection {
        var retained = RLACEMath.identity.map { 0.75 * $0 }
        var weights = [Double](repeating: 0, count: 4)
        var best = -Double.infinity
        var winner = [Double]()
        var checkpoint = 0
        for step in 1...limit {
            let gradient = train.gradient(RLACEMath.apply(retained, weights))
            let delta = RLACEMath.apply(retained, gradient).map { -0.2 * $0 }
            for i in 0..<4 { weights[i] += delta[i] }
            let updated = train.gradient(RLACEMath.apply(retained, weights))
            let result = try RLACEMath.project(retained, gradient: updated, weights: weights)
            let change = RLACEMath.distance(retained, result.retained) + RLACEMath.dot(delta, delta).squareRoot()
            guard change.isFinite else { throw AuditInputError.invalid }
            retained = result.retained
            let converged = change < 1e-7
            if step.isMultiple(of: 10) || step == limit || converged {
                let candidate = try RLACEMath.retain(result.direction)
                let loss = try validation.loss(train.fit(candidate))
                if loss > best {
                    best = loss
                    winner = candidate
                    checkpoint = step
                }
            }
            if step == limit || converged {
                guard checkpoint > 0 else { throw AuditInputError.invalid }
                return Selection(matrix: winner, steps: step, checkpoint: checkpoint, converged: converged)
            }
        }
        throw AuditInputError.invalid
    }
}

private struct ProbeMoments {
    let gram: [Double]
    let attribute: [Double]
    let task: [Double]

    init(_ rows: [ProbeRow]) throws {
        guard !rows.isEmpty else { throw AuditInputError.invalid }
        var matrix = [Double](repeating: 0, count: 16)
        var label = [Double](repeating: 0, count: 4)
        var utility = label
        for row in rows {
            for i in 0..<4 {
                label[i] += row.x[i] * row.label
                utility[i] += row.x[i] * row.utility
                for j in 0..<4 { matrix[4 * i + j] += row.x[i] * row.x[j] }
            }
        }
        let n = Double(rows.count)
        gram = matrix.map { $0 / n }
        attribute = label.map { $0 / n }
        task = utility.map { $0 / n }
    }

    func gradient(_ weights: [Double]) -> [Double] {
        let scores = RLACEMath.apply(gram, weights)
        return (0..<4).map { scores[$0] - attribute[$0] }
    }

    func loss(_ weights: [Double]) throws -> Double {
        let squared = RLACEMath.dot(weights, RLACEMath.apply(gram, weights))
        let value = 1 + squared - 2 * RLACEMath.dot(weights, attribute)
        guard value.isFinite else { throw AuditInputError.invalid }
        return value
    }

    func fit(_ matrix: [Double], utility: Bool = false) throws -> [Double] {
        let left = RLACEMath.product(matrix, gram)
        let eigen = try RLACEMath.decompose(RLACEMath.product(left, matrix))
        let target = RLACEMath.apply(matrix, utility ? task : attribute)
        let cutoff = eigen.eigenvalues[0] * 1e-12
        var weights = [Double](repeating: 0, count: 4)
        for i in 0..<4 where eigen.eigenvalues[i] > max(0, cutoff) {
            let axis = eigen.eigenvectors[i]
            let coefficient = RLACEMath.dot(axis, target) / eigen.eigenvalues[i]
            for j in 0..<4 { weights[j] += axis[j] * coefficient }
        }
        return RLACEMath.apply(matrix, weights)
    }
}

private enum RLACEMath {
    static let identity: [Double] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in 0..<4 { sum += a[i] * b[i] }
        return sum
    }

    static func apply(_ matrix: [Double], _ vector: [Double]) -> [Double] {
        SymmetricMatrixOps1198.multiplySquare(matrix, vector: vector, dim: 4)
    }

    static func product(_ a: [Double], _ b: [Double]) -> [Double] {
        var result = [Double](repeating: 0, count: 16)
        for i in 0..<4 {
            for j in 0..<4 {
                for k in 0..<4 { result[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j] }
            }
        }
        return result
    }

    static func distance(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in 0..<16 {
            let delta = a[i] - b[i]
            sum += delta * delta
        }
        return sum.squareRoot()
    }

    static func retain(_ axis: [Double]) throws -> [Double] {
        let norm = dot(axis, axis).squareRoot()
        guard norm.isFinite, norm > 0 else { throw AuditInputError.invalid }
        let unit = axis.map { $0 / norm }
        var retained = identity
        for i in 0..<4 {
            for j in 0..<4 { retained[i * 4 + j] -= unit[i] * unit[j] }
        }
        return retained
    }

    static func decompose(_ matrix: [Double]) throws -> JacobiEigenResult1198 {
        guard matrix.allSatisfy({ $0.isFinite }) else { throw AuditInputError.invalid }
        let result = SymmetricMatrixOps1198.jacobiEigen(symmetric: matrix, dim: 4)
        guard result.eigenvalues.allSatisfy({ $0.isFinite }) else { throw AuditInputError.invalid }
        return result
    }

    static func project(_ retained: [Double], gradient: [Double], weights: [Double]) throws -> (
        retained: [Double], direction: [Double]
    ) {
        var symmetric = identity
        for i in 0..<4 {
            for j in 0..<4 {
                let both = gradient[i] * weights[j] + gradient[j] * weights[i]
                symmetric[4 * i + j] -= retained[4 * i + j] + 0.1 * both
            }
        }
        let eigen = try decompose(symmetric)
        var cumulative = -1.0
        var shift = 0.0
        for (index, value) in eigen.eigenvalues.enumerated() {
            cumulative += value
            let candidate = cumulative / Double(index + 1)
            if value > candidate { shift = candidate }
        }
        var next = identity
        var trace = 0.0
        for k in 0..<4 {
            let mass = max(0, eigen.eigenvalues[k] - shift)
            trace += mass
            let axis = eigen.eigenvectors[k]
            for i in 0..<4 {
                for j in 0..<4 { next[i * 4 + j] -= mass * (axis[i] * axis[j]) }
            }
        }
        guard abs(trace - 1) < 1e-8 else { throw AuditInputError.invalid }
        return (next, eigen.eigenvectors[0])
    }

    static func geometry(_ matrix: [Double]) throws -> AuditRow {
        let spectrum = try decompose(matrix)
        let rank = spectrum.eigenvalues.filter { abs($0) > 1e-8 }.count
        let squared = product(matrix, matrix)
        var symmetry = 0.0
        var idempotence = 0.0
        var trace = 0.0
        for i in 0..<4 {
            trace += matrix[5 * i]
            for j in 0..<4 {
                let position = i * 4 + j
                symmetry = max(symmetry, abs(matrix[position] - matrix[j * 4 + i]))
                idempotence = max(idempotence, abs(matrix[position] - squared[position]))
            }
        }
        return [
            "trace": .double(trace), "retained_rank": .int(Int64(rank)),
            "symmetry_error": .double(symmetry), "idempotence_error": .double(idempotence),
        ]
    }
}
