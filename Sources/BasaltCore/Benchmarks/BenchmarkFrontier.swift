public enum BenchmarkFrontier {
    package typealias Row = (id: String, suite: String, execution: BenchmarkExecution?, measurement: BenchmarkEvidence?)

    public enum Status: String, Codable, Sendable {
        case frontier, dominated, incomplete, incompatible, unpaired
    }

    public enum Reason: String, Codable, Sendable {
        case score, timing, memory, identity, reference, revision, workload, device
    }

    public struct Point: Codable, Equatable, Sendable, Identifiable {
        public let id: String
        public let quality: Double?
        public let tokensPerSecond: Double?
        public let peakBytes: Int?
        public fileprivate(set) var status: Status = .incomplete
        public fileprivate(set) var reason: Reason?
        public fileprivate(set) var tiedWith: [String] = []
        public fileprivate(set) var dominatedBy: [String] = []

        enum CodingKeys: String, CodingKey {
            case id, quality, status, reason
            case tokensPerSecond = "tokens_per_second"
            case peakBytes = "peak_bytes"
            case tiedWith = "tied_with"
            case dominatedBy = "dominated_by"
        }

        fileprivate init(_ row: Row) {
            id = row.id
            let evidence = row.measurement
            quality = evidence?.quality
            let knownWindow = evidence?.timingWindow == BenchmarkEvidence.measuredWindow
            tokensPerSecond = knownWindow ? evidence?.tokensPerSecond : nil
            peakBytes = knownWindow ? (evidence?.peakBytes).flatMap { $0 > 0 ? $0 : nil } : nil
            guard let evidence, quality != nil else { reason = .score; return }
            guard knownWindow, tokensPerSecond != nil else { reason = .timing; return }
            guard let execution = row.execution, execution.runtimeModel != nil,
                  evidence.checkpoint != nil, let parameters = evidence.parameterFingerprint,
                  BasaltLockfile.isValidSHA256Hex(parameters), BasaltLockfile.isValidSHA256Hex(evidence.corpusFingerprint),
                  let policy = evidence.cachePolicy, policy == execution.cachePolicy
            else { reason = .identity; return }
            guard evidence.device?.isEmpty == false else { reason = .device; return }
            guard peakBytes != nil else { reason = .memory; return }
            guard row.suite == "accuracy", !evidence.scorerRevision.isEmpty, (1...10).contains(execution.iterations),
                  evidence.total == BenchmarkScoring.prompts.count * execution.iterations,
                  let limit = execution.maxTokens, (1...4096).contains(limit),
                  (64...131_072).contains(execution.contextLength)
            else { reason = .workload; return }
            status = .frontier
        }

        fileprivate mutating func compare(_ other: Self) {
            guard id != other.id, let q = quality, let t = tokensPerSecond, let p = peakBytes,
                  let otherQ = other.quality, let otherT = other.tokensPerSecond, let otherP = other.peakBytes,
                  otherQ >= q, otherT >= t, otherP <= p else { return }
            if otherQ == q, otherT == t, otherP == p {
                tiedWith.append(other.id)
            } else {
                dominatedBy.append(other.id)
                status = .dominated
            }
        }
    }

    package static func classify(_ rows: [Row], against baseline: Row) -> [Point] {
        let eligibleBaseline = Point(baseline).reason == nil
        var points = rows.sorted { $0.id < $1.id }.map { row in
            var point = Point(row)
            guard point.reason == nil else { return point }
            if !eligibleBaseline {
                point.reason = .reference
                point.status = .unpaired
            } else if let reason = mismatch(row, baseline) {
                point.reason = reason
                point.status = .incompatible
            }
            return point
        }
        let eligible = points.filter { $0.reason == nil }
        for index in points.indices where points[index].reason == nil {
            if eligible.count == 1 { points[index].status = .unpaired }
            for other in eligible { points[index].compare(other) }
        }
        return points
    }

    private static func mismatch(_ row: Row, _ reference: Row) -> Reason? {
        guard let a = row.measurement, let b = reference.measurement,
              let x = row.execution, let y = reference.execution else { return .identity }
        guard a.checkpoint?.parent == b.checkpoint?.parent, a.checkpoint?.modelRevision == b.checkpoint?.modelRevision
        else { return .revision }
        guard a.device == b.device else { return .device }
        guard x.workloadRevision == y.workloadRevision, x.contextLength == y.contextLength,
              x.iterations == y.iterations, x.maxTokens == y.maxTokens, a.cachePolicy == b.cachePolicy,
              a.scorerRevision == b.scorerRevision, a.parameterFingerprint == b.parameterFingerprint,
              a.corpusFingerprint == b.corpusFingerprint
        else { return .workload }
        return nil
    }
}

private extension BenchmarkEvidence {
    var quality: Double? {
        guard total > 0, let correct, (0...total).contains(correct) else { return nil }
        return Double(correct) / Double(total)
    }

    var tokensPerSecond: Double? {
        guard let seconds = generationSeconds, seconds.isFinite, seconds > 0, completionTokens >= 0 else { return nil }
        let value = Double(completionTokens) / seconds
        return value.isFinite ? value : nil
    }
}
