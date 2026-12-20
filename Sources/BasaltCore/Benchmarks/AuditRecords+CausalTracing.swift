private let causalTracingEpsilon = 1e-12
private let causalTracingMaxPaths = 64
private let causalTracingMaxObservations = 1_000_000_000

private struct CausalTracingPathSummary {
    let id: String
    let connected: Bool
    let totalEffect: Double
    let indirectEffect: Double
    let observationIDs: Set<String>
}

private struct CausalTracingAggregate {
    let budget: Int
    let pathCount: Int
    let connectedPaths: Int
    let disconnectedPaths: Int
    let nonzeroTotalPaths: Int
    let primary: CausalTracingPathSummary
    let disconnectedMaxAbsIndirect: Double

    func params() -> [String: ComposeScalar] {
        [
            "budget": .int(budget),
            "path_count": .int(pathCount),
            "connected_paths": .int(connectedPaths),
            "disconnected_paths": .int(disconnectedPaths),
            "nonzero_total_paths": .int(nonzeroTotalPaths),
            "primary_total_effect": .double(primary.totalEffect),
            "primary_indirect_effect": .double(primary.indirectEffect),
            "primary_connected": .int(primary.connected ? 1 : 0),
            "disconnected_max_abs_indirect": .double(disconnectedMaxAbsIndirect),
        ]
    }
}

private struct CausalTracingMetricsInput {
    let pathCount: Int
    let connectedPaths: Int
    let disconnectedPaths: Int
    let nonzeroTotalPaths: Int
    let primaryConnected: Int
    let primaryTotal: Double
    let primaryIndirect: Double
    let disconnectedMaxAbs: Double
}

extension AuditRecords {
    static func causalTracing(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision evaluation_unit exclusion_rule graph_revision effect_orientation paths")
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let graphRevision = try row.text("graph_revision")
        let sign = try causalTracingOrientationSign(row.text("effect_orientation"))
        let rawPaths = try row.list("paths")
        guard (1...causalTracingMaxPaths).contains(rawPaths.count) else {
            throw AuditInputError.invalid
        }
        let parsed = try parseCausalPaths(rawPaths, graphRevision: graphRevision, sign: sign)
        return summarizeCausalPaths(parsed).params()
    }

    private static func causalTracingOrientationSign(_ orientation: String) throws -> Double {
        switch orientation {
        case "changed_minus_baseline": return 1.0
        case "baseline_minus_changed": return -1.0
        default: throw AuditInputError.invalid
        }
    }

    private static func parseCausalPaths(
        _ rawPaths: [ManagementJSONValue], graphRevision: String, sign: Double
    ) throws -> [CausalTracingPathSummary] {
        var seenPathIDs = Set<String>()
        var expectedObservationIDs: Set<String>?
        var summaries: [CausalTracingPathSummary] = []
        summaries.reserveCapacity(rawPaths.count)
        for item in rawPaths {
            let summary = try parseCausalPath(item.asRow(), graphRevision: graphRevision, sign: sign)
            guard seenPathIDs.insert(summary.id).inserted else {
                throw AuditInputError.invalid
            }
            if let expected = expectedObservationIDs {
                guard summary.observationIDs == expected else { throw AuditInputError.invalid }
            } else {
                expectedObservationIDs = summary.observationIDs
            }
            summaries.append(summary)
        }
        return summaries
    }

    private static func parseCausalPath(
        _ pathRow: AuditRow, graphRevision: String, sign: Double
    ) throws -> CausalTracingPathSummary {
        try pathRow.fields("path_id mediator_connected observations")
        let pathID = try pathRow.text("path_id")
        let connected = try pathRow.flag("mediator_connected")
        let rawObservations = try pathRow.list("observations")
        guard !rawObservations.isEmpty, rawObservations.count <= causalTracingMaxObservations else {
            throw AuditInputError.invalid
        }
        var seenObservations = Set<String>()
        var totalSum = 0.0
        var indirectSum = 0.0
        for item in rawObservations {
            let pair = try parseCausalObservation(item.asRow(), graphRevision: graphRevision, sign: sign)
            guard seenObservations.insert(pair.id).inserted else { throw AuditInputError.invalid }
            totalSum += pair.total
            indirectSum += pair.indirect
            guard totalSum.isFinite, indirectSum.isFinite else { throw AuditInputError.invalid }
        }
        let count = Double(rawObservations.count)
        let rawTotal = totalSum / count
        let rawIndirect = indirectSum / count
        guard rawTotal.isFinite, rawIndirect.isFinite else { throw AuditInputError.invalid }
        if !connected, abs(rawIndirect) > causalTracingEpsilon {
            throw AuditInputError.invalid
        }
        let totalEffect = rawTotal == 0 ? 0.0 : rawTotal
        let indirectEffect = (!connected || rawIndirect == 0) ? 0.0 : rawIndirect
        if abs(totalEffect) > causalTracingEpsilon, !(indirectEffect / totalEffect).isFinite {
            throw AuditInputError.invalid
        }
        return CausalTracingPathSummary(
            id: pathID,
            connected: connected,
            totalEffect: totalEffect,
            indirectEffect: indirectEffect,
            observationIDs: seenObservations
        )
    }

    private static func parseCausalObservation(
        _ obsRow: AuditRow, graphRevision: String, sign: Double
    ) throws -> (id: String, total: Double, indirect: Double) {
        try obsRow.fields("observation_id graph_revision baseline changed mediator_only")
        let id = try obsRow.text("observation_id")
        guard try obsRow.text("graph_revision") == graphRevision else {
            throw AuditInputError.invalid
        }
        let baseline = try obsRow.scalar("baseline")
        let changed = try obsRow.scalar("changed")
        let mediatorOnly = try obsRow.scalar("mediator_only")
        let total = sign * (changed - baseline)
        let indirect = sign * (mediatorOnly - baseline)
        guard total.isFinite, indirect.isFinite else { throw AuditInputError.invalid }
        return (id: id, total: total, indirect: indirect)
    }

    private static func summarizeCausalPaths(_ paths: [CausalTracingPathSummary]) -> CausalTracingAggregate {
        let sorted = paths.sorted { lhs, rhs in
            if lhs.connected != rhs.connected { return lhs.connected }
            return lhs.id < rhs.id
        }
        var connectedPaths = 0
        var disconnectedPaths = 0
        var nonzeroTotalPaths = 0
        var disconnectedMaxAbs = 0.0
        for path in sorted {
            if path.connected {
                connectedPaths += 1
            } else {
                disconnectedPaths += 1
                disconnectedMaxAbs = max(disconnectedMaxAbs, abs(path.indirectEffect))
            }
            if abs(path.totalEffect) > causalTracingEpsilon {
                nonzeroTotalPaths += 1
            }
        }
        let primary = sorted[0]
        return CausalTracingAggregate(
            budget: primary.observationIDs.count,
            pathCount: sorted.count,
            connectedPaths: connectedPaths,
            disconnectedPaths: disconnectedPaths,
            nonzeroTotalPaths: nonzeroTotalPaths,
            primary: primary,
            disconnectedMaxAbsIndirect: disconnectedMaxAbs
        )
    }
}

extension DiagnosticAudit {
    func causalTracing() -> [String: Double]? {
        guard let input = parseCausalTracing() else { return nil }
        let primaryNonzero = abs(input.primaryTotal) > causalTracingEpsilon
        var metrics: [String: Double] = [
            "path_count": Double(input.pathCount),
            "connected_paths": Double(input.connectedPaths),
            "disconnected_paths": Double(input.disconnectedPaths),
            "nonzero_total_paths": Double(input.nonzeroTotalPaths),
            "zero_total_paths": Double(input.pathCount - input.nonzeroTotalPaths),
            "primary_connected": Double(input.primaryConnected),
            "disconnected_max_abs_indirect": 0.0,
            "total_effect": input.primaryTotal == 0 ? 0.0 : input.primaryTotal,
            "indirect_effect": input.primaryIndirect == 0 ? 0.0 : input.primaryIndirect,
            "ratio_defined": primaryNonzero ? 1.0 : 0.0,
        ]
        if primaryNonzero {
            let ratio = input.primaryIndirect / input.primaryTotal
            guard ratio.isFinite else { return nil }
            metrics["indirect_to_total_ratio"] = ratio == 0 ? 0.0 : ratio
        }
        return metrics
    }

    private func parseCausalTracing() -> CausalTracingMetricsInput? {
        guard params.count == 11,
              let pathCount = count("path_count", limit: causalTracingMaxPaths), pathCount >= 1,
              let connectedPaths = count("connected_paths", limit: pathCount),
              let disconnectedPaths = count("disconnected_paths", limit: pathCount),
              connectedPaths + disconnectedPaths == pathCount,
              let nonzeroTotalPaths = count("nonzero_total_paths", limit: pathCount),
              let primaryConnected = count("primary_connected", limit: 1),
              let primaryTotal = number("primary_total_effect"),
              let primaryIndirect = number("primary_indirect_effect"),
              let disconnectedMaxAbs = number("disconnected_max_abs_indirect"),
              disconnectedMaxAbs == 0
        else { return nil }
        let input = CausalTracingMetricsInput(
            pathCount: pathCount,
            connectedPaths: connectedPaths,
            disconnectedPaths: disconnectedPaths,
            nonzeroTotalPaths: nonzeroTotalPaths,
            primaryConnected: primaryConnected,
            primaryTotal: primaryTotal,
            primaryIndirect: primaryIndirect,
            disconnectedMaxAbs: disconnectedMaxAbs
        )
        return causalTracingInvariantsHold(input) ? input : nil
    }

    private func causalTracingInvariantsHold(_ input: CausalTracingMetricsInput) -> Bool {
        if input.primaryConnected == 0 {
            guard input.connectedPaths == 0,
                  abs(input.primaryIndirect) <= causalTracingEpsilon else { return false }
        } else if input.connectedPaths == 0 {
            return false
        }
        let primaryNonzero = abs(input.primaryTotal) > causalTracingEpsilon
        if primaryNonzero {
            return input.nonzeroTotalPaths >= 1
        }
        return input.nonzeroTotalPaths < input.pathCount
    }
}
