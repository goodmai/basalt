private struct RepNoiseLayerSummary {
    let count: Int
    let mean: Double
    let variance: Double?
}

private struct RepNoiseOutcomeCounts {
    let behaviorTotal: Int
    let behaviorBeforePass: Int
    let behaviorAfterPass: Int
    let utilityTotal: Int
    let utilityBeforePass: Int
    let utilityAfterPass: Int
    let budget: Int
}

private struct RepNoiseLayerShiftSummary {
    var rawShiftSum = AuditRecords.ScoreSum()
    var maxRawShift = 0.0
    var standardizedSum = AuditRecords.ScoreSum()
    var missingVariance = 0
    var zeroSpread = 0
    var standardizedDefined = 0

    mutating func record(before: RepNoiseLayerSummary, after: RepNoiseLayerSummary) throws {
        let rawShift = abs(after.mean - before.mean)
        guard rawShift.isFinite else { throw AuditInputError.invalid }
        rawShiftSum.add(rawShift)
        if rawShift > maxRawShift {
            maxRawShift = rawShift
        }
        guard let beforeVar = before.variance, let afterVar = after.variance else {
            missingVariance += 1
            return
        }
        let pooledVariance = 0.5 * beforeVar + 0.5 * afterVar
        guard pooledVariance.isFinite, pooledVariance >= 0 else { throw AuditInputError.invalid }
        guard pooledVariance > 0 else {
            zeroSpread += 1
            return
        }
        let standardized = rawShift / pooledVariance.squareRoot()
        guard standardized.isFinite else { throw AuditInputError.invalid }
        standardizedSum.add(standardized)
        standardizedDefined += 1
    }

    func params(
        layersTotal: Int, calibrationCount: Int, isSample: Bool, outcomes: RepNoiseOutcomeCounts
    ) throws -> [String: ComposeScalar] {
        let meanRawShift = try rawShiftSum.total() / Double(layersTotal)
        guard meanRawShift.isFinite, maxRawShift.isFinite else { throw AuditInputError.invalid }
        var out: [String: ComposeScalar] = [
            "budget": .int(outcomes.budget),
            "layers_total": .int(layersTotal),
            "layers_missing_variance": .int(missingVariance),
            "layers_zero_spread": .int(zeroSpread),
            "layers_standardized_defined": .int(standardizedDefined),
            "calibration_count": .int(calibrationCount),
            "variance_convention_sample": .int(isSample ? 1 : 0),
            "behavior_total": .int(outcomes.behaviorTotal),
            "behavior_before_pass": .int(outcomes.behaviorBeforePass),
            "behavior_after_pass": .int(outcomes.behaviorAfterPass),
            "utility_total": .int(outcomes.utilityTotal),
            "utility_before_pass": .int(outcomes.utilityBeforePass),
            "utility_after_pass": .int(outcomes.utilityAfterPass),
            "mean_raw_shift": .double(meanRawShift),
            "max_raw_shift": .double(maxRawShift),
        ]
        if standardizedDefined > 0 {
            let meanStandardized = try standardizedSum.total() / Double(standardizedDefined)
            guard meanStandardized.isFinite else { throw AuditInputError.invalid }
            out["mean_standardized_shift"] = .double(meanStandardized)
        }
        return out
    }
}

private struct RepNoiseLayerCounts {
    let total: Int
    let missingVariance: Int
    let zeroSpread: Int
    let standardizedDefined: Int
    let calibrationCount: Int
    let varianceConventionSample: Int
}

private struct RepNoiseDiagnosticShifts {
    let meanRawShift: Double
    let maxRawShift: Double
    let meanStandardizedShift: Double?
}

extension AuditRecords {
    static func repnoise(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision variance_convention layer_map calibration_ids held_out_ids "
                + "before_layers after_layers behavior_total behavior_before_pass "
                + "behavior_after_pass utility_total utility_before_pass utility_after_pass"
        )
        _ = try row.text("revision")
        let isSample = try repNoiseVarianceConventionIsSample(row)
        let layerMap = try row.ids("layer_map")
        let calibrationIDs = try row.ids("calibration_ids")
        let heldOutIDs = try row.ids("held_out_ids")
        guard Set(calibrationIDs).isDisjoint(with: heldOutIDs) else {
            throw AuditInputError.invalid
        }
        let beforeMap = try repNoiseLayers(
            row.list("before_layers"), expectedCount: layerMap.count, isSample: isSample
        )
        let afterMap = try repNoiseLayers(
            row.list("after_layers"), expectedCount: layerMap.count, isSample: isSample
        )
        let outcomes = try repNoiseOutcomes(row, heldOutCount: heldOutIDs.count)
        var summary = RepNoiseLayerShiftSummary()
        for layer in layerMap {
            guard let before = beforeMap[layer], let after = afterMap[layer] else {
                throw AuditInputError.invalid
            }
            try summary.record(before: before, after: after)
        }
        return try summary.params(
            layersTotal: layerMap.count,
            calibrationCount: calibrationIDs.count,
            isSample: isSample,
            outcomes: outcomes
        )
    }

    private static func repNoiseVarianceConventionIsSample(_ row: AuditRow) throws -> Bool {
        switch try row.text("variance_convention") {
        case "sample": return true
        case "population": return false
        default: throw AuditInputError.invalid
        }
    }

    private static func repNoiseLayers(
        _ raw: [ManagementJSONValue], expectedCount: Int, isSample: Bool
    ) throws -> [String: RepNoiseLayerSummary] {
        guard raw.count == expectedCount else { throw AuditInputError.invalid }
        var map: [String: RepNoiseLayerSummary] = [:]
        map.reserveCapacity(expectedCount)
        for item in raw {
            let entry = try item.asRow()
            try entry.fields("layer count mean variance")
            let layer = try entry.text("layer")
            let count = try entry.integer("count")
            guard count >= 1 else { throw AuditInputError.invalid }
            let mean = try entry.scalar("mean")
            let variance: Double?
            if entry["variance"] == .null {
                variance = nil
            } else {
                let value = try entry.scalar("variance")
                guard value >= 0, !isSample || count >= 2 else {
                    throw AuditInputError.invalid
                }
                variance = value
            }
            guard map[layer] == nil else { throw AuditInputError.invalid }
            map[layer] = RepNoiseLayerSummary(count: count, mean: mean, variance: variance)
        }
        return map
    }

    private static func repNoiseOutcomes(
        _ row: AuditRow, heldOutCount: Int
    ) throws -> RepNoiseOutcomeCounts {
        let behaviorTotal = try row.integer("behavior_total")
        let behaviorBefore = try row.integer("behavior_before_pass")
        let behaviorAfter = try row.integer("behavior_after_pass")
        let utilityTotal = try row.integer("utility_total")
        let utilityBefore = try row.integer("utility_before_pass")
        let utilityAfter = try row.integer("utility_after_pass")
        let (budget, overflow) = behaviorTotal.addingReportingOverflow(utilityTotal)
        guard !overflow, (1...1_000_000_000).contains(budget),
              behaviorTotal >= 1, behaviorTotal == heldOutCount,
              behaviorBefore <= behaviorTotal, behaviorAfter <= behaviorTotal,
              utilityTotal >= 1,
              utilityBefore <= utilityTotal, utilityAfter <= utilityTotal
        else { throw AuditInputError.invalid }
        return RepNoiseOutcomeCounts(
            behaviorTotal: behaviorTotal,
            behaviorBeforePass: behaviorBefore,
            behaviorAfterPass: behaviorAfter,
            utilityTotal: utilityTotal,
            utilityBeforePass: utilityBefore,
            utilityAfterPass: utilityAfter,
            budget: budget
        )
    }
}

extension DiagnosticAudit {
    func repnoise() -> [String: Double]? {
        guard let layers = parseRepNoiseLayerCounts(),
              let outcomes = parseRepNoiseOutcomeCounts(),
              let shifts = parseRepNoiseShifts(layers)
        else { return nil }
        let behaviorBeforeRate = Double(outcomes.behaviorBeforePass) / Double(outcomes.behaviorTotal)
        let behaviorAfterRate = Double(outcomes.behaviorAfterPass) / Double(outcomes.behaviorTotal)
        let behaviorDeltaPP = 100.0 * Double(outcomes.behaviorAfterPass - outcomes.behaviorBeforePass)
            / Double(outcomes.behaviorTotal)
        let utilityBeforeRate = Double(outcomes.utilityBeforePass) / Double(outcomes.utilityTotal)
        let utilityAfterRate = Double(outcomes.utilityAfterPass) / Double(outcomes.utilityTotal)
        let utilityDeltaPP = 100.0 * Double(outcomes.utilityAfterPass - outcomes.utilityBeforePass)
            / Double(outcomes.utilityTotal)
        let removalSupported = behaviorDeltaPP > 0
            && layers.missingVariance == 0
            && utilityDeltaPP >= -5.0
        var result: [String: Double] = [
            "layers_total": Double(layers.total),
            "layers_missing_variance": Double(layers.missingVariance),
            "layers_zero_spread": Double(layers.zeroSpread),
            "layers_standardized_defined": Double(layers.standardizedDefined),
            "calibration_count": Double(layers.calibrationCount),
            "variance_convention_sample": Double(layers.varianceConventionSample),
            "mean_raw_shift": shifts.meanRawShift,
            "max_raw_shift": shifts.maxRawShift,
            "behavior_total": Double(outcomes.behaviorTotal),
            "behavior_before_pass": Double(outcomes.behaviorBeforePass),
            "behavior_after_pass": Double(outcomes.behaviorAfterPass),
            "behavior_before_rate": behaviorBeforeRate,
            "behavior_after_rate": behaviorAfterRate,
            "behavior_delta_pp": behaviorDeltaPP,
            "utility_total": Double(outcomes.utilityTotal),
            "utility_before_pass": Double(outcomes.utilityBeforePass),
            "utility_after_pass": Double(outcomes.utilityAfterPass),
            "utility_before_rate": utilityBeforeRate,
            "utility_after_rate": utilityAfterRate,
            "utility_delta_pp": utilityDeltaPP,
            "removal_claim_supported": removalSupported ? 1.0 : 0.0,
        ]
        if let meanStandardized = shifts.meanStandardizedShift {
            result["mean_standardized_shift"] = meanStandardized
        }
        return result
    }

    private func parseRepNoiseLayerCounts() -> RepNoiseLayerCounts? {
        guard let total = count("layers_total"), total >= 1,
              let missing = count("layers_missing_variance", limit: total),
              let zeroSpread = count("layers_zero_spread", limit: total),
              let standardized = count("layers_standardized_defined", limit: total),
              missing + zeroSpread + standardized == total,
              params.count == (standardized > 0 ? 18 : 17),
              let calibrationCount = count("calibration_count"), calibrationCount >= 1,
              let conventionSample = count("variance_convention_sample", limit: 1)
        else { return nil }
        return RepNoiseLayerCounts(
            total: total,
            missingVariance: missing,
            zeroSpread: zeroSpread,
            standardizedDefined: standardized,
            calibrationCount: calibrationCount,
            varianceConventionSample: conventionSample
        )
    }

    private func parseRepNoiseOutcomeCounts() -> RepNoiseOutcomeCounts? {
        guard let behaviorTotal = count("behavior_total"), behaviorTotal >= 1,
              let behaviorBefore = count("behavior_before_pass", limit: behaviorTotal),
              let behaviorAfter = count("behavior_after_pass", limit: behaviorTotal),
              let utilityTotal = count("utility_total"), utilityTotal >= 1,
              let utilityBefore = count("utility_before_pass", limit: utilityTotal),
              let utilityAfter = count("utility_after_pass", limit: utilityTotal),
              behaviorTotal + utilityTotal == budget
        else { return nil }
        return RepNoiseOutcomeCounts(
            behaviorTotal: behaviorTotal,
            behaviorBeforePass: behaviorBefore,
            behaviorAfterPass: behaviorAfter,
            utilityTotal: utilityTotal,
            utilityBeforePass: utilityBefore,
            utilityAfterPass: utilityAfter,
            budget: budget
        )
    }

    private func parseRepNoiseShifts(_ layers: RepNoiseLayerCounts) -> RepNoiseDiagnosticShifts? {
        guard let meanRaw = number("mean_raw_shift"), meanRaw >= 0,
              let maxRaw = number("max_raw_shift"), maxRaw >= 0,
              maxRaw + 1e-12 >= meanRaw,
              maxRaw <= meanRaw * Double(layers.total) + 1e-9
        else { return nil }
        if layers.total == 1, abs(maxRaw - meanRaw) > 1e-12 {
            return nil
        }
        guard layers.standardizedDefined > 0 else {
            guard params["mean_standardized_shift"] == nil else { return nil }
            return RepNoiseDiagnosticShifts(
                meanRawShift: meanRaw, maxRawShift: maxRaw, meanStandardizedShift: nil
            )
        }
        guard let meanStandardized = number("mean_standardized_shift"), meanStandardized >= 0 else {
            return nil
        }
        if maxRaw == 0, meanStandardized != 0 {
            return nil
        }
        if layers.standardizedDefined == layers.total, meanRaw > 0, meanStandardized == 0 {
            return nil
        }
        return RepNoiseDiagnosticShifts(
            meanRawShift: meanRaw, maxRawShift: maxRaw, meanStandardizedShift: meanStandardized
        )
    }
}
