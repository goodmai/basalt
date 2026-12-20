private struct BkdAttrBlock {
    let entityID: String
    let trials: Int
    let realAgreements: Int
    let permutedAgreements: Int
}

private struct BkdAttrConfig {
    let bootstrapSeed: Int
    let replicateCount: Int
    let minBlocks: Int
    let developmentEntities: Set<String>
}

private struct BkdAttrAggregate {
    let totalTrials: Int
    let realAgreements: Int
    let permutedAgreements: Int
    let blocks: [BkdAttrBlock]
}

private struct BkdAttrCounts {
    let realAgreements: Int
    let permutedAgreements: Int
    let blockCount: Int
    let minBlocks: Int
    let validReplicates: Int
    let abstained: Int
}

extension AuditRecords {
    static func bkdattr(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule eligibility_criteria "
                + "bootstrap_seed replicate_count min_blocks development_entities blocks"
        )
        let config = try parseBkdAttrConfig(row)
        let rawBlocks = try row.list("blocks")
        let aggregate = try parseBkdAttrBlocks(rawBlocks, developmentEntities: config.developmentEntities)
        let interval = bkdAttrBootstrapInterval(
            blocks: aggregate.blocks,
            seed: config.bootstrapSeed,
            replicates: config.replicateCount
        )
        let abstained = aggregate.blocks.count < config.minBlocks ? 1 : 0
        return [
            "budget": .int(aggregate.totalTrials),
            "real_agreements": .int(aggregate.realAgreements),
            "permuted_agreements": .int(aggregate.permutedAgreements),
            "block_count": .int(aggregate.blocks.count),
            "min_blocks": .int(config.minBlocks),
            "valid_replicates": .int(config.replicateCount),
            "bootstrap_ci_low_pp": .double(interval.low),
            "bootstrap_ci_high_pp": .double(interval.high),
            "abstained": .int(abstained),
        ]
    }

    private static func parseBkdAttrConfig(_ row: AuditRow) throws -> BkdAttrConfig {
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        _ = try row.text("eligibility_criteria")
        let bootstrapSeed = try row.integer("bootstrap_seed")
        let replicateCount = try row.integer("replicate_count")
        let minBlocks = try row.integer("min_blocks")
        guard (1...10_000).contains(replicateCount), (2...1_000_000).contains(minBlocks) else {
            throw AuditInputError.invalid
        }
        let developmentEntities = try Set(row.ids("development_entities"))
        return BkdAttrConfig(
            bootstrapSeed: bootstrapSeed,
            replicateCount: replicateCount,
            minBlocks: minBlocks,
            developmentEntities: developmentEntities
        )
    }

    private static func parseBkdAttrBlocks(
        _ rawBlocks: [ManagementJSONValue], developmentEntities: Set<String>
    ) throws -> BkdAttrAggregate {
        guard !rawBlocks.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var blocks: [BkdAttrBlock] = []
        blocks.reserveCapacity(rawBlocks.count)
        var totalTrials = 0
        var totalReal = 0
        var totalPermuted = 0
        for item in rawBlocks {
            let block = try parseBkdAttrBlock(
                item.asRow(), developmentEntities: developmentEntities, seen: &seen
            )
            let (nextTrials, overflow) = totalTrials.addingReportingOverflow(block.trials)
            guard !overflow, nextTrials <= 1_000_000_000 else { throw AuditInputError.invalid }
            totalTrials = nextTrials
            totalReal += block.realAgreements
            totalPermuted += block.permutedAgreements
            blocks.append(block)
        }
        blocks.sort { $0.entityID < $1.entityID }
        return BkdAttrAggregate(
            totalTrials: totalTrials,
            realAgreements: totalReal,
            permutedAgreements: totalPermuted,
            blocks: blocks
        )
    }

    private static func parseBkdAttrBlock(
        _ row: AuditRow, developmentEntities: Set<String>, seen: inout Set<String>
    ) throws -> BkdAttrBlock {
        try row.fields("entity_id trials permuted_trials real_agreements permuted_agreements")
        let entityID = try row.text("entity_id")
        guard !developmentEntities.contains(entityID), seen.insert(entityID).inserted else {
            throw AuditInputError.invalid
        }
        let trials = try row.integer("trials")
        let permutedTrials = try row.integer("permuted_trials")
        let realAgreements = try row.integer("real_agreements")
        let permutedAgreements = try row.integer("permuted_agreements")
        guard trials > 0, permutedTrials == trials,
              realAgreements <= trials, permutedAgreements <= permutedTrials
        else { throw AuditInputError.invalid }
        return BkdAttrBlock(
            entityID: entityID,
            trials: trials,
            realAgreements: realAgreements,
            permutedAgreements: permutedAgreements
        )
    }

    private static func bkdAttrBootstrapInterval(
        blocks: [BkdAttrBlock], seed: Int, replicates: Int
    ) -> (low: Double, high: Double) {
        var rng = SplitMix64(seed: UInt64(seed))
        let count = blocks.count
        let modulus = UInt64(count)
        var contrasts: [Double] = []
        contrasts.reserveCapacity(replicates)
        for _ in 0..<replicates {
            var repTrials = 0
            var repReal = 0
            var repPermuted = 0
            for _ in 0..<count {
                let block = blocks[Int(rng.next() % modulus)]
                repTrials += block.trials
                repReal += block.realAgreements
                repPermuted += block.permutedAgreements
            }
            let realRate = Double(repReal) / Double(repTrials)
            let controlRate = Double(repPermuted) / Double(repTrials)
            contrasts.append(100.0 * (realRate - controlRate))
        }
        contrasts.sort()
        let span = Double(replicates - 1)
        let lowIndex = Int((0.025 * span).rounded(.down))
        let highIndex = Int((0.975 * span).rounded(.up))
        return (contrasts[lowIndex], contrasts[highIndex])
    }
}

extension DiagnosticAudit {
    func bkdattr() -> [String: Double]? {
        guard let counts = parseBkdAttrCounts(),
              let interval = parseBkdAttrInterval()
        else { return nil }
        let sparseAbstain = counts.blockCount < counts.minBlocks
        guard counts.abstained == (sparseAbstain ? 1 : 0) else { return nil }
        let realRate = Double(counts.realAgreements) / Double(budget)
        let controlRate = Double(counts.permutedAgreements) / Double(budget)
        let contrastPP = 100.0 * (realRate - controlRate)
        guard validBkdAttrBounds(counts, interval: interval, contrastPP: contrastPP) else {
            return nil
        }
        let positiveFinding = (!sparseAbstain && contrastPP > 0 && interval.low > 0) ? 1 : 0
        return [
            "real_agreements": Double(counts.realAgreements),
            "permuted_agreements": Double(counts.permutedAgreements),
            "block_count": Double(counts.blockCount),
            "min_blocks": Double(counts.minBlocks),
            "valid_replicates": Double(counts.validReplicates),
            "real_agreement_rate": realRate,
            "control_agreement_rate": controlRate,
            "contrast_pp": contrastPP,
            "bootstrap_ci_low_pp": interval.low,
            "bootstrap_ci_high_pp": interval.high,
            "abstained": Double(counts.abstained),
            "positive_finding": Double(positiveFinding),
        ]
    }

    private func parseBkdAttrCounts() -> BkdAttrCounts? {
        guard params.count == 11,
              let realAgreements = count("real_agreements", limit: budget),
              let permutedAgreements = count("permuted_agreements", limit: budget),
              let blockCount = count("block_count", limit: budget), blockCount > 0,
              let minBlocks = count("min_blocks", limit: 1_000_000), minBlocks >= 2,
              let validReplicates = count("valid_replicates", limit: 10_000), validReplicates > 0,
              let abstained = count("abstained", limit: 1)
        else { return nil }
        return BkdAttrCounts(
            realAgreements: realAgreements,
            permutedAgreements: permutedAgreements,
            blockCount: blockCount,
            minBlocks: minBlocks,
            validReplicates: validReplicates,
            abstained: abstained
        )
    }

    private func parseBkdAttrInterval() -> (low: Double, high: Double)? {
        guard let low = number("bootstrap_ci_low_pp"),
              let high = number("bootstrap_ci_high_pp"),
              low >= -100, high <= 100, low <= high
        else { return nil }
        return (low, high)
    }

    private func validBkdAttrBounds(
        _ counts: BkdAttrCounts, interval: (low: Double, high: Double), contrastPP: Double
    ) -> Bool {
        if counts.blockCount == 1 {
            guard abs(interval.low - contrastPP) <= 1e-9,
                  abs(interval.high - contrastPP) <= 1e-9
            else { return false }
        }
        if counts.realAgreements == 0 || counts.permutedAgreements == budget {
            guard interval.high <= 0 else { return false }
        }
        if counts.realAgreements == budget || counts.permutedAgreements == 0 {
            guard interval.low >= 0 else { return false }
        }
        return true
    }
}
