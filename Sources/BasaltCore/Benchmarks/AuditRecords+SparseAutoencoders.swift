private struct SAESummary {
    let featureCount: Int
    let deadFeatures: Int
    let activeFeatures: Int
    let activeIntersection: Int
    let activeUnion: Int
    let reconstructionSquaredError: Double
    let referenceEnergy: Double
    let normalizedReconstructionError: Double
}

extension AuditRecords {
    static func sparseAutoencoders(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule dictionary_revision layer_revision "
                + "evaluation_partition training_partition observation_count firing_counts "
                + "reconstruction_squared_error reference_energy comparison_dictionary_revision "
                + "comparison_layer_revision comparison_firing_counts"
        )
        try validateSAEBinding(row)
        let observationCount = try row.integer("observation_count")
        guard observationCount > 0 else { throw AuditInputError.invalid }
        let firingCounts = try saeCounts(row.list("firing_counts"), limit: observationCount)
        let comparisonCounts = try saeCounts(row.list("comparison_firing_counts"), limit: observationCount)
        guard comparisonCounts.count == firingCounts.count else { throw AuditInputError.invalid }
        let rawError = try row.scalar("reconstruction_squared_error")
        let referenceEnergy = try row.scalar("reference_energy")
        guard rawError >= 0,
              referenceEnergy > 0,
              (rawError / referenceEnergy).isFinite
        else { throw AuditInputError.invalid }
        let reconstructionSquaredError = rawError == 0 ? 0.0 : rawError
        let counts = summarizeSAEActivity(primary: firingCounts, comparison: comparisonCounts)
        return [
            "budget": .int(observationCount),
            "feature_count": .int(firingCounts.count),
            "dead_features": .int(counts.dead),
            "active_intersection_count": .int(counts.intersection),
            "active_union_count": .int(counts.union),
            "reconstruction_squared_error": .double(reconstructionSquaredError),
            "reference_energy": .double(referenceEnergy),
        ]
    }

    private static func validateSAEBinding(_ row: AuditRow) throws {
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let dictionaryRevision = try row.text("dictionary_revision")
        let layerRevision = try row.text("layer_revision")
        let evaluationPartition = try row.text("evaluation_partition")
        let trainingPartition = try row.text("training_partition")
        let comparisonDictionaryRevision = try row.text("comparison_dictionary_revision")
        let comparisonLayerRevision = try row.text("comparison_layer_revision")
        guard evaluationPartition != trainingPartition,
              comparisonDictionaryRevision == dictionaryRevision,
              comparisonLayerRevision == layerRevision
        else { throw AuditInputError.invalid }
    }

    private static func saeCounts(_ raw: [ManagementJSONValue], limit: Int) throws -> [Int] {
        guard !raw.isEmpty, raw.count <= 1_000_000_000 else { throw AuditInputError.invalid }
        let maxCount = Int64(limit)
        var counts: [Int] = []
        counts.reserveCapacity(raw.count)
        for item in raw {
            guard let value = item.intValue, (0...maxCount).contains(value) else {
                throw AuditInputError.invalid
            }
            counts.append(Int(value))
        }
        return counts
    }

    private static func summarizeSAEActivity(
        primary: [Int], comparison: [Int]
    ) -> (dead: Int, intersection: Int, union: Int) {
        var dead = 0
        var intersection = 0
        var union = 0
        for index in primary.indices {
            let primaryActive = primary[index] > 0
            let comparisonActive = comparison[index] > 0
            if !primaryActive { dead += 1 }
            if primaryActive && comparisonActive { intersection += 1 }
            if primaryActive || comparisonActive { union += 1 }
        }
        return (dead, intersection, union)
    }
}

extension DiagnosticAudit {
    func sparseAutoencoders() -> [String: Double]? {
        guard params.count == 9, budget > 0, let summary = parseSAE() else { return nil }
        return saeMetrics(summary)
    }

    private func parseSAE() -> SAESummary? {
        guard let featureCount = count("feature_count"), featureCount > 0,
              let deadFeatures = count("dead_features", limit: featureCount)
        else { return nil }
        let activeFeatures = featureCount - deadFeatures
        guard let activeIntersection = count("active_intersection_count", limit: activeFeatures),
              let activeUnion = count("active_union_count", limit: featureCount),
              activeUnion >= activeFeatures,
              let rawError = number("reconstruction_squared_error"),
              rawError >= 0,
              let referenceEnergy = number("reference_energy"),
              referenceEnergy > 0
        else { return nil }
        let reconstructionSquaredError = rawError == 0 ? 0.0 : rawError
        let normalizedError = reconstructionSquaredError / referenceEnergy
        guard normalizedError.isFinite else { return nil }
        return SAESummary(
            featureCount: featureCount,
            deadFeatures: deadFeatures,
            activeFeatures: activeFeatures,
            activeIntersection: activeIntersection,
            activeUnion: activeUnion,
            reconstructionSquaredError: reconstructionSquaredError,
            referenceEnergy: referenceEnergy,
            normalizedReconstructionError: normalizedError
        )
    }

    private func saeMetrics(_ s: SAESummary) -> [String: Double] {
        let deadFraction = Double(s.deadFeatures) / Double(s.featureCount)
        let jaccard = s.activeUnion > 0 ? Double(s.activeIntersection) / Double(s.activeUnion) : 0.0
        let passesNonconstant = s.normalizedReconstructionError < 1.0 ? 1.0 : 0.0
        return [
            "feature_count": Double(s.featureCount),
            "dead_features": Double(s.deadFeatures),
            "active_features": Double(s.activeFeatures),
            "dead_feature_fraction": deadFraction,
            "active_intersection_count": Double(s.activeIntersection),
            "active_union_count": Double(s.activeUnion),
            "active_set_jaccard": jaccard,
            "reconstruction_squared_error": s.reconstructionSquaredError,
            "reference_energy": s.referenceEnergy,
            "normalized_reconstruction_error": s.normalizedReconstructionError,
            "passes_nonconstant_check": passesNonconstant,
        ]
    }
}
