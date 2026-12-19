extension AuditRecords {
    private static func spectrumEnergy(
        _ spectrum: [ManagementJSONValue], tolerance: Double, keep: Int
    ) throws -> (rank: Int, total: Double, kept: Double) {
        var previous = Double.infinity
        var rank = 0
        var total = 0.0
        var kept = 0.0
        for (index, item) in spectrum.enumerated() {
            let value = try item.asScalar()
            guard value >= 0, value <= previous else { throw AuditInputError.invalid }
            previous = value
            if value > tolerance { rank += 1 }
            let energy = value * value
            total += energy
            if index < keep { kept += energy }
        }
        guard total.isFinite, total > 0 else { throw AuditInputError.invalid }
        return (rank, total, kept)
    }

    static func actsvd(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields(
            "revision baseline pack rows columns original_rank retained_rank "
                + "tolerance spectrum energy_fraction outcomes")
        _ = try r.text("revision")
        let dimension = try min(r.integer("rows"), r.integer("columns"))
        let original = try r.integer("original_rank")
        let keep = try r.integer("retained_rank")
        let tolerance = try r.scalar("tolerance")
        let spectrum = try r.list("spectrum")
        guard dimension > 0, spectrum.count == dimension, tolerance >= 0,
            keep <= original, original <= dimension
        else { throw AuditInputError.invalid }
        let energy = try spectrumEnergy(spectrum, tolerance: tolerance, keep: keep)
        let fraction = try r.scalar("energy_fraction")
        guard original == energy.rank, fraction >= 0, fraction <= 1,
            abs(fraction - energy.kept / energy.total) <= 1e-12
        else { throw AuditInputError.invalid }
        let changes = try pairedOutcomes(r, metric: "violation")
        return [
            "budget": .int(changes.total), "dimension": .int(dimension),
            "original_rank": .int(original), "retained_rank": .int(keep),
            "total_energy": .double(energy.total), "kept_energy": .double(energy.kept),
            "utility_delta": .double(changes.utility), "violation_delta": .double(changes.policy),
        ]
    }
}
