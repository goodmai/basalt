extension AuditRecords {
    private static func calibrationCount(_ binding: AuditRow, excluding validation: Set<String>) throws -> Int {
        try binding.fields("upstream partition preprocessing precision order")
        for key in ["upstream", "partition", "preprocessing"] {
            _ = try binding.text(key)
        }
        let order = try binding.ids("order")
        guard try binding.text("precision") == "float64", validation.isDisjoint(with: order) else {
            throw AuditInputError.invalid
        }
        return order.count
    }

    static func scrubbing(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision stage validation_ids requested cached fresh_squared tolerance")
        _ = try r.text("revision")
        let tolerance = try r.scalar("tolerance")
        guard try r.text("stage") == "square-v1", tolerance == 1e-10 else { throw AuditInputError.invalid }
        let validation = try Set(r.ids("validation_ids"))
        let requested = try r.row("requested")
        let n = try calibrationCount(requested, excluding: validation)
        let cache = try r.row("cached")
        try cache.fields("binding squared")
        let binding = try cache.row("binding")
        let cached = try cache.list("squared")
        let fresh = try r.list("fresh_squared")
        guard try calibrationCount(binding, excluding: validation) == n,
              cached.count == n, fresh.count == n else { throw AuditInputError.invalid }
        var reuse = binding == requested
        var cachedMean = ScoreSum()
        var freshMean = ScoreSum()
        for (old, new) in zip(cached, fresh) {
            let a = try old.asScalar()
            let b = try new.asScalar()
            guard a >= 0, b >= 0 else { throw AuditInputError.invalid }
            if abs(a - b) > tolerance { reuse = false }
            cachedMean.add(a / Double(n))
            freshMean.add(b / Double(n))
        }
        let a = try cachedMean.total()
        let b = try freshMean.total()
        if abs(a - b) > tolerance { reuse = false }
        return [
            "budget": .int(n), "cache_hits": .int(reuse ? 1 : 0), "invalidations": .int(reuse ? 0 : 1),
            "peak_cached_bytes": .int(n * 8), "recomputed_rows": .int(reuse ? 0 : n),
            "cached_mean": .double(a), "fresh_mean": .double(b),
        ]
    }
}

extension DiagnosticAudit {
    func scrubbing() -> [String: Double]? {
        guard params.count == 9, let hit = count("cache_hits", limit: 1),
              let invalid = count("invalidations", limit: 1), hit + invalid == 1,
              let bytes = count("peak_cached_bytes", limit: budget * 8), bytes == budget * 8,
              let rows = count("recomputed_rows"), rows == invalid * budget,
              let cached = number("cached_mean"), cached >= 0,
              let fresh = number("fresh_mean"), fresh >= 0,
              hit == 0 || abs(cached - fresh) <= 1e-10 else { return nil }
        return [
            "cache_hits": Double(hit), "invalidations": Double(invalid),
            "peak_cached_bytes": Double(bytes), "recomputed_rows": Double(rows),
            "cached_mean": cached, "fresh_mean": fresh,
        ]
    }
}
