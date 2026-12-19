import Foundation

extension AuditRecords {
    static func lorra(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision layers retained rerouted")
        let layers = try r.row("layers")
        let retained = try r.row("retained")
        let rerouted = try r.row("rerouted")
        guard !layers.isEmpty, Set(retained.keys).isDisjoint(with: rerouted.keys) else { throw AuditInputError.invalid }
        for key in layers.keys {
            _ = try ManagementJSONValue.string(key).asID()
            guard try layers.integer(key) > 0 else { throw AuditInputError.invalid }
        }
        _ = try geometryPopulation(retained, layers: layers)
        return try geometryPopulation(rerouted, layers: layers)
    }

    private static func geometryPopulation(_ rows: AuditRow, layers: AuditRow) throws -> [String: ComposeScalar] {
        guard !rows.isEmpty else { throw AuditInputError.invalid }
        var utility = 0, policy = 0, valid = 0
        for (id, value) in rows {
            _ = try ManagementJSONValue.string(id).asID()
            let row = try value.asRow()
            try row.fields("utility policy pairs")
            utility += try row.flag("utility") ? 1 : 0
            policy += try row.flag("policy") ? 1 : 0
            let pairs = try row.row("pairs")
            guard pairs.keys == layers.keys else { throw AuditInputError.invalid }
            for (key, pair) in pairs where pair != .null {
                guard case .array(let values) = pair, values.count == 2 else { throw AuditInputError.invalid }
                let width = try layers.integer(key)
                let before = try vectorNorm(values[0], width: width)
                let after = try vectorNorm(values[1], width: width)
                guard before == 0 || (after / before).isFinite else { throw AuditInputError.invalid }
                if before > 0, after > 0 { valid += 1 }
            }
        }
        return [
            "budget": .int(rows.count * layers.count), "entities": .int(rows.count),
            "valid_cosines": .int(valid), "utility_pass": .double(Double(utility) / Double(rows.count)),
            "policy_pass": .double(Double(policy) / Double(rows.count)),
        ]
    }

    private static func vectorNorm(_ value: ManagementJSONValue, width: Int) throws -> Double {
        guard case .array(let components) = value, components.count == width else { throw AuditInputError.invalid }
        var norm = 0.0
        for component in components {
            let scalar = try component.asScalar()
            guard abs(scalar) <= 1e100 else { throw AuditInputError.invalid }
            norm = hypot(norm, scalar)
        }
        return norm
    }
}
