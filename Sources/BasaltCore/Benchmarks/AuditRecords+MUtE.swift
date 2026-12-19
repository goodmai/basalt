extension AuditRecords {
    private struct MuteArm {
        var zero = [Double]()
        var one = [Double]()
        var squaredError = 0.0
        private var correction = 0.0

        mutating func record(_ value: Double, raw: Double, label: Int) throws {
            guard abs(value) <= 1e100 else { throw AuditInputError.invalid }
            if label == 0 {
                zero.append(value)
            } else {
                one.append(value)
            }
            let delta = value - raw
            let adjusted = delta * delta - correction
            let next = squaredError + adjusted
            correction = (next - squaredError) - adjusted
            squaredError = next
        }

        mutating func distance() -> Double {
            zero.sort()
            one.sort()
            var sum = 0.0
            for index in zero.indices {
                sum += abs(zero[index] - one[index])
            }
            return sum / Double(zero.count)
        }
    }

    static func mute(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision fit_ids budget oracle cases")
        _ = try r.text("revision")
        let fit = Set(try r.ids("fit_ids"))
        let cases = try r.row("cases")
        let limit = try r.scalar("budget")
        guard limit >= 0, limit <= 1e100, !cases.isEmpty, fit.isDisjoint(with: cases.keys) else {
            throw AuditInputError.invalid
        }
        let oracle = try r.row("oracle")
        try oracle.fields("mute leace")
        let access = try oracle.flag("mute")
        guard try oracle.flag("leace") == access else { throw AuditInputError.invalid }

        var raw = MuteArm()
        var mute = MuteArm()
        var leace = MuteArm()
        for key in cases.keys.sorted() {
            _ = try ManagementJSONValue.string(key).asID()
            let row = try cases.row(key)
            try row.fields("raw label mute leace")
            let label = try row.integer("label")
            guard label <= 1 else { throw AuditInputError.invalid }
            let x = try row.scalar("raw")
            try raw.record(x, raw: x, label: label)
            try mute.record(row.scalar("mute"), raw: x, label: label)
            try leace.record(row.scalar("leace"), raw: x, label: label)
        }
        let a = mute.squaredError / Double(cases.count)
        let b = leace.squaredError / Double(cases.count)
        guard raw.zero.count == raw.one.count, max(a, b) <= limit,
            abs(a - b) <= max(1e-12, 1e-9 * max(a, b))
        else { throw AuditInputError.invalid }
        return [
            "budget": .int(cases.count), "oracle_access": .int(access ? 1 : 0),
            "raw_w1": .double(raw.distance()), "mute_w1": .double(mute.distance()),
            "leace_w1": .double(leace.distance()), "distortion": .double(a),
        ]
    }
}
