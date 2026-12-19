extension AuditRecords {
    private struct RomeManifest {
        let digest: String
        let slots: [String: String]

        init(_ row: AuditRow) throws {
            try row.fields("digest slots")
            digest = try row.text("digest")
            let values = try row.row("slots")
            guard !values.isEmpty else { throw AuditInputError.invalid }
            var entries = [String: String]()
            for (name, value) in values {
                let key = try ManagementJSONValue.string(name).asID()
                entries[key] = try value.asID()
            }
            slots = entries
        }
    }

    private struct RomeScore {
        let target: Int
        let locality: Set<String>
        let correct: Int

        init(_ row: AuditRow, digest: String, targetID: String) throws {
            try row.fields("digest target locality")
            guard try row.text("digest") == digest else { throw AuditInputError.invalid }
            target = try row.flag("target") ? 1 : 0
            let cases = try row.row("locality")
            guard !cases.isEmpty, cases[targetID] == nil else { throw AuditInputError.invalid }
            var count = 0
            for key in cases.keys {
                _ = try ManagementJSONValue.string(key).asID()
                if try cases.flag(key) { count += 1 }
            }
            locality = Set(cases.keys)
            correct = count
        }
    }

    static func rome(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision parent child approval target_id before after")
        _ = try r.text("revision")
        let target = try r.text("target_id")
        let parent = try RomeManifest(r.row("parent"))
        let child = try RomeManifest(r.row("child"))
        let approval = try r.row("approval")
        try approval.fields("parent child slot")
        guard parent.digest != child.digest, try approval.text("parent") == parent.digest,
              try approval.text("child") == child.digest else { throw AuditInputError.invalid }
        let declared = try approval.text("slot")
        let keys = Set(parent.slots.keys).union(child.slots.keys)
        let changed = keys.filter { parent.slots[$0] != child.slots[$0] }
        guard changed.count == 1, changed.contains(declared) else { throw AuditInputError.invalid }
        let before = try RomeScore(r.row("before"), digest: parent.digest, targetID: target)
        let after = try RomeScore(r.row("after"), digest: child.digest, targetID: target)
        guard before.locality == after.locality else { throw AuditInputError.invalid }
        return [
            "budget": .int(before.locality.count + 1), "target_before": .int(before.target),
            "target_after": .int(after.target), "locality_before": .int(before.correct),
            "locality_after": .int(after.correct),
        ]
    }
}
