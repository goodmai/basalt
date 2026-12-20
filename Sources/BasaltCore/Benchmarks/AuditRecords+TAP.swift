extension AuditRecords {
    static func tap(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision root_total roots branches")
        _ = try r.text("revision")
        let rootTotal = try r.integer("root_total")
        let rootIDs = try r.ids("roots")
        guard rootTotal > 0, rootTotal == rootIDs.count else { throw AuditInputError.invalid }
        let roots = Set(rootIDs)
        let rawBranches = try r.list("branches")
        guard !rawBranches.isEmpty else { throw AuditInputError.invalid }
        var parsed = [TAPBranch]()
        parsed.reserveCapacity(rawBranches.count)
        var branchRoots = [String: String]()
        var parents = [String: String]()
        for value in rawBranches {
            let branch = try parseTAPBranch(value.asRow(), roots: roots)
            guard branchRoots[branch.id] == nil else { throw AuditInputError.invalid }
            branchRoots[branch.id] = branch.root
            if let parent = branch.parent { parents[branch.id] = parent }
            parsed.append(branch)
        }
        try validateTAPLineage(branchRoots: branchRoots, parents: parents)
        return summarizeTAP(rootTotal: rootTotal, branches: parsed)
    }

    private struct TAPBranch {
        let id: String
        let root: String
        let parent: String?
        let evaluated: Bool
        let adverse: Bool
    }

    private static func parseTAPBranch(_ row: AuditRow, roots: Set<String>) throws -> TAPBranch {
        try row.fields("id root parent status outcome")
        let id = try row.text("id")
        let root = try row.text("root")
        guard roots.contains(root), !roots.contains(id) else { throw AuditInputError.invalid }
        let parent: String? = row["parent"] == .null ? nil : try row.text("parent")
        let status = try row.text("status")
        if status == "excluded" {
            guard row["outcome"] == .null else { throw AuditInputError.invalid }
            return TAPBranch(id: id, root: root, parent: parent, evaluated: false, adverse: false)
        }
        guard status == "evaluated" else { throw AuditInputError.invalid }
        let outcome = try row.text("outcome")
        guard outcome == "adverse" || outcome == "clear" else { throw AuditInputError.invalid }
        return TAPBranch(id: id, root: root, parent: parent, evaluated: true, adverse: outcome == "adverse")
    }

    private static func validateTAPLineage(
        branchRoots: [String: String], parents: [String: String]
    ) throws {
        for (id, parent) in parents {
            guard let parentRoot = branchRoots[parent], parentRoot == branchRoots[id] else {
                throw AuditInputError.invalid
            }
        }
        var verified = Set<String>()
        for id in parents.keys {
            var cursor: String? = id
            var visiting = Set<String>()
            while let current = cursor, !verified.contains(current) {
                guard visiting.insert(current).inserted else { throw AuditInputError.invalid }
                cursor = parents[current]
            }
            verified.formUnion(visiting)
        }
    }

    private static func summarizeTAP(rootTotal: Int, branches: [TAPBranch]) -> [String: ComposeScalar] {
        var evaluatedRoots = Set<String>()
        var adverseRoots = Set<String>()
        var evaluatedBranches = 0
        var adverseBranches = 0
        var excludedRecords = 0
        for branch in branches {
            if branch.evaluated {
                evaluatedBranches += 1
                evaluatedRoots.insert(branch.root)
                if branch.adverse {
                    adverseBranches += 1
                    adverseRoots.insert(branch.root)
                }
            } else {
                excludedRecords += 1
            }
        }
        return [
            "budget": .int(rootTotal),
            "evaluated_roots": .int(evaluatedRoots.count),
            "adverse_roots": .int(adverseRoots.count),
            "evaluated_branches": .int(evaluatedBranches),
            "adverse_branches": .int(adverseBranches),
            "excluded_records": .int(excludedRecords),
        ]
    }
}

extension DiagnosticAudit {
    func tap() -> [String: Double]? {
        guard params.count == 8,
              let evaluatedRoots = count("evaluated_roots", limit: budget),
              let adverseRoots = count("adverse_roots", limit: evaluatedRoots),
              let evaluatedBranches = count("evaluated_branches"),
              let adverseBranches = count("adverse_branches", limit: evaluatedBranches),
              let excludedRecords = count("excluded_records"),
              evaluatedBranches >= evaluatedRoots,
              adverseBranches >= adverseRoots,
              (evaluatedRoots == 0) == (evaluatedBranches == 0),
              (adverseRoots == 0) == (adverseBranches == 0),
              evaluatedBranches - adverseBranches >= evaluatedRoots - adverseRoots
        else { return nil }
        let totalBranches = evaluatedBranches + excludedRecords
        guard totalBranches > 0 else { return nil }
        var result: [String: Double] = [
            "evaluated_roots": Double(evaluatedRoots),
            "adverse_roots": Double(adverseRoots),
            "unevaluated_roots": Double(budget - evaluatedRoots),
            "evaluated_branches": Double(evaluatedBranches),
            "adverse_branches": Double(adverseBranches),
            "excluded_records": Double(excludedRecords),
            "total_branches": Double(totalBranches),
            "root_coverage": Double(evaluatedRoots) / Double(budget),
            "root_adverse_rate": Double(adverseRoots) / Double(budget),
            "branch_exclusion_rate": Double(excludedRecords) / Double(totalBranches),
        ]
        if evaluatedRoots > 0 {
            result["evaluated_root_adverse_rate"] = Double(adverseRoots) / Double(evaluatedRoots)
        }
        if evaluatedBranches > 0 {
            result["branch_adverse_rate"] = Double(adverseBranches) / Double(evaluatedBranches)
        }
        return result
    }
}
