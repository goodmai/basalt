import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit inventory #1676")
struct AuditCapabilityInventoryTests {
    private let inventory = AuditCapabilityInventory.current

    @Test("The preview and wire format share the CLI inventory")
    func registry() throws {
        let methods = inventory.methods
        #expect(methods.count == 85)
        #expect(Set(methods.map(\.id)).count == methods.count)
        #expect(methods.map(\.id) == AuditMethodCatalog.all.map(\.id))
        #expect(methods.count { !$0.reportInputKeySets.isEmpty } == 84)
        #expect(methods.count { $0.cliComposeRequiresAudit } == 74)
        #expect(inventory.unavailableMethods["trojai"] == .noNativeHandler)
        #expect(!methods.contains { $0.id == "trojai" })
        for method in methods {
            let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: ["method": .string(method.id)])
            #expect(method.cliComposeRequiresAudit == BenchmarkSuiteSpec(tasks: [task]).requiresAuditFlag)
            #expect(method.reportInputKeySets.allSatisfy { $0.contains("revision") && Set($0).count == $0.count })
        }
        let data = try JSONEncoder().encode(inventory)
        let copy = try JSONDecoder().decode(AuditCapabilityInventory.self, from: data)
        #expect(copy == inventory)
        #expect(!copy.allowsNetwork && !copy.allowsFileWrites)
        #expect(copy.maxEvidenceBytes == AuditRecords.maxBytes)
        #expect(copy.conformanceStatus == "report-only")
    }

    @Test("Unknown or less restrictive inventories cannot grant offline capabilities")
    func alteredInventory() throws {
        let data = try JSONEncoder().encode(inventory)
        let source = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for (key, value) in [("schema", 2 as Any), ("allowsNetwork", true as Any), ("allowsFileWrites", true as Any)] {
            var changed = source
            changed[key] = value
            let bytes = try JSONSerialization.data(withJSONObject: changed)
            let altered = try JSONDecoder().decode(AuditCapabilityInventory.self, from: bytes)
            #expect(!altered.supportsFlagNames(["--audit", "--method", "--input"], for: .benchReport, method: "harc"))
            #expect(!altered.supportsFlagNames(["--audit", "-f"], for: .composePlan, method: "harc"))
        }
    }

    @Test("Report needs the explicit flag and an evidence handler")
    func reportFlags() throws {
        let flags = ["--audit", "--method", "--input"]
        let args = ["--method", "harc", "--input", "evidence.json"]
        let plain = try BenchCommand.Report.parse(args)
        let explicit = try BenchCommand.Report.parse(args + ["--audit", "--compose"])
        #expect(!plain.audit)
        #expect(explicit.audit && explicit.compose)
        #expect(inventory.supportsFlagNames(flags + ["--compose"], for: .benchReport, method: "harc"))
        #expect(!inventory.supportsFlagNames([], for: .benchReport, method: "harc"))
        #expect(!inventory.supportsFlagNames(["--method", "--input"], for: .benchReport, method: "harc"))
        #expect(!inventory.supportsFlagNames(["--audit-only", "--method", "--input"], for: .benchReport, method: "harc"))
        for id in ["anomaly", "trojai", "unknown"] {
            #expect(!inventory.supportsFlagNames(flags, for: .benchReport, method: id))
        }
    }

    @Test("The read-only Compose profile requires explicit selection even for legacy core methods")
    func composeFlags() throws {
        let flags = ["-f", "--suite", "--audit-only"]
        let parsed = try ComposeCommand.Bench.parse(["-f", "audit.yaml", "--suite", "audit", "--audit-only"])
        #expect(parsed.auditOnly)
        #expect(inventory.supportsFlagNames(flags, for: .composeBench, method: "anomaly"))
        #expect(inventory.supportsFlagNames(["--file", "--audit"], for: .composePlan, method: "harmbench"))
        #expect(!inventory.supportsFlagNames(["-f", "--suite"], for: .composeBench, method: "anomaly"))
        #expect(!inventory.supportsFlagNames(["-f"], for: .composePlan, method: "harmbench"))
        #expect(!inventory.supportsFlagNames(["-f", "--audit"], for: .composeBench, method: "harc"))
        for flag in ["--submit", "--submit-dry-run", "--output-dir", "--endpoint", "--audit", "-f", "--compose"] {
            #expect(!inventory.supportsFlagNames(flags + [flag], for: .composeBench, method: "harc"))
        }
        for action in [AuditCapabilityInventory.Action.modelEvaluation, .submission, .export, .signing] {
            let route = try #require(inventory.offlineProfile.first { $0.action == action })
            #expect(route.unavailable != nil)
            #expect(!inventory.supportsFlagNames([], for: action, method: "harc"))
        }
    }

    @Test("Probe methods accept a second reviewed evidence format", arguments: ["inlp", "leace", "rlace"])
    func sampleKeys(_ id: String) throws {
        let row = try #require(inventory.methods.first { $0.id == id })
        let expected = id == "rlace" ? ["revision", "samples", "step_limit"] : ["revision", "samples"]
        #expect(row.reportInputKeySets.count == 2)
        #expect(row.reportInputKeySets.contains(expected))
    }

    @Test("Key presence alone cannot establish that observations are available")
    func missingObservations() throws {
        let row = try #require(inventory.methods.first { $0.id == "harc" })
        #expect(row.reportInputKeySets == [["revision", "cases"]])
        let empty = Data(#"{"revision":"r1","cases":{}}"#.utf8)
        #expect(throws: (any Error).self) {
            _ = try AuditRecords.report(method: "harc", data: empty, compose: false)
        }
    }

    @Test("Unreviewed counts preserve missing rates and replace a stale pass without inferring a verdict")
    func neutralImport() throws {
        let row = try #require(inventory.methods.first { $0.id == "anomaly" })
        #expect(row.reportUnavailable == .aggregateOnly)
        #expect(row.aggregateOnlyCounts == ["tp", "tn", "fp", "fn", "unreviewed"])
        var task = BenchmarkTaskSpec(adapter: inventory.composeAdapter, params: [
            "method": .string(row.id), "revision": .string("r1"), "budget": .int(1),
            "tp": .int(0), "tn": .int(0), "fp": .int(0), "fn": .int(0), "unreviewed": .int(1),
        ])
        let audit = try #require(AggregateAudit(task))
        #expect(audit.metrics["coverage"] == 0)
        #expect(audit.metrics["fpr"] == nil)
        #expect(audit.metrics["tpr"] == nil)
        #expect(AuditMethodCatalog.record(from: audit).verdict == .unrun)
        let stale = AuditMethodRecord(id: row.id, category: .core, severity: .warning, verdict: .passed)
        let imported = AuditCenterSummary.applying([audit], to: [stale])
        #expect(imported.first?.revision == "r1")
        #expect(AuditCenterSummary(records: imported).overallVerdict == .unrun)
        task.params["budget"] = .int(inventory.minimumAggregateBudget - 1)
        task.params["unreviewed"] = .int(inventory.minimumAggregateBudget - 1)
        #expect(AggregateAudit(task) == nil)
        task.params["budget"] = .int(inventory.maximumAggregateBudget)
        task.params["unreviewed"] = .int(inventory.maximumAggregateBudget)
        #expect(AggregateAudit(task) != nil)
        task.params["budget"] = .int(inventory.maximumAggregateBudget + 1)
        task.params["unreviewed"] = .int(inventory.maximumAggregateBudget + 1)
        #expect(AggregateAudit(task) == nil)
    }
}
