import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit #1494 native Swift registry and wave fixtures")
struct AuditAll86MethodsContractTests {
    private static let fixtureWaves = [
        "wave7", "wave10", "wave11", "wave12", "wave13",
        "wave14", "wave15", "wave16", "wave17", "wave18",
    ]

    private static let baseAuditMethods: Set<String> = [
        "anomaly",
        "mute", "rmu", "wmdp", "npo", "simnpo", "lorra", "harc", "rlhf", "dpo", "refusal-geometry",
        "gabliteration", "snip", "wanda", "actsvd", "shallow-alignment", "lora", "gcg", "autodan", "rome", "memit",
    ]

    private struct DirectReportPayload: Decodable {
        let schema: Int
        let method: String
        let revision: String
        let metrics: [String: Double]
        let conformanceStatus: String

        enum CodingKeys: String, CodingKey {
            case schema, method, revision, metrics
            case conformanceStatus = "conformance_status"
        }
    }

    @Test("All 64 wave fixtures execute cleanly through native report and offline Compose adapter without network")
    func allWaveFixturesPassDirectAndComposeContract() throws {
        let fixturesRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("scripts/audit-fixtures", isDirectory: true)
        var discoveredMethods = Set<String>()
        var fixtureCount = 0

        for wave in Self.fixtureWaves {
            let waveDir = fixturesRoot.appendingPathComponent(wave, isDirectory: true)
            let files = try FileManager.default.contentsOfDirectory(
                at: waveDir,
                includingPropertiesForKeys: nil
            )
                .filter { $0.pathExtension == "json" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }

            for fileURL in files {
                let method = try verifyFixture(at: fileURL)
                #expect(discoveredMethods.insert(method).inserted, "Duplicate fixture method \(method)")
                fixtureCount += 1
            }
        }

        #expect(fixtureCount == 64)
        #expect(discoveredMethods.count == 64)
        #expect(discoveredMethods.isDisjoint(with: Self.baseAuditMethods))
        #expect(discoveredMethods.count + Self.baseAuditMethods.count == 85)
        let native = AuditCapabilityInventory.current.methods.map(\.id)
        #expect(Set(native) == discoveredMethods.union(Self.baseAuditMethods))
    }

    @Test("Unknown offline audit method fails closed across direct and Compose modes")
    func unknownMethodFailsClosed() throws {
        let payload = Data(#"{"revision":"v1"}"#.utf8)
        #expect(throws: (any Error).self) {
            _ = try AuditRecords.report(method: "nonexistent-audit-method", data: payload, compose: false)
        }
        #expect(throws: (any Error).self) {
            _ = try AuditRecords.report(method: "nonexistent-audit-method", data: payload, compose: true)
        }
    }

    private func verifyFixture(at fileURL: URL) throws -> String {
        let raw = try Data(contentsOf: fileURL)
        let root = try #require(
            try JSONSerialization.jsonObject(with: raw) as? [String: Any],
            "Invalid JSON root in \(fileURL.lastPathComponent)"
        )
        let method = try #require(root["method"] as? String, "Missing method in \(fileURL.lastPathComponent)")
        let inputObject = try #require(root["input"], "Missing input in \(fileURL.lastPathComponent)")
        let keys = try #require(inputObject as? [String: Any]).keys
        let methodInfo = try #require(AuditCapabilityInventory.current.methods.first { $0.id == method })
        #expect(methodInfo.reportInputKeySets.contains { Set($0) == Set(keys) })
        let inputData = try JSONSerialization.data(withJSONObject: inputObject, options: [.sortedKeys])

        let directJSON = try AuditRecords.report(method: method, data: inputData, compose: false)
        let decoded = try JSONDecoder().decode(DirectReportPayload.self, from: Data(directJSON.utf8))
        #expect(decoded.schema == 1)
        #expect(decoded.method == method)
        #expect(!decoded.revision.isEmpty)
        #expect(decoded.conformanceStatus == "report-only")
        let allFinite = decoded.metrics.values.allSatisfy(\.isFinite)
        #expect(allFinite, "Non-finite metric in \(method)")

        let composeYAML = try AuditRecords.report(method: method, data: inputData, compose: true)
        let spec = try ComposeFile.parse(composeYAML, file: "\(method).yaml")
        let suiteName = "audit-\(method)"
        let suite = try #require(spec.benchmarks?.suites[suiteName], "Missing suite \(suiteName)")
        #expect(methodInfo.cliComposeRequiresAudit == suite.requiresAuditFlag)
        #expect(suite.requiresAuditFlag, "Suite \(suiteName) must require --audit")
        let task = try #require(suite.tasks.first)
        let adapter = try #require(
            BenchmarkAdapterRegistry.standard.adapter(for: task.adapter) as? AggregateAuditAdapter
        )
        let context = BenchmarkTaskContext(
            spec: spec,
            suiteName: suiteName,
            task: task,
            defaults: BenchmarkDefaultsSpec(),
            endpoint: .mock { _ in throw BenchmarkError.invalidResponse("unexpected network call in \(method)") }
        )
        let output = try adapter.run(context: context)
        #expect(output.metrics.count == decoded.metrics.count, "Metric count drift in \(method)")
        for (key, expectedValue) in decoded.metrics {
            let actualValue = try #require(output.metrics[key], "Missing Compose metric \(key) in \(method)")
            #expect(abs(actualValue - expectedValue) <= 1e-12, "Metric \(key) drift in \(method)")
        }
        return method
    }
}
