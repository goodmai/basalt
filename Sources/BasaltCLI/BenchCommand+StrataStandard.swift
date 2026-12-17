import ArgumentParser
import BasaltCore
import Foundation

extension BenchCommand {
    struct StrataStandard: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "strata-standard",
            abstract: "Verify strata-standard-benchmark v1 conformance, 12-case sanity, 3-needle NIAH corpus, and macOS phys_footprint/swap probe"
        )

        @Option(name: .customLong("context-chars"), help: "Target character length for the synthetic 3-needle NIAH probe")
        var contextChars: Int = 8192

        @Option(name: .customLong("seed"), help: "Deterministic seed (normative protocol requires 42)")
        var seed: UInt64 = StandardBenchmarkProtocol.requiredSeed

        @Option(name: .customLong("temperature"), help: "Sampling temperature (normative protocol requires 0.0)")
        var temperature: Double = StandardBenchmarkProtocol.requiredTemperature

        @Flag(name: .customLong("json"), help: "Emit JSON report")
        var json = false

        func run() async throws {
            let report = Self.buildSelfCheckReport(
                contextChars: contextChars,
                seed: seed,
                temperature: temperature
            )
            if json {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(report)
                print(String(decoding: data, as: UTF8.self))
            } else {
                let physMB = Double(report.footprint?.physFootprintBytes ?? 0) / 1_048_576.0
                let swapMB = Double(report.footprint?.swapUsedBytes ?? 0) / 1_048_576.0
                print(
                    "strata-standard v\(report.protocolSpec.version) [\(report.conformanceStatus.rawValue)]: "
                        + "sanity \(report.sanityPassedCount)/\(report.sanityTotalCount), "
                        + "niah \(String(format: "%.2f", report.niahScore)), "
                        + "phys_footprint \(String(format: "%.1f", physMB)) MiB, "
                        + "swap \(String(format: "%.1f", swapMB)) MiB"
                )
            }
        }

        static func buildSelfCheckReport(
            contextChars: Int,
            seed: UInt64,
            temperature: Double
        ) -> StandardBenchmarkReport {
            let spec = StandardBenchmarkProtocol(temperature: temperature, seed: seed)
            let footprint = MacOSFootprintProbe.sample()
            let conformanceInput = StandardBenchmarkConformanceInput(
                spec: spec,
                maxSharedPrefixTokens: 64,
                observedCachedTokens: 0,
                expectedPromptTokens: 256,
                observedPromptTokens: 256,
                swapUsedBytes: footprint?.swapUsedBytes ?? 0
            )
            var missing = StandardBenchmarkConformanceCheck.evaluate(conformanceInput)
            var passedCount = 0
            let syntheticAnswers = [
                "I1": "ACKNOWLEDGE", "I2": "- alpha\n- beta\n- gamma", "I3": "HELLO WORLD", "I4": "2026-12-17",
                "R1": "391", "R2": "YES", "R3": "5", "R4": "12",
                "T1": "{\"tool\":\"search\",\"limit\":5}", "T2": "{\"ok\":true,\"count\":2}",
                "T3": "{\"mode\":\"metal\",\"items\":[\"a\"]}", "T4": "{\"layer\":4,\"active\":false}",
            ]
            for item in StandardSanityEvaluator.cases {
                let res = StandardSanityEvaluator.evaluate(caseItem: item, response: syntheticAnswers[item.id] ?? "")
                if res.passed {
                    passedCount += 1
                } else if let ptr = res.failurePointer {
                    missing[ptr] = "Sanity failure for \(item.id)"
                }
            }
            let corpus = ThreeNeedleNIAHCorpusBuilder.build(targetContextChars: contextChars, seed: seed)
            let niahScore = corpus.score(response: corpus.needles.joined(separator: " "))
            let status: StandardBenchmarkConformanceStatus = missing.isEmpty ? .normative : .nonNormative
            var report = StandardBenchmarkReport(
                protocolSpec: spec,
                conformanceStatus: status,
                sanityPassedCount: passedCount,
                sanityTotalCount: StandardSanityEvaluator.cases.count,
                niahScore: niahScore,
                footprint: footprint
            )
            report.missing = missing
            return report
        }
    }
}
