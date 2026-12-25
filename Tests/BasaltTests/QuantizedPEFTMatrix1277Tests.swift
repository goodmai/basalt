import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Quantized PEFT matrix benchmark across QPiSSA, QDoRA, and QA-LoRA (#1277, #228)", .serialized)
struct QuantizedPEFTMatrix1277Tests {
    private static var tokens: MLXArray {
        MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis]
    }

    private static func tinyFixture(
        name: String,
        topology: QuantizedPEFTFixtureTopology,
        family: TinyModel.Family,
        targetSuffixes: [String],
        tokens: MLXArray
    ) -> QuantizedPEFTMatrixFixture {
        QuantizedPEFTMatrixFixture(
            spec: QuantizedPEFTFixtureSpec(name: name, topology: topology, targetSuffixes: targetSuffixes),
            sampleInput: tokens,
            buildModel: { try TinyModel.make(family) },
            forward: { module, input in
                guard let lm = module as? any LanguageModel else {
                    preconditionFailure("expected LanguageModel fixture, got \(type(of: module))")
                }
                return lm(input, cache: nil)
            }
        )
    }

    @Test("Default dense, MoE, and hybrid fixtures produce finite bounded rows for QPiSSA, QDoRA, and QA-LoRA and round-trip through JSON")
    func defaultFixturesMatrixAndJSONRoundTrip() throws {
        let options = QuantizedPEFTMatrixOptions {
            $0.seed = 1277
            $0.rank = 4
            $0.groupSize = 32
            $0.bits = 4
        }
        let report = try QuantizedPEFTMatrixBenchmark.run(options: options)
        #expect(report.rows.count == 9)
        #expect(report.allFinite)
        #expect(Set(report.rows.map(\.topology)) == [.dense, .moe, .hybrid])
        #expect(Set(report.rows.map(\.method)) == ["qpissa", "qdora", "qaLoRA"])

        for row in report.rows {
            #expect(row.appliedLayers > 0)
            #expect(row.trainableParamCount > 0)
            #expect(row.allFinite)
            #expect(row.stepLatencyMs.isFinite && row.stepLatencyMs >= 0)
            #expect(row.peakMemoryDeltaBytes >= 0)
            #expect(row.mergeMaxAbsDiff.isFinite && row.mergeMaxAbsDiff >= 0)
            if row.method == "qaLoRA" {
                #expect(row.zeroDequantVerified)
                #expect(row.mergeMaxAbsDiff <= 1e-3)
            } else {
                #expect(!row.zeroDequantVerified)
                #expect(row.mergeMaxAbsDiff <= 1.5)
            }
        }

        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(QuantizedPEFTMatrixReport.self, from: encoded)
        #expect(decoded == report)
    }

    @Test("TinyModel qwen3, qwen3Moe, and gdn2 produce deterministic finite quantized PEFT matrix results (#228)")
    func tinyModelMatrixDenseMoeAndHybrid() throws {
        let sampleTokens = Self.tokens
        let fixtures = [
            Self.tinyFixture(
                name: "qwen3-dense",
                topology: .dense,
                family: .qwen3,
                targetSuffixes: ["q_proj", "o_proj"],
                tokens: sampleTokens
            ),
            Self.tinyFixture(
                name: "qwen3-moe",
                topology: .moe,
                family: .qwen3Moe,
                targetSuffixes: ["gate_proj", "up_proj", "down_proj"],
                tokens: sampleTokens
            ),
            Self.tinyFixture(
                name: "gdn2-hybrid",
                topology: .hybrid,
                family: .gdn2,
                targetSuffixes: ["aProj", "b_proj", "oProj"],
                tokens: sampleTokens
            ),
        ]
        let expectedLayers: [String: Int] = [
            "qwen3-dense": 8,
            "qwen3-moe": 12,
            "gdn2-hybrid": 10,
        ]
        let options = QuantizedPEFTMatrixOptions {
            $0.seed = 1284
            $0.rank = 4
            $0.groupSize = 32
            $0.bits = 4
        }

        let first = try QuantizedPEFTMatrixBenchmark.run(fixtures: fixtures, options: options)
        let second = try QuantizedPEFTMatrixBenchmark.run(fixtures: fixtures, options: options)
        #expect(first.rows.count == 9)
        #expect(first.allFinite && second.allFinite)
        #expect(first.rows.map(\.trainableParamCount) == second.rows.map(\.trainableParamCount))
        for (lhs, rhs) in zip(first.rows, second.rows) {
            #expect(abs(lhs.mergeMaxAbsDiff - rhs.mergeMaxAbsDiff) <= 1e-5)
        }

        for row in first.rows {
            #expect(row.appliedLayers == expectedLayers[row.fixtureName])
            #expect(row.trainableParamCount > 0)
            #expect(row.mergeMaxAbsDiff.isFinite && row.mergeMaxAbsDiff >= 0)
            #expect(row.stepLatencyMs.isFinite && row.stepLatencyMs >= 0)
            if row.method == "qaLoRA" {
                #expect(row.zeroDequantVerified)
                #expect(row.mergeMaxAbsDiff <= 1e-3)
            } else {
                #expect(!row.zeroDequantVerified)
                #expect(row.mergeMaxAbsDiff <= 2.0)
            }
        }
    }
}
