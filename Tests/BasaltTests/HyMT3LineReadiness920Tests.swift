import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Hy-MT3 full line readiness: 1.8B/7B/30B-A3B 4-bit & 8-bit UMA matrix, Compose alignment, and chrF++ line aggregation (#920)")
struct HyMT3LineReadiness920Tests {
    @Test("All 4 Hy-MT3 variants match Compose catalog profiles and fit 16/24/36/64 GB UMA streaming arithmetic")
    func fullLineMatrixAndComposeAlignment() throws {
        #expect(HyMT3VariantSpec.all.count == 4)
        #expect(Set(HyMT3VariantSpec.all.map(\.lineFamily)) == ["1.8B", "7B", "30B-A3B"])

        let matrix = try HyMT3LineFitMatrix.build(tiers: [.gb16, .gb24, .gb36, .gb64])
        #expect(matrix.allComposeProfilesConsistent)
        #expect(matrix.rows.count == 4)

        let fit18B16 = try #require(matrix.row(for: .dense1_8B, tier: .gb16))
        #expect(fit18B16.assessment.fitsResident && fit18B16.assessment.fitsWorkingSet)
        #expect(fit18B16.composeProfileID == "16gb-translate-hymt3-1.8b")
        #expect(fit18B16.composePeakGB == 2.2)

        let fit7B24 = try #require(matrix.row(for: .dense7B, tier: .gb24))
        #expect(fit7B24.assessment.fitsResident && fit7B24.assessment.fitsWorkingSet)
        #expect(fit7B24.composeProfileID == "24gb-translate-hymt3-7b")
        #expect(fit7B24.composePeakGB == 4.8)

        let fit30B4_16 = try #require(matrix.row(for: .moe30B4Bit, tier: .gb16))
        #expect(!fit30B4_16.assessment.fitsResident && !fit30B4_16.assessment.fitsWorkingSet)

        let fit30B4_24 = try #require(matrix.row(for: .moe30B4Bit, tier: .gb24))
        #expect(!fit30B4_24.assessment.fitsResident && fit30B4_24.assessment.fitsWorkingSet)
        #expect(fit30B4_24.assessment.expertCacheGiB == 10.5)
        #expect(fit30B4_24.composeProfileID == "24gb-translate-hymt3-30b")

        let fit30B4_36 = try #require(matrix.row(for: .moe30B4Bit, tier: .gb36))
        #expect(fit30B4_36.assessment.fitsResident && fit30B4_36.assessment.fitsWorkingSet)
        #expect(fit30B4_36.assessment.expertCacheGiB == nil)
        #expect(fit30B4_36.composeProfileID == "36gb-translate-hymt3-30b")

        let fit30B8_16 = try #require(matrix.row(for: .moe30B8Bit, tier: .gb16))
        #expect(!fit30B8_16.assessment.fitsWorkingSet)

        let fit30B8_24 = try #require(matrix.row(for: .moe30B8Bit, tier: .gb24))
        #expect(abs(fit30B8_24.assessment.totalGiB - 29.765) < 0.005)
        #expect(abs(fit30B8_24.assessment.nonExpertGiB - 1.671) < 0.002)
        #expect(abs(fit30B8_24.assessment.streamedPeakGiB - 14.67) < 0.01)
        #expect(!fit30B8_24.assessment.fitsResident && fit30B8_24.assessment.fitsWorkingSet)
        #expect(fit30B8_24.assessment.fits24GBStreamed)

        let fit30B8_36 = try #require(matrix.row(for: .moe30B8Bit, tier: .gb36))
        #expect(!fit30B8_36.assessment.fitsResident && fit30B8_36.assessment.fitsWorkingSet)

        let fit30B8_64 = try #require(matrix.row(for: .moe30B8Bit, tier: .gb64))
        #expect(fit30B8_64.assessment.fitsResident && fit30B8_64.assessment.fitsWorkingSet)
        #expect(fit30B8_64.assessment.expertCacheGiB == nil)

        let markdown = matrix.markdownTable()
        #expect(markdown.contains("16gb-translate-hymt3-1.8b"))
        #expect(markdown.contains("36gb-translate-hymt3-30b"))
        let json = try matrix.jsonString(prettyPrinted: false)
        #expect(json.contains("hy-mt3-30b-a3b-8bit"))
    }

    @Test("HyMT3LineBenchmarkReport aggregates en-ru, ru-en, and zh-en across all 4 variants against zh-en card baselines")
    func lineBenchmarkAggregationAndBaselines() throws {
        let eval = ChrFPPEvaluator.popovic2017
        let segments = [
            ChrFPPSegmentInput(
                id: "en-ru-1",
                direction: .enToRu,
                source: "The weather is clear this morning.",
                reference: "Сегодня утром погода ясная.",
                hypothesis: "Сегодня утром погода ясная.",
                latencyMs: 11.0
            ),
            ChrFPPSegmentInput(
                id: "ru-en-1",
                direction: .ruToEn,
                source: "Поезд прибывает вовремя.",
                reference: "The train arrives on time.",
                hypothesis: "The train arrives on time.",
                latencyMs: 12.0
            ),
            ChrFPPSegmentInput(
                id: "zh-en-1",
                direction: .zhToEn,
                source: "今天天气很好。",
                reference: "The weather is very nice today.",
                hypothesis: "The weather is very nice today.",
                latencyMs: 13.0
            ),
        ]

        let reports = try HyMT3VariantSpec.all.map { spec in
            try eval.evaluate(modelID: spec.modelID, segments: segments)
        }
        let lineReport = try HyMT3LineBenchmarkReport.aggregate(reports: reports)
        #expect(lineReport.variants.count == 4)
        #expect(lineReport.coveredLineFamilies == ["1.8B", "30B-A3B", "7B"])
        #expect(lineReport.allRequiredPairsCovered)
        #expect(lineReport.allBaselinesMet)
        #expect(lineReport.allComposeProfilesConsistent)

        let moe4 = try #require(lineReport.summary(for: .moe30B4Bit))
        #expect(moe4.cardBaselineZhEn == 52.27)
        #expect(abs((moe4.zhEnDeltaFromBaseline ?? 0.0) - (100.0 - 52.27)) < 1e-6)
        #expect(moe4.meetsZhEnBaseline == true)

        let moe8 = try #require(lineReport.summary(for: .moe30B8Bit))
        #expect(moe8.cardBaselineZhEn == 52.40)
        #expect(abs((moe8.zhEnDeltaFromBaseline ?? 0.0) - (100.0 - 52.40)) < 1e-6)

        let table = lineReport.markdownTable()
        #expect(table.contains("52.27") && table.contains("52.40"))
        let json = try lineReport.jsonString(prettyPrinted: true)
        #expect(json == (try lineReport.jsonString(prettyPrinted: true)))

        #expect(throws: BasaltError.self) {
            _ = try HyMT3LineBenchmarkReport.aggregate(reports: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try HyMT3LineBenchmarkReport.aggregate(reports: [reports[0], reports[0]])
        }
    }
}

@Suite("HYV3 checkout audit checklist and hunyuan_v1_dense TinyModel parity (#920)")
struct HyMT3HYV3AndHunyuanParity920Tests {
    @Test("HYV3AuditCatalog verifies resolved #911 nits and tracks remaining open nits on checkout HYV3.swift")
    func hyv3AuditChecklistAndCheckoutVerification() throws {
        let baseline = HYV3AuditReport(items: HYV3AuditCatalog.baselineItems)
        #expect(!baseline.hasCriticalOpen)
        #expect(baseline.item(id: "optional-shared-mlp")?.status == .resolved)
        #expect(baseline.item(id: "sanitize-no-force-unwrap")?.status == .resolved)
        #expect(baseline.openIDs.contains("sanitize-dense-layer-range-guard"))
        #expect(baseline.openIDs.contains("config-decode-invariants"))
        #expect(baseline.openIDs.contains("tied-lm-head-fp32-consistency"))

        let hardenedSource = """
            var sharedMLP: HYV3MLP?
            if args.numSharedExperts > 0 { _sharedMLP.wrappedValue = HYV3MLP(dimensions: 1, hiddenDimensions: 1) }
            guard let sharedMLP else { return routed }
            let probe = currentForwardProbe
            probe?.maskedRouterLogits(layer: 0, logits)
            probe?.routerTopK(layer: 0, indices: inds, gates: weights)
            if configuration.enableLMHeadFP32 { return out }
            func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
                for l in min(configuration.firstKDenseReplace, layerCount) ..< layerCount {
                    let parts = keys.compactMap { sanitized[$0] }
                    guard parts.count == keys.count else { continue }
                }
                return [:]
            }
            public struct HYV3Configuration {
                init(numExpertsPerToken: Int) { precondition(numExpertsPerToken >= 1) }
            }
            """
        let hardenedReport = HYV3AuditCatalog.evaluate(source: hardenedSource)
        #expect(hardenedReport.openCount == 0)
        #expect(hardenedReport.resolvedCount == HYV3AuditCatalog.baselineItems.count)

        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let checkoutURL = repoRoot.appending(path: HYV3AuditCatalog.checkoutRelativePath)
        if FileManager.default.fileExists(atPath: checkoutURL.path) {
            let liveReport = try HYV3AuditCatalog.evaluateCheckout(at: checkoutURL)
            #expect(!liveReport.hasCriticalOpen)
            #expect(liveReport.item(id: "optional-shared-mlp")?.status == .resolved)
            #expect(liveReport.item(id: "sanitize-no-force-unwrap")?.status == .resolved)
            #expect(liveReport.item(id: "forward-probe-hooks")?.status == .resolved)
            #expect(liveReport.openCount == 3)
        }
    }

    @Test("TinyModel.make(.hunyuanV1Dense) passes deterministic logits, capability checks, and greedy PromptLookupTokenIterator parity")
    func hunyuanV1DenseParityAndCapabilities() throws {
        let modelA = try #require(try TinyModel.make(.hunyuanV1Dense) as? HunyuanModel)
        let modelB = try #require(try TinyModel.make(.hunyuanV1Dense) as? HunyuanModel)
        let prompt = LookupFixture.prompt
        let inputArray = MLXArray(prompt.map(Int32.init))[.newAxis]
        let logitsA = modelA(inputArray, cache: nil).asType(.float32).asArray(Float.self)
        let logitsB = modelB(inputArray, cache: nil).asType(.float32).asArray(Float.self)
        #expect(!logitsA.isEmpty && logitsA.allSatisfy { $0.isFinite })
        #expect(logitsA == logitsB)

        let capabilities = try #require(ModelCapabilities.of(modelType: "hunyuan_v1_dense"))
        #expect(capabilities.allows(.speculativeLookup))
        #expect(capabilities.allows(.kvQuantization))
        #expect(capabilities.allows(.promptCacheReuse))

        let parameters = GenerateParameters(maxTokens: 24, temperature: 0)
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let expected = Array(try TokenIterator(input: input, model: modelA, parameters: parameters))
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: prompt),
            model: modelA,
            cache: try modelA.newCache(parameters: parameters),
            decoding: DecodingSettings(processor: nil, parameters: parameters),
            lookup: LookupOptions(
                speculative: true,
                routesExperts: false,
                kvQuantization: nil,
                draftConditions: .nominal
            )
        )
        var actual: [Int] = []
        while let token = iterator.next() {
            actual.append(token)
        }
        expectTokenSequence(actual, expected)
    }
}
