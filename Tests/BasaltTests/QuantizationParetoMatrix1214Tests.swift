import Foundation
import Testing
@testable import BasaltCore

@Suite("Apple Silicon Quantization Pareto Decision Matrix (#1214)")
struct QuantizationParetoMatrix1214Tests {
    private struct SampleSpec {
        let modelID: String
        let archetype: ParetoModelArchetype
        let method: QuantizationParetoMethod
        let bpw: Double
        let ppl: Double
        let kl: Double
        let tps: Double
        let compressions: Int
        let swapouts: Int
    }

    private func makeSample(_ spec: SampleSpec) -> QuantizationParetoSample {
        QuantizationParetoSample(
            identity: ParetoSampleIdentity(
                modelID: spec.modelID,
                archetype: spec.archetype,
                method: spec.method,
                timestampISO8601: "2026-12-14T00:00:00Z"
            ),
            memory: ParetoMemoryMetrics(
                effectiveBPW: spec.bpw,
                residentRAMGiB: max(1.0, spec.bpw * 2.0),
                ssdStreamedGB: 0.0,
                peakRSSGiB: max(1.5, spec.bpw * 2.0 + 0.5),
                vmCompressions: spec.compressions,
                vmSwapouts: spec.swapouts
            ),
            quality: ParetoQualityMetrics(
                weightSQNRdB: 24.0,
                wikiTextPPL: spec.ppl,
                bpb: log2(max(spec.ppl, 1.01)),
                logitKLDivergence: spec.kl,
                top1Agreement: 0.95,
                passkeyRetention: 0.98
            ),
            throughput: ParetoThroughputMetrics(
                decodeTokPerSec: spec.tps,
                prefillTokPerSec: spec.tps * 8.0,
                ttftMs: 65.0,
                mbuPercent: 72.0
            )
        )
    }

    @Test("UMA tier zero-swap safety budgets scale monotonically from 16 GB to 128+ GB")
    func umaTierZeroSwapSafetyBudgets() {
        let tiers = AppleSiliconUMATier.allCases
        #expect(tiers == [.uma16GB, .uma24GB, .uma32GB, .uma64GB, .uma128PlusGB])

        var prevCeiling = 0.0
        for tier in tiers {
            let headroom = tier.zeroSwapHeadroom
            #expect(headroom.totalUMAGiB > 0)
            #expect(headroom.safePeakRSSCeilingGiB == headroom.totalUMAGiB - headroom.systemAndMetalReserveGiB)
            #expect(headroom.safeResidentWeightCeilingGiB == headroom.safePeakRSSCeilingGiB - headroom.kvAndScratchBudgetGiB)
            #expect(headroom.safeResidentWeightCeilingGiB > prevCeiling)
            #expect(headroom.fitsWithoutSwap(estimatedWeightGiB: headroom.safeResidentWeightCeilingGiB))
            #expect(!headroom.fitsWithoutSwap(estimatedWeightGiB: headroom.safeResidentWeightCeilingGiB + 0.25))
            #expect(!headroom.fitsWithoutSwap(estimatedWeightGiB: headroom.safeResidentWeightCeilingGiB, kvOverheadGiB: headroom.kvAndScratchBudgetGiB + 0.5))
            prevCeiling = headroom.safeResidentWeightCeilingGiB
        }

        #expect(AppleSiliconUMATier.uma16GB.zeroSwapHeadroom.safeResidentWeightCeilingGiB == 9.5)
        #expect(AppleSiliconUMATier.uma24GB.zeroSwapHeadroom.safeResidentWeightCeilingGiB == 16.0)
        #expect(AppleSiliconUMATier.uma128PlusGB.zeroSwapHeadroom.safeResidentWeightCeilingGiB == 104.0)
    }

    @Test("Practitioner selector covers 5x4 UMA matrix and adapts bit-width to parameter size")
    func practitionerSelectorAndParameterScaling() {
        let qualityMatrix = QuantizationParetoDecisionMatrix.fullMatrix(prefersSpeed: false)
        let speedMatrix = QuantizationParetoDecisionMatrix.fullMatrix(prefersSpeed: true)
        #expect(qualityMatrix.count == 20)
        #expect(speedMatrix.count == 20)

        let dense27BOn24GB = QuantizationParetoDecisionMatrix.recommend(
            tier: .uma24GB,
            modelClass: .denseMid,
            weightParamsBillions: 27.0,
            prefersSpeed: false
        )
        #expect(dense27BOn24GB.recommendedMethod == .pvTuning)
        #expect(dense27BOn24GB.targetEffectiveBPW == 4.52)
        #expect(dense27BOn24GB.fitsResidentWithoutSwap)

        let dense31BOn24GB = QuantizationParetoDecisionMatrix.recommend(
            tier: .uma24GB,
            modelClass: .denseMid,
            weightParamsBillions: 31.0,
            prefersSpeed: false
        )
        #expect(dense31BOn24GB.targetEffectiveBPW == 3.2)
        #expect(dense31BOn24GB.fitsResidentWithoutSwap)

        let moe35BOn16GB = QuantizationParetoDecisionMatrix.recommend(
            tier: .uma16GB,
            modelClass: .sparseMoE,
            weightParamsBillions: 35.0,
            prefersSpeed: false
        )
        #expect(moe35BOn16GB.recommendedMethod == .hybridMoE)
        #expect(!moe35BOn16GB.fitsResidentWithoutSwap)
        #expect(moe35BOn16GB.requiresExpertStreaming)

        let dense8BSpeed = QuantizationParetoDecisionMatrix.recommend(
            tier: .uma64GB,
            modelClass: .denseSmall,
            weightParamsBillions: 8.0,
            prefersSpeed: true
        )
        #expect(dense8BSpeed.recommendedMethod == .mxfp4)
    }
}

extension QuantizationParetoMatrix1214Tests {
    @Test("Markdown matrix and /blog/ HTML + chart JSON conform to ParetoSiteChartPayload")
    func markdownMatrixAndBlogPayloadGeneration() throws {
        let markdown = QuantizationParetoDecisionMatrix.renderMarkdownMatrix(prefersSpeed: false)
        for tier in AppleSiliconUMATier.allCases {
            #expect(markdown.contains(tier.displayName))
        }
        for modelClass in QuantModelClass.allCases {
            #expect(markdown.contains(modelClass.displayName))
        }
        #expect(markdown.contains("pending hardware sweep"))

        let samples = [
            makeSample(SampleSpec(modelID: "goodmai/dense-macaq4", archetype: .dense, method: .macaqHadamard, bpw: 4.52, ppl: 7.82, kl: 0.0145, tps: 43.2, compressions: 0, swapouts: 0)),
            makeSample(SampleSpec(modelID: "goodmai/moe-swap", archetype: .sparseMoEPLE, method: .nvfp4, bpw: 4.50, ppl: 7.50, kl: 0.0200, tps: 39.7, compressions: 1, swapouts: 2)),
        ]

        let chartJSON = try QuantizationParetoDecisionMatrix.renderBlogChartJSON(
            samples: samples,
            hardwareLabel: "Apple M4 Pro (24 GiB UMA)"
        )
        let decoded = try JSONDecoder().decode(ParetoSiteChartPayload.self, from: Data(chartJSON.utf8))
        #expect(decoded.schemaVersion == 1)
        #expect(decoded.studyID == "apple-silicon-quantization-pareto-2026")
        #expect(decoded.zeroSwapRequired)
        #expect(decoded.archetypes.count == 4)

        let moeGroup = try #require(decoded.archetypes.first { $0.archetype == .sparseMoEPLE })
        #expect(moeGroup.totalSamples == 1)
        #expect(moeGroup.admissibleSamples == 0)
        #expect(moeGroup.frontier.isEmpty)

        let html = try QuantizationParetoDecisionMatrix.renderBlogHTML(
            samples: samples,
            hardwareLabel: "Apple M4 Pro (24 GiB UMA)"
        )
        #expect(html.contains("data-study-id=\"apple-silicon-quantization-pareto-2026\""))
        #expect(html.contains("id=\"pareto-chart-payload\""))
        #expect(html.contains("24 GB UMA"))
    }

    @Test("Offline Pareto frontier orders non-dominated zero-swap points deterministically")
    func offlineParetoFrontierOrdering() {
        let lowBPW = makeSample(SampleSpec(modelID: "m/3bit", archetype: .dense, method: .pvTuning, bpw: 3.20, ppl: 8.40, kl: 0.0567, tps: 48.0, compressions: 0, swapouts: 0))
        let midBPW = makeSample(SampleSpec(modelID: "m/4bit", archetype: .dense, method: .macaqHadamard, bpw: 4.52, ppl: 7.75, kl: 0.0145, tps: 43.2, compressions: 0, swapouts: 0))
        let dominated = makeSample(SampleSpec(modelID: "m/rtn4", archetype: .dense, method: .affineRTN, bpw: 4.52, ppl: 8.95, kl: 0.0954, tps: 38.0, compressions: 0, swapouts: 0))
        let bf16Ref = makeSample(SampleSpec(modelID: "m/bf16", archetype: .dense, method: .bf16, bpw: 16.0, ppl: 7.45, kl: 0.0, tps: 19.5, compressions: 0, swapouts: 0))
        let swapped = makeSample(SampleSpec(modelID: "m/swap", archetype: .dense, method: .nvfp4, bpw: 2.50, ppl: 7.10, kl: 0.005, tps: 80.0, compressions: 0, swapouts: 5))

        let frontierA = QuantizationParetoAnalyzer.paretoFrontier(
            samples: [bf16Ref, dominated, swapped, midBPW, lowBPW],
            archetype: .dense
        )
        let frontierB = QuantizationParetoAnalyzer.paretoFrontier(
            samples: [lowBPW, midBPW, bf16Ref, dominated, swapped],
            archetype: .dense
        )
        #expect(frontierA == frontierB)
        #expect(frontierA.map(\.modelID) == ["m/3bit", "m/4bit", "m/bf16"])
        #expect(!frontierA.contains { $0.modelID == "m/rtn4" || $0.modelID == "m/swap" })
    }
}
