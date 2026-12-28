import BasaltCore
import Foundation
import Testing

@Suite("GlimmerPVMACaQConversionPlanTests")
struct GlimmerPVMACaQConversionPlanTests {
    @Test("Muse-Glimmer-1.5-30B backbone constants and Apple9 M4 Pro roofline ceilings match exact hardware bounds")
    func backboneSpecAndRooflineCeilings() {
        #expect(GlimmerBackboneSpec.modelName == "Muse-Glimmer-1.5-30B")
        #expect(GlimmerBackboneSpec.textParameters == 27_854_780_928)
        #expect(GlimmerBackboneSpec.layerCount == 52)
        #expect(GlimmerBackboneSpec.hiddenSize == 6_656)
        #expect(GlimmerBackboneSpec.vocabSize == 202_048)
        #expect(GlimmerBackboneSpec.intermediateSize == 19_968)
        #expect(GlimmerBackboneSpec.attentionHeads == 32)
        #expect(GlimmerBackboneSpec.kvHeads == 2)
        #expect(GlimmerBackboneSpec.gqaGroupRatio == 16)
        #expect(GlimmerBackboneSpec.slidingWindowSize == 2_048)
        #expect(GlimmerBackboneSpec.usesFullNoPE)
        #expect(GlimmerBackboneSpec.dflash2DrafterBytes == 1_870_000_000)

        let disk = GlimmerDiskBudget(freeDiskBytes: 200_000_000_000, sourceBytes: 0, outputBytes: 15_000_000_000, scratchBytes: 2_500_000_000)
        let q4k = GlimmerDiskAndMemoryPreflight.evaluate(track: .nativeGGUFQ4K, disk: disk)
        let pv4 = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq4BitGroup64, disk: disk)
        let mxfp4 = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaqMXFP4, disk: disk)
        let iq4xs = GlimmerDiskAndMemoryPreflight.evaluate(track: .nativeGGUFIQ4XS, disk: disk)
        let pv3 = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: disk)

        #expect(abs(q4k.memoryOnlyDecodeCeilingTokPerSec - (273e9 / 14_913_846_272)) < 1e-6)
        #expect(abs(pv4.memoryOnlyDecodeCeilingTokPerSec - (273e9 / 15_256_710_144)) < 1e-6)
        #expect(abs(mxfp4.memoryOnlyDecodeCeilingTokPerSec - (273e9 / 14_470_343_680)) < 1e-6)
        #expect(abs(iq4xs.memoryOnlyDecodeCeilingTokPerSec - (273e9 / 14_085_453_824)) < 1e-6)
        #expect(abs(pv3.memoryOnlyDecodeCeilingTokPerSec - (273e9 / 12_111_244_288)) < 1e-6)
        #expect(pv3.memoryOnlyDecodeCeilingTokPerSec > iq4xs.memoryOnlyDecodeCeilingTokPerSec)
        #expect(iq4xs.memoryOnlyDecodeCeilingTokPerSec > mxfp4.memoryOnlyDecodeCeilingTokPerSec)
        #expect(mxfp4.memoryOnlyDecodeCeilingTokPerSec > q4k.memoryOnlyDecodeCeilingTokPerSec)
        #expect(q4k.memoryOnlyDecodeCeilingTokPerSec > pv4.memoryOnlyDecodeCeilingTokPerSec)
        #expect(GlimmerConversionTrack.pvMacaq3BitGroup64.embedTokensBytes == 756_467_712)
        #expect(GlimmerConversionTrack.pvMacaq3BitGroup64.estimatedOutputBytes == 12_867_712_000)
    }

    @Test("Disk preflight enforces exact source plus output plus scratch plus safety margin before conversion")
    func diskPreflightBoundaryAndOverflow() throws {
        let exact = GlimmerDiskBudget.forTrack(.pvMacaq3BitGroup64, freeDiskBytes: 76_077_273_856, sourceAlreadyPresent: false, safetyMarginBytes: 5_000_000_000)
        #expect(exact.requiredBytes == 71_077_273_856)
        #expect(exact.requiredWithMarginBytes == 76_077_273_856)
        let exactPlan = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: exact)
        #expect(exactPlan.disk.passed)
        #expect(exactPlan.disk.deficitBytes == 0)
        #expect(exactPlan.canProceed)

        let shortByOne = GlimmerDiskBudget.forTrack(.pvMacaq3BitGroup64, freeDiskBytes: 76_077_273_855, sourceAlreadyPresent: false, safetyMarginBytes: 5_000_000_000)
        let refused = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: shortByOne)
        #expect(!refused.disk.passed)
        #expect(refused.disk.deficitBytes == 1)
        #expect(!refused.canProceed)
        #expect(refused.issues.contains(.insufficientDiskSpace))

        let localSource = GlimmerDiskBudget.forTrack(.pvMacaq3BitGroup64, freeDiskBytes: 21_000_000_000, sourceAlreadyPresent: true)
        #expect(localSource.sourceBytes == 0)
        #expect(localSource.requiredBytes == 15_367_712_000)
        #expect(GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: localSource).canProceed)

        let overflow = GlimmerDiskBudget(freeDiskBytes: .max, sourceBytes: .max, outputBytes: 1, scratchBytes: 0, safetyMarginBytes: 0)
        let overflowPlan = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: overflow)
        #expect(!overflowPlan.disk.passed)
        #expect(overflowPlan.disk.deficitBytes == .max)
        #expect(!overflowPlan.canProceed)

        let negative = GlimmerDiskBudget(freeDiskBytes: -1, sourceBytes: 0, outputBytes: 10, scratchBytes: 0, safetyMarginBytes: 0)
        let negPlan = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: negative)
        #expect(!negPlan.canProceed)
        #expect(negPlan.issues.contains(.invalidNegativeBytes))

        let roundTripped = try JSONDecoder().decode(GlimmerDiskAndMemoryPreflight.self, from: JSONEncoder().encode(exactPlan))
        #expect(roundTripped == exactPlan)
    }

    @Test("24 GB Metal working-set check flags Q4_K plus DFlash-2 pressure while PV-MACaQ 3-bit plus DFlash-2 stays clean")
    func metalWorkingSetPressureWarningAndCleanTrack() {
        let ampleDisk = GlimmerDiskBudget(freeDiskBytes: 100_000_000_000, sourceBytes: 0, outputBytes: 15_670_313_984, scratchBytes: 500_000_000)

        let q4kWithDFlash = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .nativeGGUFQ4K, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: true, offloadEmbedTokensToCPU: false, kvAndScratchBytes: 600_000_000)
        )
        #expect(q4kWithDFlash.memory.residentGPUBytes == 18_140_313_984)
        #expect(q4kWithDFlash.memory.status == .pressureWarning)
        #expect(q4kWithDFlash.pressureWarning)
        #expect(q4kWithDFlash.canProceed)
        #expect(!q4kWithDFlash.isClean)
        #expect(q4kWithDFlash.issues.contains(.metalPressureWarning))

        let q4kZeroKV = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .nativeGGUFQ4K, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: true, offloadEmbedTokensToCPU: false, kvAndScratchBytes: 0)
        )
        #expect(q4kZeroKV.memory.residentGPUBytes == 17_540_313_984)
        #expect(q4kZeroKV.memory.status == .pressureWarning)

        let pv3WithDFlash = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .pvMacaq3BitGroup64, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: true, offloadEmbedTokensToCPU: false, kvAndScratchBytes: 600_000_000)
        )
        #expect(pv3WithDFlash.memory.residentGPUBytes == 15_337_712_000)
        #expect(pv3WithDFlash.memory.status == .clean)
        #expect(!pv3WithDFlash.pressureWarning)
        #expect(pv3WithDFlash.isClean)
        #expect(pv3WithDFlash.workingSetHeadroomBytes == 2_842_288_000)
    }

    @Test("CPU embed_tokens offload clears Q4_K plus DFlash-2 warning and exceeding 18.18 GB blocks preflight")
    func cpuEmbedOffloadAndWorkingSetOverflow() {
        let ampleDisk = GlimmerDiskBudget(freeDiskBytes: 100_000_000_000, sourceBytes: 0, outputBytes: 15_670_313_984, scratchBytes: 500_000_000)

        let q4kWithOffload = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .nativeGGUFQ4K, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: true, offloadEmbedTokensToCPU: true, kvAndScratchBytes: 0)
        )
        #expect(q4kWithOffload.memory.offloadedEmbedBytes == GlimmerConversionTrack.nativeGGUFQ4K.embedTokensBytes)
        #expect(q4kWithOffload.memory.residentGPUBytes == 16_783_846_272)
        #expect(q4kWithOffload.memory.status == .clean)
        #expect(q4kWithOffload.isClean)

        let q4kWithoutDFlash = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .nativeGGUFQ4K, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: false, offloadEmbedTokensToCPU: false, kvAndScratchBytes: 600_000_000)
        )
        #expect(q4kWithoutDFlash.memory.residentGPUBytes == 16_270_313_984)
        #expect(q4kWithoutDFlash.isClean)

        let exceedsWorkingSet = GlimmerDiskAndMemoryPreflight.evaluate(
            track: .nativeGGUFQ4K, disk: ampleDisk,
            memory: GlimmerRuntimeMemoryOptions(includeDFlash2: true, offloadEmbedTokensToCPU: false, kvAndScratchBytes: 1_500_000_000)
        )
        #expect(exceedsWorkingSet.memory.residentGPUBytes == 19_040_313_984)
        #expect(exceedsWorkingSet.memory.status == .exceedsWorkingSet)
        #expect(!exceedsWorkingSet.canProceed)
        #expect(exceedsWorkingSet.issues.contains(.exceedsMetalWorkingSet))
        #expect(exceedsWorkingSet.workingSetHeadroomBytes == -860_313_984)
    }

    @Test("Invalid hardware bandwidth or non-positive streamed weight bytes fail roofline preflight")
    func invalidRooflineInputsRejected() {
        let disk = GlimmerDiskBudget(freeDiskBytes: 50_000_000_000, sourceBytes: 0, outputBytes: 12_867_712_000, scratchBytes: 2_500_000_000)
        let badHardware = GlimmerHardwareProfile(
            name: "Broken", unifiedMemoryBytes: 24_000_000_000,
            metalWorkingSetLimitBytes: 18_180_000_000, pressureWarningBytes: 16_800_000_000,
            memoryBandwidthBytesPerSecond: .nan
        )
        let badBW = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: disk, hardware: badHardware)
        #expect(!badBW.canProceed)
        #expect(badBW.issues.contains(.invalidBandwidth))
        #expect(badBW.memoryOnlyDecodeCeilingTokPerSec == 0)

        let zeroStreamed = GlimmerDiskAndMemoryPreflight.evaluate(track: .pvMacaq3BitGroup64, disk: disk, streamedWeightBytesOverride: 0)
        #expect(!zeroStreamed.canProceed)
        #expect(zeroStreamed.issues.contains(.invalidStreamedBytes))
        #expect(zeroStreamed.memoryOnlyDecodeCeilingTokPerSec == 0)
    }
}

extension GlimmerPVMACaQConversionPlanTests {
    func makeSample(
        decode: Double, prefill: Double = 1_000.0, ttftMs: Double = 800.0,
        prefillMs: Double? = 512.0, nonFinite: Int = 0, silentFallback: Bool = false
    ) -> GlimmerEngineRunSample {
        GlimmerEngineRunSample(
            decodeTokPerSec: decode, prefillTokPerSec: prefill, ttftMs: ttftMs,
            prefillComputeMs: prefillMs, nonFiniteCount: nonFinite, silentFallback: silentFallback
        )
    }

    func makeInterleavedRounds(
        basaltDecode: [Double], competitorDecode: [Double],
        basaltPrefill: Double = 1_000.0, competitorPrefill: Double = 1_000.0,
        basaltTTFTMs: Double = 800.0, competitorTTFTMs: Double = 800.0
    ) -> [GlimmerPairedABRound] {
        zip(basaltDecode, competitorDecode).enumerated().map { idx, pair in
            GlimmerPairedABRound(
                roundIndex: idx,
                order: idx.isMultiple(of: 2) ? .basaltFirst : .competitorFirst,
                basalt: makeSample(decode: pair.0, prefill: basaltPrefill, ttftMs: basaltTTFTMs),
                competitor: makeSample(decode: pair.1, prefill: competitorPrefill, ttftMs: competitorTTFTMs)
            )
        }
    }

    func makePassingComparisons() -> [GlimmerEngineComparisonInput] {
        let rounds = makeInterleavedRounds(
            basaltDecode: [23.8, 24.1, 23.9, 24.2], competitorDecode: [18.0, 18.2, 18.1, 18.0],
            basaltPrefill: 1_050.0, competitorPrefill: 1_000.0, basaltTTFTMs: 620.0, competitorTTFTMs: 740.0
        )
        return GlimmerBenchmarkEngine.requiredCompetitors.map { GlimmerEngineComparisonInput(competitor: $0, rounds: rounds) }
    }

    func makeValidGemma4() -> Gemma4NonRegressionEvidence {
        Gemma4NonRegressionEvidence(
            modelId: "mlx-community/gemma-4-12b-it-4bit", parameterBillions: 12.0,
            decodeRatioVsMain: 1.01, prefillRatioVsMain: 0.99
        )
    }

    @Test("Deterministic bootstrap 95% CI is bitwise reproducible and enforces strict lower bound above 1.0")
    func deterministicBootstrapCI() throws {
        let strong = try #require(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.14, 1.18, 1.12, 1.16], draws: 2_000, seed: 42))
        let repeatStrong = try #require(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.14, 1.18, 1.12, 1.16], draws: 2_000, seed: 42))
        #expect(strong == repeatStrong)
        #expect(strong.lowerBound95 > 1.0)
        #expect(strong.strictlyExceedsUnity)
        #expect(strong.lowerBound95 <= strong.pointEstimate)
        #expect(strong.pointEstimate <= strong.upperBound95)

        let straddling = try #require(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [0.94, 1.08, 0.96, 1.06], draws: 2_000, seed: 42))
        #expect(straddling.pointEstimate > 1.0)
        #expect(straddling.lowerBound95 < 1.0)
        #expect(!straddling.strictlyExceedsUnity)

        let exactTie = try #require(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.0, 1.0, 1.0, 1.0], draws: 2_000, seed: 42))
        #expect(abs(exactTie.lowerBound95 - 1.0) < 1e-12)
        #expect(!exactTie.strictlyExceedsUnity)

        #expect(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.2], draws: 2_000, seed: 42) == nil)
        #expect(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.2, .nan], draws: 2_000, seed: 42) == nil)
        #expect(GlimmerBootstrapRatioCI.pairedRatioCI(ratios: [1.2, 1.3], draws: 50, seed: 42) == nil)
    }

    @Test("TTFT remains strictly independent of true prefillTokPerSec per #1780 R3 M2")
    func strictTTFTVsPrefillSeparation() throws {
        let fastTTFT = try #require(GlimmerEngineRunSample.fromTimings(
            decodeTokPerSec: 24.0, uncachedPromptTokens: 1_024, prefillComputeMs: 500.0, ttftMs: 700.0
        ))
        let slowTTFT = try #require(GlimmerEngineRunSample.fromTimings(
            decodeTokPerSec: 24.0, uncachedPromptTokens: 1_024, prefillComputeMs: 500.0, ttftMs: 1_400.0
        ))
        #expect(abs(fastTTFT.prefillTokPerSec - 2_048.0) < 1e-9)
        #expect(abs(slowTTFT.prefillTokPerSec - 2_048.0) < 1e-9)
        #expect(GlimmerEngineRunSample.fromTimings(
            decodeTokPerSec: 24.0, uncachedPromptTokens: 1_024, prefillComputeMs: 500.0, ttftMs: 400.0
        ) == nil)

        let baselineA = makeInterleavedRounds(
            basaltDecode: [24.0, 24.2], competitorDecode: [18.0, 18.1],
            basaltPrefill: 2_048.0, competitorPrefill: 2_048.0, basaltTTFTMs: 700.0, competitorTTFTMs: 700.0
        )
        let changedTTFT = makeInterleavedRounds(
            basaltDecode: [24.0, 24.2], competitorDecode: [18.0, 18.1],
            basaltPrefill: 2_048.0, competitorPrefill: 2_048.0, basaltTTFTMs: 1_400.0, competitorTTFTMs: 700.0
        )
        let ppl = GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.5)
        let verdictA = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: GlimmerBenchmarkEngine.requiredCompetitors.map { GlimmerEngineComparisonInput(competitor: $0, rounds: baselineA) },
            perplexity: ppl, gemma4NonRegression: makeValidGemma4()
        )
        let verdictB = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: GlimmerBenchmarkEngine.requiredCompetitors.map { GlimmerEngineComparisonInput(competitor: $0, rounds: changedTTFT) },
            perplexity: ppl, gemma4NonRegression: makeValidGemma4()
        )
        #expect(verdictA.passed && verdictB.passed)
        let compA = try #require(verdictA.comparisons.first)
        let compB = try #require(verdictB.comparisons.first)
        #expect(abs(compA.prefillRatio - compB.prefillRatio) < 1e-12)
        #expect(abs(compA.ttftRatio - 1.0) < 1e-12)
        #expect(abs(compB.ttftRatio - 2.0) < 1e-12)
    }

    @Test("Corrupted telemetry where ttftMs is below prefillComputeMs fails telemetry separation check")
    func corruptedTTFTBelowPrefillMsRejected() {
        let corrupted = GlimmerPairedABRound(
            roundIndex: 0, order: .basaltFirst,
            basalt: makeSample(decode: 24.0, prefill: 2_048.0, ttftMs: 400.0, prefillMs: 500.0),
            competitor: makeSample(decode: 18.0, prefill: 2_048.0, ttftMs: 700.0, prefillMs: 500.0)
        )
        let valid = GlimmerPairedABRound(
            roundIndex: 1, order: .competitorFirst,
            basalt: makeSample(decode: 24.0, prefill: 2_048.0, ttftMs: 700.0, prefillMs: 500.0),
            competitor: makeSample(decode: 18.0, prefill: 2_048.0, ttftMs: 700.0, prefillMs: 500.0)
        )
        let verdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: [
                GlimmerEngineComparisonInput(competitor: .llamaCpp, rounds: [corrupted, valid]),
                makePassingComparisons()[1], makePassingComparisons()[2],
            ],
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.5),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(!verdict.passed)
        #expect(verdict.failureReasons.contains(.invalidTelemetrySeparation(.llamaCpp)))
    }
}

extension GlimmerPVMACaQConversionPlanTests {
    @Test("Four-engine verdict passes clean Basalt superiority and rejects missing, duplicate, or self competitors")
    func fourEngineCompetitorCoverage() {
        let passing = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: makePassingComparisons(),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.8),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(passing.passed)
        #expect(passing.comparisons.count == 3)
        #expect(passing.comparisons.allSatisfy { $0.passed })

        let missingStrata = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: Array(makePassingComparisons().prefix(2)),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.5),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(!missingStrata.passed)
        #expect(missingStrata.failureReasons.contains(.missingCompetitorEngine(.strata)))

        let dupAndSelf = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: makePassingComparisons() + [
                makePassingComparisons()[0],
                GlimmerEngineComparisonInput(competitor: .basalt, rounds: makePassingComparisons()[0].rounds),
            ],
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.5),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(!dupAndSelf.passed)
        #expect(dupAndSelf.failureReasons.contains(.duplicateCompetitorEngine(.llamaCpp)))
        #expect(dupAndSelf.failureReasons.contains(.invalidCompetitorSelfComparison))
    }

    @Test("Four-engine verdict rejects noisy bootstrap CI, prefill regression, non-interleaving, NaNs, and silent fallback")
    func fourEngineSpeedIntegrityAndInterleavingGates() {
        let noisyRounds = makeInterleavedRounds(basaltDecode: [17.0, 19.5, 17.3, 19.1], competitorDecode: [18.0, 18.0, 18.0, 18.0])
        let noisyVerdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: [
                GlimmerEngineComparisonInput(competitor: .llamaCpp, rounds: noisyRounds),
                makePassingComparisons()[1], makePassingComparisons()[2],
            ],
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.5),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(noisyVerdict.failureReasons.contains(.decodeCILowerBoundNotAboveOne(.llamaCpp)))

        let prefillFloorPass = makeInterleavedRounds(basaltDecode: [24.0, 24.0], competitorDecode: [18.0, 18.0], basaltPrefill: 980.0, competitorPrefill: 1_000.0)
        let prefillFloorFail = makeInterleavedRounds(basaltDecode: [24.0, 24.0], competitorDecode: [18.0, 18.0], basaltPrefill: 970.0, competitorPrefill: 1_000.0)
        #expect(GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq4BitGroup64,
            comparisons: GlimmerBenchmarkEngine.requiredCompetitors.map { GlimmerEngineComparisonInput(competitor: $0, rounds: prefillFloorPass) },
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.3),
            gemma4NonRegression: makeValidGemma4()
        ).passed)
        let badPrefill = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq4BitGroup64,
            comparisons: [
                GlimmerEngineComparisonInput(competitor: .magnitude, rounds: prefillFloorFail),
                makePassingComparisons()[0], makePassingComparisons()[2],
            ],
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.2),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(badPrefill.failureReasons.contains(.prefillRatioBelowFloor(.magnitude)))

        let badIntegrity = [
            GlimmerPairedABRound(roundIndex: 0, order: .basaltFirst, basalt: makeSample(decode: 24.0, nonFinite: 1, silentFallback: true), competitor: makeSample(decode: 18.0)),
            GlimmerPairedABRound(roundIndex: 1, order: .basaltFirst, basalt: makeSample(decode: 24.2), competitor: makeSample(decode: 18.0)),
        ]
        let integrityVerdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64,
            comparisons: [
                GlimmerEngineComparisonInput(competitor: .strata, rounds: badIntegrity),
                makePassingComparisons()[0], makePassingComparisons()[1],
            ],
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.4),
            gemma4NonRegression: makeValidGemma4()
        )
        #expect(integrityVerdict.failureReasons.contains(.notInterleaved(.strata)))
        #expect(integrityVerdict.failureReasons.contains(.nonFiniteDetected(.strata)))
        #expect(integrityVerdict.failureReasons.contains(.silentFallbackDetected(.strata)))
    }

    @Test("Perplexity delta enforces +3% cap for 4-bit tracks and +8% cap for 3-bit track")
    func perplexityCapsByTrack() {
        let plus3 = GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.3)
        let plus31 = GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.31)
        let plus8 = GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.8)
        let plus81 = GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.81)

        for fourBit in [GlimmerConversionTrack.pvMacaq4BitGroup64, .pvMacaqMXFP4, .nativeGGUFQ4K, .nativeGGUFIQ4XS] {
            #expect(plus3.passes(for: fourBit))
            #expect(!plus31.passes(for: fourBit))
        }
        #expect(plus8.passes(for: .pvMacaq3BitGroup64))
        #expect(!plus81.passes(for: .pvMacaq3BitGroup64))

        let failedPPL = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq4BitGroup64, comparisons: makePassingComparisons(),
            perplexity: plus31, gemma4NonRegression: makeValidGemma4()
        )
        #expect(!failedPPL.passed)
        #expect(failedPPL.failureReasons.contains(.perplexityDeltaExceeded))
    }

    @Test("Missing, undersized, regressed, or corrupted Gemma 4 >= 12B non-regression evidence is rejected")
    func mandatoryGemma4NonRegressionGate() throws {
        let missing = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: makePassingComparisons(),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.4),
            gemma4NonRegression: nil
        )
        #expect(!missing.passed)
        #expect(missing.failureReasons == [.missingGemma4NonRegression])

        let tooSmall = Gemma4NonRegressionEvidence(
            modelId: "mlx-community/gemma-4-e4b-it-4bit", parameterBillions: 4.0,
            decodeRatioVsMain: 1.0, prefillRatioVsMain: 1.0
        )
        let smallVerdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: makePassingComparisons(),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.4),
            gemma4NonRegression: tooSmall
        )
        #expect(smallVerdict.failureReasons.contains(.gemma4BelowMinimumSize))

        let wrongFamily = Gemma4NonRegressionEvidence(
            modelId: "mlx-community/qwen3-14b-4bit", parameterBillions: 14.0,
            decodeRatioVsMain: 1.0, prefillRatioVsMain: 1.0
        )
        let wrongVerdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: makePassingComparisons(),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.4),
            gemma4NonRegression: wrongFamily
        )
        #expect(wrongVerdict.failureReasons.contains(.invalidGemma4Model))

        let regressed = Gemma4NonRegressionEvidence(
            modelId: "google/gemma-4-26b-a4b-it", parameterBillions: 26.0,
            decodeRatioVsMain: 0.94, prefillRatioVsMain: 0.99, nonFiniteCount: 1, silentFallback: true
        )
        let regressedVerdict = GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: makePassingComparisons(),
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10.0, candidatePPL: 10.4),
            gemma4NonRegression: regressed
        )
        #expect(regressedVerdict.failureReasons.contains(.gemma4PerformanceRegression))
        #expect(regressedVerdict.failureReasons.contains(.gemma4NonFiniteDetected))
        #expect(regressedVerdict.failureReasons.contains(.gemma4SilentFallbackDetected))

        let encoded = try JSONEncoder().encode(missing)
        let decoded = try JSONDecoder().decode(GlimmerFourEngineVerdict.self, from: encoded)
        #expect(decoded == missing)
    }
}

extension GlimmerPVMACaQConversionPlanTests {
    private func comparison(_ rounds: [GlimmerPairedABRound]) -> GlimmerFourEngineVerdict {
        var competitors = makePassingComparisons()
        competitors[0] = GlimmerEngineComparisonInput(competitor: .llamaCpp, rounds: rounds)
        return GlimmerFourEngineVerdict.evaluate(
            track: .pvMacaq3BitGroup64, comparisons: competitors,
            perplexity: GlimmerPerplexityCheck(baselinePPL: 10, candidatePPL: 10.1),
            gemma4NonRegression: makeValidGemma4()
        )
    }

    @Test("Any fallback or unrepresentable TTFT ratio invalidates the head-to-head evidence")
    func competitorFallbackAndOverflow() {
        let baseline = makeSample(decode: 24)
        let other = makeSample(decode: 18)
        let first = GlimmerPairedABRound(roundIndex: 0, order: .basaltFirst, basalt: baseline, competitor: other)
        let fallback = GlimmerPairedABRound(
            roundIndex: 1, order: .competitorFirst, basalt: baseline, competitor: makeSample(decode: 18, silentFallback: true)
        )
        let overflow = GlimmerPairedABRound(
            roundIndex: 1, order: .competitorFirst, basalt: baseline,
            competitor: makeSample(decode: 18, ttftMs: .leastNonzeroMagnitude, prefillMs: nil)
        )
        #expect(comparison([first, fallback]).failureReasons.contains(.silentFallbackDetected(.llamaCpp)))
        #expect(comparison([first, overflow]).failureReasons.contains(.invalidTelemetrySeparation(.llamaCpp)))
    }

    @Test("Repeated, negative and grouped A/B rounds cannot establish interleaving")
    func pairedRoundsRequireDistinctInterleavedMeasurements() {
        let rounds = makeInterleavedRounds(basaltDecode: [24, 24, 24, 24], competitorDecode: [18, 18, 18, 18])
        #expect(comparison(rounds).passed)
        #expect(comparison([rounds[1], rounds[0]]).passed)
        #expect(comparison([rounds[0], rounds[1], rounds[0], rounds[1]]).failureReasons.contains(.notInterleaved(.llamaCpp)))
        let negative = GlimmerPairedABRound(
            roundIndex: -1, order: .basaltFirst, basalt: rounds[0].basalt, competitor: rounds[0].competitor
        )
        #expect(comparison([negative, rounds[1]]).failureReasons.contains(.notInterleaved(.llamaCpp)))
        let grouped = rounds.enumerated().map { index, round in
            GlimmerPairedABRound(
                roundIndex: index, order: index < 2 ? .basaltFirst : .competitorFirst,
                basalt: round.basalt, competitor: round.competitor
            )
        }
        #expect(comparison(grouped).failureReasons.contains(.notInterleaved(.llamaCpp)))
    }

    @Test("Gemma identity requires an exact family token in the model name")
    func gemmaFamilyToken() {
        func identifies(_ id: String) -> Bool {
            Gemma4NonRegressionEvidence(
                modelId: id, parameterBillions: 12, decodeRatioVsMain: 1, prefillRatioVsMain: 1
            ).identifiesGemma4
        }
        for id in ["notgemma4-12b", "org/gemma-40-it", "Gemma-4/qwen3-14b", "org/Gemma4fake-12b"] {
            #expect(!identifies(id))
        }
        for id in ["org/Gemma-4-12B", "Gemma_4_12b", "gemma 4 31B", "foo-Gemma4-12b"] {
            #expect(identifies(id))
        }
    }

    @Test("Partial, inverted and non-finite confidence intervals fail closed")
    func malformedIntervalsCannotPass() {
        for (estimate, upper) in [(Double(0.8), 1.2), (1.19, 1.05), (.infinity, 1.2), (1.19, .infinity), (1.19, .nan)] {
            let ci = GlimmerBootstrapRatioCI(
                pointEstimate: estimate, lowerBound95: 1.1, upperBound95: upper,
                draws: 2_000, seed: 42, pairCount: 4
            )
            #expect(!ci.strictlyExceedsUnity)
        }
    }
}
