import Foundation
import Testing
@testable import BasaltCore

@Suite("Apple9SGMatrixPlanCoreTests")
struct Apple9SGMatrixPlanCoreTests {
    @Test("Glimmer projections on 16-core M4 Pro select exact splits, tiles, and fallback flags")
    func glimmerShapesOn16CoreM4Pro() throws {
        let qkvo = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 16, gpuFamily: .apple9
        )
        let qkvoPlan = try #require(Apple9SGMatrixPlanCore.plan(qkvo).plan)
        #expect(qkvoPlan.splits == 2)
        #expect(qkvoPlan.tileN == 64)
        #expect(qkvoPlan.columnTiles == 104)
        #expect(qkvoPlan.groupsPerSplit == 52)
        #expect(qkvoPlan.totalThreadgroups == 208)
        #expect(!qkvoPlan.usesWidePlainFallback)
        #expect(qkvoPlan.scratchBytes == 160_768)

        let upPlain = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 26_624, groupSize: 64, gpuCores: 16, gpuFamily: .apple9
        )
        let upPlainPlan = try #require(Apple9SGMatrixPlanCore.plan(upPlain).plan)
        #expect(upPlainPlan.splits == 1)
        #expect(upPlainPlan.tileN == 64)
        #expect(upPlainPlan.columnTiles == 416)
        #expect(upPlainPlan.groupsPerSplit == 104)
        #expect(upPlainPlan.totalThreadgroups == 416)
        #expect(upPlainPlan.usesWidePlainFallback)
        #expect(upPlainPlan.scratchBytes == 107_008)

        let gateUpPlan = try #require(Apple9SGMatrixPlanCore.plan(upPlain.with(epilogue: .gateUp)).plan)
        #expect(gateUpPlan.splits == 1)
        #expect(gateUpPlan.tileN == 32)
        #expect(gateUpPlan.columnTiles == 832)
        #expect(gateUpPlan.groupsPerSplit == 104)
        #expect(gateUpPlan.totalThreadgroups == 832)
        #expect(!gateUpPlan.usesWidePlainFallback)

        let down = Apple9SGMatrixRequest(
            rows: 1, inputSize: 26_624, outputSize: 6_656, groupSize: 64, gpuCores: 16, gpuFamily: .apple9
        ).with(epilogue: .residual)
        let downPlan = try #require(Apple9SGMatrixPlanCore.plan(down).plan)
        #expect(downPlan.splits == 2)
        #expect(downPlan.tileN == 64)
        #expect(downPlan.columnTiles == 104)
        #expect(downPlan.groupsPerSplit == 208)
        #expect(downPlan.totalThreadgroups == 208)
        #expect(!downPlan.usesWidePlainFallback)
    }

    @Test("Glimmer projections on 20-core M4 Pro promote 6656-output shapes to 4-way split-K while keeping 26624 unsplit")
    func glimmerShapesOn20CoreM4Pro() throws {
        let qkvo = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let qkvoPlan = try #require(Apple9SGMatrixPlanCore.plan(qkvo).plan)
        #expect(qkvoPlan.splits == 4)
        #expect(qkvoPlan.tileN == 64)
        #expect(qkvoPlan.columnTiles == 104)
        #expect(qkvoPlan.groupsPerSplit == 26)
        #expect(qkvoPlan.totalThreadgroups == 416)
        #expect(!qkvoPlan.usesWidePlainFallback)
        #expect(qkvoPlan.scratchBytes == 214_016)

        let upPlain = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 26_624, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let upPlainPlan = try #require(Apple9SGMatrixPlanCore.plan(upPlain).plan)
        #expect(upPlainPlan.splits == 1)
        #expect(upPlainPlan.columnTiles == 416)
        #expect(upPlainPlan.groupsPerSplit == 104)
        #expect(upPlainPlan.totalThreadgroups == 416)
        #expect(upPlainPlan.usesWidePlainFallback)

        let down = Apple9SGMatrixRequest(
            rows: 4, inputSize: 26_624, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        ).with(epilogue: .residual, isBFloat16: true)
        let downPlan = try #require(Apple9SGMatrixPlanCore.plan(down).plan)
        #expect(downPlan.splits == 4)
        #expect(downPlan.tileN == 64)
        #expect(downPlan.columnTiles == 104)
        #expect(downPlan.groupsPerSplit == 104)
        #expect(downPlan.totalThreadgroups == 416)
        #expect(!downPlan.usesWidePlainFallback)
        #expect(downPlan.scratchBytes == 1_285_120)
    }

    @Test("Multi-row verify disables wide plain fallback and rounds non-multiple output tiles upward")
    func multiRowVerifyAndNonMultipleOutputTiles() throws {
        let multiRowWide = Apple9SGMatrixRequest(
            rows: 4, inputSize: 6_656, outputSize: 26_625, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let plan = try #require(Apple9SGMatrixPlanCore.plan(multiRowWide).plan)
        #expect(plan.columnTiles == 417)
        #expect(plan.splits == 1)
        #expect(!plan.usesWidePlainFallback)
    }
}

extension Apple9SGMatrixPlanCoreTests {
    @Test("Split selection enforces exact divisibility and minimum 12 quant groups per split")
    func splitMinimumGroupsAndDivisibility() throws {
        let narrowKV = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 1_024, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let narrowPlan = try #require(Apple9SGMatrixPlanCore.plan(narrowKV).plan)
        #expect(narrowPlan.splits == 8)
        #expect(narrowPlan.groupsPerSplit == 13)
        #expect(narrowPlan.totalThreadgroups == 128)

        let exactMin = Apple9SGMatrixRequest(
            rows: 1, inputSize: 3_072, outputSize: 1_024, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let exactMinPlan = try #require(Apple9SGMatrixPlanCore.plan(exactMin).plan)
        #expect(exactMinPlan.splits == 4)
        #expect(exactMinPlan.groupsPerSplit == 12)

        let belowMin = Apple9SGMatrixRequest(
            rows: 1, inputSize: 2_816, outputSize: 1_024, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let belowMinPlan = try #require(Apple9SGMatrixPlanCore.plan(belowMin).plan)
        #expect(belowMinPlan.splits == 2)
        #expect(belowMinPlan.groupsPerSplit == 22)

        let oddGroups = Apple9SGMatrixRequest(
            rows: 1, inputSize: 1_600, outputSize: 1_024, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let oddPlan = try #require(Apple9SGMatrixPlanCore.plan(oddGroups).plan)
        #expect(oddPlan.splits == 1)
        #expect(oddPlan.groupsPerSplit == 25)
    }

    @Test("Group size 32 unlocks finer split-K and distance ties prefer smaller split counts")
    func groupSize32AndSmallerSplitTieBreak() throws {
        let group32 = Apple9SGMatrixRequest(
            rows: 2, inputSize: 3_072, outputSize: 1_024, groupSize: 32, gpuCores: 20, gpuFamily: .apple9
        )
        let group32Plan = try #require(Apple9SGMatrixPlanCore.plan(group32).plan)
        #expect(group32Plan.splits == 8)
        #expect(group32Plan.groupsPerSplit == 12)

        let tieCase = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_144, groupSize: 64, gpuCores: 18, gpuFamily: .apple9
        )
        let tiePlan = try #require(Apple9SGMatrixPlanCore.plan(tieCase).plan)
        #expect(tiePlan.columnTiles == 96)
        #expect(tiePlan.splits == 2)
        #expect(tiePlan.totalThreadgroups == 192)
    }

    @Test("Arena scratch layout accounts for activation, row sums, gateUp dual partials, atomics, and BF16 staging")
    func arenaScratchLayoutAccounting() throws {
        let base = Apple9SGMatrixRequest(
            rows: 2, inputSize: 6_656, outputSize: 1_024, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        let gateUpReq = base.with(epilogue: .gateUp, isBFloat16: false)
        let gateUpPlan = try #require(Apple9SGMatrixPlanCore.plan(gateUpReq).plan)
        #expect(gateUpPlan.tileN == 32 && gateUpPlan.columnTiles == 32 && gateUpPlan.splits == 8)

        let layout = try #require(
            Apple9SGMatrixPlanCore.scratchLayout(for: gateUpReq, splits: gateUpPlan.splits, columnTiles: gateUpPlan.columnTiles)
        )
        #expect(layout.activationTableBytes == 106_496)
        #expect(layout.rowSumBytes == 1_024)
        #expect(layout.partialReductionBytes == 131_072)
        #expect(layout.atomicCounterBytes == 256)
        #expect(layout.totalBytes == 238_848)
        #expect(layout.totalBytes == gateUpPlan.scratchBytes)

        let bf16Layout = try #require(
            Apple9SGMatrixPlanCore.scratchLayout(
                for: gateUpReq.with(isBFloat16: true),
                splits: gateUpPlan.splits,
                columnTiles: gateUpPlan.columnTiles
            )
        )
        #expect(bf16Layout.activationTableBytes == 2 * layout.activationTableBytes)
        #expect(bf16Layout.partialReductionBytes == layout.partialReductionBytes)

        let singleSplit = try #require(
            Apple9SGMatrixPlanCore.scratchLayout(for: base, splits: 1, columnTiles: 16)
        )
        #expect(singleSplit.partialReductionBytes == 0 && singleSplit.atomicCounterBytes == 0)
        #expect(singleSplit.totalBytes == singleSplit.activationTableBytes + singleSplit.rowSumBytes)
    }
}

extension Apple9SGMatrixPlanCoreTests {
    @Test(
        "Non-Apple9 GPU families cleanly return unsupported so Apple10+ uses NAX and pre-Apple9 skips SGMatrix",
        arguments: [
            (AppleGPUFamilyTier.preApple9, Apple9SGMatrixUnsupportedReason.preApple9Family),
            (AppleGPUFamilyTier.apple10OrNewer, Apple9SGMatrixUnsupportedReason.apple10OrNewerUsesNAX),
            (AppleGPUFamilyTier.unknown, Apple9SGMatrixUnsupportedReason.unknownGPUFamily),
        ]
    )
    func nonApple9FamiliesRefused(
        family: AppleGPUFamilyTier,
        expectedReason: Apple9SGMatrixUnsupportedReason
    ) {
        let req = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: family
        )
        let decision = Apple9SGMatrixPlanCore.plan(req)
        #expect(!decision.isSupported)
        #expect(decision == .unsupported(expectedReason))
        #expect(decision.plan == nil)
    }

    @Test("AppleGPUFamilyTier.resolve prioritizes Apple10 over Apple9 when Metal reports both")
    func familyTierResolutionPrecedence() {
        #expect(AppleGPUFamilyTier.resolve(supportsApple9: true, supportsApple10: true) == .apple10OrNewer)
        #expect(AppleGPUFamilyTier.resolve(supportsApple9: false, supportsApple10: true) == .apple10OrNewer)
        #expect(AppleGPUFamilyTier.resolve(supportsApple9: true, supportsApple10: false) == .apple9)
        #expect(AppleGPUFamilyTier.resolve(supportsApple9: false, supportsApple10: false) == .preApple9)
    }

    @Test("Invalid dimensions, group sizes, core counts, and overflows return deterministic unsupported reasons")
    func invalidRequestsAndOverflowGuards() throws {
        let cases: [(Apple9SGMatrixRequest, Apple9SGMatrixUnsupportedReason)] = [
            (Apple9SGMatrixRequest(rows: 0, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .rowsOutOfRange),
            (Apple9SGMatrixRequest(rows: 9, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .rowsOutOfRange),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 128, gpuCores: 20, gpuFamily: .apple9), .unsupportedGroupSize),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 6_650, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .inputSizeNotPositiveOrUnaligned),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 0, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .inputSizeNotPositiveOrUnaligned),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 6_656, outputSize: 0, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .outputSizeNotPositive),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 0, gpuFamily: .apple9), .gpuCoresNotPositive),
            (Apple9SGMatrixRequest(rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: Int.max, gpuFamily: .apple9), .geometryOverflow),
            (Apple9SGMatrixRequest(rows: 8, inputSize: (Int.max / 64) * 64, outputSize: 64, groupSize: 64, gpuCores: 20, gpuFamily: .apple9), .geometryOverflow),
        ]
        for (req, reason) in cases {
            #expect(Apple9SGMatrixPlanCore.plan(req) == .unsupported(reason))
        }

        let valid = Apple9SGMatrixRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, groupSize: 64, gpuCores: 20, gpuFamily: .apple9
        )
        #expect(Apple9SGMatrixPlanCore.scratchLayout(for: valid, splits: 0, columnTiles: 104) == nil)

        let decision = Apple9SGMatrixPlanCore.plan(valid)
        let encoded = try JSONEncoder().encode(decision)
        let decoded = try JSONDecoder().decode(Apple9SGMatrixDecision.self, from: encoded)
        #expect(decoded == decision)
    }
}

@Suite("CPUEmbeddingOffloadPolicyTests")
struct CPUEmbeddingOffloadPolicyTests {
    @Test("Glimmer 202048x6656 embedding table matches exact byte anchors across all six formats")
    func glimmerExactEmbeddingByteAnchors() {
        let expected: [(CPUEmbeddingFormat, Int64, Int64, Double)] = [
            (.q4K, 3_744, 756_467_712, 4.5),
            (.bf16, 13_312, 2_689_662_976, 16.0),
            (.f16, 13_312, 2_689_662_976, 16.0),
            (.q8_0, 7_072, 1_428_883_456, 8.5),
            (.affine4g64, 3_744, 756_467_712, 4.5),
            (.affine3g64, 2_912, 588_363_776, 3.5),
        ]

        for (format, expectedRow, expectedTotal, expectedBPW) in expected {
            let spec = CPUEmbeddingTableSpec(vocabSize: 202_048, hiddenSize: 6_656, format: format)
            #expect(spec.rowBytes == expectedRow)
            #expect(spec.tableBytes == expectedTotal)
            #expect(format.bitsPerWeight == expectedBPW)
        }
    }

    @Test("24 GB M4 Pro 18.18 GB working set keeps Q4_K embed on GPU without drafter and offloads with drafter")
    func m4Pro24GBQ4KPressureRelief() {
        let workingSet24GB: Int64 = 18_180_000_000
        let q4kTable = CPUEmbeddingTableSpec(
            vocabSize: 202_048, hiddenSize: 6_656, format: .q4K, tieWordEmbeddings: false
        )

        let comfortable = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: workingSet24GB, residentModelBytes: 16_200_000_000, drafterBytes: 0
        )
        let keepDecision = CPUEmbeddingOffloadPolicy.evaluate(table: q4kTable, memory: comfortable)
        #expect(!keepDecision.shouldOffload)
        #expect(keepDecision.savedMetalBytes == 0)
        #expect(keepDecision == .keepOnGPU(reason: .sufficientHeadroom))

        let withDrafter = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: workingSet24GB, residentModelBytes: 16_200_000_000, drafterBytes: 1_400_000_000
        )
        let offloadQ4K = CPUEmbeddingOffloadPolicy.evaluate(table: q4kTable, memory: withDrafter)
        #expect(offloadQ4K.shouldOffload)
        #expect(offloadQ4K.savedMetalBytes == 756_467_712)
        #expect(offloadQ4K == .offloadToCPU(savedMetalBytes: 756_467_712, projectedHeadroomBytes: 1_336_467_712))
    }

    @Test("Oversubscribed BF16 Glimmer plus drafter recovers positive headroom while tied embeddings refuse offload")
    func bf16PressureReliefAndTiedRefusal() {
        let workingSet24GB: Int64 = 18_180_000_000
        let bf16Table = CPUEmbeddingTableSpec(
            vocabSize: 202_048, hiddenSize: 6_656, format: .bf16, tieWordEmbeddings: false
        )
        let oversubscribed = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: workingSet24GB, residentModelBytes: 17_500_000_000, drafterBytes: 1_200_000_000
        )
        let offloadBF16 = CPUEmbeddingOffloadPolicy.evaluate(table: bf16Table, memory: oversubscribed)
        #expect(offloadBF16 == .offloadToCPU(savedMetalBytes: 2_689_662_976, projectedHeadroomBytes: 2_169_662_976))

        let tiedTable = CPUEmbeddingTableSpec(
            vocabSize: 202_048, hiddenSize: 6_656, format: .bf16, tieWordEmbeddings: true
        )
        let tiedDecision = CPUEmbeddingOffloadPolicy.evaluate(table: tiedTable, memory: oversubscribed)
        #expect(!tiedDecision.shouldOffload)
        #expect(tiedDecision == .keepOnGPU(reason: .tiedWordEmbeddings))
    }
}

extension CPUEmbeddingOffloadPolicyTests {
    @Test("Minimum embedding size and exact headroom thresholds enforce clean boundaries")
    func thresholdBoundaries() {
        let smallTable = CPUEmbeddingTableSpec(vocabSize: 32_768, hiddenSize: 2_048, format: .q4K)
        let tight = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 17_500_000_000, drafterBytes: 500_000_000
        )
        #expect(CPUEmbeddingOffloadPolicy.evaluate(table: smallTable, memory: tight) == .keepOnGPU(reason: .belowMinimumSizeThreshold))

        let q4kTable = CPUEmbeddingTableSpec(vocabSize: 202_048, hiddenSize: 6_656, format: .q4K)
        let exactThresholds = CPUEmbeddingOffloadThresholds(
            minThresholdBytes: 756_467_712, targetHeadroomBytes: 1_500_000_000
        )
        let exactHeadroom = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 16_680_000_000
        )
        #expect(
            CPUEmbeddingOffloadPolicy.evaluate(table: q4kTable, memory: exactHeadroom, thresholds: exactThresholds)
                == .keepOnGPU(reason: .sufficientHeadroom)
        )

        let oneByteTight = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 16_680_000_001
        )
        #expect(
            CPUEmbeddingOffloadPolicy.evaluate(table: q4kTable, memory: oneByteTight, thresholds: exactThresholds)
                == .offloadToCPU(savedMetalBytes: 756_467_712, projectedHeadroomBytes: 2_256_467_711)
        )
    }

    @Test("Invalid table geometry, misaligned quantized blocks, and dimension overflows fail closed")
    func invalidTableGeometryRejected() {
        let validMemory = CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 17_500_000_000
        )
        let badTables = [
            CPUEmbeddingTableSpec(vocabSize: 0, hiddenSize: 6_656, format: .q4K),
            CPUEmbeddingTableSpec(vocabSize: 202_048, hiddenSize: 6_600, format: .q4K),
            CPUEmbeddingTableSpec(vocabSize: 202_048, hiddenSize: 6_650, format: .affine4g64),
            CPUEmbeddingTableSpec(vocabSize: Int.max, hiddenSize: 6_656, format: .bf16),
        ]
        for table in badTables {
            #expect(CPUEmbeddingOffloadPolicy.evaluate(table: table, memory: validMemory) == .keepOnGPU(reason: .invalidTableGeometry))
        }
    }

    @Test("Impossible memory budgets fail closed and offload decisions round-trip through Codable")
    func invalidMemoryBudgetsAndCodableRoundTrip() throws {
        let validTable = CPUEmbeddingTableSpec(vocabSize: 202_048, hiddenSize: 6_656, format: .q4K)
        let badSnapshots = [
            CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 0, residentModelBytes: 1_000_000_000),
            CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 500_000_000),
            CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: Int64.max, drafterBytes: 1),
            CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 17_000_000_000, kvAndScratchBytes: -1),
        ]
        for memory in badSnapshots {
            #expect(CPUEmbeddingOffloadPolicy.evaluate(table: validTable, memory: memory) == .keepOnGPU(reason: .invalidMemoryBudget))
        }

        let decision = CPUEmbeddingOffloadPolicy.evaluate(
            table: validTable,
            memory: CPUEmbeddingMemorySnapshot(
                recommendedWorkingSetBytes: 18_180_000_000, residentModelBytes: 16_200_000_000, drafterBytes: 1_400_000_000
            )
        )
        let encoded = try JSONEncoder().encode(decision)
        let decoded = try JSONDecoder().decode(CPUEmbeddingOffloadDecision.self, from: encoded)
        #expect(decoded == decision)
    }
}
