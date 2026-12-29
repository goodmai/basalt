import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("W46GlimmerApple9PlanTests", .serialized)
struct W46GlimmerApple9PlanTests {
    @Test("AppleGPUFamily strictly selects simdgroup_matrix split-K on Apple9, stock fallback on Apple7/Apple8/unknown, and NAX on Apple10")
    func gpuFamilyDispatchSelection() {
        let base = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, quantType: .q4K, gpuCores: 20, gpuFamily: .apple9
        )

        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(base).isApple9SplitK)
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(base.with(accumulator: .bf16)).isApple9SplitK)

        let apple7 = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, quantType: .q4K, gpuCores: 10, gpuFamily: .apple7
        )
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(apple7) == .fallbackStock(.preApple9Family))

        let apple8 = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, quantType: .q4K, gpuCores: 16, gpuFamily: .apple8
        )
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(apple8) == .fallbackStock(.preApple9Family))

        let apple10 = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, quantType: .q4K, gpuCores: 20, gpuFamily: .apple10
        )
        let naxOutcome = Apple9SGMatrixPlanCore.planGGUFSplitK(apple10)
        #expect(naxOutcome == .naxPreferred)
        #expect(naxOutcome.isNAXPreferred)
        #expect(naxOutcome.splitKPlan == nil)

        let unknown = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 6_656, quantType: .q4K, gpuCores: 20, gpuFamily: .unknown
        )
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(unknown) == .fallbackStock(.unknownGPUFamily))

        #expect(AppleGPUFamily.resolve(supportsApple7: true, supportsApple8: true, supportsApple9: true, supportsApple10: true) == .apple10)
        #expect(AppleGPUFamily.resolve(supportsApple7: true, supportsApple8: true, supportsApple9: true, supportsApple10: false) == .apple9)
        #expect(AppleGPUFamily.resolve(supportsApple7: true, supportsApple8: true, supportsApple9: false, supportsApple10: false) == .apple8)
        #expect(AppleGPUFamily.resolve(supportsApple7: true, supportsApple8: false, supportsApple9: false, supportsApple10: false) == .apple7)
        #expect(AppleGPUFamily.resolve(supportsApple7: false, supportsApple8: false, supportsApple9: false, supportsApple10: false) == .unknown)
    }

    @Test("GGUF split-K planner supports all five Glimmer GGUF formats and rejects unsupported GGML types")
    func glimmerGGUFQuantFormats() throws {
        let supported: [(GGMLType, Apple9GGUFQuantType, Int, Int)] = [
            (.q4K, .q4K, 256, 144),
            (.q8_0, .q8_0, 32, 34),
            (.q6K, .q6K, 256, 210),
            (.iq4XS, .iq4XS, 256, 136),
            (.q4_0, .q4_0, 32, 18),
        ]
        for (ggml, expectedQuant, expectedBE, expectedBB) in supported {
            let req = Apple9GGUFSplitKRequest(
                rows: 1, inputSize: 6_656, outputSize: 1_024, quantType: expectedQuant, gpuCores: 20, gpuFamily: .apple9
            )
            let plan = try #require(Apple9SGMatrixPlanCore.planGGUFSplitK(ggmlType: ggml, request: req).splitKPlan)
            #expect(plan.quantType == expectedQuant)
            #expect(expectedQuant.blockElements == expectedBE)
            #expect(expectedQuant.blockBytes == expectedBB)
            #expect(plan.strides.rowByteStride == UInt64((6_656 / expectedBE) * expectedBB))
        }

        let probe = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 1_024, quantType: .q4K, gpuCores: 20, gpuFamily: .apple9
        )
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(ggmlType: .f32, request: probe) == .fallbackStock(.unsupportedQuantType))
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(ggmlType: .q2K, request: probe) == .fallbackStock(.unsupportedQuantType))
    }

    @Test("Split-K planner enforces splits in {1, 2, 4, 8} with minimum 12 quantization groups per split boundary")
    func splitKGroupsPerSplitBoundaries() throws {
        let boundaryCases: [(kGroups: Int, expectedSplits: Int)] = [
            (12, 1), (23, 1), (24, 2), (47, 2), (48, 4), (95, 4), (96, 8), (104, 8),
        ]
        for (kGroups, expectedSplits) in boundaryCases {
            let req = Apple9GGUFSplitKRequest(
                rows: 1, inputSize: kGroups * 32, outputSize: 1_024, quantType: .q8_0, gpuCores: 20, gpuFamily: .apple9
            )
            let plan = try #require(Apple9SGMatrixPlanCore.planGGUFSplitK(req).splitKPlan)
            #expect(Apple9SGMatrixPlanCore.supportedSplits.contains(plan.grid.splits))
            #expect(plan.grid.splits == expectedSplits)
            #expect(plan.grid.kGroups == kGroups)
            #expect(plan.grid.groupsPerSplit == kGroups / expectedSplits)
            if plan.grid.splits > 1 {
                #expect(plan.grid.groupsPerSplit >= Apple9SGMatrixPlanCore.minGroupsPerSplit)
            }
            #expect(plan.grid.gridX == 16 && plan.grid.gridY == 1)
            #expect(plan.grid.totalThreadgroups == 16 * expectedSplits)
        }

        let wideProjection = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 6_656, outputSize: 26_624, quantType: .q8_0, gpuCores: 20, gpuFamily: .apple9
        )
        let widePlan = try #require(Apple9SGMatrixPlanCore.planGGUFSplitK(wideProjection).splitKPlan)
        #expect(widePlan.grid.gridX == 416 && widePlan.grid.splits == 1)
    }

    @Test("Prefill versus decode tile regime cleanly classifies M=1, M=17, M=33, and M=65 with MR=32 BN=64 BK=32")
    func prefillAndDecodeTileRegimeSelection() throws {
        let cases: [(rows: Int, regime: Apple9SGMatrixTileRegime, tileM: Int, tileN: Int, tileK: Int, gridY: Int)] = [
            (1, .decodeGEMV, 1, 64, 32, 1),
            (2, .matrixRowsQMM, 8, 64, 32, 1),
            (16, .matrixRowsQMM, 16, 64, 32, 1),
            (17, .matrixRowsQMM, 32, 64, 32, 1),
            (32, .matrixRowsQMM, 32, 64, 32, 1),
            (33, .prefillTiled, 32, 64, 32, 2),
            (65, .prefillTiled, 32, 64, 32, 3),
        ]

        for entry in cases {
            let req = Apple9GGUFSplitKRequest(
                rows: entry.rows, inputSize: 6_656, outputSize: 6_656,
                quantType: .q4K, gpuCores: 20, gpuFamily: .apple9
            )
            let plan = try #require(Apple9SGMatrixPlanCore.planGGUFSplitK(req).splitKPlan)
            #expect(plan.regime == entry.regime)
            #expect(plan.tileShape == Apple9TileShape(tileM: entry.tileM, tileN: entry.tileN, tileK: entry.tileK))
            #expect(plan.grid.gridX == 104 && plan.grid.gridY == entry.gridY)
        }
    }

    @Test("64-bit MoE weight byte-stride bounds safely address weights above 4 GiB and reject UInt64 overflow")
    func moe64BitWeightOffsetSafety() throws {
        let moeReq = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 19_968, outputSize: 6_656, quantType: .q4K, gpuCores: 20, gpuFamily: .apple9
        ).with(accumulator: .bf16, expertCount: 128)
        let plan = try #require(Apple9SGMatrixPlanCore.planGGUFSplitK(moeReq).splitKPlan)

        let expectedRowStride: UInt64 = UInt64(19_968 / 256) * 144
        let expectedMatrixStride: UInt64 = UInt64(6_656) * expectedRowStride
        let expectedTotalBytes: UInt64 = UInt64(128) * expectedMatrixStride

        #expect(plan.strides.rowByteStride == expectedRowStride)
        #expect(plan.strides.matrixByteStride == expectedMatrixStride)
        #expect(plan.strides.totalWeightBytes == expectedTotalBytes)
        #expect(plan.strides.totalWeightBytes > UInt64(UInt32.max) && plan.strides.requires64BitOffsets)

        let expert100Offset = try #require(plan.strides.expertByteOffset(expertIndex: 100))
        #expect(expert100Offset == UInt64(100) * expectedMatrixStride && expert100Offset > UInt64(UInt32.max))

        let lastRowOffset = try #require(plan.strides.rowByteOffset(expertIndex: 127, outputRow: 6_655))
        #expect(lastRowOffset == UInt64(127) * expectedMatrixStride + UInt64(6_655) * expectedRowStride)
        #expect(lastRowOffset < expectedTotalBytes)
        #expect(plan.strides.expertByteOffset(expertIndex: -1) == nil)
        #expect(plan.strides.expertByteOffset(expertIndex: 128) == nil)
        #expect(plan.strides.rowByteOffset(expertIndex: 0, outputRow: 6_656) == nil)

        let overflowReq = Apple9GGUFSplitKRequest(
            rows: 1, inputSize: 19_968, outputSize: 6_656, quantType: .q4K, gpuCores: 20, gpuFamily: .apple9
        ).with(expertCount: Int.max)
        #expect(Apple9SGMatrixPlanCore.planGGUFSplitK(overflowReq) == .fallbackStock(.byteStrideOverflow))

        let outcome = Apple9SGMatrixPlanCore.planGGUFSplitK(moeReq)
        let encoded = try JSONEncoder().encode(outcome)
        let decoded = try JSONDecoder().decode(Apple9SGMatrixDispatchOutcome.self, from: encoded)
        #expect(decoded == outcome)
    }
}

extension W46GlimmerApple9PlanTests {
    @Test("CPU embed_tokens offload admission enforces 0.80 wired ceiling on 16 GB and 24 GB Macs")
    func cpuEmbedOffloadAdmissionOn16GBAnd24GBMacs() throws {
        let embedBytes = try #require(
            CPUEmbedOffloadPolicy.tableBytes(vocabSize: 256_000, hiddenSize: 3_072, format: .bf16)
        )
        #expect(embedBytes == 1_572_864_000)

        let mac16GBGlimmer30B = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 10_922, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        ).with(kvAndScratchMB: 400, tokensPerDecodeStep: 8)
        #expect(CPUEmbedOffloadPolicy.evaluate(mac16GBGlimmer30B) == .reject(.exceedsWiredCeilingEvenWithOffload))

        let mac16GBCompact = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 10_922, backboneWithoutEmbedMB: 6_400, drafterMB: 900
        ).with(kvAndScratchMB: 300, tokensPerDecodeStep: 8)
        let compact16Admission = try #require(CPUEmbedOffloadPolicy.evaluate(mac16GBCompact).admission)
        #expect(compact16Admission.projectedWiredMB <= compact16Admission.wiredCeilingMB)
        #expect(compact16Admission.estimatedDecodeOverheadMs < 0.05)

        let mac24GBGlimmer = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 18_432, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        ).with(kvAndScratchMB: 400, tokensPerDecodeStep: 16)
        let mac24Decision = CPUEmbedOffloadPolicy.evaluate(mac24GBGlimmer)
        let mac24Admission = try #require(mac24Decision.admission)
        #expect(mac24Decision.shouldOffload && mac24Decision.isAdmitted)
        #expect(abs(mac24Admission.savedWiredMB - 1_500.0) < 1e-6)
        #expect(mac24Admission.projectedWiredMB == 14_400.0)
        #expect(mac24Admission.wiredCeilingMB == 18_432.0 * 0.80)
        #expect(mac24Admission.projectedWiredMB <= mac24Admission.wiredCeilingMB)
        #expect(mac24Admission.estimatedDecodeOverheadMs < 0.05)
    }

    @Test("CPU embed_tokens offload keeps table resident on 64 GB Macs and enforces tied, latency, and alignment guards")
    func cpuEmbedOffload64GBAndGuardRails() throws {
        let mac64GBGlimmer = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 49_152, backboneWithoutEmbedMB: 16_800, drafterMB: 1_800
        ).with(kvAndScratchMB: 1_024, tokensPerDecodeStep: 16)
        let mac64Decision = CPUEmbedOffloadPolicy.evaluate(mac64GBGlimmer)
        #expect(!mac64Decision.shouldOffload && mac64Decision.isAdmitted)
        if case .keepOnGPU(let used, let ceiling) = mac64Decision {
            #expect(used <= ceiling && ceiling == 49_152.0 * 0.80)
        } else {
            Issue.record("Expected 64 GB Mac to keep embed_tokens resident on GPU")
        }

        let tied = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 18_432, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        ).with(kvAndScratchMB: 400, tieWordEmbeddings: true)
        #expect(CPUEmbedOffloadPolicy.evaluate(tied) == .reject(.tiedEmbeddingsHurtDecodeLatency))

        let highLatency = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 18_432, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        ).with(kvAndScratchMB: 400, tokensPerDecodeStep: 4_096, maxDecodeOverheadMs: 0.1)
        #expect(CPUEmbedOffloadPolicy.evaluate(highLatency) == .reject(.exceedsDecodeLatencyBudget))

        let badAlign = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_000, format: .q4K,
            wiredLimitMB: 18_432, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        )
        #expect(CPUEmbedOffloadPolicy.evaluate(badAlign) == .reject(.invalidInput))

        let clamped = CPUEmbedOffloadRequest(
            vocabSize: 256_000, hiddenSize: 3_072, format: .bf16,
            wiredLimitMB: 18_432, backboneWithoutEmbedMB: 12_800, drafterMB: 1_200
        ).with(kvAndScratchMB: 400, wiredCeilingFraction: 0.95)
        let clampedDecision = CPUEmbedOffloadPolicy.evaluate(clamped)
        #expect(try #require(clampedDecision.admission).wiredCeilingMB == 18_432.0 * 0.80)

        let encoded = try JSONEncoder().encode(clampedDecision)
        let decoded = try JSONDecoder().decode(CPUEmbedOffloadDecision.self, from: encoded)
        #expect(decoded == clampedDecision)
    }
}

extension W46GlimmerApple9PlanTests {
    private struct RingParityScenario {
        let anchor: Int
        let floor: Int
        let draftLen: Int
        let causal: Bool
        let expectWrapped: Bool
    }

    @Test("DFlash2MetalFusionPlan computes exact ring segments, fused QKV norm/RoPE grids, and wrap descriptors")
    func dflash2MetalFusionDescriptorLayout() throws {
        let req = DFlash2MetalFusionPlanRequest(
            config: .qwen4_35B_A3B, anchorPosition: 2_070, floorPosition: 0, draftLength: 16, elementBytes: 2
        )
        let desc = try #require(DFlash2MetalFusionPlan.plan(req).descriptor)

        #expect(desc.qkvNormRoPE.dispatchGrid == DFlash2DispatchGrid(gridX: 128, gridY: 16, gridZ: 24, tgX: 128, tgY: 1, tgZ: 1))
        #expect(desc.qkvNormRoPE.ropeStartPosition == 2_070)
        #expect(desc.qkvNormRoPE.qkvRowStride == UInt64(24 * 128 * 2))

        #expect(desc.splitKVAttention.ringWindow.logicalLowerBound == 23)
        #expect(desc.splitKVAttention.ringWindow.prefixLength == 2_047)
        #expect(desc.splitKVAttention.isWrapped)
        #expect(desc.splitKVAttention.firstRingSegment == DFlash2RingSegment(ringStartSlot: 23, length: 2_041, logicalStartPosition: 23))
        #expect(desc.splitKVAttention.secondRingSegment == DFlash2RingSegment(ringStartSlot: 0, length: 6, logicalStartPosition: 2_064))
        #expect(desc.dispatch.qHeadsPerThreadgroup == 4 && desc.dispatch.totalChunks == 33)
        #expect(desc.ringCommitStartSlot == 6 && !desc.ringCommitWrapsBoundary)

        let encoded = try JSONEncoder().encode(desc)
        let decoded = try JSONDecoder().decode(DFlash2MetalFusionDescriptor.self, from: encoded)
        #expect(decoded == desc)

        let invalidWindow = DFlash2MetalFusionPlanRequest(
            geometry: DFlash2AttentionGeometry(qHeads: 8, kvHeads: 2, headDim: 64),
            ringCapacity: 32, window: 32, anchorPosition: 10, draftLength: 4
        )
        #expect(DFlash2MetalFusionPlan.plan(invalidWindow) == .rejected(.invalidRingWindow))
    }

    @Test("Ring-aligned split-KV attention matches concatenated full attention within 1e-5 across arbitrary ring wrap offsets")
    func dflash2RingSplitKVParityAcrossWrapOffsets() throws {
        let geometry = DFlash2AttentionGeometry(qHeads: 8, kvHeads: 2, headDim: 32)
        let scenarios: [RingParityScenario] = [
            RingParityScenario(anchor: 0, floor: 0, draftLen: 4, causal: false, expectWrapped: false),
            RingParityScenario(anchor: 12, floor: 0, draftLen: 6, causal: false, expectWrapped: false),
            RingParityScenario(anchor: 33, floor: 0, draftLen: 4, causal: false, expectWrapped: true),
            RingParityScenario(anchor: 35, floor: 0, draftLen: 8, causal: false, expectWrapped: true),
            RingParityScenario(anchor: 63, floor: 0, draftLen: 6, causal: true, expectWrapped: false),
            RingParityScenario(anchor: 65, floor: 0, draftLen: 6, causal: true, expectWrapped: true),
            RingParityScenario(anchor: 107, floor: 0, draftLen: 8, causal: false, expectWrapped: true),
            RingParityScenario(anchor: 107, floor: 95, draftLen: 8, causal: false, expectWrapped: true),
            RingParityScenario(anchor: 107, floor: 98, draftLen: 8, causal: false, expectWrapped: false),
            RingParityScenario(anchor: 128, floor: 0, draftLen: 5, causal: true, expectWrapped: false),
        ]
        for (caseIndex, scenario) in scenarios.enumerated() {
            try verifyRingSplitKVScenario(geometry: geometry, ringCapacity: 32, window: 24, scenario: scenario, seedBase: caseIndex * 97)
        }
    }

    @Test("Ring-aligned split-KV parity holds for sliding-window wrap eviction when draft block straddles ring boundary with F16 inputs")
    func dflash2RingSplitKVWrapStraddleAndF16Parity() throws {
        let geometry = DFlash2AttentionGeometry(qHeads: 4, kvHeads: 4, headDim: 32)
        let ringCapacity = 24
        let window = 22
        let anchor = 68
        let draftLen = 8
        let req = DFlash2MetalFusionPlanRequest(
            geometry: geometry, ringCapacity: ringCapacity, window: window,
            anchorPosition: anchor, draftLength: draftLen, causalWithinBlock: false
        ).with(floorPosition: 0, elementBytes: 2)
        let desc = try #require(DFlash2MetalFusionPlan.plan(req).descriptor)
        #expect(desc.splitKVAttention.isWrapped && desc.ringCommitWrapsBoundary)

        let fullHistoryK = deterministicTensor([anchor, geometry.kvHeads, geometry.headDim], seed: 2_001).asType(.float16)
        let fullHistoryV = deterministicTensor([anchor, geometry.kvHeads, geometry.headDim], seed: 2_002).asType(.float16)
        let emptyRing = DFlash2RingKVState(
            keys: MLXArray.zeros([ringCapacity, geometry.kvHeads, geometry.headDim], dtype: .float16),
            values: MLXArray.zeros([ringCapacity, geometry.kvHeads, geometry.headDim], dtype: .float16)
        )
        let populatedRing = DFlash2RingSplitKVReference.writeRingBlock(
            ring: emptyRing, keys: fullHistoryK, values: fullHistoryV, startPosition: 0
        )

        let inputs = DFlash2SplitKVAttentionInputs(
            queries: deterministicTensor([geometry.qHeads, draftLen, geometry.headDim], seed: 2_003).asType(.float16),
            prefixRing: populatedRing,
            draftKeys: deterministicTensor([geometry.kvHeads, draftLen, geometry.headDim], seed: 2_004).asType(.float16),
            draftValues: deterministicTensor([geometry.kvHeads, draftLen, geometry.headDim], seed: 2_005).asType(.float16)
        )
        let maxDiff = DFlash2RingSplitKVReference.maxAbsDifference(inputs, plan: desc.splitKVAttention)
        #expect(maxDiff < 1e-5)
    }

    private func verifyRingSplitKVScenario(
        geometry: DFlash2AttentionGeometry, ringCapacity: Int, window: Int,
        scenario: RingParityScenario, seedBase: Int
    ) throws {
        let req = DFlash2MetalFusionPlanRequest(
            geometry: geometry, ringCapacity: ringCapacity, window: window,
            anchorPosition: scenario.anchor, draftLength: scenario.draftLen, causalWithinBlock: scenario.causal
        ).with(floorPosition: scenario.floor, elementBytes: 4)
        let desc = try #require(DFlash2MetalFusionPlan.plan(req).descriptor)
        #expect(desc.splitKVAttention.isWrapped == scenario.expectWrapped)

        var ring = DFlash2RingKVState(
            keys: MLXArray.zeros([ringCapacity, geometry.kvHeads, geometry.headDim], dtype: .float32),
            values: MLXArray.zeros([ringCapacity, geometry.kvHeads, geometry.headDim], dtype: .float32)
        )
        var cursor = 0
        while cursor < scenario.anchor {
            let step = min(7, scenario.anchor - cursor)
            let stepK = deterministicTensor([step, geometry.kvHeads, geometry.headDim], seed: 100 + seedBase + cursor)
            let stepV = deterministicTensor([step, geometry.kvHeads, geometry.headDim], seed: 500 + seedBase + cursor)
            ring = DFlash2RingSplitKVReference.writeRingBlock(ring: ring, keys: stepK, values: stepV, startPosition: cursor)
            cursor += step
        }

        let inputs = DFlash2SplitKVAttentionInputs(
            queries: deterministicTensor([geometry.qHeads, scenario.draftLen, geometry.headDim], seed: 900 + seedBase),
            prefixRing: ring,
            draftKeys: deterministicTensor([geometry.kvHeads, scenario.draftLen, geometry.headDim], seed: 1_100 + seedBase),
            draftValues: deterministicTensor([geometry.kvHeads, scenario.draftLen, geometry.headDim], seed: 1_300 + seedBase)
        )
        let splitOut = DFlash2RingSplitKVReference.splitKVAttention(inputs, plan: desc.splitKVAttention)
        let fullOut = DFlash2RingSplitKVReference.concatenatedAttention(inputs, plan: desc.splitKVAttention)
        eval(splitOut, fullOut)
        let maxDiff = DFlash2RingSplitKVReference.maxAbsDifference(inputs, plan: desc.splitKVAttention)
        let allFinite = MLX.all(MLX.isFinite(splitOut)).item(Bool.self) && MLX.all(MLX.isFinite(fullOut)).item(Bool.self)

        #expect(allFinite)
        #expect(splitOut.shape == [geometry.qHeads, scenario.draftLen, geometry.headDim])
        #expect(maxDiff < 1e-5)
    }

    private func deterministicTensor(_ shape: [Int], seed: Int, scale: Float = 0.5) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let mixed = ((idx &* 37 &+ seed &* 131) % 97) - 48
            return Float(mixed) * scale / 48.0
        }
        return MLXArray(values, shape)
    }
}
